"""R04/R08 NET verification suite: protocol hashes, non-raising rejection_control,
closed-loop passivity, nested windows [0, 21) <= [0, 336), prefix replay fidelity,
start-set disjointness across 6 held-out starts per exposure (18 total probe episodes
over E in {0, 16, 32}), row-derived figure legend recomputation under row mutation,
and fail-closed ELF64 binary vs training-stream provenance binding.
"""

from __future__ import annotations

import csv
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from aodnet.bus import (
    REPO_ROOT,
    STAGE2_BUILD_SCRIPT,
    STAGE2_KERNEL_DEC,
    OperativeBusSession,
    _resolve_aod_dec_root,
    ensure_stage2_kernel_bin,
)
from aodnet.experiments.r04_bounce_learning import (
    HELD_OUT_START_YS,
    HELD_OUT_VYS,
    PINNED_PROTOCOL_CASES,
    TRAINING_EXPOSURES,
    compute_heldout_legend_and_scores,
    execute_all_suites,
    format_heldout_exposure_legends,
    localize_first_frame_divergence,
    render_figures_from_saved_artifacts,
    run_suite_a_protocol_and_rejection,
    run_suite_b_training_passivity_and_windows,
    run_suite_c_held_out_probes,
    slice_cut_window,
)
from aodnet.games import bounce


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


class R04ContinuedLearningTests(unittest.TestCase):
    _tmp_dir: tempfile.TemporaryDirectory[str]
    _artifacts_dir: Path
    _suite_a: dict
    _suite_b: dict
    _suite_c: dict
    _figs_first: dict[str, Path]

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_dir = tempfile.TemporaryDirectory(prefix="aod_r04_net_test_")
        cls._artifacts_dir = Path(cls._tmp_dir.name)
        cls._suite_a = run_suite_a_protocol_and_rejection(
            artifacts_dir=cls._artifacts_dir
        )
        cls._suite_b = run_suite_b_training_passivity_and_windows(
            artifacts_dir=cls._artifacts_dir
        )
        cls._suite_c = run_suite_c_held_out_probes(
            cls._suite_b, artifacts_dir=cls._artifacts_dir
        )
        cls._figs_first = render_figures_from_saved_artifacts(cls._artifacts_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_dir.cleanup()

    def test_wire_codec_and_kernel_source_blobs_untouched(self) -> None:
        packed_py = REPO_ROOT / "aodnet" / "packed.py"
        self.assertEqual(
            _sha256_file(packed_py),
            "292e88d731ba5462f3b0851391a195c0b57567f47ed7ad3d43229dde8d55af4f",
        )
        self.assertEqual(
            _sha256_file(STAGE2_KERNEL_DEC),
            "008b7ccd090a7779137f4887a11a2553d0b9f13dfd64c70fb2c319af9b901dd9",
        )

    def test_default_bounce_module_cli_and_function_byte_for_byte(self) -> None:
        expected = {
            "changed_cuts": 317,
            "cuts": 336,
            "episodes": 16,
            "intercepts": 15,
            "plant": "bounce",
        }
        self.assertEqual(bounce.run(episodes=16), expected)
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "aodnet.games.bounce"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(
            proc.stdout,
            '{"changed_cuts": 317, "cuts": 336, "episodes": 16, "intercepts": 15, "plant": "bounce"}\n',
        )

    def test_suite_a_protocol_hashes_and_non_discarding_rejection_control(self) -> None:
        checks = self._suite_a["protocol_hash_checks"]
        self.assertEqual(
            checks["init"]["framed_sha256"],
            PINNED_PROTOCOL_CASES["init"]["framed_sha256"],
        )
        self.assertEqual(checks["init"]["framed_byte_count"], 20)
        self.assertEqual(
            checks["first_bounce_request"]["framed_sha256"],
            PINNED_PROTOCOL_CASES["first_bounce_request"]["framed_sha256"],
        )
        self.assertEqual(checks["first_bounce_request"]["framed_byte_count"], 87)
        self.assertTrue(
            checks["first_bounce_request"]["tuple_equals_fraction_encoding"]
        )
        self.assertEqual(
            checks["rejection_control"]["framed_sha256"],
            PINNED_PROTOCOL_CASES["rejection_control"]["framed_sha256"],
        )
        self.assertEqual(checks["rejection_control"]["framed_byte_count"], 87)

        arm_p = self._suite_a["arm_pristine"]
        arm_r = self._suite_a["arm_rejection_control"]
        self.assertFalse(arm_r["rejected_reply_decoded"]["status_ok"])
        self.assertEqual(arm_r["rejected_reply_decoded"]["cut"], 0)
        self.assertEqual(arm_r["rejected_reply_decoded"]["action_id"], 0)
        self.assertEqual(arm_r["rejected_reply_decoded"]["selected_motor"], -1)
        self.assertEqual(arm_r["rejected_reply_framed_bytes"], 94)

        self.assertTrue(arm_r["post_rejection_reply_equals_pristine_bytes"])
        self.assertEqual(
            arm_r["post_rejection_first_reply_framed_hex"],
            arm_p["first_reply_framed_hex"],
        )
        self.assertEqual(
            arm_r["post_rejection_first_reply_decoded"],
            arm_p["first_reply_decoded"],
        )

        # Verify step_raw preserves status_ok=False reply whereas step() still raises RuntimeError
        tap_events = []
        with OperativeBusSession(frame_tap=tap_events.append) as bus:
            init_r = bus.init_net(**bounce.BOUNCE_INIT_SPEC)
            self.assertTrue(init_r["status_ok"])
            raw_rej = bus.step_raw(
                [(0, -1, 3, 1, 2, Fraction(1, 2))],
                [True, True, True],
                action_echo_id=1,
                return_traversals=2,
                outer_close=0,
            )
            self.assertFalse(raw_rej["status_ok"])
            self.assertEqual(len(raw_rej["tx_framed"]), 87)
            self.assertEqual(len(raw_rej["rx_framed"]), 94)
            self.assertEqual(raw_rej["motor"]["selected_motor"], -1)
            with self.assertRaises(RuntimeError):
                bus.step(
                    [(0, -1, 3, 1, 2, Fraction(1, 2))],
                    [True, True, True],
                    action_echo_id=1,
                    return_traversals=2,
                    outer_close=0,
                )
            ok_after = bus.step(
                [(0, -1, 3, 1, 2, Fraction(1, 2))],
                [True, True, True],
                action_echo_id=0,
                return_traversals=0,
                outer_close=0,
            )
            self.assertTrue(ok_after["status_ok"])
            self.assertEqual(ok_after["cut"], 0)
            self.assertEqual(ok_after["action_id"], 1)
        self.assertEqual(len(tap_events), 8)
        self.assertEqual(
            [e["direction"] for e in tap_events],
            ["tx", "rx", "tx", "rx", "tx", "rx", "tx", "rx"],
        )

    def test_suite_b_continuous_32_episode_passivity_and_mismatch_localizer(self) -> None:
        b_sum = self._suite_b["summary"]
        self.assertTrue(b_sum["single_init_verified"])
        pas = b_sum["passivity"]
        self.assertTrue(pas["identical"])
        self.assertEqual(pas["total_frames"], 1348)
        self.assertEqual(pas["arm_off_stream_sha256"], pas["arm_on_stream_sha256"])
        self.assertEqual(pas["last_accepted_boundary_cut"], 671)
        self.assertEqual(pas["shutdown_cut_16_episodes"], 336)
        self.assertEqual(pas["shutdown_cut_32_episodes"], 672)
        self.assertTrue(pas["default_16_frame_for_frame_identical"])
        self.assertEqual(
            pas["summary_16_prefix_arm_on"],
            {
                "changed_cuts": 317,
                "cuts": 336,
                "episodes": 16,
                "intercepts": 15,
                "plant": "bounce",
            },
        )
        self.assertEqual(
            pas["summary_32_arm_on"],
            {
                "changed_cuts": 637,
                "cuts": 672,
                "episodes": 32,
                "intercepts": 31,
                "plant": "bounce",
            },
        )

        # Negative control on mismatch localizer: flip one byte in a copy of frame 7 (cut 2 motor reply)
        frames_orig = self._suite_b["frames_on"]
        mutated = [dict(f) for f in frames_orig]
        orig_fb = bytearray(mutated[7]["framed_bytes"])
        orig_pb = bytearray(mutated[7]["payload_bytes"])
        orig_fb[9] ^= 1  # flip changed_by_carriage flag byte in payload[5+1]
        orig_pb[5] ^= 1
        mutated[7]["framed_bytes"] = bytes(orig_fb)
        mutated[7]["payload_bytes"] = bytes(orig_pb)
        diff = localize_first_frame_divergence(
            frames_orig,
            mutated,
            {7: {"episode": 0, "cut": 2}},
        )
        self.assertFalse(diff["identical"])
        self.assertEqual(diff["matching_frames"], 7)
        self.assertEqual(diff["first_divergence"]["ordinal"], 7)
        self.assertEqual(diff["first_divergence"]["episode"], 0)
        self.assertEqual(diff["first_divergence"]["native_cut"], 2)

    def test_suite_b_nested_windows_lineage_and_exposure_accounting(self) -> None:
        win_21 = self._suite_b["win_21"]
        win_336 = self._suite_b["win_336"]
        cut_rows = self._suite_b["cut_rows"]
        self.assertEqual(len(cut_rows), 672)
        self.assertEqual(win_21["row_count"], 21)
        self.assertEqual(win_336["row_count"], 336)
        self.assertTrue(
            self._suite_b["summary"]["windows"]["short_equals_intersection_with_long"]
        )

        # Verify strict earlier-cut action -> echo joins across all 672 training cuts
        nonzero_echoes = 0
        for r in cut_rows:
            self.assertEqual(r["outer_close"], 0)
            if r["action_echo_id"] > 0:
                nonzero_echoes += 1
                self.assertIsNotNone(r["echo_parent_cut"])
                self.assertLess(r["echo_parent_cut"], r["cut"])
                self.assertEqual(r["echo_parent_cut"], r["cut"] - 1)
            else:
                self.assertIsNone(r["echo_parent_cut"])
                self.assertEqual(r["step_idx"], 0)
        self.assertEqual(nonzero_echoes, 32 * 20)

        # Verify mid-episode slice [0, 10) detects end-censoring while preserving full-trace child ref
        win_10 = slice_cut_window(cut_rows, 0, 10)
        self.assertEqual(win_10["row_count"], 10)
        self.assertEqual(win_10["window_end_censored_action_count"], 1)
        self.assertEqual(win_10["window_end_censored_row_keys"], ["cut_0009"])
        self.assertEqual(win_10["rows"][-1]["echo_child_cut"], 10)
        self.assertFalse(win_10["rows"][-1]["echo_child_in_window"])

        # Exposure accounting separates changed_by_carriage vs selected_motor != removed_motor
        exp = self._suite_b["exposures"]
        self.assertEqual(exp["0"]["accepted_cuts"], 0)
        self.assertEqual(exp["16"]["accepted_cuts"], 336)
        self.assertEqual(exp["16"]["changed_by_carriage_step_cuts"], 317)
        self.assertEqual(exp["16"]["motor_choice_changed_cuts"], 170)
        self.assertEqual(exp["16"]["outer_close_nonzero_requests"], 0)
        self.assertEqual(exp["32"]["accepted_cuts"], 672)
        self.assertEqual(exp["32"]["changed_by_carriage_step_cuts"], 637)
        self.assertEqual(exp["32"]["motor_choice_changed_cuts"], 341)
        self.assertEqual(exp["32"]["outer_close_nonzero_requests"], 0)

    def test_suite_c_disjoint_starts_prefix_replay_and_all_18_probes(self) -> None:
        self.assertEqual(self._suite_c["training_start_ys"], [3, 6, 9])
        self.assertEqual(self._suite_c["held_out_start_ys"], list(HELD_OUT_START_YS))
        self.assertTrue(
            set(self._suite_c["training_start_ys"]).isdisjoint(HELD_OUT_START_YS)
        )
        self.assertTrue(self._suite_c["start_sets_strictly_disjoint"])
        self.assertTrue(self._suite_c["all_prefix_replays_byte_identical"])

        probes = self._suite_c["probe_runs"]
        self.assertEqual(len(probes), 18)
        seen_keys = set()
        for r in probes:
            key = (r["exposure_episodes"], r["start_y"], r["init_vy"])
            self.assertNotIn(key, seen_keys)
            seen_keys.add(key)
            self.assertEqual(r["prefix_cuts"], r["exposure_episodes"] * 21)
            self.assertEqual(r["replay_verified_frames"], r["prefix_cuts"])
            self.assertEqual(r["replay_mismatch_count"], 0)
            self.assertEqual(r["probe_cuts"], 21)
            self.assertGreater(r["eligible_approaches"], 0)
            self.assertFalse(r["censored"])
            self.assertEqual(r["outer_close_nonzero_requests"], 0)

        self.assertEqual(
            len(seen_keys),
            len(TRAINING_EXPOSURES) * len(HELD_OUT_START_YS) * len(HELD_OUT_VYS),
        )

        pooled = self._suite_c["pooled_by_exposure"]
        self.assertEqual(pooled["0"]["hits"], 3)
        self.assertEqual(pooled["0"]["eligible_approaches"], 6)
        self.assertEqual(pooled["0"]["pooled_hit_fraction"], "1/2")
        self.assertEqual(pooled["16"]["hits"], 6)
        self.assertEqual(pooled["16"]["eligible_approaches"], 6)
        self.assertEqual(pooled["16"]["pooled_hit_fraction"], "1")
        self.assertEqual(pooled["32"]["hits"], 6)
        self.assertEqual(pooled["32"]["eligible_approaches"], 6)
        self.assertEqual(pooled["32"]["pooled_hit_fraction"], "1")

        cmps = self._suite_c["paired_comparisons"]
        self.assertEqual(cmps["16_vs_0"]["improvements"], 3)
        self.assertEqual(cmps["16_vs_0"]["ties"], 3)
        self.assertEqual(cmps["16_vs_0"]["deteriorations"], 0)
        self.assertEqual(cmps["16_vs_0"]["pooled_fraction_difference"], "1/2")
        self.assertTrue(cmps["16_vs_0"]["positive_cohort_gain"])

        self.assertEqual(cmps["32_vs_0"]["improvements"], 3)
        self.assertEqual(cmps["32_vs_0"]["ties"], 3)
        self.assertEqual(cmps["32_vs_0"]["deteriorations"], 0)
        self.assertEqual(cmps["32_vs_0"]["pooled_fraction_difference"], "1/2")
        self.assertTrue(cmps["32_vs_0"]["positive_cohort_gain"])

        self.assertEqual(cmps["32_vs_16"]["improvements"], 0)
        self.assertEqual(cmps["32_vs_16"]["ties"], 6)
        self.assertEqual(cmps["32_vs_16"]["deteriorations"], 0)
        self.assertEqual(cmps["32_vs_16"]["pooled_fraction_difference"], "0")
        self.assertFalse(cmps["32_vs_16"]["positive_cohort_gain"])

        self.assertEqual(self._suite_c["held_out_starts_per_exposure"], 6)
        self.assertEqual(self._suite_c["exposure_arm_count"], 3)

        mp = self._suite_c["missing_premise_boundaries"]
        for key in (
            "incremental_gain_32_vs_16",
            "corrupted_memory_intervention",
            "direct_checkpoint_serialization",
            "age_capacity_and_density_pruning",
            "internal_structural_growth_and_outer_closure",
        ):
            self.assertIn(key, mp)
            self.assertEqual(mp[key]["disposition"], "missing_premise")

    def test_suite_d_figures_exist_and_render_deterministically(self) -> None:
        figs_second = render_figures_from_saved_artifacts(self._artifacts_dir)
        for key in (
            "two_windows_svg",
            "two_windows_png",
            "heldout_lineage_svg",
            "heldout_lineage_png",
        ):
            p1 = self._figs_first[key]
            p2 = figs_second[key]
            self.assertTrue(p1.is_file())
            self.assertGreater(p1.stat().st_size, 1024)
            self.assertEqual(_sha256_file(p1), _sha256_file(p2))

        svg1_txt = self._figs_first["two_windows_svg"].read_text(encoding="utf-8")
        self.assertIn("win_len", svg1_txt)
        self.assertIn("[0, 21)", svg1_txt)
        self.assertIn("[0, 336)", svg1_txt)

        svg2_txt = self._figs_first["heldout_lineage_svg"].read_text(encoding="utf-8")
        self.assertIn("missing_premise", svg2_txt)
        self.assertIn("16 vs 0", svg2_txt)
        self.assertIn("E = 0 (untrained: 3/6 = 1/2)", svg2_txt)
        self.assertIn("E = 16 (336 cuts: 6/6 = 1)", svg2_txt)
        self.assertIn("E = 32 (672 cuts: 6/6 = 1)", svg2_txt)

    def test_suite_d_dynamic_legend_recomputes_on_mutated_probe_row(self) -> None:
        with tempfile.TemporaryDirectory(prefix="aod_r08_net_fig_mut_") as td:
            mut_dir = Path(td) / "artifacts"
            shutil.copytree(self._artifacts_dir, mut_dir)

            probes_csv = mut_dir / "heldout_18_probes.csv"
            with probes_csv.open(encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                fieldnames = list(reader.fieldnames or [])
                probe_rows = list(reader)

            self.assertEqual(
                format_heldout_exposure_legends(probe_rows),
                [
                    "E = 0 (untrained: 3/6 = 1/2)",
                    "E = 16 (336 cuts: 6/6 = 1)",
                    "E = 32 (672 cuts: 6/6 = 1)",
                ],
            )

            flipped = False
            for r in probe_rows:
                if int(r["exposure_episodes"]) == 0 and int(r["hits"]) == 1:
                    r["hits"] = "0"
                    r["hit_fraction"] = "0"
                    flipped = True
                    break
            self.assertTrue(flipped, "expected at least one E=0 row with hits=1")

            mut_calc = compute_heldout_legend_and_scores(probe_rows)
            self.assertEqual(
                mut_calc["legend_by_exposure"]["0"],
                "E = 0 (untrained: 2/6 = 1/3)",
            )
            self.assertIn("2/6 = 1/3", format_heldout_exposure_legends(probe_rows)[0])
            self.assertEqual(
                mut_calc["paired_comparisons"]["16_vs_0"]["pooled_fraction_difference"],
                "2/3",
            )

            # Verify lookup_hit synonym key is also accepted by the helper
            lookup_key_rows = [
                {
                    "exposure_episodes": r["exposure_episodes"],
                    "start_y": r["start_y"],
                    "init_vy": r["init_vy"],
                    "lookup_hit": r["hits"],
                    "eligible_approaches": r["eligible_approaches"],
                }
                for r in probe_rows
            ]
            self.assertEqual(
                format_heldout_exposure_legends(lookup_key_rows)[0],
                "E = 0 (untrained: 2/6 = 1/3)",
            )

            with probes_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(probe_rows)

            mut_figs = render_figures_from_saved_artifacts(mut_dir)
            mut_svg_txt = mut_figs["heldout_lineage_svg"].read_text(encoding="utf-8")
            self.assertIn("E = 0 (untrained: 2/6 = 1/3)", mut_svg_txt)
            self.assertIn("2/6 = 1/3", mut_svg_txt)
            self.assertNotIn("3/6 = 1/2", mut_svg_txt)
            self.assertIn("16 vs 0: +2/3", mut_svg_txt)

            self.assertNotEqual(
                _sha256_file(mut_figs["heldout_lineage_svg"]),
                _sha256_file(self._figs_first["heldout_lineage_svg"]),
            )
            self.assertNotEqual(
                _sha256_file(mut_figs["heldout_lineage_png"]),
                _sha256_file(self._figs_first["heldout_lineage_png"]),
            )

    def test_delivery_builder_script_executes_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="aod_r08_net_deliv_") as td:
            deliv_root = Path(td)
            art_dir = deliv_root / "artifacts"
            shutil.copytree(self._artifacts_dir, art_dir)
            (art_dir / "pristine_bounce_baseline.json").write_text(
                '{"changed_cuts": 317, "cuts": 336, "episodes": 16, "intercepts": 15, "plant": "bounce"}\n',
                encoding="utf-8",
            )
            for stub in (
                "pristine_pytest_baseline.txt",
                "r04_net_master_summary.json",
                "r04_bounce_learning_stdout.json",
                "pytest_normal_B.txt",
                "pytest_optimized_OB.txt",
            ):
                p = art_dir / stub
                if not p.exists():
                    p.write_text("stub\n", encoding="utf-8")

            script = REPO_ROOT / "scripts" / "build_r04_net_delivery.py"

            # 1. Fail-closed rejection when stage2_dn02_kernel binary is missing
            env_missing = dict(os.environ)
            env_missing["AOD_KERNEL_BIN"] = str(deliv_root / "missing_stage2_dn02_kernel")
            res_missing = subprocess.run(
                [sys.executable, "-B", str(script), "--delivery-dir", str(deliv_root)],
                cwd=str(REPO_ROOT),
                env=env_missing,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res_missing.returncode, 0)
            self.assertIn("missing required stage2_dn02_kernel", res_missing.stderr)

            # 2. Fail-closed rejection if 127,201-byte DN02 training stream is passed as kernel binary
            env_non_elf = dict(os.environ)
            env_non_elf["AOD_KERNEL_BIN"] = str(art_dir / "train32_sidecar_on.dn02.bin")
            res_non_elf = subprocess.run(
                [sys.executable, "-B", str(script), "--delivery-dir", str(deliv_root)],
                cwd=str(REPO_ROOT),
                env=env_non_elf,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res_non_elf.returncode, 0)
            self.assertIn("not an ELF executable", res_non_elf.stderr)

            # 3. Valid ELF64 binary binding (compile to /tmp/stage2_dn02_kernel_r08_final if needed)
            env_kernel = os.environ.get("AOD_KERNEL_BIN", "").strip()
            target_kernel = REPO_ROOT / "target" / "stage2_dn02_kernel"
            if env_kernel and Path(env_kernel).is_file():
                kernel_bin = Path(env_kernel).resolve()
            elif target_kernel.is_file():
                kernel_bin = target_kernel.resolve()
            elif os.environ.get("AOD_DEC_BIN"):
                tmp_kernel = Path("/tmp/stage2_dn02_kernel_r08_final")
                if not tmp_kernel.is_file():
                    aod_root = _resolve_aod_dec_root()
                    subprocess.run(
                        [str(STAGE2_BUILD_SCRIPT), str(aod_root), str(tmp_kernel)],
                        check=True,
                    )
                kernel_bin = tmp_kernel.resolve()
            else:
                kernel_bin = ensure_stage2_kernel_bin().resolve()

            env_valid = dict(os.environ)
            env_valid["AOD_KERNEL_BIN"] = str(kernel_bin)
            res = subprocess.run(
                [sys.executable, "-B", str(script), "--delivery-dir", str(deliv_root)],
                cwd=str(REPO_ROOT),
                env=env_valid,
                capture_output=True,
                text=True,
                check=True,
            )
            out = json.loads(res.stdout)
            self.assertEqual(out["status"], "PASS")
            envelope = json.loads(
                (deliv_root / "delivery.json").read_text(encoding="utf-8")
            )
            self.assertEqual(envelope["record_kind"], "component_return")
            self.assertEqual(envelope["run_group"], "R08.NET")
            self.assertTrue(
                all(c["acceptance_id"] == "NET" for c in envelope["claims"])
            )
            self.assertTrue(
                all(c["workflow_stage"] == "executed" for c in envelope["claims"])
            )
            for art in envelope["artifacts"]:
                art_path = (deliv_root / art["path"]).resolve(strict=True)
                self.assertTrue(art_path.is_file())
                self.assertTrue(art_path.is_relative_to(deliv_root.resolve()))
                self.assertEqual(_sha256_file(art_path), art["sha256"])
                self.assertEqual(art_path.stat().st_size, art["bytes"])
            self.assertTrue((art_dir / "wt_r04_net.patch").is_file())

            identities = json.loads(
                (art_dir / "toolchain_and_source_identities.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                identities["repositories"]["aod"]["commit"],
                "f16ab2b957bb45ad4f162ddfa889a8df19b46641",
            )
            self.assertEqual(
                identities["repositories"]["aod"]["tree"],
                "d03b495035d1f99eef96b9b47b92034b1f59a272",
            )
            self.assertEqual(
                identities["toolchain_binaries"]["dec_compiler"]["sha256"],
                "07aaa1b219ed502cd44749df47a0cda37d50474988f07063a5914ee62b9d4b4d",
            )
            self.assertEqual(
                identities["toolchain_binaries"]["dec_compiler"]["bytes"],
                515980,
            )
            self.assertIn("compiler_comparison", identities)
            self.assertEqual(len(identities["compiler_comparison"]), 2)
            self.assertIn("stage2_dn02_kernel", identities["toolchain_binaries"])
            self.assertNotIn(
                "stage2_dn02_kernel_baseline", identities["toolchain_binaries"]
            )
            k_meta = identities["toolchain_binaries"]["stage2_dn02_kernel"]
            self.assertEqual(k_meta["bytes"], 87679)
            self.assertNotEqual(k_meta["bytes"], 127201)
            self.assertEqual(Path(k_meta["path"]).read_bytes()[:4], b"\x7fELF")
            self.assertEqual(k_meta["elf_magic_hex"], "7f454c46")
            self.assertEqual(
                k_meta["sha256"],
                "29660a679e61894bff1c8a5aee372053f5f1a41b915339d23f7f18d3750d3a77",
            )
            self.assertEqual(k_meta["sha256"], _sha256_file(kernel_bin))

            self.assertIn("training_stream_capture", identities)
            ts_meta = identities["training_stream_capture"]
            self.assertEqual(ts_meta["bytes"], 127201)
            self.assertEqual(
                ts_meta["sha256"],
                _sha256_file(art_dir / "train32_sidecar_on.dn02.bin"),
            )
            self.assertNotEqual(k_meta["sha256"], ts_meta["sha256"])


if __name__ == "__main__":
    unittest.main()
