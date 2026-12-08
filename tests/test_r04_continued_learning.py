"""R04/R08 NET verification suite: protocol hashes, non-raising rejection_control,
closed-loop passivity, nested windows [0, 21) <= [0, 336), prefix replay fidelity,
start-set disjointness across 6 held-out starts per exposure (18 total probe episodes
over E in {0, 16, 32}), row-derived figure legend recomputation under row mutation,
and fail-closed ELF64 binary vs training-stream provenance binding.
"""

from __future__ import annotations

import ast
import csv
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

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
    collect_environment_metadata,
    compute_heldout_legend_and_scores,
    decode_dn02_payload,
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
from aodnet.packed import (
    pack_dn02_boundary,
    pack_dn02_init,
    pack_dn02_shutdown,
    pack_trit_word64,
    pack_trits,
)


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

            # 3. Valid ELF64 binary binding (compile inside temporary deliv_root if needed)
            env_kernel = os.environ.get("AOD_KERNEL_BIN", "").strip()
            target_kernel = REPO_ROOT / "target" / "stage2_dn02_kernel"
            if env_kernel and Path(env_kernel).is_file():
                kernel_bin = Path(env_kernel).resolve()
            elif target_kernel.is_file():
                kernel_bin = target_kernel.resolve()
            elif os.environ.get("AOD_DEC_BIN"):
                tmp_kernel_dir = deliv_root / "_tmp_kernel_bin"
                tmp_kernel_dir.mkdir(parents=True, exist_ok=True)
                tmp_kernel = tmp_kernel_dir / "stage2_dn02_kernel"
                aod_root = _resolve_aod_dec_root()
                subprocess.run(
                    [str(STAGE2_BUILD_SCRIPT), str(aod_root), str(tmp_kernel)],
                    check=True,
                )
                kernel_bin = tmp_kernel.resolve()
            else:
                kernel_bin = ensure_stage2_kernel_bin().resolve()

            out_deliv = deliv_root / "out"
            out_art_dir = out_deliv / "artifacts"
            shutil.copytree(art_dir, out_art_dir)

            env_valid = dict(os.environ)
            env_valid["AOD_KERNEL_BIN"] = str(kernel_bin)
            res = subprocess.run(
                [sys.executable, "-B", str(script), "--delivery-dir", str(out_deliv)],
                cwd=str(REPO_ROOT),
                env=env_valid,
                capture_output=True,
                text=True,
                check=True,
            )
            out = json.loads(res.stdout)
            self.assertEqual(out["status"], "PASS")
            delivery_raw = (out_deliv / "delivery.json").read_text(encoding="utf-8")
            self.assertNotIn("/tmp/", delivery_raw)
            envelope = json.loads(delivery_raw)
            self.assertEqual(envelope["record_kind"], "component_return")
            self.assertEqual(envelope["run_group"], "R08.NET")
            self.assertEqual(
                envelope["runs"][2]["argv"],
                [
                    "python3",
                    "-B",
                    "-m",
                    "aodnet.experiments.r04_bounce_learning",
                    "--artifacts-dir",
                    "<delivery_dir>/artifacts",
                    "--protocol-fixture",
                    "<delivery_dir>/artifacts/net_protocol_cases.fixture.json",
                ],
            )
            self.assertTrue(all(r["cwd"] == "." for r in envelope["runs"]))
            self.assertTrue(
                all(c["acceptance_id"] == "NET" for c in envelope["claims"])
            )
            self.assertTrue(
                all(c["workflow_stage"] == "executed" for c in envelope["claims"])
            )
            for art in envelope["artifacts"]:
                art_path = (out_deliv / art["path"]).resolve(strict=True)
                self.assertTrue(art_path.is_file())
                self.assertTrue(art_path.is_relative_to(out_deliv.resolve()))
                self.assertEqual(_sha256_file(art_path), art["sha256"])
                self.assertEqual(art_path.stat().st_size, art["bytes"])

            patch_file = out_art_dir / "wt_r04_net.patch"
            self.assertTrue(patch_file.is_file())
            patch_txt = patch_file.read_text(encoding="utf-8")
            self.assertIn("aodnet/experiments/r04_bounce_learning.py", patch_txt)
            self.assertIn("scripts/build_r04_net_delivery.py", patch_txt)

            # Verify wt_r04_net.patch applies cleanly to git archive 76b18dcedaa372ddfb94f0b28beb2a0220fd5d0b
            dev_base = "76b18dcedaa372ddfb94f0b28beb2a0220fd5d0b"
            base_tar = deliv_root / "dev_base.tar"
            base_tree = deliv_root / "dev_base_tree"
            base_tree.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(REPO_ROOT),
                    "archive",
                    "--format=tar",
                    "-o",
                    str(base_tar),
                    dev_base,
                ],
                check=True,
            )
            subprocess.run(
                ["tar", "-xf", str(base_tar), "-C", str(base_tree)],
                check=True,
            )
            subprocess.run(
                ["git", "apply", "--check", str(patch_file)],
                cwd=str(base_tree),
                check=True,
            )

            for forbidden in ("/" + "home/", "jet" + "ski", "/" + "opt/pyenv"):
                self.assertNotIn(forbidden, patch_txt)
                self.assertNotIn(forbidden, delivery_raw)

            try:
                resolved_aod_root: Path | None = _resolve_aod_dec_root()
            except RuntimeError:
                resolved_aod_root = None
            aod_dec_checkout = REPO_ROOT.parent / "aod-dec"

            def _read_git_blob_or_file(
                repo_dir: Path, commit_sha: str, rel_path: str, prefer_worktree: bool
            ) -> list[str] | None:
                if prefer_worktree and (repo_dir / rel_path).is_file():
                    return (repo_dir / rel_path).read_text(encoding="utf-8").splitlines()
                show_proc = subprocess.run(
                    ["git", "-C", str(repo_dir), "show", f"{commit_sha}:{rel_path}"],
                    capture_output=True,
                    text=True,
                )
                if show_proc.returncode == 0:
                    return show_proc.stdout.splitlines()
                if (repo_dir / rel_path).is_file():
                    return (repo_dir / rel_path).read_text(encoding="utf-8").splitlines()
                return None

            # Verify 1 <= lo <= hi <= len(file_lines) on EVERY #L<lo>-L<hi> anchor across ALL sources
            checked_source_line_anchors = 0
            for src in envelope["sources"]:
                src_id = src["id"]
                src_repo = src["repository"]
                src_commit = src["commit"]
                for anchor in src["anchors"]:
                    if "::" in anchor and "#L" not in anchor:
                        rel_p, sym = anchor.split("::", 1)
                        if src_repo == "rpoyau/aod" and resolved_aod_root is not None:
                            sym_lines = _read_git_blob_or_file(
                                resolved_aod_root, src_commit, rel_p, prefer_worktree=True
                            )
                            self.assertIsNotNone(sym_lines, anchor)
                            assert sym_lines is not None
                            self.assertIn(f"dec {sym}(", "\n".join(sym_lines), anchor)
                        continue

                    m = re.fullmatch(r"([^#]+)#L(\d+)-L(\d+)", anchor)
                    self.assertIsNotNone(m, f"unexpected anchor format in {src_id}: {anchor}")
                    assert m is not None
                    rel_p, lo, hi = m.group(1), int(m.group(2)), int(m.group(3))
                    self.assertGreaterEqual(lo, 1, anchor)
                    self.assertLessEqual(lo, hi, anchor)

                    file_lines: list[str] | None = None
                    if src_repo == "rpoyau/aod-net":
                        file_lines = _read_git_blob_or_file(
                            REPO_ROOT,
                            src_commit,
                            rel_p,
                            prefer_worktree=(src_id == "src.aod_net_pr7"),
                        )
                        self.assertIsNotNone(
                            file_lines, f"missing aod-net file for {src_id} anchor {anchor}"
                        )
                    elif src_repo == "rpoyau/aod" and resolved_aod_root is not None:
                        file_lines = _read_git_blob_or_file(
                            resolved_aod_root,
                            src_commit,
                            rel_p,
                            prefer_worktree=(src_id == "src.aod"),
                        )
                        self.assertIsNotNone(
                            file_lines, f"missing aod file for {src_id} anchor {anchor}"
                        )
                    elif src_repo == "rpoyau/aod-dec" and aod_dec_checkout.is_dir():
                        file_lines = _read_git_blob_or_file(
                            aod_dec_checkout, src_commit, rel_p, prefer_worktree=False
                        )

                    if file_lines is not None:
                        self.assertLessEqual(
                            hi,
                            len(file_lines),
                            f"source {src_id} anchor {anchor} exceeds {len(file_lines)} lines",
                        )
                        checked_source_line_anchors += 1
            self.assertGreaterEqual(checked_source_line_anchors, 10)

            # Verify 1 <= lo <= hi <= len(file_lines) on EVERY #L<lo>-L<hi> anchor across ALL claims[*].direct_premises
            checked_premise_line_anchors = 0
            for claim in envelope["claims"]:
                for premise in claim["direct_premises"]:
                    for pm in re.finditer(r"([A-Za-z0-9_./-]+)#L(\d+)-L(\d+)", premise):
                        rel_p, lo, hi = pm.group(1), int(pm.group(2)), int(pm.group(3))
                        self.assertGreaterEqual(lo, 1, premise)
                        self.assertLessEqual(lo, hi, premise)
                        premise_lines: list[str] | None = None
                        if (REPO_ROOT / rel_p).is_file():
                            premise_lines = (
                                (REPO_ROOT / rel_p).read_text(encoding="utf-8").splitlines()
                            )
                        elif (
                            resolved_aod_root is not None
                            and (resolved_aod_root / rel_p).is_file()
                        ):
                            premise_lines = (
                                (resolved_aod_root / rel_p)
                                .read_text(encoding="utf-8")
                                .splitlines()
                            )
                        elif resolved_aod_root is not None:
                            self.fail(
                                f"unresolvable direct_premise anchor {rel_p} in {claim['id']}: {premise}"
                            )
                        if premise_lines is not None:
                            self.assertLessEqual(
                                hi,
                                len(premise_lines),
                                f"claim {claim['id']} premise {rel_p}#L{lo}-L{hi} exceeds {len(premise_lines)} lines",
                            )
                            checked_premise_line_anchors += 1
            self.assertGreaterEqual(checked_premise_line_anchors, 8)

            identities_raw = (
                out_art_dir / "toolchain_and_source_identities.json"
            ).read_text(encoding="utf-8")
            self.assertNotIn("/tmp/", identities_raw)
            identities = json.loads(identities_raw)
            self.assertEqual(
                identities["repositories"]["aod"]["commit"],
                "479e166fd71b8ec99a6ed56e9eda146e38c4aff9",
            )
            self.assertEqual(
                identities["repositories"]["aod"]["tree"],
                "411dadec9bd3ff73bea19f9753fec061811eefbc",
            )
            self.assertEqual(
                identities["schema"], "aod.r08.net.toolchain_and_source_identities.v3"
            )
            dec_meta = identities["toolchain_binaries"]["dec_compiler"]
            dec_env = [
                os.environ.get(v, "").strip()
                for v in ("AOD_DEC_BIN", "AOD_STAGE2_BIN")
                if os.environ.get(v, "").strip()
            ]
            if dec_env:
                # An explicitly supplied compiler must be measured from the real file bytes
                self.assertIs(dec_meta["measured"], True)
                self.assertEqual(dec_meta["sha256"], _sha256_file(Path(dec_env[0])))
                self.assertEqual(dec_meta["bytes"], Path(dec_env[0]).stat().st_size)
                self.assertEqual(Path(dec_env[0]).read_bytes()[:4], b"\x7fELF")
                self.assertEqual(dec_meta["elf_magic_hex"], "7f454c46")
                self.assertEqual(
                    dec_meta["sha256"],
                    "268de41faa84dbf41fba674755f5337835da0ca0eb66963b2a0c8942ccc274f0",
                )
                self.assertEqual(dec_meta["bytes"], 534657)
                self.assertNotIn("/tmp/", dec_meta["measured_path"])
            elif dec_meta["measured"] is False:
                self.assertNotIn("sha256", dec_meta)
                self.assertNotIn("bytes", dec_meta)
                self.assertEqual(dec_meta["source"], "COMPATIBILITY.json")
                self.assertEqual(
                    dec_meta["expected_sha256"],
                    "268de41faa84dbf41fba674755f5337835da0ca0eb66963b2a0c8942ccc274f0",
                )
            self.assertIs(
                identities["compiler_comparison"][1]["dec_stage2_measured"],
                dec_meta["measured"],
            )
            seed_meta_obj = identities["toolchain_binaries"]["seed"]
            if seed_meta_obj["measured"] is False:
                self.assertNotIn("sha256", seed_meta_obj)
                self.assertNotIn("bytes", seed_meta_obj)
                self.assertEqual(seed_meta_obj["source"], "COMPATIBILITY.json")
            else:
                self.assertIs(seed_meta_obj["measured"], True)
                self.assertEqual(seed_meta_obj["bytes"], 398396)
            self.assertIn("compiler_comparison", identities)
            self.assertEqual(len(identities["compiler_comparison"]), 2)
            self.assertIn("stage2_dn02_kernel", identities["toolchain_binaries"])
            self.assertNotIn(
                "stage2_dn02_kernel_baseline", identities["toolchain_binaries"]
            )
            k_meta = identities["toolchain_binaries"]["stage2_dn02_kernel"]
            self.assertEqual(k_meta["bytes"], 87679)
            self.assertNotEqual(k_meta["bytes"], 127201)
            self.assertEqual(kernel_bin.read_bytes()[:4], b"\x7fELF")
            self.assertNotIn("/tmp/", k_meta["path"])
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
                _sha256_file(out_art_dir / "train32_sidecar_on.dn02.bin"),
            )
            self.assertNotEqual(k_meta["sha256"], ts_meta["sha256"])

    def test_decode_dn02_payload_stateless_wire_bounds(self) -> None:
        # Valid baseline frames
        valid_init = decode_dn02_payload(pack_dn02_init(**bounce.BOUNCE_INIT_SPEC))
        self.assertEqual(valid_init["dn02_kind"], 0)
        self.assertEqual(valid_init["motor_count"], 3)

        valid_req = decode_dn02_payload(
            pack_dn02_boundary([(0, -1, 3, 1, 2, (1, 2))], [True, False, True])
        )
        self.assertEqual(valid_req["dn02_kind"], 1)
        self.assertEqual(valid_req["pulses"][0]["lag"], "1/2")

        valid_shut = decode_dn02_payload(pack_dn02_shutdown())
        self.assertEqual(valid_shut["dn02_kind"], 255)

        # kind=0 bounds: mc=0, c3=0, wl=0, max_rel=0
        for label, init_tuple in (
            ("mc=0", (0, 3, 2, 32)),
            ("c3=0", (3, 0, 2, 32)),
            ("wl=0", (3, 3, 0, 32)),
            ("max_rel=0", (3, 3, 2, 0)),
        ):
            raw_init = struct.pack("<4sBBHHHHH", b"DN02", 0, 1, *init_tuple, 0)
            with self.subTest(bound=label), self.assertRaises(ValueError):
                decode_dn02_payload(raw_init)

        # Helper to craft raw kind=1 boundary frames bypassing client-side pack_dn02_boundary validation
        def _craft_kind1(
            *,
            pulses: list[tuple[int, int, int, int, int, int, int]],
            adm_count: int = 3,
            echo_id: int = 0,
            ret_trav: int = 0,
            oc_lane: int = 0,
        ) -> bytes:
            out = bytearray()
            out += struct.pack(
                "<4sBBHH", b"DN02", 1, oc_lane, len(pulses), adm_count
            )
            out += pack_trit_word64(echo_id)
            out += pack_trit_word64(ret_trav)
            out += pack_trits([1] * adm_count)
            for sig_lane, ch, c3, rd, wl, ln, ld in pulses:
                out += bytes([sig_lane]) + (b"\x00" * 7)
                out += pack_trit_word64(ch)
                out += pack_trit_word64(c3)
                out += pack_trit_word64(rd)
                out += pack_trit_word64(wl)
                out += pack_trit_word64(ln)
                out += pack_trit_word64(ld)
            return bytes(out)

        valid_pulse = (1, 0, 3, 1, 2, 1, 2)
        self.assertEqual(
            decode_dn02_payload(_craft_kind1(pulses=[valid_pulse]))["dn02_kind"], 1
        )

        # kind=1 header bounds: echo_id=-1, ret_trav=-1, p_cnt=4097, a_cnt=4097
        with self.subTest(bound="echo_id=-1"), self.assertRaises(ValueError):
            decode_dn02_payload(_craft_kind1(pulses=[valid_pulse], echo_id=-1))

        with self.subTest(bound="ret_trav=-1"), self.assertRaises(ValueError):
            decode_dn02_payload(_craft_kind1(pulses=[valid_pulse], ret_trav=-1))

        with self.subTest(bound="p_cnt=4097"), self.assertRaises(ValueError):
            decode_dn02_payload(_craft_kind1(pulses=[valid_pulse] * 4097, adm_count=3))

        with self.subTest(bound="a_cnt=4097"), self.assertRaises(ValueError):
            decode_dn02_payload(_craft_kind1(pulses=[valid_pulse], adm_count=4097))

        # kind=1 pulse bounds: ch=-1, pulse c3=0, rd=-1, pulse wl=-1, lag=2/1, lag=-3/2
        for label, bad_pulse in (
            ("ch=-1", (1, -1, 3, 1, 2, 1, 2)),
            ("pulse_c3=0", (1, 0, 0, 1, 2, 1, 2)),
            ("pulse_c3=-1", (1, 0, -1, 1, 2, 1, 2)),
            ("rd=-1", (1, 0, 3, -1, 2, 1, 2)),
            ("pulse_wl=-1", (1, 0, 3, 1, -1, 1, 2)),
            ("lag=2/1", (1, 0, 3, 1, 2, 2, 1)),
            ("lag=-3/2", (1, 0, 3, 1, 2, -3, 2)),
        ):
            with self.subTest(bound=label), self.assertRaises(ValueError):
                decode_dn02_payload(_craft_kind1(pulses=[bad_pulse]))

        # kind=2 motor reply bounds
        def _craft_kind2(
            *,
            cut: int = 0,
            action_id: int = 1,
            command_u: int = 1,
            sel: int = 0,
            rem: int = 0,
            res_m: int = 0,
            c_num: int = 1,
            c_den: int = 2,
            s_num: int = 0,
            s_den: int = 1,
            op_sources: list[int] | None = None,
        ) -> bytes:
            ops = [0] if op_sources is None else op_sources
            out = bytearray(
                struct.pack("<4sBBBBH", b"DN02", 2, 1, 0, 1, len(ops))
            )
            for w in (
                cut,
                action_id,
                command_u,
                sel,
                rem,
                res_m,
                c_num,
                c_den,
                s_num,
                s_den,
            ):
                out += pack_trit_word64(w)
            for s in ops:
                out += pack_trit_word64(s)
            return bytes(out)

        self.assertEqual(decode_dn02_payload(_craft_kind2())["dn02_kind"], 2)
        for label, kw in (
            ("kind2_cut=-1", {"cut": -1}),
            ("kind2_action_id=-1", {"action_id": -1}),
            ("kind2_command_u=-1", {"command_u": -1}),
            ("kind2_selected_motor=-2", {"sel": -2}),
            ("kind2_negative_shed_excess", {"s_num": -1, "s_den": 2}),
            ("kind2_negative_op_source", {"op_sources": [-1]}),
        ):
            with self.subTest(bound=label), self.assertRaises(ValueError):
                decode_dn02_payload(_craft_kind2(**kw))

    def test_panel_a_closure_span_label_clears_left_y_spine_and_portable_env_meta(self) -> None:
        svg_txt = self._figs_first["two_windows_svg"].read_text(encoding="utf-8")
        m = re.search(
            r'transform="translate\(([0-9.]+)\s+([0-9.]+)\)">\(2-cut closure span\)</text>',
            svg_txt,
        )
        self.assertIsNotNone(m, "missing (2-cut closure span) label in Panel A SVG")
        assert m is not None
        x_pt = float(m.group(1))
        # Left y-axis spine is at 0.075 * 12.6 * 72 = 68.04 pt; require crisp clearance right of spine
        self.assertGreater(x_pt, 73.0)
        self.assertLess(x_pt, 140.0)

        env_meta_raw = json.dumps(collect_environment_metadata(), sort_keys=True)
        self.assertNotIn("/tmp/", env_meta_raw)

    def test_bounce_no_bare_assert_and_optimized_cli_invariant(self) -> None:
        bounce_src = (REPO_ROOT / "aodnet" / "games" / "bounce.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(bounce_src)
        assert_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(
            assert_nodes,
            [],
            "aodnet/games/bounce.py must not contain bare assert statements bypassed by python3 -O",
        )

        valid_summary = {
            "changed_cuts": 317,
            "cuts": 336,
            "episodes": 16,
            "intercepts": 15,
            "plant": "bounce",
        }
        self.assertEqual(bounce.verify_baseline_summary(valid_summary), valid_summary)
        with self.assertRaises(RuntimeError):
            bounce.verify_baseline_summary({**valid_summary, "intercepts": 13})
        with self.assertRaises(RuntimeError):
            bounce.verify_baseline_summary({**valid_summary, "changed_cuts": 0})

        proc_opt = subprocess.run(
            [sys.executable, "-B", "-O", "-m", "aodnet.games.bounce"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(
            proc_opt.stdout,
            '{"changed_cuts": 317, "cuts": 336, "episodes": 16, "intercepts": 15, "plant": "bounce"}\n',
        )

    def test_detached_patch_multi_commit_origin_dev_and_single_parent_fallback(self) -> None:
        from scripts.build_r04_net_delivery import _generate_detached_patch

        git_env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
        with tempfile.TemporaryDirectory(prefix="aod_r08_patch_test_") as td:
            repo = Path(td) / "repo"
            repo.mkdir()
            subprocess.run(["git", "-C", str(repo), "init", "-b", "dev"], check=True)
            (repo / "base.txt").write_text("base\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "base.txt"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-m", "base"],
                env=git_env,
                check=True,
            )

            # Fallback to HEAD~1 when no feature branch diverges from dev yet after 1 commit on non-dev repo
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-b", "feature"], check=True
            )
            (repo / "c1.txt").write_text("commit 1\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "c1.txt"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-m", "c1"],
                env=git_env,
                check=True,
            )
            (repo / "c2.txt").write_text("commit 2\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "c2.txt"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-m", "c2"],
                env=git_env,
                check=True,
            )

            out_patch = Path(td) / "multi.patch"
            touched = _generate_detached_patch(repo, out_patch)
            self.assertEqual(touched, ["c1.txt", "c2.txt"])
            patch_body = out_patch.read_text(encoding="utf-8")
            self.assertIn("c1.txt", patch_body)
            self.assertIn("c2.txt", patch_body)

    def test_delivery_seed_invariance_and_pytest_transcript_normalization(self) -> None:
        from scripts.build_r04_net_delivery import (
            DEFAULT_PROTOCOL_FIXTURE,
            _normalize_pytest_transcript,
            build_delivery,
        )

        self.assertIsNone(DEFAULT_PROTOCOL_FIXTURE)

        opt_prefix = "/".join(["", "opt", "pyenv", "versions", "3.12.16", "lib", "python3.12"])
        home_prefix = "/".join(["", "home", "builder", ".local", "lib", "python3.12"])
        raw_transcript = (
            "============================= test session starts ==============================\n"
            f"platform linux -- Python 3.12.16, pytest-9.2.0 -- {opt_prefix}/bin/python3\n"
            "cachedir: .pytest_cache\n"
            f"rootdir: {REPO_ROOT.resolve()}\n"
            "=============================== warnings summary ===============================\n"
            f"../../../..{opt_prefix}/site-packages/_pytest/config/__init__.py:1508\n"
            f"  {opt_prefix}/site-packages/_pytest/config/__init__.py:1508: PytestConfigWarning: assertions not in test modules or plugins will be ignored\n"
            f"  {home_prefix}/site-packages/_pytest/config/__init__.py:1508: PytestConfigWarning: user install\n"
            "  /usr/lib/python3/dist-packages/_pytest/config/__init__.py:1508: PytestConfigWarning: system install\n"
            "========================= 15 passed, 1 warning in 2.34s ========================\n"
        )
        normalized = _normalize_pytest_transcript(raw_transcript)
        self.assertEqual(_normalize_pytest_transcript(normalized), normalized)
        self.assertNotIn("pyenv", normalized)
        self.assertNotIn("/" + "home/", normalized)
        self.assertNotIn("../../../..", normalized)
        self.assertIn(
            "\n<site-packages>/_pytest/config/__init__.py:1508\n",
            normalized,
        )
        self.assertIn(
            "\n  <site-packages>/_pytest/config/__init__.py:1508: PytestConfigWarning: assertions not in test modules or plugins will be ignored\n",
            normalized,
        )
        self.assertIn(
            "\n  <site-packages>/_pytest/config/__init__.py:1508: PytestConfigWarning: user install\n",
            normalized,
        )
        self.assertIn(
            "\n  <site-packages>/_pytest/config/__init__.py:1508: PytestConfigWarning: system install\n",
            normalized,
        )
        self.assertIn("=== 15 passed, 1 warning ===", normalized)

        env_kernel = os.environ.get("AOD_KERNEL_BIN", "").strip()
        target_kernel = REPO_ROOT / "target" / "stage2_dn02_kernel"
        with tempfile.TemporaryDirectory(prefix="aod_r08_seed_inv_") as td:
            root = Path(td)
            if env_kernel and Path(env_kernel).is_file():
                kernel_bin = Path(env_kernel).resolve()
            elif target_kernel.is_file():
                kernel_bin = target_kernel.resolve()
            elif os.environ.get("AOD_DEC_BIN"):
                tmp_kernel = root / "_kernel" / "stage2_dn02_kernel"
                tmp_kernel.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    [str(STAGE2_BUILD_SCRIPT), str(_resolve_aod_dec_root()), str(tmp_kernel)],
                    check=True,
                )
                kernel_bin = tmp_kernel.resolve()
            else:
                kernel_bin = ensure_stage2_kernel_bin().resolve()

            def _prep_deliv(name: str) -> Path:
                d = root / name
                art = d / "artifacts"
                shutil.copytree(self._artifacts_dir, art)
                (art / "pristine_bounce_baseline.json").write_text(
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
                    p = art / stub
                    if not p.exists():
                        p.write_text("stub\n", encoding="utf-8")
                return d

            deliv_with = _prep_deliv("with_ambient_seed")
            deliv_without = _prep_deliv("without_ambient_seed")
            deliv_bad_seed = _prep_deliv("bad_explicit_seed")

            bad_seed_file = root / "bad_seed.elf"
            bad_seed_file.write_bytes(b"\x7fELF" + b"\x00" * 128)
            with self.assertRaises(RuntimeError):
                build_delivery(
                    delivery_dir=deliv_bad_seed,
                    kernel_bin=kernel_bin,
                    seed_bin=bad_seed_file,
                )

            import scripts.build_r04_net_delivery as builder_mod

            # Pin the default seed candidate to an absent temp path so the receipt is unmeasured
            absent_toolchain = root / "absent_toolchain"
            toolchain_patch = mock.patch.object(builder_mod, "TOOLCHAIN_DIR", absent_toolchain)
            toolchain_patch.start()
            self.addCleanup(toolchain_patch.stop)

            ambient_seed = Path("/" + "tmp") / "dec-seed-linux-x86_64"
            had_existing = ambient_seed.is_file()
            orig_bytes = ambient_seed.read_bytes() if had_existing else None
            try:
                if not had_existing:
                    ambient_seed.write_bytes(b"\x7fELF" + b"\x00" * 64)
                self.assertTrue(ambient_seed.is_file())
                build_delivery(delivery_dir=deliv_with, kernel_bin=kernel_bin)

                ambient_seed.unlink(missing_ok=True)
                self.assertFalse(ambient_seed.exists())
                build_delivery(delivery_dir=deliv_without, kernel_bin=kernel_bin)
            finally:
                if had_existing and orig_bytes is not None:
                    ambient_seed.write_bytes(orig_bytes)
                    ambient_seed.chmod(0o755)
                else:
                    ambient_seed.unlink(missing_ok=True)

            id_with = (
                deliv_with / "artifacts" / "toolchain_and_source_identities.json"
            ).read_bytes()
            id_without = (
                deliv_without / "artifacts" / "toolchain_and_source_identities.json"
            ).read_bytes()
            self.assertEqual(id_with, id_without)

            deliv_json_with = (deliv_with / "delivery.json").read_bytes()
            deliv_json_without = (deliv_without / "delivery.json").read_bytes()
            self.assertEqual(deliv_json_with, deliv_json_without)

            seed_obj = json.loads(id_with.decode("utf-8"))["toolchain_binaries"]["seed"]
            # The ambient /tmp seed is never adopted: without --seed-bin the receipt stays unmeasured
            self.assertEqual(
                set(seed_obj.keys()),
                {
                    "expected_bytes",
                    "expected_elf_magic_hex",
                    "expected_path",
                    "expected_sha256",
                    "measured",
                    "source",
                },
            )
            self.assertIs(seed_obj["measured"], False)
            self.assertNotIn("sha256", seed_obj)
            self.assertNotIn("bytes", seed_obj)
            self.assertEqual(seed_obj["source"], "COMPATIBILITY.json")
            self.assertEqual(seed_obj["expected_path"], "dec-seed-linux-x86_64")
            self.assertEqual(seed_obj["expected_bytes"], 398396)
            self.assertEqual(
                seed_obj["expected_sha256"],
                "24521063f6fb419df52ae6f80c5cd07de86b9658361ef5c4ae344a1849e2a9c4",
            )

            # Absent dec_compiler (no env, no default candidates) yields measured: false, no sha256
            deliv_no_dec = _prep_deliv("without_dec_compiler")
            env_no_dec = {
                k: v
                for k, v in os.environ.items()
                if k not in ("AOD_DEC_BIN", "AOD_STAGE2_BIN")
            }
            with mock.patch.dict(os.environ, env_no_dec, clear=True), mock.patch.object(
                builder_mod, "R08_COMPILER_DIR", root / "absent_r08_compiler"
            ), mock.patch.object(builder_mod, "AOD_ROOT", root / "absent_aod_root"):
                build_delivery(delivery_dir=deliv_no_dec, kernel_bin=kernel_bin)
            id_no_dec = json.loads(
                (deliv_no_dec / "artifacts" / "toolchain_and_source_identities.json").read_text(
                    encoding="utf-8"
                )
            )
            dec_obj = id_no_dec["toolchain_binaries"]["dec_compiler"]
            self.assertIs(dec_obj["measured"], False)
            self.assertNotIn("sha256", dec_obj)
            self.assertNotIn("bytes", dec_obj)
            self.assertNotIn("measured_path", dec_obj)
            self.assertEqual(dec_obj["source"], "COMPATIBILITY.json")
            self.assertIs(id_no_dec["compiler_comparison"][1]["dec_stage2_measured"], False)


class ToolchainReceiptIntegrityTests(unittest.TestCase):
    """Hostile receipt checks that run without the real seed, dec or kernel binaries."""

    def setUp(self) -> None:
        import scripts.build_r04_net_delivery as builder_mod

        self.builder = builder_mod
        self._td = tempfile.TemporaryDirectory(prefix="aod_r08_receipt_")
        self.addCleanup(self._td.cleanup)
        self.root = Path(self._td.name)

    def _receipt(self, **overrides: object) -> dict:
        kwargs: dict = {
            "label": "dec_compiler",
            "explicit": None,
            "default_candidates": [self.root / "absent" / "dec"],
            "expected_path": "aod/_build/bin/dec",
            "expected_bytes": 534657,
            "expected_sha256": "268de41faa84dbf41fba674755f5337835da0ca0eb66963b2a0c8942ccc274f0",
        }
        kwargs.update(overrides)
        return self.builder._toolchain_binary_receipt(**kwargs)

    def test_explicit_nonexistent_dec_bin_fails_closed(self) -> None:
        missing = self.root / "nonexistent" / "dec"
        for var in ("AOD_DEC_BIN", "AOD_STAGE2_BIN"):
            with self.subTest(var=var):
                with self.assertRaisesRegex(RuntimeError, var):
                    self.builder._preflight_explicit_toolchain_paths(env={var: str(missing)})

    def test_explicit_nonexistent_seed_and_aod_root_fail_closed(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "--seed-bin"):
            self.builder._preflight_explicit_toolchain_paths(
                seed_bin=self.root / "nonexistent" / "seed", env={}
            )
        with self.assertRaisesRegex(RuntimeError, "AOD_ROOT"):
            self.builder._preflight_explicit_toolchain_paths(
                env={"AOD_ROOT": str(self.root / "nonexistent_aod")}
            )

    def test_conflicting_dec_env_binaries_fail_closed(self) -> None:
        a = self.root / "dec_a"
        b = self.root / "dec_b"
        a.write_bytes(b"\x7fELF" + b"\x01" * 32)
        b.write_bytes(b"\x7fELF" + b"\x02" * 32)
        with self.assertRaisesRegex(RuntimeError, "different dec_compiler"):
            self.builder._preflight_explicit_toolchain_paths(
                env={"AOD_DEC_BIN": str(a), "AOD_STAGE2_BIN": str(b)}
            )

    def test_absent_binary_is_unmeasured_without_fabricated_digest(self) -> None:
        receipt = self._receipt()
        self.assertIs(receipt["measured"], False)
        self.assertNotIn("sha256", receipt)
        self.assertNotIn("bytes", receipt)
        self.assertNotIn("elf_magic_hex", receipt)
        self.assertNotIn("measured_path", receipt)
        self.assertEqual(receipt["source"], "COMPATIBILITY.json")
        self.assertEqual(receipt["expected_bytes"], 534657)
        self.assertEqual(
            receipt["expected_sha256"],
            "268de41faa84dbf41fba674755f5337835da0ca0eb66963b2a0c8942ccc274f0",
        )

    def test_explicit_receipt_requires_existing_file(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "AOD_DEC_BIN"):
            self._receipt(explicit=("AOD_DEC_BIN", self.root / "nonexistent" / "dec"))

    def test_mismatched_or_non_elf_binary_is_hard_error(self) -> None:
        fake = self.root / "fake_dec"
        fake.write_bytes(b"\x7fELF" + b"\x00" * 64)
        with self.assertRaisesRegex(RuntimeError, "mismatch against COMPATIBILITY.json"):
            self._receipt(explicit=("AOD_DEC_BIN", fake))
        with self.assertRaisesRegex(RuntimeError, "mismatch against COMPATIBILITY.json"):
            self._receipt(default_candidates=[fake])
        not_elf = self.root / "not_elf"
        not_elf.write_bytes(b"#!/bin/sh\n")
        with self.assertRaisesRegex(RuntimeError, "not ELF"):
            self._receipt(explicit=("AOD_DEC_BIN", not_elf))

    def test_measured_receipt_carries_real_digest_and_portable_path(self) -> None:
        fake = self.root / "fake_dec"
        payload = b"\x7fELF" + b"\x03" * 96
        fake.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        receipt = self._receipt(
            explicit=("AOD_DEC_BIN", fake),
            expected_bytes=len(payload),
            expected_sha256=digest,
        )
        self.assertIs(receipt["measured"], True)
        self.assertEqual(receipt["sha256"], digest)
        self.assertEqual(receipt["bytes"], len(payload))
        self.assertEqual(receipt["elf_magic_hex"], "7f454c46")
        self.assertEqual(receipt["measured_path"], "<external>/fake_dec")
        self.assertNotIn("expected_sha256", receipt)

    def test_cli_exits_nonzero_on_explicit_nonexistent_toolchain_paths(self) -> None:
        script = REPO_ROOT / "scripts" / "build_r04_net_delivery.py"
        missing = self.root / "nonexistent" / "dec"
        base_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("AOD_DEC_BIN", "AOD_STAGE2_BIN", "AOD_KERNEL_BIN")
        }
        cases = [
            ({"AOD_DEC_BIN": str(missing)}, [], "AOD_DEC_BIN"),
            ({"AOD_STAGE2_BIN": str(missing)}, [], "AOD_STAGE2_BIN"),
            ({}, ["--seed-bin", str(self.root / "nonexistent" / "seed")], "--seed-bin"),
        ]
        for extra_env, extra_args, needle in cases:
            with self.subTest(needle=needle):
                deliv = self.root / f"deliv_{needle.strip('-')}"
                res = subprocess.run(
                    [sys.executable, "-B", str(script), "--delivery-dir", str(deliv), *extra_args],
                    cwd=str(REPO_ROOT),
                    env={**base_env, **extra_env},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("RuntimeError", res.stderr)
                self.assertIn(needle, res.stderr)
                self.assertFalse((deliv / "delivery.json").exists())
                self.assertFalse(
                    (deliv / "artifacts" / "toolchain_and_source_identities.json").exists()
                )


if __name__ == "__main__":
    unittest.main()
