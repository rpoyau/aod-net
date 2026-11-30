"""Gate 9 / R01 Controlled Studies (Steps 3–4): Exploration & Authored Guide Transfer,
Two-Daemon Teach-Back, Interactive FIDE Chess Watcher & Transfer/Learning Curves,
Matched-Occupancy Age/Reversal/Ablations/Inheritance/Capacity Sweep, Input Cadence
Coupling/Clamps/Phase-Slip Sampler/Lag Sensor, Computational Scaling Profile & Determinism.

Runs against the unmodified `kernel/unified_daemon.dec` compiled binary.
Zero floats, zero `random`, zero wall-clock calls.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from aodnet.inquiry import PanelBank
from aodnet.inquiry_studies import (
    ChessInquiryWatcher,
    run_cadence_coupling_and_sampler_study,
    run_chess_and_ttt_transfer_study,
    run_computational_profile,
    run_exploration_and_guide_transfer_study,
    run_matched_occupancy_age_and_inheritance_study,
    run_two_daemon_teachback_study,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

UNMODIFIED_KERNEL_SHA256 = {
    "kernel/unified.dec": "62eef94152505613fc5ca84ae21afebb777c1cd3702745a1868d0a8849fcd908",
    "kernel/unified_daemon.dec": "5be10868bec2bd1467ee4a5ffc673e0137ef730603b2b2eb1944120ac9476c6c",
}


def _resolve_unified_bin() -> str:
    env_bin = os.environ.get("AOD_UNIFIED_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    for candidate in (
        REPO_ROOT / "aod-unified",
        Path("/tmp/aod-unified"),
        Path("/tmp/aod-unified-fast"),
    ):
        if candidate.exists():
            return str(candidate)
    raise unittest.SkipTest("AOD_UNIFIED_BIN not set and no prebuilt unified daemon wrapper found")


class InquiryControlledStudiesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bin_path = _resolve_unified_bin()
        cls.bank = PanelBank.load()

    def test_1_study_a_exploration_dynamic_flip_and_authored_guide_transfer(self) -> None:
        res = run_exploration_and_guide_transfer_study(self.bin_path, self.bank)
        self.assertEqual(res["schema"], "aod.net.study_a.exploration_and_guide.v1")

        # Part 1: Unaided exploration + dynamic tile-flip separation
        exp = res["unaided_exploration"]
        self.assertEqual(exp["neutral"]["allocated_routes"], 0)
        self.assertGreater(exp["surprise_guided"]["unique_cells_visited"], exp["neutral"]["unique_cells_visited"])
        self.assertGreater(exp["first_visit_only"]["unique_cells_visited"], exp["neutral"]["unique_cells_visited"])
        # Dynamic tile change separates surprise/mismatch from first-visit-only!
        self.assertTrue(exp["surprise_guided"]["east_supported_after_dynamic_flip"])
        self.assertGreater(exp["surprise_guided"]["east_score_after_dynamic_flip"], 0)
        self.assertFalse(exp["first_visit_only"]["east_supported_after_dynamic_flip"])
        self.assertLess(exp["first_visit_only"]["east_score_after_dynamic_flip"], 0)
        self.assertEqual(exp["neutral"]["east_score_after_dynamic_flip"], 0)

        # Part 2: Author -> independent Fresh Pupil on heldout-43 (100% native peek)
        self.assertEqual(len(res["authored_guide_lines"]), 5)
        pupil = res["fresh_pupil_heldout43"]
        self.assertGreater(pupil["authentic_guide"]["native_choices"], 0)
        self.assertEqual(pupil["no_guide"]["native_choices"], 0)
        self.assertGreater(pupil["authentic_guide"]["sum_distinct_tiles"], pupil["no_guide"]["sum_distinct_tiles"])
        self.assertGreater(pupil["no_guide"]["sum_distinct_tiles"], pupil["reversed_guide"]["sum_distinct_tiles"])
        self.assertEqual(res["scientific_status"]["unconstrained_natural_language"], "not_checked")

    def test_2_study_b_two_daemon_teachback_separation(self) -> None:
        res = run_two_daemon_teachback_study(self.bin_path, self.bank)
        self.assertEqual(res["schema"], "aod.net.study_b.two_daemon_teachback.v1")
        denom = res["heldout_denominator"]
        self.assertEqual(denom, 18)

        arms = res["arms"]
        full = arms["full_explanations"]
        facts = arms["facts_actions_only"]
        shuf = arms["shuffled_explanations"]

        # Full explanations dominate complete reserve explanations & warranted IDs
        self.assertEqual(full["complete_reserve_explanations"], denom)
        self.assertEqual(full["warranted_identifications"], denom)
        self.assertEqual(facts["complete_reserve_explanations"], 0)
        self.assertEqual(shuf["complete_reserve_explanations"], 0)
        self.assertGreater(full["complete_reserve_explanations"], facts["complete_reserve_explanations"])
        self.assertGreater(full["complete_reserve_explanations"], shuf["complete_reserve_explanations"])

        # Informative-probe selection is cleanly separable from explanation competence!
        self.assertEqual(full["informative_probe_choices"], denom)
        self.assertEqual(facts["informative_probe_choices"], denom)
        self.assertEqual(shuf["informative_probe_choices"], denom)

    def test_3_study_c_chess_watcher_fork_resume_transfer_and_ttt(self) -> None:
        res = run_chess_and_ttt_transfer_study(self.bin_path, self.bank)
        self.assertEqual(res["schema"], "aod.net.study_c.chess_ttt_transfer.v1")

        # Interactive FIDE Chess watcher: pause, legal fact, fork comparison, unmutated resume
        fact = res["chess_watcher_legal_fact"]
        fork = res["chess_watcher_fork_comparison"]
        self.assertGreater(fact["legal_move_count"], 10)
        self.assertEqual(fact["queens"], 2)
        self.assertTrue(fork["resumed_record_unmutated"])
        self.assertNotEqual(fork["branch_a_uci"], fork["branch_b_uci"])
        self.assertNotEqual(fork["branch_a_phase"], fork["branch_b_phase"])

        # Controlled transfer arms: shared-code zero-shot vs disjoint-recoding counterexample
        arms = res["transfer_arms"]
        self.assertEqual(arms["hot_marie_prior"]["diagnostic_zero_shot_shared"], "20/20")
        self.assertEqual(arms["fresh"]["diagnostic_zero_shot_shared"], "0/20")
        self.assertEqual(arms["unrelated_prior"]["diagnostic_zero_shot_shared"], "0/20")
        for arm_name in ("hot_marie_prior", "fresh", "unrelated_prior"):
            self.assertEqual(arms[arm_name]["diagnostic_zero_shot_disjoint"], "0/20")
            curve = arms[arm_name]["chess_phase_heldout_curve"]
            self.assertEqual(curve["0"], 0)
            self.assertGreater(curve["8"], 0)
            self.assertGreater(curve["32"], curve["8"])
            self.assertGreaterEqual(curve["32"], 60)
            wdl = arms[arm_name]["ttt_12_games_wdl"]
            self.assertEqual(wdl["win"] + wdl["draw"] + wdl["loss"], 12)
            self.assertGreater(wdl["win"], wdl["loss"])
        self.assertEqual(res["scientific_status"]["disjoint_recoding_zero_shot_transfer"], "counterexample")
        self.assertEqual(res["scientific_status"]["chess_playing_strength_gain"], "not_checked")

    def test_4_study_d_matched_occupancy_age_ablations_inheritance_and_capacity(self) -> None:
        res = run_matched_occupancy_age_and_inheritance_study(self.bin_path)
        self.assertEqual(res["schema"], "aod.net.study_d.age_density_inheritance.v1")

        # 1. Exact matched occupancy across young, old_reinforced, and neutral_elapsed!
        arms = res["matched_occupancy_arms"]
        y, o, n = arms["young"], arms["old_reinforced"], arms["neutral_elapsed"]
        for field in ("b0_cells", "active_folds", "tesseract_total_cells", "q4_tesseract_units", "rung_histogram", "rho_cell", "partial_baseline"):
            self.assertEqual(y[field], o[field], f"matched occupancy mismatch on {field} (young vs old)")
            self.assertEqual(y[field], n[field], f"matched occupancy mismatch on {field} (young vs neutral)")
        # Elapsed cut matches between old_reinforced and neutral_elapsed while credited hits differ
        self.assertEqual(o["pre_cut"], n["pre_cut"])
        self.assertGreater(o["pre_cut"], y["pre_cut"])
        self.assertEqual(y["pre_hits"], n["pre_hits"])
        self.assertGreater(o["pre_hits"], y["pre_hits"])

        # Reversal at 12 lessons: young & neutral_elapsed flip cleanly, while old_reinforced resists!
        self.assertEqual(y["reversal"]["12"]["changed_correct"], 2)
        self.assertEqual(n["reversal"]["12"]["changed_correct"], 2)
        self.assertEqual(o["reversal"]["12"]["changed_correct"], 0)
        # By 40 lessons, old_reinforced also flips while retaining all stable patterns!
        self.assertEqual(o["reversal"]["40"]["changed_correct"], 2)
        self.assertEqual(o["reversal"]["40"]["stable_full_correct"], 3)

        # 2. Reversible readout ablations on young: exact restore!
        abl = res["reversible_readout_ablations_young"]
        self.assertTrue(abl["restored_exact"])
        self.assertGreater(abl["without_chains"]["chain_folds_masked"], 0)
        self.assertGreater(abl["without_chains"]["score_changes"], 0)
        self.assertGreater(abl["without_folds"]["choice_changes"], 0)
        self.assertLess(abl["without_folds"]["partial_correct"], abl["intact"]["partial_correct"])

        # 3. Inheritance transfer: immediate recall AND continued learning
        inh = res["inheritance_transfer"]
        self.assertEqual(inh["fresh_full_restore"]["immediate_partial"], 15)
        self.assertEqual(inh["structure_only_unit_weights"]["immediate_partial"], 15)
        self.assertEqual(inh["motor_permuted_equal_size"]["immediate_partial"], 0)
        self.assertEqual(inh["fresh_blank"]["immediate_partial"], 0)
        for arm_name in ("fresh_full_restore", "structure_only_unit_weights", "motor_permuted_equal_size", "fresh_blank"):
            self.assertEqual(inh[arm_name]["novel_after_continued"], 1)
        self.assertEqual(inh["fresh_full_restore"]["old_retained_after_continued"], 15)

        # 4. Growth fork (combined switch explicitly noted)
        gf = res["growth_fork"]
        self.assertGreater(gf["continue_formation"]["active_folds"], 0)
        self.assertEqual(gf["formation_blocked_combined_switch"]["active_folds"], 0)
        self.assertIn("combined", gf["formation_blocked_combined_switch"]["note"])

        # 5. Capacity sweep: saturation/refusals at cap=8, intermediate at 16, plateau at 64 & 512!
        sweep = res["capacity_sweep"]
        self.assertEqual([row["route_cap"] for row in sweep], [8, 16, 64, 512])
        self.assertGreater(sweep[0]["refused_inserts"], 0)
        self.assertEqual(sweep[1]["refused_inserts"], 0)
        self.assertEqual(sweep[2]["tesseract_total_cells"], sweep[3]["tesseract_total_cells"])
        self.assertEqual(sweep[2]["partial_correct"], sweep[3]["partial_correct"])

    def test_5_study_e_cadence_coupling_clamps_sampler_lag_and_missing_premise(self) -> None:
        res = run_cadence_coupling_and_sampler_study(self.bin_path)
        self.assertEqual(res["schema"], "aod.net.study_e.cadence_coupling_sampler.v1")

        # 1. Exact R07 frozen playback recurrence & causal fold mask delta
        pb = res["frozen_playback"]
        self.assertEqual(pb["aligned_3_4"]["vote_presentations"], [0, 12, 24, 36, 48])
        self.assertEqual(pb["advanced_B_3_4"]["vote_presentations"], [3, 15, 27, 39, 51])
        self.assertEqual(pb["aligned_3_5"]["vote_presentations"], [0, 15, 30, 45])
        self.assertEqual(pb["shuffled_train_ordered_3_4_playback"]["vote_presentations"], [0, 12, 24, 36, 48])
        self.assertEqual(pb["aligned_3_4"]["fold_mask_score_delta"], 18)

        # Continuous multiscale ordered vs shuffled: both reach B3, zero exact B3+ overlap!
        cm = pb["continuous_multiscale_comparison"]
        self.assertGreaterEqual(cm["ordered_max_rung"], 3)
        self.assertGreaterEqual(cm["shuffled_max_rung"], 3)
        self.assertEqual(cm["b3plus_exact_overlap"], 0)

        # 2. Drive removal / clamp controls (counterexample to autonomous oscillator!)
        cl = res["clamp_controls"]
        self.assertEqual(cl["clamp_continued"]["additional_closures"], 5)
        self.assertEqual(cl["clamp_low"]["additional_closures"], 0)
        self.assertEqual(cl["clamp_high"]["additional_closures"], 60)

        # 3. Learned phase-slip sampler: mixed_phase catches 16/16, edge_only catches 0/16!
        sm = res["phase_slip_sampler"]
        self.assertEqual(sm["mixed_phase"]["caught_after_slip"], 16)
        self.assertEqual(sm["edge_only"]["caught_after_slip"], 0)

        # 4. Explicit lag sensor vs constant-sensor control (tie-free exact separation!)
        lg = res["lag_sensor_control"]
        self.assertEqual(lg["explicit_lag_sensor"]["correct"], 32)
        self.assertEqual(lg["explicit_lag_sensor"]["tie_free_correct"], 32)
        self.assertEqual(lg["explicit_lag_sensor"]["ties"], 0)
        self.assertEqual(lg["constant_sensor_control"]["tie_free_correct"], 0)
        self.assertEqual(lg["constant_sensor_control"]["ties"], 32)

        # 5. Named 1:2 / 3:3 / 3:4 family admission explicitly gated as missing_premise!
        self.assertEqual(res["named_family_projection"]["status"], "missing_premise")
        self.assertEqual(res["scientific_status"]["endogenous_autonomous_oscillator"], "counterexample")
        self.assertEqual(res["scientific_status"]["named_1_2_3_3_3_4_admission"], "missing_premise")

    def test_6_computational_profile_cli_and_determinism_audit(self) -> None:
        # 1. Orthogonal 3-axis computational profile
        prof = run_computational_profile(self.bin_path, self.bank)
        self.assertEqual(prof["schema"], "aod.net.computational_profile.v1")
        axes = prof["axes"]
        # Observed history length stays bounded at native M^C = 32
        self.assertEqual([r["native_window_len"] for r in axes["observed_history_length"]], [8, 32, 32])
        # Active folds increase cleanly with training rounds at fixed menu & window
        af_counts = [r["active_folds"] for r in axes["active_folds"]]
        self.assertEqual(af_counts[0], 0)
        self.assertGreater(af_counts[1], 0)
        self.assertGreater(af_counts[2], af_counts[1])
        # Candidate menu evaluations scale linearly and separate host oracle cost
        self.assertEqual([r["learner_candidate_scores_evaluated"] for r in axes["candidate_menu_size"]], [8, 16, 32])
        self.assertTrue(all(r["host_oracle_calls"] == 1 and r["host_render_calls"] == 0 for r in axes["candidate_menu_size"]))

        # 2. Opt-in CLI `inquiry-studies --study profile --out-json ...` matches byte-for-byte
        with tempfile.TemporaryDirectory(prefix="aod_cli_study_") as td:
            out_json = Path(td) / "profile.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "aodnet.unified_cli",
                    "--bin",
                    self.bin_path,
                    "inquiry-studies",
                    "--study",
                    "profile",
                    "--out-json",
                    str(out_json),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            cli_payload = json.loads(proc.stdout)
            self.assertEqual(cli_payload, prof)
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8")), prof)

        # 3. Verify unmodified kernel/unified.dec and kernel/unified_daemon.dec hashes
        for rel, expected_sha in UNMODIFIED_KERNEL_SHA256.items():
            actual = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
            self.assertEqual(actual, expected_sha, f"{rel} must remain unmodified!")

        # 4. Strict AST audit: zero floats, zero `random`, zero `time` imports in inquiry modules/tests
        for rel in (
            "aodnet/inquiry.py",
            "aodnet/inquiry_studies.py",
            "tests/test_inquiry.py",
            "tests/test_inquiry_studies.py",
        ):
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and type(node.value).__name__ == "float":
                    self.fail(f"Forbidden float literal {node.value!r} in {rel}:{node.lineno}")
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
                    self.fail(f"Forbidden float() call in {rel}:{node.lineno}")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name, ("random", "time", "datetime"), f"Forbidden import {alias.name} in {rel}")
                if isinstance(node, ast.ImportFrom) and node.module in ("random", "time", "datetime"):
                    self.fail(f"Forbidden import from {node.module} in {rel}:{node.lineno}")


if __name__ == "__main__":
    unittest.main()
