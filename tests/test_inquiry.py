"""Gate 8 / R01 Vertical Slice Tests: Interactive Hot Marie Inquiry, Independent Post-Hoc
Scorer, Exact Decision-Tree Oracle, Delayed Credit, Causal Fold Attribution & CLI.

Runs against the unmodified `kernel/unified_daemon.dec` compiled binary.
Zero floats, zero `random`, zero wall-clock calls.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from aodnet.inquiry import (
    LEAKED_TARGET_PORT,
    LOOKAHEAD_COUNTEREXAMPLE_MATRIX,
    OP_ACCURACY_CORRECT,
    OP_ACCURACY_WRONG,
    OP_NAME_BASE,
    OP_PROBE_INFORMATIVE,
    OP_PROBE_UNINFORMATIVE,
    OP_VERDICT_KEEP,
    OP_VERDICT_RULE_OUT,
    PATTERNS_JSON_EXPECTED_SHA256,
    PORT_INQUIRY_M0_C0,
    PORT_INQUIRY_M0_C1,
    PORT_INQUIRY_OBS,
    PORT_INQUIRY_PRED,
    DecisionStepRecord,
    EpisodeRecord,
    InquiryLearner,
    PanelBank,
    PublicFrame,
    build_two_candidate_scenarios,
    evaluate_menu_policies,
    make_canonical_scenarios,
    probe_fold_causal_attribution,
    rc1_to_tile,
    run_integrated_vertical_slice,
    score_episode,
    solve_optimal_decision_tree,
    train_vertical_slice_learner,
)
from aodnet.unified import UnifiedTieredEngine

REPO_ROOT = Path(__file__).resolve().parent.parent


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


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class InteractiveInquiryVerticalSliceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bin_path = _resolve_unified_bin()
        cls.bank = PanelBank.load()

    def test_1_exact_decision_tree_oracle_and_r04_lookahead_counterexample(self) -> None:
        # Verify canonical patterns.json digest and 3 one-touch full-board separators
        self.assertEqual(self.bank.source_sha256, PATTERNS_JSON_EXPECTED_SHA256)
        all_five = [p.name for p in self.bank.panels]
        self.assertEqual(self.bank.one_touch_separators(all_five), [(4, 6), (5, 10), (6, 9)])

        # Verify R04 finite-menu lookahead counterexample: exact opt = 12 vs immediate & 1-step lookahead = 13
        pol = evaluate_menu_policies(LOOKAHEAD_COUNTEREXAMPLE_MATRIX)
        self.assertEqual(pol["exact_optimal_oracle"]["total_touches"], 12)
        self.assertEqual(pol["exact_optimal_oracle"]["worst_depth"], 3)
        self.assertEqual(pol["immediate_split"]["total_touches"], 13)
        self.assertEqual(pol["one_step_lookahead"]["total_touches"], 13)
        self.assertEqual(pol["one_step_lookahead"]["excess_over_optimal"], 1)
        self.assertIn("host_one_step_lookahead_bit", pol["one_step_lookahead"]["host_supplied_features"])

        # Verify exact solver handles indistinguishable twins without looping
        twin_mat = [
            [0, 1],
            [0, 1],
            [2, 1],
        ]
        res = solve_optimal_decision_tree(twin_mat)
        self.assertEqual(res.min_total_touches, 3)  # root touch separates {0,1} from {2}, then {0,1} stops
        self.assertEqual(res.distinguishable_classes, ((0, 1), (2,)))

    def test_2_two_candidate_heldout_generalization_ablations_and_controls(self) -> None:
        scenarios = make_canonical_scenarios(self.bank)
        splits = build_two_candidate_scenarios(self.bank)

        with tempfile.TemporaryDirectory(prefix="aod_inq_2cand_") as td:
            ssd = Path(td) / "inq2.t3b"
            with UnifiedTieredEngine(
                self.bin_path,
                str(ssd),
                span=4,
                route_cap=32768,
                branch_cap=32,
                evict_mode="refuse",
                fold_enabled=True,
                fold_threshold=2,
                closure_cap=4,
                fold_cap=16384,
                hydrate_on_start=False,
            ) as eng:
                learner = InquiryLearner(eng)
                train_vertical_slice_learner(eng, self.bank, credit_mode="shaped")

                # 1. R01 pilot-29 vs heldout-43 at (3,8): BOTH hidden outcomes from byte-identical prefix!
                sc_r0 = scenarios["two_right_h0"]
                sc_r1 = scenarios["two_right_h1"]
                learner.teach_panel_references(
                    self.bank,
                    sc_r0.panel_names,
                    (sc_r0.start_tile, *sc_r0.menu_tiles),
                    aliases=sc_r0.aliases,
                    passes=2,
                )
                ep_r0 = learner.run_episode(self.bank, sc_r0, frozen=True, silent=True)
                ep_r1 = learner.run_episode(self.bank, sc_r1, frozen=True, silent=True)
                rep_r0 = score_episode(self.bank, sc_r0, ep_r0)
                rep_r1 = score_episode(self.bank, sc_r1, ep_r1)

                self.assertTrue(rep_r0.audit_passed, rep_r0.violations)
                self.assertTrue(rep_r1.audit_passed, rep_r1.violations)
                self.assertTrue(rep_r0.voluntary_native_correct)
                self.assertTrue(rep_r1.voluntary_native_correct)
                self.assertEqual(ep_r0.steps[0].tile, rc1_to_tile(3, 9))  # right distinguishes!
                self.assertEqual(ep_r1.steps[0].tile, rc1_to_tile(3, 9))
                self.assertEqual(ep_r0.terminal_candidates, (0,))
                self.assertEqual(ep_r1.terminal_candidates, (1,))
                self.assertEqual(rep_r0.excess_touches, 0)
                self.assertEqual(rep_r1.excess_touches, 0)
                # Blinded prefix invariance: before reveal at touch 0, PublicFrame bytes MUST be identical
                # modulo episode_id (including identical nonces & contact_stream!)
                pf0 = ep_r0.steps[0].public_frame.to_dict()
                pf1 = ep_r1.steps[0].public_frame.to_dict()
                pf0["episode_id"] = pf1["episode_id"] = "BLINDED_PREFIX"
                self.assertEqual(pf0, pf1)

                # 2. Matched down-distinguishing fixture at (4,4): BOTH hidden outcomes!
                sc_d0 = scenarios["two_down_h0"]
                sc_d1 = scenarios["two_down_h1"]
                learner.teach_panel_references(
                    self.bank,
                    sc_d0.panel_names,
                    (sc_d0.start_tile, *sc_d0.menu_tiles),
                    aliases=sc_d0.aliases,
                    passes=2,
                )
                ep_d0 = learner.run_episode(self.bank, sc_d0, frozen=True, silent=True)
                ep_d1 = learner.run_episode(self.bank, sc_d1, frozen=True, silent=True)
                rep_d0 = score_episode(self.bank, sc_d0, ep_d0)
                rep_d1 = score_episode(self.bank, sc_d1, ep_d1)
                self.assertTrue(rep_d0.audit_passed and rep_d0.voluntary_native_correct)
                self.assertTrue(rep_d1.audit_passed and rep_d1.voluntary_native_correct)
                self.assertEqual(ep_d0.steps[0].tile, rc1_to_tile(5, 4))  # down distinguishes!
                self.assertEqual(ep_d1.steps[0].tile, rc1_to_tile(5, 4))

                # 3. Full unseen pilot-29 vs heldout-43 held-out distinguishing bank (18 episodes, right & down)
                ho_p29_h43 = [sc for sc in splits["heldout_distinguishing"] if sc.panel_names == ("pilot-29", "heldout-43")]
                ho_tiles = sorted({t for sc in ho_p29_h43 for t in (sc.start_tile, *sc.menu_tiles)})
                learner.teach_panel_references(
                    self.bank,
                    ("pilot-29", "heldout-43"),
                    ho_tiles,
                    aliases=ho_p29_h43[0].aliases,
                    passes=2,
                )
                ho_ok = 0
                for sc in ho_p29_h43:
                    ep_h = learner.run_episode(self.bank, sc, frozen=True, silent=True)
                    rep_h = score_episode(self.bank, sc, ep_h)
                    if rep_h.audit_passed and rep_h.voluntary_native_correct and rep_h.excess_touches == 0:
                        ho_ok += 1
                self.assertEqual(ho_ok, len(ho_p29_h43), f"Held-out unseen bank: {ho_ok}/{len(ho_p29_h43)}")

                # Verify 100% raw-pair B1 discrimination on ALL 25 (t_a, t_b) pairs with unseen eval nonces
                # AND prove single-port ablation collapses!
                full_pair_ok = 0
                ablate_c0_ok = 0
                ablate_c1_ok = 0
                for a in range(5):
                    for b in range(5):
                        expected = OP_PROBE_INFORMATIVE if a != b else OP_PROBE_UNINFORMATIVE
                        d_full, _ = learner.score_raw_pair_informativeness(a, b, 80750 + a * 5 + b)
                        d_no_c0, _ = learner.score_raw_pair_informativeness(a, b, 80750 + a * 5 + b, ablate_port=PORT_INQUIRY_M0_C0)
                        d_no_c1, _ = learner.score_raw_pair_informativeness(a, b, 80750 + a * 5 + b, ablate_port=PORT_INQUIRY_M0_C1)
                        if d_full.chosen == expected:
                            full_pair_ok += 1
                        if d_no_c0.chosen == expected:
                            ablate_c0_ok += 1
                        if d_no_c1.chosen == expected:
                            ablate_c1_ok += 1
                self.assertEqual(full_pair_ok, 25, "Raw-pair B1 folds must classify all 25 (t_a, t_b) pairs on unseen nonces")
                self.assertLess(ablate_c0_ok, 25, "Single-port ablation (no M0_C0) must collapse")
                self.assertLess(ablate_c1_ok, 25, "Single-port ablation (no M0_C1) must collapse")

                # Prove single-port ablation on forecast self-correction B1(85 x 86) collapses!
                corr_full_ok = 0
                corr_no_pred_ok = 0
                corr_no_obs_ok = 0
                for p in range(5):
                    for o in range(5):
                        exp_acc = OP_ACCURACY_CORRECT if p == o else OP_ACCURACY_WRONG
                        e_full = learner.evaluate_forecast_correction(0, "A", 16, p, o, 80800 + p * 5 + o)
                        e_np = learner.evaluate_forecast_correction(0, "A", 16, p, o, 80800 + p * 5 + o, ablate_port=PORT_INQUIRY_PRED)
                        e_no = learner.evaluate_forecast_correction(0, "A", 16, p, o, 80800 + p * 5 + o, ablate_port=PORT_INQUIRY_OBS)
                        if e_full.accuracy_motor == exp_acc:
                            corr_full_ok += 1
                        if e_np.accuracy_motor == exp_acc:
                            corr_no_pred_ok += 1
                        if e_no.accuracy_motor == exp_acc:
                            corr_no_obs_ok += 1
                self.assertEqual(corr_full_ok, 25)
                self.assertLess(corr_no_pred_ok, 25)
                self.assertLess(corr_no_obs_ok, 25)

                # 4. Ambiguous twins -> warranted UNRESOLVED (0 touches, both candidates retained!)
                sc_tw = scenarios["ambiguous_twins"]
                learner.teach_panel_references(
                    self.bank,
                    sc_tw.panel_names,
                    (sc_tw.start_tile, *sc_tw.menu_tiles),
                    aliases=sc_tw.aliases,
                    passes=2,
                )
                ep_tw = learner.run_episode(self.bank, sc_tw, frozen=True, silent=False)
                rep_tw = score_episode(self.bank, sc_tw, ep_tw)
                self.assertTrue(rep_tw.audit_passed, rep_tw.violations)
                self.assertEqual(ep_tw.terminal_operation, "UNRESOLVED")
                self.assertEqual(ep_tw.terminal_candidates, (0, 1))
                self.assertEqual(ep_tw.physical_touches, 0)
                self.assertTrue(rep_tw.voluntary_native_correct)

                # 5. Decisive starting clue -> immediate NAME Liz with 0 touches / 0 tutor queries!
                sc_dec = scenarios["decisive_clue"]
                learner.teach_panel_references(
                    self.bank,
                    sc_dec.panel_names,
                    (sc_dec.start_tile, *sc_dec.menu_tiles),
                    aliases=sc_dec.aliases,
                    passes=2,
                )
                ep_dec = learner.run_episode(self.bank, sc_dec, frozen=True, silent=True)
                rep_dec = score_episode(self.bank, sc_dec, ep_dec)
                self.assertTrue(rep_dec.audit_passed, rep_dec.violations)
                self.assertEqual(ep_dec.terminal_operation, "NAME")
                self.assertEqual(ep_dec.terminal_candidates, (1,))
                self.assertEqual(ep_dec.physical_touches, 0)
                self.assertEqual(ep_dec.tutor_queries, 0)
                self.assertEqual(rep_dec.unnecessary_queries_on_decisive, 0)
                self.assertTrue(rep_dec.voluntary_native_correct)

            # 6. Missing reference -> voluntary ASK_TUTOR -> tutor replies -> learner identifies!
            # Use a fresh engine so Heldout43's (3,9) reference is genuinely absent from SELF memory!
            ssd_miss = Path(td) / "inq_miss.t3b"
            with UnifiedTieredEngine(
                self.bin_path,
                str(ssd_miss),
                span=4,
                route_cap=32768,
                branch_cap=32,
                evict_mode="refuse",
                fold_enabled=True,
                fold_threshold=2,
                closure_cap=4,
                fold_cap=16384,
                hydrate_on_start=False,
            ) as eng_m:
                sc_m = scenarios["two_missing_ref"]
                learner_m = InquiryLearner(eng_m)
                learner_m.train_raw_pair_informativeness(self.bank, splits["train_distinguishing"], credit_mode="shaped", passes=2)
                learner_m.train_forecast_correction(passes=3)
                learner_m.train_operation_gate(passes=3)
                learner_m.teach_panel_references(
                    self.bank,
                    sc_m.panel_names,
                    (sc_m.start_tile, *sc_m.menu_tiles),
                    aliases=sc_m.aliases,
                    withheld=set(sc_m.withheld_memory_refs),
                    passes=2,
                )
                ep_m = learner_m.run_episode(self.bank, sc_m, frozen=True, silent=False)
                rep_m = score_episode(self.bank, sc_m, ep_m)
                self.assertTrue(rep_m.audit_passed, rep_m.violations)
                self.assertEqual(ep_m.tutor_queries, 1)
                self.assertEqual(ep_m.steps[0].operation, "ASK_TUTOR")
                self.assertIsNotNone(ep_m.steps[0].tutor_reply)
                self.assertEqual(ep_m.steps[0].tutor_reply.actor, "tutor")
                self.assertEqual(ep_m.terminal_operation, "NAME")
                self.assertEqual(ep_m.terminal_candidates, (0,))
                self.assertTrue(rep_m.voluntary_native_correct)

                # Misleading tutor control on same withheld ref -> physical touch reveals COLD (actual) vs tutor's SAFE!
                sc_mis = scenarios["two_misleading_tutor"]
                ep_mis = learner_m.run_episode(self.bank, sc_mis, frozen=True, silent=False)
                rep_mis = score_episode(self.bank, sc_mis, ep_mis)
                self.assertTrue(rep_mis.audit_passed, rep_mis.violations)
                self.assertEqual(ep_mis.tutor_queries, 1)
                self.assertEqual(ep_mis.physical_touches, 1)
                self.assertGreaterEqual(rep_mis.wrong_forecast_corrected_count, 1)

    def test_3_five_candidate_r04_branches_alias_swap_invariance_profile_and_restart(self) -> None:
        scenarios = make_canonical_scenarios(self.bank)

        with tempfile.TemporaryDirectory(prefix="aod_inq_5cand_") as td:
            ssd_a = Path(td) / "five_silent.t3b"
            ssd_b = Path(td) / "five_spoken.t3b"
            ssd_c = Path(td) / "five_profile.t3b"

            # Run 1: silent=True, include_profile=False
            with UnifiedTieredEngine(
                self.bin_path, str(ssd_a), span=4, route_cap=32768, branch_cap=32,
                evict_mode="refuse", fold_enabled=True, fold_threshold=2, closure_cap=4, fold_cap=16384,
                hydrate_on_start=False,
            ) as eng_a:
                train_vertical_slice_learner(eng_a, self.bank, credit_mode="shaped")
                learner_a = InquiryLearner(eng_a)
                ep_liz_silent = learner_a.run_episode(self.bank, scenarios["five_liz"], frozen=True, silent=True, include_profile=False)
                eng_a.sync_to_ssd()

            # Run 2: silent=False, include_profile=False -> MUST match silent native decisions & .t3b byte-for-byte!
            with UnifiedTieredEngine(
                self.bin_path, str(ssd_b), span=4, route_cap=32768, branch_cap=32,
                evict_mode="refuse", fold_enabled=True, fold_threshold=2, closure_cap=4, fold_cap=16384,
                hydrate_on_start=False,
            ) as eng_b:
                train_vertical_slice_learner(eng_b, self.bank, credit_mode="shaped")
                learner_b = InquiryLearner(eng_b)
                ep_liz_spoken = learner_b.run_episode(self.bank, scenarios["five_liz"], frozen=True, silent=False, include_profile=False)
                eng_b.sync_to_ssd()

            # Run 3: silent=False, include_profile=True -> passive profiling MUST preserve exact .t3b & decisions!
            ssd_pre = Path(td) / "five_pre_eval.t3b"
            with UnifiedTieredEngine(
                self.bin_path, str(ssd_c), span=4, route_cap=32768, branch_cap=32,
                evict_mode="refuse", fold_enabled=True, fold_threshold=2, closure_cap=4, fold_cap=16384,
                hydrate_on_start=False,
            ) as eng_c:
                train_vertical_slice_learner(eng_c, self.bank, credit_mode="shaped")
                # Snapshot pre-eval checkpoint for exact cold-restart continuation verification
                eng_c.sync_to_ssd()
                ssd_pre.write_bytes(ssd_c.read_bytes())

                learner_c = InquiryLearner(eng_c)
                ep_liz_prof = learner_c.run_episode(self.bank, scenarios["five_liz"], frozen=True, silent=False, include_profile=True)
                eng_c.sync_to_ssd()

                # Also run alternate second-touch branch (Jo -> COLD), incompatible HOT (-> []),
                # swapped aliases + reordered menu, and deliberately wrong forecast!
                ep_jo = learner_c.run_episode(self.bank, scenarios["five_jo"], frozen=True, silent=False)
                ep_out = learner_c.run_episode(self.bank, scenarios["five_outside"], frozen=True, silent=False)
                ep_wrong = learner_c.run_episode(self.bank, scenarios["five_wrong_forecast"], frozen=True, silent=False)

                # Teach swapped alias map Panel_Z..Panel_V without colliding with Jane..Jo!
                sc_sw = scenarios["five_swapped_aliases"]
                learner_c.teach_panel_references(
                    self.bank,
                    sc_sw.panel_names,
                    sc_sw.menu_tiles,
                    aliases=sc_sw.aliases,
                    passes=2,
                )
                ep_swap = learner_c.run_episode(self.bank, sc_sw, frozen=True, silent=False)

                # Integrated causal fold attribution on first touch step's voting fold!
                touch0 = ep_liz_prof.steps[0]
                self.assertEqual(touch0.operation, "TOUCH")
                self.assertTrue(len(touch0.voting_folds) >= 1)
                attr = probe_fold_causal_attribution(
                    eng_c,
                    touch0.public_frame.contact_stream,
                    touch0.admissible_motors,
                    touch0.voting_folds[0],
                )
                self.assertTrue(attr["exact_restore_verified"])
                self.assertNotEqual(attr["removed_score"], attr["before_score"])

            # Verify 3-way .t3b byte-identity: silent == spoken == spoken+profile!
            sha_a = _file_sha256(ssd_a)
            sha_b = _file_sha256(ssd_b)
            sha_c = _file_sha256(ssd_c)
            self.assertEqual(sha_a, sha_b, "Silent vs spoken rendering mutated native .t3b state!")
            self.assertEqual(sha_b, sha_c, "Passive profile capture mutated native .t3b state!")
            self.assertEqual(ep_liz_silent.native_decision_signature(), ep_liz_spoken.native_decision_signature())
            self.assertEqual(ep_liz_spoken.native_decision_signature(), ep_liz_prof.native_decision_signature())

            # Verify Liz ([5, 2, 1] -> Liz) and Jo ([5, 2, 1] -> Jo) share byte-identical blinded prefixes!
            rep_liz = score_episode(self.bank, scenarios["five_liz"], ep_liz_prof)
            rep_jo = score_episode(self.bank, scenarios["five_jo"], ep_jo)
            rep_out = score_episode(self.bank, scenarios["five_outside"], ep_out)
            rep_swap = score_episode(self.bank, scenarios["five_swapped_aliases"], ep_swap)
            rep_wrong = score_episode(self.bank, scenarios["five_wrong_forecast"], ep_wrong)

            for label, rep in (("liz", rep_liz), ("jo", rep_jo), ("outside", rep_out), ("swap", rep_swap), ("wrong", rep_wrong)):
                self.assertTrue(rep.audit_passed, f"{label} violations: {rep.violations}")

            self.assertTrue(rep_liz.voluntary_native_correct)
            self.assertEqual(ep_liz_prof.terminal_candidates, (1,))
            self.assertEqual(ep_liz_prof.physical_touches, 2)
            self.assertEqual([len(s.survivors_before) for s in ep_liz_prof.steps if s.operation == "TOUCH"] + [len(ep_liz_prof.terminal_candidates)], [5, 2, 1])

            self.assertTrue(rep_jo.voluntary_native_correct)
            self.assertEqual(ep_jo.terminal_candidates, (4,))
            self.assertEqual(ep_jo.physical_touches, 2)
            # Blinded prefix equality up through step 1 (before reveal of tile 84!)
            for step_i in (0, 1):
                p_l = ep_liz_prof.steps[step_i].public_frame.to_dict()
                p_j = ep_jo.steps[step_i].public_frame.to_dict()
                p_l["episode_id"] = p_j["episode_id"] = "BLINDED_FIVE"
                self.assertEqual(p_l, p_j, f"Blinded prefix diverged at step {step_i} before distinguishing reveal")

            # Outside-all-known reading -> OUTSIDE_KNOWN ([])
            self.assertEqual(ep_out.terminal_operation, "OUTSIDE_KNOWN")
            self.assertEqual(ep_out.terminal_candidates, ())
            self.assertTrue(rep_out.voluntary_native_correct)

            # Swapped aliases & reordered menu still identifies hidden slot 1 (Panel_Y / pilot-17)
            self.assertEqual(ep_swap.terminal_operation, "NAME")
            self.assertEqual(ep_swap.terminal_candidates, (1,))
            self.assertTrue(rep_swap.voluntary_native_correct)

            # Deliberately wrong forecast for Liz at touch 2 -> SELF explicitly reports WRONG & RULE_OUT!
            t2_exps = {e.cand_slot: e for e in ep_wrong.steps[1].explanations}
            self.assertEqual(t2_exps[1].accuracy_motor, OP_ACCURACY_WRONG)
            self.assertEqual(t2_exps[1].verdict_motor, OP_VERDICT_RULE_OUT)
            self.assertGreaterEqual(rep_wrong.wrong_forecast_corrected_count, 2)

            # Verify cold .t3b restart from pre-eval checkpoint reproduces exact same five_liz episode (incl. exact cuts)!
            with UnifiedTieredEngine(
                self.bin_path, str(ssd_pre), span=4, route_cap=32768, branch_cap=32,
                evict_mode="refuse", fold_enabled=True, fold_threshold=2, closure_cap=4, fold_cap=16384,
                hydrate_on_start=True,
            ) as eng_re:
                ep_re = InquiryLearner(eng_re).run_episode(self.bank, scenarios["five_liz"], frozen=True, silent=False)
                self.assertEqual(ep_re.native_decision_signature(), ep_liz_prof.native_decision_signature())

            # Emit concise machine-readable summary for audit logs
            prof = ep_liz_prof.native_profile
            assert prof is not None
            summary = {
                "gate8_inquiry_vertical_slice": {
                    "five_liz_touches": ep_liz_prof.physical_touches,
                    "five_jo_touches": ep_jo.physical_touches,
                    "silent_spoken_profile_3way_t3b_sha256": sha_c[:16],
                    "causal_fold_id": attr["fold_id"],
                    "causal_fold_score_before": attr["before_score"],
                    "causal_fold_score_removed": attr["removed_score"],
                    "causal_fold_exact_restore": attr["exact_restore_verified"],
                    "tesseract_total_cells": prof["metrics"]["tesseract_total_cells"],
                    "q4_tesseract_units": prof["metrics"]["q4_tesseract_units"],
                    "rung_histogram": prof["metrics"]["rung_histogram"],
                }
            }
            print(json.dumps(summary))

    def test_4_delayed_single_ticket_credit_shaped_vs_terminal_vs_neutral(self) -> None:
        splits = build_two_candidate_scenarios(self.bank)
        train_dist = splits["train_distinguishing"]
        # Use pilot-29 vs heldout-43 held-out scenarios (both right-only and down-only)
        heldout_eval = [sc for sc in splits["heldout_distinguishing"] if sc.panel_names == ("pilot-29", "heldout-43")]
        self.assertGreaterEqual(len(heldout_eval), 12)

        scores: dict[str, int] = {}
        with tempfile.TemporaryDirectory(prefix="aod_inq_credit_") as td:
            for mode in ("shaped", "terminal", "neutral"):
                ssd = Path(td) / f"credit_{mode}.t3b"
                with UnifiedTieredEngine(
                    self.bin_path, str(ssd), span=4, route_cap=32768, branch_cap=32,
                    evict_mode="refuse", fold_enabled=True, fold_threshold=2, closure_cap=4, fold_cap=16384,
                    hydrate_on_start=False,
                ) as eng:
                    learner = InquiryLearner(eng)
                    learner.train_two_move_delayed_credit(self.bank, train_dist, credit_mode=mode, passes=4)
                    learner.train_forecast_correction(passes=3)
                    # Teach reference tiles for heldout_eval pairs under their explicit aliases
                    tiles = sorted({t for sc in heldout_eval for t in (sc.start_tile, *sc.menu_tiles)})
                    learner.teach_panel_references(
                        self.bank,
                        ("pilot-29", "heldout-43"),
                        tiles,
                        aliases=heldout_eval[0].aliases,
                        passes=2,
                    )
                    voluntary_ok = 0
                    for sc in heldout_eval:
                        ep = learner.run_episode(self.bank, sc, frozen=True, silent=True, credit_mode=mode, direct_two_move_policy=True)
                        rep = score_episode(self.bank, sc, ep)
                        if rep.audit_passed and rep.voluntary_native_correct:
                            voluntary_ok += 1
                    scores[mode] = voluntary_ok

        print(json.dumps({"gate8_delayed_credit_contrast": scores, "denominator": len(heldout_eval)}))
        self.assertEqual(scores["neutral"], 0, "Neutral credit must yield 0 voluntary warranted IDs")
        self.assertGreater(scores["shaped"], scores["terminal"], "Shaped delayed credit must beat terminal-only")
        self.assertGreater(scores["shaped"], scores["neutral"])

    def test_5_independent_scorer_detects_all_six_corruption_modes(self) -> None:
        scenarios = make_canonical_scenarios(self.bank)
        sc_liz = scenarios["five_liz"]
        sc_dec = scenarios["decisive_clue"]

        with tempfile.TemporaryDirectory(prefix="aod_inq_neg_") as td:
            ssd = Path(td) / "neg.t3b"
            with UnifiedTieredEngine(
                self.bin_path, str(ssd), span=4, route_cap=32768, branch_cap=32,
                evict_mode="refuse", fold_enabled=True, fold_threshold=2, closure_cap=4, fold_cap=16384,
                hydrate_on_start=False,
            ) as eng:
                train_vertical_slice_learner(eng, self.bank, credit_mode="shaped")
                learner = InquiryLearner(eng)
                ep_clean = learner.run_episode(self.bank, sc_liz, frozen=True, silent=False)
                ep_dec = learner.run_episode(self.bank, sc_dec, frozen=True, silent=True)

        self.assertTrue(score_episode(self.bank, sc_liz, ep_clean).audit_passed)
        self.assertTrue(score_episode(self.bank, sc_dec, ep_dec).audit_passed)

        # 1. False "I was correct" on Jane's mismatched HOT vs SAFE prediction at step 0
        s0 = ep_clean.steps[0]
        bad_exp = replace(s0.explanations[0], accuracy_motor=OP_ACCURACY_CORRECT)
        bad_s0 = replace(s0, explanations=(bad_exp, *s0.explanations[1:]))
        rep_false_acc = score_episode(self.bank, sc_liz, replace(ep_clean, steps=(bad_s0, *ep_clean.steps[1:])))
        self.assertFalse(rep_false_acc.audit_passed)
        self.assertTrue(any(v.startswith("false_accuracy_claim:") for v in rep_false_acc.violations))

        # 2. Unsupported singleton (naming Liz immediately after touch 0 when {Liz, Jo} still survive)
        premature_name = replace(ep_clean.steps[2], step_index=1, survivors_before=(1, 4))
        rep_unsup = score_episode(self.bank, sc_liz, replace(ep_clean, steps=(s0, premature_name)))
        self.assertFalse(rep_unsup.audit_passed)
        self.assertTrue(any(v.startswith("unsupported_singleton:") for v in rep_unsup.violations))

        # 3. Unasked clarification (tutor reference injected without prior ASK_TUTOR)
        bad_pf_tutor = replace(s0.public_frame, known_references=((1, 16, 2, "tutor"), *s0.public_frame.known_references))
        rep_unasked = score_episode(self.bank, sc_liz, replace(ep_clean, steps=(replace(s0, public_frame=bad_pf_tutor), *ep_clean.steps[1:])))
        self.assertFalse(rep_unasked.audit_passed)
        self.assertTrue(any(v.startswith("unasked_clarification:") for v in rep_unasked.violations))

        # 4. Leaked target (forbidden leak port OR unrevealed tile observation injected before touch)
        bad_pf_leak = replace(s0.public_frame, contact_stream=((LEAKED_TARGET_PORT, 1), *s0.public_frame.contact_stream))
        rep_leak = score_episode(self.bank, sc_liz, replace(ep_clean, steps=(replace(s0, public_frame=bad_pf_leak), *ep_clean.steps[1:])))
        self.assertFalse(rep_leak.audit_passed)
        self.assertTrue(any(v.startswith("leaked_target:") for v in rep_leak.violations))

        # 5. Fallback-supplied answer MUST NOT count as voluntary_native_correct!
        fb_s0 = replace(s0, action_source="fallback")
        rep_fb = score_episode(self.bank, sc_liz, replace(ep_clean, steps=(fb_s0, *ep_clean.steps[1:])))
        self.assertFalse(rep_fb.voluntary_native_correct)
        self.assertTrue(rep_fb.fallback_supplied_correct)

        # 6. Unnecessary touch on decisive clue
        extra_touch = replace(s0, step_index=0, tile=16, survivors_before=(1,), survivors_after=(1,))
        rep_unnec = score_episode(self.bank, sc_dec, replace(ep_dec, steps=(extra_touch, *ep_dec.steps)))
        self.assertFalse(rep_unnec.audit_passed)
        self.assertGreater(rep_unnec.unnecessary_queries_on_decisive, 0)
        self.assertTrue(any(v.startswith("unnecessary_query_on_decisive_clue:") for v in rep_unnec.violations))

    def test_6_unified_cli_inquiry_subcommand_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="aod_inq_cli_") as td:
            ssd = Path(td) / "cli_inq.t3b"
            manifest_path = Path(td) / "five_liz.manifest.json"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT)

            p1 = subprocess.run(
                [
                    sys.executable, "-B", "-m", "aodnet.unified_cli",
                    "--bin", self.bin_path,
                    "--ssd", str(ssd),
                    "inquiry",
                    "--scenario", "five_liz",
                    "--out-manifest", str(manifest_path),
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(p1.stdout)
            self.assertEqual(data["schema"], "aod.net.inquiry.manifest.v1")
            self.assertTrue(data["scorer_report"]["audit_passed"])
            self.assertTrue(data["scorer_report"]["voluntary_native_correct"])
            self.assertEqual(data["scorer_report"]["physical_touches"], 2)
            self.assertTrue(data["causal_fold_attribution"]["exact_restore_verified"])
            self.assertTrue(manifest_path.exists())
            self.assertEqual(json.loads(manifest_path.read_text())["scorer_report"], data["scorer_report"])

            p2 = subprocess.run(
                [
                    sys.executable, "-B", "-m", "aodnet.unified_cli",
                    "--bin", self.bin_path,
                    "--ssd", str(ssd),
                    "inquiry",
                    "--scenario", "lookahead_counterexample",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            d2 = json.loads(p2.stdout)
            self.assertEqual(d2["policies"]["exact_optimal_oracle"]["total_touches"], 12)
            self.assertEqual(d2["policies"]["one_step_lookahead"]["total_touches"], 13)


if __name__ == "__main__":
    unittest.main()
