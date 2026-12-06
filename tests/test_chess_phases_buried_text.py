"""Gate 7 Verification Suite: Chess Phase Recognition (Watching Real FIDE Games) + Buried Text.

Verifies multiscale Chess Opening/Middlegame/Endgame learning from watched Orthodox FIDE games
and deeply buried text instructions inside the UNMODIFIED domain-blind `kernel/unified.dec` SELF:
- Zero phase-label or ply/move-number leakage into SELF sensors.
- Single-port Hot-Mary-style ablations (`development_only`, `material_only`, `structure_only`,
  `board_only`) + non-ply checks (ply-16 early Berlin endgame & ply-56 deep King's Indian middlegame).
- Counterfactual single-distinction FEN flips (`middlegame -> endgame`, `middlegame -> opening`).
- Controlled Mechanism (a) (direct M^C co-occurrence: immediate vs. buried > 32 tokens) vs.
  Mechanism (b) (two-step endogenous recall: Board -> B1/B2 Phase Fold -> .t3b Buried Text -> Move).
- Causal A7 port ablation (`remove_port`/`restore_port(PORT_BOOK_TEXT)`), adversarial
  `PORT_MISLEADING_ADVICE` + `-1t` `Expose↓` recovery, shuffled-text & frozen-net negative
  controls, burial-depth & `.t3b` `--ssd-cap` eviction sweep, cold restart parity, and live CLI.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from aodnet import chess_curriculum as cc
from aodnet.unified import (
    PORT_BOOK_TEXT,
    PORT_MISLEADING_ADVICE,
    PairwiseBracketActuator,
    UnifiedTieredEngine,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AOD_DEC = REPO_ROOT.parent / "aod-dec"


def _build_or_find_unified_bin(build_dir: Path) -> Path:
    env_bin = os.environ.get("AOD_UNIFIED_BIN")
    if env_bin and Path(env_bin).exists():
        return Path(env_bin)
    aod_dec = Path(os.environ.get("AOD_DEC", str(DEFAULT_AOD_DEC)))
    out_bin = build_dir / "aod-unified"
    subprocess.run(
        [str(REPO_ROOT / "net-host" / "build-unified.sh"), str(aod_dec), str(out_bin)],
        check=True,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return out_bin


class ChessPhasesBuriedTextGate7Test(unittest.TestCase):
    _tmp_bin_dir: tempfile.TemporaryDirectory[str]
    _bin_path: Path

    @classmethod
    def setUpClass(cls) -> None:
        env_bin = os.environ.get("AOD_UNIFIED_BIN")
        if not (env_bin and Path(env_bin).exists()) and not os.environ.get("AOD_DEC_V4"):
            raise unittest.SkipTest("set AOD_UNIFIED_BIN to compiled aod-unified")
        cls._tmp_bin_dir = tempfile.TemporaryDirectory(prefix="aod-g7-bin-")
        cls._bin_path = _build_or_find_unified_bin(Path(cls._tmp_bin_dir.name))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_bin_dir.cleanup()

    def test_fide_games_legality_and_train_heldout_isolation(self) -> None:
        train_fens: set[str] = set()
        for g in cc.TRAIN_CHESS_GAMES:
            states = cc.replay_game(g.moves)
            self.assertEqual(states[0].to_fen(), cc.START_FEN)
            for st in states[6:]:
                train_fens.add(st.placement())

        heldout_fens: set[str] = set()
        for g in cc.HELDOUT_CHESS_GAMES:
            states = cc.replay_game(g.moves)
            self.assertEqual(states[0].to_fen(), cc.START_FEN)
            for st in states[6:]:
                heldout_fens.add(st.placement())

        # Strictly disjoint mid/late game positions between train and held-out openings
        self.assertEqual(len(train_fens & heldout_fens), 0)

        # Verify non-ply structural contrast inside held-out games:
        # Berlin reaches endgame by ply 16; King's Indian stays middlegame at ply 56.
        berlin_states = cc.replay_game(cc.HELDOUT_CHESS_GAMES[1].moves)
        kid_states = cc.replay_game(cc.HELDOUT_CHESS_GAMES[2].moves)
        self.assertEqual(cc.classify_phase_oracle(berlin_states[16]), cc.PHASE_ENDGAME)
        self.assertEqual(cc.classify_phase_oracle(kid_states[56]), cc.PHASE_MIDDLEGAME)

        # Verify all extracted move boards hold legal FIDE moves
        for split_games in (cc.TRAIN_CHESS_GAMES, cc.HELDOUT_CHESS_GAMES):
            boards = cc.extract_phase_move_boards(split_games, max_per_phase=4)
            self.assertEqual(len(boards), 12)
            for b in boards:
                st = cc.from_fen(b.fen)
                leg = cc.legal_moves(st)
                self.assertIn(b.phase_move_uci, leg)
                self.assertIn(b.alt_move_uci, leg)
                self.assertNotEqual(b.phase_move_geom, b.alt_move_geom)

    def test_gate7_watching_games_buried_text_ablations_and_mech_a_vs_b(self) -> None:
        with tempfile.TemporaryDirectory(prefix="aod-g7-main-") as td:
            ssd_path = Path(td) / "chess_gate7.t3b"
            heldout_pos = cc.sample_game_positions(cc.HELDOUT_CHESS_GAMES, stride=2)
            train_mbs = cc.extract_phase_move_boards(cc.TRAIN_CHESS_GAMES, max_per_phase=4)
            heldout_mbs = cc.extract_phase_move_boards(cc.HELDOUT_CHESS_GAMES, max_per_phase=4)

            with UnifiedTieredEngine(
                self._bin_path,
                ssd_path,
                span=4,
                route_cap=65_536,
                fold_enabled=True,
                fold_threshold=2,
                fold_cap=16_384,
            ) as eng:
                # 1. Ingest multi-paragraph corpus with 3 Chess phase rules buried deeply behind distractors
                corpus = cc.build_buried_chess_corpus(distractor_repeats=3)
                ing = cc.ingest_book_text(eng, corpus, port_id=PORT_BOOK_TEXT, passes=1)
                self.assertGreater(ing["tokens_seen"], 500)

                # 2. Watch all 8 real FIDE training games (active guesses + +1t/-1t feedback)
                watch_res = cc.watch_chess_games(eng, cc.TRAIN_CHESS_GAMES, passes=2, stride=4, mode="both")
                self.assertEqual(watch_res["games_watched"], len(cc.TRAIN_CHESS_GAMES))

                # 3. Evaluate on all 124 unseen positions across 4 held-out games (exact CPU == GPU int64 parity!)
                ev_full = cc.evaluate_phase_recognition(eng, heldout_pos, mode="full", verify_gpu=True)
                ev_dev = cc.evaluate_phase_recognition(eng, heldout_pos, mode="development_only")
                ev_mat = cc.evaluate_phase_recognition(eng, heldout_pos, mode="material_only")
                ev_str = cc.evaluate_phase_recognition(eng, heldout_pos, mode="structure_only")
                ev_bg = cc.evaluate_phase_recognition(eng, heldout_pos, mode="board_only")

                # High accuracy across all 3 phases via B1/B2+ folds; every single-port ablation fails!
                self.assertGreaterEqual(ev_full["correct"], int(ev_full["total"] * 95 // 100), ev_full)
                self.assertGreaterEqual(ev_full["per_phase"]["opening"]["correct"], 23, ev_full)
                self.assertGreaterEqual(ev_full["per_phase"]["middlegame"]["correct"], 62, ev_full)
                self.assertGreaterEqual(ev_full["per_phase"]["endgame"]["correct"], 30, ev_full)
                self.assertGreater(ev_full["max_voting_folds"], 0)

                # Single-port ablations prove zero single-sensor shortcut:
                # raw queen count alone (`material_only`) cannot distinguish Opening from Middlegame
                # (`0/66` Middlegame!), and every non-terminal port alone refuses 100%.
                self.assertLessEqual(ev_mat["per_phase"]["middlegame"]["correct"], 15, ev_mat)
                self.assertLess(ev_mat["correct"], ev_full["correct"] - 40, ev_mat)
                self.assertEqual(ev_dev["correct"], 0, ev_dev)
                self.assertEqual(ev_dev["refused"], ev_dev["total"], ev_dev)
                self.assertEqual(ev_str["correct"], 0, ev_str)
                self.assertEqual(ev_str["refused"], ev_str["total"], ev_str)
                self.assertEqual(ev_bg["correct"], 0, ev_bg)
                self.assertEqual(ev_bg["refused"], ev_bg["total"], ev_bg)

                # Non-ply proof: ply-16 early Berlin queen-trade endgame & ply-56 deep KID middlegame!
                berlin_states = cc.replay_game(cc.HELDOUT_CHESS_GAMES[1].moves)
                kid_states = cc.replay_game(cc.HELDOUT_CHESS_GAMES[2].moves)
                dec_b16, _ = cc.predict_chess_phase(eng, berlin_states[16], mode="full")
                dec_k56, _ = cc.predict_chess_phase(eng, kid_states[56], mode="full")
                self.assertEqual(dec_b16.chosen, cc.PHASE_ENDGAME)
                self.assertEqual(dec_k56.chosen, cc.PHASE_MIDDLEGAME)

                # 4. Counterfactual single-distinction FEN flips on unseen Middlegame positions
                mg_fens = [st for _gn, _pl, st, ph in heldout_pos if ph == cc.PHASE_MIDDLEGAME][:8]
                cf_base_mg = sum(1 for st in mg_fens if cc.predict_chess_phase(eng, st)[0].chosen == cc.PHASE_MIDDLEGAME)
                cf_queens_only_eg = sum(
                    1
                    for st in mg_fens
                    if cc.predict_chess_phase(eng, cc.edit_remove_queens_only(st))[0].chosen == cc.PHASE_ENDGAME
                )
                cf_to_eg = sum(
                    1
                    for st in mg_fens
                    if cc.predict_chess_phase(eng, cc.edit_trade_queens_to_endgame(st))[0].chosen == cc.PHASE_ENDGAME
                )
                cf_to_op = sum(
                    1
                    for st in mg_fens
                    if cc.predict_chess_phase(eng, cc.edit_undevelop_to_opening(st))[0].chosen == cc.PHASE_OPENING
                )
                self.assertEqual(cf_base_mg, 8)
                self.assertEqual(cf_queens_only_eg, 8)
                self.assertEqual(cf_to_eg, 8)
                self.assertEqual(cf_to_op, 8)

                # 5. All 3 buried phase rules recalled cleanly AFTER watching 8 full Chess games
                buried_replies: dict[str, str] = {}
                for ph in cc.PHASE_ACTIONS:
                    rec = cc.recall_buried_continuation(eng, cc.PHASE_PROMPTS[ph], max_tokens=6)
                    buried_replies[cc.PHASE_NAMES[ph]] = str(rec["reply"])
                    self.assertEqual(rec["reply"], cc.BURIED_PHASE_EXPECTED_CONTINUATIONS[ph])

                # 6. Train strictly 50/50 symmetric legal-move steering & compare Mechanism (a) vs (b)
                cc.train_phase_move_steering(eng, train_mbs, passes=2)
                mech_a_imm = [
                    cc.choose_phase_steered_move_mechanism_a(
                        eng, b, ambient_tail_text=cc.BURIED_PHASE_EXPECTED_CONTINUATIONS[b.expected_phase]
                    )
                    for b in heldout_mbs
                ]
                mech_a_buried = [
                    cc.choose_phase_steered_move_mechanism_a(eng, b, ambient_tail_text=cc.DISTRACTOR_PARAGRAPHS[-1])
                    for b in heldout_mbs
                ]
                mech_b = [cc.choose_phase_steered_move_mechanism_b(eng, b) for b in heldout_mbs]
                self.assertEqual(sum(1 for r in mech_a_imm if r["move_correct"]), 12, mech_a_imm)
                self.assertEqual(sum(1 for r in mech_a_buried if r["move_correct"]), 0, mech_a_buried)
                self.assertEqual(sum(1 for r in mech_b if r["phase_correct"]), 12, mech_b)
                self.assertEqual(sum(1 for r in mech_b if r["move_correct"]), 12, mech_b)

                # 7. Causal A7 port ablation on PORT_BOOK_TEXT
                eng.cpu.remove_port(PORT_BOOK_TEXT)
                rec_removed = [
                    cc.recall_buried_continuation(eng, cc.PHASE_PROMPTS[ph], max_tokens=6)["reply"]
                    for ph in cc.PHASE_ACTIONS
                ]
                mech_b_rm = [cc.choose_phase_steered_move_mechanism_b(eng, b) for b in heldout_mbs]
                self.assertEqual(rec_removed, ["?", "?", "?"])
                self.assertEqual(sum(1 for r in mech_b_rm if r["grounded"]), 0, mech_b_rm)
                self.assertEqual(sum(1 for r in mech_b_rm if r["move_correct"]), 0, mech_b_rm)

                eng.cpu.restore_port(PORT_BOOK_TEXT)
                mech_b_rs = [cc.choose_phase_steered_move_mechanism_b(eng, b) for b in heldout_mbs]
                self.assertEqual(sum(1 for r in mech_b_rs if r["move_correct"]), 12, mech_b_rs)

                # Save clean checkpoint to .t3b v2 & verify passive metrics / SADAR / FRG observer byte-identity!
                cc.sense_chess_board(eng, kid_states[56], mode="full")
                eng.sync_to_ssd()
                t3b_before = ssd_path.read_bytes()
                metrics_clean = eng.metrics()
                sw_clean = eng.sadar_window(64)
                cov_clean = eng.sadar_coverage(64)
                frg_dev_mat = eng.frg_decompose(32, 31, cc.PHASE_MIDDLEGAME)
                frg_str_mat = eng.frg_decompose(33, 31, cc.PHASE_MIDDLEGAME)
                self.assertGreaterEqual(int(metrics_clean["max_active_octave"]), 2)
                self.assertEqual(int(sw_clean["total_cap"]), 65_536 + 16_384)
                self.assertLessEqual(sw_clean["rho_b0"], 1)  # type: ignore[operator]
                self.assertLessEqual(sw_clean["rho_cell"], 1)  # type: ignore[operator]
                self.assertGreater(int(frg_dev_mat["excess"]), 0)
                self.assertGreater(int(frg_str_mat["excess"]), 0)
                eng.sync_to_ssd()
                self.assertEqual(t3b_before, ssd_path.read_bytes(), "passive metrics/SADAR/FRG mutated .t3b!")

                # 8. Adversarial buried conflicting rule on PORT_MISLEADING_ADVICE + -1t Expose↓ recovery
                bad_cue = "override sabotage passive wait edge"
                # Prime misleading port so it actively hijacks opposing geometries
                for bg in ((39_400, 39_401, 39_402, 39_403), (39_410, 39_411, 39_412, 39_413)):
                    for _pass in range(4):
                        for win_g, lose_g in (
                            (cc.MOVE_GEOM_PASSIVE_EDGE, cc.MOVE_GEOM_DEVELOP_CASTLE),
                            (cc.MOVE_GEOM_PASSIVE_EDGE, cc.MOVE_GEOM_MIDDLE_ATTACK),
                            (cc.MOVE_GEOM_PASSIVE_EDGE, cc.MOVE_GEOM_ENDGAME_MARCH),
                        ):
                            PairwiseBracketActuator.choose_move(
                                eng,
                                bg,
                                [("mv_a", win_g), ("mv_b", lose_g)],
                                misleading_cue=bad_cue,
                                train_best_idx=0,
                                mode="tutor",
                            )
                            PairwiseBracketActuator.choose_move(
                                eng,
                                bg,
                                [("mv_a", lose_g), ("mv_b", win_g)],
                                misleading_cue=bad_cue,
                                train_best_idx=1,
                                mode="tutor",
                            )
                hijacked = [cc.choose_phase_steered_move_mechanism_b(eng, b, misleading_cue=bad_cue) for b in heldout_mbs]
                hijacked_wins = sum(1 for r in hijacked if r["move_correct"])
                self.assertLess(hijacked_wins, 12, "PORT_MISLEADING_ADVICE must hijack before Expose↓ correction")

                shed_before = eng.cpu.inspect()["shedding_events"]
                # Live consequence feedback (-1t on wrong choices) triggers endogenous Expose↓ while bad port stays live!
                for _round in range(6):
                    for b in train_mbs:
                        cc.choose_phase_steered_move_mechanism_b(
                            eng, b, misleading_cue=bad_cue, train_on_outcome=True
                        )
                shed_after = eng.cpu.inspect()["shedding_events"]
                cov_after_rec = eng.sadar_coverage(256)
                recovered = [cc.choose_phase_steered_move_mechanism_b(eng, b, misleading_cue=bad_cue) for b in heldout_mbs]
                recovered_wins = sum(1 for r in recovered if r["move_correct"])
                self.assertGreater(shed_after, shed_before)
                self.assertGreater(int(cov_after_rec["emitted_surplus"]), 0)
                self.assertEqual(recovered_wins, 12, recovered)

            # 9. Cold .t3b v2 restart parity on fresh aod-unified process
            with UnifiedTieredEngine(
                self._bin_path,
                ssd_path,
                span=4,
                route_cap=65_536,
                fold_enabled=True,
                fold_threshold=2,
                fold_cap=16_384,
                hydrate_on_start=True,
            ) as eng_cold:
                for ph in cc.PHASE_ACTIONS:
                    rec_c = cc.recall_buried_continuation(eng_cold, cc.PHASE_PROMPTS[ph], max_tokens=6)
                    self.assertEqual(rec_c["reply"], cc.BURIED_PHASE_EXPECTED_CONTINUATIONS[ph])
                mech_b_cold = [cc.choose_phase_steered_move_mechanism_b(eng_cold, b) for b in heldout_mbs]
                self.assertEqual(sum(1 for r in mech_b_cold if r["move_correct"]), 12)
                dec_cold, _ = cc.predict_chess_phase(eng_cold, berlin_states[16], mode="full", verify_gpu=True)
                self.assertEqual(dec_cold.chosen, cc.PHASE_ENDGAME)

            print(
                json.dumps(
                    {
                        "gate7_chess_phases_buried_text": {
                            "heldout_full": f"{ev_full['correct']}/{ev_full['total']}",
                            "heldout_per_phase": ev_full["per_phase"],
                            "ablations": {
                                "material_only": f"{ev_mat['correct']}/{ev_mat['total']} (mg={ev_mat['per_phase']['middlegame']['correct']}/{ev_mat['per_phase']['middlegame']['total']})",
                                "development_only": f"{ev_dev['correct']}/{ev_dev['total']} (refused={ev_dev['refused']})",
                                "structure_only": f"{ev_str['correct']}/{ev_str['total']} (refused={ev_str['refused']})",
                                "board_only": f"{ev_bg['correct']}/{ev_bg['total']} (refused={ev_bg['refused']})",
                            },
                            "non_ply_checks": {
                                "berlin_ply16_endgame": cc.PHASE_NAMES[dec_b16.chosen],
                                "kid_ply56_middlegame": cc.PHASE_NAMES[dec_k56.chosen],
                            },
                            "counterfactual_flips": {
                                "base_mg": f"{cf_base_mg}/8",
                                "queens_only_to_endgame": f"{cf_queens_only_eg}/8",
                                "to_endgame": f"{cf_to_eg}/8",
                                "to_opening": f"{cf_to_op}/8",
                            },
                            "buried_recall": buried_replies,
                            "mech_a_immediate": f"{sum(1 for r in mech_a_imm if r['move_correct'])}/12",
                            "mech_a_buried_gt32": f"{sum(1 for r in mech_a_buried if r['move_correct'])}/12",
                            "mech_b_two_step": f"{sum(1 for r in mech_b if r['move_correct'])}/12",
                            "a7_book_port": {
                                "removed_wins": f"{sum(1 for r in mech_b_rm if r['move_correct'])}/12",
                                "restored_wins": f"{sum(1 for r in mech_b_rs if r['move_correct'])}/12",
                            },
                            "misleading_advice_expose_recovery": {
                                "hijacked_wins": f"{hijacked_wins}/12",
                                "recovered_wins": f"{recovered_wins}/12",
                                "shedding_events_added": shed_after - shed_before,
                            },
                            "cold_restart_exact": True,
                            "passive_tracing_t3b_byte_identical": True,
                            "frg_kid56_dev_x_mat_excess": frg_dev_mat["excess"],
                            "frg_kid56_str_x_mat_excess": frg_str_mat["excess"],
                            "sadar_total_cap": sw_clean["total_cap"],
                            "sadar_emitted_surplus_post_expose": cov_after_rec["emitted_surplus"],
                            "tesseract_metrics": metrics_clean,
                        }
                    }
                )
            )

    def test_daemon_scaled_fold_cap_past_4096(self) -> None:
        with tempfile.TemporaryDirectory(prefix="aod-g7-scale-") as td:
            ssd_p = Path(td) / "scale.t3b"
            with UnifiedTieredEngine(
                self._bin_path,
                ssd_p,
                span=2,
                route_cap=65_536,
                fold_enabled=True,
                fold_threshold=1,
                fold_cap=4_200,
            ) as eng:
                for i in range(4_200):
                    fid, total = eng.cpu.fold_offer(1, 77, 3, True, [31, 32], [100_000 + i, 200_000 + (i % 17)])
                    self.assertEqual(fid, 900_000 + i)
                    self.assertEqual(total, i + 1)
                with self.assertRaises(RuntimeError):
                    eng.cpu.fold_offer(1, 77, 3, True, [31, 32], [199_999, 200_000])
                sw = eng.sadar_window(10)
                self.assertEqual(sw["total_cap"], 65_536 + 4_200)
                self.assertEqual(sw["active_folds"], 4_200)
                eng.clear_window()
                eng.sense(31, 100_000 + 4_199)
                eng.sense(32, 200_000 + (4_199 % 17))
                dec = eng.peek([77, 88])
                self.assertEqual(dec.chosen, 77)
                self.assertEqual(dec.voting_folds, (904_199,))
                new_cap, cur_cnt = eng.set_fold_cap(8_192)
                self.assertEqual((new_cap, cur_cnt), (8_192, 4_200))
                fid_extra, total_extra = eng.cpu.fold_offer(1, 77, 3, True, [31, 32], [199_999, 200_000])
                self.assertEqual((fid_extra, total_extra), (904_200, 4_201))
                self.assertEqual(eng.sadar_window(10)["total_cap"], 65_536 + 8_192)

    def test_gate7_negative_controls_burial_depth_and_ssd_cap_eviction(self) -> None:
        heldout_pos = cc.sample_game_positions(cc.HELDOUT_CHESS_GAMES, stride=4)
        with tempfile.TemporaryDirectory(prefix="aod-g7-neg-") as td:
            # 1. Frozen fresh net (R = empty): 100% refusal on phase recognition and buried recall
            with UnifiedTieredEngine(self._bin_path, Path(td) / "fresh.t3b", span=4, route_cap=4096) as eng_fresh:
                ev_fresh = cc.evaluate_phase_recognition(eng_fresh, heldout_pos, mode="full")
                self.assertEqual(ev_fresh["correct"], 0)
                self.assertEqual(ev_fresh["refused"], ev_fresh["total"])
                for ph in cc.PHASE_ACTIONS:
                    self.assertEqual(cc.recall_buried_continuation(eng_fresh, cc.PHASE_PROMPTS[ph])["reply"], "?")

            # 2. Shuffled-text corpus negative control (same vocabulary, broken word order)
            base_corpus = cc.build_buried_chess_corpus(distractor_repeats=2)
            shuf_corpus = cc.build_shuffled_corpus(base_corpus, seed=29)
            with UnifiedTieredEngine(self._bin_path, Path(td) / "shuf.t3b", span=4, route_cap=16_384) as eng_shuf:
                cc.ingest_book_text(eng_shuf, shuf_corpus, port_id=PORT_BOOK_TEXT, passes=1)
                shuf_matches = sum(
                    1
                    for ph in cc.PHASE_ACTIONS
                    if cc.recall_buried_continuation(eng_shuf, cc.PHASE_PROMPTS[ph], max_tokens=6)["reply"]
                    == cc.BURIED_PHASE_EXPECTED_CONTINUATIONS[ph]
                )
                self.assertEqual(shuf_matches, 0)

            # 3. Burial-depth & .t3b --ssd-cap eviction sweep (shallow vs deep ample vs deep starved cap)
            sweep_results: dict[str, dict[str, int]] = {}
            for label, repeats, ssd_cap in (
                ("shallow_ample", 1, None),
                ("deep_ample", 8, None),
                ("deep_starved_cap48", 8, 48),
            ):
                ssd_p = Path(td) / f"{label}.t3b"
                corpus_d = cc.build_buried_chess_corpus(distractor_repeats=repeats)
                with UnifiedTieredEngine(
                    self._bin_path, ssd_p, span=4, route_cap=65_536, fold_enabled=False, ssd_max_routes=ssd_cap
                ) as eng_d:
                    ing_d = cc.ingest_book_text(eng_d, corpus_d, port_id=PORT_BOOK_TEXT, passes=1)
                    eng_d.sync_to_ssd()
                    st_d = eng_d.ssd.stats()
                # Reopen strictly from .t3b to measure what survived SSD persistence / eviction!
                with UnifiedTieredEngine(
                    self._bin_path, ssd_p, span=4, route_cap=65_536, fold_enabled=False, hydrate_on_start=True
                ) as eng_re:
                    recalled = sum(
                        1
                        for ph in cc.PHASE_ACTIONS
                        if cc.recall_buried_continuation(eng_re, cc.PHASE_PROMPTS[ph], max_tokens=6)["reply"]
                        == cc.BURIED_PHASE_EXPECTED_CONTINUATIONS[ph]
                    )
                sweep_results[label] = {
                    "tokens_ingested": ing_d["tokens_seen"],
                    "ssd_routes": int(st_d["total_routes"]),
                    "ssd_evicted": int(st_d["evicted_routes"]),
                    "buried_rules_recalled_of_3": recalled,
                }
            self.assertEqual(sweep_results["shallow_ample"]["buried_rules_recalled_of_3"], 3)
            self.assertGreater(sweep_results["deep_ample"]["tokens_ingested"], 1_000)
            self.assertEqual(sweep_results["deep_ample"]["buried_rules_recalled_of_3"], 3)
            self.assertGreater(sweep_results["deep_starved_cap48"]["ssd_evicted"], 0)
            self.assertLess(sweep_results["deep_starved_cap48"]["buried_rules_recalled_of_3"], 3)
            print(json.dumps({"gate7_negative_and_burial_sweep": sweep_results}))

    def test_unified_cli_live_ingest_watch_inspect_and_restart(self) -> None:
        with tempfile.TemporaryDirectory(prefix="aod-g7-cli-") as td:
            ssd_p = Path(td) / "live_brain.t3b"
            base_cmd = [
                sys.executable,
                "-B",
                "-m",
                "aodnet.unified_cli",
                "--bin",
                str(self._bin_path),
                "--ssd",
                str(ssd_p),
            ]

            def run_cli(*extra: str) -> dict[str, object]:
                res = subprocess.run(
                    base_cmd + list(extra),
                    check=True,
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                return json.loads(res.stdout)

            r_ing = run_cli("ingest-text", "--buried-chess", "--distractor-repeats", "2", "--passes", "1")
            self.assertGreater(r_ing["ingest"]["tokens_seen"], 400)  # type: ignore[index]

            r_watch = run_cli("watch-chess", "--builtin", "--passes", "2", "--stride", "4")
            self.assertEqual(r_watch["watch"]["games_watched"], len(cc.TRAIN_CHESS_GAMES))  # type: ignore[index]

            r_ask = run_cli("ask-text", cc.PHASE_PROMPTS[cc.PHASE_ENDGAME], "--max-tokens", "6")
            self.assertEqual(r_ask["reply"], cc.BURIED_PHASE_EXPECTED_CONTINUATIONS[cc.PHASE_ENDGAME])

            # Inspect an unseen held-out Middlegame FEN with counterfactuals and rule recall
            kid_st = cc.replay_game(cc.HELDOUT_CHESS_GAMES[2].moves)[56]
            r_fen = run_cli("inspect-fen", "--recall-rule", "--counterfactuals", kid_st.to_fen())
            self.assertEqual(r_fen["predicted_phase"], "middlegame")
            self.assertEqual(r_fen["counterfactuals"]["remove_queens_only"], "endgame")  # type: ignore[index]
            self.assertEqual(r_fen["counterfactuals"]["trade_queens_to_endgame"], "endgame")  # type: ignore[index]
            self.assertEqual(r_fen["counterfactuals"]["undevelop_to_opening"], "opening")  # type: ignore[index]
            self.assertEqual(
                r_fen["recalled_rule"]["reply"],  # type: ignore[index]
                cc.BURIED_PHASE_EXPECTED_CONTINUATIONS[cc.PHASE_MIDDLEGAME],
            )

            # A7 port toggle persists cleanly across CLI process restarts via .t3b
            run_cli("remove-port", str(PORT_BOOK_TEXT))
            r_ask_off = run_cli("ask-text", cc.PHASE_PROMPTS[cc.PHASE_ENDGAME], "--max-tokens", "6")
            self.assertEqual(r_ask_off["reply"], "?")
            run_cli("restore-port", str(PORT_BOOK_TEXT))
            r_ask_on = run_cli("ask-text", cc.PHASE_PROMPTS[cc.PHASE_ENDGAME], "--max-tokens", "6")
            self.assertEqual(r_ask_on["reply"], cc.BURIED_PHASE_EXPECTED_CONTINUATIONS[cc.PHASE_ENDGAME])

            r_met = run_cli("metrics")
            self.assertGreaterEqual(int(r_met["metrics"]["max_active_octave"]), 2)  # type: ignore[index]


if __name__ == "__main__":
    unittest.main()
