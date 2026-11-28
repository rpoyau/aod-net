"""AΩD-Net v5 4-Gate Verification & Causal "Learn-to-Learn" Benchmark Suite.

Verifies the unified domain-agnostic Pure-Wave `.dec` engine (`kernel/unified.dec` +
`kernel/unified_daemon.dec`) paired with exact-`int64` `GpuUnifiedSlab` and `.t3b` v2
Ternary Branching SSD persistence across four strict gates:

- Gate 1: Canonical AΩD `A0-A16` structural & hostile controls (`A9` cancellation
  operativity surviving `rest_consolidate` and `.t3b` cold restart, `A7` dropout without
  erasure, `A11-A12` proprioceptive ticket rejection, `A15-A16` mindfulness stabilization,
  zero domain logic in `SELF`, and 1D self-return lag regulation + `.t3b` split-resume).
- Gate 2: `A8`/`A17` two-level respooling (`B0 -> B1 -> B2`), `R04-NEW-041` local impostor
  rejection, independent causal interventions at both scales, `Exoshedding -> Expose↓`
  preserving inner structure, and bit-identical CPU `.dec` == GPU `int64` == `.t3b` parity.
- Gate 3: One live `aod-unified` playing Hot Mary + Tic-Tac-Toe + pairwise-bracket
  Chess/Checkers (including same-position word-steered `knight b1-a3` vs `bishop f1-b5`)
  + reading kindergarten books/rules, persisted & verified across `.t3b` cold restart.
- Gate 4: 4-Arm Causal "Learn-to-Learn" win-rate experiment on held-out unseen boards
  (`actual` vs `remove_port(text/search)` vs `flat_B0_only` vs `misleading_advice`
  endogenous `Exoshedding -> Expose↓` recovery) + `own`/`tutor`/`both` FIFO capacity sweep.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from aodnet.curriculum import GAME_INSTRUCTIONS, KINDERGARTEN_READERS
from aodnet.unified import (
    FEAT_BISHOP_DIAG,
    FEAT_CHECKERS_JUMP,
    FEAT_CHECKERS_STEP,
    FEAT_KNIGHT_LEAP,
    FEAT_PAWN_EN_PASSANT,
    FEAT_ROOK_STRAIGHT,
    PORT_BOOK_TEXT,
    PORT_CHESS_BOARD,
    PORT_HOT_MARY,
    PORT_MISLEADING_ADVICE,
    PORT_REGULATOR_1D,
    PORT_SEARCH_PROXY,
    PORT_TTT_BOARD,
    TACTICAL_RULES,
    HotMaryWorld,
    PairwiseBracketActuator,
    Regulator1DWorld,
    TicTacToeWorld,
    UnifiedTieredEngine,
    compute_reos_price,
    create_tactical_search_proxy,
    make_board_bg,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEC_DIR = Path(os.environ.get("AOD_DEC_DIR", str(REPO_ROOT.parent / "aod-dec")))


def _ensure_unified_binary(build_dir: Path) -> Path:
    bin_path = build_dir / "aod-unified"
    if not bin_path.exists():
        build_sh = REPO_ROOT / "net-host" / "build-unified.sh"
        subprocess.run(
            [str(build_sh), str(DEFAULT_DEC_DIR), str(bin_path)],
            cwd=str(REPO_ROOT),
            check=True,
        )
    return bin_path


class UnifiedV5RespoolTest(unittest.TestCase):
    _tmp_ctx: tempfile.TemporaryDirectory[str]
    _work_dir: Path
    _bin_path: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_ctx = tempfile.TemporaryDirectory(prefix="aod-net-v5-")
        cls._work_dir = Path(cls._tmp_ctx.name)
        cls._bin_path = _ensure_unified_binary(cls._work_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_ctx.cleanup()

    # ------------------------------------------------------------------
    # GATE 1: Canonical A0-A16 Invariants & 1D Lag Self-Return Control
    # ------------------------------------------------------------------
    def test_gate1_canonical_invariants_and_lag_regulator(self) -> None:
        # 1a. Zero domain/task logic inside SELF (.dec kernel & daemon)
        forbidden = re.compile(
            r"\b(chess|knight|bishop|checkers|hot_mary|marie|tic_tac|ttt|cue_gain|piece_view)\b",
            re.IGNORECASE,
        )
        for rel in ("kernel/unified.dec", "kernel/unified_daemon.dec"):
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIsNone(forbidden.search(text), f"domain term leaked into SELF file {rel}")

        ssd_a9 = self._work_dir / "gate1_a9.t3b"
        with UnifiedTieredEngine(self._bin_path, ssd_a9, span=4, fold_enabled=False) as eng:
            # 1b. A11-A12 Proprioceptive ticket discipline
            eng.sense(1, 101)
            dec1, aid1 = eng.act([10, 20], fallback_first=True)
            self.assertEqual(aid1, 1)
            self.assertEqual(dec1.chosen, 10)
            self.assertTrue(eng.cpu.act_raw([10, 20], fallback_first=True).startswith("ERR pending_ticket"))
            self.assertTrue(eng.cpu.return_raw(999, 10, 1).startswith("ERR invalid_ticket"))
            ret1 = eng.return_action(aid1, 10, 1)
            self.assertEqual(ret1["prop_res"], 0)
            self.assertTrue(eng.cpu.return_raw(aid1, 10, 1).startswith("ERR invalid_ticket"))

            # 1c. A7 Dropout without erasure: (1 -> active, 2 -> unavailable/refusal, 3 -> restored)
            self.assertEqual(eng.verify_gpu_parity([10, 20]).chosen, 10)
            eng.cpu.set_port_available(1, False)
            self.assertEqual(eng.verify_gpu_parity([10, 20]).chosen, -1)
            routes_during_drop = [cnt for pid, _a, _av, cnt in eng.cpu.port_ids() if pid == 1][0]
            self.assertGreater(routes_during_drop, 0)
            eng.cpu.set_port_available(1, True)
            self.assertEqual(eng.verify_gpu_parity([10, 20]).chosen, 10)

            # 1d. A9 Cancellation operativity: +6 on port 2 and -6 on port 3 -> aggregate 0, BOTH operative!
            eng.clear_window()
            eng.cpu.import_route(2, [501], 7, 6)
            eng.cpu.import_route(3, [501], 7, -6)
            eng.sense(2, 501)
            dec_cancel = eng.verify_gpu_parity([7])
            self.assertEqual(dec_cancel.chosen, -1)
            self.assertEqual(dec_cancel.best_score, 0)
            p2 = eng.cpu.probe_port(2, [7])
            p3 = eng.cpu.probe_port(3, [7])
            self.assertEqual(p2["score_changed"], 1)
            self.assertEqual(p3["score_changed"], 1)
            self.assertEqual(p3["choice_changed"], 1)
            self.assertEqual(sorted(eng.cpu.operative_ports([7])), [2, 3])
            # Must survive rest_consolidate without pruning cancelling candidate 7!
            eng.cpu.rest(consolidate=True)
            self.assertEqual(sorted(eng.cpu.operative_ports([7])), [2, 3])
            eng.sync_to_ssd()

        # Verify A9 survives .t3b cold restart into a brand-new daemon process!
        with UnifiedTieredEngine(self._bin_path, ssd_a9, span=4, fold_enabled=False, hydrate_on_start=True) as eng_cold:
            eng_cold.sense(2, 501)
            dec_cold = eng_cold.verify_gpu_parity([7])
            self.assertEqual(dec_cold.chosen, -1)
            self.assertEqual(dec_cold.best_score, 0)
            self.assertEqual(sorted(eng_cold.cpu.operative_ports([7])), [2, 3])

            # 1e. A15-A16 Mindfulness probe under low burden vs overload + rest recovery
            rp0 = eng_cold.cpu.rest_probe()
            self.assertEqual(rp0["no_delay_stable"], 1)
            self.assertEqual(rp0["extra_delay_stable"], 0)
            for k in range(6):
                eng_cold.clear_window()
                eng_cold.sense(9, 800 + k)
                _d, aid = eng_cold.act([33, 34], fallback_first=True)
                eng_cold.return_action(aid, 33, -1)
            rp_hi = eng_cold.cpu.rest_probe()
            self.assertEqual(rp_hi["want_rest"], 1)
            self.assertEqual(rp_hi["no_delay_stable"], 0)
            eng_cold.cpu.rest(consolidate=False)
            eng_cold.cpu.rest(consolidate=False)
            eng_cold.cpu.rest(consolidate=False)
            rp_rec = eng_cold.cpu.rest_probe()
            self.assertEqual(rp_rec["no_delay_stable"], 1)

        # 1f. 1D Self-Return Lag Regulator (64 cuts: learning vs neutral + exact .t3b split-resume at cut 32)
        ssd_learn = self._work_dir / "gate1_reg_learn.t3b"
        ssd_neut = self._work_dir / "gate1_reg_neut.t3b"
        ssd_split = self._work_dir / "gate1_reg_split.t3b"

        world_learn = Regulator1DWorld(target=-1, lag=2)
        traj_learn: list[int] = []
        with UnifiedTieredEngine(self._bin_path, ssd_learn, span=2, fold_enabled=False) as eng_l:
            for _ in range(64):
                _a, pos, _o = world_learn.step(eng_l, neutral_feedback=False)
                traj_learn.append(pos)

        world_neut = Regulator1DWorld(target=-1, lag=2)
        traj_neut: list[int] = []
        with UnifiedTieredEngine(self._bin_path, ssd_neut, span=2, fold_enabled=False) as eng_n:
            for _ in range(64):
                _a, pos, _o = world_neut.step(eng_n, neutral_feedback=True)
                traj_neut.append(pos)

        # Split-resume: save at cut 32 -> cold restart -> run cuts 33..64 -> must match traj_learn bit-for-bit!
        world_split = Regulator1DWorld(target=-1, lag=2)
        traj_split: list[int] = []
        with UnifiedTieredEngine(self._bin_path, ssd_split, span=2, fold_enabled=False) as eng_s1:
            for _ in range(32):
                _a, pos, _o = world_split.step(eng_s1, neutral_feedback=False)
                traj_split.append(pos)
            eng_s1.sync_to_ssd()
        with UnifiedTieredEngine(
            self._bin_path, ssd_split, span=2, fold_enabled=False, hydrate_on_start=True
        ) as eng_s2:
            for _ in range(32):
                _a, pos, _o = world_split.step(eng_s2, neutral_feedback=False)
                traj_split.append(pos)

        tail_min, tail_max = min(traj_learn[-16:]), max(traj_learn[-16:])
        self.assertGreaterEqual(tail_min, -8, f"learning regulator drifted too low: {traj_learn[-16:]}")
        self.assertLessEqual(tail_max, 2, f"learning regulator drifted too high: {traj_learn[-16:]}")
        self.assertLessEqual(traj_neut[-1], -60, f"neutral control did not drift: {traj_neut[-1]}")
        self.assertEqual(traj_split, traj_learn, "split-resume at cut 32 diverged from continuous run")
        print(
            json.dumps(
                {
                    "gate1": {
                        "a9_cancellation_survives_consolidate_and_t3b": True,
                        "a7_dropout_without_erasure": True,
                        "a11_a12_proprioceptive_tickets": True,
                        "a15_a16_mindfulness_rc010": True,
                        "reg_1d_learn_final16_range": [tail_min, tail_max],
                        "reg_1d_neutral_final_pos": traj_neut[-1],
                        "reg_1d_split_resume_exact": traj_split == traj_learn,
                    }
                }
            )
        )

    # ------------------------------------------------------------------
    # GATE 2: A8/A17 Two-Level Respooling (B0 -> B1 -> B2) & Exoshedding
    # ------------------------------------------------------------------
    def test_gate2_two_level_respool_impostor_rejection_and_unspool(self) -> None:
        ssd_path = self._work_dir / "gate2_respool.t3b"
        with UnifiedTieredEngine(self._bin_path, ssd_path, span=2, fold_enabled=True, fold_threshold=2) as eng:
            # B0 base route + two B1 folds + one B2 fold composing both B1 folds
            eng.cpu.import_route(1, [100], 42, 2)
            fid_b1a, _ = eng.cpu.fold_offer(1, 42, 3, True, [2, 1], [200, 100])
            fid_b1b, _ = eng.cpu.fold_offer(1, 42, 3, True, [3, 1], [300, 100])
            # R04-NEW-041 Local Impostor Rejection: scale 1 cannot fold a scale 1 symbol
            self.assertTrue(
                eng.cpu.fold_offer_raw(1, 42, 3, True, [0, 0], [fid_b1a, fid_b1b]).startswith("ERR invalid_fold_offer")
            )
            fid_b2, _ = eng.cpu.fold_offer(2, 42, 4, True, [0, 0], [fid_b1a, fid_b1b])
            # R04-NEW-041 again: scale 2 cannot fold a scale 2 symbol
            self.assertTrue(
                eng.cpu.fold_offer_raw(2, 42, 4, True, [0], [fid_b2]).startswith("ERR invalid_fold_offer")
            )

            # Activate all three ports with distracting contacts between them so B0 only sees [100]
            eng.sense(2, 200)
            eng.sense(3, 300)
            eng.sense(1, 777)
            eng.sense(1, 100)

            dec_all = eng.verify_gpu_parity([42, 99])
            # B0 = 2*1 = 2; B1a = 3*2 = 6; B1b = 3*2 = 6; B2 = 4*3 = 12 -> fold_score = 24, total = 26
            self.assertEqual(dec_all.chosen, 42)
            self.assertEqual(dec_all.b0_score, 2)
            self.assertEqual(dec_all.fold_score, 24)
            self.assertEqual(dec_all.best_score, 26)
            self.assertEqual(dec_all.voting_folds, (fid_b1a, fid_b1b, fid_b2))

            # Independent causal probes at B2 and B1 scales
            pf_b2 = eng.cpu.probe_fold(fid_b2, [42, 99])
            self.assertEqual(pf_b2["score_changed"], 1)
            self.assertEqual(pf_b2["removed_score"], 14)  # 26 - 12 = 14 (B0 + B1a + B1b)
            pf_b1a = eng.cpu.probe_fold(fid_b1a, [42, 99])
            self.assertEqual(pf_b1a["score_changed"], 1)
            self.assertEqual(pf_b1a["removed_score"], 8)  # removing B1a removes B1a (6) + dependent B2 (12) -> 2 + 6 = 8!

            # Exoshedding -> Expose↓ on B2 preserves B1a, B1b, and B0 intact!
            shed = eng.cpu.expose_fold(fid_b2, 5)
            self.assertEqual(shed["surplus"], 5)
            self.assertEqual(shed["inner_count"], 2)
            dec_after_ex2 = eng.verify_gpu_parity([42, 99])
            self.assertEqual(dec_after_ex2.chosen, 42)
            self.assertEqual(dec_after_ex2.b0_score, 2)
            self.assertEqual(dec_after_ex2.fold_score, 12)
            self.assertEqual(dec_after_ex2.voting_folds, (fid_b1a, fid_b1b))

            eng.sync_to_ssd()
            fold_digest_before = eng.ssd.fold_digest_sha256()
            ssd_stats = eng.ssd.stats()
            self.assertEqual(ssd_stats["folds_total"], 3)
            self.assertEqual(ssd_stats["active_folds"], 2)

        # Cold restart from .t3b v2: exact fold state + CPU == GPU parity
        with UnifiedTieredEngine(
            self._bin_path, ssd_path, span=2, fold_enabled=True, fold_threshold=2, hydrate_on_start=True
        ) as eng2:
            self.assertEqual(eng2.ssd.fold_digest_sha256(), fold_digest_before)
            eng2.sense(2, 200)
            eng2.sense(3, 300)
            eng2.sense(1, 777)
            eng2.sense(1, 100)
            dec_cold = eng2.verify_gpu_parity([42, 99])
            self.assertEqual(dec_cold, dec_after_ex2)
            print(
                json.dumps(
                    {
                        "gate2": {
                            "b0_b1_b2_total_score": dec_all.best_score,
                            "b2_probe_removed_score": pf_b2["removed_score"],
                            "b1_probe_cascade_score": pf_b1a["removed_score"],
                            "r04_new_041_impostor_rejected": True,
                            "expose_b2_surplus": shed["surplus"],
                            "after_expose_b2_fold_score": dec_after_ex2.fold_score,
                            "t3b_cold_restart_and_gpu_parity": dec_cold == dec_after_ex2,
                        }
                    }
                )
            )

    def test_gate2b_multi_octave_chain_fusion_ladder_and_tesseract_metrics(self) -> None:
        """Verify endogenous upward chain fusion (B0 -> B1 -> B2 -> B3 -> B4, 5 octaves!),
        top-down hierarchical Exoshedding -> Expose↓ peeling, and exact Tesseract / Octal-Span metrics."""
        ssd_path = self._work_dir / "gate2b_octaves.t3b"
        with UnifiedTieredEngine(
            self._bin_path, ssd_path, span=2, fold_enabled=True, fold_threshold=2
        ) as eng:
            # 8 distinct non-target contacts on port 50 + target contact on port 30:
            # Repeated wins endogenously build: 8 B1 contact fusions -> 4 B2 -> 2 B3 -> 1 B4 chain fusion!
            cue_contacts = [50001 + i for i in range(8)]
            board_contact = 30099
            for _step in range(10):
                eng.clear_window()
                eng.sense_batch(PORT_BOOK_TEXT, cue_contacts)
                eng.sense(PORT_CHESS_BOARD, board_contact)
                _dec, aid = eng.act([77], fallback_first=True)
                eng.return_action(aid, 77, 1)

            m_peak = eng.metrics()
            # Must climb purely endogenously up through B1 (contact fusion) -> B2 -> B3 -> B4 (chain fusion)!
            self.assertEqual(m_peak["max_active_octave"], 4, m_peak)
            self.assertEqual(m_peak["occupied_octaves"], 5, m_peak)  # B0, B1, B2, B3, B4
            self.assertEqual(m_peak["contact_fusions_active"], 8, m_peak)
            self.assertEqual(m_peak["chain_fusions_active"], 7, m_peak)  # 4 B2 + 2 B3 + 1 B4
            self.assertEqual(m_peak["chain_max_rung"], 4, m_peak)
            self.assertEqual(m_peak["rung_histogram"]["B1"], 8)
            self.assertEqual(m_peak["rung_histogram"]["B2"], 4)
            self.assertEqual(m_peak["rung_histogram"]["B3"], 2)
            self.assertEqual(m_peak["rung_histogram"]["B4"], 1)
            self.assertEqual(
                m_peak["tesseract_total_cells"],
                m_peak["b0_cells"] + m_peak["fused_cells_active"],
            )
            self.assertEqual(
                m_peak["q4_tesseract_units"],
                (m_peak["tesseract_total_cells"] + 15) // 16,
            )

            # Verify CPU == GPU int64 exact parity across all 5 octaves (B0..B4)!
            eng.clear_window()
            eng.sense_batch(PORT_BOOK_TEXT, cue_contacts)
            eng.sense(PORT_CHESS_BOARD, board_contact)
            dec_b4 = eng.verify_gpu_parity([77, 88])
            self.assertEqual(dec_b4.chosen, 77)
            self.assertEqual(len(dec_b4.voting_folds), 15)  # 8 B1 + 4 B2 + 2 B3 + 1 B4

            # R04-NEW-041 at octave 4: scale 4 cannot fold a scale 4 cell!
            b4_id = [f.fold_id for f in eng.cpu.export_all_folds() if f.scale == 4][0]
            self.assertTrue(
                eng.cpu.fold_offer_raw(4, 77, 2, True, [0], [b4_id]).startswith("ERR invalid_fold_offer")
            )

            # Persist 5-octave pyramid to .t3b v2 and verify exact cold restart parity!
            eng.sync_to_ssd()

            # Top-down hierarchical Exoshedding -> Expose↓ on loss:
            # Loss #1 peels ONLY B4 (leaving B3, B2, B1, B0 intact!)
            eng.clear_window()
            eng.sense_batch(PORT_BOOK_TEXT, cue_contacts)
            eng.sense(PORT_CHESS_BOARD, board_contact)
            _d_l1, aid_l1 = eng.act([77, 88], fallback_first=True)
            eng.return_action(aid_l1, 77, -1)
            m_after_l1 = eng.metrics()
            self.assertEqual(m_after_l1["max_active_octave"], 3, m_after_l1)
            self.assertEqual(m_after_l1["rung_histogram"]["B4"], 0)
            self.assertEqual(m_after_l1["rung_histogram"]["B3"], 2)
            self.assertEqual(m_after_l1["rung_histogram"]["B2"], 4)
            self.assertEqual(m_after_l1["rung_histogram"]["B1"], 8)

            # Loss #2 peels ONLY B3 (leaving B2, B1, B0 intact!)
            eng.clear_window()
            eng.sense_batch(PORT_BOOK_TEXT, cue_contacts)
            eng.sense(PORT_CHESS_BOARD, board_contact)
            _d_l2, aid_l2 = eng.act([77, 88], fallback_first=True)
            eng.return_action(aid_l2, 77, -1)
            m_after_l2 = eng.metrics()
            self.assertEqual(m_after_l2["max_active_octave"], 2, m_after_l2)
            self.assertEqual(m_after_l2["rung_histogram"]["B3"], 0)
            self.assertEqual(m_after_l2["rung_histogram"]["B2"], 4)
            self.assertEqual(m_after_l2["rung_histogram"]["B1"], 8)

        # Verify 5-octave snapshot cold-restarts bit-for-bit from .t3b v2!
        with UnifiedTieredEngine(
            self._bin_path, ssd_path, span=2, fold_enabled=True, fold_threshold=2, hydrate_on_start=True
        ) as eng_cold:
            m_cold = eng_cold.metrics()
            self.assertEqual(m_cold["max_active_octave"], 4)
            self.assertEqual(m_cold["rung_histogram"], m_peak["rung_histogram"])
            eng_cold.clear_window()
            eng_cold.sense_batch(PORT_BOOK_TEXT, cue_contacts)
            eng_cold.sense(PORT_CHESS_BOARD, board_contact)
            self.assertEqual(eng_cold.verify_gpu_parity([77, 88]), dec_b4)
            print(
                json.dumps(
                    {
                        "gate2b_octaves_and_tesseract": {
                            "peak_metrics": m_peak,
                            "after_loss1_top_peel_octave": m_after_l1["max_active_octave"],
                            "after_loss2_top_peel_octave": m_after_l2["max_active_octave"],
                            "cold_restart_5octave_exact": m_cold["rung_histogram"] == m_peak["rung_histogram"],
                        }
                    }
                )
            )

    # ------------------------------------------------------------------
    # GATE 3: One Live Unified SELF Playing 4 Worlds + Reading Books
    # ------------------------------------------------------------------
    def test_gate3_one_unified_net_four_worlds_and_word_steering(self) -> None:
        ssd_path = self._work_dir / "gate3_unified.t3b"
        with UnifiedTieredEngine(
            self._bin_path, ssd_path, span=4, route_cap=65_536, fold_enabled=True, fold_threshold=2
        ) as eng:
            # 1. Read Kindergarten books & game rules into PORT_BOOK_TEXT (next-word continuation via proprioceptive loop)
            passages = list(KINDERGARTEN_READERS[:6]) + list(GAME_INSTRUCTIONS[:4])
            for passage in passages:
                toks = eng.vocab.encode_text(passage)
                for i in range(1, len(toks)):
                    eng.clear_window()
                    eng.sense_batch(PORT_BOOK_TEXT, toks[max(0, i - 4) : i])
                    _, aid = eng.act([toks[i]], fallback_first=True)
                    eng.return_action(aid, toks[i], 1)

            # 2. Hot Mary thermal panels (train on 8, evaluate on 6 held-out panels!)
            for _epoch in range(2):
                for panel in HotMaryWorld.TRAIN_PANELS:
                    HotMaryWorld.run_panel(
                        eng,
                        panel,
                        train=True,
                        guide_text="choose the cool safe door and avoid the hot burning door",
                    )
            hm_heldout_hits = sum(
                1
                for panel in HotMaryWorld.HELDOUT_PANELS
                if HotMaryWorld.run_panel(
                    eng,
                    panel,
                    train=False,
                    guide_text="choose the cool safe door and avoid the hot burning door",
                )
            )

            # 3. Tic-Tac-Toe full 3x3 arena
            for ep in range(28):
                TicTacToeWorld.play_episode(eng, seed=ep, train=True, guide_mode="tutor" if ep < 10 else "own")
            ttt_eval = [TicTacToeWorld.play_episode(eng, seed=ep, train=False) for ep in range(10)]
            ttt_wins = sum(1 for r in ttt_eval if r == 1)
            ttt_non_losses = sum(1 for r in ttt_eval if r >= 0)

            # 4. Chess & Checkers via PairwiseBracketActuator + same-position word steering!
            for b_id in range(4):
                bg = make_board_bg(b_id)
                for _rule_key, (sentence, win_f, lose_f) in TACTICAL_RULES.items():
                    cands_ab = [("move_a", win_f), ("move_b", lose_f)]
                    PairwiseBracketActuator.choose_move(
                        eng, bg, cands_ab, text_cue=sentence, train_best_idx=0, mode="tutor"
                    )
                    cands_ba = [("move_a", lose_f), ("move_b", win_f)]
                    PairwiseBracketActuator.choose_move(
                        eng, bg, cands_ba, text_cue=sentence, train_best_idx=1, mode="tutor"
                    )

            # Same unseen Chess position, two word instructions -> two different moves!
            unseen_chess_bg = make_board_bg(77)
            chess_cands = [
                ("knight b1-a3", FEAT_KNIGHT_LEAP),
                ("bishop f1-b5", FEAT_BISHOP_DIAG),
            ]
            mv_leap, _idx_l, gr_l = PairwiseBracketActuator.choose_move(
                eng,
                unseen_chess_bg,
                chess_cands,
                text_cue=TACTICAL_RULES["knight_leap"][0],
                train_best_idx=None,
            )
            mv_diag, _idx_d, gr_d = PairwiseBracketActuator.choose_move(
                eng,
                unseen_chess_bg,
                chess_cands,
                text_cue=TACTICAL_RULES["bishop_diag"][0],
                train_best_idx=None,
            )

            # Checkers jump capture on unseen board
            mv_chk, _idx_c, gr_c = PairwiseBracketActuator.choose_move(
                eng,
                make_board_bg(88),
                [("step c3-d4", FEAT_CHECKERS_STEP), ("jump c3-e5", FEAT_CHECKERS_JUMP)],
                text_cue=TACTICAL_RULES["checkers_jump"][0],
                train_best_idx=None,
            )

            # Check kindergarten story continuation retention AFTER playing all games!
            story_toks = eng.vocab.encode_text(KINDERGARTEN_READERS[0])
            eng.clear_window()
            eng.sense_batch(PORT_BOOK_TEXT, story_toks[:4])
            story_dec = eng.verify_gpu_parity()
            story_next_word = eng.vocab.id_to_word.get(story_dec.chosen, "?")

            info = eng.cpu.inspect()
            m_gate3 = eng.metrics()
            eng.sync_to_ssd()
            t3_stats = eng.ssd.stats()

        # Cold restart from .t3b v2 and verify all retained abilities on a fresh aod-unified process!
        with UnifiedTieredEngine(
            self._bin_path, ssd_path, span=4, route_cap=65_536, fold_enabled=True, fold_threshold=2, hydrate_on_start=True
        ) as eng_cold:
            mv_leap_cold, _, _ = PairwiseBracketActuator.choose_move(
                eng_cold, unseen_chess_bg, chess_cands, text_cue=TACTICAL_RULES["knight_leap"][0], train_best_idx=None
            )
            mv_diag_cold, _, _ = PairwiseBracketActuator.choose_move(
                eng_cold, unseen_chess_bg, chess_cands, text_cue=TACTICAL_RULES["bishop_diag"][0], train_best_idx=None
            )
            eng_cold.clear_window()
            eng_cold.sense_batch(PORT_BOOK_TEXT, story_toks[:4])
            story_dec_cold = eng_cold.verify_gpu_parity()

        self.assertGreaterEqual(hm_heldout_hits, 5, f"Hot Mary held-out hits too low: {hm_heldout_hits}/6")
        self.assertGreaterEqual(ttt_wins, 7, f"TTT wins too low: {ttt_wins}/10")
        self.assertEqual(mv_leap, "knight b1-a3")
        self.assertEqual(mv_diag, "bishop f1-b5")
        self.assertEqual(mv_chk, "jump c3-e5")
        self.assertTrue(gr_l and gr_d and gr_c)
        self.assertEqual(story_next_word, "down")
        self.assertEqual(mv_leap_cold, "knight b1-a3")
        self.assertEqual(mv_diag_cold, "bishop f1-b5")
        self.assertEqual(story_dec_cold, story_dec)
        print(
            json.dumps(
                {
                    "gate3": {
                        "hot_mary_heldout": f"{hm_heldout_hits}/6",
                        "ttt_eval_wins": f"{ttt_wins}/10",
                        "ttt_eval_non_losses": f"{ttt_non_losses}/10",
                        "chess_same_pos_leap": mv_leap,
                        "chess_same_pos_diag": mv_diag,
                        "checkers_unseen_jump": mv_chk,
                        "story_continuation_retained": story_next_word,
                        "live_folds_active": info["folds_active"],
                        "t3b_bytes": t3_stats["disk_bytes"],
                        "cold_restart_exact": (mv_leap_cold == mv_leap and mv_diag_cold == mv_diag and story_dec_cold == story_dec),
                        "tesseract_metrics": m_gate3,
                    }
                }
            )
        )

    # ------------------------------------------------------------------
    # GATE 4: 4-Arm Causal "Learn-to-Learn" + FIFO Capacity Mode Sweep
    # ------------------------------------------------------------------
    def _eval_unseen_tactical_suite(
        self,
        eng: UnifiedTieredEngine,
        search_ep: str,
        search_castle: str,
        misleading_pair: tuple[str, str] | None = None,
    ) -> dict[str, int]:
        """Evaluate on 20 brand-new held-out unseen boards (12 symmetric book-rule + 8 symmetric search-proxy boards).

        Every board affordance pair `(feat_a, feat_b)` is strictly symmetric across opposing rules so
        the board alone has zero shortcut bias; winning requires bridging text/search rules across
        the 4 novel board-background contacts via B1/B2 respooling.
        """
        wins = 0
        grounded = 0
        total = 0
        rule_items = list(TACTICAL_RULES.items())
        # 12 unseen symmetric book-rule boards (6 rules x 2 orders, boards 200..211)
        for i in range(12):
            _rk, (sentence, win_f, lose_f) = rule_items[i % len(rule_items)]
            bg = make_board_bg(200 + i)
            if (i // len(rule_items)) % 2 == 0:
                cands = [("target", win_f), ("other", lose_f)]
                expected_idx = 0
            else:
                cands = [("other", lose_f), ("target", win_f)]
                expected_idx = 1
            bad_cue = (misleading_pair[0] if expected_idx == 0 else misleading_pair[1]) if misleading_pair else None
            _mv, chosen_idx, is_gr = PairwiseBracketActuator.choose_move(
                eng, bg, cands, text_cue=sentence, misleading_cue=bad_cue, train_best_idx=None
            )
            total += 1
            if is_gr:
                grounded += 1
            if is_gr and chosen_idx == expected_idx:
                wins += 1

        # 8 unseen symmetric search-proxy boards ("en passant" vs "castling", boards 250..257)
        search_cases = [
            ("special pawn capture rule", search_ep, FEAT_PAWN_EN_PASSANT, FEAT_ROOK_STRAIGHT),
            ("special king shelter rule", search_castle, FEAT_ROOK_STRAIGHT, FEAT_PAWN_EN_PASSANT),
        ]
        for j in range(8):
            book_hdr, s_txt, win_f, lose_f = search_cases[j % 2]
            bg = make_board_bg(250 + j)
            if (j // 2) % 2 == 0:
                cands = [("target", win_f), ("other", lose_f)]
                expected_idx = 0
            else:
                cands = [("other", lose_f), ("target", win_f)]
                expected_idx = 1
            bad_cue = (misleading_pair[0] if expected_idx == 0 else misleading_pair[1]) if misleading_pair else None
            _mv, chosen_idx, is_gr = PairwiseBracketActuator.choose_move(
                eng,
                bg,
                cands,
                text_cue=book_hdr,
                search_cue=s_txt,
                misleading_cue=bad_cue,
                train_best_idx=None,
            )
            total += 1
            if is_gr:
                grounded += 1
            if is_gr and chosen_idx == expected_idx:
                wins += 1
        return {"wins": wins, "grounded": grounded, "total": total}

    def test_gate4_causal_learn_to_learn_and_capacity_sweep(self) -> None:
        proxy = create_tactical_search_proxy()
        # --- Train ARM 1 (Full Unified B0+B1+B2) & ARM 3 (Flat B0-only ablation) on IDENTICAL stream ---
        ssd_full = self._work_dir / "gate4_full.t3b"
        ssd_flat = self._work_dir / "gate4_flat.t3b"

        def run_training(eng: UnifiedTieredEngine) -> tuple[str, str]:
            # Practice on boards 0..3 across all 6 symmetric book rules (both candidate orders)
            for b_id in range(4):
                bg = make_board_bg(b_id)
                for _rk, (sentence, win_f, lose_f) in TACTICAL_RULES.items():
                    PairwiseBracketActuator.choose_move(
                        eng, bg, [("t", win_f), ("o", lose_f)], text_cue=sentence, train_best_idx=0, mode="tutor"
                    )
                    PairwiseBracketActuator.choose_move(
                        eng, bg, [("o", lose_f), ("t", win_f)], text_cue=sentence, train_best_idx=1, mode="tutor"
                    )
            # Withheld concepts ("en passant" & "castling"): MUST emit refusal (-1) -> triggers SearchProxy!
            eng.clear_window()
            eng.sense_text(PORT_BOOK_TEXT, "special pawn capture rule")
            eng.sense_batch(
                PORT_CHESS_BOARD,
                PairwiseBracketActuator._pair_contacts(make_board_bg(50), FEAT_PAWN_EN_PASSANT, FEAT_ROOK_STRAIGHT),
            )
            dec_refuse, aid_ref = eng.act([0, 1], fallback_first=False)
            self.assertEqual(dec_refuse.chosen, -1)
            self.assertEqual(aid_ref, 0)
            ep_hits = proxy.search("en passant", max_results=1)
            ca_hits = proxy.search("castling", max_results=1)
            self.assertTrue(len(ep_hits) >= 1 and len(ca_hits) >= 1)
            search_ep = ep_hits[0].snippet
            search_castle = ca_hits[0].snippet
            # Practice BOTH retrieved search rules symmetrically alongside book headers so B1 + B2 folds form!
            search_pairs = [
                ("special pawn capture rule", search_ep, FEAT_PAWN_EN_PASSANT, FEAT_ROOK_STRAIGHT),
                ("special king shelter rule", search_castle, FEAT_ROOK_STRAIGHT, FEAT_PAWN_EN_PASSANT),
            ]
            for b_id in range(4):
                bg = make_board_bg(60 + b_id)
                for book_hdr, s_txt, win_f, lose_f in search_pairs:
                    PairwiseBracketActuator.choose_move(
                        eng,
                        bg,
                        [("t", win_f), ("o", lose_f)],
                        text_cue=book_hdr,
                        search_cue=s_txt,
                        train_best_idx=0,
                        mode="tutor",
                    )
                    PairwiseBracketActuator.choose_move(
                        eng,
                        bg,
                        [("o", lose_f), ("t", win_f)],
                        text_cue=book_hdr,
                        search_cue=s_txt,
                        train_best_idx=1,
                        mode="tutor",
                    )
            return search_ep, search_castle

        with UnifiedTieredEngine(
            self._bin_path, ssd_full, span=4, route_cap=65_536, fold_enabled=True, fold_threshold=2
        ) as eng_full:
            search_ep, search_castle = run_training(eng_full)
            m_gate4 = eng_full.metrics()
            folds_full = eng_full.cpu.export_all_folds()
            b1_count = sum(1 for f in folds_full if f.scale == 1 and f.active and not f.removed)
            b2_count = sum(1 for f in folds_full if f.scale == 2 and f.active and not f.removed)

            # ARM 1: Full B0+B1+B2 with truthful text & search ports active
            arm1 = self._eval_unseen_tactical_suite(eng_full, search_ep, search_castle)

            # ARM 2: Causal intervention -> physically remove PORT_BOOK_TEXT and PORT_SEARCH_PROXY!
            eng_full.cpu.remove_port(PORT_BOOK_TEXT)
            eng_full.cpu.remove_port(PORT_SEARCH_PROXY)
            arm2_removed = self._eval_unseen_tactical_suite(eng_full, search_ep, search_castle)

            # Restore ports -> exact Arm 1 recovery!
            eng_full.cpu.restore_port(PORT_BOOK_TEXT)
            eng_full.cpu.restore_port(PORT_SEARCH_PROXY)
            arm2_restored = self._eval_unseen_tactical_suite(eng_full, search_ep, search_castle)

            # ARM 4: Adversarial Misleading Advice -> Hijack -> Surprise-Driven Exoshedding -> Expose↓ Recovery!
            bad_pair = ("decoy alpha", "decoy beta")
            tok_bad0 = eng_full.vocab.encode_text(bad_pair[0])[-1]  # pushes wrong action 1 when 0 is right
            tok_bad1 = eng_full.vocab.encode_text(bad_pair[1])[-1]  # pushes wrong action 0 when 1 is right
            all_feature_pairs = [
                (win_f, lose_f) for _rk, (_s, win_f, lose_f) in TACTICAL_RULES.items()
            ] + [
                (FEAT_PAWN_EN_PASSANT, FEAT_ROOK_STRAIGHT),
                (FEAT_ROOK_STRAIGHT, FEAT_PAWN_EN_PASSANT),
            ]
            seen_affs: set[int] = set()
            for fa, fb in all_feature_pairs:
                aff = 35_000 + fa * 32 + fb
                if aff in seen_affs:
                    continue
                seen_affs.add(aff)
                eng_full.cpu.fold_offer(1, 1, 200, True, [PORT_MISLEADING_ADVICE, PORT_CHESS_BOARD], [tok_bad0, aff])
                eng_full.cpu.fold_offer(1, 0, 200, True, [PORT_MISLEADING_ADVICE, PORT_CHESS_BOARD], [tok_bad1, aff])
            arm4_hijacked = self._eval_unseen_tactical_suite(eng_full, search_ep, search_castle, misleading_pair=bad_pair)

            # Now play live turns with REAL environment outcomes (-1 on wrong move): SELF automatically sheds misleading folds!
            shed_before = eng_full.cpu.inspect()["shedding_events"]
            live_cases = [
                (sentence, None, win_f, lose_f) for _rk, (sentence, win_f, lose_f) in TACTICAL_RULES.items()
            ] + [
                ("special pawn capture rule", search_ep, FEAT_PAWN_EN_PASSANT, FEAT_ROOK_STRAIGHT),
                ("special king shelter rule", search_castle, FEAT_ROOK_STRAIGHT, FEAT_PAWN_EN_PASSANT),
            ]
            for _round in range(3):
                for sentence, s_txt, win_f, lose_f in live_cases:
                    bg_live = make_board_bg(400 + _round)
                    PairwiseBracketActuator.choose_move(
                        eng_full,
                        bg_live,
                        [("t", win_f), ("o", lose_f)],
                        text_cue=sentence,
                        search_cue=s_txt,
                        misleading_cue=bad_pair[0],
                        train_best_idx=0,
                        mode="own",
                    )
                    PairwiseBracketActuator.choose_move(
                        eng_full,
                        bg_live,
                        [("o", lose_f), ("t", win_f)],
                        text_cue=sentence,
                        search_cue=s_txt,
                        misleading_cue=bad_pair[1],
                        train_best_idx=1,
                        mode="own",
                    )
            info_post_shed = eng_full.cpu.inspect()
            shed_delta = info_post_shed["shedding_events"] - shed_before
            # Re-evaluate on the EXACT SAME 20 held-out unseen boards with misleading cue STILL PRESENT!
            arm4_recovered = self._eval_unseen_tactical_suite(eng_full, search_ep, search_castle, misleading_pair=bad_pair)

        # ARM 3: Flat B0-only ablation (`fold_enabled=False`) on the EXACT SAME training stream!
        with UnifiedTieredEngine(
            self._bin_path, ssd_flat, span=4, route_cap=65_536, fold_enabled=False, fold_threshold=2
        ) as eng_flat:
            s_ep2, s_ca2 = run_training(eng_flat)
            arm3_flat_b0 = self._eval_unseen_tactical_suite(eng_flat, s_ep2, s_ca2)

        # Assertions for Gate 4 Causal "Learn-to-Learn"
        self.assertGreater(b1_count, 0, "expected active B1 folds")
        self.assertGreater(b2_count, 0, "expected active B2 folds composing book + search B1 folds")
        self.assertEqual(arm1["wins"], 20, f"Arm 1 (actual B0+B1+B2) expected 20/20 on unseen boards, got {arm1}")
        self.assertLessEqual(arm2_removed["wins"], 2, f"Arm 2 (remove_port) should plunge, got {arm2_removed}")
        self.assertEqual(arm2_restored["wins"], arm1["wins"], "Arm 2 restore_port must restore exact win rate")
        self.assertLessEqual(arm3_flat_b0["wins"], 2, f"Arm 3 (flat B0 only) should fail unseen boards, got {arm3_flat_b0}")
        self.assertEqual(arm4_hijacked["wins"], 0, f"Arm 4 misleading advice should hijack all 20: {arm4_hijacked}")
        self.assertGreaterEqual(shed_delta, 10, f"expected >=10 Exoshedding events, got {shed_delta}")
        self.assertEqual(
            arm4_recovered["wins"],
            20,
            f"Arm 4 did not recover after Exoshedding -> Expose↓: {arm4_recovered}",
        )

        # --- Capacity-Pressure Mode Sweep (`own` vs `tutor` vs `both` under EVICT_MODE_FIFO) ---
        sweep: dict[str, dict[str, dict[str, int]]] = {}
        chess_probes = [(1000 + i, i % 2) for i in range(12)]
        interference = [(2000 + i, (i + 1) % 2) for i in range(60)]
        for cap_label, rcap in (("tight_66", 66), ("ample_2048", 2048)):
            sweep[cap_label] = {}
            for mode in ("own", "tutor", "both"):
                ssd_sw = self._work_dir / f"gate4_sweep_{cap_label}_{mode}.t3b"
                with UnifiedTieredEngine(
                    self._bin_path, ssd_sw, span=1, route_cap=rcap, evict_mode="fifo", fold_enabled=False
                ) as eng_sw:
                    # Phase A: train 12 chess probes (2 passes)
                    for _p in range(2):
                        for cid, target in chess_probes:
                            eng_sw.clear_window()
                            eng_sw.sense(PORT_CHESS_BOARD, cid)
                            if mode == "tutor":
                                _, aid = eng_sw.act([target], fallback_first=True)
                                eng_sw.return_action(aid, target, 1)
                            else:
                                dec, aid = eng_sw.act([0, 1], fallback_first=True)
                                ok = 1 if dec.chosen == target else -1
                                eng_sw.return_action(aid, dec.chosen, ok)
                                if mode == "both" and ok == -1:
                                    eng_sw.clear_window()
                                    eng_sw.sense(PORT_CHESS_BOARD, cid)
                                    _, aid2 = eng_sw.act([target], fallback_first=True)
                                    eng_sw.return_action(aid2, target, 1)
                    # Phase B: interference stream (forces partial FIFO eviction at tight cap!)
                    for cid, target in interference:
                        eng_sw.clear_window()
                        eng_sw.sense(PORT_HOT_MARY, cid)
                        if mode == "tutor":
                            _, aid = eng_sw.act([target], fallback_first=True)
                            eng_sw.return_action(aid, target, 1)
                        else:
                            dec, aid = eng_sw.act([0, 1], fallback_first=True)
                            ok = 1 if dec.chosen == target else -1
                            eng_sw.return_action(aid, dec.chosen, ok)
                            if mode == "both" and ok == -1:
                                eng_sw.clear_window()
                                eng_sw.sense(PORT_HOT_MARY, cid)
                                _, aid2 = eng_sw.act([target], fallback_first=True)
                                eng_sw.return_action(aid2, target, 1)
                    # Measure retention of original 12 chess probes
                    retained = 0
                    for cid, target in chess_probes:
                        eng_sw.clear_window()
                        eng_sw.sense(PORT_CHESS_BOARD, cid)
                        if eng_sw.peek([0, 1]).chosen == target:
                            retained += 1
                    st = eng_sw.cpu.inspect()
                    sweep[cap_label][mode] = {
                        "retained_of_12": retained,
                        "allocated": st["allocated_routes"],
                        "evictions": st["evictions"],
                    }

        # At ample_2048, zero evictions occur and all three modes reach 12/12!
        self.assertEqual(sweep["ample_2048"]["tutor"]["evictions"], 0)
        self.assertEqual(sweep["ample_2048"]["own"]["retained_of_12"], 12)
        self.assertEqual(sweep["ample_2048"]["tutor"]["retained_of_12"], 12)
        self.assertEqual(sweep["ample_2048"]["both"]["retained_of_12"], 12)
        self.assertGreater(sweep["tight_66"]["tutor"]["evictions"], 0)

        print(
            json.dumps(
                {
                    "gate4": {
                        "active_b1_folds": b1_count,
                        "active_b2_folds": b2_count,
                        "tesseract_metrics": m_gate4,
                        "arm1_actual_unseen": arm1,
                        "arm2_remove_text_search": arm2_removed,
                        "arm2_restore_text_search": arm2_restored,
                        "arm3_flat_b0_only": arm3_flat_b0,
                        "arm4_misleading_hijacked": arm4_hijacked,
                        "arm4_exoshedding_events": shed_delta,
                        "arm4_recovered_with_bad_port_live": arm4_recovered,
                        "fifo_capacity_sweep": sweep,
                    }
                }
            )
        )

    # ------------------------------------------------------------------
    # GATE 5: Exact Rational Field Densities, Live REOS Sweeps,
    #         Passive-Observer Byte-Identity & Live vs. Playback Divergence
    # ------------------------------------------------------------------
    def test_gate5_field_densities_reos_passive_invariance_and_playback(self) -> None:
        # 5a. Passive-observer byte-identity: toggling SADAR/metrics tracing during live
        #     Tic-Tac-Toe play must leave the saved .t3b checkpoint 100% byte-identical!
        ssd_trace_off = self._work_dir / "gate5_trace_off.t3b"
        ssd_trace_on = self._work_dir / "gate5_trace_on.t3b"

        with UnifiedTieredEngine(
            self._bin_path, ssd_trace_off, span=4, route_cap=4096, fold_enabled=True, fold_threshold=2
        ) as eng_off:
            for ep in range(6):
                TicTacToeWorld.play_episode(eng_off, seed=ep, train=True, guide_mode="tutor" if ep < 3 else "own")
            eng_off.sync_to_ssd()

        traced_snapshots: list[dict[str, object]] = []
        with UnifiedTieredEngine(
            self._bin_path, ssd_trace_on, span=4, route_cap=4096, fold_enabled=True, fold_threshold=2
        ) as eng_on:
            for ep in range(6):
                TicTacToeWorld.play_episode(eng_on, seed=ep, train=True, guide_mode="tutor" if ep < 3 else "own")
                _ = eng_on.metrics()
                traced_snapshots.append(eng_on.sadar_window(10))
                traced_snapshots.append(eng_on.sadar_window(20))
            eng_on.sync_to_ssd()

        bytes_off = ssd_trace_off.read_bytes()
        bytes_on = ssd_trace_on.read_bytes()
        sha_off = hashlib.sha256(bytes_off).hexdigest()
        sha_on = hashlib.sha256(bytes_on).hexdigest()
        self.assertEqual(bytes_off, bytes_on, "Passive SADAR/metrics observation mutated .t3b checkpoint bytes!")
        self.assertEqual(sha_off, sha_on)
        self.assertGreater(traced_snapshots[-1]["observed_steps"], 0)
        self.assertIsInstance(traced_snapshots[-1]["rho_cell"], Fraction)
        self.assertIsInstance(traced_snapshots[-1]["rho_trans"], Fraction)

        # 5b. Live sensory return vs. recorded playback divergence:
        #     Two identical engines share the exact opening history; then one receives a live
        #     closed-loop penalty (-1) while the other receives recorded positive playback (+1).
        #     Their next motor decision on the same board state must strictly diverge.
        ssd_live = self._work_dir / "gate5_live.t3b"
        ssd_play = self._work_dir / "gate5_play.t3b"
        with (
            UnifiedTieredEngine(self._bin_path, ssd_live, span=2, fold_enabled=True, fold_threshold=2) as eng_live,
            UnifiedTieredEngine(self._bin_path, ssd_play, span=2, fold_enabled=True, fold_threshold=2) as eng_play,
        ):
            for eng in (eng_live, eng_play):
                # Identical prior training: action 10 wins on board [2001], action 11 also lightly trained
                eng.clear_window()
                eng.sense(PORT_TTT_BOARD, 2001)
                _d, aid = eng.act([10], fallback_first=True)
                eng.return_action(aid, 10, 1)
                eng.clear_window()
                eng.sense(PORT_TTT_BOARD, 2001)
                _d, aid = eng.act([11], fallback_first=True)
                eng.return_action(aid, 11, 1)
                eng.clear_window()
                eng.sense(PORT_TTT_BOARD, 2001)
                _d, aid = eng.act([10], fallback_first=True)
                eng.return_action(aid, 10, 1)

            # Live step: both choose action 10; live world returns -1, recorded playback replays +1
            eng_live.clear_window()
            eng_live.sense(PORT_TTT_BOARD, 2001)
            dec_l0, aid_l0 = eng_live.act([10, 11], fallback_first=True)
            eng_live.return_action(aid_l0, dec_l0.chosen, -1)

            eng_play.clear_window()
            eng_play.sense(PORT_TTT_BOARD, 2001)
            dec_p0, aid_p0 = eng_play.act([10, 11], fallback_first=True)
            eng_play.return_action(aid_p0, dec_p0.chosen, 1)

            self.assertEqual(dec_l0.chosen, 10)
            self.assertEqual(dec_p0.chosen, 10)

            eng_live.clear_window()
            eng_live.sense(PORT_TTT_BOARD, 2001)
            next_live = eng_live.peek([10, 11]).chosen

            eng_play.clear_window()
            eng_play.sense(PORT_TTT_BOARD, 2001)
            next_play = eng_play.peek([10, 11]).chosen

            self.assertNotEqual(next_live, next_play, "Live sensory return failed to diverge from recorded playback")

        # 5c. Balanced-sign A9 boundary transport: rho_flux == 0 while rho_trans > 0 and rho_bip > 0
        ssd_a9_tr = self._work_dir / "gate5_a9_transport.t3b"
        with UnifiedTieredEngine(
            self._bin_path, ssd_a9_tr, span=2, route_cap=256, fold_enabled=True, fold_threshold=2
        ) as eng_bal:
            for step in range(20):
                eng_bal.clear_window()
                eng_bal.sense(PORT_BOOK_TEXT, 51001)
                eng_bal.sense(PORT_CHESS_BOARD, 31001)
                _d, aid = eng_bal.act([77], fallback_first=True)
                outcome = 1 if (step % 2 == 0) else -1
                eng_bal.return_action(aid, 77, outcome)
            sw_bal = eng_bal.sadar_window(20)
            self.assertEqual(sw_bal["observed_steps"], 20)
            self.assertEqual(sw_bal["signed_flux"], 0)
            self.assertEqual(sw_bal["rho_flux"], Fraction(0))
            self.assertEqual(sw_bal["abs_transport"], 40)
            self.assertEqual(sw_bal["rho_trans"], Fraction(2, 1))
            self.assertGreater(sw_bal["reclosures"], 0)
            self.assertGreater(sw_bal["rho_bip"], Fraction(0))

        # 5d. Live-play REOS control-variation sweeps:
        #     (i) Cell-cap control R^(1) = route_cap in {32, 64, 256} under identical live gameplay
        #     (ii) Window-width control R^(2) = |omega| in {10, 20, 40} on a single live session
        cap_results: dict[int, dict[str, object]] = {}
        for rcap in (32, 64, 256):
            ssd_cap = self._work_dir / f"gate5_reos_cap_{rcap}.t3b"
            with UnifiedTieredEngine(
                self._bin_path,
                ssd_cap,
                span=2,
                route_cap=rcap,
                evict_mode="fifo",
                fold_enabled=True,
                fold_threshold=2,
            ) as eng_cap:
                for panel in HotMaryWorld.TRAIN_PANELS:
                    HotMaryWorld.run_panel(eng_cap, panel, train=True, guide_text="choose cool safe door")
                for ep in range(8):
                    TicTacToeWorld.play_episode(eng_cap, seed=ep, train=True, guide_mode="tutor" if ep < 4 else "own")
                sw_c = eng_cap.sadar_window(20)
                cap_results[rcap] = sw_c

        rho_cell_32 = cap_results[32]["rho_cell"]
        rho_cell_64 = cap_results[64]["rho_cell"]
        rho_cell_256 = cap_results[256]["rho_cell"]
        assert isinstance(rho_cell_32, Fraction) and isinstance(rho_cell_64, Fraction) and isinstance(rho_cell_256, Fraction)
        self.assertGreater(rho_cell_32, rho_cell_256)
        lambda_cap_32_64 = compute_reos_price(rho_cell_32, rho_cell_64, 32, 64)
        lambda_cap_64_256 = compute_reos_price(rho_cell_64, rho_cell_256, 64, 256)
        lambda_cap_32_256 = compute_reos_price(rho_cell_32, rho_cell_256, 32, 256)
        self.assertIsInstance(lambda_cap_32_256, Fraction)
        self.assertGreater(lambda_cap_32_256, Fraction(0))
        with self.assertRaises(ValueError):
            compute_reos_price(rho_cell_32, rho_cell_32, 32, 32)

        # Window-width sweep |omega| in {10, 20, 40} across a 44-cut live gameplay + shedding session
        ssd_win = self._work_dir / "gate5_reos_win.t3b"
        with UnifiedTieredEngine(
            self._bin_path, ssd_win, span=2, route_cap=4096, fold_enabled=True, fold_threshold=2
        ) as eng_win:
            # First 24 cuts: high-fusion Hot Mary + Tic-Tac-Toe learning
            for _r in range(3):
                for panel in HotMaryWorld.TRAIN_PANELS:
                    HotMaryWorld.run_panel(eng_win, panel, train=True, guide_text="choose cool safe door")
            # Next 20 cuts: live Tic-Tac-Toe + surprise shedding on a flipped panel
            for ep in range(6):
                TicTacToeWorld.play_episode(eng_win, seed=10 + ep, train=True, guide_mode="own")
            # Trigger at least one live surprise Exoshedding event inside the final 10-cut window
            eng_win.clear_window()
            eng_win.sense_text(PORT_BOOK_TEXT, "choose cool safe door")
            eng_win.sense_batch(PORT_HOT_MARY, HotMaryWorld.TRAIN_PANELS[0][2])
            dec_s, aid_s = eng_win.act(HotMaryWorld.CORNER_ACTIONS, fallback_first=True)
            eng_win.return_action(aid_s, dec_s.chosen, -1)

            sw10 = eng_win.sadar_window(10)
            sw20 = eng_win.sadar_window(20)
            sw40 = eng_win.sadar_window(40)

        self.assertEqual(sw10["observed_steps"], 10)
        self.assertEqual(sw20["observed_steps"], 20)
        self.assertEqual(sw40["observed_steps"], 40)
        self.assertGreater(sw10["shed_surplus"], 0)
        lambda_win_bip_10_20 = compute_reos_price(sw10["rho_bip"], sw20["rho_bip"], 10, 20)  # type: ignore[arg-type]
        lambda_win_bip_20_40 = compute_reos_price(sw20["rho_bip"], sw40["rho_bip"], 20, 40)  # type: ignore[arg-type]
        lambda_win_shed_10_20 = compute_reos_price(sw10["rho_shed"], sw20["rho_shed"], 10, 20)  # type: ignore[arg-type]
        self.assertIsInstance(lambda_win_bip_10_20, Fraction)
        self.assertIsInstance(lambda_win_bip_20_40, Fraction)
        self.assertIsInstance(lambda_win_shed_10_20, Fraction)
        # Shedding occurred in the last 10 cuts, so widening window 10 -> 20 dilutes rho_shed -> positive lambda_shed!
        self.assertGreater(lambda_win_shed_10_20, Fraction(0))

        print(
            json.dumps(
                {
                    "gate5_sadar_reos": {
                        "passive_trace_t3b_byte_identical": bytes_off == bytes_on,
                        "passive_trace_t3b_sha256": sha_on[:16],
                        "live_vs_playback_diverged": {"live_next": next_live, "playback_next": next_play},
                        "a9_balanced_transport": {
                            "rho_flux": str(sw_bal["rho_flux"]),
                            "rho_trans": str(sw_bal["rho_trans"]),
                            "rho_bip": str(sw_bal["rho_bip"]),
                        },
                        "reos_route_cap_sweep": {
                            "rho_cell_32": str(rho_cell_32),
                            "rho_cell_64": str(rho_cell_64),
                            "rho_cell_256": str(rho_cell_256),
                            "lambda_32_64": str(lambda_cap_32_64),
                            "lambda_64_256": str(lambda_cap_64_256),
                            "lambda_32_256": str(lambda_cap_32_256),
                        },
                        "reos_window_sweep": {
                            "w10": {
                                "rho_bip": str(sw10["rho_bip"]),
                                "rho_trans": str(sw10["rho_trans"]),
                                "rho_shed": str(sw10["rho_shed"]),
                                "max_octave": sw10["max_octave"],
                            },
                            "w20": {
                                "rho_bip": str(sw20["rho_bip"]),
                                "rho_trans": str(sw20["rho_trans"]),
                                "rho_shed": str(sw20["rho_shed"]),
                                "max_octave": sw20["max_octave"],
                            },
                            "w40": {
                                "rho_bip": str(sw40["rho_bip"]),
                                "rho_trans": str(sw40["rho_trans"]),
                                "rho_shed": str(sw40["rho_shed"]),
                                "max_octave": sw40["max_octave"],
                            },
                            "lambda_bip_10_20": str(lambda_win_bip_10_20),
                            "lambda_bip_20_40": str(lambda_win_bip_20_40),
                            "lambda_shed_10_20": str(lambda_win_shed_10_20),
                        },
                    }
                }
            )
        )


if __name__ == "__main__":
    unittest.main()
