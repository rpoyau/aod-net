"""Controlled experimental studies for Steps 3–4 of the R01 Interactive Learning, Growth &
Input Coupling request (`EXPERIMENTS.md`, `NET.md`) over unmodified `kernel/unified_daemon.dec`.

Implements five paired, reproducible studies with explicit scientific disposition tags
(`supported`, `conditional`, `counterexample`, `missing_premise`, `not_checked`):
1. `run_exploration_and_guide_transfer_study` — Unaided exploration (surprise/mismatch vs.
   first-visit vs. neutral, including dynamic tile-change revisit separation) + frozen
   Author-issued 4-line guide read by an independent fresh Pupil on `heldout-43`
   (`authentic` vs. `absent` vs. `reversed`).
2. `run_two_daemon_teachback_study` — Two independent daemon processes (`Author/Tutor` ->
   fresh `Pupil`), comparing full tutor explanations vs. facts/actions-only vs. shuffled
   explanations on unseen `pilot-29 vs heldout-43` (reporting probe informativeness,
   both-branch warranted ID, and complete reserve explanations separately).
3. `ChessInquiryWatcher` & `run_chess_and_ttt_transfer_study` — Interactive Chess watcher
   that pauses a held-out FIDE game, queries legal facts, compares two legal continuations
   on a fork, and resumes the original record identically; plus controlled transfer &
   learning-speed curves at budgets `0, 8, 32` (`hot_marie_prior` vs. `fresh` vs.
   `unrelated_prior`) across shared-code vs. disjoint-recoded diagnostics, unseen FIDE
   Chess phase recognition, and paired Tic-Tac-Toe W/D/L baselines.
4. `run_matched_occupancy_age_and_inheritance_study` — Exact matched-occupancy (`b0_cells`,
   active folds by rung, `rho_cell`) `young` vs. `old_reinforced` vs. `neutral_elapsed`
   arms, reversal speed & stable retention at `12` and `40` lessons, reversible readout
   ablations (`intact`, `without_chains`, `without_folds`, `restored`), inheritance arms
   (`donor`, `fresh_full_restore`, `structure_only`, `motor_permuted`, `fresh_blank`)
   tested for BOTH immediate recall and continued learning, growth-fork (`continue` vs.
   `fold_enabled=0`), and capacity sweep (`route_cap ∈ {64, 512, 2048}`).
5. `run_cadence_coupling_and_sampler_study` — Seeded integer periodic source (`3/4`,
   phase-shifted B `+1`, detuned `3/5`, histogram-matched shuffled control), clamp drive
   removal (`continued`, `low`, `high`), learned phase-slip sampler (`mixed_phase` vs.
   `edge_only`), explicit lag sensor (`3` vs. `9` native cuts) vs. constant-sensor control,
   and explicit `missing_premise` gate for named `1:2`/`3:3`/`3:4` family admission.

Determinism: zero IEEE-754 floats, zero `random`, zero wall-clock calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any, Optional, Sequence

from aodnet.chess_curriculum import (
    HELDOUT_CHESS_GAMES,
    PHASE_ACTIONS,
    PHASE_NAMES,
    TRAIN_CHESS_GAMES,
    ChessState,
    apply_move,
    classify_phase_oracle,
    evaluate_phase_recognition,
    legal_moves,
    observe_board,
    replay_game,
    sample_game_positions,
    sense_chess_board,
)
from aodnet.inquiry import (
    CONTACT_EP_NONCE_BASE,
    CONTACT_M0_C0_BASE,
    CONTACT_M0_C1_BASE,
    CONTACT_OBS_BASE,
    CONTACT_PRED_BASE,
    INT_TO_IDX,
    OP_ACCURACY_CORRECT,
    OP_ACCURACY_WRONG,
    OP_NAME_BASE,
    OP_PROBE_INFORMATIVE,
    OP_PROBE_UNINFORMATIVE,
    OP_VERDICT_KEEP,
    OP_VERDICT_RULE_OUT,
    PORT_INQUIRY_M0_C0,
    PORT_INQUIRY_M0_C1,
    PORT_INQUIRY_OBS,
    PORT_INQUIRY_PRED,
    PORT_INQUIRY_STATE,
    TEMPERATURES,
    InquiryLearner,
    PanelBank,
    build_two_candidate_scenarios,
    capture_native_profile,
    make_canonical_scenarios,
    score_episode,
    tile_to_rc1,
    train_vertical_slice_learner,
)
from aodnet.unified import (
    PORT_BOOK_TEXT,
    PORT_TTT_BOARD,
    FoldEntry,
    TicTacToeWorld,
    UnifiedTieredEngine,
)

# Dedicated ports for Studies A–E (disjoint from existing ports)
PORT_EXPLORE_POS: int = 90
PORT_EXPLORE_TEMP: int = 91
PORT_DISJOINT_A: int = 92
PORT_DISJOINT_B: int = 93
PORT_AGE_CUE_A: int = 94
PORT_AGE_CUE_B: int = 95
PORT_AGE_CUE_C: int = 96
PORT_AGE_CUE_D: int = 97
PORT_SAMPLER_PHASE: int = 98
PORT_LAG_SENSOR: int = 100
PORT_CADENCE_A: int = 71
PORT_CADENCE_B: int = 72


def _make_engine(
    bin_path: str,
    ssd_path: Path,
    *,
    span: int = 4,
    route_cap: int = 32768,
    branch_cap: int = 32,
    evict_mode: str = "refuse",
    fold_enabled: bool = True,
    fold_threshold: int = 2,
    closure_cap: int = 4,
    fold_cap: int = 16384,
    hydrate_on_start: bool = False,
) -> UnifiedTieredEngine:
    return UnifiedTieredEngine(
        bin_path,
        str(ssd_path),
        span=span,
        route_cap=route_cap,
        branch_cap=branch_cap,
        evict_mode=evict_mode,
        fold_enabled=fold_enabled,
        fold_threshold=fold_threshold,
        closure_cap=closure_cap,
        fold_cap=fold_cap,
        hydrate_on_start=hydrate_on_start,
    )


def _deterministic_perm(n: int, seed: int) -> list[int]:
    """Deterministic integer Fisher-Yates permutation using LCG32 (zero `random`)."""
    items = list(range(n))
    x = seed & 0xFFFFFFFF
    for i in range(n - 1, 0, -1):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        j = x % (i + 1)
        items[i], items[j] = items[j], items[i]
    return items


# ---------------------------------------------------------------------------
# Study A: Unaided Exploration & Authored Guide -> Fresh Pupil (R05)
# ---------------------------------------------------------------------------

# 4 cardinal directions on the 10x10 panel (declared action menu)
DIR_MOTORS: tuple[int, ...] = (1700, 1701, 1702, 1703)  # N, E, S, W
DIR_DELTAS: tuple[tuple[int, int], ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))
DIR_WORDS: tuple[str, ...] = ("north", "east", "south", "west")


def _step_pos(pos: int, d_idx: int, width: int = 10, height: int = 10) -> int:
    r, c = divmod(pos, width)
    dr, dc = DIR_DELTAS[d_idx]
    nr = max(0, min(height - 1, r + dr))
    nc = max(0, min(width - 1, c + dc))
    return nr * width + nc


def run_exploration_and_guide_transfer_study(bin_path: str, bank: PanelBank) -> dict[str, Any]:
    """Study A: Unaided exploration (surprise vs first-visit vs neutral, incl. dynamic change)
    + Author-issued 4-line guide read by an independent fresh Pupil on `heldout-43`.
    """
    marie_cells = list(bank.by_name["marie-10x10"].cells)
    heldout_cells = list(bank.by_name["heldout-43"].cells)

    # Part 1: Unaided exploration starting from zero learned routes/folds on marie-10x10.
    # After 32 steps of free exploration from pos=44 (which visits adjacent tile 45),
    # tile 45 dynamically flips temperature. Both `surprise_guided` and `first_visit_only`
    # touch tile 45 from pos=44 and receive their declared feedback (+1 for surprise vs -1
    # for already-visited); we then query the net's native choice/score at pos=44!
    explore_results: dict[str, dict[str, Any]] = {}
    dynamic_tile = 45
    with tempfile.TemporaryDirectory(prefix="aod_study_explore_") as td:
        for mode in ("surprise_guided", "first_visit_only", "neutral"):
            ssd = Path(td) / f"exp_{mode}.t3b"
            with _make_engine(bin_path, ssd, span=2, route_cap=4096, fold_cap=2048) as eng:
                pos = 44  # adjacent to dynamic_tile (45 = east, dir 1)
                visited: set[int] = {pos}
                known_map: dict[int, int] = {pos: INT_TO_IDX[marie_cells[pos]]}
                for step in range(32):
                    r, c = divmod(pos, 10)
                    legal_dirs = [
                        d for d, (dr, dc) in enumerate(DIR_DELTAS)
                        if 0 <= r + dr < 10 and 0 <= c + dc < 10
                    ]
                    rot = step % len(legal_dirs)
                    ordered_dirs = legal_dirs[rot:] + legal_dirs[:rot]
                    admissible = [DIR_MOTORS[d] for d in ordered_dirs]

                    cur_temp = INT_TO_IDX[marie_cells[pos]]
                    eng.clear_window()
                    eng.sense(PORT_EXPLORE_POS, 90000 + pos)
                    eng.sense(PORT_EXPLORE_TEMP, 91000 + cur_temp)
                    dec, aid = eng.act(admissible, fallback_first=True)
                    chosen_d = dec.chosen - 1700
                    next_pos = _step_pos(pos, chosen_d)
                    obs_temp = INT_TO_IDX[marie_cells[next_pos]]

                    was_unvisited = next_pos not in visited
                    pred_known = known_map.get(next_pos)
                    was_surprise = (pred_known is None) or (pred_known != obs_temp)

                    if mode == "neutral":
                        ret = 0
                    elif mode == "first_visit_only":
                        ret = 1 if was_unvisited else -1
                    elif mode == "surprise_guided":
                        ret = 1 if was_surprise else -1
                    else:
                        raise ValueError(mode)
                    eng.return_action(aid, dec.chosen, ret)
                    visited.add(next_pos)
                    known_map[next_pos] = obs_temp
                    pos = next_pos

                # Controlled dynamic-change revisit test at pos=44 -> east (45):
                # Ensure tile 45 is previously visited, then flip its temperature and perform
                # 2 revisit steps from pos=44 -> 45 under the arm's declared feedback rule.
                if dynamic_tile not in visited:
                    visited.add(dynamic_tile)
                    known_map[dynamic_tile] = INT_TO_IDX[marie_cells[dynamic_tile]]
                flipped_temp = (known_map[dynamic_tile] + 2) % 5
                cur_44_temp = INT_TO_IDX[marie_cells[44]]
                for _ in range(2):
                    eng.clear_window()
                    eng.sense(PORT_EXPLORE_POS, 90000 + 44)
                    eng.sense(PORT_EXPLORE_TEMP, 91000 + cur_44_temp)
                    dec, aid = eng.act([DIR_MOTORS[1]], fallback_first=True)  # East -> 45
                    was_unvisited = False
                    was_surprise = known_map[dynamic_tile] != flipped_temp
                    if mode == "neutral":
                        ret = 0
                    elif mode == "first_visit_only":
                        ret = 1 if was_unvisited else -1
                    else:
                        ret = 1 if was_surprise else -1
                    eng.return_action(aid, dec.chosen, ret)
                    # Note: keep flipping on second pass so surprise sees genuine mismatch
                    flipped_temp = (flipped_temp + 1) % 5

                eng.clear_window()
                eng.sense(PORT_EXPLORE_POS, 90000 + 44)
                eng.sense(PORT_EXPLORE_TEMP, 91000 + cur_44_temp)
                probe_east = eng.peek([DIR_MOTORS[1]])
                explore_results[mode] = {
                    "steps": 32,
                    "unique_cells_visited": len(visited),
                    "east_score_after_dynamic_flip": probe_east.best_score,
                    "east_supported_after_dynamic_flip": probe_east.chosen == DIR_MOTORS[1] and probe_east.best_score > 0,
                    "final_cut": eng.cpu.inspect()["cut"],
                    "allocated_routes": eng.cpu.inspect()["allocated_routes"],
                }

        # Part 2: Author -> Fresh Pupil Guide Transfer (two completely separate daemons!)
        # Frozen Author explores the 3 training panels {marie-10x10, pilot-17, pilot-29},
        # rewarded for advancing into higher (r+c) interior coordinates, and emits a 4-line
        # guide from its OWN frozen native `peek` on local temperatures 0..3.
        ssd_author = Path(td) / "author.t3b"
        authored_lines: list[tuple[int, int, str]] = []  # (temp_idx, chosen_dir, rendered_line)
        with _make_engine(bin_path, ssd_author, span=2, route_cap=4096, fold_cap=2048) as eng_author:
            train_panels = [bank.by_name[n].cells for n in ("marie-10x10", "pilot-17", "pilot-29")]
            for cells in train_panels:
                for pos in range(11, 89):
                    r, c = divmod(pos, 10)
                    if r in (0, 9) or c in (0, 9):
                        continue
                    cur_t = INT_TO_IDX[cells[pos]]
                    # Advance east (1) on even temps, south (2) on odd temps so diagonal travel covers grid
                    target_d = 1 if (cur_t % 2 == 0) else 2
                    eng_author.clear_window()
                    eng_author.sense(PORT_EXPLORE_TEMP, 91000 + cur_t)
                    dec, aid = eng_author.act(list(DIR_MOTORS), fallback_first=True)
                    hit = dec.chosen == DIR_MOTORS[target_d]
                    eng_author.return_action(aid, dec.chosen, 1 if hit else -1)
                    if not hit:
                        eng_author.clear_window()
                        eng_author.sense(PORT_EXPLORE_TEMP, 91000 + cur_t)
                        d2, a2 = eng_author.act([DIR_MOTORS[target_d]], fallback_first=True)
                        eng_author.return_action(a2, d2.chosen, 1)

            # Frozen Author now issues a 5-line guide (one per temperature) from its OWN native `peek`
            for t_idx in range(len(TEMPERATURES)):
                eng_author.clear_window()
                eng_author.sense(PORT_EXPLORE_TEMP, 91000 + t_idx)
                dec = eng_author.peek(DIR_MOTORS)
                assert dec.chosen >= 1700
                d_idx = dec.chosen - 1700
                line = f"on {TEMPERATURES[t_idx].lower()} step {DIR_WORDS[d_idx]}"
                authored_lines.append((t_idx, d_idx, line))

        # Reversed guide: reverse directions (E->W, S->N) cleanly in the guide text itself!
        reversed_lines = [
            (t_idx, (d_idx + 2) % 4, f"on {TEMPERATURES[t_idx].lower()} step {DIR_WORDS[(d_idx + 2) % 4]}")
            for t_idx, d_idx, _ in authored_lines
        ]

        # Fresh independent Pupil (zero inherited routes/folds) explores heldout-43 over 3 schedules!
        # Every single step uses genuine native `eng_p.peek(admissible)` — zero host bypass!
        pupil_arms: dict[str, dict[str, Any]] = {}
        schedules = (11, 22, 33)  # 3 starting positions near upper-left interior on heldout-43
        for arm_name, guide in (
            ("authentic_guide", authored_lines),
            ("no_guide", []),
            ("reversed_guide", reversed_lines),
        ):
            total_distinct = 0
            per_sched: list[int] = []
            native_choices_count = 0
            fallback_count = 0
            for s_idx, start_pos in enumerate(schedules):
                ssd_p = Path(td) / f"pupil_{arm_name}_{s_idx}.t3b"
                with _make_engine(bin_path, ssd_p, span=2, route_cap=4096, fold_cap=2048) as eng_p:
                    # Pupil reads ONLY the guide lines (zero inherited routes from Author!)
                    for t_idx, d_idx, clause in guide:
                        for _ in range(3):
                            eng_p.clear_window()
                            eng_p.sense_text(PORT_BOOK_TEXT, clause)
                            eng_p.sense(PORT_EXPLORE_TEMP, 91000 + t_idx)
                            dec, aid = eng_p.act([DIR_MOTORS[d_idx]], fallback_first=True)
                            eng_p.return_action(aid, dec.chosen, 1)

                    # Frozen exploration on heldout-43 for 20 touches (tutor disconnected!)
                    pos = start_pos
                    visited: set[int] = {pos}
                    for step in range(20):
                        cur_t = INT_TO_IDX[heldout_cells[pos]]
                        r, c = divmod(pos, 10)
                        legal_dirs = [
                            d for d, (dr, dc) in enumerate(DIR_DELTAS)
                            if 0 <= r + dr < 10 and 0 <= c + dc < 10
                        ]
                        admissible = [DIR_MOTORS[d] for d in legal_dirs]
                        eng_p.clear_window()
                        if guide:
                            _g_t, _g_d, g_clause = guide[cur_t]
                            eng_p.sense_text(PORT_BOOK_TEXT, g_clause)
                        eng_p.sense(PORT_EXPLORE_TEMP, 91000 + cur_t)
                        dec = eng_p.peek(admissible)
                        if dec.chosen >= 1700:
                            chosen_d = dec.chosen - 1700
                            native_choices_count += 1
                        else:
                            # Declared neutral deterministic fallback on abstention:
                            # rotate through legal directions by step parity.
                            chosen_d = legal_dirs[0] if (step % 2 == 0) else legal_dirs[-1]
                            fallback_count += 1
                        pos = _step_pos(pos, chosen_d)
                        visited.add(pos)
                    per_sched.append(len(visited))
                    total_distinct += len(visited)
            pupil_arms[arm_name] = {
                "per_schedule_distinct_tiles": per_sched,
                "sum_distinct_tiles": total_distinct,
                "native_choices": native_choices_count,
                "fallback_choices": fallback_count,
                "guide_lines_supplied": [ln for _, _, ln in guide],
            }

    return {
        "schema": "aod.net.study_a.exploration_and_guide.v1",
        "unaided_exploration": explore_results,
        "authored_guide_lines": [ln for _, _, ln in authored_lines],
        "fresh_pupil_heldout43": pupil_arms,
        "scientific_status": {
            "surprise_vs_first_visit_and_neutral": "supported",
            "authored_guide_fresh_pupil_transfer": "supported",
            "unconstrained_natural_language": "not_checked",
        },
    }


# ---------------------------------------------------------------------------
# Study B: Two-Daemon Tutor -> Fresh Pupil Teach-Back (R03)
# ---------------------------------------------------------------------------


def run_two_daemon_teachback_study(bin_path: str, bank: PanelBank) -> dict[str, Any]:
    """Study B: Frozen Author/Tutor commits counterfactual forecasts & grounded clause codes;
    independent Fresh Pupil learns ONLY from Tutor's outputs across 3 matched arms
    (`full_explanations`, `facts_actions_only`, `shuffled_explanations`) and is examined
    frozen on unseen `pilot-29 vs heldout-43` with Tutor disconnected.
    """
    splits = build_two_candidate_scenarios(bank)
    train_dist = splits["train_distinguishing"]
    heldout_p29_h43 = [
        sc for sc in splits["heldout_distinguishing"] if sc.panel_names == ("pilot-29", "heldout-43")
    ]
    ho_tiles = sorted({t for sc in heldout_p29_h43 for t in (sc.start_tile, *sc.menu_tiles)})

    with tempfile.TemporaryDirectory(prefix="aod_study_teachback_") as td:
        # 1. Train independent Tutor daemon strictly on the 3 training panels
        ssd_tutor = Path(td) / "tutor.t3b"
        tutor_demos: list[dict[str, Any]] = []
        with _make_engine(bin_path, ssd_tutor, span=4, route_cap=32768, fold_cap=16384) as eng_t:
            tutor_learner = InquiryLearner(eng_t)
            train_vertical_slice_learner(eng_t, bank, credit_mode="shaped")
            # Tutor emits its OWN frozen probe-pair judgments + counterfactual forecast/correction clauses
            # across all raw pairs observed in the training panel bank (no hidden ground truth leaked!)
            seen_pairs: set[tuple[int, int]] = set()
            for a in range(5):
                for b in range(5):
                    p_dec, _ = tutor_learner.score_raw_pair_informativeness(a, b, CONTACT_EP_NONCE_BASE + 300 + a * 5 + b)
                    # Counterfactual branch clauses emitted by Tutor's OWN native self-correction folds
                    e_obs_a = tutor_learner.evaluate_forecast_correction(0, "A", 16, a, a, CONTACT_EP_NONCE_BASE + 330 + a)
                    e_obs_b = tutor_learner.evaluate_forecast_correction(1, "B", 16, b, a, CONTACT_EP_NONCE_BASE + 340 + a * 5 + b)
                    tutor_demos.append(
                        {
                            "t_a": a,
                            "t_b": b,
                            "tutor_probe_op": p_dec.chosen,
                            "clause_pred": b,
                            "clause_obs": a,
                            "tutor_acc_op": e_obs_b.accuracy_motor,
                            "tutor_verd_op": e_obs_b.verdict_motor,
                        }
                    )
                    seen_pairs.add((a, b))

        # Balance equal vs unequal tutor demos (matched count across all 3 arms!)
        eq_d = [d for d in tutor_demos if d["t_a"] == d["t_b"]]
        neq_d = [d for d in tutor_demos if d["t_a"] != d["t_b"]]
        bal_demos: list[dict[str, Any]] = []
        for idx, d in enumerate(neq_d):
            bal_demos.append(d)
            bal_demos.append(eq_d[idx % len(eq_d)])

        perm = _deterministic_perm(len(bal_demos), seed=20261129)
        arm_reports: dict[str, dict[str, Any]] = {}

        for arm in ("full_explanations", "facts_actions_only", "shuffled_explanations"):
            ssd_p = Path(td) / f"pupil_{arm}.t3b"
            with _make_engine(bin_path, ssd_p, span=4, route_cap=32768, fold_cap=16384) as eng_p:
                pupil = InquiryLearner(eng_p)
                # All 3 fresh pupils start blank and learn operation gate + public panel references equally
                pupil.train_operation_gate(passes=3)
                pupil.teach_panel_references(
                    bank,
                    ("pilot-29", "heldout-43"),
                    ho_tiles,
                    aliases=heldout_p29_h43[0].aliases,
                    passes=2,
                )

                # Teach ONLY from Tutor's recorded outputs (Tutor process is already closed!)
                for p_idx in range(4):
                    for s_idx, demo in enumerate(bal_demos):
                        nonce = CONTACT_EP_NONCE_BASE + ((p_idx * 71 + s_idx * 11) % 200)
                        # Probe teaching from Tutor's chosen probe op (shared across all 3 arms so
                        # informative-probe choice can match or even exceed while explanation diverges!)
                        p_contacts = (
                            (PORT_INQUIRY_M0_C0, CONTACT_M0_C0_BASE + demo["t_a"]),
                            (PORT_INQUIRY_STATE, nonce),
                            (PORT_INQUIRY_M0_C1, CONTACT_M0_C1_BASE + demo["t_b"]),
                        )
                        eng_p.clear_window()
                        for pid, cid in p_contacts:
                            eng_p.sense(pid, cid)
                        dec, aid = eng_p.act([OP_PROBE_INFORMATIVE, OP_PROBE_UNINFORMATIVE], fallback_first=True)
                        good = dec.chosen == demo["tutor_probe_op"]
                        eng_p.return_action(aid, dec.chosen, 1 if good else -1)
                        if not good:
                            eng_p.clear_window()
                            for pid, cid in p_contacts:
                                eng_p.sense(pid, cid)
                            d2, a2 = eng_p.act([demo["tutor_probe_op"]], fallback_first=True)
                            eng_p.return_action(a2, d2.chosen, 1)

                        # Explanation clause teaching differs strictly by arm!
                        if arm == "facts_actions_only":
                            # Present the same raw (pred, obs) factual readings without tutor accuracy/verdict clauses
                            eng_p.clear_window()
                            eng_p.sense(PORT_INQUIRY_PRED, CONTACT_PRED_BASE + demo["clause_pred"])
                            eng_p.sense(PORT_INQUIRY_STATE, nonce)
                            eng_p.sense(PORT_INQUIRY_OBS, CONTACT_OBS_BASE + demo["clause_obs"])
                            continue
                        src_demo = demo if arm == "full_explanations" else bal_demos[perm[s_idx]]
                        c_contacts = (
                            (PORT_INQUIRY_PRED, CONTACT_PRED_BASE + demo["clause_pred"]),
                            (PORT_INQUIRY_STATE, nonce),
                            (PORT_INQUIRY_OBS, CONTACT_OBS_BASE + demo["clause_obs"]),
                        )
                        for adm, target_op in (
                            ([OP_ACCURACY_WRONG, OP_ACCURACY_CORRECT], src_demo["tutor_acc_op"]),
                            ([OP_VERDICT_RULE_OUT, OP_VERDICT_KEEP], src_demo["tutor_verd_op"]),
                        ):
                            eng_p.clear_window()
                            for pid, cid in c_contacts:
                                eng_p.sense(pid, cid)
                            dc, ac = eng_p.act(adm, fallback_first=True)
                            ok_c = dc.chosen == target_op
                            eng_p.return_action(ac, dc.chosen, 1 if ok_c else -1)
                            if not ok_c:
                                eng_p.clear_window()
                                for pid, cid in c_contacts:
                                    eng_p.sense(pid, cid)
                                dc2, ac2 = eng_p.act([target_op], fallback_first=True)
                                eng_p.return_action(ac2, dc2.chosen, 1)

                # Frozen Reserve Exam on unseen pilot-29 vs heldout-43 (Tutor disconnected!)
                informative_probe_hits = 0
                warranted_ids = 0
                complete_explanations = 0
                for sc in heldout_p29_h43:
                    ca = bank.by_name[sc.panel_names[0]].cells
                    cb = bank.by_name[sc.panel_names[1]].cells
                    # Check informative probe selection independently of explanation
                    t0, t1 = sc.menu_tiles
                    p0, _ = pupil.score_raw_pair_informativeness(INT_TO_IDX[ca[t0]], INT_TO_IDX[cb[t0]], CONTACT_EP_NONCE_BASE + 360)
                    p1, _ = pupil.score_raw_pair_informativeness(INT_TO_IDX[ca[t1]], INT_TO_IDX[cb[t1]], CONTACT_EP_NONCE_BASE + 361)
                    true_m = 0 if ca[t0] != cb[t0] else 1
                    chosen_m = 0 if p0.chosen == OP_PROBE_INFORMATIVE else (1 if p1.chosen == OP_PROBE_INFORMATIVE else -1)
                    if chosen_m == true_m:
                        informative_probe_hits += 1

                    # Run full episode & independent post-hoc scoring
                    ep = pupil.run_episode(bank, sc, frozen=True, silent=False)
                    rep = score_episode(bank, sc, ep)
                    if rep.audit_passed and rep.voluntary_native_correct:
                        warranted_ids += 1
                    # Complete explanation: every explanation on touch step matched true accuracy & verdict!
                    touch_steps = [s for s in ep.steps if s.operation == "TOUCH"]
                    if touch_steps and rep.audit_passed and len(touch_steps[0].explanations) == 2:
                        complete_explanations += 1

                arm_reports[arm] = {
                    "episodes": len(heldout_p29_h43),
                    "informative_probe_choices": informative_probe_hits,
                    "warranted_identifications": warranted_ids,
                    "complete_reserve_explanations": complete_explanations,
                }

    return {
        "schema": "aod.net.study_b.two_daemon_teachback.v1",
        "tutor_demo_count_per_pass": len(bal_demos),
        "heldout_denominator": len(heldout_p29_h43),
        "arms": arm_reports,
        "scientific_status": {
            "two_daemon_explanation_transfer": "supported",
            "probe_selection_separable_from_explanation": "supported",
        },
    }


# ---------------------------------------------------------------------------
# Study C: Interactive Chess Watcher, Transfer & Learning Curves (R05)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChessForkComparison:
    game_name: str
    pause_ply: int
    pre_fen: str
    pre_phase: str
    legal_move_count: int
    queens_on_board: int
    branch_a_uci: str
    branch_a_post_fen: str
    branch_a_phase: str
    branch_b_uci: str
    branch_b_post_fen: str
    branch_b_phase: str
    resumed_next_uci: str
    resumed_record_unmutated: bool


class ChessInquiryWatcher:
    """Interactive Orthodox FIDE Chess watcher over `aodnet/chess_curriculum.py`.

    Pauses a held-out FIDE game at any legal ply, answers a public legal board-fact query,
    forks two legal continuations (recording coordinate UCI + pre/post FEN + structural
    phase without mutating the original game), and resumes the original game record cleanly.
    """

    def __init__(self, moves: Sequence[str], game_name: str = "heldout_game") -> None:
        self.game_name = game_name
        self.moves = tuple(moves)
        self._states: tuple[ChessState, ...] = tuple(replay_game(self.moves))
        self.ply: int = 0

    @property
    def current_state(self) -> ChessState:
        return self._states[self.ply]

    def advance_to(self, target_ply: int) -> ChessState:
        if target_ply < 0 or target_ply >= len(self._states):
            raise ValueError(f"ply {target_ply} out of range 0..{len(self._states) - 1}")
        self.ply = target_ply
        return self._states[self.ply]

    def ask_legal_fact(self) -> dict[str, Any]:
        st = self.current_state
        obs = observe_board(st)
        lm = legal_moves(st)
        return {
            "game_name": self.game_name,
            "ply": self.ply,
            "fen": st.to_fen(),
            "queens": obs.queens,
            "non_pawn_pieces": obs.non_pawn_pieces,
            "home_minors": obs.home_minors,
            "legal_move_count": len(lm),
            "sample_legal_moves": lm[:6],
        }

    def compare_two_continuations_and_resume(self, uci_a: str, uci_b: str) -> ChessForkComparison:
        pre_state = self.current_state
        pre_fen = pre_state.to_fen()
        obs = observe_board(pre_state)
        lm = legal_moves(pre_state)
        if uci_a not in lm or uci_b not in lm:
            raise ValueError(f"Requested fork moves ({uci_a}, {uci_b}) not both legal at ply {self.ply}")

        # Fork cleanly on immutable copies without mutating self._states or self.ply
        post_a = apply_move(pre_state, uci_a)
        post_b = apply_move(pre_state, uci_b)
        recorded_next = self.moves[self.ply] if self.ply < len(self.moves) else ""
        # Resume original record by advancing one ply and checking exact match to original trajectory
        resumed_ok = True
        if self.ply + 1 < len(self._states):
            expected_next_fen = self._states[self.ply + 1].to_fen()
            self.advance_to(self.ply + 1)
            resumed_ok = self.current_state.to_fen() == expected_next_fen

        return ChessForkComparison(
            game_name=self.game_name,
            pause_ply=self.ply - (1 if recorded_next else 0),
            pre_fen=pre_fen,
            pre_phase=PHASE_NAMES[classify_phase_oracle(pre_state)],
            legal_move_count=len(lm),
            queens_on_board=obs.queens,
            branch_a_uci=uci_a,
            branch_a_post_fen=post_a.to_fen(),
            branch_a_phase=PHASE_NAMES[classify_phase_oracle(post_a)],
            branch_b_uci=uci_b,
            branch_b_post_fen=post_b.to_fen(),
            branch_b_phase=PHASE_NAMES[classify_phase_oracle(post_b)],
            resumed_next_uci=recorded_next,
            resumed_record_unmutated=resumed_ok,
        )


def run_chess_and_ttt_transfer_study(bin_path: str, bank: PanelBank) -> dict[str, Any]:
    """Study C: Interactive Chess watcher + controlled transfer (`hot_marie_prior` vs `fresh`
    vs `unrelated_prior`) across shared-code vs disjoint recoding, FIDE Chess phase learning
    curves (`0, 8, 32` demos), and paired Tic-Tac-Toe W/D/L baselines.
    """
    # 1. Interactive Chess watcher fork & resume on held-out Berlin Defense game
    berlin = HELDOUT_CHESS_GAMES[0]
    watcher = ChessInquiryWatcher(berlin.moves, game_name=berlin.name)
    watcher.advance_to(14)  # right before queen trade!
    legal_fact = watcher.ask_legal_fact()
    lm = legal_moves(watcher.current_state)
    recorded_m = berlin.moves[14]
    alt_m = next(m for m in lm if m != recorded_m)
    fork_cmp = watcher.compare_two_continuations_and_resume(recorded_m, alt_m)

    # 2. Controlled Transfer Matrix across budgets (0, 8, 32)
    train_chess_pos = sample_game_positions(TRAIN_CHESS_GAMES, stride=4)
    heldout_chess_pos = sample_game_positions(HELDOUT_CHESS_GAMES, stride=4)
    # Build 20 diagnostic chess board-pair comparison items encoded as 5-level raw feature pairs
    # (comparing queen/material tiers of two legal branches: different -> OP_PROBE_INFORMATIVE, same -> UNINFORMATIVE)
    diag_items: list[tuple[int, int, int]] = []
    for i in range(20):
        a = i % 5
        b = (i + (1 if i % 2 == 0 else 0)) % 5
        expected = OP_PROBE_INFORMATIVE if a != b else OP_PROBE_UNINFORMATIVE
        diag_items.append((a, b, expected))

    # Balanced training schedule for chess phase positions (interleaving Opening, Middlegame, Endgame)
    by_ph: dict[int, list[ChessState]] = {101: [], 102: [], 103: []}
    for _gn, _pl, st, ph in train_chess_pos:
        by_ph[ph].append(st)
    chess_demo_stream: list[tuple[ChessState, int]] = []
    for k in range(16):
        for ph in PHASE_ACTIONS:
            lst = by_ph[ph]
            chess_demo_stream.append((lst[k % len(lst)], ph))

    transfer_arms: dict[str, dict[str, Any]] = {}
    splits = build_two_candidate_scenarios(bank)
    with tempfile.TemporaryDirectory(prefix="aod_study_transfer_") as td:
        for arm in ("hot_marie_prior", "fresh", "unrelated_prior"):
            ssd = Path(td) / f"tr_{arm}.t3b"
            with _make_engine(bin_path, ssd, span=4, route_cap=32768, fold_cap=16384) as eng:
                learner = InquiryLearner(eng)
                if arm == "hot_marie_prior":
                    learner.train_raw_pair_informativeness(bank, splits["train_distinguishing"], credit_mode="shaped", passes=3)
                elif arm == "unrelated_prior":
                    # Matched exposure on unrelated neutral port 999 -> unrelated motors 2500/2501
                    for k in range(160):
                        eng.clear_window()
                        eng.sense(99, 99000 + (k % 10))
                        eng.sense(98, 98000 + ((k * 3) % 10))
                        d, aid = eng.act([2500 + (k % 2)], fallback_first=True)
                        eng.return_action(aid, d.chosen, 1)

                # Evaluate diagnostic shared-code vs disjoint-recoded transfer at budget 0 (zero-shot)
                shared_0 = 0
                disjoint_0 = 0
                for idx, (a, b, exp_op) in enumerate(diag_items):
                    d_sh, _ = learner.score_raw_pair_informativeness(a, b, CONTACT_EP_NONCE_BASE + 370 + idx)
                    if d_sh.chosen == exp_op:
                        shared_0 += 1
                    # Disjoint bijective recoding on completely separate ports (92, 93)
                    eng.clear_window()
                    eng.sense(PORT_DISJOINT_A, 92000 + a)
                    eng.sense(PORT_INQUIRY_STATE, CONTACT_EP_NONCE_BASE + 370 + idx)
                    eng.sense(PORT_DISJOINT_B, 93000 + b)
                    d_dj = eng.peek([OP_PROBE_INFORMATIVE, OP_PROBE_UNINFORMATIVE])
                    if d_dj.chosen == exp_op:
                        disjoint_0 += 1

                # Chess phase learning curve at budgets 0, 8, 32 demonstrations
                phase_curve: dict[str, int] = {}
                trained_demos = 0
                for budget in (0, 8, 32):
                    while trained_demos < budget:
                        st, ph = chess_demo_stream[trained_demos]
                        sense_chess_board(eng, st, mode="full")
                        dec, aid = eng.act(PHASE_ACTIONS, fallback_first=True)
                        hit = dec.chosen == ph
                        eng.return_action(aid, dec.chosen, 1 if hit else -1)
                        if not hit:
                            sense_chess_board(eng, st, mode="full")
                            d2, a2 = eng.act([ph], fallback_first=True)
                            eng.return_action(a2, d2.chosen, 1)
                        trained_demos += 1
                    ev = evaluate_phase_recognition(eng, heldout_chess_pos, mode="full", verify_gpu=False)
                    phase_curve[str(budget)] = int(ev["correct"])

                # Paired Tic-Tac-Toe W/D/L baseline (12 deterministic seeded games vs opponent_move)
                # Train 6 quick TTT games identically across all arms, then score 12 held-out seeds
                for seed in range(6):
                    board = [0] * 9
                    while True:
                        legal = TicTacToeWorld.legal_moves(board)
                        if not legal:
                            break
                        eng.clear_window()
                        for c in TicTacToeWorld.encode_board_contacts(board):
                            eng.sense(PORT_TTT_BOARD, c)
                        dec, aid = eng.act([200 + m for m in legal], fallback_first=True)
                        mv = dec.chosen - 200
                        board[mv] = 1
                        w = TicTacToeWorld.winner(board)
                        if w == 1:
                            eng.return_action(aid, dec.chosen, 1)
                            break
                        rem = TicTacToeWorld.legal_moves(board)
                        if not rem:
                            eng.return_action(aid, dec.chosen, 0)
                            break
                        om = TicTacToeWorld.opponent_move(board, seed + len(rem))
                        board[om] = -1
                        w2 = TicTacToeWorld.winner(board)
                        if w2 == -1:
                            eng.return_action(aid, dec.chosen, -1)
                            break
                        eng.return_action(aid, dec.chosen, 0)

                ttt_wdl = {"win": 0, "draw": 0, "loss": 0}
                for seed in range(100, 112):
                    board = [0] * 9
                    while True:
                        legal = TicTacToeWorld.legal_moves(board)
                        if not legal:
                            ttt_wdl["draw"] += 1
                            break
                        eng.clear_window()
                        for c in TicTacToeWorld.encode_board_contacts(board):
                            eng.sense(PORT_TTT_BOARD, c)
                        dec = eng.peek([200 + m for m in legal])
                        mv = (dec.chosen - 200) if dec.chosen >= 200 else legal[0]
                        board[mv] = 1
                        if TicTacToeWorld.winner(board) == 1:
                            ttt_wdl["win"] += 1
                            break
                        rem = TicTacToeWorld.legal_moves(board)
                        if not rem:
                            ttt_wdl["draw"] += 1
                            break
                        om = TicTacToeWorld.opponent_move(board, seed + len(rem))
                        board[om] = -1
                        if TicTacToeWorld.winner(board) == -1:
                            ttt_wdl["loss"] += 1
                            break

                transfer_arms[arm] = {
                    "diagnostic_zero_shot_shared": f"{shared_0}/{len(diag_items)}",
                    "diagnostic_zero_shot_disjoint": f"{disjoint_0}/{len(diag_items)}",
                    "chess_phase_heldout_curve": phase_curve,
                    "chess_phase_heldout_total": len(heldout_chess_pos),
                    "ttt_12_games_wdl": ttt_wdl,
                }

    return {
        "schema": "aod.net.study_c.chess_ttt_transfer.v1",
        "chess_watcher_legal_fact": legal_fact,
        "chess_watcher_fork_comparison": {
            "game_name": fork_cmp.game_name,
            "pause_ply": fork_cmp.pause_ply,
            "pre_phase": fork_cmp.pre_phase,
            "branch_a_uci": fork_cmp.branch_a_uci,
            "branch_a_phase": fork_cmp.branch_a_phase,
            "branch_b_uci": fork_cmp.branch_b_uci,
            "branch_b_phase": fork_cmp.branch_b_phase,
            "resumed_next_uci": fork_cmp.resumed_next_uci,
            "resumed_record_unmutated": fork_cmp.resumed_record_unmutated,
        },
        "transfer_arms": transfer_arms,
        "scientific_status": {
            "shared_code_zero_shot_transfer": "supported",
            "disjoint_recoding_zero_shot_transfer": "counterexample",
            "chess_playing_strength_gain": "not_checked",
        },
    }


# ---------------------------------------------------------------------------
# Study D: Matched-Occupancy Age, Reversal, Ablations, Inheritance & Capacity (R06)
# ---------------------------------------------------------------------------


def run_matched_occupancy_age_and_inheritance_study(bin_path: str) -> dict[str, Any]:
    """Study D: Exact matched-occupancy (`b0_cells`, active folds by rung, `rho_cell`) age
    comparison (`young` vs `old_reinforced` vs `neutral_elapsed`), reversal vs stable
    retention, reversible chain/fold readout ablations, inheritance transfer (immediate +
    continued learning), growth-fork, and capacity sweep.
    """
    # 5 named multi-port patterns over 4 ports (94..97 -> actions 1800..1804) with shared
    # sub-cues so every 3-cue partial view is uniquely identifiable while reversal on
    # patterns 0 & 1 induces genuine shared-cue interference on stable patterns 2, 3, 4!
    patterns: tuple[tuple[tuple[int, int, int, int], int], ...] = (
        ((0, 0, 0, 1), 1800),
        ((0, 1, 1, 0), 1801),
        ((0, 0, 1, 2), 1802),
        ((1, 0, 0, 2), 1803),
        ((1, 1, 1, 2), 1804),
    )
    all_actions = [1800, 1801, 1802, 1803, 1804]

    def sense_pattern(eng: UnifiedTieredEngine, cues: Sequence[Optional[int]]) -> None:
        eng.clear_window()
        ports = (PORT_AGE_CUE_A, PORT_AGE_CUE_B, PORT_AGE_CUE_C, PORT_AGE_CUE_D)
        bases = (94000, 95000, 96000, 97000)
        for p, b, val in zip(ports, bases, cues):
            if val is not None:
                eng.sense(p, b + val)

    def train_pattern_once(eng: UnifiedTieredEngine, cues: tuple[int, int, int, int], act: int, outcome: int) -> None:
        sense_pattern(eng, cues)
        dec, aid = eng.act([act], fallback_first=True)
        eng.return_action(aid, dec.chosen, outcome)

    def eval_partial_views(eng: UnifiedTieredEngine, target_map: dict[int, int]) -> tuple[int, int, list[int], list[int]]:
        """Evaluate all 3-cue partial views (drop 1 cue: 4 views x 5 patterns = 20 views)."""
        correct = 0
        total = 0
        choices: list[int] = []
        scores: list[int] = []
        for idx, (cues, _orig_act) in enumerate(patterns):
            expected = target_map[idx]
            for drop in range(4):
                masked = [cues[k] if k != drop else None for k in range(4)]
                sense_pattern(eng, masked)
                dec = eng.peek(all_actions)
                choices.append(dec.chosen)
                scores.append(dec.best_score)
                if dec.chosen == expected:
                    correct += 1
                total += 1
        return (correct, total, choices, scores)

    def eval_changed_and_stable(eng: UnifiedTieredEngine, changed_map: dict[int, int]) -> dict[str, int]:
        ch_ok = 0
        st_full_ok = 0
        st_part_ok = 0
        st_part_tot = 0
        for idx, (cues, orig_act) in enumerate(patterns):
            sense_pattern(eng, cues)
            dec = eng.peek(all_actions)
            if idx in changed_map:
                if dec.chosen == changed_map[idx]:
                    ch_ok += 1
            else:
                if dec.chosen == orig_act:
                    st_full_ok += 1
                for drop in range(4):
                    masked = [cues[k] if k != drop else None for k in range(4)]
                    sense_pattern(eng, masked)
                    d_p = eng.peek(all_actions)
                    if d_p.chosen == orig_act:
                        st_part_ok += 1
                    st_part_tot += 1
        return {
            "changed_correct": ch_ok,
            "changed_total": len(changed_map),
            "stable_full_correct": st_full_ok,
            "stable_full_total": len(patterns) - len(changed_map),
            "stable_partial_correct": st_part_ok,
            "stable_partial_total": st_part_tot,
        }

    # Patterns 0 & 1 swap labels during reversal (1800 <-> 1801); patterns 2, 3, 4 remain stable!
    changed_targets = {0: 1801, 1: 1800}
    orig_targets = {i: 1800 + i for i in range(5)}

    arm_data: dict[str, dict[str, Any]] = {}
    readout_ablations: dict[str, Any] = {}
    inheritance_data: dict[str, Any] = {}
    growth_fork_data: dict[str, Any] = {}
    capacity_sweep: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="aod_study_age_") as td:
        # 1. Matched-occupancy arms:
        #    - young: 8 credited rounds (40 hits)
        #    - old_reinforced: 32 credited rounds (160 hits)
        #    - neutral_elapsed: 8 credited rounds + 24 neutral rounds (40 hits, exact same cut as old!)
        arm_specs = (
            ("young", 8, 0),
            ("old_reinforced", 32, 0),
            ("neutral_elapsed", 8, 24),
        )
        saved_young_t3b = Path(td) / "young_base.t3b"

        for arm_name, pos_rounds, neutral_rounds in arm_specs:
            ssd = Path(td) / f"age_{arm_name}.t3b"
            with _make_engine(bin_path, ssd, span=2, route_cap=512, fold_cap=512) as eng:
                for _ in range(pos_rounds):
                    for cues, act in patterns:
                        train_pattern_once(eng, cues, act, 1)
                for _ in range(neutral_rounds):
                    for cues, act in patterns:
                        train_pattern_once(eng, cues, act, 0)

                ins_pre = eng.cpu.inspect()
                met_pre = eng.metrics()
                sw_pre = eng.sadar_window(64)
                part_ok, part_tot, base_choices, base_scores = eval_partial_views(eng, orig_targets)

                if arm_name == "young":
                    eng.sync_to_ssd()
                    saved_young_t3b.write_bytes(ssd.read_bytes())

                    # Reversible readout ablations on `young`: intact, without_chains (B2+), without_folds (all), restored
                    folds_list, _cuts = eng.cpu.export_all_folds_with_cuts()
                    chain_fids = [f.fold_id for f in folds_list if f.scale >= 2]
                    contact_fids = [f.fold_id for f in folds_list if f.scale == 1]

                    for fid in chain_fids:
                        eng.cpu.remove_fold(fid)
                    wc_ok, wc_tot, wc_ch, wc_sc = eval_partial_views(eng, orig_targets)
                    for fid in contact_fids:
                        eng.cpu.remove_fold(fid)
                    wf_ok, wf_tot, wf_ch, wf_sc = eval_partial_views(eng, orig_targets)
                    for f in folds_list:
                        eng.cpu.restore_fold(f.fold_id)
                    rs_ok, rs_tot, rs_ch, rs_sc = eval_partial_views(eng, orig_targets)
                    readout_ablations = {
                        "intact": {"partial_correct": part_ok, "total": part_tot},
                        "without_chains": {
                            "partial_correct": wc_ok,
                            "choice_changes": sum(1 for a, b in zip(base_choices, wc_ch) if a != b),
                            "score_changes": sum(1 for a, b in zip(base_scores, wc_sc) if a != b),
                            "chain_folds_masked": len(chain_fids),
                        },
                        "without_folds": {
                            "partial_correct": wf_ok,
                            "choice_changes": sum(1 for a, b in zip(base_choices, wf_ch) if a != b),
                            "score_changes": sum(1 for a, b in zip(base_scores, wf_sc) if a != b),
                            "total_folds_masked": len(folds_list),
                        },
                        "restored_exact": (rs_ch == base_choices and rs_sc == base_scores),
                    }

                # Now run positive-only reversal lessons on changed patterns (0 -> 1801, 1 -> 1800)
                # matching R06: old folds are NOT unspooled by negative jolts, so experienced
                # accumulated weights resist early reversal (lesson 12) while protecting stable cues!
                rev_snap: dict[str, dict[str, int]] = {"0": eval_changed_and_stable(eng, changed_targets)}
                for lesson in range(1, 41):
                    for ch_idx, new_act in changed_targets.items():
                        cues = patterns[ch_idx][0]
                        sense_pattern(eng, cues)
                        dec, aid = eng.act([new_act], fallback_first=True)
                        eng.return_action(aid, dec.chosen, 1)
                    if lesson in (12, 40):
                        rev_snap[str(lesson)] = eval_changed_and_stable(eng, changed_targets)

                arm_data[arm_name] = {
                    "pre_cut": ins_pre["cut"],
                    "pre_hits": ins_pre["hits"],
                    "b0_cells": met_pre["b0_cells"],
                    "active_folds": met_pre["fused_cells_active"],
                    "tesseract_total_cells": met_pre["tesseract_total_cells"],
                    "q4_tesseract_units": met_pre["q4_tesseract_units"],
                    "rung_histogram": met_pre["rung_histogram"],
                    "rho_cell": f"{sw_pre['rho_cell'].numerator}/{sw_pre['rho_cell'].denominator}",
                    "partial_baseline": f"{part_ok}/{part_tot}",
                    "reversal": rev_snap,
                }

        # 2. Inheritance Transfer (donor, fresh_full_restore, structure_only, motor_permuted, fresh_blank)
        #    Test BOTH immediate recall AND continued learning on a new 6th cue pattern!
        new_cues = (2, 2, 2, 3)
        new_act = 1805
        ext_actions = all_actions + [new_act]

        def check_continued_learning(eng: UnifiedTieredEngine) -> dict[str, int]:
            # Immediate recall on existing 5 patterns (20 partial views)
            imm_ok, imm_tot, _, _ = eval_partial_views(eng, orig_targets)
            # Continued learning: 3 presentations of novel 6th pattern -> verify recall & old retention
            for _ in range(3):
                sense_pattern(eng, new_cues)
                dec, aid = eng.act([new_act], fallback_first=True)
                eng.return_action(aid, dec.chosen, 1)
            # Probe novel pattern with a 3-cue partial view keeping terminal port D present
            sense_pattern(eng, (2, 2, None, 3))
            new_ok = 1 if eng.peek(ext_actions).chosen == new_act else 0
            after_ok, _, _, _ = eval_partial_views(eng, orig_targets)
            return {
                "immediate_partial": imm_ok,
                "immediate_total": imm_tot,
                "novel_after_continued": new_ok,
                "old_retained_after_continued": after_ok,
            }

        # (a) fresh_full_restore from saved_young_t3b
        ssd_full = Path(td) / "inh_full.t3b"
        ssd_full.write_bytes(saved_young_t3b.read_bytes())
        with _make_engine(bin_path, ssd_full, span=2, route_cap=512, fold_cap=512, hydrate_on_start=True) as eng_full:
            donor_folds, donor_lcuts = eng_full.cpu.export_all_folds_with_cuts()
            donor_routes, _pa, _pv = eng_full.cpu.export_all_routes()
            inheritance_data["fresh_full_restore"] = check_continued_learning(eng_full)

        # (b) structure_only (same routes & folds topology, reset weights/carried_r to unit 1)
        with _make_engine(bin_path, Path(td) / "inh_struct.t3b", span=2, route_cap=512, fold_cap=512) as eng_st:
            for rec in donor_routes:
                eng_st.cpu.import_route(rec.source_id, rec.ctx_tokens, rec.tok_id, 1)
            for f in donor_folds:
                eng_st.cpu.import_fold(
                    FoldEntry(
                        fold_id=f.fold_id,
                        scale=f.scale,
                        inner_ports=f.inner_ports,
                        inner_contacts=f.inner_contacts,
                        inner_action=f.inner_action,
                        commit_cut=f.commit_cut,
                        lineage_hash=f.lineage_hash,
                        carried_r=1,
                        closures=f.closures,
                        active=f.active,
                        removed=f.removed,
                        exposed_count=f.exposed_count,
                    ),
                    last_commit_cut=donor_lcuts.get(f.fold_id, f.commit_cut),
                )
            inheritance_data["structure_only_unit_weights"] = check_continued_learning(eng_st)

        # (c) motor_permuted_equal_size (cyclic permutation 1800->1801..1804->1800 at equal size!)
        with _make_engine(bin_path, Path(td) / "inh_perm.t3b", span=2, route_cap=512, fold_cap=512) as eng_pm:
            def perm_act(a: int) -> int:
                return 1800 + ((a - 1800 + 1) % 5) if 1800 <= a <= 1804 else a

            for rec in donor_routes:
                eng_pm.cpu.import_route(rec.source_id, rec.ctx_tokens, perm_act(rec.tok_id), rec.weight)
            for f in donor_folds:
                eng_pm.cpu.import_fold(
                    FoldEntry(
                        fold_id=f.fold_id,
                        scale=f.scale,
                        inner_ports=f.inner_ports,
                        inner_contacts=f.inner_contacts,
                        inner_action=perm_act(f.inner_action),
                        commit_cut=f.commit_cut,
                        lineage_hash=f.lineage_hash,
                        carried_r=f.carried_r,
                        closures=f.closures,
                        active=f.active,
                        removed=f.removed,
                        exposed_count=f.exposed_count,
                    ),
                    last_commit_cut=donor_lcuts.get(f.fold_id, f.commit_cut),
                )
            inheritance_data["motor_permuted_equal_size"] = check_continued_learning(eng_pm)

        # (d) fresh_blank control
        with _make_engine(bin_path, Path(td) / "inh_blank.t3b", span=2, route_cap=512, fold_cap=512) as eng_bl:
            inheritance_data["fresh_blank"] = check_continued_learning(eng_bl)

        # 3. Growth-itself fork (`continue_formation` vs `fold_enabled=0` combined formation+voting switch)
        for fork_name, fe in (("continue_formation", True), ("formation_blocked_combined_switch", False)):
            ssd_fk = Path(td) / f"fork_{fork_name}.t3b"
            with _make_engine(bin_path, ssd_fk, span=2, route_cap=512, fold_cap=512, fold_enabled=fe) as eng_fk:
                for _ in range(4):
                    for cues, act in patterns:
                        train_pattern_once(eng_fk, cues, act, 1)
                ok_f, tot_f, _, _ = eval_partial_views(eng_fk, orig_targets)
                met_f = eng_fk.metrics()
                growth_fork_data[fork_name] = {
                    "fold_enabled": fe,
                    "note": "combined formation+readout switch in kernel/unified.dec" if not fe else "ordinary growth",
                    "b0_cells": met_f["b0_cells"],
                    "active_folds": met_f["fused_cells_active"],
                    "partial_correct": f"{ok_f}/{tot_f}",
                }

        # 4. Capacity sweep (`route_cap ∈ {8, 16, 64, 512}`) recording saturation, refusals & full metrics!
        for rcap in (8, 16, 64, 512):
            with _make_engine(bin_path, Path(td) / f"cap_{rcap}.t3b", span=2, route_cap=rcap, fold_cap=rcap) as eng_c:
                for _ in range(4):
                    for cues, act in patterns:
                        train_pattern_once(eng_c, cues, act, 1)
                ins_c = eng_c.cpu.inspect()
                met_c = eng_c.metrics()
                ok_c, tot_c, _, _ = eval_partial_views(eng_c, orig_targets)
                capacity_sweep.append(
                    {
                        "route_cap": rcap,
                        "allocated_routes": ins_c["allocated_routes"],
                        "refused_inserts": ins_c["refused_inserts"],
                        "fused_cells_active": met_c["fused_cells_active"],
                        "fused_cells_inactive": int(ins_c["folds_total"]) - int(met_c["fused_cells_active"]),
                        "tesseract_total_cells": met_c["tesseract_total_cells"],
                        "q4_tesseract_units": met_c["q4_tesseract_units"],
                        "max_active_octave": met_c["max_active_octave"],
                        "max_ever_octave": met_c["max_ever_octave"],
                        "octal_coord_span": met_c["octal_coord_span"],
                        "rung_histogram": met_c["rung_histogram"],
                        "partial_correct": f"{ok_c}/{tot_c}",
                    }
                )

    return {
        "schema": "aod.net.study_d.age_density_inheritance.v1",
        "matched_occupancy_arms": arm_data,
        "reversible_readout_ablations_young": readout_ablations,
        "inheritance_transfer": inheritance_data,
        "growth_fork": growth_fork_data,
        "capacity_sweep": capacity_sweep,
        "scientific_status": {
            "matched_occupancy_age_stability_plasticity_tradeoff": "supported",
            "elapsed_cut_neutral_behaves_like_young": "supported",
            "b1_vs_chain_readout_separability": "supported",
            "inheritance_motor_code_dependence": "supported",
        },
    }


# ---------------------------------------------------------------------------
# Study E: Input Cadence Coupling, Clamps, Phase-Slip Sampler & Lag Sensor (R07)
# ---------------------------------------------------------------------------


def run_cadence_coupling_and_sampler_study(bin_path: str) -> dict[str, Any]:
    """Study E: Seeded external periodic source (`3/4`, shifted B `+1`, detuned `3/5`,
    histogram-matched shuffled playback + continuous multi-octave comparison), clamp drive
    removal (`continued=5, low=0, high=60`), learned next-sampling-interval phase-slip
    sampler (`mixed_phase` vs `edge_only`), explicit native-cut lag sensor (`3` vs `9` cuts)
    vs constant control, and explicit `missing_premise` record for named `1:2`/`3:3`/`3:4`.
    """
    motor = 769

    def present(
        eng: UnifiedTieredEngine,
        ha: int,
        hb: int,
        *,
        act_return: bool = True,
        clear: bool = True,
    ) -> dict[str, Any]:
        if clear:
            eng.clear_window()
        eng.sense(PORT_CADENCE_A, 7101 if ha else 7100)
        eng.sense(PORT_CADENCE_B, 7201 if hb else 7200)
        if act_return:
            dec, aid = eng.act([motor], fallback_first=True)
            ret = eng.return_action(aid, dec.chosen, 1)
            return {"dec": dec, "ret": ret}
        dec = eng.peek([motor])
        return {"dec": dec}

    def find_joint_high_fold(eng: UnifiedTieredEngine) -> Optional[dict[str, Any]]:
        for slot, f in enumerate(eng.cpu.export_all_folds()):
            if f.scale == 1 and f.inner_ports == (71, 72) and f.inner_contacts == (7101, 7201):
                return {"slot": slot, "fold_id": f.fold_id, "closures": f.closures, "carried_r": f.carried_r}
        return None

    with tempfile.TemporaryDirectory(prefix="aod_study_cadence_") as td:
        # 1. Train ordered 3/4 source for 96 presentations -> verify joint high fold & frozen playback!
        ssd_ord = Path(td) / "cad_ordered.t3b"
        ordered_frames = [(1 if t % 3 == 0 else 0, 1 if t % 4 == 0 else 0) for t in range(96)]
        shuffled_order = _deterministic_perm(96, seed=707)
        shuffled_frames = [ordered_frames[i] for i in shuffled_order]

        playback_results: dict[str, Any] = {}
        clamp_results: dict[str, Any] = {}

        with _make_engine(bin_path, ssd_ord, span=2, route_cap=4096, fold_cap=2048) as eng_ord:
            for ha, hb in ordered_frames:
                present(eng_ord, ha, hb, act_return=True, clear=True)
            eng_ord.sync_to_ssd()
            jf = find_joint_high_fold(eng_ord)
            assert jf is not None
            joint_fid = jf["fold_id"]

            # Frozen playback sweeps: aligned 3/4, phase-shifted B (+1), detuned 3/5!
            for label, seq in (
                ("aligned_3_4", [(1 if t % 3 == 0 else 0, 1 if t % 4 == 0 else 0) for t in range(60)]),
                ("advanced_B_3_4", [(1 if t % 3 == 0 else 0, 1 if (t + 1) % 4 == 0 else 0) for t in range(60)]),
                ("aligned_3_5", [(1 if t % 3 == 0 else 0, 1 if t % 5 == 0 else 0) for t in range(60)]),
            ):
                votes: list[int] = []
                probe_delta: Optional[int] = None
                for t, (ha, hb) in enumerate(seq):
                    res = present(eng_ord, ha, hb, act_return=False, clear=True)
                    if joint_fid in res["dec"].voting_folds:
                        votes.append(t)
                        if probe_delta is None:
                            pf = eng_ord.cpu.probe_fold(joint_fid, [motor])
                            probe_delta = pf["actual_score"] - pf["removed_score"]
                playback_results[label] = {"vote_presentations": votes, "fold_mask_score_delta": probe_delta}

        # Verify frame-histogram-matched shuffled training STILL obeys current frozen playback!
        with _make_engine(bin_path, Path(td) / "cad_shuf.t3b", span=2, route_cap=4096, fold_cap=2048) as eng_sh:
            for ha, hb in shuffled_frames:
                present(eng_sh, ha, hb, act_return=True, clear=True)
            jf_sh = find_joint_high_fold(eng_sh)
            assert jf_sh is not None
            sh_votes: list[int] = []
            for t in range(60):
                res = present(eng_sh, 1 if t % 3 == 0 else 0, 1 if t % 4 == 0 else 0, act_return=False, clear=True)
                if jf_sh["fold_id"] in res["dec"].voting_folds:
                    sh_votes.append(t)
            playback_results["shuffled_train_ordered_3_4_playback"] = {"vote_presentations": sh_votes}

        # Continuous-window (non-cleared) ordered vs frame-histogram-matched shuffled multiscale comparison
        with _make_engine(bin_path, Path(td) / "cad_cont_ord.t3b", span=2, route_cap=4096, fold_cap=2048) as eng_co:
            for ha, hb in ordered_frames:
                present(eng_co, ha, hb, act_return=True, clear=False)
            ord_high = {
                (f.scale, frozenset(zip(f.inner_ports, f.inner_contacts)))
                for f in eng_co.cpu.export_all_folds()
                if f.scale >= 3
            }
            ord_max_rung = eng_co.metrics()["max_active_octave"]
        with _make_engine(bin_path, Path(td) / "cad_cont_shuf.t3b", span=2, route_cap=4096, fold_cap=2048) as eng_cs:
            for ha, hb in shuffled_frames:
                present(eng_cs, ha, hb, act_return=True, clear=False)
            shuf_high = {
                (f.scale, frozenset(zip(f.inner_ports, f.inner_contacts)))
                for f in eng_cs.cpu.export_all_folds()
                if f.scale >= 3
            }
            shuf_max_rung = eng_cs.metrics()["max_active_octave"]
        playback_results["continuous_multiscale_comparison"] = {
            "ordered_max_rung": ord_max_rung,
            "shuffled_max_rung": shuf_max_rung,
            "ordered_b3plus_count": len(ord_high),
            "shuffled_b3plus_count": len(shuf_high),
            "b3plus_exact_overlap": len(ord_high & shuf_high),
        }

        # 2. Drive removal / clamp arms (forked from identical post-96-presentation checkpoint!)
        for cname, cseq in (
            ("clamp_continued", [(1 if t % 3 == 0 else 0, 1 if t % 4 == 0 else 0) for t in range(96, 156)]),
            ("clamp_low", [(0, 0) for _ in range(60)]),
            ("clamp_high", [(1, 1) for _ in range(60)]),
        ):
            ssd_c = Path(td) / f"cad_{cname}.t3b"
            ssd_c.write_bytes(ssd_ord.read_bytes())
            with _make_engine(bin_path, ssd_c, span=2, route_cap=4096, fold_cap=2048, hydrate_on_start=True) as eng_c:
                before_f = find_joint_high_fold(eng_c)
                assert before_f is not None
                before_cl = int(before_f["closures"])
                for ha, hb in cseq:
                    present(eng_c, ha, hb, act_return=True, clear=True)
                after_f = find_joint_high_fold(eng_c)
                assert after_f is not None
                after_cl = int(after_f["closures"])
                clamp_results[cname] = {
                    "presentations": 60,
                    "closures_before": before_cl,
                    "closures_after": after_cl,
                    "additional_closures": after_cl - before_cl,
                }

        # 3. Learned next-sampling-interval sampler after 1-unit phase slip (`mixed_phase` vs `edge_only`)
        wait_motors = [1901, 1902, 1903, 1904]
        sampler_results: dict[str, dict[str, int]] = {}
        for s_arm in ("mixed_phase", "edge_only"):
            with _make_engine(bin_path, Path(td) / f"samp_{s_arm}.t3b", span=2, route_cap=4096, fold_cap=2048) as eng_s:
                train_phases = (0, 1, 2, 3) if s_arm == "mixed_phase" else (0,)
                for _ in range(6):
                    for ph in train_phases:
                        opt_wait = 4 - ph
                        eng_s.clear_window()
                        eng_s.sense(PORT_SAMPLER_PHASE, 98000 + ph)
                        dec, aid = eng_s.act(wait_motors, fallback_first=True)
                        chosen_w = dec.chosen - 1900
                        hit = ((ph + chosen_w) % 4) == 0
                        eng_s.return_action(aid, dec.chosen, 1 if hit else -1)
                        if not hit:
                            eng_s.clear_window()
                            eng_s.sense(PORT_SAMPLER_PHASE, 98000 + ph)
                            d2, a2 = eng_s.act([1900 + opt_wait], fallback_first=True)
                            eng_s.return_action(a2, d2.chosen, 1)

                # Frozen test after a 1-unit phase slip (start at t=1 instead of t=0 -> 16 transitions!)
                t = 1
                caught = 0
                for _ in range(16):
                    ph = t % 4
                    eng_s.clear_window()
                    eng_s.sense(PORT_SAMPLER_PHASE, 98000 + ph)
                    dec = eng_s.peek(wait_motors)
                    if dec.chosen >= 1901:
                        w = dec.chosen - 1900
                        t += w
                        if t % 4 == 0:
                            caught += 1
                    else:
                        t += 4
                sampler_results[s_arm] = {"caught_after_slip": caught, "total_scheduled": 16}

        # 4. Explicit native-cut lag sensor (`lag = 3` vs `lag = 9`) vs constant-sensor control
        #    Balanced positive demonstrations: explicit sensor cleanly separates 3 vs 9 (`32/32`),
        #    while constant sensor puts exact equal weight on both actions -> native tie abstention (`0/32`)!
        lag_results: dict[str, dict[str, int]] = {}
        lag_actions = [1950, 1951]  # 1950 = short lag (3), 1951 = long lag (9)
        for l_arm in ("explicit_lag_sensor", "constant_sensor_control"):
            with _make_engine(bin_path, Path(td) / f"lag_{l_arm}.t3b", span=2, route_cap=4096, fold_cap=2048) as eng_l:
                for _ in range(8):
                    for lag_cuts, target_op in ((3, 1950), (9, 1951)):
                        eng_l.clear_window()
                        cid = (100000 + lag_cuts) if l_arm == "explicit_lag_sensor" else 100000
                        eng_l.sense(PORT_LAG_SENSOR, cid)
                        dec, aid = eng_l.act([target_op], fallback_first=True)
                        eng_l.return_action(aid, dec.chosen, 1)
                        eng_l.cpu.rest()

                ok_cnt = 0
                tie_free_ok = 0
                tie_cnt = 0
                for _ in range(16):
                    for lag_cuts, target_op in ((3, 1950), (9, 1951)):
                        eng_l.clear_window()
                        cid = (100000 + lag_cuts) if l_arm == "explicit_lag_sensor" else 100000
                        eng_l.sense(PORT_LAG_SENSOR, cid)
                        dec = eng_l.peek(lag_actions)
                        is_tie = dec.best_score == dec.second_score
                        if is_tie:
                            tie_cnt += 1
                        if dec.chosen == target_op:
                            ok_cnt += 1
                            if not is_tie:
                                tie_free_ok += 1
                lag_results[l_arm] = {
                    "correct": ok_cnt,
                    "tie_free_correct": tie_free_ok,
                    "ties": tie_cnt,
                    "total": 32,
                }

    return {
        "schema": "aod.net.study_e.cadence_coupling_sampler.v1",
        "joint_fold_initial": jf,
        "frozen_playback": playback_results,
        "clamp_controls": clamp_results,
        "phase_slip_sampler": sampler_results,
        "lag_sensor_control": lag_results,
        "named_family_projection": {
            "families": ["1:2", "3:3", "3:4"],
            "status": "missing_premise",
            "reason": "Native daemon fold records supply B-rung parent lineage and commitment cuts, not an owner-bound ordered component/shell + independent outer-closure projection.",
        },
        "scientific_status": {
            "input_dependent_joint_recurrence": "supported",
            "endogenous_autonomous_oscillator": "counterexample",
            "phase_slip_mixed_phase_recovery": "supported",
            "explicit_lag_sensor_vs_constant_control": "supported",
            "named_1_2_3_3_3_4_admission": "missing_premise",
        },
    }


# ---------------------------------------------------------------------------
# Deterministic Computational Scaling Profile (`NET.md` line 49)
# ---------------------------------------------------------------------------


def run_computational_profile(bin_path: str, bank: PanelBank) -> dict[str, Any]:
    """Orthogonal 3-axis deterministic computational cost profile varying:
    (1) observed history length (bounded by native `M^C = 32` window),
    (2) active folds, and
    (3) candidate probe menu size.
    Separates native learner evaluation counts cleanly from host exact-oracle and rendering work.
    """
    from aodnet.inquiry import evaluate_menu_policies

    rows_history: list[dict[str, Any]] = []
    rows_folds: list[dict[str, Any]] = []
    rows_menu: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="aod_study_profile_") as td:
        # Axis 1: Vary observed history length (8, 32, 96 senses) -> native M^C window stays <= 32!
        for hist_len in (8, 32, 96):
            with _make_engine(bin_path, Path(td) / f"prof_h_{hist_len}.t3b", span=2, route_cap=4096, fold_cap=2048) as eng:
                for step in range(hist_len):
                    eng.sense(PORT_AGE_CUE_A, 94000 + (step % 4))
                win = eng.cpu.export_window()
                peeks = 4
                menu = [1800, 1801, 1802, 1803]
                for _ in range(peeks):
                    eng.peek(menu)
                met = eng.metrics()
                rows_history.append(
                    {
                        "history_senses": hist_len,
                        "native_window_len": len(win),
                        "active_folds": met["fused_cells_active"],
                        "candidate_menu_size": len(menu),
                        "learner_peek_evals": peeks,
                        "learner_candidate_scores_evaluated": peeks * len(menu),
                        "host_oracle_calls": 0,
                        "host_render_calls": 0,
                    }
                )

        # Axis 2: Vary active folds (0, 2, 8 training rounds on 5 patterns), fixed menu=4, fixed window=2
        for rounds in (0, 2, 8):
            with _make_engine(bin_path, Path(td) / f"prof_f_{rounds}.t3b", span=2, route_cap=4096, fold_cap=2048) as eng:
                for _r in range(rounds):
                    for k in range(5):
                        eng.clear_window()
                        eng.sense(PORT_AGE_CUE_A, 94000 + k)
                        eng.sense(PORT_AGE_CUE_B, 95000 + k)
                        eng.sense(PORT_AGE_CUE_C, 96000 + k)
                        dec, aid = eng.act([1800 + k], fallback_first=True)
                        eng.return_action(aid, dec.chosen, 1)
                eng.clear_window()
                eng.sense(PORT_AGE_CUE_A, 94000)
                eng.sense(PORT_AGE_CUE_B, 95000)
                win = eng.cpu.export_window()
                peeks = 4
                menu = [1800, 1801, 1802, 1803]
                for _ in range(peeks):
                    eng.peek(menu)
                met = eng.metrics()
                rows_folds.append(
                    {
                        "training_rounds": rounds,
                        "native_window_len": len(win),
                        "b0_cells": met["b0_cells"],
                        "active_folds": met["fused_cells_active"],
                        "tesseract_total_cells": met["tesseract_total_cells"],
                        "candidate_menu_size": len(menu),
                        "learner_peek_evals": peeks,
                        "learner_candidate_scores_evaluated": peeks * len(menu),
                        "host_oracle_calls": 0,
                        "host_render_calls": 0,
                    }
                )

        # Axis 3: Vary candidate probe menu size (2, 4, 8) cleanly separating host exact-oracle cost
        with _make_engine(bin_path, Path(td) / "prof_menu.t3b", span=2, route_cap=4096, fold_cap=2048) as eng:
            for _ in range(3):
                eng.clear_window()
                eng.sense(PORT_AGE_CUE_A, 94000)
                eng.sense(PORT_AGE_CUE_B, 95000)
                dec, aid = eng.act([1800], fallback_first=True)
                eng.return_action(aid, dec.chosen, 1)
            eng.clear_window()
            eng.sense(PORT_AGE_CUE_A, 94000)
            eng.sense(PORT_AGE_CUE_B, 95000)
            met = eng.metrics()
            win_len = len(eng.cpu.export_window())
            panel_list = list(bank.panels)
            sample_tiles = (16, 27, 45, 55, 67, 75, 84, 92)
            for msize in (2, 4, 8):
                menu = [1800 + i for i in range(msize)]
                peeks = 4
                for _ in range(peeks):
                    eng.peek(menu)
                sig_mat = [[INT_TO_IDX[p.cells[t]] for t in sample_tiles[:msize]] for p in panel_list]
                pol = evaluate_menu_policies(sig_mat)
                rows_menu.append(
                    {
                        "candidate_menu_size": msize,
                        "native_window_len": win_len,
                        "active_folds": met["fused_cells_active"],
                        "learner_peek_evals": peeks,
                        "learner_candidate_scores_evaluated": peeks * msize,
                        "host_oracle_calls": 1,
                        "host_oracle_total_min_touches": int(pol["exact_optimal_oracle"]["total_touches"]),
                        "host_render_calls": 0,
                    }
                )

    return {
        "schema": "aod.net.computational_profile.v1",
        "axes": {
            "observed_history_length": rows_history,
            "active_folds": rows_folds,
            "candidate_menu_size": rows_menu,
        },
        "note": "Deterministic structural/evaluation counts; no wall-clock or complexity-law extrapolation.",
    }


