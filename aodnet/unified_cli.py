"""Live Unified Pure-Wave `SELF` CLI (`python3 -m aodnet.unified_cli`).

Continuously runs and ingests text corpora, buried instructions, and real watched FIDE
Chess games into one persistent `.t3b` v2 brain backed by `kernel/unified_daemon.dec`
with exact `int64` GPU parity, passive `frg_decompose` / `sadar_coverage` / Tesseract
metrics, and `A7` causal port toggles.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from aodnet.chess_curriculum import (
    BURIED_PHASE_EXPECTED_CONTINUATIONS,
    DISTRACTOR_PARAGRAPHS,
    HELDOUT_CHESS_GAMES,
    PHASE_ACTIONS,
    PHASE_NAMES,
    PHASE_PROMPTS,
    TRAIN_CHESS_GAMES,
    ChessGameFixture,
    build_buried_chess_corpus,
    choose_phase_steered_move_mechanism_a,
    choose_phase_steered_move_mechanism_b,
    classify_phase_oracle,
    edit_remove_queens_only,
    edit_trade_queens_to_endgame,
    edit_undevelop_to_opening,
    evaluate_phase_recognition,
    extract_phase_move_boards,
    from_fen,
    ingest_book_text,
    observe_board,
    predict_chess_phase,
    recall_buried_continuation,
    sample_game_positions,
    train_phase_move_steering,
    watch_chess_games,
)
from aodnet.inquiry import (
    LOOKAHEAD_COUNTEREXAMPLE_MATRIX,
    PanelBank,
    evaluate_menu_policies,
    make_canonical_scenarios,
    run_integrated_vertical_slice,
)
from aodnet.inquiry_studies import (
    run_cadence_coupling_and_sampler_study,
    run_chess_and_ttt_transfer_study,
    run_computational_profile,
    run_exploration_and_guide_transfer_study,
    run_matched_occupancy_age_and_inheritance_study,
    run_two_daemon_teachback_study,
)
from aodnet.unified import (
    PORT_BOOK_TEXT,
    PORT_CHESS_DEVELOPMENT,
    PORT_CHESS_MATERIAL,
    PORT_CHESS_STRUCTURE,
    UnifiedTieredEngine,
)


def _load_uci_games_file(path: Path) -> list[ChessGameFixture]:
    games: list[ChessGameFixture] = []
    for idx, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            name, moves_str = line.split(":", 1)
            name = name.strip() or f"file_game_{idx}"
        else:
            name = f"file_game_{idx}"
            moves_str = line
        moves = tuple(moves_str.strip().split())
        if moves:
            games.append(ChessGameFixture(name=name, split="user", moves=moves))
    return games


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run and ingest text corpora and watched FIDE Chess games into a persistent Unified AΩD-Net (.t3b v2)."
    )
    parser.add_argument("--bin", required=True, help="Path to compiled unified daemon wrapper (./net-host/build-unified.sh)")
    parser.add_argument("--ssd", default=None, help="Path to persistent .t3b v2 store (required for stateful commands)")
    parser.add_argument("--span", type=int, default=4, help="Max B0 context depth (default 4)")
    parser.add_argument("--route-cap", type=int, default=65_536, help="Hot CPU B0 route cap (default 65536)")
    parser.add_argument("--fold-cap", type=int, default=65_536, help="Max B1..B16 fold capacity (default 65536, max 262144)")
    parser.add_argument("--ssd-cap", type=int, default=None, help="Optional hard .t3b SSD route cap (cut-indexed eviction)")
    parser.add_argument("--evict-mode", default="refuse", choices=("refuse", "fifo"), help="CPU route eviction mode")
    parser.add_argument("--fold-threshold", type=int, default=2, help="Fold activation closure threshold (default 2)")

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest-text", help="Ingest text files and/or built-in buried Chess phase corpus")
    p_ing.add_argument("--port", type=int, default=PORT_BOOK_TEXT, help="Sensor port ID (default PORT_BOOK_TEXT=50)")
    p_ing.add_argument("--passes", type=int, default=2, help="Number of reading passes (default 2)")
    p_ing.add_argument("--buried-chess", action="store_true", help="Include built-in buried Chess phase corpus")
    p_ing.add_argument("--distractor-repeats", type=int, default=6, help="Tail distractor repeats for burial depth")
    p_ing.add_argument("files", nargs="*", help="Optional UTF-8 text files to ingest")

    p_watch = sub.add_parser("watch-chess", help="Watch real FIDE Chess games to learn Opening/Middlegame/Endgame")
    p_watch.add_argument("--builtin", action="store_true", help="Watch the 8 built-in training FIDE Chess games")
    p_watch.add_argument("--games-file", default=None, help="Optional file with one UCI move sequence per line")
    p_watch.add_argument("--passes", type=int, default=3, help="Watch passes (default 3)")
    p_watch.add_argument("--stride", type=int, default=2, help="Ply sampling stride (default 2)")
    p_watch.add_argument("--mode", default="both", choices=("own", "tutor", "both"), help="Feedback mode (default both)")
    p_watch.add_argument("--train-moves", action="store_true", help="Also train symmetric legal-move steering on watched games")

    p_ask = sub.add_parser("ask-text", help="Recall a grounded continuation from PORT_BOOK_TEXT / .t3b")
    p_ask.add_argument("--port", type=int, default=PORT_BOOK_TEXT)
    p_ask.add_argument("--max-tokens", type=int, default=8)
    p_ask.add_argument("prompt")

    p_fen = sub.add_parser("inspect-fen", help="Classify any Chess FEN, decompose ports, and optionally recall buried rule")
    p_fen.add_argument("--recall-rule", action="store_true", help="Run two-step buried rule recall on the predicted phase")
    p_fen.add_argument("--counterfactuals", action="store_true", help="Show counterfactual queen-trade and undevelop flips")
    p_fen.add_argument("fen")

    p_eval = sub.add_parser("eval-chess", help="Evaluate phase recognition, ablations, counterfactuals & Mech (a) vs (b) on held-out games")
    p_eval.add_argument("--stride", type=int, default=2)

    p_rm = sub.add_parser("remove-port", help="Disable a sensor/text port (A7 dropout without erasure) and persist to .t3b")
    p_rm.add_argument("port_id", type=int)

    p_rs = sub.add_parser("restore-port", help="Restore a disabled port and persist to .t3b")
    p_rs.add_argument("port_id", type=int)

    sub.add_parser("metrics", help="Print inspect, Tesseract/Octave metrics, SADAR coverage, and .t3b stats")

    p_inq = sub.add_parser(
        "inquiry",
        help="Run an opt-in interactive Hot Marie identification lesson with independent post-hoc scoring & native profile",
    )
    p_inq.add_argument(
        "--scenario",
        default="five_liz",
        choices=(
            "two_right_h0",
            "two_right_h1",
            "two_down_h0",
            "two_down_h1",
            "two_missing_ref",
            "two_misleading_tutor",
            "ambiguous_twins",
            "decisive_clue",
            "five_liz",
            "five_jo",
            "five_outside",
            "five_swapped_aliases",
            "five_wrong_forecast",
            "lookahead_counterexample",
        ),
        help="Canonical inquiry lesson or finite-menu oracle comparison (default five_liz)",
    )
    p_inq.add_argument("--silent", action="store_true", help="Mute utterance renderer (native decisions remain byte-identical)")
    p_inq.add_argument("--no-profile", action="store_true", help="Omit passive inspect/metrics/SADAR/fold profile capture")
    p_inq.add_argument("--out-manifest", default=None, help="Optional JSON path to write full manifest, transcript, scorer & profile")

    p_st = sub.add_parser(
        "inquiry-studies",
        help="Run opt-in controlled Studies A-E (exploration, teach-back, Chess/TTT transfer, age/inheritance, cadence) & profile",
    )
    p_st.add_argument(
        "--study",
        default="all",
        choices=("all", "exploration", "teachback", "chess_transfer", "age_inheritance", "cadence", "profile"),
        help="Study suite to execute (default all)",
    )
    p_st.add_argument("--out-json", default=None, help="Optional JSON path to save deterministic study report")

    args = parser.parse_args(argv)

    if args.cmd == "inquiry-studies":
        bank = PanelBank.load()
        runners = {
            "exploration": lambda: run_exploration_and_guide_transfer_study(args.bin, bank),
            "teachback": lambda: run_two_daemon_teachback_study(args.bin, bank),
            "chess_transfer": lambda: run_chess_and_ttt_transfer_study(args.bin, bank),
            "age_inheritance": lambda: run_matched_occupancy_age_and_inheritance_study(args.bin),
            "cadence": lambda: run_cadence_coupling_and_sampler_study(args.bin),
            "profile": lambda: run_computational_profile(args.bin, bank),
        }
        if args.study == "all":
            out_payload: dict[str, object] = {
                "schema": "aod.net.inquiry_studies.all.v1",
                "studies": {k: fn() for k, fn in runners.items()},
            }
        else:
            out_payload = runners[args.study]()
        rendered = json.dumps(out_payload, indent=2, sort_keys=True)
        if args.out_json:
            Path(args.out_json).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0

    if not args.ssd:
        parser.error(f"--ssd is required for subcommand {args.cmd!r}")

    with UnifiedTieredEngine(
        args.bin,
        args.ssd,
        span=args.span,
        route_cap=args.route_cap,
        evict_mode=args.evict_mode,
        fold_enabled=True,
        fold_threshold=args.fold_threshold,
        fold_cap=args.fold_cap,
        ssd_max_routes=args.ssd_cap,
        hydrate_on_start=True,
    ) as eng:
        if args.cmd == "ingest-text":
            paragraphs: list[str] = []
            if args.buried_chess:
                paragraphs.extend(build_buried_chess_corpus(distractor_repeats=args.distractor_repeats))
            for fpath in args.files:
                text = Path(fpath).read_text(encoding="utf-8")
                paragraphs.extend([ln.strip() for ln in text.splitlines() if ln.strip()])
            if not paragraphs:
                parser.error("ingest-text requires --buried-chess and/or at least one text file")
            res = ingest_book_text(eng, paragraphs, port_id=args.port, passes=args.passes)
            sync = eng.sync_to_ssd()
            print(json.dumps({"ingest": res, "sync": sync, "ssd": eng.ssd.stats()}, indent=2))

        elif args.cmd == "watch-chess":
            games: list[ChessGameFixture] = []
            if args.builtin:
                games.extend(TRAIN_CHESS_GAMES)
            if args.games_file:
                games.extend(_load_uci_games_file(Path(args.games_file)))
            if not games:
                parser.error("watch-chess requires --builtin and/or --games-file")
            w_res = watch_chess_games(eng, games, passes=args.passes, stride=args.stride, mode=args.mode)
            move_steps = 0
            if args.train_moves:
                boards = extract_phase_move_boards(games, max_per_phase=4)
                move_steps = train_phase_move_steering(eng, boards, passes=max(2, args.passes))
            sync = eng.sync_to_ssd()
            print(
                json.dumps(
                    {
                        "watch": w_res,
                        "move_steering_steps": move_steps,
                        "metrics": eng.metrics(),
                        "sync": sync,
                        "ssd": eng.ssd.stats(),
                    },
                    indent=2,
                )
            )

        elif args.cmd == "ask-text":
            res = recall_buried_continuation(eng, args.prompt, port_id=args.port, max_tokens=args.max_tokens)
            print(json.dumps(res, indent=2))

        elif args.cmd == "inspect-fen":
            st = from_fen(args.fen)
            dec, obs = predict_chess_phase(eng, st, mode="full", verify_gpu=True)
            oracle = classify_phase_oracle(st)
            target_act = dec.chosen if dec.chosen >= 0 else oracle
            frg_dev_mat = eng.frg_decompose(PORT_CHESS_DEVELOPMENT, PORT_CHESS_MATERIAL, target_act)
            frg_str_mat = eng.frg_decompose(PORT_CHESS_STRUCTURE, PORT_CHESS_MATERIAL, target_act)
            payload: dict[str, object] = {
                "fen": st.to_fen(),
                "predicted_phase": PHASE_NAMES.get(dec.chosen, "?"),
                "oracle_phase": PHASE_NAMES[oracle],
                "best_score": dec.best_score,
                "b0_score": dec.b0_score,
                "fold_score": dec.fold_score,
                "voting_folds": list(dec.voting_folds),
                "observation": {
                    "queens": obs.queens,
                    "non_pawn_pieces": obs.non_pawn_pieces,
                    "home_minors": obs.home_minors,
                    "king_active": obs.king_active,
                    "king_sheltered": obs.king_sheltered,
                    "has_passed_pawn": obs.has_passed_pawn,
                    "has_center_tension": obs.has_center_tension,
                },
                "frg_development_x_material": frg_dev_mat,
                "frg_structure_x_material": frg_str_mat,
            }
            if args.recall_rule and dec.chosen in PHASE_PROMPTS:
                payload["recalled_rule"] = recall_buried_continuation(
                    eng, PHASE_PROMPTS[dec.chosen], port_id=PORT_BOOK_TEXT, max_tokens=6
                )
            if args.counterfactuals:
                q_only_st = edit_remove_queens_only(st)
                eg_st = edit_trade_queens_to_endgame(st)
                op_st = edit_undevelop_to_opening(st)
                dec_q_only, _ = predict_chess_phase(eng, q_only_st, mode="full")
                dec_eg, _ = predict_chess_phase(eng, eg_st, mode="full")
                dec_op, _ = predict_chess_phase(eng, op_st, mode="full")
                payload["counterfactuals"] = {
                    "remove_queens_only": PHASE_NAMES.get(dec_q_only.chosen, "?"),
                    "trade_queens_to_endgame": PHASE_NAMES.get(dec_eg.chosen, "?"),
                    "undevelop_to_opening": PHASE_NAMES.get(dec_op.chosen, "?"),
                }
            print(json.dumps(payload, indent=2))

        elif args.cmd == "eval-chess":
            heldout_pos = sample_game_positions(HELDOUT_CHESS_GAMES, stride=args.stride)
            ablations = {
                mode: evaluate_phase_recognition(eng, heldout_pos, mode=mode, verify_gpu=(mode == "full"))
                for mode in ("full", "material_only", "development_only", "structure_only", "board_only")
            }
            mg_fens = [st for _gn, _pl, st, ph in heldout_pos if ph == 102][:8]
            cf = {
                "tested": len(mg_fens),
                "base_middlegame": sum(1 for st in mg_fens if predict_chess_phase(eng, st)[0].chosen == 102),
                "flipped_queens_only_to_endgame": sum(
                    1 for st in mg_fens if predict_chess_phase(eng, edit_remove_queens_only(st))[0].chosen == 103
                ),
                "flipped_to_endgame": sum(
                    1 for st in mg_fens if predict_chess_phase(eng, edit_trade_queens_to_endgame(st))[0].chosen == 103
                ),
                "flipped_to_opening": sum(
                    1 for st in mg_fens if predict_chess_phase(eng, edit_undevelop_to_opening(st))[0].chosen == 101
                ),
            }
            buried = {
                PHASE_NAMES[ph]: recall_buried_continuation(eng, PHASE_PROMPTS[ph], max_tokens=6)
                for ph in PHASE_ACTIONS
            }
            heldout_mbs = extract_phase_move_boards(HELDOUT_CHESS_GAMES, max_per_phase=4)
            mech_a_imm = [
                choose_phase_steered_move_mechanism_a(eng, b, BURIED_PHASE_EXPECTED_CONTINUATIONS[b.expected_phase])
                for b in heldout_mbs
            ]
            mech_a_bur = [
                choose_phase_steered_move_mechanism_a(eng, b, DISTRACTOR_PARAGRAPHS[-1]) for b in heldout_mbs
            ]
            mech_b = [choose_phase_steered_move_mechanism_b(eng, b) for b in heldout_mbs]
            sw = {k: str(v) if not isinstance(v, (int, bool, str)) else v for k, v in eng.sadar_window(64).items()}
            print(
                json.dumps(
                    {
                        "ablations": ablations,
                        "counterfactuals": cf,
                        "buried_recall": buried,
                        "mechanism_a_immediate": f"{sum(r['move_correct'] for r in mech_a_imm)}/{len(mech_a_imm)}",
                        "mechanism_a_buried_gt32": f"{sum(r['move_correct'] for r in mech_a_bur)}/{len(mech_a_bur)}",
                        "mechanism_b_two_step": f"{sum(r['move_correct'] for r in mech_b)}/{len(mech_b)}",
                        "metrics": eng.metrics(),
                        "sadar_window_64": sw,
                        "sadar_coverage_64": eng.sadar_coverage(64),
                    },
                    indent=2,
                )
            )

        elif args.cmd == "remove-port":
            eng.cpu.remove_port(args.port_id)
            sync = eng.sync_to_ssd()
            print(json.dumps({"removed_port": args.port_id, "sync": sync}, indent=2))

        elif args.cmd == "restore-port":
            eng.cpu.restore_port(args.port_id)
            sync = eng.sync_to_ssd()
            print(json.dumps({"restored_port": args.port_id, "sync": sync}, indent=2))

        elif args.cmd == "metrics":
            sw = {k: str(v) if not isinstance(v, (int, bool, str)) else v for k, v in eng.sadar_window(200).items()}
            print(
                json.dumps(
                    {
                        "inspect": eng.cpu.inspect(),
                        "metrics": eng.metrics(),
                        "sadar_window_200": sw,
                        "sadar_coverage": eng.sadar_coverage(200),
                        "ssd": eng.ssd.stats(),
                    },
                    indent=2,
                )
            )

        elif args.cmd == "inquiry":
            bank = PanelBank.load()
            if args.scenario == "lookahead_counterexample":
                payload = {
                    "schema": "aod.net.inquiry.lookahead_counterexample.v1",
                    "matrix": [list(row) for row in LOOKAHEAD_COUNTEREXAMPLE_MATRIX],
                    "policies": evaluate_menu_policies(LOOKAHEAD_COUNTEREXAMPLE_MATRIX),
                }
            else:
                payload = run_integrated_vertical_slice(
                    eng,
                    bank,
                    scenario_key=args.scenario,
                    silent=args.silent,
                    include_profile=not args.no_profile,
                )
                sync = eng.sync_to_ssd()
                payload["sync"] = sync
                payload["ssd"] = eng.ssd.stats()
            if args.out_manifest:
                Path(args.out_manifest).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
