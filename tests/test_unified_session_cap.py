"""Unified Capped Short-Session Experiment & Verification Suite (`session.dec` + `.t3b` + GPU + Search Proxy).

Measures exact before/during/after deltas on ONE continuous live `session.dec` binary
running all organs simultaneously:
  - Hot Mary (`marie_*`)
  - Recursive Homeostatic Tic-Tac-Toe (`ttt_*`)
  - Chess & Checkers (`board_*`)
  - Sparse Routed Language Stream (`stream_*`) backed by:
      * Kindergarten Reading Books (`source 3`)
      * Plain Game Instructions (`source 6`)
      * Live Gameplay Narration (`source 4`)
      * Optional Curiosity-Triggered Search Proxy (`source 5`, fires ONLY on `?` refusal)
      * Live User Facts (`source 2`)
  - Persisted into ONE zero-omitting Ternary Branching Store (`.t3b`), compared directly
    against SQLite (`.sqlite`) on the exact same unified session AND evaluated under a
    tight route cap (`hot_cap=256, ssd_cap=256`).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Optional

from aodnet.curriculum import (
    DEFAULT_OFFLINE_SEARCH_FIXTURES,
    GAME_INSTRUCTIONS,
    KINDERGARTEN_READERS,
    SOURCE_GAME_RULES,
    SOURCE_KINDERGARTEN_BOOKS,
    SOURCE_LIVE_GAMEPLAY,
    SOURCE_LIVE_USER,
    SOURCE_SEARCH_PROXY,
)
from aodnet.search_proxy import OfflineFixtureSearchProxy, ask_with_optional_search
from aodnet.teacher import TokenVocab, grounded_reply, ingest_text_corpus
from aodnet.tiers import SsdRouteStore, TieredStreamEngine, format_csv

SESSION_BIN = os.environ.get("AOD_SESSION_BIN")

CHESS_START_RANKS = [
    1110856484,
    286331153,
    0,
    0,
    0,
    0,
    2576980377,
    3401505708,
]


def pack_board_mv(game: int, src: int, dst: int, piece: int, cap: int, promo: int) -> int:
    return src + (64 * (dst + (64 * (piece + (8 * (cap + (16 * (promo + (8 * game)))))))))


def play_ttt_series_in_session(engine: TieredStreamEngine, n_games: int, seed_offset: int = 0) -> dict[str, int]:
    """Play `n_games` alternating-seat Tic-Tac-Toe games against a deterministic opponent on `session.dec`."""
    wins = 0
    draws = 0
    losses = 0
    # Deterministic opponent preference orders rotating across games
    orders = [
        [4, 0, 2, 6, 8, 1, 3, 5, 7],
        [0, 4, 8, 2, 6, 1, 3, 5, 7],
        [2, 4, 6, 0, 8, 3, 5, 1, 7],
        [6, 4, 2, 8, 0, 5, 3, 7, 1],
    ]
    for g in range(n_games):
        self_is_x = (g % 2) == 0
        board = [0] * 9
        order = orders[(g + seed_offset) % len(orders)]
        turn_x = True
        outcome = 2
        while outcome == 2:
            if turn_x == self_is_x:
                r = engine.daemon.ok("ttt_self_move")
                # r = [act_id, completed, ply, outcome, last, next_choice]
                outcome = r[3]
                last_sq = r[4]
                if 0 <= last_sq < 9:
                    board[last_sq] = 1 if turn_x else -1
            else:
                pick = next(sq for sq in order if board[sq] == 0)
                r = engine.daemon.ok(f"ttt_partner_move {pick}")
                # r = [completed, ply, outcome, last, next_choice]
                outcome = r[2]
                board[pick] = 1 if turn_x else -1
            turn_x = not turn_x
        if (outcome == 1 and self_is_x) or (outcome == -1 and not self_is_x):
            wins += 1
        elif outcome == 0:
            draws += 1
        else:
            losses += 1
        engine.daemon.ok("ttt_next")
    insp = engine.daemon.ok("ttt_inspect")
    # routed_inspect v2: idx 12 = allocated, idx 13 = nonzero, idx 42 = x_bal, idx 49 = o_bal
    return {
        "games": n_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "ttt_allocated": insp[12],
        "ttt_nonzero": insp[13],
        "ttt_x_balance": insp[42],
        "ttt_o_balance": insp[49],
    }


def run_unified_short_session(
    session_bin: str | Path,
    work_dir: Path,
    hot_cap: int = 4096,
    ssd_cap: Optional[int] = None,
    label: str = "standard",
) -> dict[str, object]:
    """Run the full 4-phase unified games + curriculum + search-proxy short session and return exact deltas."""
    t3_path = work_dir / f"unified_{label}.t3b"
    sql_path = work_dir / f"unified_{label}.sqlite"
    vocab_path = work_dir / f"vocab_{label}.json"
    vocab = TokenVocab(vocab_path)

    eng = TieredStreamEngine(
        session_bin,
        t3_path,
        span=4,
        hot_route_cap=hot_cap,
        branch_cap=64,
        policy="homeostatic",
        cmd_prefix="stream_",
        ssd_route_cap=ssd_cap,
        ssd_backend="t3b",
    )
    try:
        # Configure recursive homeostatic Tic-Tac-Toe (mode=2 recursive, span=9, cap=1024, pol=1 homeostatic)
        eng.daemon.ok("ttt_configure 2 9 1024 1")

        # --- PHASE 0: Fresh Baseline ---
        p0_read = grounded_reply(eng, vocab, "the red ball rolls", max_tokens=6)
        p0_rule = grounded_reply(eng, vocab, "in chess the knight", max_tokens=6)
        p0_web = grounded_reply(eng, vocab, "what planet has bright icy rings", max_tokens=6)
        phase0 = {
            "stream_allocated": eng.daemon.inspect()["allocated"],
            "ttt_allocated": eng.daemon.ok("ttt_inspect")[12],
            "ssd_bytes": t3_path.stat().st_size if t3_path.exists() else 0,
            "replies": {
                "reader": p0_read["reply"],
                "game_rule": p0_rule["reply"],
                "unseen_web": p0_web["reply"],
            },
        }

        # --- PHASE 1: Kindergarten Reading Books (source 3) + Game Instructions (source 6) ---
        r_books = ingest_text_corpus(
            eng, vocab, list(KINDERGARTEN_READERS) * 2, source_id=SOURCE_KINDERGARTEN_BOOKS
        )
        r_rules = ingest_text_corpus(
            eng, vocab, list(GAME_INSTRUCTIONS) * 2, source_id=SOURCE_GAME_RULES
        )
        p1_read = grounded_reply(eng, vocab, "the red ball rolls", max_tokens=5)
        p1_safe = grounded_reply(eng, vocab, "the red light means", max_tokens=7)
        p1_rule = grounded_reply(eng, vocab, "in chess the knight", max_tokens=7)
        p1_unseen = grounded_reply(eng, vocab, "what planet has bright icy rings", max_tokens=6)
        phase1 = {
            "books_tokens": r_books["tokens_ingested"],
            "rules_tokens": r_rules["tokens_ingested"],
            "stream_allocated": eng.daemon.inspect()["allocated"],
            "stream_refused_inserts": eng.daemon.inspect()["refused_inserts"],
            "ssd_stats": eng.ssd.stats(),
            "replies": {
                "reader_ball": p1_read["reply"],
                "reader_light": p1_safe["reply"],
                "chess_knight": p1_rule["reply"],
                "unseen_web": p1_unseen["reply"],
            },
        }

        # --- PHASE 2: Play Live Games (Hot Mary + 32 TTT + Chess/Checkers) + Live Gameplay Narration (source 4) ---
        # 2a. Hot Mary: cool door 0 (-2), hot door 2 (+2), verify reversed choice picks safe cool door 0!
        m_act = eng.daemon.ok("marie_self_choose 0 2")[0]
        eng.daemon.ok(f"marie_observe {m_act} 0 -2")
        eng.daemon.ok("marie_observe 0 2 2")
        m_probe_before = eng.daemon.ok("marie_self_choose 2 0")  # [act, chosen, removed, restored]

        # 2b. Tic-Tac-Toe: 32 alternating games (recursive homeostatic)
        ttt_phase2 = play_ttt_series_in_session(eng, n_games=32, seed_offset=0)
        ttt_ssd_before_search = eng.flush_ttt_organ_to_ssd()

        # 2c. Chess & Checkers: load starting frame and watch 2 Chess moves + 1 quiet contrast
        eng.daemon.ok(f"board_frame {format_csv(CHESS_START_RANKS)}")
        q_mate = pack_board_mv(0, 3, 39, 5, 0, 0)
        p_quiet = pack_board_mv(0, 8, 16, 1, 0, 0)
        eng.daemon.ok(f"board_watch {q_mate} 1")
        eng.daemon.ok(f"board_watch {q_mate} 1")
        eng.daemon.ok(f"board_watch {p_quiet} -1")
        # `board_choose` returns candidate index: index 1 == q_mate in [p_quiet, q_mate]
        chess_choice_before = eng.daemon.ok(f"board_choose {p_quiet},{q_mate}")
        board_stats_before = eng.daemon.ok("board_stats")

        # 2d. Grounded live gameplay narration tagged under SOURCE_LIVE_GAMEPLAY = 4
        gameplay_log = [
            "in hot mary cool door zero was safe and hot door two burned.",
            "in hot mary cool door zero was safe and hot door two burned.",
            f"in tic tac toe self finished thirty two games with {ttt_phase2['wins']} wins.",
            f"in tic tac toe self finished thirty two games with {ttt_phase2['wins']} wins.",
            "in our chess session the queen attack beat the quiet pawn push.",
            "in our chess session the queen attack beat the quiet pawn push.",
        ]
        r_play = ingest_text_corpus(eng, vocab, gameplay_log, source_id=SOURCE_LIVE_GAMEPLAY)
        phase2 = {
            "hot_mary_safe_choice": m_probe_before[1],
            "hot_mary_removed_choice": m_probe_before[2],
            "ttt_series": ttt_phase2,
            "ttt_organ_digest": ttt_ssd_before_search["digest_sha256"],
            "chess_chosen_idx": chess_choice_before[0],
            "chess_expected_queen_idx": 1,
            "board_stats": board_stats_before,
            "gameplay_narration_tokens": r_play["tokens_ingested"],
            "stream_allocated": eng.daemon.inspect()["allocated"],
            "ssd_stats": eng.ssd.stats(),
        }

        # --- PHASE 3: Optional Curiosity-Triggered Search Proxy (source 5) + Live User (source 2) ---
        proxy = OfflineFixtureSearchProxy(DEFAULT_OFFLINE_SEARCH_FIXTURES)
        # 3a. Known prompt MUST NOT trigger external search!
        ask_known = ask_with_optional_search(
            eng, vocab, "the red ball rolls", proxy=proxy, max_tokens=5
        )
        # 3b. Unknown prompt triggers search proxy ONCE under source 5, then answers cleanly!
        ask_saturn = ask_with_optional_search(
            eng, vocab, "what planet has bright icy rings", proxy=proxy, max_tokens=6
        )
        # 3c. Unknown Chess rule ("explain en passant") triggers search proxy under source 5!
        ask_enpassant = ask_with_optional_search(
            eng, vocab, "explain en passant", proxy=proxy, max_tokens=8
        )
        # 3d. Live user fact under source 2
        ingest_text_corpus(
            eng,
            vocab,
            [
                "my workbench holds the silver compass.",
                "my workbench holds the silver compass.",
            ],
            source_id=SOURCE_LIVE_USER,
        )
        ask_user = grounded_reply(eng, vocab, "my workbench holds", max_tokens=4)

        # Verify ZERO cross-organ interference after language + search proxy + user ingestion!
        ttt_ssd_after_search = eng.flush_ttt_organ_to_ssd()
        chess_choice_after = eng.daemon.ok(f"board_choose {p_quiet},{q_mate}")
        m_probe_after = eng.daemon.ok("marie_self_choose 2 0")

        # Verify CPU `.dec` == GPU exact-`int64` parity on active language probes (when uncapped)
        gpu_parity_checked = 0
        if ssd_cap is None and eng.daemon.inspect()["refused_inserts"] == 0:
            for pr in (
                "the red ball rolls",
                "in chess the knight",
                "what planet has bright icy rings",
                "my workbench holds",
                "in hot mary cool door",
            ):
                ctx = vocab.encode(pr, allow_new=False)[-eng.span :]
                cpu_p = eng.daemon.predict(ctx)
                gpu_p = eng.gpu.predict_one(ctx)
                assert cpu_p == gpu_p, f"CPU vs GPU mismatch on {pr!r}: {cpu_p} vs {gpu_p}"
                gpu_parity_checked += 1

        # Continue playing 16 MORE Tic-Tac-Toe games after language + search proxy!
        ttt_continued = play_ttt_series_in_session(eng, n_games=16, seed_offset=2)
        ttt_ssd_final = eng.flush_ttt_organ_to_ssd()

        # Compare exact SSD size: `.t3b` Ternary Branching Store vs SQLite on the EXACT SAME routes!
        t3_digest = eng.ssd.digest_sha256()
        t3_stats = eng.ssd.stats()
        sql_store = SsdRouteStore(sql_path, max_routes=ssd_cap)
        try:
            sql_store.upsert_routes(eng.ssd.fetch_all(active_only=False))
            sql_store.upsert_organ_routes("ttt", eng.daemon.export_ttt_routes(), last_cut=1)
            sql_bytes = sql_store.checkpoint()
        finally:
            sql_store.close()

        # --- PHASE 4: Surgical Source Isolation of Search Proxy (`source 5`) across CPU + GPU + `.t3b` SSD ---
        eng.remove_source_all_tiers(SOURCE_SEARCH_PROXY)
        saturn_after_rm = grounded_reply(eng, vocab, "what planet has bright icy rings", max_tokens=6)
        reader_after_rm = grounded_reply(eng, vocab, "the red ball rolls", max_tokens=5)
        gameplay_after_rm = grounded_reply(eng, vocab, "in our chess session", max_tokens=6)
        user_after_rm = grounded_reply(eng, vocab, "my workbench holds", max_tokens=4)

        eng.restore_source_all_tiers(SOURCE_SEARCH_PROXY)
        saturn_after_rs = grounded_reply(eng, vocab, "what planet has bright icy rings", max_tokens=6)
        t3_digest_restored = eng.ssd.digest_sha256()

        phase3_and_4 = {
            "search_queries_issued": list(proxy.queries_issued),
            "known_prompt_triggered_search": ask_known["search_triggered"],
            "saturn_via_search": {
                "initial_refusal": ask_saturn.get("initial_refusal"),
                "search_triggered": ask_saturn["search_triggered"],
                "reply": ask_saturn["reply"],
            },
            "en_passant_via_search": {
                "initial_refusal": ask_enpassant.get("initial_refusal"),
                "search_triggered": ask_enpassant["search_triggered"],
                "reply": ask_enpassant["reply"],
            },
            "user_reply": ask_user["reply"],
            "zero_game_interference": {
                "ttt_digest_unchanged_during_language": (
                    ttt_ssd_before_search["digest_sha256"] == ttt_ssd_after_search["digest_sha256"]
                ),
                "chess_choice_preserved": (chess_choice_after[0] == 1),
                "hot_mary_choice_preserved": (m_probe_after[1] == 0),
            },
            "continued_ttt_after_language": ttt_continued,
            "gpu_exact_int64_parity_checked": gpu_parity_checked,
            "search_proxy_isolation": {
                "saturn_after_remove_source5": saturn_after_rm["reply"],
                "reader_survived_remove_source5": reader_after_rm["reply"],
                "gameplay_survived_remove_source5": gameplay_after_rm["reply"],
                "user_survived_remove_source5": user_after_rm["reply"],
                "saturn_after_restore_source5": saturn_after_rs["reply"],
                "t3b_digest_exact_restored": (t3_digest == t3_digest_restored),
            },
            "storage_comparison": {
                "t3b_bytes": int(t3_stats["disk_bytes"]),
                "sqlite_bytes": sql_bytes,
                "t3b_compression_vs_sqlite": round(sql_bytes / max(1, int(t3_stats["disk_bytes"])), 2),
                "t3b_stream_routes": int(t3_stats["total_routes"]),
                "t3b_ttt_organ_routes": int(ttt_ssd_final["routes_persisted"]),
                "t3b_evicted_routes": int(t3_stats["evicted_routes"]),
                "stream_ram_allocated": eng.daemon.inspect()["allocated"],
                "stream_ram_refused_inserts": eng.daemon.inspect()["refused_inserts"],
            },
        }
    finally:
        eng.close()

    # Cold restart into a BRAND-NEW `session.dec` process reading the `.t3b` Ternary Branching Store via mmap!
    eng_cold = TieredStreamEngine(
        session_bin,
        t3_path,
        span=4,
        hot_route_cap=hot_cap,
        branch_cap=64,
        policy="homeostatic",
        cmd_prefix="stream_",
        ssd_route_cap=ssd_cap,
        ssd_backend="t3b",
    )
    try:
        assert eng_cold.daemon.inspect()["allocated"] == 0, "fresh session.dec stream organ must start empty"
        vocab2 = TokenVocab(vocab_path)
        cold_reader = grounded_reply(eng_cold, vocab2, "the red ball rolls", max_tokens=5)
        cold_saturn = grounded_reply(eng_cold, vocab2, "what planet has bright icy rings", max_tokens=6)
        cold_user = grounded_reply(eng_cold, vocab2, "my workbench holds", max_tokens=4)
        cold_check = {
            "reader_reply": cold_reader["reply"],
            "reader_tier": cold_reader["tier_trace"][0] if cold_reader["tier_trace"] else None,
            "saturn_reply": cold_saturn["reply"],
            "user_reply": cold_user["reply"],
            "hydrated_routes_via_mmap": eng_cold.hydrated_from_ssd,
        }
    finally:
        eng_cold.close()

    return {
        "label": label,
        "caps": {"hot_stream_cap": hot_cap, "ssd_route_cap": ssd_cap, "ttt_cap": 1024},
        "phase0_fresh": phase0,
        "phase1_curriculum": phase1,
        "phase2_games_and_narration": phase2,
        "phase3_and_4_search_isolation_and_storage": phase3_and_4,
        "cold_restart_t3b_mmap": cold_check,
    }


@unittest.skipUnless(SESSION_BIN and Path(SESSION_BIN).exists(), "set AOD_SESSION_BIN to compiled aod-session")
class UnifiedSessionCapAndSearchTests(unittest.TestCase):
    def test_unified_games_curriculum_search_t3b_and_tight_cap(self) -> None:
        assert SESSION_BIN is not None
        with tempfile.TemporaryDirectory(prefix="aod_unified_") as td:
            work = Path(td)
            # 1. Generous-cap unified run
            std = run_unified_short_session(SESSION_BIN, work, hot_cap=4096, ssd_cap=None, label="std")
            self.assertEqual(std["phase0_fresh"]["stream_allocated"], 0)
            self.assertEqual(std["phase0_fresh"]["ttt_allocated"], 0)
            self.assertEqual(std["phase0_fresh"]["replies"]["reader"], "?")
            self.assertEqual(std["phase0_fresh"]["replies"]["game_rule"], "?")
            self.assertEqual(std["phase0_fresh"]["replies"]["unseen_web"], "?")

            # Curriculum grounding works from tiny kindergarten books + game instructions!
            self.assertTrue(std["phase1_curriculum"]["replies"]["reader_ball"].startswith("down the green hill"))
            self.assertTrue(std["phase1_curriculum"]["replies"]["reader_light"].startswith("stop and the green light"))
            self.assertTrue(std["phase1_curriculum"]["replies"]["chess_knight"].startswith("jumps in an l shape"))
            self.assertEqual(std["phase1_curriculum"]["replies"]["unseen_web"], "?")

            # Games play & learn simultaneously inside the SAME process!
            self.assertEqual(std["phase2_games_and_narration"]["hot_mary_safe_choice"], 0)
            self.assertEqual(std["phase2_games_and_narration"]["hot_mary_removed_choice"], 2)
            self.assertGreater(std["phase2_games_and_narration"]["ttt_series"]["ttt_allocated"], 50)
            self.assertEqual(
                std["phase2_games_and_narration"]["chess_chosen_idx"],
                std["phase2_games_and_narration"]["chess_expected_queen_idx"],
            )

            # Optional search proxy fires ONLY on `?` refusal, NEVER on known facts!
            p34 = std["phase3_and_4_search_isolation_and_storage"]
            self.assertFalse(p34["known_prompt_triggered_search"])
            self.assertTrue(p34["saturn_via_search"]["search_triggered"])
            self.assertEqual(p34["saturn_via_search"]["initial_refusal"], "?")
            self.assertIn("saturn", p34["saturn_via_search"]["reply"])
            self.assertTrue(p34["en_passant_via_search"]["search_triggered"])
            self.assertEqual(p34["en_passant_via_search"]["initial_refusal"], "?")
            self.assertIn("en passant", p34["en_passant_via_search"]["reply"])
            self.assertEqual(p34["user_reply"], "the silver compass .")

            # Zero game interference + continued play + GPU exact parity
            self.assertTrue(p34["zero_game_interference"]["ttt_digest_unchanged_during_language"])
            self.assertTrue(p34["zero_game_interference"]["chess_choice_preserved"])
            self.assertTrue(p34["zero_game_interference"]["hot_mary_choice_preserved"])
            self.assertEqual(p34["gpu_exact_int64_parity_checked"], 5)
            self.assertGreater(
                p34["continued_ttt_after_language"]["ttt_allocated"],
                std["phase2_games_and_narration"]["ttt_series"]["ttt_allocated"],
            )

            # Surgical removal of search proxy leaves books, gameplay, user, and games 100% intact!
            iso = p34["search_proxy_isolation"]
            self.assertEqual(iso["saturn_after_remove_source5"], "?")
            self.assertTrue(iso["reader_survived_remove_source5"].startswith("down the green hill"))
            self.assertIn("queen", iso["gameplay_survived_remove_source5"])
            self.assertEqual(iso["user_survived_remove_source5"], "the silver compass .")
            self.assertIn("saturn", iso["saturn_after_restore_source5"])
            self.assertTrue(iso["t3b_digest_exact_restored"])

            # `.t3b` Ternary Branching Store is substantially smaller than SQLite AND cold-restarts via mmap!
            stor = p34["storage_comparison"]
            self.assertGreater(stor["t3b_compression_vs_sqlite"], 5.0, stor)
            cold = std["cold_restart_t3b_mmap"]
            self.assertEqual(cold["reader_tier"], "ssd-hydrated-to-cpu")
            self.assertTrue(cold["reader_reply"].startswith("down the green hill"))
            self.assertIn("saturn", cold["saturn_reply"])
            self.assertEqual(cold["user_reply"], "the silver compass .")

            # 2. Tight-cap ablation: hot_cap=256, ssd_cap=256 -> verify strict cap enforcement & game immunity!
            tight = run_unified_short_session(SESSION_BIN, work, hot_cap=256, ssd_cap=256, label="tight")
            t_stor = tight["phase3_and_4_search_isolation_and_storage"]["storage_comparison"]
            self.assertLessEqual(t_stor["stream_ram_allocated"], 256)
            self.assertLessEqual(t_stor["t3b_stream_routes"], 256)
            self.assertGreater(t_stor["stream_ram_refused_inserts"], 0)
            self.assertTrue(
                tight["phase3_and_4_search_isolation_and_storage"]["zero_game_interference"][
                    "ttt_digest_unchanged_during_language"
                ]
            )
            self.assertEqual(tight["phase2_games_and_narration"]["hot_mary_safe_choice"], 0)
            self.assertEqual(tight["phase2_games_and_narration"]["chess_chosen_idx"], 1)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and Path(sys.argv[1]).exists():
        with tempfile.TemporaryDirectory(prefix="aod_unified_cli_") as td:
            work = Path(td)
            report = {
                "standard_cap": run_unified_short_session(sys.argv[1], work, hot_cap=4096, ssd_cap=None, label="std"),
                "tight_cap_256": run_unified_short_session(sys.argv[1], work, hot_cap=256, ssd_cap=256, label="tight"),
            }
            print(json.dumps(report, indent=2))
    else:
        unittest.main()
