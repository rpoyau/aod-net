"""End-to-end verification of CPU + GPU (exact int64) + SSD (SQLite WAL) tiers & GPT-1 teacher bridge."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from aodnet.teacher import (
    SOURCE_GPT1_TEACHER,
    SOURCE_LIVE_USER,
    TokenVocab,
    grounded_reply,
    ingest_contrast_transcript,
    ingest_text_corpus,
)
from aodnet.tiers import TieredStreamEngine, detect_hardware

STREAM_BIN = os.environ.get("AOD_STREAM_BIN")


@unittest.skipUnless(STREAM_BIN and Path(STREAM_BIN).exists(), "set AOD_STREAM_BIN to compiled aod-net-stream")
class TieredCpuGpuSsdAndTeacherTests(unittest.TestCase):
    def test_cpu_gpu_ssd_parity_provenance_cold_restart_and_demand_hydration(self) -> None:
        assert STREAM_BIN is not None
        with tempfile.TemporaryDirectory(prefix="aod_net_tiers_") as td:
            ssd_path = Path(td) / "routes.sqlite"
            vocab_path = Path(td) / "vocab.json"
            vocab = TokenVocab(vocab_path)

            hw = detect_hardware()
            self.assertTrue(hw["zero_floats"])
            self.assertTrue(hw["zero_wall_clock"])
            self.assertGreaterEqual(int(hw["cpu_cores"]), 1)

            # 1. Live session: ingest GPT-1 teacher passages (source 1) + live grounded user facts (source 2)
            eng1 = TieredStreamEngine(STREAM_BIN, ssd_path, span=4, hot_route_cap=4096, branch_cap=24)
            try:
                gpt1_passages = [
                    "the old lighthouse stood above the northern harbor waiting for winter ships.",
                    "the old lighthouse stood above the northern harbor waiting for winter ships.",
                    "every silver lantern along the harbor wall guided tired sailors home.",
                ]
                res_gpt = ingest_text_corpus(eng1, vocab, gpt1_passages, source_id=SOURCE_GPT1_TEACHER)
                self.assertGreater(res_gpt["ssd_flushed"], 20)

                # GPT-1 contrast transcript step using explicit runner-up contrasts
                contrast_steps = [
                    {
                        "ctx": "the compass points",
                        "target": "north",
                        "contrasts": ["south", "west", "east"],
                    },
                    {
                        "ctx": "the compass points",
                        "target": "north",
                        "contrasts": ["south", "west"],
                    },
                ]
                res_con = ingest_contrast_transcript(
                    eng1, contrast_steps, vocab=vocab, source_id=SOURCE_GPT1_TEACHER
                )
                self.assertEqual(res_con["steps"], 2)

                # Source 2: live grounded user facts (kept distinct from GPT-1 teacher!)
                user_facts = [
                    "my secret locker holds the brass key.",
                    "my secret locker holds the brass key.",
                ]
                ingest_text_corpus(eng1, vocab, user_facts, source_id=SOURCE_LIVE_USER)

                # Verify grounded completion on BOTH sources and "?" refusal on unseen prompt
                r_gpt = grounded_reply(eng1, vocab, "the old lighthouse stood", max_tokens=6)
                self.assertTrue(r_gpt["reply"].startswith("above the northern harbor"), r_gpt)
                r_cmp = grounded_reply(eng1, vocab, "the compass points", max_tokens=1)
                self.assertEqual(r_cmp["reply"], "north")
                r_usr = grounded_reply(eng1, vocab, "my secret locker holds", max_tokens=3)
                self.assertEqual(r_usr["reply"], "the brass key")
                r_unk = grounded_reply(eng1, vocab, "quantum penguin submarine", max_tokens=4)
                self.assertEqual(r_unk["reply"], "?")

                # 2. Exact bit-for-bit parity between CPU `.dec` organ and GPU exact-int64 slab!
                probe_prompts = [
                    "the old lighthouse stood",
                    "the compass points",
                    "my secret locker holds",
                    "every silver lantern",
                    "quantum penguin submarine",
                ]
                for pr in probe_prompts:
                    ctx = vocab.encode(pr, allow_new=False)[-eng1.span :]
                    cpu_pred = eng1.daemon.predict(ctx)
                    gpu_pred = eng1.gpu.predict_one(ctx)
                    self.assertEqual(
                        cpu_pred,
                        gpu_pred,
                        f"CPU vs GPU exact-int64 mismatch on {pr!r}: cpu={cpu_pred} gpu={gpu_pred}",
                    )

                # Passive GPU exclude_source parity vs CPU probe_source!
                ctx_gpt = vocab.encode("the compass points", allow_new=False)[-eng1.span :]
                ctx_usr = vocab.encode("my secret locker holds", allow_new=False)[-eng1.span :]
                cpu_ps_gpt = eng1.daemon.probe_source(SOURCE_GPT1_TEACHER, ctx_gpt)
                gpu_no_gpt = eng1.gpu.predict_one(ctx_gpt, exclude_source_id=SOURCE_GPT1_TEACHER)
                self.assertEqual(cpu_ps_gpt[3], -1)
                self.assertEqual(gpu_no_gpt.chosen, -1)
                gpu_usr_no_gpt = eng1.gpu.predict_one(ctx_usr, exclude_source_id=SOURCE_GPT1_TEACHER)
                self.assertEqual(vocab.decode_one(gpu_usr_no_gpt.chosen), "the")

                ssd_digest_before = eng1.ssd.digest_sha256()
                stats1 = eng1.tier_stats()
                self.assertGreater(stats1["ssd_cold_store"]["total_routes"], 40)
            finally:
                eng1.close()

            # 3. Cold Restart into a BRAND-NEW daemon with ZERO hot RAM preloaded ->
            #    verify SSD demand-hydration recovers exact answers AND preserves source separation!
            vocab2 = TokenVocab(vocab_path)
            eng2 = TieredStreamEngine(STREAM_BIN, ssd_path, span=4, hot_route_cap=4096, branch_cap=24)
            try:
                self.assertEqual(eng2.daemon.inspect()["allocated"], 0, "fresh daemon must start empty")
                # Demand-hydrate ONLY from SSD on cold miss!
                ctx_cmp = vocab2.encode("the compass points", allow_new=False)[-eng2.span :]
                pred_cmp, tier_used = eng2.predict_tiered(ctx_cmp, demand_hydrate=True)
                self.assertEqual(tier_used, "ssd-hydrated-to-cpu")
                self.assertEqual(vocab2.decode_one(pred_cmp.chosen), "north")
                # Second lookup hits hot CPU RAM directly!
                pred_cmp2, tier_used2 = eng2.predict_tiered(ctx_cmp, demand_hydrate=True)
                self.assertEqual(tier_used2, "cpu-ram-hot")
                self.assertEqual(pred_cmp2.chosen, pred_cmp.chosen)

                # Hydrate user fact too, then remove GPT-1 source across ALL 3 tiers (CPU + GPU + SSD)!
                ctx_usr2 = vocab2.encode("my secret locker holds", allow_new=False)[-eng2.span :]
                pred_usr, tier_usr = eng2.predict_tiered(ctx_usr2, demand_hydrate=True)
                self.assertEqual(tier_usr, "ssd-hydrated-to-cpu")
                self.assertEqual(vocab2.decode_one(pred_usr.chosen), "the")

                eng2.remove_source_all_tiers(SOURCE_GPT1_TEACHER)
                # GPT-1 answer is now refused across CPU, GPU, AND SSD!
                p_after_rm, _ = eng2.predict_tiered(ctx_cmp, demand_hydrate=True)
                self.assertEqual(p_after_rm.chosen, -1)
                # Live user grounded fact survives 100%!
                p_usr_after, _ = eng2.predict_tiered(ctx_usr2, demand_hydrate=True)
                self.assertEqual(vocab2.decode_one(p_usr_after.chosen), "the")

                # Restore GPT-1 across all 3 tiers -> exact recovery and exact SSD SHA-256 digest!
                eng2.restore_source_all_tiers(SOURCE_GPT1_TEACHER)
                p_restored, _ = eng2.predict_tiered(ctx_cmp, demand_hydrate=True)
                self.assertEqual(vocab2.decode_one(p_restored.chosen), "north")
                self.assertEqual(eng2.ssd.digest_sha256(), ssd_digest_before)
            finally:
                eng2.close()

    def test_cli_and_tie_hydration_idempotency(self) -> None:
        import json
        import subprocess
        import sys

        assert STREAM_BIN is not None
        # 1. `hw` subcommand works without --bin or --ssd
        hw_proc = subprocess.run(
            [sys.executable, "-B", "-m", "aodnet.teacher", "hw"],
            capture_output=True,
            text=True,
            check=True,
        )
        hw_json = json.loads(hw_proc.stdout)
        self.assertTrue(hw_json["zero_floats"])
        self.assertTrue(hw_json["zero_wall_clock"])

        with tempfile.TemporaryDirectory(prefix="aod_net_cli_") as td:
            ssd_path = Path(td) / "cli.sqlite"
            vocab_path = Path(td) / "vocab.json"
            corpus_path = Path(td) / "passage.txt"
            corpus_path.write_text(
                "the brass lantern lit the harbor pier.\nthe brass lantern lit the harbor pier.\n",
                encoding="utf-8",
            )

            base_cmd = [
                sys.executable,
                "-B",
                "-m",
                "aodnet.teacher",
                "--bin",
                STREAM_BIN,
                "--ssd",
                str(ssd_path),
                "--vocab",
                str(vocab_path),
            ]
            # Ingest corpus under source 1 (GPT-1 teacher channel) via CLI
            res_ing = json.loads(
                subprocess.run(
                    base_cmd + ["corpus", "--source-id", "1", str(corpus_path)],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
            )
            self.assertGreater(res_ing["ssd_flushed"], 5)

            # Grounded ask via CLI recovers exact continuation
            res_ask1 = json.loads(
                subprocess.run(
                    base_cmd + ["ask", "--max-tokens", "4", "the brass lantern"],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
            )
            self.assertEqual(res_ask1["reply"], "lit the harbor pier")

            # Surgical remove-source via CLI causes grounded "?" refusal
            subprocess.run(base_cmd + ["remove-source", "1"], capture_output=True, text=True, check=True)
            res_ask_rm = json.loads(
                subprocess.run(
                    base_cmd + ["ask", "--max-tokens", "4", "the brass lantern"],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
            )
            self.assertEqual(res_ask_rm["reply"], "?")

            # Restore-source via CLI restores exact continuation
            subprocess.run(base_cmd + ["restore-source", "1"], capture_output=True, text=True, check=True)
            res_ask_rs = json.loads(
                subprocess.run(
                    base_cmd + ["ask", "--max-tokens", "4", "the brass lantern"],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
            )
            self.assertEqual(res_ask_rs["reply"], "lit the harbor pier")

            # Stats subcommand reports all 3 tiers
            res_stats = json.loads(
                subprocess.run(base_cmd + ["stats"], capture_output=True, text=True, check=True).stdout
            )
            self.assertGreater(res_stats["ssd_cold_store"]["total_routes"], 5)

            # 2. Tie-handling & partial-RAM deeper-depth hydration idempotency
            ssd_tie = Path(td) / "tie.sqlite"
            e1 = TieredStreamEngine(STREAM_BIN, ssd_tie, span=2, hot_route_cap=1024, branch_cap=16, policy="compat")
            try:
                # [10, 20] -> 30 and [99, 20] -> 40 create an exact tie on [20],
                # while depth-2 [10, 20] uniquely predicts 30.
                e1.daemon.observe(1, 30, [10, 20])
                e1.daemon.observe(1, 40, [99, 20])
                e1.flush_to_ssd_and_gpu()
            finally:
                e1.close()

            e2 = TieredStreamEngine(STREAM_BIN, ssd_tie, span=2, hot_route_cap=1024, branch_cap=16, policy="compat")
            try:
                # Warm only 1 route so RAM is partial
                e2.warm_from_ssd(max_hot_routes=1)
                t1, _ = e2.predict_tiered([20], demand_hydrate=True)
                t2, _ = e2.predict_tiered([20], demand_hydrate=True)
                self.assertEqual(t1.chosen, -1)
                self.assertEqual(t2.chosen, -1)
                self.assertEqual(t1.best_score, t2.best_score, "repeated tie lookup must not double-count")
                self.assertEqual(t1, e2.gpu.predict_one([20]))

                # Deeper context [10, 20] must hydrate missing depth-2 route and match GPU bit-for-bit!
                d1, _ = e2.predict_tiered([10, 20], demand_hydrate=True)
                self.assertEqual(d1.chosen, 30)
                self.assertEqual(d1, e2.gpu.predict_one([10, 20]))
            finally:
                e2.close()


if __name__ == "__main__":
    unittest.main()
