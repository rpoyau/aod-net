"""External `NOT-SELF` GPT-1 / Corpus / JSONL teacher bridge & grounded chat CLI for AΩD-Net.

Keeps all neural weights and raw floating-point arithmetic strictly OUTSIDE `SELF`
across the `/net/bus` boundary:
  - `corpus`: ingests plain-text files into `TieredStreamEngine` (CPU + GPU + SSD)
    under a tagged provenance `source_id` with homeostatic voluntary rest.
  - `jsonl`: replays recorded GPT-1 teacher transcripts
    (`{"ctx": [...], "target": ..., "contrasts": [...]}` or text prompts).
  - `gpt1-hf`: connects directly to HuggingFace `openai-community/openai-gpt`
    (real GPT-1!) when `transformers` + `torch` are installed locally, streaming
    GPT-1's top-1 choice (`+drive`) and runner-up contrasts (`-1`) under `source_id=1`.
  - `ask` / `remove-source` / `restore-source` / `stats` / `hw`: grounded
    generation (`?` refusal when ungrounded), synchronized source removal and
    restoration across CPU/GPU/SSD, and hardware/tier inspection.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable, Optional

from aodnet.curriculum import (
    DEFAULT_OFFLINE_SEARCH_FIXTURES,
    GAME_INSTRUCTIONS,
    KINDERGARTEN_READERS,
    SOURCE_GAME_RULES,
    SOURCE_GPT1_TEACHER,
    SOURCE_KINDERGARTEN_BOOKS,
    SOURCE_LIVE_GAMEPLAY,
    SOURCE_LIVE_USER,
    SOURCE_SEARCH_PROXY,
)
from aodnet.tiers import TieredStreamEngine, detect_hardware, format_csv

SOURCE_CORPUS = SOURCE_KINDERGARTEN_BOOKS

_TOKEN_RE = re.compile(r"[A-Za-z0-9']+|[.,!?;:\-]")


class TokenVocab:
    """Deterministic invertible word/subword vocabulary (`1..N`; `-1` reserved for `?` refusal)."""

    def __init__(self, path: Optional[str | Path] = None) -> None:
        self.path = Path(path) if path is not None else None
        self.tok_to_id: dict[str, int] = {}
        self.id_to_tok: dict[int, str] = {}
        self.next_id = 1
        if self.path is not None and self.path.exists():
            self.load(self.path)

    def load(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.tok_to_id = {str(k): int(v) for k, v in data["tok_to_id"].items()}
        self.id_to_tok = {int(v): str(k) for k, v in self.tok_to_id.items()}
        self.next_id = max(self.id_to_tok.keys(), default=0) + 1

    def save(self, path: Optional[str | Path] = None) -> None:
        target = Path(path) if path is not None else self.path
        if target is None:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps({"tok_to_id": self.tok_to_id}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def tokenize_text(text: str) -> list[str]:
        return [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]

    def encode(self, text: str, allow_new: bool = True) -> list[int]:
        ids: list[int] = []
        for tok in self.tokenize_text(text):
            tid = self.tok_to_id.get(tok)
            if tid is None:
                if not allow_new:
                    # Unseen vocabulary token maps to an unlearned sentinel ID so SELF refuses ("?")
                    ids.append(999_999)
                    continue
                tid = self.next_id
                self.next_id += 1
                self.tok_to_id[tok] = tid
                self.id_to_tok[tid] = tok
            ids.append(tid)
        return ids

    def decode_one(self, tok_id: int) -> str:
        if tok_id < 0:
            return "?"
        return self.id_to_tok.get(tok_id, f"<tok:{tok_id}>")

    def decode(self, tok_ids: Iterable[int]) -> str:
        words = [self.decode_one(t) for t in tok_ids]
        return " ".join(words)


def ingest_text_corpus(
    engine: TieredStreamEngine,
    vocab: TokenVocab,
    texts: Iterable[str],
    source_id: int = SOURCE_CORPUS,
    chunk_size: int = 512,
    auto_rest: bool = True,
) -> dict[str, int]:
    """Ingest plain-text passages into the hot CPU `.dec` organ with homeostatic rest."""
    total_tokens = 0
    total_hits = 0
    total_misses = 0
    total_refusals = 0
    rests_taken = 0
    for text in texts:
        ids = vocab.encode(text, allow_new=True)
        if len(ids) < 2:
            continue
        pos = 0
        while pos < len(ids):
            end = min(len(ids), pos + chunk_size)
            # Overlap by `span` tokens across chunks so boundaries keep context
            start = max(0, pos - engine.span) if pos > 0 else 0
            chunk = ids[start:end]
            if len(chunk) >= 2:
                hits, misses, refusals, _alloc, _bal, _bur = engine.daemon.ingest(source_id, chunk)
                total_hits += hits
                total_misses += misses
                total_refusals += refusals
                total_tokens += len(chunk) - 1
                if auto_rest and engine.maybe_voluntary_rest(consolidate=True):
                    rests_taken += 1
            pos = end
    flush = engine.flush_to_ssd_and_gpu()
    vocab.save()
    return {
        "source_id": source_id,
        "tokens_ingested": total_tokens,
        "hits": total_hits,
        "misses": total_misses,
        "refusals": total_refusals,
        "rests_taken": rests_taken,
        "ssd_flushed": flush["flushed_to_ssd"],
        "gpu_loaded": flush["gpu_loaded"],
    }


def ingest_contrast_transcript(
    engine: TieredStreamEngine,
    steps: Iterable[dict[str, object]],
    vocab: Optional[TokenVocab] = None,
    source_id: int = SOURCE_GPT1_TEACHER,
    auto_rest: bool = True,
) -> dict[str, int]:
    """Ingest external teacher contrast steps (`ctx`, `target`, `contrasts`) under `source_id`.

    Accepts either integer token IDs (e.g. GPT-1 BPE IDs `1..40478`) or raw strings
    when `vocab` is supplied.
    """
    n_steps = 0
    hits = 0
    rests = 0
    for item in steps:
        raw_ctx = item["ctx"]
        raw_target = item["target"]
        raw_contrasts = item.get("contrasts", [])
        if isinstance(raw_ctx, str):
            assert vocab is not None
            ctx_ids = vocab.encode(raw_ctx, allow_new=True)
        else:
            ctx_ids = [int(x) for x in raw_ctx]  # type: ignore[union-attr]
        if isinstance(raw_target, str):
            assert vocab is not None
            t_list = vocab.encode(raw_target, allow_new=True)
            assert len(t_list) == 1
            target_id = t_list[0]
        else:
            target_id = int(raw_target)  # type: ignore[arg-type]
        contrast_ids: list[int] = []
        for c in raw_contrasts:  # type: ignore[union-attr]
            if isinstance(c, str):
                assert vocab is not None
                cl = vocab.encode(c, allow_new=True)
                if cl:
                    contrast_ids.append(cl[0])
            else:
                contrast_ids.append(int(c))
        res = engine.daemon.teach_contrast(source_id, target_id, contrast_ids, ctx_ids)
        n_steps += 1
        hits += res[1]
        if auto_rest and engine.maybe_voluntary_rest(consolidate=True):
            rests += 1
    flush = engine.flush_to_ssd_and_gpu()
    if vocab is not None:
        vocab.save()
    return {
        "source_id": source_id,
        "steps": n_steps,
        "hits": hits,
        "rests_taken": rests,
        "ssd_flushed": flush["flushed_to_ssd"],
        "gpu_loaded": flush["gpu_loaded"],
    }


def ingest_from_gpt1_hf(
    engine: TieredStreamEngine,
    prompts: Iterable[str],
    model_name: str = "openai-community/openai-gpt",
    max_new_tokens: int = 24,
    top_k_contrasts: int = 4,
    source_id: int = SOURCE_GPT1_TEACHER,
) -> dict[str, int]:
    """Live `NOT-SELF` GPT-1 teacher via HuggingFace `transformers` (runs outside `SELF`).

    Requires optional `torch` + `transformers` on the host machine. GPT-1 weights never
    enter `SELF`: only discrete BPE token IDs (`target` + `top_k_contrasts` runner-ups)
    cross `/net/bus` into `aod-net-stream` under `source_id=1`.
    """
    try:
        import torch  # type: ignore[import-not-found]
        from transformers import OpenAIGPTLMHeadModel, OpenAIGPTTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "gpt1-hf mode requires optional `torch` and `transformers` installed on your host "
            "(pip install torch transformers). Use `corpus` or `jsonl` mode for zero-dependency runs."
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = OpenAIGPTTokenizer.from_pretrained(model_name)
    model = OpenAIGPTLMHeadModel.from_pretrained(model_name).to(device)
    model.eval()

    steps = 0
    hits = 0
    rests = 0
    with torch.no_grad():
        for prompt in prompts:
            tok_ids: list[int] = tokenizer.encode(prompt)
            if not tok_ids:
                continue
            for _ in range(max_new_tokens):
                inp = torch.tensor([tok_ids[-512:]], dtype=torch.long, device=device)
                logits = model(inp).logits[0, -1]
                top = torch.topk(logits, k=top_k_contrasts + 1).indices.tolist()
                # Shift GPT-1 BPE IDs by +1 so 0 remains unused and all IDs >= 1
                ctx = [t + 1 for t in tok_ids[-engine.span :]]
                target = int(top[0]) + 1
                contrasts = [int(c) + 1 for c in top[1:]]
                res = engine.daemon.teach_contrast(source_id, target, contrasts, ctx)
                steps += 1
                hits += res[1]
                tok_ids.append(int(top[0]))
                if engine.maybe_voluntary_rest(consolidate=True):
                    rests += 1
    flush = engine.flush_to_ssd_and_gpu()
    return {
        "model": model_name,
        "teacher_device": device,
        "source_id": source_id,
        "steps": steps,
        "hits": hits,
        "rests_taken": rests,
        "ssd_flushed": flush["flushed_to_ssd"],
        "gpu_loaded": flush["gpu_loaded"],
    }


def grounded_reply(
    engine: TieredStreamEngine,
    vocab: TokenVocab,
    prompt: str,
    max_tokens: int = 16,
) -> dict[str, object]:
    """Generate a grounded continuation using tiered CPU+SSD lookup (stops on `?` refusal)."""
    seed = vocab.encode(prompt, allow_new=False)
    if not seed:
        return {"prompt": prompt, "reply": "?", "tokens": [], "tier_trace": ["grounded-refusal"]}
    ctx = seed[-engine.span :]
    out_ids: list[int] = []
    tiers: list[str] = []
    for _ in range(max_tokens):
        pred, tier = engine.predict_tiered(ctx, demand_hydrate=True)
        tiers.append(tier)
        if pred.chosen < 0:
            break
        out_ids.append(pred.chosen)
        ctx = (ctx + [pred.chosen])[-engine.span :]
    reply = vocab.decode(out_ids) if out_ids else "?"
    return {"prompt": prompt, "reply": reply, "tokens": out_ids, "tier_trace": tiers}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="External NOT-SELF curriculum / GPT-1 / search-proxy bridge for AΩD-Net (CPU + GPU + SSD)."
    )
    parser.add_argument("--bin", default=None, help="Path to compiled aod-net-stream or unified aod-session binary")
    parser.add_argument("--ssd", default=None, help="Path to SSD route store (.t3b ternary store or .sqlite)")
    parser.add_argument("--ssd-backend", default="auto", choices=("auto", "t3b", "sqlite"), help="SSD backend type")
    parser.add_argument("--ssd-cap", type=int, default=None, help="Optional hard SSD route cap (cut-indexed eviction)")
    parser.add_argument("--session-mode", action="store_true", help="Use stream_* commands for unified session.dec")
    parser.add_argument("--vocab", default=None, help="Path to vocab JSON (for corpus/curriculum/ask modes)")
    parser.add_argument("--span", type=int, default=4, help="Max context prefix depth (1..8)")
    parser.add_argument("--hot-cap", type=int, default=65536, help="Hot CPU RAM route cap")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_curr = sub.add_parser("curriculum", help="Ingest built-in kindergarten reading books + game instructions")
    p_curr.add_argument("--passes", type=int, default=2, help="Number of reading passes (default 2)")

    p_corp = sub.add_parser("corpus", help="Ingest one or more text files into tiered AΩD-Net")
    p_corp.add_argument("--source-id", type=int, default=SOURCE_CORPUS)
    p_corp.add_argument("files", nargs="+")

    p_jsonl = sub.add_parser("jsonl", help="Replay GPT-1 teacher JSONL contrast transcript")
    p_jsonl.add_argument("--source-id", type=int, default=SOURCE_GPT1_TEACHER)
    p_jsonl.add_argument("transcript")

    p_gpt1 = sub.add_parser("gpt1-hf", help="Ingest from live HuggingFace openai-gpt (GPT-1)")
    p_gpt1.add_argument("--model", default="openai-community/openai-gpt")
    p_gpt1.add_argument("--steps", type=int, default=24)
    p_gpt1.add_argument("prompts", nargs="+")

    p_ask = sub.add_parser("ask", help="Query tiered AΩD-Net (CPU + SSD demand-hydration + optional search proxy)")
    p_ask.add_argument("--max-tokens", type=int, default=16)
    p_ask.add_argument("--google-cse", action="store_true", help="Optional: use official Google CSE API on '?' refusal")
    p_ask.add_argument("--search-proxy-url", default=None, help="Optional: HTTP JSON search proxy URL on '?' refusal")
    p_ask.add_argument("--offline-search", action="store_true", help="Optional: offline fixture search proxy on '?'")
    p_ask.add_argument("prompt")

    p_rm = sub.add_parser("remove-source", help="Remove a provenance source across CPU, GPU, and SSD")
    p_rm.add_argument("source_id", type=int)

    p_rs = sub.add_parser("restore-source", help="Restore a removed provenance source across CPU, GPU, and SSD")
    p_rs.add_argument("source_id", type=int)

    sub.add_parser("stats", help="Print CPU, GPU, and SSD tier statistics")
    sub.add_parser("hw", help="Print detected CPU/GPU/SSD hardware summary")

    args = parser.parse_args(argv)
    if args.cmd == "hw":
        print(json.dumps(detect_hardware(), indent=2))
        return 0
    if not args.bin or not args.ssd:
        parser.error(f"subcommand '{args.cmd}' requires --bin and --ssd")

    vocab = TokenVocab(args.vocab)
    engine = TieredStreamEngine(
        args.bin,
        args.ssd,
        span=args.span,
        hot_route_cap=args.hot_cap,
        cmd_prefix="stream_" if args.session_mode else "",
        ssd_route_cap=args.ssd_cap,
        ssd_backend=args.ssd_backend,
    )
    try:
        if int(engine.ssd.stats()["total_routes"]) > 0:
            engine.warm_from_ssd()
        if args.cmd == "curriculum":
            passes = max(1, int(args.passes))
            r_books = ingest_text_corpus(
                engine, vocab, list(KINDERGARTEN_READERS) * passes, source_id=SOURCE_KINDERGARTEN_BOOKS
            )
            r_rules = ingest_text_corpus(
                engine, vocab, list(GAME_INSTRUCTIONS) * passes, source_id=SOURCE_GAME_RULES
            )
            print(
                json.dumps(
                    {
                        "kindergarten_books": r_books,
                        "game_instructions": r_rules,
                        "ssd": engine.ssd.stats(),
                    },
                    indent=2,
                )
            )
        elif args.cmd == "corpus":
            texts = [Path(f).read_text(encoding="utf-8") for f in args.files]
            res = ingest_text_corpus(engine, vocab, texts, source_id=args.source_id)
            print(json.dumps(res, indent=2))
        elif args.cmd == "jsonl":
            lines = [
                json.loads(ln)
                for ln in Path(args.transcript).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            res = ingest_contrast_transcript(engine, lines, vocab=vocab if args.vocab else None, source_id=args.source_id)
            print(json.dumps(res, indent=2))
        elif args.cmd == "gpt1-hf":
            res = ingest_from_gpt1_hf(engine, args.prompts, model_name=args.model, max_new_tokens=args.steps)
            print(json.dumps(res, indent=2))
        elif args.cmd == "ask":
            proxy = None
            if args.google_cse:
                from aodnet.search_proxy import GoogleCseSearchProxy

                proxy = GoogleCseSearchProxy()
            elif args.search_proxy_url:
                from aodnet.search_proxy import HttpJsonSearchProxy

                proxy = HttpJsonSearchProxy(args.search_proxy_url)
            elif args.offline_search:
                from aodnet.search_proxy import OfflineFixtureSearchProxy

                proxy = OfflineFixtureSearchProxy(DEFAULT_OFFLINE_SEARCH_FIXTURES)
            if proxy is not None:
                from aodnet.search_proxy import ask_with_optional_search

                res = ask_with_optional_search(engine, vocab, args.prompt, proxy=proxy, max_tokens=args.max_tokens)
            else:
                res = grounded_reply(engine, vocab, args.prompt, max_tokens=args.max_tokens)
            print(json.dumps(res, indent=2))
        elif args.cmd == "remove-source":
            engine.remove_source_all_tiers(args.source_id)
            print(json.dumps({"removed_source_id": args.source_id, "ssd": engine.ssd.stats()}, indent=2))
        elif args.cmd == "restore-source":
            engine.restore_source_all_tiers(args.source_id)
            print(json.dumps({"restored_source_id": args.source_id, "ssd": engine.ssd.stats()}, indent=2))
        elif args.cmd == "stats":
            print(json.dumps(engine.tier_stats(), indent=2))
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
