"""Exact zero-float, cut-indexed CPU + GPU + SSD tiered memory & compute engine for AΩD-Net.

Three coordinated tiers sharing exact integer semantics with `lcx/stream.dec`:
  1. CPU / RAM (Hot Working Organ): Live compiled Pure-Wave `.dec` `aod-net-stream`
     daemon over `/net/bus` (`ShardIntTable` + `BucketStore` + `StreamHomeostasis`).
  2. GPU (Exact `int64` Parallel Scoring Slab): Uses PyTorch `int64` CUDA/ROCm/MPS
     tensors when available (zero IEEE-754 floats!), falling back cleanly to a
     bit-identical exact-integer `int64` slab on CPU-only machines.
  3. SSD (Persistent Cold Route Store): Stdlib `sqlite3` WAL store indexed by
     integer `(ctx_hash, depth)` and `source_id`, supporting cut-ordered eviction,
     cold-restart warm-up, and microsecond demand-hydration on hot-RAM misses.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

CTX_HASH_MOD = 10_000_000_000_000
CTX_HASH_OFFSET = 20_000_000_000_000
CTX_BIGRAM_BASE = 65_537
CTX_TRIGRAM_BASE = 4_294_967_296


def depth_weight_multiplier(depth: int) -> int:
    if depth <= 1:
        return 1
    if depth == 2:
        return 3
    if depth == 3:
        return 6
    if depth == 4:
        return 10
    if depth == 5:
        return 15
    return depth * 4


def encode_ctx_hash(ctx_tokens: list[int]) -> int:
    n = len(ctx_tokens)
    if n == 0:
        return 0
    if n == 1:
        return CTX_BIGRAM_BASE + ctx_tokens[0]
    if n == 2:
        return CTX_TRIGRAM_BASE + (ctx_tokens[0] * 65536) + ctx_tokens[1]
    acc = n * 1_315_423_911
    for tok in ctx_tokens:
        acc = ((acc * 1_000_003) + (tok + 7)) % CTX_HASH_MOD
    return CTX_HASH_OFFSET + acc


def format_csv(nums: Iterable[int]) -> str:
    items = [str(int(x)) for x in nums]
    return ",".join(items) if items else "-"


def detect_hardware() -> dict[str, object]:
    """Probe CPU cores and optional exact-integer GPU backend (zero floats)."""
    cpu_count = os.cpu_count() or 1
    gpu_backend = "cpu-int64-slab"
    gpu_device = "cpu"
    gpu_name = None
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            gpu_backend = "cuda-int64"
            gpu_device = "cuda"
            gpu_name = torch.cuda.get_device_name(0)
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            gpu_backend = "mps-int64"
            gpu_device = "mps"
            gpu_name = "Apple Silicon MPS"
    except Exception:
        pass
    return {
        "cpu_cores": cpu_count,
        "gpu_backend": gpu_backend,
        "gpu_device": gpu_device,
        "gpu_name": gpu_name,
        "zero_floats": True,
        "zero_wall_clock": True,
    }


@dataclass(frozen=True)
class RouteRecord:
    source_id: int
    depth: int
    ctx_hash: int
    ctx_tokens: tuple[int, ...]
    tok_id: int
    weight: int
    active: bool
    last_cut: int


@dataclass(frozen=True)
class PredResult:
    chosen: int
    best_score: int
    second_score: int
    cand_count: int
    matched_depths: int


class StreamDaemonClient:
    """Line-framed stdio client for standalone `aod-net-stream` (`cmd_prefix=''`) or unified `session.dec` (`cmd_prefix='stream_'`)."""

    def __init__(
        self,
        binary: str | Path,
        arena_cap: int = 16_777_216,
        fuel: int = 20_000_000_000,
        cmd_prefix: str = "",
    ) -> None:
        self.binary = str(Path(binary).resolve())
        self.cmd_prefix = cmd_prefix
        env = dict(os.environ)
        env["AOD_NET_ARENA_CAP"] = str(int(arena_cap))
        env["AOD_NET_FUEL"] = str(int(fuel))
        self.proc = subprocess.Popen(
            [self.binary],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None

    def _scmd(self, name: str) -> str:
        return f"{self.cmd_prefix}{name}"

    def raw(self, cmd: str) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"stream daemon exited before replying to {cmd!r}: {err}")
        return line.strip()

    def ok(self, cmd: str) -> list[int]:
        line = self.raw(cmd)
        if not line.startswith("OK"):
            raise RuntimeError(f"command {cmd!r} failed: {line}")
        rest = line[2:].strip()
        if not rest:
            return []
        return [int(x) for x in rest.split()]

    def ok_batch(self, cmds: list[str]) -> list[list[int]]:
        if not cmds:
            return []
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write("".join(c + "\n" for c in cmds))
        self.proc.stdin.flush()
        out: list[list[int]] = []
        for cmd in cmds:
            line = self.proc.stdout.readline()
            if not line:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"stream daemon exited during batch on {cmd!r}: {err}")
            s = line.strip()
            if not s.startswith("OK"):
                raise RuntimeError(f"batch command {cmd!r} failed: {s}")
            rest = s[2:].strip()
            out.append([int(x) for x in rest.split()] if rest else [])
        return out

    def configure(self, span: int, route_cap: int, branch_cap: int, policy: str = "homeostatic") -> dict[str, int]:
        return self._parse_inspect(self.ok(f"{self._scmd('configure')} {span} {route_cap} {branch_cap} {policy}"))

    def inspect(self) -> dict[str, int]:
        return self._parse_inspect(self.ok(self._scmd("inspect")))

    @staticmethod
    def _parse_inspect(vals: list[int]) -> dict[str, int]:
        if len(vals) != 22 or vals[0] != 1:
            raise ValueError(f"unexpected stream inspect response: {vals}")
        return {
            "schema": vals[0],
            "span": vals[1],
            "route_cap": vals[2],
            "branch_cap": vals[3],
            "policy": vals[4],
            "receipt_cut": vals[5],
            "decision_cut": vals[6],
            "allocated": vals[7],
            "nonzero": vals[8],
            "accepted_inserts": vals[9],
            "refused_inserts": vals[10],
            "buckets": vals[11],
            "sources": vals[12],
            "active_sources": vals[13],
            "balance": vals[14],
            "burden": vals[15],
            "hits": vals[16],
            "misses": vals[17],
            "refusals": vals[18],
            "rest_count": vals[19],
            "pruned_routes": vals[20],
            "last_drive": vals[21],
        }

    def predict(self, ctx: list[int]) -> PredResult:
        r = self.ok(f"{self._scmd('predict')} {format_csv(ctx)}")
        return PredResult(r[0], r[1], r[2], r[3], r[4])

    def observe(self, source_id: int, target_tok: int, ctx: list[int]) -> list[int]:
        return self.ok(f"{self._scmd('observe')} {source_id} {target_tok} {format_csv(ctx)}")

    def teach_contrast(self, source_id: int, target_tok: int, contrasts: list[int], ctx: list[int]) -> list[int]:
        return self.ok(
            f"{self._scmd('teach_contrast')} {source_id} {target_tok} {format_csv(contrasts)} {format_csv(ctx)}"
        )

    def ingest(self, source_id: int, seq: list[int]) -> list[int]:
        return self.ok(f"{self._scmd('ingest')} {source_id} {format_csv(seq)}")

    def generate(self, seed_ctx: list[int], max_steps: int = 16, eos_tok: int = -1) -> list[int]:
        return self.ok(f"{self._scmd('generate')} {max_steps} {eos_tok} {format_csv(seed_ctx)}")

    def remove_source(self, source_id: int) -> list[int]:
        return self.ok(f"{self._scmd('remove_source')} {source_id}")

    def restore_source(self, source_id: int) -> list[int]:
        return self.ok(f"{self._scmd('restore_source')} {source_id}")

    def probe_source(self, source_id: int, ctx: list[int]) -> list[int]:
        return self.ok(f"{self._scmd('probe_source')} {source_id} {format_csv(ctx)}")

    def probe_route(self, depth: int, tok_id: int, ctx: list[int]) -> list[int]:
        return self.ok(f"{self._scmd('probe_route')} {depth} {tok_id} {format_csv(ctx)}")

    def rest_probe(self) -> list[int]:
        return self.ok(self._scmd("rest_probe"))

    def rest(self, consolidate: bool = False) -> dict[str, int]:
        cmd = self._scmd("rest_consolidate" if consolidate else "rest")
        return self._parse_inspect(self.ok(cmd))

    def source_ids(self) -> list[tuple[int, bool, int]]:
        vals = self.ok(self._scmd("source_ids"))
        out: list[tuple[int, bool, int]] = []
        for i in range(0, len(vals), 3):
            out.append((vals[i], vals[i + 1] == 1, vals[i + 2]))
        return out

    def export_source_routes(self, source_id: int, last_cut: int, page_size: int = 256) -> list[RouteRecord]:
        records: list[RouteRecord] = []
        offset = 0
        while True:
            page = self.ok(f"{self._scmd('source_page')} {source_id} {offset} {page_size}")
            sid, active_flag, total, start, count = page[0], page[1], page[2], page[3], page[4]
            assert sid == source_id and start == offset
            idx = 5
            for _ in range(count):
                depth = page[idx]
                tok = page[idx + 1]
                weight = page[idx + 2]
                ctx_toks = tuple(page[idx + 3 : idx + 3 + depth])
                idx += 3 + depth
                records.append(
                    RouteRecord(
                        source_id=source_id,
                        depth=depth,
                        ctx_hash=encode_ctx_hash(list(ctx_toks)),
                        ctx_tokens=ctx_toks,
                        tok_id=tok,
                        weight=weight,
                        active=(active_flag == 1),
                        last_cut=last_cut,
                    )
                )
            offset += count
            if offset >= total or count == 0:
                break
        return records

    def export_ttt_routes(self, page_size: int = 1024) -> list[tuple[int, int]]:
        """Export Tic-Tac-Toe routed graph `(route_key, weight)` pairs from unified `session.dec`."""
        pairs: list[tuple[int, int]] = []
        offset = 0
        while True:
            page = self.ok(f"ttt_graph_page {offset} {page_size}")
            total, start, count = page[0], page[1], page[2]
            assert start == offset
            for i in range(count):
                pairs.append((page[3 + 2 * i], page[4 + 2 * i]))
            offset += count
            if offset >= total or count == 0:
                break
        return pairs

    def import_route(self, source_id: int, tok_id: int, weight: int, ctx: list[int]) -> list[int]:
        return self.ok(f"{self._scmd('import_route')} {source_id} {tok_id} {weight} {format_csv(ctx)}")

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                try:
                    bye = self.raw("quit")
                    assert bye == "BYE"
                finally:
                    if self.proc.stdin:
                        self.proc.stdin.close()
                    self.proc.wait(timeout=10)
        finally:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.close()
            if self.proc.stdout and not self.proc.stdout.closed:
                self.proc.stdout.close()
            if self.proc.stderr and not self.proc.stderr.closed:
                self.proc.stderr.close()


class GpuExactIntSlab:
    """Exact `int64` parallel route-scoring slab (CUDA/ROCm/MPS int64 or CPU int64 fallback).

    Strictly zero IEEE-754 floats; computes bit-identical scores and tie/refusal
    semantics to `lcx/stream.dec`.
    """

    def __init__(self, span: int) -> None:
        self.span = span
        self.hw = detect_hardware()
        self.backend = str(self.hw["gpu_backend"])
        self.device = str(self.hw["gpu_device"])
        # Maps (depth, ctx_hash) -> {tok_id: total_active_weight}
        self._by_ctx: dict[tuple[int, int], dict[int, int]] = defaultdict(dict)
        # Maps source_id -> {(depth, ctx_hash, tok_id): weight}
        self._by_source: dict[int, dict[tuple[int, int, int], int]] = defaultdict(dict)
        self._source_active: dict[int, bool] = {}
        self._torch = None
        if self.device in ("cuda", "mps"):
            try:
                import torch  # type: ignore[import-not-found]

                self._torch = torch
            except Exception:
                self.backend = "cpu-int64-slab"
                self.device = "cpu"

    def clear(self) -> None:
        self._by_ctx.clear()
        self._by_source.clear()
        self._source_active.clear()

    def load_records(self, records: Iterable[RouteRecord]) -> int:
        self.clear()
        n = 0
        for rec in records:
            self._source_active[rec.source_id] = rec.active
            self._by_source[rec.source_id][(rec.depth, rec.ctx_hash, rec.tok_id)] = rec.weight
            if rec.active:
                bucket = self._by_ctx[(rec.depth, rec.ctx_hash)]
                bucket[rec.tok_id] = bucket.get(rec.tok_id, 0) + rec.weight
            n += 1
        return n

    def set_source_active(self, source_id: int, active: bool) -> bool:
        if source_id not in self._source_active or self._source_active[source_id] == active:
            return False
        sign = 1 if active else -1
        for (depth, ch, tok), w in self._by_source[source_id].items():
            bucket = self._by_ctx[(depth, ch)]
            bucket[tok] = bucket.get(tok, 0) + (sign * w)
        self._source_active[source_id] = active
        return True

    def stats(self) -> dict[str, object]:
        active_routes = sum(len(b) for b in self._by_ctx.values())
        total_source_routes = sum(len(m) for m in self._by_source.values())
        return {
            "backend": self.backend,
            "device": self.device,
            "gpu_name": self.hw["gpu_name"],
            "active_ctx_buckets": len(self._by_ctx),
            "active_routes": active_routes,
            "source_routes": total_source_routes,
        }

    def predict_one(self, ctx: list[int], exclude_source_id: Optional[int] = None) -> PredResult:
        cl = len(ctx)
        max_d = min(cl, self.span)
        if max_d <= 0:
            return PredResult(-1, 0, 0, 0, 0)
        matched_depths: list[tuple[int, int]] = []
        cand_set: list[int] = []
        seen: set[int] = set()
        for d in range(1, max_d + 1):
            ch = encode_ctx_hash(ctx[cl - d : cl])
            b = self._by_ctx.get((d, ch))
            if b:
                matched_depths.append((d, ch))
                for tok in b:
                    if tok not in seen:
                        seen.add(tok)
                        cand_set.append(tok)
        if not cand_set:
            return PredResult(-1, 0, 0, 0, len(matched_depths))

        sub_map = (
            self._by_source.get(exclude_source_id, {})
            if (exclude_source_id is not None and self._source_active.get(exclude_source_id, False))
            else None
        )

        # If a real GPU is available (torch int64 on CUDA/MPS), execute exact int64 matrix-vector sum on device!
        if self._torch is not None and len(cand_set) >= 1:
            torch = self._torch
            num_d = len(matched_depths)
            num_c = len(cand_set)
            mults = [depth_weight_multiplier(d) for d, _ in matched_depths]
            mat: list[list[int]] = []
            for d, ch in matched_depths:
                b = self._by_ctx[(d, ch)]
                row = []
                for tok in cand_set:
                    w = b.get(tok, 0)
                    if sub_map is not None:
                        w -= sub_map.get((d, ch, tok), 0)
                    row.append(w)
                mat.append(row)
            t_mat = torch.tensor(mat, dtype=torch.int64, device=self.device)
            t_mult = torch.tensor(mults, dtype=torch.int64, device=self.device).view(num_d, 1)
            scores = (t_mat * t_mult).sum(dim=0).tolist()
        else:
            scores = []
            for tok in cand_set:
                total = 0
                for d, ch in matched_depths:
                    w = self._by_ctx[(d, ch)].get(tok, 0)
                    if sub_map is not None:
                        w -= sub_map.get((d, ch, tok), 0)
                    total += w * depth_weight_multiplier(d)
                scores.append(total)

        best_tok = -1
        best_score = -999_999_999
        second_score = -999_999_999
        tied = False
        for idx, (tok, sc) in enumerate(zip(cand_set, scores)):
            if idx == 0:
                best_tok = tok
                best_score = sc
            elif sc > best_score:
                second_score = best_score
                best_score = sc
                best_tok = tok
                tied = False
            elif sc == best_score:
                second_score = sc
                tied = True
            elif sc > second_score:
                second_score = sc

        grounded = (best_score > 0) and (not tied)
        chosen = best_tok if grounded else -1
        sec = second_score if len(cand_set) > 1 else 0
        return PredResult(chosen, best_score, sec, len(cand_set), len(matched_depths))

    def batch_predict(
        self,
        ctxs: list[list[int]],
        exclude_source_id: Optional[int] = None,
    ) -> list[PredResult]:
        return [self.predict_one(c, exclude_source_id=exclude_source_id) for c in ctxs]


class SsdRouteStore:
    """Cut-indexed exact-integer SQLite WAL persistent route store (zero floats, zero wall clock)."""

    def __init__(self, db_path: str | Path, max_routes: Optional[int] = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_routes = max_routes
        self.last_evicted = 0
        self.total_evicted = 0
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS routes (
                source_id INTEGER NOT NULL,
                depth INTEGER NOT NULL,
                ctx_hash INTEGER NOT NULL,
                ctx_csv TEXT NOT NULL,
                tok_id INTEGER NOT NULL,
                weight INTEGER NOT NULL,
                active INTEGER NOT NULL,
                last_cut INTEGER NOT NULL,
                PRIMARY KEY (source_id, ctx_hash, tok_id)
            );
            CREATE TABLE IF NOT EXISTS organ_routes (
                organ TEXT NOT NULL,
                route_key INTEGER NOT NULL,
                weight INTEGER NOT NULL,
                last_cut INTEGER NOT NULL,
                PRIMARY KEY (organ, route_key)
            );
            CREATE INDEX IF NOT EXISTS idx_routes_ctx ON routes (ctx_hash, depth, active);
            CREATE INDEX IF NOT EXISTS idx_routes_source ON routes (source_id, active);
            CREATE INDEX IF NOT EXISTS idx_routes_salience ON routes (active, last_cut DESC, weight DESC);
            """
        )
        self.conn.commit()

    def set_meta(self, mapping: dict[str, object]) -> None:
        with self.conn:
            for k, v in mapping.items():
                self.conn.execute(
                    "INSERT INTO meta(k, v) VALUES(?, ?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                    (k, json.dumps(v)),
                )

    def get_meta(self) -> dict[str, object]:
        cur = self.conn.execute("SELECT k, v FROM meta")
        return {k: json.loads(v) for k, v in cur.fetchall()}

    def upsert_routes(self, records: Iterable[RouteRecord]) -> int:
        rows = [
            (
                r.source_id,
                r.depth,
                r.ctx_hash,
                format_csv(r.ctx_tokens),
                r.tok_id,
                r.weight,
                1 if r.active else 0,
                r.last_cut,
            )
            for r in records
        ]
        evicted_now = 0
        with self.conn:
            self.conn.executemany(
                """
                INSERT INTO routes(source_id, depth, ctx_hash, ctx_csv, tok_id, weight, active, last_cut)
                VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id, ctx_hash, tok_id) DO UPDATE SET
                    weight=excluded.weight,
                    active=excluded.active,
                    last_cut=excluded.last_cut
                """,
                rows,
            )
            if self.max_routes is not None:
                total = int(self.conn.execute("SELECT COUNT(*) FROM routes").fetchone()[0])
                if total > self.max_routes:
                    drop_n = total - self.max_routes
                    self.conn.execute(
                        """
                        DELETE FROM routes WHERE rowid IN (
                            SELECT rowid FROM routes
                            ORDER BY active ASC, last_cut ASC, ABS(weight) ASC, depth ASC,
                                     source_id ASC, ctx_hash ASC, tok_id ASC
                            LIMIT ?
                        )
                        """,
                        (drop_n,),
                    )
                    evicted_now = drop_n
        self.last_evicted = evicted_now
        self.total_evicted += evicted_now
        return len(rows)

    def upsert_organ_routes(self, organ: str, pairs: Iterable[tuple[int, int]], last_cut: int) -> int:
        rows = [(str(organ), int(rk), int(w), int(last_cut)) for rk, w in pairs if int(w) != 0]
        with self.conn:
            self.conn.executemany(
                """
                INSERT INTO organ_routes(organ, route_key, weight, last_cut)
                VALUES(?, ?, ?, ?)
                ON CONFLICT(organ, route_key) DO UPDATE SET
                    weight=excluded.weight,
                    last_cut=excluded.last_cut
                """,
                rows,
            )
        return len(rows)

    def set_source_active(self, source_id: int, active: bool) -> int:
        with self.conn:
            cur = self.conn.execute(
                "UPDATE routes SET active=? WHERE source_id=?",
                (1 if active else 0, source_id),
            )
            return cur.rowcount

    def query_context_routes(self, ctx: list[int], span: int, active_only: bool = True) -> list[RouteRecord]:
        cl = len(ctx)
        max_d = min(cl, span)
        if max_d <= 0:
            return []
        hashes = [encode_ctx_hash(ctx[cl - d : cl]) for d in range(1, max_d + 1)]
        placeholders = ",".join("?" for _ in hashes)
        sql = (
            f"SELECT source_id, depth, ctx_hash, ctx_csv, tok_id, weight, active, last_cut "
            f"FROM routes WHERE ctx_hash IN ({placeholders})"
        )
        if active_only:
            sql += " AND active = 1"
        sql += " ORDER BY depth ASC, source_id ASC, tok_id ASC"
        cur = self.conn.execute(sql, hashes)
        return [self._row_to_record(row) for row in cur.fetchall()]

    def fetch_all(self, active_only: bool = False) -> list[RouteRecord]:
        sql = "SELECT source_id, depth, ctx_hash, ctx_csv, tok_id, weight, active, last_cut FROM routes"
        if active_only:
            sql += " WHERE active = 1"
        sql += " ORDER BY source_id ASC, depth ASC, ctx_hash ASC, tok_id ASC"
        return [self._row_to_record(r) for r in self.conn.execute(sql).fetchall()]

    def fetch_top_salient(self, limit: int) -> list[RouteRecord]:
        sql = (
            "SELECT source_id, depth, ctx_hash, ctx_csv, tok_id, weight, active, last_cut "
            "FROM routes WHERE active = 1 AND weight != 0 "
            "ORDER BY last_cut DESC, ABS(weight) DESC, depth DESC LIMIT ?"
        )
        return [self._row_to_record(r) for r in self.conn.execute(sql, (int(limit),)).fetchall()]

    def organ_stats(self) -> dict[str, int]:
        rows = self.conn.execute("SELECT organ, COUNT(*) FROM organ_routes GROUP BY organ").fetchall()
        return {str(o): int(c) for o, c in rows}

    def organ_digest_sha256(self, organ: str) -> str:
        h = hashlib.sha256()
        rows = self.conn.execute(
            "SELECT route_key, weight FROM organ_routes WHERE organ=? ORDER BY route_key ASC",
            (str(organ),),
        ).fetchall()
        for k, w in rows:
            h.update(f"{k}:{w}\n".encode())
        return h.hexdigest()

    def checkpoint(self) -> int:
        self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        return self.db_path.stat().st_size if self.db_path.exists() else 0

    def stats(self) -> dict[str, object]:
        total = int(self.conn.execute("SELECT COUNT(*) FROM routes").fetchone()[0])
        active = int(self.conn.execute("SELECT COUNT(*) FROM routes WHERE active = 1").fetchone()[0])
        nonzero = int(
            self.conn.execute("SELECT COUNT(*) FROM routes WHERE active = 1 AND weight != 0").fetchone()[0]
        )
        sources = int(self.conn.execute("SELECT COUNT(DISTINCT source_id) FROM routes").fetchone()[0])
        size_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "backend": "sqlite-wal",
            "total_routes": total,
            "active_routes": active,
            "nonzero_routes": nonzero,
            "sources": sources,
            "max_routes": self.max_routes,
            "evicted_routes": self.total_evicted,
            "organ_routes": self.organ_stats(),
            "disk_bytes": size_bytes,
        }

    def digest_sha256(self) -> str:
        h = hashlib.sha256()
        for r in self.fetch_all(active_only=False):
            h.update(
                f"{r.source_id}:{r.depth}:{r.ctx_hash}:{format_csv(r.ctx_tokens)}:{r.tok_id}:{r.weight}:{int(r.active)}\n".encode()
            )
        return h.hexdigest()

    @staticmethod
    def _row_to_record(row: tuple) -> RouteRecord:
        sid, depth, ch, csv, tok, weight, active, last_cut = row
        toks = () if csv == "-" else tuple(int(x) for x in csv.split(","))
        return RouteRecord(
            source_id=int(sid),
            depth=int(depth),
            ctx_hash=int(ch),
            ctx_tokens=toks,
            tok_id=int(tok),
            weight=int(weight),
            active=(int(active) == 1),
            last_cut=int(last_cut),
        )

    def close(self) -> None:
        self.conn.close()


def open_ssd_store(
    ssd_path: str | Path,
    max_routes: Optional[int] = None,
    backend: str = "auto",
):
    """Open either the zero-omitting Ternary Branching Store (`.t3b`) or SQLite WAL store."""
    p = Path(ssd_path)
    chosen = backend
    if chosen == "auto":
        chosen = "t3b" if p.suffix.lower() in (".t3b", ".t3s", ".t3") else "sqlite"
    if chosen == "t3b":
        from aodnet.t3store import TernaryBranchStore

        return TernaryBranchStore(p, max_routes=max_routes)
    if chosen == "sqlite":
        return SsdRouteStore(p, max_routes=max_routes)
    raise ValueError(f"unknown SSD backend: {backend!r} (expected 'auto', 't3b', or 'sqlite')")


class TieredStreamEngine:
    """Coordinates Hot CPU `.dec` organ + Exact-Int GPU Slab + Cut-Indexed SSD Store (`.t3b` or `.sqlite`)."""

    def __init__(
        self,
        stream_bin: str | Path,
        ssd_path: str | Path,
        span: int = 4,
        hot_route_cap: int = 65_536,
        branch_cap: int = 32,
        policy: str = "homeostatic",
        cmd_prefix: str = "",
        ssd_route_cap: Optional[int] = None,
        ssd_backend: str = "auto",
    ) -> None:
        self.span = span
        self.hot_route_cap = hot_route_cap
        self.branch_cap = branch_cap
        self.policy = policy
        self.cmd_prefix = cmd_prefix
        self.daemon = StreamDaemonClient(stream_bin, cmd_prefix=cmd_prefix)
        self.daemon.configure(span, hot_route_cap, branch_cap, policy)
        self.ssd = open_ssd_store(ssd_path, max_routes=ssd_route_cap, backend=ssd_backend)
        self.gpu = GpuExactIntSlab(span)
        self.hydrated_from_ssd = 0
        self.ssd_flushes = 0
        self.voluntary_rests = 0
        self._hot_keys: set[tuple[int, int, int, int]] = set()
        self._partial_ram = int(self.ssd.stats()["active_routes"]) > 0

    def flush_to_ssd_and_gpu(self) -> dict[str, int]:
        """Persist every provenance-tagged source bank from hot CPU `.dec` to SSD and refresh GPU slab."""
        insp = self.daemon.inspect()
        cut = insp["receipt_cut"]
        all_records: list[RouteRecord] = []
        for sid, _active, _count in self.daemon.source_ids():
            all_records.extend(self.daemon.export_source_routes(sid, last_cut=cut))
        written = self.ssd.upsert_routes(all_records)
        self._hot_keys = {
            (r.source_id, r.depth, r.ctx_hash, r.tok_id) for r in all_records if r.active and r.weight != 0
        }
        self._partial_ram = len(self._hot_keys) < int(self.ssd.stats()["active_routes"])
        self.ssd.set_meta(
            {
                "span": self.span,
                "hot_route_cap": self.hot_route_cap,
                "branch_cap": self.branch_cap,
                "policy": self.policy,
                "last_cut": cut,
            }
        )
        # Refresh GPU slab from full SSD active + inactive state (covers both hot and cold routes!)
        gpu_loaded = self.gpu.load_records(self.ssd.fetch_all(active_only=False))
        self.ssd_flushes += 1
        return {
            "flushed_to_ssd": written,
            "evicted_from_ssd": self.ssd.last_evicted,
            "gpu_loaded": gpu_loaded,
            "cut": cut,
        }

    def flush_ttt_organ_to_ssd(self) -> dict[str, object]:
        """Persist the live Tic-Tac-Toe routed organ from unified `session.dec` into the same SSD store."""
        insp = self.daemon.ok("ttt_inspect")
        cut = insp[11] if len(insp) > 11 else 0
        pairs = self.daemon.export_ttt_routes()
        written = self.ssd.upsert_organ_routes("ttt", pairs, last_cut=cut)
        return {
            "organ": "ttt",
            "routes_persisted": written,
            "digest_sha256": self.ssd.organ_digest_sha256("ttt"),
        }

    def warm_from_ssd(self, max_hot_routes: Optional[int] = None) -> dict[str, int]:
        """Cold-restart warm-up: load full route set to GPU slab and top-salient routes to hot CPU `.dec`."""
        limit = self.hot_route_cap if max_hot_routes is None else min(max_hot_routes, self.hot_route_cap)
        all_recs = self.ssd.fetch_all(active_only=False)
        gpu_loaded = self.gpu.load_records(all_recs)
        hot_recs = self.ssd.fetch_top_salient(limit)
        missing = [
            r
            for r in hot_recs
            if (r.source_id, r.depth, r.ctx_hash, r.tok_id) not in self._hot_keys
        ]
        imp = self.daemon._scmd("import_route")
        cmds = [
            f"{imp} {r.source_id} {r.tok_id} {r.weight} {format_csv(r.ctx_tokens)}"
            for r in missing
        ]
        for i in range(0, len(cmds), 64):
            self.daemon.ok_batch(cmds[i : i + 64])
        for r in missing:
            self._hot_keys.add((r.source_id, r.depth, r.ctx_hash, r.tok_id))
        active_total = sum(1 for r in all_recs if r.active and r.weight != 0)
        self._partial_ram = len(self._hot_keys) < active_total
        self.hydrated_from_ssd += len(missing)
        return {"hot_loaded": len(missing), "gpu_loaded": gpu_loaded, "ssd_total": len(all_recs)}

    def predict_tiered(self, ctx: list[int], demand_hydrate: bool = True) -> tuple[PredResult, str]:
        """Predict on hot CPU `.dec`; on cold miss or partial-RAM depth gap, hydrate missing routes from SSD."""
        hot = self.daemon.predict(ctx)
        max_d = min(len(ctx), self.span)
        needs_ssd = demand_hydrate and (
            hot.chosen < 0 or (self._partial_ram and hot.matched_depths < max_d)
        )
        if not needs_ssd:
            return hot, ("cpu-ram-hot" if hot.chosen >= 0 else "grounded-refusal")
        cold_recs = self.ssd.query_context_routes(ctx, self.span, active_only=True)
        missing = [
            r
            for r in cold_recs
            if (r.source_id, r.depth, r.ctx_hash, r.tok_id) not in self._hot_keys
        ]
        if not missing:
            return hot, ("cpu-ram-hot" if hot.chosen >= 0 else "grounded-refusal")
        imp = self.daemon._scmd("import_route")
        cmds = [
            f"{imp} {r.source_id} {r.tok_id} {r.weight} {format_csv(r.ctx_tokens)}"
            for r in missing
        ]
        self.daemon.ok_batch(cmds)
        for r in missing:
            self._hot_keys.add((r.source_id, r.depth, r.ctx_hash, r.tok_id))
        self.hydrated_from_ssd += len(missing)
        hydrated = self.daemon.predict(ctx)
        return hydrated, "ssd-hydrated-to-cpu"

    def maybe_voluntary_rest(self, consolidate: bool = True) -> bool:
        rp = self.daemon.rest_probe()
        if rp[0] == 1:
            self.daemon.rest(consolidate=consolidate)
            self.voluntary_rests += 1
            return True
        return False

    def remove_source_all_tiers(self, source_id: int) -> None:
        self.daemon.remove_source(source_id)
        self.ssd.set_source_active(source_id, False)
        self.gpu.set_source_active(source_id, False)

    def restore_source_all_tiers(self, source_id: int) -> None:
        self.daemon.restore_source(source_id)
        self.ssd.set_source_active(source_id, True)
        self.gpu.set_source_active(source_id, True)

    def tier_stats(self) -> dict[str, object]:
        return {
            "hardware": detect_hardware(),
            "cpu_hot_organ": self.daemon.inspect(),
            "gpu_exact_slab": self.gpu.stats(),
            "ssd_cold_store": self.ssd.stats(),
            "ssd_flushes": self.ssd_flushes,
            "hydrated_from_ssd": self.hydrated_from_ssd,
            "voluntary_rests": self.voluntary_rests,
        }

    def close(self) -> None:
        self.daemon.close()
        self.ssd.close()
