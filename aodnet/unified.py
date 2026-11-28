"""Unified Pure-Wave AΩD-Net v5 Engine (`kernel/unified_daemon.dec` + GPU `int64` + `.t3b` v2).

Implements the strict AΩD `SELF` / `NOT-SELF` boundary:
- **SELF (`kernel/unified_daemon.dec`)**: one domain-agnostic compiled Pure-Wave `.dec`
  process handling port-indexed `B0` routes (preserving `A9` cancelling pairs), endogenous
  `B0 -> B1 -> B2` respooling (`Fold↑` + upward `Carriage`), surprise-driven `Exoshedding -> Expose↓`
  unspooling, `A7` dropout without erasure, `A11-A12` proprioceptive action-return tickets,
  and `A15-A16` mindfulness / homeostatic rest. Zero game or language rules live inside `SELF`.
- **GPU Slab (`GpuUnifiedSlab`)**: exact `int64` tensor/integer mirror scoring `B0` + `B1`/`B2`
  folds bit-for-bit identically to `SELF` (zero floats).
- **SSD Store (`TernaryBranchStore` `.t3b` v2)**: zero-omitting ternary radix trie for per-port
  `B0` routes plus certified `B1`/`B2` `FoldEntry` records and port availability flags.
- **NOT-SELF Adapters**: external sensor/actuator worlds (1D lag-return regulator, Hot Mary,
  Tic-Tac-Toe, Chess/Checkers pairwise bracket, kindergarten/rule books, optional search proxy).
"""

from __future__ import annotations

import os
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Optional

from aodnet.curriculum import DEFAULT_OFFLINE_SEARCH_FIXTURES
from aodnet.search_proxy import OfflineFixtureSearchProxy
from aodnet.t3store import FoldEntry, TernaryBranchStore
from aodnet.tiers import (
    RouteRecord,
    depth_weight_multiplier,
    detect_hardware,
    encode_ctx_hash,
    format_csv,
)

# Canonical external NOT-SELF sensor/actuator port IDs (SELF never interprets these IDs)
PORT_HOT_MARY = 10
PORT_TTT_BOARD = 20
PORT_CHESS_BOARD = 30
PORT_REGULATOR_1D = 40
PORT_BOOK_TEXT = 50
PORT_SEARCH_PROXY = 60
PORT_MISLEADING_ADVICE = 70

MAX_WINDOW = 32
FOLD_ID_BASE = 900_000

_WORD_RE = re.compile(r"[a-z0-9]+")


def compute_reos_price(
    rho_a: Fraction,
    rho_b: Fraction,
    r_a: int | Fraction,
    r_b: int | Fraction,
) -> Fraction:
    """Exact discrete General Mechanics REOS shadow price: lambda_a = -(rho_b - rho_a) / (R_b - R_a)."""
    dr = Fraction(r_b) - Fraction(r_a)
    if dr == 0:
        raise ValueError("REOS control variation requires distinct control values (r_a != r_b)")
    return -(Fraction(rho_b) - Fraction(rho_a)) / dr


@dataclass(frozen=True)
class UnifiedDecisionResult:
    chosen: int
    best_score: int
    second_score: int
    cand_count: int
    b0_score: int
    fold_score: int
    voting_folds: tuple[int, ...]


class ContactVocab:
    """Deterministic external word -> contact_id encoder for NOT-SELF text/search ports."""

    def __init__(self, base_id: int = 50_000, word_to_id: Optional[dict[str, int]] = None) -> None:
        self.base_id = int(base_id)
        self.word_to_id: dict[str, int] = dict(word_to_id) if word_to_id else {}
        self.id_to_word: dict[int, str] = {v: k for k, v in self.word_to_id.items()}
        self._next_id = max(self.id_to_word.keys(), default=self.base_id - 1) + 1

    def intern(self, word: str) -> int:
        w = word.lower()
        cid = self.word_to_id.get(w)
        if cid is None:
            cid = self._next_id
            self._next_id += 1
            self.word_to_id[w] = cid
            self.id_to_word[cid] = w
        return cid

    def encode_text(self, text: str) -> list[int]:
        return [self.intern(w) for w in _WORD_RE.findall(text.lower())]

    def decode_ids(self, ids: Iterable[int]) -> list[str]:
        return [self.id_to_word.get(int(i), f"#{i}") for i in ids]

    def to_meta(self) -> dict[str, object]:
        return {"base_id": self.base_id, "word_to_id": dict(self.word_to_id)}

    @classmethod
    def from_meta(cls, meta: dict[str, object]) -> "ContactVocab":
        base = int(meta.get("base_id", 50_000))
        raw = meta.get("word_to_id", {})
        mapping = {str(k): int(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
        return cls(base_id=base, word_to_id=mapping)


class UnifiedDaemonClient:
    """Line-framed stdio client for the compiled Pure-Wave `kernel/unified_daemon.dec` binary."""

    def __init__(
        self,
        binary: str | Path,
        arena_cap: int = 16_777_216,
        fuel: int = 20_000_000_000,
    ) -> None:
        self.binary = str(Path(binary).resolve())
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

    def __enter__(self) -> "UnifiedDaemonClient":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def raw(self, cmd: str) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"unified daemon exited before replying to {cmd!r}: {err}")
        return line.strip()

    def ok(self, cmd: str) -> list[int]:
        line = self.raw(cmd)
        if not line.startswith("OK"):
            raise RuntimeError(f"command {cmd!r} failed: {line}")
        rest = line[2:].strip()
        return [int(x) for x in rest.split()] if rest else []

    @staticmethod
    def _parse_inspect(vals: list[int]) -> dict[str, int]:
        if len(vals) != 26 or vals[0] != 1:
            raise ValueError(f"unexpected unified inspect payload: {vals}")
        return {
            "schema": vals[0],
            "span": vals[1],
            "route_cap": vals[2],
            "branch_cap": vals[3],
            "evict_mode": vals[4],
            "fold_enabled": vals[5],
            "cut": vals[6],
            "allocated_routes": vals[7],
            "accepted_inserts": vals[8],
            "refused_inserts": vals[9],
            "evictions": vals[10],
            "buckets": vals[11],
            "ports_total": vals[12],
            "ports_live": vals[13],
            "folds_total": vals[14],
            "folds_active": vals[15],
            "has_pending": vals[16],
            "balance": vals[17],
            "burden": vals[18],
            "hits": vals[19],
            "misses": vals[20],
            "refusals": vals[21],
            "rest_count": vals[22],
            "folds_created": vals[23],
            "folds_exposed": vals[24],
            "shedding_events": vals[25],
        }

    def configure(
        self,
        span: int = 4,
        route_cap: int = 262_144,
        branch_cap: int = 32,
        evict_mode: str = "refuse",
        fold_enabled: bool = True,
        fold_threshold: int = 2,
        closure_cap: int = 4,
    ) -> dict[str, int]:
        fe = 1 if fold_enabled else 0
        return self._parse_inspect(
            self.ok(f"configure {span} {route_cap} {branch_cap} {evict_mode} {fe} {fold_threshold} {closure_cap}")
        )

    def inspect(self) -> dict[str, int]:
        return self._parse_inspect(self.ok("inspect"))

    def metrics(self) -> dict[str, object]:
        """Return canonical AΩD Tesseract cell count, octal fractal coordinate span (octaves),
        contact fusion (`B0 -> B1`), and upward chain fusion (`B_r -> B_{r+1}`) metrics."""
        v = self.ok("metrics")
        if len(v) < 20 or v[0] != 1:
            raise ValueError(f"unexpected unified metrics payload: {v}")
        hlen = v[19]
        hist_vals = v[20 : 20 + hlen]
        max_addr = v[10]
        return {
            "schema": v[0],
            "b0_cells": v[1],
            "b0_buckets": v[2],
            "fused_cells_total": v[3],
            "fused_cells_active": v[4],
            "tesseract_total_cells": v[5],
            "q4_tesseract_units": v[6],
            "max_active_octave": v[7],
            "max_ever_octave": v[8],
            "occupied_octaves": v[9],
            "max_fractal_addr": max_addr,
            "octal_coord_span": f"00_8 -> {max_addr:02o}_8",
            "octal_digit_span": v[11],
            "contact_fusions_total": v[12],
            "contact_fusions_active": v[13],
            "contact_fusion_closures": v[14],
            "chain_fusions_total": v[15],
            "chain_fusions_active": v[16],
            "chain_fusion_closures": v[17],
            "chain_max_rung": v[18],
            "rung_histogram": {f"B{i}": hist_vals[i] for i in range(len(hist_vals))},
        }

    def sadar_window(self, width: int = 20) -> dict[str, object]:
        """Passive SADAR boundary window query returning exact rational field densities (zero floats).

        Reading `sadar_window` never mutates `SELF` state and preserves `.t3b` byte-identity.
        """
        v = self.ok(f"sadar_window {int(width)}")
        if len(v) != 12 or v[0] != 1:
            raise ValueError(f"unexpected unified sadar_window payload: {v}")
        obs = v[2]
        total_cells = v[3]
        route_cap = v[4]
        q4_cap = v[5]
        signed_flux = v[6]
        abs_transport = v[7]
        reclosures = v[8]
        shed_surplus = v[9]
        rho_cell = Fraction(total_cells, route_cap) if route_cap > 0 else Fraction(0)
        rho_q4 = Fraction(total_cells, q4_cap) if q4_cap > 0 else Fraction(0)
        rho_flux = Fraction(signed_flux, obs) if obs > 0 else Fraction(0)
        rho_trans = Fraction(abs_transport, obs) if obs > 0 else Fraction(0)
        rho_bip = Fraction(reclosures, obs) if obs > 0 else Fraction(0)
        rho_shed = Fraction(shed_surplus, obs) if obs > 0 else Fraction(0)
        return {
            "schema": v[0],
            "requested_width": v[1],
            "observed_steps": obs,
            "tesseract_total_cells": total_cells,
            "route_cap": route_cap,
            "q4_capacity": q4_cap,
            "signed_flux": signed_flux,
            "abs_transport": abs_transport,
            "reclosures": reclosures,
            "shed_surplus": shed_surplus,
            "max_octave": v[10],
            "span_cuts": v[11],
            "rho_cell": rho_cell,
            "rho_q4": rho_q4,
            "rho_flux": rho_flux,
            "rho_trans": rho_trans,
            "rho_bip": rho_bip,
            "rho_shed": rho_shed,
        }

    def sense(self, port_id: int, contact_id: int) -> list[int]:
        return self.ok(f"sense {int(port_id)} {int(contact_id)}")

    def sense_batch(self, port_id: int, contact_ids: Iterable[int]) -> list[int]:
        return self.ok(f"sense_batch {int(port_id)} {format_csv(contact_ids)}")

    def clear_window(self) -> list[int]:
        return self.ok("clear_window")

    def peek(self, admissible: Iterable[int] = ()) -> UnifiedDecisionResult:
        r = self.ok(f"peek {format_csv(admissible)}")
        nv = r[6]
        voters = tuple(r[7 : 7 + nv])
        return UnifiedDecisionResult(r[0], r[1], r[2], r[3], r[4], r[5], voters)

    def act_raw(self, admissible: Iterable[int] = (), fallback_first: bool = False) -> str:
        fb = 1 if fallback_first else 0
        return self.raw(f"act {format_csv(admissible)} {fb}")

    def act(self, admissible: Iterable[int] = (), fallback_first: bool = False) -> tuple[UnifiedDecisionResult, int]:
        fb = 1 if fallback_first else 0
        r = self.ok(f"act {format_csv(admissible)} {fb}")
        nv = r[7]
        voters = tuple(r[8 : 8 + nv])
        dec = UnifiedDecisionResult(r[0], r[2], r[3], r[4], r[5], r[6], voters)
        return dec, r[1]

    def return_raw(self, action_id: int, readout_y: int, outcome: int) -> str:
        return self.raw(f"return {int(action_id)} {int(readout_y)} {int(outcome)}")

    def return_action(self, action_id: int, readout_y: int, outcome: int) -> dict[str, int]:
        r = self.ok(f"return {int(action_id)} {int(readout_y)} {int(outcome)}")
        return {
            "prop_res": r[0],
            "cut": r[1],
            "allocated_routes": r[2],
            "folds_total": r[3],
            "balance": r[4],
            "burden": r[5],
            "folds_created": r[6],
            "folds_exposed": r[7],
            "shedding_events": r[8],
        }

    def fold_offer_raw(
        self,
        scale: int,
        action: int,
        carried_delta: int,
        force_admit: bool,
        inner_ports: Iterable[int],
        inner_contacts: Iterable[int],
    ) -> str:
        fa = 1 if force_admit else 0
        return self.raw(
            f"fold_offer {int(scale)} {int(action)} {int(carried_delta)} {fa} {format_csv(inner_ports)} {format_csv(inner_contacts)}"
        )

    def fold_offer(
        self,
        scale: int,
        action: int,
        carried_delta: int,
        force_admit: bool,
        inner_ports: Iterable[int],
        inner_contacts: Iterable[int],
    ) -> tuple[int, int]:
        fa = 1 if force_admit else 0
        r = self.ok(
            f"fold_offer {int(scale)} {int(action)} {int(carried_delta)} {fa} {format_csv(inner_ports)} {format_csv(inner_contacts)}"
        )
        return r[0], r[1]

    def expose_fold(self, fold_id: int, surprise_load: int) -> dict[str, int]:
        r = self.ok(f"expose_fold {int(fold_id)} {int(surprise_load)}")
        return {
            "cut": r[0],
            "fold_id": r[1],
            "closure_load": r[2],
            "closure_cost": r[3],
            "surplus": r[4],
            "inner_count": r[5],
        }

    def remove_fold(self, fold_id: int) -> list[int]:
        return self.ok(f"remove_fold {int(fold_id)}")

    def restore_fold(self, fold_id: int) -> list[int]:
        return self.ok(f"restore_fold {int(fold_id)}")

    def remove_port(self, port_id: int) -> list[int]:
        return self.ok(f"remove_port {int(port_id)}")

    def restore_port(self, port_id: int) -> list[int]:
        return self.ok(f"restore_port {int(port_id)}")

    def set_port_available(self, port_id: int, available: bool) -> list[int]:
        return self.ok(f"set_port_available {int(port_id)} {1 if available else 0}")

    def probe_port(self, port_id: int, admissible: Iterable[int] = ()) -> dict[str, int]:
        r = self.ok(f"probe_port {int(port_id)} {format_csv(admissible)}")
        return {
            "port_id": r[0],
            "actual_action": r[1],
            "actual_score": r[2],
            "removed_action": r[3],
            "removed_score": r[4],
            "restored_action": r[5],
            "score_changed": r[6],
            "choice_changed": r[7],
        }

    def probe_fold(self, fold_id: int, admissible: Iterable[int] = ()) -> dict[str, int]:
        r = self.ok(f"probe_fold {int(fold_id)} {format_csv(admissible)}")
        return {
            "fold_id": r[0],
            "scale": r[1],
            "actual_action": r[2],
            "actual_score": r[3],
            "removed_action": r[4],
            "removed_score": r[5],
            "restored_action": r[6],
            "score_changed": r[7],
            "choice_changed": r[8],
        }

    def operative_ports(self, admissible: Iterable[int] = ()) -> list[int]:
        return self.ok(f"operative_ports {format_csv(admissible)}")

    def rest_probe(self) -> dict[str, int]:
        r = self.ok("rest_probe")
        return {
            "want_rest": r[0],
            "balance": r[1],
            "burden": r[2],
            "win_streak": r[3],
            "loss_streak": r[4],
            "rest_count": r[5],
            "folds_created": r[6],
            "folds_exposed": r[7],
            "shedding_events": r[8],
            "no_delay_stable": r[9],
            "extra_delay_stable": r[10],
        }

    def rest(self, consolidate: bool = False) -> dict[str, int]:
        return self._parse_inspect(self.ok("rest_consolidate" if consolidate else "rest"))

    def port_ids(self) -> list[tuple[int, bool, bool, int]]:
        vals = self.ok("port_ids")
        out: list[tuple[int, bool, bool, int]] = []
        for i in range(0, len(vals), 4):
            out.append((vals[i], vals[i + 1] == 1, vals[i + 2] == 1, vals[i + 3]))
        return out

    def last_shed(self) -> dict[str, int]:
        r = self.ok("last_shed")
        return {
            "cut": r[0],
            "fold_id": r[1],
            "closure_load": r[2],
            "closure_cost": r[3],
            "surplus": r[4],
            "inner_count": r[5],
        }

    def import_route(self, port_id: int, ctx: Iterable[int], act_id: int, weight: int) -> list[int]:
        return self.ok(f"import_route {int(port_id)} {int(act_id)} {int(weight)} {format_csv(ctx)}")

    def import_fold(self, f: FoldEntry) -> tuple[int, int]:
        r = self.ok(
            f"import_fold {int(f.scale)} {int(f.inner_action)} {int(f.commit_cut)} {int(f.carried_r)} "
            f"{int(f.closures)} {1 if f.active else 0} {1 if f.removed else 0} {int(f.exposed_count)} "
            f"{format_csv(f.inner_ports)} {format_csv(f.inner_contacts)}"
        )
        return r[0], r[1]

    def import_homeo(self, cut: int, balance: int, burden: int, win_streak: int, loss_streak: int) -> list[int]:
        return self.ok(f"import_homeo {int(cut)} {int(balance)} {int(burden)} {int(win_streak)} {int(loss_streak)}")

    def export_all_routes(self, page_size: int = 256) -> tuple[list[RouteRecord], dict[int, bool], dict[int, bool]]:
        info = self.inspect()
        cut = info["cut"]
        records: list[RouteRecord] = []
        port_active: dict[int, bool] = {}
        port_avail: dict[int, bool] = {}
        for pid, active, avail, total in self.port_ids():
            port_active[pid] = active
            port_avail[pid] = avail
            offset = 0
            while offset < total:
                vals = self.ok(f"port_page {pid} {offset} {page_size}")
                cnt = vals[5]
                pos = 6
                for _ in range(cnt):
                    depth = vals[pos]
                    act_id = vals[pos + 1]
                    w = vals[pos + 2]
                    ctx = tuple(vals[pos + 3 : pos + 3 + depth])
                    pos += 3 + depth
                    records.append(
                        RouteRecord(
                            source_id=pid,
                            depth=depth,
                            ctx_hash=encode_ctx_hash(list(ctx)),
                            ctx_tokens=ctx,
                            tok_id=act_id,
                            weight=w,
                            active=active,
                            last_cut=cut,
                        )
                    )
                if cnt == 0:
                    break
                offset += cnt
        return records, port_active, port_avail

    def export_all_folds(self) -> list[FoldEntry]:
        n = self.inspect()["folds_total"]
        folds: list[FoldEntry] = []
        for idx in range(n):
            v = self.ok(f"fold_get {idx}")
            n_in = v[10]
            ips = tuple(v[11 : 11 + n_in])
            ics = tuple(v[11 + n_in : 11 + 2 * n_in])
            folds.append(
                FoldEntry(
                    fold_id=v[0],
                    scale=v[1],
                    inner_ports=ips,
                    inner_contacts=ics,
                    inner_action=v[2],
                    commit_cut=v[3],
                    lineage_hash=v[4],
                    carried_r=v[5],
                    closures=v[6],
                    active=(v[7] == 1),
                    removed=(v[8] == 1),
                    exposed_count=v[9],
                )
            )
        return folds

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        for pipe in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass


class GpuUnifiedSlab:
    """Exact `int64` parallel scoring slab mirroring `kernel/unified.dec` (zero IEEE-754 floats)."""

    def __init__(self) -> None:
        self.hw = detect_hardware()
        self._torch = None
        if self.hw["gpu_device"] in ("cuda", "mps"):
            try:
                import torch  # type: ignore[import-not-found]

                self._torch = torch
            except Exception:
                self._torch = None
        # Per-port B0 weights keyed by (ctx_hash, act_id) -> list[(port_id, weight)]
        self._by_ctx: dict[int, dict[int, list[tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
        self._port_active: dict[int, bool] = {}
        self._port_avail: dict[int, bool] = {}
        self._folds: list[FoldEntry] = []

    def load_snapshot(
        self,
        routes: Iterable[RouteRecord],
        port_active: dict[int, bool],
        port_avail: dict[int, bool],
        folds: Iterable[FoldEntry],
    ) -> None:
        self._by_ctx = defaultdict(lambda: defaultdict(list))
        self._port_active = dict(port_active)
        self._port_avail = dict(port_avail)
        for r in routes:
            if r.source_id not in self._port_active:
                self._port_active[r.source_id] = bool(r.active)
            if r.source_id not in self._port_avail:
                self._port_avail[r.source_id] = True
            self._by_ctx[r.ctx_hash][r.tok_id].append((r.source_id, int(r.weight)))
        self._folds = sorted(folds, key=lambda f: f.fold_id)

    def _is_port_live(self, port_id: int, exclude_port: int) -> bool:
        if port_id == exclude_port:
            return False
        return self._port_active.get(port_id, False) and self._port_avail.get(port_id, False)

    def decide(
        self,
        window: list[tuple[int, int]],
        admissible: Iterable[int],
        span: int,
        fold_enabled: bool,
        exclude_port: int = -1,
        exclude_fold: int = -1,
    ) -> UnifiedDecisionResult:
        ctx = [c for _p, c in window]
        cl = len(ctx)
        max_d = min(cl, span)
        active_depths: list[tuple[int, int]] = []  # (ctx_hash, depth)
        for d in range(1, max_d + 1):
            ch = encode_ctx_hash(ctx[cl - d : cl])
            if ch in self._by_ctx:
                active_depths.append((ch, d))

        win_pairs = set(window)
        active_folds: set[int] = set()
        if fold_enabled and self._folds:
            max_scale = max(f.scale for f in self._folds)
            for rung in range(1, max_scale + 1):
                for f in self._folds:
                    if f.scale != rung or not f.active or f.removed or f.fold_id == exclude_fold or not f.inner_contacts:
                        continue
                    ok = True
                    for p, c in zip(f.inner_ports, f.inner_contacts):
                        if c >= FOLD_ID_BASE:
                            if c not in active_folds:
                                ok = False
                                break
                        else:
                            if not (self._is_port_live(p, exclude_port) and (p, c) in win_pairs):
                                ok = False
                                break
                    if ok:
                        active_folds.add(f.fold_id)

        adm_list = [int(a) for a in admissible]
        if adm_list:
            cands = adm_list
        else:
            seen_c: set[int] = set()
            cands = []
            for ch, _d in active_depths:
                for act_id in self._by_ctx[ch].keys():
                    if act_id not in seen_c:
                        seen_c.add(act_id)
                        cands.append(act_id)
            for f in self._folds:
                if f.fold_id in active_folds and f.inner_action not in seen_c:
                    seen_c.add(f.inner_action)
                    cands.append(f.inner_action)

        if not cands:
            return UnifiedDecisionResult(-1, 0, 0, 0, 0, 0, ())

        # Vectorized int64 accumulation when GPU tensor backend is available (bit-identical to Python int)
        b0_scores: list[int] = []
        fold_scores: list[int] = []
        fold_voters: list[tuple[int, ...]] = []
        for act in cands:
            s0 = 0
            for ch, d in active_depths:
                mult = depth_weight_multiplier(d)
                entries = self._by_ctx[ch].get(act)
                if entries:
                    w_sum = sum(w for pid, w in entries if self._is_port_live(pid, exclude_port))
                    s0 += w_sum * mult
            sf = 0
            voters: list[int] = []
            for f in self._folds:
                if f.inner_action != act:
                    continue
                if f.fold_id in active_folds:
                    contrib = int(f.carried_r) * (int(f.scale) + 1)
                    sf += contrib
                    if contrib > 0:
                        voters.append(f.fold_id)
            b0_scores.append(s0)
            fold_scores.append(sf)
            fold_voters.append(tuple(voters))

        if self._torch is not None:
            dev = str(self.hw["gpu_device"])
            t_b0 = self._torch.tensor(b0_scores, dtype=self._torch.int64, device=dev)
            t_f = self._torch.tensor(fold_scores, dtype=self._torch.int64, device=dev)
            totals = (t_b0 + t_f).to("cpu").tolist()
        else:
            totals = [a + b for a, b in zip(b0_scores, fold_scores)]

        best_idx = 0
        best_score = totals[0]
        second_score = -999_999_999
        tied = False
        for i in range(1, len(totals)):
            tot = totals[i]
            if tot > best_score:
                second_score = best_score
                best_score = tot
                best_idx = i
                tied = False
            elif tot == best_score:
                second_score = tot
                tied = True
            elif tot > second_score:
                second_score = tot

        grounded = (best_score > 0) and (not tied)
        chosen = cands[best_idx] if grounded else -1
        sec = second_score if len(cands) > 1 else 0
        voters_out = fold_voters[best_idx] if grounded else ()
        return UnifiedDecisionResult(
            chosen=chosen,
            best_score=best_score,
            second_score=sec,
            cand_count=len(cands),
            b0_score=b0_scores[best_idx],
            fold_score=fold_scores[best_idx],
            voting_folds=voters_out,
        )


class UnifiedTieredEngine:
    """Three-tier AΩD-Net v5 Engine: Live Pure-Wave `.dec` CPU + Exact `int64` GPU + `.t3b` v2 SSD."""

    def __init__(
        self,
        binary: str | Path,
        ssd_path: str | Path,
        span: int = 4,
        route_cap: int = 262_144,
        branch_cap: int = 32,
        evict_mode: str = "refuse",
        fold_enabled: bool = True,
        fold_threshold: int = 2,
        closure_cap: int = 4,
        ssd_max_routes: Optional[int] = None,
        hydrate_on_start: bool = True,
    ) -> None:
        self.span = int(span)
        self.fold_enabled = bool(fold_enabled)
        self.cpu = UnifiedDaemonClient(binary)
        self.cpu.configure(
            span=self.span,
            route_cap=route_cap,
            branch_cap=branch_cap,
            evict_mode=evict_mode,
            fold_enabled=self.fold_enabled,
            fold_threshold=fold_threshold,
            closure_cap=closure_cap,
        )
        self.ssd = TernaryBranchStore(ssd_path, max_routes=ssd_max_routes)
        self.gpu = GpuUnifiedSlab()
        self.window: list[tuple[int, int]] = []
        self.demand_hydrations = 0
        vocab_meta = self.ssd.get_meta().get("vocab")
        self.vocab = ContactVocab.from_meta(vocab_meta) if isinstance(vocab_meta, dict) else ContactVocab()
        if hydrate_on_start and self.ssd.db_path.exists() and self.ssd.db_path.stat().st_size > 0:
            try:
                self.hydrate_all_from_ssd()
            except Exception:
                self.close()
                raise

    def __enter__(self) -> "UnifiedTieredEngine":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def sense(self, port_id: int, contact_id: int) -> None:
        self.cpu.sense(port_id, contact_id)
        self.window.append((int(port_id), int(contact_id)))
        if len(self.window) > MAX_WINDOW:
            self.window = self.window[-MAX_WINDOW:]

    def sense_batch(self, port_id: int, contact_ids: Iterable[int]) -> None:
        ids = [int(c) for c in contact_ids]
        if not ids:
            return
        self.cpu.sense_batch(port_id, ids)
        for c in ids:
            self.window.append((int(port_id), c))
        if len(self.window) > MAX_WINDOW:
            self.window = self.window[-MAX_WINDOW:]

    def sense_text(self, port_id: int, text: str) -> list[int]:
        ids = self.vocab.encode_text(text)
        self.sense_batch(port_id, ids)
        return ids

    def clear_window(self) -> None:
        self.cpu.clear_window()
        self.window.clear()

    def demand_hydrate_window(self) -> int:
        """Demand-hydrate matching B0 suffixes for `self.window` directly via `.t3b` mmap single-walk."""
        if not self.window:
            return 0
        ctx = [c for _p, c in self.window]
        recs = self.ssd.query_context_routes(ctx, self.span, active_only=False)
        n = 0
        for r in recs:
            self.cpu.import_route(r.source_id, r.ctx_tokens, r.tok_id, r.weight)
            if not r.active:
                self.cpu.remove_port(r.source_id)
            if not self.ssd.get_source_available(r.source_id):
                self.cpu.set_port_available(r.source_id, False)
            n += 1
        self.demand_hydrations += n
        return n

    def peek(self, admissible: Iterable[int] = ()) -> UnifiedDecisionResult:
        return self.cpu.peek(admissible)

    def act(self, admissible: Iterable[int] = (), fallback_first: bool = False) -> tuple[UnifiedDecisionResult, int]:
        return self.cpu.act(admissible, fallback_first=fallback_first)

    def return_action(self, action_id: int, readout_y: int, outcome: int) -> dict[str, int]:
        return self.cpu.return_action(action_id, readout_y, outcome)

    def metrics(self) -> dict[str, object]:
        return self.cpu.metrics()

    def sadar_window(self, width: int = 20) -> dict[str, object]:
        return self.cpu.sadar_window(width)

    def sync_to_ssd(self) -> dict[str, object]:
        routes, port_active, port_avail = self.cpu.export_all_routes()
        folds = self.cpu.export_all_folds()
        info = self.cpu.inspect()
        rp = self.cpu.rest_probe()
        self.ssd.upsert_routes(routes)
        for pid, act in sorted(port_active.items()):
            self.ssd.set_source_active(pid, act)
        for pid, av in sorted(port_avail.items()):
            self.ssd.set_source_available(pid, av)
        self.ssd.upsert_folds(folds)
        self.ssd.set_meta(
            {
                "vocab": self.vocab.to_meta(),
                "homeo": {
                    "cut": info["cut"],
                    "balance": rp["balance"],
                    "burden": rp["burden"],
                    "win_streak": rp["win_streak"],
                    "loss_streak": rp["loss_streak"],
                },
            }
        )
        self.gpu.load_snapshot(routes, port_active, port_avail, folds)
        return {
            "routes_synced": len(routes),
            "folds_synced": len(folds),
            "ssd_bytes": self.ssd.checkpoint(),
        }

    def refresh_gpu_from_cpu(self) -> None:
        routes, port_active, port_avail = self.cpu.export_all_routes()
        folds = self.cpu.export_all_folds()
        self.gpu.load_snapshot(routes, port_active, port_avail, folds)

    def hydrate_all_from_ssd(self) -> dict[str, int]:
        routes = self.ssd.fetch_all(active_only=False)
        folds = self.ssd.fetch_folds(active_only=False)
        port_active: dict[int, bool] = {}
        port_avail: dict[int, bool] = {}
        for r in routes:
            port_active[r.source_id] = bool(r.active)
            port_avail[r.source_id] = self.ssd.get_source_available(r.source_id)
            self.cpu.import_route(r.source_id, r.ctx_tokens, r.tok_id, r.weight)
        for pid, act in sorted(port_active.items()):
            if not act:
                self.cpu.remove_port(pid)
        for pid, av in sorted(port_avail.items()):
            if not av:
                self.cpu.set_port_available(pid, False)
        for f in sorted(folds, key=lambda x: x.fold_id):
            self.cpu.import_fold(f)
        homeo = self.ssd.get_meta().get("homeo")
        if isinstance(homeo, dict):
            self.cpu.import_homeo(
                int(homeo.get("cut", 0)),
                int(homeo.get("balance", 0)),
                int(homeo.get("burden", 0)),
                int(homeo.get("win_streak", 0)),
                int(homeo.get("loss_streak", 0)),
            )
        self.gpu.load_snapshot(routes, port_active, port_avail, folds)
        return {"routes_hydrated": len(routes), "folds_hydrated": len(folds)}

    def verify_gpu_parity(self, admissible: Iterable[int] = ()) -> UnifiedDecisionResult:
        self.refresh_gpu_from_cpu()
        cpu_dec = self.cpu.peek(admissible)
        gpu_dec = self.gpu.decide(self.window, admissible, self.span, self.fold_enabled)
        if cpu_dec != gpu_dec:
            raise AssertionError(f"CPU vs GPU int64 slab mismatch: cpu={cpu_dec} gpu={gpu_dec}")
        return cpu_dec

    def close(self) -> None:
        self.cpu.close()
        self.ssd.close()


# =============================================================================
# External NOT-SELF Worlds & Pairwise Bracket Actuator (Zero Logic Inside SELF)
# =============================================================================


class Regulator1DWorld:
    """1D physical lag-return plant (`pos` with -1 drift & cut-2 lagged observation).

    Motor actions: `admissible = [1, 2, 3]` -> `1: -1`, `2: 0`, `3: +2`.
    """

    ACTION_DELTA = {1: -1, 2: 0, 3: 2}

    def __init__(self, target: int = -1, lag: int = 2) -> None:
        self.pos = 0
        self.target = int(target)
        self.lag = int(lag)
        self.history: list[int] = [0]

    def _encode_state(self) -> list[int]:
        obs_idx = max(0, len(self.history) - 1 - self.lag)
        lagged_pos = self.history[obs_idx]
        clamped = max(-20, min(20, lagged_pos))
        # Pure integer observation contacts on PORT_REGULATOR_1D
        pos_contact = 4000 + (clamped + 20)
        err = lagged_pos - self.target
        err_sign = 0 if err < 0 else (2 if err > 0 else 1)
        return [pos_contact, 4100 + err_sign]

    def step(self, eng: UnifiedTieredEngine, neutral_feedback: bool = False) -> tuple[int, int, int]:
        eng.clear_window()
        eng.sense_batch(PORT_REGULATOR_1D, self._encode_state())
        dec, aid = eng.act([1, 2, 3], fallback_first=True)
        chosen = dec.chosen
        old_pos = self.pos
        # Drift -1 per cut + motor impulse
        self.pos = old_pos - 1 + self.ACTION_DELTA[chosen]
        self.history.append(self.pos)
        if neutral_feedback:
            outcome = 0
        else:
            old_dist = abs(old_pos - self.target)
            new_dist = abs(self.pos - self.target)
            if new_dist <= 1 and new_dist <= old_dist:
                outcome = 1
            elif new_dist < old_dist:
                outcome = 1
            else:
                outcome = -1
        eng.return_action(aid, chosen, outcome)
        return chosen, self.pos, outcome


class HotMaryWorld:
    """External 4-corner Hot Mary thermal panels with directional heat-gradient sensors."""

    # Each panel: (hot_corner, cool_corner, gradient_signature_contacts)
    TRAIN_PANELS: tuple[tuple[int, int, tuple[int, ...]], ...] = (
        (0, 3, (1010, 1020, 1103)),
        (1, 2, (1011, 1021, 1102)),
        (2, 1, (1012, 1022, 1101)),
        (3, 0, (1013, 1023, 1100)),
        (0, 3, (1030, 1040, 1103)),
        (1, 2, (1031, 1041, 1102)),
        (2, 1, (1032, 1042, 1101)),
        (3, 0, (1033, 1043, 1100)),
    )
    HELDOUT_PANELS: tuple[tuple[int, int, tuple[int, ...]], ...] = (
        (0, 3, (1050, 1060, 1103)),
        (1, 2, (1051, 1061, 1102)),
        (2, 1, (1052, 1062, 1101)),
        (3, 0, (1053, 1063, 1100)),
        (0, 3, (1070, 1080, 1103)),
        (3, 0, (1073, 1083, 1100)),
    )
    CORNER_ACTIONS = [100, 101, 102, 103]

    @classmethod
    def run_panel(
        cls,
        eng: UnifiedTieredEngine,
        panel: tuple[int, int, tuple[int, ...]],
        train: bool = True,
        guide_text: Optional[str] = None,
    ) -> bool:
        hot_c, cool_c, contacts = panel
        eng.clear_window()
        if guide_text:
            eng.sense_text(PORT_BOOK_TEXT, guide_text)
        eng.sense_batch(PORT_HOT_MARY, contacts)
        if train:
            # First try own choice; if it fails, demonstrate cool corner via constrained admissible=[cool]
            dec, aid = eng.act(cls.CORNER_ACTIONS, fallback_first=True)
            chosen_corner = dec.chosen - 100
            good = chosen_corner == cool_c
            eng.return_action(aid, dec.chosen, 1 if good else -1)
            if not good:
                eng.clear_window()
                if guide_text:
                    eng.sense_text(PORT_BOOK_TEXT, guide_text)
                eng.sense_batch(PORT_HOT_MARY, contacts)
                _, aid2 = eng.act([100 + cool_c], fallback_first=True)
                eng.return_action(aid2, 100 + cool_c, 1)
            return good
        dec = eng.peek(cls.CORNER_ACTIONS)
        return (dec.chosen - 100) == cool_c


class TicTacToeWorld:
    """External 3x3 Tic-Tac-Toe arena (`X = +1` is SELF, `O = -1` is external opponent)."""

    WIN_LINES: tuple[tuple[int, int, int], ...] = (
        (0, 1, 2),
        (3, 4, 5),
        (6, 7, 8),
        (0, 3, 6),
        (1, 4, 7),
        (2, 5, 8),
        (0, 4, 8),
        (2, 4, 6),
    )

    @classmethod
    def winner(cls, board: list[int]) -> int:
        for a, b, c in cls.WIN_LINES:
            s = board[a] + board[b] + board[c]
            if s == 3:
                return 1
            if s == -3:
                return -1
        return 0

    @classmethod
    def legal_moves(cls, board: list[int]) -> list[int]:
        return [i for i, v in enumerate(board) if v == 0]

    @classmethod
    def encode_board_contacts(cls, board: list[int]) -> list[int]:
        """Pure observational board-line sensor contacts on PORT_TTT_BOARD (no move answer leaked)."""
        # Encode full 9-cell ternary board state into compact base-3 contact + occupied cells
        code = 0
        for v in board:
            code = code * 3 + (v + 1)
        # Keep within contact space < 900000: 3^9 = 19,683 -> 20000 + code
        contacts = [20000 + code]
        return contacts

    @classmethod
    def opponent_move(cls, board: list[int], seed: int) -> int:
        legal = cls.legal_moves(board)
        # Deterministic tactical-light opponent: take immediate O win, else pick seeded legal square
        for m in legal:
            b2 = list(board)
            b2[m] = -1
            if cls.winner(b2) == -1:
                return m
        return legal[seed % len(legal)]

    @classmethod
    def expert_hint(cls, board: list[int]) -> int:
        legal = cls.legal_moves(board)
        for m in legal:
            b2 = list(board)
            b2[m] = 1
            if cls.winner(b2) == 1:
                return m
        for m in legal:
            b2 = list(board)
            b2[m] = -1
            if cls.winner(b2) == -1:
                return m
        for pref in (4, 0, 2, 6, 8, 1, 3, 5, 7):
            if pref in legal:
                return pref
        return legal[0]

    @classmethod
    def play_episode(
        cls,
        eng: UnifiedTieredEngine,
        seed: int,
        train: bool = True,
        guide_mode: str = "own",
    ) -> int:
        """Play one complete TTT game. Returns `+1` (X win), `0` (draw), `-1` (O win)."""
        board = [0] * 9
        trace: list[tuple[list[int], int]] = []
        turn = 0
        while True:
            legal = cls.legal_moves(board)
            if not legal:
                break
            contacts = cls.encode_board_contacts(board)
            eng.clear_window()
            eng.sense_batch(PORT_TTT_BOARD, contacts)
            if train and guide_mode == "tutor":
                target = cls.expert_hint(board)
                dec, aid = eng.act([target], fallback_first=True)
                move = dec.chosen
            else:
                dec, aid = eng.act(legal, fallback_first=True)
                move = dec.chosen
            board[move] = 1
            trace.append((contacts, move))
            w = cls.winner(board)
            if w == 1:
                eng.return_action(aid, move, 1 if train else 0)
                if train:
                    for c_prev, m_prev in trace[:-1]:
                        eng.clear_window()
                        eng.sense_batch(PORT_TTT_BOARD, c_prev)
                        _, aid_p = eng.act([m_prev], fallback_first=True)
                        eng.return_action(aid_p, m_prev, 1)
                return 1
            if not cls.legal_moves(board):
                eng.return_action(aid, move, 0)
                return 0
            opp = cls.opponent_move(board, seed + turn * 7)
            board[opp] = -1
            w2 = cls.winner(board)
            if w2 == -1:
                eng.return_action(aid, move, -1 if train else 0)
                if train:
                    # Corrective demonstration on the losing position
                    board[opp] = 0
                    board[move] = 0
                    hint = cls.expert_hint(board)
                    eng.clear_window()
                    eng.sense_batch(PORT_TTT_BOARD, contacts)
                    _, aid_c = eng.act([hint], fallback_first=True)
                    eng.return_action(aid_c, hint, 1)
                return -1
            # Non-terminal step closes the proprioceptive ticket neutrally so next move can act
            eng.return_action(aid, move, 0)
            turn += 1
        return 0


class PairwiseBracketActuator:
    """Universal 2-action (`admissible = [0, 1]`) knockout bracket for arbitrary move sets (Chess/Checkers).

    SELF only ever chooses `0` (candidate A) or `1` (candidate B). Zero chess/checkers rules in SELF.
    """

    @staticmethod
    def _pair_contacts(pos_bg: tuple[int, ...], feat_a: int, feat_b: int) -> list[int]:
        # 4 background board contacts + 1 compact pair-comparison affordance contact
        pair_aff = 35_000 + feat_a * 32 + feat_b
        return list(pos_bg) + [pair_aff]

    @classmethod
    def choose_move(
        cls,
        eng: UnifiedTieredEngine,
        pos_bg: tuple[int, ...],
        candidates: list[tuple[str, int]],
        text_cue: Optional[str] = None,
        search_cue: Optional[str] = None,
        misleading_cue: Optional[str] = None,
        train_best_idx: Optional[int] = None,
        mode: str = "own",
    ) -> tuple[str, int, bool]:
        """Run knockout pairwise tournament. Returns `(move_name, chosen_idx, all_grounded)`."""
        champ_idx = 0
        all_grounded = True
        for chall_idx in range(1, len(candidates)):
            _na, fa = candidates[champ_idx]
            _nb, fb = candidates[chall_idx]
            contacts = cls._pair_contacts(pos_bg, fa, fb)
            eng.clear_window()
            if text_cue:
                eng.sense_text(PORT_BOOK_TEXT, text_cue)
            if search_cue:
                eng.sense_text(PORT_SEARCH_PROXY, search_cue)
            if misleading_cue:
                eng.sense_text(PORT_MISLEADING_ADVICE, misleading_cue)
            eng.sense_batch(PORT_CHESS_BOARD, contacts)
            if train_best_idx is None:
                dec = eng.peek([0, 1])
                if dec.chosen < 0:
                    all_grounded = False
                    pick = 0
                else:
                    pick = dec.chosen
            else:
                want_pick = 0 if champ_idx == train_best_idx else (1 if chall_idx == train_best_idx else -1)
                if mode == "tutor" and want_pick in (0, 1):
                    dec, aid = eng.act([want_pick], fallback_first=True)
                    pick = dec.chosen
                    eng.return_action(aid, pick, 1)
                else:
                    dec, aid = eng.act([0, 1], fallback_first=True)
                    pick = dec.chosen
                    if want_pick in (0, 1):
                        outcome = 1 if pick == want_pick else -1
                        eng.return_action(aid, pick, outcome)
                        if mode == "both" and outcome == -1:
                            eng.clear_window()
                            if text_cue:
                                eng.sense_text(PORT_BOOK_TEXT, text_cue)
                            if search_cue:
                                eng.sense_text(PORT_SEARCH_PROXY, search_cue)
                            eng.sense_batch(PORT_CHESS_BOARD, contacts)
                            _, aid2 = eng.act([want_pick], fallback_first=True)
                            eng.return_action(aid2, want_pick, 1)
                    else:
                        eng.return_action(aid, pick, 0)
            if pick == 1:
                champ_idx = chall_idx
        return candidates[champ_idx][0], champ_idx, all_grounded


# =============================================================================
# Gate 4 Tactical Cross-Modal Benchmark (Held-Out Unseen Boards + Rules + Search)
# =============================================================================

# Move-class IDs (0..7) paired across unseen boards; SELF never sees what these IDs mean
FEAT_KNIGHT_LEAP = 1
FEAT_BISHOP_DIAG = 2
FEAT_ROOK_STRAIGHT = 3
FEAT_CHECKERS_JUMP = 4
FEAT_CHECKERS_STEP = 5
FEAT_CASTLE_KING = 6
FEAT_PAWN_EN_PASSANT = 7

TACTICAL_RULES: dict[str, tuple[str, int, int]] = {
    # 3 strictly symmetric rule pairs -> (plain English book sentence, winning_feat, distractor_feat)
    "knight_leap": ("in chess the knight jumps in an l shape over other pieces", FEAT_KNIGHT_LEAP, FEAT_BISHOP_DIAG),
    "bishop_diag": ("in chess the bishop moves diagonally across squares", FEAT_BISHOP_DIAG, FEAT_KNIGHT_LEAP),
    "rook_file": ("in chess the rook slides straight along open files", FEAT_ROOK_STRAIGHT, FEAT_CASTLE_KING),
    "castle_king": ("in chess protect the king behind castle shields", FEAT_CASTLE_KING, FEAT_ROOK_STRAIGHT),
    "checkers_jump": ("in checkers jump over an enemy piece to capture it", FEAT_CHECKERS_JUMP, FEAT_CHECKERS_STEP),
    "checkers_step": ("in checkers pieces advance forward smoothly on dark squares", FEAT_CHECKERS_STEP, FEAT_CHECKERS_JUMP),
}

SEARCH_TACTICAL_FIXTURES: dict[str, list[str]] = {
    **DEFAULT_OFFLINE_SEARCH_FIXTURES,
    "en passant": [
        "en passant lets a chess pawn capture an adjacent enemy pawn",
    ],
    "castling": [
        "castling in chess moves the king safely toward a rook",
    ],
}


def make_board_bg(board_id: int) -> tuple[int, int, int, int]:
    """Generate 4 distinct raw board-state background contacts per board (novel on held-out boards!)."""
    base = 30_000 + board_id * 17
    return (base, base + 3, base + 7, base + 11)


def create_tactical_search_proxy() -> OfflineFixtureSearchProxy:
    return OfflineFixtureSearchProxy(SEARCH_TACTICAL_FIXTURES)
