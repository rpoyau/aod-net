"""Zero-omitting Ternary Branching Store (`.t3b`) for SSD persistence of AΩD-Net routes.

Replaces heavy relational/B-tree storage with a native compressed 3-way ternary radix
trie (`-1t / 0t / +1t`) written in a single post-order binary pass and queried directly
via `mmap` (zero full-file load on demand-hydration, zero floats, zero wall clock):

- **Implicit zero omission:** any route whose weight is `0` is not stored (0 bytes).
- **Reversed-context prefix sharing:** language contexts `[..., t2, t1]` are indexed
  newest-token-first (`trits(t1) -> trits(t2) -> ...`), so depths `1..span` share a
  single ternary branch path and `query_context_routes(ctx, span)` retrieves all matching
  depths in ONE top-down trie walk directly over memory-mapped bytes.
- **3-bit branch mask + 2-bit packed radix edges:** only populated `-1t / 0t / +1t`
  children occupy bytes, and single-child chains collapse into packed 4-trits/byte edges.
- **Multi-organ & per-source provenance:** one `.t3b` file holds the provenance-tagged
  language stream trie alongside compact ternary game-organ tries (`ttt`, `marie`,
  `boards`), with deterministic cut-indexed `max_routes` eviction and O(1) source
  `active` toggles.
"""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

MAGIC_START = b"T3BS"
MAGIC_END = b"T3BE"
FORMAT_VERSION = 2

# Fixed trit widths per token / organ key (MSB-first base-3 digits 0,1,2 <-> -1t,0t,+1t):
# 13 trits = 3^13 = 1,594,323 > MAX_TOK_ID (1,000,000)
TOK_TRIT_WIDTH = 13
# 32 trits = 3^32 > 1.85e15 (covers all inline 1-GPR DecInt game route keys)
ORGAN_KEY_TRIT_WIDTH = 32
ORGAN_KEY_OFFSET = (3**ORGAN_KEY_TRIT_WIDTH) // 2

FLAG_CHILD_NEG = 0x01  # -1t (digit 0)
FLAG_CHILD_ZERO = 0x02  #  0t (digit 1)
FLAG_CHILD_POS = 0x04  # +1t (digit 2)
FLAG_HAS_EDGE = 0x08
FLAG_HAS_LEAF = 0x10

_CHILD_FLAGS = (FLAG_CHILD_NEG, FLAG_CHILD_ZERO, FLAG_CHILD_POS)


@dataclass(frozen=True)
class FoldEntry:
    """Certified higher-scale (`B1`/`B2`) respooled fold record persisted in `.t3b`."""

    fold_id: int
    scale: int
    inner_ports: tuple[int, ...]
    inner_contacts: tuple[int, ...]
    inner_action: int
    commit_cut: int
    lineage_hash: int
    carried_r: int
    closures: int
    active: bool
    removed: bool
    exposed_count: int


def encode_uvarint(val: int, out: bytearray) -> None:
    if val < 0:
        raise ValueError(f"uvarint requires non-negative int, got {val}")
    while val >= 0x80:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    out.append(val)


def decode_uvarint(buf: memoryview | bytes | mmap.mmap, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7


def encode_svarint(val: int, out: bytearray) -> None:
    zz = (val << 1) if val >= 0 else ((-val << 1) - 1)
    encode_uvarint(zz, out)


def decode_svarint(buf: memoryview | bytes | mmap.mmap, pos: int) -> tuple[int, int]:
    zz, pos = decode_uvarint(buf, pos)
    val = (zz >> 1) ^ -(zz & 1)
    return val, pos


def int_to_trits(val: int, width: int) -> tuple[int, ...]:
    """Encode `0 <= val < 3**width` into MSB-first trit indices `0 (-1t), 1 (0t), 2 (+1t)`."""
    if val < 0:
        raise ValueError(f"trit encoding requires non-negative value, got {val}")
    out = [0] * width
    rem = val
    for i in range(width - 1, -1, -1):
        rem, d = divmod(rem, 3)
        out[i] = d
    if rem != 0:
        raise ValueError(f"value {val} exceeds 3^{width}")
    return tuple(out)


def trits_to_int(trits: tuple[int, ...] | list[int]) -> int:
    val = 0
    for d in trits:
        val = val * 3 + d
    return val


def ctx_tokens_to_trits(ctx_tokens: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    """Encode context newest-token-first so depths `1..span` share one ternary trie path."""
    path: list[int] = []
    for tok in reversed(ctx_tokens):
        path.extend(int_to_trits(int(tok), TOK_TRIT_WIDTH))
    return tuple(path)


def trits_to_ctx_tokens(trits: list[int]) -> tuple[int, ...]:
    if len(trits) % TOK_TRIT_WIDTH != 0:
        raise ValueError(f"malformed context trit length {len(trits)}")
    rev: list[int] = []
    for i in range(0, len(trits), TOK_TRIT_WIDTH):
        rev.append(trits_to_int(trits[i : i + TOK_TRIT_WIDTH]))
    rev.reverse()
    return tuple(rev)


def organ_key_to_trits(key: int) -> tuple[int, ...]:
    return int_to_trits(int(key) + ORGAN_KEY_OFFSET, ORGAN_KEY_TRIT_WIDTH)


def trits_to_organ_key(trits: list[int]) -> int:
    return trits_to_int(trits) - ORGAN_KEY_OFFSET


def pack_trits_2bit(trits: tuple[int, ...] | list[int]) -> bytes:
    """Pack trit digits `{0, 1, 2}` into 2 bits/trit (4 trits per byte)."""
    n = len(trits)
    if n == 0:
        return b""
    out = bytearray((n + 3) // 4)
    for i, d in enumerate(trits):
        out[i >> 2] |= (d & 0x03) << ((i & 3) * 2)
    return bytes(out)


def unpack_trits_2bit(buf: memoryview | bytes | mmap.mmap, pos: int, n_trits: int) -> tuple[list[int], int]:
    n_bytes = (n_trits + 3) // 4
    out = [0] * n_trits
    for i in range(n_trits):
        b = buf[pos + (i >> 2)]
        out[i] = (b >> ((i & 3) * 2)) & 0x03
    return out, pos + n_bytes


class _TrieNode:
    __slots__ = ("edge", "children", "leaf")

    def __init__(self, edge: tuple[int, ...] = ()) -> None:
        self.edge: tuple[int, ...] = edge
        self.children: list[Optional[_TrieNode]] = [None, None, None]
        self.leaf: object = None


def _trie_insert(root: _TrieNode, path: tuple[int, ...], leaf_val: object) -> None:
    node = root
    idx = 0
    n = len(path)
    while idx < n:
        d = path[idx]
        child = node.children[d]
        if child is None:
            new_node = _TrieNode(path[idx + 1 :])
            new_node.leaf = leaf_val
            node.children[d] = new_node
            return
        idx += 1
        edge = child.edge
        elen = len(edge)
        # Find longest common prefix with child.edge
        match = 0
        rem = n - idx
        lim = elen if elen < rem else rem
        while match < lim and edge[match] == path[idx + match]:
            match += 1
        if match == elen:
            idx += match
            node = child
            continue
        # Split compressed edge at `match`
        split = _TrieNode(edge[:match])
        node.children[d] = split
        old_branch_d = edge[match]
        child.edge = edge[match + 1 :]
        split.children[old_branch_d] = child
        idx += match
        if idx == n:
            split.leaf = leaf_val
            return
        new_branch_d = path[idx]
        new_leaf = _TrieNode(path[idx + 1 :])
        new_leaf.leaf = leaf_val
        split.children[new_branch_d] = new_leaf
        return
    node.leaf = leaf_val


def _serialize_trie(
    root: Optional[_TrieNode],
    out: bytearray,
    encode_leaf_fn,
) -> int:
    """Serialize trie post-order into `out`, returning byte offset of `root` (or 0 if empty)."""
    if root is None:
        return 0
    if root.leaf is None and root.children[0] is None and root.children[1] is None and root.children[2] is None:
        return 0

    def emit(node: _TrieNode) -> int:
        child_offs: list[tuple[int, int]] = []
        mask = 0
        for d in range(3):
            ch = node.children[d]
            if ch is not None:
                c_off = emit(ch)
                mask |= _CHILD_FLAGS[d]
                child_offs.append((d, c_off))
        my_off = len(out)
        flags = mask
        if node.edge:
            flags |= FLAG_HAS_EDGE
        if node.leaf is not None:
            flags |= FLAG_HAS_LEAF
        out.append(flags)
        if node.edge:
            encode_uvarint(len(node.edge), out)
            out.extend(pack_trits_2bit(node.edge))
        if node.leaf is not None:
            encode_leaf_fn(node.leaf, out)
        for _d, c_off in child_offs:
            encode_uvarint(my_off - c_off, out)
        return my_off

    return emit(root)


def _read_node_header(
    buf: memoryview | bytes | mmap.mmap,
    off: int,
    decode_leaf_fn,
) -> tuple[int, list[int], object, tuple[int, int, int]]:
    """Decode node at `off` -> `(flags, edge_trits, leaf_or_None, (off_neg, off_zero, off_pos))`."""
    pos = off
    flags = buf[pos]
    pos += 1
    edge: list[int] = []
    if flags & FLAG_HAS_EDGE:
        elen, pos = decode_uvarint(buf, pos)
        edge, pos = unpack_trits_2bit(buf, pos, elen)
    leaf = None
    if flags & FLAG_HAS_LEAF:
        leaf, pos = decode_leaf_fn(buf, pos)
    c_offs = [0, 0, 0]
    for d in range(3):
        if flags & _CHILD_FLAGS[d]:
            rel, pos = decode_uvarint(buf, pos)
            c_offs[d] = off - rel
    return flags, edge, leaf, (c_offs[0], c_offs[1], c_offs[2])


def _walk_stream_prefix_mmap(
    buf: memoryview | bytes | mmap.mmap,
    root_off: int,
    query_trits: tuple[int, ...],
    max_cut: int,
    source_active: dict[int, bool],
    active_only: bool,
    make_record_fn,
) -> list:
    """Single top-down mmap walk along `query_trits`, emitting matching leaves at every depth boundary."""
    if root_off == 0 or not query_trits:
        return []

    def decode_stream_leaf(b, p):
        cnt, p = decode_uvarint(b, p)
        items = []
        for _ in range(cnt):
            sid, p = decode_uvarint(b, p)
            tok, p = decode_uvarint(b, p)
            w, p = decode_svarint(b, p)
            cd, p = decode_uvarint(b, p)
            items.append((sid, tok, w, max_cut - cd))
        return items, p

    results = []
    off = root_off
    qlen = len(query_trits)
    qpos = 0
    acc_trits: list[int] = []
    while True:
        _flags, edge, leaf, children = _read_node_header(buf, off, decode_stream_leaf)
        if edge:
            elen = len(edge)
            if qpos + elen > qlen:
                break
            matched = True
            for i in range(elen):
                if edge[i] != query_trits[qpos + i]:
                    matched = False
                    break
            if not matched:
                break
            acc_trits.extend(edge)
            qpos += elen
        if leaf is not None and qpos > 0 and (qpos % TOK_TRIT_WIDTH == 0):
            ctx_toks = trits_to_ctx_tokens(acc_trits)
            for sid, tok, w, lcut in leaf:
                act = source_active.get(sid, True)
                if active_only and not act:
                    continue
                results.append(make_record_fn(sid, ctx_toks, tok, w, act, lcut))
        if qpos >= qlen:
            break
        d = query_trits[qpos]
        next_off = children[d]
        if next_off == 0:
            break
        acc_trits.append(d)
        qpos += 1
        off = next_off
    return results


def _iter_all_stream_mmap(
    buf: memoryview | bytes | mmap.mmap,
    root_off: int,
    max_cut: int,
    source_active: dict[int, bool],
    active_only: bool,
    make_record_fn,
) -> list:
    if root_off == 0:
        return []

    def decode_stream_leaf(b, p):
        cnt, p = decode_uvarint(b, p)
        items = []
        for _ in range(cnt):
            sid, p = decode_uvarint(b, p)
            tok, p = decode_uvarint(b, p)
            w, p = decode_svarint(b, p)
            cd, p = decode_uvarint(b, p)
            items.append((sid, tok, w, max_cut - cd))
        return items, p

    results = []
    stack: list[tuple[int, list[int]]] = [(root_off, [])]
    while stack:
        off, prefix = stack.pop()
        _flags, edge, leaf, children = _read_node_header(buf, off, decode_stream_leaf)
        cur = prefix + edge if edge else prefix
        if leaf is not None and cur:
            ctx_toks = trits_to_ctx_tokens(cur)
            for sid, tok, w, lcut in leaf:
                act = source_active.get(sid, True)
                if active_only and not act:
                    continue
                results.append(make_record_fn(sid, ctx_toks, tok, w, act, lcut))
        for d in (2, 1, 0):
            if children[d] != 0:
                stack.append((children[d], cur + [d]))
    results.sort(key=lambda r: (r.source_id, r.depth, r.ctx_hash, r.tok_id))
    return results


def _iter_all_organ_mmap(
    buf: memoryview | bytes | mmap.mmap,
    root_off: int,
    max_cut: int,
) -> list[tuple[int, int, int]]:
    if root_off == 0:
        return []

    def decode_organ_leaf(b, p):
        w, p = decode_svarint(b, p)
        cd, p = decode_uvarint(b, p)
        return (w, max_cut - cd), p

    results: list[tuple[int, int, int]] = []
    stack: list[tuple[int, list[int]]] = [(root_off, [])]
    while stack:
        off, prefix = stack.pop()
        _flags, edge, leaf, children = _read_node_header(buf, off, decode_organ_leaf)
        cur = prefix + edge if edge else prefix
        if leaf is not None and len(cur) == ORGAN_KEY_TRIT_WIDTH:
            w, lcut = leaf
            results.append((trits_to_organ_key(cur), w, lcut))
        for d in (2, 1, 0):
            if children[d] != 0:
                stack.append((children[d], cur + [d]))
    results.sort(key=lambda x: x[0])
    return results


@dataclass
class _HeaderInfo:
    max_cut: int
    max_routes: int
    stream_root_off: int
    stream_route_count: int
    evicted_routes: int
    source_active: dict[int, bool]
    source_available: dict[int, bool]
    organ_roots: dict[str, tuple[int, int]]  # organ -> (root_off, count)
    folds: list[FoldEntry]
    meta: dict[str, object]


class TernaryBranchStore:
    """Zero-omitting, mmap-queried Ternary Branching Store (`.t3b`) for SSD persistence.

    Drop-in compatible with `SsdRouteStore`'s API (`upsert_routes`, `set_source_active`,
    `query_context_routes`, `fetch_all`, `fetch_top_salient`, `set_meta`, `get_meta`,
    `upsert_organ_routes`, `organ_stats`, `organ_digest_sha256`, `stats`, `digest_sha256`,
    `close`), storing zero-omitted balanced-ternary radix tries instead of SQLite B-trees,
    plus v2 hierarchical `FoldEntry` (`B1`/`B2`) records and per-port availability flags.
    """

    def __init__(self, path: str | Path, max_routes: Optional[int] = None) -> None:
        self.db_path = Path(path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_routes = max_routes
        self._fp = None
        self._mm: Optional[mmap.mmap] = None
        self._header = _HeaderInfo(
            max_cut=0,
            max_routes=0 if max_routes is None else int(max_routes),
            stream_root_off=0,
            stream_route_count=0,
            evicted_routes=0,
            source_active={},
            source_available={},
            organ_roots={},
            folds=[],
            meta={},
        )
        self.last_evicted = 0
        self.total_evicted = 0
        # Lazily hydrated write cache; read queries (`query_context_routes`, `stats`, etc.)
        # run straight on the memory-mapped `.t3b` bytes without loading the full store!
        self._stream_cache: Optional[dict[tuple[int, tuple[int, ...], int], tuple[int, int]]] = None
        self._organ_cache: Optional[dict[str, dict[int, tuple[int, int]]]] = None
        if self.db_path.exists() and self.db_path.stat().st_size > 0:
            self._open_mmap()
            if max_routes is not None:
                self._header.max_routes = int(max_routes)
            self.total_evicted = self._header.evicted_routes

    def _close_mmap(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def _open_mmap(self) -> None:
        self._close_mmap()
        size = self.db_path.stat().st_size
        if size < 24:
            raise ValueError(f"corrupt .t3b store (too small: {size} bytes)")
        self._fp = self.db_path.open("rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        if self._mm[:4] != MAGIC_START:
            raise ValueError("invalid .t3b magic header")
        header_off, magic_end, stored_crc = struct.unpack_from("<Q4sI", self._mm, size - 16)
        if magic_end != MAGIC_END:
            raise ValueError("invalid .t3b footer magic")
        calc_crc = zlib.crc32(self._mm[header_off : size - 16]) & 0xFFFFFFFF
        if calc_crc != stored_crc:
            raise ValueError("corrupt .t3b header checksum")
        pos = header_off
        ver, _flags, max_cut, max_routes, s_root, s_cnt, evicted = struct.unpack_from("<HHQQQQQ", self._mm, pos)
        if ver not in (1, FORMAT_VERSION):
            raise ValueError(f"unsupported .t3b version {ver}")
        pos += struct.calcsize("<HHQQQQQ")
        n_src, pos = decode_uvarint(self._mm, pos)
        source_active: dict[int, bool] = {}
        for _ in range(n_src):
            sid, pos = decode_uvarint(self._mm, pos)
            act = self._mm[pos] == 1
            pos += 1
            source_active[sid] = act
        n_org, pos = decode_uvarint(self._mm, pos)
        organ_roots: dict[str, tuple[int, int]] = {}
        for _ in range(n_org):
            nlen, pos = decode_uvarint(self._mm, pos)
            name = bytes(self._mm[pos : pos + nlen]).decode("utf-8")
            pos += nlen
            r_off, r_cnt = struct.unpack_from("<QQ", self._mm, pos)
            pos += 16
            organ_roots[name] = (r_off, r_cnt)
        mlen, pos = decode_uvarint(self._mm, pos)
        meta = json.loads(bytes(self._mm[pos : pos + mlen]).decode("utf-8")) if mlen > 0 else {}
        pos += mlen
        source_available: dict[int, bool] = {}
        folds: list[FoldEntry] = []
        if ver >= 2 and pos < size - 16:
            n_avail, pos = decode_uvarint(self._mm, pos)
            for _ in range(n_avail):
                sid, pos = decode_uvarint(self._mm, pos)
                av = self._mm[pos] == 1
                pos += 1
                source_available[sid] = av
            n_folds, pos = decode_uvarint(self._mm, pos)
            for _ in range(n_folds):
                fid, pos = decode_uvarint(self._mm, pos)
                sc, pos = decode_uvarint(self._mm, pos)
                iact, pos = decode_uvarint(self._mm, pos)
                ccut, pos = decode_uvarint(self._mm, pos)
                lhash, pos = decode_uvarint(self._mm, pos)
                cr, pos = decode_svarint(self._mm, pos)
                cl, pos = decode_uvarint(self._mm, pos)
                fb = self._mm[pos]
                pos += 1
                ec, pos = decode_uvarint(self._mm, pos)
                n_in, pos = decode_uvarint(self._mm, pos)
                ips = []
                for _ in range(n_in):
                    pv, pos = decode_uvarint(self._mm, pos)
                    ips.append(pv)
                ics = []
                for _ in range(n_in):
                    cv, pos = decode_uvarint(self._mm, pos)
                    ics.append(cv)
                folds.append(
                    FoldEntry(
                        fold_id=fid,
                        scale=sc,
                        inner_ports=tuple(ips),
                        inner_contacts=tuple(ics),
                        inner_action=iact,
                        commit_cut=ccut,
                        lineage_hash=lhash,
                        carried_r=cr,
                        closures=cl,
                        active=bool(fb & 0x01),
                        removed=bool(fb & 0x02),
                        exposed_count=ec,
                    )
                )
        self._header = _HeaderInfo(
            max_cut=max_cut,
            max_routes=max_routes,
            stream_root_off=s_root,
            stream_route_count=s_cnt,
            evicted_routes=evicted,
            source_active=source_active,
            source_available=source_available,
            organ_roots=organ_roots,
            folds=folds,
            meta=meta,
        )

    def _ensure_caches(self) -> None:
        if self._stream_cache is not None and self._organ_cache is not None:
            return
        sc: dict[tuple[int, tuple[int, ...], int], tuple[int, int]] = {}
        oc: dict[str, dict[int, tuple[int, int]]] = {}
        if self._mm is not None:
            if self._header.stream_root_off:
                from aodnet.tiers import RouteRecord, encode_ctx_hash

                def _mk(sid, ctx_toks, tok, w, act, lcut):
                    return RouteRecord(sid, len(ctx_toks), encode_ctx_hash(list(ctx_toks)), ctx_toks, tok, w, act, lcut)

                for r in _iter_all_stream_mmap(
                    self._mm,
                    self._header.stream_root_off,
                    self._header.max_cut,
                    self._header.source_active,
                    False,
                    _mk,
                ):
                    if r.weight != 0:
                        sc[(r.source_id, r.ctx_tokens, r.tok_id)] = (r.weight, r.last_cut)
            for org_name, (r_off, _cnt) in self._header.organ_roots.items():
                om: dict[int, tuple[int, int]] = {}
                for k, w, lcut in _iter_all_organ_mmap(self._mm, r_off, self._header.max_cut):
                    if w != 0:
                        om[k] = (w, lcut)
                oc[org_name] = om
        self._stream_cache = sc
        self._organ_cache = oc

    def _commit(self) -> None:
        self._ensure_caches()
        assert self._stream_cache is not None and self._organ_cache is not None

        # Enforce deterministic cut-indexed max_routes cap on language stream routes
        cap = self.max_routes if self.max_routes is not None else (self._header.max_routes or None)
        evicted_now = 0
        if cap is not None and len(self._stream_cache) > cap:
            ranked = sorted(
                self._stream_cache.items(),
                key=lambda kv: (
                    1 if self._header.source_active.get(kv[0][0], True) else 0,
                    kv[1][1],  # last_cut ASC (oldest evicted first)
                    abs(kv[1][0]),  # |weight| ASC
                    len(kv[0][1]),  # depth ASC
                    kv[0][0],
                    kv[0][1],
                    kv[0][2],
                ),
            )
            drop_n = len(self._stream_cache) - cap
            for key, _val in ranked[:drop_n]:
                del self._stream_cache[key]
            evicted_now = drop_n
        self.last_evicted = evicted_now
        self.total_evicted += evicted_now

        max_cut = self._header.max_cut
        for _w, lcut in self._stream_cache.values():
            if lcut > max_cut:
                max_cut = lcut
        for om in self._organ_cache.values():
            for _w, lcut in om.values():
                if lcut > max_cut:
                    max_cut = lcut

        out = bytearray()
        out.extend(MAGIC_START)
        out.extend(struct.pack("<HH", FORMAT_VERSION, 0))

        # Build compressed ternary radix trie for language stream routes (grouping by ctx_tokens)
        by_ctx: dict[tuple[int, ...], list[tuple[int, int, int, int]]] = {}
        for (sid, ctx_toks, tok), (w, lcut) in self._stream_cache.items():
            if w == 0:
                continue  # Implicit zero omission!
            by_ctx.setdefault(ctx_toks, []).append((sid, tok, w, lcut))

        stream_root = _TrieNode() if by_ctx else None
        if stream_root is not None:
            for ctx_toks, entries in sorted(by_ctx.items()):
                entries.sort(key=lambda e: (e[0], e[1]))
                _trie_insert(stream_root, ctx_tokens_to_trits(ctx_toks), entries)

        def encode_stream_leaf(entries, buf: bytearray) -> None:
            encode_uvarint(len(entries), buf)
            for sid, tok, w, lcut in entries:
                encode_uvarint(sid, buf)
                encode_uvarint(tok, buf)
                encode_svarint(w, buf)
                encode_uvarint(max_cut - lcut, buf)

        stream_root_off = _serialize_trie(stream_root, out, encode_stream_leaf)

        # Build compressed ternary radix tries for each game organ (zero-omitted!)
        organ_roots: dict[str, tuple[int, int]] = {}

        def encode_organ_leaf(val, buf: bytearray) -> None:
            w, lcut = val
            encode_svarint(w, buf)
            encode_uvarint(max_cut - lcut, buf)

        for org_name in sorted(self._organ_cache.keys()):
            om = self._organ_cache[org_name]
            nz_items = [(k, v) for k, v in om.items() if v[0] != 0]
            if not nz_items:
                continue
            oroot = _TrieNode()
            for k, val in sorted(nz_items):
                _trie_insert(oroot, organ_key_to_trits(k), val)
            r_off = _serialize_trie(oroot, out, encode_organ_leaf)
            organ_roots[org_name] = (r_off, len(nz_items))

        # Write header + CRC32 + 16-byte footer atomically
        header_off = len(out)
        stream_count = sum(len(v) for v in by_ctx.values())
        out.extend(
            struct.pack(
                "<HHQQQQQ",
                FORMAT_VERSION,
                0,
                max_cut,
                0 if cap is None else int(cap),
                stream_root_off,
                stream_count,
                self.total_evicted,
            )
        )
        src_items = sorted(self._header.source_active.items())
        encode_uvarint(len(src_items), out)
        for sid, act in src_items:
            encode_uvarint(sid, out)
            out.append(1 if act else 0)
        encode_uvarint(len(organ_roots), out)
        for org_name, (r_off, r_cnt) in sorted(organ_roots.items()):
            nb = org_name.encode("utf-8")
            encode_uvarint(len(nb), out)
            out.extend(nb)
            out.extend(struct.pack("<QQ", r_off, r_cnt))
        meta_bytes = json.dumps(self._header.meta, sort_keys=True).encode("utf-8") if self._header.meta else b""
        encode_uvarint(len(meta_bytes), out)
        out.extend(meta_bytes)
        avail_items = sorted(self._header.source_available.items())
        encode_uvarint(len(avail_items), out)
        for sid, av in avail_items:
            encode_uvarint(sid, out)
            out.append(1 if av else 0)
        folds_sorted = sorted(self._header.folds, key=lambda f: f.fold_id)
        encode_uvarint(len(folds_sorted), out)
        for f in folds_sorted:
            encode_uvarint(int(f.fold_id), out)
            encode_uvarint(int(f.scale), out)
            encode_uvarint(int(f.inner_action), out)
            encode_uvarint(max(0, int(f.commit_cut)), out)
            encode_uvarint(max(0, int(f.lineage_hash)), out)
            encode_svarint(int(f.carried_r), out)
            encode_uvarint(max(0, int(f.closures)), out)
            fb = (0x01 if f.active else 0) | (0x02 if f.removed else 0)
            out.append(fb)
            encode_uvarint(max(0, int(f.exposed_count)), out)
            encode_uvarint(len(f.inner_contacts), out)
            for pv in f.inner_ports:
                encode_uvarint(max(0, int(pv)), out)
            for cv in f.inner_contacts:
                encode_uvarint(max(0, int(cv)), out)
        crc = zlib.crc32(memoryview(out)[header_off:]) & 0xFFFFFFFF
        out.extend(struct.pack("<Q4sI", header_off, MAGIC_END, crc))

        # Atomic replace so SSD file is never half-written
        tmp_path = self.db_path.with_suffix(self.db_path.suffix + ".tmp")
        tmp_path.write_bytes(out)
        self._close_mmap()
        os.replace(tmp_path, self.db_path)
        self._open_mmap()

    def set_meta(self, mapping: dict[str, object]) -> None:
        self._header.meta.update(mapping)
        self._commit()

    def get_meta(self) -> dict[str, object]:
        return dict(self._header.meta)

    def upsert_routes(self, records: Iterable) -> int:
        self._ensure_caches()
        assert self._stream_cache is not None
        n = 0
        for r in records:
            self._header.source_active[r.source_id] = bool(r.active)
            key = (int(r.source_id), tuple(int(x) for x in r.ctx_tokens), int(r.tok_id))
            if int(r.weight) == 0:
                # Zero-weight route omitted cleanly (0 bytes on SSD!)
                self._stream_cache.pop(key, None)
            else:
                self._stream_cache[key] = (int(r.weight), int(r.last_cut))
            n += 1
        self._commit()
        return n

    def upsert_organ_routes(self, organ: str, pairs: Iterable[tuple[int, int]], last_cut: int) -> int:
        self._ensure_caches()
        assert self._organ_cache is not None
        om = self._organ_cache.setdefault(str(organ), {})
        n = 0
        for rk, w in pairs:
            if int(w) == 0:
                om.pop(int(rk), None)
            else:
                om[int(rk)] = (int(w), int(last_cut))
            n += 1
        self._commit()
        return n

    def set_source_active(self, source_id: int, active: bool) -> int:
        if source_id not in self._header.source_active and self._mm is None:
            return 0
        self._header.source_active[int(source_id)] = bool(active)
        self._commit()
        return 1

    def set_source_available(self, source_id: int, available: bool) -> int:
        self._header.source_available[int(source_id)] = bool(available)
        self._commit()
        return 1

    def get_source_available(self, source_id: int) -> bool:
        return self._header.source_available.get(int(source_id), True)

    def upsert_folds(self, folds: Iterable[FoldEntry]) -> int:
        by_id = {f.fold_id: f for f in self._header.folds}
        n = 0
        for f in folds:
            by_id[int(f.fold_id)] = f
            n += 1
        self._header.folds = sorted(by_id.values(), key=lambda x: x.fold_id)
        self._commit()
        return n

    def fetch_folds(self, active_only: bool = False) -> list[FoldEntry]:
        if active_only:
            return [f for f in self._header.folds if f.active and not f.removed]
        return list(self._header.folds)

    def fold_digest_sha256(self) -> str:
        h = hashlib.sha256()
        for f in sorted(self._header.folds, key=lambda x: x.fold_id):
            h.update(
                f"{f.fold_id}:{f.scale}:{f.inner_action}:{f.commit_cut}:{f.lineage_hash}:{f.carried_r}:{f.closures}:{int(f.active)}:{int(f.removed)}:{f.exposed_count}:{f.inner_ports}:{f.inner_contacts}\n".encode()
            )
        return h.hexdigest()

    def query_context_routes(self, ctx: list[int], span: int, active_only: bool = True) -> list:
        """Direct single-walk mmap lookup over the `.t3b` ternary trie (zero full-file load)."""
        if self._mm is None or self._header.stream_root_off == 0:
            return []
        cl = len(ctx)
        max_d = min(cl, span)
        if max_d <= 0:
            return []
        from aodnet.tiers import RouteRecord, encode_ctx_hash

        def _mk(sid, ctx_toks, tok, w, act, lcut):
            return RouteRecord(sid, len(ctx_toks), encode_ctx_hash(list(ctx_toks)), ctx_toks, tok, w, act, lcut)

        q_trits = ctx_tokens_to_trits(ctx[cl - max_d : cl])
        out = _walk_stream_prefix_mmap(
            self._mm,
            self._header.stream_root_off,
            q_trits,
            self._header.max_cut,
            self._header.source_active,
            active_only,
            _mk,
        )
        out.sort(key=lambda r: (r.depth, r.source_id, r.tok_id))
        return out

    def fetch_all(self, active_only: bool = False) -> list:
        if self._mm is None or self._header.stream_root_off == 0:
            return []
        from aodnet.tiers import RouteRecord, encode_ctx_hash

        def _mk(sid, ctx_toks, tok, w, act, lcut):
            return RouteRecord(sid, len(ctx_toks), encode_ctx_hash(list(ctx_toks)), ctx_toks, tok, w, act, lcut)

        return _iter_all_stream_mmap(
            self._mm,
            self._header.stream_root_off,
            self._header.max_cut,
            self._header.source_active,
            active_only,
            _mk,
        )

    def fetch_top_salient(self, limit: int) -> list:
        active_recs = [r for r in self.fetch_all(active_only=True) if r.weight != 0]
        active_recs.sort(key=lambda r: (-r.last_cut, -abs(r.weight), -r.depth, r.source_id, r.ctx_hash, r.tok_id))
        return active_recs[: int(limit)]

    def organ_stats(self) -> dict[str, int]:
        return {name: cnt for name, (_off, cnt) in self._header.organ_roots.items()}

    def organ_digest_sha256(self, organ: str) -> str:
        h = hashlib.sha256()
        if self._mm is not None and organ in self._header.organ_roots:
            r_off, _cnt = self._header.organ_roots[organ]
            for k, w, _lcut in _iter_all_organ_mmap(self._mm, r_off, self._header.max_cut):
                h.update(f"{k}:{w}\n".encode())
        return h.hexdigest()

    def checkpoint(self) -> int:
        return self.db_path.stat().st_size if self.db_path.exists() else 0

    def stats(self) -> dict[str, object]:
        recs = self.fetch_all(active_only=False)
        active = sum(1 for r in recs if r.active)
        nonzero = sum(1 for r in recs if r.active and r.weight != 0)
        size_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "backend": "ternary-branch-store-t3b",
            "total_routes": len(recs),
            "active_routes": active,
            "nonzero_routes": nonzero,
            "sources": len(self._header.source_active),
            "folds_total": len(self._header.folds),
            "active_folds": sum(1 for f in self._header.folds if f.active and not f.removed),
            "max_routes": self.max_routes,
            "evicted_routes": self.total_evicted,
            "organ_routes": self.organ_stats(),
            "disk_bytes": size_bytes,
        }

    def digest_sha256(self) -> str:
        from aodnet.tiers import format_csv

        h = hashlib.sha256()
        for r in self.fetch_all(active_only=False):
            h.update(
                f"{r.source_id}:{r.depth}:{r.ctx_hash}:{format_csv(r.ctx_tokens)}:{r.tok_id}:{r.weight}:{int(r.active)}\n".encode()
            )
        return h.hexdigest()

    def close(self) -> None:
        self._close_mmap()
