"""R04/R08 NET experimental driver: DN02 protocol/rejection control, continuous 32-episode
closed-loop passivity, nested observation windows [0, 21) and [0, 336), prefix-reconstructed
held-out evaluation at exposures E in {0, 16, 32} across 6 disjoint starts ({1, 4, 7} x {-1, +1};
18 total held-out episodes across the 3 exposures, yielding 3/6, 6/6, and 6/6 where E=16 and E=32
tie on this panel), and row-derived deterministic SVG/PNG figures.

Gain strictly between E=16 and E=32, corrupted-memory intervention arms, portable disk checkpoint
serialization, age/capacity/density pruning sweeps, and internal B1+ structural growth or outer
closure are explicitly recorded as missing_premise / unexercised in this suite.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from fractions import Fraction
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import struct
import sys
from typing import Any

from ..bus import (
    REPO_ROOT,
    STAGE2_KERNEL_DEC,
    OperativeBusSession,
    _resolve_aod_dec_root,
    ensure_stage2_kernel_bin,
)
from ..games import bounce
from ..packed import (
    pack_dn02_boundary,
    pack_dn02_init,
    unpack_dn02_motor,
    unpack_trit_word64,
    unpack_trits,
)

DEFAULT_DELIVERY_ARTIFACTS_DIR = (
    REPO_ROOT.parent / "r08_swarm_delivery" / "net" / "artifacts"
)
DEFAULT_PROTOCOL_FIXTURE: Path | None = None

OBSERVATION_WINDOWS: tuple[tuple[int, int], ...] = ((0, 21), (0, 336))
TRAINING_EXPOSURES: tuple[int, ...] = (0, 16, 32)
HELD_OUT_START_YS: tuple[int, ...] = (1, 4, 7)
HELD_OUT_VYS: tuple[int, ...] = (-1, 1)

PINNED_PROTOCOL_CASES: dict[str, Any] = {
    "acceptance_id": "NET",
    "source_commit": "76b18dcedaa372ddfb94f0b28beb2a0220fd5d0b",
    "codec_git_blob": "edd753f7d8e1e65487d71e0d81f3c8b624d7a093",
    "init": {
        "motor_count": 3,
        "c3_cap": 3,
        "win_len": 2,
        "max_relations": 32,
        "mindful_reflex": True,
        "framed_byte_count": 20,
        "framed_sha256": "4a715b7d5a595487224740a2f45eea06e52b08f305187625c6438f35bc99b8cf",
    },
    "first_bounce_request": {
        "pulses": [[0, -1, 3, 1, 2, [1, 2]]],
        "admissible": [True, True, True],
        "action_echo_id": 0,
        "return_traversals": 0,
        "outer_close": 0,
        "framed_byte_count": 87,
        "framed_sha256": "24342e059fcbddc1e5b3c2084a69e6e9babc84dfa5a32c657f3aa0ec7cb55516",
    },
    "rejection_control": {
        "pulses": [[0, -1, 3, 1, 2, [1, 2]]],
        "admissible": [True, True, True],
        "action_echo_id": 1,
        "return_traversals": 2,
        "outer_close": 0,
        "framed_byte_count": 87,
        "framed_sha256": "5e6dc235b339827b754175472b2c590402b19dba14ba6fc646fbd70eba81d780",
    },
}


def _require(condition: bool, message: str) -> None:
    """Enforce runtime invariants identically under both normal (-B) and optimized (-OB) Python."""
    if not condition:
        raise RuntimeError(message)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _frame_payload(payload: bytes) -> bytes:
    return struct.pack("<I", len(payload)) + payload


def _frac_to_str(val: Fraction) -> str:
    n, d = val.as_integer_ratio()
    return str(n) if d == 1 else f"{n}/{d}"


def _frac_to_pair(val: Fraction) -> list[int]:
    n, d = val.as_integer_ratio()
    return [n, d]


def _lane_to_trit_checked(lane: int) -> int:
    if lane == 0:
        return 0
    if lane == 1:
        return 1
    if lane == 2:
        return -1
    raise ValueError(f"invalid trit lane {lane}")


def decode_dn02_payload(payload: bytes) -> dict[str, Any]:
    """Decode any DN02 wire payload (kind 0, 1, 2, or 255) with exact integer-pair rationals."""
    if len(payload) < 5 or payload[:4] != b"DN02":
        raise ValueError("not a DN02 payload")
    kind = payload[4]
    if kind == 0:
        if len(payload) != 16:
            raise ValueError("invalid DN02 kind=0 init length")
        _magic, _k, mr_flag, mc, c3, wl, max_rel, reserved = struct.unpack(
            "<4sBBHHHHH", payload
        )
        if mr_flag not in (0, 1) or reserved != 0:
            raise ValueError("invalid DN02 kind=0 flags/reserved")
        if min(mc, c3, wl, max_rel) < 1:
            raise ValueError("non-positive DN02 kind=0 init parameter")
        return {
            "dn02_kind": 0,
            "kind_name": "init",
            "motor_count": mc,
            "c3_cap": c3,
            "win_len": wl,
            "max_relations": max_rel,
            "mindful_reflex": bool(mr_flag),
        }
    if kind == 1:
        if len(payload) < 26:
            raise ValueError("truncated DN02 kind=1 boundary payload")
        _magic, _k, oc_lane, p_cnt, a_cnt = struct.unpack_from("<4sBBHH", payload, 0)
        outer_close = _lane_to_trit_checked(oc_lane)
        if p_cnt > 4096 or a_cnt > 4096:
            raise ValueError("DN02 kind=1 boundary frame exceeds 4096 channel/motor cap")
        a_bytes = (a_cnt + 3) // 4
        expected = 26 + a_bytes + p_cnt * 56
        if len(payload) != expected:
            raise ValueError("incorrect DN02 kind=1 boundary length")
        echo_id = unpack_trit_word64(payload[10:18])
        ret_trav = unpack_trit_word64(payload[18:26])
        if echo_id < 0:
            raise ValueError("negative DN02 kind=1 action_echo_id")
        if ret_trav < 0:
            raise ValueError("negative DN02 kind=1 return_traversals")
        adm_digits = unpack_trits(payload[26 : 26 + a_bytes], a_cnt)
        if any(d not in (0, 1) for d in adm_digits):
            raise ValueError("invalid non-boolean trit in admissible mask")
        admissible = [bool(d) for d in adm_digits]
        pulses_decoded = []
        base = 26 + a_bytes
        for idx in range(p_cnt):
            off = base + idx * 56
            sigma = _lane_to_trit_checked(payload[off])
            if payload[off + 1 : off + 8] != b"\x00" * 7:
                raise ValueError("nonzero DN02 pulse header padding")
            ch = unpack_trit_word64(payload[off + 8 : off + 16])
            c3 = unpack_trit_word64(payload[off + 16 : off + 24])
            rd = unpack_trit_word64(payload[off + 24 : off + 32])
            wl = unpack_trit_word64(payload[off + 32 : off + 40])
            ln = unpack_trit_word64(payload[off + 40 : off + 48])
            ld = unpack_trit_word64(payload[off + 48 : off + 56])
            if ch < 0:
                raise ValueError("negative DN02 pulse channel")
            if c3 < 1:
                raise ValueError("non-positive DN02 pulse c3_cap")
            if rd < 0:
                raise ValueError("negative DN02 pulse rd_unclipped")
            if wl < 0:
                raise ValueError("negative DN02 pulse win_len")
            if ld <= 0:
                raise ValueError("non-positive DN02 pulse lag denominator")
            if abs(ln) > ld:
                raise ValueError("DN02 pulse lag magnitude exceeds 1")
            lag_frac = Fraction(ln, ld)
            pulses_decoded.append(
                {
                    "channel": ch,
                    "sigma": sigma,
                    "c3_cap": c3,
                    "rd_unclipped": rd,
                    "win_len": wl,
                    "lag_pair": [ln, ld],
                    "lag_canonical_pair": _frac_to_pair(lag_frac),
                    "lag": _frac_to_str(lag_frac),
                }
            )
        return {
            "dn02_kind": 1,
            "kind_name": "boundary_request",
            "pulses": pulses_decoded,
            "admissible": admissible,
            "action_echo_id": echo_id,
            "return_traversals": ret_trav,
            "outer_close": outer_close,
        }
    if kind == 2:
        mf = unpack_dn02_motor(payload)
        if "c3_cap" in mf and int(mf["c3_cap"]) < 1:
            raise ValueError("non-positive DN02 kind=2 c3_cap")
        if int(mf["cut"]) < 0 or int(mf["action_id"]) < 0 or int(mf["command_u"]) < 0:
            raise ValueError("negative DN02 kind=2 counter or command_u")
        if min(
            int(mf["selected_motor"]),
            int(mf["removed_motor"]),
            int(mf["restored_motor"]),
        ) < -1:
            raise ValueError("invalid DN02 kind=2 motor slot")
        op_srcs = mf["operative_sources"]
        if len(op_srcs) > 4096 or any(int(s) < 0 for s in op_srcs):
            raise ValueError("invalid DN02 kind=2 operative_sources")
        if mf["shed_excess"] < 0:
            raise ValueError("negative DN02 kind=2 shed_excess")
        return serialize_motor_reply(mf)
    if kind == 255 and len(payload) == 5:
        return {
            "dn02_kind": 255,
            "kind_name": "shutdown",
        }
    raise ValueError(f"unsupported DN02 kind {kind}")


def serialize_motor_reply(mf: dict[str, Any]) -> dict[str, Any]:
    """Convert an unpacked DN02 motor frame into JSON-serializable exact form."""
    act_cur = mf["actuated_current"]
    shed_exc = mf["shed_excess"]
    return {
        "dn02_kind": 2,
        "kind_name": "motor_reply",
        "status_ok": bool(mf["status_ok"]),
        "cut": int(mf["cut"]),
        "action_id": int(mf["action_id"]),
        "command_u": int(mf["command_u"]),
        "selected_motor": int(mf["selected_motor"]),
        "removed_motor": int(mf["removed_motor"]),
        "restored_motor": int(mf["restored_motor"]),
        "changed_by_carriage": bool(mf["changed_by_carriage"]),
        "motor_choice_changed": bool(
            mf["selected_motor"] >= 0 and mf["selected_motor"] != mf["removed_motor"]
        ),
        "operative_sources": [int(s) for s in mf["operative_sources"]],
        "actuated_sigma": int(mf["actuated_sigma"]),
        "actuated_current_pair": _frac_to_pair(act_cur),
        "actuated_current": _frac_to_str(act_cur),
        "shed_excess_pair": _frac_to_pair(shed_exc),
        "shed_excess": _frac_to_str(shed_exc),
    }


def _portable_metadata_path(
    path: Path, *, fallback: str, aod_root: Path | None = None
) -> str:
    resolved = path.resolve()
    repo_resolved = REPO_ROOT.resolve()
    if resolved == repo_resolved:
        return "."
    if resolved.is_relative_to(repo_resolved):
        return resolved.relative_to(repo_resolved).as_posix()
    if aod_root is not None:
        aod_resolved = aod_root.resolve()
        if resolved == aod_resolved:
            return "aod"
        if resolved.is_relative_to(aod_resolved):
            return f"aod/{resolved.relative_to(aod_resolved).as_posix()}"
    return fallback


def collect_environment_metadata() -> dict[str, Any]:
    import subprocess

    kernel_bin = ensure_stage2_kernel_bin().resolve()
    packed_py = REPO_ROOT / "aodnet" / "packed.py"
    dec_bin_env = os.environ.get("AOD_DEC_BIN") or os.environ.get("AOD_STAGE2_BIN")
    dec_cands = ([Path(dec_bin_env)] if dec_bin_env else []) + [
        REPO_ROOT.parent / "r08_swarm_delivery" / "aod_compiler" / "dec_r08",
    ]
    dec_bin = next((c.resolve() for c in dec_cands if c.is_file()), None)
    aod_root = None
    try:
        aod_root = _resolve_aod_dec_root()
    except RuntimeError:
        aod_root = None

    meta: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "python_executable": Path(sys.executable).name or "python3",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "transport_default": "stdio (/net/bus framed 4B-LE + DN02)",
        "net_repo_root": ".",
        "packed_py_sha256": _sha256_file(packed_py),
        "dn02_kernel_source_path": _portable_metadata_path(
            STAGE2_KERNEL_DEC,
            fallback="stage2_num/dn02_kernel_daemon.dec",
            aod_root=aod_root,
        ),
        "dn02_kernel_source_sha256": _sha256_file(STAGE2_KERNEL_DEC),
        "dn02_kernel_binary_path": _portable_metadata_path(
            kernel_bin,
            fallback="target/stage2_dn02_kernel",
            aod_root=aod_root,
        ),
        "dn02_kernel_binary_sha256": _sha256_file(kernel_bin),
        "dn02_kernel_binary_bytes": kernel_bin.stat().st_size,
    }
    if dec_bin and dec_bin.is_file():
        meta["dec_compiler_binary_path"] = _portable_metadata_path(
            dec_bin,
            fallback="aod/_build/bin/dec",
            aod_root=aod_root,
        )
        meta["dec_compiler_binary_sha256"] = _sha256_file(dec_bin)
        meta["dec_compiler_binary_bytes"] = dec_bin.stat().st_size
    if aod_root is not None:
        meta["aod_root"] = "aod"
        if (aod_root / ".git").exists():
            meta["aod_commit"] = subprocess.run(
                ["git", "-C", str(aod_root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            meta["aod_tree"] = subprocess.run(
                ["git", "-C", str(aod_root), "rev-parse", "HEAD^{tree}"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
    return meta


def localize_first_frame_divergence(
    frames_a: list[dict[str, Any]],
    frames_b: list[dict[str, Any]],
    ordinal_context: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare two ordered transport tap frame lists byte-for-byte and localize any mismatch."""
    prefix_hasher = hashlib.sha256()
    matching_bytes = 0
    min_len = min(len(frames_a), len(frames_b))

    for idx in range(min_len):
        fa = frames_a[idx]
        fb = frames_b[idx]
        ba = fa["framed_bytes"]
        bb = fb["framed_bytes"]
        if fa["direction"] == fb["direction"] and ba == bb:
            prefix_hasher.update(ba)
            matching_bytes += len(ba)
            continue

        divergent_field = "framed_bytes"
        if fa["direction"] != fb["direction"]:
            divergent_field = "direction"
        elif len(ba) != len(bb):
            divergent_field = "framed_length"
        else:
            try:
                da = decode_dn02_payload(fa["payload_bytes"])
                db = decode_dn02_payload(fb["payload_bytes"])
                for k in da:
                    if da.get(k) != db.get(k):
                        divergent_field = k
                        break
            except ValueError:
                divergent_field = "raw_payload"

        ctx = (ordinal_context or {}).get(idx, {})
        native_cut = ctx.get("cut")
        if native_cut is None:
            try:
                dec = decode_dn02_payload(fa["payload_bytes"])
                if dec.get("dn02_kind") == 2:
                    native_cut = dec.get("cut")
            except ValueError:
                native_cut = None

        first_byte_diff = next(
            (b_i for b_i in range(min(len(ba), len(bb))) if ba[b_i] != bb[b_i]),
            min(len(ba), len(bb)),
        )
        return {
            "identical": False,
            "matching_frames": idx,
            "matching_bytes": matching_bytes,
            "prefix_sha256": prefix_hasher.hexdigest(),
            "first_divergence": {
                "ordinal": idx,
                "direction_a": fa["direction"],
                "direction_b": fb["direction"],
                "field": divergent_field,
                "first_differing_byte_in_frame": first_byte_diff,
                "episode": ctx.get("episode"),
                "native_cut": native_cut,
                "sha256_a": _sha256_bytes(ba),
                "sha256_b": _sha256_bytes(bb),
            },
        }

    if len(frames_a) != len(frames_b):
        ctx = (ordinal_context or {}).get(min_len, {})
        return {
            "identical": False,
            "matching_frames": min_len,
            "matching_bytes": matching_bytes,
            "prefix_sha256": prefix_hasher.hexdigest(),
            "first_divergence": {
                "ordinal": min_len,
                "direction_a": frames_a[min_len]["direction"]
                if len(frames_a) > min_len
                else None,
                "direction_b": frames_b[min_len]["direction"]
                if len(frames_b) > min_len
                else None,
                "field": "frame_count",
                "first_differing_byte_in_frame": 0,
                "episode": ctx.get("episode"),
                "native_cut": ctx.get("cut"),
                "len_a": len(frames_a),
                "len_b": len(frames_b),
            },
        }

    return {
        "identical": True,
        "total_frames": len(frames_a),
        "total_bytes": matching_bytes,
        "stream_sha256": prefix_hasher.hexdigest(),
        "tx_sha256": _sha256_bytes(
            b"".join(f["framed_bytes"] for f in frames_a if f["direction"] == "tx")
        ),
        "rx_sha256": _sha256_bytes(
            b"".join(f["framed_bytes"] for f in frames_a if f["direction"] == "rx")
        ),
        "first_divergence": None,
    }


def run_suite_a_protocol_and_rejection(
    artifacts_dir: Path | None = None,
    protocol_fixture_path: Path | None = DEFAULT_PROTOCOL_FIXTURE,
) -> dict[str, Any]:
    """Suite A: Verify framed protocol hashes and execute pristine vs rejection_control arms."""
    cases = dict(PINNED_PROTOCOL_CASES)
    if protocol_fixture_path is not None and Path(protocol_fixture_path).is_file():
        loaded = json.loads(Path(protocol_fixture_path).read_text(encoding="utf-8"))
        _require(
            loaded["init"]["framed_sha256"] == cases["init"]["framed_sha256"],
            "fixture init sha256 mismatch",
        )
        _require(
            loaded["first_bounce_request"]["framed_sha256"]
            == cases["first_bounce_request"]["framed_sha256"],
            "fixture first_bounce_request sha256 mismatch",
        )
        _require(
            loaded["rejection_control"]["framed_sha256"]
            == cases["rejection_control"]["framed_sha256"],
            "fixture rejection_control sha256 mismatch",
        )

    init_payload = pack_dn02_init(**bounce.BOUNCE_INIT_SPEC)
    init_framed = _frame_payload(init_payload)

    req_tuple_payload = pack_dn02_boundary(
        [(0, -1, 3, 1, 2, (1, 2))],
        [True, True, True],
        action_echo_id=0,
        return_traversals=0,
        outer_close=0,
    )
    req_frac_payload = pack_dn02_boundary(
        [(0, -1, 3, 1, 2, Fraction(1, 2))],
        [True, True, True],
        action_echo_id=0,
        return_traversals=0,
        outer_close=0,
    )
    _require(
        req_tuple_payload == req_frac_payload,
        "tuple lag (1, 2) and Fraction(1, 2) produced differing DN02 bytes",
    )
    req_framed = _frame_payload(req_frac_payload)

    rej_payload = pack_dn02_boundary(
        [(0, -1, 3, 1, 2, (1, 2))],
        [True, True, True],
        action_echo_id=1,
        return_traversals=2,
        outer_close=0,
    )
    rej_framed = _frame_payload(rej_payload)

    _require(
        len(init_framed) == cases["init"]["framed_byte_count"] == 20,
        "init framed byte count != 20",
    )
    _require(
        _sha256_bytes(init_framed) == cases["init"]["framed_sha256"],
        "init framed sha256 mismatch",
    )
    _require(
        len(req_framed) == cases["first_bounce_request"]["framed_byte_count"] == 87,
        "first_bounce_request framed byte count != 87",
    )
    _require(
        _sha256_bytes(req_framed) == cases["first_bounce_request"]["framed_sha256"],
        "first_bounce_request framed sha256 mismatch",
    )
    _require(
        len(rej_framed) == cases["rejection_control"]["framed_byte_count"] == 87,
        "rejection_control framed byte count != 87",
    )
    _require(
        _sha256_bytes(rej_framed) == cases["rejection_control"]["framed_sha256"],
        "rejection_control framed sha256 mismatch",
    )

    # Arm 1: Pristine
    with OperativeBusSession(capture_frames=True) as bus_pristine:
        init_arm1 = bus_pristine.init_net_raw(**bounce.BOUNCE_INIT_SPEC)
        _require(init_arm1["status_ok"] is True, "pristine init_net_raw rejected")
        r_pristine = bus_pristine.send_raw_boundary(req_framed, already_framed=True)
        _require(r_pristine["status_ok"] is True, "pristine first_bounce_request rejected")
        shut_arm1 = bus_pristine.shutdown_server_raw()
        _require(
            shut_arm1["status_ok"] is True and shut_arm1["cut"] == 1,
            "pristine shutdown_server_raw unexpected status/cut",
        )
        arm1_frames = list(bus_pristine.captured_frames)
    arm1_termination = bus_pristine.termination

    # Arm 2: Unissued-echo rejection control immediately after init, then valid first request
    with OperativeBusSession(capture_frames=True) as bus_rej:
        init_arm2 = bus_rej.init_net_raw(**bounce.BOUNCE_INIT_SPEC)
        _require(init_arm2["status_ok"] is True, "rejection-arm init_net_raw rejected")
        reply_rej = bus_rej.send_raw_boundary(rej_framed, already_framed=True)
        _require(
            reply_rej["status_ok"] is False,
            "rejection_control was unexpectedly accepted by daemon",
        )
        r_after_rej = bus_rej.send_raw_boundary(req_framed, already_framed=True)
        _require(
            r_after_rej["status_ok"] is True,
            "valid first_bounce_request after rejection_control was rejected",
        )
        shut_arm2 = bus_rej.shutdown_server_raw()
        _require(
            shut_arm2["status_ok"] is True and shut_arm2["cut"] == 1,
            "rejection-arm shutdown_server_raw unexpected status/cut",
        )
        arm2_frames = list(bus_rej.captured_frames)
    arm2_termination = bus_rej.termination

    _require(
        r_after_rej["rx_framed"] == r_pristine["rx_framed"],
        "post-rejection first reply bytes differ from pristine first reply bytes",
    )
    _require(
        r_after_rej["motor"] == r_pristine["motor"],
        "post-rejection decoded motor fields differ from pristine first reply",
    )
    _require(
        init_arm2["rx_framed"] == init_arm1["rx_framed"],
        "init reply bytes differ across Suite A arms",
    )
    _require(
        shut_arm2["rx_framed"] == shut_arm1["rx_framed"],
        "shutdown reply bytes differ across Suite A arms",
    )

    arm1_stream = b"".join(f["framed_bytes"] for f in arm1_frames)
    arm2_stream = b"".join(f["framed_bytes"] for f in arm2_frames)

    report = {
        "suite": "Suite A — First Frames and Unissued-Echo Rejection Control",
        "acceptance_id": "NET",
        "protocol_hash_checks": {
            "init": {
                "framed_byte_count": len(init_framed),
                "expected_byte_count": 20,
                "framed_sha256": _sha256_bytes(init_framed),
                "expected_sha256": cases["init"]["framed_sha256"],
                "matched": True,
                "framed_hex": init_framed.hex(),
            },
            "first_bounce_request": {
                "framed_byte_count": len(req_framed),
                "expected_byte_count": 87,
                "framed_sha256": _sha256_bytes(req_framed),
                "expected_sha256": cases["first_bounce_request"]["framed_sha256"],
                "tuple_equals_fraction_encoding": True,
                "matched": True,
                "framed_hex": req_framed.hex(),
            },
            "rejection_control": {
                "framed_byte_count": len(rej_framed),
                "expected_byte_count": 87,
                "framed_sha256": _sha256_bytes(rej_framed),
                "expected_sha256": cases["rejection_control"]["framed_sha256"],
                "matched": True,
                "framed_hex": rej_framed.hex(),
            },
        },
        "arm_pristine": {
            "run_id": "r04_suite_a_pristine",
            "termination": arm1_termination,
            "frame_count": len(arm1_frames),
            "stream_bytes": len(arm1_stream),
            "stream_sha256": _sha256_bytes(arm1_stream),
            "init_reply_framed_bytes": len(init_arm1["rx_framed"]),
            "init_reply_framed_sha256": _sha256_bytes(init_arm1["rx_framed"]),
            "init_reply_decoded": serialize_motor_reply(init_arm1["motor"]),
            "first_reply_framed_bytes": len(r_pristine["rx_framed"]),
            "first_reply_framed_sha256": _sha256_bytes(r_pristine["rx_framed"]),
            "first_reply_framed_hex": r_pristine["rx_framed"].hex(),
            "first_reply_decoded": serialize_motor_reply(r_pristine["motor"]),
            "shutdown_reply_decoded": serialize_motor_reply(shut_arm1["motor"]),
        },
        "arm_rejection_control": {
            "run_id": "r04_suite_a_rejection_control",
            "termination": arm2_termination,
            "frame_count": len(arm2_frames),
            "stream_bytes": len(arm2_stream),
            "stream_sha256": _sha256_bytes(arm2_stream),
            "rejected_reply_framed_bytes": len(reply_rej["rx_framed"]),
            "rejected_reply_framed_sha256": _sha256_bytes(reply_rej["rx_framed"]),
            "rejected_reply_framed_hex": reply_rej["rx_framed"].hex(),
            "rejected_reply_decoded": serialize_motor_reply(reply_rej["motor"]),
            "post_rejection_first_reply_framed_bytes": len(r_after_rej["rx_framed"]),
            "post_rejection_first_reply_framed_sha256": _sha256_bytes(
                r_after_rej["rx_framed"]
            ),
            "post_rejection_first_reply_framed_hex": r_after_rej["rx_framed"].hex(),
            "post_rejection_first_reply_decoded": serialize_motor_reply(
                r_after_rej["motor"]
            ),
            "post_rejection_reply_equals_pristine_bytes": (
                r_after_rej["rx_framed"] == r_pristine["rx_framed"]
            ),
            "shutdown_reply_decoded": serialize_motor_reply(shut_arm2["motor"]),
        },
    }

    if artifacts_dir is not None:
        out_dir = Path(artifacts_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "suite_a_pristine_stream.dn02.bin").write_bytes(arm1_stream)
        (out_dir / "suite_a_rejection_stream.dn02.bin").write_bytes(arm2_stream)
        (out_dir / "suite_a_protocol_and_rejection.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    return report


class ObserverSidecarRecorder:
    """Passive observer recording per-cut plant state, DN02 wire metadata, and action->echo lineage."""

    def __init__(self, run_id: str, role: str, base_exposure_episodes: int = 0):
        self.run_id = run_id
        self.role = role
        self.base_exposure_episodes = base_exposure_episodes
        self.cut_rows: list[dict[str, Any]] = []
        self._issued_by_action_id: dict[int, dict[str, Any]] = {}
        self.ordinal_context: dict[int, dict[str, Any]] = {}

    def __call__(self, ev: dict[str, Any]) -> None:
        mf = ev["motor_reply"]
        tx_rec = ev["tx_record"]
        rx_rec = ev["rx_record"]
        cut = int(mf["cut"])
        row_key = f"cut_{cut:04d}"
        echo_id = int(ev["action_echo_id"])
        ret_trav = int(ev["return_traversals"])

        echo_parent_cut: int | None = None
        echo_parent_row_key: str | None = None
        echo_parent_motor: int | None = None
        echo_parent_command_u: int | None = None
        echo_residual_r_prop: int | None = None

        if echo_id > 0 and mf["status_ok"]:
            parent = self._issued_by_action_id.get(echo_id)
            _require(
                parent is not None,
                f"{self.run_id} {row_key}: accepted nonzero action_echo_id={echo_id} has no issued parent",
            )
            _require(
                parent["cut"] < cut,
                f"{self.run_id} {row_key}: echo parent cut {parent['cut']} is not strictly earlier than {cut}",
            )
            echo_parent_cut = parent["cut"]
            echo_parent_row_key = parent["row_key"]
            echo_parent_motor = parent["selected_motor"]
            echo_parent_command_u = parent["command_u"]
            echo_residual_r_prop = ret_trav - parent["command_u"]
            parent["echo_child_cut"] = cut
            parent["echo_child_row_key"] = row_key
            parent["echo_child_return_traversals"] = ret_trav
            parent["echo_child_residual_r_prop"] = echo_residual_r_prop

        pulse_t = ev["pulses"][0]
        lag_frac = Fraction(pulse_t[5])
        act_cur = mf["actuated_current"]
        shed_exc = mf["shed_excess"]
        exposure_idx = (
            self.base_exposure_episodes + int(ev["episode_idx"])
            if self.role == "training"
            else self.base_exposure_episodes
        )

        row: dict[str, Any] = {
            "row_key": row_key,
            "run_id": self.run_id,
            "role": self.role,
            "exposure_index": exposure_idx,
            "episode": int(ev["episode_idx"]),
            "step_or_flush": ev["phase"],
            "step_idx": int(ev["step_idx"]),
            "is_flush": bool(ev["is_flush"]),
            "start_y": int(ev["start_y"]),
            "init_vy": int(ev["init_vy"]),
            "tx_ordinal": int(tx_rec["ordinal"]),
            "tx_dir_ordinal": int(tx_rec["dir_ordinal"]),
            "tx_stream_offset": int(tx_rec["stream_offset"]),
            "tx_dir_offset": int(tx_rec["dir_offset"]),
            "tx_framed_length": int(tx_rec["framed_length"]),
            "tx_sha256": _sha256_bytes(tx_rec["framed_bytes"]),
            "rx_ordinal": int(rx_rec["ordinal"]),
            "rx_dir_ordinal": int(rx_rec["dir_ordinal"]),
            "rx_stream_offset": int(rx_rec["stream_offset"]),
            "rx_dir_offset": int(rx_rec["dir_offset"]),
            "rx_framed_length": int(rx_rec["framed_length"]),
            "rx_sha256": _sha256_bytes(rx_rec["framed_bytes"]),
            "pulse_channel": int(pulse_t[0]),
            "pulse_sigma": int(pulse_t[1]),
            "pulse_c3_cap": int(pulse_t[2]),
            "pulse_rd_unclipped": int(pulse_t[3]),
            "pulse_win_len": int(pulse_t[4]),
            "pulse_lag_num": lag_frac.numerator,
            "pulse_lag_den": lag_frac.denominator,
            "pulse_lag": _frac_to_str(lag_frac),
            "adm_m0": bool(ev["admissible"][0]),
            "adm_m1": bool(ev["admissible"][1]),
            "adm_m2": bool(ev["admissible"][2]),
            "action_echo_id": echo_id,
            "return_traversals": ret_trav,
            "outer_close": int(ev["outer_close"]),
            "status_ok": bool(mf["status_ok"]),
            "cut": cut,
            "action_id": int(mf["action_id"]),
            "command_u": int(mf["command_u"]),
            "selected_motor": int(mf["selected_motor"]),
            "removed_motor": int(mf["removed_motor"]),
            "restored_motor": int(mf["restored_motor"]),
            "changed_by_carriage": bool(mf["changed_by_carriage"]),
            "motor_choice_changed": bool(
                mf["selected_motor"] >= 0
                and mf["selected_motor"] != mf["removed_motor"]
            ),
            "operative_sources": [int(x) for x in mf["operative_sources"]],
            "actuated_sigma": int(mf["actuated_sigma"]),
            "actuated_current_num": act_cur.numerator,
            "actuated_current_den": act_cur.denominator,
            "actuated_current": _frac_to_str(act_cur),
            "shed_excess_num": shed_exc.numerator,
            "shed_excess_den": shed_exc.denominator,
            "shed_excess": _frac_to_str(shed_exc),
            "pre_bx": int(ev["pre_bx"]),
            "pre_by": int(ev["pre_by"]),
            "pre_vx": int(ev["pre_vx"]),
            "pre_vy": int(ev["pre_vy"]),
            "pre_paddle_y": int(ev["pre_paddle_y"]),
            "clamped_y": int(ev["clamped_y"]),
            "dy": int(ev["dy"]),
            "err_trit": int(ev["err_trit"]),
            "closer": ev["closer"],
            "selected_delta": int(ev["selected_delta"]),
            "post_bx": int(ev["post_bx"]),
            "post_by": int(ev["post_by"]),
            "post_vx": int(ev["post_vx"]),
            "post_vy": int(ev["post_vy"]),
            "post_paddle_y": int(ev["post_paddle_y"]),
            "eligible_approach": bool(ev["at_plane"]),
            "realized_interception": bool(ev["intercepted"]),
            "echo_parent_cut": echo_parent_cut,
            "echo_parent_row_key": echo_parent_row_key,
            "echo_parent_motor": echo_parent_motor,
            "echo_parent_command_u": echo_parent_command_u,
            "echo_residual_r_prop": echo_residual_r_prop,
            "echo_child_cut": None,
            "echo_child_row_key": None,
            "echo_child_return_traversals": None,
            "echo_child_residual_r_prop": None,
        }

        if row["action_id"] > 0 and row["status_ok"]:
            self._issued_by_action_id[row["action_id"]] = row

        self.ordinal_context[row["tx_ordinal"]] = {
            "episode": row["episode"],
            "cut": cut,
            "step_or_flush": row["step_or_flush"],
        }
        self.ordinal_context[row["rx_ordinal"]] = {
            "episode": row["episode"],
            "cut": cut,
            "step_or_flush": row["step_or_flush"],
        }
        self.cut_rows.append(row)


def slice_cut_window(
    cut_rows: list[dict[str, Any]], start_cut: int, end_cut: int
) -> dict[str, Any]:
    """Slice half-open `[start_cut, end_cut)` accepted boundary cuts offline, preserving full-trace echo refs."""
    if start_cut < 0 or end_cut < start_cut:
        raise ValueError(f"invalid half-open cut window [{start_cut}, {end_cut})")

    sliced_rows: list[dict[str, Any]] = []
    for r in cut_rows:
        c = r["cut"]
        if start_cut <= c < end_cut:
            parent_c = r["echo_parent_cut"]
            child_c = r["echo_child_cut"]
            row_copy = dict(r)
            row_copy["window_spec"] = f"[{start_cut},{end_cut})"
            row_copy["echo_parent_in_window"] = (
                parent_c is not None and start_cut <= parent_c < end_cut
            )
            row_copy["echo_child_in_window"] = (
                child_c is not None and start_cut <= child_c < end_cut
            )
            row_copy["window_end_censored_action"] = bool(
                r["action_id"] > 0
                and (child_c is None or child_c >= end_cut)
            )
            sliced_rows.append(row_copy)

    episodes_seen = sorted({r["episode"] for r in sliced_rows})
    normal_steps = [r for r in sliced_rows if not r["is_flush"]]
    flushes = [r for r in sliced_rows if r["is_flush"]]
    every_step_issued_action = all(r["action_id"] > 0 for r in normal_steps)
    flush_has_no_action = all(r["action_id"] == 0 for r in flushes)
    censored_actions = [r["row_key"] for r in sliced_rows if r["window_end_censored_action"]]

    return {
        "window": [start_cut, end_cut],
        "window_label": f"[{start_cut}, {end_cut})",
        "configured_native_win_len": bounce.BOUNCE_INIT_SPEC["win_len"],
        "row_count": len(sliced_rows),
        "episodes_covered": episodes_seen,
        "episode_count": len(episodes_seen),
        "normal_step_cuts": len(normal_steps),
        "flush_cuts": len(flushes),
        "every_normal_step_issued_action": every_step_issued_action,
        "every_flush_issued_no_action": flush_has_no_action,
        "eligible_approaches": sum(1 for r in sliced_rows if r["eligible_approach"]),
        "intercepts": sum(1 for r in sliced_rows if r["realized_interception"]),
        "changed_cuts_step_only": sum(
            1 for r in normal_steps if r["changed_by_carriage"]
        ),
        "changed_cuts_all_rows": sum(
            1 for r in sliced_rows if r["changed_by_carriage"]
        ),
        "motor_choice_changed_cuts": sum(
            1 for r in sliced_rows if r["motor_choice_changed"]
        ),
        "window_end_censored_action_count": len(censored_actions),
        "window_end_censored_row_keys": censored_actions,
        "rows": sliced_rows,
    }


def _intersect_window_slices(
    long_slice: dict[str, Any], start_cut: int, end_cut: int
) -> list[dict[str, Any]]:
    """Project a wider window slice onto `[start_cut, end_cut)` and recompute window-local flags."""
    out: list[dict[str, Any]] = []
    for r in long_slice["rows"]:
        c = r["cut"]
        if start_cut <= c < end_cut:
            parent_c = r["echo_parent_cut"]
            child_c = r["echo_child_cut"]
            rc = dict(r)
            rc["window_spec"] = f"[{start_cut},{end_cut})"
            rc["echo_parent_in_window"] = (
                parent_c is not None and start_cut <= parent_c < end_cut
            )
            rc["echo_child_in_window"] = (
                child_c is not None and start_cut <= child_c < end_cut
            )
            rc["window_end_censored_action"] = bool(
                r["action_id"] > 0 and (child_c is None or child_c >= end_cut)
            )
            out.append(rc)
    return out


def _build_exposure_summary(
    completed_episodes: int,
    all_frames: list[dict[str, Any]],
    cut_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    prefix_cut_count = completed_episodes * 21
    sub_rows = cut_rows[:prefix_cut_count]
    prefix_frame_count = 2 + 2 * prefix_cut_count
    sub_frames = all_frames[:prefix_frame_count]
    tx_bytes = b"".join(
        f["framed_bytes"] for f in sub_frames if f["direction"] == "tx"
    )
    rx_bytes = b"".join(
        f["framed_bytes"] for f in sub_frames if f["direction"] == "rx"
    )
    stream_bytes = b"".join(f["framed_bytes"] for f in sub_frames)

    op_src_counts: dict[str, int] = {}
    choice_pair_counts: dict[str, int] = {}
    currents = [
        Fraction(r["actuated_current_num"], r["actuated_current_den"])
        for r in sub_rows
    ]
    sheds = [
        Fraction(r["shed_excess_num"], r["shed_excess_den"]) for r in sub_rows
    ]
    for r in sub_rows:
        for s in r["operative_sources"]:
            key = str(s)
            op_src_counts[key] = op_src_counts.get(key, 0) + 1
        cp_key = f"sel={r['selected_motor']}_rem={r['removed_motor']}"
        choice_pair_counts[cp_key] = choice_pair_counts.get(cp_key, 0) + 1

    normal_steps = [r for r in sub_rows if not r["is_flush"]]
    flushes = [r for r in sub_rows if r["is_flush"]]

    return {
        "completed_episodes": completed_episodes,
        "accepted_cuts": len(sub_rows),
        "sensor_step_cuts": len(normal_steps),
        "flush_cuts": len(flushes),
        "prefix_frame_count": len(sub_frames),
        "prefix_tx_bytes": len(tx_bytes),
        "prefix_tx_sha256": _sha256_bytes(tx_bytes),
        "prefix_rx_bytes": len(rx_bytes),
        "prefix_rx_sha256": _sha256_bytes(rx_bytes),
        "prefix_stream_bytes": len(stream_bytes),
        "prefix_stream_sha256": _sha256_bytes(stream_bytes),
        "eligible_approaches": sum(1 for r in sub_rows if r["eligible_approach"]),
        "intercepts": sum(1 for r in sub_rows if r["realized_interception"]),
        "changed_by_carriage_step_cuts": sum(
            1 for r in normal_steps if r["changed_by_carriage"]
        ),
        "changed_by_carriage_all_cuts": sum(
            1 for r in sub_rows if r["changed_by_carriage"]
        ),
        "motor_choice_changed_cuts": sum(
            1 for r in sub_rows if r["motor_choice_changed"]
        ),
        "current_only_carriage_cuts": sum(
            1
            for r in sub_rows
            if r["changed_by_carriage"] and not r["motor_choice_changed"]
        ),
        "distinct_operative_sources": sorted(int(k) for k in op_src_counts),
        "operative_source_cut_counts": dict(sorted(op_src_counts.items())),
        "selected_vs_removed_counts": dict(sorted(choice_pair_counts.items())),
        "actuated_current_nonzero_cuts": sum(1 for c in currents if c != 0),
        "actuated_current_min": _frac_to_str(min(currents)) if currents else "0",
        "actuated_current_max": _frac_to_str(max(currents)) if currents else "0",
        "shed_excess_nonzero_cuts": sum(1 for s in sheds if s != 0),
        "shed_excess_max": _frac_to_str(max(sheds)) if sheds else "0",
        "outer_close_zero_requests": sum(
            1 for r in sub_rows if r["outer_close"] == 0
        ),
        "outer_close_nonzero_requests": sum(
            1 for r in sub_rows if r["outer_close"] != 0
        ),
        "configured_native_win_len": bounce.BOUNCE_INIT_SPEC["win_len"],
        "configured_max_relations": bounce.BOUNCE_INIT_SPEC["max_relations"],
        "internal_relation_witness_status": "missing_premise (DN02 motor frame exposes behavioural observables only; outer_close=0 throughout)",
    }


def _write_cut_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "row_key",
        "run_id",
        "role",
        "exposure_index",
        "episode",
        "step_or_flush",
        "step_idx",
        "is_flush",
        "start_y",
        "init_vy",
        "tx_ordinal",
        "tx_stream_offset",
        "tx_framed_length",
        "tx_sha256",
        "rx_ordinal",
        "rx_stream_offset",
        "rx_framed_length",
        "rx_sha256",
        "pulse_channel",
        "pulse_sigma",
        "pulse_c3_cap",
        "pulse_rd_unclipped",
        "pulse_win_len",
        "pulse_lag_num",
        "pulse_lag_den",
        "adm_m0",
        "adm_m1",
        "adm_m2",
        "action_echo_id",
        "return_traversals",
        "outer_close",
        "status_ok",
        "cut",
        "action_id",
        "command_u",
        "selected_motor",
        "removed_motor",
        "restored_motor",
        "changed_by_carriage",
        "motor_choice_changed",
        "operative_sources",
        "actuated_sigma",
        "actuated_current_num",
        "actuated_current_den",
        "shed_excess_num",
        "shed_excess_den",
        "pre_bx",
        "pre_by",
        "pre_vx",
        "pre_vy",
        "pre_paddle_y",
        "clamped_y",
        "dy",
        "err_trit",
        "closer",
        "selected_delta",
        "post_bx",
        "post_by",
        "post_vx",
        "post_vy",
        "post_paddle_y",
        "eligible_approach",
        "realized_interception",
        "echo_parent_cut",
        "echo_parent_row_key",
        "echo_parent_motor",
        "echo_residual_r_prop",
        "echo_child_cut",
        "echo_child_row_key",
        "echo_child_return_traversals",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            out_r = dict(r)
            out_r["operative_sources"] = ";".join(
                str(x) for x in r["operative_sources"]
            )
            writer.writerow(out_r)


def run_suite_b_training_passivity_and_windows(
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Suite B: Run continuous 32-episode closed-loop training with sidecar disabled vs enabled,
    verify byte-for-byte passivity & 16-episode baseline equivalence, slice [0, 21) and [0, 336),
    and compute exposure records at 0, 16, and 32 episodes.
    """
    with OperativeBusSession(capture_frames=True) as bus_ref16:
        bus_ref16.init_net(**bounce.BOUNCE_INIT_SPEC)
        for ep in range(16):
            sy, vy = bounce.default_episode_schedule(ep)
            bounce.run_episode_on_session(
                bus_ref16, start_y=sy, init_vy=vy, episode_idx=ep
            )
        ref16_frames = list(bus_ref16.captured_frames)
    ref16_summary = bounce.run(episodes=16)
    _require(
        ref16_summary
        == {
            "changed_cuts": 317,
            "cuts": 336,
            "episodes": 16,
            "intercepts": 15,
            "plant": "bounce",
        },
        f"unexpected default bounce summary: {ref16_summary}",
    )

    # 1. Arm Off (sidecar=disabled): independent raw transport tap only
    off_episodes: list[dict[str, Any]] = []
    with OperativeBusSession(capture_frames=True) as bus_off:
        init_off = bus_off.init_net(**bounce.BOUNCE_INIT_SPEC)
        for ep in range(32):
            sy, vy = bounce.default_episode_schedule(ep)
            off_episodes.append(
                bounce.run_episode_on_session(
                    bus_off,
                    start_y=sy,
                    init_vy=vy,
                    episode_idx=ep,
                    sidecar_sink=None,
                )
            )
        shut_off = bus_off.shutdown_server()
        frames_off = list(bus_off.captured_frames)
    term_off = bus_off.termination

    # 2. Arm On (sidecar=enabled): full ObserverSidecarRecorder in closed loop
    recorder = ObserverSidecarRecorder(
        run_id="r04_train32_sidecar_on", role="training", base_exposure_episodes=0
    )
    on_episodes: list[dict[str, Any]] = []
    with OperativeBusSession(capture_frames=True) as bus_on:
        init_on = bus_on.init_net(**bounce.BOUNCE_INIT_SPEC)
        for ep in range(32):
            sy, vy = bounce.default_episode_schedule(ep)
            on_episodes.append(
                bounce.run_episode_on_session(
                    bus_on,
                    start_y=sy,
                    init_vy=vy,
                    episode_idx=ep,
                    sidecar_sink=recorder,
                )
            )
        shut_on = bus_on.shutdown_server()
        frames_on = list(bus_on.captured_frames)
    term_on = bus_on.termination

    passivity_cmp = localize_first_frame_divergence(
        frames_off, frames_on, recorder.ordinal_context
    )
    _require(
        passivity_cmp["identical"] is True,
        f"closed-loop passivity diverged: {passivity_cmp}",
    )
    _require(
        len(frames_off) == 2 + 2 * 672 + 2 == 1348,
        f"expected 1348 frames, got {len(frames_off)}",
    )
    _require(init_off == init_on, "init replies differed between Arm Off and Arm On")
    _require(shut_off == shut_on, "shutdown replies differed between Arm Off and Arm On")
    _require(
        shut_off["status_ok"] is True and shut_off["cut"] == 672,
        f"unexpected 32-episode shutdown reply: {shut_off}",
    )

    ref16_cmp = localize_first_frame_divergence(ref16_frames, frames_on[: 2 + 2 * 336])
    _require(
        ref16_cmp["identical"] is True,
        f"16-episode prefix diverged from default bounce runner: {ref16_cmp}",
    )

    summary_off_16 = {
        "plant": "bounce",
        "episodes": 16,
        "intercepts": sum(e["intercepts"] for e in off_episodes[:16]),
        "changed_cuts": sum(e["changed_cuts"] for e in off_episodes[:16]),
        "cuts": off_episodes[15]["last_cut"],
    }
    summary_on_16 = {
        "plant": "bounce",
        "episodes": 16,
        "intercepts": sum(e["intercepts"] for e in on_episodes[:16]),
        "changed_cuts": sum(e["changed_cuts"] for e in on_episodes[:16]),
        "cuts": on_episodes[15]["last_cut"],
    }
    _require(
        summary_off_16 == summary_on_16 == ref16_summary,
        "16-episode prefix summaries did not match default bounce summary",
    )

    summary_off_32 = {
        "plant": "bounce",
        "episodes": 32,
        "intercepts": sum(e["intercepts"] for e in off_episodes),
        "changed_cuts": sum(e["changed_cuts"] for e in off_episodes),
        "cuts": off_episodes[31]["last_cut"],
    }
    summary_on_32 = {
        "plant": "bounce",
        "episodes": 32,
        "intercepts": sum(e["intercepts"] for e in on_episodes),
        "changed_cuts": sum(e["changed_cuts"] for e in on_episodes),
        "cuts": on_episodes[31]["last_cut"],
    }
    _require(
        summary_off_32 == summary_on_32,
        "32-episode summaries differed between Arm Off and Arm On",
    )
    _require(
        recorder.cut_rows[-1]["cut"] == 671,
        f"expected last accepted boundary cut 671, got {recorder.cut_rows[-1]['cut']}",
    )

    with OperativeBusSession() as bus_shut16:
        bus_shut16.init_net(**bounce.BOUNCE_INIT_SPEC)
        for ep in range(16):
            sy, vy = bounce.default_episode_schedule(ep)
            bounce.run_episode_on_session(
                bus_shut16, start_y=sy, init_vy=vy, episode_idx=ep
            )
        shut_16 = bus_shut16.shutdown_server()
    _require(
        shut_16["status_ok"] is True and shut_16["cut"] == 336,
        f"expected 16-episode shutdown cut 336, got {shut_16}",
    )

    win_21 = slice_cut_window(recorder.cut_rows, 0, 21)
    win_336 = slice_cut_window(recorder.cut_rows, 0, 336)
    intersect_21 = _intersect_window_slices(win_336, 0, 21)
    _require(
        win_21["rows"] == intersect_21,
        "short window [0, 21) differed from [0, 336) intersection",
    )
    _require(win_21["row_count"] == 21, "expected 21 rows in [0, 21)")
    _require(win_336["row_count"] == 336, "expected 336 rows in [0, 336)")
    _require(
        win_21["every_normal_step_issued_action"] is True
        and win_336["every_normal_step_issued_action"] is True,
        "expected every normal update in [0, 21) and [0, 336) to issue an action",
    )
    _require(
        win_21["flush_cuts"] == 1 and win_336["flush_cuts"] == 16,
        "unexpected flush count in [0, 21) or [0, 336)",
    )
    _require(
        win_21["window_end_censored_action_count"] == 0
        and win_336["window_end_censored_action_count"] == 0,
        "unexpected end-censored actions in [0, 21) or [0, 336)",
    )

    exposures = {
        str(e): _build_exposure_summary(e, frames_on, recorder.cut_rows)
        for e in TRAINING_EXPOSURES
    }

    frame_ledger_rows: list[dict[str, Any]] = []
    for f in frames_on:
        ord_idx = f["ordinal"]
        ctx = recorder.ordinal_context.get(ord_idx, {})
        dec = decode_dn02_payload(f["payload_bytes"])
        if ord_idx in (0, 1):
            step_kind = "init"
            completed_eps = 0
        elif ord_idx >= len(frames_on) - 2:
            step_kind = "shutdown"
            completed_eps = 32
        else:
            step_kind = ctx.get("step_or_flush", "boundary")
            completed_eps = int(ctx["episode"])
        frame_ledger_rows.append(
            {
                "run_id": "r04_train32_sidecar_on",
                "role": "training",
                "exposure_completed_episodes": completed_eps,
                "episode": ctx.get("episode"),
                "step_kind": step_kind,
                "native_cut": ctx.get("cut"),
                "direction": f["direction"],
                "ordinal": ord_idx,
                "dir_ordinal": f["dir_ordinal"],
                "stream_offset": f["stream_offset"],
                "dir_offset": f["dir_offset"],
                "framed_length": f["framed_length"],
                "payload_length": f["payload_length"],
                "dn02_kind": f["kind"],
                "framed_sha256": _sha256_bytes(f["framed_bytes"]),
                "decoded": dec,
            }
        )

    stream_off_bytes = b"".join(f["framed_bytes"] for f in frames_off)
    stream_on_bytes = b"".join(f["framed_bytes"] for f in frames_on)
    _require(
        stream_off_bytes == stream_on_bytes,
        "concatenated stream bytes differed between Arm Off and Arm On",
    )

    suite_b_summary = {
        "suite": "Suite B — Continuous 32-Episode Training, Closed-Loop Passivity and Two Windows",
        "acceptance_id": "NET",
        "single_init_verified": sum(1 for f in frames_on if f["kind"] == 0) == 1,
        "termination_arm_off": term_off,
        "termination_arm_on": term_on,
        "passivity": {
            **passivity_cmp,
            "arm_off_stream_sha256": _sha256_bytes(stream_off_bytes),
            "arm_on_stream_sha256": _sha256_bytes(stream_on_bytes),
            "last_accepted_boundary_cut": 671,
            "shutdown_cut_16_episodes": shut_16["cut"],
            "shutdown_cut_32_episodes": shut_on["cut"],
            "summary_16_prefix_arm_off": summary_off_16,
            "summary_16_prefix_arm_on": summary_on_16,
            "summary_16_default_bounce_runner": ref16_summary,
            "default_16_frame_for_frame_identical": ref16_cmp["identical"],
            "summary_32_arm_off": summary_off_32,
            "summary_32_arm_on": summary_on_32,
        },
        "windows": {
            "configured_native_closure_win_len": bounce.BOUNCE_INIT_SPEC["win_len"],
            "w_0_21": {k: v for k, v in win_21.items() if k != "rows"},
            "w_0_336": {k: v for k, v in win_336.items() if k != "rows"},
            "short_equals_intersection_with_long": win_21["rows"] == intersect_21,
        },
        "exposures": exposures,
        "episodes": on_episodes,
    }

    if artifacts_dir is not None:
        out_dir = Path(artifacts_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "train32_sidecar_off.dn02.bin").write_bytes(stream_off_bytes)
        (out_dir / "train32_sidecar_on.dn02.bin").write_bytes(stream_on_bytes)
        with (out_dir / "train32_frames_sidecar_on.jsonl").open(
            "w", encoding="utf-8"
        ) as fh:
            for item in frame_ledger_rows:
                fh.write(json.dumps(item, sort_keys=True) + "\n")
        with (out_dir / "train32_cut_sidecar.jsonl").open(
            "w", encoding="utf-8"
        ) as fh:
            for item in recorder.cut_rows:
                fh.write(json.dumps(item, sort_keys=True) + "\n")
        _write_cut_rows_csv(out_dir / "train32_cut_sidecar.csv", recorder.cut_rows)
        _write_cut_rows_csv(out_dir / "window_0_21_rows.csv", win_21["rows"])
        _write_cut_rows_csv(out_dir / "window_0_336_rows.csv", win_336["rows"])
        (out_dir / "window_0_21_rows.json").write_text(
            json.dumps(win_21, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (out_dir / "window_0_336_rows.json").write_text(
            json.dumps(win_336, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (out_dir / "exposure_summaries_0_16_32.json").write_text(
            json.dumps(exposures, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        with (out_dir / "exposure_summaries_0_16_32.csv").open(
            "w", encoding="utf-8", newline=""
        ) as fh:
            exp_fields = [
                "completed_episodes",
                "accepted_cuts",
                "sensor_step_cuts",
                "flush_cuts",
                "eligible_approaches",
                "intercepts",
                "changed_by_carriage_step_cuts",
                "changed_by_carriage_all_cuts",
                "motor_choice_changed_cuts",
                "current_only_carriage_cuts",
                "distinct_operative_sources",
                "actuated_current_nonzero_cuts",
                "actuated_current_min",
                "actuated_current_max",
                "shed_excess_nonzero_cuts",
                "shed_excess_max",
                "outer_close_zero_requests",
                "outer_close_nonzero_requests",
                "prefix_tx_sha256",
                "prefix_stream_sha256",
            ]
            writer = csv.DictWriter(fh, fieldnames=exp_fields, extrasaction="ignore")
            writer.writeheader()
            for e in TRAINING_EXPOSURES:
                erow = dict(exposures[str(e)])
                erow["distinct_operative_sources"] = ";".join(
                    str(x) for x in erow["distinct_operative_sources"]
                )
                writer.writerow(erow)
        (out_dir / "suite_b_passivity_and_windows.json").write_text(
            json.dumps(suite_b_summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    return {
        "summary": suite_b_summary,
        "frames_on": frames_on,
        "cut_rows": recorder.cut_rows,
        "win_21": win_21,
        "win_336": win_336,
        "exposures": exposures,
    }


def _compare_exposure_pair(
    probe_rows_by_key: dict[tuple[int, int, int], dict[str, Any]],
    exp_hi: int,
    exp_lo: int,
    starts: list[tuple[int, int]],
) -> dict[str, Any]:
    paired_details: list[dict[str, Any]] = []
    improvements = 0
    ties = 0
    deteriorations = 0
    hi_hits_sum = 0
    hi_elig_sum = 0
    lo_hits_sum = 0
    lo_elig_sum = 0

    for sy, vy in starts:
        r_hi = probe_rows_by_key[(exp_hi, sy, vy)]
        r_lo = probe_rows_by_key[(exp_lo, sy, vy)]
        _require(
            r_hi["eligible_approaches"] > 0 and r_lo["eligible_approaches"] > 0,
            f"non-positive eligible_approaches denominator on start ({sy}, {vy})",
        )
        f_hi = Fraction(r_hi["hits"], r_hi["eligible_approaches"])
        f_lo = Fraction(r_lo["hits"], r_lo["eligible_approaches"])
        diff = f_hi - f_lo
        if diff > 0:
            outcome = "improved"
            improvements += 1
        elif diff == 0:
            outcome = "tie"
            ties += 1
        else:
            outcome = "deteriorated"
            deteriorations += 1
        hi_hits_sum += r_hi["hits"]
        hi_elig_sum += r_hi["eligible_approaches"]
        lo_hits_sum += r_lo["hits"]
        lo_elig_sum += r_lo["eligible_approaches"]
        paired_details.append(
            {
                "start_y": sy,
                "init_vy": vy,
                f"hits_{exp_hi}": r_hi["hits"],
                f"eligible_{exp_hi}": r_hi["eligible_approaches"],
                f"fraction_{exp_hi}": _frac_to_str(f_hi),
                f"hits_{exp_lo}": r_lo["hits"],
                f"eligible_{exp_lo}": r_lo["eligible_approaches"],
                f"fraction_{exp_lo}": _frac_to_str(f_lo),
                "difference": _frac_to_str(diff),
                "outcome": outcome,
            }
        )

    pooled_hi = Fraction(hi_hits_sum, hi_elig_sum)
    pooled_lo = Fraction(lo_hits_sum, lo_elig_sum)
    pooled_diff = pooled_hi - pooled_lo

    return {
        "comparison_id": f"{exp_hi}_vs_{exp_lo}",
        "exposure_a": exp_hi,
        "exposure_b": exp_lo,
        "paired_starts": len(starts),
        "improvements": improvements,
        "ties": ties,
        "deteriorations": deteriorations,
        "pooled_hits_a": hi_hits_sum,
        "pooled_eligible_a": hi_elig_sum,
        "pooled_fraction_a": _frac_to_str(pooled_hi),
        "pooled_hits_b": lo_hits_sum,
        "pooled_eligible_b": lo_elig_sum,
        "pooled_fraction_b": _frac_to_str(pooled_lo),
        "pooled_fraction_difference": _frac_to_str(pooled_diff),
        "pooled_fraction_difference_pair": _frac_to_pair(pooled_diff),
        "positive_cohort_gain": bool(pooled_diff > 0),
        "paired_rows": paired_details,
    }


def run_suite_c_held_out_probes(
    suite_b_result: dict[str, Any],
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Suite C: Reconstruct independent prefixes for exposures E in {0, 16, 32} in fresh processes,
    verify every replayed motor reply byte-for-byte against the uninterrupted 32-episode training run,
    and evaluate each exposure across the 6 disjoint held-out starts {1, 4, 7} x {-1, +1} (18 total
    held-out episodes across the 3 exposures; 3/6, 6/6, and 6/6 where E=16 and E=32 tie on this panel).
    """
    frames_train = suite_b_result["frames_on"]
    train_init_rx_framed = frames_train[1]["framed_bytes"]
    boundary_pairs: list[tuple[bytes, bytes]] = []
    for cut_idx in range(672):
        tx_f = frames_train[2 + 2 * cut_idx]["framed_bytes"]
        rx_f = frames_train[3 + 2 * cut_idx]["framed_bytes"]
        boundary_pairs.append((tx_f, rx_f))

    training_start_ys = sorted(
        {bounce.default_episode_schedule(ep)[0] for ep in range(32)}
    )
    held_out_start_ys = sorted(HELD_OUT_START_YS)
    _require(
        training_start_ys == [3, 6, 9],
        f"unexpected training start_y set: {training_start_ys}",
    )
    _require(
        set(training_start_ys).isdisjoint(held_out_start_ys),
        "training and held-out start_y sets are not disjoint",
    )

    starts = [(sy, vy) for sy in HELD_OUT_START_YS for vy in HELD_OUT_VYS]
    _require(len(starts) == 6, f"expected 6 held-out starts, got {len(starts)}")

    probe_runs: list[dict[str, Any]] = []
    probe_by_key: dict[tuple[int, int, int], dict[str, Any]] = {}
    all_probe_cut_rows: list[dict[str, Any]] = []

    for exp_ep in TRAINING_EXPOSURES:
        prefix_cuts = exp_ep * 21
        for sy, vy in starts:
            vy_tag = "vp1" if vy > 0 else "vn1"
            run_id = f"r04_probe_E{exp_ep:02d}_y{sy}_{vy_tag}"
            probe_rec = ObserverSidecarRecorder(
                run_id=run_id, role="held_out_probe", base_exposure_episodes=exp_ep
            )
            with OperativeBusSession(capture_frames=True) as pbus:
                init_res = pbus.init_net_raw(**bounce.BOUNCE_INIT_SPEC)
                _require(
                    init_res["status_ok"] is True
                    and init_res["rx_framed"] == train_init_rx_framed,
                    f"{run_id}: fresh init reply mismatch",
                )

                replayed_tx_hasher = hashlib.sha256(init_res["tx_framed"])
                replayed_rx_hasher = hashlib.sha256(init_res["rx_framed"])
                for p_idx in range(prefix_cuts):
                    req_f, exp_rx_f = boundary_pairs[p_idx]
                    rep = pbus.send_raw_boundary(req_f, already_framed=True)
                    _require(
                        rep["rx_framed"] == exp_rx_f,
                        f"{run_id}: prefix replay diverged at cut {p_idx}",
                    )
                    replayed_tx_hasher.update(req_f)
                    replayed_rx_hasher.update(rep["rx_framed"])

                ep_out = bounce.run_episode_on_session(
                    pbus,
                    start_y=sy,
                    init_vy=vy,
                    episode_idx=exp_ep,
                    sidecar_sink=probe_rec,
                )
                shut_res = pbus.shutdown_server_raw()
                _require(
                    shut_res["status_ok"] is True
                    and shut_res["cut"] == prefix_cuts + 21,
                    f"{run_id}: unexpected shutdown reply {shut_res}",
                )
                full_probe_frames = list(pbus.captured_frames)
            term = pbus.termination

            _require(
                ep_out["eligible_approaches"] > 0,
                f"{run_id}: zero eligible approaches",
            )
            hit_frac = Fraction(ep_out["intercepts"], ep_out["eligible_approaches"])
            probe_only_frames = full_probe_frames[2 + 2 * prefix_cuts :]
            probe_stream_bytes = b"".join(
                f["framed_bytes"] for f in probe_only_frames
            )
            all_probe_cut_rows.extend(probe_rec.cut_rows)

            row = {
                "run_id": run_id,
                "exposure_episodes": exp_ep,
                "prefix_cuts": prefix_cuts,
                "replay_verified_frames": prefix_cuts,
                "replay_mismatch_count": 0,
                "replayed_prefix_tx_sha256": replayed_tx_hasher.hexdigest(),
                "replayed_prefix_rx_sha256": replayed_rx_hasher.hexdigest(),
                "start_y": sy,
                "init_vy": vy,
                "probe_steps": ep_out["steps"],
                "probe_flushed": ep_out["flushed"],
                "probe_cuts": len(probe_rec.cut_rows),
                "probe_first_cut": probe_rec.cut_rows[0]["cut"],
                "probe_last_cut": probe_rec.cut_rows[-1]["cut"],
                "shutdown_cut": shut_res["cut"],
                "hits": ep_out["intercepts"],
                "eligible_approaches": ep_out["eligible_approaches"],
                "hit_fraction": _frac_to_str(hit_frac),
                "hit_fraction_pair": _frac_to_pair(hit_frac),
                "changed_cuts_step_only": ep_out["changed_cuts"],
                "motor_choice_changed_cuts": sum(
                    1 for r in probe_rec.cut_rows if r["motor_choice_changed"]
                ),
                "outer_close_nonzero_requests": sum(
                    1 for r in probe_rec.cut_rows if r["outer_close"] != 0
                ),
                "probe_tail_stream_bytes": len(probe_stream_bytes),
                "probe_tail_stream_sha256": _sha256_bytes(probe_stream_bytes),
                "termination": term,
                "censored": False,
            }
            probe_runs.append(row)
            probe_by_key[(exp_ep, sy, vy)] = row

    _require(len(probe_runs) == 18, f"expected 18 probe runs, got {len(probe_runs)}")

    comparisons = {
        "16_vs_0": _compare_exposure_pair(probe_by_key, 16, 0, starts),
        "32_vs_0": _compare_exposure_pair(probe_by_key, 32, 0, starts),
        "32_vs_16": _compare_exposure_pair(probe_by_key, 32, 16, starts),
    }

    pooled_by_exposure: dict[str, Any] = {}
    for exp_ep in TRAINING_EXPOSURES:
        erows = [r for r in probe_runs if r["exposure_episodes"] == exp_ep]
        h_sum = sum(r["hits"] for r in erows)
        el_sum = sum(r["eligible_approaches"] for r in erows)
        frac = Fraction(h_sum, el_sum)
        pooled_by_exposure[str(exp_ep)] = {
            "exposure_episodes": exp_ep,
            "probe_runs": len(erows),
            "hits": h_sum,
            "eligible_approaches": el_sum,
            "pooled_hit_fraction": _frac_to_str(frac),
            "pooled_hit_fraction_pair": _frac_to_pair(frac),
        }

    suite_c_report = {
        "suite": "Suite C — Prefix-Reconstructed Closed-Loop Held-Out Probes (Exposures 0, 16, 32 x 6 Disjoint Starts = 18 Episodes)",
        "acceptance_id": "NET",
        "training_start_ys": training_start_ys,
        "held_out_start_ys": held_out_start_ys,
        "start_sets_strictly_disjoint": True,
        "held_out_initial_velocities": list(HELD_OUT_VYS),
        "held_out_starts_per_exposure": len(starts),
        "exposure_arm_count": len(TRAINING_EXPOSURES),
        "exposures_episodes": list(TRAINING_EXPOSURES),
        "total_probe_runs": len(probe_runs),
        "all_prefix_replays_byte_identical": True,
        "pooled_by_exposure": pooled_by_exposure,
        "paired_comparisons": comparisons,
        "missing_premise_boundaries": {
            "incremental_gain_32_vs_16": {
                "disposition": "missing_premise",
                "reason": "Exposures E=16 (6/6 = 1) and E=32 (6/6 = 1) tie across all 6 disjoint held-out starts ({1, 4, 7} x {-1, +1}; 0 improvements, 6 ties, 0 deteriorations, difference = 0). Improvement over fresh E=0 (3/6 = 1/2) is demonstrated on this panel, whereas strictly positive incremental gain between 16 and 32 episodes lacks evidence on this saturated single-approach panel.",
            },
            "corrupted_memory_intervention": {
                "disposition": "missing_premise",
                "reason": "No corrupted-memory or frozen-retention intervention arm exists on the unmodified DN02 wire interface or in this suite; only the matched untrained E=0 initialization control and prefix-reconstructed E=16 / E=32 arms (6 starts per exposure, 18 total held-out episodes) were executed.",
            },
            "direct_checkpoint_serialization": {
                "disposition": "missing_premise",
                "reason": "stage2_num/dn02_kernel_daemon.dec:730-768 dispatches init (kind 0), boundary (kind 1), and shutdown (kind 255) only; no portable disk checkpoint serialization or cold-process learner-state restoration command exists on DN02. Exposure state is reconstructed deterministically by replaying the exact accepted training prefix from fresh process initialization and verifying every reply byte-for-byte.",
            },
            "age_capacity_and_density_pruning": {
                "disposition": "missing_premise",
                "reason": "All bounce runs hold max_relations=32, win_len=2, and single-step bounce input cadence fixed; independent age vs capacity vs cadence sweeps, relation-density denominators, and age/density pruning or FIFO eviction witnesses are unexercised in this suite.",
            },
            "internal_structural_growth_and_outer_closure": {
                "disposition": "missing_premise",
                "reason": "DN02 motor replies expose behavioural observables (selected/removed/restored motor, changed_by_carriage, operative_sources, actuated_current, shed_excess) without internal RetainedRelation IDs, additions, evictions, or B1+ fold certificates, and bounce supplies outer_close=0 on every frame.",
            },
        },
        "probe_runs": probe_runs,
    }

    if artifacts_dir is not None:
        out_dir = Path(artifacts_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "heldout_18_probes.json").write_text(
            json.dumps(suite_c_report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        probe_csv_fields = [
            "run_id",
            "exposure_episodes",
            "prefix_cuts",
            "replay_verified_frames",
            "replay_mismatch_count",
            "replayed_prefix_tx_sha256",
            "replayed_prefix_rx_sha256",
            "start_y",
            "init_vy",
            "probe_cuts",
            "probe_first_cut",
            "probe_last_cut",
            "shutdown_cut",
            "hits",
            "eligible_approaches",
            "hit_fraction",
            "changed_cuts_step_only",
            "motor_choice_changed_cuts",
            "outer_close_nonzero_requests",
            "probe_tail_stream_sha256",
            "termination",
            "censored",
        ]
        with (out_dir / "heldout_18_probes.csv").open(
            "w", encoding="utf-8", newline=""
        ) as fh:
            writer = csv.DictWriter(
                fh, fieldnames=probe_csv_fields, extrasaction="ignore"
            )
            writer.writeheader()
            for r in probe_runs:
                writer.writerow(r)

        _write_cut_rows_csv(
            out_dir / "heldout_probe_cut_sidecar.csv", all_probe_cut_rows
        )
        (out_dir / "heldout_paired_comparisons.json").write_text(
            json.dumps(comparisons, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        with (out_dir / "heldout_paired_comparisons.csv").open(
            "w", encoding="utf-8", newline=""
        ) as fh:
            cmp_fields = [
                "comparison_id",
                "exposure_a",
                "exposure_b",
                "paired_starts",
                "improvements",
                "ties",
                "deteriorations",
                "pooled_hits_a",
                "pooled_eligible_a",
                "pooled_fraction_a",
                "pooled_hits_b",
                "pooled_eligible_b",
                "pooled_fraction_b",
                "pooled_fraction_difference",
                "positive_cohort_gain",
            ]
            writer = csv.DictWriter(fh, fieldnames=cmp_fields, extrasaction="ignore")
            writer.writeheader()
            for k in ("16_vs_0", "32_vs_0", "32_vs_16"):
                writer.writerow(comparisons[k])

    return suite_c_report


def _save_deterministic_svg_and_png(fig: Any, svg_path: Path, png_path: Path) -> None:
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    fig.savefig(svg_path, format="svg", metadata={"Date": None})
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180)
    buf.seek(0)
    with Image.open(buf) as im:
        im.load()
        im.save(
            png_path,
            format="PNG",
            pnginfo=PngInfo(),
            optimize=False,
            compress_level=6,
        )


def _fmt_signed_fraction_str(frac_str: str) -> str:
    val = Fraction(frac_str)
    return f"+{_frac_to_str(val)}" if val > 0 else _frac_to_str(val)


def compute_heldout_legend_and_scores(
    probe_rows: Sequence[dict[str, Any]],
    exposures: Sequence[int] = TRAINING_EXPOSURES,
    starts: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Compute per-exposure hit/eligible totals, exact reduced Fraction scores, legend labels,
    and paired exposure comparisons dynamically from saved or in-memory held-out probe rows.
    """
    starts_list = (
        list(starts)
        if starts is not None
        else [(sy, vy) for sy in HELD_OUT_START_YS for vy in HELD_OUT_VYS]
    )
    _require(len(starts_list) > 0, "held-out starts list must be non-empty")

    lookup_hit: dict[tuple[int, int, int], tuple[int, int]] = {}
    norm_by_key: dict[tuple[int, int, int], dict[str, Any]] = {}
    for r in probe_rows:
        exp_val = int(r["exposure_episodes"])
        sy = int(r["start_y"])
        vy = int(r["init_vy"])
        _require(
            "hits" in r or "lookup_hit" in r,
            f"held-out probe row missing 'hits'/'lookup_hit': {r}",
        )
        hits_raw = r["hits"] if "hits" in r else r["lookup_hit"]
        h_val = int(hits_raw)
        el_val = int(r["eligible_approaches"])
        _require(
            el_val > 0,
            f"non-positive eligible_approaches={el_val} for ({exp_val}, {sy}, {vy})",
        )
        _require(
            0 <= h_val <= el_val,
            f"invalid hits={h_val} vs eligible_approaches={el_val} for ({exp_val}, {sy}, {vy})",
        )
        prefix_cuts_val = (
            int(r["prefix_cuts"])
            if "prefix_cuts" in r and str(r["prefix_cuts"]) != ""
            else exp_val * 21
        )
        key = (exp_val, sy, vy)
        _require(key not in lookup_hit, f"duplicate held-out probe row key {key}")
        lookup_hit[key] = (h_val, el_val)
        norm_by_key[key] = {
            "exposure_episodes": exp_val,
            "start_y": sy,
            "init_vy": vy,
            "hits": h_val,
            "eligible_approaches": el_val,
            "prefix_cuts": prefix_cuts_val,
        }

    pooled_by_exposure: dict[str, dict[str, Any]] = {}
    legend_by_exposure: dict[str, str] = {}
    for exp_val in exposures:
        for sy, vy in starts_list:
            _require(
                (exp_val, sy, vy) in lookup_hit,
                f"missing held-out probe row for exposure={exp_val}, start=({sy}, {vy})",
            )
        hits_sum = sum(lookup_hit[(exp_val, sy, vy)][0] for sy, vy in starts_list)
        elig_sum = sum(lookup_hit[(exp_val, sy, vy)][1] for sy, vy in starts_list)
        _require(elig_sum > 0, f"zero total eligible_approaches for E={exp_val}")
        reduced_frac = Fraction(hits_sum, elig_sum)
        reduced_str = _frac_to_str(reduced_frac)
        prefix_cuts_set = {
            norm_by_key[(exp_val, sy, vy)]["prefix_cuts"] for sy, vy in starts_list
        }
        _require(
            len(prefix_cuts_set) == 1,
            f"inconsistent prefix_cuts across starts for E={exp_val}: {prefix_cuts_set}",
        )
        exp_prefix_cuts = next(iter(prefix_cuts_set))
        prefix_desc = (
            "untrained"
            if (exp_val == 0 and exp_prefix_cuts == 0)
            else f"{exp_prefix_cuts} cuts"
        )
        label = f"E = {exp_val} ({prefix_desc}: {hits_sum}/{elig_sum} = {reduced_str})"
        legend_by_exposure[str(exp_val)] = label
        pooled_by_exposure[str(exp_val)] = {
            "exposure_episodes": exp_val,
            "prefix_cuts": exp_prefix_cuts,
            "probe_runs": len(starts_list),
            "hits": hits_sum,
            "eligible_approaches": elig_sum,
            "raw_score": f"{hits_sum}/{elig_sum}",
            "pooled_hit_fraction": reduced_str,
            "pooled_hit_fraction_pair": _frac_to_pair(reduced_frac),
            "legend_label": label,
        }

    paired_comparisons: dict[str, Any] = {}
    exp_set = set(exposures)
    for hi, lo in ((16, 0), (32, 0), (32, 16)):
        if hi in exp_set and lo in exp_set:
            paired_comparisons[f"{hi}_vs_{lo}"] = _compare_exposure_pair(
                norm_by_key, hi, lo, starts_list
            )

    return {
        "exposures": list(exposures),
        "starts_ordered": starts_list,
        "lookup_hit": lookup_hit,
        "pooled_by_exposure": pooled_by_exposure,
        "legend_by_exposure": legend_by_exposure,
        "legend_labels": [legend_by_exposure[str(e)] for e in exposures],
        "paired_comparisons": paired_comparisons,
    }


def format_heldout_exposure_legends(
    probe_rows: Sequence[dict[str, Any]],
    exposures: Sequence[int] = TRAINING_EXPOSURES,
) -> list[str]:
    """Return dynamic legend labels computed from held-out probe rows per exposure."""
    return compute_heldout_legend_and_scores(probe_rows, exposures=exposures)[
        "legend_labels"
    ]


def render_figures_from_saved_artifacts(artifacts_dir: Path) -> dict[str, Path]:
    """Suite D: Render both data-linked SVG + PNG figure panels directly from saved CSV/JSON rows,
    deriving all exposure scores, legend labels, and paired differences dynamically from the rows.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch

    out_dir = Path(artifacts_dir)
    with (out_dir / "window_0_21_rows.csv").open(encoding="utf-8", newline="") as fh:
        w21_rows = list(csv.DictReader(fh))
    with (out_dir / "window_0_336_rows.csv").open(encoding="utf-8", newline="") as fh:
        w336_rows = list(csv.DictReader(fh))
    with (out_dir / "train32_cut_sidecar.csv").open(encoding="utf-8", newline="") as fh:
        all672_rows = list(csv.DictReader(fh))
    with (out_dir / "heldout_18_probes.csv").open(encoding="utf-8", newline="") as fh:
        probe18_rows = list(csv.DictReader(fh))

    _require(len(w21_rows) == 21, "expected 21 rows in window_0_21_rows.csv")
    _require(len(w336_rows) == 336, "expected 336 rows in window_0_336_rows.csv")
    _require(len(all672_rows) == 672, "expected 672 rows in train32_cut_sidecar.csv")
    _require(len(probe18_rows) == 18, "expected 18 rows in heldout_18_probes.csv")

    plt.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "aod-r04-net-figures-v2",
            "font.family": "DejaVu Sans",
        }
    )

    TEAL = "#276677"
    RUST = "#aa421c"
    SLATE = "#182e38"
    MUTED = "#4f6873"
    GOLD = "#b8860b"
    GREEN = "#2b7a4b"
    GRID = "#d9e2e6"

    # =========================================================================
    # FIGURE 1: Two Nested Observation Windows [0, 21) and [0, 336) Timeline
    # =========================================================================
    fig1, (ax_top, ax_mid, ax_bot) = plt.subplots(
        3,
        1,
        figsize=(12.6, 9.2),
        gridspec_kw={"height_ratios": [1.35, 0.95, 1.28]},
    )
    fig1.patch.set_facecolor("white")
    fig1.subplots_adjust(left=0.075, right=0.975, top=0.865, bottom=0.075, hspace=0.56)

    fig1.text(
        0.075,
        0.955,
        "DN02 Bounce Closed-Loop Trace at Two Nested Observation Windows",
        fontsize=16.5,
        fontweight="bold",
        color=SLATE,
    )
    fig1.text(
        0.075,
        0.922,
        "External observation windows W₁ = [0, 21) and W₂ = [0, 336) on native cuts  ·  "
        "Distinct from native 2-cut closure window (win_len = 2, max_relations = 32)",
        fontsize=9.6,
        color=MUTED,
    )

    # Panel A: Episode 0 state & interception timeline over W1 = [0, 21)
    cuts_21 = [int(r["cut"]) for r in w21_rows]
    ball_y_21 = [int(r["clamped_y"]) for r in w21_rows]
    paddle_y_21 = [int(r["post_paddle_y"]) for r in w21_rows]

    ax_top.axvspan(
        -0.35,
        1.35,
        color="#eef6f8",
        ec="#8eb6c0",
        lw=1.0,
        ls="--",
        zorder=1,
    )
    ax_top.text(
        0.82,
        10.55,
        "native win_len=2\n(2-cut closure span)",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color=TEAL,
        fontweight="bold",
    )

    ax_top.axvspan(19.6, 20.4, color="#f6efe9", zorder=1)
    ax_top.text(
        20.0,
        10.55,
        "cut_0020\nreturn flush",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color=RUST,
        fontweight="bold",
    )

    ax_top.plot(
        cuts_21[:20],
        ball_y_21[:20],
        "-o",
        color=TEAL,
        lw=2.0,
        ms=5.2,
        label="Clamped ball height y (steps 0..19)",
        zorder=3,
    )
    ax_top.step(
        cuts_21,
        paddle_y_21,
        where="post",
        color=RUST,
        lw=2.0,
        label="Post-action paddle height",
        zorder=3,
    )
    ax_top.plot(cuts_21, paddle_y_21, "s", color=RUST, ms=4.2, zorder=4)

    for r in w21_rows:
        c = int(r["cut"])
        if r["eligible_approach"] == "True":
            hit = r["realized_interception"] == "True"
            mk_col = GREEN if hit else RUST
            lbl_txt = f"{r['row_key']}: plane approach ({'HIT' if hit else 'MISS |y-p|>1'})"
            ax_top.axvline(c, color=mk_col, ls=":", lw=1.5, zorder=2)
            ax_top.scatter(
                [c],
                [int(r["clamped_y"])],
                s=95,
                facecolors="none",
                edgecolors=mk_col,
                lw=2.0,
                zorder=5,
            )
            ax_top.annotate(
                lbl_txt,
                xy=(c, int(r["clamped_y"])),
                xytext=(c + 0.55, 11.15),
                fontsize=8.4,
                fontweight="bold",
                color=mk_col,
                arrowprops={"arrowstyle": "->", "color": mk_col, "lw": 1.1},
            )

    ax_top.set_title(
        "A. External Window W₁ = [0, 21) (Episode 0, start_y = 3, vy = +1; 20 sensor updates + 1 flush; 0 censored actions)",
        loc="left",
        fontsize=10.6,
        fontweight="bold",
        color=SLATE,
        pad=10,
    )
    ax_top.set_xlim(-0.6, 20.75)
    ax_top.set_ylim(-0.7, 13.0)
    ax_top.set_yticks([0, 2, 4, 6, 8, 10])
    ax_top.set_xticks(range(0, 21))
    ax_top.set_xticklabels(
        [f"cut_{c:04d}" if c in (0, 4, 10, 15, 20) else str(c) for c in range(21)],
        fontsize=8.2,
    )
    ax_top.set_ylabel("Court height y", fontsize=9.5, color=SLATE)
    ax_top.grid(axis="y", color=GRID, lw=0.7)
    ax_top.spines[["top", "right"]].set_visible(False)
    ax_top.legend(
        loc="upper center",
        bbox_to_anchor=(0.68, 0.98),
        frameon=True,
        facecolor="white",
        edgecolor=GRID,
        fontsize=8.5,
    )

    # Panel B: Action -> Echo return lineage arcs across W1 = [0, 21)
    ax_mid.axhline(0.0, color="#9ab0b8", lw=1.2, zorder=1)
    for r in w21_rows:
        c = int(r["cut"])
        aid = int(r["action_id"])
        is_fl = r["is_flush"] == "True"
        ax_mid.plot(
            c,
            0.0,
            "D" if is_fl else "o",
            color=RUST if is_fl else SLATE,
            ms=6.0,
            zorder=4,
        )
        if aid > 0 and c in (0, 4, 9, 14, 18):
            ax_mid.text(
                c,
                -0.28,
                f"a={aid}\n(m={r['selected_motor']})",
                ha="center",
                va="top",
                fontsize=7.6,
                color=SLATE,
            )
        elif is_fl:
            ax_mid.text(
                c,
                -0.28,
                "a=0\n(adm=FFF)",
                ha="center",
                va="top",
                fontsize=7.6,
                color=RUST,
            )

        if r["echo_parent_cut"]:
            p_cut = int(r["echo_parent_cut"])
            trav = int(r["return_traversals"])
            arc_color = GREEN if trav == 2 else (GOLD if trav == 1 else RUST)
            arc = FancyArrowPatch(
                (p_cut, 0.04),
                (c, 0.04),
                connectionstyle="arc3,rad=-0.52",
                arrowstyle="-|>,head_length=4,head_width=2.5",
                lw=1.5,
                color=arc_color,
                zorder=3,
            )
            ax_mid.add_patch(arc)
            ax_mid.text(
                0.5 * (p_cut + c),
                0.44,
                f"u={trav}",
                ha="center",
                va="bottom",
                fontsize=7.4,
                fontweight="bold",
                color=arc_color,
            )

    ax_mid.set_title(
        "B. Strict Earlier-Cut Action → Echo Lineage on W₁ = [0, 21)  (every nonzero echo joins cut c−1 → cut c; outer_close = 0)",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        color=SLATE,
        pad=6,
    )
    ax_mid.set_xlim(-0.6, 20.75)
    ax_mid.set_ylim(-0.82, 1.18)
    ax_mid.set_yticks([])
    ax_mid.set_xticks(range(0, 21))
    ax_mid.set_xticklabels([str(c) for c in range(21)], fontsize=8.2)
    ax_mid.spines[["top", "right", "left"]].set_visible(False)
    arc_legend = [
        Line2D([], [], color=GREEN, lw=1.8, label="Echo u = 2 (closer; r_prop = +1)"),
        Line2D([], [], color=RUST, lw=1.8, label="Echo u = 0 (not closer; r_prop = −1)"),
        Line2D([], [], color=GOLD, lw=1.8, label="Flush echo u = 1 (terminal; r_prop = 0)"),
    ]
    ax_mid.legend(
        handles=arc_legend,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.02),
        frameon=True,
        facecolor="white",
        edgecolor=GRID,
        fontsize=8.2,
        ncol=3,
    )

    # Panel C: External Window W2 = [0, 336) (Episodes 0..15) nesting W1 = [0, 21)
    cuts_336 = [int(r["cut"]) for r in w336_rows]
    cum_carriage: list[int] = []
    cum_choice_diff: list[int] = []
    c_car = 0
    c_ch = 0
    normal_step_total_336 = 0
    w336_elig_total = 0
    w336_hits_total = 0
    for r in w336_rows:
        if r["is_flush"] == "False":
            normal_step_total_336 += 1
            if r["changed_by_carriage"] == "True":
                c_car += 1
        if r["motor_choice_changed"] == "True":
            c_ch += 1
        if r["eligible_approach"] == "True":
            w336_elig_total += 1
            if r["realized_interception"] == "True":
                w336_hits_total += 1
        cum_carriage.append(c_car)
        cum_choice_diff.append(c_ch)

    ax_bot.axvspan(
        0,
        21,
        color="#e6f2f5",
        ec=TEAL,
        lw=1.2,
        label="Nested short window W₁ = [0, 21) = W₂ ∩ [0, 21)",
        zorder=1,
    )
    for ep_i in range(1, 16):
        ax_bot.axvline(ep_i * 21, color="#e1e8eb", lw=0.8, zorder=1)

    ax_bot.plot(
        cuts_336,
        cum_carriage,
        color=TEAL,
        lw=2.1,
        label=f"Cumulative changed_by_carriage (normal steps: {c_car} / {normal_step_total_336})",
        zorder=3,
    )
    ax_bot.plot(
        cuts_336,
        cum_choice_diff,
        color=RUST,
        lw=2.0,
        ls="--",
        label=f"Cumulative selected_motor ≠ removed_motor ({c_ch} / {len(w336_rows)})",
        zorder=3,
    )

    for r in w336_rows:
        if r["eligible_approach"] == "True":
            c = int(r["cut"])
            hit = r["realized_interception"] == "True"
            ax_bot.scatter(
                [c],
                [342],
                marker="o" if hit else "x",
                s=42 if hit else 55,
                color=GREEN if hit else RUST,
                lw=1.8,
                zorder=5,
            )
    ax_bot.text(
        24.0,
        368,
        f"Plane approaches across 16 episodes: {w336_hits_total} / {w336_elig_total} intercepts "
        f"(MISS = red ×, HIT = green •)",
        fontsize=8.4,
        color=SLATE,
        va="bottom",
    )

    ax_bot.set_title(
        f"C. External Window W₂ = [0, 336) (Episodes 0..15; {normal_step_total_336} sensor steps + {len(w336_rows) - normal_step_total_336} flushes; reproduces default bounce summary)",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        color=SLATE,
        pad=6,
    )
    ax_bot.set_xlim(-2, 338)
    ax_bot.set_ylim(-12, 415)
    ax_bot.set_xticks([0, 21, 84, 168, 252, 336])
    ax_bot.set_xticklabels(
        ["0 (Ep 0)", "21 (W₁ end)", "84 (Ep 4)", "168 (Ep 8)", "252 (Ep 12)", "336 (W₂ end)"],
        fontsize=8.6,
    )
    ax_bot.set_xlabel("Native accepted boundary cut index", fontsize=9.8, color=SLATE)
    ax_bot.set_ylabel("Cumulative cuts", fontsize=9.5, color=SLATE)
    ax_bot.grid(axis="y", color=GRID, lw=0.7)
    ax_bot.spines[["top", "right"]].set_visible(False)
    ax_bot.legend(
        loc="upper left",
        bbox_to_anchor=(0.08, 0.84),
        frameon=True,
        facecolor="white",
        edgecolor=GRID,
        fontsize=8.4,
    )

    svg1 = out_dir / "net_bounce_two_windows_timeline.svg"
    png1 = out_dir / "net_bounce_two_windows_timeline.png"
    _save_deterministic_svg_and_png(fig1, svg1, png1)
    plt.close(fig1)

    # =========================================================================
    # FIGURE 2: 18 Held-Out Probes & Continuous 32-Episode Carriage Lineage
    # =========================================================================
    starts_ordered = [(1, -1), (1, 1), (4, -1), (4, 1), (7, -1), (7, 1)]
    exp_list = [0, 16, 32]
    heldout_calc = compute_heldout_legend_and_scores(
        probe18_rows, exposures=exp_list, starts=starts_ordered
    )
    lookup_hit = heldout_calc["lookup_hit"]
    exp_labels = heldout_calc["legend_labels"]
    paired_cmp = heldout_calc["paired_comparisons"]

    fig2, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=(13.2, 6.9),
        gridspec_kw={"width_ratios": [1.08, 1.05]},
    )
    fig2.patch.set_facecolor("white")
    fig2.subplots_adjust(left=0.125, right=0.98, top=0.79, bottom=0.16, wspace=0.26)

    fig2.text(
        0.04,
        0.935,
        f"Held-Out Closed-Loop Evaluation ({len(probe18_rows)} Prefix-Reconstructed Episodes = {len(exp_list)} Exposures × {len(starts_ordered)} Starts)",
        fontsize=15.5,
        fontweight="bold",
        color=SLATE,
    )
    fig2.text(
        0.04,
        0.890,
        "Disjoint held-out starts {1, 4, 7} × {−1, +1} vs training starts {3, 6, 9}  ·  "
        "DN02 wire observables with explicit missing_premise boundary on internal relations",
        fontsize=9.6,
        color=MUTED,
    )

    y_positions = list(range(len(starts_ordered)))
    offsets = [-0.22, 0.0, 0.22]
    exp_colors = ["#8da0a6", TEAL, RUST]

    for e_i, exp_val in enumerate(exp_list):
        vals = []
        for sy, vy in starts_ordered:
            h, el = lookup_hit[(exp_val, sy, vy)]
            vals.append(float(Fraction(h, el)))
        ys = [y + offsets[e_i] for y in y_positions]
        ax_left.barh(
            ys,
            vals,
            height=0.19,
            color=exp_colors[e_i],
            edgecolor="white",
            lw=0.6,
            label=exp_labels[e_i],
            zorder=3,
        )
        for y_coord, (sy, vy) in zip(ys, starts_ordered):
            h, el = lookup_hit[(exp_val, sy, vy)]
            frac_val = float(Fraction(h, el))
            ax_left.text(
                frac_val + 0.025,
                y_coord,
                f"{h}/{el}",
                va="center",
                ha="left",
                fontsize=8.3,
                fontweight="bold" if h > 0 else "normal",
                color=SLATE if h > 0 else MUTED,
            )

    ax_left.set_yticks(y_positions)
    ax_left.set_yticklabels(
        [f"start_y={sy}, vy={vy:+d}" for sy, vy in starts_ordered], fontsize=9.1
    )
    ax_left.set_ylim(5.6, -1.15)
    ax_left.set_xlim(0.0, 1.18)
    ax_left.set_xticks([0.0, 0.5, 1.0])
    ax_left.set_xticklabels(["0", "1/2", "1"], fontsize=9.2)
    ax_left.set_xlabel("Interceptions / eligible plane approaches", fontsize=9.6, color=SLATE)
    ax_left.set_title(
        f"A. {len(starts_ordered)} Held-Out Starts per Exposure ({len(probe18_rows)} Total Episodes)",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        color=SLATE,
        pad=10,
    )
    ax_left.grid(axis="x", color=GRID, lw=0.7)
    ax_left.spines[["top", "right"]].set_visible(False)
    ax_left.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor=GRID,
        fontsize=7.6,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    c16_0 = paired_cmp["16_vs_0"]
    c32_0 = paired_cmp["32_vs_0"]
    c32_16 = paired_cmp["32_vs_16"]
    diff_32_16 = Fraction(c32_16["pooled_fraction_difference"])
    if diff_32_16 == 0:
        note_32_16 = "tie on panel; gain missing_premise"
    elif diff_32_16 > 0:
        note_32_16 = "incremental gain"
    else:
        note_32_16 = "deteriorated"
    fig2.text(
        0.04,
        0.032,
        f"Paired cohort differences ({len(starts_ordered)} starts):   "
        f"16 vs 0: {_fmt_signed_fraction_str(c16_0['pooled_fraction_difference'])} ({c16_0['improvements']}↑, {c16_0['ties']}=, {c16_0['deteriorations']}↓)   ·   "
        f"32 vs 0: {_fmt_signed_fraction_str(c32_0['pooled_fraction_difference'])} ({c32_0['improvements']}↑, {c32_0['ties']}=, {c32_0['deteriorations']}↓)   ·   "
        f"32 vs 16: {_fmt_signed_fraction_str(c32_16['pooled_fraction_difference'])} ({c32_16['improvements']}↑, {c32_16['ties']}=, {c32_16['deteriorations']}↓; {note_32_16})",
        fontsize=9.0,
        color=SLATE,
        fontweight="bold",
    )

    ch_labels = [
        "ch 0\n(dy < 0: ball below)",
        "ch 1\n(dy = 0 or flush)",
        "ch 2\n(dy > 0: ball above)",
    ]
    first_half = all672_rows[:336]
    second_half = all672_rows[336:]

    def _count_channel_stats(
        rows_subset: list[dict[str, str]]
    ) -> tuple[list[int], list[int]]:
        op_cnt = [0, 0, 0]
        choice_shift_cnt = [0, 0, 0]
        for r in rows_subset:
            ch = int(r["pulse_channel"])
            ops = [int(x) for x in r["operative_sources"].split(";") if x != ""]
            if ch in ops:
                op_cnt[ch] += 1
            if r["motor_choice_changed"] == "True":
                choice_shift_cnt[ch] += 1
        return op_cnt, choice_shift_cnt

    op_h1, sh_h1 = _count_channel_stats(first_half)
    op_h2, sh_h2 = _count_channel_stats(second_half)

    x_pos = [0, 1, 2]
    w = 0.19
    b1 = ax_right.bar(
        [x - 1.5 * w for x in x_pos],
        op_h1,
        width=w,
        color="#6a9aa8",
        label="Operative source: Cuts [0, 336)",
        zorder=3,
    )
    b2 = ax_right.bar(
        [x - 0.5 * w for x in x_pos],
        op_h2,
        width=w,
        color=TEAL,
        label="Operative source: Cuts [336, 672)",
        zorder=3,
    )
    b3 = ax_right.bar(
        [x + 0.5 * w for x in x_pos],
        sh_h1,
        width=w,
        color="#d98b6c",
        label="Motor shifted (sel ≠ rem): [0, 336)",
        zorder=3,
    )
    b4 = ax_right.bar(
        [x + 1.5 * w for x in x_pos],
        sh_h2,
        width=w,
        color=RUST,
        label="Motor shifted (sel ≠ rem): [336, 672)",
        zorder=3,
    )

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            hv = int(round(bar.get_height()))
            ax_right.text(
                bar.get_x() + bar.get_width() / 2.0,
                hv + 3,
                str(hv),
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=SLATE,
            )

    total_672_cuts = len(all672_rows)
    step_640_cuts = sum(1 for r in all672_rows if r["is_flush"] == "False")
    car_step_672 = sum(
        1
        for r in all672_rows
        if r["is_flush"] == "False" and r["changed_by_carriage"] == "True"
    )
    mot_shift_672 = sum(1 for r in all672_rows if r["motor_choice_changed"] == "True")
    outer_nz_672 = sum(1 for r in all672_rows if int(r["outer_close"]) != 0)
    ax_right.text(
        0.02,
        0.81,
        f"32-episode witness summary ({total_672_cuts} cuts):\n"
        f"• changed_by_carriage (steps): {car_step_672} / {step_640_cuts}\n"
        f"• selected_motor ≠ removed_motor: {mot_shift_672} / {total_672_cuts}\n"
        f"• outer_close ≠ 0 requests: {outer_nz_672} / {total_672_cuts}\n"
        f"• Checkpoint / pruning / B1+ folds: unexposed on DN02 (missing_premise)",
        transform=ax_right.transAxes,
        fontsize=7.6,
        va="top",
        ha="left",
        color=SLATE,
        bbox={
            "boxstyle": "round,pad=0.38",
            "facecolor": "#f7fafb",
            "edgecolor": "#bfd0d6",
        },
    )

    ax_right.set_xticks(x_pos)
    ax_right.set_xticklabels(ch_labels, fontsize=8.5)
    ax_right.set_ylim(0, 345)
    ax_right.set_ylabel("Accepted boundary cuts", fontsize=9.5, color=SLATE)
    ax_right.set_title(
        "B. Channel Operativity & Motor Shifts Across Exposures",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        color=SLATE,
        pad=10,
    )
    ax_right.grid(axis="y", color=GRID, lw=0.7)
    ax_right.spines[["top", "right"]].set_visible(False)
    ax_right.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor=GRID,
        fontsize=7.4,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    svg2 = out_dir / "net_bounce_heldout_and_lineage.svg"
    png2 = out_dir / "net_bounce_heldout_and_lineage.png"
    _save_deterministic_svg_and_png(fig2, svg2, png2)
    plt.close(fig2)

    return {
        "two_windows_svg": svg1,
        "two_windows_png": png1,
        "heldout_lineage_svg": svg2,
        "heldout_lineage_png": png2,
    }


def execute_all_suites(
    artifacts_dir: Path = DEFAULT_DELIVERY_ARTIFACTS_DIR,
    protocol_fixture_path: Path | None = DEFAULT_PROTOCOL_FIXTURE,
) -> dict[str, Any]:
    """Run Suites A, B, C, and D end-to-end across exposures 0, 16, 32 and 6 disjoint held-out
    starts (18 total held-out probe episodes), emitting deterministic row-derived evidence artifacts.
    """
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env_meta = collect_environment_metadata()
    suite_a = run_suite_a_protocol_and_rejection(
        artifacts_dir=out_dir, protocol_fixture_path=protocol_fixture_path
    )
    suite_b = run_suite_b_training_passivity_and_windows(artifacts_dir=out_dir)
    suite_c = run_suite_c_held_out_probes(suite_b, artifacts_dir=out_dir)
    figs = render_figures_from_saved_artifacts(out_dir)
    heldout_calc = compute_heldout_legend_and_scores(suite_c["probe_runs"])

    master_manifest = {
        "acceptance_id": "NET",
        "environment": env_meta,
        "experiment_design_and_denominators": {
            "continuous_training_episodes": 32,
            "evaluated_exposures_episodes": list(TRAINING_EXPOSURES),
            "held_out_starts": [list(s) for s in heldout_calc["starts_ordered"]],
            "held_out_starts_per_exposure": len(heldout_calc["starts_ordered"]),
            "total_held_out_episodes_across_exposures": len(suite_c["probe_runs"]),
            "scores_by_exposure": {
                k: f"{v['hits']}/{v['eligible_approaches']} = {v['pooled_hit_fraction']}"
                for k, v in heldout_calc["pooled_by_exposure"].items()
            },
            "exposure_16_and_32_tie_on_panel": (
                heldout_calc["paired_comparisons"]["32_vs_16"][
                    "pooled_fraction_difference"
                ]
                == "0"
            ),
            "improvement_over_fresh_e0_demonstrated": (
                heldout_calc["paired_comparisons"]["16_vs_0"]["positive_cohort_gain"]
                and heldout_calc["paired_comparisons"]["32_vs_0"]["positive_cohort_gain"]
            ),
            "missing_premise_and_unexercised_scope": list(
                suite_c["missing_premise_boundaries"].keys()
            ),
        },
        "figure_legend_labels": heldout_calc["legend_by_exposure"],
        "suite_a": suite_a,
        "suite_b": suite_b["summary"],
        "suite_c": {k: v for k, v in suite_c.items() if k != "probe_runs"},
        "figures": {
            k: {
                "path": str(p.name),
                "bytes": p.stat().st_size,
                "sha256": _sha256_file(p),
            }
            for k, p in figs.items()
        },
    }
    (out_dir / "r04_net_master_summary.json").write_text(
        json.dumps(master_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return master_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_DELIVERY_ARTIFACTS_DIR,
        help="Output directory for NET binary captures, sidecars, tables, and figures",
    )
    parser.add_argument(
        "--protocol-fixture",
        type=Path,
        default=DEFAULT_PROTOCOL_FIXTURE,
        help="Optional path to fixtures/net_protocol_cases.json for cross-verification",
    )
    args = parser.parse_args(argv)
    manifest = execute_all_suites(
        artifacts_dir=args.artifacts_dir,
        protocol_fixture_path=args.protocol_fixture,
    )
    print(
        json.dumps(
            {
                "acceptance_id": manifest["acceptance_id"],
                "passivity_stream_sha256": manifest["suite_b"]["passivity"][
                    "arm_on_stream_sha256"
                ],
                "pooled_held_out": manifest["suite_c"]["pooled_by_exposure"],
                "paired_differences": {
                    k: v["pooled_fraction_difference"]
                    for k, v in manifest["suite_c"]["paired_comparisons"].items()
                },
                "figures": manifest["figures"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
