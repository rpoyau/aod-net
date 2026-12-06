"""Pure-stdlib DN02 transport client to stage2_num/dn02_kernel_daemon.dec."""

import os
from pathlib import Path
import socket
import struct
import subprocess

from .packed import (
    pack_dn02_boundary,
    pack_dn02_init,
    pack_dn02_shutdown,
    unpack_dn02_motor,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE2_BUILD_SCRIPT = REPO_ROOT / "stage2_num" / "build_stage2.sh"
STAGE2_KERNEL_DEC = REPO_ROOT / "stage2_num" / "dn02_kernel_daemon.dec"
STAGE2_KERNEL_CACHE = REPO_ROOT / "target" / "stage2_dn02_kernel"


def _resolve_aod_dec_root():
    candidates = []
    for env_key in ("AOD_ROOT", "AOD_DEC"):
        env_val = os.environ.get(env_key)
        if env_val:
            candidates.append(Path(env_val))
    candidates.append(REPO_ROOT.parent / "aod")

    for raw_cand in candidates:
        cand = raw_cand.expanduser().resolve()
        if cand.name == "dec":
            cand = cand.parent
        if (cand / "dec" / "BOOTSTRAP_SEED.json").is_file() and (
            cand / "dec" / "src" / "dec.dec"
        ).is_file():
            return cand

    raise RuntimeError(
        "Could not locate canonical aod checkout with dec/BOOTSTRAP_SEED.json and dec/src/dec.dec; set AOD_ROOT=/path/to/aod"
    )


def ensure_stage2_kernel_bin():
    """Compile (or reuse cached) static libc-free stage2 ELF64 binary for dn02_kernel_daemon.dec."""
    kernel_bin = os.environ.get("AOD_KERNEL_BIN")
    if kernel_bin:
        return Path(kernel_bin)
    dec_root = _resolve_aod_dec_root()
    compiler_src = dec_root / "dec" / "src" / "dec.dec"
    newest_input = max(STAGE2_KERNEL_DEC.stat().st_mtime, compiler_src.stat().st_mtime)
    if (
        STAGE2_KERNEL_CACHE.is_file()
        and os.access(STAGE2_KERNEL_CACHE, os.X_OK)
        and STAGE2_KERNEL_CACHE.stat().st_mtime >= newest_input
    ):
        return STAGE2_KERNEL_CACHE
    subprocess.run(
        [str(STAGE2_BUILD_SCRIPT), str(dec_root), str(STAGE2_KERNEL_CACHE)],
        check=True,
    )
    return STAGE2_KERNEL_CACHE


def _read_exact(read_fn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = read_fn(n - len(buf))
        if not chunk:
            raise EOFError("unexpected EOF on DN02 stream")
        buf += chunk
    return bytes(buf)


class OperativeBusSession:
    """Client session speaking length-prefixed DN02 binary frames to stage2_num/dn02_kernel_daemon.dec."""

    def __init__(
        self,
        tcp_addr=None,
        unix_path=None,
        fuel=500_000_000,
        frame_tap=None,
        capture_frames=False,
    ):
        del fuel  # self-hosted stage2 ELF64 executes natively without a VM fuel cap
        self.process = None
        self.sock = None
        self._frame_tap = frame_tap
        self._capture_frames = bool(capture_frames)
        self.captured_frames = []
        self._session_ordinal = 0
        self._tx_ordinal = 0
        self._rx_ordinal = 0
        self._stream_byte_offset = 0
        self._tx_byte_offset = 0
        self._rx_byte_offset = 0
        self._last_tx_record = None
        self._last_rx_record = None
        self.termination = None

        if unix_path is not None:
            self.transport = "unix"
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(10.0)
            sock.connect(str(unix_path))
            self.sock = sock
        elif tcp_addr is not None:
            self.transport = "tcp"
            self.sock = socket.create_connection(tcp_addr, timeout=10.0)
        else:
            self.transport = "stdio"
            kernel_bin = ensure_stage2_kernel_bin()
            self.process = subprocess.Popen(
                [str(kernel_bin)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _record_frame(self, direction, framed, payload):
        framed_len = len(framed)
        payload_len = len(payload)
        kind = payload[4] if payload_len >= 5 and payload[:4] == b"DN02" else None
        if direction == "tx":
            dir_ord = self._tx_ordinal
            dir_off = self._tx_byte_offset
            self._tx_ordinal += 1
            self._tx_byte_offset += framed_len
        else:
            dir_ord = self._rx_ordinal
            dir_off = self._rx_byte_offset
            self._rx_ordinal += 1
            self._rx_byte_offset += framed_len

        rec = {
            "direction": direction,
            "ordinal": self._session_ordinal,
            "dir_ordinal": dir_ord,
            "stream_offset": self._stream_byte_offset,
            "dir_offset": dir_off,
            "framed_length": framed_len,
            "payload_length": payload_len,
            "kind": kind,
            "framed_bytes": framed,
            "payload_bytes": payload,
        }
        self._session_ordinal += 1
        self._stream_byte_offset += framed_len
        if direction == "tx":
            self._last_tx_record = rec
        else:
            self._last_rx_record = rec
        if self._capture_frames:
            self.captured_frames.append(rec)
        if self._frame_tap is not None:
            self._frame_tap(rec)
        return rec

    def _send_framed_bytes(self, framed, payload):
        if self.sock is not None:
            self.sock.sendall(framed)
        else:
            self.process.stdin.write(framed)
            self.process.stdin.flush()
        return self._record_frame("tx", framed, payload)

    def _send_frame(self, payload):
        raw_payload = bytes(payload)
        framed = struct.pack("<I", len(raw_payload)) + raw_payload
        return self._send_framed_bytes(framed, raw_payload)

    def _recv_framed(self):
        if self.sock is not None:
            hdr = _read_exact(self.sock.recv, 4)
            (length,) = struct.unpack("<I", hdr)
            payload = _read_exact(self.sock.recv, length)
        else:
            hdr = _read_exact(self.process.stdout.read, 4)
            (length,) = struct.unpack("<I", hdr)
            payload = _read_exact(self.process.stdout.read, length)
        framed = hdr + payload
        rec = self._record_frame("rx", framed, payload)
        return framed, payload, rec

    def _recv_frame(self):
        _framed, payload, _rec = self._recv_framed()
        return payload

    def _exchange_raw(self, payload_or_framed, *, already_framed=False):
        if already_framed:
            framed_in = bytes(payload_or_framed)
            if len(framed_in) < 4:
                raise ValueError("framed DN02 input shorter than 4-byte length prefix")
            (decl_len,) = struct.unpack("<I", framed_in[:4])
            if decl_len != len(framed_in) - 4:
                raise ValueError("framed DN02 length prefix does not match payload size")
            tx_payload = framed_in[4:]
            tx_rec = self._send_framed_bytes(framed_in, tx_payload)
        else:
            tx_payload = bytes(payload_or_framed)
            tx_rec = self._send_frame(tx_payload)
        rx_framed, rx_payload, rx_rec = self._recv_framed()
        motor = unpack_dn02_motor(rx_payload)
        return {
            **motor,
            "motor": dict(motor),
            "tx_framed": tx_rec["framed_bytes"],
            "tx_payload": tx_rec["payload_bytes"],
            "rx_framed": rx_framed,
            "rx_payload": rx_payload,
            "tx_meta": tx_rec,
            "rx_meta": rx_rec,
        }

    def init_net_raw(self, motor_count, c3_cap=3, win_len=5, max_relations=64, mindful_reflex=True):
        return self._exchange_raw(
            pack_dn02_init(motor_count, c3_cap, win_len, max_relations, mindful_reflex),
            already_framed=False,
        )

    def send_raw_boundary(self, boundary_bytes, *, already_framed=False):
        """Send a raw DN02 boundary frame and return raw + decoded motor reply without raising on status_ok=False."""
        return self._exchange_raw(boundary_bytes, already_framed=already_framed)

    def step_raw(self, pulses, admissible, action_echo_id=0, return_traversals=0, outer_close=0):
        """Pack and send a DN02 boundary frame, returning raw + decoded motor reply even when status_ok is False."""
        return self.send_raw_boundary(
            pack_dn02_boundary(
                pulses,
                admissible,
                action_echo_id=action_echo_id,
                return_traversals=return_traversals,
                outer_close=outer_close,
            ),
            already_framed=False,
        )

    def shutdown_server_raw(self):
        res = self._exchange_raw(pack_dn02_shutdown(), already_framed=False)
        self.termination = "dn02_kind_255_shutdown"
        return res

    def init_net(self, motor_count, c3_cap=3, win_len=5, max_relations=64, mindful_reflex=True):
        self._send_frame(
            pack_dn02_init(motor_count, c3_cap, win_len, max_relations, mindful_reflex)
        )
        reply = unpack_dn02_motor(self._recv_frame())
        if not reply["status_ok"]:
            raise RuntimeError("stage2_num/dn02_kernel_daemon.dec rejected DN02 init spec")
        return reply

    def step(self, pulses, admissible, action_echo_id=0, return_traversals=0, outer_close=0):
        self._send_frame(
            pack_dn02_boundary(
                pulses,
                admissible,
                action_echo_id=action_echo_id,
                return_traversals=return_traversals,
                outer_close=outer_close,
            )
        )
        reply = unpack_dn02_motor(self._recv_frame())
        if not reply["status_ok"]:
            raise RuntimeError("stage2_num/dn02_kernel_daemon.dec rejected DN02 boundary frame")
        return reply

    def shutdown_server(self):
        self._send_frame(pack_dn02_shutdown())
        self.termination = "dn02_kind_255_shutdown"
        return unpack_dn02_motor(self._recv_frame())

    def close(self):
        if self.termination == "dn02_kind_255_shutdown":
            self.termination = "dn02_kind_255_shutdown_then_close"
        elif self.termination is None:
            self.termination = "stream_close"
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None
        if self.process is not None:
            proc = self.process
            self.process = None
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.stdout.close()
            except OSError:
                pass
            try:
                proc.stderr.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
