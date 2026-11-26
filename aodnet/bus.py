"""Pure-stdlib DN02 transport client to the universal Pure-Wave kernel/daemon.dec."""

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
KERNEL_DAEMON_DEC = REPO_ROOT / "kernel" / "daemon.dec"


def _resolve_aod_dec_paths():
    dec_root = os.environ.get("AOD_DEC")
    candidates = []
    if dec_root:
        candidates.append(Path(dec_root))
    candidates.append(REPO_ROOT.parent / "aod-dec")

    for cand in candidates:
        stdlib = cand / "stdlib"
        for profile in ("release", "debug"):
            aodc = cand / "target" / profile / "aodc"
            if aodc.is_file() and os.access(aodc, os.X_OK) and stdlib.is_dir():
                return aodc, stdlib

    raise RuntimeError(
        "Could not locate built aodc binary and stdlib; set AOD_DEC=/path/to/aod-dec"
    )


def _read_exact(read_fn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = read_fn(n - len(buf))
        if not chunk:
            raise EOFError("unexpected EOF on DN02 stream")
        buf += chunk
    return bytes(buf)


class OperativeBusSession:
    """Client session speaking length-prefixed DN02 binary frames to kernel/daemon.dec."""

    def __init__(self, tcp_addr=None, fuel=500_000_000):
        self.process = None
        self.sock = None
        if tcp_addr is not None:
            self.sock = socket.create_connection(tcp_addr, timeout=10.0)
        else:
            kernel_bin = os.environ.get("AOD_KERNEL_BIN")
            if kernel_bin:
                cmd = [kernel_bin]
            else:
                aodc, stdlib = _resolve_aod_dec_paths()
                cmd = [
                    str(aodc),
                    "run",
                    "--fuel",
                    str(fuel),
                    "--stdlib",
                    str(stdlib),
                    "--mount",
                    "stdio:/net/bus",
                    str(KERNEL_DAEMON_DEC),
                ]
            self.process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _send_frame(self, payload):
        framed = struct.pack("<I", len(payload)) + payload
        if self.sock is not None:
            self.sock.sendall(framed)
        else:
            self.process.stdin.write(framed)
            self.process.stdin.flush()

    def _recv_frame(self):
        if self.sock is not None:
            hdr = _read_exact(self.sock.recv, 4)
            (length,) = struct.unpack("<I", hdr)
            return _read_exact(self.sock.recv, length)
        hdr = _read_exact(self.process.stdout.read, 4)
        (length,) = struct.unpack("<I", hdr)
        return _read_exact(self.process.stdout.read, length)

    def init_net(self, motor_count, c3_cap=3, win_len=5, max_relations=64, mindful_reflex=True):
        self._send_frame(
            pack_dn02_init(motor_count, c3_cap, win_len, max_relations, mindful_reflex)
        )
        reply = unpack_dn02_motor(self._recv_frame())
        if not reply["status_ok"]:
            raise RuntimeError("kernel/daemon.dec rejected DN02 init spec")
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
            raise RuntimeError("kernel/daemon.dec rejected DN02 boundary frame")
        return reply

    def shutdown_server(self):
        self._send_frame(pack_dn02_shutdown())
        return unpack_dn02_motor(self._recv_frame())

    def close(self):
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
