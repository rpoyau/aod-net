"""Exact Dec sensor–motor entry points for legacy `aodnet.games` modules."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess


REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_aodc_and_stdlib() -> tuple[Path, Path]:
    aod_dec = os.environ.get("AOD_DEC")
    aodc_env = os.environ.get("AODC")
    stdlib_env = os.environ.get("AOD_NET_STDLIB") or os.environ.get("AOD_STDLIB_DIR")
    if aodc_env and stdlib_env:
        return Path(aodc_env), Path(stdlib_env)
    if aod_dec:
        dec_root = Path(aod_dec)
        for profile in ("release", "debug"):
            cand = dec_root / "target" / profile / "aodc"
            if cand.is_file():
                return cand, Path(stdlib_env) if stdlib_env else dec_root / "stdlib"
    sibling = REPO_ROOT.parent / "aod-dec"
    for profile in ("release", "debug"):
        cand = sibling / "target" / profile / "aodc"
        if cand.is_file():
            return cand, Path(stdlib_env) if stdlib_env else sibling / "stdlib"
    raise RuntimeError("set AOD_DEC (or AODC and AOD_NET_STDLIB) to run native Dec motor controllers")


def run_motor_controller(dec_stem: str, game_tag: str) -> list[int]:
    parser = argparse.ArgumentParser(description=f"Run exact Dec {dec_stem} sensor–motor controller.")
    parser.add_argument("--mode", choices=("run", "jit"), default="run")
    parser.add_argument("--zmq-port", default=None, help="Optional ZeroMQ daemon port for legacy tick forwarding.")
    args = parser.parse_args()

    aodc, stdlib = resolve_aodc_and_stdlib()
    source = REPO_ROOT / "motors" / f"{dec_stem}.dec"
    cmd = [str(aodc), args.mode]
    if args.mode == "jit":
        cmd.append("-O2")
    cmd.extend(["--fuel", "20000000", "--stdlib", str(stdlib), str(source)])
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    emitted = [int(x) for x in lines[:-1] if x.lstrip("-").isdigit()]

    if args.zmq_port is not None:
        import zmq

        with zmq.Context() as ctx, ctx.socket(zmq.REQ) as sock:
            sock.connect(f"tcp://127.0.0.1:{args.zmq_port}")
            alpha = [[game_tag, 1, "dec_emits", *emitted]]
            sock.send_json({"cmd": "tick", "game": game_tag, "game_id": 1, "alpha": alpha, "request_move": False})
            sock.recv_json()

    print(f"[{game_tag}] {dec_stem}.dec -> {lines}")
    return emitted
