"""Live ZeroMQ compatibility and transaction checks, using the real Dec host."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile

import zmq


LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6),
         (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


def tick(gid, board, last):
    winner = next((board[a] for a, b, c in LINES
                   if board[a] != "." and board[a] == board[b] == board[c]), None)
    outcome = winner if winner else ("draw" if "." not in board else None)
    side = "X" if board.count("X") == board.count("O") else "O"
    alpha = [["ttt", "board", "".join(board)], ["ttt", "turn", "terminal" if outcome else side]]
    if not outcome:
        alpha.extend(["ttt", "legal-cell", i] for i, mark in enumerate(board) if mark == ".")
    if last is not None:
        alpha.append(["ttt", "last-move", board[last], last])
    if outcome:
        alpha.append(["ttt", "outcome", outcome])
    return {"game": "tic-tac-toe", "cmd": "tick", "game_id": gid,
            "request_move": not outcome, "alpha": alpha}, side, outcome


def exercise(sock, direct, children):
    ids = {}
    def request(obj):
        sock.send_json(obj)
        return sock.recv_json()
    def encode(tag):
        return ids.setdefault(tuple(tag), len(ids) + 1)
    def cmd(line):
        direct.stdin.write(line + "\n")
        direct.stdin.flush()
        answer = direct.stdout.readline().split()
        assert len(answer) == 75 and answer[0] == "OK", answer
        return list(map(int, answer[1:]))
    def rejected(obj):
        reply = request(obj)
        assert reply.get("error") and reply["move_node"] is None, reply
    historical = ["bj", 4, "hand", 12]
    assert request({"cmd": "tick", "game": "bj", "alpha": [historical]}) == {"move_node": None}
    encode(historical)
    summary = {"moves": 0, "games": [], "retries": 0, "rejected": 0}
    assert children() in (None, ()), "unexpected native process before tic-tac-toe"
    child_id = None
    previous_gid = None
    for gid in ["first", 42, "third", "fourth"]:
        board = ["."] * 9
        last = None
        moves = []
        status = cmd("status" if previous_gid is None else "next")
        while True:
            req, side, outcome = tick(gid, board, last)
            if last is not None:
                wrong_result = "O" if outcome == "X" else "X"
                bad_tags = [tag for tag in req["alpha"] if tag[1] != "outcome"]
                bad = {**req, "alpha": bad_tags + [["ttt", "outcome", wrong_result]]}
                rejected(bad)
                summary["rejected"] += 1
            reply = request(req)
            procs = children()
            if procs is not None:
                assert len(procs) == 1
                child_id = procs if child_id is None else child_id
                assert procs == child_id
            assert request(req) == reply
            summary["retries"] += 1
            for tag in req["alpha"]:
                encode(tag)
            if last is None:
                inconsistent = {**req, "alpha": [tag for tag in req["alpha"] if tag != ["ttt", "legal-cell", 0]]}
                rejected(inconsistent)
                summary["rejected"] += 1
                if previous_gid is not None:
                    retired, _, _ = tick(previous_gid, board, last)
                    rejected(retired)
                    summary["rejected"] += 1
                foreign, _, _ = tick("interleaved", board, last)
                rejected(foreign)
                summary["rejected"] += 1
            if outcome:
                assert reply == {"move_node": None}, reply
                assert {1: "X", -1: "O", 0: "draw"}[status[3]] == outcome
                same_id_restart, _, _ = tick(gid, ["."] * 9, None)
                rejected(same_id_restart)
                summary["rejected"] += 1
                assert request(req) == reply
                summary["retries"] += 1
                summary["games"].append({"moves": moves, "outcome": outcome})
                break
            cell = status[5]
            assert reply == {"move_cell": cell, "move_node": ids[("ttt", "legal-cell", cell)]}
            assert board[cell] == "."
            board[cell] = side
            moves.append(cell)
            status = cmd(f"play {cell}")
            summary["moves"] += 1
            last = cell
        previous_gid = gid
    if child_id is not None:
        os.kill(int(child_id[0]), signal.SIGKILL)
        for _ in range(2):
            failed = request(req)
            assert failed == {"error": "Dec host unavailable", "move_node": None}, failed
        assert request({"cmd": "tick", "game": "bj", "alpha": [historical]}) == {"move_node": None}
        summary["native_loss_rejected_without_restart"] = True
    summary["same_daemon_child"] = True if child_id is not None else None
    summary["legacy_unrelated_game_null"] = True
    summary["direct_host_output_matched_each_move"] = True
    print(json.dumps(summary, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    root = args.checkout.resolve()
    env = {**os.environ, "PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1"}
    source = env.get("AOD_NET_DEC", root / "game" / "net.dec")
    host, stdlib = env["AOD_NET_HOST"], env["AOD_NET_STDLIB"]
    with tempfile.TemporaryDirectory(prefix="aod-net-ttt-") as tmp, zmq.Context() as ctx:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        with subprocess.Popen([sys.executable, "-c", "from aodnet import run_daemon; run_daemon()", "--port", str(port),
                               "--ssd_path", tmp + "/db"], env=env, stdout=subprocess.DEVNULL) as daemon:
            def children():
                path = Path(f"/proc/{daemon.pid}/task/{daemon.pid}/children")
                if path.exists():
                    return tuple(path.read_text().split())
                rows = subprocess.check_output(["ps", "-A", "-o", "pid=", "-o", "ppid="], text=True)
                return tuple(row.split()[0] for row in rows.splitlines() if int(row.split()[1]) == daemon.pid)
            try:
                with ctx.socket(zmq.REQ) as sock, subprocess.Popen(
                        [host, source, stdlib], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as direct:
                    sock.linger = 0
                    sock.rcvtimeo = sock.sndtimeo = 30000
                    sock.connect(f"tcp://127.0.0.1:{port}")
                    try:
                        exercise(sock, direct, children)
                    finally:
                        direct.stdin.close()
            finally:
                daemon.terminate()
                daemon.wait(timeout=10)


if __name__ == "__main__":
    main()
