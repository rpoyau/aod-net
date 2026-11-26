"""Legacy tick transport for one live Dec net. All game transitions run in Dec."""
import os
from pathlib import Path
import subprocess
from typing import NamedTuple

from .packed import pack_trits, unpack_trits


MARK = {1: "X", -1: "O", 0: "."}
DIGIT = {mark: digit for digit, mark in MARK.items()}
RESULT = {1: "X", -1: "O", 0: "draw"}


class TickError(ValueError):
    pass


class Status(NamedTuple):
    side: int
    outcome: int
    last: int
    choice: int
    board: bytes


def parse_tick(request):
    gid = request.get("game_id")
    ask = request.get("request_move")
    tags = request.get("alpha")
    if (request.get("cmd") != "tick" or type(gid) not in (str, int)
            or type(ask) is not bool or not isinstance(tags, list)):
        raise TickError("invalid tic-tac-toe tick")
    fields, legal = {}, set()
    for tag in tags:
        if not isinstance(tag, list) or len(tag) < 3 or tag[0] != "ttt":
            raise TickError("invalid tic-tac-toe tag")
        key, args = tag[1], tag[2:]
        if key == "legal-cell":
            if len(args) != 1 or type(args[0]) is not int or args[0] not in range(9) or args[0] in legal:
                raise TickError("invalid legal-cell tag")
            legal.add(args[0])
        elif key in ("board", "turn", "outcome"):
            if key in fields or len(args) != 1 or not isinstance(args[0], str):
                raise TickError("invalid or duplicate board, turn or outcome tag")
            fields[key] = args[0]
        elif key == "last-move":
            if (key in fields or len(args) != 2 or args[0] not in ("X", "O")
                    or type(args[1]) is not int or args[1] not in range(9)):
                raise TickError("invalid last-move tag")
            fields[key] = tuple(args)
        else:
            raise TickError("unknown tic-tac-toe tag")
    board = fields.get("board", "")
    if len(board) != 9 or any(mark not in ".XO" for mark in board):
        raise TickError("invalid board encoding")
    fields["board"] = pack_trits(DIGIT[mark] for mark in board)
    return gid, ask, fields, legal


def verify_observation(status, ask, fields, legal):
    board = unpack_trits(status.board, 9)
    terminal = status.outcome != 2
    turn = "terminal" if terminal else MARK[status.side]
    outcome = RESULT[status.outcome] if terminal else None
    expected_legal = set() if terminal else {i for i, digit in enumerate(board) if digit == 0}
    last = status.last
    if fields["board"] != status.board or fields.get("turn") != turn or fields.get("outcome") != outcome:
        raise TickError("observation disagrees with Dec board, turn or outcome")
    if legal != expected_legal or (ask and terminal):
        raise TickError("legal contacts or move request disagree with Dec state")
    if "last-move" in fields and (last < 0 or fields["last-move"] != (MARK[board[last]], last)):
        raise TickError("last-move tag disagrees with Dec state")


class TicTacToe:
    def __init__(self):
        self.process = None
        self.game_id = None
        self.opening = None
        self.completed_ids = set()

    def command(self, cmd):
        if self.process is None:
            host = os.environ.get("AOD_NET_HOST")
            stdlib = os.environ.get("AOD_NET_STDLIB")
            if not host or not stdlib:
                raise TickError("tic-tac-toe requires AOD_NET_HOST and AOD_NET_STDLIB")
            default_source = Path(__file__).resolve().parents[1] / "game" / "net.dec"
            source = os.environ.get("AOD_NET_DEC", default_source)
            try:
                self.process = subprocess.Popen([host, source, stdlib], stdin=subprocess.PIPE,
                                                stdout=subprocess.PIPE, text=True, bufsize=1)
            except OSError as exc:
                raise TickError("cannot start Dec host") from exc
        try:
            self.process.stdin.write(cmd + "\n")
            self.process.stdin.flush()
            reply = self.process.stdout.readline()
        except (BrokenPipeError, OSError) as exc:
            raise TickError("Dec host unavailable") from exc
        parts = reply.split()
        if not parts:
            raise TickError("Dec host unavailable")
        if parts[0] == "ERR":
            raise TickError("Dec host rejected transition")
        if parts[0] != "OK" or len(parts) != 75:
            raise TickError("invalid Dec host response")
        try:
            values = [int(item) for item in parts[1:]]
            side, outcome, last, choice = values[2:6]
            if side not in (-1, 1) or outcome not in (-1, 0, 1, 2) or last not in range(-1, 9):
                raise ValueError("invalid board status")
            if choice not in (range(9) if outcome == 2 else (-1,)):
                raise ValueError("invalid returned cell")
            return Status(side, outcome, last, choice, pack_trits(values[8:17]))
        except ValueError as exc:
            raise TickError("invalid Dec host response") from exc

    def tick(self, request):
        gid, ask, fields, legal = parse_tick(request)
        if gid in self.completed_ids:
            raise TickError("retired game_id")
        status = self.command("status")
        board = fields["board"]
        if self.opening is None:
            self.opening = status
        if gid != self.game_id:
            if self.game_id is not None and status.outcome == 2:
                raise TickError("another game is active")
            verify_observation(self.opening, ask, fields, legal)
            if self.game_id is not None:
                status = self.command("next")
                self.completed_ids.add(self.game_id)
            self.game_id = gid

        if board != status.board:
            previous = unpack_trits(status.board, 9)
            observed = unpack_trits(board, 9)
            changed = [i for i in range(9) if observed[i] != previous[i]]
            if len(changed) != 1:
                raise TickError("observation must advance exactly one cell")
            cell = changed[0]
            preview = self.command(f"peek {cell}")
            verify_observation(preview, ask, fields, legal)
            status = self.command(f"play {cell}")
        else:
            verify_observation(status, ask, fields, legal)
        return status.choice if ask else None

    def close(self):
        if self.process is not None:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            self.process.stdout.close()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait()
