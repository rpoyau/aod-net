"""Orthodox FIDE Chess Watcher, Multiscale Phase Recognition & Buried-Text Curriculum.

Pure `NOT-SELF` environment and curriculum adapter for `UnifiedTieredEngine` (`kernel/unified.dec`).
Zero chess rules, zero board evaluations, and zero floats ever enter `SELF`:

- **FIDE Chess Referee (`ChessState`, `legal_moves`, `apply_move`, `replay_game`):**
  Verifies every watched game move-by-move under Orthodox FIDE legality (castling, en passant,
  promotions, pins, checks).
- **Leak-Free Orthogonal Board-Sensor Ports (`PORT_CHESS_STRUCTURE`, `PORT_CHESS_DEVELOPMENT`,
  `PORT_CHESS_BOARD`, `PORT_CHESS_MATERIAL`):**
  Never leaks phase labels or move/ply numbers into `SELF`. Every sensor emits a single raw
  observable integer (`non_pawn_pieces` tier, back-rank development state, per-FEN placement
  hash, and raw queen count `0/1/2`). Placing the novel per-FEN contact (`PORT_CHESS_BOARD`)
  right before the shared terminal queen-count port (`PORT_CHESS_MATERIAL`) blocks `B0` depth >= 2
  memorization on unseen games while ensuring no single port solves all three phases alone —
  requiring genuine cross-port `B1`/`B2` folding (`Fold↑`).
- **Buried-Text Corpus & Mechanism (a) vs. (b) Benchmarks:**
  Streams multi-paragraph prose with Opening/Middlegame/Endgame principles buried hundreds to
  thousands of tokens behind `M^C = 32`, comparing direct `M^C` co-occurrence against two-step
  endogenous recall (`Board -> B1/B2 Phase Fold -> Phase Prompt -> .t3b Buried Text -> Move`).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

from aodnet.curriculum import GAME_INSTRUCTIONS, KINDERGARTEN_READERS
from aodnet.unified import (
    PORT_BOOK_TEXT,
    PORT_CHESS_BOARD,
    PORT_CHESS_DEVELOPMENT,
    PORT_CHESS_MATERIAL,
    PORT_CHESS_STRUCTURE,
    PORT_MISLEADING_ADVICE,
    PairwiseBracketActuator,
    UnifiedDecisionResult,
    UnifiedTieredEngine,
)

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# Phase action IDs chosen by SELF (SELF never knows what these integer labels mean)
PHASE_OPENING = 101
PHASE_MIDDLEGAME = 102
PHASE_ENDGAME = 103
PHASE_ACTIONS: tuple[int, int, int] = (PHASE_OPENING, PHASE_MIDDLEGAME, PHASE_ENDGAME)
PHASE_NAMES: dict[int, str] = {
    PHASE_OPENING: "opening",
    PHASE_MIDDLEGAME: "middlegame",
    PHASE_ENDGAME: "endgame",
}

# Pure observable board-sensor contact IDs (zero ply, zero phase labels)
C_QUEENS_0 = 31_000
C_QUEENS_1 = 31_001
C_QUEENS_2 = 31_002
C_MAT_LOW = 31_010     # <= 4 non-pawn/non-king pieces
C_MAT_MID = 31_011     # 5..9 non-pawn/non-king pieces
C_MAT_FULL = 31_012    # >= 10 non-pawn/non-king pieces

C_DEV_HOME_HIGH = 32_000  # >= 4 minor pieces on home squares
C_DEV_HOME_MID = 32_001   # 2..3 minor pieces on home squares
C_DEV_HOME_LOW = 32_002   # <= 1 minor piece on home squares
C_KING_HOME = 32_010      # both kings uncastled on home rank center (e1/e8)
C_KING_SHELTERED = 32_011 # at least one king castled/flank on back ranks, neither central
C_KING_ACTIVE = 32_012    # at least one king active in central ranks 3..6

C_STRUCT_QUIET_BACK_RANK = 33_000
C_STRUCT_CENTER_TENSION = 33_001
C_STRUCT_PASSED_OR_ACTIVE_KING = 33_002

# Pure mechanical legal-move geometry classes (zero board evaluation)
MOVE_GEOM_DEVELOP_CASTLE = 11
MOVE_GEOM_MIDDLE_ATTACK = 12
MOVE_GEOM_ENDGAME_MARCH = 13
MOVE_GEOM_PASSIVE_EDGE = 14

PHASE_EXPECTED_MOVE_GEOM: dict[int, int] = {
    PHASE_OPENING: MOVE_GEOM_DEVELOP_CASTLE,
    PHASE_MIDDLEGAME: MOVE_GEOM_MIDDLE_ATTACK,
    PHASE_ENDGAME: MOVE_GEOM_ENDGAME_MARCH,
}

# Buried Chess phase principles & prompts
PHASE_PROMPTS: dict[int, str] = {
    PHASE_OPENING: "chess phase opening rule",
    PHASE_MIDDLEGAME: "chess phase middlegame rule",
    PHASE_ENDGAME: "chess phase endgame rule",
}

BURIED_CHESS_PHASE_RULES: dict[int, str] = {
    PHASE_OPENING: "chess phase opening rule develop minor pieces and castle king",
    PHASE_MIDDLEGAME: "chess phase middlegame rule coordinate rooks and attack enemy flanks",
    PHASE_ENDGAME: "chess phase endgame rule activate king and push passed pawn",
}

BURIED_PHASE_EXPECTED_CONTINUATIONS: dict[int, str] = {
    PHASE_OPENING: "develop minor pieces and castle king",
    PHASE_MIDDLEGAME: "coordinate rooks and attack enemy flanks",
    PHASE_ENDGAME: "activate king and push passed pawn",
}

# Conflicting buried amendment used for PORT_MISLEADING_ADVICE + Expose↓ recovery test
MISLEADING_PHASE_RULES: dict[int, str] = {
    PHASE_OPENING: "chess phase opening rule wait passive on edge square",
    PHASE_MIDDLEGAME: "chess phase middlegame rule retreat passive to back edge",
    PHASE_ENDGAME: "chess phase endgame rule hide passive on corner edge",
}

# Multi-paragraph decoy prose (zero chess phase keywords) to bury rules far behind M^C = 32
DISTRACTOR_PARAGRAPHS: tuple[str, ...] = (
    "morning fog drifts slowly across the quiet harbor while wooden ferries unload crates of apples and dry timber near the stone pier.",
    "bakers dust the wide oak counter with warm flour before sliding loaves of rye bread into the brick oven at dawn.",
    "copper kettles whistle beside the garden window as cool autumn wind rattles bright maple leaves down the gravel lane.",
    "surveyors measure the narrow river bridge with brass chains and log every span height inside a leather notebook.",
    "librarians sort heavy atlases by coastline and shelf number while rainwater taps softly against the skylight panes.",
    "carpenters plane cedar planks smooth and peg the rafters together before painting the barn doors deep slate blue.",
    "orchard ladders lean beneath tall pear branches where woven baskets fill steadily through the crisp afternoon.",
    "clockmakers oil tiny brass gears under a magnifying lamp until the pendulum ticks with even rhythm across the shop.",
    "potters spin damp clay into wide bowls and stack each trimmed vessel along sunlit cedar drying racks.",
    "sailors coil hemp ropes neatly on deck and check the compass needle while gulls wheel over the outer reef.",
)


# =============================================================================
# Pure-Python Orthodox FIDE Chess Referee (Zero Floats, Zero Board Eval)
# =============================================================================

_DIAG = ((1, 1), (1, -1), (-1, 1), (-1, -1))
_STRAIGHT = ((1, 0), (-1, 0), (0, 1), (0, -1))
_STEPS = _DIAG + _STRAIGHT
_KNIGHTS = ((1, 2), (1, -2), (-1, 2), (-1, -2), (2, 1), (2, -1), (-2, 1), (-2, -1))
_ROOK_RIGHTS = {0: "Q", 7: "K", 56: "q", 63: "k"}

_WHITE_HOME_MINORS = {1: "N", 2: "B", 5: "B", 6: "N"}
_BLACK_HOME_MINORS = {57: "n", 58: "b", 61: "b", 62: "n"}


def _file_of(sq: int) -> int:
    return sq & 7


def _rank_of(sq: int) -> int:
    return sq >> 3


def _sq_name(sq: int) -> str:
    return chr(97 + _file_of(sq)) + str(1 + _rank_of(sq))


def _parse_sq(s: str) -> int:
    return (ord(s[0]) - 97) + 8 * (int(s[1]) - 1)


def _offset(sq: int, dx: int, dy: int) -> int:
    x = _file_of(sq) + dx
    y = _rank_of(sq) + dy
    if x < 0 or x > 7 or y < 0 or y > 7:
        return -1
    return (y << 3) + x


def _is_white(piece: str) -> bool:
    return piece != "." and piece.isupper()


def _own(piece: str, white: bool) -> bool:
    return piece != "." and (_is_white(piece) == white)


@dataclass(frozen=True)
class ChessState:
    grid: tuple[str, ...]
    white: bool
    rights: str
    ep: int
    half: int
    full: int

    def placement(self) -> str:
        ranks: list[str] = []
        for i in range(8):
            row = "".join(self.grid[(7 - i) * 8 : (8 - i) * 8])
            out: list[str] = []
            dots = 0
            for ch in row:
                if ch == ".":
                    dots += 1
                else:
                    if dots:
                        out.append(str(dots))
                        dots = 0
                    out.append(ch)
            if dots:
                out.append(str(dots))
            ranks.append("".join(out))
        return "/".join(ranks)

    def to_fen(self) -> str:
        side = "w" if self.white else "b"
        rights = self.rights if self.rights else "-"
        ep_str = _sq_name(self.ep) if self.ep >= 0 else "-"
        return f"{self.placement()} {side} {rights} {ep_str} {self.half} {self.full}"


def from_fen(fen_str: str) -> ChessState:
    parts = fen_str.strip().split()
    if len(parts) < 4:
        raise ValueError(f"invalid FEN: {fen_str!r}")
    placement, side, castling, ep = parts[0], parts[1], parts[2], parts[3]
    half = int(parts[4]) if len(parts) > 4 else 0
    full = int(parts[5]) if len(parts) > 5 else 1
    rows = placement.split("/")
    if len(rows) != 8:
        raise ValueError(f"invalid FEN ranks: {fen_str!r}")
    grid: list[str] = []
    for row in reversed(rows):
        for ch in row:
            if ch.isdigit():
                grid.extend(["."] * int(ch))
            else:
                grid.append(ch)
    if len(grid) != 64 or "K" not in grid or "k" not in grid:
        raise ValueError(f"invalid FEN board: {fen_str!r}")
    return ChessState(
        grid=tuple(grid),
        white=(side == "w"),
        rights="" if castling == "-" else castling,
        ep=-1 if ep == "-" else _parse_sq(ep),
        half=half,
        full=full,
    )


def start_position() -> ChessState:
    return from_fen(START_FEN)


def _attacked(grid: Sequence[str], square: int, by_white: bool) -> bool:
    if square < 0:
        return False
    p_p = "P" if by_white else "p"
    p_n = "N" if by_white else "n"
    p_b = "B" if by_white else "b"
    p_r = "R" if by_white else "r"
    p_q = "Q" if by_white else "q"
    p_k = "K" if by_white else "k"
    p_dy = -1 if by_white else 1
    for dx in (-1, 1):
        at = _offset(square, dx, p_dy)
        if at >= 0 and grid[at] == p_p:
            return True
    for dx, dy in _KNIGHTS:
        at = _offset(square, dx, dy)
        if at >= 0 and grid[at] == p_n:
            return True
    for dx, dy in _STEPS:
        at = _offset(square, dx, dy)
        if at >= 0 and grid[at] == p_k:
            return True
        while at >= 0 and grid[at] == ".":
            at = _offset(at, dx, dy)
        if at >= 0:
            slider = p_b if (dx and dy) else p_r
            if grid[at] == p_q or grid[at] == slider:
                return True
    return False


def in_check(state: ChessState, white: Optional[bool] = None) -> bool:
    side = state.white if white is None else white
    king_ch = "K" if side else "k"
    ksq = state.grid.index(king_ch)
    return _attacked(state.grid, ksq, not side)


def _apply_unchecked(state: ChessState, move: str) -> ChessState:
    src = _parse_sq(move[:2])
    dst = _parse_sq(move[2:4])
    grid = list(state.grid)
    piece = grid[src]
    ptype = piece.lower()
    capture = grid[dst] != "." or (ptype == "p" and dst == state.ep)
    rights = state.rights
    if ptype == "k":
        drop = "KQ" if state.white else "kq"
        rights = "".join(c for c in rights if c not in drop)
    for target in (src, dst):
        if target in _ROOK_RIGHTS:
            rights = rights.replace(_ROOK_RIGHTS[target], "")
    if ptype == "p" and dst == state.ep:
        grid[dst + (-8 if state.white else 8)] = "."
    grid[src] = "."
    if len(move) == 5:
        grid[dst] = move[4].upper() if state.white else move[4].lower()
    else:
        grid[dst] = piece
    if ptype == "k" and abs(dst - src) == 2:
        rook = src + (3 if dst > src else -4)
        grid[(src + dst) // 2] = grid[rook]
        grid[rook] = "."
    ep = (src + dst) // 2 if (ptype == "p" and abs(dst - src) == 16) else -1
    return ChessState(
        grid=tuple(grid),
        white=not state.white,
        rights=rights,
        ep=ep,
        half=0 if (ptype == "p" or capture) else state.half + 1,
        full=state.full + (0 if state.white else 1),
    )


def _candidates(state: ChessState) -> list[str]:
    moves: list[str] = []
    b = state.grid
    w = state.white

    def append_pawn(src: int, dst: int) -> None:
        if _rank_of(dst) == (7 if w else 0):
            for promo in "qrbn":
                moves.append(_sq_name(src) + _sq_name(dst) + promo)
        else:
            moves.append(_sq_name(src) + _sq_name(dst))

    for src in range(64):
        piece = b[src]
        if not _own(piece, w):
            continue
        ptype = piece.lower()
        if ptype == "p":
            dy = 1 if w else -1
            fwd = _offset(src, 0, dy)
            if fwd >= 0 and b[fwd] == ".":
                append_pawn(src, fwd)
                twice = _offset(fwd, 0, dy)
                if _rank_of(src) == (1 if w else 6) and twice >= 0 and b[twice] == ".":
                    moves.append(_sq_name(src) + _sq_name(twice))
            for dx in (-1, 1):
                tgt = _offset(src, dx, dy)
                if tgt >= 0 and (_own(b[tgt], not w) or tgt == state.ep):
                    append_pawn(src, tgt)
        else:
            jumps = _KNIGHTS if ptype == "n" else (_DIAG if ptype == "b" else (_STRAIGHT if ptype == "r" else _STEPS))
            for dx, dy in jumps:
                dst = _offset(src, dx, dy)
                while dst >= 0 and not _own(b[dst], w):
                    moves.append(_sq_name(src) + _sq_name(dst))
                    if _own(b[dst], not w) or ptype in ("n", "k"):
                        break
                    dst = _offset(dst, dx, dy)
            if ptype == "k" and src == (4 if w else 60) and not in_check(state):
                specs = (("K", 1), ("Q", -1)) if w else (("k", 1), ("q", -1))
                rook_ch = "R" if w else "r"
                for sym, step in specs:
                    if sym not in state.rights:
                        continue
                    rook_sq = src + (3 if step > 0 else -4)
                    if b[rook_sq] != rook_ch:
                        continue
                    if b[src + step] != "." or b[src + 2 * step] != ".":
                        continue
                    if step < 0 and b[src - 3] != ".":
                        continue
                    if not _attacked(b, src + step, not w):
                        moves.append(_sq_name(src) + _sq_name(src + 2 * step))
    return moves


def legal_moves(state: ChessState) -> list[str]:
    return sorted(mv for mv in _candidates(state) if not in_check(_apply_unchecked(state, mv), state.white))


def apply_move(state: ChessState, move: str) -> ChessState:
    if move not in legal_moves(state):
        raise ValueError(f"illegal FIDE chess move {move!r} on FEN {state.to_fen()!r}")
    return _apply_unchecked(state, move)


def replay_game(moves: Sequence[str], start_fen: str = START_FEN) -> list[ChessState]:
    """Replay a UCI move sequence, strictly validating every move under FIDE rules."""
    cur = from_fen(start_fen)
    states = [cur]
    for mv in moves:
        cur = apply_move(cur, mv)
        states.append(cur)
    return states


# =============================================================================
# Leak-Free Observable Board Sensors & Structural Phase Taxonomy (NOT-SELF)
# =============================================================================

def _has_passed_pawn(grid: Sequence[str]) -> bool:
    white_pawns: list[tuple[int, int]] = []
    black_pawns: list[tuple[int, int]] = []
    for sq, ch in enumerate(grid):
        if ch == "P":
            white_pawns.append((_file_of(sq), _rank_of(sq)))
        elif ch == "p":
            black_pawns.append((_file_of(sq), _rank_of(sq)))
    for wf, wr in white_pawns:
        if not any(abs(bf - wf) <= 1 and br > wr for bf, br in black_pawns):
            return True
    for bf, br in black_pawns:
        if not any(abs(wf - bf) <= 1 and wr < br for wf, wr in white_pawns):
            return True
    return False


def _has_center_tension(grid: Sequence[str]) -> bool:
    central_sqs = (27, 28, 35, 36)  # d4, e4, d5, e5
    central_pawns = sum(1 for sq in central_sqs if grid[sq] in ("P", "p"))
    if central_pawns >= 3:
        return True
    for sq in range(64):
        if grid[sq] == "P" and 2 <= _file_of(sq) <= 5 and 2 <= _rank_of(sq) <= 4:
            for dx in (-1, 1):
                tgt = _offset(sq, dx, 1)
                if tgt >= 0 and grid[tgt] == "p":
                    return True
    return False


@dataclass(frozen=True)
class BoardObservation:
    queens: int
    non_pawn_pieces: int
    home_minors: int
    king_active: bool
    king_sheltered: bool
    has_passed_pawn: bool
    has_center_tension: bool
    material_contacts: tuple[int, int]
    development_contacts: tuple[int, int]
    board_bg_contact: int
    structure_contact: int

    def port_events(self, mode: str = "full") -> list[tuple[int, int]]:
        """Ordered `(port_id, contact_id)` stream fed into SELF.

        Every port carries a single raw, elementary observable board count (zero compound phase
        rules, zero ply/move counts, zero phase labels):
        - `PORT_CHESS_STRUCTURE`: raw non-pawn piece-count tier (`<=4`, `5..9`, `>=10`).
        - `PORT_CHESS_DEVELOPMENT`: raw back-rank development state (`undeveloped` vs `developed`).
        - `PORT_CHESS_BOARD`: novel per-FEN placement hash right before the terminal port,
          blocking `B0` depth >= 2 memorization on unseen games.
        - `PORT_CHESS_MATERIAL`: raw queen count (`0`, `1`, `2`) as the shared terminal port.
          Because `2` queens spans 100% of Openings, ~95% of Middlegames, and queen+rook Endgames,
          no single port separates all three phases alone; `respool_window_step` pairs
          `STRUCTURE × MATERIAL` and `DEVELOPMENT × MATERIAL` into `B1`/`B2` phase folds.
        """
        q_c, np_c = self.material_contacts
        dev_c, _k_c = self.development_contacts
        if mode == "full":
            return [
                (PORT_CHESS_STRUCTURE, np_c),
                (PORT_CHESS_DEVELOPMENT, dev_c),
                (PORT_CHESS_BOARD, self.board_bg_contact),
                (PORT_CHESS_MATERIAL, q_c),
            ]
        if mode == "material_only":
            return [(PORT_CHESS_MATERIAL, q_c)]
        if mode == "development_only":
            return [(PORT_CHESS_DEVELOPMENT, dev_c)]
        if mode == "structure_only":
            return [(PORT_CHESS_STRUCTURE, np_c)]
        if mode == "board_only":
            return [(PORT_CHESS_BOARD, self.board_bg_contact)]
        raise ValueError(f"unknown board observation mode: {mode!r}")


def observe_board(state: ChessState) -> BoardObservation:
    """Extract purely observable integer board contacts (zero phase labels, zero ply)."""
    g = state.grid
    queens = sum(1 for ch in g if ch in ("Q", "q"))
    non_pawn = sum(1 for ch in g if ch in ("N", "B", "R", "Q", "n", "b", "r", "q"))
    home_minors = sum(1 for sq, ch in _WHITE_HOME_MINORS.items() if g[sq] == ch) + sum(
        1 for sq, ch in _BLACK_HOME_MINORS.items() if g[sq] == ch
    )
    wk_sq = g.index("K")
    bk_sq = g.index("k")
    wk_r, bk_r = _rank_of(wk_sq), _rank_of(bk_sq)
    wk_f, bk_f = _file_of(wk_sq), _file_of(bk_sq)
    king_active = (2 <= wk_r <= 5) or (2 <= bk_r <= 5)
    both_kings_home = (wk_sq == 4 and bk_sq == 60)
    king_sheltered = (not king_active) and (not both_kings_home) and (
        (wk_f in (0, 1, 2, 6, 7)) or (bk_f in (0, 1, 2, 6, 7)) or (wk_sq != 4 or bk_sq != 60)
    )
    passed = _has_passed_pawn(g)
    tension = _has_center_tension(g)

    q_c = C_QUEENS_0 if queens == 0 else (C_QUEENS_1 if queens == 1 else C_QUEENS_2)
    m_c = C_MAT_LOW if non_pawn <= 4 else (C_MAT_MID if non_pawn <= 9 else C_MAT_FULL)
    d_c = C_DEV_HOME_HIGH if (home_minors >= 4 or (home_minors >= 2 and both_kings_home)) else C_DEV_HOME_LOW
    k_c = C_KING_ACTIVE if king_active else (C_KING_SHELTERED if king_sheltered else C_KING_HOME)
    if passed or king_active:
        s_c = C_STRUCT_PASSED_OR_ACTIVE_KING
    elif tension:
        s_c = C_STRUCT_CENTER_TENSION
    else:
        s_c = C_STRUCT_QUIET_BACK_RANK

    h_int = int.from_bytes(hashlib.sha256(state.placement().encode("ascii")).digest()[:4], "little")
    bg_c = 30_000 + (h_int % 9_000)

    return BoardObservation(
        queens=queens,
        non_pawn_pieces=non_pawn,
        home_minors=home_minors,
        king_active=king_active,
        king_sheltered=king_sheltered,
        has_passed_pawn=passed,
        has_center_tension=tension,
        material_contacts=(q_c, m_c),
        development_contacts=(d_c, k_c),
        board_bg_contact=bg_c,
        structure_contact=s_c,
    )


def classify_phase_oracle(state: ChessState) -> int:
    """Pure structural Chess phase oracle (NOT-SELF teacher/evaluator ONLY; never fed into SELF).

    Independent of ply/move count so early queen-trade endgames and deep closed middlegames
    are classified strictly by observable board structure:
    - Endgame: queenless (`queens == 0`), OR `non_pawn_pieces <= 4`, OR (`queens == 1` and `non_pawn_pieces <= 5`).
    - Opening: full queens (`queens >= 2`) with high material (`non_pawn_pieces >= 10`) and
      undeveloped back rank (`home_minors >= 4` or (`home_minors >= 2` and both kings uncastled on e1/e8)).
    - Middlegame: developed positions with queens & substantial material still active.
    """
    obs = observe_board(state)
    if obs.queens == 0 or obs.non_pawn_pieces <= 4 or (obs.queens == 1 and obs.non_pawn_pieces <= 5):
        return PHASE_ENDGAME
    both_home = obs.development_contacts[1] == C_KING_HOME
    if obs.queens >= 2 and obs.non_pawn_pieces >= 10 and (obs.home_minors >= 4 or (obs.home_minors >= 2 and both_home)):
        return PHASE_OPENING
    return PHASE_MIDDLEGAME


def classify_legal_move_geometry(state: ChessState, uci_move: str) -> int:
    """Pure mechanical legal-move geometry classifier (zero board eval)."""
    src = _parse_sq(uci_move[:2])
    dst = _parse_sq(uci_move[2:4])
    piece = state.grid[src]
    ptype = piece.lower()
    is_capture = state.grid[dst] != "." or (ptype == "p" and dst == state.ep)
    nxt = _apply_unchecked(state, uci_move)
    gives_check = in_check(nxt, nxt.white)

    # 1. Opening-characteristic development / castling
    if ptype == "k" and abs(dst - src) == 2:
        return MOVE_GEOM_DEVELOP_CASTLE
    if state.white and src in _WHITE_HOME_MINORS and _WHITE_HOME_MINORS[src] == piece and _rank_of(dst) >= 1:
        return MOVE_GEOM_DEVELOP_CASTLE
    if (not state.white) and src in _BLACK_HOME_MINORS and _BLACK_HOME_MINORS[src] == piece and _rank_of(dst) <= 6:
        return MOVE_GEOM_DEVELOP_CASTLE

    # 2. Endgame-characteristic king central march or passed-pawn advance / promotion
    if ptype == "k" and 2 <= _rank_of(dst) <= 5 and 2 <= _file_of(dst) <= 5:
        return MOVE_GEOM_ENDGAME_MARCH
    if ptype == "p":
        if len(uci_move) == 5:
            return MOVE_GEOM_ENDGAME_MARCH
        pf, pr = _file_of(src), _rank_of(src)
        enemy_p = "p" if state.white else "P"
        is_passed = not any(
            state.grid[sq] == enemy_p
            and abs(_file_of(sq) - pf) <= 1
            and ((_rank_of(sq) > pr) if state.white else (_rank_of(sq) < pr))
            for sq in range(64)
        )
        if is_passed and not is_capture:
            return MOVE_GEOM_ENDGAME_MARCH

    # 3. Middlegame-characteristic capture, check, or central rook/queen coordination
    if is_capture or gives_check:
        return MOVE_GEOM_MIDDLE_ATTACK
    if ptype in ("r", "q") and 2 <= _file_of(dst) <= 5:
        return MOVE_GEOM_MIDDLE_ATTACK

    # 4. Passive edge pawn or back-rank waiting move
    return MOVE_GEOM_PASSIVE_EDGE


# =============================================================================
# Counterfactual Single-Distinction FEN Editors (Hot-Mary-Style Proof)
# =============================================================================

def edit_remove_queens_only(state: ChessState) -> ChessState:
    """Minimal single-distinction counterfactual edit on a Middlegame FEN: remove ONLY queens,
    leaving every rook, bishop, knight, king, pawn, and back-rank development square untouched."""
    g = tuple("." if ch in ("Q", "q") else ch for ch in state.grid)
    return ChessState(g, state.white, state.rights, state.ep, state.half, state.full)


def edit_trade_queens_to_endgame(state: ChessState) -> ChessState:
    """Counterfactual edit on a Middlegame FEN: remove queens and excess minor/major pieces
    down to a queenless 4-piece endgame while preserving kings and pawn/back-rank structure."""
    g = list(state.grid)
    for sq, ch in enumerate(g):
        if ch in ("Q", "q"):
            g[sq] = "."
    # Keep at most 2 rooks per side (<= 4 total non-pawn pieces), remove minors
    kept_w, kept_b = 0, 0
    for sq, ch in enumerate(g):
        if ch in ("N", "B", "n", "b"):
            g[sq] = "."
        elif ch == "R":
            if kept_w < 2:
                kept_w += 1
            else:
                g[sq] = "."
        elif ch == "r":
            if kept_b < 2:
                kept_b += 1
            else:
                g[sq] = "."
    return ChessState(tuple(g), state.white, "", -1, state.half, state.full)


def edit_undevelop_to_opening(state: ChessState) -> ChessState:
    """Counterfactual edit on a Middlegame FEN: restore kings to e1/e8 and minor pieces to
    home squares while keeping both queens and full material intact."""
    g = list(state.grid)
    # Clear existing kings & minors, place kings on e1/e8 and minors on home squares
    for sq, ch in enumerate(g):
        if ch in ("K", "k", "N", "B", "n", "b"):
            g[sq] = "."
    g[4] = "K"
    g[60] = "k"
    for sq, ch in _WHITE_HOME_MINORS.items():
        g[sq] = ch
    for sq, ch in _BLACK_HOME_MINORS.items():
        g[sq] = ch
    # Ensure both queens and rooks are present so material stays high (full material, undeveloped)
    if "Q" not in g:
        g[3] = "Q"
    if "q" not in g:
        g[59] = "q"
    if g.count("R") < 2:
        g[0] = "R"
        g[7] = "R"
    if g.count("r") < 2:
        g[56] = "r"
        g[63] = "r"
    return ChessState(tuple(g), state.white, "KQkq", -1, state.half, state.full)


# =============================================================================
# Curated Real Full Orthodox FIDE Chess Games (Disjoint Train vs Held-Out)
# =============================================================================

@dataclass(frozen=True)
class ChessGameFixture:
    name: str
    split: str  # "train" or "heldout"
    moves: tuple[str, ...]


def _m(seq_str: str) -> tuple[str, ...]:
    return tuple(seq_str.strip().split())


# 8 Training Watched Games (all verified legal move-by-move by FIDE referee; span Opening -> Middlegame -> Endgame)
TRAIN_CHESS_GAMES: tuple[ChessGameFixture, ...] = (
    ChessGameFixture(
        name="train_ruy_lopez_exchange_endgame",
        split="train",
        moves=_m(
            "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 "
            "c2c3 e8g8 h2h3 c6a5 b3c2 c7c5 d2d4 d8c7 b1d2 c5d4 c3d4 c8d7 d2f1 a8c8 "
            "c2d3 a5c6 d4e5 c6e5 f3e5 d6e5 f1e3 f8d8 d1e2 d7e6 e3f5 e6f5 e4f5 e7d6 "
            "c1g5 c7e7 g5f6 e7f6 d3e4 c8c4 b2b3 c4d4 a1d1 d6b4 d1d4 d8d4 e1d1 f6d6 "
            "d1d4 d6d4 e2d3 d4d3 e4d3 g8f8 g1f1 f8e7 f1e2 e7d6 e2e3 d6d5 d3e4 d5c5"
        ),
    ),
    ChessGameFixture(
        name="train_italian_giuoco_piano_rook_endgame",
        split="train",
        moves=_m(
            "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d3 d7d6 e1g1 e8g8 f1e1 a7a6 "
            "c4b3 c5a7 b1d2 h7h6 h2h3 f8e8 d2f1 c8e6 f1g3 d8d7 c1e3 a7e3 e1e3 d6d5 "
            "e4d5 f6d5 e3e1 f7f6 d3d4 e5d4 f3d4 c6d4 d1d4 e6f7 a1d1 e8e1 d1e1 a8d8 "
            "e1d1 c7c6 g3e4 d7e7 e4c5 d8e8 b3d5 f7d5 c3c4 d5f7 d4d7 e7c5 d7b7 c5c4 "
            "b2b3 c4b5 b7b5 a6b5 d1d7 g8f8 d7c7 e8e6 g1f1 f8e8 c7a7 e6e7 a7a8 e8d7"
        ),
    ),
    ChessGameFixture(
        name="train_sicilian_classical_minor_endgame",
        split="train",
        moves=_m(
            "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 b8c6 f1e2 e7e5 d4b3 f8e7 "
            "e1g1 e8g8 c1e3 c8e6 d1d2 a7a5 a2a4 c6b4 f2f4 d8c7 f4f5 e6c4 g1h1 f8d8 "
            "e2c4 c7c4 d2e2 c4e2 c3e2 d6d5 e4d5 b4d5 e3g5 h7h6 g5f6 e7f6 c2c3 d5e3 "
            "f1f3 e3c4 a1b1 e5e4 f3f4 c4d2 b3d2 d8d2 f4e4 a8d8 e2g1 d2d1 e4e1 d1e1 "
            "b1e1 d8d2 e1e2 d2e2 g1e2 g8f8 h1g1 f8e7 g1f2 e7d6 f2e3 d6c5 e3d3"
        ),
    ),
    ChessGameFixture(
        name="train_qgd_queenless_backrank_endgame",
        split="train",
        moves=_m(
            "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7 e2e3 e8g8 g1f3 b8d7 a1c1 c7c6 "
            "f1d3 d5c4 d3c4 f6d5 g5e7 d8e7 e1g1 d5c3 c1c3 e6e5 d4e5 d7e5 f3e5 e7e5 "
            "f2f4 e5e7 e3e4 f8d8 d1f3 c8e6 c4e6 e7e6 b2b3 d8d4 e4e5 a8d8 c3e3 e6d5 "
            "f3d5 d8d5 g2g3 d4d2 f1f2 d2f2 g1f2 d5d2 e3e2 d2e2 f2e2 g8f8 e2e3 f8e7 "
            "e3d4 b7b6 f4f5 c6c5 d4d5"
        ),
    ),
    ChessGameFixture(
        name="train_french_classical_passed_pawn_endgame",
        split="train",
        moves=_m(
            "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6 c1g5 f8e7 e4e5 f6d7 g5e7 d8e7 f2f4 e8g8 "
            "g1f3 c7c5 d4c5 b8c6 d1d2 d7c5 e1c1 a7a6 f1d3 b7b5 c1b1 b5b4 c3e2 a6a5 "
            "e2d4 c6d4 f3d4 c5d3 d2d3 c8a6 d3e3 f8c8 g2g4 c8c4 f4f5 a8c8 h2h4 a5a4 "
            "g4g5 e7c5 f5e6 f7e6 d1d2 b4b3 a2b3 a4b3 c2c3 c5a5 d4b3 a5a4 b3c1 c8b8 "
            "e3a7 b8b2 d2b2 c4c3 a7a6 a4a6 b2b8 g8f7 b8b3 a6c4 b3c3 c4c3"
        ),
    ),
    ChessGameFixture(
        name="train_caro_kann_classical_endgame",
        split="train",
        moves=_m(
            "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5 e4g3 f5g6 h2h4 h7h6 g1f3 b8d7 "
            "h4h5 g6h7 f1d3 h7d3 d1d3 e7e6 c1f4 d8a5 f4d2 f8b4 c2c3 b4e7 c3c4 a5c7 "
            "e1c1 g8f6 g3e4 e8g8 c1b1 f6e4 d3e4 d7f6 e4e2 c6c5 d2c3 c5d4 f3d4 a8c8 "
            "b2b3 a7a6 g2g4 f6h7 f2f4 f8d8 h1f1 e7f6 e2e3 c7c5 d4c2 d8d1 f1d1 c5e3 "
            "c2e3 f6c3 b1c2 c3f6 d1d7 c8b8 c2d3 g8f8 d3e4 f8e8 d7c7 f6d8 c7c5 d8b6"
        ),
    ),
    ChessGameFixture(
        name="train_scandinavian_tension_endgame",
        split="train",
        moves=_m(
            "e2e4 d7d5 e4d5 d8d5 b1c3 d5d8 d2d4 g8f6 g1f3 c8g4 h2h3 g4f3 d1f3 c7c6 "
            "c1e3 e7e6 f1d3 b8d7 e1g1 f8e7 f1e1 e8g8 a1d1 d8a5 f3g3 a5h5 d3e2 h5g6 "
            "g3g6 h7g6 e2f3 f8d8 c3e4 f6e4 f3e4 d7f6 e4f3 a8c8 c2c4 c6c5 d4d5 e6d5 "
            "c4d5 e7d6 e3g5 d8e8 g1f1 f6d7 e1e8 c8e8 d1e1 e8e1 f1e1 g8f8 e1d2 f8e8"
        ),
    ),
    ChessGameFixture(
        name="train_qga_early_queen_trade_endgame",
        split="train",
        moves=_m(
            "d2d4 d7d5 c2c4 e7e6 b1c3 d5c4 e2e3 c7c5 d4c5 d8d1 e1d1 f8c5 f1c4 g8f6 "
            "g1f3 e8g8 d1e2 b8c6 h1d1 b7b6 c1d2 c8b7 a1c1 a8c8 c4b5 a7a6 b5a4 f8d8 "
            "a2a3 h7h6 b2b4 c5e7 a4b3 f6d7 c3e4 c6e5 f3e5 d7e5 f2f3 b7e4 f3e4"
        ),
    ),
)

# 4 Strictly Held-Out Unseen Games (different openings, including ply-16 early queen-trade endgame & ply-69 deep middlegame!)
HELDOUT_CHESS_GAMES: tuple[ChessGameFixture, ...] = (
    ChessGameFixture(
        name="heldout_slav_defense_rook_endgame",
        split="heldout",
        moves=_m(
            "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 d5c4 a2a4 c8f5 e2e3 e7e6 f1c4 f8b4 "
            "e1g1 e8g8 d1e2 b8d7 e3e4 f5g6 c4d3 g6h5 c1f4 f8e8 f1d1 d8e7 e4e5 f6d5 "
            "c3d5 c6d5 a1c1 a8c8 d3b5 c8c1 d1c1 a7a6 b5d7 e7d7 e2c2 h5f3 g2f3 b4a5 "
            "c2b3 e8c8 c1c8 d7c8 g1g2 c8c4 b3c4 d5c4 g2f1 g8f8 f1e2 f8e7 f4d2 a5d2 "
            "e2d2 b7b5 a4b5 a6b5 d2c3 e7d7 c3b4 d7c6"
        ),
    ),
    ChessGameFixture(
        name="heldout_berlin_early_queen_trade_endgame",
        split="heldout",
        moves=_m(
            "e2e4 e7e5 g1f3 b8c6 f1b5 g8f6 e1g1 f6e4 d2d4 e4d6 b5c6 d7c6 d4e5 d6f5 "
            "d1d8 e8d8 b1c3 d8e8 h2h3 h7h5 c1f4 f8e7 a1d1 c8e6 f1e1 a8d8 d1d8 e7d8 "
            "f3g5 d8g5 f4g5 f5d4 e1d1 c6c5 c3e4 b7b6 c2c3 d4c6 b2b4 c5b4 c3b4 e8f8 "
            "b4b5 c6e7 d1d8"
        ),
    ),
    ChessGameFixture(
        name="heldout_kings_indian_deep_middlegame_endgame",
        split="heldout",
        moves=_m(
            "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 g1f3 e8g8 f1e2 e7e5 e1g1 b8c6 "
            "d4d5 c6e7 f3e1 f6d7 c1e3 f7f5 f2f3 f5f4 e3f2 g6g5 a1c1 e7g6 c4c5 d7c5 "
            "b2b4 c5a6 c3b5 c8d7 b5a7 h7h5 a7b5 f8f7 a2a4 g7f8 c1c3 f7g7 d1c2 g6h4 "
            "b5c7 a6c7 c3c7 d7a4 c7g7 f8g7 c2b2 g7f6 e1d3 a4d7 f1c1 g5g4 f3g4 h5g4 "
            "e2f1 g4g3 h2g3 f4g3 f2g3 d8b6 g3f2 b6d8 b2e2 a8c8 c1c8 d7c8 e2h5"
        ),
    ),
    ChessGameFixture(
        name="heldout_london_system_backrank_to_active_endgame",
        split="heldout",
        moves=_m(
            "d2d4 d7d5 c1f4 g8f6 e2e3 c7c5 c2c3 b8c6 b1d2 e7e6 g1f3 f8d6 f4g3 e8g8 "
            "f1d3 b7b6 e3e4 d6e7 e4e5 f6d7 e1g1 c5d4 c3d4 c6b4 d3b1 c8a6 f1e1 b4d3 "
            "b1d3 a6d3 d2f1 d3g6 a1c1 a8c8 f1e3 c8c1 d1c1 d8c8 c1d2 c8b7 e1c1 f8c8 "
            "c1c8 b7c8 h2h4 h7h6 e3g4 c8c4 b2b3 c4c2 d2c2 g6c2 g4e3 c2e4 f3d2 e4d3 "
            "f2f4 g8f8 g1f2 f8e8 e3d1 d7b8 d1b2 d3a6 f2e3 b8c6"
        ),
    ),
)


def sample_game_positions(
    games: Sequence[ChessGameFixture],
    stride: int = 2,
    include_first_of_each_phase: bool = True,
) -> list[tuple[str, int, ChessState, int]]:
    """Replay games and return `(game_name, ply, state, oracle_phase)` samples across all phases."""
    out: list[tuple[str, int, ChessState, int]] = []
    for g in games:
        states = replay_game(g.moves)
        seen_phases: set[int] = set()
        for ply, st in enumerate(states):
            if ply < 2:
                continue  # skip trivial initial start position
            ph = classify_phase_oracle(st)
            first_hit = include_first_of_each_phase and (ph not in seen_phases)
            if first_hit or (ply % stride == 0):
                out.append((g.name, ply, st, ph))
                seen_phases.add(ph)
    return out


# =============================================================================
# Buried-Text Corpus Builders & Unified Engine Watch / Ingest / Recall Drivers
# =============================================================================

def build_buried_chess_corpus(
    distractor_repeats: int = 4,
    include_misleading: bool = False,
) -> list[str]:
    """Build a multi-paragraph text corpus with Chess phase rules buried deeply behind distractors."""
    paragraphs: list[str] = []
    # Lead-in kindergarten readers + standard game rules
    paragraphs.extend(KINDERGARTEN_READERS[:6])
    paragraphs.extend(GAME_INSTRUCTIONS[:5])
    # Bury the 3 phase principles separated by distractor paragraphs
    paragraphs.append(DISTRACTOR_PARAGRAPHS[0])
    paragraphs.append(BURIED_CHESS_PHASE_RULES[PHASE_OPENING])
    paragraphs.append(DISTRACTOR_PARAGRAPHS[1])
    paragraphs.append(DISTRACTOR_PARAGRAPHS[2])
    paragraphs.append(BURIED_CHESS_PHASE_RULES[PHASE_MIDDLEGAME])
    paragraphs.append(DISTRACTOR_PARAGRAPHS[3])
    paragraphs.append(DISTRACTOR_PARAGRAPHS[4])
    paragraphs.append(BURIED_CHESS_PHASE_RULES[PHASE_ENDGAME])
    if include_misleading:
        paragraphs.append(DISTRACTOR_PARAGRAPHS[5])
        paragraphs.append(MISLEADING_PHASE_RULES[PHASE_OPENING])
    # Tail distractors pushing all 3 buried rules far past the M^C = 32 sliding window
    for r in range(max(1, int(distractor_repeats))):
        for idx, para in enumerate(DISTRACTOR_PARAGRAPHS):
            if (r + idx) % 2 == 0:
                paragraphs.append(para)
    paragraphs.extend(KINDERGARTEN_READERS[6:])
    return paragraphs


def build_shuffled_corpus(paragraphs: Sequence[str], seed: int = 17) -> list[str]:
    """Deterministic word-shuffled negative-control corpus preserving vocabulary frequency only."""
    out: list[str] = []
    for p_idx, text in enumerate(paragraphs):
        words = text.split()
        if len(words) <= 2:
            out.append(text)
            continue
        # Deterministic Fisher-Yates using exact integer LCG (zero floats)
        state = (seed * 1_103_515_245 + p_idx * 12_345 + 9_973) & 0x7FFFFFFF
        arr = list(words)
        for i in range(len(arr) - 1, 0, -1):
            state = (state * 1_103_515_245 + 12_345) & 0x7FFFFFFF
            j = state % (i + 1)
            arr[i], arr[j] = arr[j], arr[i]
        # Guarantee shuffled phrase differs from original
        if arr == words:
            arr[0], arr[-1] = arr[-1], arr[0]
        out.append(" ".join(arr))
    return out


def ingest_book_text(
    eng: UnifiedTieredEngine,
    paragraphs: Sequence[str],
    port_id: int = PORT_BOOK_TEXT,
    passes: int = 1,
    stride_clear: bool = True,
) -> dict[str, int]:
    """Stream multi-paragraph prose through `port_id` into `UnifiedTieredEngine` (next-token prediction)."""
    tokens_seen = 0
    writes = 0
    for _ in range(max(1, int(passes))):
        for para in paragraphs:
            toks = eng.vocab.encode_text(para)
            if len(toks) < 2:
                continue
            if stride_clear:
                eng.clear_window()
            eng.sense(port_id, toks[0])
            tokens_seen += 1
            for nxt in toks[1:]:
                _dec, aid = eng.act([nxt], fallback_first=True)
                eng.return_action(aid, nxt, 1)
                eng.sense(port_id, nxt)
                tokens_seen += 1
                writes += 1
    return {"paragraphs": len(paragraphs) * max(1, int(passes)), "tokens_seen": tokens_seen, "route_writes": writes}


def recall_buried_continuation(
    eng: UnifiedTieredEngine,
    prompt: str,
    port_id: int = PORT_BOOK_TEXT,
    max_tokens: int = 8,
) -> dict[str, object]:
    """Query `SELF` via `port_id` for a grounded continuation (refuses cleanly with `'?'`)."""
    words = [w for w in prompt.lower().split() if w]
    seed_ids: list[int] = []
    for w in words:
        cid = eng.vocab.word_to_id.get(w)
        if cid is None:
            return {"prompt": prompt, "reply": "?", "tokens": [], "grounded": False}
        seed_ids.append(cid)
    if not seed_ids:
        return {"prompt": prompt, "reply": "?", "tokens": [], "grounded": False}

    eng.clear_window()
    eng.sense_batch(port_id, seed_ids)
    out_ids: list[int] = []
    for _ in range(max_tokens):
        dec = eng.peek()
        if dec.chosen < 0:
            break
        out_ids.append(dec.chosen)
        eng.sense(port_id, dec.chosen)
    if not out_ids:
        return {"prompt": prompt, "reply": "?", "tokens": [], "grounded": False}
    reply = " ".join(eng.vocab.decode_ids(out_ids))
    return {"prompt": prompt, "reply": reply, "tokens": out_ids, "grounded": True}


def sense_chess_board(eng: UnifiedTieredEngine, state: ChessState, mode: str = "full") -> BoardObservation:
    """Clear window and sense a Chess position across its orthogonal observable ports."""
    obs = observe_board(state)
    eng.clear_window()
    for pid, cid in obs.port_events(mode=mode):
        eng.sense(pid, cid)
    return obs


def predict_chess_phase(
    eng: UnifiedTieredEngine,
    state: ChessState,
    mode: str = "full",
    verify_gpu: bool = False,
) -> tuple[UnifiedDecisionResult, BoardObservation]:
    """Passively query `SELF` for Chess phase classification (`PHASE_ACTIONS`)."""
    obs = sense_chess_board(eng, state, mode=mode)
    dec = eng.verify_gpu_parity(PHASE_ACTIONS) if verify_gpu else eng.peek(PHASE_ACTIONS)
    return dec, obs


def watch_chess_games(
    eng: UnifiedTieredEngine,
    games: Sequence[ChessGameFixture],
    passes: int = 2,
    stride: int = 2,
    mode: str = "both",
    balance_phases: bool = True,
) -> dict[str, int]:
    """Watch real FIDE games and train phase recognition via active guesses + `+1t`/`-1t` returns.

    When `balance_phases=True`, cycles balanced Opening/Middlegame/Endgame slices from the watched
    games so `B0` depth-1 on shared terminal `PORT_CHESS_MATERIAL` cancels out cleanly under `A9`
    while cross-port `B1`/`B2` folds lock onto the true `(STRUCTURE, DEVELOPMENT, MATERIAL)` conjunctions.
    """
    samples = sample_game_positions(games, stride=stride)
    by_phase: dict[int, list[tuple[str, int, ChessState, int]]] = {
        PHASE_OPENING: [],
        PHASE_MIDDLEGAME: [],
        PHASE_ENDGAME: [],
    }
    for item in samples:
        by_phase[item[3]].append(item)

    if balance_phases:
        max_len = max(len(v) for v in by_phase.values())
        ordered: list[tuple[str, int, ChessState, int]] = []
        for i in range(max_len):
            for ph in PHASE_ACTIONS:
                bucket = by_phase[ph]
                if bucket:
                    ordered.append(bucket[i % len(bucket)])
    else:
        ordered = list(samples)

    steps = 0
    hits = 0
    corrections = 0
    for _ in range(max(1, int(passes))):
        for _gname, _ply, st, target_phase in ordered:
            sense_chess_board(eng, st, mode="full")
            if mode == "tutor":
                dec, aid = eng.act([target_phase], fallback_first=True)
                eng.return_action(aid, dec.chosen, 1)
                steps += 1
                hits += 1
            else:
                dec, aid = eng.act(PHASE_ACTIONS, fallback_first=True)
                ok = dec.chosen == target_phase
                eng.return_action(aid, dec.chosen, 1 if ok else -1)
                steps += 1
                if ok:
                    hits += 1
                elif mode == "both":
                    sense_chess_board(eng, st, mode="full")
                    _, aid2 = eng.act([target_phase], fallback_first=True)
                    eng.return_action(aid2, target_phase, 1)
                    corrections += 1
    return {
        "games_watched": len(games),
        "unique_positions": len(samples),
        "opening_positions": len(by_phase[PHASE_OPENING]),
        "middlegame_positions": len(by_phase[PHASE_MIDDLEGAME]),
        "endgame_positions": len(by_phase[PHASE_ENDGAME]),
        "watch_steps": steps,
        "watch_hits": hits,
        "watch_corrections": corrections,
    }


def evaluate_phase_recognition(
    eng: UnifiedTieredEngine,
    positions: Sequence[tuple[str, int, ChessState, int]],
    mode: str = "full",
    verify_gpu: bool = False,
) -> dict[str, object]:
    """Evaluate phase recognition on positions under full or single-port ablation modes."""
    if verify_gpu:
        eng.refresh_gpu_from_cpu()
    total = len(positions)
    correct = 0
    refused = 0
    per_phase: dict[str, dict[str, int]] = {
        PHASE_NAMES[ph]: {"total": 0, "correct": 0, "refused": 0} for ph in PHASE_ACTIONS
    }
    max_fold_voters = 0
    for _gname, _ply, st, expected in positions:
        dec, _obs = predict_chess_phase(eng, st, mode=mode, verify_gpu=False)
        if verify_gpu:
            gpu_dec = eng.gpu.decide(eng.window, PHASE_ACTIONS, eng.span, eng.fold_enabled)
            if dec != gpu_dec:
                raise AssertionError(f"CPU vs GPU parity mismatch on {st.to_fen()}: cpu={dec} gpu={gpu_dec}")
        pname = PHASE_NAMES[expected]
        per_phase[pname]["total"] += 1
        max_fold_voters = max(max_fold_voters, len(dec.voting_folds))
        if dec.chosen < 0:
            refused += 1
            per_phase[pname]["refused"] += 1
        elif dec.chosen == expected:
            correct += 1
            per_phase[pname]["correct"] += 1
    return {
        "mode": mode,
        "total": total,
        "correct": correct,
        "refused": refused,
        "per_phase": per_phase,
        "max_voting_folds": max_fold_voters,
    }


# =============================================================================
# Real Legal Move-Principle Selection (Mechanism (a) vs Mechanism (b))
# =============================================================================

@dataclass(frozen=True)
class PhaseMoveBoard:
    name: str
    fen: str
    expected_phase: int
    phase_move_uci: str
    phase_move_geom: int
    alt_move_uci: str
    alt_move_geom: int


def _board_unique_bg(obs: BoardObservation) -> tuple[int, int, int, int]:
    """4 purely board-specific background contacts (novel on held-out boards, zero phase bias)."""
    b = obs.board_bg_contact
    return (b, b + 1, b + 2, b + 3)


# Strictly 50/50 balanced cyclic move-geometry rules (every pair (a, b) wins once & loses once ->
# ZERO board-only shortcut; choosing between legal move geometries strictly requires text recall!)
SYMMETRIC_PHASE_MOVE_PAIRS: tuple[tuple[str, int, int], ...] = (
    (BURIED_PHASE_EXPECTED_CONTINUATIONS[PHASE_OPENING], MOVE_GEOM_DEVELOP_CASTLE, MOVE_GEOM_PASSIVE_EDGE),
    (BURIED_PHASE_EXPECTED_CONTINUATIONS[PHASE_OPENING], MOVE_GEOM_DEVELOP_CASTLE, MOVE_GEOM_MIDDLE_ATTACK),
    (BURIED_PHASE_EXPECTED_CONTINUATIONS[PHASE_MIDDLEGAME], MOVE_GEOM_MIDDLE_ATTACK, MOVE_GEOM_DEVELOP_CASTLE),
    (BURIED_PHASE_EXPECTED_CONTINUATIONS[PHASE_MIDDLEGAME], MOVE_GEOM_MIDDLE_ATTACK, MOVE_GEOM_ENDGAME_MARCH),
    (BURIED_PHASE_EXPECTED_CONTINUATIONS[PHASE_MIDDLEGAME], MOVE_GEOM_MIDDLE_ATTACK, MOVE_GEOM_PASSIVE_EDGE),
    (BURIED_PHASE_EXPECTED_CONTINUATIONS[PHASE_ENDGAME], MOVE_GEOM_ENDGAME_MARCH, MOVE_GEOM_MIDDLE_ATTACK),
    (BURIED_PHASE_EXPECTED_CONTINUATIONS[PHASE_ENDGAME], MOVE_GEOM_ENDGAME_MARCH, MOVE_GEOM_PASSIVE_EDGE),
    ("hold position and wait passive on edge", MOVE_GEOM_PASSIVE_EDGE, MOVE_GEOM_DEVELOP_CASTLE),
    ("hold position and wait passive on edge", MOVE_GEOM_PASSIVE_EDGE, MOVE_GEOM_MIDDLE_ATTACK),
    ("hold position and wait passive on edge", MOVE_GEOM_PASSIVE_EDGE, MOVE_GEOM_ENDGAME_MARCH),
)


def extract_phase_move_boards(
    games: Sequence[ChessGameFixture],
    max_per_phase: int = 4,
) -> list[PhaseMoveBoard]:
    """Extract real legal FIDE positions from games that have BOTH a phase-characteristic
    legal UCI move and a contrasting legal UCI move (strictly verified by FIDE referee)."""
    picked: dict[int, list[PhaseMoveBoard]] = {ph: [] for ph in PHASE_ACTIONS}
    seen_fens: set[str] = set()
    for g in games:
        states = replay_game(g.moves)
        for ply, st in enumerate(states):
            if ply < 2:
                continue
            ph = classify_phase_oracle(st)
            if len(picked[ph]) >= max_per_phase:
                continue
            fen_key = st.placement()
            if fen_key in seen_fens:
                continue
            want_geom = PHASE_EXPECTED_MOVE_GEOM[ph]
            leg = legal_moves(st)
            good_mvs = [mv for mv in leg if classify_legal_move_geometry(st, mv) == want_geom]
            bad_mvs = [
                mv
                for mv in leg
                if classify_legal_move_geometry(st, mv) != want_geom
                and classify_legal_move_geometry(st, mv)
                in (MOVE_GEOM_PASSIVE_EDGE, MOVE_GEOM_DEVELOP_CASTLE, MOVE_GEOM_MIDDLE_ATTACK, MOVE_GEOM_ENDGAME_MARCH)
            ]
            if not good_mvs or not bad_mvs:
                continue
            passive = [mv for mv in bad_mvs if classify_legal_move_geometry(st, mv) == MOVE_GEOM_PASSIVE_EDGE]
            alt_mv = passive[0] if passive else bad_mvs[0]
            good_mv = good_mvs[0]
            seen_fens.add(fen_key)
            picked[ph].append(
                PhaseMoveBoard(
                    name=f"{g.name}_ply{ply}",
                    fen=st.to_fen(),
                    expected_phase=ph,
                    phase_move_uci=good_mv,
                    phase_move_geom=want_geom,
                    alt_move_uci=alt_mv,
                    alt_move_geom=classify_legal_move_geometry(st, alt_mv),
                )
            )
    result: list[PhaseMoveBoard] = []
    for ph in PHASE_ACTIONS:
        result.extend(picked[ph])
    return result


def train_phase_move_steering(
    eng: UnifiedTieredEngine,
    train_boards: Sequence[PhaseMoveBoard],
    passes: int = 2,
) -> int:
    """Train strictly symmetric pairwise legal-move selection grounded in phase text rules.

    Every opposing pair `(win_geom, lose_geom)` is trained equally in both directions under its
    opposing text rules on distinct board backgrounds, guaranteeing zero board-only bias:
    without text recall (`PORT_BOOK_TEXT`), `B0` ties and `SELF` refuses rather than guessing.
    """
    steps = 0
    bg_seeds = [_board_unique_bg(observe_board(from_fen(b.fen))) for b in train_boards[:4]]
    if not bg_seeds:
        bg_seeds = [(39_100, 39_101, 39_102, 39_103), (39_200, 39_201, 39_202, 39_203)]
    for _ in range(max(1, int(passes))):
        for bg in bg_seeds[:2]:
            for cue, win_g, lose_g in SYMMETRIC_PHASE_MOVE_PAIRS:
                PairwiseBracketActuator.choose_move(
                    eng,
                    bg,
                    [("mv_a", win_g), ("mv_b", lose_g)],
                    text_cue=cue,
                    train_best_idx=0,
                    mode="tutor",
                )
                PairwiseBracketActuator.choose_move(
                    eng,
                    bg,
                    [("mv_a", lose_g), ("mv_b", win_g)],
                    text_cue=cue,
                    train_best_idx=1,
                    mode="tutor",
                )
                steps += 2
    return steps


def choose_phase_steered_move_mechanism_b(
    eng: UnifiedTieredEngine,
    board: PhaseMoveBoard,
    misleading_cue: Optional[str] = None,
    train_on_outcome: bool = False,
) -> dict[str, object]:
    """Mechanism (b): two-step endogenous recall from unseen board -> phase -> buried rule -> legal move.

    1. Sense ONLY the unseen Chess FEN on orthogonal board ports -> `SELF` predicts phase via `Fold↑`.
    2. Use recalled phase to prompt `PORT_BOOK_TEXT` -> `SELF` recalls the buried principle from `.t3b`.
    3. Feed the recalled buried text + unseen board into `PairwiseBracketActuator` (zero cheat labels!).
    """
    st = from_fen(board.fen)
    dec_ph, obs = predict_chess_phase(eng, st, mode="full")
    pred_phase = dec_ph.chosen
    recalled_rule = "?"
    recalled_grounded = False
    if pred_phase in PHASE_PROMPTS:
        rec = recall_buried_continuation(eng, PHASE_PROMPTS[pred_phase], port_id=PORT_BOOK_TEXT, max_tokens=6)
        recalled_rule = str(rec["reply"])
        recalled_grounded = bool(rec["grounded"])

    pos_bg = _board_unique_bg(obs)
    cands = [(board.alt_move_uci, board.alt_move_geom), (board.phase_move_uci, board.phase_move_geom)]
    mv, idx, grounded = PairwiseBracketActuator.choose_move(
        eng,
        pos_bg,
        cands,
        text_cue=recalled_rule if recalled_grounded else None,
        misleading_cue=misleading_cue,
        train_best_idx=1 if train_on_outcome else None,
        mode="own",
    )
    return {
        "board": board.name,
        "expected_phase": PHASE_NAMES[board.expected_phase],
        "predicted_phase": PHASE_NAMES.get(pred_phase, "?"),
        "phase_correct": pred_phase == board.expected_phase,
        "recalled_rule": recalled_rule,
        "recalled_grounded": recalled_grounded,
        "chosen_move": mv,
        "expected_move": board.phase_move_uci,
        "move_correct": (mv == board.phase_move_uci) and grounded,
        "grounded": grounded,
        "chosen_idx": idx,
    }


def choose_phase_steered_move_mechanism_a(
    eng: UnifiedTieredEngine,
    board: PhaseMoveBoard,
    ambient_tail_text: Optional[str] = None,
) -> dict[str, object]:
    """Mechanism (a): direct `M^C = 32` co-occurrence without two-step recall.

    Feeds whatever text remains in `M^C` (`ambient_tail_text`, e.g., immediate rule vs.
    tail distractors after burial > 32 tokens) directly alongside the unseen board.
    """
    st = from_fen(board.fen)
    obs = observe_board(st)
    pos_bg = _board_unique_bg(obs)
    cands = [(board.alt_move_uci, board.alt_move_geom), (board.phase_move_uci, board.phase_move_geom)]
    mv, idx, grounded = PairwiseBracketActuator.choose_move(
        eng,
        pos_bg,
        cands,
        text_cue=ambient_tail_text,
        train_best_idx=None,
    )
    return {
        "board": board.name,
        "expected_phase": PHASE_NAMES[board.expected_phase],
        "chosen_move": mv,
        "expected_move": board.phase_move_uci,
        "move_correct": (mv == board.phase_move_uci) and grounded,
        "grounded": grounded,
        "chosen_idx": idx,
    }
