// Orthodox FIDE chess referee (NOT-SELF environment only; zero board evaluation).
// Squares run from a1 at 0 to h8 at 63.
const EMPTY = ".";
const fileOf = sq => sq % 8;
const rankOf = sq => Math.floor(sq / 8);
const isWhite = piece => piece !== EMPTY && piece === piece.toUpperCase();
const own = (piece, white) => piece !== EMPTY && isWhite(piece) === white;
const sqName = sq => String.fromCharCode(97 + fileOf(sq)) + (1 + rankOf(sq));
const parseSq = str => str.charCodeAt(0) - 97 + 8 * (Number(str[1]) - 1);
const diagonal = [[1, 1], [1, -1], [-1, 1], [-1, -1]];
const straight = [[1, 0], [-1, 0], [0, 1], [0, -1]];
const steps = [...diagonal, ...straight];
const knights = [[1, 2], [1, -2], [-1, 2], [-1, -2], [2, 1], [2, -1], [-2, 1], [-2, -1]];

function offset(from, dx, dy) {
    const x = fileOf(from) + dx;
    const y = rankOf(from) + dy;
    return x < 0 || x > 7 || y < 0 || y > 7 ? -1 : y * 8 + x;
}

function attacked(board, square, byWhite) {
    const piece = name => (byWhite ? name.toUpperCase() : name);
    for (const dx of [-1, 1]) {
        if (board[offset(square, dx, byWhite ? -1 : 1)] === piece("p")) return true;
    }
    for (const [dx, dy] of knights) {
        if (board[offset(square, dx, dy)] === piece("n")) return true;
    }
    for (const [dx, dy] of steps) {
        let at = offset(square, dx, dy);
        if (board[at] === piece("k")) return true;
        while (at >= 0 && board[at] === EMPTY) at = offset(at, dx, dy);
        if (board[at] === piece("q") || board[at] === piece(dx && dy ? "b" : "r")) return true;
    }
    return false;
}

export function inCheck(state, white = state.white) {
    return attacked(state.grid, state.grid.indexOf(white ? "K" : "k"), !white);
}

function candidates(s) {
    const moves = [];
    const b = s.grid;
    const enemy = to => to >= 0 && own(b[to], !s.white);
    const append = (from, to, promotion = "") => moves.push(sqName(from) + sqName(to) + promotion);
    function pawn(from, to) {
        if (rankOf(to) === (s.white ? 7 : 0)) {
            for (const p of "qrbn") append(from, to, p);
        } else {
            append(from, to);
        }
    }
    for (let from = 0; from < 64; from++) {
        if (!own(b[from], s.white)) continue;
        const name = b[from].toLowerCase();
        if (name === "p") {
            const direction = s.white ? 1 : -1;
            const forward = offset(from, 0, direction);
            if (forward >= 0 && b[forward] === EMPTY) {
                pawn(from, forward);
                const twice = offset(forward, 0, direction);
                if (rankOf(from) === (s.white ? 1 : 6) && b[twice] === EMPTY) append(from, twice);
            }
            for (const dx of [-1, 1]) {
                const target = offset(from, dx, direction);
                if (enemy(target) || (target >= 0 && target === s.ep)) pawn(from, target);
            }
        } else {
            const jumps = name === "n" ? knights : name === "b" ? diagonal : name === "r" ? straight : steps;
            for (const [dx, dy] of jumps) {
                let to = offset(from, dx, dy);
                while (to >= 0 && !own(b[to], s.white)) {
                    append(from, to);
                    if (enemy(to) || name === "n" || name === "k") break;
                    to = offset(to, dx, dy);
                }
            }
            if (name === "k" && from === (s.white ? 4 : 60) && !inCheck(s)) {
                for (const [symbol, step] of s.white ? [["K", 1], ["Q", -1]] : [["k", 1], ["q", -1]]) {
                    if (!s.rights.includes(symbol)) continue;
                    const rook = from + (step > 0 ? 3 : -4);
                    if (b[rook] !== (s.white ? "R" : "r")) continue;
                    if (b[from + step] !== EMPTY || b[from + 2 * step] !== EMPTY || (step < 0 && b[from - 3] !== EMPTY)) continue;
                    if (!attacked(b, from + step, !s.white)) append(from, from + 2 * step);
                }
            }
        }
    }
    return moves;
}

const rookRights = new Map([[0, "Q"], [7, "K"], [56, "q"], [63, "k"]]);

function applyUnchecked(s, move) {
    const from = parseSq(move);
    const to = parseSq(move.slice(2));
    const grid = s.grid.slice();
    const p = grid[from];
    const type = p.toLowerCase();
    const capture = grid[to] !== EMPTY || (type === "p" && to === s.ep);
    let rights = s.rights;
    if (type === "k") rights = rights.replace(s.white ? /[KQ]/g : /[kq]/g, "");
    for (const target of [from, to]) {
        if (rookRights.has(target)) rights = rights.replace(rookRights.get(target), "");
    }
    if (type === "p" && to === s.ep) grid[to + (s.white ? -8 : 8)] = EMPTY;
    grid[from] = EMPTY;
    grid[to] = move.length === 5 ? (s.white ? move[4].toUpperCase() : move[4]) : p;
    if (type === "k" && Math.abs(to - from) === 2) {
        const rook = from + (to > from ? 3 : -4);
        grid[(from + to) / 2] = grid[rook];
        grid[rook] = EMPTY;
    }
    return {
        grid,
        white: !s.white,
        rights,
        ep: type === "p" && Math.abs(to - from) === 16 ? (from + to) / 2 : -1,
        half: type === "p" || capture ? 0 : s.half + 1,
        full: s.full + Number(!s.white),
        history: s.history,
    };
}

export function legal(s) {
    return candidates(s).filter(move => !inCheck(applyUnchecked(s, move), s.white)).sort();
}

function epUsable(s) {
    if (s.ep < 0) return false;
    for (const dx of [-1, 1]) {
        const from = offset(s.ep, dx, s.white ? -1 : 1);
        if (
            from >= 0 &&
            s.grid[from] === (s.white ? "P" : "p") &&
            !inCheck(applyUnchecked(s, sqName(from) + sqName(s.ep)), s.white)
        ) {
            return true;
        }
    }
    return false;
}

export function key(s) {
    return [s.grid.join(""), s.white ? "w" : "b", s.rights, epUsable(s) ? s.ep : -1].join("/");
}

export function fromFEN(fenStr) {
    const [placement, side, castling, ep, half, full] = fenStr.split(" ");
    const grid = placement
        .split("/")
        .reverse()
        .join("")
        .replace(/[1-8]/g, n => EMPTY.repeat(Number(n)))
        .split("");
    if (grid.length !== 64 || !/[K]/.test(placement) || !/[k]/.test(placement)) {
        throw new Error("invalid board");
    }
    const s = {
        grid,
        white: side === "w",
        rights: castling === "-" ? "" : castling,
        ep: ep === "-" ? -1 : parseSq(ep),
        half: +half,
        full: +full,
        history: [],
    };
    s.history = [key(s)];
    return s;
}

export function fen(s) {
    const ranks = Array.from({length: 8}, (_, i) =>
        s.grid
            .slice((7 - i) * 8, (8 - i) * 8)
            .join("")
            .replace(/\.+/g, m => String(m.length)),
    );
    return [ranks.join("/"), s.white ? "w" : "b", s.rights || "-", epUsable(s) ? sqName(s.ep) : "-", s.half, s.full].join(" ");
}

function materialDraw(s) {
    const pieces = s.grid
        .map((name, sq) => ({name: name.toLowerCase(), sq}))
        .filter(p => p.name !== EMPTY && p.name !== "k");
    if (!pieces.length) return true;
    if (pieces.length === 1) return ["b", "n"].includes(pieces[0].name);
    return pieces.every(
        p => p.name === "b" && (fileOf(p.sq) + rankOf(p.sq)) % 2 === (fileOf(pieces[0].sq) + rankOf(pieces[0].sq)) % 2,
    );
}

function automaticDraw(s) {
    if (materialDraw(s)) return "dead-material";
    if (s.half >= 150) return "seventy-five-move-draw";
    const current = s.history.at(-1);
    if (s.history.filter(p => p === current).length >= 5) return "fivefold-repetition";
    return null;
}

export function play(s, move) {
    if (!legal(s).includes(move)) throw new Error("illegal chess move " + move);
    if (automaticDraw(s)) throw new Error("chess game already drawn");
    const next = applyUnchecked(s, move);
    next.history = [...s.history, key(next)];
    return next;
}

export function status(s) {
    if (!legal(s).length) return inCheck(s) ? (s.white ? "black-checkmate" : "white-checkmate") : "stalemate";
    return automaticDraw(s);
}

const startFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const seq = text => text.trim().split(/\s+/);

export const demos = [
    {name: "Fool's mate", moves: seq("f2f3 e7e5 g2g4 d8h4")},
    {name: "Scholar's mate", moves: seq("e2e4 e7e5 f1c4 b8c6 d1h5 g8f6 h5f7")},
    {name: "Légal pattern", moves: seq("e2e4 e7e5 g1f3 d7d6 f1c4 c8g4 b1c3 g7g6 f3e5 g4d1 c4f7 e8e7 c3d5")},
];

const variant = "e2e4 e7e5 g1f3 d7d6 f1c4 c8g4 b1c3 h7h6 f3e5 g4d1 c4f7";

export const probes = [
    {name: "Open king on a changed pawn position", prefix: seq("f2f4 e7e5 g2g4"), expected: "d8h4", objective: "mate-in-one"},
    {name: "Attack on f7 after a different defence", prefix: seq("e2e4 e7e5 f1c4 b8c6 d1h5 a7a6"), expected: "h5f7", objective: "mate-in-one"},
    {name: "Forced king escape after a changed flank move", prefix: seq(variant), expected: "e8e7", objective: "forced"},
    {name: "Knight finish after a different flank move", prefix: seq(variant + " e8e7"), expected: "c3d5", objective: "mate-in-one"},
    {name: "Queen finish from an unseen square pair", prefix: seq("e2e4 e7e5 f1c4 b8c6 d1f3 h7h6"), expected: "f3f7", objective: "mate-in-one"},
];

export const instructions = [
    "White moves first. Take turns moving one of your pieces to a legal square. Capture an opposing piece by moving onto its square. The board runs from a1 to h8.",
    "A rook moves along a rank or file. A bishop moves diagonally. A queen may do either. These pieces stop at the first occupied square.",
    "A knight moves two squares along one axis and one along the other, and may jump over pieces. A king moves one square and must stay safe from capture.",
    "A pawn moves one square forward into empty space. From its starting rank it may move two if both squares are empty. Pawns capture one square diagonally forward.",
    "Immediately after a two-square pawn advance, an adjacent enemy pawn may capture it en passant as if it had advanced one square. On the final rank a pawn must promote to a queen, rook, bishop or knight.",
    "To castle, move your king two squares toward an unmoved rook and move the rook across it. Both must still have castling rights, the path must be clear, and the king must start, pass and end on safe squares.",
    "When in check, remove the attack on your king. Checkmate wins. Stalemate draws. The referee also recognizes standard insufficient-material cases, fivefold repetition and the seventy-five-move automatic draw.",
];

export const writtenLesson = [
    ["White moves first in chess.", "white"],
    ["The rook moves straight.", "rook"],
    ["The bishop moves diagonally.", "bishop"],
    ["The queen moves straight or diagonally.", "queen"],
    ["The knight jumps two then one sideways.", "knight"],
    ["The king moves one square. Its move ends out of check.", "king"],
    ["The pawn moves one square forward, or two on its first move. It captures diagonally.", "pawn"],
    ["Promotion: a pawn on its last row becomes a queen, rook, bishop or knight.", "promotion"],
    ["To win: checkmate. The king is in check with no legal move.", "checkmate"],
    ["Stalemate is a draw. The king is out of check with no legal move.", "stalemate"],
];

export const ruleQuiz = [
    ["Who moves first in chess?", "white"],
    ["Which moves straight or diagonally?", "queen"],
    ["Which jumps two then one sideways?", "knight"],
    ["Which moves forward and captures diagonally?", "pawn"],
    ["King in check with no legal move. What is it?", "checkmate"],
];

export const chess = {
    start: () => fromFEN(startFen),
    legal,
    play,
    status,
    turn: s => (s.white ? 0 : 1),
    board: s => s.grid.slice(),
    key,
    fen,
    fromFEN,
    inCheck,
    demos,
    probes,
    instructions,
    writtenLesson,
    ruleQuiz,
};
