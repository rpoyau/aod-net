// English draughts (American checkers) referee, WCDF rules 1.13–1.21, 1.30–1.32 (NOT-SELF environment).
// Coordinates are a1..h8. Red starts at the top and moves toward rank 1.
const files = "abcdefgh";
const diagonals = [[-1, -1], [1, -1], [-1, 1], [1, 1]];
const belongs = (piece, side) => piece !== "." && piece.toLowerCase() === (side === 0 ? "r" : "w");
const directions = piece => (piece === "r" ? diagonals.slice(0, 2) : piece === "w" ? diagonals.slice(2) : diagonals);

const at = (square, dx, dy) => {
    const x = (square % 8) + dx;
    const y = Math.floor(square / 8) + dy;
    return x >= 0 && x < 8 && y >= 0 && y < 8 ? 8 * y + x : -1;
};

const code = square => files[square % 8] + (1 + Math.floor(square / 8));
const index = coord => files.indexOf(coord[0]) + 8 * (Number(coord[1]) - 1);
const crowns = (piece, square) => (piece === "r" && square < 8) || (piece === "w" && square >= 56);
const position = (board, turn) => board.join("") + turn;

export function start() {
    const board = Array.from({length: 64}, (_, square) => {
        const rank = Math.floor(square / 8);
        const file = square % 8;
        if ((rank + file) % 2 !== 0) return ".";
        return rank <= 2 ? "w" : rank >= 5 ? "r" : ".";
    });
    return {board, turn: 0, quietPlies: 0, counts: new Map([[position(board, 0), 1]])};
}

export function legal(state) {
    const {board, turn} = state;
    const jumps = [];
    const steps = [];
    for (let from = 0; from < 64; from++) {
        const piece = board[from];
        if (!belongs(piece, turn)) continue;
        const dirs = directions(piece);
        function extend(here, path, captured) {
            let continued = false;
            for (const [dx, dy] of dirs) {
                const middle = at(here, dx, dy);
                const land = at(here, 2 * dx, 2 * dy);
                if (land < 0 || !belongs(board[middle], 1 - turn) || captured.includes(middle)) continue;
                if (land !== from && board[land] !== ".") continue;
                continued = true;
                const nextPath = path + code(land);
                if (crowns(piece, land)) jumps.push(nextPath);
                else extend(land, nextPath, [...captured, middle]);
            }
            if (!continued && captured.length) jumps.push(path);
        }
        extend(from, code(from), []);
        for (const [dx, dy] of dirs) {
            const to = at(from, dx, dy);
            if (to >= 0 && board[to] === ".") steps.push(code(from) + code(to));
        }
    }
    return (jumps.length ? jumps : steps).sort();
}

function draw(state) {
    if (state.counts.get(position(state.board, state.turn)) >= 3) return "draw by repetition";
    if (state.quietPlies >= 80) return "draw by forty moves";
    return null;
}

export function status(state) {
    if (!legal(state).length) return state.turn === 0 ? "white wins" : "red wins";
    return draw(state);
}

export function play(state, move) {
    if (draw(state) || !legal(state).includes(move)) throw new Error("Illegal checkers move " + move);
    const path = move.match(/../g).map(index);
    const board = state.board.slice();
    const from = path[0];
    const to = path.at(-1);
    const piece = board[from];
    const capturing = Math.abs((path[1] % 8) - (from % 8)) === 2;
    board[from] = ".";
    if (capturing) {
        for (let i = 1; i < path.length; i++) board[(path[i - 1] + path[i]) / 2] = ".";
    }
    board[to] = crowns(piece, to) ? piece.toUpperCase() : piece;
    const turn = 1 - state.turn;
    const progress = capturing || piece === "w" || piece === "r";
    const quietPlies = progress ? 0 : state.quietPlies + 1;
    const counts = progress ? new Map() : new Map(state.counts);
    const key = position(board, turn);
    counts.set(key, (counts.get(key) ?? 0) + 1);
    return {board, turn, counts, quietPlies};
}

export const instructions = [
    "Play on the 32 dark squares. Red and White begin with twelve men each on the nearest three rows. Red moves first. Take turns moving one piece.",
    "Move a man one empty square diagonally forward. Red advances toward rank 1 and White toward rank 8. A king moves one empty square diagonally forward or backward.",
    "If any capture is available you must capture. Jump over an adjacent opposing piece onto the empty diagonal square immediately beyond it. Men jump forward and kings may jump either way.",
    "If another jump is available to the same piece, keep jumping. You may choose any complete jump path. Each enemy piece may be jumped only once per turn.",
    "A man that reaches the farthest rank becomes a king. Crowning completes its turn even when a new backward capture would be possible.",
    "Win by leaving the opponent with no legal move. This referee records a draw on the third occurrence of the same position and turn, or after each side has played forty moves with no capture or uncrowned man moving. Those draws are claimed by the referee automatically in this experiment.",
    "Coordinates name the start and each landing square in order, as in c3d4 or c3e5g7.",
];

export const demos = [
    {
        name: "Watched checkers 1",
        moves: "b6c5 e3d4 c5e3 f2d4 d6e5 a3b4 a7b6 g1f2 e7d6 d4c5 b6d4 g3h4 f8e7 h2g3 c7b6 b4a5 d6c5 a5c7 d8b6 c3b4 c5a3 h4g5 h6f4h2 f2g3 h2g1 d2c3 e5f4 c3e5 f6d4 g3e5 g7h6 e5d6 e7c5 b2c3 d4b2 a1c3 c5b4 c3a5c7 b8d6 e1f2 g1e3 c1b2 a3c1".split(" "),
        result: "red wins",
    },
    {
        name: "Watched checkers 2",
        moves: "d6c5 e3d4 c5e3 d2f4 c7d6 c1d2 b6c5 f4g5 f6h4 d2e3 g7f6 a3b4 c5a3c1 c3b4 c1b2 a1c3 f8g7 c3d4 f6e5 d4f6 e7g5 b4a5 d6c5 e3d4 c5e3 f2d4 h4f2 g1e3 g5f4 e3g5 h6f4 h2g3 f4h2 a5b6 a7c5e3 e1d2 e3c1".split(" "),
        result: "red wins",
    },
    {
        name: "Watched checkers 3",
        moves: "f6g5 c3d4 b6c5 d4b6 c7a5 g3f4 g7f6 a3b4 a5c3 d2b4 f8g7 e1d2 d6c5 b4d6f8 g5h4 f4e5 f6d4 e3c5 d8e7 f8d6 g7f6 d6c7 b8d6b4 f2g3 h4f2 g1e3 h6g5 b2a3 g5h4 a3c5 h8g7 a1b2 f6g5 c5b6 a7c5 b2a3 h4g3 h2f4h6f8 c5b4 a3c5".split(" "),
        result: "white wins",
    },
];

export const probes = [
    {name: "sole legal capture 1", prefix: ["h6g5", "a3b4", "b6c5", "b4a5", "d6e5", "e3f4", "g5e3", "f2d4b6"], expected: "a7c5", options: 1},
    {name: "demonstrator choice 1", prefix: ["f6g5", "c3d4", "e7f6", "e3f4", "g5e3", "d2f4"], expected: "f6e5", options: 9},
    {
        name: "sole legal capture 2",
        prefix: ["b6c5", "e3d4", "c5e3", "d2f4", "a7b6", "g3h4", "b6a5", "a3b4", "f6e5", "b4c5", "d6b4d2", "e1c3", "e5g3e1", "c3b4"],
        expected: "a5c3",
        options: 1,
    },
    {name: "demonstrator choice 2", prefix: ["b6a5", "c3b4", "a5c3"], expected: "d2b4", options: 2},
    {name: "sole legal capture 3", prefix: ["d6c5", "c3b4", "e7d6", "e3d4"], expected: "c5e3", options: 1},
    {name: "demonstrator choice 3", prefix: ["b6c5", "e3d4", "c5e3", "f2d4", "f6e5", "d4f6"], expected: "e7g5", options: 2},
];

export const writtenLesson = [
    ["Red moves first in checkers.", "red"],
    ["A man moves forward one square diagonally.", "man"],
    ["A capture jumps the opponent to the empty square beyond. A capture is required.", "capture"],
    ["After a jump, jump again with the same piece when it can capture again.", "again"],
    ["On the last row a man becomes a king. Its move ends.", "king"],
    ["A checkers king moves and jumps diagonally forward or backward.", "king"],
    ["Win in checkers when the opponent has no legal move.", "win"],
];

export const ruleQuiz = [
    ["Who moves first in checkers?", "red"],
    ["A man can jump the opponent to the empty square. What is required?", "capture"],
    ["After a jump the same piece can capture. What is the move?", "again"],
    ["Which moves diagonally backward in checkers?", "king"],
    ["The opponent has no legal move in checkers. What is it?", "win"],
];

export const checkers = {
    start,
    legal,
    play,
    status,
    turn: s => s.turn,
    board: s => s.board.slice(),
    instructions,
    demos,
    probes,
    writtenLesson,
    ruleQuiz,
};
