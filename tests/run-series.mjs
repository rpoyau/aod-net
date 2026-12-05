import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {createHash} from "node:crypto";
import {mkdirSync, writeFileSync} from "node:fs";
import {join} from "node:path";
import {createInterface} from "node:readline";

const [binary, source, stdlib, output] = process.argv.slice(2);
assert.ok(output, "usage: node run-series.mjs HOST NET.DEC STDLIB NEW_OUTPUT_DIR");
mkdirSync(output);
const gamesPerSeries = 128;
const evaluationPairs = 32;
const empty = Array(9).fill(0);
const active = 2;
const lines = [7, 56, 448, 73, 146, 292, 273, 84];
const jsonl = rows => rows.map(row => JSON.stringify(row) + "\n").join("");
const digest = value => createHash("sha256").update(value).digest("hex");
const save = (name, bytes) => writeFileSync(join(output, name), bytes, {flag: "wx"});

class Session {
    constructor() {
        this.child = spawn(binary, [source, stdlib], {stdio: ["pipe", "pipe", "pipe"]});
        this.stdin = this.child.stdin;
        this.rows = createInterface({input: this.child.stdout})[Symbol.asyncIterator]();
        this.stderr = "";
        this.child.stderr.on("data", s => this.stderr += s);
        this.exited = new Promise((resolve, reject) => {
            this.child.once("error", reject);
            this.child.once("exit", (code, signal) => resolve({code, signal}));
        });
    }

    async raw(command) {
        this.stdin.write(command + "\n");
        const {value, done} = await this.rows.next();
        assert.ok(!done, 'daemon exited before replying to "' + command + '": ' + this.stderr);
        return value;
    }

    async state(command) {
        const row = await this.raw(command);
        assert.ok(row.startsWith("OK "), command + " returned " + row);
        const fields = row.split(" ").slice(1).map(i => {
            assert.match(i, /^-?(0|[1-9][0-9]*)$/);
            const v = Number(i);
            assert.ok(Number.isSafeInteger(v));
            return v;
        });
        assert.equal(fields.length, 74);
        const s = {
            completed: fields[0], ply: fields[1], side: fields[2], outcome: fields[3],
            last: fields[4], picked: fields[5], removed: fields[6], restored: fields[7],
            board: fields.slice(8, 17), receipt: fields.slice(17, 26),
            origin: fields[26], cut: fields[27], retained: fields.slice(65, 74), row: fields,
        };
        checkStatus(s);
        return s;
    }

    async close() {
        assert.equal(await this.raw("quit"), "BYE");
        this.stdin.end();
        const {code, signal} = await this.exited;
        assert.equal(signal, null);
        assert.equal(code, 0, this.stderr);
    }
}

async function session(fn) {
    const host = new Session();
    try {
        const result = await fn(host);
        await host.close();
        return result;
    } finally {
        if (host.child.exitCode === null) host.child.kill();
    }
}

function outcome(board) {
    for (const player of [1, -1]) {
        let bits = 0;
        board.forEach((mark, index) => { if (mark === player) bits |= 1 << index; });
        if (lines.some(line => (line & bits) === line)) return player;
    }
    return board.includes(0) ? active : 0;
}

function residuals(board, pulse) {
    // Compare the one observed joint signed return with both isolated signed returns.
    return board.map(mark => Math.sign(mark + pulse) - (mark + pulse));
}

function checkStatus(s) {
    assert.equal(s.board.filter(v => v !== 0).length, s.ply);
    assert.ok(s.board.every(v => v === 0 || v === 1 || v === -1));
    assert.equal(s.side, s.ply % 2 === 0 ? 1 : -1);
    assert.equal(s.outcome, outcome(s.board));
    assert.ok(s.origin <= s.cut);
    const originBoard = s.row.slice(28, 37);
    const pulse = s.row[37];
    assert.deepEqual(s.row.slice(38, 47), originBoard);
    assert.deepEqual(s.row.slice(47, 56), Array(9).fill(pulse));
    assert.deepEqual(s.row.slice(56, 65), originBoard.map(a => Math.sign(a + pulse)));
    assert.deepEqual(s.receipt, residuals(originBoard, pulse));
    if (s.origin === -1) {
        assert.deepEqual(originBoard, empty);
        assert.equal(pulse, 0);
    } else {
        assert.equal(outcome(originBoard), pulse);
    }
    if (s.outcome === active) {
        assert.ok(s.origin < s.cut);
        const legal = Array.from({length: 9}, (_, i) => i).filter(i => s.board[i] === 0);
        const peak = Math.max(...legal.map(i => s.retained[i]));
        assert.equal(s.picked, legal.find(i => s.retained[i] === peak));
        assert.equal(s.removed, legal[0]);
        for (const move of [s.picked, s.removed, s.restored]) {
            assert.ok(move >= 0 && move < 9);
            assert.equal(s.board[move], 0);
        }
        assert.equal(s.picked, s.restored);
        if (!s.retained.some(v => v !== 0)) assert.equal(s.picked, s.removed);
    } else {
        assert.deepEqual([s.picked, s.removed, s.restored], [-1, -1, -1]);
        assert.deepEqual(s.receipt, residuals(s.board, s.outcome));
        assert.deepEqual(originBoard, s.board);
        assert.equal(pulse, s.outcome);
    }
}

function checkMove(before, after, square) {
    assert.equal(before.outcome, active);
    assert.equal(before.board[square], 0);
    const expected = [...before.board];
    expected[square] = before.side;
    assert.deepEqual(after.board, expected);
    assert.equal(after.last, square);
    assert.equal(after.cut, before.cut + 1);
    assert.equal(after.completed, before.completed + Number(after.outcome !== active));
    if (after.outcome === active) {
        assert.deepEqual(after.retained, before.retained);
        assert.equal(after.origin, before.origin);
        assert.deepEqual(after.row.slice(28), before.row.slice(28));
    } else {
        assert.equal(after.origin, after.cut);
        assert.deepEqual(after.retained, before.retained.map((total, i) => total + after.receipt[i]));
    }
}

function checkStart(before, next) {
    assert.notEqual(before.outcome, active);
    assert.deepEqual(next.board, empty);
    assert.equal(next.ply, 0);
    assert.equal(next.last, -1);
    assert.equal(next.completed, before.completed);
    assert.deepEqual(next.retained, before.retained);
    assert.equal(next.origin, before.origin);
    assert.equal(next.cut, before.cut + 1);
    assert.deepEqual(next.row.slice(28), before.row.slice(28));
}

async function runSelfPlay(host, extraStatus) {
    const records = [];
    let state = await host.state("status");
    assert.equal(state.completed, 0);
    assert.deepEqual(state.board, empty);
    assert.deepEqual(state.retained, empty);
    for (let i = 1; i <= gamesPerSeries; i++) {
        const start = state.row;
        const turns = [];
        while (state.outcome === active) {
            if (extraStatus) assert.deepEqual((await host.state("status")).row, state.row);
            const after = await host.state("move");
            checkMove(state, after, state.picked);
            turns.push(after.row);
            state = after;
        }
        records.push({game: i, start, turns});
        if (i < gamesPerSeries) {
            const next = await host.state("next");
            checkStart(state, next);
            state = next;
        }
    }
    return records;
}

async function controls(host) {
    const rows = [];
    let state = await host.state("status");
    async function rejects(cmd) {
        const response = await host.raw(cmd);
        assert.match(response, /^ERR /);
        assert.deepEqual((await host.state("status")).row, state.row);
        rows.push({cmd, response, unchanged: true});
    }
    await rejects("next");
    await rejects("play 9");
    await rejects("play -1");
    await rejects("play NaN");
    await rejects("move extra");
    await rejects("unknown");
    const fixtures = [
        {name: "X win", moves: [0, 3, 1, 4, 2], outcome: 1},
        {name: "O win", moves: [0, 3, 1, 4, 8, 5], outcome: -1},
        {name: "draw", moves: [0, 1, 2, 4, 3, 5, 7, 6, 8], outcome: 0},
    ];
    for (const fixture of fixtures) {
        for (const square of fixture.moves) {
            const after = await host.state("play " + square);
            checkMove(state, after, square);
            state = after;
            if (state.ply === 1) await rejects("play " + square);
        }
        assert.equal(state.outcome, fixture.outcome);
        await rejects("move");
        await rejects("play 8");
        const next = await host.state("next");
        checkStart(state, next);
        rows.push({fixture: fixture.name, externalMoves: fixture.moves, terminal: state.row, next: next.row});
        state = next;
    }
    return rows;
}

// Older histories differ at their first O win. Both subsequently receive the same
// full draw. They reach the same board, side, cut, most recent receipt and legal
// contacts with different cumulative receipts. All moves here are fixture inputs.
async function matchedHistory(firstGame) {
    return session(async host => {
        let state = await host.state("status");
        const draw = [0, 1, 2, 4, 3, 5, 7, 6, 8];
        for (const moves of [firstGame, draw]) {
            for (const cell of moves) {
                const after = await host.state("play " + cell);
                checkMove(state, after, cell);
                state = after;
            }
            const next = await host.state("next");
            checkStart(state, next);
            state = next;
        }
        assert.equal(state.completed, 2);
        assert.deepEqual(state.receipt, empty);
        const actual = await host.state("move");
        checkMove(state, actual, state.picked);
        return {firstGame, commonDraw: draw, probe: state.row, observedNext: actual.row};
    });
}

// Number each paired game in advance. Seat alternates between games. The opponent takes
// the first available square in its predeclared permutation, ignoring network history.
function ranking(game) {
    let x = (0x51A3B79D ^ game) >>> 0;
    const order = Array.from({length: 9}, (_, i) => i);
    for (let i = 8; i > 0; i--) {
        x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
        const j = x % (i + 1);
        [order[i], order[j]] = [order[j], order[i]];
    }
    return order;
}

async function pairedGame(host, start, game) {
    const seat = game % 2 === 1 ? 1 : -1;
    const order = ranking(game);
    let state = start;
    const moves = [];
    while (state.outcome === active) {
        const netTurn = seat === state.side;
        const square = netTurn ? state.picked : order.find(sq => state.board[sq] === 0);
        const after = await host.state(netTurn ? "move" : "play " + square);
        checkMove(state, after, square);
        moves.push(square);
        state = after;
    }
    return {record: {game, seat, order, opening: start.row, moves, outcome: state.outcome}, terminal: state};
}

async function pairedTrial(retained) {
    const records = [];
    let start = await retained.state("status");
    for (let game = 1; game <= evaluationPairs; game++) {
        const result = await pairedGame(retained, start, game);
        const fresh = await session(async host => pairedGame(host, await host.state("status"), game));
        assert.deepEqual(result.record.order, fresh.record.order);
        assert.equal(result.record.seat, fresh.record.seat);
        records.push({retained: result.record, fresh: fresh.record});
        if (game < evaluationPairs) {
            start = await retained.state("next");
            checkStart(result.terminal, start);
        }
    }
    return records;
}

function summarizePairs(rows, arm) {
    const totals = {win: 0, draw: 0, loss: 0};
    for (const row of rows) {
        const {seat, outcome} = row[arm];
        const result = seat * outcome;
        totals[result > 0 ? "win" : result < 0 ? "loss" : "draw"]++;
    }
    return totals;
}

const first = await session(h => runSelfPlay(h, false));
const trace = jsonl(first);
save("selfplay.jsonl", trace);
const repeat = await session(h => runSelfPlay(h, true));
const repeated = jsonl(repeat);
assert.equal(digest(trace), digest(repeated));
assert.ok(Buffer.from(trace).equals(Buffer.from(repeated)));
const negative = await session(controls);
save("controls.jsonl", jsonl(negative));
const historyA = await matchedHistory([3, 0, 4, 1, 8, 2]);
const historyB = await matchedHistory([0, 3, 1, 4, 8, 5]);
function heldFixed(probe) {
    return probe.slice(0, 65).filter((_, i) => i !== 5 && i !== 7);
}
assert.deepEqual(heldFixed(historyA.probe), heldFixed(historyB.probe));
assert.notDeepEqual(historyA.probe.slice(65), historyB.probe.slice(65));
assert.notEqual(historyA.probe[5], historyB.probe[5]);
save("matched-history.jsonl", jsonl([historyA, historyB]));
const pairs = await session(pairedTrial);
save("paired-opponent.jsonl", jsonl(pairs));
const summary = {
    selfplay: {
        games: first.length, netMoves: first.reduce((n, g) => n + g.turns.length, 0),
        X: 0, O: 0, draws: 0, changedByRemoval: 0, changedOpenings: 0,
        distinctOpeningMoves: [], originCutAtLastTerminal: first.at(-1).turns.at(-1)[26],
    },
    detachedTraceSha256: digest(trace), additionalPassiveReadsTraceSha256: digest(repeated),
    invalidRequestsRejectedWithoutMutation: negative.filter(n => n.unchanged).length,
    externalOutcomeFixtures: negative.filter(n => n.fixture).map(n => n.fixture),
    matchedOlderHistory: {
        sharedGamesFinished: historyA.probe[0], sharedCut: historyA.probe[27], sharedLastPulse: historyA.probe[37],
        sameCutMoveA: historyA.probe[5], sameCutMoveB: historyB.probe[5], removedMoveBoth: historyA.probe[6],
    },
    pairedOpponent: {
        gamesPerArm: pairs.length, retained: summarizePairs(pairs, "retained"), fresh: summarizePairs(pairs, "fresh"),
        pairsWithDifferentOutcomes: pairs.filter(p => p.retained.outcome !== p.fresh.outcome).length,
        pairsWithDifferentMoves: pairs.filter(p => p.retained.moves.join() !== p.fresh.moves.join()).length,
        betterForRetained: pairs.filter(p => p.retained.seat * (p.retained.outcome - p.fresh.outcome) > 0).length,
        worseForRetained: pairs.filter(p => p.retained.seat * (p.retained.outcome - p.fresh.outcome) < 0).length,
        bySeat: Object.fromEntries([["X", 1], ["O", -1]].map(([name, seat]) => {
            const selected = pairs.filter(p => p.retained.seat === seat);
            return [name, {retained: summarizePairs(selected, "retained"), fresh: summarizePairs(selected, "fresh")}];
        })),
    },
};
const seen = new Set();
for (const {start, turns} of first) {
    seen.add(start[5]);
    if (start[5] !== start[6]) summary.selfplay.changedOpenings++;
    for (const state of [start, ...turns.slice(0, -1)]) {
        if (state[5] !== state[6]) summary.selfplay.changedByRemoval++;
    }
    const result = turns.at(-1)[3];
    summary.selfplay[result === 1 ? "X" : result === -1 ? "O" : "draws"]++;
}
summary.selfplay.distinctOpeningMoves = [...seen];
save("summary.json", JSON.stringify(summary, null, 2) + "\n");
process.stdout.write(JSON.stringify(summary) + "\n");
