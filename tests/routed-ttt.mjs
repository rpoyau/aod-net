import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {createHash} from "node:crypto";
import {mkdtempSync, rmSync, writeFileSync} from "node:fs";
import net from "node:net";
import {tmpdir} from "node:os";
import {join, resolve} from "node:path";
import {createInterface} from "node:readline";

const args = process.argv.slice(2);
const full131k = args.includes("--full-131072");
const positional = args.filter(a => !a.startsWith("--"));
const [gameBinArg, sessionBinArg, reportPathArg] = positional;
assert.ok(
    gameBinArg && sessionBinArg,
    "usage: node tests/routed-ttt.mjs GAME_BIN SESSION_BIN [REPORT_JSON] [--full-131072]",
);

const gameBin = resolve(gameBinArg);
const sessionBin = resolve(sessionBinArg);
const reportPath = reportPathArg ? resolve(reportPathArg) : null;

const sha256 = v => createHash("sha256").update(v).digest("hex");
const digestJson = v => sha256(JSON.stringify(v));

const WIN_LINES = [7, 56, 448, 73, 146, 292, 273, 84];
const hasWin = mask => WIN_LINES.some(line => (mask & line) === line);

function parseInspect(fields) {
    assert.equal(fields.length, 56, `expected 56 route_inspect fields, got ${fields.length}`);
    assert.equal(fields[0], 2, `unexpected inspect schema version ${fields[0]}`);
    const lengthAllocated = {};
    const lengthNonzero = {};
    for (let L = 2; L <= 9; L++) {
        lengthAllocated[L] = fields[17 + (L - 2)];
        lengthNonzero[L] = fields[25 + (L - 2)];
    }
    return {
        schema: fields[0],
        mode: fields[1],
        span: fields[2],
        cap: fields[3],
        policy: fields[4],
        completed: fields[5],
        ply: fields[6],
        side: fields[7],
        outcome: fields[8],
        last: fields[9],
        receiptCut: fields[10],
        decisionCut: fields[11],
        allocated: fields[12],
        nonzero: fields[13],
        acceptedInserts: fields[14],
        refusedInserts: fields[15],
        evictions: fields[16],
        lengthAllocated,
        lengthNonzero,
        contexts: fields.slice(33, 42),
        xHomeo: {
            balance: fields[42],
            burden: fields[43],
            wins: fields[44],
            losses: fields[45],
            draws: fields[46],
            restCount: fields[47],
            lastDrive: fields[48],
        },
        oHomeo: {
            balance: fields[49],
            burden: fields[50],
            wins: fields[51],
            losses: fields[52],
            draws: fields[53],
            restCount: fields[54],
            lastDrive: fields[55],
        },
    };
}

class StdioClient {
    constructor(binary, extraArgs = [], envExtra = {}) {
        this.child = spawn(binary, extraArgs, {
            stdio: ["pipe", "pipe", "pipe"],
            env: {...process.env, ...envExtra},
        });
        this.stdin = this.child.stdin;
        this.lines = createInterface({input: this.child.stdout})[Symbol.asyncIterator]();
        this.stderr = "";
        this.child.stderr.on("data", d => (this.stderr += d));
        this.exited = new Promise((res, rej) => {
            this.child.once("error", rej);
            this.child.once("exit", (code, signal) => res({code, signal}));
        });
    }

    async raw(cmd) {
        this.stdin.write(cmd + "\n");
        const {value, done} = await this.lines.next();
        assert.ok(!done, `daemon exited before replying to "${cmd}": ${this.stderr}`);
        return value.trim();
    }

    async ok(cmd) {
        const line = await this.raw(cmd);
        assert.ok(line.startsWith("OK "), `"${cmd}" failed: ${line}`);
        return line.slice(3).split(" ").map(Number);
    }

    async err(cmd) {
        const line = await this.raw(cmd);
        assert.ok(line.startsWith("ERR"), `expected ERR for "${cmd}", got "${line}"`);
        return line;
    }

    async inspect() {
        return parseInspect(await this.ok("route_inspect"));
    }

    async graph() {
        const entries = [];
        let offset = 0;
        const limit = 2048;
        let total = null;
        while (true) {
            const page = await this.ok(`route_graph_page ${offset} ${limit}`);
            total = page[0];
            const start = page[1];
            const count = page[2];
            assert.equal(start, offset);
            assert.equal(page.length, 3 + 2 * count);
            for (let i = 0; i < count; i++) {
                entries.push([page[3 + 2 * i], page[3 + 2 * i + 1]]);
            }
            offset += count;
            if (offset >= total) break;
        }
        assert.equal(entries.length, total);
        return entries;
    }

    async close() {
        assert.equal(await this.raw("quit"), "BYE");
        this.stdin.end();
        const {code, signal} = await this.exited;
        assert.equal(signal, null);
        assert.equal(code, 0, this.stderr);
    }
}

async function withGame(fn, envExtra = {}) {
    const client = new StdioClient(gameBin, [], envExtra);
    try {
        const out = await fn(client);
        await client.close();
        return out;
    } finally {
        if (client.child.exitCode === null) client.child.kill();
    }
}

async function withUnixClient(sockPath, fn) {
    const sock = await new Promise((resolveConn, rejectConn) => {
        const s = net.createConnection(sockPath);
        s.once("connect", () => resolveConn(s));
        s.once("error", rejectConn);
    });
    const lines = createInterface({input: sock})[Symbol.asyncIterator]();
    const api = {
        async raw(cmd) {
            sock.write(cmd + "\n");
            const {value, done} = await lines.next();
            assert.ok(!done, `unix client EOF on "${cmd}"`);
            return value.trim();
        },
        async ok(cmd) {
            const line = await this.raw(cmd);
            assert.ok(line.startsWith("OK "), `unix "${cmd}" failed: ${line}`);
            return line.slice(3).split(" ").map(Number);
        },
        closeSocket() {
            sock.end();
        },
    };
    try {
        return await fn(api);
    } finally {
        sock.destroy();
    }
}

function ranking(seed) {
    let x = (0x51a3b79d ^ seed) >>> 0;
    const order = Array.from({length: 9}, (_, i) => i);
    for (let i = 8; i > 0; i--) {
        x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
        const j = x % (i + 1);
        [order[i], order[j]] = [order[j], order[i]];
    }
    return order;
}

function tacticalOpponentMove(board, side, order) {
    const legal = order.filter(sq => board[sq] === 0);
    const maskFor = s => board.reduce((m, v, i) => (v === s ? m | (1 << i) : m), 0);
    const myMask = maskFor(side);
    const oppMask = maskFor(-side);
    for (const sq of legal) {
        if (hasWin(myMask | (1 << sq))) return sq;
    }
    for (const sq of legal) {
        if (hasWin(oppMask | (1 << sq))) return sq;
    }
    return legal[0];
}

function canonicalOrbit(path) {
    const choices = [];
    for (let reflect = 0; reflect < 2; reflect++) {
        for (let turn = 0; turn < 4; turn++) {
            const board = Array(9).fill(".");
            for (let k = 0; k < path.length; k++) {
                const i = path[k];
                let x = i % 3;
                let y = Math.floor(i / 3);
                if (reflect) x = 2 - x;
                for (let r = 0; r < turn; r++) [x, y] = [2 - y, x];
                board[3 * y + x] = k % 2 ? "O" : "X";
            }
            choices.push(board.join(""));
        }
    }
    return choices.sort()[0];
}

function buildLongCurriculum(limitGames) {
    const compare = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
    const cells = [0, 1, 2, 3, 4, 5, 6, 7, 8];
    const cases = [];
    function opens(path, x, o) {
        if (path.length === 4) {
            const winning = cells.filter(i => !((x | o) & (1 << i)) && hasWin(x | (1 << i)));
            cases.push({path: [...path], orbit: canonicalOrbit(path), win: winning.length === 1 ? winning[0] : null});
            return;
        }
        for (const i of cells) {
            if (!((x | o) & (1 << i))) {
                if (path.length % 2) opens([...path, i], x, o | (1 << i));
                else opens([...path, i], x | (1 << i), o);
            }
        }
    }
    opens([], 0, 0);
    const tactical = cases.filter(s => s.win !== null);
    const reserved = [...new Set(tactical.map(s => s.orbit))]
        .map(k => [sha256("ttt-size-holdout-v1/" + k), k])
        .sort((a, b) => compare(a[0], b[0]))
        .slice(0, 16)
        .map(p => p[1]);
    const reservedSet = new Set(reserved);
    const probes = tactical.filter(s => reservedSet.has(s.orbit));
    assert.equal(probes.length, 496);
    const forbidden = new Set(probes.map(s => s.path.join("")));
    const games = [];
    function visit(path, x, o, invalid) {
        if (path.length === 4) invalid = forbidden.has(path);
        const winner = hasWin(x) ? 1 : hasWin(o) ? -1 : 0;
        if (winner || path.length === 9) {
            if (!invalid) games.push({path, outcome: winner, rank: sha256("ttt-size-demonstrations-v1/" + path)});
            return;
        }
        for (const i of cells) {
            if (!((x | o) & (1 << i))) {
                if (path.length % 2) visit(path + i, x, o | (1 << i), invalid);
                else visit(path + i, x | (1 << i), o, invalid);
            }
        }
    }
    visit("", 0, 0, false);
    const ordered = games
        .sort((a, b) => compare(a.rank, b.rank) || compare(a.path, b.path))
        .slice(0, limitGames)
        .map(g => ({moves: Array.from(g.path, Number), outcome: g.outcome}));
    return {probes, paths: ordered, reserved};
}

// ============================================================================
// 1. Flat Compatibility + Cut-8 Contact-6 Intervention
// ============================================================================
const flatCut8 = await withGame(async c => {
    const st0 = await c.ok("status");
    assert.equal(st0.length, 74);
    for (let i = 0; i < 7; i++) {
        await c.ok("move");
    }
    const at7 = await c.ok("status");
    assert.equal(at7[3], 1);
    assert.equal(at7[27], 7);
    const at8 = await c.ok("next");
    assert.equal(at8[27], 8);
    const hz = await c.ok("probe_contact_horizon 6 4");
    assert.deepEqual(hz, [6, -1, 4, 1, 3, 5, 7, 1, 3, 5, 6, 1, 3, 5, 7]);
    const single = await c.ok("probe_contact 6");
    assert.equal(single[0], 6);
    assert.equal(single[1], -1);
    assert.equal(single[2], single[4]);
    const afterProbe = await c.ok("status");
    assert.deepEqual(afterProbe, at8, "passive flat cut-8 probe must not mutate live state");
    return {
        cut: at8[27],
        baseline4: hz.slice(3, 7),
        removedContact6: hz.slice(7, 11),
        restored4: hz.slice(11, 15),
    };
});

// ============================================================================
// 2. Cap=1 Terminal Peek + Keep-Alive Persistence Across Client Connections
// ============================================================================
const keepAliveResult = await (async () => {
    const dir = mkdtempSync(join(tmpdir(), "aod-net-ttt-keepalive-"));
    const sockPath = join(dir, "ttt.sock");
    const srv = spawn(gameBin, ["--keep-alive"], {
        stdio: ["ignore", "pipe", "pipe"],
        env: {...process.env, AOD_NET_MOUNT: `unix-listen:${sockPath}:/net/bus`},
    });
    let srvErr = "";
    srv.stderr.on("data", d => (srvErr += d));
    const exited = new Promise((res, rej) => {
        srv.once("error", rej);
        srv.once("exit", (code, sig) => res({code, sig}));
    });
    // Wait briefly for socket creation
    for (let attempt = 0; attempt < 100; attempt++) {
        try {
            const res1 = await withUnixClient(sockPath, async c1 => {
                await c1.ok("configure recursive 9 1 compat");
                for (const sq of [0, 3, 1, 4]) await c1.ok(`play ${sq}`);
                const beforeInsp = parseInspect(await c1.ok("route_inspect"));
                assert.equal(beforeInsp.ply, 4);
                assert.equal(beforeInsp.decisionCut, 4);
                assert.equal(beforeInsp.allocated, 0);

                // Double terminal preview must agree and leave live state untouched
                const p1Status = await c1.ok("peek 2");
                const p1Insp = parseInspect(await c1.ok("peek_inspect 2"));
                const p2Status = await c1.ok("peek 2");
                const p2Insp = parseInspect(await c1.ok("peek_inspect 2"));
                assert.deepEqual(p1Status, p2Status);
                assert.deepEqual(p1Insp, p2Insp);
                assert.equal(p1Status[3], 1);
                assert.equal(p1Status[27], 5);
                assert.deepEqual(p1Status.slice(65, 74), [-1, -1, -1, 0, 0, 0, 0, 0, 0]);
                assert.equal(p1Insp.allocated, 1);
                assert.equal(p1Insp.nonzero, 1);
                assert.ok(p1Insp.refusedInserts >= 1);

                const stillBefore = parseInspect(await c1.ok("route_inspect"));
                assert.deepEqual(stillBefore, beforeInsp, "live state changed after peek!");

                // Commit once and open next board
                const committedStatus = await c1.ok("play 2");
                assert.deepEqual(committedStatus, p1Status);
                assert.deepEqual(await c1.ok("route_get 42"), [1, -1]);
                assert.deepEqual(await c1.ok("route_get 53"), [0, 0]);
                await c1.ok("next");
                const afterNext = parseInspect(await c1.ok("route_inspect"));
                assert.equal(afterNext.completed, 1);
                assert.equal(afterNext.ply, 0);
                assert.equal(afterNext.decisionCut, 6);
                assert.equal(afterNext.allocated, 1);
                c1.closeSocket();
                return afterNext;
            });

            // Client 2 reconnects to the SAME persistent --keep-alive daemon!
            const res2 = await withUnixClient(sockPath, async c2 => {
                const persisted = parseInspect(await c2.ok("route_inspect"));
                assert.equal(persisted.completed, 1);
                assert.equal(persisted.decisionCut, 6);
                assert.equal(persisted.allocated, 1);
                assert.deepEqual(await c2.ok("route_get 42"), [1, -1]);
                assert.equal(await c2.raw("quit"), "BYE");
                return persisted;
            });
            const {code, sig} = await exited;
            assert.equal(sig, null);
            assert.equal(code, 0, srvErr);
            rmSync(dir, {recursive: true, force: true});
            return {
                cap: 1,
                previewVerifiedTwice: true,
                persistedAcrossKeepAliveReconnect: true,
                completed: res2.completed,
                cut: res2.decisionCut,
                allocated: res2.allocated,
                key42: -1,
            };
        } catch (err) {
            if (attempt < 99 && (err.code === "ENOENT" || err.code === "ECONNREFUSED")) {
                await new Promise(r => setTimeout(r, 25));
                continue;
            }
            if (srv.exitCode === null) srv.kill();
            rmSync(dir, {recursive: true, force: true});
            throw err;
        }
    }
})();

// ============================================================================
// 3. 128-Game Rotating Curriculum: Probe-On vs Probe-Off, Game 9, Cut 409,
//    & 16-Game Observer Block Cut Accounting
// ============================================================================
async function runRotating128(withProbes) {
    return withGame(async c => {
        await c.ok("configure recursive 9 4096 compat");
        const endings = [];
        const blocks = [];
        let curBlock = null;
        let game9Witness = null;
        let cut409Witness = null;
        let allRemovedChanges = 0;

        for (let g = 0; g < 128; g++) {
            if (g % 16 === 0) {
                curBlock = {
                    blockIndex: g / 16 + 1,
                    startGame: g + 1,
                    endGame: g + 16,
                    memberCutIds: [],
                    terminalCutIds: [],
                    games: 0,
                    decisions: 0,
                    winsX: 0,
                    winsO: 0,
                    draws: 0,
                };
                blocks.push(curBlock);
            }
            const moves = [];
            let insp = await c.inspect();
            const opening = g % 9;
            // Opening move (external)
            await c.ok(`play ${opening}`);
            moves.push(opening);
            curBlock.memberCutIds.push(insp.decisionCut);
            insp = await c.inspect();

            while (insp.outcome === 2) {
                const cutBefore = insp.decisionCut;
                curBlock.memberCutIds.push(cutBefore);
                curBlock.decisions++;

                if (withProbes) {
                    const bankProbe = await c.ok("probe_bank");
                    if (bankProbe[4] === 1) allRemovedChanges++;
                    if (cutBefore === 409) {
                        // Cut 409 witness: 7->0->8->1 (depth 2, dst 1, prefix 819, key 8192)
                        const pr = await c.ok("probe_route 2 1");
                        cut409Witness = {
                            game: g + 1,
                            ply: insp.ply,
                            cut: cutBefore,
                            prefix: pr[0],
                            key: pr[1],
                            weight: pr[2],
                            chosen: pr[3],
                            removed: pr[4],
                            restored: pr[5],
                            currentChanged: pr[6],
                            moveChanged: pr[7],
                            bankProbe,
                        };
                    }
                }
                const st = await c.ok("move");
                moves.push(st[4]);
                insp = await c.inspect();
            }

            curBlock.games++;
            curBlock.terminalCutIds.push(insp.receiptCut);
            if (insp.outcome === 1) curBlock.winsX++;
            else if (insp.outcome === -1) curBlock.winsO++;
            else curBlock.draws++;

            let graphHash = null;
            if (withProbes && (g === 0 || g === 8 || g === 127)) {
                graphHash = digestJson(await c.graph());
            }
            if (withProbes && g === 8) {
                const el475 = await c.ok("probe_eligibility 475");
                const el75 = await c.ok("probe_eligibility 75");
                game9Witness = {
                    game: 9,
                    cut: insp.receiptCut,
                    moves: moves.slice(),
                    allocated: insp.allocated,
                    graphHash,
                    route_3_6_4: {key: el475[0], actualDelta: el475[1], blankDelta: el475[2]},
                    pair_6_4: {key: el75[0], actualDelta: el75[1], blankDelta: el75[2]},
                };
            }
            endings.push({
                game: g + 1,
                cut: insp.receiptCut,
                moves,
                outcome: insp.outcome,
                allocated: insp.allocated,
                nonzero: insp.nonzero,
                graphHash,
            });
            if (g < 127) {
                await c.ok("next");
            }
        }
        const finalGraph = await c.graph();
        const finalInspect = await c.inspect();
        const finalGraphHash = digestJson(finalGraph);
        return {
            endings,
            blocks,
            game9Witness,
            cut409Witness,
            allRemovedChanges,
            finalInspect,
            finalGraphHash,
        };
    });
}

const rotOff = await runRotating128(false);
const rotOn = await runRotating128(true);
assert.equal(rotOff.finalGraphHash, rotOn.finalGraphHash, "probes must not perturb committed graph");
assert.deepEqual(
    rotOff.endings.map(e => [e.game, e.cut, e.moves, e.outcome, e.allocated, e.nonzero]),
    rotOn.endings.map(e => [e.game, e.cut, e.moves, e.outcome, e.allocated, e.nonzero]),
    "probe-on vs probe-off committed trajectories diverged!",
);
// Exact match against pinned UPDATE_REQUEST.md / rotating-probe.json
assert.equal(rotOn.finalInspect.allocated, 193);
assert.equal(rotOn.finalInspect.nonzero, 186);
assert.equal(rotOn.endings[0].graphHash, "27e53f05b61afec38ca1bdfdc39f580cde3bf9785e40f2d67649b496d24ac0c1");
assert.equal(rotOn.game9Witness.graphHash, "ac85cafbdaed5861625f23766b626299334d44f9ec849052e985897b52b54532");
assert.equal(rotOn.game9Witness.route_3_6_4.actualDelta, -1);
assert.equal(rotOn.game9Witness.route_3_6_4.blankDelta, 0);
assert.equal(rotOn.game9Witness.pair_6_4.actualDelta, -1);
assert.equal(rotOn.game9Witness.pair_6_4.blankDelta, -1);
assert.equal(rotOn.cut409Witness.prefix, 819);
assert.equal(rotOn.cut409Witness.key, 8192);
assert.equal(rotOn.cut409Witness.weight, -1);
assert.equal(rotOn.cut409Witness.chosen, 5);
assert.equal(rotOn.cut409Witness.removed, 1);
assert.equal(rotOn.cut409Witness.restored, 5);
assert.equal(rotOn.cut409Witness.currentChanged, 1);
assert.equal(rotOn.cut409Witness.moveChanged, 1);
assert.equal(rotOn.finalGraphHash, "2d3d04182e558d23e241d3740e8b0a23188689f3e25d660d722305e1fde620ac");

// Exact 16-game observer block accounting sums
assert.equal(rotOn.blocks.length, 8);
assert.equal(rotOn.blocks.reduce((s, b) => s + b.games, 0), 128);
assert.equal(
    rotOn.blocks.reduce((s, b) => s + b.winsX + b.winsO + b.draws, 0),
    128,
);
assert.equal(
    rotOn.blocks.reduce((s, b) => s + b.terminalCutIds.length, 0),
    rotOn.endings.length,
);

// ============================================================================
// 4. Independent Pair vs Recursive on Symmetry-Reserved Held-Out Curriculum
// ============================================================================
const curriculumLimit = full131k ? 131072 : 2048;
const cur = buildLongCurriculum(curriculumLimit);

async function runHeldOutArm(modeName, span, cap, policyName, paths, checkpoints) {
    const arenaCap = "16777216";
    const fuel = paths.length >= 16384 ? "500000000000" : "2000000000";
    const cpSet = new Set(checkpoints);
    return withGame(
        async c => {
            await c.ok(`configure ${modeName} ${span} ${cap} ${policyName}`);
            const rows = [];
            let prevCorrectMask = null;
            let i = 0;
            while (i < paths.length) {
                let batchEnd = Math.min(paths.length, i + 64);
                for (let k = i; k < batchEnd; k++) {
                    if (cpSet.has(k + 1)) {
                        batchEnd = k + 1;
                        break;
                    }
                }
                let chunk = "";
                for (let k = i; k < batchEnd; k++) {
                    chunk += `play_game_next ${paths[k].moves.join(",")}\n`;
                }
                c.stdin.write(chunk);
                for (let k = i; k < batchEnd; k++) {
                    const {value, done} = await c.lines.next();
                    assert.ok(!done, `daemon exited at game ${k + 1}: ${c.stderr}`);
                    assert.ok(value.trim().startsWith("OK "), `play_game_next failed at game ${k + 1}: ${value}`);
                }
                i = batchEnd;
                const g = i;
                if (cpSet.has(g)) {
                    const insp = await c.inspect();
                    const routedChoices = [];
                    const flatChoices = [];
                    let routedCorrect = 0;
                    let flatCorrect = 0;
                    const curMask = [];
                    let probeChunk = "";
                    for (const p of cur.probes) {
                        probeChunk += `eval_path ${p.path.join(",")}\n`;
                    }
                    c.stdin.write(probeChunk);
                    for (const p of cur.probes) {
                        const {value, done} = await c.lines.next();
                        assert.ok(!done, `daemon exited during eval_path: ${c.stderr}`);
                        const line = value.trim();
                        assert.ok(line.startsWith("OK "), `eval_path failed: ${line}`);
                        const [rm, fm] = line.slice(3).split(" ").map(Number);
                        routedChoices.push(rm);
                        flatChoices.push(fm);
                        const ok = rm === p.win;
                        if (ok) routedCorrect++;
                        if (fm === p.win) flatCorrect++;
                        curMask.push(ok);
                    }
                    let gained = 0;
                    let lost = 0;
                    if (prevCorrectMask) {
                        for (let k = 0; k < curMask.length; k++) {
                            if (curMask[k] && !prevCorrectMask[k]) gained++;
                            if (!curMask[k] && prevCorrectMask[k]) lost++;
                        }
                    }
                    prevCorrectMask = curMask;
                    const gHash = digestJson(await c.graph());
                    rows.push({
                        games: g,
                        mode: modeName,
                        span,
                        cap,
                        policy: policyName,
                        allocated: insp.allocated,
                        nonzero: insp.nonzero,
                        acceptedInserts: insp.acceptedInserts,
                        refusedInserts: insp.refusedInserts,
                        evictions: insp.evictions,
                        lengthAllocated: insp.lengthAllocated,
                        routedCorrect,
                        flatCorrect,
                        gainedFromPrev: gained,
                        lostFromPrev: lost,
                        graphHash: gHash,
                        choicesHash: digestJson(routedChoices),
                    });
                }
            }
            return rows;
        },
        {AOD_NET_ARENA_CAP: arenaCap, AOD_NET_FUEL: fuel},
    );
}

function reorderBySalt(paths, salt) {
    const compare = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
    return paths
        .map(g => {
            const h = g.moves.join("");
            return {g, h, rank: sha256(salt + h)};
        })
        .sort((a, b) => compare(a.rank, b.rank) || compare(a.h, b.h))
        .map(x => x.g);
}

const checkpoints = full131k ? [2048, 4096, 131072] : [512, 2048];
const pairCap64 = await runHeldOutArm("pair", 2, 64, "compat", cur.paths.slice(0, 2048), [512, 2048]);
let pairCapBig;
let recCap4096;
let recCap4096Order2;
let recCap4096Order3;
let recCap262144 = null;
const pathsOrder2 = reorderBySalt(cur.paths, "aod-resize-order-2/");
const pathsOrder3 = reorderBySalt(cur.paths, "aod-resize-order-3/");
if (full131k) {
    [pairCapBig, recCap4096] = await Promise.all([
        runHeldOutArm("pair", 2, 262144, "compat", cur.paths, checkpoints),
        runHeldOutArm("recursive", 9, 4096, "compat", cur.paths, checkpoints),
    ]);
    [recCap262144, recCap4096Order2] = await Promise.all([
        runHeldOutArm("recursive", 9, 262144, "compat", cur.paths, [4096, 131072]),
        runHeldOutArm("recursive", 9, 4096, "compat", pathsOrder2, [131072]),
    ]);
    recCap4096Order3 = await runHeldOutArm("recursive", 9, 4096, "compat", pathsOrder3, [131072]);
    // Exact native qualification against frozen growing-size/long.json & order-control.json!
    const pFinal = pairCapBig.at(-1);
    const r4096Final = recCap4096.at(-1);
    const r4096O2 = recCap4096Order2.at(-1);
    const r4096O3 = recCap4096Order3.at(-1);
    const rBigFinal = recCap262144.at(-1);
    assert.equal(pFinal.allocated, 72);
    assert.equal(pFinal.routedCorrect, 104);
    assert.equal(pFinal.graphHash, "1a7f1f1387413a373d73f8c32633d8ceff0ee5a7127d19aee56d5317994988c1");
    assert.equal(pFinal.choicesHash, "d7e166b8e0f43791335000f229556d329099027304160bbf185160ef4c873023");

    assert.equal(r4096Final.allocated, 4096);
    assert.equal(r4096Final.nonzero, 4028);
    assert.equal(r4096Final.routedCorrect, 111);
    assert.equal(r4096Final.flatCorrect, 88);
    assert.equal(r4096Final.graphHash, "ecaf21ee0f269fe70afce30637c62283cd22a359e86be0ab3d2479514894cdc5");
    assert.equal(r4096Final.choicesHash, "d585d1d19a947e266499e7bba2e7fa9cf1a8ba936f91fdad10d378cdab02fbd0");

    assert.equal(r4096O2.allocated, 4096);
    assert.equal(r4096O2.nonzero, 4005);
    assert.equal(r4096O2.routedCorrect, 111);
    assert.equal(r4096O2.graphHash, "af1466df826290c3b0dcaf8ed48ec8bec4bdeaabe1f5da1b274c820e643de9d8");
    assert.equal(r4096O2.choicesHash, "ef66e1fe12258f58392791b6a5e28ff82dfcedfdd1be8a490562adaa4a144324");

    assert.equal(r4096O3.allocated, 4096);
    assert.equal(r4096O3.nonzero, 4014);
    assert.equal(r4096O3.routedCorrect, 111);
    assert.equal(r4096O3.graphHash, "8c01b832c9525438578d9689cf9e106c37c6fc569d73b30d49e67c49143d4236");
    assert.equal(r4096O3.choicesHash, "25aa3065427b62e2b2b722bac3a2610c3577001f3fee70b1983872e2823606cf");

    assert.equal(rBigFinal.allocated, 109062);
    assert.equal(rBigFinal.nonzero, 96069);
    assert.equal(rBigFinal.routedCorrect, 111);
    assert.equal(rBigFinal.flatCorrect, 88);
    assert.equal(rBigFinal.graphHash, "90826f9bc652e14718f3c135417cfa7b796d116ab9b707c01bc9825970b4fe7c");
    assert.equal(rBigFinal.choicesHash, "61a2081f46c7a0563920abd00e1ecc26cfe7071cad1ab0fbd98c338c5e629758");
} else {
    [pairCapBig, recCap4096] = await Promise.all([
        runHeldOutArm("pair", 2, 262144, "compat", cur.paths, checkpoints),
        runHeldOutArm("recursive", 9, 4096, "compat", cur.paths, checkpoints),
    ]);
    [recCap4096Order2, recCap4096Order3] = await Promise.all([
        runHeldOutArm("recursive", 9, 4096, "compat", pathsOrder2, [2048]),
        runHeldOutArm("recursive", 9, 4096, "compat", pathsOrder3, [2048]),
    ]);
}
// Verify independent pair bank only allocates length-2 routes
for (const row of [...pairCap64, ...pairCapBig]) {
    assert.equal(row.lengthAllocated[3], 0, "pair mode must never allocate length>=3 routes");
    assert.equal(row.allocated, row.lengthAllocated[2]);
}

// ============================================================================
// 5. Proper Win/Loss Homeostasis, Motivation & Both-Color Paired Evaluation
// ============================================================================
async function runPairedOpponentSuite({mode, span, cap, policy, games, opponentKind, allowVoluntaryRest, freshPerGame}) {
    const playOne = async (c, gameIdx, seat) => {
        const order = ranking(gameIdx);
        let restTook = false;
        let restRetainedExact = true;
        if (allowVoluntaryRest && policy === "homeostatic") {
            const rp = await c.ok(`rest_probe ${seat}`);
            if (rp[0] === 1) {
                const beforeRestInsp = await c.inspect();
                const beforeRestHash = digestJson(await c.graph());
                const afterRestInsp = parseInspect(await c.ok(`rest ${seat}`));
                const afterRestHash = digestJson(await c.graph());
                restRetainedExact =
                    afterRestInsp.allocated === beforeRestInsp.allocated &&
                    afterRestInsp.nonzero === beforeRestInsp.nonzero &&
                    afterRestHash === beforeRestHash;
                assert.ok(restRetainedExact, "voluntary rest must retain 100% of learned routes!");
                restTook = true;
            }
        }
        let st = await c.ok("status");
        const moves = [];
        while (st[3] === 2) {
            const side = st[2];
            const board = st.slice(8, 17);
            const netTurn = side === seat;
            if (netTurn) {
                st = await c.ok("move");
            } else {
                const sq =
                    opponentKind === "tactical"
                        ? tacticalOpponentMove(board, side, order)
                        : order.find(i => board[i] === 0);
                st = await c.ok(`play ${sq}`);
            }
            moves.push(st[4]);
        }
        const outcome = st[3];
        const insp = await c.inspect();
        return {game: gameIdx, seat, outcome, result: seat * outcome, moves, restTook, restRetainedExact, insp};
    };

    const records = [];
    if (freshPerGame) {
        for (let g = 1; g <= games; g++) {
            const seat = g % 2 === 1 ? 1 : -1;
            const rec = await withGame(async c => {
                await c.ok(`configure ${mode} ${span} ${cap} ${policy}`);
                return playOne(c, g, seat);
            });
            records.push(rec);
        }
    } else {
        await withGame(async c => {
            await c.ok(`configure ${mode} ${span} ${cap} ${policy}`);
            for (let g = 1; g <= games; g++) {
                const seat = g % 2 === 1 ? 1 : -1;
                const rec = await playOne(c, g, seat);
                records.push(rec);
                if (g < games) await c.ok("next");
            }
        });
    }

    const tally = xs => ({
        win: xs.filter(r => r.result > 0).length,
        draw: xs.filter(r => r.result === 0).length,
        loss: xs.filter(r => r.result < 0).length,
    });
    const lastHalf = records.slice(Math.floor(records.length / 2));
    return {
        total: tally(records),
        secondHalf: tally(lastHalf),
        asX: tally(records.filter(r => r.seat === 1)),
        asO: tally(records.filter(r => r.seat === -1)),
        voluntaryRests: records.filter(r => r.restTook).length,
        allRestsRetainedRoutes: records.every(r => r.restRetainedExact),
        finalAllocated: records.at(-1).insp.allocated,
        finalXHomeo: records.at(-1).insp.xHomeo,
        finalOHomeo: records.at(-1).insp.oHomeo,
        records,
    };
}

// 5a. 64-game alternating-color paired trials against permutation opponent (same family as run-series.mjs)
const permFresh = await runPairedOpponentSuite({
    mode: "flat", span: 1, cap: 0, policy: "compat", games: 64, opponentKind: "perm", allowVoluntaryRest: false, freshPerGame: true,
});
const permCompat = await runPairedOpponentSuite({
    mode: "recursive", span: 9, cap: 4096, policy: "compat", games: 64, opponentKind: "perm", allowVoluntaryRest: false, freshPerGame: false,
});
const permHomeo = await runPairedOpponentSuite({
    mode: "recursive", span: 9, cap: 4096, policy: "homeostatic", games: 64, opponentKind: "perm", allowVoluntaryRest: true, freshPerGame: false,
});
const permHomeoPair = await runPairedOpponentSuite({
    mode: "pair", span: 2, cap: 256, policy: "homeostatic", games: 64, opponentKind: "perm", allowVoluntaryRest: true, freshPerGame: false,
});

// Verify homeostatic genuinely wins more and loses fewer than BOTH fresh AND compat!
assert.ok(
    permHomeo.total.win > permCompat.total.win && permHomeo.total.loss < permCompat.total.loss,
    `expected homeostatic (${JSON.stringify(permHomeo.total)}) to beat compat (${JSON.stringify(permCompat.total)})`,
);
assert.ok(
    permHomeo.total.win >= permFresh.total.win && permHomeo.total.loss <= permFresh.total.loss,
    `expected homeostatic (${JSON.stringify(permHomeo.total)}) to match/beat fresh (${JSON.stringify(permFresh.total)})`,
);
assert.ok(
    permHomeo.asX.win > permCompat.asX.win && permHomeo.asO.loss <= permCompat.asO.loss,
    `expected both-color advantage for homeostatic (X=${JSON.stringify(permHomeo.asX)} O=${JSON.stringify(permHomeo.asO)})`,
);

// 5b. Learning-to-learn & retention against repeated tactical opponent (measuring time to first win/avoid-loss!)
const tacHomeoRest = await runPairedOpponentSuite({
    mode: "recursive", span: 9, cap: 4096, policy: "homeostatic", games: 48, opponentKind: "tactical", allowVoluntaryRest: true, freshPerGame: false,
});
const tacHomeoNoRest = await runPairedOpponentSuite({
    mode: "recursive", span: 9, cap: 4096, policy: "homeostatic", games: 48, opponentKind: "tactical", allowVoluntaryRest: false, freshPerGame: false,
});
assert.ok(tacHomeoRest.voluntaryRests > 0, "homeostatic agent must voluntarily choose rest under sustained burden/deficit");
assert.ok(tacHomeoRest.allRestsRetainedRoutes, "every voluntary rest must retain 100% of learned routes");

// 5c. Direct homeostasis dynamics & satiety/urgency/causal-route-removal witness under POLICY_HOMEOSTATIC
const homeoDynamics = await withGame(async c => {
    await c.ok("configure recursive 9 256 homeostatic");
    // 4 consecutive X losses -> balance drops to -12, loss_drive intensifies from -2 -> -5
    const lossDrives = [];
    for (let i = 0; i < 4; i++) {
        const insp = parseInspect(await c.ok("play_game 0,3,1,4,8,5"));
        lossDrives.push({balance: insp.xHomeo.balance, burden: insp.xHomeo.burden, drive: insp.xHomeo.lastDrive});
        await c.ok("next");
    }
    assert.ok(lossDrives[3].drive < lossDrives[0].drive, "deficit urgency must intensify loss drive");
    assert.equal(lossDrives[3].balance, -12);

    // Voluntary rest triggers endogenously and restores burden/balance while preserving routes
    const rpBefore = await c.ok("rest_probe 1");
    assert.equal(rpBefore[0], 1, "expected wants_rest == 1 at balance=-12, burden=12");
    const beforeRestHash = digestJson(await c.graph());
    const afterRest = parseInspect(await c.ok("rest 1"));
    const afterRestHash = digestJson(await c.graph());
    assert.equal(afterRestHash, beforeRestHash);
    assert.equal(afterRest.xHomeo.restCount, 1);
    assert.ok(afterRest.xHomeo.burden < 12 && afterRest.xHomeo.balance > -12);

    // 10 consecutive X wins -> rescue drive starts high (+5) and tapers down to +1 at satiety (+12)!
    const winDrives = [];
    for (let i = 0; i < 10; i++) {
        const insp = parseInspect(await c.ok("play_game 0,3,1,4,2"));
        winDrives.push({balance: insp.xHomeo.balance, burden: insp.xHomeo.burden, drive: insp.xHomeo.lastDrive});
        await c.ok("next");
    }
    assert.ok(winDrives[0].drive > winDrives.at(-1).drive, "win drive must taper with homeostatic satiety");
    assert.equal(winDrives.at(-1).balance, 12);
    assert.equal(winDrives.at(-1).drive, 1);

    // Single-route causal probe & restoration under POLICY_HOMEOSTATIC
    await c.ok("play 0");
    await c.ok("play 3");
    await c.ok("play 1");
    await c.ok("play 4");
    const pr = await c.ok("probe_route 0 2");
    assert.equal(pr[3], 2, "homeostatic net should take the winning square 2");
    assert.equal(pr[3], pr[5], "single-route restoration must recover exact choice");
    assert.equal(pr[6], 1, "removing the winning route must alter the current vector");

    return {lossDrives, restProbeBefore: rpBefore, afterRestX: afterRest.xHomeo, winDrives, causalWinRouteProbe: pr};
});

// ============================================================================
// 6. Unified session.dec Multi-Organ Live Integration
// ============================================================================
const sessionIntegration = await (async () => {
    const s = new StdioClient(sessionBin, []);
    try {
        const cfg = parseInspect(await s.ok("ttt_configure 2 9 128 1"));
        assert.equal(cfg.mode, 2);
        assert.equal(cfg.policy, 1);
        const pk = parseInspect(await s.ok("ttt_peek 0"));
        assert.equal(pk.ply, 1);
        const live0 = parseInspect(await s.ok("ttt_inspect"));
        assert.equal(live0.ply, 0, "ttt_peek in session.dec must be passive");
        await s.ok("ttt_self_move");
        await s.ok("ttt_partner_move 3");
        const fieldStats = await s.ok("field_stats");
        const phraseStats = await s.ok("phrase_stats");
        const boardStats = await s.ok("board_stats");
        const tttInsp = parseInspect(await s.ok("ttt_inspect"));
        await s.close();
        return {
            fieldOrgan: {sharedCap: fieldStats[1], localCap: fieldStats[2], sharedOcc: fieldStats[3], localOcc: fieldStats[4], evictions: fieldStats[7] + fieldStats[8]},
            tttOrgan: {mode: tttInsp.mode, cap: tttInsp.cap, policy: tttInsp.policy, allocated: tttInsp.allocated, ply: tttInsp.ply},
            phraseOrgan: {cap: phraseStats[0], occupied: phraseStats[1], evictions: phraseStats[3]},
            boardOrgan: {occupied: boardStats[0]},
        };
    } finally {
        if (s.child.exitCode === null) s.child.kill();
    }
})();

const report = {
    status: "PASS",
    full131072Mode: full131k,
    flatCut8,
    keepAliveCap1Peek: keepAliveResult,
    rotating128: {
        probeOffMatchesProbeOn: true,
        allocated: rotOn.finalInspect.allocated,
        nonzero: rotOn.finalInspect.nonzero,
        finalGraphHash: rotOn.finalGraphHash,
        allRemovedChanges: rotOn.allRemovedChanges,
        game9Witness: rotOn.game9Witness,
        cut409Witness: rotOn.cut409Witness,
        observerBlocks16: rotOn.blocks.map(b => ({
            block: b.blockIndex,
            games: b.games,
            decisions: b.decisions,
            winsX: b.winsX,
            winsO: b.winsO,
            draws: b.draws,
            firstCut: b.memberCutIds[0],
            lastTerminalCut: b.terminalCutIds.at(-1),
        })),
    },
    heldOutCapacityComparison: {
        curriculumGames: curriculumLimit,
        heldOutHistories: cur.probes.length,
        reservedSymmetryClasses: cur.reserved.length,
        pairCap64,
        pairCap262144: pairCapBig,
        recursiveCap4096: recCap4096,
        recursiveCap4096Order2: recCap4096Order2,
        recursiveCap4096Order3: recCap4096Order3,
        recursiveCap262144: recCap262144,
    },
    homeostasisAndMotivation: {
        pairedPermOpponent64: {
            fresh: {total: permFresh.total, asX: permFresh.asX, asO: permFresh.asO},
            compatRecursive: {total: permCompat.total, asX: permCompat.asX, asO: permCompat.asO, allocated: permCompat.finalAllocated},
            homeostaticRecursive: {
                total: permHomeo.total,
                secondHalf: permHomeo.secondHalf,
                asX: permHomeo.asX,
                asO: permHomeo.asO,
                voluntaryRests: permHomeo.voluntaryRests,
                allocated: permHomeo.finalAllocated,
                xHomeo: permHomeo.finalXHomeo,
                oHomeo: permHomeo.finalOHomeo,
            },
            homeostaticPair: {
                total: permHomeoPair.total,
                asX: permHomeoPair.asX,
                asO: permHomeoPair.asO,
                voluntaryRests: permHomeoPair.voluntaryRests,
                allocated: permHomeoPair.finalAllocated,
            },
        },
        voluntaryRestVsNoRestTactical48: {
            withVoluntaryRest: {
                total: tacHomeoRest.total,
                secondHalf: tacHomeoRest.secondHalf,
                voluntaryRests: tacHomeoRest.voluntaryRests,
                allRestsRetainedRoutes: tacHomeoRest.allRestsRetainedRoutes,
                finalXBurden: tacHomeoRest.finalXHomeo.burden,
                finalOBurden: tacHomeoRest.finalOHomeo.burden,
            },
            forcedNoRestControl: {
                total: tacHomeoNoRest.total,
                secondHalf: tacHomeoNoRest.secondHalf,
                voluntaryRests: tacHomeoNoRest.voluntaryRests,
                finalXBurden: tacHomeoNoRest.finalXHomeo.burden,
                finalOBurden: tacHomeoNoRest.finalOHomeo.burden,
            },
        },
        dynamicsWitness: homeoDynamics,
    },
    sessionMultiOrgan: sessionIntegration,
};

if (reportPath) {
    writeFileSync(reportPath, JSON.stringify(report, null, 2) + "\n");
}
console.log(JSON.stringify(report, null, 2));
