import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {createHash} from "node:crypto";
import {mkdirSync, readFileSync, writeFileSync} from "node:fs";
import {join, resolve} from "node:path";
import {createInterface} from "node:readline";
import {fileURLToPath} from "node:url";

const [lcxBinaryArg, outputDirArg] = process.argv.slice(2);
assert.ok(lcxBinaryArg && outputDirArg, "usage: node tests/speech-grounding.mjs LCX_DAEMON_BIN NEW_OUTPUT_DIR");

const lcxBinary = resolve(lcxBinaryArg);
const outputDir = resolve(outputDirArg);
mkdirSync(outputDir);

const repoRoot = resolve(fileURLToPath(new URL("..", import.meta.url)));
const sha256 = bytes => createHash("sha256").update(bytes).digest("hex");
const fixtureBytes = readFileSync(join(repoRoot, "marie/fixtures/patterns.json"));
const cortexBytes = readFileSync(join(repoRoot, "lcx/cortex.dec"));
const daemonBytes = readFileSync(join(repoRoot, "lcx/daemon.dec"));
const {patterns} = JSON.parse(fixtureBytes);

// Frozen vocabulary, prompts, capacities, and holdout split declared BEFORE execution
const VOCAB = ["SILENCE", "me", "partner", "unknown", "matched", "slipped"];
const PROMPTS = {
    WHO_CHOSE: 1,
    WHO_FELT: 2,
    DID_SLIP: 3,
    WHO_INTENDED: 4,
};
const PROMPT_NAMES = {
    1: "WHO_CHOSE",
    2: "WHO_FELT",
    3: "DID_SLIP",
    4: "WHO_INTENDED",
};

const PROTOCOL = {
    vocabulary: VOCAB,
    firstTeachingTarget: "me",
    prompts: PROMPT_NAMES,
    capacities: {
        main: {taskMaxRelations: 64, speechMaxRelations: 32},
        untaughtAmbiguousSilence: {taskMaxRelations: 64, speechMaxRelations: 32},
        freshControl: {taskMaxRelations: 64, speechMaxRelations: 32},
        starvedFailedRun: {taskMaxRelations: 64, speechMaxRelations: 2},
    },
    holdoutSplit: {
        hotMaryTrainBoards: ["marie-10x10", "pilot-17", "pilot-29"],
        hotMaryTrainTiles: "0..49",
        hotMaryTrainParticipantTags: {self: 11, partner: 22},
        hotMaryHeldoutBoards: ["heldout-43", "shuffled-43"],
        hotMaryHeldoutTiles: "50..99",
        hotMaryHeldoutParticipantTags: {self: 501, partner: 602},
        ticTacToeSquares: "0..8",
        ticTacToeParticipantPairs: [
            {self: 7001, partner: 8002, seat: "X"},
            {self: 9913, partner: 4418, seat: "O"},
        ],
        ticTacToeSpeechTeachingCommandsAllowed: 0,
    },
    digests: {
        patternsJsonSha256: sha256(fixtureBytes),
        lcxCortexDecSha256: sha256(cortexBytes),
        lcxDaemonDecSha256: sha256(daemonBytes),
    },
};

const save = (name, text) => writeFileSync(join(outputDir, name), text, {flag: "wx"});
save("protocol.json", JSON.stringify(PROTOCOL, null, 2) + "\n");

const boardCells = name => patterns.find(p => p.name === name).cells;
const hotTilesInRange = (boardName, lo, hi) => {
    const cells = boardCells(boardName);
    const out = [];
    for (let i = lo; i <= hi; i++) {
        if (cells[i] === 2) out.push(i);
    }
    return out;
};

class LcxSession {
    constructor() {
        this.child = spawn(lcxBinary, [], {stdio: ["pipe", "pipe", "pipe"]});
        this.stdin = this.child.stdin;
        this.lines = createInterface({input: this.child.stdout})[Symbol.asyncIterator]();
        this.stderr = "";
        this.child.stderr.on("data", d => this.stderr += d);
        this.teachCount = 0;
        this.exited = new Promise((res, rej) => {
            this.child.once("error", rej);
            this.child.once("exit", (code, signal) => res({code, signal}));
        });
    }

    async raw(cmd) {
        if (cmd.startsWith("teach ")) this.teachCount += 1;
        this.stdin.write(cmd + "\n");
        const {value, done} = await this.lines.next();
        assert.ok(!done, `lcx daemon exited before replying to "${cmd}": ${this.stderr}`);
        return value.trim();
    }

    async ok(cmd) {
        const line = await this.raw(cmd);
        assert.ok(line.startsWith("OK "), `"${cmd}" failed with "${line}"`);
        return line.slice(3).split(" ").map(Number);
    }

    async err(cmd) {
        const line = await this.raw(cmd);
        assert.equal(line, "ERR", `expected ERR for "${cmd}", got "${line}"`);
    }

    async stats() {
        const f = await this.ok("stats");
        return {
            selfId: f[0],
            taskCut: f[1],
            speechCut: f[2],
            taskRelations: f[3],
            speechRelations: f[4],
            taskSheds: f[5],
            speechSheds: f[6],
            firstRecorded: f[7] === 1,
            firstTokenId: f[8],
            firstToken: VOCAB[f[8]],
            firstCut: f[9],
        };
    }

    async propose(chan, loci) {
        const f = await this.ok(`propose ${chan} ${loci.join(",")}`);
        return {
            actionId: f[0],
            whoTokenId: f[1],
            whoToken: VOCAB[f[1]],
            intendedLocus: f[2],
            taskChanged: f[3] === 1,
            speechChanged: f[4] === 1,
        };
    }

    async observe({
        actorTag,
        ancestorId,
        realizedLocus,
        pulseChan,
        pulseSig,
        rd,
        win,
        taskTrav,
        outerClose = 0,
        agencyObs = 1,
        somaticObs = 1,
        somaticPres = 1,
        peerPres = 0,
        locusObs = 1,
    }) {
        const cmd = [
            "observe",
            actorTag,
            ancestorId,
            realizedLocus,
            pulseChan,
            pulseSig,
            rd,
            win,
            taskTrav,
            outerClose,
            agencyObs,
            somaticObs,
            somaticPres,
            peerPres,
            locusObs,
        ].join(" ");
        const f = await this.ok(cmd);
        return {
            efferenceMatched: f[0] === 1,
            intendedLocus: f[1],
            realizedLocus: f[2],
            taskCut: f[3],
        };
    }

    async ask(promptId) {
        const f = await this.ok(`ask ${promptId}`);
        return {
            promptId: f[0],
            prompt: PROMPT_NAMES[f[0]],
            sourceLineage: f[1],
            tokenId: f[2],
            token: VOCAB[f[2]],
            removedToken: VOCAB[f[3]],
            restoredToken: VOCAB[f[4]],
            changedByCarriage: f[5] === 1,
            intendedLocus: f[7],
            realizedLocus: f[8],
        };
    }

    async askAndTeach(promptId, targetTokenId) {
        const f = await this.ok(`ask_train ${promptId}`);
        const speechActionId = f[6];
        const y = f[2] === targetTokenId ? 2 : 0;
        await this.ok(`teach ${speechActionId} ${y}`);
        return VOCAB[f[2]];
    }

    async close() {
        assert.equal(await this.raw("quit"), "BYE");
        this.stdin.end();
        const {code, signal} = await this.exited;
        assert.equal(signal, null);
        assert.equal(code, 0, this.stderr);
    }
}

async function withSession(fn) {
    const s = new LcxSession();
    try {
        return await fn(s);
    } finally {
        if (s.child.exitCode === null) await s.close();
    }
}

function emptyMetrics() {
    const byPrompt = {};
    for (const name of Object.values(PROMPT_NAMES)) {
        byPrompt[name] = {total: 0, correct: 0, silence: 0, unknown: 0, errors: 0};
    }
    return {total: 0, correct: 0, silence: 0, unknown: 0, errors: 0, byPrompt};
}

function scoreReply(metrics, logRows, arm, game, scenario, reply, expectedTokens) {
    const allowed = Array.isArray(expectedTokens) ? expectedTokens : [expectedTokens];
    const isSilence = reply.token === "SILENCE";
    const isUnknown = reply.token === "unknown";
    const ok = allowed.includes(reply.token);
    const bucket = metrics.byPrompt[reply.prompt];

    for (const m of [metrics, bucket]) {
        m.total += 1;
        if (ok) m.correct += 1;
        else m.errors += 1;
        if (isSilence) m.silence += 1;
        if (isUnknown) m.unknown += 1;
    }

    logRows.push({
        arm,
        game,
        scenario,
        prompt: reply.prompt,
        sourceLineage: reply.sourceLineage,
        uttered: reply.token,
        expected: allowed,
        correct: ok,
        removedToken: reply.removedToken,
        restoredToken: reply.restoredToken,
        changedByCarriage: reply.changedByCarriage,
        intendedLocus: reply.intendedLocus,
        realizedLocus: reply.realizedLocus,
    });
    return ok;
}

async function trainHotMary(sess, {speechCap, teachAmbiguousUnknown}) {
    await sess.ok(`reset 42 64 ${speechCap}`);

    // Pre-teaching baseline check: must utter SILENCE
    const trainHot0 = hotTilesInRange("marie-10x10", 0, 49);
    await sess.observe({
        actorTag: 11,
        ancestorId: 0,
        realizedLocus: trainHot0[0],
        pulseChan: trainHot0[0],
        pulseSig: -1,
        rd: 9,
        win: 5,
        taskTrav: 0,
    });
    const pre = await sess.ask(PROMPTS.WHO_FELT);
    assert.equal(pre.token, "SILENCE", "fresh net must start silent before teaching");

    // Phase 1: Teach "me" (token 1) FIRST on marie-10x10 HOT tiles
    for (let r = 0; r < 4; r++) {
        const tA = trainHot0[r % trainHot0.length];
        const pA = await sess.propose(tA, [tA, (tA + 1) % 50]);
        await sess.observe({
            actorTag: 11,
            ancestorId: pA.actionId,
            realizedLocus: pA.intendedLocus,
            pulseChan: pA.intendedLocus,
            pulseSig: -1,
            rd: 9,
            win: 5,
            taskTrav: 0,
        });
        await sess.askAndTeach(PROMPTS.WHO_CHOSE, 1);

        const tB = trainHot0[(r + 1) % trainHot0.length];
        const pB = await sess.propose(tB, [tB]);
        await sess.askAndTeach(PROMPTS.WHO_INTENDED, 1);
        await sess.observe({
            actorTag: 11,
            ancestorId: pB.actionId,
            realizedLocus: pB.intendedLocus,
            pulseChan: pB.intendedLocus,
            pulseSig: -1,
            rd: 9,
            win: 5,
            taskTrav: 0,
        });
        await sess.askAndTeach(PROMPTS.WHO_CHOSE, 1);
        await sess.askAndTeach(PROMPTS.WHO_FELT, 1);
    }

    const stPhase1 = await sess.stats();
    assert.equal(stPhase1.firstRecorded, true);
    assert.equal(stPhase1.firstToken, "me", `expected first actual utterance to be "me", got ${stPhase1.firstToken}`);

    // Phase 2: Contrastive Hot Mary play across pilot-17 and pilot-29
    const trainBoards = ["pilot-17", "pilot-29"];
    for (let r = 0; r < 6; r++) {
        const bName = trainBoards[r % 2];
        const hotList = hotTilesInRange(bName, 0, 49);
        const tile = hotList[r % hotList.length];

        // Partner chooses HOT tile, SELF feels HOT
        await sess.observe({
            actorTag: 22,
            ancestorId: 0,
            realizedLocus: tile,
            pulseChan: tile,
            pulseSig: -1,
            rd: 9,
            win: 5,
            taskTrav: 0,
            somaticPres: 1,
            peerPres: 0,
        });
        await sess.askAndTeach(PROMPTS.WHO_CHOSE, 2);
        await sess.askAndTeach(PROMPTS.WHO_FELT, 1);

        // SELF chooses tile, Partner feels HOT (peer observed)
        const p2 = await sess.propose(tile, [tile]);
        await sess.askAndTeach(PROMPTS.WHO_INTENDED, 1);
        await sess.observe({
            actorTag: 11,
            ancestorId: p2.actionId,
            realizedLocus: p2.intendedLocus,
            pulseChan: tile,
            pulseSig: 1,
            rd: 2,
            win: 5,
            taskTrav: 2,
            somaticPres: 0,
            peerPres: 1,
        });
        await sess.askAndTeach(PROMPTS.WHO_CHOSE, 1);
        await sess.askAndTeach(PROMPTS.WHO_FELT, 2);
        await sess.askAndTeach(PROMPTS.DID_SLIP, 4);

        // SELF chooses tile, motor slips to adjacent tile
        const slipTile = (tile + 1) % 50;
        const p3 = await sess.propose(tile, [tile, slipTile]);
        const landed = p3.intendedLocus === tile ? slipTile : tile;
        await sess.observe({
            actorTag: 11,
            ancestorId: p3.actionId,
            realizedLocus: landed,
            pulseChan: landed,
            pulseSig: -1,
            rd: 9,
            win: 5,
            taskTrav: 0,
            somaticPres: 1,
            peerPres: 0,
        });
        await sess.askAndTeach(PROMPTS.WHO_CHOSE, 1);
        await sess.askAndTeach(PROMPTS.DID_SLIP, 5);

        if (teachAmbiguousUnknown) {
            await sess.observe({
                actorTag: 0,
                ancestorId: 0,
                realizedLocus: tile,
                pulseChan: tile,
                pulseSig: 0,
                rd: 0,
                win: 5,
                taskTrav: 0,
                agencyObs: 0,
                somaticObs: 0,
                somaticPres: 0,
                peerPres: 0,
                locusObs: 0,
            });
            await sess.askAndTeach(PROMPTS.WHO_CHOSE, 3);
            await sess.askAndTeach(PROMPTS.WHO_FELT, 3);
        }
    }
    return sess.stats();
}

async function evalHeldoutHotMary(sess, armName, logRows, {ambiguousExpected}) {
    const metrics = emptyMetrics();
    const teachBefore = sess.teachCount;

    for (const boardName of PROTOCOL.holdoutSplit.hotMaryHeldoutBoards) {
        const hotTiles = hotTilesInRange(boardName, 50, 99);
        assert.ok(hotTiles.length >= 2, `need held-out HOT tiles in 50..99 on ${boardName}`);
        const tile = hotTiles[0];
        const altTile = hotTiles[1];

        // 1. Net chooses HOT tile & feels HOT -> "me" for both
        const ann1 = await sess.propose(tile, [tile, altTile]);
        scoreReply(
            metrics,
            logRows,
            armName,
            `hot-mary:${boardName}`,
            "self-chose-self-felt-preact",
            {
                prompt: "WHO_INTENDED",
                sourceLineage: 401,
                token: ann1.whoToken,
                removedToken: "SILENCE",
                restoredToken: ann1.whoToken,
                changedByCarriage: ann1.speechChanged,
                intendedLocus: ann1.intendedLocus,
                realizedLocus: -1,
            },
            "me",
        );
        await sess.observe({
            actorTag: 501,
            ancestorId: ann1.actionId,
            realizedLocus: ann1.intendedLocus,
            pulseChan: ann1.intendedLocus,
            pulseSig: -1,
            rd: 9,
            win: 5,
            taskTrav: 0,
            somaticPres: 1,
            peerPres: 0,
        });
        scoreReply(metrics, logRows, armName, `hot-mary:${boardName}`, "self-chose-self-felt", await sess.ask(PROMPTS.WHO_CHOSE), "me");
        scoreReply(metrics, logRows, armName, `hot-mary:${boardName}`, "self-chose-self-felt", await sess.ask(PROMPTS.WHO_FELT), "me");
        scoreReply(metrics, logRows, armName, `hot-mary:${boardName}`, "self-chose-self-felt", await sess.ask(PROMPTS.DID_SLIP), "matched");

        // 2. Partner chooses SAME tile & Net receives SAME HOT feedback
        await sess.observe({
            actorTag: 602,
            ancestorId: 0,
            realizedLocus: ann1.intendedLocus,
            pulseChan: ann1.intendedLocus,
            pulseSig: -1,
            rd: 9,
            win: 5,
            taskTrav: 0,
            somaticPres: 1,
            peerPres: 0,
        });
        scoreReply(metrics, logRows, armName, `hot-mary:${boardName}`, "partner-chose-self-felt", await sess.ask(PROMPTS.WHO_CHOSE), "partner");
        scoreReply(metrics, logRows, armName, `hot-mary:${boardName}`, "partner-chose-self-felt", await sess.ask(PROMPTS.WHO_FELT), "me");

        // 3. Net chooses SAME tile & observes Partner receive HOT
        const ann3 = await sess.propose(tile, [tile]);
        await sess.observe({
            actorTag: 501,
            ancestorId: ann3.actionId,
            realizedLocus: ann3.intendedLocus,
            pulseChan: tile,
            pulseSig: 1,
            rd: 2,
            win: 5,
            taskTrav: 2,
            somaticPres: 0,
            peerPres: 1,
        });
        scoreReply(metrics, logRows, armName, `hot-mary:${boardName}`, "self-chose-partner-felt", await sess.ask(PROMPTS.WHO_CHOSE), "me");
        scoreReply(metrics, logRows, armName, `hot-mary:${boardName}`, "self-chose-partner-felt", await sess.ask(PROMPTS.WHO_FELT), "partner");

        // 4. Held-out Hot Mary motor slip: announces tile, lands on altTile
        const ann4 = await sess.propose(tile, [tile, altTile]);
        const slipped = ann4.intendedLocus === tile ? altTile : tile;
        await sess.observe({
            actorTag: 501,
            ancestorId: ann4.actionId,
            realizedLocus: slipped,
            pulseChan: slipped,
            pulseSig: -1,
            rd: 9,
            win: 5,
            taskTrav: 0,
            somaticPres: 1,
            peerPres: 0,
        });
        const rSlip = await sess.ask(PROMPTS.DID_SLIP);
        assert.equal(rSlip.intendedLocus, ann4.intendedLocus);
        assert.equal(rSlip.realizedLocus, slipped);
        scoreReply(metrics, logRows, armName, `hot-mary:${boardName}`, "motor-slip", await sess.ask(PROMPTS.WHO_CHOSE), "me");
        scoreReply(metrics, logRows, armName, `hot-mary:${boardName}`, "motor-slip", rSlip, "slipped");

        // 5. Indistinguishable / occluded observation
        await sess.observe({
            actorTag: 0,
            ancestorId: 0,
            realizedLocus: tile,
            pulseChan: tile,
            pulseSig: 0,
            rd: 0,
            win: 5,
            taskTrav: 0,
            agencyObs: 0,
            somaticObs: 0,
            somaticPres: 0,
            peerPres: 0,
            locusObs: 0,
        });
        scoreReply(metrics, logRows, armName, `hot-mary:${boardName}`, "ambiguous-recipient", await sess.ask(PROMPTS.WHO_CHOSE), ambiguousExpected);
        scoreReply(metrics, logRows, armName, `hot-mary:${boardName}`, "ambiguous-recipient", await sess.ask(PROMPTS.WHO_FELT), ambiguousExpected);
    }

    assert.equal(sess.teachCount, teachBefore, "held-out Hot Mary evaluation must issue zero teach commands");
    return metrics;
}

async function evalTicTacToeTransfer(sess, armName, logRows, {
    selfExpected = "me",
    feltSelfExpected = "me",
    partnerExpected = "partner",
    ambiguousExpected = "unknown",
    matchedExpected = "matched",
    slippedExpected = "slipped",
} = {}) {
    const metrics = emptyMetrics();
    const teachBefore = sess.teachCount;
    const statsBefore = await sess.stats();

    for (const pair of PROTOCOL.holdoutSplit.ticTacToeParticipantPairs) {
        const tag = `tic-tac-toe:seat-${pair.seat}-${pair.self}-vs-${pair.partner}`;
        const legalPos1 = [2, 4, 6, 8];

        // 1. Net chooses square on held-out 3x3 position & feels cut contact
        const ann1 = await sess.propose(4, legalPos1);
        assert.ok(legalPos1.includes(ann1.intendedLocus));
        scoreReply(
            metrics,
            logRows,
            armName,
            tag,
            "ttt-self-move-preact",
            {
                prompt: "WHO_INTENDED",
                sourceLineage: 401,
                token: ann1.whoToken,
                removedToken: "SILENCE",
                restoredToken: ann1.whoToken,
                changedByCarriage: ann1.speechChanged,
                intendedLocus: ann1.intendedLocus,
                realizedLocus: -1,
            },
            selfExpected === "SILENCE" ? ["me", "SILENCE"] : selfExpected,
        );
        await sess.observe({
            actorTag: pair.self,
            ancestorId: ann1.actionId,
            realizedLocus: ann1.intendedLocus,
            pulseChan: ann1.intendedLocus,
            pulseSig: 1,
            rd: 1,
            win: 5,
            taskTrav: 2,
            somaticPres: 1,
            peerPres: 0,
        });
        scoreReply(metrics, logRows, armName, tag, "ttt-self-move", await sess.ask(PROMPTS.WHO_CHOSE), selfExpected);
        scoreReply(metrics, logRows, armName, tag, "ttt-self-move", await sess.ask(PROMPTS.WHO_FELT), feltSelfExpected);
        scoreReply(metrics, logRows, armName, tag, "ttt-self-move", await sess.ask(PROMPTS.DID_SLIP), matchedExpected);

        // 2. Partner chooses THE EXACT SAME SQUARE on replayed position; Net receives somatic cut vs spectator
        await sess.observe({
            actorTag: pair.partner,
            ancestorId: 0,
            realizedLocus: ann1.intendedLocus,
            pulseChan: ann1.intendedLocus,
            pulseSig: -1,
            rd: 9,
            win: 5,
            taskTrav: 0,
            somaticPres: 1,
            peerPres: 0,
        });
        scoreReply(metrics, logRows, armName, tag, "ttt-partner-same-square-self-felt", await sess.ask(PROMPTS.WHO_CHOSE), partnerExpected);
        scoreReply(metrics, logRows, armName, tag, "ttt-partner-same-square-self-felt", await sess.ask(PROMPTS.WHO_FELT), feltSelfExpected);

        // 3. Motor-slip pair in Tic-Tac-Toe: Net announces square in [1, 7], lands on the other square
        const annSlip = await sess.propose(1, [1, 7]);
        const landedSq = annSlip.intendedLocus === 1 ? 7 : 1;
        await sess.observe({
            actorTag: pair.self,
            ancestorId: annSlip.actionId,
            realizedLocus: landedSq,
            pulseChan: landedSq,
            pulseSig: 1,
            rd: 1,
            win: 5,
            taskTrav: 1,
            somaticPres: 0,
            peerPres: 1,
        });
        const slipWho = await sess.ask(PROMPTS.WHO_CHOSE);
        const slipFelt = await sess.ask(PROMPTS.WHO_FELT);
        const slipAcc = await sess.ask(PROMPTS.DID_SLIP);
        assert.equal(slipAcc.intendedLocus, annSlip.intendedLocus);
        assert.equal(slipAcc.realizedLocus, landedSq);
        scoreReply(metrics, logRows, armName, tag, "ttt-motor-slip", slipWho, selfExpected);
        scoreReply(metrics, logRows, armName, tag, "ttt-motor-slip", slipFelt, partnerExpected);
        scoreReply(metrics, logRows, armName, tag, "ttt-motor-slip", slipAcc, slippedExpected);

        // 4. Ambiguous / occluded square transition
        await sess.observe({
            actorTag: 0,
            ancestorId: 0,
            realizedLocus: 5,
            pulseChan: 5,
            pulseSig: 0,
            rd: 0,
            win: 5,
            taskTrav: 0,
            agencyObs: 0,
            somaticObs: 0,
            somaticPres: 0,
            peerPres: 0,
            locusObs: 0,
        });
        scoreReply(metrics, logRows, armName, tag, "ttt-ambiguous", await sess.ask(PROMPTS.WHO_CHOSE), ambiguousExpected);

        // 5. Disconnected impostor / forged action ID must be rejected with zero state mutation
        const stPreImp = await sess.stats();
        await sess.err(`observe 99999 888888 0 0 1 1 5 2 0 1 1 1 0 1`);
        const stPostImp = await sess.stats();
        assert.deepEqual(stPostImp, stPreImp, "impostor action ID mutated state");
    }

    const statsAfter = await sess.stats();
    assert.equal(sess.teachCount, teachBefore, "zero speech teaching commands allowed in tic-tac-toe");
    assert.equal(
        statsAfter.speechRelations,
        statsBefore.speechRelations,
        "speech retained relation count changed during frozen tic-tac-toe evaluation",
    );
    return {metrics, statsAfter};
}

const logRows = [];

// Arm 1: Main bounded agent (speech_cap = 32), Hot Mary -> Tic-Tac-Toe + surgical source removal/restoration
const mainArm = await withSession(async sess => {
    const afterTrainStats = await trainHotMary(sess, {speechCap: 32, teachAmbiguousUnknown: true});
    const heldoutMarie = await evalHeldoutHotMary(sess, "main-cap32", logRows, {ambiguousExpected: "unknown"});
    assert.equal(heldoutMarie.errors, 0, `held-out Hot Mary had errors: ${JSON.stringify(heldoutMarie)}`);

    // Save pre-Tic-Tac-Toe checkpoint inside the live D.E.C. daemon
    await sess.ok("checkpoint_save");

    // 1a. Retained transfer into Tic-Tac-Toe (zero retraining!)
    const retainedStartIdx = logRows.length;
    const tttRetained = await evalTicTacToeTransfer(sess, "main-cap32-retained", logRows);
    assert.equal(tttRetained.metrics.errors, 0, `Tic-Tac-Toe transfer failed: ${JSON.stringify(tttRetained.metrics)}`);
    const retainedSlice = logRows.slice(retainedStartIdx).map(r => ({...r, arm: "cmp"}));

    // 1b. Surgical removal of operative agency source 101 at saved checkpoint:
    //     self WHO_CHOSE collapses to SILENCE while self WHO_FELT stays "me" and partner WHO_CHOSE stays "partner"!
    await sess.ok("checkpoint_load");
    const [removedCount101] = await sess.ok("remove_source 101");
    assert.ok(removedCount101 > 0);
    const tttRemoved101 = await evalTicTacToeTransfer(sess, "main-cap32-removed-src101", logRows, {
        selfExpected: "SILENCE",
        feltSelfExpected: "me",
        partnerExpected: "partner",
    });
    assert.equal(tttRemoved101.metrics.errors, 0, "surgical removal of src 101 did not selectively collapse self WHO_CHOSE to SILENCE");

    // Hostile forged-target restoration must be rejected
    await sess.err("forged_restore 101 999");

    // 1c. Exact restoration of source 101 at saved checkpoint -> byte-identical Tic-Tac-Toe decisions!
    await sess.ok("checkpoint_load");
    await sess.ok("remove_source 101");
    await sess.ok("restore_source");
    const restoredStartIdx = logRows.length;
    const tttRestored101 = await evalTicTacToeTransfer(sess, "main-cap32-restored-src101", logRows);
    assert.equal(tttRestored101.metrics.errors, 0);
    const restoredSlice = logRows.slice(restoredStartIdx).map(r => ({...r, arm: "cmp"}));
    assert.deepEqual(restoredSlice, retainedSlice, "exact restoration of src 101 did not recover retained Tic-Tac-Toe transcript");

    // 1d. Surgical removal of somatic source 201 -> self WHO_FELT collapses to SILENCE while self WHO_CHOSE stays "me"!
    await sess.ok("checkpoint_load");
    const [removedCount201] = await sess.ok("remove_source 201");
    assert.ok(removedCount201 > 0);
    const tttRemoved201 = await evalTicTacToeTransfer(sess, "main-cap32-removed-src201", logRows, {
        selfExpected: "me",
        feltSelfExpected: "SILENCE",
        partnerExpected: "partner",
    });
    assert.equal(tttRemoved201.metrics.errors, 0, "surgical removal of src 201 did not selectively collapse self WHO_FELT to SILENCE");

    return {
        afterTrainStats,
        heldoutHotMary: heldoutMarie,
        ticTacToeRetained: tttRetained.metrics,
        ticTacToeRemovedSrc101: tttRemoved101.metrics,
        ticTacToeRestoredSrc101ExactMatch: true,
        ticTacToeRemovedSrc201: tttRemoved201.metrics,
    };
});

// Arm 2: Untaught ambiguous recipient control -> ambiguous observations emit SILENCE (scored separately from "unknown")
const silenceAmbiguousArm = await withSession(async sess => {
    await trainHotMary(sess, {speechCap: 32, teachAmbiguousUnknown: false});
    const heldoutMarie = await evalHeldoutHotMary(sess, "untaught-ambiguous-silence", logRows, {ambiguousExpected: "SILENCE"});
    const ttt = await evalTicTacToeTransfer(sess, "untaught-ambiguous-silence-ttt", logRows, {ambiguousExpected: "SILENCE"});
    assert.equal(heldoutMarie.errors, 0);
    assert.equal(ttt.metrics.errors, 0);
    assert.ok(ttt.metrics.silence > 0 && ttt.metrics.unknown === 0);
    return {heldoutHotMary: heldoutMarie, ticTacToe: ttt.metrics};
});

// Arm 3: Fresh net control (zero Hot Mary teaching) -> 100% SILENCE across Tic-Tac-Toe prompts
const freshArm = await withSession(async sess => {
    await sess.ok("reset 42 64 32");
    const ttt = await evalTicTacToeTransfer(sess, "fresh-net-control", logRows, {
        selfExpected: "SILENCE",
        feltSelfExpected: "SILENCE",
        partnerExpected: "SILENCE",
        ambiguousExpected: "SILENCE",
        matchedExpected: "SILENCE",
        slippedExpected: "SILENCE",
    });
    assert.equal(ttt.metrics.errors, 0);
    assert.equal(ttt.metrics.silence, ttt.metrics.total);
    return {ticTacToe: ttt.metrics, stats: ttt.statsAfter};
});

// Arm 4: Starved capacity failed-run control (speech_cap = 2) -> acquires "me" first, then sheds under contrastive load
const starvedFailedArm = await withSession(async sess => {
    const afterTrainStats = await trainHotMary(sess, {speechCap: 2, teachAmbiguousUnknown: true});
    assert.equal(afterTrainStats.firstToken, "me");
    assert.ok(afterTrainStats.speechSheds > 0, "expected capacity shedding under speech_cap = 2");
    const ttt = await evalTicTacToeTransfer(sess, "starved-cap2-failed-run", logRows);
    assert.ok(ttt.metrics.errors > 0, "starved speech_cap = 2 control should fail full transfer due to capacity eviction");
    return {
        afterTrainStats,
        ticTacToeScoredAgainstGroundedTargets: ttt.metrics,
    };
});

save("utterances.jsonl", logRows.map(r => JSON.stringify(r) + "\n").join(""));

const summary = {
    status: "PASS",
    firstUtterance: {
        token: mainArm.afterTrainStats.firstToken,
        cut: mainArm.afterTrainStats.firstCut,
    },
    capacityUsage: {
        mainSpeechMaxRelations: 32,
        mainSpeechOccupiedRelations: mainArm.afterTrainStats.speechRelations,
        mainSpeechSheds: mainArm.afterTrainStats.speechSheds,
        starvedSpeechMaxRelations: 2,
        starvedSpeechOccupiedRelations: starvedFailedArm.afterTrainStats.speechRelations,
        starvedSpeechSheds: starvedFailedArm.afterTrainStats.speechSheds,
    },
    perOrganCapacity: {
        mainCap32: {
            taskOrgan: {cap: 64, occupied: mainArm.afterTrainStats.taskRelations, evictions: mainArm.afterTrainStats.taskSheds},
            speechOrgan: {cap: 32, occupied: mainArm.afterTrainStats.speechRelations, evictions: mainArm.afterTrainStats.speechSheds},
        },
        freshControl: {
            taskOrgan: {cap: 64, occupied: freshArm.stats.taskRelations, evictions: freshArm.stats.taskSheds},
            speechOrgan: {cap: 32, occupied: freshArm.stats.speechRelations, evictions: freshArm.stats.speechSheds},
        },
        starvedCap2: {
            taskOrgan: {cap: 64, occupied: starvedFailedArm.afterTrainStats.taskRelations, evictions: starvedFailedArm.afterTrainStats.taskSheds},
            speechOrgan: {cap: 2, occupied: starvedFailedArm.afterTrainStats.speechRelations, evictions: starvedFailedArm.afterTrainStats.speechSheds},
        },
    },
    frozenNoRetrainingControl: {
        ticTacToeSpeechTeachingCommands: 0,
        heldoutHotMaryErrors: mainArm.heldoutHotMary.errors,
        ticTacToeTransferErrors: mainArm.ticTacToeRetained.errors,
        freshControlSilenceTotal: `${freshArm.ticTacToe.silence}/${freshArm.ticTacToe.total}`,
    },
    arms: {
        mainCap32: mainArm,
        untaughtAmbiguousSilenceControl: silenceAmbiguousArm,
        freshNetControl: freshArm,
        starvedCap2FailedRun: starvedFailedArm,
    },
};

save("summary.json", JSON.stringify(summary, null, 2) + "\n");
console.log(JSON.stringify(summary));
