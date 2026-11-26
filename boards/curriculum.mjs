import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {createHash} from "node:crypto";
import {readFileSync} from "node:fs";
import {join, resolve} from "node:path";
import {createInterface} from "node:readline";
import {createInterface as createPromptInterface} from "node:readline/promises";
import {fileURLToPath} from "node:url";

const repoRoot = resolve(fileURLToPath(new URL("..", import.meta.url)));
const patterns = JSON.parse(readFileSync(join(repoRoot, "marie/fixtures/patterns.json"), "utf8")).patterns;

export const LAMPS = ["101101111", "010111010"].map(bits => [...bits].map(c => (c === "1" ? 1 : -1)));
export const END_TOKEN = "[end]";
export const MAX_WORDS = 3;
export const PERMUTE_SWAP = Object.freeze({
    me: "you",
    you: "me",
    left: "right",
    right: "left",
    arch: "cross",
    cross: "arch",
});

export const sha256Hex = data => createHash("sha256").update(data).digest("hex");
export const tokenize = text => text.toLowerCase().match(/[a-z]+/g) ?? [];

export async function withSessionDaemon(sessionBin, fn, envExtra = {}) {
    const child = spawn(resolve(sessionBin), [], {
        cwd: repoRoot,
        stdio: ["pipe", "pipe", "pipe"],
        env: {...process.env, ...envExtra},
    });
    let stderr = "";
    child.stderr.on("data", chunk => {
        stderr += chunk;
    });
    child.stdin.on("error", () => {});
    const lines = createInterface({input: child.stdout})[Symbol.asyncIterator]();

    async function sendRaw(line) {
        child.stdin.write(line + "\n");
        const next = await lines.next();
        assert.ok(!next.done, `session daemon closed early on "${line}":\n${stderr}`);
        return next.value.trim();
    }

    const client = {
        async ok(line) {
            const reply = await sendRaw(line);
            assert.ok(reply.startsWith("OK"), `expected OK for "${line}", got "${reply}"\n${stderr}`);
            const parts = reply.split(/\s+/).slice(1);
            return parts.map(Number);
        },
        async err(line) {
            const reply = await sendRaw(line);
            assert.equal(reply, "ERR", `expected ERR for "${line}", got "${reply}"`);
        },
    };

    try {
        return await fn(client);
    } finally {
        if (child.exitCode === null) {
            try {
                const bye = await sendRaw("quit");
                assert.equal(bye, "BYE");
            } catch {
                child.kill();
            }
        }
        const exitCode = await new Promise((res, rej) => {
            if (child.exitCode !== null) return res(child.exitCode);
            child.once("error", rej);
            child.once("exit", code => res(code));
        });
        assert.equal(exitCode, 0, `session daemon exited ${exitCode}:\n${stderr}`);
    }
}

export function createSpeechBridge(session, {method = "--replay", output}) {
    const wordIDs = new Map([[END_TOKEN, 0]]);
    const idToWord = [END_TOKEN];
    const promptWordIDs = new Map();

    function encodePromptWords(prompt) {
        const ids = [];
        for (const w of new Set(tokenize(prompt))) {
            if (!promptWordIDs.has(w)) {
                promptWordIDs.set(w, 16 + promptWordIDs.size);
            }
            ids.push(promptWordIDs.get(w));
        }
        return ids;
    }

    async function presentScene(event) {
        if (event.fromLiveBoard) {
            return;
        }
        const pxCsv = event.pixels?.length ? event.pixels.join(",") : "[]";
        if (event.motor === 1) {
            const [actId] = await session.ok(`stage_self_act ${event.col}`);
            const [eff] = await session.ok(`scene_observe ${actId} ${event.col} ${pxCsv}`);
            assert.equal(eff, 1);
        } else {
            const [eff] = await session.ok(`scene_observe 0 ${event.col} ${pxCsv}`);
            assert.equal(eff, 0);
        }
    }

    async function teach(event, prompt, sentence) {
        const words = tokenize(sentence).map(w => (method === "--permuted" ? PERMUTE_SWAP[w] ?? w : w));
        assert.ok(words.length > 0 && words.length <= MAX_WORDS);
        for (const word of words) {
            if (!wordIDs.has(word)) {
                wordIDs.set(word, idToWord.length);
                idToWord.push(word);
            }
        }
        assert.ok(idToWord.length <= 32);
        await presentScene(event);
        const promptIds = encodePromptWords(prompt);
        const pCsv = promptIds.length ? promptIds.join(",") : "[]";
        const uCsv = words.map(w => wordIDs.get(w)).join(",");
        if (method !== "--blank") {
            await session.ok(`phrase_teach ${pCsv} ${uCsv}`);
        }
        output.teacher.push({
            event: {motor: event.motor, col: event.col, ...(event.pixels ? {pixels: event.pixels} : {})},
            prompt,
            answer: words.join(" "),
        });
    }

    async function speak(event, prompt) {
        await presentScene(event);
        const promptIds = encodePromptWords(prompt);
        const pCsv = promptIds.length ? promptIds.join(",") : "[]";
        const raw = await session.ok(`phrase_speak ${idToWord.length} ${pCsv}`);
        const endKind = raw[0];
        const tokCount = raw[1];
        const tokIds = raw.slice(2, 2 + tokCount);
        const elCount = raw[2 + tokCount];
        const elBase = 3 + tokCount;
        const elections = [];
        for (let i = 0; i < elCount; i++) {
            elections.push([raw[elBase + 3 * i], raw[elBase + 3 * i + 1], raw[elBase + 3 * i + 2]]);
        }
        const words = tokIds.map(id => {
            assert.ok(id > 0 && id < idToWord.length, `invalid token id ${id}`);
            return idToWord[id];
        });
        const end = endKind === 1 ? "stop" : endKind === 0 ? "tie-or-no-evidence" : "bound";
        return {
            text: words.join(" ") || "?",
            end,
            elections,
        };
    }

    async function ask(group, event, prompt, expected) {
        const answer = await speak(event, prompt);
        const correct = answer.text === expected && (expected === "?" || answer.end === "stop");
        output.trials.push({
            group,
            event: {motor: event.motor, col: event.col, ...(event.pixels ? {pixels: event.pixels} : {})},
            prompt,
            expected,
            ...answer,
            correct,
        });
        return answer.text;
    }

    return {wordIDs, idToWord, promptWordIDs, presentScene, teach, speak, ask};
}

export async function runStage2Probes({ask, playBoard}) {
    for (let game = 0; game < 4; game++) {
        await playBoard(game, async move => {
            if (move.col === 1) return;
            const who = move.motor === 1 ? "me" : "you";
            const where = move.col === 0 ? "left" : "right";
            await ask("board-who", move, "Who chose?", who);
            await ask("board-where", move, "Where?", where);
            await ask("board-both", move, "Tell both", who + " " + where);
        });
    }

    for (const col of [0, 2]) {
        for (const motor of [0, 1]) {
            const event = {motor, col};
            await ask("cup-who", event, "Who tapped the cup?", motor === 1 ? "me" : "you");
            await ask("cup-where", event, "Where did it land?", col === 0 ? "left" : "right");
        }
    }
    await ask("held-out-pair", {motor: 0, col: 0}, "Tell both", "you left");
    await ask("held-out-pair-control", {motor: 1, col: 0}, "Tell both", "me left");
    await ask("unknown-sentiment", {motor: 1, col: 0}, "Which secret feeling?", "?");
}

export async function runStages1To3(session, options = {}) {
    const {
        method = "--replay",
        speechCap = 6400,
        bindMode = 1,
        moduloSlots = 0,
        scopeKinematics = 1,
        cueGain = 20,
        quietTutor = false,
    } = options;

    await session.ok(`reset 42 ${speechCap} ${bindMode} ${moduloSlots} ${scopeKinematics} ${cueGain}`);

    const output = {
        mode: method,
        config: {speechCap, bindMode: bindMode === 1 ? "prompt-scoped" : "additive-bag", moduloSlots, scopeKinematics, cueGain},
        games: [],
        teacher: [],
        trials: [],
        tutorTurns: [],
    };
    const speech = createSpeechBridge(session, {method, output});
    const {wordIDs, teach, ask} = speech;

    async function playBoard(game, onMove) {
        let [completed, ply, outcome, last, next] = await session.ok("ttt_status");
        if (outcome !== 2) {
            [completed, ply, outcome, last, next] = await session.ok("ttt_next");
        }
        assert.equal(ply, 0);
        const taken = new Set();
        const events = [];
        while (outcome === 2) {
            const motor = (ply + game) % 2;
            const partner = Array.from({length: 9}, (_, i) => (i + game * 2) % 9).find(i => !taken.has(i));
            if (motor) {
                const status = await session.ok("ttt_self_move");
                const [, c, p, o, l, n] = status;
                assert.equal(l, next);
                [completed, ply, outcome, last, next] = [c, p, o, l, n];
            } else {
                const status = await session.ok(`ttt_partner_move ${partner}`);
                assert.equal(status[3], partner);
                [completed, ply, outcome, last, next] = status;
            }
            taken.add(last);
            const ev = {motor, col: last % 3, fromLiveBoard: true};
            events.push(ev);
            await onMove(ev);
        }
        output.games.push({type: "tic-tac-toe", game, moves: [...taken], outcome});
        return events;
    }

    // Stage 1: Hot Mary (8 rounds; "you left" withheld from "Tell both.")
    for (let round = 0; round < 8; round++) {
        const motor = round % 4 < 2 ? 1 : 0;
        const col = round % 2 ? 2 : 0;
        const first = 10 * round + col;
        const second = 10 * ((round + 1) % 10) + col;
        let actId = 0;
        let chosen = first;
        if (motor) {
            const res = await session.ok(`marie_self_choose ${first} ${second}`);
            actId = res[0];
            chosen = res[1];
        }
        assert.ok([first, second].includes(chosen));
        const feedback = patterns[round % 2].cells[chosen];
        const [eff, obsCol] = await session.ok(`marie_observe ${actId} ${chosen} ${feedback}`);
        assert.equal(eff, motor);
        assert.equal(obsCol, chosen % 10);

        const liveEvent = {motor, col: obsCol, fromLiveBoard: true};
        const who = motor ? "me" : "you";
        const where = col ? "right" : "left";
        output.games.push({
            type: "Hot Mary",
            round,
            board: patterns[round % 2].name,
            offered: [first, second],
            chosen,
            motor,
            feedback,
        });
        await teach(liveEvent, "Who chose?", who);
        await teach(liveEvent, "Where?", where);
        if (who + " " + where !== "you left") {
            await teach(liveEvent, "Tell both.", who + " " + where);
        }
    }

    const statsBefore = await session.ok("phrase_stats");

    // Stage 2: Tic-Tac-Toe (4 full games, 0 speech teaching) + Cup + Withheld "you left"
    await runStage2Probes({ask, playBoard});

    for (const motor of [0, 1]) {
        for (const col of [0, 2]) {
            await ask("game-words-before-dialogue", {motor, col}, "Who chose?", motor ? "me" : "you");
            await ask("game-words-before-dialogue", {motor, col}, "Where?", col ? "right" : "left");
        }
    }

    // Stage 3: Live / Replay 3x3 Lamp Pattern Tutor + Unobserved Sealed-Box Probe
    const development = {motor: 1, col: 0, pixels: LAMPS[0]};
    const first = await ask("development-before-teaching", development, "Which pattern?", "?");
    const dialogue = method === "--live" ? createPromptInterface({input: process.stdin, output: process.stdout, terminal: false}) : null;

    async function tutor(turn, question, defaultText) {
        if (!quietTutor) {
            console.log(question);
        }
        const line = dialogue ? await dialogue.question("Tutor> ") : defaultText;
        output.tutorTurns.push({turn, observation: question, reply: line});
        return line;
    }

    try {
        const words = tokenize(
            await tutor(
                1,
                `On the two lamps, the net answered "${first}" for the first unfamiliar panel. Name the two pictured patterns 101/101/111 and 010/111/010, in that order.`,
                "arch cross",
            ),
        );
        assert.equal(words.length, 2);
        assert.equal(new Set(words).size, 2);
        assert.ok(words.every(w => !wordIDs.has(w) && w !== END_TOKEN));

        const patternPrompt = "Which pattern?";
        for (let shape = 0; shape < 2; shape++) {
            await teach({motor: 1, col: 0, pixels: LAMPS[shape]}, patternPrompt, words[shape]);
        }

        const moved = {motor: 0, col: 2, pixels: LAMPS[1]};
        const answer = await ask("development-after-two-examples", moved, patternPrompt, words[1]);
        const instruction = await tutor(
            2,
            `After one exposure per pattern, on a moved panel the net answered "${answer}". Choose "vary" to demonstrate both across positions and actors, or "repeat" to keep the setting fixed.`,
            "vary",
        );
        assert.ok(["vary", "repeat"].includes(instruction));

        for (const [i, shape] of [0, 1, 1, 0].entries()) {
            const varied = instruction === "vary";
            await teach({motor: varied ? i % 2 : 1, col: varied ? 2 * (i % 2) : 0, pixels: LAMPS[shape]}, patternPrompt, words[shape]);
        }

        const afterTeach = await session.ok("phrase_stats");

        for (let shape = 0; shape < 2; shape++) {
            for (const motor of [0, 1]) {
                const col = 2 * (1 - motor);
                await ask("new-words-relocated", {motor, col, pixels: LAMPS[shape]}, "Which pattern is showing?", words[shape]);
                const changed = [...LAMPS[shape]];
                const index = motor ? 7 : 1;
                changed[index] *= -1;
                await ask("new-words-one-pixel-changed", {motor, col, pixels: changed}, "Which pattern is showing?", words[shape]);
            }
        }

        for (const motor of [0, 1]) {
            for (const col of [0, 2]) {
                await ask("game-words-after-dialogue", {motor, col}, "Who chose?", motor ? "me" : "you");
                await ask("game-words-after-dialogue", {motor, col}, "Where?", col ? "right" : "left");
            }
        }

        const sealed = "What is sealed in the box?";
        const guess = await ask("unobserved-fact-after-dialogue", development, sealed, "?");
        assert.deepEqual(await session.ok("phrase_stats"), afterTeach);

        const correction = await tutor(
            3,
            `With the first panel still visible, I asked "${sealed}". The net answered "${guess}". Give the net a one-word answer to learn for this example.`,
            "unknown",
        );
        const correctionWords = tokenize(correction);
        assert.equal(correctionWords.length, 1);
        await teach(development, sealed, correction);

        await ask("after-correction-identical", development, sealed, correctionWords[0]);
        await ask("after-correction-scene-swap", moved, sealed, correctionWords[0]);
        await ask("after-correction-new-question", moved, "What is hidden in the envelope?", correctionWords[0]);
        await ask("after-correction-pattern-recall", development, patternPrompt, words[0]);

        output.speechStats = {
            beforeDialogue: statsBefore,
            afterDialogue: afterTeach,
            afterCorrection: await session.ok("phrase_stats"),
        };
    } finally {
        dialogue?.close();
    }

    output.scores = tallyTrialScores(output.trials);
    return {output, speech};
}

export function tallyTrialScores(trials) {
    const table = {};
    for (const t of trials) {
        const r = (table[t.group] ??= {correct: 0, total: 0, silent: 0});
        r.correct += Number(t.correct);
        r.total++;
        r.silent += Number(t.text === "?");
    }
    return table;
}
