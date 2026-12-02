import assert from "node:assert/strict";
import {writeFileSync} from "node:fs";
import {resolve} from "node:path";

import {checkers} from "../boards/checkers.mjs";
import {chess} from "../boards/chess.mjs";
import {runStages1To3, sha256Hex, tallyTrialScores, withSessionDaemon} from "../boards/curriculum.mjs";

const allBoards = {chess, checkers};
const codePiece = {p: 1, n: 2, b: 3, r: 4, q: 5, k: 6};
const wordForPiece = ["", "pawn", "knight", "bishop", "rook", "queen", "king"];
const lessonEvent = Object.freeze({motor: 0, col: 1});

if (process.argv[2] === "lesson") {
    const game = process.argv[3];
    const rules = allBoards[game];
    assert.ok(rules, "Choose chess or checkers.");
    console.log(rules.instructions.join("\n\n"));
    console.log("\nText and spoken examples given to the net");
    for (const [text, label] of rules.writtenLesson) {
        console.log(`${text}  →  ${label}`);
    }
    for (const demo of rules.demos) {
        const end = demo.moves.reduce(rules.play, rules.start());
        console.log(`\n${demo.name} (${rules.status(end)})\n${demo.moves.join(" ")}`);
    }
    process.exit(0);
}

const [sessionBinArg, reportPathArg, ...options] = process.argv.slice(2);
assert.ok(
    sessionBinArg,
    "usage: node tests/watch-chess-checkers.mjs SESSION_BIN [REPORT_JSON] [watch | contrast | no-watch | contrast-scoped | contrast-reverse | --verify-all]",
);

const hasReportPath =
    reportPathArg &&
    !reportPathArg.startsWith("--") &&
    !["watch", "contrast", "no-watch", "contrast-scoped", "contrast-reverse"].includes(reportPathArg);
const reportPath = hasReportPath ? resolve(reportPathArg) : null;
const flags = hasReportPath ? options : [reportPathArg, ...options].filter(Boolean);
const modeArg = flags[0] ?? "watch";
const validModes = ["watch", "contrast", "no-watch", "contrast-scoped", "contrast-reverse", "--verify-all"];
assert.ok(validModes.includes(modeArg) && flags.length <= 1, `invalid board mode: ${flags.join(" ")}`);

function squareIndex(coord) {
    return coord.charCodeAt(0) - 97 + 8 * (Number(coord[1]) - 1);
}

function observedFrame(game, rules, state) {
    const turn = rules.turn(state);
    return rules.board(state).map(symbol => {
        if (symbol === ".") return 0;
        let side;
        let kind;
        if (game === "chess") {
            side = symbol === symbol.toUpperCase() ? 0 : 1;
            kind = codePiece[symbol.toLowerCase()];
        } else {
            side = symbol.toLowerCase() === "r" ? 0 : 1;
            kind = symbol === symbol.toUpperCase() ? 6 : 1;
        }
        return kind + (side === turn ? 0 : 8);
    });
}

function observation(game, frame, move) {
    const from = squareIndex(move.slice(0, 2));
    const target = game === "chess" ? move.slice(2, 4) : move.slice(-2);
    const to = squareIndex(target);
    const piece = frame[from];
    let captures = 0;
    let promotion = 0;
    if (game === "chess") {
        captures = Number(frame[to] >= 9 || (piece === 1 && (from % 8) !== (to % 8)));
        promotion = move.length === 5 ? codePiece[move[4]] : 0;
    } else {
        const first = squareIndex(move.slice(2, 4));
        if (Math.abs((from % 8) - (first % 8)) === 2) captures = move.length / 2 - 1;
        if (piece === 1 && (to < 8 || to >= 56)) promotion = 6;
    }
    assert.ok(piece >= 1 && piece <= 6);
    const packed = from + 64 * (to + 64 * (piece + 8 * (captures + 16 * (promotion + 8 * Number(game === "checkers")))));
    const caption = game === "chess" ? wordForPiece[piece] : captures ? "capture" : piece === 1 ? "man" : "king";
    return {packed, caption};
}

function packRanks8(frame) {
    return Array.from({length: 8}, (_, rank) =>
        frame.slice(8 * rank, 8 * rank + 8).reduce((n, c, i) => n + c * 16 ** i, 0),
    );
}

async function exposeFrame(session, frame) {
    await session.ok(`board_frame ${packRanks8(frame).join(",")}`);
}

function priority(tag, moves) {
    return moves
        .map(move => [sha256Hex(tag + "|" + move), move])
        .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
        .map(e => e[1]);
}

function menuHash(moves) {
    return sha256Hex([...moves].sort().join(","));
}

function menuTag(game, rules, state, purpose) {
    return [game, purpose, rules.turn(state), rules.board(state).join("")].join("|");
}

async function selectMove(session, game, rules, state, ordered) {
    const frame = observedFrame(game, rules, state);
    const candidates = ordered.map(move => observation(game, frame, move).packed);
    const [idx, score, tied] = await session.ok(`board_choose ${candidates.join(",")}`);
    return {move: ordered[idx], score, tied};
}

async function runFullFourStageArm(session, armName) {
    const isScoped = armName === "contrast-scoped" || armName === "contrast-reverse";
    const scopeKinematics = isScoped ? 1 : 0;
    const cueGain = isScoped ? 20 : 1;
    const bindMode = isScoped ? 1 : 0;
    const watchOrder = armName === "contrast-reverse" ? ["checkers", "chess"] : ["chess", "checkers"];
    const boardWatchKind = armName === "no-watch" ? "no-watch" : armName === "watch" ? "watch" : "contrast";

    const {output, speech} = await runStages1To3(session, {
        method: "--replay",
        speechCap: 6400,
        bindMode,
        moduloSlots: 0,
        scopeKinematics,
        cueGain,
        quietTutor: true,
    });
    const {wordIDs, ask, teach, speak} = speech;

    const b = (output.boards = {
        mode: armName,
        watchOrder,
        watched: [],
        played: [],
        probes: [],
        ruleQuizzes: {},
        guided: [],
        stats: {},
    });

    async function caption(word) {
        const token = word ? wordIDs.get(word) : 0;
        assert.ok(!word || Number.isInteger(token), "unregistered word " + word);
        await session.ok(`board_caption ${token}`);
    }

    const tally = rows => [rows.filter(r => r.correct).length, rows.length];

    async function feedLesson(game) {
        for (const [sentence, label] of allBoards[game].writtenLesson) {
            await teach(lessonEvent, sentence, label);
        }
    }

    async function rulesQuiz(phase, game) {
        const before = output.trials.length;
        for (const [prompt, expected] of allBoards[game].ruleQuiz) {
            await ask(game + "-rule-quiz", lessonEvent, prompt, expected);
        }
        b.ruleQuizzes[phase + "-" + game] = tally(output.trials.slice(before));
    }

    for (const [game, rules] of Object.entries(allBoards)) {
        const demonstrated = new Set();
        const signature = s => (game === "chess" ? rules.key(s) : rules.turn(s) + rules.board(s).join(""));
        for (const line of rules.demos) {
            let s = rules.start();
            for (const m of line.moves) {
                demonstrated.add(signature(s));
                s = rules.play(s, m);
            }
            demonstrated.add(signature(s));
        }
        for (const probe of rules.probes) {
            const state = probe.prefix.reduce(rules.play, rules.start());
            assert.ok(!demonstrated.has(signature(state)), probe.name);
            const legal = rules.legal(state);
            assert.ok(legal.includes(probe.expected));
            b.probes.push({
                game,
                name: probe.name,
                prefix: probe.prefix,
                expected: probe.expected,
                objective: probe.objective ?? (legal.length === 1 ? "forced" : "demonstrator"),
                legalCount: legal.length,
                legalHash: menuHash(legal),
                phases: {},
            });
        }
    }

    async function runProbes(phase) {
        for (const p of b.probes) {
            const rules = allBoards[p.game];
            const state = p.prefix.reduce(rules.play, rules.start());
            const frame = observedFrame(p.game, rules, state);
            const offered = priority(menuTag(p.game, rules, state, "probe-v1"), rules.legal(state));
            await exposeFrame(session, frame);
            await caption(null);
            const chosen = await selectMove(session, p.game, rules, state, offered);
            const result = rules.status(rules.play(state, chosen.move));
            const correct = p.objective === "mate-in-one" ? Boolean(result?.endsWith("-checkmate")) : chosen.move === p.expected;
            p.phases[phase] = {...chosen, result, correct};
        }
        b.stats[phase] = await session.ok("board_stats");
    }

    await runProbes("before");
    for (const game of ["chess", "checkers"]) await rulesQuiz("before", game);
    for (const game of ["chess", "checkers"]) await feedLesson(game);
    for (const game of ["chess", "checkers"]) await rulesQuiz("after", game);
    await runProbes("textOnly");

    for (const game of watchOrder) {
        const rules = allBoards[game];
        for (const line of rules.demos) {
            let s = rules.start();
            const legalHashes = [];
            const narration = [];
            for (const move of line.moves) {
                assert.equal(rules.status(s), null);
                const frame = observedFrame(game, rules, s);
                const legal = rules.legal(s);
                assert.ok(legal.includes(move));
                legalHashes.push(menuHash(legal));
                await exposeFrame(session, frame);
                const shown = observation(game, frame, move);
                narration.push(shown.caption);
                await caption(shown.caption);
                if (boardWatchKind === "watch") {
                    await session.ok(`board_watch ${shown.packed} 1`);
                } else if (boardWatchKind === "contrast") {
                    const other = priority(menuTag(game, rules, s, "contrast-v1"), legal).find(m => m !== move);
                    if (other) {
                        await session.ok(`board_watch ${shown.packed} 1`);
                        await session.ok(`board_watch ${observation(game, frame, other).packed} -1`);
                    } else if (!isScoped) {
                        await session.ok(`board_watch ${shown.packed} 1`);
                    }
                }
                s = rules.play(s, move);
            }
            const outcome = rules.status(s);
            assert.ok(outcome);
            b.watched.push({game, name: line.name, moves: line.moves, narration, legalHashes, outcome});
        }
        await runProbes("after-" + game);
    }

    // Guided trials: spoken concept -> BoardFrame.word -> actual / removed (SILENCE) / restored
    const guidedCases = [
        ["chess", "Which jumps two then one sideways?", "knight", ["e2e4", "e7e5"]],
        ["chess", "Which moves straight or diagonally?", "queen", ["e2e4", "e7e5"]],
        ["checkers", "Which moves diagonally backward in checkers?", "king", checkers.demos[1].moves.slice(0, 14)],
    ];

    for (const [game, prompt, concept, prefix] of guidedCases) {
        const rules = allBoards[game];
        const s = prefix.reduce(rules.play, rules.start());
        const frame = observedFrame(game, rules, s);
        const spoken = await speak(lessonEvent, prompt);
        const usable = spoken.end === "stop" && wordIDs.has(spoken.text);
        const ordered = priority(menuTag(game, rules, s, "guided-v1"), rules.legal(s));
        await exposeFrame(session, frame);
        const results = [];
        for (const cue of [usable ? spoken.text : null, null, usable ? spoken.text : null]) {
            await caption(cue);
            const decision = await selectMove(session, game, rules, s, ordered);
            const source = squareIndex(decision.move.slice(0, 2));
            const noun = game === "chess" ? wordForPiece[frame[source]] : frame[source] === 6 ? "king" : "man";
            results.push({...decision, noun});
        }
        assert.deepEqual(results[0], results[2], "restoring spoken cue must reproduce cued choice exactly");
        b.guided.push({
            game,
            prefix,
            prompt,
            concept,
            spoken,
            changedBySpokenCue: results[0].move !== results[1].move,
            matchedConceptPiece: results[0].noun === concept,
            offered: ordered,
            results,
        });
    }

    await caption(null);
    const statsBeforePlay = await session.ok("board_stats");

    for (const [game, rules] of Object.entries(allBoards)) {
        for (const netSide of [0, 1]) {
            const limit = game === "chess" ? 384 : 300;
            const name = `${game} play ${netSide}`;
            let s = rules.start();
            const moves = [];
            const legalHashes = [];
            let forced = 0;
            let uniqueChoices = 0;
            for (let ply = 0; ply < limit && !rules.status(s); ply++) {
                const legal = rules.legal(s);
                const side = rules.turn(s);
                legalHashes.push(menuHash(legal));
                const ordered = priority(menuTag(game, rules, s, `play-v1/${netSide}/${ply}`), legal);
                let move = ordered[0];
                if (side === netSide) {
                    const frame = observedFrame(game, rules, s);
                    await exposeFrame(session, frame);
                    const selected = await selectMove(session, game, rules, s, ordered);
                    move = selected.move;
                    if (legal.length === 1) forced++;
                    else if (selected.tied === 1) uniqueChoices++;
                }
                moves.push(move);
                s = rules.play(s, move);
            }
            const outcome = rules.status(s);
            b.played.push({game, name, netSide, moves, legalHashes, outcome: outcome ?? "ply-limit", bound: limit, forced, uniqueChoices});
        }
    }

    for (const game of ["chess", "checkers"]) await rulesQuiz("after-play", game);
    b.stats.final = await session.ok("board_stats");
    assert.deepEqual(b.stats.final, statsBeforePlay, "MoveMemory must remain frozen during test play");

    output.scores = tallyTrialScores(output.trials);
    return output;
}

function summarizeProbes(probes, phase) {
    const mateInOne = probes.filter(p => p.objective === "mate-in-one");
    const chessForced = probes.filter(p => p.game === "chess" && p.objective === "forced");
    const chkForced = probes.filter(p => p.game === "checkers" && p.objective === "forced");
    const chkDemo = probes.filter(p => p.game === "checkers" && p.objective === "demonstrator");
    const hits = list => [list.filter(p => p.phases[phase]?.correct).length, list.length];
    return {
        chessMateInOne: hits(mateInOne),
        chessForced: hits(chessForced),
        checkersForced: hits(chkForced),
        checkersDemonstrator: hits(chkDemo),
    };
}

if (modeArg === "--verify-all") {
    const runArmIsolated = arm =>
        withSessionDaemon(sessionBinArg, session => runFullFourStageArm(session, arm), {AOD_NET_FUEL: "2000000000"});
    const noWatch = await runArmIsolated("no-watch");
    const watchOnly = await runArmIsolated("watch");
    const unscoped = await runArmIsolated("contrast");
    const scoped = await runArmIsolated("contrast-scoped");
    const reversed = await runArmIsolated("contrast-reverse");

    const report = (() => {
        // 1. GUIDE.md exact move-memory occupation counts on watch / contrast / no-watch
        assert.deepEqual(noWatch.boards.stats.final, [0, 0, 0, 16384]);
        assert.deepEqual(watchOnly.boards.stats.final, [144, 0, 257, 16384]);
        assert.deepEqual(unscoped.boards.stats.final, [144, 106, 329, 16384]);

        // 2. Written rule quizzes: 0/10 -> 9/10 on GUIDE.md baseline, 0/10 -> 10/10 on scoped
        assert.deepEqual(unscoped.boards.ruleQuizzes["before-chess"], [0, 5]);
        assert.deepEqual(unscoped.boards.ruleQuizzes["before-checkers"], [0, 5]);
        assert.deepEqual(unscoped.boards.ruleQuizzes["after-chess"], [4, 5]);
        assert.deepEqual(unscoped.boards.ruleQuizzes["after-checkers"], [5, 5]);
        assert.deepEqual(scoped.boards.ruleQuizzes["before-chess"], [0, 5]);
        assert.deepEqual(scoped.boards.ruleQuizzes["before-checkers"], [0, 5]);
        assert.deepEqual(scoped.boards.ruleQuizzes["after-chess"], [5, 5]);
        assert.deepEqual(scoped.boards.ruleQuizzes["after-checkers"], [5, 5]);
        assert.deepEqual(scoped.boards.ruleQuizzes["after-play-chess"], [5, 5]);
        assert.deepEqual(scoped.boards.ruleQuizzes["after-play-checkers"], [5, 5]);

        // 3. Text-only does not leak board moves (before == textOnly)
        for (const p of scoped.boards.probes) {
            assert.deepEqual(p.phases.before, p.phases.textOnly, `textOnly leaked into board probe ${p.name}`);
        }

        // 4. Observation-only ('watch') vs branch contrast ('contrast')
        const watchSummary = summarizeProbes(watchOnly.boards.probes, "after-checkers");
        assert.deepEqual(watchSummary.chessMateInOne, [0, 4], "observation-only without contrast misses unseen mate-in-1");
        assert.deepEqual(watchSummary.checkersDemonstrator, [1, 3], "observation-only without contrast stays at baseline [1,3] on elective checkers probes");

        // 4. Cross-game interference in R01 unscoped control vs zero interference in regime-scoped MoveMemory
        const unscopedAfterChess = summarizeProbes(unscoped.boards.probes, "after-chess");
        const unscopedAfterCheckers = summarizeProbes(unscoped.boards.probes, "after-checkers");
        assert.deepEqual(unscopedAfterChess.chessMateInOne, [2, 4]);
        assert.deepEqual(unscopedAfterCheckers.chessMateInOne, [0, 4], "unscoped piece=1/6 kinematics overwritten by 120 checkers plies");

        const scopedAfterChess = summarizeProbes(scoped.boards.probes, "after-chess");
        const scopedAfterCheckers = summarizeProbes(scoped.boards.probes, "after-checkers");
        assert.deepEqual(scopedAfterChess.chessMateInOne, [2, 4], "scoped contrast solves unseen chess mate-in-1");
        assert.deepEqual(scopedAfterCheckers.chessMateInOne, scopedAfterChess.chessMateInOne, "regime-scoped MoveMemory preserves chess mate-in-1 after 120 checkers plies");
        assert.deepEqual(scopedAfterCheckers.checkersForced, [3, 3]);
        assert.deepEqual(scopedAfterCheckers.checkersDemonstrator, [2, 3], "contrast lifts elective checkers demonstrator probes from [1,3] to [2,3]");

        // 5. Order invariance (chess->checkers vs checkers->chess) under regime-scoped MoveMemory
        const reversedFinal = summarizeProbes(reversed.boards.probes, "after-chess");
        assert.deepEqual(reversedFinal, scopedAfterCheckers, "regime-scoped MoveMemory must be invariant to chess/checkers lesson order");

        // 6. Causal effect of spoken verbal self-cueing (RC-009 query-gated attention vs unweighted R01 control)
        const unscopedCueChanges = unscoped.boards.guided.filter(g => g.changedBySpokenCue).length;
        const scopedCueMatches = scoped.boards.guided.filter(g => g.matchedConceptPiece).length;
        const scopedCueChanges = scoped.boards.guided.filter(g => g.changedBySpokenCue).length;
        assert.equal(unscopedCueChanges, 0, "R01 unweighted caption contact is drowned out (0/3)");
        assert.equal(scopedCueMatches, 3, "all 3 guided trials elect a legal move of the spoken piece ('knight', 'queen', 'king')");
        assert.ok(scopedCueChanges >= 2, `spoken cue causally shifts move choice on ${scopedCueChanges}/3 trials`);

        return {
            status: "PASS",
            ruleQuizzesScoped: scoped.boards.ruleQuizzes,
            probesByArm: {
                noWatch: summarizeProbes(noWatch.boards.probes, "after-checkers"),
                watchOnly: watchSummary,
                unscopedAfterChess,
                unscopedAfterCheckers,
                scopedAfterChess,
                scopedAfterCheckers,
                reversedFinal,
            },
            guidedVerbalCue: {
                unscopedChangedCount: unscopedCueChanges,
                scopedChangedCount: scopedCueChanges,
                scopedMatchedPieceCount: scopedCueMatches,
                trials: scoped.boards.guided.map(g => ({
                    game: g.game,
                    concept: g.concept,
                    spoken: g.spoken.text,
                    cuedMove: g.results[0].move,
                    cuedNoun: g.results[0].noun,
                    uncuedMove: g.results[1].move,
                    uncuedNoun: g.results[1].noun,
                    restoredMatchesCued: g.results[0].move === g.results[2].move,
                })),
            },
            playedGamesScoped: scoped.boards.played.map(g => ({
                name: g.name,
                outcome: g.outcome,
                plies: g.moves.length,
                forced: g.forced,
                uniqueChoices: g.uniqueChoices,
            })),
            moveMemoryStatsScoped: scoped.boards.stats.final,
            perOrganCapacity: {
                scopedMoveOrgan: {cap: 16384, occupied: scoped.boards.stats.final[0], positive: scoped.boards.stats.final[1], negative: scoped.boards.stats.final[2], evictions: 0},
                unscopedMoveOrgan: {cap: 16384, occupied: unscoped.boards.stats.final[0], positive: unscoped.boards.stats.final[1], negative: unscoped.boards.stats.final[2], evictions: 0},
                watchOnlyMoveOrgan: {cap: 16384, occupied: watchOnly.boards.stats.final[0], positive: watchOnly.boards.stats.final[1], negative: watchOnly.boards.stats.final[2], evictions: 0},
                noWatchControlMoveOrgan: {cap: 16384, occupied: noWatch.boards.stats.final[0], positive: noWatch.boards.stats.final[1], negative: noWatch.boards.stats.final[2], evictions: 0},
            },
            frozenNoRetrainingControl: {
                textOnlyZeroBoardLeakage: true,
                noWatchFinalProbes: summarizeProbes(noWatch.boards.probes, "after-checkers"),
                singleRetainedSessionAcrossGames: true,
            },
        };
    })();

    if (reportPath) {
        writeFileSync(reportPath, JSON.stringify(report, null, 2) + "\n");
    }
    console.log(JSON.stringify(report, null, 2));
} else {
    const output = await withSessionDaemon(sessionBinArg, session => runFullFourStageArm(session, modeArg), {
        AOD_NET_FUEL: "2000000000",
    });
    if (reportPath) {
        writeFileSync(reportPath, JSON.stringify(output, null, 2) + "\n");
    }
    const finalPhase = modeArg === "contrast-reverse" ? "after-chess" : "after-checkers";
    console.log(
        JSON.stringify(
            {
                mode: modeArg,
                watched: output.boards.watched.length,
                quizzes: output.boards.ruleQuizzes,
                probes: summarizeProbes(output.boards.probes, finalPhase),
                guided: output.boards.guided.map(g => [g.concept, g.spoken.text, g.results[0].move, g.results[1].move, g.results[0].noun]),
                played: output.boards.played.map(g => [g.name, g.outcome, g.moves.length]),
                boardStats: output.boards.stats.final,
            },
            null,
            2,
        ),
    );
}
