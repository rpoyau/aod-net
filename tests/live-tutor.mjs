import assert from "node:assert/strict";
import {writeFileSync} from "node:fs";
import {resolve} from "node:path";

import {PERMUTE_SWAP, runStages1To3, withSessionDaemon} from "../boards/curriculum.mjs";

const [sessionBinArg, reportPathArg, ...options] = process.argv.slice(2);
assert.ok(
    sessionBinArg,
    "usage: node tests/live-tutor.mjs SESSION_BIN [REPORT_JSON] [--replay | --live | --small | --permuted | --blank | --bag | --verify-all]",
);

const hasReportPath = reportPathArg && !reportPathArg.startsWith("--");
const reportPath = hasReportPath ? resolve(reportPathArg) : null;
const flags = hasReportPath ? options : [reportPathArg, ...options].filter(Boolean);
const method = flags[0] ?? "--replay";
const allowed = ["--replay", "--live", "--small", "--permuted", "--blank", "--bag", "--verify-all"];
assert.ok(allowed.includes(method) && flags.length <= 1, `invalid mode: ${flags.join(" ")}`);

function totalScore(scores) {
    let correct = 0;
    let total = 0;
    let silent = 0;
    for (const g of Object.values(scores)) {
        correct += g.correct;
        total += g.total;
        silent += g.silent;
    }
    return {correct, total, silent};
}

if (method === "--verify-all") {
    const runArm = opts => withSessionDaemon(sessionBinArg, async session => (await runStages1To3(session, opts)).output);

    // 1. Scoped AOD PhraseCortex (PromptScoped + collision-free KeyIndex table + M_k^C agency)
    const scoped = await runArm({method: "--replay", speechCap: 6400, bindMode: 1, moduloSlots: 0, quietTutor: true});
    const scopedTot = totalScore(scoped.scores);
    assert.equal(scopedTot.correct, scopedTot.total, `expected 100% (${scopedTot.total}/${scopedTot.total}) on PromptScoped, got ${scopedTot.correct}/${scopedTot.total}`);
    assert.equal(scoped.scores["held-out-pair"].correct, 1, "withheld 'you left' must compose 1/1");
    assert.equal(scoped.scores["board-where"].correct, 19, "board-where must score 19/19 without pos=1 bleed");
    assert.equal(scoped.scores["unobserved-fact-after-dialogue"].correct, 1, "sealed-box trap must answer '?' before correction");
    assert.equal(scoped.scores["after-correction-scene-swap"].correct, 1, "'unknown' must transfer across scene swap");
    assert.equal(scoped.scores["after-correction-new-question"].correct, 1, "'unknown' must transfer to unseen envelope question");

    // 2. AdditiveBag R01 Baseline Control (reproduces marginal cross-talk pathologies)
    const bag = await runArm({method: "--replay", speechCap: 6400, bindMode: 0, moduloSlots: 0, quietTutor: true});
    assert.equal(bag.scores["held-out-pair"].correct, 0, "R01 AdditiveBag control cancels [end] on withheld 'you left'");
    assert.equal(bag.scores["board-where"].correct, 6, "R01 AdditiveBag control bleeds pos=1 into 'Where?' (6/19)");
    assert.equal(bag.scores["unobserved-fact-after-dialogue"].correct, 0, "R01 AdditiveBag control confabulates lamp name on sealed box");

    // 3. Modulo-100 Direct-Mapped Aliasing vs Prime-101 vs Collision-Free Bounded Capacity
    const mod100 = await runArm({method: "--small", speechCap: 100, bindMode: 0, moduloSlots: 100, quietTutor: true});
    const mod101 = await runArm({method: "--small", speechCap: 101, bindMode: 0, moduloSlots: 101, quietTutor: true});
    const starved48 = await runArm({method: "--replay", speechCap: 48, bindMode: 1, moduloSlots: 0, quietTutor: true});
    assert.equal(mod100.scores["board-who"].correct, 0, "modulo-100 direct-mapped bank collapses cues*100 onto same 100 slots");
    assert.ok(mod100.speechStats.afterCorrection[3] >= 300, "modulo-100 incurs heavy direct-mapped evictions");
    const mod101LampHits = mod101.scores["new-words-relocated"].correct + mod101.scores["new-words-one-pixel-changed"].correct;
    assert.ok(mod101LampHits >= 6, `modulo-101 recovers lamp recall (${mod101LampHits}/8)`);
    assert.ok(starved48.speechStats.afterCorrection[3] > 0, "starved cap=48 sheds oldest relations endogenously");

    // 4. Blank Control (zero teaching writes -> 100% silence '?')
    const blank = await runArm({method: "--blank", speechCap: 6400, bindMode: 1, moduloSlots: 0, quietTutor: true});
    const blankTot = totalScore(blank.scores);
    assert.equal(blankTot.silent, blankTot.total, "blank control must remain silent '?' on all 99 trials");

    // 5. Permuted Control (arbitrary symbol grounding: me<->you, left<->right, arch<->cross)
    const permuted = await runArm({method: "--permuted", speechCap: 6400, bindMode: 1, moduloSlots: 0, quietTutor: true});
    for (const t of permuted.trials) {
        if (["board-who", "board-where", "board-both", "cup-who", "cup-where", "held-out-pair", "new-words-relocated"].includes(t.group)) {
            const swappedExpected = t.expected
                .split(" ")
                .map(w => PERMUTE_SWAP[w] ?? w)
                .join(" ");
            assert.equal(t.text, swappedExpected, `permuted symbol mismatch on ${t.group} (${t.prompt})`);
        }
    }

    const speechOrganOf = run => ({
        cap: run.speechStats.afterCorrection[0],
        occupied: run.speechStats.afterCorrection[1],
        evictions: run.speechStats.afterCorrection[3],
    });
    const report = {
        status: "PASS",
        scopedTotal: scopedTot,
        perOrganCapacity: {
            scopedCap6400: {speechOrgan: speechOrganOf(scoped)},
            additiveBagCap6400: {speechOrgan: speechOrganOf(bag)},
            modulo100: {speechOrgan: speechOrganOf(mod100)},
            modulo101: {speechOrgan: speechOrganOf(mod101)},
            starvedCap48: {speechOrgan: speechOrganOf(starved48)},
            blankControl: {speechOrgan: speechOrganOf(blank)},
        },
        separateOutcomeBuckets: {
            patternRecall: {
                relocated: scoped.scores["new-words-relocated"],
                onePixelChanged: scoped.scores["new-words-one-pixel-changed"],
            },
            unknownWordsAndUnobserved: {
                unobservedBeforeCorrection: scoped.scores["unobserved-fact-after-dialogue"],
                afterCorrectionSceneSwap: scoped.scores["after-correction-scene-swap"],
                afterCorrectionNewQuestion: scoped.scores["after-correction-new-question"],
            },
            actionsAndAgency: {
                boardWho: scoped.scores["board-who"],
                boardWhere: scoped.scores["board-where"],
                boardBoth: scoped.scores["board-both"],
                heldOutPair: scoped.scores["held-out-pair"],
            },
            storyAndCupDialogue: {
                cupWho: scoped.scores["cup-who"],
                cupWhere: scoped.scores["cup-where"],
            },
        },
        frozenNoRetrainingControl: {
            blankSilent: `${blankTot.silent}/${blankTot.total}`,
            zeroRetrainTransferSceneSwap: scoped.scores["after-correction-scene-swap"],
            zeroRetrainTransferNewQuestion: scoped.scores["after-correction-new-question"],
        },
        additiveBagControl: {
            total: totalScore(bag.scores),
            boardWhere: bag.scores["board-where"],
            heldOutYouLeft: bag.scores["held-out-pair"],
            sealedBox: bag.scores["unobserved-fact-after-dialogue"],
        },
        capacityControls: {
            modulo100Evictions: mod100.speechStats.afterCorrection[3],
            modulo101LampHits: mod101LampHits,
            starved48Sheds: starved48.speechStats.afterCorrection[3],
        },
        blankSilent: `${blankTot.silent}/${blankTot.total}`,
        permutedVerified: true,
    };

    if (reportPath) {
        writeFileSync(reportPath, JSON.stringify(report, null, 2) + "\n");
    }
    console.log(JSON.stringify(report, null, 2));
} else {
    const localRows = Number(process.env.SPEECH_ROWS ?? (method === "--small" ? 100 : 6400));
    assert.ok(Number.isSafeInteger(localRows) && localRows >= 0 && localRows <= 6400);
    const bindMode = method === "--bag" || method === "--small" ? 0 : 1;
    const moduloSlots = method === "--small" ? localRows : 0;
    const runMode = method === "--bag" ? "--replay" : method;

    const {output} = await withSessionDaemon(sessionBinArg, session =>
        runStages1To3(session, {
            method: runMode,
            speechCap: localRows,
            bindMode,
            moduloSlots,
            quietTutor: method !== "--live",
        }),
    );
    if (reportPath) {
        writeFileSync(reportPath, JSON.stringify(output, null, 2) + "\n");
    }
    console.log(JSON.stringify({mode: method, total: totalScore(output.scores), scores: output.scores, stats: output.speechStats}, null, 2));
}
