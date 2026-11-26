import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {mkdirSync, readFileSync, writeFileSync} from "node:fs";
import {join} from "node:path";
import {withMarie} from "./marie-session.mjs";

const [host, source, stdlib, output] = process.argv.slice(2);
assert.ok(host && source && stdlib && output, "usage: node marie-doors.mjs HOST GATE.DEC STDLIB OUTPUT");
const {patterns} = JSON.parse(readFileSync(new URL("../marie/fixtures/patterns.json", import.meta.url)));
const cells = Array.from({length: 100}, (_, i) => i);
const pairSeed = 557791;
const scrambleSeed = 813779;
const epochs = 4;

// No board labels or prior outputs enter either permutation.
function generator(seed) {
    return () => {
        seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
        return seed;
    };
}
function shuffled(data, next) {
    const a = data.slice();
    for (let i = a.length - 1; i > 0; --i) {
        const j = next() % (i + 1);
        [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
}
function offers() {
    const next = generator(pairSeed);
    const rounds = [];
    for (let epoch = 0; epoch < epochs; epoch++) {
        const order = shuffled(cells, next);
        const offset = 1 + next() % (order.length - 1);
        for (let i = 0; i < order.length; i++) rounds.push([order[i], order[(i + offset) % order.length]]);
    }
    for (const c of cells) {
        assert.equal(rounds.filter(pair => pair[0] === c).length, epochs);
        assert.equal(rounds.filter(pair => pair[1] === c).length, epochs);
    }
    assert.ok(rounds.every(([a, b]) => a !== b));
    return rounds;
}
const schedule = offers();
const permutation = shuffled(cells, generator(scrambleSeed));
const digest = obj => createHash("sha256").update(JSON.stringify(obj)).digest("hex");
const priority = p => p === 2 ? 0 : p === 9 ? 1 : 2;

function verifyRead([a, b], reply) {
    assert.equal(reply.length, 3);
    const [chosen, left, right] = reply;
    for (const p of [left, right]) assert.ok([-2, -1, 0, 1, 2, 9].includes(p));
    assert.equal(chosen, priority(left) >= priority(right) ? a : b);
}

async function thresholds() {
    const examples = [];
    for (const observed of [-2, -1, 0, 1, 2]) {
        await withMarie(host, source, stdlib, 100, 300, async net => {
            // The two histories differ in the identity of one prior thermal contact.
            assert.deepEqual(await net.ok("door 3 10 11 1"), [10, 9, 9]);
            await net.ok("teach 0 10 " + observed);
            const stats = await net.ok("stats");
            const one = await net.ok("door 3 10 11 1");
            const reversed = await net.ok("door 3 11 10 1");
            const removed = await net.ok("door 3 10 11 3");
            const restored = await net.ok("door 3 10 11 1");
            assert.deepEqual(one, [observed === 2 ? 11 : 10, observed, 9]);
            assert.deepEqual(reversed, [one[0], 9, observed]);
            assert.deepEqual(removed, [10, 9, 9]);
            assert.deepEqual(restored, one);
            await net.ok("teach 0 11 2");
            assert.deepEqual(await net.ok("door 3 10 11 1"), [10, observed, 2]);
            assert.deepEqual(await net.ok("door 3 11 10 1"), [observed === 2 ? 11 : 10, 2, observed]);
            assert.match(await net.raw("door 3 10 10 1"), /^ERR /);
            examples.push({observed, one, reversed, removed, restored, observationsBeforeSecondContact: stats[0]});
        });
    }
    return examples;
}

// The net receives only a cue, two offered coordinates and the read mode. Commit
// all selected contacts before handing them to the separate environment scorer.
async function decisions(group) {
    return await withMarie(host, source, stdlib, 100, 300, async net => {
        if (group !== "fresh") {
            for (let cue = 0; cue < 3; cue++) {
                for (const cell of cells) {
                    const src = group === "scrambled" ? permutation[cell] : cell;
                    await net.ok(`teach ${cue} ${cell} ${patterns[cue].cells[src]}`);
                }
            }
        }
        const before = await net.ok("stats");
        assert.equal(before[0], group === "fresh" ? 0 : 300);
        const decisions = [];
        for (const cue of [3, 4]) {
            const choices = [];
            for (const [a,b] of schedule) {
                const request = `door ${cue} ${a} ${b} `;
                const answer = await net.ok(request + "1");
                verifyRead([a,b], answer);
                if (group === "fresh") assert.deepEqual(answer, [a,9,9]);
                if (group === "trained") {
                    assert.deepEqual(await net.ok(request + "3"), [a,9,9]);
                    assert.deepEqual(await net.ok(request + "1"), answer);
                }
                choices.push(Object.freeze(answer));
            }
            decisions.push(Object.freeze(choices));
        }
        assert.deepEqual(before, await net.ok("stats"));
        assert.deepEqual(decisions[0], decisions[1]);
        return {decisions, stats: before};
    });
}

const threshold = await thresholds();
const arms = {};
for (const group of ["fresh", "trained", "scrambled"]) arms[group] = await decisions(group);
const detailed = [];
const targetReports = [];
for (const [index, board] of patterns.slice(3).entries()) {
    const outcomes = {};
    const paired = {};
    for (const group of Object.keys(arms)) outcomes[group] = {hotTouches: 0, completed: 0};
    for (const comparator of ["fresh", "scrambled"]) paired[comparator] = {changed: 0, better: 0, worse: 0, sameOutcome: 0};
    for (let i = 0; i < schedule.length; i++) {
        const decisions = {};
        for (const [group, {decisions: all}] of Object.entries(arms)) {
            const [chosen, leftPrediction, rightPrediction] = all[index][i];
            const label = board.cells[chosen];
            const hot = label === 2;
            decisions[group] = {chosen, leftPrediction, rightPrediction, observed: label, hot};
            outcomes[group][hot ? "hotTouches" : "completed"]++;
        }
        for (const [name, counts] of Object.entries(paired)) {
            const primary = decisions.trained;
            const other = decisions[name];
            if (primary.chosen !== other.chosen) counts.changed++;
            counts[primary.hot === other.hot ? "sameOutcome" : primary.hot ? "worse" : "better"]++;
        }
        detailed.push({target: board.name, trial: i + 1, offered: schedule[i], decisions});
    }
    for (const {completed,hotTouches} of Object.values(outcomes)) assert.equal(completed + hotTouches, schedule.length);
    assert.equal(outcomes.fresh.hotTouches, board.counts.HOT * epochs);
    targetReports.push({target: board.name, rounds: schedule.length, outcomes, paired});
}
const summary = {
    game: "two-door crossing", rule: "Each round commits one offered contact. HOT fails the crossing; any other label completes it.",
    netReadout: "Shared bank only. Known non-HOT outranks unknown, which outranks HOT. Ties choose left.",
    withheldFeedback: true, sourceNames: patterns.slice(0,3).map(p => p.name),
    cueIds: {training: [0,1,2], heldout: 3, shuffled: 4}, boardDimensions: [10,10],
    epochs, pairSeed, scrambleSeed, scheduleSha256: digest(schedule),
    scrambleMappingSha256: digest(permutation), appearancesPerSidePerCell: epochs,
    frozenStatsByArm: Object.fromEntries(Object.entries(arms).map(([key,val]) => [key,val.stats])),
    removalRestorationTrials: 2 * schedule.length, targets: targetReports, singleObservationControls: threshold,
};
mkdirSync(output, {recursive: true});
writeFileSync(join(output, "summary.json"), JSON.stringify(summary, null, 2) + "\n");
writeFileSync(join(output, "rounds.jsonl"), detailed.map(row => JSON.stringify(row)).join("\n") + "\n");
