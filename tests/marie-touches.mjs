import assert from "node:assert/strict";
import {mkdirSync, readFileSync, writeFileSync} from "node:fs";
import {join} from "node:path";
import {withMarie} from "./marie-session.mjs";

const [host, program, stdlib, out] = process.argv.slice(2);
const {patterns} = JSON.parse(readFileSync(new URL("../marie/fixtures/patterns.json", import.meta.url)));
mkdirSync(out, {recursive: true});
const contacts = [];
const summary = [];

function offeredCells(cue) {
    const cells = Array.from({length: 100}, (_, i) => i);
    let state = (20261126 + cue * 31337) >>> 0;
    for (let i = cells.length - 1; i > 0; i--) {
        state = (Math.imul(1664525, state) + 1013904223) >>> 0;
        const j = state % (i + 1);
        [cells[i], cells[j]] = [cells[j], cells[i]];
    }
    return cells;
}

await withMarie(host, program, stdlib, 100, 300, async io => {
    for (const [cue, board] of patterns.slice(0, 3).entries()) {
        const cells = offeredCells(cue);
        const deferred = [];
        const touched = new Set();
        const slices = [];
        let adverse = 0;
        let adverseLeft = 0;

        async function score() {
            const before = await io.ok("stats");
            const named = [];
            for (let cell = 0; cell < 100; cell++) {
                const [label] = await io.ok("read " + cue + " " + cell + " 2");
                named.push(label);
            }
            assert.deepEqual(await io.ok("stats"), before);
            const correct = named.filter((x, i) => x === board.cells[i]).length;
            const unknown = named.filter(x => x === 9).length;
            assert.equal(correct, touched.size);
            assert.equal(unknown, 100 - touched.size);
            slices.push({touches: touched.size, exactFromName: correct, unknown, hotTouches: adverse});
        }
        async function touch(cell, offered, chosenBy) {
            assert.equal(touched.has(cell), false);
            // The physical tile is sampled only after the square has been committed.
            const label = board.cells[cell];
            await io.ok("teach " + cue + " " + cell + " " + label);
            touched.add(cell);
            adverse += Number(label === 2);
            contacts.push({cue, turn: touched.size, offered, cell, chosenBy, feedback: label, hot: label === 2});
            if (touched.size % 25 === 0) await score();
        }

        await score();
        for (let i = 0; i < 100; i += 2) {
            const [a, b] = cells.slice(i, i + 2);
            const [cell] = await io.ok("door " + cue + " " + a + " " + b + " 0");
            assert.ok(cell === a || cell === b);
            deferred.push(cell === a ? b : a);
            await touch(cell, [a, b], "net");
            adverseLeft += Number(board.cells[a] === 2);
        }
        const earlyAdverse = adverse;
        for (const cell of deferred) await touch(cell, [cell], "remaining-single-contact");
        assert.equal(adverse, board.counts.HOT);
        summary.push({name: board.name, contactBudget: touched.size, netSelectedOfTwo: 50,
            hotInFirst50: earlyAdverse, hotIfAlwaysLeftInFirst50: adverseLeft, slices});
    }
    const finalRecall = [];
    for (let cue = 0; cue < 3; cue++) {
        let correct = 0;
        for (let cell = 0; cell < 100; cell++) {
            const [label] = await io.ok("read " + cue + " " + cell + " 2");
            correct += Number(label === patterns[cue].cells[cell]);
        }
        assert.equal(correct, 100);
        finalRecall.push(correct);
    }
    writeFileSync(join(out, "summary.json"), JSON.stringify({boards: summary, finalRecall, finalStats: await io.ok("stats")}, null, 2) + "\n");
    writeFileSync(join(out, "contacts.jsonl"), contacts.map(x => JSON.stringify(x)).join("\n") + "\n");
});
