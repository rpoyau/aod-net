import assert from "node:assert/strict";
import {mkdtempSync, readFileSync, rmSync, writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {loadThermalFields} from "../marie/thermal.mjs";

const raw = readFileSync(new URL("../marie/fixtures/fields.t2", import.meta.url));
const reference = JSON.parse(readFileSync(new URL("../marie/fixtures/patterns.json", import.meta.url)));
const p = new URL("../marie/fixtures/fields.t2", import.meta.url);
const result = loadThermalFields(p);
assert.deepEqual(result.names, reference.patterns.map(x => x.name));
for (const [cue, board] of reference.patterns.entries())
    assert.deepEqual(Array.from({length: 100}, (_, cell) => result.contact(cue, cell)), board.cells);

assert.throws(() => result.contact(-1, 0), RangeError);
assert.throws(() => result.contact(0, 100), RangeError);
const dir = mkdtempSync(join(tmpdir(), "marie-packing-"));
try {
    const file = join(dir, "bad.t2");
    const start = raw.indexOf(10) + 1;
    for (const code of [3, 12, 5, 10]) {
        const bad = Buffer.from(raw);
        bad[start] = code;
        writeFileSync(file, bad);
        assert.throws(() => loadThermalFields(file), /invalid packed thermal label/);
    }
    writeFileSync(file, raw.subarray(0, -1));
    assert.throws(() => loadThermalFields(file), /length/);
} finally {
    rmSync(dir, {recursive: true, force: true});
}
console.log("500 packed thermal contacts match the reference. Invalid lanes, labels, length and coordinates rejected.");
