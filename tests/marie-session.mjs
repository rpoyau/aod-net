import {spawn} from "node:child_process";
import {createInterface} from "node:readline";
import assert from "node:assert/strict";

export async function withMarie(binary, source, stdlib, sharedRows, localRows, exercise) {
    const proc = spawn(binary, [source, stdlib, String(sharedRows), String(localRows)], {
        stdio: ["pipe", "pipe", "pipe"],
    });
    const reader = createInterface({input: proc.stdout})[Symbol.asyncIterator]();
    let diagnostics = "";
    proc.stderr.on("data", data => diagnostics += data);
    const ended = new Promise((resolve, reject) => {
        proc.once("error", reject);
        proc.once("exit", (code, signal) => resolve({code, signal}));
    });
    async function raw(line) {
        proc.stdin.write(line + "\n");
        const answer = await reader.next();
        assert.ok(!answer.done, "Marie host stopped before replying to " + line + ". " + diagnostics);
        return answer.value;
    }
    async function ok(line) {
        const response = await raw(line);
        assert.match(response, /^OK(?: |$)/, line + " returned " + response);
        return response.split(/\s+/).slice(1).map(item => {
            assert.match(item, /^-?(?:0|[1-9]\d*)$/);
            const n = Number(item);
            assert.ok(Number.isSafeInteger(n));
            return n;
        });
    }
    try {
        const result = await exercise({raw, ok, pid: proc.pid});
        assert.equal(await raw("quit"), "BYE");
        proc.stdin.end();
        assert.deepEqual(await ended, {code: 0, signal: null});
        return result;
    } finally {
        if (proc.exitCode === null) proc.kill();
    }
}
