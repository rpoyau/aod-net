import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {createHash} from "node:crypto";
import {mkdtempSync, rmSync, writeFileSync} from "node:fs";
import net from "node:net";
import {tmpdir} from "node:os";
import {join, resolve} from "node:path";
import {createInterface} from "node:readline";

const [streamBinArg, reportPathArg] = process.argv.slice(2);
assert.ok(streamBinArg, "usage: node tests/gpt1-teacher-stream.mjs STREAM_BIN [REPORT_JSON]");
const streamBin = resolve(streamBinArg);
const reportPath = reportPathArg ? resolve(reportPathArg) : null;
const sha256 = v => createHash("sha256").update(v).digest("hex");

function parseInspect(v) {
    assert.equal(v.length, 22, `expected 22 stream inspect ints, got ${v.length}`);
    assert.equal(v[0], 1);
    return {
        schema: v[0],
        span: v[1],
        routeCap: v[2],
        branchCap: v[3],
        policy: v[4],
        receiptCut: v[5],
        decisionCut: v[6],
        allocated: v[7],
        nonzero: v[8],
        acceptedInserts: v[9],
        refusedInserts: v[10],
        buckets: v[11],
        sources: v[12],
        activeSources: v[13],
        balance: v[14],
        burden: v[15],
        hits: v[16],
        misses: v[17],
        refusals: v[18],
        restCount: v[19],
        prunedRoutes: v[20],
        lastDrive: v[21],
    };
}

class StreamClient {
    constructor(bin, extraArgs = [], envExtra = {}) {
        this.child = spawn(bin, extraArgs, {
            stdio: ["pipe", "pipe", "pipe"],
            env: {...process.env, ...envExtra},
        });
        this.stdin = this.child.stdin;
        this.lines = createInterface({input: this.child.stdout})[Symbol.asyncIterator]();
        this.stderr = "";
        this.child.stderr.on("data", d => (this.stderr += d));
        this.exited = new Promise((res, rej) => {
            this.child.once("error", rej);
            this.child.once("exit", (code, sig) => res({code, sig}));
        });
    }

    async raw(cmd) {
        this.stdin.write(cmd + "\n");
        const {value, done} = await this.lines.next();
        assert.ok(!done, `stream daemon exited before replying to "${cmd}": ${this.stderr}`);
        return value.trim();
    }

    async ok(cmd) {
        const line = await this.raw(cmd);
        assert.ok(line.startsWith("OK"), `"${cmd}" failed: ${line}`);
        const rest = line.slice(2).trim();
        return rest ? rest.split(" ").map(Number) : [];
    }

    async inspect() {
        return parseInspect(await this.ok("inspect"));
    }

    async exportAllRoutes() {
        const out = [];
        let offset = 0;
        while (true) {
            const page = await this.ok(`graph_page ${offset} 256`);
            const total = page[0];
            const start = page[1];
            const count = page[2];
            assert.equal(start, offset);
            let idx = 3;
            for (let i = 0; i < count; i++) {
                const depth = page[idx];
                const tok = page[idx + 1];
                const w = page[idx + 2];
                const ctx = page.slice(idx + 3, idx + 3 + depth);
                idx += 3 + depth;
                out.push({depth, tok, weight: w, ctx});
            }
            offset += count;
            if (offset >= total || count === 0) break;
        }
        return out;
    }

    async close() {
        assert.equal(await this.raw("quit"), "BYE");
        this.stdin.end();
        const {code, sig} = await this.exited;
        assert.equal(sig, null);
        assert.equal(code, 0, this.stderr);
    }
}

async function withStream(fn, envExtra = {}) {
    const c = new StreamClient(streamBin, [], envExtra);
    try {
        const out = await fn(c);
        await c.close();
        return out;
    } finally {
        if (c.child.exitCode === null) c.child.kill();
    }
}

// ============================================================================
// 1. Multi-Source Provenance (GPT-1 Teacher vs Live User Grounding),
//    Grounded Refusal ("?"), Single-Route Causal Witness, & Exact Restoration
// ============================================================================
const provenance = await withStream(async c => {
    await c.ok("configure 4 65536 32 homeostatic");
    // Unseen GPT-1 BPE IDs (1..40478) must refuse (-1 / "?")
    const pBlank = await c.ok("predict 10421,38912");
    assert.equal(pBlank[0], -1, "blank organ must refuse rather than guess");

    // Source 1 = External GPT-1 Teacher (literary continuation with top-K contrasts)
    await c.ok("teach_contrast 1 40470 1200,9999,3333 10421,38912");
    await c.ok("teach_contrast 1 20001 1200,40470 38912,40470");
    await c.ok("teach_contrast 1 15555 20001,9999 40470,20001");

    // Source 2 = Live User Grounding (private grounded fact)
    await c.ok("teach_contrast 2 30003 30004,30005 30001,30002");
    await c.ok("teach_contrast 2 30009 30004 30002,30003");

    const pGptBefore = await c.ok("predict 10421,38912");
    const pUsrBefore = await c.ok("predict 30001,30002");
    const pWithheld = await c.ok("predict 40001,40002");
    assert.equal(pGptBefore[0], 40470);
    assert.equal(pUsrBefore[0], 30003);
    assert.equal(pWithheld[0], -1, "withheld secret prompt must refuse (-1)");

    // Passive probe_source 1 must NOT mutate live state
    const beforeProbeInsp = await c.inspect();
    const psGpt = await c.ok("probe_source 1 10421,38912");
    const psUsr = await c.ok("probe_source 1 30001,30002");
    assert.equal(psGpt[1], 40470);
    assert.equal(psGpt[3], -1, "removing GPT-1 teacher source must drop GPT-1 continuation to -1");
    assert.equal(psGpt[5], 40470);
    assert.equal(psGpt[7], 1);
    assert.equal(psUsr[1], 30003);
    assert.equal(psUsr[3], 30003, "removing GPT-1 source must leave live user grounding untouched");
    assert.equal(psUsr[7], 0);
    assert.deepEqual(await c.inspect(), beforeProbeInsp, "probe_source must be 100% passive");

    // Single-route causal probe on depth-2 route (10421,38912 -> 40470)
    const pr = await c.ok("probe_route 2 40470 10421,38912");
    assert.equal(pr[4], 40470);
    assert.equal(pr[6], 40470);
    assert.equal(pr[7], 1, "removing single route must alter score vector");

    // Physical remove_source 1 -> GPT-1 vanishes, Source 2 survives -> restore_source 1 recovers exact graph!
    const preHash = sha256(JSON.stringify(await c.exportAllRoutes()));
    const rm = await c.ok("remove_source 1");
    assert.equal(rm[1], 1);
    assert.equal((await c.ok("predict 10421,38912"))[0], -1);
    assert.equal((await c.ok("predict 30001,30002"))[0], 30003);
    const rs = await c.ok("restore_source 1");
    assert.equal(rs[1], 1);
    assert.equal((await c.ok("predict 10421,38912"))[0], 40470);
    const postHash = sha256(JSON.stringify(await c.exportAllRoutes()));
    assert.equal(postHash, preHash, "restore_source 1 must recover canonical route graph byte-for-byte");

    // Grounded autoregressive generation stops cleanly at -1 (no hallucination past learned chain)
    const gen = await c.ok("generate 12 -1 10421,38912");
    assert.deepEqual(gen, [40470, 20001, 15555]);

    return {
        gpt1Prediction: pGptBefore[0],
        userGroundedPrediction: pUsrBefore[0],
        withheldRefusal: pWithheld[0],
        probeSource1OnGpt1: {actual: psGpt[1], removed: psGpt[3], restored: psGpt[5]},
        probeSource1OnUser: {actual: psUsr[1], removed: psUsr[3], restored: psUsr[5]},
        singleRouteProbe: {depth: pr[0], weight: pr[3], scoreChanged: pr[7]},
        groundedGeneration: gen,
        graphRestoredExact: true,
        graphHash: postHash,
    };
});

// ============================================================================
// 2. Homeostatic Motivation, Satiety Tapering, Voluntary Rest & Consolidation
// ============================================================================
const homeostasis = await withStream(async c => {
    await c.ok("configure 3 4096 16 homeostatic");
    // 5 consecutive surprises (distinct contexts) -> balance drops, drive intensifies +2 -> +5
    const surpriseDrives = [];
    for (let i = 0; i < 5; i++) {
        const tokA = 100 + i * 10;
        const tokB = 101 + i * 10;
        const tokC = 102 + i * 10;
        const out = await c.ok(`observe 1 ${tokC} ${tokA},${tokB}`);
        surpriseDrives.push({drive: out[2], balance: out[4], burden: out[5]});
    }
    assert.ok(
        surpriseDrives.at(-1).drive > surpriseDrives[0].drive,
        `expected intensifying surprise drive, got ${JSON.stringify(surpriseDrives)}`,
    );

    // Voluntary rest_probe fires endogenously under sustained burden/deficit
    const rp = await c.ok("rest_probe");
    assert.equal(rp[0], 1, `expected wants_rest == 1, got ${JSON.stringify(rp)}`);

    // Introduce a zero-cancelled route (add +1 then contrast -1 -> weight 0), then run rest_consolidate!
    await c.ok("import_route 1 555 1 700,701");
    await c.ok("import_route 1 555 -1 700,701");
    const rested = parseInspect(await c.ok("rest_consolidate"));
    assert.equal(rested.restCount, 1);
    assert.ok(rested.burden < rp[4], "rest must reduce burden");
    assert.ok(rested.balance > rp[3], "rest must recover deficit balance toward setpoint 0");
    assert.ok(rested.prunedRoutes >= 1, "rest_consolidate must prune dead zero-weight candidates");

    // Repeated hits taper drive down to satiety (+1)
    const hitDrives = [];
    for (let i = 0; i < 8; i++) {
        const out = await c.ok("observe 1 102 100,101");
        assert.equal(out[1], 1, "expected hit on learned sequence");
        hitDrives.push({drive: out[2], balance: out[4]});
    }
    assert.ok(
        hitDrives[0].drive > hitDrives.at(-1).drive && hitDrives.at(-1).drive === 1,
        `expected satiety tapering to +1, got ${JSON.stringify(hitDrives)}`,
    );
    return {
        surpriseDrives,
        restProbeBefore: rp,
        afterRestConsolidate: {
            balance: rested.balance,
            burden: rested.burden,
            restCount: rested.restCount,
            prunedRoutes: rested.prunedRoutes,
        },
        hitDrives,
    };
});

// ============================================================================
// 3. GPT-1 40,478-Token Vocab Sparse Scaling & Throughput Benchmark
//    (10,240 token steps across 1..40,478 IDs inside default 16M arena cap!)
// ============================================================================
const scaling = await withStream(async c => {
    await c.ok("configure 4 131072 32 homeostatic");
    // Build 40 deterministic 256-token passages spanning GPT-1's full 1..40,478 token ID range
    // with repeating narrative motifs so accuracy improves across passes!
    const t0 = Date.now();
    let totalSteps = 0;
    let firstPassHits = 0;
    let secondPassHits = 0;
    let rests = 0;
    const passages = [];
    let rng = 0x13579bdf >>> 0;
    for (let p = 0; p < 20; p++) {
        const seq = [];
        for (let k = 0; k < 257; k++) {
            rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
            // Mix frequent structural tokens and high GPT-1 BPE IDs up to 40,478
            const tok = k % 3 === 0 ? 1 + (rng % 40478) : 35000 + ((p * 17 + k) % 5478);
            seq.push(tok);
        }
        passages.push(seq);
    }
    for (let pass = 0; pass < 2; pass++) {
        for (const seq of passages) {
            const r = await c.ok(`ingest 1 ${seq.join(",")}`);
            totalSteps += seq.length - 1;
            if (pass === 0) firstPassHits += r[0];
            else secondPassHits += r[0];
            const rp = await c.ok("rest_probe");
            if (rp[0] === 1) {
                await c.ok("rest_consolidate");
                rests++;
            }
        }
    }
    const elapsedMs = Date.now() - t0;
    const insp = await c.inspect();
    assert.equal(totalSteps, 10240);
    assert.ok(
        secondPassHits > firstPassHits * 2,
        `expected strong second-pass retention (${secondPassHits} vs ${firstPassHits})`,
    );
    assert.ok(insp.allocated > 5000, `expected >5000 sparse routes allocated, got ${insp.allocated}`);
    return {
        vocabIdSpace: 40478,
        totalTokenSteps: totalSteps,
        firstPassHits,
        secondPassHits,
        allocatedRoutes: insp.allocated,
        nonzeroRoutes: insp.nonzero,
        buckets: insp.buckets,
        voluntaryRests: rests,
        elapsedMs,
        tokensPerSec: Math.round((totalSteps * 1000) / Math.max(1, elapsedMs)),
    };
});

// ============================================================================
// 4. Unix Socket --keep-alive Multi-Client Persistence & Snapshot Round-Trip
// ============================================================================
const persistence = await (async () => {
    const dir = mkdtempSync(join(tmpdir(), "aod-net-stream-ka-"));
    const sockPath = join(dir, "stream.sock");
    const srv = spawn(streamBin, ["--keep-alive"], {
        stdio: ["ignore", "pipe", "pipe"],
        env: {...process.env, AOD_NET_MOUNT: `unix-listen:${sockPath}:/net/bus`},
    });
    let srvErr = "";
    srv.stderr.on("data", d => (srvErr += d));
    const exited = new Promise((res, rej) => {
        srv.once("error", rej);
        srv.once("exit", (code, sig) => res({code, sig}));
    });
    const connectUnix = async fn => {
        for (let attempt = 0; attempt < 80; attempt++) {
            try {
                const sock = await new Promise((res, rej) => {
                    const s = net.createConnection(sockPath);
                    s.once("connect", () => res(s));
                    s.once("error", rej);
                });
                const lines = createInterface({input: sock})[Symbol.asyncIterator]();
                const api = {
                    async raw(cmd) {
                        sock.write(cmd + "\n");
                        const {value, done} = await lines.next();
                        assert.ok(!done);
                        return value.trim();
                    },
                    async ok(cmd) {
                        const line = await this.raw(cmd);
                        assert.ok(line.startsWith("OK"), line);
                        const rest = line.slice(2).trim();
                        return rest ? rest.split(" ").map(Number) : [];
                    },
                    end() {
                        sock.end();
                    },
                };
                try {
                    return await fn(api);
                } finally {
                    sock.destroy();
                }
            } catch (err) {
                if (attempt < 79 && (err.code === "ENOENT" || err.code === "ECONNREFUSED")) {
                    await new Promise(r => setTimeout(r, 25));
                    continue;
                }
                throw err;
            }
        }
    };

    try {
        await connectUnix(async c1 => {
            await c1.ok("configure 3 1024 16 homeostatic");
            await c1.ok("teach_contrast 1 9001 9002 8001,8002");
            c1.end();
        });
        const persistedTok = await connectUnix(async c2 => {
            const p = await c2.ok("predict 8001,8002");
            assert.equal(p[0], 9001);
            assert.equal(await c2.raw("quit"), "BYE");
            return p[0];
        });
        const {code, sig} = await exited;
        assert.equal(sig, null);
        assert.equal(code, 0, srvErr);
        return {keepAlivePersistedTok: persistedTok, passed: true};
    } finally {
        if (srv.exitCode === null) srv.kill();
        rmSync(dir, {recursive: true, force: true});
    }
})();

const report = {
    status: "PASS",
    provenanceAndCausalIsolation: provenance,
    homeostasisAndConsolidation: homeostasis,
    gpt1VocabSparseScaling: scaling,
    keepAlivePersistence: persistence,
};

if (reportPath) {
    writeFileSync(reportPath, JSON.stringify(report, null, 2) + "\n");
}
console.log(JSON.stringify(report, null, 2));
