import assert from "node:assert/strict";
import {spawn, spawnSync} from "node:child_process";
import {mkdtempSync, rmSync, writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join, resolve} from "node:path";
import {createInterface} from "node:readline";
import {fileURLToPath} from "node:url";

const [aodcArg, stdlibArg, outputDir] = process.argv.slice(2);
assert.ok(aodcArg && stdlibArg, "usage: node tests/duonic-motors.mjs AODC_BIN STDLIB_DIR [OUTPUT_JSON]");

const aodc = resolve(aodcArg);
const stdlib = resolve(stdlibArg);
const repoRoot = resolve(fileURLToPath(new URL("..", import.meta.url)));
const workDir = mkdtempSync(join(tmpdir(), "aod-net-motors-"));

function runChecked(cmd, args, envExtra = {}) {
    const res = spawnSync(cmd, args, {
        cwd: repoRoot,
        encoding: "utf8",
        env: {...process.env, AOD_STDLIB_DIR: stdlib, ...envExtra},
    });
    assert.equal(
        res.status,
        0,
        `${cmd} ${args.join(" ")} failed (code ${res.status}):\n${res.stderr}\n${res.stdout}`,
    );
    return res.stdout;
}

try {
    const controllers = [
        "motors/bounce_paddle.dec",
        "motors/ballistic_aim.dec",
        "motors/chiral_rotor.dec",
        "motors/blackjack_threshold.dec",
        "motors/maze_navigator.dec",
    ];
    const allDec = [
        "game/net.dec",
        "game/self_play.dec",
        "game/daemon.dec",
        "marie/net.dec",
        "marie/gate.dec",
        "marie/daemon.dec",
        ...controllers,
        "motors/duonic_bus_daemon.dec",
        "motors/duonic_bus_plant.dec",
    ];

    // 1. Canonical format + 6-hook native Dec audit across all 13 .dec files in aod-net
    for (const rel of allDec) {
        runChecked(aodc, ["fmt", "--check", rel]);
        const audit = JSON.parse(runChecked(aodc, ["audit-dec", "--json", rel]));
        assert.equal(audit.status, "PASS", `audit-dec failed on ${rel}`);
        assert.equal(audit.hooks_passed, 6, `expected 6/6 hooks on ${rel}`);
    }

    // 2. 3-mode exact parity (VM, ORC LLJIT -O2, standalone AOT -O2) on all 5 standalone controllers
    const parityResults = {};
    for (const rel of controllers) {
        const stem = rel.split("/").pop().replace(".dec", "");
        const bin = join(workDir, `${stem}.elf`);
        const vmOut = runChecked(aodc, ["run", "--fuel", "20000000", "--stdlib", stdlib, rel]);
        const jitOut = runChecked(aodc, ["jit", "-O2", "--fuel", "20000000", "--stdlib", stdlib, rel]);
        runChecked(aodc, ["build", "-O2", "--stdlib", stdlib, rel, "-o", bin]);
        const aotOut = runChecked(bin, ["--fuel", "20000000"]);
        assert.equal(vmOut, jitOut, `VM vs JIT mismatch on ${rel}`);
        assert.equal(vmOut, aotOut, `VM vs AOT mismatch on ${rel}`);
        parityResults[stem] = vmOut.trim().split("\n");
    }

    // 3. Live 2-process TCP Binary DN01 Duonic Sensor-Motor Bus across VM, JIT -O2, and AOT -O2
    const daemonBin = join(workDir, "duonic_bus_daemon.elf");
    const plantBin = join(workDir, "duonic_bus_plant.elf");
    runChecked(aodc, ["build", "-O2", "--stdlib", stdlib, "motors/duonic_bus_daemon.dec", "-o", daemonBin]);
    runChecked(aodc, ["build", "-O2", "--stdlib", stdlib, "motors/duonic_bus_plant.dec", "-o", plantBin]);

    const tcpRuns = {};
    for (const mode of ["run", "jit", "aot"]) {
        const srvCmd = mode === "aot" ? daemonBin : aodc;
        const srvArgs = mode === "aot"
            ? ["--fuel", "50000000", "--mount", "tcp-listen:127.0.0.1:0:/net/bus", "--mount", "stdio:/dev/addr", "--", "--keep-alive", "--emit-addr"]
            : [
                mode,
                ...(mode === "jit" ? ["-O2"] : []),
                "--fuel", "50000000",
                "--stdlib", stdlib,
                "--mount", "tcp-listen:127.0.0.1:0:/net/bus",
                "--mount", "stdio:/dev/addr",
                "motors/duonic_bus_daemon.dec",
                "--", "--keep-alive", "--emit-addr",
            ];

        const srv = spawn(srvCmd, srvArgs, {cwd: repoRoot, stdio: ["ignore", "pipe", "pipe"]});
        let srvErr = "";
        srv.stderr.on("data", d => srvErr += d);
        const lines = createInterface({input: srv.stdout})[Symbol.asyncIterator]();
        const firstLine = await lines.next();
        assert.ok(!firstLine.done, `duonic_bus_daemon (${mode}) exited before emitting addr: ${srvErr}`);
        const addr = firstLine.value.trim();
        assert.match(addr, /^127\.0\.0\.1:\d+$/);

        // Client 1: 8 closed-loop episodes converging onto slot 3
        const c1 = runChecked(plantBin, ["--fuel", "20000000", "--mount", `tcp:${addr}:/net/bus`]);
        // Client 2 (same retained daemon process!): starts already converged on slot 3 (8/8 hits, 8/8 changed_by_carriage) + halts server
        const c2 = runChecked(plantBin, ["--fuel", "20000000", "--mount", `tcp:${addr}:/net/bus`, "--", "--halt-after"]);
        assert.equal(c2, "3\n8\n8\n0\n", `retained client 2 did not achieve 8/8 slot-3 hits in ${mode}: ${c2}`);

        const exitCode = await new Promise((res, rej) => {
            srv.once("error", rej);
            srv.once("exit", code => res(code));
        });
        assert.equal(exitCode, 0, `duonic_bus_daemon (${mode}) exited ${exitCode}: ${srvErr}`);
        tcpRuns[mode] = {
            client1: c1.trim().split("\n"),
            client2: c2.trim().split("\n"),
        };
    }

    const summary = {
        auditedDecFiles: allDec.length,
        standaloneControllers3ModeParity: parityResults,
        tcpBinaryDn01Bus3Mode: tcpRuns,
        status: "PASS",
    };
    if (outputDir) {
        writeFileSync(resolve(outputDir), JSON.stringify(summary, null, 2) + "\n");
    }
    console.log(JSON.stringify(summary));
} finally {
    rmSync(workDir, {recursive: true, force: true});
}
