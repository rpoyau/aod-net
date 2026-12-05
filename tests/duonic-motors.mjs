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
const workDir = mkdtempSync(join(tmpdir(), "aod-net-plants-"));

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
    const plants = [
        "plants/bounce.dec",
        "plants/ballistic.dec",
        "plants/chiral_rotor.dec",
        "plants/threshold.dec",
        "plants/maze.dec",
        "lcx/transfer.dec",
        "lcx/phrase_smoke.dec",
        "boards/smoke_watch.dec",
        "boards/chess_fide.dec",
        "game/routed_smoke.dec",
        "lcx/stream_smoke.dec",
        "kernel/unified_smoke.dec",
        "kernel/sadar_chain_trace.dec",
    ];
    const allDec = [
        "kernel/daemon.dec",
        "kernel/unified.dec",
        "kernel/unified_daemon.dec",
        "lcx/cortex.dec",
        "lcx/phrase.dec",
        "lcx/daemon.dec",
        "lcx/stream.dec",
        "lcx/stream_daemon.dec",
        "boards/frame.dec",
        "boards/motor.dec",
        "chess_phases.dec",
        "session.dec",
        "game/board.dec",
        "game/net.dec",
        "game/routed.dec",
        "game/self_play.dec",
        "game/daemon.dec",
        "marie/net.dec",
        "marie/gate.dec",
        "marie/daemon.dec",
        ...plants,
        "plants/bus_multi_plant.dec",
    ];

    // 1. Canonical format + 6-hook native Dec audit across all .dec files in aod-net
    for (const rel of allDec) {
        runChecked(aodc, ["fmt", "--check", rel]);
        const audit = JSON.parse(runChecked(aodc, ["audit-dec", "--stdlib", stdlib, "--json", rel]));
        assert.equal(audit.status, "PASS", `audit-dec failed on ${rel}`);
        assert.equal(audit.hooks_passed, 6, `expected 6/6 hooks on ${rel}`);
    }

    // 2. 4-mode exact parity (VM, serialized IR compile+exec, ORC LLJIT -O2, standalone AOT -O2) on all standalone programs
    const parityResults = {};
    for (const rel of plants) {
        const stem = rel.split("/").pop().replace(".dec", "");
        const bin = join(workDir, `${stem}.elf`);
        const irFile = join(workDir, `${stem}.ir.json`);
        const vmOut = runChecked(aodc, ["run", "--fuel", "150000000", "--stdlib", stdlib, rel]);
        runChecked(aodc, ["compile", "--stdlib", stdlib, rel, "-o", irFile]);
        const irOut = runChecked(aodc, ["exec", "--fuel", "150000000", irFile]);
        const jitOut = runChecked(aodc, ["jit", "-O2", "--fuel", "150000000", "--stdlib", stdlib, rel]);
        runChecked(aodc, ["build", "-O2", "--stdlib", stdlib, rel, "-o", bin]);
        const aotOut = runChecked(bin, ["--fuel", "150000000"]);
        assert.equal(vmOut, irOut, `VM vs serialized IR mismatch on ${rel}`);
        assert.equal(vmOut, jitOut, `VM vs JIT mismatch on ${rel}`);
        assert.equal(vmOut, aotOut, `VM vs AOT mismatch on ${rel}`);
        parityResults[stem] = vmOut.trim().split("\n");
    }

    // 2b. Native compiled JIT -O2 == AOT -O2 exact parity on full Gate 7 + 4200-fold chess_phases.dec
    {
        const cpBin = join(workDir, "chess_phases.elf");
        const cpJit = runChecked(aodc, ["jit", "-O2", "--fuel", "150000000", "--stdlib", stdlib, "chess_phases.dec"]);
        runChecked(aodc, ["build", "-O2", "--stdlib", stdlib, "chess_phases.dec", "-o", cpBin]);
        const cpAot = runChecked(cpBin, ["--fuel", "150000000"]);
        assert.equal(cpJit, cpAot, "JIT vs AOT mismatch on chess_phases.dec");
        parityResults.chess_phases = cpAot.trim().split("\n");
    }

    // 3. Live 2-process TCP Binary DN02 Universal Kernel Daemon serving multiple distinct plants
    //    (Ballistic Aim + Corridor Maze) on the SAME unmodified kernel/daemon.dec binary!
    const daemonBin = join(workDir, "kernel_daemon.elf");
    const multiPlantBin = join(workDir, "bus_multi_plant.elf");
    runChecked(aodc, ["build", "-O2", "--stdlib", stdlib, "kernel/daemon.dec", "-o", daemonBin]);
    runChecked(aodc, ["build", "-O2", "--stdlib", stdlib, "plants/bus_multi_plant.dec", "-o", multiPlantBin]);

    const tcpRuns = {};
    for (const mode of ["run", "jit", "aot"]) {
        const srvCmd = mode === "aot" ? daemonBin : aodc;
        const srvArgs = mode === "aot"
            ? ["--fuel", "200000000", "--mount", "tcp-listen:127.0.0.1:0:/net/bus", "--mount", "stdio:/dev/addr", "--", "--announce-addr"]
            : [
                mode,
                ...(mode === "jit" ? ["-O2"] : []),
                "--fuel", "200000000",
                "--stdlib", stdlib,
                "--mount", "tcp-listen:127.0.0.1:0:/net/bus",
                "--mount", "stdio:/dev/addr",
                "kernel/daemon.dec",
                "--", "--announce-addr",
            ];

        const srv = spawn(srvCmd, srvArgs, {cwd: repoRoot, stdio: ["ignore", "pipe", "pipe"]});
        let srvErr = "";
        srv.stderr.on("data", d => srvErr += d);
        const lines = createInterface({input: srv.stdout})[Symbol.asyncIterator]();
        const firstLine = await lines.next();
        assert.ok(!firstLine.done, `kernel/daemon.dec (${mode}) exited before emitting addr: ${srvErr}`);
        const addr = firstLine.value.trim();
        assert.match(addr, /^127\.0\.0\.1:\d+$/, `unexpected addr line: ${firstLine.value}`);

        // Session 1: runs Ballistic (9/9 late hits) + Maze (7/7 optimal exits) over TCP DN02
        const c1 = runChecked(multiPlantBin, ["--fuel", "50000000", "--mount", `tcp:${addr}:/net/bus`]);
        // Session 2: runs again against the same daemon and sends clean DN02 shutdown
        const c2 = runChecked(multiPlantBin, ["--fuel", "50000000", "--mount", `tcp:${addr}:/net/bus`, "--", "--shutdown"]);
        assert.equal(c1, c2, `multi-plant TCP output mismatch in ${mode}`);
        assert.ok(c1.startsWith("9\n7\n"), `expected 9 ballistic hits and 7 maze exits, got:\n${c1}`);

        const exitCode = await new Promise((res, rej) => {
            srv.once("error", rej);
            srv.once("exit", code => res(code));
        });
        assert.equal(exitCode, 0, `kernel/daemon.dec (${mode}) exited ${exitCode}: ${srvErr}`);
        tcpRuns[mode] = {
            session1: c1.trim().split("\n"),
            session2: c2.trim().split("\n"),
        };
    }

    const summary = {
        auditedDecFiles: allDec.length,
        notSelfPlants3ModeParity: parityResults,
        universalKernelTcpDn02Bus3Mode: tcpRuns,
        status: "PASS",
    };
    if (outputDir) {
        writeFileSync(resolve(outputDir), JSON.stringify(summary, null, 2) + "\n");
    }
    console.log(JSON.stringify(summary));
} finally {
    rmSync(workDir, {recursive: true, force: true});
}
