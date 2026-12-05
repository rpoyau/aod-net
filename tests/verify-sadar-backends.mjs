#!/usr/bin/env node
/**
 * Independent 6-backend verification for:
 *   1. Stage 2 language probes (tuples, destructuring, structured emit, structural ==/!=,
 *      typed (b"": bytes) & untyped (b"") empty-bytes pattern arms, stdlib ShardIntTable + DCE)
 *   2. Original R01 SADAR_Chain_Witness.dec (638 bytes, SHA-256 d75f37c0...)
 *   3. Full single-lineage kernel/sadar_chain_trace.dec (803 bytes, SHA-256 de1a7f35...)
 *
 * Every backend (vm, ir_exec, jit_o2, aot_o2, stage2, stage3) is compiled, executed, and
 * verified independently without short-circuiting so any single-backend divergence reports
 * and fails on its own.
 */
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");
const DEFAULT_DEC_ROOT = path.resolve(REPO_ROOT, "..", "aod-dec");

const aodcBin = path.resolve(process.argv[2] || path.join(DEFAULT_DEC_ROOT, "target", "release", "aodc"));
const stdlibDir = path.resolve(process.argv[3] || path.join(DEFAULT_DEC_ROOT, "stdlib"));
const selfHostSrc = path.resolve(process.argv[4] || path.join(DEFAULT_DEC_ROOT, "self_host", "aodc_self.dec"));

const BACKENDS = ["vm", "ir_exec", "jit_o2", "aot_o2", "stage2", "stage3"];
const FUEL = "150000000";
const MAX_DEPTH = "2048";

const EXPECTED_R01_BYTES = 638;
const EXPECTED_R01_SHA256 = "d75f37c0f4409dd3813714a01dc051ea99b9f3df5e12613062eb81d81b84a6f2";
const EXPECTED_TRACE_BYTES = 803;
const EXPECTED_TRACE_SHA256 = "de1a7f35468d6f65dd36df74d4f9a37ae1209074e084a932e245f41b1ea4887d";

const STAGE2_PROBE_SRC = `use stdlib::aod::net:
    ShardIntTable, empty_shard_int_table, shard_int_add, shard_int_get_or, shard_int_len, shard_int_nonzero_count, shard_int_put
use stdlib::aod::sectors::awareness_mindfulness_eval

struct Wrap:
    tag: bytes
    xs: [[int]]
    flag: bool
    trit: t1

dec make_pair(x: int) -> (int, [int]):
    (x * 3, [x, x + 1, x + 2])

dec classify_typed:
    (b"": bytes) -> int:
        111
    (b"abc": bytes) -> int:
        222
    (_s: bytes) -> int:
        333

dec classify_untyped:
    (b"") -> int:
        444
    (b"xy") -> int:
        555
    (_s: bytes) -> int:
        666

dec classify_pair:
    (b"": bytes, 0: int) -> int:
        10
    (b"": bytes, n: int) -> int:
        20 + n
    (b"hi": bytes, n: int) -> int:
        30 + n
    (_s: bytes, n: int) -> int:
        40 + n

dec make_empty() -> bytes:
    slice_bytes(b"abc", 1, 1)

dec main() -> ():
    let empty_list: [int] = []
    let r1: [int] = [1, 2]
    let r3: [int] = [3]
    let nested: [[int]] = [r1, empty_list, r3]
    let p = make_pair(7)
    let (v, xs) = make_pair(10)
    let (_, ys) = make_pair(4)
    assert xs == [10, 11, 12]
    assert xs != [10, 11, 13]
    assert p == make_pair(7)
    assert p != make_pair(8)
    let w = Wrap(b"ok", nested, true, t1(-1))
    assert w == Wrap(b"ok", [r1, empty_list, r3], true, t1(-1))
    assert w != Wrap(b"no", [r1, empty_list, r3], true, t1(-1))
    let dyn_empty = make_empty()
    let t0 = empty_shard_int_table(0)
    let (new1, t1_tbl) = shard_int_put(t0, 42, 7)
    let (new2, v2, t2_tbl) = shard_int_add(t1_tbl, 42, -7)
    let (new3, v3, t3_tbl) = shard_int_add(t2_tbl, 99, 13)
    emit empty_list
    emit nested
    emit p
    emit v
    emit xs
    emit ys
    emit w
    emit b"raw"
    emit classify_typed(b"")
    emit classify_typed(dyn_empty)
    emit classify_typed(b"abc")
    emit classify_typed(b"other")
    emit classify_untyped(b"")
    emit classify_untyped(dyn_empty)
    emit classify_untyped(b"xy")
    emit classify_untyped(b"z")
    emit classify_pair(dyn_empty, 0)
    emit classify_pair(dyn_empty, 5)
    emit classify_pair(b"hi", 7)
    emit classify_pair(b"no", 9)
    emit [shard_int_len(t3_tbl), shard_int_nonzero_count(t3_tbl), shard_int_get_or(t3_tbl, 42, -1), shard_int_get_or(t3_tbl, 99, -1), v2, v3]
    emit (new1, new2, new3)
`;

const EXPECTED_PROBE_STDOUT = Buffer.from(
  [
    "[]",
    "[[1, 2], [], [3]]",
    "(21, [7, 8, 9])",
    "30",
    "[10, 11, 12]",
    "[4, 5, 6]",
    'Wrap { flag: true, tag: b"ok", trit: t1(-1), xs: [[1, 2], [], [3]] }',
    'b"raw"',
    "111",
    "111",
    "222",
    "333",
    "444",
    "444",
    "555",
    "666",
    "10",
    "25",
    "37",
    "49",
    "[2, 1, 0, 13, 7, 0]",
    "(true, false, true)",
    "",
  ].join("\n"),
  "utf8",
);
const EXPECTED_PROBE_SHA256 = sha256(EXPECTED_PROBE_STDOUT);

function sha256(buf) {
  return crypto.createHash("sha256").update(buf).digest("hex");
}

function runCmd(cmd, args) {
  const res = spawnSync(cmd, args, { maxBuffer: 64 * 1024 * 1024 });
  return {
    ok: res.error == null && res.status === 0,
    status: res.status,
    stdout: res.stdout || Buffer.alloc(0),
    stderr: (res.stderr ? res.stderr.toString("utf8") : "") + (res.error ? String(res.error) : ""),
  };
}

function runBackend(backend, suiteName, srcPath, workDir, stage2Bin, stage3Bin) {
  const prefix = path.join(workDir, `${suiteName}_${backend}`);
  if (backend === "vm") {
    return { ...runCmd(aodcBin, ["run", "--stdlib", stdlibDir, "--fuel", FUEL, "--max-depth", MAX_DEPTH, srcPath]), elfPath: null };
  }
  if (backend === "ir_exec") {
    const irPath = `${prefix}.ir.json`;
    const c = runCmd(aodcBin, ["compile", "--stdlib", stdlibDir, srcPath, "-o", irPath]);
    if (!c.ok) return { ...c, stderr: `compile failed: ${c.stderr}`, elfPath: null };
    return { ...runCmd(aodcBin, ["exec", "--fuel", FUEL, "--max-depth", MAX_DEPTH, irPath]), elfPath: null };
  }
  if (backend === "jit_o2") {
    return { ...runCmd(aodcBin, ["jit", "--stdlib", stdlibDir, "-O", "2", "--fuel", FUEL, "--max-depth", MAX_DEPTH, srcPath]), elfPath: null };
  }
  if (backend === "aot_o2") {
    const elfPath = `${prefix}.elf`;
    const c = runCmd(aodcBin, ["build", "--stdlib", stdlibDir, "-O", "2", srcPath, "-o", elfPath]);
    if (!c.ok) return { ...c, stderr: `build failed: ${c.stderr}`, elfPath: null };
    return { ...runCmd(elfPath, ["--fuel", FUEL, "--max-depth", MAX_DEPTH]), elfPath };
  }
  if (backend === "stage2" || backend === "stage3") {
    const compiler = backend === "stage2" ? stage2Bin : stage3Bin;
    const elfPath = `${prefix}.elf`;
    const c = runCmd(compiler, [srcPath, elfPath, stdlibDir]);
    if (!c.ok) return { ...c, stderr: `${backend} compile failed: ${c.stderr}`, elfPath: null };
    return { ...runCmd(elfPath, []), elfPath };
  }
  throw new Error(`unknown backend: ${backend}`);
}

const workDir = fs.mkdtempSync(path.join(os.tmpdir(), "aod-sadar-6backends-"));
const failures = [];

try {
  // 1. Bootstrap Stage 2 and Stage 3 independently
  const stage2Bin = path.join(workDir, "aodc_stage2");
  const stage3Bin = path.join(workDir, "aodc_stage3");
  const boot = runCmd(aodcBin, ["bootstrap-verify", "--source", selfHostSrc, "--emit-stage2", stage2Bin, "--json"]);
  if (!boot.ok) {
    throw new Error(`bootstrap-verify failed: ${boot.stderr}`);
  }
  const bootDoc = JSON.parse(boot.stdout.toString("utf8").trim());
  const s3Build = runCmd(stage2Bin, [selfHostSrc, stage3Bin]);
  if (!s3Build.ok) {
    throw new Error(`stage2 -> stage3 compile failed: ${s3Build.stderr}`);
  }
  const s2Sha = sha256(fs.readFileSync(stage2Bin));
  const s3Sha = sha256(fs.readFileSync(stage3Bin));
  const fixedPointOk = bootDoc.fixed_point_verified === true && s2Sha === s3Sha;
  console.log(
    JSON.stringify({
      check: "self_host_fixed_point",
      status: fixedPointOk ? "PASS" : "FAIL",
      stage2_bytes: fs.statSync(stage2Bin).size,
      stage2_sha256: s2Sha,
      stage3_sha256: s3Sha,
    }),
  );
  if (!fixedPointOk) {
    failures.push({ suite: "self_host_fixed_point", backend: "stage2_vs_stage3", error: `${s2Sha} != ${s3Sha}` });
  }

  // 2. Prepare all three suites
  const probePath = path.join(workDir, "stage2_probes.dec");
  fs.writeFileSync(probePath, STAGE2_PROBE_SRC, "utf8");

  const r01Dir = path.join(workDir, "r01_work");
  fs.mkdirSync(r01Dir);
  const r01Src = path.join(r01Dir, "SADAR_Chain_Witness.dec");
  fs.copyFileSync(path.join(REPO_ROOT, "tests", "fixtures", "SADAR_Chain_Witness.dec"), r01Src);
  fs.copyFileSync(path.join(REPO_ROOT, "kernel", "unified.dec"), path.join(r01Dir, "unified.dec"));

  const traceSrc = path.join(REPO_ROOT, "kernel", "sadar_chain_trace.dec");

  const suites = [
    {
      name: "stage2_probes",
      src: probePath,
      expectedBytes: EXPECTED_PROBE_STDOUT.length,
      expectedSha256: EXPECTED_PROBE_SHA256,
    },
    {
      name: "r01_sadar_chain_witness",
      src: r01Src,
      expectedBytes: EXPECTED_R01_BYTES,
      expectedSha256: EXPECTED_R01_SHA256,
    },
    {
      name: "full_sadar_chain_trace",
      src: traceSrc,
      expectedBytes: EXPECTED_TRACE_BYTES,
      expectedSha256: EXPECTED_TRACE_SHA256,
    },
  ];

  // 3. Evaluate EVERY (suite, backend) independently — never short-circuit!
  for (const suite of suites) {
    const elfDigests = {};
    for (const backend of BACKENDS) {
      const res = runBackend(backend, suite.name, suite.src, workDir, stage2Bin, stage3Bin);
      const actualSha = res.ok ? sha256(res.stdout) : null;
      const actualBytes = res.ok ? res.stdout.length : 0;
      const matched = res.ok && actualBytes === suite.expectedBytes && actualSha === suite.expectedSha256;
      if (res.elfPath && fs.existsSync(res.elfPath)) {
        elfDigests[backend] = sha256(fs.readFileSync(res.elfPath));
      }
      const record = {
        suite: suite.name,
        backend,
        status: matched ? "PASS" : "FAIL",
        bytes: actualBytes,
        expected_bytes: suite.expectedBytes,
        sha256: actualSha,
        expected_sha256: suite.expectedSha256,
        error: matched
          ? null
          : res.ok
            ? `stdout mismatch: got ${actualBytes} bytes (${actualSha}), expected ${suite.expectedBytes} bytes (${suite.expectedSha256})`
            : res.stderr.trim() || `exit status ${res.status}`,
      };
      console.log(JSON.stringify(record));
      if (!matched) {
        failures.push(record);
      }
    }
    const elfMatch = elfDigests.stage2 != null && elfDigests.stage2 === elfDigests.stage3;
    const elfRec = {
      suite: suite.name,
      backend: "stage2_elf_eq_stage3_elf",
      status: elfMatch ? "PASS" : "FAIL",
      stage2_elf_sha256: elfDigests.stage2 || null,
      stage3_elf_sha256: elfDigests.stage3 || null,
    };
    console.log(JSON.stringify(elfRec));
    if (!elfMatch) {
      failures.push(elfRec);
    }
  }
} finally {
  fs.rmSync(workDir, { recursive: true, force: true });
}

if (failures.length > 0) {
  console.error(`FAILED (${failures.length} independent backend checks failed):`);
  for (const f of failures) {
    console.error("  ", JSON.stringify(f));
  }
  process.exit(1);
}
console.log("ALL 6 BACKENDS x 3 SUITES + STAGE2==STAGE3 ELF CHECKS PASSED INDEPENDENTLY!");
