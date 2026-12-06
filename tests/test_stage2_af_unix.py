"""Self-hosted stage2 ELF64 isolation, strict_num audit, and live AF_UNIX DN02 tests."""

from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

from aodnet.bus import (
    OperativeBusSession,
    REPO_ROOT,
    STAGE2_KERNEL_DEC,
    _resolve_aod_dec_root,
    ensure_stage2_kernel_bin,
)


def _resolve_dec_bin(aod_root: Path) -> Path:
    env_bin = os.environ.get("AOD_DEC_BIN") or os.environ.get("AOD_STAGE2_BIN")
    if env_bin:
        return Path(env_bin)
    return aod_root / "_build" / "bin" / "dec"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Stage2SelfHostTests(unittest.TestCase):
    def test_stage2_kernel_is_static_libc_free_elf64(self):
        kernel_bin = ensure_stage2_kernel_bin()
        proc = subprocess.run(
            ["ldd", str(kernel_bin)],
            capture_output=True,
            text=True,
        )
        combined = (proc.stdout + proc.stderr).lower()
        self.assertTrue(
            "not a dynamic executable" in combined or "statically linked" in combined,
            f"expected static libc-free ELF64, got: {combined}",
        )
        for forbidden in ("libllvm", "libc.so", "libpython", "libgmp"):
            self.assertNotIn(forbidden, combined)

    def test_stage2_kernel_passes_selfhost_fmt_and_strict_num_audit(self):
        aod_root = _resolve_aod_dec_root()
        dec_bin = _resolve_dec_bin(aod_root)
        self.assertTrue(dec_bin.is_file(), f"missing self-hosted dec compiler at {dec_bin}")
        with tempfile.TemporaryDirectory(prefix="aod_net_s2_audit_") as tmp:
            fmt_bin = Path(tmp) / "dec_fmt"
            audit_bin = Path(tmp) / "dec_audit"
            subprocess.run(
                [
                    str(dec_bin),
                    "build",
                    "-I",
                    str(aod_root),
                    str(aod_root / "dec" / "tools" / "dec_fmt.dec"),
                    "-o",
                    str(fmt_bin),
                ],
                cwd=aod_root,
                check=True,
            )
            subprocess.run(
                [
                    str(dec_bin),
                    "build",
                    "-I",
                    str(aod_root),
                    str(aod_root / "dec" / "tools" / "dec_audit.dec"),
                    "-o",
                    str(audit_bin),
                ],
                cwd=aod_root,
                check=True,
            )
            fmt_res = subprocess.run(
                [str(fmt_bin), "check", str(STAGE2_KERNEL_DEC)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("dec_fmt: check OK", fmt_res.stdout)
            audit_res = subprocess.run(
                [str(audit_bin), str(STAGE2_KERNEL_DEC), "strict_num"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn('"hooks_passed": 6', audit_res.stdout)
            self.assertIn('"strict_num_only": true', audit_res.stdout)
            self.assertIn('"status": "PASS"', audit_res.stdout)

    def test_compatibility_manifest_matches_canonical_aod_dec_bootstrap(self):
        aod_root = _resolve_aod_dec_root()
        dec_bin = _resolve_dec_bin(aod_root)
        self.assertTrue(dec_bin.is_file(), f"missing self-hosted dec compiler at {dec_bin}")

        compat = json.loads((REPO_ROOT / "COMPATIBILITY.json").read_text(encoding="utf-8"))
        s2 = compat["stage2_selfhost_num"]
        seed_manifest = json.loads(
            (aod_root / "dec" / "BOOTSTRAP_SEED.json").read_text(encoding="utf-8")
        )

        self.assertEqual(s2["status"], "PASS")
        self.assertEqual(s2["aod_repository"], "https://github.com/rpoyau/aod")
        self.assertEqual(len(s2["aod_commit"]), 40)
        self.assertEqual(s2["bootstrap_manifest"], "dec/BOOTSTRAP_SEED.json")

        if (aod_root / ".git").exists():
            head_proc = subprocess.run(
                ["git", "-C", str(aod_root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(s2["aod_commit"], head_proc.stdout.strip())
            tree_proc = subprocess.run(
                ["git", "-C", str(aod_root), "rev-parse", "HEAD^{tree}"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(s2["aod_tree"], tree_proc.stdout.strip())

        for key in (
            "origin_repository",
            "origin_branch",
            "origin_commit",
            "seed_source_path",
            "seed_source_sha256",
            "seed_elf64_name",
            "seed_elf64_bytes",
            "seed_elf64_sha256",
        ):
            self.assertEqual(s2["bootstrap_seed"][key], seed_manifest[key])
        self.assertEqual(len(seed_manifest["origin_commit"]), 40)
        self.assertEqual(len(seed_manifest["seed_elf64_sha256"]), 64)

        compiler_src = aod_root / s2["compiler_source"]
        compiler_sha = _sha256_file(compiler_src)
        self.assertEqual(len(compiler_sha), 64)
        self.assertEqual(s2["compiler_source_sha256"], compiler_sha)

        dec_bin_sha = _sha256_file(dec_bin)
        self.assertEqual(len(dec_bin_sha), 64)
        self.assertTrue(s2["fixed_point_verified"])
        self.assertEqual(s2["stage2_sha256"], dec_bin_sha)
        self.assertEqual(s2["stage3_sha256"], dec_bin_sha)
        self.assertEqual(s2["stage2_bytes"], dec_bin.stat().st_size)

        kernel_sha = _sha256_file(STAGE2_KERNEL_DEC)
        self.assertEqual(len(kernel_sha), 64)
        self.assertEqual(s2["dn02_kernel_sha256"], kernel_sha)

        kernel_bin = ensure_stage2_kernel_bin()
        self.assertEqual(s2["dn02_kernel_elf64_bytes"], kernel_bin.stat().st_size)
        self.assertEqual(s2["dn02_kernel_elf64_sha256"], _sha256_file(kernel_bin))

    def test_stage2_kernel_af_unix_framed_dn02_session(self):
        kernel_bin = ensure_stage2_kernel_bin()
        with tempfile.TemporaryDirectory(prefix="aod_net_unix_") as tmp:
            sock_path = Path(tmp) / "dn02.sock"
            srv = subprocess.Popen(
                [str(kernel_bin), str(sock_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                for _ in range(100):
                    if sock_path.exists():
                        break
                    time.sleep(0.02)
                self.assertTrue(sock_path.exists(), "AF_UNIX socket was not created by stage2 kernel")
                with OperativeBusSession(unix_path=sock_path) as bus:
                    init_reply = bus.init_net(motor_count=3, c3_cap=3, win_len=4, max_relations=32)
                    self.assertTrue(init_reply["status_ok"])
                    self.assertEqual(init_reply["cut"], 0)

                    step1 = bus.step(
                        pulses=[(2, 1, 3, 2, 4, Fraction(1, 2))],
                        admissible=[True, True, False],
                    )
                    self.assertTrue(step1["status_ok"])
                    self.assertEqual(step1["cut"], 0)
                    self.assertIn(step1["selected_motor"], (0, 1))

                    shut = bus.shutdown_server()
                    self.assertTrue(shut["status_ok"])
                    self.assertEqual(shut["cut"], 1)
                rc = srv.wait(timeout=5)
                self.assertEqual(rc, 0)
            finally:
                if srv.poll() is None:
                    srv.kill()
                    srv.wait()


if __name__ == "__main__":
    unittest.main()
