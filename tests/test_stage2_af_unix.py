"""Self-hosted stage2 ELF64 isolation, strict_num audit, and live AF_UNIX DN02 tests."""

from fractions import Fraction
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

from aodnet.bus import (
    OperativeBusSession,
    STAGE2_KERNEL_DEC,
    _resolve_aod_dec_root,
    ensure_stage2_kernel_bin,
)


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
        dec_root = _resolve_aod_dec_root()
        stage2_bin = Path(
            os.environ.get("AOD_STAGE2_BIN", str(dec_root / "target" / "stage2" / "aodc_stage2"))
        )
        self.assertTrue(stage2_bin.is_file(), f"missing stage2 compiler at {stage2_bin}")
        with tempfile.TemporaryDirectory(prefix="aod_net_s2_audit_") as tmp:
            fmt_bin = Path(tmp) / "aod_fmt"
            audit_bin = Path(tmp) / "aod_audit"
            subprocess.run(
                [str(stage2_bin), str(dec_root / "tools" / "selfhost" / "aod_fmt.dec"), str(fmt_bin)],
                cwd=dec_root,
                check=True,
            )
            subprocess.run(
                [str(stage2_bin), str(dec_root / "tools" / "selfhost" / "aod_audit.dec"), str(audit_bin)],
                cwd=dec_root,
                check=True,
            )
            fmt_res = subprocess.run(
                [str(fmt_bin), "check", str(STAGE2_KERNEL_DEC)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("aod_fmt: check OK", fmt_res.stdout)
            audit_res = subprocess.run(
                [str(audit_bin), str(STAGE2_KERNEL_DEC), "strict_num"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn('"hooks_passed": 6', audit_res.stdout)
            self.assertIn('"strict_num_only": true', audit_res.stdout)
            self.assertIn('"status": "PASS"', audit_res.stdout)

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
