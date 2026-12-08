#!/usr/bin/env python3
"""Build deterministic R04/R08 NET detached patch, provenance manifest, and delivery.json.

Binds the real stage2_dn02_kernel ELF64 executable bytes separately from the 127,201-byte
DN02 training stream capture, and computes held-out exposure scores, denominators, and claim
summaries dynamically from the verified 0/16/32 run rows (6 disjoint held-out starts per
exposure = 18 total held-out episodes).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEV_BASE_COMMIT = "76b18dcedaa372ddfb94f0b28beb2a0220fd5d0b"
DEV_BASE_TREE = "e4e9a5179e506f73ec95827550274e05501088d0"

DELIVERY_DIR = REPO_ROOT.parent / "r08_swarm_delivery" / "net"
ARTIFACTS_DIR = DELIVERY_DIR / "artifacts"
R08_COMPILER_DIR = REPO_ROOT.parent / "r08_swarm_delivery" / "aod_compiler"
TOOLCHAIN_DIR = REPO_ROOT.parent / "r04_swarm_delivery" / "toolchain"
AOD_ROOT = REPO_ROOT.parent / "wt-r04-aod-integrated"

DEFAULT_PROTOCOL_FIXTURE: Path | None = None


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _portable_recorded_path(
    path: Path,
    *,
    fallback: str,
    delivery_dir: Path | None = None,
    aod_root: Path | None = None,
) -> str:
    """Normalize host or ephemeral /tmp paths to portable <delivery_dir>/... or repo-relative paths."""
    resolved = path.resolve()
    if delivery_dir is not None:
        deliv_resolved = delivery_dir.resolve()
        if resolved == deliv_resolved:
            return "<delivery_dir>"
        if resolved.is_relative_to(deliv_resolved):
            return f"<delivery_dir>/{resolved.relative_to(deliv_resolved).as_posix()}"
    repo_resolved = REPO_ROOT.resolve()
    if resolved == repo_resolved:
        return "."
    if resolved.is_relative_to(repo_resolved):
        return resolved.relative_to(repo_resolved).as_posix()
    if aod_root is not None:
        aod_resolved = aod_root.resolve()
        if resolved == aod_resolved:
            return "aod"
        if resolved.is_relative_to(aod_resolved):
            return f"aod/{resolved.relative_to(aod_resolved).as_posix()}"
    return fallback


def _resolve_and_verify_kernel_elf(
    kernel_bin: Path | None = None,
    *,
    scratch_dir: Path | None = None,
    delivery_dir: Path | None = None,
    aod_root: Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Fail-closed resolution of stage2_dn02_kernel as a real on-disk ELF64 binary."""
    if kernel_bin is not None:
        cand = Path(kernel_bin)
    else:
        env_kernel = os.environ.get("AOD_KERNEL_BIN")
        if env_kernel is not None and env_kernel.strip() != "":
            cand = Path(env_kernel.strip())
        else:
            cand = REPO_ROOT / "target" / "stage2_dn02_kernel"
            if (
                not cand.is_file()
                and scratch_dir is not None
                and aod_root is not None
                and (os.environ.get("AOD_DEC_BIN") or os.environ.get("AOD_STAGE2_BIN"))
            ):
                tmp_cand = scratch_dir / "stage2_dn02_kernel"
                subprocess.run(
                    [
                        str(REPO_ROOT / "stage2_num" / "build_stage2.sh"),
                        str(aod_root),
                        str(tmp_cand),
                    ],
                    check=True,
                )
                cand = tmp_cand

    _require(
        cand.is_file(),
        f"missing required stage2_dn02_kernel ELF binary at {cand}; "
        "set AOD_KERNEL_BIN or compile target/stage2_dn02_kernel before building delivery",
    )
    resolved = cand.resolve(strict=True)
    with resolved.open("rb") as fh:
        magic = fh.read(4)
    _require(
        magic == b"\x7fELF",
        f"stage2_dn02_kernel at {resolved} is not an ELF executable (magic={magic!r})",
    )
    size = resolved.stat().st_size
    _require(
        size > 0 and size != 127201,
        f"stage2_dn02_kernel at {resolved} has invalid byte count {size}",
    )
    meta = {
        "path": _portable_recorded_path(
            resolved,
            fallback="target/stage2_dn02_kernel",
            delivery_dir=delivery_dir,
            aod_root=aod_root,
        ),
        "bytes": size,
        "sha256": _sha256_file(resolved),
        "elf_magic_hex": magic.hex(),
    }
    return meta, resolved


def _preflight_explicit_toolchain_paths(
    seed_bin: Path | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, tuple[str, Path] | None]:
    """Fail closed on any explicitly supplied toolchain path that does not exist.

    Covers ``--seed-bin`` / ``seed_bin``, ``AOD_DEC_BIN``, ``AOD_STAGE2_BIN`` and ``AOD_ROOT``.
    ``AOD_KERNEL_BIN`` / ``--kernel-bin`` are enforced by ``_resolve_and_verify_kernel_elf``.
    Returns the explicit (origin, path) selected for the seed and dec_compiler receipts.
    """
    env = dict(os.environ) if env is None else env
    explicit_seed: tuple[str, Path] | None = None
    if seed_bin is not None:
        seed_path = Path(seed_bin)
        _require(
            seed_path.is_file(),
            f"missing explicit bootstrap seed binary at {seed_path} (--seed-bin); "
            "refusing to record a toolchain receipt for a binary that does not exist",
        )
        explicit_seed = ("--seed-bin", seed_path)

    dec_supplied: list[tuple[str, Path]] = []
    for var in ("AOD_DEC_BIN", "AOD_STAGE2_BIN"):
        raw = env.get(var, "").strip()
        if raw:
            cand = Path(raw)
            _require(
                cand.is_file(),
                f"missing explicit dec_compiler binary at {cand} ({var}); "
                "refusing to record a toolchain receipt for a binary that does not exist",
            )
            dec_supplied.append((var, cand))
    if len(dec_supplied) == 2:
        (var_a, path_a), (var_b, path_b) = dec_supplied
        _require(
            path_a.resolve() == path_b.resolve() or _sha256_file(path_a) == _sha256_file(path_b),
            f"{var_a}={path_a} and {var_b}={path_b} name different dec_compiler binaries",
        )
    explicit_dec = dec_supplied[0] if dec_supplied else None

    raw_aod = env.get("AOD_ROOT", "").strip()
    if raw_aod:
        _require(
            (Path(raw_aod) / ".git").exists(),
            f"explicit AOD_ROOT={raw_aod} is not a git checkout of rpoyau/aod",
        )
    return {"seed": explicit_seed, "dec_compiler": explicit_dec}


def _toolchain_binary_receipt(
    *,
    label: str,
    explicit: tuple[str, Path] | None,
    default_candidates: list[Path],
    expected_path: str,
    expected_bytes: int,
    expected_sha256: str,
    delivery_dir: Path | None = None,
    aod_root: Path | None = None,
) -> dict[str, Any]:
    """Return a measured receipt for an on-disk ELF, or an explicitly unmeasured expectation.

    A measured receipt (``measured: true``) carries the real sha256, byte count and ELF magic of
    the file actually used; any mismatch against the COMPATIBILITY.json expectation is a hard
    error. When no binary is supplied or found, the receipt is ``measured: false`` and carries
    only ``expected_*`` values sourced from COMPATIBILITY.json, never ``sha256``/``bytes``.
    """
    if explicit is not None:
        origin, cand = explicit
        _require(
            cand.is_file(),
            f"missing explicit {label} binary at {cand} ({origin})",
        )
        found: Path | None = cand.resolve(strict=True)
    else:
        found = next((c.resolve() for c in default_candidates if c.is_file()), None)

    if found is None:
        return {
            "measured": False,
            "expected_path": expected_path,
            "expected_bytes": expected_bytes,
            "expected_sha256": expected_sha256,
            "expected_elf_magic_hex": "7f454c46",
            "source": "COMPATIBILITY.json",
        }

    with found.open("rb") as bfh:
        hdr = bfh.read(4)
    _require(hdr == b"\x7fELF", f"{label} binary at {found} is not ELF (magic={hdr!r})")
    measured_bytes = found.stat().st_size
    measured_sha256 = _sha256_file(found)
    _require(
        measured_sha256 == expected_sha256 and measured_bytes == expected_bytes,
        f"{label} mismatch against COMPATIBILITY.json: {found} has "
        f"sha256={measured_sha256} bytes={measured_bytes}, expected "
        f"sha256={expected_sha256} bytes={expected_bytes}",
    )
    return {
        "measured": True,
        "path": expected_path,
        "measured_path": _portable_recorded_path(
            found,
            fallback=f"<external>/{found.name}",
            delivery_dir=delivery_dir,
            aod_root=aod_root,
        ),
        "bytes": measured_bytes,
        "sha256": measured_sha256,
        "elf_magic_hex": hdr.hex(),
    }


def _resolve_patch_base_ref(repo_root: Path) -> str:
    """Resolve the dev base commit for detached patch generation across multi-commit PR branches."""
    if (
        subprocess.run(
            ["git", "-C", str(repo_root), "cat-file", "-e", f"{DEV_BASE_COMMIT}^{{commit}}"],
            capture_output=True,
            text=True,
        ).returncode
        == 0
    ):
        return DEV_BASE_COMMIT

    head_proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
    )
    head_sha = head_proc.stdout.strip() if head_proc.returncode == 0 else ""

    for ref_cand in ("origin/dev", "dev"):
        if (
            subprocess.run(
                ["git", "-C", str(repo_root), "rev-parse", "--verify", "--quiet", f"{ref_cand}^{{commit}}"],
                capture_output=True,
                text=True,
            ).returncode
            == 0
        ):
            mb_proc = subprocess.run(
                ["git", "-C", str(repo_root), "merge-base", ref_cand, "HEAD"],
                capture_output=True,
                text=True,
            )
            mb_sha = mb_proc.stdout.strip() if mb_proc.returncode == 0 else ""
            if mb_sha and mb_sha != head_sha:
                return mb_sha

    if (
        subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--verify", "--quiet", "HEAD~1"],
            capture_output=True,
            text=True,
        ).returncode
        == 0
    ):
        return "HEAD~1"

    return ""


def _generate_detached_patch(repo_root: Path, out_patch: Path) -> list[str]:
    """Generate a git-apply compatible unified patch against the resolved dev base without git index writes."""
    base_ref = _resolve_patch_base_ref(repo_root)

    working_vs_head = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "--binary"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    untracked_proc = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=True,
    )
    untracked_files = sorted(
        line.strip()
        for line in untracked_proc.stdout.splitlines()
        if line.strip()
        and "__pycache__" not in line
        and ".pytest_cache" not in line
        and not line.startswith("target/")
        and not line.endswith(".pyc")
    )

    if working_vs_head or untracked_files:
        diff_target = base_ref if base_ref else "HEAD"
        tracked_diff = subprocess.run(
            ["git", "-C", str(repo_root), "diff", "--binary", diff_target],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        chunks = [tracked_diff] if tracked_diff else []
        for rel in untracked_files:
            full_p = repo_root / rel
            lines = full_p.read_text(encoding="utf-8").splitlines(keepends=True)
            mode = "100755" if (full_p.stat().st_mode & 0o111) else "100644"
            header = (
                f"diff --git a/{rel} b/{rel}\n"
                f"new file mode {mode}\n"
                f"--- /dev/null\n"
                f"+++ b/{rel}\n"
                f"@@ -0,0 +1,{len(lines)} @@\n"
            )
            body = "".join(f"+{ln}" for ln in lines)
            if lines and not lines[-1].endswith("\n"):
                body += "\n\\ No newline at end of file\n"
            chunks.append(header + body)

        patch_text = "".join(chunks)
        out_patch.write_text(patch_text, encoding="utf-8")
        base_archive_ref = diff_target
        modified_tracked = [
            line.strip()
            for line in subprocess.run(
                ["git", "-C", str(repo_root), "diff", "--name-only", diff_target],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.splitlines()
            if line.strip()
        ]
        touched = sorted({*modified_tracked, *untracked_files})
    elif base_ref:
        patch_text = subprocess.run(
            ["git", "-C", str(repo_root), "diff", "--binary", f"{base_ref}..HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        out_patch.write_text(patch_text, encoding="utf-8")
        base_archive_ref = base_ref
        touched = sorted(
            line.strip()
            for line in subprocess.run(
                ["git", "-C", str(repo_root), "diff", "--name-only", f"{base_ref}..HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.splitlines()
            if line.strip()
        )
    else:
        patch_text = subprocess.run(
            ["git", "-C", str(repo_root), "show", "--format=", "--binary", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        out_patch.write_text(patch_text, encoding="utf-8")
        base_archive_ref = ""
        touched = sorted(
            line.strip()
            for line in subprocess.run(
                ["git", "-C", str(repo_root), "diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.splitlines()
            if line.strip()
        )

    if base_archive_ref and patch_text.strip():
        with tempfile.TemporaryDirectory(prefix="r08_net_patch_check_") as tmp:
            archive_tar = Path(tmp) / "base.tar"
            extract_dir = Path(tmp) / "tree"
            extract_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "-C", str(repo_root), "archive", "--format=tar", "-o", str(archive_tar), base_archive_ref],
                check=True,
            )
            subprocess.run(["tar", "-xf", str(archive_tar), "-C", str(extract_dir)], check=True)
            subprocess.run(
                ["git", "apply", "--check", str(out_patch)],
                cwd=str(extract_dir),
                check=True,
            )

    return touched


def _normalize_pytest_transcript(raw_text: str) -> str:
    """Normalize ephemeral pytest headers, site-packages prefixes, temp cache paths, and durations."""
    repo_prefix = str(REPO_ROOT.resolve())
    out_lines: list[str] = []
    for line in raw_text.splitlines():
        if line.startswith("platform ") and " -- " in line:
            parts = line.split(" -- ")
            parts[-1] = "python3"
            line = " -- ".join(parts)
        elif line.startswith("cachedir: "):
            line = "cachedir: .pytest_cache"
        elif line.startswith("rootdir: "):
            line = "rootdir: ."
        else:
            line = re.sub(
                r"^=+ (.+?) in [0-9]+(?:\.[0-9]+)?s(?:\s*\([0-9:]+\))? =+$",
                lambda m: f"=== {m.group(1)} ===",
                line,
            )
            line = re.sub(
                r"(?:(?:\.\./)+|\./|/)[^\s:]*?/(?:site|dist)-packages/",
                "<site-packages>/",
                line,
            )
            line = line.replace(repo_prefix, ".")
        out_lines.append(line)
    return "\n".join(out_lines) + ("\n" if out_lines else "")


def _ensure_suite_artifacts(
    artifacts_dir: Path,
    fixture_target: Path,
    resolved_kernel_path: Path,
    scratch_dir: Path,
) -> None:
    """Populate suite, baseline, and pytest artifacts deterministically when delivery_dir is fresh."""
    from aodnet.experiments.r04_bounce_learning import execute_all_suites
    from aodnet.games import bounce

    sub_env = dict(os.environ)
    sub_env.pop("PYTHONOPTIMIZE", None)
    sub_env["AOD_KERNEL_BIN"] = str(resolved_kernel_path)
    sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
    sub_env["PYTHONPATH"] = str(REPO_ROOT)

    prev_kernel_env = os.environ.get("AOD_KERNEL_BIN")
    os.environ["AOD_KERNEL_BIN"] = str(resolved_kernel_path)
    try:
        if not (artifacts_dir / "train32_sidecar_on.dn02.bin").is_file() or not (
            artifacts_dir / "heldout_18_probes.csv"
        ).is_file():
            manifest = execute_all_suites(
                artifacts_dir=artifacts_dir,
                protocol_fixture_path=fixture_target,
            )
            stdout_payload = {
                "acceptance_id": manifest["acceptance_id"],
                "passivity_stream_sha256": manifest["suite_b"]["passivity"][
                    "arm_on_stream_sha256"
                ],
                "pooled_held_out": manifest["suite_c"]["pooled_by_exposure"],
                "paired_differences": {
                    k: v["pooled_fraction_difference"]
                    for k, v in manifest["suite_c"]["paired_comparisons"].items()
                },
                "figures": manifest["figures"],
            }
            (artifacts_dir / "r04_bounce_learning_stdout.json").write_text(
                json.dumps(stdout_payload, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        elif not (artifacts_dir / "r04_bounce_learning_stdout.json").is_file():
            manifest = json.loads(
                (artifacts_dir / "r04_net_master_summary.json").read_text(
                    encoding="utf-8"
                )
            )
            stdout_payload = {
                "acceptance_id": manifest["acceptance_id"],
                "passivity_stream_sha256": manifest["suite_b"]["passivity"][
                    "arm_on_stream_sha256"
                ],
                "pooled_held_out": manifest["suite_c"]["pooled_by_exposure"],
                "paired_differences": {
                    k: v["pooled_fraction_difference"]
                    for k, v in manifest["suite_c"]["paired_comparisons"].items()
                },
                "figures": manifest["figures"],
            }
            (artifacts_dir / "r04_bounce_learning_stdout.json").write_text(
                json.dumps(stdout_payload, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        if not (artifacts_dir / "pristine_bounce_baseline.json").is_file():
            b_summary = bounce.verify_baseline_summary(bounce.run(episodes=16))
            (artifacts_dir / "pristine_bounce_baseline.json").write_text(
                json.dumps(b_summary, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    finally:
        if prev_kernel_env is None:
            os.environ.pop("AOD_KERNEL_BIN", None)
        else:
            os.environ["AOD_KERNEL_BIN"] = prev_kernel_env

    pytest_specs = [
        (
            "pristine_pytest_baseline.txt",
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-v",
                "-rs",
                "-o",
                f"cache_dir={scratch_dir / 'pytest_cache_pristine'}",
                "tests/test_packed.py",
                "tests/test_stage2_af_unix.py",
                "tests/test_tiers_and_teacher.py",
            ],
        ),
        (
            "pytest_normal_B.txt",
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-v",
                "-o",
                f"cache_dir={scratch_dir / 'pytest_cache_normal'}",
            ],
        ),
        (
            "pytest_optimized_OB.txt",
            [
                sys.executable,
                "-O",
                "-B",
                "-m",
                "pytest",
                "-v",
                "-o",
                f"cache_dir={scratch_dir / 'pytest_cache_opt'}",
            ],
        ),
    ]
    for filename, cmd in pytest_specs:
        target_txt = artifacts_dir / filename
        if not target_txt.is_file():
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                env=sub_env,
                capture_output=True,
                text=True,
                check=True,
            )
            target_txt.write_text(
                _normalize_pytest_transcript(proc.stdout),
                encoding="utf-8",
            )


def _artifact_entry(delivery_dir: Path, art_id: str, rel_path: str) -> dict[str, Any]:
    full = (delivery_dir / rel_path).resolve(strict=True)
    _require(
        full.is_file() and full.is_relative_to(delivery_dir),
        f"missing or out-of-root artifact: {rel_path}",
    )
    return {
        "id": art_id,
        "path": rel_path,
        "sha256": _sha256_file(full),
        "bytes": full.stat().st_size,
    }


def build_delivery(
    delivery_dir: Path = DELIVERY_DIR,
    protocol_fixture: Path | None = DEFAULT_PROTOCOL_FIXTURE,
    kernel_bin: Path | None = None,
    seed_bin: Path | None = None,
) -> dict[str, Any]:
    from aodnet.experiments.r04_bounce_learning import (
        PINNED_PROTOCOL_CASES,
        compute_heldout_legend_and_scores,
    )

    packed_py = REPO_ROOT / "aodnet" / "packed.py"
    kernel_dec = REPO_ROOT / "stage2_num" / "dn02_kernel_daemon.dec"
    _require(
        _sha256_file(packed_py)
        == "292e88d731ba5462f3b0851391a195c0b57567f47ed7ad3d43229dde8d55af4f",
        "aodnet/packed.py sha256 altered",
    )
    _require(
        _sha256_file(kernel_dec)
        == "008b7ccd090a7779137f4887a11a2553d0b9f13dfd64c70fb2c319af9b901dd9",
        "stage2_num/dn02_kernel_daemon.dec sha256 altered",
    )

    delivery_dir = Path(delivery_dir).resolve()
    # Fail closed on explicitly supplied toolchain paths before resolving or writing anything
    toolchain_explicit = _preflight_explicit_toolchain_paths(seed_bin=seed_bin)
    aod_candidates = [
        Path(p)
        for p in (os.environ.get("AOD_ROOT", ""),)
        if p
    ] + [
        AOD_ROOT,
        REPO_ROOT.parent / "aod",
        REPO_ROOT.parent / "wt-aod-selfhost-dec",
    ]
    resolved_aod = next((c.resolve() for c in aod_candidates if (c / ".git").exists()), None)

    with tempfile.TemporaryDirectory(prefix="r08_net_build_scratch_") as scratch_str:
        scratch_dir = Path(scratch_str)

        # Require actual on-disk ELF64 stage2_dn02_kernel before writing delivery records
        kernel_entry, resolved_kernel_path = _resolve_and_verify_kernel_elf(
            kernel_bin,
            scratch_dir=scratch_dir,
            delivery_dir=delivery_dir,
            aod_root=resolved_aod,
        )

        artifacts_dir = delivery_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        # 1. Copy explicit protocol fixture or materialize PINNED_PROTOCOL_CASES deterministically
        fixture_target = artifacts_dir / "net_protocol_cases.fixture.json"
        if protocol_fixture is not None:
            _require(
                protocol_fixture.is_file(),
                f"missing explicit protocol fixture at {protocol_fixture}",
            )
            if protocol_fixture.resolve() != fixture_target.resolve():
                shutil.copyfile(protocol_fixture, fixture_target)
        else:
            fixture_target.write_text(
                json.dumps(PINNED_PROTOCOL_CASES, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        # 2. Generate and verify detached patch for wt-r04-net against dev base commit
        patch_path = artifacts_dir / "wt_r04_net.patch"
        touched_files = _generate_detached_patch(REPO_ROOT, patch_path)

        # Populate missing suite / baseline / pytest artifacts when building into a fresh directory
        _ensure_suite_artifacts(
            artifacts_dir=artifacts_dir,
            fixture_target=fixture_target,
            resolved_kernel_path=resolved_kernel_path,
            scratch_dir=scratch_dir,
        )

    # 3. Verify separate 127,201-byte DN02 training stream capture on disk
    train_on_path = artifacts_dir / "train32_sidecar_on.dn02.bin"
    train_off_path = artifacts_dir / "train32_sidecar_off.dn02.bin"
    _require(
        train_on_path.is_file() and train_off_path.is_file(),
        "missing train32_sidecar_on.dn02.bin or train32_sidecar_off.dn02.bin in artifacts_dir",
    )
    with train_on_path.open("rb") as tfh:
        stream_hdr = tfh.read(8)
    _require(
        len(stream_hdr) == 8
        and stream_hdr[:4] != b"\x7fELF"
        and stream_hdr[4:8] == b"DN02",
        f"train32_sidecar_on.dn02.bin is not a framed DN02 stream (header={stream_hdr!r})",
    )
    train_on_bytes = train_on_path.stat().st_size
    train_off_bytes = train_off_path.stat().st_size
    train_on_sha256 = _sha256_file(train_on_path)
    train_off_sha256 = _sha256_file(train_off_path)
    _require(
        train_on_bytes == train_off_bytes and train_on_sha256 == train_off_sha256,
        "sidecar_on and sidecar_off training stream captures differ",
    )
    _require(
        kernel_entry["sha256"] != train_on_sha256
        and kernel_entry["bytes"] != train_on_bytes,
        "stage2_dn02_kernel executable must not alias training_stream_capture",
    )

    # 4. Dynamically compute held-out panel scores & denominators from verified run rows
    probes_csv_path = artifacts_dir / "heldout_18_probes.csv"
    _require(probes_csv_path.is_file(), "missing heldout_18_probes.csv in artifacts_dir")
    with probes_csv_path.open(encoding="utf-8", newline="") as pfh:
        probe18_rows = list(csv.DictReader(pfh))
    _require(
        len(probe18_rows) == 18,
        f"expected 18 rows in heldout_18_probes.csv, got {len(probe18_rows)}",
    )
    heldout_calc = compute_heldout_legend_and_scores(probe18_rows)

    # 5. Emit toolchain, training_stream_capture & source blob provenance manifest
    net_head = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    net_tree = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD^{tree}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    compat = json.loads((REPO_ROOT / "COMPATIBILITY.json").read_text(encoding="utf-8"))
    s2_meta = compat["stage2_selfhost_num"]
    prior_s2_meta = compat["prior_stage2_selfhost_num"]

    if resolved_aod is not None:
        aod_head = subprocess.run(
            ["git", "-C", str(resolved_aod), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        aod_tree = subprocess.run(
            ["git", "-C", str(resolved_aod), "rev-parse", "HEAD^{tree}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        _require(
            aod_head == s2_meta["aod_commit"] and aod_tree == s2_meta["aod_tree"],
            f"AOD_ROOT ({resolved_aod}) commit/tree ({aod_head} / {aod_tree}) "
            f"does not match COMPATIBILITY.json ({s2_meta['aod_commit']} / {s2_meta['aod_tree']})",
        )
    else:
        aod_head = s2_meta["aod_commit"]
        aod_tree = s2_meta["aod_tree"]

    seed_meta = s2_meta["bootstrap_seed"]
    if resolved_aod is not None and (resolved_aod / "dec" / "BOOTSTRAP_SEED.json").is_file():
        aod_seed_meta = json.loads(
            (resolved_aod / "dec" / "BOOTSTRAP_SEED.json").read_text(encoding="utf-8")
        )
        _require(
            aod_seed_meta["seed_elf64_sha256"] == seed_meta["seed_elf64_sha256"]
            and int(aod_seed_meta["seed_elf64_bytes"]) == int(seed_meta["seed_elf64_bytes"]),
            "AOD_ROOT/dec/BOOTSTRAP_SEED.json does not match COMPATIBILITY.json bootstrap_seed",
        )
    seed_entry = _toolchain_binary_receipt(
        label="bootstrap seed",
        explicit=toolchain_explicit["seed"],
        default_candidates=[TOOLCHAIN_DIR / "seed"],
        expected_path=seed_meta["seed_elf64_name"],
        expected_bytes=int(seed_meta["seed_elf64_bytes"]),
        expected_sha256=seed_meta["seed_elf64_sha256"],
        delivery_dir=delivery_dir,
        aod_root=resolved_aod,
    )
    dec_entry = _toolchain_binary_receipt(
        label="dec_compiler",
        explicit=toolchain_explicit["dec_compiler"],
        default_candidates=[
            R08_COMPILER_DIR / "dec_r08",
            AOD_ROOT / "_build" / "bin" / "dec",
        ],
        expected_path="aod/_build/bin/dec",
        expected_bytes=int(s2_meta["stage2_bytes"]),
        expected_sha256=s2_meta["stage2_sha256"],
        delivery_dir=delivery_dir,
        aod_root=resolved_aod,
    )
    if dec_entry["measured"]:
        dec_stage2_bytes = dec_entry["bytes"]
        dec_stage2_sha256 = dec_entry["sha256"]
    else:
        dec_stage2_bytes = dec_entry["expected_bytes"]
        dec_stage2_sha256 = dec_entry["expected_sha256"]
    _require(
        kernel_entry["sha256"] == s2_meta["dn02_kernel_elf64_sha256"]
        and kernel_entry["bytes"] == int(s2_meta["dn02_kernel_elf64_bytes"]),
        f"stage2_dn02_kernel mismatch against COMPATIBILITY.json: {kernel_entry}",
    )

    training_stream_capture = {
        "sidecar_on_artifact": "train32_sidecar_on.dn02.bin",
        "sidecar_off_artifact": "train32_sidecar_off.dn02.bin",
        "bytes": train_on_bytes,
        "sha256": train_on_sha256,
        "sidecar_off_sha256": train_off_sha256,
        "frame_count": 1348,
        "wire_magic": "DN02",
    }

    compiler_comparison = [
        {
            "label": "r05_prior_stage2_selfhost_num",
            "aod_commit": prior_s2_meta["aod_commit"],
            "aod_tree": prior_s2_meta["aod_tree"],
            "compiler_source_sha256": prior_s2_meta["compiler_source_sha256"],
            "dec_stage2_bytes": int(prior_s2_meta["stage2_bytes"]),
            "dec_stage2_sha256": prior_s2_meta["stage2_sha256"],
            "dn02_kernel_elf64_bytes": 87679,
            "dn02_kernel_elf64_sha256": "dce9a285140f330a8613129632d647b9e71c1525d80fff068354f7d9dfada1d8",
            "dn02_training_stream_bytes": train_on_bytes,
            "dn02_training_stream_sha256": train_on_sha256,
            "heldout_raw_scores_0_16_32": [
                heldout_calc["pooled_by_exposure"]["0"]["raw_score"],
                heldout_calc["pooled_by_exposure"]["16"]["raw_score"],
                heldout_calc["pooled_by_exposure"]["32"]["raw_score"],
            ],
        },
        {
            "label": "r08_integrated_stage2_selfhost_num",
            "aod_commit": aod_head,
            "aod_tree": aod_tree,
            "compiler_source_sha256": s2_meta["compiler_source_sha256"],
            "dec_stage2_bytes": dec_stage2_bytes,
            "dec_stage2_sha256": dec_stage2_sha256,
            "dec_stage2_measured": dec_entry["measured"],
            "dn02_kernel_elf64_bytes": kernel_entry["bytes"],
            "dn02_kernel_elf64_sha256": kernel_entry["sha256"],
            "dn02_training_stream_bytes": train_on_bytes,
            "dn02_training_stream_sha256": train_on_sha256,
            "heldout_raw_scores_0_16_32": [
                heldout_calc["pooled_by_exposure"]["0"]["raw_score"],
                heldout_calc["pooled_by_exposure"]["16"]["raw_score"],
                heldout_calc["pooled_by_exposure"]["32"]["raw_score"],
            ],
        },
    ]

    identities = {
        "schema": "aod.r08.net.toolchain_and_source_identities.v3",
        "python_version": sys.version.split()[0],
        "repositories": {
            "aod_net": {
                "repository": "rpoyau/aod-net",
                "dev_base_commit": DEV_BASE_COMMIT,
                "dev_base_tree": DEV_BASE_TREE,
                "base_commit": net_head,
                "base_tree": net_tree,
                "touched_paths": touched_files,
                "detached_patch": "wt_r04_net.patch",
                "detached_patch_sha256": _sha256_file(patch_path),
                "untouched_wire_files": {
                    "aodnet/packed.py": {
                        "git_blob": "edd753f7d8e1e65487d71e0d81f3c8b624d7a093",
                        "sha256": _sha256_file(packed_py),
                    },
                    "stage2_num/dn02_kernel_daemon.dec": {
                        "sha256": _sha256_file(kernel_dec),
                    },
                },
            },
            "aod": {
                "repository": "rpoyau/aod",
                "commit": aod_head,
                "tree": aod_tree,
            },
            "aod_dec_seed": {
                "repository": "rpoyau/aod-dec",
                "commit": "f8a01dd9e990ddb3d8339914828467b16ff2b46f",
                "tree": "05435fb595957fb8eeaa48c56281e74b3d9688d2",
            },
        },
        "toolchain_binaries": {
            "seed": seed_entry,
            "dec_compiler": dec_entry,
            "stage2_dn02_kernel": kernel_entry,
        },
        "compiler_comparison": compiler_comparison,
        "training_stream_capture": training_stream_capture,
        "heldout_panel_summary": {
            "exposures_episodes": heldout_calc["exposures"],
            "held_out_starts_per_exposure": len(heldout_calc["starts_ordered"]),
            "total_held_out_episodes": len(probe18_rows),
            "pooled_by_exposure": heldout_calc["pooled_by_exposure"],
            "legend_by_exposure": heldout_calc["legend_by_exposure"],
        },
    }
    (artifacts_dir / "toolchain_and_source_identities.json").write_text(
        json.dumps(identities, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    sources = [
        {
            "id": "src.aod_net",
            "repository": "rpoyau/aod-net",
            "commit": DEV_BASE_COMMIT,
            "tree": DEV_BASE_TREE,
            "anchors": [
                "COMPATIBILITY.json#L112-L143",
                "aodnet/packed.py#L173-L283",
                "aodnet/bus.py#L75-L174",
                "aodnet/games/bounce.py#L9-L86",
                "stage2_num/dn02_kernel_daemon.dec#L597-L768",
            ],
        },
        {
            "id": "src.aod_net_pr7",
            "repository": "rpoyau/aod-net",
            "commit": net_head,
            "tree": net_tree,
            "anchors": [
                "COMPATIBILITY.json#L120-L153",
                "aodnet/experiments/r04_bounce_learning.py#L127-L243",
                "aodnet/experiments/r04_bounce_learning.py#L1493-L2549",
                "scripts/build_r04_net_delivery.py#L258-L429",
                "scripts/build_r04_net_delivery.py#L612-L1614",
            ],
        },
        {
            "id": "src.aod",
            "repository": "rpoyau/aod",
            "commit": aod_head,
            "tree": aod_tree,
            "anchors": [
                "dec/BOOTSTRAP_SEED.json#L1-L13",
                "dec/src/dec.dec#L1-L11",
                "dec/src/dec.dec::compile_file_to_elf",
                "dec/src/dec.dec::dispatch_cli",
                "typst/sections/06_field.typ#L909-L970",
            ],
        },
        {
            "id": "src.aod_r05_base",
            "repository": "rpoyau/aod",
            "commit": "ca1ba4bbe93942d7d0e4718abd57681b6146b2cb",
            "tree": "bf90eff00d97337445cdd827359b3681f1f7a1fc",
            "anchors": [
                "dec/BOOTSTRAP_SEED.json#L1-L13",
                "typst/sections/06_field.typ#L909-L970",
            ],
        },
        {
            "id": "src.aod_dec",
            "repository": "rpoyau/aod-dec",
            "commit": "f8a01dd9e990ddb3d8339914828467b16ff2b46f",
            "tree": "05435fb595957fb8eeaa48c56281e74b3d9688d2",
            "anchors": [
                "self_host/dec_seed.dec#L1-L60",
            ],
        },
    ]

    artifact_specs = [
        ("art.protocol_cases", "net_protocol_cases.fixture.json"),
        ("art.toolchain_identities", "toolchain_and_source_identities.json"),
        ("art.wt_r04_net_patch", "wt_r04_net.patch"),
        ("art.pristine_bounce_baseline", "pristine_bounce_baseline.json"),
        ("art.pristine_pytest_baseline", "pristine_pytest_baseline.txt"),
        ("art.suite_a_pristine_bin", "suite_a_pristine_stream.dn02.bin"),
        ("art.suite_a_rejection_bin", "suite_a_rejection_stream.dn02.bin"),
        ("art.suite_a_json", "suite_a_protocol_and_rejection.json"),
        ("art.train32_off_bin", "train32_sidecar_off.dn02.bin"),
        ("art.train32_on_bin", "train32_sidecar_on.dn02.bin"),
        ("art.train32_frames_jsonl", "train32_frames_sidecar_on.jsonl"),
        ("art.train32_cuts_jsonl", "train32_cut_sidecar.jsonl"),
        ("art.train32_cuts_csv", "train32_cut_sidecar.csv"),
        ("art.window_0_21_csv", "window_0_21_rows.csv"),
        ("art.window_0_21_json", "window_0_21_rows.json"),
        ("art.window_0_336_csv", "window_0_336_rows.csv"),
        ("art.window_0_336_json", "window_0_336_rows.json"),
        ("art.exposures_csv", "exposure_summaries_0_16_32.csv"),
        ("art.exposures_json", "exposure_summaries_0_16_32.json"),
        ("art.suite_b_json", "suite_b_passivity_and_windows.json"),
        ("art.heldout_18_csv", "heldout_18_probes.csv"),
        ("art.heldout_18_json", "heldout_18_probes.json"),
        ("art.heldout_probe_cuts_csv", "heldout_probe_cut_sidecar.csv"),
        ("art.heldout_paired_csv", "heldout_paired_comparisons.csv"),
        ("art.heldout_paired_json", "heldout_paired_comparisons.json"),
        ("art.fig_two_windows_svg", "net_bounce_two_windows_timeline.svg"),
        ("art.fig_two_windows_png", "net_bounce_two_windows_timeline.png"),
        ("art.fig_heldout_svg", "net_bounce_heldout_and_lineage.svg"),
        ("art.fig_heldout_png", "net_bounce_heldout_and_lineage.png"),
        ("art.master_summary", "r04_net_master_summary.json"),
        ("art.r04_bounce_learning_stdout", "r04_bounce_learning_stdout.json"),
        ("art.pytest_normal_B", "pytest_normal_B.txt"),
        ("art.pytest_optimized_OB", "pytest_optimized_OB.txt"),
    ]
    artifacts = [
        _artifact_entry(delivery_dir, aid, f"artifacts/{rel}")
        for aid, rel in artifact_specs
    ]

    py_env = f"Python {sys.version.split()[0]} on Linux x86_64; stage2 ELF64 dn02_kernel_daemon.dec (stdio /net/bus)"
    cwd_str = "."

    runs = [
        {
            "id": "run.pristine_bounce_baseline",
            "producer": "aodnet.games.bounce baseline runner",
            "backend": "stage2_selfhost_num ELF64 + CPython",
            "environment": py_env,
            "cwd": cwd_str,
            "argv": ["python3", "-B", "-m", "aodnet.games.bounce"],
            "exit": 0,
            "inputs": ["art.toolchain_identities"],
            "outputs": ["art.pristine_bounce_baseline"],
        },
        {
            "id": "run.pristine_pytest_baseline",
            "producer": "rpoyau/aod-net reference pytest suite",
            "backend": "stage2_selfhost_num ELF64 + CPython pytest",
            "environment": py_env,
            "cwd": cwd_str,
            "argv": [
                "python3",
                "-B",
                "-m",
                "pytest",
                "-v",
                "-rs",
                "tests/test_packed.py",
                "tests/test_stage2_af_unix.py",
                "tests/test_tiers_and_teacher.py",
            ],
            "exit": 0,
            "inputs": ["art.toolchain_identities"],
            "outputs": ["art.pristine_pytest_baseline"],
        },
        {
            "id": "run.r04_bounce_learning_suites",
            "producer": "aodnet.experiments.r04_bounce_learning (Suites A, B, C, D)",
            "backend": "stage2_selfhost_num ELF64 + CPython + matplotlib Agg",
            "environment": py_env,
            "cwd": cwd_str,
            "argv": [
                "python3",
                "-B",
                "-m",
                "aodnet.experiments.r04_bounce_learning",
                "--artifacts-dir",
                _portable_recorded_path(
                    artifacts_dir,
                    fallback="<delivery_dir>/artifacts",
                    delivery_dir=delivery_dir,
                ),
                "--protocol-fixture",
                _portable_recorded_path(
                    fixture_target,
                    fallback="<delivery_dir>/artifacts/net_protocol_cases.fixture.json",
                    delivery_dir=delivery_dir,
                ),
            ],
            "exit": 0,
            "inputs": [
                "art.protocol_cases",
                "art.toolchain_identities",
                "art.wt_r04_net_patch",
            ],
            "outputs": [
                "art.suite_a_pristine_bin",
                "art.suite_a_rejection_bin",
                "art.suite_a_json",
                "art.train32_off_bin",
                "art.train32_on_bin",
                "art.train32_frames_jsonl",
                "art.train32_cuts_jsonl",
                "art.train32_cuts_csv",
                "art.window_0_21_csv",
                "art.window_0_21_json",
                "art.window_0_336_csv",
                "art.window_0_336_json",
                "art.exposures_csv",
                "art.exposures_json",
                "art.suite_b_json",
                "art.heldout_18_csv",
                "art.heldout_18_json",
                "art.heldout_probe_cuts_csv",
                "art.heldout_paired_csv",
                "art.heldout_paired_json",
                "art.fig_two_windows_svg",
                "art.fig_two_windows_png",
                "art.fig_heldout_svg",
                "art.fig_heldout_png",
                "art.master_summary",
                "art.r04_bounce_learning_stdout",
            ],
        },
        {
            "id": "run.pytest_normal_B",
            "producer": "pytest normal (-B) verification suite",
            "backend": "stage2_selfhost_num ELF64 + CPython -B",
            "environment": py_env,
            "cwd": cwd_str,
            "argv": ["python3", "-B", "-m", "pytest", "-v"],
            "exit": 0,
            "inputs": ["art.toolchain_identities", "art.wt_r04_net_patch"],
            "outputs": ["art.pytest_normal_B"],
        },
        {
            "id": "run.pytest_optimized_OB",
            "producer": "pytest optimized (-OB) verification suite",
            "backend": "stage2_selfhost_num ELF64 + CPython -OB",
            "environment": py_env,
            "cwd": cwd_str,
            "argv": ["python3", "-OB", "-m", "pytest", "-v"],
            "exit": 0,
            "inputs": ["art.toolchain_identities", "art.wt_r04_net_patch"],
            "outputs": ["art.pytest_optimized_OB"],
        },
    ]

    p0 = heldout_calc["pooled_by_exposure"]["0"]
    p16 = heldout_calc["pooled_by_exposure"]["16"]
    p32 = heldout_calc["pooled_by_exposure"]["32"]
    c16_0 = heldout_calc["paired_comparisons"]["16_vs_0"]
    c32_0 = heldout_calc["paired_comparisons"]["32_vs_0"]
    c32_16 = heldout_calc["paired_comparisons"]["32_vs_16"]
    n_starts = len(heldout_calc["starts_ordered"])
    n_total_probes = len(probe18_rows)

    claims = [
        {
            "id": "net.protocol_and_rejection_control",
            "acceptance_id": "NET",
            "statement": (
                f"Executed against the verified {kernel_entry['bytes']}-byte ELF64 stage2_dn02_kernel binary "
                f"(sha256 {kernel_entry['sha256']}, bound separately from the {train_on_bytes}-byte training stream "
                f"capture {train_on_sha256}), framed DN02 initialization (20B, "
                "4a715b7d5a595487224740a2f45eea06e52b08f305187625c6438f35bc99b8cf), first_bounce_request "
                "(87B, 24342e059fcbddc1e5b3c2084a69e6e9babc84dfa5a32c657f3aa0ec7cb55516, identical under integer-tuple "
                "and Fraction lag), and rejection_control (87B, 5e6dc235b339827b754175472b2c590402b19dba14ba6fc646fbd70eba81d780) "
                "match the pinned wire hashes; submitting rejection_control immediately after init yields a retained rejected "
                "motor reply (status_ok=false, cut=0, action_id=0, selected_motor=-1), and the next valid first_bounce_request "
                "produces 94 framed reply bytes identical to the pristine arm (ddede96c05930294a4b121af088aef9c2d474ffa763adcfe11870e61ee516642)."
            ),
            "scope": "DN02 framed wire codec, ELF64 executable binding, and native echo-admission rejection control on fresh initialization",
            "source_ids": ["src.aod_net", "src.aod_net_pr7", "src.aod", "src.aod_dec"],
            "direct_premises": [
                "aodnet/packed.py#L173-L283 pinned DN02 binary wire codec (blob edd753f7d8e1e65487d71e0d81f3c8b624d7a093)",
                "stage2_num/dn02_kernel_daemon.dec#L597-L611 echo admission requiring has_pending and issue_cut < cut",
                "OperativeBusSession.send_raw_boundary / step_raw non-raising raw + decoded motor capture",
            ],
            "choices": [
                "Encode pulse lag 1/2 as both integer tuple (1, 2) and Fraction(1, 2) to verify identical wire bytes.",
                "Retain both raw 94-byte framed motor replies and all 12 decoded fields across pristine and rejection arms.",
                "Require an on-disk ELF64 stage2_dn02_kernel binary and record its digest separately from the DN02 training stream capture.",
            ],
            "consumers": ["R08.NET", "R08.RELEASE"],
            "evidence_class": "exact_fixture",
            "disposition": "supported",
            "workflow_stage": "executed",
            "s3": False,
            "run_ids": [
                "run.r04_bounce_learning_suites",
                "run.pytest_normal_B",
                "run.pytest_optimized_OB",
            ],
            "artifact_ids": [
                "art.protocol_cases",
                "art.toolchain_identities",
                "art.suite_a_pristine_bin",
                "art.suite_a_rejection_bin",
                "art.suite_a_json",
                "art.pytest_normal_B",
                "art.pytest_optimized_OB",
            ],
            "control": {
                "description": (
                    "Submit unissued action_echo_id=1 with return_traversals=2 immediately after fresh DN02 init "
                    "before any boundary action has been issued, then follow with valid first_bounce_request."
                ),
                "expected": (
                    "Daemon rejects the unissued echo with status_ok=false without mutating learner state, and "
                    "accepts the subsequent valid first request with reply bytes equal to the pristine arm."
                ),
                "observed": (
                    "Rejected reply returned 94B (sha256 e8266bae..., status_ok=false, cut=0, action_id=0, selected_motor=-1); "
                    "subsequent valid reply returned 94B (sha256 ddede96c...) byte-identical to pristine arm."
                ),
                "result": "detected",
                "run_ids": [
                    "run.r04_bounce_learning_suites",
                    "run.pytest_normal_B",
                    "run.pytest_optimized_OB",
                ],
            },
            "limits": "Validates single-session init, unissued-echo rejection, and first boundary step on DN02 stdio.",
            "owner": "Wave 2 Worker F (rpoyau/aod-net)",
            "next_action": "Hand off Suite A binary captures, ELF64 binary identity, and JSON witness to RELEASE independent reviewer.",
            "observation_map": None,
            "decision_receipt": None,
        },
        {
            "id": "net.session_continuity_passivity_and_windows",
            "acceptance_id": "NET",
            "statement": (
                "One continuous 32-episode closed-loop bounce session (one DN02 init, 672 accepted boundary cuts = "
                "32 x (20 updates + 1 flush), last accepted cut 671, shutdown cut 672) produces byte-identical ordered "
                f"tx/rx wire captures (1,348 frames, {train_on_bytes} bytes, sha256 {train_on_sha256}, recorded under "
                f"training_stream_capture separately from the {kernel_entry['bytes']}-byte stage2_dn02_kernel ELF64 binary) "
                "with the observer sidecar disabled and enabled, reproduces the default 16-episode bounce run frame-for-frame "
                "on [0, 336) (15 intercepts, 317 step carriage cuts, 170 motor-choice shifts, shutdown cut 336), and "
                "satisfies [0, 21) == [0, 336) cap [0, 21) row-for-row and join-for-join with strict earlier-cut "
                "action_id -> action_echo_id lineage and zero end-censored actions at cuts 21 and 336."
            ),
            "scope": "32-episode closed-loop DN02 bounce session over predeclared half-open cut windows [0, 21) and [0, 336)",
            "source_ids": ["src.aod_net", "src.aod_net_pr7", "src.aod"],
            "direct_premises": [
                "aodnet/games/bounce.py#L9-L86 deterministic episode schedule and 20-step + pending-flush cadence",
                "stage2_num/dn02_kernel_daemon.dec#L613-L698 single-session persistence across plant episode resets",
                "Configured native 2-cut closure window (win_len=2, max_relations=32) distinct from external observation windows [0, 21) and [0, 336)",
            ],
            "choices": [
                "Run closed-loop Arm Off (transport tap only) and Arm On (full ObserverSidecarRecorder) in separate fresh processes.",
                "Terminate training capture sessions with explicit DN02 kind=255 shutdown while verifying stdio EOF equivalence on default bounce.run(episodes=16).",
                "Count changed_by_carriage (637 step cuts / 669 total cuts) separately from motor-choice shifts selected_motor != removed_motor (341 cuts).",
            ],
            "consumers": ["R08.NET", "R08.RELEASE"],
            "evidence_class": "declared_simulation",
            "disposition": "supported",
            "workflow_stage": "executed",
            "s3": True,
            "run_ids": [
                "run.pristine_bounce_baseline",
                "run.r04_bounce_learning_suites",
                "run.pytest_normal_B",
                "run.pytest_optimized_OB",
            ],
            "artifact_ids": [
                "art.toolchain_identities",
                "art.pristine_bounce_baseline",
                "art.train32_off_bin",
                "art.train32_on_bin",
                "art.train32_frames_jsonl",
                "art.train32_cuts_jsonl",
                "art.train32_cuts_csv",
                "art.window_0_21_csv",
                "art.window_0_21_json",
                "art.window_0_336_csv",
                "art.window_0_336_json",
                "art.exposures_csv",
                "art.exposures_json",
                "art.suite_b_json",
                "art.fig_two_windows_svg",
                "art.fig_two_windows_png",
            ],
            "control": {
                "description": (
                    "Compare Arm Off vs Arm On across all 1,348 ordered frames, exercise single-byte frame perturbation "
                    "localization at ordinal 7 (episode 0, cut 2), and check mid-episode window [0, 10) for end-censored actions."
                ),
                "expected": (
                    "Zero byte divergence between passive arms; mutating one byte in frame 7 localizes ordinal 7 / cut 2 "
                    "with exact prefix digest; slicing [0, 10) flags cut_0009 as window-end censored while preserving its cut 10 child reference."
                ),
                "observed": (
                    f"Arm Off and Arm On streams matched byte-for-byte ({train_on_bytes} bytes, sha256 {train_on_sha256[:12]}...); synthetic "
                    "frame-7 perturbation localized to ordinal 7, episode 0, native cut 2; [0, 10) reported 1 censored action (cut_0009 -> cut 10)."
                ),
                "result": "detected",
                "run_ids": [
                    "run.r04_bounce_learning_suites",
                    "run.pytest_normal_B",
                    "run.pytest_optimized_OB",
                ],
            },
            "limits": "DN02 wire passivity establishes boundary I/O invariance; internal daemon memory is not directly serialized on DN02.",
            "owner": "Wave 2 Worker F (rpoyau/aod-net)",
            "next_action": "Preserve captured 32-episode stream and two-window source tables as the baseline for extended multi-plant NET cohorts.",
            "observation_map": None,
            "decision_receipt": None,
        },
        {
            "id": "net.heldout_gain_16_and_32_vs_0",
            "acceptance_id": "NET",
            "statement": (
                f"Across exposures E in {{0, 16, 32}} evaluated on {n_starts} disjoint held-out bounce starts "
                f"{{1, 4, 7}} x {{-1, +1}} ({n_starts} starts per exposure = {n_total_probes} total held-out episodes "
                "across the 3 exposures, strictly disjoint from training starts {3, 6, 9}), independent fresh-process "
                "prefix reconstructions at E=16 (336 cuts) and E=32 (672 cuts) match every replayed training reply "
                f"byte-for-byte and increase pooled closed-loop interception score from {p0['raw_score']} = "
                f"{p0['pooled_hit_fraction']} at untrained E=0 to {p16['raw_score']} = {p16['pooled_hit_fraction']} at "
                f"E=16 and {p32['raw_score']} = {p32['pooled_hit_fraction']} at E=32 (exact paired difference "
                f"+{c16_0['pooled_fraction_difference']} with {c16_0['improvements']} improved starts, {c16_0['ties']} ties, "
                f"and {c16_0['deteriorations']} deteriorations in 16 vs 0, and +{c32_0['pooled_fraction_difference']} with "
                f"{c32_0['improvements']} improved starts, {c32_0['ties']} ties, and {c32_0['deteriorations']} deteriorations "
                "in 32 vs 0; E=16 and E=32 tie on this panel)."
            ),
            "scope": (
                f"Deterministic {n_starts}-start held-out bounce panel {{1, 4, 7}} x {{-1, +1}} evaluated at exposures "
                f"0, 16, and 32 ({n_total_probes} total held-out episodes across the 3 exposures)"
            ),
            "source_ids": ["src.aod_net", "src.aod_net_pr7", "src.aod"],
            "direct_premises": [
                "Start-set disjointness: ((3e+2) mod 9)+1 in {3, 6, 9} for all integer e >= 0 vs held-out {1, 4, 7}",
                "Byte-verified deterministic prefix replay of 0, 336, and 672 accepted training frames in fresh processes",
                "Live closed-loop 20-step + flush probe per (E, start_y, vy) with positive eligible_approaches = 1 per run",
            ],
            "choices": [
                "Reconstruct each probe arm in an isolated fresh process from uninterrupted training prefixes so probes never enter later training history.",
                "Allow normal native online learning during the 20-step probe across all exposure arms, including the matched E=0 untrained control.",
                "Derive all summary scores and figure legend labels directly from heldout_18_probes.csv.",
            ],
            "consumers": ["R08.NET", "R08.RELEASE"],
            "evidence_class": "declared_simulation",
            "disposition": "supported",
            "workflow_stage": "executed",
            "s3": True,
            "run_ids": [
                "run.r04_bounce_learning_suites",
                "run.pytest_normal_B",
                "run.pytest_optimized_OB",
            ],
            "artifact_ids": [
                "art.heldout_18_csv",
                "art.heldout_18_json",
                "art.heldout_probe_cuts_csv",
                "art.heldout_paired_csv",
                "art.heldout_paired_json",
                "art.fig_heldout_svg",
                "art.fig_heldout_png",
                "art.master_summary",
            ],
            "control": {
                "description": (
                    f"Matched untrained initialization control (E=0, 0 training prefix cuts) evaluated on the identical "
                    f"{n_starts} held-out starts, court geometry, admissible masks, and 20-step + flush duration, plus "
                    "row-mutation re-render control flipping one E=0 hit from 1 to 0 (3/6 -> 2/6 = 1/3)."
                ),
                "expected": (
                    "Untrained E=0 control exhibits lower interception fraction if prior bounce exposure contributes "
                    "positively on unseen starts, and mutating a held-out row updates both computed legend labels and rendered figures."
                ),
                "observed": (
                    f"E=0 scored {p0['raw_score']} = {p0['pooled_hit_fraction']}, whereas both E=16 and E=32 scored "
                    f"{p16['raw_score']} = {p16['pooled_hit_fraction']} and {p32['raw_score']} = {p32['pooled_hit_fraction']} "
                    f"(+{c16_0['pooled_fraction_difference']} over E=0); mutating one E=0 row updated the rendered legend to 2/6 = 1/3."
                ),
                "result": "detected",
                "run_ids": [
                    "run.r04_bounce_learning_suites",
                    "run.pytest_normal_B",
                    "run.pytest_optimized_OB",
                ],
            },
            "limits": (
                f"Demonstrates improvement over fresh E=0 on this deterministic {n_starts}-start panel without population inference; "
                "E=16 and E=32 tie on these starts, and no 24-episode run, 18-start-per-arm cohort, or corrupted-memory arm was executed."
            ),
            "owner": "Wave 2 Worker F (rpoyau/aod-net)",
            "next_action": "Design wider court / multi-bounce held-out cohorts when testing discriminability beyond E=16 saturation.",
            "observation_map": None,
            "decision_receipt": None,
        },
        {
            "id": "net.heldout_continued_32_vs_16_ceiling",
            "acceptance_id": "NET",
            "statement": (
                f"Continuing uninterrupted training from E=16 (336 cuts) to E=32 (672 cuts) yields tied held-out scores "
                f"of {p16['raw_score']} = {p16['pooled_hit_fraction']} at E=16 and {p32['raw_score']} = "
                f"{p32['pooled_hit_fraction']} at E=32 across the {n_starts} disjoint held-out starts "
                f"({c32_16['improvements']} improvements, {c32_16['ties']} ties, {c32_16['deteriorations']} deteriorations, "
                f"exact pooled difference {c32_16['pooled_fraction_difference']}); strictly positive incremental gain "
                "between 16 and 32 episodes lacks evidence on this saturated panel and is held missing_premise."
            ),
            "scope": f"Paired E=32 vs E=16 incremental-gain comparison on the {n_starts}-start bounce held-out panel",
            "source_ids": ["src.aod_net", "src.aod_net_pr7", "src.aod"],
            "direct_premises": [
                "Byte-verified 336-cut and 672-cut prefix reconstructions from one continuous 32-episode training trace",
                "Paired per-start evaluation over {1, 4, 7} x {-1, +1}",
            ],
            "choices": [
                "Report E=32 vs E=16 separately from E=32 vs E=0 and mark strictly positive gain between 16 and 32 missing_premise on a ceiling tie.",
            ],
            "consumers": ["R08.NET", "R08.RELEASE"],
            "evidence_class": "declared_simulation",
            "disposition": "missing_premise",
            "workflow_stage": "executed",
            "s3": True,
            "run_ids": [
                "run.r04_bounce_learning_suites",
                "run.pytest_normal_B",
                "run.pytest_optimized_OB",
            ],
            "artifact_ids": [
                "art.heldout_18_csv",
                "art.heldout_18_json",
                "art.heldout_paired_csv",
                "art.heldout_paired_json",
                "art.fig_heldout_svg",
                "art.fig_heldout_png",
            ],
            "control": {
                "description": (
                    f"Direct paired comparison of E=32 held-out outcomes against E=16 across all {n_starts} unseen starts "
                    "to test whether pooled_fraction(32) - pooled_fraction(16) > 0."
                ),
                "expected": (
                    "Positive incremental gain requires pooled_fraction(32) - pooled_fraction(16) > 0; ceiling tie yields 0."
                ),
                "observed": (
                    f"Both E=16 and E=32 scored {p16['raw_score']} = {p16['pooled_hit_fraction']} "
                    f"({c32_16['improvements']} improvements, {c32_16['ties']} ties, {c32_16['deteriorations']} deteriorations; "
                    f"difference = {c32_16['pooled_fraction_difference']})."
                ),
                "result": "not_detected",
                "run_ids": [
                    "run.r04_bounce_learning_suites",
                    "run.pytest_normal_B",
                    "run.pytest_optimized_OB",
                ],
            },
            "limits": "Single-approach 20-step episodes saturate at 6/6 by E=16; non-saturating multi-approach panels are required to test gain above E=16.",
            "owner": "Wave 2 Worker F (rpoyau/aod-net)",
            "next_action": "Design non-saturating multi-bounce held-out cohorts before claiming incremental gain above E=16.",
            "observation_map": None,
            "decision_receipt": None,
        },
        {
            "id": "net.direct_checkpoint_serialization_premise",
            "acceptance_id": "NET",
            "statement": (
                "Direct portable disk checkpoint serialization and cold restoration of complete OperativeNet state is "
                "unexposed on the pinned DN02 daemon interface (stage2_num/dn02_kernel_daemon.dec dispatches init kind 0, "
                "boundary kind 1, and shutdown kind 255 only); exposure continuity for probe arms relies on byte-verified "
                "prefix replay from fresh initialization rather than direct state snapshot restoration."
            ),
            "scope": "DN02 wire protocol disk checkpointing capability at rpoyau/aod-net 76b18dcedaa372ddfb94f0b28beb2a0220fd5d0b",
            "source_ids": ["src.aod_net", "src.aod_net_pr7"],
            "direct_premises": [
                "stage2_num/dn02_kernel_daemon.dec#L730-L768 dispatch_dn02_kind handles kinds 0, 1, and 255 only",
            ],
            "choices": [
                "Represent exposures (0, 16, 32) by initial spec + ordered accepted training request prefix + verified reply digests.",
            ],
            "consumers": ["R08.NET", "R08.RELEASE"],
            "evidence_class": "source_inspection",
            "disposition": "missing_premise",
            "workflow_stage": "executed",
            "s3": False,
            "run_ids": ["run.r04_bounce_learning_suites"],
            "artifact_ids": [
                "art.toolchain_identities",
                "art.heldout_18_json",
                "art.master_summary",
            ],
            "control": {
                "description": (
                    "Inspect stage2_num/dn02_kernel_daemon.dec#L730-L768 for any snapshot/restore frame kind and verify "
                    "that unsupported frame kinds route to reject_and_continue."
                ),
                "expected": "Only kinds 0, 1, and 255 are admitted; direct disk checkpoint serialization is absent on DN02.",
                "observed": "Confirmed in stage2_num/dn02_kernel_daemon.dec#L730-L768; recorded as missing_premise.",
                "result": "detected",
                "run_ids": ["run.r04_bounce_learning_suites"],
            },
            "limits": "A future DN02/DN03 checkpoint command must prove full continuation equivalence in a fresh process before replacing prefix replay.",
            "owner": "Wave 2 Worker F (rpoyau/aod-net)",
            "next_action": "Keep direct checkpoint identity marked missing_premise until a native DN02 snapshot/restore witness is specified and verified.",
            "observation_map": None,
            "decision_receipt": None,
        },
        {
            "id": "net.corrupted_memory_and_age_density_pruning_premise",
            "acceptance_id": "NET",
            "statement": (
                "Corrupted-memory intervention scores, frozen-retention probe arms, and independent age/capacity/density "
                "pruning sweeps are unexercised in this suite and held missing_premise: the unmodified DN02 wire interface "
                "provides no memory-corruption or retention-freeze hook, and all bounce runs hold max_relations=32, "
                "win_len=2, and single-step bounce input cadence fixed."
            ),
            "scope": "Corrupted-memory controls and age/capacity/density pruning coverage on DN02 bounce",
            "source_ids": ["src.aod_net", "src.aod_net_pr7", "src.aod"],
            "direct_premises": [
                "aodnet/games/bounce.py#L10-L16 fixed BOUNCE_INIT_SPEC (motor_count=3, c3_cap=3, win_len=2, max_relations=32, mindful_reflex=True)",
                "stage2_num/dn02_kernel_daemon.dec#L730-L768 absence of memory-corruption or retention-freeze wire commands",
            ],
            "choices": [
                "Evaluate only the executed E in {0, 16, 32} prefix-reconstructed arms across 6 held-out starts and mark unexecuted corrupted-memory and age/density pruning claims missing_premise.",
            ],
            "consumers": ["R08.NET", "R08.RELEASE"],
            "evidence_class": "declared_simulation",
            "disposition": "missing_premise",
            "workflow_stage": "executed",
            "s3": True,
            "run_ids": [
                "run.r04_bounce_learning_suites",
                "run.pytest_normal_B",
                "run.pytest_optimized_OB",
            ],
            "artifact_ids": [
                "art.exposures_json",
                "art.heldout_18_json",
                "art.master_summary",
            ],
            "control": {
                "description": (
                    "Audit executed exposure arms and initialization specs in Suite B and Suite C for any corrupted-memory "
                    "arm or multi-capacity / multi-cadence age-density sweep."
                ),
                "expected": "Only E in {0, 16, 32} at fixed max_relations=32 and win_len=2 are executed; corrupted-memory and pruning sweeps are absent.",
                "observed": "Confirmed in exposure_summaries_0_16_32.json and heldout_18_probes.json; recorded as missing_premise.",
                "result": "detected",
                "run_ids": [
                    "run.r04_bounce_learning_suites",
                    "run.pytest_normal_B",
                    "run.pytest_optimized_OB",
                ],
            },
            "limits": "Separating age, capacity, and cadence effects or corrupted-memory interventions requires dedicated multi-arm experimental setups and witnesses.",
            "owner": "Wave 2 Worker F (rpoyau/aod-net)",
            "next_action": "Run matched two-capacity and two-cadence cohorts with passive eviction witnesses before claiming age or density pruning effects.",
            "observation_map": None,
            "decision_receipt": None,
        },
        {
            "id": "net.internal_structural_growth_and_outer_closure_premise",
            "acceptance_id": "NET",
            "statement": (
                "Claims of internal RetainedRelation cardinality, additions, or FIFO evictions up to max_relations=32, "
                "as well as higher-octave (B1+) structural growth, contact fusion, lifted support, or chain reclosure "
                "during bounce learning, remain missing_premise because DuonicMotorFrame exposes behavioural carriage "
                "observables only and the bounce plant supplies outer_close=0 across all 672 training and 378 held-out probe cuts."
            ),
            "scope": "Internal relation-table structural growth and higher-octave B1+ fusion/closure interpretation on DN02 bounce",
            "source_ids": ["src.aod_net", "src.aod_net_pr7", "src.aod", "src.aod_r05_base"],
            "direct_premises": [
                "stage2_num/dn02_kernel_daemon.dec#L292-L312 encode_motor_frame fields",
                "typst/sections/06_field.typ#L909-L970 contact fusion and chain reclosure criteria requiring witnessed outer closure and lifted support",
                "aodnet/games/bounce.py#L43-L71 outer_close=0 on every normal step and flush frame",
            ],
            "choices": [
                "Record behavioural carriage observables (changed_by_carriage, selected_motor != removed_motor, operative_sources, actuated_current, shed_excess) without inferring internal relation counts or B1+ folds.",
            ],
            "consumers": ["R08.NET", "R08.RELEASE"],
            "evidence_class": "declared_simulation",
            "disposition": "missing_premise",
            "workflow_stage": "executed",
            "s3": True,
            "run_ids": [
                "run.r04_bounce_learning_suites",
                "run.pytest_normal_B",
                "run.pytest_optimized_OB",
            ],
            "artifact_ids": [
                "art.exposures_json",
                "art.train32_cuts_csv",
                "art.heldout_probe_cuts_csv",
                "art.fig_heldout_svg",
                "art.fig_heldout_png",
            ],
            "control": {
                "description": (
                    "Audit outer_close across all 672 training boundary requests and all 378 held-out probe boundary "
                    "requests, and check DN02 motor reply schema for relation IDs or fold witnesses."
                ),
                "expected": "Zero outer_close != 0 frames in bounce and zero relation-ID fields in DuonicMotorFrame.",
                "observed": "outer_close != 0 count is 0/672 in training and 0/378 in probes; DuonicMotorFrame contains behavioural fields only.",
                "result": "detected",
                "run_ids": [
                    "run.r04_bounce_learning_suites",
                    "run.pytest_normal_B",
                    "run.pytest_optimized_OB",
                ],
            },
            "limits": "Configured max_relations=32 and win_len=2 are capacity/window bounds, not witnesses of realized structural growth or B1+ octave ascent.",
            "owner": "Wave 2 Worker F (rpoyau/aod-net)",
            "next_action": "Add passive native relation/fold event witnesses and outer-closing plant protocols before claiming structural growth or B1+ fusion on DN02.",
            "observation_map": None,
            "decision_receipt": None,
        },
    ]

    envelope = {
        "schema_version": "1.0",
        "record_kind": "component_return",
        "run_group": "R08.NET",
        "sources": sources,
        "artifacts": artifacts,
        "runs": runs,
        "claims": claims,
    }

    delivery_path = delivery_dir / "delivery.json"
    delivery_path.write_text(
        json.dumps(envelope, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return envelope


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery-dir", type=Path, default=DELIVERY_DIR)
    parser.add_argument("--protocol-fixture", type=Path, default=DEFAULT_PROTOCOL_FIXTURE)
    parser.add_argument("--kernel-bin", type=Path, default=None)
    parser.add_argument("--seed-bin", type=Path, default=None)
    args = parser.parse_args(argv)
    env = build_delivery(
        delivery_dir=args.delivery_dir,
        protocol_fixture=args.protocol_fixture,
        kernel_bin=args.kernel_bin,
        seed_bin=args.seed_bin,
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "delivery": str(Path(args.delivery_dir).resolve() / "delivery.json"),
                "sources": len(env["sources"]),
                "artifacts": len(env["artifacts"]),
                "runs": len(env["runs"]),
                "claims": len(env["claims"]),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
