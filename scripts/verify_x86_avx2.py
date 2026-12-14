#!/usr/bin/env python3
"""Native x86-64 AVX2 verification & paired A/B benchmark suite for bigbits-ntt.

Run on an idle native x86-64 AVX2 host (e.g. Core i7-8750H Linux / Mesa Vulkan)
after implementing docs/codebase_audit.md on Apple Silicon to verify cross-platform
correctness, static dispatch, Linux file mapping, hardware GPU paths, and paired
A/B performance without regressions.

Usage:
    # Full verification + paired A/B against Wave 0 harness baseline (preferred)
    # or pre-audit baseline ad3ab35 (add --no-timeout to disable per-step limits):
    python3 scripts/verify_x86_avx2.py --base <wave0-sha-or-ad3ab35> --mode full --pairs 7

    # Fast smoke check (~5-8 min):
    python3 scripts/verify_x86_avx2.py --base <wave0-sha-or-ad3ab35> --mode quick

    # Targeted modes:
    python3 scripts/verify_x86_avx2.py --mode test
    python3 scripts/verify_x86_avx2.py --base <wave0-sha-or-ad3ab35> --mode bench --pairs 7
    python3 scripts/verify_x86_avx2.py --mode preset

    # Dry-run integration check on non-x86 hosts (e.g. Apple M1):
    python3 scripts/verify_x86_avx2.py --allow-non-x86 --mode test --skip-gpu --skip-fuzz --skip-wasm --offline

Exit codes:
    0 = All correctness gates passed and no benchmark regressions (Q1 > 1.03);
        informational advisories (e.g. OPT-19 wide-crossover shift) may exist.
    1 = One or more correctness, clippy, or semantic gates failed.
    2 = All correctness gates passed, but one or more benchmark regressions
        (Q1 > 1.03) were detected.
"""
from __future__ import annotations

import argparse
import datetime
import inspect
import io
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
TARGET_ROOT = ROOT / "target" / "x86-verify"
Q1_REGRESSION_LIMIT = 1.03
STRIPPED_ENV_KEYS = {
    "RUSTFLAGS",
    "CARGO_ENCODED_RUSTFLAGS",
    "CARGO_TARGET_DIR",
    "RAYON_NUM_THREADS",
}


def clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return a clean environment stripped of Cargo/NTT/Rayon override leakage."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in STRIPPED_ENV_KEYS and not k.startswith("NTT_")
    }
    if extra:
        env.update(extra)
    return env


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path = ROOT,
    env: dict[str, str] | None = None,
    timeout: int | None = 900,
) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=clean_env(env),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr, time.monotonic() - t0
    except subprocess.TimeoutExpired as exc:
        out = (
            exc.stdout.decode(errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        err = (
            exc.stderr.decode(errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        return 124, out, f"{err}\n[TIMEOUT {timeout}s]", time.monotonic() - t0


def cargo_cmd(args: list[str], offline: bool) -> list[str]:
    if offline and "--offline" not in args:
        return ["cargo", args[0], "--offline", *args[1:]]
    return ["cargo", *args]


def parse_test_counts(out: str) -> tuple[int, int, int]:
    """Sum (passed, failed, ignored) across all Cargo test result summaries."""
    passed = failed = ignored = 0
    pattern = r"test result:\s+\w+\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored"
    for match in re.finditer(pattern, out):
        passed += int(match.group(1))
        failed += int(match.group(2))
        ignored += int(match.group(3))
    return passed, failed, ignored


def read_text_opt(path: Path) -> str | None:
    try:
        return path.read_text(errors="replace").strip() if path.exists() else None
    except OSError:
        return None


def detect_host() -> dict[str, Any]:
    os_name = platform.system()
    arch = platform.machine().lower()
    host: dict[str, Any] = {
        "arch": arch,
        "os": os_name,
        "logical": os.cpu_count() or 1,
        "physical": None,
        "cpu": platform.processor() or "unknown",
        "flags": [],
        "avx2": False,
        "avx512f": False,
        "avx512dq": False,
        "ram_gib": None,
        "ram_avail_gib": None,
        "disk_free_gib": round(shutil.disk_usage(ROOT).free / (1 << 30), 2),
        "governor": None,
        "turbo": None,
        "ac": None,
        "load1m": None,
        "top": [],
        "rustc": None,
        "cargo": None,
        "targets": [],
        "node": shutil.which("node"),
        "wasmtime": shutil.which("wasmtime"),
        "objdump": shutil.which("objdump"),
    }
    if hasattr(os, "getloadavg"):
        try:
            host["load1m"] = round(os.getloadavg()[0], 2)
        except OSError:
            pass

    if os_name == "Linux":
        cpuinfo = read_text_opt(Path("/proc/cpuinfo"))
        if cpuinfo:
            if match := re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.M):
                host["cpu"] = match.group(1).strip()
            if match := re.search(r"^flags\s*:\s*(.+)$", cpuinfo, re.M):
                flag_set = set(match.group(1).split())
                watched = (
                    "avx",
                    "avx2",
                    "bmi2",
                    "fma",
                    "f16c",
                    "avx512f",
                    "avx512dq",
                    "avx512ifma",
                )
                host["flags"] = [f for f in watched if f in flag_set]
                host["avx2"] = "avx2" in flag_set
                host["avx512f"] = "avx512f" in flag_set
                host["avx512dq"] = "avx512dq" in flag_set
        if shutil.which("lscpu"):
            rc, out, _, _ = run_cmd(["lscpu", "-p=CORE,SOCKET"], timeout=30)
            if rc == 0:
                pairs = {
                    ln.strip()
                    for ln in out.splitlines()
                    if ln and not ln.startswith("#")
                }
                if pairs:
                    host["physical"] = len(pairs)
        meminfo = read_text_opt(Path("/proc/meminfo"))
        if meminfo:
            for key, field in (("MemTotal", "ram_gib"), ("MemAvailable", "ram_avail_gib")):
                if match := re.search(rf"^{key}:\s*(\d+)\s*kB", meminfo, re.M):
                    host[field] = round(int(match.group(1)) / (1 << 20), 2)
        host["governor"] = read_text_opt(
            Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        )
        no_turbo = read_text_opt(Path("/sys/devices/system/cpu/intel_pstate/no_turbo"))
        if no_turbo is not None:
            host["turbo"] = no_turbo == "0"
        else:
            boost = read_text_opt(Path("/sys/devices/system/cpu/cpufreq/boost"))
            if boost is not None:
                host["turbo"] = boost == "1"
        power_dir = Path("/sys/class/power_supply")
        if power_dir.exists():
            for entry in power_dir.iterdir():
                if read_text_opt(entry / "type") == "Mains":
                    online = read_text_opt(entry / "online")
                    if online is not None:
                        host["ac"] = online == "1"
                        break
        rc, out, _, _ = run_cmd(["ps", "-eo", "pcpu,comm", "--sort=-pcpu"], timeout=30)
        if rc == 0:
            host["top"] = [ln.strip() for ln in out.splitlines()[1:6] if ln.strip()]
    elif os_name == "Darwin":
        for key, field in (("machdep.cpu.brand_string", "cpu"), ("hw.physicalcpu", "physical")):
            rc, out, _, _ = run_cmd(["sysctl", "-n", key], timeout=30)
            if rc == 0 and out.strip():
                host[field] = int(out.strip()) if field == "physical" else out.strip()
        rc, out, _, _ = run_cmd(["sysctl", "-n", "machdep.cpu.leaf7_features"], timeout=30)
        if rc == 0:
            flag_set = set(out.lower().split())
            host["avx2"] = "avx2" in flag_set
            host["avx512f"] = "avx512f" in flag_set
            host["avx512dq"] = "avx512dq" in flag_set
            host["flags"] = sorted(
                f for f in ("avx2", "bmi2", "avx512f", "avx512dq") if f in flag_set
            )

    host["physical"] = host["physical"] or max(1, host["logical"] // 2)
    for tool in ("rustc", "cargo"):
        rc, out, _, _ = run_cmd([tool, "--version"], timeout=30)
        if rc == 0:
            host[tool] = out.strip()
    if shutil.which("rustup"):
        rc, out, _, _ = run_cmd(["rustup", "target", "list", "--installed"], timeout=30)
        if rc == 0:
            host["targets"] = [ln.strip() for ln in out.splitlines() if ln.strip()]
    return host


def detect_git(base_ref: str | None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "head": None,
        "branch": None,
        "dirty": False,
        "base_ref": base_ref,
        "base": None,
    }
    for key, cmd in (
        ("head", ["git", "rev-parse", "HEAD"]),
        ("branch", ["git", "rev-parse", "--abbrev-ref", "HEAD"]),
    ):
        rc, out, _, _ = run_cmd(cmd, timeout=30)
        if rc == 0:
            info[key] = out.strip()
    rc, out, _, _ = run_cmd(["git", "status", "--porcelain"], timeout=30)
    info["dirty"] = rc == 0 and bool(out.strip())
    if base_ref and base_ref.lower() != "none":
        rc, out, _, _ = run_cmd(
            ["git", "rev-parse", "--verify", f"{base_ref}^{{commit}}"], timeout=30
        )
        if rc == 0:
            info["base"] = out.strip()
    return info


def default_threads(host: dict[str, Any]) -> list[int]:
    candidates = (1, 2, 4, host["physical"], host["logical"])
    return sorted({t for t in candidates if 1 <= t <= host["logical"]})


def build_test_exe(
    src: Path,
    target_dir: Path,
    *,
    test_name: str | None = None,
    features: str | None = None,
    no_default: bool = False,
    rustflags: str = "",
    offline: bool = False,
    timeout: int | None = 1200,
) -> Path:
    args = ["test", "--release", "--no-run", "--message-format=json"]
    if no_default:
        args.append("--no-default-features")
    if features:
        args.extend(["--features", features])
    args.extend(["--test", test_name] if test_name else ["--lib"])
    rc, out, err, _ = run_cmd(
        cargo_cmd(args, offline),
        cwd=src,
        env={"CARGO_TARGET_DIR": str(target_dir), "RUSTFLAGS": rustflags},
        timeout=timeout,
    )
    if rc != 0:
        raise RuntimeError(
            f"build failed ({src.name}, {test_name or 'lib'}, feat={features}):\n{err[-800:]}"
        )
    exe: Path | None = None
    for line in out.splitlines():
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        target = msg.get("target", {})
        if (
            msg.get("reason") == "compiler-artifact"
            and msg.get("profile", {}).get("test")
            and msg.get("executable")
        ):
            is_match = (
                (test_name and target.get("name") == test_name)
                or (not test_name and "lib" in target.get("kind", []))
            )
            if is_match:
                exe = Path(msg["executable"])
    if not exe or not exe.exists():
        raise RuntimeError(f"test executable not found ({src.name}, {test_name or 'lib'})")
    return exe


def prepare_base_tree(sha: str) -> Path:
    dst = TARGET_ROOT / "base-src"
    marker = dst / ".base_sha"
    if read_text_opt(marker) == sha:
        return dst
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["git", "archive", "--format=tar", sha],
        cwd=str(ROOT),
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"git archive {sha} failed: {proc.stderr.decode(errors='replace')}"
        )
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
        extract_kw = (
            {"filter": "data"}
            if "filter" in inspect.signature(tf.extractall).parameters
            else {}
        )
        tf.extractall(dst, **extract_kw)
    marker.write_text(sha + "\n")
    return dst


GateCheck = Callable[[str, str, int], tuple[str, str]]


class Runner:
    def __init__(
        self,
        args: argparse.Namespace,
        host: dict[str, Any],
        git: dict[str, Any],
        out_dir: Path,
    ) -> None:
        self.args = args
        self.host = host
        self.git = git
        self.out_dir = out_dir
        self.logs_dir = out_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.is_x86 = host["arch"] in ("x86_64", "amd64")
        self.gates: list[dict[str, Any]] = []
        self.benches: list[dict[str, Any]] = []
        self.advisories: list[str] = []
        self.gpu_adapter: str | None = None
        self.gpu_ok = False
        self.gpu_int64: bool | None = None
        self._probes: dict[tuple[str, str, int, tuple[tuple[str, str], ...]], bool] = {}

    def env_for(
        self,
        target_name: str,
        rustflags: str = "",
        extra: dict[str, str] | None = None,
    ) -> dict[str, str]:
        return {
            "CARGO_TARGET_DIR": str(TARGET_ROOT / target_name),
            "RUSTFLAGS": rustflags,
            **(extra or {}),
        }

    def record(
        self,
        name: str,
        category: str,
        status: str,
        duration_s: float,
        detail: str,
        command: str = "",
        log: str | None = None,
    ) -> None:
        self.gates.append(
            {
                "name": name,
                "category": category,
                "status": status,
                "duration_s": round(duration_s, 2),
                "detail": detail,
                "command": command,
                "log": log,
            }
        )
        print(f"  [{status:<7}] {name} ({duration_s:.1f}s) - {detail}", flush=True)

    def timeout(self, default: int | None) -> int | None:
        return None if self.args.no_timeout else default

    def run_cargo_gate(
        self,
        name: str,
        category: str,
        args: list[str],
        *,
        cwd: Path = ROOT,
        env: dict[str, str] | None = None,
        min_passed: int = 0,
        timeout: int | None = 900,
        check: GateCheck | None = None,
    ) -> tuple[bool, str]:
        cmd = cargo_cmd(args, self.args.offline)
        log_file = self.logs_dir / (re.sub(r"[^a-zA-Z0-9_.-]+", "_", name) + ".log")
        cmd_str = " ".join(cmd)
        rc, out, err, dt = run_cmd(cmd, cwd=cwd, env=env, timeout=self.timeout(timeout))
        log_file.write_text(f"$ {cmd_str}\n\n--- STDOUT ---\n{out}\n--- STDERR ---\n{err}\n")
        if rc != 0:
            tail = " | ".join((err or out).strip().splitlines()[-3:])
            self.record(name, category, "FAIL", dt, f"exit {rc}: {tail}", cmd_str, log_file.name)
            return False, out + "\n" + err
        passed, failed, _ = parse_test_counts(out)
        if min_passed and (failed > 0 or passed < min_passed):
            msg = f"want >={min_passed} passed (0 failed); got {passed} passed, {failed} failed"
            self.record(name, category, "FAIL", dt, msg, cmd_str, log_file.name)
            return False, out + "\n" + err
        if check:
            status, detail = check(out, err, passed)
            self.record(name, category, status, dt, detail, cmd_str, log_file.name)
            return status != "FAIL", out + "\n" + err
        detail = f"ok ({passed} passed)" if min_passed else "ok"
        self.record(name, category, "PASS", dt, detail, cmd_str, log_file.name)
        return True, out + "\n" + err

    def run_tests(self) -> None:
        host = self.host
        env_generic = self.env_for("head-generic")
        env_avx2 = self.env_for("head-avx2", "-C target-feature=+avx2")
        env_native = self.env_for("head-native", "-C target-cpu=native")

        print("\n=== STAGE 1: Clippy, no_std Zero-Deps & Optional Bare-Metal ===", flush=True)
        clippy_jobs: list[tuple[str, list[str], dict[str, str]]] = [
            ("generic", [], env_generic),
            ("generic_all", ["--all-features"], env_generic),
            ("no_std", ["--no-default-features"], env_generic),
            ("native_all", ["--all-features"], env_native),
        ]
        if self.is_x86:
            clippy_jobs.insert(3, ("avx2_all", ["--all-features"], env_avx2))
        else:
            self.record("clippy_avx2_all", "clippy", "SKIPPED", 0.0, "non-x86_64 host")
        for label, flags, env in clippy_jobs:
            self.run_cargo_gate(
                f"clippy_{label}",
                "clippy",
                ["clippy", *flags, "--all-targets", "--", "-D", "warnings"],
                env=env,
            )

        self.run_cargo_gate(
            "no_std_build", "no_std", ["build", "--no-default-features"], env=env_generic
        )
        self.run_cargo_gate(
            "no_std_zero_deps",
            "no_std",
            ["tree", "--no-default-features", "-e", "normal"],
            env=env_generic,
            check=lambda out, _err, _p: (
                ("PASS", out.strip())
                if len([x for x in out.splitlines() if x.strip()]) == 1
                and out.strip().startswith("bigbits-ntt ")
                else ("FAIL", f"unexpected deps: {out.splitlines()[:4]}")
            ),
        )
        for target in ("x86_64-unknown-none", "aarch64-unknown-none-softfloat"):
            if target in host["targets"]:
                self.run_cargo_gate(
                    f"baremetal_{target}",
                    "no_std",
                    ["check", "--no-default-features", "--target", target],
                    env=env_generic,
                )
            else:
                self.record(
                    f"baremetal_{target}", "no_std", "SKIPPED", 0.0, f"{target} not installed"
                )

        print("\n=== STAGE 2: Generic Build (Runtime CPUID -> AVX2 on x86-64) ===", flush=True)

        def make_lane_checker(require_cpuid: bool) -> GateCheck:
            def _check(out: str, _err: str, passed: int) -> tuple[str, str]:
                failures = []
                if self.is_x86 and host["avx2"]:
                    if require_cpuid and "AVX2: found, as std finds it" not in out:
                        failures.append("missing 'AVX2: found, as std finds it' (COR-11)")
                    for needle in (
                        "AVX2 lanes NOT checked",
                        "the 60-bit tier's vector kernels NOT checked",
                    ):
                        if needle in out:
                            failures.append(f"printed {needle!r}")
                    if host["avx512f"] and "AVX-512 lanes NOT checked" in out:
                        failures.append("AVX-512 lanes NOT checked")
                    if (
                        host["avx512f"]
                        and host["avx512dq"]
                        and "AVX-512's 64-bit lanes NOT checked" in out
                    ):
                        failures.append("AVX-512's 64-bit lanes NOT checked")
                match = re.search(r"kernels run on:\s*(.+)", out)
                kernels = match.group(1).strip() if match else "ok"
                if failures:
                    return "FAIL", "; ".join(failures)
                return "PASS", f"{passed} passed; kernels={kernels}"

            return _check

        self.run_cargo_gate(
            "generic_debug_lib",
            "x86_generic",
            ["test", "--lib", "--", "--nocapture"],
            env=env_generic,
            min_passed=50,
            check=make_lane_checker(True),
        )
        self.run_cargo_gate(
            "generic_release_lib",
            "x86_generic",
            ["test", "--release", "--lib", "--", "--nocapture"],
            env=env_generic,
            min_passed=53,
            check=make_lane_checker(True),
        )
        for label, flags in (("debug", []), ("release", ["--release"])):
            self.run_cargo_gate(
                f"generic_no_heap_{label}",
                "no_heap",
                ["test", *flags, "--test", "no_heap"],
                env=env_generic,
                min_passed=1,
            )

        digest_re = re.compile(r"the crate (?:with|without) `std`[^:]*:\s*(0x[0-9a-fA-F]{16})")
        for label, flags, expected_digests in (("debug", [], 1), ("release", ["--release"], 2)):
            ok_no_std, out_no_std = self.run_cargo_gate(
                f"no_std_test_{label}",
                "no_std",
                ["test", *flags, "--no-default-features", "--test", "no_std", "--", "--nocapture"],
                env=env_generic,
                min_passed=expected_digests,
            )
            ok_std, out_std = self.run_cargo_gate(
                f"std_digest_test_{label}",
                "no_std",
                ["test", *flags, "--test", "no_std", "--", "--nocapture"],
                env=env_generic,
                min_passed=expected_digests,
            )
            if ok_no_std and ok_std:
                d_no_std = digest_re.findall(out_no_std)
                d_std = digest_re.findall(out_std)
                matched = len(d_no_std) == expected_digests and d_no_std == d_std
                self.record(
                    f"no_std_digest_parity_{label}",
                    "no_std",
                    "PASS" if matched else "FAIL",
                    0.0,
                    f"no_std={d_no_std} vs std={d_std}",
                )

        for label, flags in (("debug", []), ("release", ["--release"])):
            self.run_cargo_gate(
                f"generic_files_{label}",
                "files",
                ["test", *flags, "--features", "files", "--lib", "--", "tests::files::", "--nocapture"],
                env=env_generic,
                min_passed=1,
            )
        oor_cpu = self.out_dir / "oor-cpu"
        self.run_cargo_gate(
            "out_of_ram_cpu",
            "files",
            [
                "run",
                "--release",
                "--features",
                "files",
                "--example",
                "out_of_ram",
                "--",
                "--limbs",
                "65536",
                "--exact",
                "--cpu",
                "--dir",
                str(oor_cpu),
            ],
            env=env_generic,
        )
        shutil.rmtree(oor_cpu, ignore_errors=True)
        self.run_cargo_gate("generic_doctests", "doc", ["test", "--doc"], env=env_generic, min_passed=1)
        self.run_cargo_gate(
            "api_tour_files",
            "examples",
            ["run", "--features", "files", "--example", "api_tour"],
            env=env_generic,
        )
        if not self.args.skip_fuzz:
            fuzz_n = "500" if self.args.mode == "quick" else "3000"
            self.run_cargo_gate(
                f"generic_fuzz_{fuzz_n}",
                "fuzz",
                [
                    "test",
                    "--release",
                    "--lib",
                    "--",
                    "tests::test_any_tuning_gives_the_same_results",
                    "--exact",
                ],
                env={**env_generic, "NTT_FUZZ": fuzz_n},
                min_passed=1,
            )

        print("\n=== STAGE 3: Compiled-In +avx2 & native (cfg(test) + Static-Dispatch Binaries) ===", flush=True)
        compiled_modes: list[tuple[str, dict[str, str]]] = [("native", env_native)]
        if self.is_x86:
            compiled_modes.insert(0, ("avx2", env_avx2))
        else:
            self.record("avx2_compiled_suite", "x86_avx2", "SKIPPED", 0.0, "non-x86_64 host")

        for label, env in compiled_modes:
            self.run_cargo_gate(
                f"{label}_debug_lib",
                f"x86_{label}",
                ["test", "--lib", "--", "--nocapture"],
                env=env,
                min_passed=50,
                check=make_lane_checker(False),
            )
            self.run_cargo_gate(
                f"{label}_release_lib",
                f"x86_{label}",
                ["test", "--release", "--lib", "--", "--nocapture"],
                env=env,
                min_passed=53,
                check=make_lane_checker(False),
            )
            # Non-cfg(test) binaries exercise static zero-dispatch Vector/Vector64
            # (src/field.rs:981, 2176).
            static_checks = [
                ("no_std_debug", ["test", "--no-default-features", "--test", "no_std"], 1),
                ("no_std_release", ["test", "--release", "--no-default-features", "--test", "no_std"], 2),
                ("no_heap_release", ["test", "--release", "--test", "no_heap"], 1),
                ("api_tour_release", ["run", "--release", "--example", "api_tour"], 0),
            ]
            for suffix, cmd_args, min_p in static_checks:
                self.run_cargo_gate(f"{label}_{suffix}", f"x86_{label}", cmd_args, env=env, min_passed=min_p)

        if self.is_x86:
            self.run_cargo_gate(
                "avx2_files_release",
                "x86_avx2",
                ["test", "--release", "--features", "files", "--lib", "--", "tests::files::"],
                env=env_avx2,
                min_passed=1,
            )
            if host["objdump"]:
                try:
                    exe = build_test_exe(
                        ROOT,
                        TARGET_ROOT / "head-avx2",
                        test_name="no_std",
                        no_default=True,
                        rustflags="-C target-feature=+avx2",
                        offline=self.args.offline,
                        timeout=self.timeout(1200),
                    )
                    rc, out, _, dt = run_cmd(
                        [host["objdump"], "-d", str(exe)], timeout=self.timeout(120)
                    )
                    has_avx2 = rc == 0 and "vpmuludq" in out and "ymm" in out
                    self.record(
                        "avx2_static_objdump",
                        "x86_avx2",
                        "PASS" if has_avx2 else "FAIL",
                        dt,
                        "vpmuludq+ymm emitted in static no_std binary"
                        if has_avx2
                        else "missing AVX2 instructions",
                    )
                except Exception as exc:
                    self.record("avx2_static_objdump", "x86_avx2", "WARN", 0.0, str(exc))

        print("\n=== STAGE 4: Hardware GPU (wgpu) ===", flush=True)
        if self.args.skip_gpu:
            self.record("gpu_suite", "gpu", "SKIPPED", 0.0, "--skip-gpu")
        else:
            def check_gpu(out: str, _err: str, passed: int) -> tuple[str, str]:
                if match := re.search(r"the device's arithmetic on (.+)", out):
                    self.gpu_adapter = match.group(1).strip()
                no_adapter = [
                    ln for ln in out.splitlines() if "the device NOT checked: no adapter" in ln
                ]
                no_int64 = (
                    "has no 64-bit integers" in out or "NOT checked: it has none" in out
                )
                if no_adapter:
                    self.gpu_ok = False
                    self.advisories.append("No wgpu hardware adapter; GPU tests ran fallback only.")
                    return "SKIPPED", f"no GPU adapter ({len(no_adapter)} skipped)"
                self.gpu_ok = True
                self.gpu_int64 = not no_int64
                mode_str = "pairs-only (no SHADER_INT64)" if no_int64 else "native64+pairs"
                return "PASS", f"{passed} passed on {self.gpu_adapter or 'wgpu'} ({mode_str})"

            self.run_cargo_gate(
                "gpu_release_device",
                "gpu",
                ["test", "--release", "--features", "wgpu", "--lib", "--", "tests::device::", "--nocapture"],
                env=env_generic,
                min_passed=15,
                timeout=1800,
                check=check_gpu,
            )
            if self.gpu_ok:
                self.run_cargo_gate(
                    "gpu_six_prime_switch",
                    "gpu",
                    [
                        "test",
                        "--release",
                        "--features",
                        "wgpu",
                        "--lib",
                        "--",
                        "tests::test_all_ones_products_at_the_six_prime_switch",
                        "--exact",
                        "--nocapture",
                    ],
                    env=env_generic,
                    min_passed=1,
                )
                self.run_cargo_gate(
                    "gpu_debug_arith",
                    "gpu",
                    [
                        "test",
                        "--features",
                        "wgpu",
                        "--lib",
                        "--",
                        "test_device_arithmetic_matches_the_field",
                        "test_device64_arithmetic_matches_the_cpu",
                        "--nocapture",
                    ],
                    env=env_generic,
                    min_passed=2,
                )
                if self.args.gpu_debug:
                    self.run_cargo_gate(
                        "gpu_debug_device_full",
                        "gpu",
                        ["test", "--features", "wgpu", "--lib", "--", "tests::device::", "--nocapture"],
                        env=env_generic,
                        min_passed=15,
                        timeout=1800,
                    )
                self.run_cargo_gate(
                    "gpu_api_tour",
                    "gpu",
                    ["run", "--release", "--features", "wgpu", "--example", "api_tour"],
                    env=env_generic,
                )
                oor_gpu = self.out_dir / "oor-gpu"
                self.run_cargo_gate(
                    "gpu_out_of_ram_out",
                    "gpu",
                    [
                        "run",
                        "--release",
                        "--features",
                        "files,wgpu",
                        "--example",
                        "out_of_ram",
                        "--",
                        "--limbs",
                        "65536",
                        "--exact",
                        "--budget",
                        "4194304",
                        "--dir",
                        str(oor_gpu),
                    ],
                    env=env_generic,
                )
                shutil.rmtree(oor_gpu, ignore_errors=True)

        print("\n=== STAGE 5: Optional wasm32-wasip1 (+simd128 & Scalar) & BigBits ===", flush=True)
        if not self.args.skip_wasm:
            if host["node"]:
                wasm_runner = f"{host['node']} --no-warnings {ROOT / 'scripts' / 'wasi-run.mjs'}"
            elif host["wasmtime"]:
                wasm_runner = f"{host['wasmtime']} run --inherit-env"
            else:
                wasm_runner = None
            if "wasm32-wasip1" in host["targets"] and wasm_runner:
                env_simd = self.env_for(
                    "wasm-simd",
                    "-C target-feature=+simd128",
                    {"CARGO_TARGET_WASM32_WASIP1_RUNNER": wasm_runner},
                )
                env_scalar = self.env_for(
                    "wasm-scalar",
                    "",
                    {"CARGO_TARGET_WASM32_WASIP1_RUNNER": wasm_runner},
                )
                wasm_checks = [
                    ("clippy_simd128", ["clippy", "--target", "wasm32-wasip1", "--lib", "--tests", "--", "-D", "warnings"], env_simd, 0),
                    ("clippy_no_std", ["clippy", "--no-default-features", "--target", "wasm32-wasip1", "--lib", "--", "-D", "warnings"], env_simd, 0),
                    ("debug_simd128", ["test", "--target", "wasm32-wasip1", "--lib"], env_simd, 45),
                    ("release_simd128", ["test", "--release", "--target", "wasm32-wasip1", "--lib"], env_simd, 48),
                    ("release_simd128_no_std", ["test", "--release", "--no-default-features", "--target", "wasm32-wasip1", "--test", "no_std"], env_simd, 2),
                    ("debug_scalar", ["test", "--target", "wasm32-wasip1", "--lib"], env_scalar, 45),
                    ("debug_scalar_no_std", ["test", "--no-default-features", "--target", "wasm32-wasip1", "--test", "no_std"], env_scalar, 1),
                ]
                for suffix, cmd_args, env, min_p in wasm_checks:
                    wasm_timeout = 2400 if suffix in ("debug_simd128", "debug_scalar") else 900
                    self.run_cargo_gate(
                        f"wasm32_{suffix}",
                        "wasm32",
                        cmd_args,
                        env=env,
                        min_passed=min_p,
                        timeout=wasm_timeout,
                    )
            else:
                self.record("wasm32_suite", "wasm32", "SKIPPED", 0.0, "requires wasm32-wasip1 + node/wasmtime")

        if self.args.with_bigbits:
            bb_dir = Path(self.args.with_bigbits).resolve()
            if not (bb_dir / "Cargo.toml").exists():
                self.record("bigbits", "bigbits", "SKIPPED", 0.0, f"no Cargo.toml at {bb_dir}")
            else:
                lock_file = bb_dir / "Cargo.lock"
                had_lock = lock_file.exists()
                lock_backup = lock_file.read_bytes() if had_lock else None
                patch_arg = (
                    'patch."https://github.com/AidanRS5772/bigbits-ntt"'
                    f".bigbits-ntt.path={json.dumps(str(ROOT))}"
                )
                try:
                    self.run_cargo_gate(
                        "bigbits_std", "bigbits", ["test", "--config", patch_arg], cwd=bb_dir, min_passed=1
                    )
                    self.run_cargo_gate(
                        "bigbits_no_std",
                        "bigbits",
                        ["test", "--no-default-features", "--config", patch_arg],
                        cwd=bb_dir,
                        min_passed=1,
                    )
                finally:
                    if had_lock and lock_backup is not None:
                        lock_file.write_bytes(lock_backup)
                    elif not had_lock and lock_file.exists():
                        lock_file.unlink()

    def probe_kind(
        self,
        exe: Path,
        kind: str,
        n: int = 1024,
        extra: dict[str, str] | None = None,
    ) -> bool:
        key = (str(exe), kind, n, tuple(sorted((extra or {}).items())))
        if key not in self._probes:
            rc, out, _, _ = run_cmd(
                [str(exe), "profile::profile_one", "--exact", "--ignored", "--nocapture"],
                env={"NTT_ONE": kind, "NTT_N": str(n), "RAYON_NUM_THREADS": "1", **(extra or {})},
                timeout=self.timeout(180),
            )
            self._probes[key] = rc == 0 and any(
                len(ln.split()) == 4 and ln.split()[0] == "one" for ln in out.splitlines()
            )
        return self._probes[key]

    def run_profile_one(
        self,
        exe: Path,
        kind: str,
        n: int,
        threads: int,
        extra: dict[str, str],
    ) -> float:
        rc, out, err, _ = run_cmd(
            [str(exe), "profile::profile_one", "--exact", "--ignored", "--nocapture"],
            env={
                "NTT_ONE": kind,
                "NTT_N": str(n),
                "RAYON_NUM_THREADS": str(max(1, threads)),
                **extra,
            },
            timeout=self.timeout(600),
        )
        if rc != 0:
            raise RuntimeError(f"profile_one failed ({kind}, n={n}, {threads}t): {err[-250:]}")
        for line in out.splitlines():
            fields = line.split()
            if len(fields) == 4 and fields[0] == "one":
                return float(fields[3])
        raise RuntimeError(f"no 'one' timing line ({kind}, n={n})")

    def run_ab(
        self,
        suite: str,
        label: str,
        exe_a: Path,
        exe_b: Path,
        kind_a: str,
        kind_b: str,
        n: int,
        threads: int,
        pairs: int,
        env_a: dict[str, str] | None = None,
        env_b: dict[str, str] | None = None,
        check_regression: bool = True,
    ) -> dict[str, Any]:
        times_a: list[float] = []
        times_b: list[float] = []
        for idx in range(pairs):
            order = (0, 1) if idx % 2 == 0 else (1, 0)
            for side in order:
                if side == 0:
                    times_a.append(self.run_profile_one(exe_a, kind_a, n, threads, env_a or {}))
                else:
                    times_b.append(self.run_profile_one(exe_b, kind_b, n, threads, env_b or {}))
        ratios = sorted(b / a for a, b in zip(times_a, times_b))
        med = statistics.median(ratios)
        q_idx = len(ratios) // 4
        q1, q3 = ratios[q_idx], ratios[-1 - q_idx]
        regressed = check_regression and q1 > Q1_REGRESSION_LIMIT
        row = {
            "suite": suite,
            "label": label,
            "n": n,
            "threads": max(1, threads),
            "pairs": pairs,
            "min_a_ns": round(min(times_a), 1),
            "min_b_ns": round(min(times_b), 1),
            "median_b_over_a": round(med, 4),
            "speedup": round(1.0 / med, 4),
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "regressed": regressed,
        }
        self.benches.append(row)
        verdict_txt = f"{1.0 / med:.3f}x faster" if med < 1.0 else f"{(med - 1.0) * 100:.1f}% slower"
        flag = " <-- REG" if regressed else ""
        print(
            f"  [{suite}] {label:<24} n={n:>9} {max(1, threads):>2}t  "
            f"A={min(times_a)/1e6:>7.3f}ms B={min(times_b)/1e6:>7.3f}ms  "
            f"med={med:.3f} [{q1:.3f}..{q3:.3f}] ({verdict_txt}){flag}",
            flush=True,
        )
        return row

    def run_benchmarks(self) -> None:
        host = self.host
        offline = self.args.offline
        pairs = self.args.pairs

        if host["load1m"] is not None and host["load1m"] > max(1.5, 0.25 * host["logical"]):
            msg = f"Host busy (1m load={host['load1m']}, top={host['top'][:3]})"
            self.advisories.append(msg)
            print(f"\n[WARN] {msg}", flush=True)
            if not self.args.allow_busy:
                return
        if host["ac"] is False:
            self.advisories.append("On battery; turbo/governor may skew timings.")
        if host["disk_free_gib"] < 5.0:
            self.advisories.append(f"Low disk ({host['disk_free_gib']} GiB free).")

        tlist = (
            [int(t) for t in self.args.threads.split(",")]
            if self.args.threads
            else default_threads(host)
        )
        pool_widths = sorted({t for t in (host["physical"], host["logical"]) if t > 1})
        preset_env = {"NTT_GATED": "1", "NTT_GATES": "preset"}
        sizes_2 = [65536, 1048576]
        sizes_3 = [65536, 1048576] if self.args.mode == "quick" else [16384, 65536, 1048576]

        print("\n=== BUILDING REUSED BENCHMARK BINARIES ===", flush=True)
        build_timeout = self.timeout(1200)
        head_generic = build_test_exe(
            ROOT, TARGET_ROOT / "head-generic", offline=offline, timeout=build_timeout
        )
        head_avx2 = (
            build_test_exe(
                ROOT,
                TARGET_ROOT / "head-avx2",
                rustflags="-C target-feature=+avx2",
                offline=offline,
                timeout=build_timeout,
            )
            if self.is_x86
            else None
        )
        head_native = build_test_exe(
            ROOT,
            TARGET_ROOT / "head-native",
            rustflags="-C target-cpu=native",
            offline=offline,
            timeout=build_timeout,
        )
        base_src = prepare_base_tree(self.git["base"]) if self.git["base"] else None
        base_generic = (
            build_test_exe(
                base_src, TARGET_ROOT / "base-generic", offline=offline, timeout=build_timeout
            )
            if base_src
            else None
        )
        if base_generic is None:
            self.advisories.append("No --base resolved; skipping BASE vs HEAD suites.")

        if base_generic is not None:
            print(
                f"\n=== SUITE 1: BASE ({self.git['base'][:10]}) vs HEAD (Generic, {pairs}p) ===",
                flush=True,
            )
            matrix_60 = [
                ("forward64", sizes_2),
                ("backward64", sizes_2),
                ("convolution64", [65536, 983040, 1048576]),
                ("wide_carried", sizes_3),
                ("wide_product", sizes_3),
                ("crt64", sizes_2),
                ("crt64_carry", sizes_2),
                ("tables64", sizes_2),
                ("spectrum_forward64", sizes_3),
                ("spectrum_plain64", sizes_3),
                ("spectrum_term64", sizes_3),
                ("spectrum_batch64", sizes_3),
                ("spectrum_batch_fused64", sizes_3),
            ]
            matrix_30 = [
                ("convolution", [65536, 983040, 1048576]),
                ("pool_carried", sizes_3),
                ("pool_product", sizes_3),
                ("build", sizes_2),
                ("static_product", [16384, 65536]),
                ("crt5", sizes_2),
                ("crt5_carry", sizes_2),
                ("crt6", sizes_2),
                ("crt6_carry", sizes_2),
                ("spectrum_forward", sizes_3),
                ("spectrum_plain", sizes_3),
                ("spectrum_term", sizes_3),
                ("spectrum_batch", sizes_3),
                ("spectrum_batch_fused", sizes_3),
            ]
            for suite_name, rows in (("base_vs_head_60bit", matrix_60), ("base_vs_head_30bit", matrix_30)):
                for kind, sizes in rows:
                    for n in sizes:
                        self.run_ab(suite_name, kind, base_generic, head_generic, kind, kind, n, 1, pairs)
            pool_suites = (
                (
                    "base_vs_head_60bit_pool",
                    ("wide_carried_gated", "wide_product_gated", "spectrum_term64", "spectrum_batch_fused64"),
                ),
                (
                    "base_vs_head_30bit_pool",
                    ("pool_carried_gated", "pool_product_gated", "spectrum_plain", "spectrum_term", "spectrum_batch_fused"),
                ),
            )
            for suite_name, kinds in pool_suites:
                for th in pool_widths:
                    for kind in kinds:
                        for n in sizes_2:
                            self.run_ab(
                                suite_name,
                                kind,
                                base_generic,
                                head_generic,
                                kind,
                                kind,
                                n,
                                th,
                                pairs,
                                preset_env,
                                preset_env,
                            )

        if self.is_x86:
            print(f"\n=== SUITE 2: Scalar u64 (A) vs Avx2x64 (B) — OPT-19 ({pairs}p) ===", flush=True)
            for kind in (
                "forward64",
                "backward64",
                "convolution64",
                "wide_carried",
                "crt64_carry",
                "spectrum_term64",
                "spectrum_batch_fused64",
            ):
                for n in sizes_2:
                    self.run_ab(
                        "scalar_vs_avx2_60bit",
                        kind,
                        head_generic,
                        head_generic,
                        kind,
                        kind,
                        n,
                        1,
                        pairs,
                        {"NTT_LANES_CAP": "1"},
                        {},
                    )
            for th in pool_widths:
                for n in sizes_2:
                    self.run_ab(
                        "scalar_vs_avx2_60bit_pool",
                        "wide_carried_gated",
                        head_generic,
                        head_generic,
                        "wide_carried_gated",
                        "wide_carried_gated",
                        n,
                        th,
                        pairs,
                        {**preset_env, "NTT_LANES_CAP": "1"},
                        preset_env,
                    )

        print("\n=== SUITE 3: Generic (A) vs +avx2 / native (B) [cfg(test) codegen] ===", flush=True)
        variant_exes = [("native", head_native)]
        if head_avx2 is not None:
            variant_exes.insert(0, ("avx2", head_avx2))
        for variant_name, variant_exe in variant_exes:
            for kind in (
                "pool_carried",
                "wide_carried",
                "convolution",
                "convolution64",
                "spectrum_batch_fused",
                "spectrum_batch_fused64",
            ):
                self.run_ab(
                    f"generic_vs_{variant_name}",
                    kind,
                    head_generic,
                    variant_exe,
                    kind,
                    kind,
                    1048576,
                    1,
                    pairs,
                    check_regression=False,
                )

        print("\n=== SUITE 4: Dynamic Feature Toggles (OPT-14/02/01/17/03/07) ===", flush=True)
        for tier, seq_k, fused_k in (
            ("30bit", "spectrum_batch", "spectrum_batch_fused"),
            ("60bit", "spectrum_batch64", "spectrum_batch_fused64"),
        ):
            for n in sizes_2:
                self.run_ab(
                    f"seq_vs_fused_{tier}",
                    f"{seq_k}->{fused_k}",
                    head_generic,
                    head_generic,
                    seq_k,
                    fused_k,
                    n,
                    1,
                    pairs,
                    check_regression=False,
                )
            for th in pool_widths:
                self.run_ab(
                    f"seq_vs_fused_{tier}_pool",
                    f"{seq_k}->{fused_k}",
                    head_generic,
                    head_generic,
                    seq_k,
                    fused_k,
                    1048576,
                    th,
                    pairs,
                    preset_env,
                    preset_env,
                    check_regression=False,
                )

        for sqr_k, mul_k in (("pool_sqr_carried", "pool_carried"), ("wide_sqr_carried", "wide_carried")):
            if self.probe_kind(head_generic, sqr_k):
                for n in (16384, 65536, 1048576):
                    if base_generic and self.probe_kind(base_generic, sqr_k):
                        self.run_ab(
                            "opt02_sqr_base_vs_head",
                            sqr_k,
                            base_generic,
                            head_generic,
                            sqr_k,
                            sqr_k,
                            n,
                            1,
                            pairs,
                        )
                    else:
                        self.run_ab(
                            "opt02_mul_vs_sqr",
                            f"{mul_k}->{sqr_k}",
                            head_generic,
                            head_generic,
                            mul_k,
                            sqr_k,
                            n,
                            1,
                            pairs,
                            check_regression=False,
                        )

        if self.probe_kind(
            head_generic,
            "unbalanced_carried",
            16384,
            {"NTT_M": "1024", "NTT_TUNE": "chunk_from=never"},
        ):
            shapes = [
                (16384, 1024),
                (65536, 4096),
                (262144, 4096),
                (262144, 16384),
                (1048576, 16384),
            ]
            if self.args.mode != "quick":
                shapes += [(65536, 16384), (131072, 16384), (1048576, 65536), (4194304, 65536)]
                if (host["ram_avail_gib"] or 0.0) >= 8.0:
                    shapes.append((35000000, 16384))
            for long_n, short_n in shapes:
                self.run_ab(
                    "opt01_chunked_1t",
                    f"l={long_n},s={short_n}",
                    head_generic,
                    head_generic,
                    "unbalanced_carried",
                    "unbalanced_carried",
                    long_n,
                    1,
                    pairs,
                    {"NTT_M": str(short_n), "NTT_TUNE": "chunk_from=never"},
                    {"NTT_M": str(short_n)},
                    check_regression=False,
                )
            if self.probe_kind(
                head_generic,
                "unbalanced_carried_gated",
                65536,
                {**preset_env, "NTT_M": "4096", "NTT_TUNE": "chunk_from=never"},
            ):
                for th in pool_widths:
                    for long_n, short_n in ((262144, 16384), (1048576, 16384), (1048576, 65536)):
                        self.run_ab(
                            "opt17_chunked_pool",
                            f"l={long_n},s={short_n}",
                            head_generic,
                            head_generic,
                            "unbalanced_carried_gated",
                            "unbalanced_carried_gated",
                            long_n,
                            th,
                            pairs,
                            {**preset_env, "NTT_M": str(short_n), "NTT_TUNE": "chunk_from=never"},
                            {**preset_env, "NTT_M": str(short_n)},
                            check_regression=False,
                        )

        for lent_k in ("lent_product", "lent_product64"):
            if (
                base_generic
                and self.probe_kind(head_generic, lent_k)
                and self.probe_kind(base_generic, lent_k)
            ):
                for n in (16384, 65536, 262144):
                    self.run_ab(
                        "opt03_07_lent", lent_k, base_generic, head_generic, lent_k, lent_k, n, 1, pairs
                    )

        if not self.args.skip_gpu and base_src is not None:
            print(f"\n=== SUITE 5: Hardware GPU BASE-wgpu vs HEAD-wgpu ({pairs}p) ===", flush=True)
            head_wgpu = build_test_exe(
                ROOT,
                TARGET_ROOT / "head-generic",
                features="wgpu",
                offline=offline,
                timeout=build_timeout,
            )
            if self.probe_kind(head_wgpu, "device_carried", 4096):
                base_wgpu = build_test_exe(
                    base_src,
                    TARGET_ROOT / "base-generic",
                    features="wgpu",
                    offline=offline,
                    timeout=build_timeout,
                )
                gpu_sizes = sizes_2 if self.args.mode == "quick" else [65536, 262144, 1048576]
                gpu_kinds = (
                    "device_carried",
                    "device_product",
                    "device_carried64",
                    "device_product64",
                    "device_spectrum_plain",
                    "device_spectrum_term",
                    "device_spectrum_batch",
                    "device_spectrum_batch_fused",
                    "device_spectrum_batch64",
                    "device_spectrum_batch_fused64",
                )
                for kind in gpu_kinds:
                    for n in gpu_sizes:
                        self.run_ab("gpu_base_vs_head", kind, base_wgpu, head_wgpu, kind, kind, n, 1, pairs)
                for label, env, szs in [
                    ("carried64 (Rows)", {"NTT_TUNE": "device_chunk64=65536"}, [262144, 1048576]),
                    ("carried64 (Out)", {"NTT_TUNE": "device_memory64=16777216"}, [262144]),
                ]:
                    for n in szs:
                        self.run_ab(
                            "gpu_opt04_carry64",
                            label,
                            base_wgpu,
                            head_wgpu,
                            "device_carried64",
                            "device_carried64",
                            n,
                            1,
                            pairs,
                            env,
                            env,
                        )
                if self.probe_kind(head_wgpu, "cold_device_product", 65536) and self.probe_kind(
                    base_wgpu, "cold_device_product", 65536
                ):
                    for n in (65536, 262144, 1048576):
                        self.run_ab(
                            "gpu_opt09_cold32",
                            "cold_device_product",
                            base_wgpu,
                            head_wgpu,
                            "cold_device_product",
                            "cold_device_product",
                            n,
                            1,
                            pairs,
                        )
                if self.probe_kind(
                    head_wgpu,
                    "device_unbalanced",
                    65536,
                    {"NTT_M": "4096", "NTT_TUNE": "chunk_from=never"},
                ):
                    for long_n, short_n in ((65536, 4096), (262144, 16384), (1048576, 16384)):
                        self.run_ab(
                            "gpu_opt01_unbalanced",
                            f"l={long_n},s={short_n}",
                            head_wgpu,
                            head_wgpu,
                            "device_unbalanced",
                            "device_unbalanced",
                            long_n,
                            1,
                            pairs,
                            {"NTT_M": str(short_n), "NTT_TUNE": "chunk_from=never"},
                            {"NTT_M": str(short_n)},
                            check_regression=False,
                        )
            else:
                print("  [SKIP] No hardware GPU adapter", flush=True)

        if self.args.mode in ("full", "preset"):
            self.run_presets(head_generic, tlist, pairs)
        if self.args.with_criterion:
            self.run_cargo_gate(
                "criterion_bench_ntt",
                "criterion",
                ["bench", "--bench", "ntt"],
                env=self.env_for("head-generic"),
                timeout=1800,
            )

    def run_presets(self, head_generic: Path, tlist: list[int], pairs: int) -> None:
        print(f"\n=== SUITE 6: x86-64 `wide` Crossover & Preset Sanity (threads={tlist}) ===", flush=True)
        wide_sizes = [524288, 1048576, 2097152] + (
            [4194304] if (self.host["ram_avail_gib"] or 0.0) >= 6.0 else []
        )
        preset_pairs = max(3, min(pairs, 5))
        for th in tlist:
            kind = "ntt_product" if th == 1 else "ntt_product_gated"
            for n in wide_sizes:
                row = self.run_ab(
                    "x86_wide_crossover",
                    "30bit(A)_vs_60bit(B)",
                    head_generic,
                    head_generic,
                    kind,
                    kind,
                    n,
                    th,
                    preset_pairs,
                    {"NTT_GATES": "preset", "NTT_TUNE": "wide=never"},
                    {"NTT_GATES": "preset", "NTT_TUNE": "wide=0"},
                    check_regression=False,
                )
                preset_wide = {1: None, 2: 16_777_215, 4: 8_388_607, 6: 4_194_303, 12: 4_194_303}
                wide_len = preset_wide.get(th)
                if row["q3"] < 0.95 and (wide_len is None or (2 * n - 1) < wide_len):
                    self.advisories.append(
                        f"OPT-19 wide shift: {th}t n={n} (len={2 * n - 1}) 60-bit beat 30-bit by "
                        f"{row['speedup']:.3f}x; re-run `examples/tune --only tiers`."
                    )

        pool_threads = [t for t in tlist if t > 1]
        if pool_threads:
            shut = {"NTT_GATES": "preset", "NTT_TUNE": "pool_from=never,pool_from64=never"}
            preset = {"NTT_GATES": "preset"}
            for th in pool_threads:
                for kind, sizes in (
                    ("gated", [16384, 65536]),
                    ("pool_product_gated", [4096, 32768]),
                    ("gated64", [16384, 65536]),
                ):
                    for n in sizes:
                        self.run_ab(
                            "preset_floor_awake",
                            kind,
                            head_generic,
                            head_generic,
                            kind,
                            kind,
                            n,
                            th,
                            preset_pairs,
                            shut,
                            preset,
                        )
                for kind in ("gated", "gated64", "pool_product_gated"):
                    self.run_ab(
                        "preset_open_awake",
                        kind,
                        head_generic,
                        head_generic,
                        kind,
                        kind,
                        1048576,
                        th,
                        preset_pairs,
                        {},
                        preset,
                    )
            env_generic = self.env_for("head-generic")
            work = "conv,product,square,transform,back,order,spectrum,tables"
            for label, extra_flags in (
                ("pause200", ["--pause", "200"]),
                ("pause200_inside", ["--pause", "200", "--inside"]),
            ):
                self.run_cargo_gate(
                    f"preset_tune_{label}",
                    "preset",
                    [
                        "run",
                        "--release",
                        "--example",
                        "tune",
                        "--",
                        "--threads",
                        ",".join(map(str, pool_threads)),
                        "--work",
                        work,
                        *extra_flags,
                        "--compare",
                        "pool_from=never,pool_from64=never",
                        "",
                    ],
                    env=env_generic,
                    timeout=1800,
                )

    def write_reports(self) -> int:
        failed_gates = [g for g in self.gates if g["status"] == "FAIL"]
        regressions = [b for b in self.benches if b["regressed"]]
        by_suite: dict[str, list[float]] = {}
        for bench in self.benches:
            by_suite.setdefault(bench["suite"], []).append(bench["median_b_over_a"])
        geomeans = {}
        for suite, vals in by_suite.items():
            gm = math.exp(sum(math.log(x) for x in vals) / len(vals))
            geomeans[suite] = {
                "count": len(vals),
                "geomean_b_over_a": round(gm, 4),
                "speedup": round(1.0 / gm, 4),
            }

        if failed_gates:
            verdict, exit_code = "FAIL", 1
        elif regressions:
            verdict, exit_code = "REGRESSION", 2
        elif self.advisories:
            verdict, exit_code = "PASS_WITH_ADVISORIES", 0
        else:
            verdict, exit_code = "PASS", 0

        summary = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "verdict": verdict,
            "exit_code": exit_code,
            "mode": self.args.mode,
            "host": self.host,
            "git": self.git,
            "gpu_adapter": self.gpu_adapter,
            "gpu_checked": self.gpu_ok,
            "gpu_has_int64": self.gpu_int64,
            "gates": self.gates,
            "geomeans": geomeans,
            "regressions": regressions,
            "advisories": self.advisories,
            "benchmarks": self.benches,
        }
        (self.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

        h = self.host
        lines = [
            f"# Native x86-64 AVX2 Verification — `{verdict}`",
            "",
            (
                f"- **Host:** `{h['cpu']}` (`{h['arch']}`/`{h['os']}`, "
                f"{h['physical']}C/{h['logical']}T, RAM={h['ram_gib']} GiB, "
                f"avail={h['ram_avail_gib']} GiB, disk={h['disk_free_gib']} GiB, "
                f"gov=`{h['governor']}`, turbo=`{h['turbo']}`, AC=`{h['ac']}`, load1m=`{h['load1m']}`)"
            ),
            (
                f"- **ISA:** `{', '.join(h['flags']) or 'none'}` | **Rust:** `{h['rustc']}` | "
                f"**GPU:** `{self.gpu_adapter or 'none'}` (checked=`{self.gpu_ok}`, int64=`{self.gpu_int64}`)"
            ),
            (
                f"- **Git:** `HEAD={(self.git['head'] or '')[:10]}` (`{self.git['branch']}`, "
                f"dirty=`{self.git['dirty']}`), `BASE={(self.git['base'] or 'none')[:10]}`"
            ),
            "",
        ]
        if self.advisories:
            lines += ["## Advisories", *[f"- {a}" for a in self.advisories], ""]
        if self.gates:
            lines += [
                "## Gates",
                "| Gate | Cat | Status | Time | Detail |",
                "|---|---|---|---:|---|",
                *[
                    f"| `{g['name']}` | {g['category']} | **{g['status']}** | {g['duration_s']}s | {g['detail']} |"
                    for g in self.gates
                ],
                "",
            ]
        if geomeans:
            lines += [
                "## Geomeans",
                "| Suite | Cells | Geomean `B/A` | Speedup |",
                "|---|---:|---:|---:|",
                *[
                    f"| `{s}` | {v['count']} | `{v['geomean_b_over_a']:.4f}` | **{v['speedup']:.3f}x** |"
                    for s, v in geomeans.items()
                ],
                "",
            ]

        def ab_table(title: str, rows: list[dict[str, Any]]) -> list[str]:
            return [
                title,
                "| Suite | Work | N | T | A (ms) | B (ms) | Med | IQR | Speedup |",
                "|---|---|---:|---:|---:|---:|---:|---|---:|",
                *[
                    f"| `{r['suite']}` | `{r['label']}` | {r['n']} | {r['threads']}t | "
                    f"{r['min_a_ns']/1e6:.3f} | {r['min_b_ns']/1e6:.3f} | `{r['median_b_over_a']:.3f}` | "
                    f"`[{r['q1']:.3f}..{r['q3']:.3f}]` | **{r['speedup']:.3f}x** |"
                    for r in rows
                ],
                "",
            ]

        if regressions:
            lines += ab_table("## Regressions (`Q1 > 1.03`)", regressions)
        if self.benches:
            lines += ab_table("## Detailed A/B", self.benches)

        (self.out_dir / "report.md").write_text("\n".join(lines) + "\n")
        print(
            f"\n=== VERDICT: {verdict} (exit {exit_code}) ===\n"
            f"Report:  {self.out_dir / 'report.md'}\n"
            f"Summary: {self.out_dir / 'summary.json'}",
            flush=True,
        )
        return exit_code


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--base", default="ad3ab35", help="Baseline git ref (or 'none')")
    ap.add_argument(
        "--mode", choices=["quick", "full", "test", "bench", "preset"], default="full"
    )
    ap.add_argument(
        "--pairs", type=int, default=None, help="Interleaved pairs (default: 3 quick, 5 otherwise)"
    )
    ap.add_argument("--threads", default="", help="Comma-separated thread widths")
    ap.add_argument(
        "--out-dir", default="", help="Output dir (default: .prof-opt/<date>-x86-avx2-verify)"
    )
    ap.add_argument("--with-bigbits", default="", help="Path to sibling ../BigBits repo")
    for flag in (
        "--skip-gpu",
        "--gpu-debug",
        "--skip-wasm",
        "--skip-fuzz",
        "--with-criterion",
        "--offline",
        "--no-timeout",
        "--allow-busy",
        "--allow-non-x86",
    ):
        ap.add_argument(flag, action="store_true")
    args = ap.parse_args()
    args.pairs = args.pairs or (3 if args.mode == "quick" else 5)
    return args


def main() -> int:
    args = parse_args()
    host = detect_host()
    git = detect_git(args.base)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else (ROOT / ".prof-opt" / f"{datetime.date.today().isoformat()}-x86-avx2-verify")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Host: {host['cpu']} ({host['arch']}/{host['os']}, {host['physical']}C/{host['logical']}T) | "
        f"ISA: {host['flags']} | Git: {(git['head'] or '')[:10]} vs {(git['base'] or 'none')[:10]}",
        flush=True,
    )
    runner = Runner(args, host, git, out_dir)
    if not runner.is_x86 or not host["avx2"]:
        msg = f"Expected native x86_64 AVX2; got arch={host['arch']}, avx2={host['avx2']}."
        if not args.allow_non_x86:
            runner.record("preflight_x86_avx2", "preflight", "FAIL", 0.0, msg)
            return runner.write_reports()
        runner.advisories.append(msg + " (--allow-non-x86)")
    else:
        runner.record(
            "preflight_x86_avx2",
            "preflight",
            "PASS",
            0.0,
            f"native x86_64 AVX2 ({host['cpu']}, {host['physical']}C/{host['logical']}T)",
        )
    if args.mode in ("quick", "full", "test"):
        runner.run_tests()
    if args.mode in ("quick", "full", "bench"):
        runner.run_benchmarks()
    elif args.mode == "preset":
        threads = (
            [int(t) for t in args.threads.split(",")]
            if args.threads
            else default_threads(host)
        )
        head_generic = build_test_exe(
            ROOT,
            TARGET_ROOT / "head-generic",
            offline=args.offline,
            timeout=runner.timeout(1200),
        )
        runner.run_presets(head_generic, threads, args.pairs)
    return runner.write_reports()


if __name__ == "__main__":
    sys.exit(main())
