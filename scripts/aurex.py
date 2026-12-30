#!/usr/bin/env python3
"""Cross-platform build & test coordinator for Aurex (stdlib only).

Modeled on Aila/scripts/aila.py so developers and CI run one consistent CLI
across Ubuntu and Windows for host C++ tests, Python unit tests, and GPU CTest.
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
IS_WIN = platform.system() == "Windows"

PYTHON_TEST_SUITES: tuple[tuple[str, str], ...] = (
    ("tests/python", "test_aurex_cli.py"),
    ("tests/python", "test_gpu_lease.py"),
    ("tests/python", "test_extract_data.py"),
    ("tests/python", "test_i18n_resources.py"),
    ("tests/python", "test_render_benchmark.py"),
    ("tests/python", "test_render_charts.py"),
)


def run(cmd: list[str], cwd: Path = REPO_ROOT, env: dict[str, str] | None = None) -> int:
    print(f"[aurex.py] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(cwd), env=env)
    return res.returncode


def default_host_preset() -> str:
    return "win-host" if IS_WIN else "linux-host"


def default_gpu_build_dir() -> str:
    return "build-aot" if IS_WIN else "build-dg2"


def resolve_clean_target(build_dir: str, repo_root: Path = REPO_ROOT) -> Path:
    root = repo_root.resolve()
    candidate = (root / build_dir).resolve()
    if candidate == root or not candidate.is_relative_to(root):
        raise ValueError(
            f"Refusing to --clean '{build_dir}' (resolved to '{candidate}'): "
            f"target must be a subdirectory inside repository root '{root}'."
        )
    return candidate


def _configure_and_build_host(preset: str, build_dir: str, jobs: int | None = None) -> int:
    cfg_cmd = ["cmake", "--preset", preset, "-B", build_dir]
    rc = run(cfg_cmd)
    if rc != 0:
        return rc

    bld_cmd = ["cmake", "--build", build_dir]
    if jobs:
        bld_cmd += ["--parallel", str(jobs)]
    return run(bld_cmd)


def cmd_build(args: argparse.Namespace) -> int:
    preset = args.preset or default_host_preset()
    build_dir = args.build_dir

    if args.clean:
        target_dir = build_dir or ("build-host" if preset.endswith("-host") else default_gpu_build_dir())
        try:
            clean_target = resolve_clean_target(target_dir)
        except ValueError as exc:
            print(f"[aurex.py] Error: {exc}", file=sys.stderr, flush=True)
            return 2
        if clean_target.exists():
            shutil.rmtree(clean_target)

    cfg_cmd = ["cmake", "--preset", preset]
    if build_dir:
        cfg_cmd += ["-B", build_dir]
    rc = run(cfg_cmd)
    if rc != 0:
        return rc

    bld_cmd = ["cmake", "--build", build_dir] if build_dir else ["cmake", "--build", "--preset", preset]
    if args.jobs:
        bld_cmd += ["--parallel", str(args.jobs)]
    if args.targets:
        bld_cmd += ["--target", *args.targets]
    return run(bld_cmd)


def cmd_test(args: argparse.Namespace) -> int:
    ran_steps: list[str] = []

    def fail(step: str, code: int) -> int:
        print(f"[aurex.py] FAIL: {step} exited with code {code}", file=sys.stderr, flush=True)
        return code

    if args.suite in ("host-cpp", "portable"):
        preset = args.preset or default_host_preset()
        build_dir = args.build_dir or "build-host"
        if not args.skip_build:
            rc = _configure_and_build_host(preset, build_dir, jobs=args.jobs)
            if rc != 0:
                return fail(f"build:{preset}", rc)
            ran_steps.append(f"build:{preset}")

        rc = run([
            "ctest",
            "--test-dir",
            build_dir,
            "-L",
            "cpu",
            "-LE",
            "gpu",
            "--output-on-failure",
            "--no-tests=error",
        ])
        if rc != 0:
            return fail("host-cpp", rc)
        ran_steps.append("host-cpp")

    if args.suite in ("python", "portable"):
        for directory, pattern in PYTHON_TEST_SUITES:
            test_file = REPO_ROOT / directory / pattern
            step = f"python:{directory}/{pattern}"
            if not test_file.is_file():
                print(
                    f"[aurex.py] Error: required test file missing: {test_file}",
                    file=sys.stderr,
                    flush=True,
                )
                return fail(step, 2)
            rc = run([
                sys.executable,
                "-m",
                "unittest",
                "discover",
                "-s",
                str(REPO_ROOT / directory),
                "-p",
                pattern,
                "-v",
            ])
            if rc != 0:
                return fail(step, rc)
            ran_steps.append(step)

    if args.suite == "gpu":
        build_dir = args.build_dir or default_gpu_build_dir()
        rc = run([
            "ctest",
            "--test-dir",
            build_dir,
            "-L",
            "gpu",
            "--output-on-failure",
            "--no-tests=error",
        ])
        if rc != 0:
            return fail("gpu", rc)
        ran_steps.append("gpu")

    print(f"[aurex.py] PASS ({args.suite}): {', '.join(ran_steps)}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aurex.py", description="Unified Aurex build & test coordinator.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Configure and build Aurex using a CMake preset")
    pb.add_argument(
        "--preset",
        choices=["linux-host", "win-host", "win-jit", "win-aot-dg2", "linux-aot-dg2"],
        help="CMake preset to build (defaults to host preset for current OS)",
    )
    pb.add_argument("--build-dir", help="Override CMake binary directory")
    pb.add_argument("--clean", action="store_true", help="Clean build directory first")
    pb.add_argument("-j", "--jobs", type=int, help="Parallel build jobs")
    pb.add_argument("--targets", nargs="*", help="Specific CMake targets to build")
    pb.set_defaults(func=cmd_build)

    pt = sub.add_parser(
        "test",
        help="Run Python, host C++, portable (host C++ + Python), or GPU CTest suites",
    )
    pt.add_argument(
        "--suite",
        choices=["python", "host-cpp", "portable", "gpu"],
        default="portable",
    )
    pt.add_argument(
        "--preset",
        choices=["linux-host", "win-host"],
        help="Override host CMake preset for host-cpp/portable suites",
    )
    pt.add_argument("--build-dir", help="Override CMake build directory")
    pt.add_argument(
        "--skip-build",
        action="store_true",
        help="Skip CMake configure/build before running host-cpp CTest",
    )
    pt.add_argument("-j", "--jobs", type=int, help="Parallel build jobs")
    pt.set_defaults(func=cmd_test)

    return p


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
