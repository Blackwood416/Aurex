#!/usr/bin/env python3
"""Cross-platform build, test, benchmark, and viz coordinator for Aurex (stdlib only).

Drives CMake configuration, builds, and CTest execution through CMakePresets.json
(`win-jit`, `win-aot-dg2`, `linux-aot-dg2`) and auto-discovers Intel oneAPI from
`--oneapi-root`, `AUREX_SETVARS`, `ONEAPI_ROOT`, or standard OS install locations.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PRESETS_FILE = REPO_ROOT / "CMakePresets.json"
IS_WIN = platform.system() == "Windows"

DEFAULT_BENCH_TARGETS: tuple[str, ...] = (
    "bench_aurex_mvp",
    "bench_aurex_v02",
)


def load_presets(presets_file: Path = PRESETS_FILE) -> dict:
    with presets_file.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def available_configure_presets(presets_file: Path = PRESETS_FILE) -> dict[str, dict]:
    data = load_presets(presets_file)
    return {
        p["name"]: p
        for p in data.get("configurePresets", [])
        if not p.get("hidden", False)
    }


def default_preset(is_win: bool | None = None, presets_file: Path = PRESETS_FILE) -> str:
    win = IS_WIN if is_win is None else is_win
    target_host = "Windows" if win else "Linux"
    presets = available_configure_presets(presets_file)
    for name, cfg in presets.items():
        cond = cfg.get("condition", {})
        if cond.get("type") == "equals" and cond.get("rhs") == target_host:
            return name
    return "win-jit" if win else "linux-aot-dg2"


def resolve_preset_binary_dir(
    preset_name: str,
    repo_root: Path = REPO_ROOT,
    presets_file: Path = PRESETS_FILE,
) -> Path:
    data = load_presets(presets_file)
    by_name = {p["name"]: p for p in data.get("configurePresets", [])}
    if preset_name not in by_name:
        valid = ", ".join(sorted(k for k, v in by_name.items() if not v.get("hidden", False)))
        raise ValueError(f"Unknown CMake preset '{preset_name}'. Available presets: {valid}")

    visited: set[str] = set()
    cur: dict | None = by_name[preset_name]
    raw_dir: str | None = None
    while cur is not None:
        if cur.get("binaryDir"):
            raw_dir = str(cur["binaryDir"])
            break
        inherits = cur.get("inherits")
        if isinstance(inherits, list):
            inherits = inherits[0] if inherits else None
        if not inherits or inherits in visited:
            break
        visited.add(inherits)
        cur = by_name.get(inherits)

    if not raw_dir:
        return (repo_root / "build").resolve()

    expanded = raw_dir.replace("${sourceDir}", str(repo_root.resolve()))
    return Path(expanded).resolve()


def resolve_build_dir(
    preset_name: str,
    build_dir_override: str | None,
    repo_root: Path = REPO_ROOT,
    presets_file: Path = PRESETS_FILE,
) -> Path:
    if build_dir_override:
        p = Path(build_dir_override)
        return p.resolve() if p.is_absolute() else (repo_root / p).resolve()
    return resolve_preset_binary_dir(preset_name, repo_root=repo_root, presets_file=presets_file)


def resolve_clean_target(build_dir: Path | str, repo_root: Path = REPO_ROOT) -> Path:
    root = repo_root.resolve()
    raw = Path(build_dir)
    candidate = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    if candidate == root or not candidate.is_relative_to(root):
        raise ValueError(
            f"Refusing to --clean '{build_dir}' (resolved to '{candidate}'): "
            f"target must be a subdirectory inside repository root '{root}'."
        )
    return candidate


def discover_oneapi_setvars(
    oneapi_root: str | None = None,
    *,
    is_win: bool | None = None,
    env: dict[str, str] | None = None,
) -> Path | None:
    """Locate Intel oneAPI setvars.bat (Windows) or setvars.sh (Linux)."""
    win = IS_WIN if is_win is None else is_win
    environ = os.environ if env is None else env
    script_name = "setvars.bat" if win else "setvars.sh"

    if oneapi_root:
        root_path = Path(oneapi_root)
        candidate = root_path if root_path.name.lower() == script_name else (root_path / script_name)
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(
            f"Intel oneAPI {script_name} not found under --oneapi-root '{oneapi_root}' "
            f"(expected '{candidate}')."
        )

    candidates: list[Path] = []
    if environ.get("AUREX_SETVARS"):
        candidates.append(Path(environ["AUREX_SETVARS"]))
    if environ.get("ONEAPI_ROOT"):
        candidates.append(Path(environ["ONEAPI_ROOT"]) / script_name)
    if win:
        candidates.append(Path(r"C:\Program Files (x86)\Intel\oneAPI") / script_name)
        candidates.append(Path(r"C:\Program Files\Intel\oneAPI") / script_name)
    else:
        candidates.append(Path("/opt/intel/oneapi") / script_name)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def format_cmd(cmd: list[str]) -> str:
    if IS_WIN:
        return subprocess.list2cmdline(cmd)
    return shlex.join(cmd)


def run_command(
    cmd: list[str],
    *,
    cwd: Path = REPO_ROOT,
    env: dict[str, str] | None = None,
    setvars: Path | None = None,
    is_win: bool | None = None,
    dry_run: bool = False,
) -> int:
    win = IS_WIN if is_win is None else is_win
    if setvars is not None:
        print(f"[aurex.py] (oneAPI: {setvars}) $ {format_cmd(cmd)}", flush=True)
    else:
        print(f"[aurex.py] $ {format_cmd(cmd)}", flush=True)

    if dry_run:
        return 0

    if setvars is None:
        return subprocess.run(cmd, cwd=str(cwd), env=env).returncode

    if win:
        tmp_dir = Path(tempfile.mkdtemp(prefix="aurex-cli-"))
        bat = tmp_dir / "run.bat"
        try:
            cmdline = subprocess.list2cmdline(cmd)
            bat.write_text(
                f"@echo off\r\n"
                f"chcp 65001 >nul\r\n"
                f'call "{setvars}" --force >nul 2>&1\r\n'
                f"{cmdline}\r\n",
                encoding="utf-8",
            )
            return subprocess.run(["cmd.exe", "/d", "/c", str(bat)], cwd=str(cwd), env=env).returncode
        finally:
            try:
                bat.unlink(missing_ok=True)
                tmp_dir.rmdir()
            except OSError:
                pass

    bash = shutil.which("bash") or "/bin/bash"
    wrapped = [
        bash,
        "-c",
        'source "$1" >/dev/null 2>&1 && shift && exec "$@"',
        "--",
        str(setvars),
        *cmd,
    ]
    return subprocess.run(wrapped, cwd=str(cwd), env=env).returncode


def _resolve_setvars_or_error(oneapi_root: str | None, *, is_win: bool | None = None) -> tuple[Path | None, int]:
    try:
        return discover_oneapi_setvars(oneapi_root, is_win=is_win), 0
    except FileNotFoundError as exc:
        print(f"[aurex.py] Error: {exc}", file=sys.stderr, flush=True)
        return None, 2


def cmd_build(args: argparse.Namespace) -> int:
    preset = args.preset or default_preset()
    try:
        preset_dir = resolve_preset_binary_dir(preset)
        build_dir = resolve_build_dir(preset, args.build_dir)
    except ValueError as exc:
        print(f"[aurex.py] Error: {exc}", file=sys.stderr, flush=True)
        return 2

    clean_target: Path | None = None
    if args.clean:
        try:
            clean_target = resolve_clean_target(build_dir)
        except ValueError as exc:
            print(f"[aurex.py] Error: {exc}", file=sys.stderr, flush=True)
            return 2

    setvars, rc = _resolve_setvars_or_error(args.oneapi_root)
    if rc != 0:
        return rc

    if args.dry_run:
        print(f"[aurex.py] preset={preset} build_dir={build_dir}", flush=True)

    if clean_target is not None:
        if args.dry_run:
            print(f"[aurex.py] clean: would remove {clean_target}", flush=True)
        elif clean_target.exists():
            print(f"[aurex.py] cleaning {clean_target}", flush=True)
            shutil.rmtree(clean_target)

    override_dir = build_dir != preset_dir
    cfg_cmd = ["cmake", "--preset", preset]
    if override_dir:
        cfg_cmd += ["-B", str(build_dir)]

    rc = run_command(cfg_cmd, setvars=setvars, dry_run=args.dry_run)
    if rc != 0:
        return rc

    bld_cmd = ["cmake", "--build", str(build_dir)] if override_dir else ["cmake", "--build", "--preset", preset]
    if args.jobs:
        bld_cmd += ["-j", str(args.jobs)]
    if args.targets:
        bld_cmd += ["--target", *args.targets]

    return run_command(bld_cmd, setvars=setvars, dry_run=args.dry_run)


def cmd_test(args: argparse.Namespace) -> int:
    preset = args.preset or default_preset()
    try:
        preset_dir = resolve_preset_binary_dir(preset)
        build_dir = resolve_build_dir(preset, args.build_dir)
    except ValueError as exc:
        print(f"[aurex.py] Error: {exc}", file=sys.stderr, flush=True)
        return 2

    setvars, rc = _resolve_setvars_or_error(args.oneapi_root)
    if rc != 0:
        return rc

    if args.dry_run:
        print(f"[aurex.py] suite={args.suite} preset={preset} build_dir={build_dir}", flush=True)

    if args.suite in ("python", "all"):
        py_cmd = [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            str(REPO_ROOT / "tests" / "python"),
            "-v",
        ]
        rc = run_command(py_cmd, dry_run=args.dry_run)
        if rc != 0:
            return rc

    if args.suite in ("ctest", "all"):
        override_dir = build_dir != preset_dir
        if override_dir:
            ctest_cmd = ["ctest", "--test-dir", str(build_dir), "--output-on-failure", "--no-tests=error"]
        else:
            ctest_cmd = ["ctest", "--preset", preset, "--output-on-failure", "--no-tests=error"]
        if args.jobs:
            ctest_cmd += ["-j", str(args.jobs)]
        if args.filter:
            ctest_cmd += ["-R", args.filter]

        if args.gpu_lease:
            lease_cmd = [sys.executable, str(REPO_ROOT / "ops" / "gpu_lease.py")]
            if setvars is not None:
                lease_cmd += ["--oneapi", "--setvars", str(setvars)]
            lease_cmd += ["--", *ctest_cmd]
            rc = run_command(lease_cmd, dry_run=args.dry_run)
        else:
            rc = run_command(ctest_cmd, setvars=setvars, dry_run=args.dry_run)
        if rc != 0:
            return rc

    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    preset = args.preset or default_preset()
    try:
        build_dir = resolve_build_dir(preset, args.build_dir)
    except ValueError as exc:
        print(f"[aurex.py] Error: {exc}", file=sys.stderr, flush=True)
        return 2

    setvars, rc = _resolve_setvars_or_error(args.oneapi_root)
    if rc != 0:
        return rc

    targets = args.targets if args.targets else list(DEFAULT_BENCH_TARGETS)
    suffix = ".exe" if IS_WIN else ""

    if args.dry_run:
        print(f"[aurex.py] preset={preset} build_dir={build_dir} targets={targets}", flush=True)

    for target in targets:
        exe_name = target if (not suffix or target.lower().endswith(suffix)) else f"{target}{suffix}"
        exe_path = build_dir / exe_name
        if not args.dry_run and not exe_path.is_file():
            print(
                f"[aurex.py] Error: benchmark executable not found at '{exe_path}'. "
                f"Build it first with: python scripts/aurex.py build --preset {preset} --targets {target}",
                file=sys.stderr,
                flush=True,
            )
            return 2
        bench_cmd = [str(exe_path)]
        if args.mode:
            bench_cmd += ["--mode", args.mode]
        if args.filter:
            bench_cmd += ["--filter", args.filter]

        if args.gpu_lease:
            lease_cmd = [sys.executable, str(REPO_ROOT / "ops" / "gpu_lease.py")]
            if setvars is not None:
                lease_cmd += ["--oneapi", "--setvars", str(setvars)]
            lease_cmd += ["--", *bench_cmd]
            rc = run_command(lease_cmd, dry_run=args.dry_run)
        else:
            rc = run_command(bench_cmd, setvars=setvars, dry_run=args.dry_run)
        if rc != 0:
            return rc

    return 0


def cmd_viz(args: argparse.Namespace) -> int:
    viz_dir = REPO_ROOT / "bench" / "viz"
    actions = ["extract", "render"] if args.action == "all" else [args.action]

    for action in actions:
        if action == "extract":
            cmd = [sys.executable, str(viz_dir / "extract_data.py")]
            if args.log_dir:
                cmd += ["--log-dir", args.log_dir]
            if args.out_dir:
                cmd += ["--out-dir", args.out_dir]
        elif action == "render":
            cmd = [sys.executable, str(viz_dir / "render_benchmark.py"), "--lang", args.lang]
            if args.data:
                cmd += ["--data", args.data]
            if args.out_dir:
                cmd += ["--out-dir", args.out_dir]
            if args.browser:
                cmd += ["--browser", args.browser]
            if args.svg_only:
                cmd.append("--svg-only")
            if args.verify_scales:
                cmd.append("--verify-scales")
        elif action == "render-legacy":
            cmd = [sys.executable, str(viz_dir / "render_charts.py")]
            if args.data:
                cmd += ["--data", args.data]
            if args.out_dir:
                cmd += ["--out-dir", args.out_dir]
            if args.browser:
                cmd += ["--browser", args.browser]
            if args.svg_only:
                cmd.append("--svg-only")
        else:
            print(f"[aurex.py] Error: unknown viz action '{action}'", file=sys.stderr, flush=True)
            return 2

        rc = run_command(cmd, dry_run=args.dry_run)
        if rc != 0:
            return rc

    return 0


def _add_common_build_flags(parser: argparse.ArgumentParser, preset_choices: list[str]) -> None:
    parser.add_argument(
        "--preset",
        choices=preset_choices,
        default=None,
        help="CMake preset from CMakePresets.json (default: auto-selected by OS)",
    )
    parser.add_argument("--build-dir", default=None, help="Override preset binaryDir")
    parser.add_argument(
        "--oneapi-root",
        default=None,
        help="Override Intel oneAPI root directory (or set ONEAPI_ROOT / AUREX_SETVARS)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print resolved commands without executing")


def build_parser() -> argparse.ArgumentParser:
    preset_choices = list(available_configure_presets().keys()) or ["win-jit", "win-aot-dg2", "linux-aot-dg2"]

    p = argparse.ArgumentParser(
        prog="aurex.py",
        description="Unified cross-platform build, test, benchmark, and viz CLI for Aurex.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Configure and build Aurex using CMakePresets.json")
    _add_common_build_flags(pb, preset_choices)
    pb.add_argument("--clean", action="store_true", help="Remove build directory before configuring")
    pb.add_argument("-j", "--jobs", type=int, default=None, help="Parallel build jobs")
    pb.add_argument("--targets", nargs="*", default=None, help="Specific CMake targets to build")
    pb.set_defaults(func=cmd_build)

    pt = sub.add_parser("test", help="Run Aurex CTest preset or Python unit tests")
    _add_common_build_flags(pt, preset_choices)
    pt.add_argument(
        "--suite",
        choices=["ctest", "python", "all"],
        default="ctest",
        help="Test suite to execute (default: ctest)",
    )
    pt.add_argument("-j", "--jobs", type=int, default=None, help="Parallel CTest jobs")
    pt.add_argument("-R", "--filter", default=None, help="CTest regex filter (-R)")
    pt.add_argument("--gpu-lease", action="store_true", help="Run CTest through ops/gpu_lease.py")
    pt.set_defaults(func=cmd_test)

    pbench = sub.add_parser("bench", help="Run Aurex benchmark executables")
    _add_common_build_flags(pbench, preset_choices)
    pbench.add_argument(
        "--targets",
        nargs="*",
        default=None,
        help="Benchmark target names to run (default: bench_aurex_mvp bench_aurex_v02)",
    )
    pbench.add_argument("--mode", default=None, help="Optional --mode value passed to benchmark binary")
    pbench.add_argument("--filter", default=None, help="Optional --filter substring passed to benchmark binary")
    pbench.add_argument("--gpu-lease", action="store_true", help="Run benchmarks through ops/gpu_lease.py")
    pbench.set_defaults(func=cmd_bench)

    pv = sub.add_parser("viz", help="Run benchmark data extraction and chart rendering tools")
    pv.add_argument(
        "--action",
        choices=["extract", "render", "render-legacy", "all"],
        default="render",
        help="Visualization step to run (default: render)",
    )
    pv.add_argument("--log-dir", default=None, help="Audit log directory for extract_data.py")
    pv.add_argument("--data", default=None, help="Benchmark JSON path for render scripts")
    pv.add_argument("--out-dir", default=None, help="Output directory for generated JSON/SVG/PNG files")
    pv.add_argument("--browser", default=None, help="Browser executable for headless PNG export")
    pv.add_argument("--svg-only", action="store_true", help="Generate SVGs only without PNG export")
    pv.add_argument("--lang", choices=["zh-CN", "en-US", "all"], default="all", help="Locale for render_benchmark.py")
    pv.add_argument("--verify-scales", action="store_true", help="Emit 1080p/720p/768w preview PNGs")
    pv.add_argument("--dry-run", action="store_true", help="Print resolved commands without executing")
    pv.set_defaults(func=cmd_viz)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
