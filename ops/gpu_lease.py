#!/usr/bin/env python3
"""ops/gpu_lease.py - Cross-platform FIFO GPU lease broker with driver health canary and hang recovery.

Serialises GPU measurements across parallel tasks/subagents while leaving CPU compilation,
static analysis, and doc generation concurrent. Before granting a lease and after any timeout or
abnormal exit, the broker verifies that the Intel Arc A770 driver is responsive and escalates
through an automated recovery ladder when a kernel hang or driver TDR leaves the device wedged:

* Pre-flight and post-run health check: inspects device status (`pnputil` on Windows, `/sys/bus/pci`
  on Linux), scans recent Windows System events for display driver resets, and dispatches a
  sub-second compute canary on the A770.
* Tier-A recovery (process-tree purge): kills the timed-out process tree (`taskkill /F /T` on
  Windows, process-group `SIGTERM`/`SIGKILL` on POSIX), sweeps orphaned collector processes, waits
  for settle, and re-runs the canary.
* Tier-B recovery (driver restart): on Windows, if the canary still fails, issues
  `pnputil /restart-device` (falling back to disable/enable) on the A770 PCI instance and re-tests
  the canary.
* Tier-C circuit breaker: if the device remains unresponsive after recovery, writes
  `ops/out/gpu_circuit_breaker.json` and fails fast for all queued workers so no agent keeps
  hammering a wedged card until the orchestrator or operator intervenes.

Usage:
    python3 ops/gpu_lease.py --health
    python3 ops/gpu_lease.py --status
    python3 ops/gpu_lease.py --reset
    python3 ops/gpu_lease.py --owner probe_name --oneapi -- cmd args...
"""
import argparse
import contextlib
import datetime
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

IS_WIN = sys.platform == "win32"
if IS_WIN:
    import msvcrt
else:
    import fcntl
    import signal

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

REPO = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "ops" / "out"
LOCK_FILE = OUT_DIR / "gpu_lease.lock"
STATE_FILE = OUT_DIR / "gpu_lease.json"
BREAKER_FILE = OUT_DIR / "gpu_circuit_breaker.json"
HISTORY_FILE = OUT_DIR / "gpu_lease_history.jsonl"

A770_VEN_DEV = "VEN_8086&DEV_56A0"
A770_PCI_VENDOR = "0x8086"
A770_PCI_DEVICE = "0x56a0"
PRESET_BUILD_DIRS = ("build", "build-aot", "build-dg2")

DEFAULT_RUN_TIMEOUT = 600.0
DEFAULT_WAIT_TIMEOUT = 1800.0
DEFAULT_COOLDOWN = 0.5
CANARY_TIMEOUT = 15.0
TDR_SETTLE_SEC = 3.0
RESTART_SETTLE_SEC = 5.0
EXIT_BREAKER_OPEN = 75
EXIT_TIMEOUT_RECOVERED = 124


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def append_history(record):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with HISTORY_FILE.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def resolve_setvars(setvars_override=None, oneapi_root_override=None, *, is_win=None, env=None):
    """Resolve Intel oneAPI setvars.bat (Windows) or setvars.sh (Linux) without hardcoding."""
    win = IS_WIN if is_win is None else is_win
    environ = os.environ if env is None else env
    script_name = "setvars.bat" if win else "setvars.sh"

    candidates = []
    if setvars_override:
        candidates.append(pathlib.Path(setvars_override))
    if oneapi_root_override:
        root = pathlib.Path(oneapi_root_override)
        candidates.append(root if root.name.lower() == script_name else root / script_name)
    if environ.get("AUREX_SETVARS"):
        candidates.append(pathlib.Path(environ["AUREX_SETVARS"]))
    if environ.get("ONEAPI_ROOT"):
        candidates.append(pathlib.Path(environ["ONEAPI_ROOT"]) / script_name)
    if win:
        candidates.append(pathlib.Path(r"C:\Program Files (x86)\Intel\oneAPI") / script_name)
        candidates.append(pathlib.Path(r"C:\Program Files\Intel\oneAPI") / script_name)
    else:
        candidates.append(pathlib.Path("/opt/intel/oneapi") / script_name)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def resolve_genrun_canary(genrun_override=None, canary_bin_override=None, *, repo=None, is_win=None, env=None):
    """Resolve (genrun_exe, canary_bin) from CLI overrides, env vars, or repo-local tools."""
    win = IS_WIN if is_win is None else is_win
    environ = os.environ if env is None else env
    root = REPO if repo is None else pathlib.Path(repo)

    genrun_candidates = []
    if genrun_override:
        genrun_candidates.append(pathlib.Path(genrun_override))
    if environ.get("AUREX_GENRUN"):
        genrun_candidates.append(pathlib.Path(environ["AUREX_GENRUN"]))
    genrun_name = "genrun.exe" if win else "genrun"
    genrun_candidates.append(root / "tools" / "genrun" / genrun_name)

    bin_candidates = []
    if canary_bin_override:
        bin_candidates.append(pathlib.Path(canary_bin_override))
    if environ.get("AUREX_CANARY_BIN"):
        bin_candidates.append(pathlib.Path(environ["AUREX_CANARY_BIN"]))
    bin_candidates.append(root / "probes" / "076-eu-metrics" / "work" / "count_loop.bin_dg2.bin")

    genrun_exe = next((p for p in genrun_candidates if p.is_file()), None)
    canary_bin = next((p for p in bin_candidates if p.is_file()), None)
    if genrun_exe is not None and canary_bin is not None:
        return genrun_exe, canary_bin
    return None, None


def resolve_aurex_canary(canary_exe_override=None, *, repo=None, is_win=None, env=None):
    """Resolve Aurex canary executable from CLI override, AUREX_CANARY_EXE, or preset build dirs."""
    win = IS_WIN if is_win is None else is_win
    environ = os.environ if env is None else env
    root = REPO if repo is None else pathlib.Path(repo)
    exe_name = "test_aurex_mvp.exe" if win else "test_aurex_mvp"

    candidates = []
    if canary_exe_override:
        candidates.append(pathlib.Path(canary_exe_override))
    if environ.get("AUREX_CANARY_EXE"):
        candidates.append(pathlib.Path(environ["AUREX_CANARY_EXE"]))
    for build_dir in PRESET_BUILD_DIRS:
        candidates.append(root / build_dir / exe_name)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def write_oneapi_wrapper(wrapper_dir, cmd_args, setvars_path, *, is_win=None):
    """Create a UTF-8 safe oneAPI environment wrapper script (.bat on Windows, .sh on POSIX)."""
    win = IS_WIN if is_win is None else is_win
    wrapper_dir = pathlib.Path(wrapper_dir)
    str_args = [str(a) for a in cmd_args]

    if win:
        bat = wrapper_dir / "run_leased.bat"
        quoted = subprocess.list2cmdline(str_args)
        lines = [
            "@echo off",
            "chcp 65001 >nul",
        ]
        if setvars_path is not None:
            lines.append(f'call "{setvars_path}" --force >nul 2>&1')
        lines.append(quoted)
        bat.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
        return bat, ["cmd.exe", "/d", "/c", str(bat)]

    sh = wrapper_dir / "run_leased.sh"
    lines = [
        "#!/usr/bin/env bash",
        "set -e",
    ]
    if setvars_path is not None:
        lines.append(f"source {shlex.quote(str(setvars_path))} >/dev/null 2>&1")
    lines.append(f"exec {shlex.join(str_args)}")
    sh.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sh.chmod(0o700)
    bash = shutil.which("bash") or "/bin/bash"
    return sh, [bash, str(sh)]


def pid_alive(pid):
    if not pid or pid <= 0:
        return False
    if IS_WIN:
        p = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                           capture_output=True, text=True, errors="replace")
        return str(pid) in (p.stdout or "")
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def kill_tree(pid):
    if not pid or pid <= 0:
        return
    if IS_WIN:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                       capture_output=True, text=True, errors="replace")
        return
    pid_int = int(pid)
    try:
        pgid = os.getpgid(pid_int)
        os.killpg(pgid, signal.SIGTERM)
        time.sleep(0.2)
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            os.kill(pid_int, signal.SIGKILL)
        except OSError:
            pass


def sweep_orphan_gpu_processes(extra_names=()):
    """Clean up known transient collector or canary processes left behind after a hang."""
    if IS_WIN:
        targets = ["vtune.exe", "genrun.exe"] + [n for n in extra_names if n]
        killed = []
        for name in targets:
            p = subprocess.run(["taskkill", "/F", "/T", "/IM", name],
                               capture_output=True, text=True, errors="replace")
            if p.returncode == 0:
                killed.append(name)
        return killed

    pkill = shutil.which("pkill")
    if not pkill:
        return []
    targets = ["vtune", "genrun"] + [n for n in extra_names if n]
    killed = []
    for name in targets:
        p = subprocess.run([pkill, "-9", "-x", name],
                           capture_output=True, text=True, errors="replace")
        if p.returncode == 0:
            killed.append(name)
    return killed


def query_a770_pnp():
    """Return (instance_id, status_str, raw_text) for the Intel Arc A770 display adapter."""
    if IS_WIN:
        p = subprocess.run(["pnputil", "/enum-devices", "/class", "Display"],
                           capture_output=True, text=True, errors="replace", timeout=15)
        out = p.stdout or ""
        blocks = re.split(r"\r?\n\r?\n+", out)
        for b in blocks:
            if A770_VEN_DEV.lower() in b.lower() or "Arc(TM) A770" in b:
                inst = re.search(r"Instance ID:\s+(\S+)", b)
                stat = re.search(r"Status:\s+(.+)", b)
                return (
                    inst.group(1).strip() if inst else "",
                    stat.group(1).strip() if stat else "Unknown",
                    b.strip(),
                )
        return "", "Missing", out.strip()[-400:]

    pci_root = pathlib.Path("/sys/bus/pci/devices")
    if pci_root.is_dir():
        for dev_dir in sorted(pci_root.iterdir()):
            try:
                vendor = (dev_dir / "vendor").read_text(encoding="utf-8").strip().lower()
                device = (dev_dir / "device").read_text(encoding="utf-8").strip().lower()
            except OSError:
                continue
            if vendor == A770_PCI_VENDOR and device == A770_PCI_DEVICE:
                driver_link = dev_dir / "driver"
                driver_name = driver_link.resolve().name if driver_link.exists() else "unbound"
                status = "Started" if driver_name != "unbound" else "Unbound"
                return dev_dir.name, status, f"pci={dev_dir.name} driver={driver_name}"
    return "", "Missing", "No Intel Arc A770 (8086:56a0) PCI device found under /sys/bus/pci/devices"


def recent_tdr_events(window_ms=60000):
    """Count recent display TDR reset events (Windows Event Log; not applicable on Linux)."""
    if not IS_WIN:
        return 0, "not applicable on Linux"
    q = f"*[System[Provider[@Name='Display'] and (EventID=4101) and TimeCreated[timediff(@SystemTime) <= {int(window_ms)}]]]"
    p = subprocess.run(["wevtutil", "qe", "System", "/q:" + q, "/f:text"],
                       capture_output=True, text=True, errors="replace", timeout=10)
    text = (p.stdout or "").strip()
    if not text:
        return 0, ""
    count = len(re.findall(r"Event\[\d+\]:", text)) or 1
    return count, text[-400:]


def run_gpu_canary(
    timeout=CANARY_TIMEOUT,
    *,
    setvars_override=None,
    oneapi_root_override=None,
    genrun_override=None,
    canary_bin_override=None,
    canary_exe_override=None,
):
    """Execute a sub-second compute dispatch on the A770 to verify the driver and command queue."""
    t0 = time.perf_counter()
    genrun_exe, canary_bin = resolve_genrun_canary(
        genrun_override=genrun_override,
        canary_bin_override=canary_bin_override,
    )
    if genrun_exe is not None and canary_bin is not None:
        cmd = [str(genrun_exe), str(canary_bin), "k_ops32",
               "--n", "64", "--local", "64", "--repeat", "1", "--expect", "none"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                               timeout=timeout, cwd=str(REPO))
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            out = (p.stdout or "") + "\n" + (p.stderr or "")
            ok = ("Arc(TM) A770" in out) and ("[bench] csv,k_ops32" in out)
            return ok, dt_ms, out.strip()[-300:]
        except subprocess.TimeoutExpired:
            sweep_orphan_gpu_processes(["genrun.exe" if IS_WIN else "genrun"])
            return False, round((time.perf_counter() - t0) * 1000.0, 2), "canary timeout (genrun)"

    aurex_canary = resolve_aurex_canary(canary_exe_override=canary_exe_override)
    if aurex_canary is not None:
        setvars = resolve_setvars(
            setvars_override=setvars_override,
            oneapi_root_override=oneapi_root_override,
        )
        wrapper_dir = None
        if setvars is not None:
            wrapper_dir = pathlib.Path(tempfile.mkdtemp(prefix="gpucanary-"))
            _, spawn_args = write_oneapi_wrapper(wrapper_dir, [str(aurex_canary)], setvars)
        else:
            spawn_args = [str(aurex_canary)]

        popen_kwargs = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if not IS_WIN:
            popen_kwargs["start_new_session"] = True
        p = subprocess.Popen(spawn_args, **popen_kwargs)
        try:
            out, err = p.communicate(timeout=timeout)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            combined = (out or "") + "\n" + (err or "")
            ok = p.returncode == 0
            return ok, dt_ms, combined.strip()[-300:]
        except subprocess.TimeoutExpired:
            kill_tree(p.pid)
            return False, round((time.perf_counter() - t0) * 1000.0, 2), "canary timeout (aurex)"
        finally:
            if wrapper_dir is not None and wrapper_dir.exists():
                for f in wrapper_dir.glob("*"):
                    f.unlink(missing_ok=True)
                try:
                    wrapper_dir.rmdir()
                except OSError:
                    pass

    return (
        False,
        0.0,
        "no canary binary found on disk (configure --canary-exe / AUREX_CANARY_EXE, "
        "AUREX_GENRUN + AUREX_CANARY_BIN, or build test_aurex_mvp under build/, build-aot/, or build-dg2/)",
    )


def check_health(**canary_kwargs):
    """Full driver + hardware health check: device state, recent TDR log, and live GPU kernel canary."""
    inst_id, pnp_status, _ = query_a770_pnp()
    tdr_count, tdr_tail = recent_tdr_events()
    pnp_ok = pnp_status.lower() == "started"
    canary_ok, canary_ms, canary_note = (False, 0.0, "skipped (GPU device not Started)")
    if pnp_ok:
        canary_ok, canary_ms, canary_note = run_gpu_canary(**canary_kwargs)
    healthy = pnp_ok and canary_ok
    return {
        "healthy": healthy,
        "checked_at": now_iso(),
        "instance_id": inst_id,
        "pnp_status": pnp_status,
        "recent_tdr_events": tdr_count,
        "tdr_note": tdr_tail,
        "canary_ok": canary_ok,
        "canary_ms": canary_ms,
        "canary_note": canary_note,
    }


def restart_a770_driver(instance_id):
    """Attempt PnP restart of the A770 adapter (Windows Administrator privilege required)."""
    if not IS_WIN:
        return False, "automated driver restart is not supported on Linux; reset the GPU or reload xe/i915 manually"
    if not instance_id:
        instance_id, _, _ = query_a770_pnp()
    if not instance_id:
        return False, "A770 instance_id not found in PnP"
    p = subprocess.run(["pnputil", "/restart-device", instance_id],
                       capture_output=True, text=True, errors="replace", timeout=30)
    out = ((p.stdout or "") + "\n" + (p.stderr or "")).strip()
    if p.returncode == 0:
        return True, f"pnputil /restart-device succeeded: {out[-200:]}"
    p_dis = subprocess.run(["pnputil", "/disable-device", instance_id],
                           capture_output=True, text=True, errors="replace", timeout=30)
    time.sleep(2.0)
    p_en = subprocess.run(["pnputil", "/enable-device", instance_id],
                          capture_output=True, text=True, errors="replace", timeout=30)
    out2 = ((p_dis.stdout or "") + "\n" + (p_en.stdout or "")).strip()
    return p_en.returncode == 0, f"disable+enable rc={p_en.returncode}: {out2[-200:]}"


def trip_circuit_breaker(reason, health, owner="", cmd=""):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "tripped": True,
        "tripped_at": now_iso(),
        "reason": reason,
        "owner": owner,
        "cmd": cmd,
        "health": health,
    }
    BREAKER_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                            encoding="utf-8", newline="\n")
    append_history({"event": "circuit_breaker_tripped", **payload})
    return payload


def recover_gpu(owner="", cmd="", failed_pid=None, extra_kill_names=(), canary_kwargs=None):
    """Run the 3-tier recovery ladder after a hang or failed pre-flight health check."""
    ck = canary_kwargs or {}
    if failed_pid:
        kill_tree(failed_pid)
    killed = sweep_orphan_gpu_processes(extra_kill_names)
    time.sleep(TDR_SETTLE_SEC)
    h1 = check_health(**ck)
    if h1["healthy"]:
        rec = {"recovered": True, "tier": "tier1_process_purge", "killed": killed, "health": h1}
        append_history({"event": "gpu_recovered", "owner": owner, "cmd": cmd, **rec})
        return rec

    inst_id = h1.get("instance_id", "")
    ok_restart, restart_note = restart_a770_driver(inst_id)
    time.sleep(RESTART_SETTLE_SEC)
    sweep_orphan_gpu_processes(extra_kill_names)
    h2 = check_health(**ck)
    if h2["healthy"]:
        rec = {
            "recovered": True,
            "tier": "tier2_driver_restart",
            "restart_ok": ok_restart,
            "restart_note": restart_note,
            "health": h2,
        }
        append_history({"event": "gpu_recovered", "owner": owner, "cmd": cmd, **rec})
        return rec

    breaker = trip_circuit_breaker(
        reason=f"Tier-1 and Tier-2 recovery failed ({restart_note})",
        health=h2,
        owner=owner,
        cmd=cmd,
    )
    return {"recovered": False, "tier": "tier3_circuit_breaker", "breaker": breaker, "health": h2}


def _try_lock_file(fh):
    if IS_WIN:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_file(fh):
    if IS_WIN:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def _file_mutex(wait_timeout=DEFAULT_WAIT_TIMEOUT, allow_breaker_open=False):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fh = LOCK_FILE.open("a+b")
    fh.seek(0, os.SEEK_END)
    if fh.tell() == 0:
        fh.write(b"L")
        fh.flush()
    t0 = time.monotonic()
    while True:
        try:
            _try_lock_file(fh)
            break
        except OSError:
            if not allow_breaker_open and BREAKER_FILE.exists():
                fh.close()
                raise RuntimeError(f"GPU circuit breaker is OPEN: see {BREAKER_FILE}")
            if STATE_FILE.exists():
                try:
                    st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                    holder_pid = int(st.get("holder_pid", 0))
                    exp = float(st.get("expires_epoch", 0))
                    if holder_pid and (not pid_alive(holder_pid) or (exp and time.time() > exp)):
                        kill_tree(holder_pid)
                except (OSError, ValueError, json.JSONDecodeError):
                    pass
            if (time.monotonic() - t0) > wait_timeout:
                fh.close()
                raise TimeoutError(f"timed out waiting for GPU lease after {wait_timeout}s")
            time.sleep(0.4)
    try:
        yield round((time.monotonic() - t0) * 1000.0, 1)
    finally:
        try:
            _unlock_file(fh)
        except OSError:
            pass
        fh.close()


@contextlib.contextmanager
def lease(owner="anonymous", cmd_label="", run_timeout=DEFAULT_RUN_TIMEOUT,
          wait_timeout=DEFAULT_WAIT_TIMEOUT, cooldown=DEFAULT_COOLDOWN, preflight=True,
          canary_kwargs=None):
    """Acquire an exclusive GPU lease with pre-flight health check and automatic release."""
    ck = canary_kwargs or {}
    if BREAKER_FILE.exists():
        raise RuntimeError(f"GPU circuit breaker is OPEN: {BREAKER_FILE.read_text(encoding='utf-8')}")
    with _file_mutex(wait_timeout=wait_timeout) as wait_ms:
        if BREAKER_FILE.exists():
            raise RuntimeError(f"GPU circuit breaker is OPEN: {BREAKER_FILE.read_text(encoding='utf-8')}")
        health = None
        if preflight:
            health = check_health(**ck)
            if not health["healthy"]:
                rec = recover_gpu(owner=owner, cmd=cmd_label or "preflight", canary_kwargs=ck)
                if not rec["recovered"]:
                    raise RuntimeError(f"GPU unhealthy before lease and recovery failed: {rec}")
                health = rec["health"]
        t_start = time.monotonic()
        state = {
            "status": "leased",
            "owner": owner,
            "holder_pid": os.getpid(),
            "cmd": cmd_label,
            "acquired_at": now_iso(),
            "wait_ms": wait_ms,
            "run_timeout_sec": run_timeout,
            "expires_epoch": round(time.time() + run_timeout + 30.0, 2),
            "preflight_canary_ms": health["canary_ms"] if health else None,
        }
        STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=1) + "\n",
                              encoding="utf-8", newline="\n")
        status_out = "released"
        try:
            yield state
        except Exception as exc:
            status_out = f"error:{type(exc).__name__}"
            raise
        finally:
            run_ms = round((time.monotonic() - t_start) * 1000.0, 1)
            if cooldown > 0:
                time.sleep(cooldown)
            idle_state = {
                "status": "idle",
                "last_owner": owner,
                "last_cmd": cmd_label,
                "released_at": now_iso(),
                "last_wait_ms": wait_ms,
                "last_run_ms": run_ms,
                "last_outcome": status_out,
            }
            STATE_FILE.write_text(json.dumps(idle_state, ensure_ascii=False, indent=1) + "\n",
                                  encoding="utf-8", newline="\n")
            append_history({
                "event": "lease_completed",
                "owner": owner,
                "cmd": cmd_label,
                "acquired_at": state["acquired_at"],
                "released_at": idle_state["released_at"],
                "wait_ms": wait_ms,
                "run_ms": run_ms,
                "outcome": status_out,
                "preflight_canary_ms": state["preflight_canary_ms"],
            })


def run_leased_command(cmd_args, owner="cli", run_timeout=DEFAULT_RUN_TIMEOUT,
                       wait_timeout=DEFAULT_WAIT_TIMEOUT, cooldown=DEFAULT_COOLDOWN,
                       use_oneapi=False, setvars_override=None, oneapi_root_override=None,
                       canary_kwargs=None):
    """Run an external command under an exclusive GPU lease with watchdog and hang recovery."""
    cmd_label = " ".join(str(x) for x in cmd_args)
    exe_leaf = pathlib.Path(cmd_args[0]).name if cmd_args else ""
    ignored_shells = {"python.exe", "python", "python3", "cmd.exe", "powershell.exe", "pwsh", "bash", "sh"}
    extra_names = [exe_leaf] if exe_leaf and exe_leaf.lower() not in ignored_shells else []
    ck = dict(canary_kwargs or {})
    if setvars_override is not None:
        ck.setdefault("setvars_override", setvars_override)
    if oneapi_root_override is not None:
        ck.setdefault("oneapi_root_override", oneapi_root_override)

    try:
        with lease(owner=owner, cmd_label=cmd_label, run_timeout=run_timeout,
                   wait_timeout=wait_timeout, cooldown=cooldown, canary_kwargs=ck) as st:
            wrapper_dir = None
            if use_oneapi:
                setvars = resolve_setvars(
                    setvars_override=setvars_override,
                    oneapi_root_override=oneapi_root_override,
                )
                if setvars is None:
                    raise RuntimeError(
                        "oneAPI setvars script not found; pass --oneapi-root / --setvars "
                        "or set ONEAPI_ROOT / AUREX_SETVARS"
                    )
                wrapper_dir = pathlib.Path(tempfile.mkdtemp(prefix="gpulease-"))
                _, spawn_args = write_oneapi_wrapper(wrapper_dir, cmd_args, setvars)
            else:
                spawn_args = [str(x) for x in cmd_args]

            popen_kwargs = {
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
            }
            if not IS_WIN:
                popen_kwargs["start_new_session"] = True
            p = subprocess.Popen(spawn_args, **popen_kwargs)
            st["child_pid"] = p.pid
            STATE_FILE.write_text(json.dumps(st, ensure_ascii=False, indent=1) + "\n",
                                  encoding="utf-8", newline="\n")
            try:
                out, err = p.communicate(timeout=run_timeout)
                if out:
                    sys.stdout.write(out)
                if err:
                    sys.stderr.write(err)
                if p.returncode != 0:
                    post = check_health(**ck)
                    if not post["healthy"]:
                        rec = recover_gpu(owner=owner, cmd=cmd_label, failed_pid=p.pid,
                                          extra_kill_names=extra_names, canary_kwargs=ck)
                        sys.stderr.write(f"\n[gpu_lease] post-failure recovery: {json.dumps(rec)}\n")
                        if not rec["recovered"]:
                            return EXIT_BREAKER_OPEN
                return p.returncode
            except subprocess.TimeoutExpired:
                sys.stderr.write(f"\n[gpu_lease] TIMEOUT after {run_timeout}s on `{cmd_label}`; "
                                 f"initiating hang recovery...\n")
                rec = recover_gpu(owner=owner, cmd=cmd_label, failed_pid=p.pid,
                                  extra_kill_names=extra_names, canary_kwargs=ck)
                sys.stderr.write(f"[gpu_lease] recovery result: {json.dumps(rec)}\n")
                return EXIT_TIMEOUT_RECOVERED if rec["recovered"] else EXIT_BREAKER_OPEN
            finally:
                if wrapper_dir and wrapper_dir.exists():
                    for f in wrapper_dir.glob("*"):
                        f.unlink(missing_ok=True)
                    try:
                        wrapper_dir.rmdir()
                    except OSError:
                        pass
    except RuntimeError as exc:
        sys.stderr.write(f"[gpu_lease] REFUSED: {exc}\n")
        return EXIT_BREAKER_OPEN


def reset_or_recover(owner="cli", wait_timeout=DEFAULT_WAIT_TIMEOUT, canary_kwargs=None):
    """Hold _file_mutex before unlinking BREAKER_FILE and running recovery."""
    with _file_mutex(wait_timeout=wait_timeout, allow_breaker_open=True):
        BREAKER_FILE.unlink(missing_ok=True)
        return recover_gpu(owner=owner, cmd="manual-reset", canary_kwargs=canary_kwargs)


def build_parser():
    ap = argparse.ArgumentParser(description="Cross-platform FIFO GPU lease broker with hang detection & recovery")
    ap.add_argument("--owner", default="cli", help="task or probe name requesting the GPU")
    ap.add_argument("--timeout", type=float, default=DEFAULT_RUN_TIMEOUT,
                    help="max seconds the command may hold the GPU before hang recovery fires")
    ap.add_argument("--wait-timeout", type=float, default=DEFAULT_WAIT_TIMEOUT,
                    help="max seconds to wait in the FIFO queue")
    ap.add_argument("--cooldown", type=float, default=DEFAULT_COOLDOWN,
                    help="cooldown seconds after releasing the GPU")
    ap.add_argument("--oneapi", action="store_true",
                    help="source Intel oneAPI setvars.bat / setvars.sh before launching the command")
    ap.add_argument("--oneapi-root", default=None,
                    help="override Intel oneAPI root directory (or set ONEAPI_ROOT)")
    ap.add_argument("--setvars", default=None,
                    help="explicit path to setvars.bat or setvars.sh (or set AUREX_SETVARS)")
    ap.add_argument("--genrun", default=None,
                    help="explicit path to genrun binary (or set AUREX_GENRUN)")
    ap.add_argument("--canary-bin", default=None,
                    help="explicit path to genrun canary binary (or set AUREX_CANARY_BIN)")
    ap.add_argument("--canary-exe", default=None,
                    help="explicit path to Aurex canary executable (or set AUREX_CANARY_EXE)")
    ap.add_argument("--health", action="store_true",
                    help="run device + TDR + live GPU canary check and print JSON")
    ap.add_argument("--status", action="store_true",
                    help="print current lease state, circuit breaker state, and recent history")
    ap.add_argument("--recover", action="store_true",
                    help="force the 3-tier recovery ladder and reset the circuit breaker if healthy")
    ap.add_argument("--reset", action="store_true",
                    help="clear circuit breaker and stale lease state after verifying GPU health")
    ap.add_argument("cmd", nargs=argparse.REMAINDER,
                    help="command to run under GPU lease (prefix with `--`)")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    canary_kwargs = {
        "setvars_override": args.setvars,
        "oneapi_root_override": args.oneapi_root,
        "genrun_override": args.genrun,
        "canary_bin_override": args.canary_bin,
        "canary_exe_override": args.canary_exe,
    }

    if args.health:
        h = check_health(**canary_kwargs)
        print(json.dumps(h, ensure_ascii=False, indent=1))
        return 0 if h["healthy"] else 1

    if args.recover or args.reset:
        rec = reset_or_recover(
            owner=args.owner,
            wait_timeout=args.wait_timeout,
            canary_kwargs=canary_kwargs,
        )
        print(json.dumps(rec, ensure_ascii=False, indent=1))
        return 0 if rec["recovered"] else EXIT_BREAKER_OPEN

    if args.status:
        state = json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.exists() else {"status": "idle"}
        breaker = json.loads(BREAKER_FILE.read_text(encoding="utf-8")) if BREAKER_FILE.exists() else {"tripped": False}
        hist = []
        if HISTORY_FILE.exists():
            lines = [ln for ln in HISTORY_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
            hist = [json.loads(ln) for ln in lines[-5:]]
        print(json.dumps({"lease": state, "circuit_breaker": breaker, "recent_history": hist},
                         ensure_ascii=False, indent=1))
        return 0

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("pass `-- <command>` or one of --health / --status / --recover / --reset")
    return run_leased_command(
        cmd,
        owner=args.owner,
        run_timeout=args.timeout,
        wait_timeout=args.wait_timeout,
        cooldown=args.cooldown,
        use_oneapi=args.oneapi,
        setvars_override=args.setvars,
        oneapi_root_override=args.oneapi_root,
        canary_kwargs=canary_kwargs,
    )


if __name__ == "__main__":
    sys.exit(main())
