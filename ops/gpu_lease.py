#!/usr/bin/env python
"""ops/gpu_lease.py - FIFO GPU lease broker with driver health canary and hang recovery.

Serialises GPU measurements across parallel tasks/subagents while leaving CPU compilation,
static analysis, and doc generation concurrent. Before granting a lease and after any timeout or
abnormal exit, the broker verifies that the Intel Arc A770 driver is responsive and escalates
through an automated recovery ladder when a kernel hang or WDDM TDR leaves the device wedged:

* Pre-flight and post-run health check: inspects the PnP device status via `pnputil`, scans recent
  Windows System events for display driver resets, and dispatches a sub-second compute canary on
  the A770 when available.
* Tier-A recovery (process-tree purge): kills the timed-out process tree with `taskkill /F /T`,
  sweeps orphaned collector processes, waits for WDDM TDR settle, and re-runs the canary.
* Tier-B recovery (driver restart): if the canary still fails, issues `pnputil /restart-device`
  (falling back to disable/enable) on the A770 PCI instance and re-tests the canary.
* Tier-C circuit breaker: if the device remains unresponsive after driver restart, writes
  `ops/out/gpu_circuit_breaker.json` and fails fast for all queued workers so no agent keeps
  hammering a wedged card until the orchestrator or operator intervenes.

Usage:
    python ops/gpu_lease.py --health
    python ops/gpu_lease.py --status
    python ops/gpu_lease.py --reset
    python ops/gpu_lease.py --owner probe_name --oneapi -- cmd args...
"""
import argparse
import contextlib
import datetime
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

if sys.platform == "win32":
    import msvcrt
else:
    msvcrt = None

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
DEFAULT_ONEAPI_ROOT = r"C:\Program Files (x86)\Intel\oneAPI"


def _default_setvars():
    if os.environ.get("AUREX_SETVARS"):
        return os.environ["AUREX_SETVARS"]
    oneapi_root = os.environ.get("ONEAPI_ROOT")
    if oneapi_root:
        return str(pathlib.Path(oneapi_root) / "setvars.bat")
    return str(pathlib.Path(DEFAULT_ONEAPI_ROOT) / "setvars.bat")


def _env_path(name):
    val = os.environ.get(name)
    return pathlib.Path(val) if val else None


SETVARS = _default_setvars()
GENRUN = REPO / "tools" / "genrun" / "genrun.exe"
CANARY_BIN = REPO / "probes" / "076-eu-metrics" / "work" / "count_loop.bin_dg2.bin"
AUREX_CANARY_EXE = _env_path("AUREX_CANARY_EXE")
ARC_ISA_GENRUN = _env_path("AUREX_GENRUN")
ARC_ISA_CANARY_BIN = _env_path("AUREX_CANARY_BIN")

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


def pid_alive(pid):
    if not pid or pid <= 0:
        return False
    p = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                       capture_output=True, text=True, errors="replace")
    return str(pid) in (p.stdout or "")


def kill_tree(pid):
    if not pid or pid <= 0:
        return
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                   capture_output=True, text=True, errors="replace")


def sweep_orphan_gpu_processes(extra_names=()):
    """Clean up known transient collector or canary processes left behind after a hang."""
    targets = ["vtune.exe", "genrun.exe"] + [n for n in extra_names if n]
    killed = []
    for name in targets:
        p = subprocess.run(["taskkill", "/F", "/T", "/IM", name],
                           capture_output=True, text=True, errors="replace")
        if p.returncode == 0:
            killed.append(name)
    return killed


def query_a770_pnp():
    """Return (instance_id, status_str, raw_text) for the Intel Arc A770 display adapter."""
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


def recent_tdr_events(window_ms=60000):
    """Count recent Windows Display TDR reset events in the System event log."""
    q = f"*[System[Provider[@Name='Display'] and (EventID=4101) and TimeCreated[timediff(@SystemTime) <= {int(window_ms)}]]]"
    p = subprocess.run(["wevtutil", "qe", "System", "/q:" + q, "/f:text"],
                       capture_output=True, text=True, errors="replace", timeout=10)
    text = (p.stdout or "").strip()
    if not text:
        return 0, ""
    count = len(re.findall(r"Event\[\d+\]:", text)) or 1
    return count, text[-400:]


def _require_windows(operation):
    if sys.platform != "win32" or msvcrt is None:
        raise RuntimeError(
            f"ops/gpu_lease.py {operation} requires Windows (msvcrt/pnputil/taskkill); "
            f"current platform is '{sys.platform}'. Only --help and --status are supported on non-Windows hosts."
        )


def resolve_setvars(override=None):
    if override:
        return str(override)
    if os.environ.get("AUREX_SETVARS"):
        return os.environ["AUREX_SETVARS"]
    if os.environ.get("ONEAPI_ROOT"):
        return str(pathlib.Path(os.environ["ONEAPI_ROOT"]) / "setvars.bat")
    return str(SETVARS)


def resolve_genrun_canary(genrun=None, canary_bin=None):
    ext_genrun = pathlib.Path(genrun) if genrun else (_env_path("AUREX_GENRUN") or ARC_ISA_GENRUN)
    ext_canary = pathlib.Path(canary_bin) if canary_bin else (_env_path("AUREX_CANARY_BIN") or ARC_ISA_CANARY_BIN)
    if ext_genrun is not None and ext_canary is not None and ext_genrun.exists() and ext_canary.exists():
        return ext_genrun, ext_canary
    if GENRUN.exists() and CANARY_BIN.exists():
        return GENRUN, CANARY_BIN
    return None, None


def resolve_aurex_canary_exe(override=None):
    if override:
        p = pathlib.Path(override)
        return p if p.exists() else None
    env_exe = _env_path("AUREX_CANARY_EXE")
    if env_exe is not None:
        return env_exe if env_exe.exists() else None
    if AUREX_CANARY_EXE is not None:
        p = pathlib.Path(AUREX_CANARY_EXE)
        return p if p.exists() else None
    for candidate in (
        REPO / "build" / "test_aurex_mvp.exe",
        REPO / "build-aot" / "test_aurex_mvp.exe",
    ):
        if candidate.exists():
            return candidate
    return None


def _write_batch_wrapper(bat_path, commands):
    """Write a UTF-8 batch wrapper with CP 65001 enabled so non-ASCII paths work safely."""
    content = "\r\n".join(["@echo off", "chcp 65001 >nul", *commands]) + "\r\n"
    bat_path.write_text(content, encoding="utf-8")
    return bat_path


def run_gpu_canary(timeout=CANARY_TIMEOUT, setvars=None, genrun=None, canary_bin=None, aurex_canary_exe=None):
    """Execute a sub-second compute dispatch on the A770 to verify the driver and command queue."""
    t0 = time.perf_counter()
    genrun_exe, resolved_canary_bin = resolve_genrun_canary(genrun=genrun, canary_bin=canary_bin)
    if genrun_exe is not None and resolved_canary_bin is not None:
        cmd = [str(genrun_exe), str(resolved_canary_bin), "k_ops32",
               "--n", "64", "--local", "64", "--repeat", "1", "--expect", "none"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                               timeout=timeout, cwd=str(REPO))
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            out = (p.stdout or "") + "\n" + (p.stderr or "")
            ok = ("Arc(TM) A770" in out) and ("[bench] csv,k_ops32" in out)
            return ok, dt_ms, out.strip()[-300:]
        except subprocess.TimeoutExpired:
            sweep_orphan_gpu_processes(["genrun.exe"])
            return False, round((time.perf_counter() - t0) * 1000.0, 2), "canary timeout (genrun)"
    canary_exe = resolve_aurex_canary_exe(override=aurex_canary_exe)
    if canary_exe is not None:
        bat_dir = pathlib.Path(tempfile.mkdtemp(prefix="gpucanary-"))
        bat = bat_dir / "canary.bat"
        resolved_setvars = resolve_setvars(override=setvars)
        _write_batch_wrapper(
            bat,
            [
                f'call "{resolved_setvars}" >nul 2>&1',
                f'"{canary_exe}"',
            ],
        )
        p = subprocess.Popen([str(bat)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, encoding="utf-8", errors="replace")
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
            try:
                bat.unlink(missing_ok=True)
                bat_dir.rmdir()
            except OSError:
                pass
    return (
        False,
        0.0,
        "no canary binary found on disk (searched AUREX_GENRUN/AUREX_CANARY_BIN, "
        "AUREX_CANARY_EXE, build/test_aurex_mvp.exe, build-aot/test_aurex_mvp.exe)",
    )


def check_health():
    """Full driver + hardware health check: PnP state, recent TDR log, and live GPU kernel canary."""
    inst_id, pnp_status, _ = query_a770_pnp()
    tdr_count, tdr_tail = recent_tdr_events()
    pnp_ok = pnp_status.lower() == "started"
    canary_ok, canary_ms, canary_note = (False, 0.0, "skipped (PnP not Started)")
    if pnp_ok:
        canary_ok, canary_ms, canary_note = run_gpu_canary()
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
    """Attempt PnP restart of the A770 adapter (requires Administrator privilege)."""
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


def recover_gpu(owner="", cmd="", failed_pid=None, extra_kill_names=()):
    """Run the 3-tier recovery ladder after a hang or failed pre-flight health check."""
    if failed_pid:
        kill_tree(failed_pid)
    killed = sweep_orphan_gpu_processes(extra_kill_names)
    time.sleep(TDR_SETTLE_SEC)
    h1 = check_health()
    if h1["healthy"]:
        rec = {"recovered": True, "tier": "tier1_process_purge", "killed": killed, "health": h1}
        append_history({"event": "gpu_recovered", "owner": owner, "cmd": cmd, **rec})
        return rec

    inst_id = h1.get("instance_id", "")
    ok_restart, restart_note = restart_a770_driver(inst_id)
    time.sleep(RESTART_SETTLE_SEC)
    sweep_orphan_gpu_processes(extra_kill_names)
    h2 = check_health()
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


@contextlib.contextmanager
def _file_mutex(wait_timeout=DEFAULT_WAIT_TIMEOUT, allow_open_breaker=False):
    _require_windows("file mutex locking")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fh = LOCK_FILE.open("a+b")
    fh.seek(0, os.SEEK_END)
    if fh.tell() == 0:
        fh.write(b"L")
        fh.flush()
    t0 = time.monotonic()
    while True:
        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            break
        except OSError:
            if not allow_open_breaker and BREAKER_FILE.exists():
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
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        fh.close()


@contextlib.contextmanager
def lease(owner="anonymous", cmd_label="", run_timeout=DEFAULT_RUN_TIMEOUT,
          wait_timeout=DEFAULT_WAIT_TIMEOUT, cooldown=DEFAULT_COOLDOWN, preflight=True):
    """Acquire an exclusive GPU lease with pre-flight health check and automatic release."""
    if BREAKER_FILE.exists():
        raise RuntimeError(f"GPU circuit breaker is OPEN: {BREAKER_FILE.read_text(encoding='utf-8')}")
    with _file_mutex(wait_timeout=wait_timeout) as wait_ms:
        if BREAKER_FILE.exists():
            raise RuntimeError(f"GPU circuit breaker is OPEN: {BREAKER_FILE.read_text(encoding='utf-8')}")
        health = None
        if preflight:
            health = check_health()
            if not health["healthy"]:
                rec = recover_gpu(owner=owner, cmd=cmd_label or "preflight")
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


def reset_and_recover(owner="cli", wait_timeout=DEFAULT_WAIT_TIMEOUT):
    """Acquire _file_mutex before clearing BREAKER_FILE and running recovery."""
    with _file_mutex(wait_timeout=wait_timeout, allow_open_breaker=True):
        BREAKER_FILE.unlink(missing_ok=True)
        return recover_gpu(owner=owner, cmd="manual-reset")


def run_leased_command(cmd_args, owner="cli", run_timeout=DEFAULT_RUN_TIMEOUT,
                       wait_timeout=DEFAULT_WAIT_TIMEOUT, cooldown=DEFAULT_COOLDOWN,
                       use_oneapi=False, setvars=None):
    """Run an external command under an exclusive GPU lease with watchdog and hang recovery."""
    cmd_label = " ".join(str(x) for x in cmd_args)
    exe_leaf = pathlib.Path(cmd_args[0]).name if cmd_args else ""
    extra_names = [exe_leaf] if exe_leaf.lower().endswith(".exe") and exe_leaf.lower() not in (
        "python.exe", "cmd.exe", "powershell.exe"
    ) else []

    try:
        with lease(owner=owner, cmd_label=cmd_label, run_timeout=run_timeout,
                   wait_timeout=wait_timeout, cooldown=cooldown) as st:
            bat_dir = None
            if use_oneapi:
                bat_dir = pathlib.Path(tempfile.mkdtemp(prefix="gpulease-"))
                bat = bat_dir / "run_leased.bat"
                quoted = " ".join(f'"{a}"' if (" " in str(a) and not str(a).startswith('"')) else str(a)
                                  for a in cmd_args)
                resolved_setvars = resolve_setvars(override=setvars)
                _write_batch_wrapper(
                    bat,
                    [
                        f'call "{resolved_setvars}" >nul 2>&1',
                        quoted,
                    ],
                )
                spawn_args = [str(bat)]
            else:
                spawn_args = [str(x) for x in cmd_args]

            p = subprocess.Popen(spawn_args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 text=True, encoding="utf-8", errors="replace")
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
                    post = check_health()
                    if not post["healthy"]:
                        rec = recover_gpu(owner=owner, cmd=cmd_label, failed_pid=p.pid,
                                          extra_kill_names=extra_names)
                        sys.stderr.write(f"\n[gpu_lease] post-failure recovery: {json.dumps(rec)}\n")
                        if not rec["recovered"]:
                            return EXIT_BREAKER_OPEN
                return p.returncode
            except subprocess.TimeoutExpired:
                sys.stderr.write(f"\n[gpu_lease] TIMEOUT after {run_timeout}s on `{cmd_label}`; "
                                 f"initiating hang recovery...\n")
                rec = recover_gpu(owner=owner, cmd=cmd_label, failed_pid=p.pid,
                                  extra_kill_names=extra_names)
                sys.stderr.write(f"[gpu_lease] recovery result: {json.dumps(rec)}\n")
                return EXIT_TIMEOUT_RECOVERED if rec["recovered"] else EXIT_BREAKER_OPEN
            finally:
                if bat_dir and bat_dir.exists():
                    for f in bat_dir.glob("*"):
                        f.unlink(missing_ok=True)
                    try:
                        bat_dir.rmdir()
                    except OSError:
                        pass
    except RuntimeError as exc:
        sys.stderr.write(f"[gpu_lease] REFUSED: {exc}\n")
        return EXIT_BREAKER_OPEN


def main(argv=None):
    global SETVARS, ARC_ISA_GENRUN, ARC_ISA_CANARY_BIN, AUREX_CANARY_EXE
    ap = argparse.ArgumentParser(description="FIFO GPU lease broker with hang detection & recovery")
    ap.add_argument("--owner", default="cli", help="task or probe name requesting the GPU")
    ap.add_argument("--timeout", type=float, default=DEFAULT_RUN_TIMEOUT,
                    help="max seconds the command may hold the GPU before hang recovery fires")
    ap.add_argument("--wait-timeout", type=float, default=DEFAULT_WAIT_TIMEOUT,
                    help="max seconds to wait in the FIFO queue")
    ap.add_argument("--cooldown", type=float, default=DEFAULT_COOLDOWN,
                    help="cooldown seconds after releasing the GPU")
    ap.add_argument("--oneapi", action="store_true",
                    help="source oneAPI setvars.bat before launching the command")
    ap.add_argument("--setvars", default=None,
                    help="path to Intel oneAPI setvars.bat (overrides AUREX_SETVARS / ONEAPI_ROOT)")
    ap.add_argument("--genrun", default=None,
                    help="path to genrun.exe canary runner (overrides AUREX_GENRUN)")
    ap.add_argument("--canary-bin", default=None,
                    help="path to genrun canary binary (overrides AUREX_CANARY_BIN)")
    ap.add_argument("--canary-exe", default=None,
                    help="path to Aurex canary executable (overrides AUREX_CANARY_EXE)")
    ap.add_argument("--health", action="store_true",
                    help="run PnP + TDR + live GPU canary check and print JSON")
    ap.add_argument("--status", action="store_true",
                    help="print current lease state, circuit breaker state, and recent history")
    ap.add_argument("--recover", action="store_true",
                    help="force the 3-tier recovery ladder and reset the circuit breaker if healthy")
    ap.add_argument("--reset", action="store_true",
                    help="clear circuit breaker and stale lease state after verifying GPU health")
    ap.add_argument("cmd", nargs=argparse.REMAINDER,
                    help="command to run under GPU lease (prefix with `--`)")
    args = ap.parse_args(argv)

    if args.setvars:
        SETVARS = args.setvars
    if args.genrun:
        ARC_ISA_GENRUN = pathlib.Path(args.genrun)
    if args.canary_bin:
        ARC_ISA_CANARY_BIN = pathlib.Path(args.canary_bin)
    if args.canary_exe:
        AUREX_CANARY_EXE = pathlib.Path(args.canary_exe)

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

    if args.health:
        try:
            _require_windows("--health")
        except RuntimeError as exc:
            sys.stderr.write(f"[gpu_lease] ERROR: {exc}\n")
            return 2
        h = check_health()
        print(json.dumps(h, ensure_ascii=False, indent=1))
        return 0 if h["healthy"] else 1

    if args.recover or args.reset:
        try:
            _require_windows("--recover/--reset")
        except RuntimeError as exc:
            sys.stderr.write(f"[gpu_lease] ERROR: {exc}\n")
            return 2
        rec = reset_and_recover(owner=args.owner, wait_timeout=args.wait_timeout)
        print(json.dumps(rec, ensure_ascii=False, indent=1))
        return 0 if rec["recovered"] else EXIT_BREAKER_OPEN

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("pass `-- <command>` or one of --health / --status / --recover / --reset")
    try:
        _require_windows("live GPU lease execution")
    except RuntimeError as exc:
        sys.stderr.write(f"[gpu_lease] ERROR: {exc}\n")
        return 2
    return run_leased_command(
        cmd,
        owner=args.owner,
        run_timeout=args.timeout,
        wait_timeout=args.wait_timeout,
        cooldown=args.cooldown,
        use_oneapi=args.oneapi,
        setvars=args.setvars,
    )


if __name__ == "__main__":
    sys.exit(main())
