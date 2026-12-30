"""Cross-platform unit tests for ops/gpu_lease.py (runs on Linux and Windows with zero skips)."""

from __future__ import annotations

import importlib.util
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
GPU_LEASE_PATH = REPO_ROOT / "ops" / "gpu_lease.py"


def _load_gpu_lease_module():
    """Import ops/gpu_lease.py cleanly on both Windows and non-Windows hosts."""
    if "aurex_gpu_lease_under_test" in sys.modules:
        return sys.modules["aurex_gpu_lease_under_test"]

    injected_msvcrt = False
    if "msvcrt" not in sys.modules:
        try:
            import msvcrt  # noqa: F401
        except ImportError:
            stub = types.ModuleType("msvcrt")
            stub.LK_NBLCK = 2
            stub.LK_UNLCK = 0
            stub.locking = lambda fd, mode, nbytes: None
            sys.modules["msvcrt"] = stub
            injected_msvcrt = True

    spec = importlib.util.spec_from_file_location("aurex_gpu_lease_under_test", GPU_LEASE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["aurex_gpu_lease_under_test"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        if injected_msvcrt:
            sys.modules.pop("msvcrt", None)
    return mod


gpu_lease = _load_gpu_lease_module()


class _FakeMsvcrt:
    """Deterministic in-memory stand-in for msvcrt.locking."""

    LK_NBLCK = 2
    LK_UNLCK = 0

    def __init__(self, fail_first_n: int = 0):
        self.fail_first_n = fail_first_n
        self.calls: list[tuple[int, int, int]] = []
        self.locked = False

    def locking(self, fd: int, mode: int, nbytes: int) -> None:
        self.calls.append((fd, mode, nbytes))
        if mode == self.LK_NBLCK:
            if self.fail_first_n > 0:
                self.fail_first_n -= 1
                raise OSError("Resource temporarily unavailable")
            self.locked = True
        elif mode == self.LK_UNLCK:
            self.locked = False


class _FakePopen:
    def __init__(self, pid: int = 4321, returncode: int = 0, stdout: str = "", stderr: str = "",
                 timeout_on_communicate: bool = False):
        self.pid = pid
        self.returncode = returncode
        self._stdout = stdout
        self._stderr = stderr
        self._timeout = timeout_on_communicate

    def communicate(self, timeout=None):
        if self._timeout:
            raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)
        return self._stdout, self._stderr


class TestGpuLease(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = pathlib.Path(self._tmp.name)
        self.out_dir = self.tmp_path / "ops_out"
        self.patches = [
            mock.patch.object(gpu_lease, "OUT_DIR", self.out_dir),
            mock.patch.object(gpu_lease, "LOCK_FILE", self.out_dir / "gpu_lease.lock"),
            mock.patch.object(gpu_lease, "STATE_FILE", self.out_dir / "gpu_lease.json"),
            mock.patch.object(gpu_lease, "BREAKER_FILE", self.out_dir / "gpu_circuit_breaker.json"),
            mock.patch.object(gpu_lease, "HISTORY_FILE", self.out_dir / "gpu_lease_history.jsonl"),
            mock.patch.object(gpu_lease, "GENRUN", self.tmp_path / "missing_genrun.exe"),
            mock.patch.object(gpu_lease, "CANARY_BIN", self.tmp_path / "missing_canary.bin"),
            mock.patch.object(gpu_lease, "ARC_ISA_GENRUN", self.tmp_path / "missing_arc_genrun.exe"),
            mock.patch.object(gpu_lease, "ARC_ISA_CANARY_BIN", self.tmp_path / "missing_arc_canary.bin"),
            mock.patch.object(gpu_lease, "REPO", self.tmp_path),
            mock.patch.object(gpu_lease, "AUREX_CANARY_EXE", self.tmp_path / "missing_aurex_mvp.exe"),
            mock.patch.object(gpu_lease.sys, "platform", "win32"),
            mock.patch.object(gpu_lease, "msvcrt", _FakeMsvcrt()),
            mock.patch.object(gpu_lease.time, "sleep", return_value=None),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self._tmp.cleanup()

    def test_pid_alive_and_kill_tree(self):
        self.assertFalse(gpu_lease.pid_alive(0))
        self.assertFalse(gpu_lease.pid_alive(-5))
        self.assertFalse(gpu_lease.pid_alive(None))

        with mock.patch.object(
            gpu_lease.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["tasklist"], 0, stdout="python.exe   1234 Console\n", stderr=""),
        ) as m_run:
            self.assertTrue(gpu_lease.pid_alive(1234))
            self.assertEqual(m_run.call_args[0][0], ["tasklist", "/FI", "PID eq 1234", "/NH"])

        with mock.patch.object(
            gpu_lease.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["tasklist"], 0, stdout="INFO: No tasks are running", stderr=""),
        ):
            self.assertFalse(gpu_lease.pid_alive(9999))

        with mock.patch.object(gpu_lease.subprocess, "run") as m_kill:
            gpu_lease.kill_tree(0)
            m_kill.assert_not_called()
            gpu_lease.kill_tree(5678)
            m_kill.assert_called_once()
            self.assertEqual(m_kill.call_args[0][0], ["taskkill", "/F", "/T", "/PID", "5678"])

    def test_sweep_orphan_gpu_processes(self):
        def fake_run(cmd, **_kwargs):
            image = cmd[-1]
            rc = 0 if image in ("genrun.exe", "bench.exe") else 128
            return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="")

        with mock.patch.object(gpu_lease.subprocess, "run", side_effect=fake_run):
            killed = gpu_lease.sweep_orphan_gpu_processes(["bench.exe", ""])
        self.assertEqual(killed, ["genrun.exe", "bench.exe"])

    def test_query_a770_pnp_started_and_missing(self):
        pnp_out = (
            "Instance ID:                PCI\\VEN_10DE&DEV_2684\\0001\n"
            "Device Description:         Other GPU\n"
            "Status:                     Started\n\n"
            "Instance ID:                PCI\\VEN_8086&DEV_56A0&SUBSYS_10208086\\6&1234\n"
            "Device Description:         Intel(R) Arc(TM) A770 Graphics\n"
            "Status:                     Started\n"
        )
        with mock.patch.object(
            gpu_lease.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["pnputil"], 0, stdout=pnp_out, stderr=""),
        ):
            inst, status, raw = gpu_lease.query_a770_pnp()
        self.assertEqual(inst, "PCI\\VEN_8086&DEV_56A0&SUBSYS_10208086\\6&1234")
        self.assertEqual(status, "Started")
        self.assertIn("Arc(TM) A770", raw)

        with mock.patch.object(
            gpu_lease.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["pnputil"], 0, stdout="No matching devices", stderr=""),
        ):
            inst, status, _ = gpu_lease.query_a770_pnp()
        self.assertEqual(inst, "")
        self.assertEqual(status, "Missing")

    def test_recent_tdr_events(self):
        with mock.patch.object(
            gpu_lease.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["wevtutil"], 0, stdout="", stderr=""),
        ):
            count, tail = gpu_lease.recent_tdr_events(30000)
        self.assertEqual((count, tail), (0, ""))

        sample = "Event[0]:\n  Display driver igfxn stopped responding\nEvent[1]:\n  Recovered\n"
        with mock.patch.object(
            gpu_lease.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["wevtutil"], 0, stdout=sample, stderr=""),
        ):
            count, tail = gpu_lease.recent_tdr_events(60000)
        self.assertEqual(count, 2)
        self.assertIn("Recovered", tail)

    def test_run_gpu_canary_branches(self):
        # 1) No canary binaries on disk -> returns False (missing canary must not silently pass)
        ok, dt_ms, note = gpu_lease.run_gpu_canary()
        self.assertFalse(ok)
        self.assertEqual(dt_ms, 0.0)
        self.assertIn("no canary binary", note)

        # 2) genrun canary success and timeout
        fake_genrun = self.tmp_path / "genrun.exe"
        fake_bin = self.tmp_path / "count_loop.bin"
        fake_genrun.write_bytes(b"stub")
        fake_bin.write_bytes(b"stub")
        with mock.patch.object(gpu_lease, "GENRUN", fake_genrun), \
             mock.patch.object(gpu_lease, "CANARY_BIN", fake_bin):
            with mock.patch.object(
                gpu_lease.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    ["genrun"], 0, stdout="Device: Intel(R) Arc(TM) A770\n[bench] csv,k_ops32,1.0\n", stderr=""
                ),
            ):
                ok, _, note = gpu_lease.run_gpu_canary()
            self.assertTrue(ok)
            self.assertIn("[bench] csv,k_ops32", note)

            with mock.patch.object(
                gpu_lease.subprocess, "run", side_effect=subprocess.TimeoutExpired(cmd="genrun", timeout=5)
            ), mock.patch.object(gpu_lease, "sweep_orphan_gpu_processes") as m_sweep:
                ok, _, note = gpu_lease.run_gpu_canary(timeout=5)
            self.assertFalse(ok)
            self.assertEqual(note, "canary timeout (genrun)")
            m_sweep.assert_called_once_with(["genrun.exe"])

        # 3) Aurex exe canary success and timeout
        fake_exe = self.tmp_path / "test_aurex_mvp.exe"
        fake_exe.write_bytes(b"stub")
        with mock.patch.object(gpu_lease, "AUREX_CANARY_EXE", fake_exe):
            with mock.patch.object(gpu_lease.subprocess, "Popen", return_value=_FakePopen(pid=77, returncode=0, stdout="PASS")):
                ok, _, note = gpu_lease.run_gpu_canary()
            self.assertTrue(ok)
            self.assertIn("PASS", note)

            with mock.patch.object(
                gpu_lease.subprocess, "Popen", return_value=_FakePopen(pid=88, timeout_on_communicate=True)
            ), mock.patch.object(gpu_lease, "kill_tree") as m_kill:
                ok, _, note = gpu_lease.run_gpu_canary(timeout=2)
            self.assertFalse(ok)
            self.assertEqual(note, "canary timeout (aurex)")
            m_kill.assert_called_once_with(88)

    def test_check_health_pnp_not_started_skips_canary(self):
        with mock.patch.object(gpu_lease, "query_a770_pnp", return_value=("PCI\\A770", "Problem", "raw")), \
             mock.patch.object(gpu_lease, "recent_tdr_events", return_value=(1, "tdr")), \
             mock.patch.object(gpu_lease, "run_gpu_canary") as m_canary:
            h = gpu_lease.check_health()
        self.assertFalse(h["healthy"])
        self.assertFalse(h["canary_ok"])
        self.assertEqual(h["recent_tdr_events"], 1)
        m_canary.assert_not_called()

    def test_restart_a770_driver_direct_and_fallback(self):
        with mock.patch.object(
            gpu_lease.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["pnputil"], 0, stdout="Device restarted", stderr=""),
        ):
            ok, note = gpu_lease.restart_a770_driver("PCI\\A770")
        self.assertTrue(ok)
        self.assertIn("restart-device succeeded", note)

        # Fallback to disable + enable when /restart-device returns non-zero
        side_effects = [
            subprocess.CompletedProcess(["pnputil"], 1, stdout="restart failed", stderr=""),
            subprocess.CompletedProcess(["pnputil"], 0, stdout="disabled", stderr=""),
            subprocess.CompletedProcess(["pnputil"], 0, stdout="enabled", stderr=""),
        ]
        with mock.patch.object(gpu_lease.subprocess, "run", side_effect=side_effects):
            ok, note = gpu_lease.restart_a770_driver("PCI\\A770")
        self.assertTrue(ok)
        self.assertIn("disable+enable rc=0", note)

        # Missing instance id
        with mock.patch.object(gpu_lease, "query_a770_pnp", return_value=("", "Missing", "")):
            ok, note = gpu_lease.restart_a770_driver("")
        self.assertFalse(ok)
        self.assertIn("not found", note)

    def test_recover_gpu_three_tiers(self):
        healthy = {"healthy": True, "instance_id": "PCI\\A770", "canary_ms": 12.5}
        unhealthy = {"healthy": False, "instance_id": "PCI\\A770", "canary_ms": 0.0}

        # Tier-1 recovery succeeds after process purge
        with mock.patch.object(gpu_lease, "kill_tree") as m_kill, \
             mock.patch.object(gpu_lease, "sweep_orphan_gpu_processes", return_value=["genrun.exe"]), \
             mock.patch.object(gpu_lease, "check_health", return_value=healthy):
            rec = gpu_lease.recover_gpu(owner="t1", cmd="bench", failed_pid=42)
        self.assertTrue(rec["recovered"])
        self.assertEqual(rec["tier"], "tier1_process_purge")
        m_kill.assert_called_once_with(42)

        # Tier-2 recovery succeeds after driver restart
        with mock.patch.object(gpu_lease, "sweep_orphan_gpu_processes", return_value=[]), \
             mock.patch.object(gpu_lease, "check_health", side_effect=[unhealthy, healthy]), \
             mock.patch.object(gpu_lease, "restart_a770_driver", return_value=(True, "restarted")):
            rec = gpu_lease.recover_gpu(owner="t2", cmd="bench")
        self.assertTrue(rec["recovered"])
        self.assertEqual(rec["tier"], "tier2_driver_restart")

        # Tier-3 trips circuit breaker when both tiers fail
        with mock.patch.object(gpu_lease, "sweep_orphan_gpu_processes", return_value=[]), \
             mock.patch.object(gpu_lease, "check_health", side_effect=[unhealthy, unhealthy]), \
             mock.patch.object(gpu_lease, "restart_a770_driver", return_value=(False, "denied")):
            rec = gpu_lease.recover_gpu(owner="t3", cmd="bench")
        self.assertFalse(rec["recovered"])
        self.assertEqual(rec["tier"], "tier3_circuit_breaker")
        self.assertTrue(gpu_lease.BREAKER_FILE.exists())
        breaker = json.loads(gpu_lease.BREAKER_FILE.read_text(encoding="utf-8"))
        self.assertTrue(breaker["tripped"])
        self.assertEqual(breaker["owner"], "t3")

    def test_lease_lifecycle_and_breaker_refusal(self):
        fake_msvcrt = _FakeMsvcrt()
        healthy = {"healthy": True, "canary_ms": 9.2}
        with mock.patch.object(gpu_lease, "msvcrt", fake_msvcrt), \
             mock.patch.object(gpu_lease, "check_health", return_value=healthy):
            with gpu_lease.lease(owner="unit", cmd_label="echo hi", cooldown=0.0) as st:
                self.assertEqual(st["status"], "leased")
                self.assertEqual(st["owner"], "unit")
                self.assertTrue(fake_msvcrt.locked)
                on_disk = json.loads(gpu_lease.STATE_FILE.read_text(encoding="utf-8"))
                self.assertEqual(on_disk["status"], "leased")

        self.assertFalse(fake_msvcrt.locked)
        idle = json.loads(gpu_lease.STATE_FILE.read_text(encoding="utf-8"))
        self.assertEqual(idle["status"], "idle")
        self.assertEqual(idle["last_outcome"], "released")
        history_lines = gpu_lease.HISTORY_FILE.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(history_lines), 1)
        self.assertEqual(json.loads(history_lines[0])["event"], "lease_completed")

        # Open circuit breaker refuses lease immediately
        gpu_lease.trip_circuit_breaker("wedged", {"healthy": False}, owner="prev")
        with mock.patch.object(gpu_lease, "msvcrt", fake_msvcrt):
            with self.assertRaises(RuntimeError):
                with gpu_lease.lease(owner="blocked", cooldown=0.0):
                    pass

    def test_file_mutex_stale_holder_cleanup_and_timeout(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        gpu_lease.STATE_FILE.write_text(
            json.dumps({"holder_pid": 99999, "expires_epoch": 1.0}),
            encoding="utf-8",
        )
        fake_msvcrt = _FakeMsvcrt(fail_first_n=1)
        with mock.patch.object(gpu_lease, "msvcrt", fake_msvcrt), \
             mock.patch.object(gpu_lease, "pid_alive", return_value=False), \
             mock.patch.object(gpu_lease, "kill_tree") as m_kill:
            with gpu_lease._file_mutex(wait_timeout=5.0):
                self.assertTrue(fake_msvcrt.locked)
        m_kill.assert_called_once_with(99999)

        # Wait timeout raises TimeoutError
        always_busy = _FakeMsvcrt(fail_first_n=100)
        with mock.patch.object(gpu_lease, "msvcrt", always_busy), \
             mock.patch.object(gpu_lease.time, "monotonic", side_effect=[0.0, 2.0]):
            with self.assertRaises(TimeoutError):
                with gpu_lease._file_mutex(wait_timeout=1.0):
                    pass

    def test_run_leased_command_outcomes(self):
        fake_msvcrt = _FakeMsvcrt()
        healthy = {"healthy": True, "canary_ms": 5.0}

        # 1) Normal success with --oneapi wrapper
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with mock.patch.object(gpu_lease, "msvcrt", fake_msvcrt), \
             mock.patch.object(gpu_lease, "check_health", return_value=healthy), \
             mock.patch.object(
                 gpu_lease.subprocess, "Popen", return_value=_FakePopen(pid=111, returncode=0, stdout="ok\n")
             ) as m_popen, \
             mock.patch.object(sys, "stdout", stdout_buf), \
             mock.patch.object(sys, "stderr", stderr_buf):
            rc = gpu_lease.run_leased_command(["test_aurex_mvp.exe", "--arg", "with space"],
                                              owner="ci", cooldown=0.0, use_oneapi=True)
        self.assertEqual(rc, 0)
        self.assertEqual(stdout_buf.getvalue(), "ok\n")
        spawned = m_popen.call_args[0][0]
        self.assertEqual(len(spawned), 1)
        self.assertTrue(spawned[0].endswith("run_leased.bat"))
        self.assertFalse(pathlib.Path(spawned[0]).exists())

        # 2) Timeout recovered -> EXIT_TIMEOUT_RECOVERED (124)
        stderr_buf = io.StringIO()
        with mock.patch.object(gpu_lease, "msvcrt", fake_msvcrt), \
             mock.patch.object(gpu_lease, "check_health", return_value=healthy), \
             mock.patch.object(
                 gpu_lease.subprocess, "Popen", return_value=_FakePopen(pid=222, timeout_on_communicate=True)
             ), \
             mock.patch.object(gpu_lease, "recover_gpu", return_value={"recovered": True, "tier": "tier1_process_purge"}), \
             mock.patch.object(sys, "stderr", stderr_buf):
            rc = gpu_lease.run_leased_command(["bench.exe"], owner="ci", run_timeout=1.0, cooldown=0.0)
        self.assertEqual(rc, gpu_lease.EXIT_TIMEOUT_RECOVERED)
        self.assertIn("TIMEOUT", stderr_buf.getvalue())

        # 3) Timeout unrecovered -> EXIT_BREAKER_OPEN (75)
        stderr_buf = io.StringIO()
        with mock.patch.object(gpu_lease, "msvcrt", fake_msvcrt), \
             mock.patch.object(gpu_lease, "check_health", return_value=healthy), \
             mock.patch.object(
                 gpu_lease.subprocess, "Popen", return_value=_FakePopen(pid=333, timeout_on_communicate=True)
             ), \
             mock.patch.object(gpu_lease, "recover_gpu", return_value={"recovered": False, "tier": "tier3_circuit_breaker"}), \
             mock.patch.object(sys, "stderr", stderr_buf):
            rc = gpu_lease.run_leased_command(["bench.exe"], owner="ci", run_timeout=1.0, cooldown=0.0)
        self.assertEqual(rc, gpu_lease.EXIT_BREAKER_OPEN)
        self.assertIn("tier3_circuit_breaker", stderr_buf.getvalue())

    def test_main_cli_modes(self):
        # --health
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["gpu_lease.py", "--health"]), \
             mock.patch.object(gpu_lease, "check_health", return_value={"healthy": True, "canary_ms": 1.0}), \
             mock.patch.object(sys, "stdout", buf):
            rc = gpu_lease.main()
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(buf.getvalue())["healthy"])

        # --status
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["gpu_lease.py", "--status"]), \
             mock.patch.object(sys, "stdout", buf):
            rc = gpu_lease.main()
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["lease"]["status"], "idle")
        self.assertFalse(payload["circuit_breaker"]["tripped"])

        # --reset clears breaker and runs recover_gpu
        gpu_lease.trip_circuit_breaker("test", {"healthy": False})
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["gpu_lease.py", "--reset"]), \
             mock.patch.object(gpu_lease, "recover_gpu", return_value={"recovered": True, "tier": "tier1_process_purge"}), \
             mock.patch.object(sys, "stdout", buf):
            rc = gpu_lease.main()
        self.assertEqual(rc, 0)
        self.assertFalse(gpu_lease.BREAKER_FILE.exists())


if __name__ == "__main__":
    unittest.main()
