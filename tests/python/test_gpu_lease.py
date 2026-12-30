"""Deterministic cross-platform unit tests for ops/gpu_lease.py."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
OPS_DIR = REPO_ROOT / "ops"
if str(OPS_DIR) not in sys.path:
    sys.path.insert(0, str(OPS_DIR))

import gpu_lease  # noqa: E402


def _fake_msvcrt() -> types.SimpleNamespace:
    calls: list[tuple[int, int, int]] = []

    def locking(fd: int, mode: int, nbytes: int) -> None:
        calls.append((fd, mode, nbytes))

    return types.SimpleNamespace(LK_NBLCK=1, LK_UNLCK=0, locking=locking, calls=calls)


class GpuLeaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.out_dir = Path(self._tmp.name) / "out"
        self.patches = [
            mock.patch.object(gpu_lease, "OUT_DIR", self.out_dir),
            mock.patch.object(gpu_lease, "LOCK_FILE", self.out_dir / "gpu_lease.lock"),
            mock.patch.object(gpu_lease, "STATE_FILE", self.out_dir / "gpu_lease.json"),
            mock.patch.object(gpu_lease, "BREAKER_FILE", self.out_dir / "gpu_circuit_breaker.json"),
            mock.patch.object(gpu_lease, "HISTORY_FILE", self.out_dir / "gpu_lease_history.jsonl"),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patches):
            p.stop()
        self._tmp.cleanup()

    def test_pid_alive_and_kill_tree_mock_windows_commands(self) -> None:
        self.assertFalse(gpu_lease.pid_alive(0))
        self.assertFalse(gpu_lease.pid_alive(-5))

        with mock.patch.object(
            gpu_lease.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["tasklist"], 0, stdout="python.exe   4321 Console\n", stderr=""),
        ) as mock_run:
            self.assertTrue(gpu_lease.pid_alive(4321))
            self.assertEqual(mock_run.call_args[0][0][:3], ["tasklist", "/FI", "PID eq 4321"])

        with mock.patch.object(
            gpu_lease.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["tasklist"], 0, stdout="INFO: No tasks are running.\n", stderr=""),
        ):
            self.assertFalse(gpu_lease.pid_alive(4321))

        with mock.patch.object(gpu_lease.subprocess, "run") as mock_run:
            gpu_lease.kill_tree(0)
            mock_run.assert_not_called()
            gpu_lease.kill_tree(9876)
            mock_run.assert_called_once()
            self.assertEqual(mock_run.call_args[0][0], ["taskkill", "/F", "/T", "/PID", "9876"])

    def test_sweep_orphan_gpu_processes_returns_only_killed_targets(self) -> None:
        def fake_run(cmd, **_kwargs):
            rc = 0 if cmd[-1] in ("genrun.exe", "test_aurex_mvp.exe") else 128
            return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="")

        with mock.patch.object(gpu_lease.subprocess, "run", side_effect=fake_run):
            killed = gpu_lease.sweep_orphan_gpu_processes(["test_aurex_mvp.exe", ""])
        self.assertEqual(killed, ["genrun.exe", "test_aurex_mvp.exe"])

    def test_query_a770_pnp_parses_started_and_missing_states(self) -> None:
        sample_pnp = (
            "Microsoft PnP Utility\n\n"
            "Instance ID:                PCI\\VEN_8086&DEV_56A0&SUBSYS_10298086&REV_08\\6&1234&0&00080008\n"
            "Device Description:         Intel(R) Arc(TM) A770 Graphics\n"
            "Class Name:                 Display\n"
            "Status:                     Started\n"
        )
        with mock.patch.object(
            gpu_lease.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["pnputil"], 0, stdout=sample_pnp, stderr=""),
        ):
            inst_id, status, raw = gpu_lease.query_a770_pnp()
        self.assertEqual(inst_id, "PCI\\VEN_8086&DEV_56A0&SUBSYS_10298086&REV_08\\6&1234&0&00080008")
        self.assertEqual(status, "Started")
        self.assertIn("Arc(TM) A770", raw)

        with mock.patch.object(
            gpu_lease.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["pnputil"], 0, stdout="No matching devices\n", stderr=""),
        ):
            inst_id, status, _ = gpu_lease.query_a770_pnp()
        self.assertEqual(inst_id, "")
        self.assertEqual(status, "Missing")

    def test_recent_tdr_events_counts_events(self) -> None:
        with mock.patch.object(
            gpu_lease.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["wevtutil"], 0, stdout="", stderr=""),
        ):
            self.assertEqual(gpu_lease.recent_tdr_events(), (0, ""))

        sample = "Event[0]:\n  Event ID: 4101\nEvent[1]:\n  Event ID: 4101\n"
        with mock.patch.object(
            gpu_lease.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["wevtutil"], 0, stdout=sample, stderr=""),
        ):
            count, tail = gpu_lease.recent_tdr_events()
        self.assertEqual(count, 2)
        self.assertIn("4101", tail)

    def test_check_health_gates_canary_on_pnp_started(self) -> None:
        with (
            mock.patch.object(gpu_lease, "query_a770_pnp", return_value=("PCI\\A770", "Started", "ok")),
            mock.patch.object(gpu_lease, "recent_tdr_events", return_value=(0, "")),
            mock.patch.object(gpu_lease, "run_gpu_canary", return_value=(True, 12.5, "ok")) as mock_canary,
        ):
            h = gpu_lease.check_health()
        self.assertTrue(h["healthy"])
        self.assertEqual(h["canary_ms"], 12.5)
        mock_canary.assert_called_once()

        with (
            mock.patch.object(gpu_lease, "query_a770_pnp", return_value=("PCI\\A770", "Problem", "err")),
            mock.patch.object(gpu_lease, "recent_tdr_events", return_value=(1, "tdr")),
            mock.patch.object(gpu_lease, "run_gpu_canary") as mock_canary,
        ):
            h = gpu_lease.check_health()
        self.assertFalse(h["healthy"])
        self.assertFalse(h["canary_ok"])
        mock_canary.assert_not_called()

    def test_restart_a770_driver_restart_and_fallback(self) -> None:
        with mock.patch.object(gpu_lease, "query_a770_pnp", return_value=("", "Missing", "")):
            ok, note = gpu_lease.restart_a770_driver("")
        self.assertFalse(ok)
        self.assertIn("not found", note)

        with mock.patch.object(
            gpu_lease.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["pnputil"], 0, stdout="Restarted", stderr=""),
        ):
            ok, note = gpu_lease.restart_a770_driver("PCI\\A770")
        self.assertTrue(ok)
        self.assertIn("succeeded", note)

        responses = [
            subprocess.CompletedProcess(["pnputil"], 1, stdout="restart failed", stderr=""),
            subprocess.CompletedProcess(["pnputil"], 0, stdout="disabled", stderr=""),
            subprocess.CompletedProcess(["pnputil"], 0, stdout="enabled", stderr=""),
        ]
        with (
            mock.patch.object(gpu_lease.subprocess, "run", side_effect=responses),
            mock.patch.object(gpu_lease.time, "sleep"),
        ):
            ok, note = gpu_lease.restart_a770_driver("PCI\\A770")
        self.assertTrue(ok)
        self.assertIn("disable+enable rc=0", note)

    def test_recover_gpu_three_tier_ladder(self) -> None:
        healthy = {"healthy": True, "instance_id": "PCI\\A770", "canary_ms": 5.0}
        unhealthy = {"healthy": False, "instance_id": "PCI\\A770", "canary_ms": 0.0}

        # Tier 1 recovery
        with (
            mock.patch.object(gpu_lease, "kill_tree") as mock_kill,
            mock.patch.object(gpu_lease, "sweep_orphan_gpu_processes", return_value=["genrun.exe"]),
            mock.patch.object(gpu_lease.time, "sleep"),
            mock.patch.object(gpu_lease, "check_health", return_value=healthy),
        ):
            rec = gpu_lease.recover_gpu(owner="t1", cmd="test", failed_pid=123)
        self.assertTrue(rec["recovered"])
        self.assertEqual(rec["tier"], "tier1_process_purge")
        mock_kill.assert_called_once_with(123)

        # Tier 2 recovery
        with (
            mock.patch.object(gpu_lease, "sweep_orphan_gpu_processes", return_value=[]),
            mock.patch.object(gpu_lease.time, "sleep"),
            mock.patch.object(gpu_lease, "check_health", side_effect=[unhealthy, healthy]),
            mock.patch.object(gpu_lease, "restart_a770_driver", return_value=(True, "restarted")),
        ):
            rec = gpu_lease.recover_gpu(owner="t2", cmd="test")
        self.assertTrue(rec["recovered"])
        self.assertEqual(rec["tier"], "tier2_driver_restart")

        # Tier 3 circuit breaker
        with (
            mock.patch.object(gpu_lease, "sweep_orphan_gpu_processes", return_value=[]),
            mock.patch.object(gpu_lease.time, "sleep"),
            mock.patch.object(gpu_lease, "check_health", side_effect=[unhealthy, unhealthy]),
            mock.patch.object(gpu_lease, "restart_a770_driver", return_value=(False, "denied")),
        ):
            rec = gpu_lease.recover_gpu(owner="t3", cmd="test")
        self.assertFalse(rec["recovered"])
        self.assertEqual(rec["tier"], "tier3_circuit_breaker")
        self.assertTrue(gpu_lease.BREAKER_FILE.exists())
        breaker_data = json.loads(gpu_lease.BREAKER_FILE.read_text(encoding="utf-8"))
        self.assertTrue(breaker_data["tripped"])
        self.assertEqual(breaker_data["owner"], "t3")

    def test_lease_context_manager_and_breaker_refusal(self) -> None:
        fake_msvcrt = _fake_msvcrt()
        with (
            mock.patch.object(gpu_lease, "msvcrt", fake_msvcrt),
            mock.patch.object(gpu_lease, "check_health", return_value={"healthy": True, "canary_ms": 4.2}),
            mock.patch.object(gpu_lease.time, "sleep"),
        ):
            with gpu_lease.lease(owner="unit", cmd_label="echo hi", cooldown=0.0) as state:
                self.assertEqual(state["status"], "leased")
                self.assertEqual(state["owner"], "unit")
                self.assertTrue(gpu_lease.STATE_FILE.exists())

        self.assertEqual(len(fake_msvcrt.calls), 2)
        self.assertEqual(fake_msvcrt.calls[0][1], fake_msvcrt.LK_NBLCK)
        self.assertEqual(fake_msvcrt.calls[1][1], fake_msvcrt.LK_UNLCK)

        idle = json.loads(gpu_lease.STATE_FILE.read_text(encoding="utf-8"))
        self.assertEqual(idle["status"], "idle")
        self.assertEqual(idle["last_outcome"], "released")
        self.assertTrue(gpu_lease.HISTORY_FILE.exists())

        # Open circuit breaker refuses lease immediately.
        gpu_lease.trip_circuit_breaker("wedged", {"healthy": False}, owner="unit")
        with self.assertRaises(RuntimeError):
            with gpu_lease.lease(owner="unit"):
                pass

    def test_run_leased_command_success_timeout_and_breaker(self) -> None:
        fake_msvcrt = _fake_msvcrt()

        class FakeProc:
            def __init__(self, rc: int = 0, timeout: bool = False) -> None:
                self.pid = 5555
                self.returncode = rc
                self._timeout = timeout

            def communicate(self, timeout=None):
                if self._timeout:
                    raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)
                return ("hello\n", "")

        with (
            mock.patch.object(gpu_lease, "msvcrt", fake_msvcrt),
            mock.patch.object(gpu_lease, "check_health", return_value={"healthy": True, "canary_ms": 1.0}),
            mock.patch.object(gpu_lease.subprocess, "Popen", return_value=FakeProc(rc=0)),
            mock.patch.object(gpu_lease.time, "sleep"),
            mock.patch.object(sys, "stdout", new_callable=io.StringIO),
        ):
            rc = gpu_lease.run_leased_command(["echo", "ok"], cooldown=0.0)
        self.assertEqual(rc, 0)

        with (
            mock.patch.object(gpu_lease, "msvcrt", fake_msvcrt),
            mock.patch.object(gpu_lease, "check_health", return_value={"healthy": True, "canary_ms": 1.0}),
            mock.patch.object(gpu_lease.subprocess, "Popen", return_value=FakeProc(timeout=True)),
            mock.patch.object(gpu_lease, "recover_gpu", return_value={"recovered": True, "tier": "tier1_process_purge"}),
            mock.patch.object(gpu_lease.time, "sleep"),
            mock.patch.object(sys, "stderr", new_callable=io.StringIO),
        ):
            rc = gpu_lease.run_leased_command(["hang.exe"], run_timeout=1.0, cooldown=0.0)
        self.assertEqual(rc, gpu_lease.EXIT_TIMEOUT_RECOVERED)

        gpu_lease.trip_circuit_breaker("open", {"healthy": False})
        with mock.patch.object(sys, "stderr", new_callable=io.StringIO):
            rc = gpu_lease.run_leased_command(["echo", "blocked"], cooldown=0.0)
        self.assertEqual(rc, gpu_lease.EXIT_BREAKER_OPEN)

    def test_main_status_and_health_cli(self) -> None:
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["gpu_lease.py", "--status"]), mock.patch.object(sys, "stdout", buf):
            rc = gpu_lease.main()
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["lease"]["status"], "idle")
        self.assertFalse(payload["circuit_breaker"]["tripped"])

        buf2 = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["gpu_lease.py", "--health"]),
            mock.patch.object(gpu_lease, "check_health", return_value={"healthy": True}),
            mock.patch.object(sys, "stdout", buf2),
        ):
            rc = gpu_lease.main()
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(buf2.getvalue())["healthy"])


if __name__ == "__main__":
    unittest.main()
