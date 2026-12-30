import contextlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
GPU_LEASE_PATH = REPO_ROOT / "ops" / "gpu_lease.py"


def load_gpu_lease_module(name="gpu_lease_under_test"):
    spec = importlib.util.spec_from_file_location(name, GPU_LEASE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestGpuLease(unittest.TestCase):
    def setUp(self):
        self.mod = load_gpu_lease_module()

    def test_import_safe_on_non_windows(self):
        if sys.platform != "win32":
            self.assertIsNone(self.mod.msvcrt)
        self.assertNotIn("Arc-ISA-Research", GPU_LEASE_PATH.read_text(encoding="utf-8"))

    def test_cli_help_and_status_on_linux(self):
        help_res = subprocess.run(
            [sys.executable, str(GPU_LEASE_PATH), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(help_res.returncode, 0, help_res.stderr)
        self.assertIn("--setvars", help_res.stdout)
        self.assertIn("--genrun", help_res.stdout)
        self.assertIn("--canary-bin", help_res.stdout)
        self.assertIn("--canary-exe", help_res.stdout)

        status_res = subprocess.run(
            [sys.executable, str(GPU_LEASE_PATH), "--status"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(status_res.returncode, 0, status_res.stderr)
        payload = json.loads(status_res.stdout)
        self.assertIn("lease", payload)
        self.assertIn("circuit_breaker", payload)
        self.assertIn("recent_history", payload)

    @unittest.skipIf(sys.platform == "win32", "non-Windows guard test")
    def test_non_windows_live_operations_exit_with_clear_message(self):
        for args in (["--health"], ["--reset"], ["--recover"], ["--", "echo", "hi"]):
            res = subprocess.run(
                [sys.executable, str(GPU_LEASE_PATH), *args],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0, f"expected non-zero for {args}")
            self.assertIn("requires Windows", res.stderr)

    def test_missing_canary_reports_false_and_unhealthy(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            with mock.patch.dict(
                os.environ,
                {
                    "AUREX_GENRUN": "",
                    "AUREX_CANARY_BIN": "",
                    "AUREX_CANARY_EXE": "",
                },
                clear=False,
            ), mock.patch.object(self.mod, "REPO", tmp_path), mock.patch.object(
                self.mod, "GENRUN", tmp_path / "tools" / "genrun" / "genrun.exe"
            ), mock.patch.object(
                self.mod, "CANARY_BIN", tmp_path / "probes" / "count_loop.bin_dg2.bin"
            ), mock.patch.object(
                self.mod, "ARC_ISA_GENRUN", None
            ), mock.patch.object(
                self.mod, "ARC_ISA_CANARY_BIN", None
            ), mock.patch.object(
                self.mod, "AUREX_CANARY_EXE", None
            ):
                ok, dt_ms, note = self.mod.run_gpu_canary()
                self.assertFalse(ok)
                self.assertEqual(dt_ms, 0.0)
                self.assertIn("no canary binary", note.lower())

                with mock.patch.object(
                    self.mod, "query_a770_pnp", return_value=("PCI\\VEN_8086&DEV_56A0", "Started", "")
                ), mock.patch.object(self.mod, "recent_tdr_events", return_value=(0, "")):
                    health = self.mod.check_health()
                    self.assertFalse(health["canary_ok"])
                    self.assertFalse(health["healthy"])

    def test_canary_discovery_searches_build_and_build_aot_and_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            aot_exe = tmp_path / "build-aot" / "test_aurex_mvp.exe"
            aot_exe.parent.mkdir(parents=True)
            aot_exe.write_bytes(b"stub")

            with mock.patch.dict(os.environ, {"AUREX_CANARY_EXE": ""}, clear=False), mock.patch.object(
                self.mod, "REPO", tmp_path
            ), mock.patch.object(self.mod, "AUREX_CANARY_EXE", None):
                self.assertEqual(self.mod.resolve_aurex_canary_exe(), aot_exe)

                build_exe = tmp_path / "build" / "test_aurex_mvp.exe"
                build_exe.parent.mkdir(parents=True)
                build_exe.write_bytes(b"stub")
                self.assertEqual(self.mod.resolve_aurex_canary_exe(), build_exe)

                custom_exe = tmp_path / "custom" / "canary.exe"
                custom_exe.parent.mkdir(parents=True)
                custom_exe.write_bytes(b"stub")
                with mock.patch.dict(os.environ, {"AUREX_CANARY_EXE": str(custom_exe)}, clear=False):
                    self.assertEqual(self.mod.resolve_aurex_canary_exe(), custom_exe)

    def test_setvars_env_and_cli_parameterization(self):
        with mock.patch.dict(
            os.environ, {"ONEAPI_ROOT": r"D:\Tools\Intel\oneAPI", "AUREX_SETVARS": ""}, clear=False
        ):
            resolved = self.mod.resolve_setvars()
            self.assertTrue(resolved.endswith("setvars.bat"))
            self.assertIn("Intel", resolved)
            self.assertIn("Tools", resolved)

        with mock.patch.dict(
            os.environ, {"AUREX_SETVARS": r"E:\Custom\setvars.bat", "ONEAPI_ROOT": r"D:\Ignored"}, clear=False
        ):
            self.assertEqual(self.mod.resolve_setvars(), r"E:\Custom\setvars.bat")
            self.assertEqual(self.mod.resolve_setvars(r"F:\CLI\setvars.bat"), r"F:\CLI\setvars.bat")

    def test_wrapper_encoding_handles_non_ascii_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            non_ascii_dir = tmp_path / "开发者_测试"
            non_ascii_dir.mkdir()
            canary_exe = non_ascii_dir / "test_aurex_mvp.exe"
            canary_exe.write_bytes(b"stub")
            setvars_path = non_ascii_dir / "setvars.bat"

            captured_bat_text = []

            class FakeProc:
                returncode = 0
                pid = 12345

                def communicate(self, timeout=None):
                    return ("ok", "")

            def fake_popen(args, **kwargs):
                bat_file = pathlib.Path(args[0])
                captured_bat_text.append(bat_file.read_text(encoding="utf-8"))
                return FakeProc()

            with mock.patch.dict(
                os.environ,
                {
                    "AUREX_GENRUN": "",
                    "AUREX_CANARY_BIN": "",
                    "AUREX_CANARY_EXE": str(canary_exe),
                    "AUREX_SETVARS": str(setvars_path),
                },
                clear=False,
            ), mock.patch.object(self.mod, "GENRUN", tmp_path / "missing_genrun.exe"), mock.patch.object(
                self.mod, "CANARY_BIN", tmp_path / "missing.bin"
            ), mock.patch.object(
                self.mod, "ARC_ISA_GENRUN", None
            ), mock.patch.object(
                self.mod, "ARC_ISA_CANARY_BIN", None
            ), mock.patch.object(
                self.mod.subprocess, "Popen", side_effect=fake_popen
            ):
                ok, _, _ = self.mod.run_gpu_canary()
                self.assertTrue(ok)
                self.assertEqual(len(captured_bat_text), 1)
                self.assertIn("chcp 65001 >nul", captured_bat_text[0])
                self.assertIn("开发者_测试", captured_bat_text[0])

    def test_run_leased_command_oneapi_wrapper_handles_non_ascii_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            state_file = tmp_path / "gpu_lease.json"
            captured_bat_text = []

            class FakeProc:
                returncode = 0
                pid = 4321

                def communicate(self, timeout=None):
                    return ("", "")

            def fake_popen(args, **kwargs):
                bat_file = pathlib.Path(args[0])
                captured_bat_text.append(bat_file.read_text(encoding="utf-8"))
                return FakeProc()

            @contextlib.contextmanager
            def fake_lease(**kwargs):
                yield {"status": "leased"}

            with mock.patch.object(self.mod, "STATE_FILE", state_file), mock.patch.object(
                self.mod, "lease", side_effect=fake_lease
            ), mock.patch.object(self.mod.subprocess, "Popen", side_effect=fake_popen):
                rc = self.mod.run_leased_command(
                    [r"C:\Users\开发者\Aurex\build\test_aurex_mvp.exe", "--filter", "测试"],
                    use_oneapi=True,
                    setvars=r"D:\工具\oneAPI\setvars.bat",
                )
                self.assertEqual(rc, 0)
                self.assertEqual(len(captured_bat_text), 1)
                self.assertIn("chcp 65001 >nul", captured_bat_text[0])
                self.assertIn("开发者", captured_bat_text[0])
                self.assertIn("工具", captured_bat_text[0])

    def test_reset_and_recover_acquires_file_mutex_before_unlinking_breaker(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            breaker = tmp_path / "gpu_circuit_breaker.json"
            breaker.write_text('{"tripped": true}\n', encoding="utf-8")

            events = []

            @contextlib.contextmanager
            def fake_mutex(wait_timeout=None, allow_open_breaker=False):
                events.append(("mutex_enter", allow_open_breaker, breaker.exists()))
                try:
                    yield 0.0
                finally:
                    events.append(("mutex_exit", breaker.exists()))

            def fake_recover(owner="", cmd="", **kwargs):
                events.append(("recover_gpu", owner, cmd, breaker.exists()))
                return {"recovered": True, "tier": "tier1_process_purge", "health": {"healthy": True}}

            with mock.patch.object(self.mod, "BREAKER_FILE", breaker), mock.patch.object(
                self.mod, "_file_mutex", side_effect=fake_mutex
            ), mock.patch.object(self.mod, "recover_gpu", side_effect=fake_recover), mock.patch.object(
                self.mod, "_require_windows", return_value=None
            ):
                rc = self.mod.main(["--reset", "--owner", "unit_test"])
                self.assertEqual(rc, 0)

            self.assertEqual(
                events,
                [
                    ("mutex_enter", True, True),
                    ("recover_gpu", "unit_test", "manual-reset", False),
                    ("mutex_exit", False),
                ],
            )
            self.assertFalse(breaker.exists())


if __name__ == "__main__":
    unittest.main()
