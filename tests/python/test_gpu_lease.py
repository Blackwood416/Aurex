"""Unit tests for cross-platform ops/gpu_lease.py locking, canary resolution, wrappers, and breaker reset."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "ops" / "gpu_lease.py"


def _load_gpu_lease_module():
    spec = importlib.util.spec_from_file_location("aurex_gpu_lease", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gpu_lease = _load_gpu_lease_module()


class GpuLeaseCrossPlatformTests(unittest.TestCase):
    def test_help_and_status_succeed_on_host_os(self) -> None:
        for flag in ("--help", "--status"):
            with self.subTest(flag=flag):
                proc = subprocess.run(
                    [sys.executable, str(SCRIPT_PATH), flag],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                if flag == "--status":
                    payload = json.loads(proc.stdout)
                    self.assertIn("lease", payload)
                    self.assertIn("circuit_breaker", payload)

    def test_file_mutex_enforces_exclusive_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            lock_file = out_dir / "gpu_lease.lock"
            state_file = out_dir / "gpu_lease.json"
            breaker_file = out_dir / "gpu_circuit_breaker.json"

            with (
                mock.patch.object(gpu_lease, "OUT_DIR", out_dir),
                mock.patch.object(gpu_lease, "LOCK_FILE", lock_file),
                mock.patch.object(gpu_lease, "STATE_FILE", state_file),
                mock.patch.object(gpu_lease, "BREAKER_FILE", breaker_file),
            ):
                with gpu_lease._file_mutex(wait_timeout=1.0) as wait_ms:
                    self.assertGreaterEqual(wait_ms, 0.0)
                    # A second contender (separate file descriptor) must time out while lock is held.
                    with self.assertRaises(TimeoutError):
                        with gpu_lease._file_mutex(wait_timeout=0.15):
                            pass

                # Once released, acquiring again succeeds immediately.
                with gpu_lease._file_mutex(wait_timeout=1.0) as wait_ms_after:
                    self.assertGreaterEqual(wait_ms_after, 0.0)

    def test_canary_resolution_from_preset_build_dirs_and_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_repo = Path(tmp)
            exe_name = "test_aurex_mvp.exe" if gpu_lease.IS_WIN else "test_aurex_mvp"
            aot_exe = fake_repo / "build-aot" / exe_name
            aot_exe.parent.mkdir(parents=True)
            aot_exe.write_text("", encoding="utf-8")

            found = gpu_lease.resolve_aurex_canary(repo=fake_repo, env={})
            self.assertEqual(found, aot_exe)

            custom_exe = fake_repo / "custom_canary"
            custom_exe.write_text("", encoding="utf-8")
            found_env = gpu_lease.resolve_aurex_canary(
                repo=fake_repo,
                env={"AUREX_CANARY_EXE": str(custom_exe)},
            )
            self.assertEqual(found_env, custom_exe)

    def test_run_gpu_canary_fails_explicitly_when_no_binary_exists(self) -> None:
        with (
            mock.patch.object(gpu_lease, "resolve_genrun_canary", return_value=(None, None)),
            mock.patch.object(gpu_lease, "resolve_aurex_canary", return_value=None),
        ):
            ok, dt_ms, note = gpu_lease.run_gpu_canary()
        self.assertFalse(ok)
        self.assertEqual(dt_ms, 0.0)
        self.assertIn("no canary binary found", note)

    def test_non_ascii_path_wrapper_generation_windows_and_posix(self) -> None:
        with tempfile.TemporaryDirectory(prefix="aurex-测试-café-") as tmp:
            tmp_path = Path(tmp)
            setvars_win = tmp_path / "oneAPI-中文" / "setvars.bat"
            setvars_sh = tmp_path / "oneAPI-中文" / "setvars.sh"
            cmd_path = tmp_path / "目录" / "test_aurex_mvp"

            bat_path, bat_spawn = gpu_lease.write_oneapi_wrapper(
                tmp_path, [str(cmd_path), "--filter", "测试"], setvars_win, is_win=True
            )
            self.assertEqual(bat_spawn[:3], ["cmd.exe", "/d", "/c"])
            bat_content = bat_path.read_text(encoding="utf-8")
            self.assertIn("chcp 65001 >nul", bat_content)
            self.assertIn("oneAPI-中文", bat_content)
            self.assertIn("测试", bat_content)

            sh_path, sh_spawn = gpu_lease.write_oneapi_wrapper(
                tmp_path, [str(cmd_path), "--filter", "测试"], setvars_sh, is_win=False
            )
            self.assertTrue(sh_spawn[0].endswith("bash"))
            sh_content = sh_path.read_text(encoding="utf-8")
            self.assertIn("#!/usr/bin/env bash", sh_content)
            self.assertIn("oneAPI-中文", sh_content)
            self.assertIn("测试", sh_content)

    def test_recover_and_reset_hold_file_mutex_before_unlinking_breaker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            out_dir.mkdir(parents=True)
            breaker_file = out_dir / "gpu_circuit_breaker.json"

            for flag in ("--recover", "--reset"):
                with self.subTest(flag=flag):
                    breaker_file.write_text('{"tripped": true}\n', encoding="utf-8")
                    events: list[str] = []
                    mutex_held = {"active": False}

                    @contextlib.contextmanager
                    def fake_mutex(wait_timeout=1800.0, allow_breaker_open=False):
                        self.assertTrue(allow_breaker_open)
                        self.assertTrue(
                            breaker_file.exists(),
                            "BREAKER_FILE must not be unlinked before _file_mutex is acquired",
                        )
                        events.append("mutex_enter")
                        mutex_held["active"] = True
                        try:
                            yield 0.0
                        finally:
                            mutex_held["active"] = False
                            events.append("mutex_exit")

                    def fake_recover(**kwargs):
                        self.assertTrue(mutex_held["active"], "recover_gpu must execute while _file_mutex is held")
                        self.assertFalse(breaker_file.exists(), "BREAKER_FILE must be unlinked inside _file_mutex")
                        events.append("recover_gpu")
                        return {"recovered": True, "tier": "tier1_process_purge", "health": {"healthy": True}}

                    with (
                        mock.patch.object(gpu_lease, "BREAKER_FILE", breaker_file),
                        mock.patch.object(gpu_lease, "_file_mutex", side_effect=fake_mutex),
                        mock.patch.object(gpu_lease, "recover_gpu", side_effect=fake_recover),
                    ):
                        rc = gpu_lease.main([flag])

                    self.assertEqual(rc, 0)
                    self.assertEqual(events, ["mutex_enter", "recover_gpu", "mutex_exit"])


if __name__ == "__main__":
    unittest.main()
