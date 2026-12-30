"""Unit tests for scripts/aurex.py, CMakePresets.json integration, and build.ps1 wrapper."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "aurex.py"


def _load_aurex_module():
    spec = importlib.util.spec_from_file_location("aurex_cli", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


aurex = _load_aurex_module()


class AurexCliPresetTests(unittest.TestCase):
    def test_help_exits_zero(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("build", proc.stdout)
        self.assertIn("test", proc.stdout)
        self.assertIn("bench", proc.stdout)
        self.assertIn("viz", proc.stdout)

    def test_default_preset_matches_os(self) -> None:
        self.assertEqual(aurex.default_preset(is_win=False), "linux-aot-dg2")
        self.assertEqual(aurex.default_preset(is_win=True), "win-jit")

    def test_preset_binary_dirs_from_cmake_presets(self) -> None:
        self.assertEqual(
            aurex.resolve_preset_binary_dir("win-jit"),
            (REPO_ROOT / "build").resolve(),
        )
        self.assertEqual(
            aurex.resolve_preset_binary_dir("win-aot-dg2"),
            (REPO_ROOT / "build-aot").resolve(),
        )
        self.assertEqual(
            aurex.resolve_preset_binary_dir("linux-aot-dg2"),
            (REPO_ROOT / "build-dg2").resolve(),
        )

    def test_build_dry_run_resolves_linux_and_windows_presets(self) -> None:
        for is_win, expected_preset in ((False, "linux-aot-dg2"), (True, "win-jit")):
            with self.subTest(is_win=is_win):
                recorded: list[list[str]] = []

                def fake_run(cmd, **kwargs):
                    recorded.append(list(cmd))
                    return 0

                with (
                    mock.patch.object(aurex, "IS_WIN", is_win),
                    mock.patch.object(aurex, "discover_oneapi_setvars", return_value=None),
                    mock.patch.object(aurex, "run_command", side_effect=fake_run),
                ):
                    rc = aurex.main(["build", "--dry-run"])

                self.assertEqual(rc, 0)
                self.assertEqual(len(recorded), 2)
                self.assertEqual(recorded[0], ["cmake", "--preset", expected_preset])
                self.assertEqual(recorded[1], ["cmake", "--build", "--preset", expected_preset])

    def test_build_dry_run_cli_subprocess(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "build", "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        expected = "win-jit" if sys.platform == "win32" else "linux-aot-dg2"
        self.assertIn(f"preset={expected}", proc.stdout)
        self.assertIn(f"cmake --preset {expected}", proc.stdout)

    def test_build_override_dir_jobs_and_targets(self) -> None:
        recorded: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            recorded.append(list(cmd))
            return 0

        with (
            mock.patch.object(aurex, "IS_WIN", True),
            mock.patch.object(aurex, "discover_oneapi_setvars", return_value=None),
            mock.patch.object(aurex, "run_command", side_effect=fake_run),
        ):
            rc = aurex.main([
                "build",
                "--preset", "win-aot-dg2",
                "--build-dir", "build-custom",
                "--jobs", "8",
                "--targets", "test_aurex_mvp", "test_aurex_v02",
            ])

        self.assertEqual(rc, 0)
        expected_dir = str((REPO_ROOT / "build-custom").resolve())
        self.assertEqual(recorded[0], ["cmake", "--preset", "win-aot-dg2", "-B", expected_dir])
        self.assertEqual(
            recorded[1],
            ["cmake", "--build", expected_dir, "-j", "8", "--target", "test_aurex_mvp", "test_aurex_v02"],
        )

    def test_clean_rejects_paths_outside_repo_root(self) -> None:
        with self.assertRaises(ValueError):
            aurex.resolve_clean_target("..", repo_root=REPO_ROOT)
        with self.assertRaises(ValueError):
            aurex.resolve_clean_target(".", repo_root=REPO_ROOT)

    def test_discover_oneapi_setvars_prefers_explicit_and_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sh = root / "setvars.sh"
            bat = root / "setvars.bat"
            sh.write_text("#!/bin/sh\n", encoding="utf-8")
            bat.write_text("@echo off\r\n", encoding="utf-8")

            self.assertEqual(
                aurex.discover_oneapi_setvars(str(root), is_win=False),
                sh,
            )
            self.assertEqual(
                aurex.discover_oneapi_setvars(str(root), is_win=True),
                bat,
            )
            self.assertEqual(
                aurex.discover_oneapi_setvars(None, is_win=False, env={"ONEAPI_ROOT": str(root)}),
                sh,
            )
            self.assertEqual(
                aurex.discover_oneapi_setvars(None, is_win=True, env={"AUREX_SETVARS": str(bat)}),
                bat,
            )
            with self.assertRaises(FileNotFoundError):
                aurex.discover_oneapi_setvars(str(root / "missing"), is_win=False)

    def test_test_subcommand_uses_ctest_preset_and_override_dir(self) -> None:
        recorded: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            recorded.append(list(cmd))
            return 0

        with (
            mock.patch.object(aurex, "IS_WIN", False),
            mock.patch.object(aurex, "discover_oneapi_setvars", return_value=None),
            mock.patch.object(aurex, "run_command", side_effect=fake_run),
        ):
            rc1 = aurex.main(["test", "--dry-run"])
            rc2 = aurex.main(["test", "--build-dir", "build-custom", "--filter", "mvp", "--dry-run"])

        self.assertEqual(rc1, 0)
        self.assertEqual(rc2, 0)
        self.assertEqual(
            recorded[0],
            ["ctest", "--preset", "linux-aot-dg2", "--output-on-failure", "--no-tests=error"],
        )
        self.assertEqual(
            recorded[1],
            [
                "ctest",
                "--test-dir",
                str((REPO_ROOT / "build-custom").resolve()),
                "--output-on-failure",
                "--no-tests=error",
                "-R",
                "mvp",
            ],
        )

    def test_build_ps1_delegates_to_aurex_cli_without_hardcoded_setvars_throw(self) -> None:
        ps1_text = (REPO_ROOT / "build.ps1").read_text(encoding="utf-8")
        self.assertIn("scripts\\aurex.py", ps1_text)
        self.assertIn("ONEAPI_ROOT", ps1_text)
        self.assertIn("[switch]$RunTests", ps1_text)
        self.assertIn("[switch]$RunBench", ps1_text)
        self.assertIn("[switch]$Clean", ps1_text)
        self.assertNotIn("test_aurex_mvp.exe", ps1_text)


if __name__ == "__main__":
    unittest.main()
