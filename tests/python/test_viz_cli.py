"""Unit tests for bench/viz/extract_data.py, render_benchmark.py, and render_charts.py CLI overrides."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
VIZ_DIR = REPO_ROOT / "bench" / "viz"
DATA_JSON = VIZ_DIR / "aurex_vs_onednn_202cases.json"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


extract_data = _load_module("aurex_extract_data", VIZ_DIR / "extract_data.py")
render_benchmark = _load_module("aurex_render_benchmark", VIZ_DIR / "render_benchmark.py")
render_charts = _load_module("aurex_render_charts", VIZ_DIR / "render_charts.py")


class VizCliTests(unittest.TestCase):
    def test_extract_data_requires_log_dir_and_honors_env_and_cli(self) -> None:
        env_clean = {k: v for k, v in os.environ.items() if k != "AUREX_AUDIT_LOG_DIR"}
        proc_missing = subprocess.run(
            [sys.executable, str(VIZ_DIR / "extract_data.py")],
            cwd=str(REPO_ROOT),
            env=env_clean,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc_missing.returncode, 0)
        self.assertIn("--log-dir", proc_missing.stderr)
        self.assertIn("AUREX_AUDIT_LOG_DIR", proc_missing.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            # Verify --log-dir reads from the provided directory (reporting missing suite log in <tmp>, not C:\Users\Administrator)
            proc_dir = subprocess.run(
                [sys.executable, str(VIZ_DIR / "extract_data.py"), "--log-dir", tmp],
                cwd=str(REPO_ROOT),
                env=env_clean,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc_dir.returncode, 0)
            self.assertIn(tmp, proc_dir.stderr)
            self.assertNotIn("Administrator", proc_dir.stderr)

            # Verify AUREX_AUDIT_LOG_DIR env override works identically
            env_override = dict(env_clean)
            env_override["AUREX_AUDIT_LOG_DIR"] = tmp
            proc_env = subprocess.run(
                [sys.executable, str(VIZ_DIR / "extract_data.py")],
                cwd=str(REPO_ROOT),
                env=env_override,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc_env.returncode, 0)
            self.assertIn(tmp, proc_env.stderr)

    def test_render_benchmark_svg_only_produces_valid_svgs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(VIZ_DIR / "render_benchmark.py"),
                    "--lang",
                    "en-US",
                    "--data",
                    str(DATA_JSON),
                    "--out-dir",
                    tmp,
                    "--svg-only",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            for fname in (
                "aurex_vs_onednn_keynote_en-US.svg",
                "aurex_vs_onednn_domain1_en-US.svg",
            ):
                svg_path = Path(tmp) / fname
                self.assertTrue(svg_path.is_file(), f"Missing {svg_path}")
                root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
                self.assertTrue(root.tag.endswith("svg"))

    def test_render_charts_svg_only_produces_valid_svgs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(VIZ_DIR / "render_charts.py"),
                    "--data",
                    str(DATA_JSON),
                    "--out-dir",
                    tmp,
                    "--svg-only",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            for fname in (
                "aurex_vs_onednn_keynote.svg",
                "aurex_vs_onednn_domain1.svg",
            ):
                svg_path = Path(tmp) / fname
                self.assertTrue(svg_path.is_file(), f"Missing {svg_path}")
                root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
                self.assertTrue(root.tag.endswith("svg"))

    def test_browser_discovery_and_missing_browser_remediation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_browser = Path(tmp) / "fake-chrome"
            fake_browser.write_text("#!/bin/sh\n", encoding="utf-8")

            for mod in (render_benchmark, render_charts):
                with self.subTest(module=mod.__name__):
                    self.assertEqual(mod.discover_browser(str(fake_browser)), str(fake_browser))
                    self.assertEqual(
                        mod.discover_browser(None, env={"AUREX_BROWSER": str(fake_browser)}),
                        str(fake_browser),
                    )
                    self.assertIsNone(
                        mod.discover_browser(str(Path(tmp) / "nonexistent-browser"))
                    )

            # Requesting PNG export without a discoverable browser must exit non-zero with remediation.
            for script in ("render_benchmark.py", "render_charts.py"):
                with self.subTest(script=script):
                    argv = [
                        sys.executable,
                        str(VIZ_DIR / script),
                        "--data",
                        str(DATA_JSON),
                        "--out-dir",
                        tmp,
                        "--browser",
                        str(Path(tmp) / "no-such-browser"),
                    ]
                    if script == "render_benchmark.py":
                        argv += ["--lang", "en-US"]
                    proc = subprocess.run(argv, cwd=str(REPO_ROOT), capture_output=True, text=True)
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn("--svg-only", proc.stderr)
                    self.assertIn("AUREX_BROWSER", proc.stderr)


if __name__ == "__main__":
    unittest.main()
