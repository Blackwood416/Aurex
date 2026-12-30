import importlib.util
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
VIZ_DIR = REPO_ROOT / "bench" / "viz"
EXTRACT_DATA_PATH = VIZ_DIR / "extract_data.py"
RENDER_BENCHMARK_PATH = VIZ_DIR / "render_benchmark.py"
RENDER_CHARTS_PATH = VIZ_DIR / "render_charts.py"


def load_module(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestExtractData(unittest.TestCase):
    def test_no_hardcoded_administrator_path(self):
        src = EXTRACT_DATA_PATH.read_text(encoding="utf-8")
        self.assertNotIn(r"C:\Users\Administrator", src)

    def test_missing_log_dir_fails_with_usage_error(self):
        env = dict(os.environ)
        env.pop("AUREX_AUDIT_LOG_DIR", None)
        res = subprocess.run(
            [sys.executable, str(EXTRACT_DATA_PATH)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("--log-dir", res.stderr)
        self.assertIn("AUREX_AUDIT_LOG_DIR", res.stderr)

    def test_cli_and_env_overrides(self):
        mod = load_module(EXTRACT_DATA_PATH, "extract_data_under_test")
        with mock.patch.dict(os.environ, {"AUREX_AUDIT_LOG_DIR": "/tmp/from_env"}, clear=False):
            args_env = mod.build_arg_parser().parse_args([])
            self.assertEqual(args_env.log_dir, "/tmp/from_env")

            args_cli = mod.build_arg_parser().parse_args(
                ["--log-dir", "/tmp/from_cli", "--out-dir", "/tmp/out_cli"]
            )
            self.assertEqual(args_cli.log_dir, "/tmp/from_cli")
            self.assertEqual(args_cli.out_dir, "/tmp/out_cli")


class TestRenderScripts(unittest.TestCase):
    def _assert_browser_discovery(self, mod):
        with tempfile.TemporaryDirectory() as tmp:
            fake_browser = pathlib.Path(tmp) / "fake-browser"
            fake_browser.write_text("#!/bin/sh\n", encoding="utf-8")

            # Explicit --browser file path takes precedence over AUREX_BROWSER.
            with mock.patch.dict(os.environ, {"AUREX_BROWSER": "/nonexistent/env"}, clear=False):
                self.assertEqual(mod.resolve_browser(str(fake_browser)), str(fake_browser))

            # AUREX_BROWSER is used when --browser is omitted.
            with mock.patch.dict(os.environ, {"AUREX_BROWSER": str(fake_browser)}, clear=False):
                self.assertEqual(mod.resolve_browser(None), str(fake_browser))

            # shutil.which discovery fallback when neither flag nor env is set.
            with mock.patch.dict(os.environ, {"AUREX_BROWSER": ""}, clear=False), mock.patch.object(
                mod.shutil, "which", side_effect=lambda name: "/usr/bin/chromium" if name == "chromium" else None
            ):
                self.assertEqual(mod.resolve_browser(None), "/usr/bin/chromium")

            # Clear error if no browser exists.
            with mock.patch.dict(os.environ, {"AUREX_BROWSER": ""}, clear=False), mock.patch.object(
                mod.shutil, "which", return_value=None
            ), mock.patch.object(mod.sys, "platform", "linux"):
                with self.assertRaises(FileNotFoundError) as ctx:
                    mod.resolve_browser(None)
                self.assertIn("--svg-only", str(ctx.exception))

    def test_render_benchmark_browser_discovery(self):
        mod = load_module(RENDER_BENCHMARK_PATH, "render_benchmark_under_test")
        self._assert_browser_discovery(mod)

    def test_render_charts_browser_discovery(self):
        mod = load_module(RENDER_CHARTS_PATH, "render_charts_under_test")
        self._assert_browser_discovery(mod)

    def test_render_benchmark_svg_only_in_temp_dir(self):
        mod = load_module(RENDER_BENCHMARK_PATH, "render_benchmark_svg_test")
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(mod, "DIR", tmp), mock.patch.object(
                mod, "resolve_browser", side_effect=AssertionError("browser must not be called in --svg-only mode")
            ):
                mod.main(["--lang", "en-US", "--svg-only"])
            self.assertTrue((pathlib.Path(tmp) / "aurex_vs_onednn_keynote_en-US.svg").is_file())
            self.assertTrue((pathlib.Path(tmp) / "aurex_vs_onednn_domain1_en-US.svg").is_file())

    def test_render_charts_svg_only_in_temp_dir(self):
        mod = load_module(RENDER_CHARTS_PATH, "render_charts_svg_test")
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(mod, "DIR", tmp), mock.patch.object(
                mod, "resolve_browser", side_effect=AssertionError("browser must not be called in --svg-only mode")
            ):
                mod.main(["--svg-only"])
            self.assertTrue((pathlib.Path(tmp) / "aurex_vs_onednn_keynote.svg").is_file())
            self.assertTrue((pathlib.Path(tmp) / "aurex_vs_onednn_domain1.svg").is_file())


if __name__ == "__main__":
    unittest.main()
