"""Unit tests for ops/check_docs_drift.py."""

from __future__ import annotations

import io
import pathlib
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
OPS_DIR = REPO_ROOT / "ops"
if str(OPS_DIR) not in sys.path:
    sys.path.insert(0, str(OPS_DIR))

import check_docs_drift  # noqa: E402


def _make_minimal_repo(tmp: pathlib.Path) -> pathlib.Path:
    """Copy only the files inspected by check_docs_drift.py into a temporary root."""
    (tmp / "include" / "aurex").mkdir(parents=True)
    (tmp / "tests").mkdir(parents=True)
    for hdr in (REPO_ROOT / "include" / "aurex").glob("*.hpp"):
        shutil.copy2(hdr, tmp / "include" / "aurex" / hdr.name)
    shutil.copy2(REPO_ROOT / "CMakeLists.txt", tmp / "CMakeLists.txt")
    shutil.copy2(REPO_ROOT / "README.md", tmp / "README.md")
    shutil.copy2(REPO_ROOT / "AGENTS.md", tmp / "AGENTS.md")
    shutil.copy2(
        REPO_ROOT / "tests" / "test_aurex_v02.cpp",
        tmp / "tests" / "test_aurex_v02.cpp",
    )
    return tmp


class TestCheckDocsDrift(unittest.TestCase):
    def test_passes_on_real_repository(self):
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            rc = check_docs_drift.main(["--root", str(REPO_ROOT)])
        self.assertEqual(rc, 0, msg=stderr_buf.getvalue())
        self.assertIn("PASSED", stdout_buf.getvalue())
        self.assertIn("17 sibling headers", stdout_buf.getvalue())
        self.assertIn("26 kernels", stdout_buf.getvalue())
        self.assertIn("10 unit tests", stdout_buf.getvalue())

    def test_detects_missing_umbrella_include(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_minimal_repo(pathlib.Path(td))
            umbrella = root / "include" / "aurex" / "aurex.hpp"
            text = umbrella.read_text(encoding="utf-8")
            umbrella.write_text(
                text.replace('#include "aurex/ops_mlx_quant.hpp"\n', ""),
                encoding="utf-8",
            )
            errors, _ = check_docs_drift.run_checks(root)
            self.assertTrue(
                any("ops_mlx_quant.hpp" in e for e in errors),
                msg=f"Expected missing ops_mlx_quant.hpp error, got: {errors}",
            )

    def test_detects_missing_test_executable_in_docs(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_minimal_repo(pathlib.Path(td))
            readme = root / "README.md"
            readme.write_text(
                readme.read_text(encoding="utf-8").replace("test_mxfp4", "removed_test"),
                encoding="utf-8",
            )
            errors, _ = check_docs_drift.run_checks(root)
            self.assertTrue(
                any("README.md" in e and "test_mxfp4" in e for e in errors),
                msg=f"Expected missing test_mxfp4 in README.md error, got: {errors}",
            )

    def test_detects_missing_kernel_in_agents_md(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_minimal_repo(pathlib.Path(td))
            agents = root / "AGENTS.md"
            agents.write_text(
                agents.read_text(encoding="utf-8").replace("quant_mxfp4.cpp", "removed_kernel.cpp"),
                encoding="utf-8",
            )
            errors, _ = check_docs_drift.run_checks(root)
            self.assertTrue(
                any("AGENTS.md" in e and "quant_mxfp4.cpp" in e for e in errors),
                msg=f"Expected missing quant_mxfp4.cpp in AGENTS.md error, got: {errors}",
            )

    def test_detects_v02_banner_count_drift(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_minimal_repo(pathlib.Path(td))
            v02 = root / "tests" / "test_aurex_v02.cpp"
            v02.write_text(
                v02.read_text(encoding="utf-8").replace(
                    "ALL 17 AUREX v0.2 TESTS PASSED",
                    "ALL 14 AUREX v0.2 TESTS PASSED",
                ),
                encoding="utf-8",
            )
            stderr_buf = io.StringIO()
            with redirect_stderr(stderr_buf):
                rc = check_docs_drift.main(["--root", str(root)])
            self.assertEqual(rc, 1)
            self.assertIn("banner reports 14 tests", stderr_buf.getvalue())


    def test_detects_version_drift(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_minimal_repo(pathlib.Path(td))
            (root / "include" / "aurex" / "version.hpp").write_text(
                '#pragma once\n'
                '#define AUREX_VERSION_MAJOR 0\n'
                '#define AUREX_VERSION_MINOR 9\n'
                '#define AUREX_VERSION_PATCH 0\n'
                '#define AUREX_VERSION_STRING "0.9.0"\n',
                encoding="utf-8",
            )
            umbrella = root / "include" / "aurex" / "aurex.hpp"
            umbrella.write_text(
                umbrella.read_text(encoding="utf-8") + '#include "aurex/version.hpp"\n',
                encoding="utf-8",
            )
            errors, _ = check_docs_drift.run_checks(root)
            self.assertTrue(
                any("Version drift" in e for e in errors),
                msg=f"Expected version drift error, got: {errors}",
            )


if __name__ == "__main__":
    unittest.main()
