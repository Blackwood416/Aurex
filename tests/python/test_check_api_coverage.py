"""Unit tests for ops/check_api_coverage.py."""

from __future__ import annotations

import io
import json
import pathlib
import sys
import unittest
from contextlib import redirect_stdout

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ops"))

import check_api_coverage  # noqa: E402


class TestCheckApiCoverage(unittest.TestCase):
    def test_analyze_real_repository(self):
        rep = check_api_coverage.analyze_coverage(REPO_ROOT)
        self.assertGreater(rep["graph_total"], 50)
        self.assertGreater(rep["eager_total"], 50)
        self.assertGreaterEqual(rep["eager_pct"], 80.0)
        self.assertGreaterEqual(rep["graph_pct"], 30.0)

    def test_cli_json_and_thresholds(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = check_api_coverage.main(["--root", str(REPO_ROOT), "--json", "--min-eager-pct", "50"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertIn("overall_pct", data)


if __name__ == "__main__":
    unittest.main()
