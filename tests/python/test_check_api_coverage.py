"""Unit tests for ops/check_api_coverage.py and Portable CI wiring."""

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
        self.assertGreater(rep["graph_total"], 100)
        self.assertGreater(rep["eager_total"], 200)
        self.assertGreaterEqual(rep["eager_pct"], 95.0, msg=f"Uncovered eager: {rep['eager_uncovered']}")
        self.assertGreaterEqual(rep["graph_pct"], 95.0, msg=f"Uncovered graph: {rep['graph_uncovered']}")

    def test_cli_json_and_thresholds(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = check_api_coverage.main(
                ["--root", str(REPO_ROOT), "--json", "--min-eager-pct", "95", "--min-graph-pct", "95"]
            )
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertGreaterEqual(data["overall_pct"], 95.0)

    def test_portable_ci_invokes_api_coverage_and_docs_drift(self):
        ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("ops/check_api_coverage.py", ci_text)
        self.assertIn("ops/check_docs_drift.py", ci_text)


if __name__ == "__main__":
    unittest.main()
