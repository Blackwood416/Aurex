"""Unit tests for ops/check_api_coverage.py and Portable CI wiring."""

from __future__ import annotations

import io
import json
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ops"))

import check_api_coverage  # noqa: E402


def _make_synthetic_repo(
    root: pathlib.Path,
    *,
    graph_hpp: str = "",
    ops_hpp: str = "",
    test_cpp: str = "",
) -> None:
    inc_dir = root / "include" / "aurex"
    tests_dir = root / "tests"
    inc_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)
    (inc_dir / "graph.hpp").write_text(graph_hpp, encoding="utf-8")
    (inc_dir / "ops.hpp").write_text(ops_hpp, encoding="utf-8")
    (tests_dir / "test_sample.cpp").write_text(test_cpp, encoding="utf-8")


class TestCheckApiCoverage(unittest.TestCase):
    def test_strip_cpp_comments_preserves_literals_and_newlines(self):
        src = (
            'const char* url = "https://example.com /* not a comment */";\n'
            "// mul_f32(ctx, a, b, out);\n"
            "/* block comment\n"
            "   silu_f32(ctx, x, out);\n"
            "*/\n"
            "gelu_f32(ctx, x, out); // trailing comment\n"
        )
        stripped = check_api_coverage.strip_cpp_comments(src)
        self.assertIn("https://example.com /* not a comment */", stripped)
        self.assertNotIn("mul_f32", stripped)
        self.assertNotIn("silu_f32", stripped)
        self.assertIn("gelu_f32(ctx, x, out);", stripped)
        self.assertEqual(src.count("\n"), stripped.count("\n"))

    def test_comments_do_not_count_as_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _make_synthetic_repo(
                root,
                graph_hpp=(
                    "class GraphBuilder {\n"
                    "public:\n"
                    "    TensorId foo_op(TensorId x);\n"
                    "private:\n"
                    "};\n"
                ),
                ops_hpp=(
                    "namespace aurex {\n"
                    "void foo_op(Context& ctx);\n"
                    "void bar_op(Context& ctx);\n"
                    "namespace l0 {\n"
                    "std::string append_foo_l0(Context& ctx);\n"
                    "} // namespace l0\n"
                    "} // namespace aurex\n"
                ),
                test_cpp=(
                    "// gb.foo_op(x);\n"
                    "/* foo_op(ctx); append_foo_l0(ctx); */\n"
                    "bar_op(ctx);\n"
                ),
            )
            rep = check_api_coverage.analyze_coverage(root)
            self.assertEqual(rep["graph_covered"], 0)
            self.assertEqual(rep["graph_uncovered"], ["foo_op"])
            self.assertEqual(rep["eager_covered"], 1)
            self.assertEqual(rep["eager_uncovered"], ["foo_op"])
            self.assertEqual(rep["l0_covered"], 0)
            self.assertEqual(rep["l0_uncovered"], ["append_foo_l0"])

    def test_member_calls_and_prefixes_excluded_from_eager_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _make_synthetic_repo(
                root,
                graph_hpp=(
                    "class GraphBuilder {\n"
                    "public:\n"
                    "    TensorId mul_f32(TensorId a, TensorId b);\n"
                    "    TensorId silu_f32(TensorId x);\n"
                    "    TensorId gelu_f32(TensorId x);\n"
                    "private:\n"
                    "};\n"
                ),
                ops_hpp=(
                    "namespace aurex {\n"
                    "void mul_f32(Context& ctx);\n"
                    "void silu_f32(Context& ctx);\n"
                    "void gelu_f32(Context& ctx);\n"
                    "void bias_add_f32(Context& ctx);\n"
                    "} // namespace aurex\n"
                ),
                test_cpp=(
                    "gb.mul_f32(a, b);\n"
                    "ptr->silu_f32(x);\n"
                    "gb. gelu_f32(x);\n"
                    "helper_bias_add_f32(ctx);\n"
                    "aurex::gelu_f32(ctx);\n"
                ),
            )
            rep = check_api_coverage.analyze_coverage(root)
            # GraphBuilder matches .method( calls (including 'gb. gelu_f32(')
            self.assertEqual(rep["graph_covered"], 2)
            self.assertEqual(rep["graph_uncovered"], ["silu_f32"])
            # Eager matches ONLY free/namespace-qualified calls (aurex::gelu_f32)
            self.assertEqual(rep["eager_covered"], 1)
            self.assertEqual(rep["eager_uncovered"], ["bias_add_f32", "mul_f32", "silu_f32"])

    def test_namespace_l0_extraction_and_threshold_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _make_synthetic_repo(
                root,
                graph_hpp="class GraphBuilder {\npublic:\nprivate:\n};\n",
                ops_hpp=(
                    "namespace aurex {\n"
                    "void eager_a(Context& ctx);\n"
                    "namespace l0 {\n"
                    "size_t scratch_a_bytes(int n);\n"
                    "std::string append_a_l0(Context& ctx);\n"
                    "std::string append_b_l0(Context& ctx);\n"
                    "} // namespace l0\n"
                    "namespace detail {\n"
                    "void internal_helper_not_public(Context& ctx);\n"
                    "} // namespace detail\n"
                    "} // namespace aurex\n"
                ),
                test_cpp=(
                    "eager_a(ctx);\n"
                    "l0::append_a_l0(ctx);\n"
                    "scratch_a_bytes(16);\n"
                ),
            )
            rep = check_api_coverage.analyze_coverage(root)
            self.assertEqual(rep["eager_total"], 1)
            self.assertEqual(rep["eager_covered"], 1)
            self.assertEqual(rep["l0_total"], 3)
            self.assertEqual(rep["l0_covered"], 2)
            self.assertEqual(rep["l0_uncovered"], ["append_b_l0"])
            self.assertAlmostEqual(rep["l0_pct"], 66.67, places=2)

            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc_fail = check_api_coverage.main(["--root", str(root), "--min-l0-pct", "80"])
            self.assertEqual(rc_fail, 1)
            self.assertIn("L0 ops 2/3", out_buf.getvalue())
            self.assertIn("FAIL: L0 op coverage", err_buf.getvalue())

            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                rc_pass = check_api_coverage.main(["--root", str(root), "--json", "--min-l0-pct", "60"])
            self.assertEqual(rc_pass, 0)
            payload = json.loads(out_buf.getvalue())
            self.assertEqual(payload["l0_total"], 3)
            self.assertEqual(payload["l0_uncovered"], ["append_b_l0"])

    def test_analyze_real_repository(self):
        rep = check_api_coverage.analyze_coverage(REPO_ROOT)
        self.assertGreater(rep["graph_total"], 100)
        self.assertGreater(rep["eager_total"], 200)
        self.assertGreaterEqual(rep["l0_total"], 136)
        self.assertEqual(rep["eager_uncovered"], [], msg=f"Uncovered eager: {rep['eager_uncovered']}")
        self.assertEqual(rep["eager_pct"], 100.0)
        self.assertGreaterEqual(rep["graph_pct"], 95.0, msg=f"Uncovered graph: {rep['graph_uncovered']}")

    def test_cli_json_and_thresholds(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = check_api_coverage.main(
                ["--root", str(REPO_ROOT), "--json", "--min-eager-pct", "100", "--min-graph-pct", "95"]
            )
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["eager_uncovered"], [])
        self.assertGreaterEqual(data["l0_total"], 136)
        self.assertGreaterEqual(data["overall_pct"], 95.0)

    def test_portable_ci_invokes_api_coverage_and_docs_drift(self):
        ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("ops/check_api_coverage.py", ci_text)
        self.assertIn("ops/check_docs_drift.py", ci_text)


if __name__ == "__main__":
    unittest.main()
