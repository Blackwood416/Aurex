"""Doc-contract regression tests for portable CI and parameterized script CLI/env flags."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
README_PATH = REPO_ROOT / "README.md"
AGENTS_PATH = REPO_ROOT / "AGENTS.md"
METHODOLOGY_PATH = REPO_ROOT / "bench" / "viz" / "BENCHMARK_METHODOLOGY.md"


class TestDocsCliContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.readme_text = README_PATH.read_text(encoding="utf-8")
        cls.agents_text = AGENTS_PATH.read_text(encoding="utf-8")
        cls.methodology_text = METHODOLOGY_PATH.read_text(encoding="utf-8")

    def test_readme_and_agents_document_portable_ci(self) -> None:
        required_tokens = (
            ".github/workflows/ci.yml",
            "ubuntu-latest",
            "windows-latest",
            "tests/python",
            "CheckRepoInvariants.cmake",
        )
        for doc_name, text in (("README.md", self.readme_text), ("AGENTS.md", self.agents_text)):
            for token in required_tokens:
                self.assertIn(
                    token,
                    text,
                    msg=f"{doc_name} must document portable CI contract token {token!r}",
                )

    def test_docs_document_bench_viz_cli_and_env_flags(self) -> None:
        required_tokens = (
            "--log-dir",
            "AUREX_AUDIT_LOG_DIR",
            "--out-dir",
            "--svg-only",
            "--browser",
            "AUREX_BROWSER",
            "render_benchmark.py",
            "render_charts.py",
        )
        for doc_name, text in (
            ("README.md", self.readme_text),
            ("AGENTS.md", self.agents_text),
            ("bench/viz/BENCHMARK_METHODOLOGY.md", self.methodology_text),
        ):
            for token in required_tokens:
                self.assertIn(
                    token,
                    text,
                    msg=f"{doc_name} must document bench/viz contract token {token!r}",
                )

    def test_readme_removes_stale_fixed_author_log_paths_claim(self) -> None:
        self.assertNotIn(
            "fixed author log paths",
            self.readme_text.lower(),
            msg="README.md must not retain the obsolete 'fixed author log paths' claim",
        )

    def test_agents_documents_gpu_lease_overrides_and_non_windows_behavior(self) -> None:
        required_tokens = (
            "--setvars",
            "AUREX_SETVARS",
            "ONEAPI_ROOT",
            "--genrun",
            "AUREX_GENRUN",
            "--canary-bin",
            "AUREX_CANARY_BIN",
            "--canary-exe",
            "AUREX_CANARY_EXE",
            "--help",
            "--status",
        )
        for token in required_tokens:
            self.assertIn(
                token,
                self.agents_text,
                msg=f"AGENTS.md must document ops/gpu_lease.py contract token {token!r}",
            )

    def test_documented_script_flags_match_live_help_output(self) -> None:
        script_expectations = {
            REPO_ROOT / "bench" / "viz" / "extract_data.py": (
                "--log-dir",
                "AUREX_AUDIT_LOG_DIR",
                "--out-dir",
            ),
            REPO_ROOT / "bench" / "viz" / "render_benchmark.py": (
                "--svg-only",
                "--browser",
                "AUREX_BROWSER",
            ),
            REPO_ROOT / "bench" / "viz" / "render_charts.py": (
                "--svg-only",
                "--browser",
                "AUREX_BROWSER",
            ),
            REPO_ROOT / "ops" / "gpu_lease.py": (
                "--setvars",
                "AUREX_SETVARS",
                "ONEAPI_ROOT",
                "--genrun",
                "AUREX_GENRUN",
                "--canary-bin",
                "AUREX_CANARY_BIN",
                "--canary-exe",
                "AUREX_CANARY_EXE",
                "--status",
            ),
        }
        for script_path, expected_tokens in script_expectations.items():
            proc = subprocess.run(
                [sys.executable, str(script_path), "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"{script_path.name} --help failed: {proc.stderr}",
            )
            for token in expected_tokens:
                self.assertIn(
                    token,
                    proc.stdout,
                    msg=f"{script_path.name} --help is missing documented token {token!r}",
                )


if __name__ == "__main__":
    unittest.main()
