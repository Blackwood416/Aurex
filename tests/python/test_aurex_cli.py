"""Regression tests for scripts/aurex.py, CMakePresets.json, CTest labels, and CI workflows."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import aurex  # noqa: E402


EXPECTED_GPU_TESTS = {
    "aurex_mvp_tests",
    "aurex_v02_tests",
    "aurex_gemm_ext_tests",
    "norm_tensor_tests",
    "aurex_conv_pool_tests",
    "aurex_fp16_tests",
    "moe_quant_tests",
    "mlx_quant_tests",
    "mxfp4_tests",
    "tier3_eltwise_tests",
}


def parse_cmake_test_properties(cmake_text: str) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    pattern = re.compile(r"set_tests_properties\s*\((.*?)\)", re.DOTALL)
    labels_re = re.compile(r'LABELS\s+(?:"([^"]+)"|([^\s)]+))')
    lock_re = re.compile(r'RESOURCE_LOCK\s+(?:"([^"]+)"|([^\s)]+))')

    for match in pattern.finditer(cmake_text):
        body = match.group(1)
        if "PROPERTIES" not in body:
            continue
        names_part, props_part = body.split("PROPERTIES", 1)
        labels_match = labels_re.search(props_part)
        lock_match = lock_re.search(props_part)
        labels = tuple((labels_match.group(1) or labels_match.group(2)).split(";")) if labels_match else ()
        lock = (lock_match.group(1) or lock_match.group(2)) if lock_match else None
        for name in names_part.split():
            result[name] = {"labels": labels, "resource_lock": lock}
    return result


class AurexCliTests(unittest.TestCase):
    def _run_cmd_test(self, argv: list[str], *, is_win: bool) -> tuple[int, list[list[str]]]:
        recorded: list[list[str]] = []

        def fake_run(cmd: list[str], cwd: Path = REPO_ROOT, env: dict[str, str] | None = None) -> int:
            recorded.append(list(cmd))
            return 0

        args = aurex.build_parser().parse_args(argv)
        with mock.patch.object(aurex, "IS_WIN", is_win), mock.patch.object(aurex, "run", side_effect=fake_run):
            rc = aurex.cmd_test(args)
        return rc, recorded

    def test_host_cpp_suite_configures_builds_and_runs_ctest_with_no_tests_error(self) -> None:
        for is_win, expected_preset in ((False, "linux-host"), (True, "win-host")):
            with self.subTest(is_win=is_win):
                rc, cmds = self._run_cmd_test(["test", "--suite", "host-cpp"], is_win=is_win)
                self.assertEqual(rc, 0)
                self.assertEqual(len(cmds), 3)
                self.assertEqual(cmds[0], ["cmake", "--preset", expected_preset, "-B", "build-host"])
                self.assertEqual(cmds[1], ["cmake", "--build", "build-host"])
                ctest_cmd = cmds[2]
                self.assertEqual(ctest_cmd[0], "ctest")
                self.assertEqual(ctest_cmd[ctest_cmd.index("--test-dir") + 1], "build-host")
                self.assertEqual(ctest_cmd[ctest_cmd.index("-L") + 1], "cpu")
                self.assertEqual(ctest_cmd[ctest_cmd.index("-LE") + 1], "gpu")
                self.assertIn("--no-tests=error", ctest_cmd)
                self.assertIn("--output-on-failure", ctest_cmd)

    def test_portable_suite_runs_host_cpp_and_all_python_suites(self) -> None:
        rc, cmds = self._run_cmd_test(["test", "--suite", "portable", "--skip-build"], is_win=False)
        self.assertEqual(rc, 0)
        self.assertEqual(len(cmds), 1 + len(aurex.PYTHON_TEST_SUITES))
        self.assertEqual(cmds[0][0], "ctest")
        self.assertIn("--no-tests=error", cmds[0])
        for cmd, (_, pattern) in zip(cmds[1:], aurex.PYTHON_TEST_SUITES):
            self.assertIn("unittest", cmd)
            self.assertIn(pattern, cmd)

    def test_gpu_suite_runs_ctest_gpu_label_with_no_tests_error(self) -> None:
        for is_win, expected_dir in ((False, "build-dg2"), (True, "build-aot")):
            with self.subTest(is_win=is_win):
                rc, cmds = self._run_cmd_test(["test", "--suite", "gpu"], is_win=is_win)
                self.assertEqual(rc, 0)
                self.assertEqual(len(cmds), 1)
                cmd = cmds[0]
                self.assertEqual(cmd[0], "ctest")
                self.assertEqual(cmd[cmd.index("--test-dir") + 1], expected_dir)
                self.assertEqual(cmd[cmd.index("-L") + 1], "gpu")
                self.assertIn("--no-tests=error", cmd)

    def test_empty_directory_fails_loudly_with_no_tests_error(self) -> None:
        with tempfile.TemporaryDirectory() as empty_dir:
            for suite in ("host-cpp", "gpu"):
                with self.subTest(suite=suite):
                    argv = [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "aurex.py"),
                        "test",
                        "--suite",
                        suite,
                        "--build-dir",
                        empty_dir,
                    ]
                    if suite == "host-cpp":
                        argv.append("--skip-build")
                    res = subprocess.run(argv, cwd=str(REPO_ROOT), capture_output=True, text=True)
                    self.assertNotEqual(res.returncode, 0)
                    self.assertIn("[aurex.py] FAIL:", res.stderr)

    def test_clean_target_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            outside = Path(tmp) / "outside"
            root.mkdir()
            outside.mkdir()
            self.assertEqual(aurex.resolve_clean_target("build-host", root), (root / "build-host").resolve())
            for bad in (".", "", "..", "../outside", str(root.resolve()), str(outside.resolve())):
                with self.assertRaises(ValueError):
                    aurex.resolve_clean_target(bad, root)


class CMakePresetsAndWorkflowGuardrailTests(unittest.TestCase):
    def test_cmake_presets_retain_gpu_presets_and_add_host_presets(self) -> None:
        presets = json.loads((REPO_ROOT / "CMakePresets.json").read_text(encoding="utf-8"))
        self.assertEqual(presets.get("version"), 6)

        cfg = {p["name"]: p for p in presets["configurePresets"]}
        bld = {p["name"]: p for p in presets["buildPresets"]}
        tst = {p["name"]: p for p in presets["testPresets"]}

        for name in ("win-jit", "win-aot-dg2", "linux-aot-dg2", "linux-host", "win-host"):
            self.assertIn(name, cfg)
            self.assertIn(name, bld)
            self.assertIn(name, tst)

        for host_name in ("linux-host", "win-host"):
            self.assertEqual(cfg[host_name]["cacheVariables"]["AUREX_HOST_ONLY"], "ON")
            self.assertEqual(tst[host_name]["execution"]["noTestsAction"], "error")
            self.assertEqual(tst[host_name]["filter"]["include"]["label"], "cpu")
            self.assertEqual(tst[host_name]["filter"]["exclude"]["label"], "gpu")

    def test_cmake_ctest_labels_and_gpu_resource_locks(self) -> None:
        cmake_text = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        props = parse_cmake_test_properties(cmake_text)

        self.assertIn("aurex_host_tests", props)
        self.assertEqual(set(props["aurex_host_tests"]["labels"]), {"cpu", "portable"})
        self.assertIsNone(props["aurex_host_tests"]["resource_lock"])

        for gpu_test in EXPECTED_GPU_TESTS:
            self.assertIn(gpu_test, props)
            self.assertEqual(set(props[gpu_test]["labels"]), {"gpu", "aurex"})
            self.assertEqual(props[gpu_test]["resource_lock"], "aila_gpu")

    def test_workflows_enforce_minimal_permissions_and_stitch_gates(self) -> None:
        ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("contents: read", ci_text)
        self.assertIn("ubuntu-latest", ci_text)
        self.assertIn("windows-latest", ci_text)
        self.assertIn("python scripts/aurex.py test --suite portable", ci_text)

        a770_text = (REPO_ROOT / ".github" / "workflows" / "a770-stitch-verify.yml").read_text(encoding="utf-8")
        self.assertIn("contents: read", a770_text)
        self.assertIn("[self-hosted, windows, x64, a770]", a770_text)
        self.assertIn("pull_request_target:", a770_text)
        self.assertIn("workflow_dispatch:", a770_text)
        self.assertIn("github.event.pull_request.head.repo.full_name == github.repository", a770_text)
        self.assertIn("github.event.pull_request.user.login == 'google-labs-stitch[bot]'", a770_text)
        self.assertIn("startsWith(github.event.pull_request.head.ref, 'stitch/')", a770_text)
        self.assertIn("win-aot-dg2", a770_text)


if __name__ == "__main__":
    unittest.main()
