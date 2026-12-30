"""Static repository, CMakePresets.json, GPU CTest metadata, and py_compile invariant checks."""

from __future__ import annotations

import json
import pathlib
import py_compile
import re
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CMAKELISTS_PATH = REPO_ROOT / "CMakeLists.txt"
CMAKE_PRESETS_PATH = REPO_ROOT / "CMakePresets.json"

REQUIRED_GPU_PRESETS = ("win-jit", "win-aot-dg2", "linux-aot-dg2")

EXPECTED_GPU_CTEST_TARGETS = (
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
)

ADD_TEST_RE = re.compile(r"add_test\(\s*NAME\s+([A-Za-z0-9_]+)\s+COMMAND\s+([A-Za-z0-9_]+)\s*\)")
SET_PROPS_RE = re.compile(
    r"set_tests_properties\(\s*([A-Za-z0-9_]+)\s+PROPERTIES\s+([^)]+)\)",
    re.MULTILINE,
)


def validate_cmake_presets(raw_text: str) -> dict:
    """Validate CMakePresets.json structure and required GPU presets."""
    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError("CMakePresets.json root must be a JSON object")
    if data.get("version", 0) < 6:
        raise ValueError(f"CMakePresets.json version must be >= 6, got {data.get('version')!r}")
    min_ver = data.get("cmakeMinimumRequired")
    if not isinstance(min_ver, dict) or (min_ver.get("major", 0), min_ver.get("minor", 0)) < (3, 24):
        raise ValueError(f"cmakeMinimumRequired must be >= 3.24, got {min_ver!r}")

    configure = {p["name"]: p for p in data.get("configurePresets", []) if isinstance(p, dict) and "name" in p}
    build = {p["name"]: p for p in data.get("buildPresets", []) if isinstance(p, dict) and "name" in p}
    test = {p["name"]: p for p in data.get("testPresets", []) if isinstance(p, dict) and "name" in p}

    for preset_name in REQUIRED_GPU_PRESETS:
        if preset_name not in configure:
            raise ValueError(f"Missing required configurePreset: {preset_name}")
        if preset_name not in build:
            raise ValueError(f"Missing required buildPreset: {preset_name}")
        if preset_name not in test:
            raise ValueError(f"Missing required testPreset: {preset_name}")
        if build[preset_name].get("configurePreset") != preset_name:
            raise ValueError(f"buildPreset {preset_name} must reference configurePreset {preset_name}")
        if test[preset_name].get("configurePreset") != preset_name:
            raise ValueError(f"testPreset {preset_name} must reference configurePreset {preset_name}")

    for section_name, section_map in (("buildPresets", build), ("testPresets", test)):
        for name, preset in section_map.items():
            ref = preset.get("configurePreset")
            if ref not in configure:
                raise ValueError(f"{section_name}[{name}] references unknown configurePreset {ref!r}")

    return data


def validate_gpu_ctest_invariants(cmake_text: str) -> dict[str, str]:
    """Validate all 10 GPU CTest registrations preserve LABELS 'gpu;aurex' and RESOURCE_LOCK aila_gpu."""
    registered = {m.group(1): m.group(2) for m in ADD_TEST_RE.finditer(cmake_text)}
    props = {m.group(1): m.group(2) for m in SET_PROPS_RE.finditer(cmake_text)}

    missing_registered = [t for t in EXPECTED_GPU_CTEST_TARGETS if t not in registered]
    if missing_registered:
        raise ValueError(f"Missing expected add_test registrations: {missing_registered}")

    for target in EXPECTED_GPU_CTEST_TARGETS:
        prop_blob = props.get(target)
        if not prop_blob:
            raise ValueError(f"CTest target {target!r} is missing set_tests_properties(...)")
        if not re.search(r'LABELS\s+"gpu;aurex"', prop_blob):
            raise ValueError(f"CTest target {target!r} must preserve LABELS \"gpu;aurex\"")
        if not re.search(r"RESOURCE_LOCK\s+aila_gpu\b", prop_blob):
            raise ValueError(f"CTest target {target!r} must preserve RESOURCE_LOCK aila_gpu")
        if not re.search(r"TIMEOUT\s+\d+\b", prop_blob):
            raise ValueError(f"CTest target {target!r} must specify a numeric TIMEOUT")

    return registered


def discover_repo_python_files(root: pathlib.Path = REPO_ROOT) -> list[pathlib.Path]:
    py_files: list[pathlib.Path] = []
    for rel_dir in ("ops", "bench/viz", "tests/python"):
        base = root / rel_dir
        if base.is_dir():
            py_files.extend(sorted(base.rglob("*.py")))
    return py_files


class TestRepoCMakeInvariants(unittest.TestCase):
    def test_cmake_presets_json_valid_and_complete(self):
        raw = CMAKE_PRESETS_PATH.read_text(encoding="utf-8")
        data = validate_cmake_presets(raw)
        cfg_by_name = {p["name"]: p for p in data["configurePresets"]}
        self.assertEqual(cfg_by_name["win-jit"]["cacheVariables"]["AUREX_SYCL_AOT_DG2"], "OFF")
        self.assertEqual(cfg_by_name["win-aot-dg2"]["cacheVariables"]["AUREX_SYCL_AOT_DG2"], "ON")
        self.assertEqual(cfg_by_name["linux-aot-dg2"]["cacheVariables"]["AUREX_SYCL_AOT_DG2"], "ON")
        self.assertEqual(cfg_by_name["win-jit"]["cacheVariables"]["CMAKE_CXX_COMPILER"], "icx-cl")
        self.assertEqual(cfg_by_name["linux-aot-dg2"]["cacheVariables"]["CMAKE_CXX_COMPILER"], "icpx")

    def test_cmake_presets_validator_rejects_broken_json_and_missing_preset(self):
        with self.assertRaises(json.JSONDecodeError):
            validate_cmake_presets("{ invalid json")

        valid_obj = json.loads(CMAKE_PRESETS_PATH.read_text(encoding="utf-8"))
        valid_obj["configurePresets"] = [
            p for p in valid_obj["configurePresets"] if p.get("name") != "linux-aot-dg2"
        ]
        with self.assertRaises(ValueError):
            validate_cmake_presets(json.dumps(valid_obj))

    def test_cmakelists_gpu_ctest_metadata_invariants(self):
        cmake_text = CMAKELISTS_PATH.read_text(encoding="utf-8")
        registered = validate_gpu_ctest_invariants(cmake_text)
        self.assertEqual(len(EXPECTED_GPU_CTEST_TARGETS), 10)
        for name in EXPECTED_GPU_CTEST_TARGETS:
            self.assertIn(name, registered)

    def test_ctest_validator_rejects_missing_labels_or_resource_lock(self):
        cmake_text = CMAKELISTS_PATH.read_text(encoding="utf-8")

        dropped_label = cmake_text.replace(
            'set_tests_properties(aurex_mvp_tests PROPERTIES LABELS "gpu;aurex" RESOURCE_LOCK aila_gpu TIMEOUT 300)',
            'set_tests_properties(aurex_mvp_tests PROPERTIES LABELS "aurex" RESOURCE_LOCK aila_gpu TIMEOUT 300)',
            1,
        )
        self.assertNotEqual(dropped_label, cmake_text)
        with self.assertRaises(ValueError):
            validate_gpu_ctest_invariants(dropped_label)

        dropped_lock = cmake_text.replace(
            'set_tests_properties(tier3_eltwise_tests PROPERTIES LABELS "gpu;aurex" RESOURCE_LOCK aila_gpu TIMEOUT 300)',
            'set_tests_properties(tier3_eltwise_tests PROPERTIES LABELS "gpu;aurex" TIMEOUT 300)',
            1,
        )
        self.assertNotEqual(dropped_lock, cmake_text)
        with self.assertRaises(ValueError):
            validate_gpu_ctest_invariants(dropped_lock)

    def test_all_python_files_compile_cleanly(self):
        py_files = discover_repo_python_files()
        expected_core = {
            REPO_ROOT / "ops" / "gpu_lease.py",
            REPO_ROOT / "bench" / "viz" / "extract_data.py",
            REPO_ROOT / "bench" / "viz" / "i18n_resources.py",
            REPO_ROOT / "bench" / "viz" / "render_benchmark.py",
            REPO_ROOT / "bench" / "viz" / "render_charts.py",
        }
        self.assertTrue(expected_core.issubset(set(py_files)))

        with tempfile.TemporaryDirectory() as td:
            for idx, py_file in enumerate(py_files):
                cfile = pathlib.Path(td) / f"mod_{idx}.pyc"
                py_compile.compile(str(py_file), cfile=str(cfile), doraise=True)


if __name__ == "__main__":
    unittest.main()
