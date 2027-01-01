#!/usr/bin/env python3
"""Host-only documentation, umbrella header, and test-banner drift check for Aurex.

Uses only the Python 3 standard library so it runs on Linux and Windows without
oneAPI, Level Zero, or GPU hardware.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"aurex/([^"]+)"', re.MULTILINE)
ADD_LIBRARY_RE = re.compile(r"add_library\(\s*aurex\b([^)]*)\)", re.DOTALL)
KERNEL_FILE_RE = re.compile(r"\bsrc/kernels/([A-Za-z0-9_]+\.cpp)\b")
TEST_EXEC_RE = re.compile(r"add_executable\(\s*(test_[A-Za-z0-9_]+)\b")
V02_MAIN_RE = re.compile(r"\bint\s+main\s*\([^)]*\)\s*\{(.*)$", re.DOTALL)
V02_TEST_CALL_RE = re.compile(r"\b(test_[a-zA-Z0-9_]+)\s*\(")
V02_BANNER_RE = re.compile(r"ALL\s+(\d+)\s+AUREX\s+v0\.2\s+TESTS\s+PASSED")
DOC_V02_GROUPS_RE = re.compile(r"`test_aurex_v02`\s*\((\d+)\s+(?:test\s+)?groups\b")


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text



CMAKE_VERSION_RE = re.compile(r"project\(\s*Aurex\s+VERSION\s+(\d+)\.(\d+)\.(\d+)")
HDR_VER_MAJOR_RE = re.compile(r"^\s*#\s*define\s+AUREX_VERSION_MAJOR\s+(\d+)", re.MULTILINE)
HDR_VER_MINOR_RE = re.compile(r"^\s*#\s*define\s+AUREX_VERSION_MINOR\s+(\d+)", re.MULTILINE)
HDR_VER_PATCH_RE = re.compile(r"^\s*#\s*define\s+AUREX_VERSION_PATCH\s+(\d+)", re.MULTILINE)
HDR_VER_STR_RE = re.compile(r'^\s*#\s*define\s+AUREX_VERSION_STRING\s+"([^"]+)"', re.MULTILINE)


def check_version_sync(root: pathlib.Path, cmake_text: str) -> list[str]:
    """Verify include/aurex/version.hpp matches project(Aurex VERSION ...) when present."""
    ver_hdr = root / "include" / "aurex" / "version.hpp"
    if not ver_hdr.is_file():
        return []
    cm = CMAKE_VERSION_RE.search(cmake_text)
    if not cm:
        return ["CMakeLists.txt: could not parse project(Aurex VERSION x.y.z)"]
    ver_txt = ver_hdr.read_text(encoding="utf-8")
    m_maj = HDR_VER_MAJOR_RE.search(ver_txt)
    m_min = HDR_VER_MINOR_RE.search(ver_txt)
    m_pat = HDR_VER_PATCH_RE.search(ver_txt)
    m_str = HDR_VER_STR_RE.search(ver_txt)
    if not (m_maj and m_min and m_pat and m_str):
        return ["include/aurex/version.hpp: missing AUREX_VERSION_* macro definitions"]
    expected = (cm.group(1), cm.group(2), cm.group(3))
    actual = (m_maj.group(1), m_min.group(1), m_pat.group(1))
    expected_str = ".".join(expected)
    if actual != expected or m_str.group(1) != expected_str:
        return [
            f"Version drift: CMakeLists.txt declares {expected_str}, "
            f"but include/aurex/version.hpp declares {'.'.join(actual)} ({m_str.group(1)!r})"
        ]
    return []


def check_umbrella_header(root: pathlib.Path) -> tuple[list[str], int]:
    """Verify include/aurex/aurex.hpp directly includes every sibling public header."""
    errors: list[str] = []
    inc_dir = root / "include" / "aurex"
    umbrella = inc_dir / "aurex.hpp"
    if not umbrella.is_file():
        return [f"Missing umbrella header: {umbrella}"], 0

    sibling_headers = sorted(
        p.name for p in inc_dir.glob("*.hpp") if p.name != "aurex.hpp"
    )
    included = set(INCLUDE_RE.findall(umbrella.read_text(encoding="utf-8")))

    missing = [h for h in sibling_headers if h not in included]
    if missing:
        errors.append(
            "include/aurex/aurex.hpp is missing direct #include(s) for sibling header(s): "
            + ", ".join(missing)
        )

    dangling = sorted(h for h in included if h not in set(sibling_headers))
    if dangling:
        errors.append(
            "include/aurex/aurex.hpp includes non-existent sibling header(s): "
            + ", ".join(dangling)
        )

    return errors, len(sibling_headers)


def extract_cmake_kernels(cmake_text: str) -> list[str]:
    """Return kernel .cpp basenames registered in add_library(aurex ...)."""
    match = ADD_LIBRARY_RE.search(cmake_text)
    if not match:
        return []
    seen: set[str] = set()
    kernels: list[str] = []
    for name in KERNEL_FILE_RE.findall(match.group(1)):
        if name not in seen:
            seen.add(name)
            kernels.append(name)
    return kernels


def extract_cmake_unit_tests(cmake_text: str) -> list[str]:
    """Return unit test executable names registered via add_executable(test_* ...)."""
    seen: set[str] = set()
    tests: list[str] = []
    for name in TEST_EXEC_RE.findall(cmake_text):
        if name not in seen:
            seen.add(name)
            tests.append(name)
    return tests


def check_docs_coverage(
    root: pathlib.Path, kernels: list[str], tests: list[str]
) -> list[str]:
    """Verify README.md and AGENTS.md list all CMake kernel sources and unit test executables."""
    errors: list[str] = []
    if not kernels:
        errors.append("CMakeLists.txt: no src/kernels/*.cpp entries found in add_library(aurex ...)")
    if not tests:
        errors.append("CMakeLists.txt: no test_* executables found via add_executable(...)")

    for doc_name in ("README.md", "AGENTS.md"):
        doc_path = root / doc_name
        if not doc_path.is_file():
            errors.append(f"Missing documentation file: {doc_name}")
            continue
        doc_text = doc_path.read_text(encoding="utf-8")

        missing_kernels = [k for k in kernels if k not in doc_text]
        if missing_kernels:
            errors.append(
                f"{doc_name} omits CMakeLists.txt kernel source file(s): "
                + ", ".join(missing_kernels)
            )

        missing_tests = [t for t in tests if t not in doc_text]
        if missing_tests:
            errors.append(
                f"{doc_name} omits CMakeLists.txt unit test executable(s): "
                + ", ".join(missing_tests)
            )

    return errors


def check_v02_test_banner(root: pathlib.Path) -> tuple[list[str], int]:
    """Verify test_aurex_v02.cpp pass banner and docs match the invoked test function count."""
    errors: list[str] = []
    test_path = root / "tests" / "test_aurex_v02.cpp"
    if not test_path.is_file():
        return [f"Missing test source: {test_path}"], 0

    src = test_path.read_text(encoding="utf-8")
    main_match = V02_MAIN_RE.search(src)
    if not main_match:
        return ["tests/test_aurex_v02.cpp: could not locate int main()"], 0

    main_body = _strip_cpp_comments(main_match.group(1))
    invoked = V02_TEST_CALL_RE.findall(main_body)
    invoked_count = len(invoked)

    banner_match = V02_BANNER_RE.search(main_body)
    if not banner_match:
        errors.append(
            "tests/test_aurex_v02.cpp: could not locate 'ALL <N> AUREX v0.2 TESTS PASSED' banner"
        )
    else:
        banner_count = int(banner_match.group(1))
        if banner_count != invoked_count:
            errors.append(
                f"tests/test_aurex_v02.cpp banner reports {banner_count} tests, "
                f"but main() invokes {invoked_count} test functions"
            )

    for doc_name in ("README.md", "AGENTS.md"):
        doc_path = root / doc_name
        if not doc_path.is_file():
            continue
        doc_text = doc_path.read_text(encoding="utf-8")
        doc_match = DOC_V02_GROUPS_RE.search(doc_text)
        if not doc_match:
            errors.append(
                f"{doc_name}: could not locate '`test_aurex_v02` (<N> [test] groups' count"
            )
        else:
            doc_count = int(doc_match.group(1))
            if doc_count != invoked_count:
                errors.append(
                    f"{doc_name} reports {doc_count} test_aurex_v02 groups, "
                    f"but tests/test_aurex_v02.cpp main() invokes {invoked_count}"
                )

    return errors, invoked_count


def run_checks(root: pathlib.Path) -> tuple[list[str], dict[str, int]]:
    """Run all drift checks against repository root and return (errors, stats)."""
    errors: list[str] = []
    cmake_path = root / "CMakeLists.txt"
    if not cmake_path.is_file():
        return [f"Missing CMakeLists.txt at {cmake_path}"], {}

    cmake_text = cmake_path.read_text(encoding="utf-8")
    kernels = extract_cmake_kernels(cmake_text)
    tests = extract_cmake_unit_tests(cmake_text)

    umbrella_errs, header_count = check_umbrella_header(root)
    errors.extend(umbrella_errs)
    errors.extend(check_docs_coverage(root, kernels, tests))
    errors.extend(check_version_sync(root, cmake_text))
    v02_errs, v02_count = check_v02_test_banner(root)
    errors.extend(v02_errs)

    stats = {
        "sibling_headers": header_count,
        "kernels": len(kernels),
        "unit_tests": len(tests),
        "v02_groups": v02_count,
    }
    return errors, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Aurex docs, umbrella header, and test banner stay in sync."
    )
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[1],
        help="Path to the Aurex repository root (default: auto-detected).",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    errors, stats = run_checks(root)
    if errors:
        print(f"Aurex docs drift check FAILED ({len(errors)} issue(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        "Aurex docs drift check PASSED "
        f"({stats['sibling_headers']} sibling headers in aurex.hpp, "
        f"{stats['kernels']} kernels, "
        f"{stats['unit_tests']} unit tests, "
        f"{stats['v02_groups']} test_aurex_v02 groups)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
