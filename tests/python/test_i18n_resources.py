"""Deterministic unit tests for bench/viz/i18n_resources.py."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VIZ_DIR = REPO_ROOT / "bench" / "viz"
if str(VIZ_DIR) not in sys.path:
    sys.path.insert(0, str(VIZ_DIR))

import extract_data  # noqa: E402
import i18n_resources  # noqa: E402

CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _iter_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_strings(item)


class I18nResourcesTests(unittest.TestCase):
    def test_required_locales_and_key_parity(self) -> None:
        locales = i18n_resources.LOCALES
        self.assertEqual(set(locales.keys()), {"zh-CN", "en-US"})

        zh = locales["zh-CN"]
        en = locales["en-US"]
        self.assertEqual(zh["lang_attr"], "zh-CN")
        self.assertEqual(en["lang_attr"], "en-US")
        self.assertEqual(set(zh.keys()), set(en.keys()))

        for section in ("layout", "keynote", "domain1"):
            self.assertEqual(set(zh[section].keys()), set(en[section].keys()), msg=f"key mismatch in {section}")

    def test_all_seven_suites_have_localized_names(self) -> None:
        expected_tags = {tag for tag, _ in extract_data.SUITE_FILES}
        self.assertEqual(len(expected_tags), 7)
        for lang, loc in i18n_resources.LOCALES.items():
            suite_names = loc["keynote"]["suite_names"]
            self.assertEqual(set(suite_names.keys()), expected_tags, msg=f"suite_names mismatch in {lang}")

    def test_row_specs_match_across_locales(self) -> None:
        zh = i18n_resources.LOCALES["zh-CN"]
        en = i18n_resources.LOCALES["en-US"]

        zh_gemm = [(s, n, u, hi) for _, s, n, u, hi in zh["keynote"]["gemm_rows"]]
        en_gemm = [(s, n, u, hi) for _, s, n, u, hi in en["keynote"]["gemm_rows"]]
        self.assertEqual(zh_gemm, en_gemm)

        for key in ("vram_rows", "cache_rows"):
            zh_cases = [(s, n) for _, _, s, n in zh["domain1"][key]]
            en_cases = [(s, n) for _, _, s, n in en["domain1"][key]]
            self.assertEqual(zh_cases, en_cases, msg=f"case lookup mismatch in domain1.{key}")

        zh_t3 = [n for _, _, n in zh["domain1"]["t3_rows"]]
        en_t3 = [n for _, _, n in en["domain1"]["t3_rows"]]
        self.assertEqual(zh_t3, en_t3)

    def test_en_us_contains_no_cjk_characters(self) -> None:
        for text in _iter_strings(i18n_resources.LOCALES["en-US"]):
            match = CJK_RE.search(text)
            self.assertIsNone(match, msg=f"Unexpected CJK character in en-US resource: {text!r}")


if __name__ == "__main__":
    unittest.main()
