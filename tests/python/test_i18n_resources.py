"""Unit tests for bench/viz/i18n_resources.py."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
I18N_PATH = REPO_ROOT / "bench" / "viz" / "i18n_resources.py"
DATA_PATH = REPO_ROOT / "bench" / "viz" / "aurex_vs_onednn_202cases.json"

EXPECTED_SUITES = {
    "Aurex v0.2",
    "Aurex GEMM-Ext",
    "Aurex Module-2",
    "Aurex Conv+Pool",
    "Aurex FP16 Line",
    "Aurex Module 5",
    "Aurex Eltwise",
}


def _load_i18n():
    spec = importlib.util.spec_from_file_location("aurex_i18n_resources_under_test", I18N_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


i18n_resources = _load_i18n()


def _iter_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_strings(item)


class TestI18nResources(unittest.TestCase):
    def test_required_locales_and_key_parity(self):
        locales = i18n_resources.LOCALES
        self.assertEqual(set(locales.keys()), {"zh-CN", "en-US"})
        zh = locales["zh-CN"]
        en = locales["en-US"]
        self.assertEqual(zh["lang_attr"], "zh-CN")
        self.assertEqual(en["lang_attr"], "en-US")

        for section in ("layout", "keynote", "domain1"):
            self.assertEqual(set(zh[section].keys()), set(en[section].keys()), f"Key mismatch in {section}")

    def test_suite_names_cover_all_seven_suites(self):
        for lang, loc in i18n_resources.LOCALES.items():
            suite_names = loc["keynote"]["suite_names"]
            self.assertEqual(set(suite_names.keys()), EXPECTED_SUITES, f"Missing suites in {lang}")
            for suite_tag, entry in suite_names.items():
                self.assertEqual(len(entry), 3, f"Expected 3-tuple for {lang}/{suite_tag}")
                title, sub_tpl, is_gemm = entry
                self.assertIsInstance(title, str)
                self.assertIsInstance(sub_tpl, str)
                self.assertIsInstance(is_gemm, bool)
                # Ensure template formats cleanly with nr
                sub_tpl.format(nr=1.42)

    def test_en_us_has_no_cjk_characters(self):
        en_strings = list(_iter_strings(i18n_resources.LOCALES["en-US"]))
        self.assertGreater(len(en_strings), 0)
        for text in en_strings:
            cjk = re.findall(r"[\u4e00-\u9fff]", text)
            self.assertEqual(cjk, [], f"Unexpected CJK characters in en-US resource: {text!r}")

    def test_row_specs_resolve_in_benchmark_json(self):
        data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
        cases = data["cases"]

        def _has_case(suite_sub: str, name_sub: str) -> bool:
            return any(
                (suite_sub in c["suite_tag"] or suite_sub in c["suite"]) and name_sub in c["name"]
                for c in cases
            )

        for lang, loc in i18n_resources.LOCALES.items():
            for _lbl, s_sub, n_sub, _unit, _hi in loc["keynote"]["gemm_rows"]:
                self.assertTrue(_has_case(s_sub, n_sub), f"{lang} gemm_rows missing ({s_sub}, {n_sub})")
            for _lbl, _ws, s_sub, n_sub in loc["domain1"]["vram_rows"]:
                self.assertTrue(_has_case(s_sub, n_sub), f"{lang} vram_rows missing ({s_sub}, {n_sub})")
            for _lbl, _ws, s_sub, n_sub in loc["domain1"]["cache_rows"]:
                self.assertTrue(_has_case(s_sub, n_sub), f"{lang} cache_rows missing ({s_sub}, {n_sub})")
            for _lbl, _desc, n_sub in loc["domain1"]["t3_rows"]:
                self.assertTrue(_has_case("Aurex Eltwise", n_sub), f"{lang} t3_rows missing {n_sub}")

    def test_keynote_footers_reference_benchmark_methodology_md(self):
        for lang, loc in i18n_resources.LOCALES.items():
            footer = loc["keynote"]["footer_left"]
            self.assertIn("BENCHMARK_METHODOLOGY.md", footer, f"{lang} footer_left must cite BENCHMARK_METHODOLOGY.md")
            self.assertIsNone(
                re.search(r"(?<!BENCHMARK_)METHODOLOGY\.md", footer),
                f"{lang} footer_left must not cite standalone METHODOLOGY.md",
            )


if __name__ == "__main__":
    unittest.main()
