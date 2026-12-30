"""Unit tests for bench/viz/render_charts.py."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RENDER_CHARTS_PATH = REPO_ROOT / "bench" / "viz" / "render_charts.py"
DATA_PATH = REPO_ROOT / "bench" / "viz" / "aurex_vs_onednn_202cases.json"


def _load_render_charts():
    spec = importlib.util.spec_from_file_location("aurex_render_charts_under_test", RENDER_CHARTS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


render_charts = _load_render_charts()


class TestRenderCharts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    def test_esc_find_case_and_svg_header(self):
        self.assertEqual(render_charts.esc("A & B < C"), "A &amp; B &lt; C")
        hdr = render_charts.svg_header(1280, 720)
        self.assertIn('width="1280" height="720"', hdr)
        self.assertIn('viewBox="0 0 1280 720"', hdr)

        hit = render_charts.find_case(self.data["cases"], "Aurex v0.2", "4096x4096x4096 (XL)")
        self.assertIn("Aurex v0.2", hit["suite"])
        with self.assertRaises(KeyError):
            render_charts.find_case(self.data["cases"], "Aurex v0.2", "missing_case_xyz")

    def test_build_main_and_domain1_svgs_are_valid_xml(self):
        main_svg = render_charts.build_main_svg(self.data)
        domain1_svg = render_charts.build_domain1_svg(self.data)

        root_main = ET.fromstring(main_svg)
        root_d1 = ET.fromstring(domain1_svg)
        self.assertTrue(root_main.tag.endswith("svg"))
        self.assertTrue(root_d1.tag.endswith("svg"))
        self.assertEqual(root_main.attrib.get("width"), "3840")
        self.assertEqual(root_d1.attrib.get("height"), "2160")

    def test_build_svgs_align_with_json_and_have_no_stale_commit_strings(self):
        summ = self.data["summary"]
        main_svg = render_charts.build_main_svg(self.data)
        domain1_svg = render_charts.build_domain1_svg(self.data)

        expected_median = f'{summ["median"]:.2f}×'
        self.assertIn(f">{expected_median}</text>", main_svg)
        self.assertIn(">0.50×</text>", main_svg)
        self.assertIn(f'{summ["win"]} WIN / {summ["tie"]} TIE / {summ["lose"]} LOSE', main_svg)
        self.assertIn(f'{summ["lose"]} LOSE', main_svg)
        self.assertNotIn("Commit 2ad91cf", main_svg)
        self.assertNotIn("Commit 2ad91cf", domain1_svg)
        self.assertNotIn("0 LOSE", main_svg)
        self.assertNotIn(">1.18×</text>", main_svg)
        self.assertNotIn("均在 TIE 区间", main_svg)

    def test_render_png_and_downscaled_preview_mocked(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            svg_path = td_path / "main.svg"
            png_path = td_path / "main.png"
            out_preview = td_path / "preview.png"
            svg_path.write_text("<svg/>", encoding="utf-8")

            with mock.patch.object(render_charts.subprocess, "run") as m_run, \
                 mock.patch.object(render_charts, "resolve_browser", return_value="fake-browser"), \
                 mock.patch.object(render_charts, "DIR", str(td_path)):
                render_charts.render_png(str(svg_path), str(png_path), w=1920, h=1080)
                render_charts.render_downscaled_preview(str(png_path), str(out_preview), 768, 432)

                self.assertEqual(m_run.call_count, 2)
                first_cmd = m_run.call_args_list[0][0][0]
                self.assertIn("--window-size=1920,1080", first_cmd)
                self.assertIn(f"--screenshot={png_path}", first_cmd)
                self.assertFalse((td_path / "_tmp_scale.html").exists())


if __name__ == "__main__":
    unittest.main()
