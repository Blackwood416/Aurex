"""Unit tests for bench/viz/render_benchmark.py."""

from __future__ import annotations

import copy
import importlib.util
import json
import pathlib
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RENDER_BENCH_PATH = REPO_ROOT / "bench" / "viz" / "render_benchmark.py"
DATA_PATH = REPO_ROOT / "bench" / "viz" / "aurex_vs_onednn_202cases.json"


def _load_render_benchmark():
    spec = importlib.util.spec_from_file_location("aurex_render_benchmark_under_test", RENDER_BENCH_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


render_benchmark = _load_render_benchmark()


def _make_fake_png_bytes(width: int, height: int) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", width, height)


class TestRenderBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    def test_esc_and_svg_header(self):
        self.assertEqual(render_benchmark.esc('<a & "b">'), "&lt;a &amp; &quot;b&quot;&gt;")
        zh_hdr = render_benchmark.svg_header(1920, 1080, lang="zh-CN")
        en_hdr = render_benchmark.svg_header(3840, 2160, lang="en-US")
        self.assertIn('width="1920" height="1080"', zh_hdr)
        self.assertIn("Microsoft YaHei UI", zh_hdr)
        self.assertIn('viewBox="0 0 3840 2160"', en_hdr)
        self.assertIn('"Inter"', en_hdr)

    def test_find_case_hits_and_misses(self):
        hit = render_benchmark.find_case(self.data["cases"], "Aurex v0.2", "4096x4096x4096 (XL)")
        self.assertEqual(hit["suite_tag"], "Aurex v0.2")
        with self.assertRaises(KeyError):
            render_benchmark.find_case(self.data["cases"], "Aurex v0.2", "nonexistent_shape_xyz")

    def test_build_keynote_and_domain1_svgs_both_locales(self):
        for lang in ("zh-CN", "en-US"):
            keynote_svg = render_benchmark.build_keynote_svg(self.data, lang)
            domain1_svg = render_benchmark.build_domain1_svg(self.data, lang)
            render_benchmark.verify_consistency(self.data, keynote_svg, lang)
            render_benchmark.verify_consistency(self.data, domain1_svg, lang)
            self.assertTrue(keynote_svg.strip().endswith("</svg>"))
            self.assertTrue(domain1_svg.strip().endswith("</svg>"))

    def test_verify_consistency_failure_modes(self):
        valid_svg = '<svg xmlns="http://www.w3.org/2000/svg"><text>OK</text></svg>'
        render_benchmark.verify_consistency(self.data, valid_svg, "en-US")

        # Invalid XML
        with self.assertRaises(ET.ParseError):
            render_benchmark.verify_consistency(self.data, "<svg><unclosed></svg>", "en-US")

        # CJK leakage in en-US
        with self.assertRaises(AssertionError):
            render_benchmark.verify_consistency(
                self.data, '<svg xmlns="http://www.w3.org/2000/svg"><text>中文</text></svg>', "en-US"
            )

        # Ratio mismatch
        bad_data = copy.deepcopy(self.data)
        bad_data["cases"][0]["ratio_exact"] = 999.0
        with self.assertRaises(AssertionError):
            render_benchmark.verify_consistency(bad_data, valid_svg, "en-US")

    def test_verify_consistency_keynote_median_and_methodology_checks(self):
        expected_median = f'{self.data["summary"]["median"]:.2f}×'
        for lang in ("zh-CN", "en-US"):
            keynote_svg = render_benchmark.build_keynote_svg(self.data, lang)
            render_benchmark.verify_consistency(self.data, keynote_svg, lang, chart_kind="keynote")
            self.assertIn(f">{expected_median}</text>", keynote_svg)
            self.assertNotIn(">1.29×</text>", keynote_svg)
            self.assertIn("BENCHMARK_METHODOLOGY.md", keynote_svg)

        # Reject broken standalone METHODOLOGY.md reference
        broken_link_svg = '<svg xmlns="http://www.w3.org/2000/svg"><text>Details in METHODOLOGY.md.</text></svg>'
        with self.assertRaises(AssertionError):
            render_benchmark.verify_consistency(self.data, broken_link_svg, "en-US")

        # Reject keynote SVG missing dynamic median tick
        missing_median_svg = '<svg xmlns="http://www.w3.org/2000/svg"><text>BENCHMARK_METHODOLOGY.md</text><text>1.29×</text></svg>'
        with self.assertRaises(AssertionError):
            render_benchmark.verify_consistency(self.data, missing_median_svg, "en-US", chart_kind="keynote")

        # Reject keynote SVG missing BENCHMARK_METHODOLOGY.md
        missing_doc_svg = f'<svg xmlns="http://www.w3.org/2000/svg"><text>{expected_median}</text></svg>'
        with self.assertRaises(AssertionError):
            render_benchmark.verify_consistency(self.data, missing_doc_svg, "en-US", chart_kind="keynote")

    def test_render_png_and_scaled_preview_mocked(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            svg_path = td_path / "chart.svg"
            png_path = td_path / "chart.png"
            out_preview = td_path / "preview.png"
            svg_path.write_text("<svg/>", encoding="utf-8")

            def fake_run(cmd, check=True):
                self.assertTrue(check)
                shot = [arg for arg in cmd if arg.startswith("--screenshot=")][0]
                target = pathlib.Path(shot.split("=", 1)[1])
                win = [arg for arg in cmd if arg.startswith("--window-size=")][0]
                w, h = (int(x) for x in win.split("=", 1)[1].split(","))
                target.write_bytes(_make_fake_png_bytes(w, h))

            with mock.patch.object(render_benchmark.subprocess, "run", side_effect=fake_run) as m_run, \
                 mock.patch.object(render_benchmark, "resolve_browser", return_value="fake-browser"), \
                 mock.patch.object(render_benchmark, "DIR", str(td_path)):
                render_benchmark.render_png(str(svg_path), str(png_path), w=640, h=360)
                self.assertTrue(png_path.exists())
                render_benchmark.render_scaled_preview(str(png_path), str(out_preview), 320, 180)
                self.assertTrue(out_preview.exists())
                self.assertFalse((td_path / "_tmp_scale.html").exists())
                self.assertEqual(m_run.call_count, 2)


if __name__ == "__main__":
    unittest.main()
