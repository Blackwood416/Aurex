"""Deterministic unit tests for bench/viz/render_benchmark.py."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
VIZ_DIR = REPO_ROOT / "bench" / "viz"
if str(VIZ_DIR) not in sys.path:
    sys.path.insert(0, str(VIZ_DIR))

import render_benchmark  # noqa: E402


class RenderBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(render_benchmark.DATA_PATH, encoding="utf-8") as fh:
            cls.data = json.load(fh)

    def test_esc_and_find_case(self) -> None:
        self.assertEqual(render_benchmark.esc('<a&"b">'), "&lt;a&amp;&quot;b&quot;&gt;")
        c = render_benchmark.find_case(self.data["cases"], "Aurex v0.2", "4096x4096x4096 (XL)")
        self.assertEqual(c["suite_tag"], "Aurex v0.2")
        with self.assertRaises(KeyError):
            render_benchmark.find_case(self.data["cases"], "NoSuchSuite", "NoSuchCase")

    def test_build_keynote_and_domain1_svgs_pass_consistency_for_all_locales(self) -> None:
        for lang in ("zh-CN", "en-US"):
            with self.subTest(lang=lang):
                keynote_svg = render_benchmark.build_keynote_svg(self.data, lang)
                domain1_svg = render_benchmark.build_domain1_svg(self.data, lang)

                render_benchmark.verify_consistency(self.data, keynote_svg, lang)
                render_benchmark.verify_consistency(self.data, domain1_svg, lang)

                k_root = ET.fromstring(keynote_svg)
                d_root = ET.fromstring(domain1_svg)
                self.assertEqual(k_root.attrib.get("width"), "3840")
                self.assertEqual(k_root.attrib.get("height"), "2160")
                self.assertEqual(d_root.attrib.get("width"), "3840")
                self.assertEqual(d_root.attrib.get("height"), "2160")

    def test_verify_consistency_rejects_cjk_leak_in_en_us_and_invalid_xml(self) -> None:
        en_svg = render_benchmark.build_keynote_svg(self.data, "en-US")
        leaked = en_svg.replace("</svg>", "<text>中文</text></svg>")
        with self.assertRaises(AssertionError):
            render_benchmark.verify_consistency(self.data, leaked, "en-US")

        with self.assertRaises(ET.ParseError):
            render_benchmark.verify_consistency(self.data, "<svg><broken></svg>", "en-US")

    def test_render_png_validates_png_dimensions_with_mocked_edge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svg_path = Path(tmp) / "chart.svg"
            png_path = Path(tmp) / "chart.png"
            svg_path.write_text("<svg/>", encoding="utf-8")

            def write_fake_png(w: int, h: int):
                def _fake_run(cmd, check=True):
                    self.assertTrue(check)
                    self.assertEqual(cmd[0], render_benchmark.EDGE_EXE)
                    header = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", w, h)
                    png_path.write_bytes(header)

                return _fake_run

            with mock.patch.object(render_benchmark.subprocess, "run", side_effect=write_fake_png(3840, 2160)):
                render_benchmark.render_png(str(svg_path), str(png_path), 3840, 2160)

            with mock.patch.object(render_benchmark.subprocess, "run", side_effect=write_fake_png(1920, 1080)):
                with self.assertRaises(AssertionError):
                    render_benchmark.render_png(str(svg_path), str(png_path), 3840, 2160)


if __name__ == "__main__":
    unittest.main()
