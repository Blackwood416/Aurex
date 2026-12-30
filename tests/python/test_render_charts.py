"""Deterministic unit tests for bench/viz/render_charts.py."""

from __future__ import annotations

import json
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

import render_charts  # noqa: E402


class RenderChartsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(render_charts.DATA_PATH, encoding="utf-8") as fh:
            cls.data = json.load(fh)

    def test_esc_svg_header_and_find_case(self) -> None:
        self.assertEqual(render_charts.esc('1 < 2 & "3"'), "1 &lt; 2 &amp; &quot;3&quot;")
        hdr = render_charts.svg_header(1920, 1080)
        self.assertIn('width="1920"', hdr)
        self.assertIn('height="1080"', hdr)

        c = render_charts.find_case(self.data["cases"], "Aurex v0.2", "4096x4096x4096 (XL)")
        self.assertEqual(c["suite_tag"], "Aurex v0.2")
        with self.assertRaises(KeyError):
            render_charts.find_case(self.data["cases"], "MissingSuite", "MissingCase")

    def test_build_main_and_domain1_svgs_are_valid_xml(self) -> None:
        main_svg = render_charts.build_main_svg(self.data)
        d1_svg = render_charts.build_domain1_svg(self.data)

        main_root = ET.fromstring(main_svg)
        d1_root = ET.fromstring(d1_svg)

        self.assertEqual(main_root.attrib.get("width"), "3840")
        self.assertEqual(main_root.attrib.get("height"), "2160")
        self.assertEqual(d1_root.attrib.get("width"), "3840")
        self.assertEqual(d1_root.attrib.get("height"), "2160")
        self.assertIn("Intel oneDNN 3.13.2", main_svg)
        self.assertIn("Tier-3", d1_svg)

    def test_render_png_and_downscaled_preview_mocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svg_path = Path(tmp) / "slide.svg"
            png_path = Path(tmp) / "slide.png"
            out_path = Path(tmp) / "preview.png"
            svg_path.write_text("<svg/>", encoding="utf-8")

            with mock.patch.object(render_charts.subprocess, "run") as mock_run:
                render_charts.render_png(str(svg_path), str(png_path), 3840, 2160)
            mock_run.assert_called_once()
            cmd = mock_run.call_args[0][0]
            self.assertEqual(cmd[0], render_charts.EDGE_EXE)
            self.assertIn("--window-size=3840,2160", cmd)
            self.assertIn(f"--screenshot={png_path}", cmd)

            with (
                mock.patch.object(render_charts, "DIR", tmp),
                mock.patch.object(render_charts.subprocess, "run") as mock_run2,
            ):
                render_charts.render_downscaled_preview(str(png_path), str(out_path), 1920, 1080)
            mock_run2.assert_called_once()
            self.assertFalse((Path(tmp) / "_tmp_scale.html").exists())


if __name__ == "__main__":
    unittest.main()
