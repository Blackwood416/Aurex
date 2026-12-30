"""Deterministic unit tests for bench/viz/extract_data.py."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VIZ_DIR = REPO_ROOT / "bench" / "viz"
if str(VIZ_DIR) not in sys.path:
    sys.path.insert(0, str(VIZ_DIR))

import extract_data  # noqa: E402


SAMPLE_LOG = """\
Aurex v0.2 Head-to-Head Benchmark vs Intel oneDNN 3.13.2
=== [1] BF16 GEMM (NN) ===
4096x4096x4096 (XL) | A: dnn 240.00 aur 200.00 ( 1.20x [WIN ]) | B: dnn 220.00 aur 190.00 ( 1.16x) | C: dnn 210.00 aur 180.00 ( 1.17x) | 12.50 TFLOPS | impl=ocl:gen_gemm | path=btile192
  [ACC] val=16777216/16777216 mism=0 nan_inf=0 max_abs=1.5e-2 max_rel=2.0e-3 rmse=1.1e-3
  [STAT] w=5 n=15 reps=4 b_mode=sycl_graph c_mode=l0_ts | A_iqr: dnn=1.2% [238.0..242.0] aur=0.8% [199.0..201.0] | B_iqr: dnn=0.9% aur=0.7% | C_iqr: dnn=0.6% aur=0.5%
=== [2] GroupNorm ===
GN_BF16 4x256x56x56 G32 | A: dnn 500.00 aur 50.00 ( 10.00x [WIN ]) | B: dnn 480.00 aur 48.00 ( 10.00x) | C: dnn 470.00 aur 45.00 ( 10.44x) | 300.0 GB/s | impl=ocl:ref:any [REF] | path=esimd_gn
  [ACC] val=3211264/3211264 mism=0 nan_inf=0 max_abs=5.0e-3 max_rel=1.0e-3 rmse=4.0e-4
  [STAT] w=5 n=15 reps=4 b_mode=queue_fallback | A_iqr: dnn=2.0% [490.0..510.0] aur=1.5% [49.0..51.0] | B_iqr: dnn=1.8% aur=1.2% | C_iqr: dnn=1.0% aur=0.9%
[GN_CTRL BF16 Aurex nchw] A= 51.2 us | B= 49.0 us | C= 44.5 us | path=esimd_gn
[GN_CTRL BF16 tag::nchw + dst::nchw] A: dnn 510.0 (aur ratio 9.96x) | B: dnn 490.0 ( 10.00x) | C: dnn 475.0 ( 10.67x) | impl=ocl:ref:any [REF]
[GN_CTRL F32 tag::nhwc + dst::nhwc] UNSUPPORTED by oneDNN
"""


class ExtractDataTests(unittest.TestCase):
    def test_classify_status_boundaries(self) -> None:
        self.assertEqual(extract_data.classify_status(1.03), "WIN")
        self.assertEqual(extract_data.classify_status(2.50), "WIN")
        self.assertEqual(extract_data.classify_status(0.97), "LOSE")
        self.assertEqual(extract_data.classify_status(0.50), "LOSE")
        self.assertEqual(extract_data.classify_status(1.00), "TIE")
        self.assertEqual(extract_data.classify_status(1.0299), "TIE")
        self.assertEqual(extract_data.classify_status(0.9701), "TIE")

    def test_pct_linear_interpolation(self) -> None:
        vals = [1.0, 2.0, 4.0, 8.0]
        self.assertAlmostEqual(extract_data.pct(vals, 0.0), 1.0)
        self.assertAlmostEqual(extract_data.pct(vals, 0.25), 1.75)
        self.assertAlmostEqual(extract_data.pct(vals, 0.50), 3.0)
        self.assertAlmostEqual(extract_data.pct(vals, 1.0), 8.0)
        self.assertAlmostEqual(extract_data.pct([42.0], 0.5), 42.0)

    def test_compute_stats_empty_and_populated(self) -> None:
        self.assertEqual(extract_data.compute_stats([]), {"count": 0})

        cases = [
            {"ratio_a": 0.90, "status_a": "LOSE", "ratio_b": 1.00, "status_b": "TIE"},
            {"ratio_a": 1.00, "status_a": "TIE", "ratio_b": 1.10, "status_b": "WIN"},
            {"ratio_a": 2.00, "status_a": "WIN", "ratio_b": 2.00, "status_b": "WIN"},
        ]
        st_a = extract_data.compute_stats(cases, "a")
        self.assertEqual(st_a["total"], 3)
        self.assertEqual((st_a["win"], st_a["tie"], st_a["lose"]), (1, 1, 1))
        self.assertEqual(st_a["gt_or_eq_1_00x"], 2)
        self.assertEqual(st_a["below_1_00x"], 1)
        expected_gm = round(math.exp((math.log(0.9) + math.log(1.0) + math.log(2.0)) / 3.0), 4)
        self.assertEqual(st_a["geomean"], expected_gm)
        self.assertEqual(st_a["min"], 0.9)
        self.assertEqual(st_a["max"], 2.0)

        st_b = extract_data.compute_stats(cases, "b")
        self.assertEqual((st_b["win"], st_b["tie"], st_b["lose"]), (2, 1, 0))

    def test_classification_helpers(self) -> None:
        self.assertTrue(extract_data.is_dense_gemm({"section": "[1] BF16 GEMM (NN)", "name": "4096x4096x4096"}))
        self.assertFalse(extract_data.is_dense_gemm({"section": "[1] BF16 GEMM (NN)", "name": "4096+Bi"}))
        self.assertTrue(extract_data.is_dense_gemm({"section": "[2] BF16 GEMM NT (XL)", "name": "4096+Bi"}))
        self.assertFalse(extract_data.is_dense_gemm({"section": "[3] Softmax", "name": "1024x4096"}))

        self.assertTrue(extract_data.is_compute_intensive({"section": "[1] Conv2D BF16", "name": "ResNet 3x3"}))
        self.assertFalse(extract_data.is_compute_intensive({"section": "[1] Conv2D BF16", "name": "DW 3x3"}))
        self.assertTrue(extract_data.is_compute_intensive({"section": "[5] MoE Grouped GEMM", "name": "8E"}))
        self.assertFalse(extract_data.is_compute_intensive({"section": "[2] LayerNorm", "name": "LN_BF16"}))

    def test_parse_suite_parses_rows_gn_ctrl_and_validates_acc_stat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "sample.log"
            log_path.write_text(SAMPLE_LOG, encoding="utf-8")
            rows, gn_ctrl = extract_data.parse_suite("Aurex v0.2", str(log_path))

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["suite_tag"], "Aurex v0.2")
        self.assertEqual(rows[0]["section"], "[1] BF16 GEMM (NN)")
        self.assertAlmostEqual(rows[0]["ratio_a"], 1.2)
        self.assertEqual(rows[0]["status_a"], "WIN")
        self.assertFalse(rows[0]["is_reference_impl"])
        self.assertEqual(rows[0]["accuracy"]["mismatched_elems"], 0)
        self.assertEqual(rows[0]["stability"]["dnn_mode_b_method"], "sycl_graph")
        self.assertEqual(rows[0]["stability"]["dnn_mode_c_method"], "l0_ts")

        self.assertTrue(rows[1]["is_reference_impl"])
        self.assertEqual(rows[1]["onednn_impl"], "ocl:ref:any")
        self.assertEqual(rows[1]["stability"]["dnn_mode_c_method"], "unknown")

        self.assertEqual(len(gn_ctrl), 3)
        self.assertEqual(gn_ctrl[0]["role"], "Aurex")
        self.assertEqual(gn_ctrl[1]["role"], "oneDNN")
        self.assertTrue(gn_ctrl[1]["is_ref"])
        self.assertTrue(gn_ctrl[2]["unsupported"])

    def test_parse_suite_fails_when_row_missing_stat(self) -> None:
        incomplete = "\n".join(SAMPLE_LOG.splitlines()[:4]) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "incomplete.log"
            log_path.write_text(incomplete, encoding="utf-8")
            with self.assertRaises(AssertionError):
                extract_data.parse_suite("Aurex v0.2", str(log_path))


if __name__ == "__main__":
    unittest.main()
