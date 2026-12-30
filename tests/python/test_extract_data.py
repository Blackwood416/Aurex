"""Unit tests for bench/viz/extract_data.py."""

from __future__ import annotations

import importlib.util
import math
import pathlib
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EXTRACT_DATA_PATH = REPO_ROOT / "bench" / "viz" / "extract_data.py"


def _load_extract_data():
    spec = importlib.util.spec_from_file_location("aurex_extract_data_under_test", EXTRACT_DATA_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


extract_data = _load_extract_data()


SAMPLE_LOG = """\
======================================================================
Aurex v0.2 Head-to-Head Benchmark vs Intel oneDNN 3.13.2
======================================================================

=== [1] BF16 GEMM (NN) ===
  4096x4096x4096 (XL) | A: dnn 1200.0 aur 1000.0 ( 1.20x [WIN ]) | B: dnn 1180.0 aur 980.0 ( 1.20x) | C: dnn 1150.0 aur 950.0 ( 1.21x) | 137.44 TFLOPS | impl=ocl:gemm:gen | path=esimd_btile192
  [ACC] val=16777216/16777216 mism=0 nan_inf=0 max_abs=0.001 max_rel=0.002 rmse=0.0001
  [STAT] w=5 n=20 reps=10 b_mode=sycl_graph c_mode=l0_ts | A_iqr: dnn=0.5% [1195.0..1205.0] aur=0.4% [996.0..1004.0] | B_iqr: dnn=0.3% aur=0.2% | C_iqr: dnn=0.2% aur=0.1%

=== [2] GroupNorm ===
  GN_BF16 4x256x56x56 G32 | A: dnn 500.0 aur 50.0 ( 10.00x [WIN ]) | B: dnn 490.0 aur 48.0 ( 10.21x) | C: dnn 480.0 aur 45.0 ( 10.67x) | 256.0 GB/s | impl=ocl:ref:any [REF] | path=esimd_gn
  [ACC] val=3211264/3211264 mism=0 nan_inf=0 max_abs=0.005 max_rel=0.004 rmse=0.0002
  [STAT] w=5 n=20 reps=10 b_mode=queue_fallback | A_iqr: dnn=1.0% [495.0..505.0] aur=0.8% [49.5..50.5] | B_iqr: dnn=0.7% aur=0.6% | C_iqr: dnn=0.5% aur=0.4%

  [GN_CTRL BF16 Aurex nchw] A= 51.2 us | B= 49.0 us | C= 44.5 us | path=esimd_gn
  [GN_CTRL BF16 tag::nchw + dst::nchw] A: dnn 510.0 (aur ratio 9.96x) | B: dnn 500.0 ( 10.20x) | C: dnn 490.0 ( 11.01x) | impl=ocl:ref:any [REF]
  [GN_CTRL F32 tag::nhwc + dst::nhwc] UNSUPPORTED by primitive
"""


class TestExtractData(unittest.TestCase):
    def test_classify_status_boundaries(self):
        self.assertEqual(extract_data.classify_status(1.03), "WIN")
        self.assertEqual(extract_data.classify_status(1.50), "WIN")
        self.assertEqual(extract_data.classify_status(0.97), "LOSE")
        self.assertEqual(extract_data.classify_status(0.80), "LOSE")
        self.assertEqual(extract_data.classify_status(1.00), "TIE")
        self.assertEqual(extract_data.classify_status(0.9701), "TIE")
        self.assertEqual(extract_data.classify_status(1.0299), "TIE")

    def test_pct_interpolation(self):
        self.assertAlmostEqual(extract_data.pct([42.0], 0.5), 42.0)
        vals = [1.0, 2.0, 3.0, 4.0]
        self.assertAlmostEqual(extract_data.pct(vals, 0.0), 1.0)
        self.assertAlmostEqual(extract_data.pct(vals, 0.5), 2.5)
        self.assertAlmostEqual(extract_data.pct(vals, 0.25), 1.75)
        self.assertAlmostEqual(extract_data.pct(vals, 1.0), 4.0)

    def test_compute_stats(self):
        self.assertEqual(extract_data.compute_stats([]), {"count": 0})
        cases = [
            {"ratio_a": 2.0, "status_a": "WIN"},
            {"ratio_a": 1.0, "status_a": "TIE"},
            {"ratio_a": 0.5, "status_a": "LOSE"},
        ]
        st = extract_data.compute_stats(cases, "a")
        self.assertEqual(st["total"], 3)
        self.assertEqual((st["win"], st["tie"], st["lose"]), (1, 1, 1))
        self.assertAlmostEqual(st["geomean"], round(math.exp((math.log(2.0) + math.log(1.0) + math.log(0.5)) / 3), 4))
        self.assertEqual(st["median"], 1.0)
        self.assertEqual(st["min"], 0.5)
        self.assertEqual(st["max"], 2.0)
        self.assertEqual(st["gt_or_eq_1_00x"], 2)
        self.assertEqual(st["below_1_00x"], 1)

    def test_subset_classifiers(self):
        self.assertTrue(extract_data.is_dense_gemm({"section": "BF16 GEMM (NN)", "name": "4096x4096x4096"}))
        self.assertFalse(extract_data.is_dense_gemm({"section": "BF16 GEMM (NN)", "name": "4096x4096+Bi"}))
        self.assertTrue(extract_data.is_dense_gemm({"section": "BF16 GEMM NT (XL)", "name": "4096+Bi"}))
        self.assertTrue(extract_data.is_dense_gemm({"section": "FP16 GEMM (NN)", "name": "2048x2048"}))
        self.assertFalse(extract_data.is_dense_gemm({"section": "LayerNorm", "name": "LN_BF16"}))

        self.assertTrue(extract_data.is_compute_intensive({"section": "MoE Grouped GEMM", "name": "8E"}))
        self.assertTrue(extract_data.is_compute_intensive({"section": "Conv2D BF16", "name": "3x3"}))
        self.assertFalse(extract_data.is_compute_intensive({"section": "Conv2D BF16", "name": "DW 3x3"}))
        self.assertFalse(extract_data.is_compute_intensive({"section": "Softmax", "name": "1024x4096"}))

    def test_parse_suite_full_and_gn_ctrl(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = pathlib.Path(td) / "sample.log"
            log_path.write_text(SAMPLE_LOG, encoding="utf-8")
            rows, gn_ctrl = extract_data.parse_suite("Aurex v0.2", str(log_path))

        self.assertEqual(len(rows), 2)
        r0, r1 = rows
        self.assertEqual(r0["suite"], "Aurex v0.2 Head-to-Head Benchmark vs Intel oneDNN 3.13.2")
        self.assertEqual(r0["section"], "[1] BF16 GEMM (NN)")
        self.assertEqual(r0["name"], "4096x4096x4096 (XL)")
        self.assertEqual(r0["status"], "WIN")
        self.assertAlmostEqual(r0["ratio_a"], 1.2)
        self.assertFalse(r0["is_reference_impl"])
        self.assertEqual(r0["accuracy"]["validated_elems"], 16777216)
        self.assertEqual(r0["accuracy"]["mismatched_elems"], 0)
        self.assertEqual(r0["stability"]["dnn_mode_b_method"], "sycl_graph")
        self.assertEqual(r0["stability"]["dnn_mode_c_method"], "l0_ts")

        self.assertTrue(r1["is_reference_impl"])
        self.assertEqual(r1["onednn_impl"], "ocl:ref:any")
        self.assertEqual(r1["stability"]["dnn_mode_c_method"], "unknown")

        self.assertEqual(len(gn_ctrl), 3)
        self.assertEqual(gn_ctrl[0]["role"], "Aurex")
        self.assertEqual(gn_ctrl[0]["layout"], "nchw")
        self.assertTrue(gn_ctrl[1]["is_ref"])
        self.assertEqual(gn_ctrl[1]["impl"], "ocl:ref:any")
        self.assertTrue(gn_ctrl[2]["unsupported"])
        self.assertEqual(gn_ctrl[2]["dtype"], "F32")

    def test_parse_suite_rejects_orphan_row_without_stat(self):
        orphan = (
            "=== [1] BF16 GEMM (NN) ===\n"
            "  4096x4096x4096 (XL) | A: dnn 1200.0 aur 1000.0 ( 1.20x [WIN ]) | "
            "B: dnn 1180.0 aur 980.0 ( 1.20x) | C: dnn 1150.0 aur 950.0 ( 1.21x) | "
            "137.44 TFLOPS | impl=ocl:gemm:gen | path=esimd_btile192\n"
        )
        with tempfile.TemporaryDirectory() as td:
            log_path = pathlib.Path(td) / "orphan.log"
            log_path.write_text(orphan, encoding="utf-8")
            with self.assertRaises(AssertionError):
                extract_data.parse_suite("Aurex v0.2", str(log_path))


if __name__ == "__main__":
    unittest.main()
