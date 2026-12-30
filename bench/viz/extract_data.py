#!/usr/bin/env python3
"""
Extract audited 3-mode (Mode A/B/C), full-tensor accuracy, oneDNN implementation tags,
GroupNorm layout control results, and stratified subset statistics from the 7 benchmark suites.
"""
import argparse
import json
import math
import os
import re
import sys

DEFAULT_OUT_DIR = os.path.dirname(os.path.abspath(__file__))

SUITE_FILES = [
    ("Aurex v0.2",      "bench_vs_onednn.log"),
    ("Aurex GEMM-Ext",  "bench_gemm_ext_vs_onednn.log"),
    ("Aurex Module-2",  "bench_norm_tensor_vs_onednn.log"),
    ("Aurex Conv+Pool", "bench_conv_pool_vs_onednn.log"),
    ("Aurex FP16 Line", "bench_fp16_vs_onednn.log"),
    ("Aurex Module 5",  "bench_moe_quant_vs_onednn.log"),
    ("Aurex Eltwise",   "bench_eltwise_vs_onednn.log"),
]

ROW_RE = re.compile(
    r"^\s*(.+?)\s*\|\s*A:\s*dnn\s+([\d.]+)\s+aur\s+([\d.]+)\s+\(\s*([\d.]+)x\s+\[(\w+)\s*\]\)\s*\|\s*"
    r"B:\s*dnn\s+([\d.]+)\s+aur\s+([\d.]+)\s+\(\s*([\d.]+)x\)\s*\|\s*"
    r"C:\s*dnn\s+([\d.]+)\s+aur\s+([\d.]+)\s+\(\s*([\d.]+)x\)\s*\|\s*"
    r"([\d.]+)\s+(\S+)\s*\|\s*impl=(.+?)\s*\|\s*path=(\S+)\s*$"
)

ACC_RE = re.compile(
    r"^\s*\[ACC\]\s+val=(\d+)/(\d+)\s+mism=(\d+)\s+nan_inf=(\d+)\s+"
    r"max_abs=(\S+)\s+max_rel=(\S+)\s+rmse=(\S+)\s*$"
)

STAT_RE = re.compile(
    r"^\s*\[STAT\]\s+w=(\d+)\s+n=(\d+)\s+reps=(\d+)\s+b_mode=(\S+)(?:\s+c_mode=(\S+))?\s*\|\s*"
    r"A_iqr:\s*dnn=([\d.]+)%\s*\[([\d.]+)\.\.([\d.]+)\]\s+aur=([\d.]+)%\s*\[([\d.]+)\.\.([\d.]+)\]\s*\|\s*"
    r"B_iqr:\s*dnn=([\d.]+)%\s+aur=([\d.]+)%\s*\|\s*"
    r"C_iqr:\s*dnn=([\d.]+)%\s+aur=([\d.]+)%\s*$"
)

GN_AUR_RE = re.compile(
    r"^\s*\[GN_CTRL\s+(BF16|F32)\s+Aurex\s+(\S+)\]\s+A=\s*([\d.]+)\s+us\s*\|\s*B=\s*([\d.]+)\s+us\s*\|\s*C=\s*([\d.]+)\s+us\s*\|\s*path=(\S+)\s*$"
)

GN_DNN_RE = re.compile(
    r"^\s*\[GN_CTRL\s+(BF16|F32)\s+(.+?)\s*\]\s+A:\s*dnn\s+([\d.]+)\s+\(aur ratio\s+([\d.]+)x\)\s*\|\s*"
    r"B:\s*dnn\s+([\d.]+)\s+\(\s*([\d.]+)x\)\s*\|\s*C:\s*dnn\s+([\d.]+)\s+\(\s*([\d.]+)x\)\s*\|\s*impl=(.+?)\s*$"
)


def classify_status(ratio: float) -> str:
    if ratio >= 1.03:
        return "WIN"
    if ratio <= 0.97:
        return "LOSE"
    return "TIE"


def pct(sorted_vals, p: float) -> float:
    n = len(sorted_vals)
    idx = p * (n - 1)
    lo = int(idx)
    hi = min(n - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def compute_stats(cases, mode_key="a"):
    n = len(cases)
    if n == 0:
        return {"count": 0}
    rkey = f"ratio_{mode_key}"
    skey = f"status_{mode_key}"
    ratios = sorted(c[rkey] for c in cases)
    wins = sum(1 for c in cases if c[skey] == "WIN")
    ties = sum(1 for c in cases if c[skey] == "TIE")
    loses = sum(1 for c in cases if c[skey] == "LOSE")
    geomean = math.exp(sum(math.log(r) for r in ratios) / n)
    return {
        "total": n,
        "win": wins,
        "tie": ties,
        "lose": loses,
        "win_pct": round(wins * 100.0 / n, 1),
        "tie_pct": round(ties * 100.0 / n, 1),
        "lose_pct": round(loses * 100.0 / n, 1),
        "geomean": round(geomean, 4),
        "median": round(pct(ratios, 0.50), 4),
        "p25": round(pct(ratios, 0.25), 4),
        "p75": round(pct(ratios, 0.75), 4),
        "p90": round(pct(ratios, 0.90), 4),
        "min": round(ratios[0], 4),
        "max": round(ratios[-1], 4),
        "gt_or_eq_1_00x": sum(1 for r in ratios if r >= 1.0),
        "below_1_00x": sum(1 for r in ratios if r < 1.0),
    }


def is_dense_gemm(c) -> bool:
    sec = c["section"]
    nm = c["name"]
    if "BF16 GEMM (" in sec or "BF16 Prepacked GEMM" in sec or "INT8 GEMM" in sec:
        return "+Bi" not in nm
    if "BF16 GEMM NT (" in sec:
        return True
    if "FP16 GEMM (" in sec:
        return "+Bi" not in nm
    return False


def is_compute_intensive(c) -> bool:
    sec = c["section"]
    nm = c["name"]
    if any(k in sec for k in (
        "BF16 GEMM", "BF16 Prepacked", "SwiGLU MLP", "INT8 GEMM",
        "BF16 GEMM NT", "BF16 Batched GEMM", "FP16 GEMM",
        "MoE Grouped GEMM", "W8A16 Grouped GEMM", "W8A8 Dynamic Quantized GEMM",
        "Deconv2D",
    )):
        return True
    if ("Conv2D BF16" in sec or "Conv1D BF16" in sec) and ("DW" not in nm):
        return True
    return False


def parse_suite(suite_tag: str, path: str):
    lines = open(path, encoding="utf-8", errors="ignore").read().splitlines()
    suite_header = None
    cur_sec = None
    rows = []
    gn_ctrl = []
    pending_row = None

    for line in lines:
        s = line.strip()
        if suite_header is None and ("Head-to-Head Benchmark" in s or "vs Intel oneDNN" in s) and "===" not in s:
            suite_header = s
            continue
        if s.startswith("=== ["):
            cur_sec = s.strip("=").strip()
            continue

        m_aur = GN_AUR_RE.match(line)
        if m_aur:
            gn_ctrl.append({
                "dtype": m_aur.group(1).strip(),
                "role": "Aurex",
                "layout": m_aur.group(2).strip(),
                "a_us": float(m_aur.group(3)),
                "b_us": float(m_aur.group(4)),
                "c_us": float(m_aur.group(5)),
                "path": m_aur.group(6).strip(),
            })
            continue

        m_dnn = GN_DNN_RE.match(line)
        if m_dnn:
            impl_raw = m_dnn.group(9).strip()
            is_ref = "[REF]" in impl_raw
            impl_clean = impl_raw.replace(" [REF]", "").strip()
            gn_ctrl.append({
                "dtype": m_dnn.group(1).strip(),
                "role": "oneDNN",
                "layout": m_dnn.group(2).strip(),
                "a_us": float(m_dnn.group(3)),
                "ratio_a": float(m_dnn.group(4)),
                "b_us": float(m_dnn.group(5)),
                "ratio_b": float(m_dnn.group(6)),
                "c_us": float(m_dnn.group(7)),
                "ratio_c": float(m_dnn.group(8)),
                "impl": impl_clean,
                "is_ref": is_ref,
            })
            continue
        if "[GN_CTRL" in line and "UNSUPPORTED" in line:
            parts = line.strip().split("]")
            meta = parts[0].replace("[GN_CTRL", "").strip().split(None, 1)
            gn_ctrl.append({
                "dtype": meta[0].strip(),
                "role": "oneDNN",
                "layout": meta[1].strip(),
                "unsupported": True,
                "note": parts[1].strip() if len(parts) > 1 else "UNSUPPORTED",
            })
            continue

        m = ROW_RE.match(line)
        if m:
            dnn_a, aur_a = float(m.group(2)), float(m.group(3))
            dnn_b, aur_b = float(m.group(6)), float(m.group(7))
            dnn_c, aur_c = float(m.group(9)), float(m.group(10))
            val_aur_a = float(m.group(12))
            unit = m.group(13)
            impl_raw = m.group(14).strip()
            is_ref = "[REF]" in impl_raw or ":ref:" in impl_raw or impl_raw.endswith(":ref")
            impl_clean = impl_raw.replace(" [REF]", "").strip()

            ratio_a = round(dnn_a / aur_a, 6)
            ratio_b = round(dnn_b / aur_b, 6)
            ratio_c = round(dnn_c / aur_c, 6)

            def scale_metric(base_aur_us, target_us):
                return round(val_aur_a * (base_aur_us / target_us), 4) if target_us > 0 else 0.0

            pending_row = {
                "suite_tag": suite_tag,
                "suite": suite_header or suite_tag,
                "section": cur_sec,
                "name": m.group(1).strip(),
                # Primary aliases -> Mode A (Serialized Latency)
                "onednn_us": dnn_a,
                "aurex_us": aur_a,
                "ratio_exact": ratio_a,
                "status": classify_status(ratio_a),
                "onednn_val": scale_metric(aur_a, dnn_a),
                "aurex_val": val_aur_a,
                "unit": unit,
                # All 3 Modes
                "onednn_a_us": dnn_a, "aurex_a_us": aur_a, "ratio_a": ratio_a,
                "status_a": classify_status(ratio_a),
                "onednn_a_val": scale_metric(aur_a, dnn_a), "aurex_a_val": val_aur_a,
                "onednn_b_us": dnn_b, "aurex_b_us": aur_b, "ratio_b": ratio_b,
                "status_b": classify_status(ratio_b),
                "onednn_b_val": scale_metric(aur_a, dnn_b), "aurex_b_val": scale_metric(aur_a, aur_b),
                "onednn_c_us": dnn_c, "aurex_c_us": aur_c, "ratio_c": ratio_c,
                "status_c": classify_status(ratio_c),
                "onednn_c_val": scale_metric(aur_a, dnn_c), "aurex_c_val": scale_metric(aur_a, aur_c),
                "onednn_unit": unit,
                "aurex_unit": unit,
                "onednn_impl": impl_clean,
                "is_reference_impl": is_ref,
                "kernel": m.group(15).strip(),
            }
            continue

        m_acc = ACC_RE.match(line)
        if m_acc and pending_row is not None:
            pending_row["accuracy"] = {
                "validated_elems": int(m_acc.group(1)),
                "total_elems": int(m_acc.group(2)),
                "mismatched_elems": int(m_acc.group(3)),
                "nan_inf_count": int(m_acc.group(4)),
                "max_abs_err": float(m_acc.group(5)),
                "max_rel_err": float(m_acc.group(6)),
                "rmse": float(m_acc.group(7)),
            }
            continue

        m_st = STAT_RE.match(line)
        if m_st and pending_row is not None:
            pending_row["stability"] = {
                "warmup": int(m_st.group(1)),
                "samples": int(m_st.group(2)),
                "reps": int(m_st.group(3)),
                "dnn_mode_b_method": m_st.group(4),
                "dnn_mode_c_method": m_st.group(5) or "unknown",
                "a_dnn_iqr_pct": float(m_st.group(6)),
                "a_dnn_min_us": float(m_st.group(7)),
                "a_dnn_max_us": float(m_st.group(8)),
                "a_aur_iqr_pct": float(m_st.group(9)),
                "a_aur_min_us": float(m_st.group(10)),
                "a_aur_max_us": float(m_st.group(11)),
                "b_dnn_iqr_pct": float(m_st.group(12)),
                "b_aur_iqr_pct": float(m_st.group(13)),
                "c_dnn_iqr_pct": float(m_st.group(14)),
                "c_aur_iqr_pct": float(m_st.group(15)),
            }
            rows.append(pending_row)
            pending_row = None

    assert pending_row is None, f"Row without [ACC]+[STAT] in {path}: {pending_row}"
    return rows, gn_ctrl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract audited 3-mode Aurex vs oneDNN benchmark JSON from the 7 suite log files."
    )
    parser.add_argument(
        "--log-dir",
        default=os.environ.get("AUREX_AUDIT_LOG_DIR"),
        help="Directory containing the 7 bench_*_vs_onednn.log files (or set AUREX_AUDIT_LOG_DIR).",
    )
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for aurex_vs_onednn_202cases.json (default: {DEFAULT_OUT_DIR}).",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    log_dir = args.log_dir
    out_dir = args.out_dir

    if not log_dir:
        print(
            "[extract_data.py] Error: audit log directory not specified. "
            "Pass --log-dir <dir> or set AUREX_AUDIT_LOG_DIR.",
            file=sys.stderr,
        )
        return 2
    if not os.path.isdir(log_dir):
        print(
            f"[extract_data.py] Error: audit log directory does not exist: {log_dir}. "
            "Pass --log-dir <dir> or set AUREX_AUDIT_LOG_DIR to a directory containing the 7 suite logs.",
            file=sys.stderr,
        )
        return 2

    all_cases = []
    gn_ctrl_all = []
    for tag, fname in SUITE_FILES:
        log_path = os.path.join(log_dir, fname)
        if not os.path.isfile(log_path):
            print(
                f"[extract_data.py] Error: missing expected suite log '{log_path}'.",
                file=sys.stderr,
            )
            return 2
        rows, gn_ctrl = parse_suite(tag, log_path)
        all_cases.extend(rows)
        if gn_ctrl:
            gn_ctrl_all.extend(gn_ctrl)

    assert len(all_cases) == 202, f"Expected 202 cases, got {len(all_cases)}"

    for c in all_cases:
        c["is_dense_gemm"] = is_dense_gemm(c)
        c["is_compute_intensive"] = is_compute_intensive(c)

    non_ref_cases = [c for c in all_cases if not c["is_reference_impl"]]
    dense_gemm_cases = [c for c in all_cases if c["is_dense_gemm"]]
    compute_cases = [c for c in all_cases if c["is_compute_intensive"]]

    suite_order = []
    suites_map = {}
    for c in all_cases:
        s = c["suite"]
        if s not in suites_map:
            suites_map[s] = []
            suite_order.append(s)
        suites_map[s].append(c)

    suite_stats = []
    for s in suite_order:
        xs = suites_map[s]
        st_a = compute_stats(xs, "a")
        st_b = compute_stats(xs, "b")
        st_c = compute_stats(xs, "c")
        xs_nr = [x for x in xs if not x["is_reference_impl"]]
        st_nr_a = compute_stats(xs_nr, "a")
        suite_stats.append({
            "suite": s,
            "suite_tag": xs[0]["suite_tag"],
            "count": len(xs),
            "non_ref_count": len(xs_nr),
            "win": st_a["win"], "tie": st_a["tie"], "lose": st_a["lose"],
            "geomean": st_a["geomean"], "median": st_a["median"],
            "min": st_a["min"], "max": st_a["max"],
            "mode_a": st_a,
            "mode_b": st_b,
            "mode_c": st_c,
            "non_ref_mode_a": st_nr_a,
        })

    val_elems = sum(c["accuracy"]["validated_elems"] for c in all_cases)
    tot_elems = sum(c["accuracy"]["total_elems"] for c in all_cases)
    tot_mism = sum(c["accuracy"]["mismatched_elems"] for c in all_cases)
    tot_nan = sum(c["accuracy"]["nan_inf_count"] for c in all_cases)
    worst_abs = max(c["accuracy"]["max_abs_err"] for c in all_cases)
    worst_rel = max(c["accuracy"]["max_rel_err"] for c in all_cases)
    worst_rmse = max(c["accuracy"]["rmse"] for c in all_cases)

    assert val_elems == tot_elems and tot_mism == 0 and tot_nan == 0

    subsets = {
        "all_benchmarks": {
            "count": len(all_cases),
            "mode_a": compute_stats(all_cases, "a"),
            "mode_b": compute_stats(all_cases, "b"),
            "mode_c": compute_stats(all_cases, "c"),
        },
        "non_reference_baselines": {
            "count": len(non_ref_cases),
            "excluded_ref_count": len(all_cases) - len(non_ref_cases),
            "mode_a": compute_stats(non_ref_cases, "a"),
            "mode_b": compute_stats(non_ref_cases, "b"),
            "mode_c": compute_stats(non_ref_cases, "c"),
        },
        "dense_gemm_only": {
            "count": len(dense_gemm_cases),
            "mode_a": compute_stats(dense_gemm_cases, "a"),
            "mode_b": compute_stats(dense_gemm_cases, "b"),
            "mode_c": compute_stats(dense_gemm_cases, "c"),
        },
        "compute_intensive_kernels": {
            "count": len(compute_cases),
            "mode_a": compute_stats(compute_cases, "a"),
            "mode_b": compute_stats(compute_cases, "b"),
            "mode_c": compute_stats(compute_cases, "c"),
        },
    }

    def iqr_summary(key: str):
        vals = sorted(c["stability"][key] for c in all_cases)
        return {
            "median_iqr_pct": round(pct(vals, 0.50), 2),
            "p90_iqr_pct": round(pct(vals, 0.90), 2),
            "max_iqr_pct": round(vals[-1], 2),
        }

    stability_summary = {
        "warmup_iterations": sorted({c["stability"]["warmup"] for c in all_cases}),
        "sample_counts": sorted({c["stability"]["samples"] for c in all_cases}),
        "mode_b_reps_range": [
            min(c["stability"]["reps"] for c in all_cases),
            max(c["stability"]["reps"] for c in all_cases),
        ],
        "frequency_control": (
            "Windows 11 25H2 (High Performance power scheme), Intel Graphics Driver 32.0.101.9150 "
            "default WDDM DVFS (no external core-clock pinning), exclusive ops/gpu_lease.py lock "
            "with >=0.5s cooldown between processes."
        ),
        "mode_b_sycl_graph_cases": sum(1 for c in all_cases if c["stability"]["dnn_mode_b_method"] == "sycl_graph"),
        "mode_b_queue_fallback_cases": sum(1 for c in all_cases if c["stability"]["dnn_mode_b_method"] != "sycl_graph"),
        "mode_a_dnn": iqr_summary("a_dnn_iqr_pct"),
        "mode_a_aur": iqr_summary("a_aur_iqr_pct"),
        "mode_b_dnn": iqr_summary("b_dnn_iqr_pct"),
        "mode_b_aur": iqr_summary("b_aur_iqr_pct"),
        "mode_c_dnn": iqr_summary("c_dnn_iqr_pct"),
        "mode_c_aur": iqr_summary("c_aur_iqr_pct"),
    }

    payload = {
        "metadata": {
            "project": "Aurex v0.2",
            "baseline": "Intel oneDNN 3.13.2",
            "gpu": "Intel(R) Arc(TM) A770 Graphics (Xe-HPG / DG2, 512 EUs, 15.56 GiB)",
            "os": "Windows 11 25H2",
            "driver": "32.0.101.9150",
            "compiler": "Intel oneAPI DPC++/C++ Compiler 2026.2.0 (20261001)",
            "timer_resolution_hz": 19200000,
            "primary_mode": "Mode A (Serialized Latency)",
            "threshold_rule": {
                "WIN": "onednn_us / aurex_us >= 1.03",
                "TIE": "0.97 < onednn_us / aurex_us < 1.03",
                "LOSE": "onednn_us / aurex_us <= 0.97",
            },
            "verification_summary": {
                "validated_elements": val_elems,
                "total_elements": tot_elems,
                "coverage_pct": 100.0,
                "mismatched_elements": tot_mism,
                "nan_inf_count": tot_nan,
                "max_abs_err": worst_abs,
                "max_rel_err": worst_rel,
                "worst_rmse": worst_rmse,
            },
            "stability_summary": stability_summary,
        },
        "summary": subsets["all_benchmarks"]["mode_a"],
        "subsets": subsets,
        "suites": suite_stats,
        "gn_layout_control": gn_ctrl_all,
        "cases": all_cases,
    }

    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "aurex_vs_onednn_202cases.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print("Saved:", out_json)
    print("\n=== STRATIFIED SUBSET MATRIX ===")
    for k, v in subsets.items():
        for mk in ("mode_a", "mode_b", "mode_c"):
            st = v[mk]
            print(
                f"  {k:<26} | {mk}: {st['win']:3d}W / {st['tie']:2d}T / {st['lose']:2d}L (n={st['total']:3d}) "
                f"| geomean={st['geomean']:.3f}x | median={st['median']:.3f}x | min={st['min']:.3f}x max={st['max']:.2f}x"
            )
    print("\n=== MODE A LOSES ===")
    for c in sorted([x for x in all_cases if x["status_a"] == "LOSE"], key=lambda r: r["ratio_a"]):
        print(f"  {c['suite_tag']:<16} | {c['name']:<30} | A={c['ratio_a']:.3f}x ({c['onednn_a_us']} vs {c['aurex_a_us']} us) | B={c['ratio_b']:.3f}x | C={c['ratio_c']:.3f}x | impl={c['onednn_impl']}")
    print("\n=== VALIDATION TOTAL ===")
    print(f"  validated={val_elems:,}/{tot_elems:,} mism={tot_mism} nan_inf={tot_nan} worst_abs={worst_abs} worst_rel={worst_rel} worst_rmse={worst_rmse}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
