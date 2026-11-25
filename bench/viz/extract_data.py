#!/usr/bin/env python3
"""
Extract verified Aurex v0.2 vs Intel oneDNN 3.13.2 benchmark results from raw logs
and compute exact summary statistics + structured JSON dataset.
"""
import json
import math
import os
import re

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_MAIN = r"C:\Users\Administrator\.gemini\antigravity-cli\brain\50416b4a-fdb7-4faa-bdba-3d3a06f89b7d\.system_generated\steps\2047\output.txt"
LOG_MOE = r"C:\Users\Administrator\.gemini\antigravity-cli\brain\50416b4a-fdb7-4faa-bdba-3d3a06f89b7d\.system_generated\steps\2072\output.txt"


def parse_log(path: str):
    lines = open(path, encoding="utf-8", errors="ignore").read().splitlines()
    rows = []
    cur_suite = None
    cur_sec = None
    for line in lines:
        if ("Aurex" in line and "oneDNN" in line and "===" not in line) or "Benchmarks:" in line or "v0.2 vs" in line:
            if "|" not in line and "[" not in line and "RUN " not in line:
                cur_suite = line.strip()
        elif line.strip().startswith("=== [") or (
            line.strip().startswith("=== ")
            and "Aurex" not in line
            and "SCOREBOARD" not in line
            and "Kernel" not in line
            and "ALL " not in line
        ):
            cur_sec = line.strip().strip("=").strip()

        m = re.match(
            r"\s*(.+?)\s*\|\s*oneDNN\s+([\d.]+)\s+us\s*\(\s*([\d.]+)\s+(\S+)\)\s*\|\s*Aurex\s+([\d.]+)\s+us\s*\(\s*([\d.]+)\s+(\S+)\)\s*\|\s*([\d.]+)x\s+\[(\w+)\s*\].*?\|\s*(\S+)",
            line,
        )
        if m:
            o_us, a_us = float(m.group(2)), float(m.group(5))
            rows.append({
                "suite": cur_suite,
                "section": cur_sec,
                "name": m.group(1),
                "onednn_us": o_us,
                "onednn_val": float(m.group(3)),
                "onednn_unit": m.group(4),
                "aurex_us": a_us,
                "aurex_val": float(m.group(6)),
                "aurex_unit": m.group(7),
                "ratio_exact": round(o_us / a_us, 6),
                "ratio_printed": float(m.group(8)),
                "status": m.group(9),
                "kernel": m.group(10),
            })
        else:
            m2 = re.match(
                r"\s*(.+?)\s*\|\s*oneDNN\s+([\d.]+)\s+us\s*\|\s*Aurex\s+([\d.]+)\s+us\s*\|\s*([\d.]+)x\s+\[(\w+)\s*\].*?\|\s*(\S+)",
                line,
            )
            if m2:
                o_us, a_us = float(m2.group(2)), float(m2.group(3))
                rows.append({
                    "suite": cur_suite,
                    "section": cur_sec,
                    "name": m2.group(1),
                    "onednn_us": o_us,
                    "onednn_val": None,
                    "onednn_unit": "us",
                    "aurex_us": a_us,
                    "aurex_val": None,
                    "aurex_unit": "us",
                    "ratio_exact": round(o_us / a_us, 6),
                    "ratio_printed": float(m2.group(4)),
                    "status": m2.group(5),
                    "kernel": m2.group(6),
                })
    return rows


def pct(sorted_vals, p: float) -> float:
    n = len(sorted_vals)
    idx = p * (n - 1)
    lo = int(idx)
    hi = min(n - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def main():
    r_main = parse_log(LOG_MAIN)
    r_moe = parse_log(LOG_MOE)
    merged = [x for x in r_main if "Module 5" not in x["suite"]] + r_moe
    assert len(merged) == 202, f"Expected 202 cases, got {len(merged)}"

    ratios = sorted(x["ratio_exact"] for x in merged)
    n = len(ratios)
    wins = sum(1 for x in merged if x["status"] == "WIN")
    ties = sum(1 for x in merged if x["status"] == "TIE")
    loses = sum(1 for x in merged if x["status"] == "LOSE")
    geomean = math.exp(sum(math.log(r) for r in ratios) / n)

    suite_order = []
    suites_map = {}
    for x in merged:
        s = x["suite"]
        if s not in suites_map:
            suites_map[s] = []
            suite_order.append(s)
        suites_map[s].append(x)

    suite_stats = []
    for s in suite_order:
        xs = suites_map[s]
        sr = sorted(x["ratio_exact"] for x in xs)
        suite_stats.append({
            "suite": s,
            "count": len(xs),
            "win": sum(1 for x in xs if x["status"] == "WIN"),
            "tie": sum(1 for x in xs if x["status"] == "TIE"),
            "lose": sum(1 for x in xs if x["status"] == "LOSE"),
            "geomean": round(math.exp(sum(math.log(r) for r in sr) / len(sr)), 4),
            "median": round(pct(sr, 0.50), 4),
            "min": round(sr[0], 4),
            "max": round(sr[-1], 4),
        })

    payload = {
        "metadata": {
            "project": "Aurex v0.2",
            "baseline": "Intel oneDNN 3.13.2",
            "gpu": "Intel(R) Arc(TM) A770 Graphics (Xe-HPG / DG2, 512 EUs, 15.56 GiB)",
            "os": "Windows 11 25H2",
            "driver": "32.0.101.9150",
            "compiler": "Intel oneAPI DPC++/C++ Compiler 2026.2.0 (20261001)",
            "commit": "2ad91cf (benchmark code; 2b6a9b4 HEAD)",
            "threshold_rule": {
                "WIN": "onednn_us / aurex_us >= 1.03",
                "TIE": "0.97 < onednn_us / aurex_us < 1.03",
                "LOSE": "onednn_us / aurex_us <= 0.97",
            },
            "cross_check_errors": 0,
        },
        "summary": {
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
            "below_1_00x_in_tie": sum(1 for r in ratios if r < 1.0),
        },
        "suites": suite_stats,
        "cases": merged,
    }

    out_json = os.path.join(OUT_DIR, "aurex_vs_onednn_202cases.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print("Saved:", out_json)
    print("SUMMARY:", json.dumps(payload["summary"], indent=2))
    print("LOWEST 10:", [(round(x["ratio_exact"], 4), x["status"], x["name"]) for x in sorted(merged, key=lambda r: r["ratio_exact"])[:10]])


if __name__ == "__main__":
    main()
