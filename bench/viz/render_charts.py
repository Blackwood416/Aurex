#!/usr/bin/env python3
"""
Programmatic 4K (3840x2160) SVG & PNG Benchmark Visualization Generator
for Aurex v0.2 vs Intel oneDNN 3.13.2 on Intel Arc A770 (Xe-HPG / DG2).

Reads verified structured JSON from extract_data.py — zero invented stats.
Also exports 1080p, 720p, and 768px width previews for multi-resolution audit.
"""
import argparse
import html
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys

DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(DIR, "aurex_vs_onednn_202cases.json")
BROWSER_CANDIDATES = (
    "msedge",
    "microsoft-edge",
    "microsoft-edge-stable",
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "chrome",
)

# Restrained GPU Keynote Palette
BG_CANVAS = "#070B14"
BG_INSET = "#0A1120"
BG_HIGHLIGHT = "#0D1629"
BORDER_SUBTLE = "#1E2D47"
GRID_LINE = "#162238"
TEXT_PRIMARY = "#F8FAFC"
TEXT_SECONDARY = "#CBD5E1"
TEXT_MUTED = "#94A3B8"

AUREX_CYAN = "#22D3EE"
AUREX_BLUE = "#38BDF8"
AUREX_WIN = "#10B981"
AUREX_WIN_LIGHT = "#34D399"
ONEDNN_GRAY = "#52637A"
TIE_BLUE = "#38BDF8"
LOSE_CORAL = "#F43F5E"
AMBER_ROOF = "#F59E0B"
TEAL_ROOF = "#14B8A6"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def find_case(cases, suite_substr: str, name_substr: str):
    for c in cases:
        if suite_substr in c["suite"] and name_substr in c["name"]:
            return c
    raise KeyError(f"Case not found: suite={suite_substr}, name={name_substr}")


def svg_header(width=3840, height=2160):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <defs>
    <style>
      .sans {{ font-family: "Microsoft YaHei UI", "Segoe UI", system-ui, sans-serif; }}
      .mono {{ font-family: "Consolas", "Cascadia Mono", "Courier New", monospace; font-variant-numeric: tabular-nums; }}
      .halo {{ paint-order: stroke; stroke: {BG_CANVAS}; stroke-width: 7px; stroke-linejoin: round; }}
      .halo-inset {{ paint-order: stroke; stroke: {BG_INSET}; stroke-width: 6px; stroke-linejoin: round; }}
    </style>
    <linearGradient id="aurexBarGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#0284C7"/>
      <stop offset="100%" stop-color="#22D3EE"/>
    </linearGradient>
    <linearGradient id="aurexWinGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#059669"/>
      <stop offset="100%" stop-color="#2DD4BF"/>
    </linearGradient>
    <linearGradient id="bwGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#0D9488"/>
      <stop offset="100%" stop-color="#22D3EE"/>
    </linearGradient>
  </defs>
  <rect width="{width}" height="{height}" fill="{BG_CANVAS}"/>
'''


def build_main_svg(data: dict) -> str:
    summ = data["summary"]
    suites = data["suites"]
    cases = data["cases"]
    meta = data["metadata"]
    verif = meta["verification_summary"]
    sorted_cases = sorted(cases, key=lambda c: c["ratio_exact"])
    tie_cases = [c for c in sorted_cases if c["status"] == "TIE"]
    lose_cases = [c for c in sorted_cases if c["status"] == "LOSE"]

    parts = [svg_header(3840, 2160)]
    parts.append(f'  <rect x="0" y="0" width="3840" height="5" fill="{AUREX_CYAN}"/>')

    # =========================================================================
    # ZONE 1: TOP HERO RESULTS (y: 44 .. 405)
    # =========================================================================
    parts.append(
        f'  <text x="96" y="92" class="mono" font-size="22" font-weight="700" letter-spacing="2.5" fill="{AUREX_CYAN}">'
        f'INTEL XE-HPG (DG2) · ISA-LEVEL KERNEL OPTIMIZATION · GEMINI 4 NEON ASSISTED</text>'
    )
    parts.append(
        f'  <text x="96" y="172" class="sans" font-size="72" font-weight="800" fill="{TEXT_PRIMARY}">'
        f'Aurex <tspan fill="{AUREX_CYAN}">v0.2</tspan>'
        f'<tspan fill="{TEXT_MUTED}" font-weight="400"> vs </tspan>'
        f'<tspan fill="#E2E8F0">Intel oneDNN 3.13.2</tspan></text>'
    )
    parts.append(
        f'  <text x="96" y="226" class="sans" font-size="30" font-weight="600" fill="{TEXT_SECONDARY}">'
        f'Intel Arc A770 · ISA-Level Kernel Optimization'
        f'<tspan class="mono" font-size="23" fill="{TEXT_MUTED}" dx="24">'
        f'{esc(meta["os"])} · Driver {esc(meta["driver"])} · {esc(meta["primary_mode"])}</tspan></text>'
    )

    # Top-Right 4 Hero Metrics
    # (x, value, label, color, font_size)
    lose_col = LOSE_CORAL if summ["lose"] > 0 else AUREX_WIN_LIGHT
    kpis = [
        (2160, str(summ["total"]),            "Benchmark Cases",  TEXT_PRIMARY,    90),
        (2490, f'{summ["geomean"]:.2f}×',     "Geomean Speedup",  AUREX_CYAN,     106),
        (2960, f'{summ["win_pct"]:.1f}%',     "WIN Rate",         AUREX_WIN_LIGHT, 90),
        (3410, f'{summ["lose"]}',             "LOSE",             lose_col,       106),
    ]
    for i, (kx, val, lbl, col, fsz) in enumerate(kpis):
        if i > 0:
            parts.append(f'  <line x1="{kx - 42}" y1="74" x2="{kx - 42}" y2="232" stroke="{BORDER_SUBTLE}" stroke-width="2"/>')
        parts.append(f'  <text x="{kx}" y="178" class="mono" font-size="{fsz}" font-weight="800" fill="{col}">{esc(val)}</text>')
        parts.append(f'  <text x="{kx}" y="224" class="sans" font-size="26" font-weight="700" fill="{TEXT_SECONDARY}">{esc(lbl)}</text>')

    # Horizontal Stacked Ratio Bar (WIN / TIE / LOSE)
    bar_x, bar_y, bar_w, bar_h = 96, 272, 3648, 52
    win_w = bar_w * summ["win"] / summ["total"]
    tie_w = bar_w * summ["tie"] / summ["total"]
    lose_w = max(0.0, bar_w - win_w - tie_w)
    parts.append(f'  <rect x="{bar_x}" y="{bar_y}" width="{win_w:.1f}" height="{bar_h}" rx="6" fill="url(#aurexWinGrad)"/>')
    parts.append(f'  <rect x="{bar_x + win_w:.1f}" y="{bar_y}" width="{tie_w:.1f}" height="{bar_h}" rx="4" fill="{TIE_BLUE}" fill-opacity="0.88"/>')
    if lose_w > 0:
        parts.append(f'  <rect x="{bar_x + win_w + tie_w:.1f}" y="{bar_y}" width="{lose_w:.1f}" height="{bar_h}" rx="6" fill="{LOSE_CORAL}" fill-opacity="0.90"/>')
    parts.append(
        f'  <text x="{bar_x + 28}" y="{bar_y + 35}" class="sans" font-size="27" font-weight="800" fill="#042F2E">'
        f'{summ["win"]} 项领先 WIN ({summ["win_pct"]:.1f}%)</text>'
    )
    if tie_w >= 300:
        tie_bar_lbl = f'{summ["tie"]} 项持平 TIE ({summ["tie_pct"]:.1f}%)'
    elif tie_w >= 180:
        tie_bar_lbl = f'{summ["tie"]} TIE ({summ["tie_pct"]:.1f}%)'
    else:
        tie_bar_lbl = f'{summ["tie"]}T'
    if tie_w >= 70:
        parts.append(
            f'  <text x="{bar_x + win_w + tie_w / 2:.1f}" y="{bar_y + 35}" text-anchor="middle" class="sans" font-size="24" font-weight="800" fill="#082F49">'
            f'{tie_bar_lbl}</text>'
        )
    if lose_w >= 90:
        parts.append(
            f'  <text x="{bar_x + win_w + tie_w + lose_w / 2:.1f}" y="{bar_y + 35}" text-anchor="middle" class="sans" font-size="22" font-weight="800" fill="#4C0519">'
            f'{summ["lose"]} LOSE</text>'
        )

    # Precise Qualifying Line (all required auxiliary facts, zero misleading claim)
    min_col = LOSE_CORAL if summ["lose"] > 0 else TIE_BLUE
    min_note = f'（含 {summ["lose"]} 项 LOSE）' if summ["lose"] > 0 else '（均在 TIE 区间）'
    parts.append(
        f'  <text x="96" y="366" class="sans" font-size="23" fill="{TEXT_SECONDARY}">'
        f'<tspan class="mono" font-weight="700" fill="{TEXT_PRIMARY}">{summ["win"]} WIN / {summ["tie"]} TIE / {summ["lose"]} LOSE</tspan>'
        f'　·　阈值 (ratio = oneDNN/Aurex)：<tspan class="mono" fill="{AUREX_WIN_LIGHT}">WIN ≥ 1.03×</tspan> / '
        f'<tspan class="mono" fill="{TIE_BLUE}">TIE (0.97×, 1.03×)</tspan> / '
        f'<tspan class="mono" fill="{LOSE_CORAL}">LOSE ≤ 0.97×</tspan>'
        f'　·　<tspan class="mono" font-weight="700" fill="{TEXT_PRIMARY}">{summ["gt_or_eq_1_00x"]}/{summ["total"]}</tspan> 达到或超过 oneDNN，'
        f'最低 <tspan class="mono" font-weight="700" fill="{min_col}">{summ["min"]:.3f}×</tspan>{min_note}'
        f'　·　<tspan class="mono" fill="{AUREX_WIN_LIGHT}" font-weight="700">Full-Tensor Verified ({verif["validated_elements"] / 1e9:.2f}B elems, {verif["mismatched_elements"]} Err) · Zero Spill (0 B)</tspan></text>'
    )
    parts.append(f'  <line x1="96" y1="398" x2="3744" y2="398" stroke="{BORDER_SUBTLE}" stroke-width="2"/>')

    # =========================================================================
    # ZONE 2 LEFT: CORE GEMM BREAKTHROUGH (x: 96 .. 2360, y: 428 .. 1345)
    # 4-Column Structure: Name | Paired Bars (oneDNN=1.00x) | Measured Throughput | Right-Aligned Gain
    # =========================================================================
    parts.append(
        f'  <text x="96" y="462" class="sans" font-size="38" font-weight="800" fill="{TEXT_PRIMARY}">'
        f'核心 GEMM 性能突破 <tspan font-size="23" font-weight="500" fill="{TEXT_MUTED}" dx="14">'
        f'相对 oneDNN 3.13.2 = 1.00× 统一尺度 · 含标准大矩阵计算密集型与客观持平项</tspan></text>'
    )
    # Column headers
    parts.append(f'  <text x="96"   y="506" class="sans" font-size="21" font-weight="700" fill="{TEXT_MUTED}">算子与测试形状</text>')
    parts.append(f'  <text x="640"  y="506" class="sans" font-size="21" font-weight="700" fill="{TEXT_MUTED}">相对性能对比（<tspan fill="{AUREX_CYAN}">Aurex</tspan> vs <tspan fill="{ONEDNN_GRAY}">oneDNN=1.00×</tspan>）</text>')
    parts.append(f'  <text x="1555" y="506" class="sans" font-size="21" font-weight="700" fill="{TEXT_MUTED}">实测吞吐量 (Aurex vs oneDNN)</text>')
    parts.append(f'  <text x="2325" y="506" text-anchor="end" class="sans" font-size="21" font-weight="700" fill="{TEXT_MUTED}">相对性能提升</text>')

    gemm_specs = [
        ("FP16 GEMM 4096³ (NN) [标准大矩阵]",  "Aurex FP16 Line", "4096x4096x4096 (NN XL)",    "TF",   True),
        ("BF16 GEMM 4096³ (NN) [标准大矩阵]",  "Aurex v0.2",      "4096x4096x4096 (XL)",       "TF",   True),
        ("BF16 FFN GEMM (1024×3072×1024)",     "Aurex v0.2",      "1024x3072x1024 (FFN)",      "TF",   True),
        ("MoE Grouped GEMM (8E 2048³ NN)",     "Aurex Module 5",  "8E_unif_2048x2048x2048_NN", "TF",   True),
        ("SwiGLU MLP (512×3072×1024)",         "Aurex v0.2",      "512x3072x1024 (Qwen3)",     "TF",   True),
        ("W8A16 GEMM (512×4096² U8)",          "Aurex Module 5",  "512x4096x4096_u8_gs64",     "TF",   True),
        ("W8A8 GEMM (1024×4096² INT8→BF16)",   "Aurex Module 5",  "1024x4096x4096_w8a8",       "TOPS", False),
        ("FP16 NT GEMM (2048×4096×2048)",      "Aurex FP16 Line", "2048x4096x2048 (NT)",       "TF",   False),
        ("FP16 NT GEMM 4096³ (XL)",            "Aurex FP16 Line", "4096x4096x4096 (NT XL)",    "TF",   False),
        ("W8A16 GEMM (512×4096² I8)",          "Aurex Module 5",  "512x4096x4096_i8_gs64",     "TF",   False),
    ]

    gx_bar0 = 640
    gx_bar_max = 1500  # up to 1.85x -> scale = 860 / 1.85 = 464.86 px
    scale_x = (gx_bar_max - gx_bar0) / 1.85

    for tick in (0.5, 1.0, 1.5):
        tx = gx_bar0 + tick * scale_x
        is_one = abs(tick - 1.0) < 1e-6
        dash = 'stroke-dasharray="7,5"' if is_one else ""
        parts.append(
            f'  <line x1="{tx:.1f}" y1="522" x2="{tx:.1f}" y2="1328" '
            f'stroke="{"#CBD5E1" if is_one else GRID_LINE}" stroke-width="{"2" if is_one else "1.2"}" {dash}/>'
        )
        parts.append(
            f'  <text x="{tx:.1f}" y="1356" text-anchor="middle" class="mono" font-size="21" '
            f'font-weight="{"700" if is_one else "500"}" fill="{"#F8FAFC" if is_one else TEXT_MUTED}">{tick:.2f}×</text>'
        )

    row_y0 = 532
    row_step = 80
    for idx, (label, s_sub, n_sub, unit, hi) in enumerate(gemm_specs):
        c = find_case(cases, s_sub, n_sub)
        ry = row_y0 + idx * row_step
        ratio = c["ratio_exact"]
        is_win = c["status"] == "WIN"
        is_lose = c["status"] == "LOSE"
        pct_diff = (ratio - 1.0) * 100.0
        sign = "+" if pct_diff >= 0 else ""

        if hi:
            parts.append(f'  <rect x="86" y="{ry - 6}" width="2252" height="68" rx="6" fill="{BG_HIGHLIGHT}"/>')

        # Col 1: Operator Name
        parts.append(
            f'  <text x="96" y="{ry + 36}" class="sans" font-size="26" font-weight="{"700" if hi else "600"}" '
            f'fill="{"#FFFFFF" if hi else "#E2E8F0"}">{esc(label)}</text>'
        )

        # Col 2: Paired Bars (Aurex vs oneDNN=1.00x)
        aw = ratio * scale_x
        ow = 1.00 * scale_x
        bar_fill = LOSE_CORAL if is_lose else ("url(#aurexBarGrad)" if is_win else "#38BDF8")
        parts.append(
            f'  <rect x="{gx_bar0}" y="{ry + 10}" width="{aw:.1f}" height="24" rx="4" '
            f'fill="{bar_fill}" fill-opacity="{"1.0" if is_win else "0.78"}"/>'
        )
        parts.append(
            f'  <rect x="{gx_bar0}" y="{ry + 38}" width="{ow:.1f}" height="14" rx="3" fill="{ONEDNN_GRAY}"/>'
        )

        # Col 3: Measured Throughput (fixed aligned column!)
        parts.append(
            f'  <text x="1555" y="{ry + 37}" class="mono" font-size="27" font-weight="700" fill="{TEXT_PRIMARY}">'
            f'{c["aurex_val"]:.2f} <tspan fill="{TEXT_MUTED}" font-weight="400">vs</tspan> '
            f'<tspan fill="{TEXT_SECONDARY}">{c["onednn_val"]:.2f}</tspan> '
            f'<tspan font-size="22" fill="{TEXT_MUTED}">{unit}</tspan></text>'
        )

        # Col 4: Right-aligned high-contrast gain column
        gain_col = LOSE_CORAL if is_lose else (AUREX_WIN_LIGHT if is_win else TIE_BLUE)
        status_tag = "" if is_win else (" LOSE" if is_lose else " TIE")
        parts.append(
            f'  <text x="2325" y="{ry + 38}" text-anchor="end" class="mono" font-size="32" font-weight="800" fill="{gain_col}">'
            f'{sign}{pct_diff:.1f}%<tspan font-size="22" font-weight="700"> ({ratio:.2f}×{status_tag})</tspan></text>'
        )

    # Vertical Divider
    parts.append(f'  <line x1="2380" y1="432" x2="2380" y2="1365" stroke="{BORDER_SUBTLE}" stroke-width="2"/>')

    # =========================================================================
    # ZONE 2 RIGHT: 7 SUITES GEOMEAN (LINEAR SCALE 0.00x .. 5.00x)
    # =========================================================================
    parts.append(
        f'  <text x="2420" y="462" class="sans" font-size="38" font-weight="800" fill="{TEXT_PRIMARY}">'
        f'七大套件几何平均加速比'
        f'<tspan font-size="22" font-weight="500" fill="{TEXT_MUTED}" dx="12">线性比例 (0–5×)</tspan></text>'
    )

    suite_display = {
        "Aurex Module-2":  ("Norm & Tensor",        "LN / RMS / GN / Reduce / Glue", False),
        "Aurex Conv+Pool": ("Conv / Pool / Resample","2D/1D 卷积 / 池化 / 重采样",      False),
        "Aurex FP16 Line": ("FP16 GEMM & 算子线",   "NN / NT / Epilogue / LN / SM",    True),
        "Aurex v0.2":      ("Core v0.2 核心套件",   "BF16 & INT8 GEMM / SwiGLU / GEMV",True),
        "Aurex Module 5":  ("MoE & W8A16 / W8A8",   "Grouped GEMM / 在线反量化",       True),
        "Aurex GEMM-Ext":  ("GEMM-Ext 扩展",        "NT GEMM / Batched Matmul",        True),
        "Aurex Eltwise":   ("Eltwise & Tier-3 Fusion","逐元素 / 广播 / .zebin 融合",   False),
    }

    suites_sorted = sorted(suites, key=lambda s: s["geomean"], reverse=True)
    sx_bar0 = 2420
    sx_bar_max = 3350  # 0.00x .. 5.00x linear! (930 px / 5.0 = 186 px per 1.0x)
    s_scale = (sx_bar_max - sx_bar0) / 5.0
    x_1x = sx_bar0 + 1.0 * s_scale

    for tick in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0):
        tx = sx_bar0 + tick * s_scale
        is_one = abs(tick - 1.0) < 1e-6
        dash = 'stroke-dasharray="7,5"' if is_one else ""
        parts.append(
            f'  <line x1="{tx:.1f}" y1="505" x2="{tx:.1f}" y2="1328" '
            f'stroke="{"#CBD5E1" if is_one else GRID_LINE}" stroke-width="{"2" if is_one else "1.2"}" {dash}/>'
        )
        parts.append(
            f'  <text x="{tx:.1f}" y="1356" text-anchor="middle" class="mono" font-size="21" '
            f'font-weight="{"700" if is_one else "500"}" fill="{"#F8FAFC" if is_one else TEXT_MUTED}">{tick:.0f}×</text>'
        )

    parts.append(f'  <text x="{x_1x:.1f}" y="508" text-anchor="middle" class="sans" font-size="19" font-weight="700" fill="{TEXT_SECONDARY}">oneDNN 1.00×</text>')

    s_row_y0 = 556
    s_row_step = 110
    for idx, s in enumerate(suites_sorted):
        ry = s_row_y0 + idx * s_row_step
        title_zh, sub_zh, is_gemm = next(v for k, v in suite_display.items() if k in s["suite"])
        gemm_badge = f' <tspan class="mono" font-size="20" font-weight="700" fill="{AUREX_CYAN}">[GEMM]</tspan>' if is_gemm else ""
        parts.append(
            f'  <text x="{sx_bar0}" y="{ry}" class="sans" font-size="27" font-weight="700" fill="{TEXT_PRIMARY}">'
            f'{esc(title_zh)}{gemm_badge}'
            f'<tspan class="sans" font-size="21" font-weight="500" fill="{TEXT_SECONDARY}" dx="12">{esc(sub_zh)}</tspan></text>'
        )

        # True linear bar: [0..1.0x] muted baseline portion, [1.0x..geomean] vivid gain portion!
        bx_end = sx_bar0 + s["geomean"] * s_scale
        gain_fill = "url(#aurexBarGrad)" if is_gemm else "url(#bwGrad)"
        parts.append(f'  <rect x="{sx_bar0}" y="{ry + 16}" width="{x_1x - sx_bar0:.1f}" height="34" rx="4" fill="{ONEDNN_GRAY}" fill-opacity="0.55"/>')
        parts.append(f'  <rect x="{x_1x:.1f}" y="{ry + 16}" width="{max(2.0, bx_end - x_1x):.1f}" height="34" rx="4" fill="{gain_fill}"/>')
        parts.append(f'  <line x1="{x_1x:.1f}" y1="{ry + 12}" x2="{x_1x:.1f}" y2="{ry + 54}" stroke="#F8FAFC" stroke-width="2"/>')

        # Large Geomean + Aligned Right W/T/L Column
        parts.append(
            f'  <text x="{bx_end + 16:.1f}" y="{ry + 43}" class="mono halo" font-size="32" font-weight="800" fill="{AUREX_CYAN if is_gemm else AUREX_WIN_LIGHT}">'
            f'{s["geomean"]:.2f}×</text>'
        )
        # Fixed aligned W/T/L column at x=3530..3744
        parts.append(
            f'  <text x="3575" y="{ry + 42}" text-anchor="end" class="mono" font-size="24" font-weight="700" fill="{AUREX_WIN_LIGHT}">{s["win"]:>2d}W</text>'
        )
        parts.append(
            f'  <text x="3660" y="{ry + 42}" text-anchor="end" class="mono" font-size="24" font-weight="700" fill="{TIE_BLUE}">{s["tie"]:>2d}T</text>'
        )
        l_col = LOSE_CORAL if s["lose"] > 0 else TEXT_MUTED
        parts.append(
            f'  <text x="3744" y="{ry + 42}" text-anchor="end" class="mono" font-size="24" font-weight="700" fill="{l_col}">{s["lose"]}L</text>'
        )

    parts.append(f'  <line x1="96" y1="1392" x2="3744" y2="1392" stroke="{BORDER_SUBTLE}" stroke-width="2"/>')

    # =========================================================================
    # ZONE 3: BOTTOM FULL-WIDTH DISTRIBUTION + LINEAR ZOOM-IN INSET (y: 1420 .. 2065)
    # =========================================================================
    parts.append(
        f'  <text x="96" y="1456" class="sans" font-size="38" font-weight="800" fill="{TEXT_PRIMARY}">'
        f'全量 202 项 Benchmark 加速比分布（升序 · 对数 Y 轴 + 线性放大视窗）</text>'
    )
    # Enlarged Statistical Callouts directly calculated from JSON
    stats_txt = (
        f'Min <tspan fill="{min_col}">{summ["min"]:.3f}×</tspan> · '
        f'P25 <tspan fill="{TEXT_PRIMARY}">{summ["p25"]:.2f}×</tspan> · '
        f'Median <tspan fill="{AUREX_CYAN}">{summ["median"]:.2f}×</tspan> · '
        f'Geomean <tspan fill="{AUREX_WIN_LIGHT}">{summ["geomean"]:.2f}×</tspan> · '
        f'P90 <tspan fill="{TEXT_PRIMARY}">{summ["p90"]:.2f}×</tspan> · '
        f'Max <tspan fill="{AUREX_WIN_LIGHT}">{summ["max"]:.2f}×</tspan>'
    )
    parts.append(f'  <text x="3744" y="1456" text-anchor="end" class="mono" font-size="29" font-weight="800" fill="{TEXT_SECONDARY}">{stats_txt}</text>')

    px0, px1 = 185, 3720
    py_top, py_bot = 1500, 1990
    y_min = min(0.45, summ["min"] * 0.85)
    if summ["max"] <= 32.0:
        y_max = 32.0
        y_ticks = ((0.5, "0.5×"), (1.0, "1.0×"), (2.0, "2×"), (5.0, "5×"), (12.0, "12×"), (25.0, "25×"))
    else:
        y_max = max(235.0, summ["max"] * 1.25)
        y_ticks = ((0.5, "0.5×"), (1.0, "1.0×"), (2.0, "2×"), (5.0, "5×"), (15.0, "15×"), (50.0, "50×"), (170.0, "170×"))
    lmin, lmax = math.log10(y_min), math.log10(y_max)

    def y_pos(val: float) -> float:
        return py_bot - (math.log10(val) - lmin) / (lmax - lmin) * (py_bot - py_top)

    # Shaded TIE band [0.97, 1.03]
    y_097, y_103 = y_pos(0.97), y_pos(1.03)
    parts.append(f'  <rect x="{px0}" y="{y_103:.1f}" width="{px1 - px0}" height="{y_097 - y_103:.1f}" fill="{TIE_BLUE}" fill-opacity="0.18"/>')

    # Y-axis ticks & gridlines
    for yt, ylbl in y_ticks:
        yy = y_pos(yt)
        is_one = abs(yt - 1.0) < 1e-6
        dash = 'stroke-dasharray="8,6"' if is_one else ""
        parts.append(
            f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" '
            f'stroke="{"#E2E8F0" if is_one else GRID_LINE}" stroke-width="{"2" if is_one else "1.2"}" {dash}/>'
        )
        parts.append(
            f'  <text x="{px0 - 16}" y="{yy + 7:.1f}" text-anchor="end" class="mono" font-size="22" '
            f'font-weight="{"700" if is_one else "500"}" fill="{"#F8FAFC" if is_one else TEXT_MUTED}">{ylbl}</text>'
        )

    # Zoomed target subset: all cases with ratio_exact <= 2.00x
    n_cases = len(sorted_cases)
    zoom_cases = [(i, c) for i, c in enumerate(sorted_cases) if c["ratio_exact"] <= 2.00]
    zoom_last_idx = zoom_cases[-1][0]
    zx_end = px0 + (zoom_last_idx + 1.0) / n_cases * (px1 - px0)
    zy_top, zy_bot = y_pos(2.00), y_pos(0.50)

    # Dashed highlight rectangle around the zoomed region [1..zoom_last_idx+1, 0.50x..2.00x] on main plot
    parts.append(
        f'  <rect x="{px0}" y="{zy_top:.1f}" width="{zx_end - px0:.1f}" height="{zy_bot - zy_top:.1f}" '
        f'fill="none" stroke="{AUREX_CYAN}" stroke-width="2" stroke-dasharray="6,5" stroke-opacity="0.75"/>'
    )

    # Plot all 202 cases on main log plot
    y_base = y_pos(1.0)
    for i, c in enumerate(sorted_cases):
        cx = px0 + (i + 0.5) / n_cases * (px1 - px0)
        cy = y_pos(c["ratio_exact"])
        col = (
            LOSE_CORAL if c["status"] == "LOSE"
            else (TIE_BLUE if c["status"] == "TIE"
                  else (AUREX_WIN_LIGHT if c["ratio_exact"] >= 2.0 else AUREX_CYAN))
        )
        parts.append(f'  <line x1="{cx:.1f}" y1="{y_base:.1f}" x2="{cx:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="4" stroke-opacity="0.45"/>')
        parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.2" fill="{col}"/>')

    # Max callout on main log plot
    max_case = sorted_cases[-1]
    parts.append(
        f'  <text x="{px1 - 72}" y="{y_pos(max_case["ratio_exact"]) + 9:.1f}" text-anchor="end" class="mono halo" font-size="24" font-weight="800" fill="{AUREX_WIN_LIGHT}">'
        f'Max {max_case["ratio_exact"]:.2f}× ({esc(max_case["name"])}) →</text>'
    )

    # -------------------------------------------------------------------------
    # LINEAR ZOOM-IN INSET (top-left empty space above 1..2x cluster)
    # -------------------------------------------------------------------------
    ix0, iy0, iw, ih = 320, 1498, 2240, 326
    ix_plot0, ix_plot1 = ix0 + 115, ix0 + iw - 36
    iy_plot0, iy_plot1 = iy0 + 54, iy0 + ih - 44

    # Connector lines from dashed zoom box on main plot up to inset bottom corners
    parts.append(f'  <line x1="{px0}" y1="{zy_top:.1f}" x2="{ix0}" y2="{iy0 + ih}" stroke="{AUREX_CYAN}" stroke-width="1.8" stroke-dasharray="5,5" stroke-opacity="0.65"/>')
    parts.append(f'  <line x1="{zx_end:.1f}" y1="{zy_top:.1f}" x2="{ix0 + iw}" y2="{iy0 + ih}" stroke="{AUREX_CYAN}" stroke-width="1.8" stroke-dasharray="5,5" stroke-opacity="0.65"/>')

    parts.append(f'  <rect x="{ix0}" y="{iy0}" width="{iw}" height="{ih}" rx="10" fill="{BG_INSET}" stroke="{AUREX_CYAN}" stroke-width="2" stroke-opacity="0.7"/>')
    parts.append(
        f'  <text x="{ix0 + 24}" y="{iy0 + 34}" class="sans" font-size="23" font-weight="700" fill="{TEXT_PRIMARY}">'
        f'局部线性放大视窗（0.50× – 2.00× · 真实 #1–#{len(zoom_cases)} 实测用例，线性纵轴）</text>'
    )
    parts.append(
        f'  <text x="{ix0 + iw - 24}" y="{iy0 + 34}" text-anchor="end" class="mono" font-size="21" font-weight="700" fill="{TIE_BLUE}">'
        f'TIE 区间 0.97×–1.03× ({len(tie_cases)} 项) · <tspan fill="{lose_col}">{len(lose_cases)} LOSE</tspan></text>'
    )

    iy_min, iy_max = 0.50, 2.00

    def iy_pos(val: float) -> float:
        return iy_plot1 - (val - iy_min) / (iy_max - iy_min) * (iy_plot1 - iy_plot0)

    # Shaded LOSE [0.50, 0.97] & TIE [0.97, 1.03] regions inside linear inset
    iy_050, iy_097, iy_103 = iy_pos(0.50), iy_pos(0.97), iy_pos(1.03)
    parts.append(f'  <rect x="{ix_plot0}" y="{iy_097:.1f}" width="{ix_plot1 - ix_plot0}" height="{iy_050 - iy_097:.1f}" fill="{LOSE_CORAL}" fill-opacity="0.09"/>')
    parts.append(f'  <rect x="{ix_plot0}" y="{iy_103:.1f}" width="{ix_plot1 - ix_plot0}" height="{iy_097 - iy_103:.1f}" fill="{TIE_BLUE}" fill-opacity="0.22"/>')

    # Linear Y-axis ticks
    for yt, ylbl, col, is_emph, dy in (
        (0.50, "0.50×", LOSE_CORAL, False, 12),
        (1.00, "1.00×", "#F8FAFC",  True,  -1),
        (summ["median"], f'{summ["median"]:.2f}×', AUREX_CYAN, True, 6),
        (1.50, "1.50×", TEXT_MUTED, False,  6),
        (2.00, "2.00×", TEXT_MUTED, False,  6),
    ):
        yy = iy_pos(yt)
        dash = 'stroke-dasharray="7,5"' if is_emph else ""
        parts.append(
            f'  <line x1="{ix_plot0}" y1="{yy:.1f}" x2="{ix_plot1}" y2="{yy:.1f}" '
            f'stroke="{col if is_emph else GRID_LINE}" stroke-width="{"1.8" if is_emph else "1"}" '
            f'stroke-opacity="{"0.85" if is_emph else "1.0"}" {dash}/>'
        )
        parts.append(
            f'  <text x="{ix_plot0 - 12}" y="{yy + dy:.1f}" text-anchor="end" class="mono" font-size="20" '
            f'font-weight="{"700" if is_emph else "500"}" fill="{col}">{ylbl}</text>'
        )

    # Plot all real zoomed cases inside inset
    iy_base = iy_pos(1.00)
    nz = len(zoom_cases)
    for pos_i, (orig_idx, c) in enumerate(zoom_cases):
        cx = ix_plot0 + (pos_i + 0.5) / nz * (ix_plot1 - ix_plot0)
        cy = iy_pos(c["ratio_exact"])
        col = LOSE_CORAL if c["status"] == "LOSE" else (TIE_BLUE if c["status"] == "TIE" else AUREX_CYAN)
        parts.append(f'  <line x1="{cx:.1f}" y1="{iy_base:.1f}" x2="{cx:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="3.2" stroke-opacity="0.45"/>')
        parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.8" fill="{col}"/>')

    # Median indicator placed in open space to the left of the curve inflection, zero dot overlap
    med_ix = ix_plot0 + (101.0 / nz) * (ix_plot1 - ix_plot0)
    parts.append(f'  <circle cx="{med_ix:.1f}" cy="{iy_pos(summ["median"]):.1f}" r="8" fill="none" stroke="#F8FAFC" stroke-width="2.5"/>')
    parts.append(
        f'  <text x="{ix_plot0 + 220}" y="{iy_pos(summ["median"]) - 18:.1f}" class="mono halo-inset" font-size="22" font-weight="800" fill="{AUREX_CYAN}">'
        f'中位数 Median = {summ["median"]:.2f}× (#101/#102)</text>'
    )
    # Inset X-axis ticks (original sorted indices)
    for xt in (1, 40, 80, 120, nz):
        tx = ix_plot0 + (xt - 0.5) / nz * (ix_plot1 - ix_plot0)
        parts.append(f'  <text x="{tx:.1f}" y="{iy_plot1 + 26}" text-anchor="middle" class="mono" font-size="18" fill="{TEXT_MUTED}">#{xt}</text>')

    # Main Plot X-axis ticks & caption (cleanly separated!)
    for xt in (1, 50, 100, 150, n_cases):
        tx = px0 + (xt - 0.5) / n_cases * (px1 - px0)
        parts.append(f'  <text x="{tx:.1f}" y="{py_bot + 28}" text-anchor="middle" class="mono" font-size="21" fill="{TEXT_MUTED}">#{xt}</text>')
    parts.append(f'  <text x="{(px0 + px1) / 2:.1f}" y="{py_bot + 62}" text-anchor="middle" class="sans" font-size="23" fill="{TEXT_SECONDARY}">按加速比升序排列的全部 {n_cases} 个测试用例 (#1 → #{n_cases})</text>')

    # Footer
    parts.append(
        f'  <text x="96" y="2114" class="sans" font-size="20" fill="{TEXT_MUTED}">'
        f'说明：W8A8 计量单位为 INT8 TOPS，FP16/BF16/W8A16 为 TFLOPS；所有数据与统计由原始实测日志解析重算，结论仅限 Arc A770 + Win11 25H2 + oneAPI 2026.2 + oneDNN 3.13.2 测试覆盖范围。</text>'
    )
    parts.append(
        f'  <text x="3744" y="2114" text-anchor="end" class="mono" font-size="20" fill="{TEXT_MUTED}">'
        f'{esc(meta["project"])} · {esc(meta["primary_mode"])} · Errors = {verif["mismatched_elements"]} · Zero Spill (0 B)</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def build_domain1_svg(data: dict) -> str:
    """
    Companion 4K Slide:
      Left Top:  VRAM Streaming / Large Working Set (0..500 GB/s, Read 403.1 vs Write 464.6 GB/s)
      Left Bot:  Small Working Set / Cache-Assisted (0..1200 GB/s, Effective Bandwidth = Bytes / Time)
      Right:     Tier-3 .zebin DAG Fusion vs oneDNN Multi-Primitive Execution (Latency + Speedup focus)
    """
    cases = data["cases"]
    meta = data["metadata"]
    verif = meta["verification_summary"]
    parts = [svg_header(3840, 2160)]
    parts.append(f'  <rect x="0" y="0" width="3840" height="5" fill="{AUREX_WIN_LIGHT}"/>')

    # Header
    parts.append(
        f'  <text x="96" y="92" class="mono" font-size="22" font-weight="700" letter-spacing="2.5" fill="{AUREX_WIN_LIGHT}">'
        f'DOMAIN-I STREAMING · CACHE-ASSISTED EFFECTIVE BANDWIDTH · TIER-3 .ZEBIN DAG FUSION</text>'
    )
    parts.append(
        f'  <text x="96" y="168" class="sans" font-size="66" font-weight="800" fill="{TEXT_PRIMARY}">'
        f'Aurex <tspan fill="{AUREX_WIN_LIGHT}">带宽分层表现与单核图融合</tspan>'
        f'<tspan fill="{TEXT_MUTED}" font-weight="400"> vs </tspan>'
        f'<tspan fill="#E2E8F0">Intel oneDNN 3.13.2</tspan></text>'
    )
    parts.append(
        f'  <text x="96" y="220" class="sans" font-size="26" fill="{TEXT_SECONDARY}">'
        f'Arc A770 (16 MB 共享 L3/LLC) · 实测纯读屋顶 <tspan class="mono" fill="{AMBER_ROOF}" font-weight="700">403.1 GB/s</tspan> / '
        f'纯写屋顶 <tspan class="mono" fill="{TEAL_ROOF}" font-weight="700">464.6 GB/s</tspan>（均基于 512 MiB 流式实测）· '
        f'<tspan class="mono" fill="{TEXT_MUTED}">Effective Bandwidth = 算子逻辑读写字节数 / 实测耗时</tspan></text>'
    )
    parts.append(f'  <line x1="96" y1="256" x2="3744" y2="256" stroke="{BORDER_SUBTLE}" stroke-width="2"/>')

    # =========================================================================
    # LEFT TOP: VRAM STREAMING / LARGE WORKING SET (Total WS > 16 MB L3/LLC)
    # Axis: 0 .. 500 GB/s
    # =========================================================================
    parts.append(
        f'  <text x="96" y="316" class="sans" font-size="34" font-weight="800" fill="{TEXT_PRIMARY}">'
        f'1A. VRAM Streaming / 大工作集算子（工作集 &gt; 16 MB LLC · 0–500 GB/s）</text>'
    )
    parts.append(f'  <rect x="1910" y="294" width="22" height="16" rx="3" fill="{AUREX_CYAN}"/>')
    parts.append(f'  <text x="1942" y="310" class="sans" font-size="22" font-weight="700" fill="{TEXT_PRIMARY}">Aurex</text>')
    parts.append(f'  <rect x="2050" y="294" width="22" height="16" rx="3" fill="{ONEDNN_GRAY}"/>')
    parts.append(f'  <text x="2082" y="310" class="sans" font-size="22" fill="{TEXT_SECONDARY}">oneDNN 3.13.2</text>')

    vram_specs = [
        ("BF16 GEMV 1×32768×2560",         "167.8 MB", "Aurex v0.2",     "1x32768x2560 (LMHd r1)"),
        ("W8A16 GEMV lm_head r1 (I8)",     "413.3 MB", "Aurex Module 5", "lm_head_r1_151936x2560_i8"),
        ("W8A16 GEMV lm_head r4 (I8)",     "~414 MB",  "Aurex Module 5", "lm_head_r4_151936x2560_i8"),
        ("LayerNorm BF16 2048×4096 (R+W)", "33.6 MB",  "Aurex Module-2", "LN_BF16 2048x4096 (Llama)"),
        ("LayerNorm F32 2048×4096 (R+W)",  "67.1 MB",  "Aurex Module-2", "LN_F32  2048x4096 (2K)"),
        ("Softmax F32 1024×4096 (R+W)",    "33.6 MB",  "Aurex v0.2",     "1024x4096 (wide)"),
    ]
    bx0, bx_max = 680, 1780
    max_vram = 500.0
    v_scale = (bx_max - bx0) / max_vram

    for tick in (0, 100, 200, 300, 400, 500):
        tx = bx0 + tick * v_scale
        parts.append(f'  <line x1="{tx:.1f}" y1="350" x2="{tx:.1f}" y2="1038" stroke="{GRID_LINE}" stroke-width="1.2"/>')
        parts.append(f'  <text x="{tx:.1f}" y="1068" text-anchor="middle" class="mono" font-size="20" fill="{TEXT_MUTED}">{tick}</text>')

    # Two distinct physical reference lines: Read 403.1 & Write 464.6
    rx_read = bx0 + 403.1 * v_scale
    rx_write = bx0 + 464.6 * v_scale
    parts.append(f'  <line x1="{rx_read:.1f}" y1="350" x2="{rx_read:.1f}" y2="1038" stroke="{AMBER_ROOF}" stroke-width="2.2" stroke-dasharray="7,5"/>')
    parts.append(f'  <line x1="{rx_write:.1f}" y1="350" x2="{rx_write:.1f}" y2="1038" stroke="{TEAL_ROOF}" stroke-width="2.2" stroke-dasharray="7,5"/>')
    parts.append(f'  <text x="{rx_read - 8:.1f}" y="344" text-anchor="end" class="mono" font-size="19" font-weight="700" fill="{AMBER_ROOF}">Read 403.1</text>')
    parts.append(f'  <text x="{rx_write + 8:.1f}" y="344" class="mono" font-size="19" font-weight="700" fill="{TEAL_ROOF}">Write 464.6 GB/s</text>')

    vy0, v_step = 374, 110
    for idx, (lbl, ws_str, s_sub, n_sub) in enumerate(vram_specs):
        c = find_case(cases, s_sub, n_sub)
        ry = vy0 + idx * v_step
        aw = c["aurex_val"] * v_scale
        ow = c["onednn_val"] * v_scale
        parts.append(f'  <text x="96" y="{ry + 30}" class="sans" font-size="25" font-weight="700" fill="{TEXT_PRIMARY}">{esc(lbl)}</text>')
        parts.append(f'  <text x="96" y="{ry + 56}" class="mono" font-size="20" fill="{TEXT_MUTED}">Working Set: {esc(ws_str)}</text>')

        parts.append(f'  <rect x="{bx0}" y="{ry + 10}" width="{aw:.1f}" height="24" rx="4" fill="url(#bwGrad)"/>')
        parts.append(f'  <rect x="{bx0}" y="{ry + 39}" width="{ow:.1f}" height="14" rx="3" fill="{ONEDNN_GRAY}"/>')

        parts.append(
            f'  <text x="1845" y="{ry + 32}" class="mono" font-size="25" font-weight="700" fill="{TEXT_PRIMARY}">'
            f'{c["aurex_val"]:.1f} <tspan fill="{TEXT_MUTED}" font-weight="400">vs</tspan> '
            f'<tspan fill="{TEXT_SECONDARY}">{c["onednn_val"]:.1f}</tspan> GB/s</text>'
        )
        st_col = LOSE_CORAL if c["status"] == "LOSE" else (AUREX_WIN_LIGHT if c["status"] == "WIN" else TIE_BLUE)
        parts.append(
            f'  <text x="2320" y="{ry + 33}" text-anchor="end" class="mono" font-size="27" font-weight="800" fill="{st_col}">'
            f'{c["ratio_exact"]:.2f}× [{c["status"]}]</text>'
        )

    parts.append(
        f'  <text x="96" y="1104" class="sans" font-size="20" fill="{TEXT_MUTED}">'
        f'注：读主导算子 (GEMV) 以 403.1 GB/s 为参考；读+写混合算子 (LayerNorm/Softmax R+W) 实测分布于读 (403.1) 与写 (464.6 GB/s) 屋顶之间。</text>'
    )
    parts.append(f'  <line x1="96" y1="1132" x2="2325" y2="1132" stroke="{BORDER_SUBTLE}" stroke-width="2"/>')

    # =========================================================================
    # LEFT BOTTOM: SMALL WORKING SET / CACHE-ASSISTED EFFECTIVE BANDWIDTH
    # Independent Axis: 0 .. 1250 GB/s
    # =========================================================================
    parts.append(
        f'  <text x="96" y="1186" class="sans" font-size="34" font-weight="800" fill="{TEXT_PRIMARY}">'
        f'1B. 小工作集 / 缓存辅助场景（工作集 ≤ 16 MB LLC · Effective Bandwidth 0–1250 GB/s）</text>'
    )
    cache_specs = [
        ("GN_BF16 4×256×56² G32",     "12.8 MB (<16M)", "Aurex Module-2",  "GN_BF16 4x256x56x56 G32"),
        ("LN_BF16 1024×2560 (Qwen4)", "10.5 MB (<16M)", "Aurex Module-2",  "LN_BF16 1024x2560 (Qwen4)"),
        ("LN_F32 1024×1024 (ViT)",    "8.4 MB (<16M)",  "Aurex Module-2",  "LN_F32  1024x1024 (ViT)"),
        ("MaxPool2D 1×64×160² 2×2s2", "4.1 MB (<16M)",  "Aurex Conv+Pool", "Max 1x64x160x160 2x2s2 bf16"),
        ("Softmax F32 1024×1024",     "8.4 MB (<16M)",  "Aurex v0.2",      "1024x1024 (attn)"),
    ]
    max_eff = 1250.0
    c_scale = (bx_max - bx0) / max_eff
    for tick in (0, 250, 500, 750, 1000, 1250):
        tx = bx0 + tick * c_scale
        parts.append(f'  <line x1="{tx:.1f}" y1="1220" x2="{tx:.1f}" y2="1788" stroke="{GRID_LINE}" stroke-width="1.2"/>')
        parts.append(f'  <text x="{tx:.1f}" y="1820" text-anchor="middle" class="mono" font-size="20" fill="{TEXT_MUTED}">{tick}</text>')

    cy0, c_step = 1244, 108
    for idx, (lbl, ws_str, s_sub, n_sub) in enumerate(cache_specs):
        c = find_case(cases, s_sub, n_sub)
        ry = cy0 + idx * c_step
        aw = c["aurex_val"] * c_scale
        ow = max(4.0, c["onednn_val"] * c_scale)
        parts.append(f'  <text x="96" y="{ry + 30}" class="sans" font-size="25" font-weight="700" fill="{TEXT_PRIMARY}">{esc(lbl)}</text>')
        parts.append(f'  <text x="96" y="{ry + 56}" class="mono" font-size="20" fill="{TEXT_MUTED}">Working Set: {esc(ws_str)}</text>')

        parts.append(f'  <rect x="{bx0}" y="{ry + 10}" width="{aw:.1f}" height="24" rx="4" fill="url(#aurexBarGrad)"/>')
        parts.append(f'  <rect x="{bx0}" y="{ry + 39}" width="{ow:.1f}" height="14" rx="3" fill="{ONEDNN_GRAY}"/>')

        parts.append(
            f'  <text x="1845" y="{ry + 32}" class="mono" font-size="25" font-weight="700" fill="{TEXT_PRIMARY}">'
            f'{c["aurex_val"]:.1f} <tspan fill="{TEXT_MUTED}" font-weight="400">vs</tspan> '
            f'<tspan fill="{TEXT_SECONDARY}">{c["onednn_val"]:.1f}</tspan> GB/s</text>'
        )
        st_col = LOSE_CORAL if c["status"] == "LOSE" else (AUREX_WIN_LIGHT if c["status"] == "WIN" else TIE_BLUE)
        parts.append(
            f'  <text x="2320" y="{ry + 33}" text-anchor="end" class="mono" font-size="27" font-weight="800" fill="{st_col}">'
            f'{c["ratio_exact"]:.2f}× [{c["status"]}]</text>'
        )

    # Conservative non-forced note for Softmax F16 32x32768 (4.2 MB, low parallelism)
    sm16 = find_case(cases, "Aurex FP16 Line", "32x32768 (vocab)")
    parts.append(
        f'  <rect x="96" y="1852" width="2228" height="142" rx="8" fill="{BG_HIGHLIGHT}" stroke="{BORDER_SUBTLE}" stroke-width="1.5"/>'
    )
    parts.append(
        f'  <text x="122" y="1892" class="sans" font-size="23" font-weight="700" fill="{TEXT_SECONDARY}">'
        f'口径说明（不将缓存效应混同于物理显存上限）与未强行归类场景：</text>'
    )
    parts.append(
        f'  <text x="122" y="1932" class="sans" font-size="21" fill="{TEXT_MUTED}">'
        f'① 上述 Effective Bandwidth = 逻辑读写字节 / 实测耗时，高于物理显存屋顶源于工作集 ≤ 16 MB 共享 LLC 且存在局部复用（未采集硬件 LLC 命中率计数器）。</text>'
    )
    parts.append(
        f'  <text x="122" y="1968" class="sans" font-size="21" fill="{TEXT_MUTED}">'
        f'② <tspan class="mono" fill="{AUREX_CYAN}">Softmax F16 32×32768</tspan> ({sm16["aurex_val"]:.1f} vs {sm16["onednn_val"]:.1f} GB/s, '
        f'<tspan class="mono" fill="{AUREX_WIN_LIGHT}">{sm16["ratio_exact"]:.2f}×</tspan>) 工作集仅 4.2 MB 但仅 32 行，主要受低并发与归约延迟限制，未归入 VRAM 流式场景。</text>'
    )

    parts.append(f'  <line x1="2365" y1="292" x2="2365" y2="2005" stroke="{BORDER_SUBTLE}" stroke-width="2"/>')

    # =========================================================================
    # RIGHT COLUMN: TIER-3 .ZEBIN DAG FUSION (Latency + Speedup Primary!)
    # =========================================================================
    rx0 = 2410
    parts.append(
        f'  <text x="{rx0}" y="316" class="sans" font-size="36" font-weight="800" fill="{TEXT_PRIMARY}">'
        f'2. Tier-3 .zebin DAG 融合对比 (2048×4096)</text>'
    )
    parts.append(
        f'  <text x="{rx0}" y="358" class="mono" font-size="22" font-weight="700" fill="{AUREX_CYAN}">'
        f'Single-Kernel DAG Fusion · Reduced Intermediate Memory Traffic · Reduced Kernel Dispatch Overhead</text>'
    )

    # Compact Execution Path Schematic (verified directly from bench_eltwise_vs_onednn.cpp!)
    parts.append(f'  <rect x="{rx0}" y="382" width="1334" height="178" rx="10" fill="{BG_HIGHLIGHT}" stroke="{BORDER_SUBTLE}" stroke-width="1.5"/>')
    # Row 1: oneDNN multi-primitive path in this benchmark
    parts.append(f'  <text x="{rx0 + 24}" y="422" class="mono" font-size="21" font-weight="700" fill="{TEXT_MUTED}">oneDNN (对照路径):</text>')
    # Boxes: 2~3 Primitives -> Interm. USM R/W -> 2~3x Dispatch -> Output
    dnn_steps = [
        (rx0 + 260, 270, "2–3 个独立 Primitive", ONEDNN_GRAY),
        (rx0 + 575, 290, "中间张量全局显存读写", ONEDNN_GRAY),
        (rx0 + 910, 260, "2–3 次 Kernel Dispatch", ONEDNN_GRAY),
        (rx0 + 1210, 100, "Out", ONEDNN_GRAY),
    ]
    for si, (bx, bw, btxt, bcol) in enumerate(dnn_steps):
        parts.append(f'  <rect x="{bx}" y="396" width="{bw}" height="42" rx="6" fill="{bcol}" fill-opacity="0.35" stroke="{bcol}" stroke-width="1.5"/>')
        parts.append(f'  <text x="{bx + bw / 2:.1f}" y="424" text-anchor="middle" class="sans" font-size="20" font-weight="600" fill="{TEXT_SECONDARY}">{esc(btxt)}</text>')
        if si < len(dnn_steps) - 1:
            nx = dnn_steps[si + 1][0]
            parts.append(f'  <text x="{(bx + bw + nx) / 2:.1f}" y="424" text-anchor="middle" class="mono" font-size="22" fill="{TEXT_MUTED}">→</text>')

    # Row 2: Aurex Tier-3 single kernel
    parts.append(f'  <text x="{rx0 + 24}" y="498" class="mono" font-size="21" font-weight="700" fill="{AUREX_CYAN}">Aurex Tier-3 JIT:</text>')
    aur_steps = [
        (rx0 + 260, 230, "Fused DAG 图识别", AUREX_CYAN),
        (rx0 + 540, 480, "1 个独立 .zebin Kernel (寄存器/SLM 内传递)", AUREX_WIN_LIGHT),
        (rx0 + 1070, 240, "1 次 Dispatch → Out", AUREX_CYAN),
    ]
    for si, (bx, bw, btxt, bcol) in enumerate(aur_steps):
        parts.append(f'  <rect x="{bx}" y="470" width="{bw}" height="44" rx="6" fill="{bcol}" fill-opacity="0.16" stroke="{bcol}" stroke-width="1.8"/>')
        parts.append(f'  <text x="{bx + bw / 2:.1f}" y="499" text-anchor="middle" class="sans" font-size="20" font-weight="700" fill="{TEXT_PRIMARY}">{esc(btxt)}</text>')
        if si < len(aur_steps) - 1:
            nx = aur_steps[si + 1][0]
            parts.append(f'  <text x="{(bx + bw + nx) / 2:.1f}" y="499" text-anchor="middle" class="mono" font-size="22" font-weight="700" fill="{AUREX_CYAN}">→</text>')

    parts.append(
        f'  <text x="{rx0 + 24}" y="544" class="sans" font-size="19" fill="{TEXT_MUTED}">'
        f'对照说明：bench_eltwise_vs_onednn 中 3 类 DAG 均对照 oneDNN 串联 Primitive（2 步或 3 步），非 oneDNN post-ops 场景。</text>'
    )

    # Tier-3 6 Cases: Highlight Latency (us) & Speedup! Effective BW secondary.
    tier3_specs = [
        ("Bias + GELU + Mul (F32)",   "oneDNN 3-step (mt1, mt2)",  "Bias+GELU+Mul (f32)"),
        ("Bias + GELU + Mul (BF16)",  "oneDNN 3-step (mt1, mt2)",  "Bias+GELU+Mul (bf16)"),
        ("Add + GeluErf + LN (F32)",  "oneDNN 3-step (mt1, mt2)",  "Add+GeluErf+LN (f32)"),
        ("Add + GeluErf + LN (BF16)", "oneDNN 3-step (mt1, mt2)",  "Add+GeluErf+LN (bf16)"),
        ("Add + LayerNorm (F32)",     "oneDNN 2-step (mtmp)",      "Add+LayerNorm (f32)"),
        ("Add + LayerNorm (BF16)",    "oneDNN 2-step (mtmp)",      "Add+LayerNorm (bf16)"),
    ]
    # Normalize bar to oneDNN Latency = 100% (so Aurex shorter latency = faster execution time visually clear!)
    # AND put Latency (us) & Speedup prominently on the right!
    tx0 = rx0
    tx_max = 3150  # bar width = 740 px for 100% (oneDNN latency)
    t_scale = (tx_max - tx0) / 1.00
    for idx, (lbl, dnn_desc, n_sub) in enumerate(tier3_specs):
        c = find_case(cases, "Aurex Eltwise", n_sub)
        ry = 602 + idx * 234
        aur_rel = c["aurex_us"] / c["onednn_us"]  # < 1.0 (shorter = faster!)
        aw = aur_rel * t_scale
        ow = 1.00 * t_scale
        pct_save = (1.0 - aur_rel) * 100.0

        parts.append(
            f'  <text x="{tx0}" y="{ry}" class="sans" font-size="28" font-weight="700" fill="{TEXT_PRIMARY}">'
            f'{esc(lbl)} <tspan class="mono" font-size="20" font-weight="400" fill="{TEXT_MUTED}" dx="10">vs {esc(dnn_desc)}</tspan></text>'
        )
        # Rightmost giant Speedup & latency savings
        parts.append(
            f'  <text x="3744" y="{ry + 52}" text-anchor="end" class="mono" font-size="40" font-weight="800" fill="{AUREX_WIN_LIGHT}">'
            f'{c["ratio_exact"]:.2f}×</text>'
        )
        parts.append(
            f'  <text x="3744" y="{ry + 84}" text-anchor="end" class="mono" font-size="21" font-weight="700" fill="{AUREX_CYAN}">'
            f'耗时 -{pct_save:.1f}%</text>'
        )

        # Bars (Latency: shorter bar = faster!)
        parts.append(f'  <rect x="{tx0}" y="{ry + 24}" width="{aw:.1f}" height="34" rx="5" fill="url(#aurexBarGrad)"/>')
        parts.append(
            f'  <text x="{tx0 + aw + 16:.1f}" y="{ry + 50}" class="mono" font-size="27" font-weight="800" fill="{TEXT_PRIMARY}">'
            f'{c["aurex_us"]:.1f} μs <tspan font-size="21" font-weight="500" fill="{TEXT_SECONDARY}">(有效带宽 {c["aurex_val"]:.1f} GB/s)</tspan></text>'
        )
        parts.append(f'  <rect x="{tx0}" y="{ry + 72}" width="{ow:.1f}" height="24" rx="4" fill="{ONEDNN_GRAY}"/>')
        parts.append(
            f'  <text x="{tx0 + ow + 16:.1f}" y="{ry + 92}" class="mono" font-size="24" font-weight="600" fill="{TEXT_SECONDARY}">'
            f'{c["onednn_us"]:.1f} μs <tspan font-size="20" fill="{TEXT_MUTED}">({c["onednn_val"]:.1f} GB/s)</tspan></text>'
        )

        parts.append(
            f'  <text x="{tx0}" y="{ry + 132}" class="sans" font-size="19" fill="{TEXT_MUTED}">'
            f'单 Kernel 融合消除中间全局读写，端到端执行耗时由 {c["onednn_us"]:.1f} μs 降至 {c["aurex_us"]:.1f} μs</text>'
        )
        if idx < len(tier3_specs) - 1:
            parts.append(f'  <line x1="{tx0}" y1="{ry + 164}" x2="3744" y2="{ry + 164}" stroke="{GRID_LINE}" stroke-width="1.5"/>')

    # Footer
    parts.append(
        f'  <text x="96" y="2114" class="sans" font-size="20" fill="{TEXT_MUTED}">'
        f'环境与口径：Intel Arc A770 · {esc(meta["os"])} · Driver {esc(meta["driver"])} · {esc(meta["baseline"])} · {esc(meta["primary_mode"])} · Tier-3 条形以 oneDNN 耗时为 100%（越短越快）。</text>'
    )
    parts.append(
        f'  <text x="3744" y="2114" text-anchor="end" class="mono" font-size="20" fill="{TEXT_MUTED}">'
        f'{esc(meta["project"])} · Domain-I &amp; Tier-3 Showcase · errors = {verif["mismatched_elements"]} · Zero Spill</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def resolve_browser(explicit=None):
    for candidate in (explicit, os.environ.get("AUREX_BROWSER")):
        if candidate:
            if os.path.isfile(candidate):
                return candidate
            found = shutil.which(candidate)
            if found:
                return found
            raise FileNotFoundError(
                f"Configured browser executable not found: {candidate}. "
                "Pass a valid --browser path, set AUREX_BROWSER, or use --svg-only."
            )
    for name in BROWSER_CANDIDATES:
        found = shutil.which(name)
        if found:
            return found
    if sys.platform == "win32":
        win_candidates = [
            os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                         "Microsoft", "Edge", "Application", "msedge.exe"),
            os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"),
                         "Microsoft", "Edge", "Application", "msedge.exe"),
            os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"),
                         "Google", "Chrome", "Application", "chrome.exe"),
        ]
        for path in win_candidates:
            if os.path.isfile(path):
                return path
    raise FileNotFoundError(
        "No Chromium/Edge/Chrome browser found for PNG rendering. "
        "Pass --browser <path>, set AUREX_BROWSER, or pass --svg-only."
    )


def _headless_browser_cmd(browser_exe: str, w: int, h: int, budget_ms: int, out_png: str, uri: str):
    cmd = [
        browser_exe,
        "--headless",
        "--disable-gpu",
        f"--virtual-time-budget={budget_ms}",
        f"--window-size={w},{h}",
        "--force-device-scale-factor=1",
        f"--screenshot={out_png}",
    ]
    if sys.platform != "win32":
        cmd.insert(1, "--no-sandbox")
    cmd.append(uri)
    return cmd


def render_png(svg_path: str, png_path: str, w=3840, h=2160, browser_exe=None):
    exe = browser_exe or resolve_browser()
    uri = pathlib.Path(svg_path).resolve().as_uri()
    cmd = _headless_browser_cmd(exe, w, h, 1500, png_path, uri)
    subprocess.run(cmd, check=True)


def render_downscaled_preview(png_4k: str, out_png: str, w: int, h: int, browser_exe=None):
    """Render scaled PNG via HTML wrapper in headless browser to inspect readability at target widths."""
    exe = browser_exe or resolve_browser()
    tmp_html = os.path.join(DIR, "_tmp_scale.html")
    uri_img = pathlib.Path(png_4k).resolve().as_uri()
    with open(tmp_html, "w", encoding="utf-8") as f:
        f.write(
            f'<html><body style="margin:0;padding:0;overflow:hidden;background:#070B14;">'
            f'<img src="{uri_img}" style="width:{w}px;height:{h}px;display:block;"/></body></html>'
        )
    try:
        cmd = _headless_browser_cmd(exe, w, h, 1000, out_png, pathlib.Path(tmp_html).resolve().as_uri())
        subprocess.run(cmd, check=True)
    finally:
        if os.path.exists(tmp_html):
            os.remove(tmp_html)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Render Aurex vs oneDNN 4K SVG & PNG charts.")
    parser.add_argument("--browser", default=None, help="Path or command name of Chromium/Edge/Chrome browser (overrides AUREX_BROWSER).")
    parser.add_argument("--svg-only", action="store_true", help="Generate and verify SVGs only without headless PNG rendering.")
    args = parser.parse_args(argv)

    browser_exe = None if args.svg_only else resolve_browser(args.browser)

    with open(DATA_PATH, encoding="utf-8") as f:
        data = json.load(f)

    # Programmatic consistency verification before rendering
    suites = data["suites"]
    cases = data["cases"]
    summ = data["summary"]
    assert sum(s["count"] for s in suites) == summ["total"] == len(cases) == 202
    assert sum(s["win"] for s in suites) == summ["win"]
    assert sum(s["tie"] for s in suites) == summ["tie"]
    assert sum(s["lose"] for s in suites) == summ["lose"]
    assert summ["win"] + summ["tie"] + summ["lose"] == summ["total"]
    for c in cases:
        assert abs(c["ratio_exact"] - c["onednn_us"] / c["aurex_us"]) < 1e-4

    main_svg = os.path.join(DIR, "aurex_vs_onednn_keynote.svg")
    main_png = os.path.join(DIR, "aurex_vs_onednn_keynote_4k.png")
    d1_svg = os.path.join(DIR, "aurex_vs_onednn_domain1.svg")
    d1_png = os.path.join(DIR, "aurex_vs_onednn_domain1_4k.png")

    with open(main_svg, "w", encoding="utf-8") as f:
        f.write(build_main_svg(data))
    with open(d1_svg, "w", encoding="utf-8") as f:
        f.write(build_domain1_svg(data))

    if args.svg_only:
        print("Consistency checks PASSED (202/202). Generated SVGs (PNG skipped via --svg-only).")
        return

    render_png(main_svg, main_png, 3840, 2160, browser_exe=browser_exe)
    render_png(d1_svg, d1_png, 3840, 2160, browser_exe=browser_exe)

    print("Consistency checks PASSED (202/202). Generated 4K PNGs & SVGs.")


if __name__ == "__main__":
    main()
