#!/usr/bin/env python3
"""
Unified Multi-Language (zh-CN / en-US) 4K Benchmark SVG & PNG Renderer
for Aurex v0.2 vs Intel oneDNN 3.13.2 on Intel Arc A770 (Xe-HPG / DG2).

Usage:
  python render_benchmark.py --lang zh-CN
  python render_benchmark.py --lang en-US
  python render_benchmark.py --lang all [--verify-scales]
"""
import argparse
import html
import json
import math
import os
import re
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
from i18n_resources import LOCALES  # noqa: E402

DATA_PATH = os.path.join(DIR, "aurex_vs_onednn_202cases.json")
EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

# Restrained GPU Keynote Palette
BG_CANVAS = "#070B14"
BG_INSET = "#0A1120"
BG_HIGHLIGHT = "#0D1629"
BG_HERO_ROW = "#0F1B33"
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


def svg_header(width=3840, height=2160, lang="en-US"):
    font_sans = (
        '"Microsoft YaHei UI", "Segoe UI", system-ui, sans-serif'
        if lang == "zh-CN"
        else '"Segoe UI", "Inter", system-ui, -apple-system, sans-serif'
    )
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <defs>
    <style>
      .sans {{ font-family: {font_sans}; }}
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


def build_keynote_svg(data: dict, lang: str) -> str:
    loc = LOCALES[lang]
    lay = loc["layout"]
    txt = loc["keynote"]
    summ = data["summary"]
    suites = data["suites"]
    cases = data["cases"]
    sorted_cases = sorted(cases, key=lambda c: c["ratio_exact"])
    tie_cases = [c for c in sorted_cases if c["status"] == "TIE"]

    parts = [svg_header(3840, 2160, lang)]
    parts.append(f'  <rect x="0" y="0" width="3840" height="5" fill="{AUREX_CYAN}"/>')

    # =========================================================================
    # ZONE 1: TOP HERO RESULTS (reduced stacked-bar dominance, crisp hierarchy)
    # =========================================================================
    parts.append(
        f'  <text x="96" y="92" class="mono" font-size="22" font-weight="700" letter-spacing="2.4" fill="{AUREX_CYAN}">'
        f'{esc(txt["kicker"])}</text>'
    )
    parts.append(
        f'  <text x="96" y="172" class="sans" font-size="72" font-weight="800" fill="{TEXT_PRIMARY}">'
        f'Aurex <tspan fill="{AUREX_CYAN}">v0.2</tspan>'
        f'<tspan fill="{TEXT_MUTED}" font-weight="400"> vs </tspan>'
        f'<tspan fill="#E2E8F0">Intel oneDNN 3.13.2</tspan></text>'
    )
    parts.append(
        f'  <text x="96" y="226" class="sans" font-size="30" font-weight="600" fill="{TEXT_SECONDARY}">'
        f'{esc(txt["subtitle_main"])}'
        f'<tspan class="mono" font-size="23" fill="{TEXT_MUTED}" dx="24">{esc(txt["subtitle_env"])}</tspan></text>'
    )

    kpis = [
        (lay["kpi_x"][0], str(summ["total"]),        txt["kpi_labels"][0], TEXT_PRIMARY,     90),
        (lay["kpi_x"][1], f'{summ["geomean"]:.2f}×', txt["kpi_labels"][1], AUREX_CYAN,      110),
        (lay["kpi_x"][2], f'{summ["win_pct"]:.1f}%', txt["kpi_labels"][2], AUREX_WIN_LIGHT,  90),
        (lay["kpi_x"][3], f'{summ["lose"]}',         txt["kpi_labels"][3], AUREX_WIN_LIGHT, 110),
    ]
    for i, (kx, val, lbl, col, fsz) in enumerate(kpis):
        if i > 0:
            parts.append(f'  <line x1="{kx - 42}" y1="74" x2="{kx - 42}" y2="232" stroke="{BORDER_SUBTLE}" stroke-width="2"/>')
        parts.append(f'  <text x="{kx}" y="178" class="mono" font-size="{fsz}" font-weight="800" fill="{col}">{esc(val)}</text>')
        parts.append(f'  <text x="{kx}" y="226" class="sans" font-size="26" font-weight="700" fill="{TEXT_SECONDARY}">{esc(lbl)}</text>')

    # Slim proportional ratio bar (strictly proportional indicator, lower visual weight)
    bar_x, bar_y, bar_w, bar_h = 96, 276, 3648, 30
    win_w = bar_w * summ["win"] / summ["total"]
    tie_w = bar_w - win_w
    parts.append(f'  <rect x="{bar_x}" y="{bar_y}" width="{win_w:.1f}" height="{bar_h}" rx="5" fill="url(#aurexWinGrad)" fill-opacity="0.82"/>')
    parts.append(f'  <rect x="{bar_x + win_w:.1f}" y="{bar_y}" width="{tie_w:.1f}" height="{bar_h}" rx="5" fill="{TIE_BLUE}" fill-opacity="0.72"/>')
    parts.append(
        f'  <text x="{bar_x + 20}" y="{bar_y + 22}" class="sans" font-size="20" font-weight="800" fill="#042F2E">'
        f'{esc(txt["stack_win_lbl"].format(win=summ["win"]))}</text>'
    )
    parts.append(
        f'  <text x="{bar_x + win_w + tie_w / 2:.1f}" y="{bar_y + 22}" text-anchor="middle" class="sans" font-size="20" font-weight="800" fill="#082F49">'
        f'{esc(txt["stack_tie_lbl"].format(tie=summ["tie"]))}</text>'
    )

    thresh_markup = txt["thresh_line"].format(
        primary=TEXT_PRIMARY,
        win_col=AUREX_WIN_LIGHT,
        tie_col=TIE_BLUE,
        lose_col=LOSE_CORAL,
        win=summ["win"],
        tie=summ["tie"],
        lose=summ["lose"],
        ge1=summ["gt_or_eq_1_00x"],
        total=summ["total"],
        min_r=summ["min"],
    )
    parts.append(f'  <text x="96" y="346" class="sans" font-size="23" fill="{TEXT_SECONDARY}">{thresh_markup}</text>')
    parts.append(f'  <line x1="96" y1="382" x2="3744" y2="382" stroke="{BORDER_SUBTLE}" stroke-width="2"/>')

    # =========================================================================
    # ZONE 2 LEFT: GEMM PERFORMANCE HIGHLIGHTS
    # =========================================================================
    parts.append(
        f'  <text x="96" y="446" class="sans" font-size="38" font-weight="800" fill="{TEXT_PRIMARY}">'
        f'{esc(txt["gemm_title"])} <tspan font-size="22" font-weight="500" fill="{TEXT_MUTED}" dx="12">'
        f'{esc(txt["gemm_subtitle"])}</tspan></text>'
    )
    gx_name = lay["gemm_name_x"]
    gx_bar0 = lay["gemm_bar_x0"]
    gx_bar_max = lay["gemm_bar_xmax"]
    gx_tput = lay["gemm_tput_x"]
    gx_gain = lay["gemm_gain_x"]

    parts.append(f'  <text x="{gx_name}" y="492" class="sans" font-size="21" font-weight="700" fill="{TEXT_MUTED}">{txt["gemm_headers"][0]}</text>')
    parts.append(
        f'  <text x="{gx_bar0}" y="492" class="sans" font-size="21" font-weight="700" fill="{TEXT_MUTED}">'
        f'{txt["gemm_headers"][1].format(cyan=AUREX_CYAN, gray=ONEDNN_GRAY)}</text>'
    )
    parts.append(f'  <text x="{gx_tput}" y="492" class="sans" font-size="21" font-weight="700" fill="{TEXT_MUTED}">{txt["gemm_headers"][2]}</text>')
    parts.append(f'  <text x="{gx_gain}" y="492" text-anchor="end" class="sans" font-size="21" font-weight="700" fill="{TEXT_MUTED}">{txt["gemm_headers"][3]}</text>')

    scale_x = (gx_bar_max - gx_bar0) / 1.85
    for tick in (0.5, 1.0, 1.5):
        tx = gx_bar0 + tick * scale_x
        is_one = abs(tick - 1.0) < 1e-6
        dash = 'stroke-dasharray="7,5"' if is_one else ""
        parts.append(
            f'  <line x1="{tx:.1f}" y1="508" x2="{tx:.1f}" y2="1325" '
            f'stroke="{"#CBD5E1" if is_one else GRID_LINE}" stroke-width="{"2.2" if is_one else "1.2"}" {dash}/>'
        )
        parts.append(
            f'  <text x="{tx:.1f}" y="1354" text-anchor="middle" class="mono" font-size="21" '
            f'font-weight="{"700" if is_one else "500"}" fill="{"#F8FAFC" if is_one else TEXT_MUTED}">{tick:.2f}×</text>'
        )

    row_y0 = 518
    row_step = 81
    for idx, (label, s_sub, n_sub, unit, hi) in enumerate(txt["gemm_rows"]):
        c = find_case(cases, s_sub, n_sub)
        ry = row_y0 + idx * row_step
        ratio = c["ratio_exact"]
        is_win = c["status"] == "WIN"
        is_std_dense = idx < 2  # Highlight FP16 / BF16 standard dense 4096^3 breakthroughs prominently
        pct_diff = (ratio - 1.0) * 100.0
        sign = "+" if pct_diff >= 0 else ""

        if is_std_dense:
            parts.append(f'  <rect x="86" y="{ry - 6}" width="{gx_gain - 76}" height="68" rx="6" fill="{BG_HERO_ROW}"/>')
            parts.append(f'  <rect x="86" y="{ry - 6}" width="5" height="68" rx="2" fill="{AUREX_CYAN}"/>')
        elif hi:
            parts.append(f'  <rect x="86" y="{ry - 6}" width="{gx_gain - 76}" height="68" rx="6" fill="{BG_HIGHLIGHT}"/>')

        parts.append(
            f'  <text x="{gx_name + (12 if is_std_dense else 0)}" y="{ry + 36}" class="sans" font-size="26" '
            f'font-weight="{"800" if is_std_dense else ("700" if hi else "600")}" '
            f'fill="{"#FFFFFF" if hi else "#E2E8F0"}">{esc(label)}</text>'
        )

        aw = ratio * scale_x
        ow = 1.00 * scale_x
        bar_fill = "url(#aurexBarGrad)" if is_win else "#38BDF8"
        parts.append(
            f'  <rect x="{gx_bar0}" y="{ry + 10}" width="{aw:.1f}" height="24" rx="4" '
            f'fill="{bar_fill}" fill-opacity="{"1.0" if is_win else "0.78"}"/>'
        )
        parts.append(
            f'  <rect x="{gx_bar0}" y="{ry + 38}" width="{ow:.1f}" height="14" rx="3" fill="{ONEDNN_GRAY}"/>'
        )

        # Clean crisp vertical 1.00x tick alignment marker over the Aurex bar
        x_1_gemm = gx_bar0 + 1.00 * scale_x
        parts.append(f'  <line x1="{x_1_gemm:.1f}" y1="{ry + 9}" x2="{x_1_gemm:.1f}" y2="{ry + 53}" stroke="#F8FAFC" stroke-width="1.6" stroke-opacity="0.7"/>')

        parts.append(
            f'  <text x="{gx_tput}" y="{ry + 37}" class="mono" font-size="27" font-weight="700" fill="{TEXT_PRIMARY}">'
            f'{c["aurex_val"]:.2f} <tspan fill="{TEXT_MUTED}" font-weight="400">vs</tspan> '
            f'<tspan fill="{TEXT_SECONDARY}">{c["onednn_val"]:.2f}</tspan> '
            f'<tspan font-size="21" fill="{TEXT_MUTED}">{unit}</tspan></text>'
        )

        gain_col = AUREX_WIN_LIGHT if is_win else TIE_BLUE
        status_tag = "" if is_win else " TIE"
        parts.append(
            f'  <text x="{gx_gain}" y="{ry + 38}" text-anchor="end" class="mono" font-size="32" font-weight="800" fill="{gain_col}">'
            f'{sign}{pct_diff:.1f}%<tspan font-size="22" font-weight="700"> ({ratio:.2f}×{status_tag})</tspan></text>'
        )

    parts.append(f'  <line x1="2380" y1="416" x2="2380" y2="1362" stroke="{BORDER_SUBTLE}" stroke-width="2"/>')

    # =========================================================================
    # ZONE 2 RIGHT: 7 TEST SUITES (enlarged high-contrast aligned W / T / L)
    # =========================================================================
    sx_bar0 = lay["suite_bar_x0"]
    sx_bar_max = lay["suite_bar_xmax"]
    parts.append(
        f'  <text x="{sx_bar0}" y="446" class="sans" font-size="38" font-weight="800" fill="{TEXT_PRIMARY}">'
        f'{esc(txt["suites_title"])} <tspan font-size="22" font-weight="500" fill="{TEXT_MUTED}" dx="10">'
        f'{esc(txt["suites_subtitle"])}</tspan></text>'
    )

    suites_sorted = sorted(suites, key=lambda s: s["geomean"], reverse=True)
    s_scale = (sx_bar_max - sx_bar0) / 5.0
    x_1x = sx_bar0 + 1.0 * s_scale

    for tick in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0):
        tx = sx_bar0 + tick * s_scale
        is_one = abs(tick - 1.0) < 1e-6
        dash = 'stroke-dasharray="7,5"' if is_one else ""
        parts.append(
            f'  <line x1="{tx:.1f}" y1="505" x2="{tx:.1f}" y2="1325" '
            f'stroke="{"#CBD5E1" if is_one else GRID_LINE}" stroke-width="{"2.2" if is_one else "1.2"}" {dash}/>'
        )
        parts.append(
            f'  <text x="{tx:.1f}" y="1354" text-anchor="middle" class="mono" font-size="21" '
            f'font-weight="{"700" if is_one else "500"}" fill="{"#F8FAFC" if is_one else TEXT_MUTED}">{tick:.0f}×</text>'
        )
    parts.append(f'  <text x="{x_1x:.1f}" y="498" text-anchor="middle" class="sans" font-size="19" font-weight="700" fill="{TEXT_SECONDARY}">{esc(txt["suites_baseline_lbl"])}</text>')

    wx, tx_col, lx = lay["suite_wtl_x"]
    s_row_y0 = 546
    s_row_step = 112
    for idx, s in enumerate(suites_sorted):
        ry = s_row_y0 + idx * s_row_step
        title_s, sub_s, is_gemm = next(v for k, v in txt["suite_names"].items() if k in s["suite"])
        gemm_badge = f' <tspan class="mono" font-size="20" font-weight="700" fill="{AUREX_CYAN}">[GEMM]</tspan>' if is_gemm else ""
        parts.append(
            f'  <text x="{sx_bar0}" y="{ry}" class="sans" font-size="27" font-weight="700" fill="{TEXT_PRIMARY}">'
            f'{esc(title_s)}{gemm_badge}'
            f'<tspan class="sans" font-size="21" font-weight="500" fill="{TEXT_SECONDARY}" dx="12">{esc(sub_s)}</tspan></text>'
        )

        bx_end = sx_bar0 + s["geomean"] * s_scale
        gain_fill = "url(#aurexBarGrad)" if is_gemm else "url(#bwGrad)"
        parts.append(f'  <rect x="{sx_bar0}" y="{ry + 16}" width="{x_1x - sx_bar0:.1f}" height="34" rx="4" fill="{ONEDNN_GRAY}" fill-opacity="0.58"/>')
        parts.append(f'  <rect x="{x_1x:.1f}" y="{ry + 16}" width="{max(2.0, bx_end - x_1x):.1f}" height="34" rx="4" fill="{gain_fill}"/>')
        parts.append(f'  <line x1="{x_1x:.1f}" y1="{ry + 12}" x2="{x_1x:.1f}" y2="{ry + 54}" stroke="#F8FAFC" stroke-width="2.2"/>')

        parts.append(
            f'  <text x="{bx_end + 16:.1f}" y="{ry + 44}" class="mono halo" font-size="34" font-weight="800" fill="{AUREX_CYAN if is_gemm else AUREX_WIN_LIGHT}">'
            f'{s["geomean"]:.2f}×</text>'
        )
        # Enlarged high-contrast uniform W / T / L columns
        parts.append(f'  <text x="{wx}" y="{ry + 44}" text-anchor="end" class="mono" font-size="27" font-weight="800" fill="{AUREX_WIN_LIGHT}">{s["win"]:>2d}W</text>')
        parts.append(f'  <text x="{tx_col}" y="{ry + 44}" text-anchor="end" class="mono" font-size="27" font-weight="800" fill="{TIE_BLUE}">{s["tie"]:>2d}T</text>')
        parts.append(f'  <text x="{lx}" y="{ry + 44}" text-anchor="end" class="mono" font-size="27" font-weight="700" fill="{TEXT_SECONDARY}">{s["lose"]}L</text>')

    parts.append(f'  <line x1="96" y1="1386" x2="3744" y2="1386" stroke="{BORDER_SUBTLE}" stroke-width="2"/>')

    # =========================================================================
    # ZONE 3: BOTTOM FULL-WIDTH DISTRIBUTION + REFINED ZOOM-IN INSET
    # =========================================================================
    parts.append(
        f'  <text x="96" y="1450" class="sans" font-size="38" font-weight="800" fill="{TEXT_PRIMARY}">'
        f'{esc(txt["dist_title"])}</text>'
    )
    stats_txt = (
        f'Min <tspan fill="{TIE_BLUE}">{summ["min"]:.3f}×</tspan> · '
        f'P25 <tspan fill="{TEXT_PRIMARY}">{summ["p25"]:.2f}×</tspan> · '
        f'Median <tspan fill="{AUREX_CYAN}">{summ["median"]:.2f}×</tspan> · '
        f'Geomean <tspan fill="{AUREX_WIN_LIGHT}">{summ["geomean"]:.2f}×</tspan> · '
        f'P90 <tspan fill="{TEXT_PRIMARY}">{summ["p90"]:.2f}×</tspan> · '
        f'Max <tspan fill="{AUREX_WIN_LIGHT}">{summ["max"]:.2f}×</tspan>'
    )
    parts.append(f'  <text x="3744" y="1450" text-anchor="end" class="mono" font-size="30" font-weight="800" fill="{TEXT_SECONDARY}">{stats_txt}</text>')

    px0, px1 = 185, 3720
    py_top, py_bot = 1496, 1986
    y_min, y_max = 0.80, 235.0
    lmin, lmax = math.log10(y_min), math.log10(y_max)

    def y_pos(val: float) -> float:
        return py_bot - (math.log10(val) - lmin) / (lmax - lmin) * (py_bot - py_top)

    # Shaded TIE band [0.97, 1.03]
    y_097, y_103 = y_pos(0.97), y_pos(1.03)
    parts.append(f'  <rect x="{px0}" y="{y_103:.1f}" width="{px1 - px0}" height="{y_097 - y_103:.1f}" fill="{TIE_BLUE}" fill-opacity="0.14"/>')

    for yt, ylbl in ((1.0, "1.0×"), (2.0, "2×"), (5.0, "5×"), (15.0, "15×"), (50.0, "50×"), (170.0, "170×")):
        yy = y_pos(yt)
        is_one = abs(yt - 1.0) < 1e-6
        dash = 'stroke-dasharray="8,6"' if is_one else ""
        parts.append(
            f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" '
            f'stroke="{"#F8FAFC" if is_one else GRID_LINE}" stroke-width="{"2.2" if is_one else "1.2"}" {dash}/>'
        )
        parts.append(
            f'  <text x="{px0 - 16}" y="{yy + 8:.1f}" text-anchor="end" class="mono" font-size="24" '
            f'font-weight="{"800" if is_one else "600"}" fill="{"#F8FAFC" if is_one else TEXT_SECONDARY}">{ylbl}</text>'
        )

    n_cases = len(sorted_cases)
    zoom_cases = [(i, c) for i, c in enumerate(sorted_cases) if c["ratio_exact"] <= 2.00]
    zoom_last_idx = zoom_cases[-1][0]
    zx_end = px0 + (zoom_last_idx + 1.0) / n_cases * (px1 - px0)
    zy_top, zy_bot = y_pos(2.00), y_pos(0.95)

    # Highlighted exact zoom source region box on main plot
    parts.append(
        f'  <rect x="{px0}" y="{zy_top:.1f}" width="{zx_end - px0:.1f}" height="{zy_bot - zy_top:.1f}" '
        f'fill="{AUREX_CYAN}" fill-opacity="0.06" stroke="{AUREX_CYAN}" stroke-width="2.2" stroke-dasharray="7,5" stroke-opacity="0.85"/>'
    )

    y_base = y_pos(1.0)
    for i, c in enumerate(sorted_cases):
        cx = px0 + (i + 0.5) / n_cases * (px1 - px0)
        cy = y_pos(c["ratio_exact"])
        col = TIE_BLUE if c["status"] == "TIE" else (AUREX_WIN_LIGHT if c["ratio_exact"] >= 2.0 else AUREX_CYAN)
        parts.append(f'  <line x1="{cx:.1f}" y1="{y_base:.1f}" x2="{cx:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="4" stroke-opacity="0.48"/>')
        parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.3" fill="{col}"/>')

    max_case = sorted_cases[-1]
    parts.append(
        f'  <text x="{px1 - 74}" y="{y_pos(max_case["ratio_exact"]) + 9:.1f}" text-anchor="end" class="mono halo" font-size="25" font-weight="800" fill="{AUREX_WIN_LIGHT}">'
        f'{esc(txt["max_callout"].format(val=max_case["ratio_exact"], name=max_case["name"]))}</text>'
    )

    # Linear Zoom-In Inset cleanly mapped from [1 .. nz] & [0.95x .. 2.00x]
    ix0, iy0, iw, ih = 320, 1492, lay["inset_w"], 330
    ix_plot0, ix_plot1 = ix0 + 122, ix0 + iw - 36
    iy_plot0, iy_plot1 = iy0 + 56, iy0 + ih - 46

    parts.append(f'  <line x1="{px0}" y1="{zy_top:.1f}" x2="{ix0}" y2="{iy0 + ih}" stroke="{AUREX_CYAN}" stroke-width="2.0" stroke-dasharray="6,5" stroke-opacity="0.72"/>')
    parts.append(f'  <line x1="{zx_end:.1f}" y1="{zy_top:.1f}" x2="{ix0 + iw}" y2="{iy0 + ih}" stroke="{AUREX_CYAN}" stroke-width="2.0" stroke-dasharray="6,5" stroke-opacity="0.72"/>')

    parts.append(f'  <rect x="{ix0}" y="{iy0}" width="{iw}" height="{ih}" rx="10" fill="{BG_INSET}" stroke="{AUREX_CYAN}" stroke-width="2.2" stroke-opacity="0.78"/>')
    nz = len(zoom_cases)
    parts.append(
        f'  <text x="{ix0 + 24}" y="{iy0 + 36}" class="sans" font-size="24" font-weight="700" fill="{TEXT_PRIMARY}">'
        f'{esc(txt["inset_title"].format(nz=nz))}</text>'
    )
    parts.append(
        f'  <text x="{ix0 + iw - 24}" y="{iy0 + 36}" text-anchor="end" class="mono" font-size="22" font-weight="700" fill="{TIE_BLUE}">'
        f'{esc(txt["inset_tie"].format(ntie=len(tie_cases)))}</text>'
    )

    iy_min, iy_max = 0.95, 2.00

    def iy_pos(val: float) -> float:
        return iy_plot1 - (val - iy_min) / (iy_max - iy_min) * (iy_plot1 - iy_plot0)

    iy_097, iy_103 = iy_pos(0.97), iy_pos(1.03)
    parts.append(f'  <rect x="{ix_plot0}" y="{iy_103:.1f}" width="{ix_plot1 - ix_plot0}" height="{iy_097 - iy_103:.1f}" fill="{TIE_BLUE}" fill-opacity="0.16"/>')

    for yt, ylbl, col, is_emph, dy in (
        (0.95, "0.95×", TEXT_SECONDARY, False, 15),
        (1.00, "1.00×", "#F8FAFC",      True,  -1),
        (1.18, "1.18×", AUREX_CYAN,     True,   7),
        (1.50, "1.50×", TEXT_SECONDARY, False,  7),
        (2.00, "2.00×", TEXT_SECONDARY, False,  7),
    ):
        yy = iy_pos(yt)
        dash = 'stroke-dasharray="7,5"' if is_emph else ""
        parts.append(
            f'  <line x1="{ix_plot0}" y1="{yy:.1f}" x2="{ix_plot1}" y2="{yy:.1f}" '
            f'stroke="{col if is_emph else GRID_LINE}" stroke-width="{"2.0" if is_emph else "1"}" '
            f'stroke-opacity="{"0.88" if is_emph else "1.0"}" {dash}/>'
        )
        parts.append(
            f'  <text x="{ix_plot0 - 12}" y="{yy + dy:.1f}" text-anchor="end" class="mono" font-size="21" '
            f'font-weight="{"700" if is_emph else "500"}" fill="{col}">{ylbl}</text>'
        )

    iy_base = iy_pos(1.00)
    for pos_i, (orig_idx, c) in enumerate(zoom_cases):
        assert pos_i == orig_idx, "Sorted zoom-in index mismatch"
        cx = ix_plot0 + (pos_i + 0.5) / nz * (ix_plot1 - ix_plot0)
        cy = iy_pos(c["ratio_exact"])
        col = TIE_BLUE if c["status"] == "TIE" else AUREX_CYAN
        parts.append(f'  <line x1="{cx:.1f}" y1="{iy_base:.1f}" x2="{cx:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="3.2" stroke-opacity="0.48"/>')
        parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.0" fill="{col}"/>')

    med_ix = ix_plot0 + (101.0 / nz) * (ix_plot1 - ix_plot0)
    parts.append(f'  <circle cx="{med_ix:.1f}" cy="{iy_pos(summ["median"]):.1f}" r="8.5" fill="none" stroke="#F8FAFC" stroke-width="2.6"/>')
    parts.append(
        f'  <text x="{ix_plot0 + 210}" y="{iy_pos(summ["median"]) - 18:.1f}" class="mono halo-inset" font-size="23" font-weight="800" fill="{AUREX_CYAN}">'
        f'{esc(txt["inset_median"].format(med=summ["median"]))}</text>'
    )

    for xt in (1, 40, 80, 120, nz):
        tx = ix_plot0 + (xt - 0.5) / nz * (ix_plot1 - ix_plot0)
        parts.append(f'  <text x="{tx:.1f}" y="{iy_plot1 + 28}" text-anchor="middle" class="mono" font-size="20" fill="{TEXT_SECONDARY}">#{xt}</text>')

    for xt in (1, 50, 100, 150, n_cases):
        tx = px0 + (xt - 0.5) / n_cases * (px1 - px0)
        parts.append(f'  <text x="{tx:.1f}" y="{py_bot + 30}" text-anchor="middle" class="mono" font-size="22" font-weight="600" fill="{TEXT_SECONDARY}">#{xt}</text>')
    parts.append(f'  <text x="{(px0 + px1) / 2:.1f}" y="{py_bot + 66}" text-anchor="middle" class="sans" font-size="24" font-weight="600" fill="{TEXT_SECONDARY}">{esc(txt["dist_xaxis"].format(n=n_cases))}</text>')

    parts.append(f'  <text x="96" y="2114" class="sans" font-size="20" fill="{TEXT_MUTED}">{esc(txt["footer_left"])}</text>')
    parts.append(f'  <text x="3744" y="2114" text-anchor="end" class="mono" font-size="20" fill="{TEXT_MUTED}">{esc(txt["footer_right"])}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_domain1_svg(data: dict, lang: str) -> str:
    loc = LOCALES[lang]
    lay = loc["layout"]
    txt = loc["domain1"]
    cases = data["cases"]

    parts = [svg_header(3840, 2160, lang)]
    parts.append(f'  <rect x="0" y="0" width="3840" height="5" fill="{AUREX_WIN_LIGHT}"/>')

    # Header
    parts.append(
        f'  <text x="96" y="92" class="mono" font-size="22" font-weight="700" letter-spacing="2.4" fill="{AUREX_WIN_LIGHT}">'
        f'{esc(txt["kicker"])}</text>'
    )
    parts.append(
        f'  <text x="96" y="168" class="sans" font-size="60" font-weight="800" fill="{TEXT_PRIMARY}">'
        f'{esc(txt["title_prefix"])}<tspan fill="{AUREX_WIN_LIGHT}">{esc(txt["title_accent"])}</tspan>'
        f'<tspan fill="{TEXT_MUTED}" font-weight="400">{esc(txt["title_vs"])}</tspan>'
        f'<tspan fill="#E2E8F0">{esc(txt["title_suffix"])}</tspan></text>'
    )
    sub_markup = txt["subtitle"].format(amber=AMBER_ROOF, teal=TEAL_ROOF, sec=TEXT_SECONDARY)
    parts.append(f'  <text x="96" y="220" class="sans" font-size="26" fill="{TEXT_SECONDARY}">{sub_markup}</text>')
    parts.append(f'  <line x1="96" y1="256" x2="3744" y2="256" stroke="{BORDER_SUBTLE}" stroke-width="2"/>')

    # =========================================================================
    # LEFT TOP (1A): VRAM STREAMING / LARGE WORKING SETS (0..500 GB/s)
    # =========================================================================
    parts.append(f'  <text x="96" y="316" class="sans" font-size="33" font-weight="800" fill="{TEXT_PRIMARY}">{esc(txt["sec1a_title"])}</text>')
    parts.append(f'  <rect x="1910" y="294" width="22" height="16" rx="3" fill="{AUREX_CYAN}"/>')
    parts.append(f'  <text x="1942" y="310" class="sans" font-size="22" font-weight="700" fill="{TEXT_PRIMARY}">Aurex</text>')
    parts.append(f'  <rect x="2050" y="294" width="22" height="16" rx="3" fill="{ONEDNN_GRAY}"/>')
    parts.append(f'  <text x="2082" y="310" class="sans" font-size="22" fill="{TEXT_SECONDARY}">oneDNN 3.13.2</text>')

    bx0 = lay["vram_bar_x0"]
    bx_max = lay["vram_bar_xmax"]
    vx_col = lay["vram_val_x"]
    gx_col = lay["vram_gain_x"]

    v_scale = (bx_max - bx0) / 500.0
    for tick in (0, 100, 200, 300, 400, 500):
        tx = bx0 + tick * v_scale
        parts.append(f'  <line x1="{tx:.1f}" y1="352" x2="{tx:.1f}" y2="1036" stroke="{GRID_LINE}" stroke-width="1.2"/>')
        parts.append(f'  <text x="{tx:.1f}" y="1068" text-anchor="middle" class="mono" font-size="21" fill="{TEXT_SECONDARY}">{tick}</text>')

    rx_read = bx0 + 403.1 * v_scale
    rx_write = bx0 + 464.6 * v_scale
    parts.append(f'  <line x1="{rx_read:.1f}" y1="352" x2="{rx_read:.1f}" y2="1036" stroke="{AMBER_ROOF}" stroke-width="2.2" stroke-dasharray="7,5"/>')
    parts.append(f'  <line x1="{rx_write:.1f}" y1="352" x2="{rx_write:.1f}" y2="1036" stroke="{TEAL_ROOF}" stroke-width="2.2" stroke-dasharray="7,5"/>')
    parts.append(f'  <text x="{rx_read - 8:.1f}" y="346" text-anchor="end" class="mono" font-size="20" font-weight="700" fill="{AMBER_ROOF}">{esc(txt["read_ref_lbl"])}</text>')
    parts.append(f'  <text x="{rx_write + 8:.1f}" y="346" class="mono" font-size="20" font-weight="700" fill="{TEAL_ROOF}">{esc(txt["write_ref_lbl"])}</text>')

    vy0, v_step = 374, 110
    for idx, (lbl, ws_str, s_sub, n_sub) in enumerate(txt["vram_rows"]):
        c = find_case(cases, s_sub, n_sub)
        ry = vy0 + idx * v_step
        aw = c["aurex_val"] * v_scale
        ow = c["onednn_val"] * v_scale
        parts.append(f'  <text x="96" y="{ry + 30}" class="sans" font-size="25" font-weight="700" fill="{TEXT_PRIMARY}">{esc(lbl)}</text>')
        parts.append(f'  <text x="96" y="{ry + 57}" class="mono" font-size="21" fill="{TEXT_MUTED}">{esc(txt["ws_prefix"])}: {esc(ws_str)}</text>')

        parts.append(f'  <rect x="{bx0}" y="{ry + 10}" width="{aw:.1f}" height="24" rx="4" fill="url(#bwGrad)"/>')
        parts.append(f'  <rect x="{bx0}" y="{ry + 39}" width="{ow:.1f}" height="14" rx="3" fill="{ONEDNN_GRAY}"/>')

        parts.append(
            f'  <text x="{vx_col}" y="{ry + 33}" class="mono" font-size="26" font-weight="700" fill="{TEXT_PRIMARY}">'
            f'{c["aurex_val"]:.1f} <tspan fill="{TEXT_MUTED}" font-weight="400">vs</tspan> '
            f'<tspan fill="{TEXT_SECONDARY}">{c["onednn_val"]:.1f}</tspan> GB/s</text>'
        )
        st_col = AUREX_WIN_LIGHT if c["status"] == "WIN" else TIE_BLUE
        parts.append(
            f'  <text x="{gx_col}" y="{ry + 34}" text-anchor="end" class="mono" font-size="28" font-weight="800" fill="{st_col}">'
            f'{c["ratio_exact"]:.2f}× [{c["status"]}]</text>'
        )

    parts.append(f'  <text x="96" y="1104" class="sans" font-size="20" fill="{TEXT_MUTED}">{esc(txt["vram_note"])}</text>')
    parts.append(f'  <line x1="96" y1="1132" x2="2330" y2="1132" stroke="{BORDER_SUBTLE}" stroke-width="2"/>')

    # =========================================================================
    # LEFT BOTTOM (1B): SMALL WORKING SETS / CACHE-ASSISTED (0..1250 GB/s)
    # =========================================================================
    parts.append(f'  <text x="96" y="1186" class="sans" font-size="33" font-weight="800" fill="{TEXT_PRIMARY}">{esc(txt["sec1b_title"])}</text>')
    c_scale = (bx_max - bx0) / 1250.0
    for tick in (0, 250, 500, 750, 1000, 1250):
        tx = bx0 + tick * c_scale
        parts.append(f'  <line x1="{tx:.1f}" y1="1220" x2="{tx:.1f}" y2="1788" stroke="{GRID_LINE}" stroke-width="1.2"/>')
        parts.append(f'  <text x="{tx:.1f}" y="1820" text-anchor="middle" class="mono" font-size="21" fill="{TEXT_SECONDARY}">{tick}</text>')

    cy0, c_step = 1244, 108
    for idx, (lbl, ws_str, s_sub, n_sub) in enumerate(txt["cache_rows"]):
        c = find_case(cases, s_sub, n_sub)
        ry = cy0 + idx * c_step
        aw = c["aurex_val"] * c_scale
        ow = max(4.0, c["onednn_val"] * c_scale)
        parts.append(f'  <text x="96" y="{ry + 30}" class="sans" font-size="25" font-weight="700" fill="{TEXT_PRIMARY}">{esc(lbl)}</text>')
        parts.append(f'  <text x="96" y="{ry + 57}" class="mono" font-size="21" fill="{TEXT_MUTED}">{esc(txt["ws_prefix"])}: {esc(ws_str)}</text>')

        parts.append(f'  <rect x="{bx0}" y="{ry + 10}" width="{aw:.1f}" height="24" rx="4" fill="url(#aurexBarGrad)"/>')
        parts.append(f'  <rect x="{bx0}" y="{ry + 39}" width="{ow:.1f}" height="14" rx="3" fill="{ONEDNN_GRAY}"/>')

        parts.append(
            f'  <text x="{vx_col}" y="{ry + 33}" class="mono" font-size="26" font-weight="700" fill="{TEXT_PRIMARY}">'
            f'{c["aurex_val"]:.1f} <tspan fill="{TEXT_MUTED}" font-weight="400">vs</tspan> '
            f'<tspan fill="{TEXT_SECONDARY}">{c["onednn_val"]:.1f}</tspan> GB/s</text>'
        )
        parts.append(
            f'  <text x="{gx_col}" y="{ry + 34}" text-anchor="end" class="mono" font-size="28" font-weight="800" fill="{AUREX_WIN_LIGHT}">'
            f'{c["ratio_exact"]:.2f}× [{c["status"]}]</text>'
        )

    # Concise bottom technical note box
    sm16 = find_case(cases, "Aurex FP16 Line", "32x32768 (vocab)")
    parts.append(f'  <rect x="96" y="1852" width="2232" height="142" rx="8" fill="{BG_HIGHLIGHT}" stroke="{BORDER_SUBTLE}" stroke-width="1.5"/>')
    parts.append(f'  <text x="122" y="1892" class="sans" font-size="23" font-weight="700" fill="{TEXT_SECONDARY}">{esc(txt["notes_title"])}</text>')
    parts.append(f'  <text x="122" y="1932" class="sans" font-size="21" fill="{TEXT_MUTED}">{esc(txt["notes_line1"])}</text>')
    line2_markup = txt["notes_line2"].format(
        cyan=AUREX_CYAN, win=AUREX_WIN_LIGHT,
        aval=sm16["aurex_val"], oval=sm16["onednn_val"], ratio=sm16["ratio_exact"]
    )
    parts.append(f'  <text x="122" y="1968" class="sans" font-size="21" fill="{TEXT_MUTED}">{line2_markup}</text>')

    parts.append(f'  <line x1="2368" y1="292" x2="2368" y2="2005" stroke="{BORDER_SUBTLE}" stroke-width="2"/>')

    # =========================================================================
    # RIGHT COLUMN: TIER-3 .ZEBIN DAG FUSION + CONCISE FLOW SCHEMATIC
    # =========================================================================
    rx0 = lay["t3_bar_x0"]
    parts.append(f'  <text x="{rx0}" y="316" class="sans" font-size="35" font-weight="800" fill="{TEXT_PRIMARY}">{esc(txt["sec2_title"])}</text>')
    parts.append(f'  <text x="{rx0}" y="356" class="mono" font-size="21" font-weight="700" fill="{AUREX_CYAN}">{esc(txt["sec2_pillars"])}</text>')

    # Simplified, ultra-clean execution path comparison schematic
    parts.append(f'  <rect x="{rx0}" y="382" width="1334" height="172" rx="10" fill="{BG_HIGHLIGHT}" stroke="{BORDER_SUBTLE}" stroke-width="1.5"/>')
    parts.append(f'  <text x="{rx0 + 22}" y="422" class="mono" font-size="21" font-weight="700" fill="{TEXT_MUTED}">{esc(txt["dag_dnn_lbl"])}</text>')

    cx_cur = rx0 + 235
    for si, (btxt, bw) in enumerate(zip(txt["dag_dnn_steps"], lay["dag_col_widths"])):
        parts.append(f'  <rect x="{cx_cur}" y="395" width="{bw}" height="42" rx="6" fill="{ONEDNN_GRAY}" fill-opacity="0.34" stroke="{ONEDNN_GRAY}" stroke-width="1.5"/>')
        parts.append(f'  <text x="{cx_cur + bw / 2:.1f}" y="422" text-anchor="middle" class="sans" font-size="20" font-weight="600" fill="{TEXT_SECONDARY}">{esc(btxt)}</text>')
        if si < len(txt["dag_dnn_steps"]) - 1:
            parts.append(f'  <text x="{cx_cur + bw + 18:.1f}" y="423" text-anchor="middle" class="mono" font-size="22" fill="{TEXT_MUTED}">→</text>')
        cx_cur += bw + 36

    parts.append(f'  <text x="{rx0 + 22}" y="494" class="mono" font-size="21" font-weight="700" fill="{AUREX_CYAN}">{esc(txt["dag_aur_lbl"])}</text>')
    cx_cur = rx0 + 235
    for si, (btxt, bw) in enumerate(zip(txt["dag_aur_steps"], lay["dag_aur_widths"])):
        col = AUREX_WIN_LIGHT if si == 1 else AUREX_CYAN
        parts.append(f'  <rect x="{cx_cur}" y="466" width="{bw}" height="44" rx="6" fill="{col}" fill-opacity="0.16" stroke="{col}" stroke-width="1.8"/>')
        parts.append(f'  <text x="{cx_cur + bw / 2:.1f}" y="494" text-anchor="middle" class="sans" font-size="20" font-weight="700" fill="{TEXT_PRIMARY}">{esc(btxt)}</text>')
        if si < len(txt["dag_aur_steps"]) - 1:
            parts.append(f'  <text x="{cx_cur + bw + 24:.1f}" y="495" text-anchor="middle" class="mono" font-size="22" font-weight="700" fill="{AUREX_CYAN}">→</text>')
        cx_cur += bw + 48

    parts.append(f'  <text x="{rx0 + 22}" y="538" class="sans" font-size="19" fill="{TEXT_MUTED}">{esc(txt["dag_note"])}</text>')

    # Tier-3 6 Cases: Primary focus on Latency (us) & Speedup!
    tx0 = rx0
    tx_max = lay["t3_bar_xmax"]
    t_scale = (tx_max - tx0) / 1.00
    for idx, (lbl, dnn_desc, n_sub) in enumerate(txt["t3_rows"]):
        c = find_case(cases, "Aurex Eltwise", n_sub)
        ry = 598 + idx * 234
        aur_rel = c["aurex_us"] / c["onednn_us"]
        aw = aur_rel * t_scale
        ow = 1.00 * t_scale
        pct_save = (1.0 - aur_rel) * 100.0

        parts.append(
            f'  <text x="{tx0}" y="{ry}" class="sans" font-size="28" font-weight="700" fill="{TEXT_PRIMARY}">'
            f'{esc(lbl)} <tspan class="mono" font-size="20" font-weight="400" fill="{TEXT_MUTED}" dx="10">vs {esc(dnn_desc)}</tspan></text>'
        )
        parts.append(
            f'  <text x="3744" y="{ry + 52}" text-anchor="end" class="mono" font-size="40" font-weight="800" fill="{AUREX_WIN_LIGHT}">'
            f'{c["ratio_exact"]:.2f}×</text>'
        )
        parts.append(
            f'  <text x="3744" y="{ry + 84}" text-anchor="end" class="mono" font-size="22" font-weight="700" fill="{AUREX_CYAN}">'
            f'{esc(txt["t3_gain_sub"].format(pct=pct_save))}</text>'
        )

        parts.append(f'  <rect x="{tx0}" y="{ry + 24}" width="{aw:.1f}" height="34" rx="5" fill="url(#aurexBarGrad)"/>')
        ebw_markup = txt["t3_ebw_tpl"].format(us=c["aurex_us"], bw=c["aurex_val"], sec=TEXT_SECONDARY)
        parts.append(f'  <text x="{tx0 + aw + 16:.1f}" y="{ry + 50}" class="mono" font-size="27" font-weight="800" fill="{TEXT_PRIMARY}">{ebw_markup}</text>')

        parts.append(f'  <rect x="{tx0}" y="{ry + 72}" width="{ow:.1f}" height="24" rx="4" fill="{ONEDNN_GRAY}"/>')
        dnn_markup = txt["t3_dnn_tpl"].format(us=c["onednn_us"], bw=c["onednn_val"], muted=TEXT_MUTED)
        parts.append(f'  <text x="{tx0 + ow + 16:.1f}" y="{ry + 92}" class="mono" font-size="24" font-weight="600" fill="{TEXT_SECONDARY}">{dnn_markup}</text>')

        parts.append(
            f'  <text x="{tx0}" y="{ry + 132}" class="sans" font-size="20" fill="{TEXT_MUTED}">'
            f'{esc(txt["t3_row_desc"].format(d_us=c["onednn_us"], a_us=c["aurex_us"]))}</text>'
        )
        if idx < len(txt["t3_rows"]) - 1:
            parts.append(f'  <line x1="{tx0}" y1="{ry + 164}" x2="3744" y2="{ry + 164}" stroke="{GRID_LINE}" stroke-width="1.5"/>')

    parts.append(f'  <text x="96" y="2114" class="sans" font-size="20" fill="{TEXT_MUTED}">{esc(txt["footer_left"])}</text>')
    parts.append(f'  <text x="3744" y="2114" text-anchor="end" class="mono" font-size="20" fill="{TEXT_MUTED}">{esc(txt["footer_right"])}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def verify_consistency(data: dict, svg_text: str, lang: str):
    # Strictly validate SVG XML well-formedness first
    ET.fromstring(svg_text)

    suites = data["suites"]
    cases = data["cases"]
    summ = data["summary"]
    assert sum(s["count"] for s in suites) == summ["total"] == len(cases) == 202
    assert sum(s["win"] for s in suites) == summ["win"] == 171
    assert sum(s["tie"] for s in suites) == summ["tie"] == 31
    assert sum(s["lose"] for s in suites) == summ["lose"] == 0
    for c in cases:
        assert abs(c["ratio_exact"] - c["onednn_us"] / c["aurex_us"]) < 1e-4

    # Check en-US has zero leaked CJK characters!
    if lang == "en-US":
        cjk = re.findall(r"[\u4e00-\u9fff]", svg_text)
        assert not cjk, f"CJK characters leaked into en-US SVG: {''.join(set(cjk))}"


def render_png(svg_path: str, png_path: str, w=3840, h=2160):
    uri = "file:///" + svg_path.replace("\\", "/")
    cmd = [
        EDGE_EXE,
        "--headless",
        "--disable-gpu",
        "--virtual-time-budget=1500",
        f"--window-size={w},{h}",
        "--force-device-scale-factor=1",
        f"--screenshot={png_path}",
        uri,
    ]
    subprocess.run(cmd, check=True)
    with open(png_path, "rb") as f:
        hdr = f.read(24)
        pw, ph = struct.unpack(">II", hdr[16:24])
    assert (pw, ph) == (w, h), f"Expected {w}x{h}, got {pw}x{ph}"


def render_scaled_preview(png_4k: str, out_png: str, w: int, h: int):
    tmp_html = os.path.join(DIR, "_tmp_scale.html")
    uri_img = "file:///" + png_4k.replace("\\", "/")
    with open(tmp_html, "w", encoding="utf-8") as f:
        f.write(
            f'<html><body style="margin:0;padding:0;overflow:hidden;background:#070B14;">'
            f'<img src="{uri_img}" style="width:{w}px;height:{h}px;display:block;"/></body></html>'
        )
    subprocess.run(
        [
            EDGE_EXE,
            "--headless",
            "--disable-gpu",
            "--virtual-time-budget=1000",
            f"--window-size={w},{h}",
            "--force-device-scale-factor=1",
            f"--screenshot={out_png}",
            "file:///" + tmp_html.replace("\\", "/"),
        ],
        check=True,
    )
    os.remove(tmp_html)


def main():
    parser = argparse.ArgumentParser(description="Render Aurex vs oneDNN 4K SVG & PNG charts.")
    parser.add_argument("--lang", choices=["zh-CN", "en-US", "all"], default="all")
    parser.add_argument("--verify-scales", action="store_true", help="Also emit 1080p/720p/768w inspection PNGs.")
    args = parser.parse_args()

    with open(DATA_PATH, encoding="utf-8") as f:
        data = json.load(f)

    langs = ["zh-CN", "en-US"] if args.lang == "all" else [args.lang]
    for lang in langs:
        k_svg = os.path.join(DIR, f"aurex_vs_onednn_keynote_{lang}.svg")
        k_png = os.path.join(DIR, f"aurex_vs_onednn_keynote_{lang}.png")
        d_svg = os.path.join(DIR, f"aurex_vs_onednn_domain1_{lang}.svg")
        d_png = os.path.join(DIR, f"aurex_vs_onednn_domain1_{lang}.png")

        k_text = build_keynote_svg(data, lang)
        d_text = build_domain1_svg(data, lang)
        verify_consistency(data, k_text, lang)
        verify_consistency(data, d_text, lang)

        with open(k_svg, "w", encoding="utf-8") as f:
            f.write(k_text)
        with open(d_svg, "w", encoding="utf-8") as f:
            f.write(d_text)

        render_png(k_svg, k_png, 3840, 2160)
        render_png(d_svg, d_png, 3840, 2160)
        print(f"[{lang}] Consistency PASSED | Generated 4K PNG+SVG: keynote & domain1")

        if args.verify_scales:
            for tag, w, h in (("1080p", 1920, 1080), ("720p", 1280, 720), ("768w", 768, 432)):
                render_scaled_preview(k_png, os.path.join(DIR, f"_chk_keynote_{lang}_{tag}.png"), w, h)
                render_scaled_preview(d_png, os.path.join(DIR, f"_chk_domain1_{lang}_{tag}.png"), w, h)


if __name__ == "__main__":
    main()
