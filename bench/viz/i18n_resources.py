"""
Internationalized text resources and locale-specific layout parameters
for Aurex v0.2 vs Intel oneDNN 3.13.2 audited 4K keynote & Domain-I visualizations.
Primary dataset: Mode A (Serialized Latency), backed by Mode B (Batched) and Mode C (GPU Timestamp).
"""

LOCALES = {
    "zh-CN": {
        "lang_attr": "zh-CN",
        "layout": {
            "kpi_x": [2150, 2480, 2940, 3390],
            "gemm_name_x": 96,
            "gemm_bar_x0": 640,
            "gemm_bar_xmax": 1490,
            "gemm_tput_x": 1535,
            "gemm_gain_x": 2335,
            "suite_bar_x0": 2425,
            "suite_bar_xmax": 3330,
            "suite_wtl_x": [3572, 3658, 3744],
            "inset_w": 2260,
            "vram_bar_x0": 685,
            "vram_bar_xmax": 1765,
            "vram_val_x": 1820,
            "vram_gain_x": 2325,
            "t3_bar_x0": 2410,
            "t3_bar_xmax": 3130,
            "dag_col_widths": [265, 295, 260, 100],
            "dag_aur_widths": [230, 480, 240],
        },
        "keynote": {
            "kicker": "INTEL XE-HPG (DG2) · 3-MODE METHODOLOGY AUDIT · PRIMARY SOURCE: MODE A (SERIALIZED LATENCY)",
            "subtitle_main": "Intel Arc A770 · ISA-Level Kernel Optimization",
            "subtitle_env": "Win11 25H2 · Driver 32.0.101.9150 · oneAPI 2026.2 · Full-Tensor Verified (0 Err)",
            "kpi_labels": [
                "Benchmark Cases",
                "Mode A Geomean",
                "Mode A WIN Rate",
                "Mode A LOSE",
            ],
            "stack_win_lbl": "{win} WIN",
            "stack_tie_lbl": "{tie} TIE",
            "stack_lose_lbl": "{lose} LOSE",
            "thresh_line": (
                '<tspan class="mono" font-weight="700" fill="{primary}">{win} WIN / {tie} TIE / {lose} LOSE</tspan>'
                '　·　判定阈值 (oneDNN/Aurex)：<tspan class="mono" fill="{win_col}">WIN ≥ 1.03×</tspan> / '
                '<tspan class="mono" fill="{tie_col}">TIE (0.97×, 1.03×)</tspan> / '
                '<tspan class="mono" fill="{lose_col}">LOSE ≤ 0.97×</tspan>'
                '　·　<tspan class="mono" font-weight="700" fill="{primary}">{ge1}/{total}</tspan> ≥ 1.00× · '
                'Min <tspan class="mono" font-weight="700" fill="{lose_col}">{min_r:.3f}×</tspan> · '
                '<tspan class="mono" fill="{win_col}" font-weight="700">100% Full-Tensor Validated ({val_b:.2f}B elems, 0 mism) · Zero Spill</tspan>'
            ),
            "strat_line": (
                '<tspan font-weight="700" fill="{primary}">分层审计矩阵</tspan>　'
                '<tspan class="mono">All(202): A {all_a:.2f}× | B {all_b:.2f}× | C {all_c:.2f}×</tspan>　·　'
                '<tspan class="mono" fill="{cyan}">Non-Ref(189, 剔除13项ocl:ref): A {nr_a:.2f}× | B {nr_b:.2f}× | C {nr_c:.2f}×</tspan>　·　'
                '<tspan class="mono">Dense GEMM(49): A {dg_a:.2f}× | C {dg_c:.2f}×</tspan>　·　'
                '<tspan class="mono">Compute(94): A {ci_a:.2f}× | C {ci_c:.2f}×</tspan>'
            ),
            "gemm_title": "核心 GEMM 性能突破（Mode A 串行延迟）",
            "gemm_subtitle": "统一采用 oneDNN 3.13.2 = 1.00× 相对尺度；涵盖标准 4096³ 突破、TIE 与真实 LOSE 样本",
            "gemm_headers": [
                "算子与测试形状",
                '相对性能对比（<tspan fill="{cyan}">Aurex</tspan> vs <tspan fill="{gray}">oneDNN = 1.00×</tspan>）',
                "实测吞吐量 (Aurex vs oneDNN)",
                "Mode A 性能提升",
            ],
            "gemm_rows": [
                ("FP16 GEMM 4096³ (NN) [标准大矩阵]",  "Aurex FP16 Line", "4096x4096x4096 (NN XL)",    "TFLOPS", True),
                ("BF16 GEMM 4096³ (NN) [标准大矩阵]",  "Aurex v0.2",      "4096x4096x4096 (XL)",       "TFLOPS", True),
                ("SwiGLU MLP (512×3072×1024)",         "Aurex v0.2",      "512x3072x1024 (Qwen3)",     "TFLOPS", True),
                ("MoE Grouped GEMM (8E 2048³ NN)",     "Aurex Module 5",  "8E_unif_2048x2048x2048_NN", "TFLOPS", True),
                ("BF16 FFN GEMM (1024×3072×1024)",     "Aurex v0.2",      "1024x3072x1024 (FFN)",      "TFLOPS", True),
                ("W8A16 GEMM (512×4096² U8)",          "Aurex Module 5",  "512x4096x4096_u8_gs64",     "TFLOPS", True),
                ("W8A8 GEMM (1024×4096² INT8→BF16)",   "Aurex Module 5",  "1024x4096x4096_w8a8",       "TOPS",   False),
                ("FP16 NT GEMM 4096³ (XL)",            "Aurex FP16 Line", "4096x4096x4096 (NT XL)",    "TFLOPS", False),
                ("W8A16 GEMM (512×4096² I8)",          "Aurex Module 5",  "512x4096x4096_i8_gs64",     "TFLOPS", False),
                ("FP16 GEMM 2048×4096×2048 (NN)",      "Aurex FP16 Line", "2048x4096x2048 (NN)",       "TFLOPS", False),
            ],
            "suites_title": "七大测试套件几何平均加速比（Mode A）",
            "suites_subtitle": "线性坐标 (0–2.5×) · 标注 Non-Ref",
            "suites_baseline_lbl": "oneDNN 1.00×",
            "suite_names": {
                "Aurex Module-2":  ("Norm & Tensor 算子",      "Non-Ref {nr:.2f}× (含6项GN ref)", False),
                "Aurex Conv+Pool": ("Conv / Pool / Resample",  "Non-Ref {nr:.2f}× (含7项ref)",    False),
                "Aurex v0.2":      ("Core v0.2 核心套件",      "BF16 & INT8 GEMM / SwiGLU / GEMV", True),
                "Aurex Eltwise":   ("Eltwise & Tier-3 Fusion", "逐元素 / 广播 / .zebin 图融合",    False),
                "Aurex FP16 Line": ("FP16 GEMM & 算子线",      "NN / NT / Epilogue / LN / SM",     True),
                "Aurex Module 5":  ("MoE & W8A16 / W8A8",      "Grouped GEMM / 在线反量化",        True),
                "Aurex GEMM-Ext":  ("GEMM-Ext 扩展",           "NT GEMM / Batched Matmul",         True),
            },
            "dist_title": "全量 202 项 Mode A 加速比分布（升序 · 对数 Y 轴 + 0.50×–2.00× 线性放大窗口）",
            "dist_xaxis": "按 Mode A 加速比升序排列的全部 {n} 个测试用例 (#1 → #{n})",
            "inset_title": "局部线性放大窗口（0.50×–2.00× · #1–#{nz}，清晰展示 LOSE / TIE / Median）",
            "inset_tie": "{nlose} LOSE · {ntie} TIE (0.97–1.03×)",
            "inset_median": "中位数 Median = {med:.2f}× (#101/#102)",
            "max_callout": "Max {val:.2f}× ({name} [ocl:ref]) →",
            "nonref_max_callout": "Non-Ref Max {val:.2f}× ({name})",
            "footer_left": "口径说明：Mode A 串行含预录制 L0 CL 提交/同步（不含初始化/录制）；Mode B 为 SYCL command_graph vs L0 CL 对等预录制批重放；Non-Ref 剔除 13 项 ocl:ref:any；完整口径见 BENCHMARK_METHODOLOGY.md。",
            "footer_right": "Aurex v0.2 · Mode A/B/C Audited · 1.20B/1.20B Verified (0 Err) · Zero Spill",
        },
        "domain1": {
            "kicker": "DOMAIN-I MEMORY BANDWIDTH · MODE A (SERIALIZED) & MODE C (DEVICE TIMING) · TIER-3 .ZEBIN FUSION",
            "title_prefix": "Aurex ",
            "title_accent": "带宽分层与单核图融合",
            "title_vs": " vs ",
            "title_suffix": "Intel oneDNN 3.13.2",
            "subtitle": (
                'Intel Arc A770 (16 MB 共享 LLC) · 物理显存读 <tspan class="mono" fill="{amber}" font-weight="700">403.1 GB/s</tspan> / '
                '写 <tspan class="mono" fill="{teal}" font-weight="700">464.6 GB/s</tspan> · '
                '<tspan class="mono" fill="{sec}">实心条 = Mode A (串行含提交) ｜ 空心菱形 = Mode C (设备侧时间戳/事件)</tspan>'
            ),
            "sec1a_title": "1A. VRAM Streaming / 大工作集 (> 16 MB LLC · 0–500 GB/s)",
            "sec1b_title": "1B. 小工作集 / 缓存辅助场景 (≤ 16 MB LLC · 0–500 GB/s)",
            "ws_prefix": "工作集",
            "read_ref_lbl": "读屋顶 403.1",
            "write_ref_lbl": "写屋顶 464.6 GB/s",
            "vram_note": "注：大工作集下 Mode A 与 Mode C 均贴近 320–410 GB/s 显存屋顶；小工作集 Mode A 含 ~70 μs 串行提交通路开销，Mode C 削减 Host 调度延迟后反映片上缓存吞吐。",
            "vram_rows": [
                ("BF16 GEMV 1×32768×2560",         "167.8 MB", "Aurex v0.2",     "1x32768x2560 (LMHd r1)"),
                ("W8A16 GEMV lm_head r1 (I8)",     "413.3 MB", "Aurex Module 5", "lm_head_r1_151936x2560_i8"),
                ("W8A16 GEMV lm_head r4 (I8)",     "~414 MB",  "Aurex Module 5", "lm_head_r4_151936x2560_i8"),
                ("LayerNorm BF16 2048×4096 (R+W)", "33.6 MB",  "Aurex Module-2", "LN_BF16 2048x4096 (Llama)"),
                ("LayerNorm F32 2048×4096 (R+W)",  "67.1 MB",  "Aurex Module-2", "LN_F32  2048x4096 (2K)"),
                ("Softmax F32 1024×4096 (R+W)",    "33.6 MB",  "Aurex v0.2",     "1024x4096 (wide)"),
            ],
            "cache_rows": [
                ("LN_BF16 1024×2560 (Qwen4)", "10.5 MB (≤16M)", "Aurex Module-2",  "LN_BF16 1024x2560 (Qwen4)"),
                ("LN_F32 1024×1024 (ViT)",    "8.4 MB (≤16M)",  "Aurex Module-2",  "LN_F32  1024x1024 (ViT)"),
                ("SM_BF16 1024×4096 (wide)",  "16.8 MB",        "Aurex Module-2",  "SM_BF16 1024x4096 (wide4K)"),
                ("GN_BF16 4×256×56² [oneDNN REF]", "12.8 MB",   "Aurex Module-2",  "GN_BF16 4x256x56x56 G32"),
                ("MaxPool2D 1×64×160² [REF]", "4.1 MB (≤16M)",  "Aurex Conv+Pool", "Max 1x64x160x160 2x2s2 bf16"),
            ],
            "notes_title": "GroupNorm 布局对照审计与口径边界：",
            "notes_line1": "① 独立布局对照 [2b] (GN BF16 4×256×56²)：oneDNN nchw={nchw_d:.0f} / nhwc={nhwc_d:.0f} / nChw16c={c16_d:.0f} / nChw8c={c8_d:.0f}μs 均回退 ocl:ref:any；Aurex [2b] Mode A={a_b:.1f}μs ([2] 主表 {a_m:.1f}μs) / C={c_b:.1f}μs。",
            "notes_line2": '② Softmax F16 32×32768 (4.2 MB) 受 32 行低并发制约，Mode A={aval:.1f} vs {oval:.1f} GB/s ({ratio:.2f}×)，Mode C={c_aur:.1f} vs {c_dnn:.1f} GB/s ({c_rat:.2f}×)。',
            "sec2_title": "2. Tier-3 .zebin 单核图融合 (2048×4096 · Mode A + Mode C)",
            "sec2_pillars": "Single-Kernel DAG Fusion · Eliminated Intermediate Global Memory Traffic · Mode A & Mode C Verified",
            "dag_dnn_lbl": "oneDNN (对照):",
            "dag_dnn_steps": ["多独立 Primitive", "中间张量全局读写", "多次 Dispatch", "Output"],
            "dag_aur_lbl": "Aurex Tier-3:",
            "dag_aur_steps": ["Fused DAG", "单一 .zebin Kernel (寄存器/SLM 内传递)", "Output"],
            "dag_note": "注：对照为 2–3 个串联 oneDNN Primitive；Mode C（L0 TS vs SYCL Event，边界有差异）仍领先 {t3_c_min:.2f}×–{t3_c_max:.2f}×，证实全局访存消除。",
            "t3_rows": [
                ("Bias + GELU + Mul (F32)",   "oneDNN 3-step", "Bias+GELU+Mul (f32)"),
                ("Bias + GELU + Mul (BF16)",  "oneDNN 3-step", "Bias+GELU+Mul (bf16)"),
                ("Add + GeluErf + LN (F32)",  "oneDNN 3-step", "Add+GeluErf+LN (f32)"),
                ("Add + LayerNorm (F32)",     "oneDNN 2-step", "Add+LayerNorm (f32)"),
                ("Add + LayerNorm (BF16)",    "oneDNN 2-step", "Add+LayerNorm (bf16)"),
                ("Add + GeluErf + LN (BF16)", "oneDNN 3-step", "Add+GeluErf+LN (bf16)"),
            ],
            "t3_gain_sub": "Mode A -{pct:.1f}% · C {c_rat:.2f}×",
            "t3_ebw_tpl": "{us:.1f} μs <tspan font-size=\"19\" font-weight=\"500\" fill=\"{sec}\">(C: {c_us:.1f} μs · {c_bw:.1f} GB/s)</tspan>",
            "t3_dnn_tpl": "{us:.1f} μs <tspan font-size=\"19\" fill=\"{muted}\">(C: {c_us:.1f} μs)</tspan>",
            "t3_row_desc": "消除中间张量全局访存：Mode A {d_us:.1f}→{a_us:.1f} μs，设备侧 Mode C {dc_us:.1f}→{ac_us:.1f} μs",
            "footer_left": "测试环境：Intel Arc A770 · Win11 25H2 · Driver 32.0.101.9150 · oneAPI 2026.2 · oneDNN 3.13.2 · 100% 全张量校验 Errors = 0 · 右侧条形按 Mode A oneDNN 耗时 = 100% 绘制。",
            "footer_right": "Aurex v0.2 · Domain-I & Tier-3 · Mode A+C Verified",
        },
    },
    "en-US": {
        "lang_attr": "en-US",
        "layout": {
            "kpi_x": [2130, 2475, 2945, 3400],
            "gemm_name_x": 96,
            "gemm_bar_x0": 680,
            "gemm_bar_xmax": 1495,
            "gemm_tput_x": 1535,
            "gemm_gain_x": 2340,
            "suite_bar_x0": 2425,
            "suite_bar_xmax": 3315,
            "suite_wtl_x": [3572, 3658, 3744],
            "inset_w": 2260,
            "vram_bar_x0": 700,
            "vram_bar_xmax": 1765,
            "vram_val_x": 1820,
            "vram_gain_x": 2325,
            "t3_bar_x0": 2410,
            "t3_bar_xmax": 3130,
            "dag_col_widths": [250, 315, 255, 100],
            "dag_aur_widths": [205, 515, 230],
        },
        "keynote": {
            "kicker": "INTEL XE-HPG (DG2) · 3-MODE METHODOLOGY AUDIT · PRIMARY SOURCE: MODE A (SERIALIZED LATENCY)",
            "subtitle_main": "Intel Arc A770 · ISA-Level Kernel Optimization",
            "subtitle_env": "Win11 25H2 · Driver 32.0.101.9150 · oneAPI 2026.2 · 100% Tensor Verified (0 Err)",
            "kpi_labels": [
                "Benchmark Cases",
                "Mode A Geomean",
                "Mode A WIN Rate",
                "Mode A LOSE",
            ],
            "stack_win_lbl": "{win} WIN",
            "stack_tie_lbl": "{tie} TIE",
            "stack_lose_lbl": "{lose} LOSE",
            "thresh_line": (
                '<tspan class="mono" font-weight="700" fill="{primary}">{win} WIN / {tie} TIE / {lose} LOSE</tspan>'
                '  ·  Thresholds (oneDNN/Aurex): <tspan class="mono" fill="{win_col}">WIN ≥ 1.03×</tspan> · '
                '<tspan class="mono" fill="{tie_col}">TIE (0.97×, 1.03×)</tspan> · '
                '<tspan class="mono" fill="{lose_col}">LOSE ≤ 0.97×</tspan>'
                '  ·  <tspan class="mono" font-weight="700" fill="{primary}">{ge1}/{total}</tspan> ≥ 1.00× · '
                'Min <tspan class="mono" font-weight="700" fill="{lose_col}">{min_r:.3f}×</tspan> · '
                '<tspan class="mono" fill="{win_col}" font-weight="700">100% Full-Tensor Verified ({val_b:.2f}B elems, 0 mism) · Zero Spill</tspan>'
            ),
            "strat_line": (
                '<tspan font-weight="700" fill="{primary}">Stratified Audit</tspan>  '
                '<tspan class="mono">All(202): A {all_a:.2f}× | B {all_b:.2f}× | C {all_c:.2f}×</tspan>  ·  '
                '<tspan class="mono" fill="{cyan}">Non-Ref(189, excl. 13 ocl:ref): A {nr_a:.2f}× | B {nr_b:.2f}× | C {nr_c:.2f}×</tspan>  ·  '
                '<tspan class="mono">Dense GEMM(49): A {dg_a:.2f}× | C {dg_c:.2f}×</tspan>  ·  '
                '<tspan class="mono">Compute(94): A {ci_a:.2f}× | C {ci_c:.2f}×</tspan>'
            ),
            "gemm_title": "GEMM Performance Highlights (Mode A Serialized)",
            "gemm_subtitle": "Normalized to oneDNN 3.13.2 = 1.00×; shows dense 4096³ wins, TIEs, and real LOSE case",
            "gemm_headers": [
                "Operator &amp; Shape",
                'Relative Speedup (<tspan fill="{cyan}">Aurex</tspan> vs <tspan fill="{gray}">oneDNN = 1.00×</tspan>)',
                "Measured Throughput (Aurex vs oneDNN)",
                "Mode A Gain",
            ],
            "gemm_rows": [
                ("FP16 GEMM 4096³ (NN) [Standard Dense]", "Aurex FP16 Line", "4096x4096x4096 (NN XL)",    "TFLOPS", True),
                ("BF16 GEMM 4096³ (NN) [Standard Dense]", "Aurex v0.2",      "4096x4096x4096 (XL)",       "TFLOPS", True),
                ("SwiGLU MLP (512×3072×1024)",            "Aurex v0.2",      "512x3072x1024 (Qwen3)",     "TFLOPS", True),
                ("MoE Grouped GEMM (8E 2048³ NN)",        "Aurex Module 5",  "8E_unif_2048x2048x2048_NN", "TFLOPS", True),
                ("BF16 FFN GEMM (1024×3072×1024)",        "Aurex v0.2",      "1024x3072x1024 (FFN)",      "TFLOPS", True),
                ("W8A16 GEMM (512×4096² U8)",             "Aurex Module 5",  "512x4096x4096_u8_gs64",     "TFLOPS", True),
                ("W8A8 GEMM (1024×4096² INT8→BF16)",      "Aurex Module 5",  "1024x4096x4096_w8a8",       "TOPS",   False),
                ("FP16 NT GEMM 4096³ (XL)",               "Aurex FP16 Line", "4096x4096x4096 (NT XL)",    "TFLOPS", False),
                ("W8A16 GEMM (512×4096² I8)",             "Aurex Module 5",  "512x4096x4096_i8_gs64",     "TFLOPS", False),
                ("FP16 GEMM 2048×4096×2048 (NN)",         "Aurex FP16 Line", "2048x4096x2048 (NN)",       "TFLOPS", False),
            ],
            "suites_title": "Geomean Speedup by Suite (Mode A)",
            "suites_subtitle": "Linear Scale (0–2.5×) · Non-Ref noted",
            "suites_baseline_lbl": "oneDNN 1.00×",
            "suite_names": {
                "Aurex Module-2":  ("Norm & Tensor Ops",        "Non-Ref {nr:.2f}× (6 GN ref)",   False),
                "Aurex Conv+Pool": ("Conv / Pool / Resample",   "Non-Ref {nr:.2f}× (7 ref cases)",False),
                "Aurex v0.2":      ("Core v0.2 Suite",          "BF16 & INT8 GEMM / SwiGLU / GEMV",True),
                "Aurex Eltwise":   ("Eltwise & Tier-3 DAG",     "Eltwise / Bcast / .zebin Fusion",False),
                "Aurex FP16 Line": ("FP16 GEMM & Operators",    "NN / NT / Epilogue / LN / SM",   True),
                "Aurex Module 5":  ("MoE & W8A16 / W8A8",       "Grouped GEMM / Online Dequant",  True),
                "Aurex GEMM-Ext":  ("GEMM-Ext (NT & BMM)",      "NT GEMM / Batched Matmul",       True),
            },
            "dist_title": "Mode A Speedup Distribution Across All 202 Cases (Sorted · Log Y-Axis + 0.50×–2.00× Zoom-In)",
            "dist_xaxis": "All {n} Benchmarks Sorted Ascending by Mode A Speedup (#1 → #{n})",
            "inset_title": "Linear Zoom-In (0.50×–2.00× · #1–#{nz} · LOSE / TIE / Median Exposed)",
            "inset_tie": "{nlose} LOSE · {ntie} TIE (0.97–1.03×)",
            "inset_median": "Median = {med:.2f}× (#101/#102)",
            "max_callout": "Max {val:.2f}× ({name} [ocl:ref]) →",
            "nonref_max_callout": "Non-Ref Max {val:.2f}× ({name})",
            "footer_left": "Scope: Mode A replays pre-recorded L0 CL (excludes setup); Mode B uses symmetric SYCL command_graph vs L0 CL batch replay; Non-Ref excludes 13 ocl:ref:any cases. Details in METHODOLOGY.md.",
            "footer_right": "Aurex v0.2 · Mode A/B/C Audited · 1.20B/1.20B Verified (0 Err) · Zero Spill",
        },
        "domain1": {
            "kicker": "DOMAIN-I MEMORY BANDWIDTH · MODE A (SERIALIZED) & MODE C (DEVICE TIMING) · TIER-3 .ZEBIN FUSION",
            "title_prefix": "Aurex ",
            "title_accent": "Memory Bandwidth & Single-Kernel DAG Fusion",
            "title_vs": " vs ",
            "title_suffix": "Intel oneDNN 3.13.2",
            "subtitle": (
                'Intel Arc A770 (16 MB Shared LLC) · Measured VRAM Read <tspan class="mono" fill="{amber}" font-weight="700">403.1 GB/s</tspan> / '
                'Write <tspan class="mono" fill="{teal}" font-weight="700">464.6 GB/s</tspan> · '
                '<tspan class="mono" fill="{sec}">Solid Bar = Mode A (Serialized) | Diamond Marker = Mode C (Device-Side Timing)</tspan>'
            ),
            "sec1a_title": "1A. VRAM Streaming / Large Working Sets (> 16 MB LLC · 0–500 GB/s)",
            "sec1b_title": "1B. Small Working Sets / Cache-Assisted (≤ 16 MB LLC · 0–500 GB/s)",
            "ws_prefix": "Working Set",
            "read_ref_lbl": "Read 403.1",
            "write_ref_lbl": "Write 464.6 GB/s",
            "vram_note": "Note: Large-set ops saturate 320–410 GB/s in both Mode A & C; small-set Mode A includes ~70 μs serialized RTT while Mode C reduces host dispatch overhead.",
            "vram_rows": [
                ("BF16 GEMV 1×32768×2560",         "167.8 MB", "Aurex v0.2",     "1x32768x2560 (LMHd r1)"),
                ("W8A16 GEMV lm_head r1 (I8)",     "413.3 MB", "Aurex Module 5", "lm_head_r1_151936x2560_i8"),
                ("W8A16 GEMV lm_head r4 (I8)",     "~414 MB",  "Aurex Module 5", "lm_head_r4_151936x2560_i8"),
                ("LayerNorm BF16 2048×4096 (R+W)", "33.6 MB",  "Aurex Module-2", "LN_BF16 2048x4096 (Llama)"),
                ("LayerNorm F32 2048×4096 (R+W)",  "67.1 MB",  "Aurex Module-2", "LN_F32  2048x4096 (2K)"),
                ("Softmax F32 1024×4096 (R+W)",    "33.6 MB",  "Aurex v0.2",     "1024x4096 (wide)"),
            ],
            "cache_rows": [
                ("LN_BF16 1024×2560 (Qwen4)", "10.5 MB (≤16M)", "Aurex Module-2",  "LN_BF16 1024x2560 (Qwen4)"),
                ("LN_F32 1024×1024 (ViT)",    "8.4 MB (≤16M)",  "Aurex Module-2",  "LN_F32  1024x1024 (ViT)"),
                ("SM_BF16 1024×4096 (wide)",  "16.8 MB",        "Aurex Module-2",  "SM_BF16 1024x4096 (wide4K)"),
                ("GN_BF16 4×256×56² [oneDNN REF]", "12.8 MB",   "Aurex Module-2",  "GN_BF16 4x256x56x56 G32"),
                ("MaxPool2D 1×64×160² [REF]", "4.1 MB (≤16M)",  "Aurex Conv+Pool", "Max 1x64x160x160 2x2s2 bf16"),
            ],
            "notes_title": "GroupNorm Layout Control & Methodology Notes:",
            "notes_line1": "① Independent Layout Control [2b] (GN BF16 4×256×56²): oneDNN nchw={nchw_d:.0f}/nhwc={nhwc_d:.0f}/nChw16c={c16_d:.0f}/nChw8c={c8_d:.0f}μs all hit ocl:ref:any; Aurex [2b] Mode A={a_b:.1f}μs (main {a_m:.1f}μs) / C={c_b:.1f}μs.",
            "notes_line2": '② Softmax F16 32×32768 (4.2 MB, 32-row concurrency bound): Mode A={aval:.1f} vs {oval:.1f} GB/s ({ratio:.2f}×); Mode C={c_aur:.1f} vs {c_dnn:.1f} GB/s ({c_rat:.2f}×).',
            "sec2_title": "2. Tier-3 .zebin Single-Kernel DAG Fusion (2048×4096 · Mode A + C)",
            "sec2_pillars": "Single-Kernel DAG Fusion · Eliminated Intermediate Global Memory Traffic · Mode A & Mode C Verified",
            "dag_dnn_lbl": "oneDNN (Path):",
            "dag_dnn_steps": ["Multiple Primitives", "Intermediate Tensor Traffic", "Multiple Dispatches", "Output"],
            "dag_aur_lbl": "Aurex Tier-3:",
            "dag_aur_steps": ["Fused DAG", "Single .zebin Kernel (In-Register / SLM)", "Output"],
            "dag_note": "Note: Baseline runs 2–3 primitives; Mode C (L0 TS vs SYCL Event) leads {t3_c_min:.2f}×–{t3_c_max:.2f}× via reduced global memory traffic.",
            "t3_rows": [
                ("Bias + GELU + Mul (F32)",   "oneDNN 3-step", "Bias+GELU+Mul (f32)"),
                ("Bias + GELU + Mul (BF16)",  "oneDNN 3-step", "Bias+GELU+Mul (bf16)"),
                ("Add + GeluErf + LN (F32)",  "oneDNN 3-step", "Add+GeluErf+LN (f32)"),
                ("Add + LayerNorm (F32)",     "oneDNN 2-step", "Add+LayerNorm (f32)"),
                ("Add + LayerNorm (BF16)",    "oneDNN 2-step", "Add+LayerNorm (bf16)"),
                ("Add + GeluErf + LN (BF16)", "oneDNN 3-step", "Add+GeluErf+LN (bf16)"),
            ],
            "t3_gain_sub": "Mode A -{pct:.1f}% · C {c_rat:.2f}×",
            "t3_ebw_tpl": "{us:.1f} μs <tspan font-size=\"19\" font-weight=\"500\" fill=\"{sec}\">(C: {c_us:.1f} μs · {c_bw:.1f} GB/s)</tspan>",
            "t3_dnn_tpl": "{us:.1f} μs <tspan font-size=\"19\" fill=\"{muted}\">(C: {c_us:.1f} μs)</tspan>",
            "t3_row_desc": "Eliminates intermediate global memory traffic: Mode A {d_us:.1f}→{a_us:.1f} μs; Device Mode C {dc_us:.1f}→{ac_us:.1f} μs",
            "footer_left": "Env: Intel Arc A770 · Win11 25H2 · Driver 32.0.101.9150 · oneAPI 2026.2 · oneDNN 3.13.2 · 100% Tensor Verified (0 Err) · Right bars normalized to Mode A oneDNN latency = 100%.",
            "footer_right": "Aurex v0.2 · Domain-I & Tier-3 · Mode A+C Verified",
        },
    },
}
