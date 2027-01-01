# Aurex v0.2 vs Intel oneDNN 3.13.2 — Benchmark Methodology & 审计口径说明

## 1. 测试环境与硬件基线
- **GPU**: Intel(R) Arc(TM) A770 Graphics (`Xe-HPG / DG2`, 32 Xe-cores / 512 EUs, 15.56 GiB VRAM, 16 MB 共享 L3/LLC, `timerResolution = 19,200,000 Hz`)
- **系统与驱动**: Windows 11 25H2（高性能电源计划 `8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c`）, Intel Graphics Driver `32.0.101.9150`
- **编译器与基准库**: Intel oneAPI DPC++/C++ Compiler `2026.2.0 (20261001)`, Intel oneDNN `3.13.2`
- **硬件诊断与正确性**:
  - 全部 7 大对比套件实现 **100% 末次输出全张量交叉校验**（[`bench_audit_common.hpp`](../bench_audit_common.hpp)，无 `65536` / `131072` 截断）：总计校验 **`1,199,755,136 / 1,199,755,136`** 个已比较张量元素，**`mismatched = 0`、`nan_inf = 0`**；`max_abs = 0.5`、`worst_rmse = 0.0187`；
  - 说明：两侧分别执行所选模式，再对各自末次输出的全部元素做精度校验（A/B/C 三模式底层共用相同 Kernel；在 `--mode all` 下 `measure_aur_graph` 显式断言 Mode B 存活图节点计数 `lowered_kernels == reps × single_lowered` 以确保未发生跨迭代消除，单独运行 `--mode b` 时因未建立 Mode A 的 `single_lowered` 会跳过该计数校验）；
  - 审计过程中全张量校验同时捕获并修复了 `SoftmaxBf16Reg1024Kernel` 中 SLM `smem[0]` 组内复用导致的偶发 WAR 竞态（[`norm_tensor_ops.cpp`](../../src/kernels/norm_tensor_ops.cpp)，拆分为 `[0..7]` 与 `[8..15]` 独立槽位，重跑 `test_norm_tensor` 98/98 PASS 且 `SM_BF16 2048×1024` 连续多次 `max_abs = 1.526e-5` 严格一致）；
  - `NativeKernelRegistry` 注册并打印的 135/135 条 `[KernelDiag]` 记录均为寄存器溢出 **`spillMemSize = 0 B` / `privateMemSize = 0 B`**（Tier-3 运行时动态编译的 `.zebin` 模块走独立的 `Tier3FusionCompiler` 路径，不计入该 135 条注册表诊断）。

---

## 2. 三种性能测试模式（Mode A / Mode B / Mode C）与计时边界声明

全部 7 个对比程序（`--mode a|b|c|all`）在单次运行中统一采集三种计时口径，主发布图默认以 **Mode A** 作为核心数据来源：

| 模式 | 名称 | Aurex 执行路径 | oneDNN 执行路径 | 计时边界与技术含义 |
| :--- | :--- | :--- | :--- | :--- |
| **Mode A (默认主口径)** | **Serialized Latency** | **预录制并闭合**的单个 Level Zero Regular Command List（`cl_a` / `ExecutableGraph`），计时循环内仅执行 `zeCommandQueueExecuteCommandLists(cl_a)` + `zeCommandQueueSynchronize` | 循环外创建 Primitive/PD；计时循环内执行 `prim.execute(strm, args)` 后立即 `strm.wait()` | **均不含一次性建图/编译与 Command List 录制成本**；反映稳态单次执行+主机等待延迟，彻底消除批摊薄与跨迭代重叠 |
| **Mode B** | **Batched Graph Replay** | 原生 L0 Regular Command List 在循环外预录制 `reps` 次 op（`3..30` 次，**每次之间均插入 `zeCommandListAppendBarrier`** 或 `GraphBuilder` 自动 WAW Barrier），一次提交后同步（`/` `reps`） | 在 `in_order` SYCL Queue 上通过 **SYCL `command_graph`（`sycl::ext::oneapi::experimental::command_graph`，`202/202` 项全部支持）** 预录制 `reps` 次 `dnnl::sycl_interop::execute`，`finalize()` 后计时循环仅调用 `q.ext_oneapi_graph(eg).wait()`（`/` `reps`） | **双边均采用预录制图重放 + 严格 WAW 保序依赖**，彻底剥离 SYCL 队列逐次入队循环差异，公平对比 GPU 批图调度与内联 Kernel 执行吞吐 |
| **Mode C** | **Device-Side Timing** | 单个 L0 Command List 内插 `zeCommandListAppendBarrier` + `zeCommandListAppendWriteGlobalTimestamp`（`19.2 MHz` 硬件全局时间戳前后包夹单 op） | 独立 `sycl::property::queue::enable_profiling` 队列：优先通过 **1-rep SYCL `command_graph`（本次实测 `202/202` 项全部成功、`0` 次回退）** 捕获单 Primitive 或整段多步 `exec_iter()` 并在图事件上读取 `command_end - command_start`；仅在图捕获失败的回退路径上才退回逐 Primitive 事件（或事件求和） | **削减 Host 提交通路延迟并完整捕获多 Kernel Primitive 与多步 DAG 设备耗时，但两者设备侧计时边界仍存在潜在差异**（L0 显式 Barrier+命令流时间戳 vs SYCL Graph Profiling Event），**不应视为严格等价的“纯 Kernel 时间”** |

### 2.1 Mode A 录制成本说明
- Aurex 端在 `measure_aur_l0`（见 [`bench_audit_common.hpp`](../bench_audit_common.hpp)）中将 `zeCommandListCreate` + Kernel 追加 + `zeCommandListClose` 放在计时循环之外；在 `measure_aur_graph`（同见 [`bench_audit_common.hpp`](../bench_audit_common.hpp)）中将 `GraphBuilder::compile` 放在计时循环之外，Mode A 仅度量**已关闭 Command List 的稳态重放 + GPU 同步等待开销**（`cl_a` 复用不重复录制）。
- oneDNN 端同样将 `primitive_desc` 与 `primitive` 构建放在计时循环外，每次迭代度量 `prim.execute` 与 `strm.wait()` 的端到端串行开销（包含 SYCL/oneDNN 运行时入队与等待）。

### 2.2 Mode B 对等图重放与 WAW 依赖说明
- 此前方案下，oneDNN Mode B 需在计时循环中逐次执行 `reps` 轮 `prim.execute` 入队，受 SYCL 主机入队开销放大；本轮统一为 **SYCL `command_graph`（`sycl_ext_oneapi_graph` / `ext_oneapi_limited_graph = 1`）** 录制 `reps` 次发射，`202/202` 个测试项均成功通过图捕获与 `finalize()`（`0` 次回退）。
- 注意区分：**`oneDNN Graph`（`dnnl::graph`）** 是算子融合划分 API（实测 Arc A770 上会将 `Add+LayerNorm` 切分为 `2` 个 Partition 而非融合成单核，且仍逐分区提交到 SYCL 队列）；而 **`SYCL command_graph`** 才是对齐 L0 预录制 Command List 重放的运行时图机制。
- 全部 7 个套件在 Mode B 均向同一个目标输出缓冲区重复发射 `reps` 次：Aurex 通过显式 `zeCommandListAppendBarrier` / `GraphBuilder` WAW Barrier 保序，oneDNN 通过 `sycl::property::queue::in_order{}` 录制图节点依赖，**双边均满足严格 WAW 顺序约束且均不含图录制开销**。

### 2.3 统一 WIN / TIE / LOSE 判定阈值
$$\text{ratio} = \frac{t_{\text{oneDNN}}}{t_{\text{Aurex}}}$$
- **WIN**: $\text{ratio} \ge 1.03$
- **TIE**: $0.97 < \text{ratio} < 1.03$
- **LOSE**: $\text{ratio} \le 0.97$

---

## 3. 性能稳定性、重复次数与 GPU 频率条件

1. **重复测试次数与样本量**：
   - **预热策略**（详见 [`bench_audit_common.hpp`](../bench_audit_common.hpp)）：
     - **Aurex 端**（`measure_aur_l0` / `measure_aur_graph`）：在 Mode A、Mode B、Mode C 各自独立执行 `warmup = 3` 次预热迭代；
     - **oneDNN 端**（`measure_dnn_prim` / `measure_dnn_multi`）：先在进入各模式前执行 `3` 次共享串行预热，随后在 Mode A 与 Mode B（`measure_dnn_mode_b`）各执行 `1` 次预热迭代，在 Mode C（`measure_dnn_mode_c_graph` 或事件回退路径）执行 `3` 次预热迭代（注：`[STAT]` 日志中的 `w=` 字段打印的是 `aur.warmup`）；
   - 正式采样次数 `samples = 10`（`bench_eltwise_vs_onednn` 逐元素为 `15`、Tier-3 为 `12`），每个样本内执行 `1` 次（Mode A/C）或 `reps ∈ [3, 30]` 次批重放（Mode B），最终以**线性插值样本中位数 (`percentile_sorted(t, 0.5)`)** 报告；同时记录每个样本集合的 `min`、`P25`、`P75`、`max` 与相对四分位距 $\text{IQR\%} = \frac{P_{75} - P_{25}}{\text{Median}} \times 100\%$（注：IQR 衡量采样离散度，±3% WIN/TIE/LOSE 阈值属于工程划分而非统计显著性检验）。
2. **GPU 频率与系统控制条件**：
   - 运行在 **Windows 11 25H2 默认 WDDM DVFS 调频策略**下（电源计划为“高性能”，**未进行外部核心/显存锁频**）；
   - 通过 [`gpu_lease.py`](../../ops/gpu_lease.py) 仓内进程级互斥锁串行协调使用同一锁文件的基准进程（冷却窗口可配置，默认 `>= 0.5 s`；注意该锁仅约束合作进程而非全系统隔离，且预检失败时可能执行进程清理或 A770 驱动重启）。
3. **全量 `202` 项样本离散度 (`IQR%`) 实测汇总**：

| 模式 | oneDNN 中位 IQR% | oneDNN P90 IQR% | Aurex 中位 IQR% | Aurex P90 IQR% | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Mode A (Serialized)** | `2.20%` | `7.00%` | `1.75%` | `5.28%` | 小核（<40 μs）受 Windows 线程唤醒与 WDDM 提交抖动影响，P90 离散度高于大矩阵 |
| **Mode B (Batched Graph)** | `0.85%` | `2.69%` | `0.77%` | `2.86%` | 双边均使用预录制图批重放后，主机调度抖动显著降低，中位 IQR 约 ~0.8% |
| **Mode C (Device-Side)** | `1.94%` | `5.40%` | `1.38%` | `6.16%` | `202/202` 项全部成功通过 1-rep SYCL `command_graph` 采集，极短核受 `52 ns` 计数粒度影响 |

---

## 4. oneDNN 实现审计与 GroupNorm 布局对照实验

### 4.1 `oneDNN pd.impl_info_str()` 全量普查
在全部 `202` 个测试用例中，审计记录了每一项 oneDNN Primitive 的实际实现：
- **189 项（Non-Reference）**：命中 oneDNN 硬件优化或 JIT 内核（如 `jit:xe_hp:gemm:any`、`jit:gemm:any`、`jit:ir`、`conv:any+jit:ir`、`ocl:reusable:vectorized`、`ocl:xe`、`ocl:xe:any`、`ocl:combined`、`ocl:atomic`、`ocl:simple:any`、`reorder+postops`）。
- **13 项（Reference Fallback `[REF]`）**：命中 oneDNN OpenCL 参考实现 **`ocl:ref:any`**：
  - `GroupNorm` 全部 `6` 项（4 BF16 + 2 F32）
  - `Pooling2D` 全部 `4` 项
  - `Resample2D` 全部 `3` 项

### 4.2 GroupNorm 布局对照实验（`GN_BF16` & `GN_F32` `4×256×56×56 G32`）
我们在 `bench_norm_tensor_vs_onednn` 中将主表 `[2] bench_groupnorm` 与布局对照 `[2b] bench_groupnorm_layout_control` **作为两个独立测量批次执行**（独立 Arena 分配与预热；`[2]` BF16 采用 `reps = 15`，`[2b]` 采用 `reps = 10`）。两组独立测量的 Mode A/B/C 偏差小于 `1.3%`（`GN_BF16` Mode A: `102.35` vs `102.50 μs`；Mode B: `25.53` vs `25.85 μs`；Mode C: `38.05` vs `38.23 μs`；`oneDNN nchw`: `2004.27` vs `2002.92 μs`）：

| 数据类型 | oneDNN 布局组合 | Mode A (μs) | Mode B Graph (μs) | Mode C (μs) | oneDNN 实现 (`impl_info_str`) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **BF16** | `tag::nchw + dst::nchw` (对照 `nchw`) | 2132.30 | 1748.18 | 2002.92 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::nchw + dst::any` | 2134.90 | 1748.38 | 2002.14 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::nChw8c + dst::any` | 2940.20 | 2109.57 | 2807.29 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::nChw16c + dst::any` | 3684.60 | 3420.86 | 3551.04 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::nhwc + dst::nhwc` | 4770.30 | 4500.69 | 4636.61 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::any + dst::any` | — | — | — | 不支持（oneDNN 禁止 `src_md = any`） |
| **F32** | `tag::nchw + dst::nchw` | 2317.80 | 1978.24 | 2174.79 | `ocl:ref:any` `[REF]` |
| **F32** | `tag::nhwc + dst::nhwc` | 9930.20 | 9628.79 | 9783.59 | `ocl:ref:any` `[REF]` |
| **对比 (`[2b]`)** | **Aurex `groupnorm_bf16` (`nchw`, 10 reps)** | **102.50** | **25.85** | **38.23** | `groupnorm_bf16` |
| **对比 (`[2b]`)** | **Aurex `groupnorm_f32` (`nchw`, 10 reps)** | **142.15** | **76.26** | **73.52** | `groupnorm_f32` |

**核心审计结论**：
1. Intel oneDNN 3.13.2 在 Arc A770 上对 `group_normalization_forward` **无论采用 `nchw`、`nhwc`、`nChw16c`、`nChw8c` 还是 `dst::any`，均全部回退到 `ocl:ref:any` 参考实现**；`tag::nchw` 已是 oneDNN 在该卡上最快的合法布局。
2. 统一 Mode B 为 **SYCL `command_graph` vs L0 预录制批提交（均含 WAW Barrier）** 后，主表 `[2]` 中 `GN_BF16 4×256×56²` 的 Mode A 倍率为 `21.10×`、Mode B Graph 为 `67.92×`、Mode C 为 `52.67×`。

---

## 5. 四大统计子集实测结果汇总（含 SYCL Graph Mode B & 1-rep Graph Mode C）

| 统计子集 | 测试数 | Mode A (Serialized, 主口径) | Mode B (SYCL Graph vs L0 CL, +WAW) | Mode C (Device-Side Timing) |
| :--- | :---: | :--- | :--- | :--- |
| **All Benchmarks** | `202` | **185W / 14T / 3L** · Geomean **`1.487×`** · Median `1.344×` | **117W / 42T / 43L** · Geomean **`1.310×`** · Median `1.051×` | **106W / 46T / 50L** · Geomean **`1.278×`** · Median `1.047×` |
| **Non-Reference Baselines** *(剔除 13 项 `ocl:ref:any`)* | `189` | **172W / 14T / 3L** · Geomean **`1.371×`** · Median `1.302×` | **105W / 41T / 43L** · Geomean **`1.163×`** · Median `1.047×` | **93W / 46T / 50L** · Geomean **`1.139×`** · Median `1.030×` |
| **Dense GEMM Only** *(纯 2D 稠密 BF16/FP16/INT8 矩阵乘)* | `49` | **40W / 8T / 1L** · Geomean **`1.230×`** · Median `1.129×` | 14W / 16T / 19L · Geomean **`0.994×`** · Median `0.998×` | **19W / 8T / 22L** · Geomean **`1.024×`** · Median `1.005×` |
| **Compute-Intensive Kernels** *(GEMM/SwiGLU/BMM/MoE/Q8/Conv/Deconv)* | `94` | **77W / 14T / 3L** · Geomean **`1.248×`** · Median `1.173×` | 29W / 27T / 38L · Geomean **`0.977×`** · Median `0.995×` | 28W / 22T / 44L · Geomean **`0.976×`** · Median `0.989×` |

> **关键发现（对等图重放、真中位数口径与内核深度优化后的收敛结论）**：
> 1. 在 Mode B（`202/202` SYCL `command_graph` vs L0 CL，双边均采用预录制图重放 + WAW 保序）与 Mode C（`202/202` 1-rep SYCL `command_graph` Profiling vs L0 命令流时间戳；注意第 2 节所述的设备侧计时边界差异）下，**Dense GEMM Only (49 项) 在 Mode B（`0.994×`, 中位数 `0.998×`）与 oneDNN 持平，在 Mode C（`1.024×`, 中位数 `1.005×`）及 Mode A（`1.230×`, `40W/8T/1L`）整体领先**。
> 2. 在 **4096³ 大矩阵 GEMM** 上，Aurex 在 NN 与 NT 四个组合的 Mode A/B/C 三口径下全面超越 `1.00×`：BF16 NN 达到 **`94.14 TFLOPS`**（Mode A `1.109×` / Mode B `1.084×` / Mode C `1.072×`），FP16 NN 达到 **`94.39 TFLOPS`**（Mode A `1.119×` / Mode B `1.094×` / Mode C `1.074×`）；并在 **Tier-3 v2 单核图融合及大多数 Domain-I 访存类算子** 上以真实设备侧收益在 Mode A/B/C 三口径下整体保持领先或持平（`bench_eltwise_vs_onednn` 34 项在 Mode A `34W/0L`、Mode B `28W/6T/0L`，Mode C `17W/16T/1L`，仅 `GELU_tanh (f32)` Mode C `0.943×`）。

> **Tier-3 单核融合与全局访存表述说明**：Domain-I 右侧 Tier-3 `.zebin` 融合对比中，消除的是中间张量在**全局内存（Global Memory）层面**的多次读出与写回；在工作集较小时部分中间读写原本可能命中片上 L3/LLC 而非全部穿透至物理 DRAM，因此文中统一表述为 **Eliminated Intermediate Global Memory Traffic（消除中间张量全局访存）**。

---

## 6. 数据提取与图表复现（`bench/viz/` 脚本参数）

- **日志提取（`bench/viz/extract_data.py`）**：
  - 必须通过 `--log-dir <dir>` 或环境变量 `AUREX_AUDIT_LOG_DIR` 指定包含全部 7 份 `*_vs_onednn.log`（`--mode all`，共 `202` 项）的目录；两者均未设置时脚本以退出码 `2` 报错退出。
  - 可选 `--out-dir <dir>` 指定输出目录（默认 `bench/viz`，生成 `aurex_vs_onednn_202cases.json`）。
- **图表渲染（`bench/viz/render_benchmark.py` 与 `bench/viz/render_charts.py`）**：
  - `bench/viz/render_benchmark.py` 为当前双语 4K 渲染入口（支持 `--lang zh-CN|en-US|all`、`--verify-scales`）；`bench/viz/render_charts.py` 为保留的单语图表脚本。
  - 两个脚本均支持 `--svg-only`（仅生成并校验 SVG，无需无头浏览器）以及 `--browser <path>` / 环境变量 `AUREX_BROWSER`（显式指定无头 Chromium / Edge / Chrome 可执行路径以输出 4K PNG）。

