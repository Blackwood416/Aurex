# Aurex v0.2 vs Intel oneDNN 3.13.2 — Benchmark Methodology & 审计口径说明

## 1. 测试环境与硬件基线
- **GPU**: Intel(R) Arc(TM) A770 Graphics (`Xe-HPG / DG2`, 32 Xe-cores / 512 EUs, 15.56 GiB VRAM, 16 MB 共享 L3/LLC, `timerResolution = 19,200,000 Hz`)
- **系统与驱动**: Windows 11 25H2（高性能电源计划 `8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c`）, Intel Graphics Driver `32.0.101.9150`
- **编译器与基准库**: Intel oneAPI DPC++/C++ Compiler `2026.2.0 (20261001)`, Intel oneDNN `3.13.2`
- **硬件诊断与正确性**:
  - 全部 7 大对比套件实现 **100% 全张量交叉校验**（[`bench_audit_common.hpp`](file:///E:/RiderProjects/Aurex/bench/bench_audit_common.hpp)，无 `65536` / `131072` 截断）：总计校验 **`1,199,755,136 / 1,199,755,136`** 个元素，**`mismatched = 0`、`nan_inf = 0`**；`max_abs = 0.5`、`worst_rmse = 0.0187`；
  - 所有 Aurex Kernel 寄存器溢出 **`spillMemSize = 0 B` / `privateMemSize = 0 B`**。

---

## 2. 三种性能测试模式（Mode A / Mode B / Mode C）与计时边界声明

全部 7 个对比程序（`--mode a|b|c|all`）在单次运行中统一采集三种计时口径，主发布图默认以 **Mode A** 作为核心数据来源：

| 模式 | 名称 | Aurex 执行路径 | oneDNN 执行路径 | 计时边界与技术含义 |
| :--- | :--- | :--- | :--- | :--- |
| **Mode A (默认主口径)** | **Serialized Latency** | **预录制并闭合**的单个 Level Zero Regular Command List（`cl_a` / `ExecutableGraph`），计时循环内仅执行 `zeCommandQueueExecuteCommandLists(cl_a)` + `zeCommandQueueSynchronize` | 循环外创建 Primitive/PD；计时循环内执行 `prim.execute(strm, args)` 后立即 `strm.wait()` | **均不含一次性建图/编译与 Command List 录制成本**；反映稳态单次执行+主机等待延迟，彻底消除批摊薄与跨迭代重叠 |
| **Mode B** | **Batched Throughput** | 原生 L0 Regular Command List 批量追加 `reps` 次 op（默认 `3..30` 次），**每次之间均插入 `zeCommandListAppendBarrier`**（或 `GraphBuilder` 自动 WAW Barrier），一次提交后同步（`/` `reps`） | 在启用 `sycl::property::queue::in_order{}` 的 SYCL Queue 上循环追加 `reps` 次 `prim.execute` 后 `strm.wait()`（`/` `reps`） | 复现连续写入同一输出 USM 缓冲区时的 **WAW 依赖保序语义**，避免无 Barrier 覆盖写导致的伪加速，聚焦批提交驱动调度开销差异 |
| **Mode C** | **Device-Side Timing** | 单个 L0 Command List 内插 `zeCommandListAppendBarrier` + `zeCommandListAppendWriteGlobalTimestamp`（`19.2 MHz` 硬件全局时间戳前后包夹单 op） | 独立 `sycl::property::queue::enable_profiling` 队列读取 `sycl::event` 的 `command_end - command_start`（多步 DAG 对各独立 Primitive 事件时长求和） | **削减 Host 提交通路延迟，但两者设备侧计时边界存在潜在差异**（L0 显式 Barrier+命令流时间戳 vs SYCL Runtime Event；多步 DAG 不含跨 Primitive 队列间隔），**不应视为严格等价的“纯 Kernel 时间”** |

### 2.1 Mode A 录制成本说明
- Aurex 端在 `measure_aur_l0`（见 [`bench_audit_common.hpp`](file:///E:/RiderProjects/Aurex/bench/bench_audit_common.hpp)）中将 `zeCommandListCreate` + Kernel 追加 + `zeCommandListClose` 放在计时循环之外；在 `measure_aur_graph`（[`bench_vs_onednn.cpp`](file:///E:/RiderProjects/Aurex/bench/bench_vs_onednn.cpp)）中将 `GraphBuilder::compile` 放在计时循环之外，Mode A 仅度量**已关闭 Command List 的稳态重放 + GPU 同步等待开销**（`cl_a` 复用不重复录制）。
- oneDNN 端同样将 `primitive_desc` 与 `primitive` 构建放在计时循环外，每次迭代度量 `prim.execute` 与 `strm.wait()` 的端到端串行开销（包含 SYCL/oneDNN 运行时入队与等待）。

### 2.2 Mode B 并发与 WAW 依赖处理
- 全部 7 个套件在 Mode B 均向**同一个目标输出 USM 缓冲区**重复发射 `reps`（`3..30`）次算子：
  - `bench_vs_onednn` 通过 `GraphBuilder::compile` 在相邻算子间自动插入 `zeCommandListAppendBarrier`；
  - 其余 6 个套件（含本轮统一修正的 `bench_norm_tensor_vs_onednn` 与 `bench_moe_quant_vs_onednn`）均统一设置 `intra_batch_barrier = true`，在每次 `append_fn` 之间显式插入 `zeCommandListAppendBarrier`；
  - 对照组 oneDNN 使用 `sycl::property::queue::in_order{}` 队列，同样按顺序执行每一次 `prim.execute`。
- 因此 Mode B 对比的是**在相同 WAW 顺序约束下**，单一闭合 L0 Command List 批提交 vs SYCL `in_order` 循环提交的批吞吐与调度效率。

### 2.3 统一 WIN / TIE / LOSE 判定阈值
$$\text{ratio} = \frac{t_{\text{oneDNN}}}{t_{\text{Aurex}}}$$
- **WIN**: $\text{ratio} \ge 1.03$
- **TIE**: $0.97 < \text{ratio} < 1.03$
- **LOSE**: $\text{ratio} \le 0.97$

---

## 3. 性能稳定性、重复次数与 GPU 频率条件

1. **重复测试次数与样本量**：
   - 每个测试项先执行 `warmup = 3` 次预热迭代（Mode A/B/C 分别预热）；
   - 正式采样次数 `samples = 10`（`bench_eltwise_vs_onednn` 为 `15`，部分 L0 路径为 `12`），每个样本内执行 `1` 次（Mode A/C）或 `reps ∈ [3, 30]` 次批提交（Mode B），最终以**样本中位数 (`median`)** 报告；同时记录每个样本集合的 `min`、`P25`、`P75`、`max` 与相对四分位距 $\text{IQR\%} = \frac{P_{75} - P_{25}}{\text{Median}} \times 100\%$。
2. **GPU 频率与系统控制条件**：
   - 运行在 **Windows 11 25H2 默认 WDDM DVFS 调频策略**下（电源计划为“高性能”，**未进行外部核心/显存锁频**）；
   - 通过 [`gpu_lease.py`](file:///E:/RiderProjects/Aurex/ops/gpu_lease.py) 进程级互斥锁严格串行执行全部 7 个基准进程，进程间强制 `>= 0.5 s` 冷却窗口，禁止后台并发占用 GPU。
3. **全量 `202` 项样本离散度 (`IQR%`) 实测汇总**：

| 模式 | oneDNN 中位 IQR% | oneDNN P90 IQR% | Aurex 中位 IQR% | Aurex P90 IQR% | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Mode A (Serialized)** | `2.92%` | `9.12%` | `2.67%` | `12.61%` | 小核（<40 μs）受 Windows 线程唤醒与 WDDM 提交抖动影响，P90 离散度高于大矩阵 |
| **Mode B (Batched)** | `1.83%` | `5.56%` | `1.85%` | `5.03%` | 批摊薄显著抑制单次主机唤醒噪声，双边离散度均稳定在 ~1.8% |
| **Mode C (Device-Side)** | `1.61%` | `5.20%` | `1.45%` | `7.37%` | 剥离主机等待后稳定度最佳，部分极短 Kernel 接近 `52 ns` 计数粒度导致相对百分比放大 |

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
我们在 `bench_norm_tensor_vs_onednn` 中将主表 `[2] bench_groupnorm` 与布局对照 `[2b] bench_groupnorm_layout_control` **作为两个独立测量批次执行**（独立 Arena 分配、独立预热；且 `[2]` BF16 采用 `reps = 15`，`[2b]` 采用 `reps = 10`）。因两次独立测量受 WDDM 主机调度抖动与批次数差异影响，**两表的 Mode A / B 绝对耗时与倍率存在轻微差异属正常批间波动**（例如 `GN_BF16` 在 `[2]` 为 Mode A `102.40 μs` / `21.80×`、Mode B `25.99 μs` / `78.49×`，在 `[2b]` 为 Mode A `119.00 μs` / `18.09×`、Mode B `29.55 μs` / `69.45×`；而设备侧 Mode C 两次仅差 ~0.5%：`38.33 μs` vs `38.54 μs`）：

| 数据类型 | oneDNN 布局组合 | Mode A (μs) | Mode B (μs) | Mode C (μs) | oneDNN 实现 (`impl_info_str`) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **BF16** | `tag::nchw + dst::nchw` (对照 `nchw`) | 2152.80 | 2052.11 | 2015.62 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::nchw + dst::any` | 2154.30 | 2048.29 | 2015.31 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::nChw8c + dst::any` | 3068.50 | 2625.06 | 2956.15 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::nChw16c + dst::any` | 3863.70 | 3700.38 | 3663.75 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::nhwc + dst::nhwc` | 4903.50 | 4805.82 | 4768.85 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::any + dst::any` | — | — | — | 不支持（oneDNN 禁止 `src_md = any`） |
| **F32** | `tag::nchw + dst::nchw` | 2440.90 | 2269.93 | 2198.96 | `ocl:ref:any` `[REF]` |
| **F32** | `tag::nhwc + dst::nhwc` | 10204.20 | 10058.28 | 9961.67 | `ocl:ref:any` `[REF]` |
| **对比 (`[2b]`)** | **Aurex `groupnorm_bf16` (`nchw`, 10 reps)** | **119.00** | **29.55** | **38.54** | `groupnorm_bf16` |
| **对比 (`[2b]`)** | **Aurex `groupnorm_f32` (`nchw`, 10 reps)** | **144.10** | **76.68** | **73.96** | `groupnorm_f32` |

**核心审计结论**：
1. Intel oneDNN 3.13.2 在 Arc A770 上对 `group_normalization_forward` **无论采用 `nchw`、`nhwc`、`nChw16c`、`nChw8c` 还是 `dst::any`，均全部回退到 `ocl:ref:any` 参考实现**；`tag::nchw` 已是 oneDNN 在该卡上最快的合法布局。
2. 统一 Mode B 批内 WAW Barrier 后，主表 `[2]` 中 `GN_BF16 4×256×56²` 的 Mode A 倍率为 `21.80×`、Mode B 为 `78.49×`、Mode C 为 `52.64×`；下表单独统计剔除全部 `13` 项 `[REF]` 后的 **Non-Reference Baselines** 子集。

---

## 5. 四大统计子集实测结果汇总

| 统计子集 | 测试数 | Mode A (Serialized, 主口径) | Mode B (Batched + WAW Barrier) | Mode C (Device-Side Timing) |
| :--- | :---: | :--- | :--- | :--- |
| **All Benchmarks** | `202` | **182W / 16T / 4L** · Geomean **`1.460×`** · Median `1.281×` | 161W / 33T / 8L · Geomean **`1.582×`** · Median `1.116×` | 130W / 19T / 53L · Geomean **`1.319×`** · Median `1.130×` |
| **Non-Reference Baselines** *(剔除 13 项 `ocl:ref:any`)* | `189` | **169W / 16T / 4L** · Geomean **`1.350×`** · Median `1.267×` | 148W / 33T / 8L · Geomean **`1.403×`** · Median `1.100×` | 119W / 19T / 51L · Geomean **`1.187×`** · Median `1.112×` |
| **Dense GEMM Only** *(纯 2D 稠密 BF16/FP16/INT8 矩阵乘)* | `49` | **39W / 9T / 1L** · Geomean **`1.229×`** · Median `1.186×` | 34W / 14T / 1L · Geomean **`1.172×`** · Median `1.066×` | 17W / 10T / 22L · Geomean **`1.012×`** · Median `0.988×` |
| **Compute-Intensive Kernels** *(GEMM/SwiGLU/BMM/MoE/Q8/Conv/Deconv)* | `94` | **77W / 14T / 3L** · Geomean **`1.232×`** · Median `1.180×` | 65W / 21T / 8L · Geomean **`1.184×`** · Median `1.065×` | 34W / 16T / 44L · Geomean **`0.986×`** · Median `0.983×` |

> **4096³ 标准稠密 GEMM 深度归因**：在 `4096³` BF16 / FP16（NN）上，Aurex 在 **Mode A**（`1.086×` / `1.097×`）与 **Mode B**（`1.118×` / `1.113×`）均胜过 oneDNN；在 **Mode C** 设备侧时间戳口径下，`oneDNN jit:xe_hp:gemm:any` 耗时 `1279.79 / 1266.88 μs` 对比 Aurex `1476.20 / 1467.55 μs`（`0.867×` / `0.863×`），说明超大方形 NN 矩阵上 Aurex 的端到端优势主要源自预录制 Level Zero 提交/同步链路开销低于 SYCL 调度链路，而 NT 大矩阵（`4096³ NT`: Mode C `1.011×` / `1.015×`）与中小尺寸矩阵 / SwiGLU / Batched Matmul 则在设备侧时间上同样保持领先。

> **Tier-3 单核融合与全局访存表述说明**：Domain-I 右侧 Tier-3 `.zebin` 融合对比中，消除的是中间张量在**全局内存（Global Memory）层面**的多次读出与写回；在工作集较小时部分中间读写原本可能命中片上 L3/LLC 而非全部穿透至物理 DRAM，因此文中统一表述为 **Eliminated Intermediate Global Memory Traffic（消除中间张量全局访存）**。
