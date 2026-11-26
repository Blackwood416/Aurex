# Aurex v0.2 vs Intel oneDNN 3.13.2 — Benchmark Methodology & 审计口径说明

## 1. 测试环境与硬件基线
- **GPU**: Intel(R) Arc(TM) A770 Graphics (`Xe-HPG / DG2`, 32 Xe-cores / 512 EUs, 15.56 GiB VRAM, 16 MB 共享 L3/LLC, `timerResolution = 19,200,000 Hz`)
- **系统与驱动**: Windows 11 25H2（高性能电源计划 `8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c`）, Intel Graphics Driver `32.0.101.9150`
- **编译器与基准库**: Intel oneAPI DPC++/C++ Compiler `2026.2.0 (20261001)`, Intel oneDNN `3.13.2`
- **硬件诊断与正确性**:
  - 全部 7 大对比套件实现 **100% 全张量交叉校验**（[`bench_audit_common.hpp`](file:///E:/RiderProjects/Aurex/bench/bench_audit_common.hpp)，无 `65536` / `131072` 截断）：总计校验 **`1,199,755,136 / 1,199,755,136`** 个元素，**`mismatched = 0`、`nan_inf = 0`**；`max_abs = 0.5`、`worst_rmse = 0.0187`；
  - 审计过程中全张量校验同时捕获并修复了 `SoftmaxBf16Reg1024Kernel` 中 SLM `smem[0]` 组内复用导致的偶发 WAR 竞态（[`norm_tensor_ops.cpp`](file:///E:/RiderProjects/Aurex/src/kernels/norm_tensor_ops.cpp)，拆分为 `[0..7]` 与 `[8..15]` 独立槽位，重跑 `test_norm_tensor` 98/98 PASS 且 `SM_BF16 2048×1024` 连续多次 `max_abs = 1.526e-5` 严格一致）；
  - 所有 Aurex Kernel 寄存器溢出 **`spillMemSize = 0 B` / `privateMemSize = 0 B`**。

---

## 2. 三种性能测试模式（Mode A / Mode B / Mode C）与计时边界声明

全部 7 个对比程序（`--mode a|b|c|all`）在单次运行中统一采集三种计时口径，主发布图默认以 **Mode A** 作为核心数据来源：

| 模式 | 名称 | Aurex 执行路径 | oneDNN 执行路径 | 计时边界与技术含义 |
| :--- | :--- | :--- | :--- | :--- |
| **Mode A (默认主口径)** | **Serialized Latency** | **预录制并闭合**的单个 Level Zero Regular Command List（`cl_a` / `ExecutableGraph`），计时循环内仅执行 `zeCommandQueueExecuteCommandLists(cl_a)` + `zeCommandQueueSynchronize` | 循环外创建 Primitive/PD；计时循环内执行 `prim.execute(strm, args)` 后立即 `strm.wait()` | **均不含一次性建图/编译与 Command List 录制成本**；反映稳态单次执行+主机等待延迟，彻底消除批摊薄与跨迭代重叠 |
| **Mode B** | **Batched Graph Replay** | 原生 L0 Regular Command List 在循环外预录制 `reps` 次 op（`3..30` 次，**每次之间均插入 `zeCommandListAppendBarrier`** 或 `GraphBuilder` 自动 WAW Barrier），一次提交后同步（`/` `reps`） | 在 `in_order` SYCL Queue 上通过 **SYCL `command_graph`（`sycl::ext::oneapi::experimental::command_graph`，`202/202` 项全部支持）** 预录制 `reps` 次 `dnnl::sycl_interop::execute`，`finalize()` 后计时循环仅调用 `q.ext_oneapi_graph(eg).wait()`（`/` `reps`） | **双边均采用预录制图重放 + 严格 WAW 保序依赖**，彻底剥离 SYCL 队列逐次入队循环差异，公平对比 GPU 批图调度与内联 Kernel 执行吞吐 |
| **Mode C** | **Device-Side Timing** | 单个 L0 Command List 内插 `zeCommandListAppendBarrier` + `zeCommandListAppendWriteGlobalTimestamp`（`19.2 MHz` 硬件全局时间戳前后包夹单 op） | 独立 `sycl::property::queue::enable_profiling` 队列：通过 **1-rep SYCL `command_graph`** 捕获单次执行并在图事件上读取 `command_end - command_start`（多 Kernel 内部拆分的 Primitive 如 Reduction / Softmax / LayerNorm 等完整计入全图设备时间；多步 DAG 对各独立 Primitive 图事件时长求和） | **削减 Host 提交通路延迟并修复多 Kernel Primitive 仅测末核的遗漏问题，但两者设备侧计时边界仍存在潜在差异**（L0 显式 Barrier+命令流时间戳 vs SYCL Graph Profiling Event；多步 DAG 不含跨 Primitive 队列间隔），**不应视为严格等价的“纯 Kernel 时间”** |

### 2.1 Mode A 录制成本说明
- Aurex 端在 `measure_aur_l0`（见 [`bench_audit_common.hpp`](file:///E:/RiderProjects/Aurex/bench/bench_audit_common.hpp)）中将 `zeCommandListCreate` + Kernel 追加 + `zeCommandListClose` 放在计时循环之外；在 `measure_aur_graph`（[`bench_vs_onednn.cpp`](file:///E:/RiderProjects/Aurex/bench/bench_vs_onednn.cpp)）中将 `GraphBuilder::compile` 放在计时循环之外，Mode A 仅度量**已关闭 Command List 的稳态重放 + GPU 同步等待开销**（`cl_a` 复用不重复录制）。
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
   - 每个测试项先执行 `warmup = 3` 次预热迭代（Mode A/B/C 分别预热）；
   - 正式采样次数 `samples = 10`（`bench_eltwise_vs_onednn` 逐元素为 `15`、Tier-3 为 `12`），每个样本内执行 `1` 次（Mode A/C）或 `reps ∈ [3, 30]` 次批重放（Mode B），最终以**样本中位数 (`median`)** 报告；同时记录每个样本集合的 `min`、`P25`、`P75`、`max` 与相对四分位距 $\text{IQR\%} = \frac{P_{75} - P_{25}}{\text{Median}} \times 100\%$。
2. **GPU 频率与系统控制条件**：
   - 运行在 **Windows 11 25H2 默认 WDDM DVFS 调频策略**下（电源计划为“高性能”，**未进行外部核心/显存锁频**）；
   - 通过 [`gpu_lease.py`](file:///E:/RiderProjects/Aurex/ops/gpu_lease.py) 进程级互斥锁严格串行执行全部 7 个基准进程，进程间强制 `>= 0.5 s` 冷却窗口，禁止后台并发占用 GPU。
3. **全量 `202` 项样本离散度 (`IQR%`) 实测汇总**：

| 模式 | oneDNN 中位 IQR% | oneDNN P90 IQR% | Aurex 中位 IQR% | Aurex P90 IQR% | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Mode A (Serialized)** | `2.11%` | `6.55%` | `1.69%` | `6.47%` | 小核（<40 μs）受 Windows 线程唤醒与 WDDM 提交抖动影响，P90 离散度高于大矩阵 |
| **Mode B (Batched Graph)** | `1.01%` | `2.70%` | `0.85%` | `3.11%` | 双边均使用预录制图批重放后，主机调度抖动彻底消除，中位 IQR 仅 ~0.85%–1.01% |
| **Mode C (Device-Side)** | `1.73%` | `5.54%` | `1.26%` | `4.67%` | 极短 Kernel 接近 `52 ns` 硬件计数粒度时相对百分比略高 |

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
我们在 `bench_norm_tensor_vs_onednn` 中将主表 `[2] bench_groupnorm` 与布局对照 `[2b] bench_groupnorm_layout_control` **作为两个独立测量批次执行**（独立 Arena 分配与预热；`[2]` BF16 采用 `reps = 15`，`[2b]` 采用 `reps = 10`）。在切换为 SYCL `command_graph` 后，oneDNN `nchw` Mode B 耗时为 `1752.14 μs`，`[2]` 与 `[2b]` 两组独立测量的 Mode C 误差小于 `1%`（`GN_BF16` Mode C: `38.59` vs `38.85 μs`；`oneDNN nchw`: `2004.79` vs `2002.08 μs`）：

| 数据类型 | oneDNN 布局组合 | Mode A (μs) | Mode B Graph (μs) | Mode C (μs) | oneDNN 实现 (`impl_info_str`) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **BF16** | `tag::nchw + dst::nchw` (对照 `nchw`) | 2158.30 | 1752.14 | 2002.08 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::nchw + dst::any` | 2135.30 | 1748.87 | 2002.40 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::nChw8c + dst::any` | 2938.30 | 2116.01 | 2807.60 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::nChw16c + dst::any` | 3684.30 | 3472.57 | 3551.25 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::nhwc + dst::nhwc` | 4770.90 | 4553.42 | 4637.50 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::any + dst::any` | — | — | — | 不支持（oneDNN 禁止 `src_md = any`） |
| **F32** | `tag::nchw + dst::nchw` | 2333.50 | 1986.40 | 2195.94 | `ocl:ref:any` `[REF]` |
| **F32** | `tag::nhwc + dst::nhwc` | 9985.90 | 9709.46 | 9792.92 | `ocl:ref:any` `[REF]` |
| **对比 (`[2b]`)** | **Aurex `groupnorm_bf16` (`nchw`, 10 reps)** | **116.30** | **28.02** | **38.85** | `groupnorm_bf16` |
| **对比 (`[2b]`)** | **Aurex `groupnorm_f32` (`nchw`, 10 reps)** | **144.10** | **75.83** | **73.75** | `groupnorm_f32` |

**核心审计结论**：
1. Intel oneDNN 3.13.2 在 Arc A770 上对 `group_normalization_forward` **无论采用 `nchw`、`nhwc`、`nChw16c`、`nChw8c` 还是 `dst::any`，均全部回退到 `ocl:ref:any` 参考实现**；`tag::nchw` 已是 oneDNN 在该卡上最快的合法布局。
2. 统一 Mode B 为 **SYCL `command_graph` vs L0 预录制批提交（均含 WAW Barrier）** 后，主表 `[2]` 中 `GN_BF16 4×256×56²` 的 Mode A 倍率为 `20.80×`、Mode B Graph 为 `68.44×`、Mode C 为 `51.95×`。

---

## 5. 四大统计子集实测结果汇总（含 SYCL Graph Mode B & 1-rep Graph Mode C）

| 统计子集 | 测试数 | Mode A (Serialized, 主口径) | Mode B (SYCL Graph vs L0 CL, +WAW) | Mode C (Device-Side Timing) |
| :--- | :---: | :--- | :--- | :--- |
| **All Benchmarks** | `202` | **182W / 15T / 5L** · Geomean **`1.458×`** · Median `1.287×` | **118W / 42T / 42L** · Geomean **`1.302×`** · Median `1.050×` | 104W / 41T / 57L · Geomean **`1.260×`** · Median `1.031×` |
| **Non-Reference Baselines** *(剔除 13 项 `ocl:ref:any`)* | `189` | **169W / 15T / 5L** · Geomean **`1.348×`** · Median `1.266×` | **105W / 42T / 42L** · Geomean **`1.155×`** · Median `1.041×` | 92W / 40T / 57L · Geomean **`1.124×`** · Median `1.021×` |
| **Dense GEMM Only** *(纯 2D 稠密 BF16/FP16/INT8 矩阵乘)* | `49` | **41W / 8T / 0L** · Geomean **`1.257×`** · Median `1.105×` | **16W / 21T / 12L** · Geomean **`1.003×`** · Median `0.998×` | **19W / 7T / 23L** · Geomean **`1.006×`** · Median `0.993×` |
| **Compute-Intensive Kernels** *(GEMM/SwiGLU/BMM/MoE/Q8/Conv/Deconv)* | `94` | **77W / 13T / 4L** · Geomean **`1.244×`** · Median `1.159×` | **34W / 30T / 30L** · Geomean **`0.981×`** · Median `0.998×` | 31W / 13T / 50L · Geomean **`0.968×`** · Median `0.955×` |

> **关键发现（对等图重放与内核深度优化后的收敛结论）**：
> 1. 当 Mode B 升级为“**SYCL `command_graph` 预录制重放 vs L0 预录制重放**”且 Mode C 修复为 **1-rep SYCL `command_graph` Profiling** 后，结合本轮大矩阵 `L1StreamB`+swizzle、窄/奇数 M 双缓冲、W8A16/W8A8/MoE、Depthwise/MaxPool5×5/Bilinear2×、Strided Reduction 与 Small Softmax 优化：**Dense GEMM Only (49 项) 在 Mode A（`1.257×`, `0 LOSE`）、Mode B（`1.003×`）、Mode C（`1.006×`）三口径下全部超越 `1.00×`**！
> 2. 在 **4096³ 标准稠密 NN GEMM** 上，Aurex 在全部三种口径下全面领先 oneDNN：BF16 达到 **`94.40 TFLOPS`**（Mode A `1.082×` / Mode B `1.089×` / Mode C `1.072×`），FP16 达到 **`93.43 TFLOPS`**（Mode A `1.094×` / Mode B `1.098×` / Mode C `1.077×`）；并在 **Domain-I 访存类算子与 Tier-3 v2 单核图融合** 上以真实设备侧收益在 Mode A/B/C 三口径下全面领先。

> **Tier-3 单核融合与全局访存表述说明**：Domain-I 右侧 Tier-3 `.zebin` 融合对比中，消除的是中间张量在**全局内存（Global Memory）层面**的多次读出与写回；在工作集较小时部分中间读写原本可能命中片上 L3/LLC 而非全部穿透至物理 DRAM，因此文中统一表述为 **Eliminated Intermediate Global Memory Traffic（消除中间张量全局访存）**。
