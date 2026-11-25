# Aurex v0.2 vs Intel oneDNN 3.13.2 — Benchmark Methodology & 审计口径说明

## 1. 测试环境与硬件基线
- **GPU**: Intel(R) Arc(TM) A770 Graphics (`Xe-HPG / DG2`, 32 Xe-cores / 512 EUs, 15.56 GiB VRAM, 16 MB 共享 L3/LLC, `timerResolution = 19,200,000 Hz`)
- **系统与驱动**: Windows 11 25H2, Intel Graphics Driver `32.0.101.9150`
- **编译器与基准库**: Intel oneAPI DPC++/C++ Compiler `2026.2.0 (20261001)`, Intel oneDNN `3.13.2`
- **硬件诊断与正确性**:
  - 全部 7 大对比套件实现 **100% 全张量交叉校验**（`bench_audit_common.hpp`，无 `65536` / `131072` 截断）：总计校验 **`1,199,755,136 / 1,199,755,136`** 个元素，**`mismatched = 0`、`nan_inf = 0`**；
  - 所有 Aurex Kernel 寄存器溢出 **`spillMemSize = 0 B` / `privateMemSize = 0 B`**。

---

## 2. 三种性能测试模式（Mode A / Mode B / Mode C）

全部 7 个对比程序（`--mode a|b|c|all`）在单次测试中统一采集三种计时口径：

| 模式 | 名称 | Aurex 执行路径 | oneDNN 执行路径 | 技术含义 |
| :--- | :--- | :--- | :--- | :--- |
| **Mode A (默认主口径)** | **Serialized Latency** | 单次 `zeCommandQueueExecuteCommandLists(cl_single)` 后立即 `zeCommandQueueSynchronize` | 单次 `prim.execute(strm, args)` 后立即 `strm.wait()` | 严格串行完成语义，消除批次摊薄与跨迭代重叠，作为主展示图默认数据来源 |
| **Mode B** | **Batched Throughput** | 原生 Level Zero Regular Command List 批量录制 `reps` 次 op 并一次提交（`/` `reps`） | 在 `in_order` SYCL Queue 上循环提交 `reps` 次 `prim.execute` 后 `strm.wait()`（`/` `reps`） | 展示批提交流水线吞吐与 Aurex 原生 L0 调度开销优势 |
| **Mode C** | **GPU Device Execution Time** | L0 Command List 内插 `zeCommandListAppendWriteGlobalTimestamp`（`19.2 MHz` 硬件全局时间戳，前后加 Barrier） | 独立启用 `sycl::property::queue::enable_profiling` 的队列，读取 `sycl::event` 的 `command_end - command_start`（多步 DAG 求和各 Primitive 事件） | 尽可能剥离 Host Runtime 与 Dispatch 开销，呈现纯设备端 Kernel 性能对比 |

### 统一 WIN / TIE / LOSE 判定阈值
$$\text{ratio} = \frac{t_{\text{oneDNN}}}{t_{\text{Aurex}}}$$
- **WIN**: $\text{ratio} \ge 1.03$
- **TIE**: $0.97 < \text{ratio} < 1.03$
- **LOSE**: $\text{ratio} \le 0.97$

---

## 3. oneDNN 实现审计与 GroupNorm 布局对照实验

### 3.1 `oneDNN pd.impl_info_str()` 全量普查
在全部 `202` 个测试用例中，审计记录了每一项 oneDNN Primitive 的实际实现：
- **189 项（Non-Reference）**：命中 oneDNN 硬件优化或 JIT 内核（如 `jit:xe_hp:gemm:any`、`jit:gemm:any`、`jit:ir`、`conv:any+jit:ir`、`ocl:reusable:vectorized`、`ocl:xe`、`ocl:xe:any`、`ocl:combined`、`ocl:atomic`、`ocl:simple:any`、`reorder+postops`）。
- **13 项（Reference Fallback `[REF]`）**：命中 oneDNN OpenCL 参考实现 **`ocl:ref:any`**：
  - `GroupNorm` 全部 `6` 项（4 BF16 + 2 F32）
  - `Pooling2D` 全部 `4` 项
  - `Resample2D` 全部 `3` 项

### 3.2 GroupNorm 布局对照实验（`GN_BF16` & `GN_F32` `4×256×56×56 G32`）
针对早前 Mode B 中 `GN_BF16 4×256×56²` 出现 `~169×` 的现象，我们在 `bench_norm_tensor_vs_onednn` 新增了 `[2b] GroupNorm Layout Control Experiment`：

| 数据类型 | oneDNN 布局组合 | Mode A (μs) | Mode B (μs) | Mode C (μs) | oneDNN 实现 (`impl_info_str`) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **BF16** | `tag::nchw + dst::nchw` (原测试基准) | 2164.30 | 1961.77 | 2014.89 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::nchw + dst::any` | 2139.60 | 1959.59 | 2015.52 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::nChw8c + dst::any` | 2919.10 | 2384.57 | 2819.38 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::nChw16c + dst::any` | 3713.90 | 3603.78 | 3563.54 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::nhwc + dst::nhwc` | 4801.90 | 4684.68 | 4649.90 | `ocl:ref:any` `[REF]` |
| **BF16** | `tag::any + dst::any` | — | — | — | 不支持（oneDNN 禁止 `src_md = any`） |
| **F32** | `tag::nchw + dst::nchw` | 2337.90 | 2238.83 | 2211.56 | `ocl:ref:any` `[REF]` |
| **F32** | `tag::nhwc + dst::nhwc` | 9907.20 | 9935.26 | 9824.90 | `ocl:ref:any` `[REF]` |
| **对比** | **Aurex `groupnorm_bf16` (`nchw`)** | **103.00** | **14.84** | **38.54** | `groupnorm_bf16` |
| **对比** | **Aurex `groupnorm_f32` (`nchw`)** | **158.80** | **36.12** | **73.80** | `groupnorm_f32` |

**核心审计结论**：
1. Intel oneDNN 3.13.2 在 Arc A770 上对 `group_normalization_forward` **无论采用 `nchw`、`nhwc`、`nChw16c`、`nChw8c` 还是 `dst::any`，均全部回退到 `ocl:ref:any` 参考实现**；`tag::nchw` 已是 oneDNN 在该卡上最快的合法布局（`nhwc` 反而慢 2.2×–4.2×）。
2. 在 Mode B 下因批次分摊提交开销放大，出现了 `169×` 的表面倍率；切换为 **Mode A** 后为 `20.82×`，**Mode C** 纯 GPU 时间为 `51.53×`，并在下表单独统计了剔除全部 `13` 项 `[REF]` 后的 **Non-Reference Baselines** 子集。

---

## 4. 四大统计子集实测结果汇总

| 统计子集 | 测试数 | Mode A (Serialized, 主口径) | Mode B (Batched) | Mode C (GPU Timestamp) |
| :--- | :---: | :--- | :--- | :--- |
| **All Benchmarks** | `202` | **179W / 12T / 11L** · Geomean **`1.422×`** · Median `1.285×` | 169W / 28T / 5L · Geomean **`1.676×`** · Median `1.139×` | 131W / 22T / 49L · Geomean **`1.312×`** · Median `1.130×` |
| **Non-Reference Baselines** *(剔除 13 项 `ocl:ref:any`)* | `189` | **166W / 12T / 11L** · Geomean **`1.315×`** · Median `1.265×` | 156W / 28T / 5L · Geomean **`1.461×`** · Median `1.131×` | 121W / 21T / 47L · Geomean **`1.180×`** · Median `1.118×` |
| **Dense GEMM Only** *(纯 2D 稠密 BF16/FP16/INT8 矩阵乘)* | `49` | **38W / 6T / 5L** · Geomean **`1.164×`** · Median `1.135×` | 34W / 13T / 2L · Geomean **`1.167×`** · Median `1.062×` | 18W / 10T / 21L · Geomean **`1.024×`** · Median `1.007×` |
| **Compute-Intensive Kernels** *(GEMM/SwiGLU/BMM/MoE/Q8/Conv/Deconv)* | `94` | **75W / 10T / 9L** · Geomean **`1.203×`** · Median `1.148×` | 69W / 20T / 5L · Geomean **`1.212×`** · Median `1.080×` | 36W / 18T / 40L · Geomean **`0.989×`** · Median `0.999×` |

> **4096³ 标准稠密 GEMM 深度归因**：在 `4096³` BF16 / FP16（NN）上，Aurex 在 **Mode A**（`1.08×` / `1.09×`）与 **Mode B**（`1.11×` / `1.12×`）均胜过 oneDNN；但在 **Mode C** 纯 GPU 设备时间下，`oneDNN jit:xe_hp:gemm:any` 耗时 `1277.9 / 1270.2 μs`（`~107.6 TFLOPS`）对比 Aurex `1473.3 / 1461.4 μs`（`~93.6 TFLOPS`，`0.87×`），说明 Aurex 的端到端优势部分源自更低的 Level Zero 提交/同步开销（`~112 μs` vs SYCL `~435 μs`），而中小尺寸矩阵（如 `1024×1536×512`、`512×2560²`、`300×2560×1024`、`SwiGLU`、`4D QKT/PV BMM`）则在 **Mode C 纯 GPU 时间上同样胜出（`1.01×–2.42×`）**。
