# Aurex v0.2 vs Intel oneDNN 3.13.2 — Benchmark Methodology &口径说明

## 1. 测试环境与软件栈
- **GPU**: Intel(R) Arc(TM) A770 Graphics (`Xe-HPG / DG2`, 32 Xe-cores / 512 XVEs, 15.56 GiB VRAM, 16 MB 共享 L3/LLC)
- **操作系统与驱动**: Windows 11 25H2, Intel Graphics Driver `32.0.101.9150`
- **编译器与基准库**: Intel oneAPI DPC++/C++ Compiler `2026.2.0 (20261001)`, Intel oneDNN `3.13.2`
- **代码基线**: Commit `2ad91cf`（全部 7 大 benchmark 套件通过 CPU 参考交叉校验，**`cross-check errors = 0`**，全核 **`spillMemSize = 0 B`** / **`privateMemSize = 0 B`**）

## 2. WIN / TIE / LOSE 统一判定阈值
全部 7 个对比程序（`bench_vs_onednn`, `bench_gemm_ext_vs_onednn`, `bench_norm_tensor_vs_onednn`, `bench_conv_pool_vs_onednn`, `bench_fp16_vs_onednn`, `bench_moe_quant_vs_onednn`, `bench_eltwise_vs_onednn`）采用一致的耗时比阈值：
$$\text{ratio} = \frac{t_{\text{oneDNN}}}{t_{\text{Aurex}}}$$
- **WIN**: $\text{ratio} \ge 1.03$
- **TIE**: $0.97 < \text{ratio} < 1.03$
- **LOSE**: $\text{ratio} \le 0.97$

在全部 202 项实测中：
- `171` 项为 `WIN` (`84.7%`)，`31` 项为 `TIE` (`15.3%`)，`0` 项为 `LOSE` (`0.0%`)。
- 其中 `191/202` 项加速比 $\ge 1.00\times$，另有 `11` 项位于 $[0.9726\times, 0.998\times]$ 持平区间内（`0 LOSE` 代表没有测试落入 `≤ 0.97×` 的落后阈值，不代表所有测试均绝对快于 oneDNN）。

## 3. Effective Bandwidth（有效带宽）与显存屋顶区分
- **实测物理显存流式带宽屋顶（512 MiB 基线）**：纯读取 `403.1 GB/s`（`float4`），纯写入 `464.6 GB/s`（`store`）。
- **Effective Bandwidth 定义**：$\text{Effective BW} = \frac{\text{Logical Read + Write Bytes}}{t_{\text{kernel}}}$。
- **工作集分层**：
  - **Large Working Sets（> 16 MB LLC）**：如 `BF16 GEMV 1×32768×2560` (`167.8 MB`)、`W8A16 GEMV lm_head` (`~414 MB`)、`LayerNorm 2048×4096` (`33.6–67.1 MB`) 等主受显存访问约束；读写混合算子一般分布在 `403.1–464.6 GB/s` 之间。
  - **Small Working Sets / Cache-Assisted（≤ 16 MB LLC）**：工作集小于 `16 MB` 共享 LLC（`4.1–12.8 MB`），其超出物理显存带宽的数值仅表示高逻辑有效带宽，反映局部复用与片上缓存辅助效应，并非突破物理 VRAM 极限；未额外采集硬件 LLC 命中率计数器，不直接断言 100% 缓存驻留。
  - **未归类低并发场景**：如 `Softmax F16 32×32768` 工作集仅 `4.2 MB` 但行数仅为 `32`，主要受并发度不足与行内归约延迟制约。

## 4. Tier-3 Single-Kernel DAG Fusion 对照路径
根据 `bench/bench_eltwise_vs_onednn.cpp` 实测实现：
- `Add+LayerNorm`：oneDNN 顺序执行 `binary::add` -> `mtmp` -> `layer_normalization_forward`（2 个 Primitive）；
- `Bias+GELU+Mul`：oneDNN 顺序执行 `binary::add` -> `mt1` -> `eltwise::gelu_tanh` -> `mt2` -> `binary::mul`（3 个 Primitive）；
- `Add+GeluErf+LN`：oneDNN 顺序执行 `binary::add` -> `mt1` -> `eltwise::gelu_erf` -> `mt2` -> `layer_normalization_forward`（3 个 Primitive）。
Aurex Tier-3 将上述子图编译为单一 `.zebin` Kernel，消除中间全局显存往返并减少 Kernel Dispatch 次数。
