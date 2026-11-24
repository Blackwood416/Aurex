# Aurex 项目交接文档（Round 23 / v0.2 收口后 · 2026-11-23）

> 本文件面向**下一位接手 Agent**。上一轮（Round 21）的交接只列了「建议实验」，本轮把其中最重要的两个实验（A7-256x128-CAB4、A8-DirectL1-A）**全部实现并实测**，结论是**两条都输给现有 A6 引擎**，因此最终提交回退到 A6 基线 + 删除死代码。请先读完第 4、5 节再动手，否则会重复已经付过代价的弯路。

---

## 1. 环境与硬约束（Windows 11 25H2 / PowerShell 5.1）

- **工作目录**：`E:\RiderProjects\Aurex`
- **硬件目标**：Intel Arc A770 (`0x56a0`, Xe-HPG / DG2, 512 EUs / 32 Xe-cores, 15.56 GiB VRAM, 16 MB L3, 192 KB L1/Xe-core, 128 KB SLM/Xe-core, 64 KB/WG SLM 上限, **16 个 SBID**)
- **工具链**：oneAPI 2026.2 (`icx-cl` / `ocloc`) + CMake + Ninja + Level Zero SDK `1.33.1` + oneDNN `3.13.2` + VTune 2026.6
- **PowerShell iron rule**：PowerShell 5.1 **严禁直接写 `&&`**，必须 `;` / `if ($?)`，或把 `&&` 放进 `cmd /c '...'` 内。
- **GPU 测试互斥**：并行派发多任务跑 GPU 时必须通过 `E:\RiderProjects\Arc-ISA-Research\ops\gpu_lease.py` 串行独占单卡。
- **A770 内核铁律**：
  1. `WG <= 128`，`spill == 0 B` 且 `priv == 0 B`（`KernelDiag` + `ocloc disasm` 双验证）；
  2. 单 WG `SLM <= 57,344 B`，双 WG/Xe-core 驻留需 `<= 49,152 B`；
  3. 严禁热路径 `>= 16 MB` 动态分配或动态 `zeEventPool`；
  4. 核参数 100% 活跃并由 `KernelRegistry::numKernelArgs` 断言，禁用 `local_accessor`；
  5. 有效流式写/读 cache hint = `L1=streaming, L2=uncached`（禁 `L1=uncached, L2=streaming`）。

### 1.1 两个必须知道的工具链陷阱（本轮代价惨重）

- **`KernelDiag` 的 `spill = 0 B` 不能证明真没溢出**：IGC 超出 256 GRF 时的溢出走 **scratch memory**，只体现为 ocloc 反汇编里的 `send.dc0`（`hword scratch block read/write`）成对出现，而 `spillMemSize` 依旧报 0。**任何寄存器吃紧的新内核都必须用 `ocloc disasm` 统计 `send.dc0`，要求内核内为 0（或 <= 2，与既有内核同量级）**。本轮 A7-CAB4 第一版就是这样「全部测试通过、KernelDiag 全绿、但慢 2 倍」。
- **内核注册表名字符串在不同 agent 的工具输出里可能显示成乱码**（harness 的显示层副作用，非源码内容）。判断内核身份请看 `build/isa_dump_*/` 的 `.zebin` 文件名与 `bench_vs_onednn` 打印的 dispatch 名，不要用乱码字符串反推源码。

---

## 2. 当前已验证基线（本次提交状态）

### 2.1 构建与正确性
- `.\build.ps1 -RunTests`：**14/14 PASS，0 errors，0 warnings**
- `KernelDiag`：全部激活内核 **`spill = 0 B`、`priv = 0 B`**
- `bench_vs_onednn.exe`（39 用例）：**`30 WIN | 2 TIE | 7 LOSE`，cross-check `errors = 0`（39/39）**
  - 对比文档里的 R21 记录（31/1/7）差异仅在 1.00x–1.03x 的边缘用例（32x2560x2560、128x32768x2560），属计时方差，不是回归。

### 2.2 关键用例当前实测（本轮最后一次全量运行，`build/bench_r23_final.txt`）

| 用例 | oneDNN 3.13.2 | Aurex | 比值 | 分发内核 |
|---|---:|---:|---|---|
| `512x2560x2560 (Qwen4)` | 107.78 us | 113.22 us (59.27 TF) | 0.95x | `gemm_bf16_grf256_sb24k_256x128` |
| `512x4096x4096 (Llama)` | 216.80 us | 248.98 us (69.00 TF) | 0.87x | `gemm_bf16_grf256_sb24k_256x128` |
| `1024x4096x4096 (LLM)` | 393.72 us | 460.82 us (74.56 TF) | 0.85x | `gemm_bf16_grf256_sb24k_256x128` |
| `2048x4096x2048 (wide)` | 368.32 us | 418.06 us (82.19 TF) | 0.88x | `gemm_bf16_grf256_sb24k_256x128` |
| `4096x4096x4096 (XL)` | 1622.43 us | 1762.33 us (77.99 TF) | 0.92x | `gemm_bf16_grf256_sb24k_256x128` |
| `512x4096x4096+BiSiLU` | 219.17 us | 249.12 us (68.96 TF) | 0.88x | `gemm_bf16_grf256_sb24k_256x128[bias+silu]` |
| `2048x3072x2048 (W pack)` | 295.36 us | 363.66 us (70.86 TF) | 0.81x | `gemm_bf16_btile192_grf256` |
| `128x32768x2560 (LMHd)` | 462.96 us | 456.88 us (47.00 TF) | 1.01x [TIE] | `gemm_bf16_grf256_db48k_128x256s_wg64` |

已 100% WIN 的类别：**SwiGLU MLP 4/4**、**INT8 GEMM 6/6**、**BF16 Decode GEMV 4/4**、**Softmax F32 4/4**、以及小/中尺寸 BF16 GEMM（S1 / S2 / FFN / oddM / BiSiLU / BiRes）。

---

## 3. 剩余差距的定性结论（本轮 VTune + ISA 已确认）

**Aurex 的差距不在缓存分块，而在 kernel 循环内部。** `2048x4096x2048` 的 VTune `gpu-hotspots`：

| 指标 | Aurex A6 | oneDNN gemm_kernel |
|---|---:|---:|
| XVE Active / Stalled | 49.1% / 47.3% | 50.2% / 42.4% |
| XMX active | 67.9% | 71.4% |
| L3 read BW | 838.4 GB/s | 1220.8 GB/s |
| DRAM read BW | 58.3 GB/s | 121.5 GB/s |

→ Aurex 的 L2/L3 复用**已优于或等于 oneDNN**（DRAM 读更少），差距来自：

1. **`dpasw` burst 被 IGC 打断**：Aurex 主循环里 `send.slm` / `send.ugm` / `sync.nop` / `sync.allwr` 夹在 `dpasw` 之间，把连续 `dpasw` 切成 4 条一组的小 `{Atomic}` 宏，**每个宏头部带一条 dummy `dpasw null:f`**。A6 约 15%（128 真/19 假），Btile192 约 18%（96/17），而 oneDNN gemmstone 几乎为 0（它发超长不间断 `dpasw` 宏）。`SwiGLU_256x128` 用同样的 256x128 寄存器/瓦片但只有 8%（64/5），证明**驱动因素是同源发射顺序，不是瓦片形状**。
   - 重要更正：**宏长度本身不是原因**，A6 里也存在 len=8、len=13 的无 dummy 长宏；真正原因是**宏被打断**。
2. **同步指令过量**：等效每 `BK=16` 块 Aurex 约 **11.75 条 sync**（31 `sync.nop` + 10 `sync.allwr`），oneDNN 约 **2.06 条**。
3. **`mov` 打包开销**：A6 每 `BK=32` 约 **47.5 条 mov**（期望约 24），来自「为了凑 4 条 64-bf16 SLM store 而复制寄存器」；且 B 瓦片被拆成 **8 条 32 B `send.slm`**，oneDNN 的是 **1 条 128 B store**。
4. **每 dpasw 平均指令数**：A6 约 5.38（689 ins / 128 dpasw）；`SwiGLU_256x128` 更轻。

---

## 4. 本轮（R22/R23）已实现并实测的三个实验 —— 全部失败，**不要再重做**

### 4.1 A7-256x128-CAB4（48 KB / 4-buffer / BK=16 / split-barrier）
- 设计：`256x128`、`WG=32 (8x4)`、`GRF=256`、4 × 12 KB = 48 KB SLM 环（A 8 KB + B 4 KB per stage）、`sbar_signal()` 放在 16 个 `dpasw` 之前、`sbar_wait()` 之后、40 GRF 双拷贝 `BK=32` A + 双拷贝 `BK=16` B 全局暂存。
- **实测轨迹（同一 shape `2048x4096x2048`）**：
  1. 首版：**890 us（约 2× 慢）**，判据 `send.dc0 = 48`（主循环内）→ **GRF 溢出到 scratch**；
  2. 折叠 8 个 A 行指针为 2 个 + `bp0/bp1` → 仍 773.96 us，`send.dc0 = 48`（无效）；
  3. 48-GRF 双缓冲操作数改成 32-GRF 方案（A 双缓冲、B 单份 `run_dpasw_01/23` 复用）→ **444.90 us（77.23 TF，0.83x）**，`send.dc0 = 0`（scratch 溢出消除）；
  4. 重排 substep（`store_stage → slm_load_b23/a → 全局 load` 全部在 `run_dpasw_01` 之前）+ 恢复 8 个 A 指针 → **463.56 us（0.79x）**，仍 11 dummy/64 dpasw。
- **结论**：`BK=16` 四缓冲 split-barrier **本身不带来任何收益**，最好情况只是与 A6 打平（444.90 vs A6 约 418–437 us）。ISA 显示它仍被切成「1 dummy + 4 真 dpasw」的小宏（每 64 真 dpasw 有 11–12 dummy），且 `mov` 123 / `send.slm` 52 / 427 条指令（6.67 ins/dpasw）比 A6 更重。
- 代码状态：**已从仓库删除**（未路由，纯死码）。

### 4.2 A8-256x128-DirectL1A（A 直读 L1 + 仅 B 进 16 KB SLM）
- 设计：A 不进 SLM（每线程 16 条 `block_load<bf16,16>` = 32 B 半 cacheline），B 双 stage 16 KB SLM；意图是干掉 A 的 `send.slm` 写/读与重排 mov。
- **实测**：`2048x4096x2048` **464.94 us（0.79x）**、`512x4096x4096` **291.27 us（0.74x）** —— 明显慢于 A6（418–428 us / 249–292 us）。ISA：主循环 306 条 / 32 真 dpasw（**9.56 ins/dpasw**），`mov 81`、`addc 34`、`add3 34`、`send.ugm 34`、`sync.nop 33`。
- **结论**：与理论预估一致（A 走 L1 需 16 条 32 B 半 cacheline `send.ugm` + 重排 mov；而 SLM 中继只要 12 条 send + 16 条 mov），**Direct-L1-A 是「用更多内存指令换更少 barrier」，净输**。此外 `dpasw<8,8>` 在融合 EU 上奇偶线程共享 A 操作数（一线程供 16 行、伙伴供另 16 行，各自 4 行写入 512 B 行片），**mov 打包无法消除**。
- 代码状态：**已从仓库删除**。

### 4.3 A6 自身「均衡 6+6 全局 load + ks=1 预取」重写
- 改动：把 A6 `step_stage` 改成「`ks=1` 的 SLM 预读全部藏到 `ks=0` 的 `dpasw_23` 之后」，试图把峰值活跃 SBID 压到 12–14 并做到零周期 fence。
- **实测**：`2048x4096x2048` **556.78 us（0.66x）**，`send.dc0 = 48`（主循环 37）→ 又一次 scratch 溢出，且 19 dummy/128 dpasw。**已完整回退**。

---

## 5. 累积的「已验证失败 / 禁止重复尝试」清单

| 方向 | 结论 | 证据 |
|---|---|---|
| `dpas<8,8>` 替代 `dpasw<8,8>`（大矩阵） | 更糟：dummy 更多、A SLM 读翻倍，`2048x4096x2048` -12.4% | R20 |
| `WG=64` 替代 `WG=32` | 明显更差：单 WG/Xe-core 无法交错隐藏 barrier | R20 |
| `esimd::prefetch` | +~50 条地址 ALU、SBID 冲突、L1 驱逐 | R19/R20 |
| `esimd::simd` 运行期下标 | 破坏 SROA → `priv = 576–1088 B` 栈溢出 | R19 |
| 3-buffer `CAB3` 动态轮换（`4 % 3 != 0`） | 破坏地址消歧 + 精度错误 | R20 |
| **A7 四缓冲 BK=16 CAB4（48 KB，split barrier）** | 最好仅与 A6 平（444.90 us），重排后更差（463.56 us） | **R22，见 4.1** |
| **A8 Direct-L1-A + B-only 16 KB SLM** | 0.74x–0.79x，`9.56 ins/dpasw` | **R22，见 4.2** |
| **A6 内部把 ks=1 SLM 预读提前到 dpasw 中间** | scratch 溢出 + 0.66x | **R22，见 4.3** |
| 只折叠 A/B 指针来省 GRF | 无效，反而 +30 `addc` +32 `add3` | R22 |
| 靠 `KernelDiag.spill==0` 判断无溢出 | 假阴性（scratch 溢出不可见） | R22 |

---

## 6. 建议的下一步（按「投入产出比 × 证据强度」排序）

> 原则：**不要再改「谁进 SLM」这类分块结构**（第 4 节已两次证伪）；能动的只有 **循环体内指令的形态与顺序**。

1. **（最高）把 B 瓦片的 8×32 B `send.slm` 换成 1×128 B store**
   - 依据：oneDNN 每个 B 瓦片 1 条 128 B store，A6 是 8 条 32 B（且为此多付 ~23 条 mov）。
   - 做法：让 8 个线程各写 N 瓦片的一段 128 B，或用 `slm_block_store<uint32_t, 32>` 单次写满一整块 4 个 32 B 片；同时把 `p0/p1` 的两段 `select<32,2>` 打包改成一次 `bit_cast_view<uint32_t, 64>`（若对齐允许）。
   - 判据：主循环 `send.slm` 从 52 降到 <= 26、`mov` 从 123 降到 <= 90，且 `send.dc0 == 0`；`2048x4096x2048` 目标 <= 400 us。
2. **让 `dpasw` burst 真正连续**：把 `store_part2 + do_load_b` 整体移到 `run_dpasw_01` **之前**（与现有 `store_part1` 合并为一次前置块），`slm_fence_group()` 与 `sbar_signal()` 紧随其后，使 16 条 `dpasw` 之间只剩 `dpasw`；
   - 注意：已验证「只把 `sbar_signal` 提前」不够（4.1 步骤 4），必须同时清掉夹在中间的 `send`；
   - 判据：`dummy/real` 从 19/128 降到 <= 6/128；若 `send.dc0` 抬头立刻回退（说明 SBID/GRF 又不够）。
3. **`512x2560x2560 (Qwen4)`（现 0.95x，仅差 5.4 us）**：`256x128` 在该 shape 只有 `2×20 = 40 WG < 64` 双驻留槽。加一个 **`128x160`**（`4×16 = 64 WG`，`WG=32`，8x4）或 **2-way Split-K**。这条**从未试过**，是本轮唯一「低风险、判据明确」的结构性机会。
4. **`BF16_PACK 2048x3072x2048 (W pack)`（0.81x，Btile192）**：主循环 `dummy dpasw` 17.7%（17/96）。可试 **A-outer 发射顺序**（`run_dpasw_12` 改成按 A 累加器分组，而不是按 `b0→b1→b2` 相邻），以及 B 的 4-stage GRF lookahead（B 已有 3–4 份 GRF 预算）。注意 `pack_b_btile192_bf16` 必须与 `bf16_gemm_fast_body<2>` 兼容，别单独改打包布局。
5. **`128x32768x2560 (LMHd)`（1.01x TIE）**：把 `D2-128x256` 的 `BK=16` 升到 `BK=32`（barrier 减半）；小改动、直接可测。

---

## 7. 死代码清理状态

本次提交**已删除**（`src/kernels/gemm_bf16_grf256.cpp` 从 3397 行降到约 1830 行）：

- `choose_swizzle_256x256` + `bf16_gemm_256x256_wg64_body` + `Bf16Gemm256x256{NoExtra,Bias,Res,BiasRes}` + 全部 `Mode == 4` 分发分支（eager / L0）；
- `bf16_gemm_128x128_db32k_wg64_body` + `Bf16Gemm128x128Wg64{NoExtra,Bias,Res,BiasRes}` + 全部 `Mode == 5` 分发分支；
- 本轮实验的 `bf16_gemm_256x128_cab4_body`（A7）与 `bf16_gemm_256x128_direct_a_body`（A8）。

`select_grf256_mode` 现在只会返回 **0 / 1 / 2 / 3 / 6**，与分发表一一对应。剩余的 `Mode == 6`（`128x256` LM-head）与 `Mode == 3`（`64x64`）均在用，勿删。

---

## 8. 常用一键验证命令（PowerShell 5.1）

```powershell
# 14 项单元测试（期望 14/14 PASS、0 warnings）
.\build.ps1 -RunTests

# oneDNN 39 用例头对头（期望 30 WIN | 2 TIE | 7 LOSE，errors=0）
cmd /c 'call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" --force >nul 2>&1 && E:\RiderProjects\Aurex\build\bench_vs_onednn.exe'

# 只跑某个用例（VTune/迭代用）
cmd /c 'call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" --force >nul 2>&1 && E:\RiderProjects\Aurex\build\bench_vs_onednn.exe --filter "2048x4096x2048" --mult 2'

# dump .zebin + 反汇编 + scratch 溢出检查（新内核必做）
$env:AUREX_DUMP_ISA_DIR='E:\RiderProjects\Aurex\build\isa_dump_r24'
New-Item -ItemType Directory -Force -Path $env:AUREX_DUMP_ISA_DIR | Out-Null
cmd /c 'call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" --force >nul 2>&1 && E:\RiderProjects\Aurex\build\bench_vs_onednn.exe --filter "2048x4096x2048"'
$z = (Get-ChildItem $env:AUREX_DUMP_ISA_DIR -Filter '*_e0.zebin').FullName
New-Item -ItemType Directory -Force -Path build\isa_disasm_r24 | Out-Null
cmd /c "call `"C:\Program Files (x86)\Intel\oneAPI\setvars.bat`" --force >nul 2>&1 && ocloc disasm -file `"$z`" -device dg2 -dump build\isa_disasm_r24"
Select-String -Path build\isa_disasm_r24\*.asm -Pattern 'send.dc0'   # 必须为 0（或 <= 2）

# 回归归档
.\build\bench_aurex_mvp.exe
.\build\bench_aurex_v02.exe
```

ISA 统计小抄（判断优化是否真的生效）：主循环内 `dpasw`（真/`null:f` 假）、`send.slm`、`mov`、`sync.nop`、`sync.allwr`、`send.ugm`、`send.dc0` 七类计数，以及 `len/real_dpasw`（每 dpasw 指令数）。A6 基线：128 真 / 19 假、`send.slm 52`、`mov 123`、`sync.nop 31`、`sync.allwr 10`、5.38 ins/dpasw。

---

## 9. 项目方向（未变）

Aurex 的定位仍是 **Aila 推理引擎的硬件执行体**：用 `add_subdirectory` + `target_link_libraries(... PRIVATE Aurex::aurex)` 接入 Aila，替换 oneDNN 的 matmul / post-op 路径，端到端对比 Qwen3 / Qwen3.5 / Qwen4Exp 的 token 延迟与 prefill 吞吐。上面 7 个 LOSE 全部集中在「大 M 的 RowMajor BF16 GEMM」，而真实推理里 prefill 恰好走这批形状 —— 这也是为什么第 6 节的 1、2 两条仍值得再攻一轮；但**若一两轮内仍无进展，直接转向 Aila 集成**（Domain-I 与融合路径已全面 WIN，收益更确定）。
