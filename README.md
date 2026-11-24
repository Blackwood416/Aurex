# Aurex

**Aurex** (*Aurum* + *Xe / Extreme*) is a zero-descriptor-tax, Level Zero & ESIMD native GPU operator library and graph execution runtime built specifically for **Intel Arc (Xe-HPG / DG2)** GPUs on Windows 11 / oneAPI 2026.2+.

Designed as the hardware body to pair with the **Aila** inference engine — replacing `oneDNN`'s descriptor overhead, implicit format reorders, and limited trailing post-ops with hand-tuned ESIMD/SYCL kernels, native Level Zero execution, and a cached Tier-3 Domain-I DAG fusion compiler.

## Architectural Pillars (Empirically Derived from Arc-ISA-Research P1–P14)

1. **Tier-1 Control-Plane Execution (`aurex::GraphBuilder` / `ExecutableGraph`)**:
   - Compiles recorded operator graphs directly into closed **native Level Zero Regular Command Lists** (`zeCommandListClose` + `zeCommandQueueExecuteCommandLists`), using `zeCommandListAppendBarrier` (avoiding per-node `zeEvent` ~2x tax) and fixed-address `GraphControl` indirect scalar tables for zero-rebuild dynamic replays (`~0.484 us/edge` hardware launch gap, 1-replay break-even).
   - Greedy liveness interval allocator packing virtual intermediates into a caller-owned `DeviceArena`.
2. **Tier-2 Domain-II Matrix Fusion (`gemm_bf16.cpp`, `gemm_bf16_grf256.cpp`, `gemm_int8.cpp`, `quant_int4_nf4.cpp`)**:
   - Hand-tuned, spill-free **ESIMD XMX `dpasw<8,8>`** cores (`64 B` coalesced staging/epilogue, bit-swapped SLM A layout, peeled K-loop, full-wave `32`-WG `int8 BK=64 BN=192`, `GEMM_SWIZZLE=2`) supporting zero-prepack `RowMajor`, `Btile192`, and all 6 static C++20 Epilogues.
   - **Dual-tile horizontal-fused `SwiGLU` GEMM** (`BM=128, BN=128, WG=128, SLM=48 KB`): shares `A` in SLM and computes `SiLU(A@W_gate)* (A@W_up)` in GRF with zero intermediate DRAM round-trips; automatically fused by `GraphBuilder::compile()` from `gemm -> bias/silu` + `gemm -> mul`.
   - **Wide-grid `S2+` (`2048×2304+`) `grf256` multi-resident ESIMD path** (`BM=256, BN=128, WG=32, TM=32, TN=32`, per-kernel `sycl::ext::intel::experimental::grf_size<256>`, `48 KB` SLM -> 2 WGs/DSS co-resident).
   - **Boundary-guarded ESIMD XMX `dpasw<8,8>` tiled tail kernels** (`BM=64, BN=64, WG=32`) for arbitrary unaligned shapes (replacing scalar fallbacks for `bf16`, `int8`, `SwiGLU`, and `4-bit` GEMMs).
   - **Prologue-fused `NF4` / `INT4Sym` weight-only ESIMD XMX `dpasw<8,8>` GEMM** (`BK=64` aligned to `group_size=64`, `16 B` OWord loads + SIMD16 `slm_gather` NF4 LUT lookup, zero external dequant buffer).
3. **Direction-A Aila Core Operators (`sdpa_bf16.cpp`, `domain1_bf16_ops.cpp`, `quant_int4_nf4.cpp`)**:
   - **`bf16` Decode SDPA (`SDPA_ORDER=1`)**: round-robin K/V scan + cross-pass-safe SLM `float4` reduction (`group_local_memory_for_overwrite`, zero `local_accessor` L0 ABI drift), native GQA (`1:1`, `2:1`, `4:1`, `12:1`), `D=64/128/256` + generic fallback, arbitrary tail `seq_len`.
   - **`bf16` Prefill SDPA**: two-sided safe Online-Softmax FlashAttention with GQA and Causal early exit.
   - **`bf16` RMSNorm / FusedAddRMSNorm** (auto-fused in `GraphBuilder`), **RoPE** (full & partial rotary, Aila half-rotation), **BF16 GEMV** (`[M, K]` row-major, `rows=1..4` weight reuse), and **NF4 / INT4Sym GEMV** (Aila `Bnb4BitLinear` nibble & LUT exact match).
4. **Tier-3 Generic Domain-I DAG Fusion Compiler (`aurex::Tier3FusionCompiler`, `tier3_fusion.cpp`)**:
   - Automatically clusters arbitrary contiguous Domain-I pointwise / 1D-broadcast / trailing row-reduction (`RMSNorm`, `Softmax`) subgraphs into a single coalesced OpenCL-C kernel during `GraphBuilder::compile()`.
   - In-process `ocloc64.dll` (`oclocInvoke -spv_only -device dg2`, with `ocloc.exe` fallback) $\rightarrow$ `zeModuleCreate(ZE_MODULE_FORMAT_IL_SPIRV)` $\rightarrow$ `zeModuleGetNativeBinary` persisted to SHA-256 disk cache (`.zebin`) for zero-JIT `ZE_MODULE_FORMAT_NATIVE` reload, directly injected into Tier-1 Regular Command Lists.
5. **Explicit Hardware Copy Engine (`ordinal 1`) & Zero-Cliff Memory Pools (`Context`, `memory.hpp`)**:
   - Dedicated `ordinal 1` (`COPY`-only) Immediate Command List preserving true Compute+Copy hardware overlap (`91.6%–99.95%`), `DeviceArena`, `PinnedHostBuffer`, `UncachedHostBuffer` (TDR-calibrated `max_spins_for_ms` + `DoorbellBlock`), and static `EventPool`.

## Build & Verify (Windows 11 + oneAPI 2026.2 + Level Zero SDK 1.33.1)

```powershell
.\build.ps1 -RunTests -RunBench
```

CMake integration (e.g., from **Aila**):

```cmake
add_subdirectory(path/to/Aurex aurex_build)
target_link_libraries(your_target PRIVATE Aurex::aurex)
```

## Verified GPU Results (Intel Arc A770, Windows 11 25H2, oneAPI 2026.2, Level Zero SDK 1.33.1)

- **Correctness Suites (14/14 groups PASS, 0 errors, 0 build warnings)**:
  - `test_aurex_mvp.exe`: **7/7 PASS (`0 errors`)** — L0 topology, `DeviceArena`, `EventPool`, `bf16`/`int8` GEMM + Epilogues + ESIMD tiled tail, Domain-I `f32`, `GraphBuilder` auto-fusion + `GraphControl`, `ordinal 1` Copy Engine overlap, TDR doorbell.
  - `test_aurex_v02.exe`: **7/7 PASS (`0 errors`)** — `bf16` Decode SDPA (`ORDER=1`, GQA up to `12:1`, `D=64/128/256/48`), Prefill SDPA (Causal/Bidi + GQA), `bf16` RMSNorm/FusedAddRMSNorm/RoPE/GEMV, `NF4`+`INT4Sym` GEMV & ESIMD XMX GEMM, Dual-Tile `SwiGLU` GEMM (aligned/odd/packed/6→1 auto-fusion), `S2` `grf256` + unaligned large `bf16`/`int8` ESIMD tiled tail, and Tier-3 Generic Domain-I DAG Fusion (5-op pointwise + 4-op `GELU+RMSNorm` reduction + `.zebin` persistent disk cache).
- **v0.2 Benchmark Suite (`bench_aurex_v02.exe`, 2 independent runs, steady-state batched & 1-shot)**:
  - `bf16` Decode SDPA (`SDPA_ORDER=1`, `BH=128, S=2048, D=128`, `134.2 MB` KV):
    - 1-shot L0 Regular Replay: **`437.10 / 439.00 us`** (`305.7–307.1 GB/s`)
    - 10×-batched L0 Regular Replay: **`347.40 / 347.75 us`** (**`385.9–386.0 GB/s`**, **`95.7%–95.8%`** of 403.1 GB/s DRAM roof!)
  - Decode GEMV `4096×4096` (20×-batched L0 Regular List, `group_size=64`):
    - `bf16` (`rows=1`, `33.6 MB`): **`100.51 / 100.68 us`** (`333.3–333.9 GB/s`)
    - `NF4` (`rows=1`, `9.4 MB`): **`40.13 / 40.23 us`** (`234.6–235.2 GB/s`, **`2.50×–2.51×`** vs `bf16`); `rows=4`: **`47.83 / 47.87 us`** (**`11.96 us/tok`**)
    - `INT4Sym` (`rows=1`, `9.4 MB`): **`27.73 / 29.03 us`** (**`325.1–340.4 GB/s`**, **`3.47×–3.62×`** vs `bf16`)
  - 4-Bit Weight-Only ESIMD XMX `dpasw` GEMM `512×4096×4096` (5×-batched, zero dequant buffer):
    - `gemm_nf4_fast_dpasw`: **`763.92 / 764.08 us`** (**`22.48–22.49 TFLOPS`**)
    - `gemm_int4_fast_dpasw`: **`699.10 / 706.56 us`** (**`24.31–24.57 TFLOPS`**)
  - Dual-Tile Horizontal-Fused `SwiGLU` GEMM `1024×1536×1024` (10×-batched L0 List):
    - Unfused (`4` kernels): `161.61 / 161.73 us` (`39.83–39.86 TFLOPS`) $\rightarrow$ Auto-Fused (`1` kernel): **`146.74 / 146.89 us`** (**`43.86–43.90 TFLOPS`**, **`1.10×`**, zero intermediate DRAM)
  - Wide-Grid `S2` (`2048×2304×512`) & Unaligned Large (`512×2560×2560`) (10×-batched):
    - `S2` `128-GRF Btile192` (`WG=128`, prepacked): **`83.80 / 84.15 us`** (`57.42–57.66 TFLOPS`)
    - `S2` `256-GRF RowMajor` (`WG=32`, zero prepack): **`84.63 / 85.01 us`** (**`56.84–57.09 TFLOPS`**, matches prepacked `Btile192`!)
    - Unaligned `512×2560×2560` ESIMD XMX Tiled Tail: **`263.29 / 263.49 us`** (**`25.47–25.49 TFLOPS`**)
  - Tier-3 Generic Domain-I 5-Op Chain (`Add→Bias→Scale→SiLU→Mul`, `1024×4096 f32`, 10×-batched):
    - Unfused (`5` kernels): `458.30 / 458.33 us` $\rightarrow$ Tier-3 Auto-Fused (`1` kernel): **`167.93 / 168.00 us`** (**`399.5–399.6 GB/s`**, **`99.1%`** of 403.1 GB/s DRAM roof, **`2.73×`** speedup!)

## Head-to-Head vs oneDNN 3.13.2 (39 cases, `bench_vs_onednn.exe`)

Intel oneDNN 3.13.2 (Level Zero backend, default primitives) vs Aurex on the same Arc A770, identical inputs, every case cross-checked element-wise.

- **Scoreboard: `30 WIN | 2 TIE | 7 LOSE` over 39 cases, cross-check `errors = 0` on all 39 cases, `spill = 0 B` / `priv = 0 B` for every kernel.
- Every remaining gap is **large-tile RowMajor BF16 GEMM** (6 cases) plus one **BF16 prepacked W-pack** case; all Domain-I (GEMV / Softmax), SwiGLU MLP and INT8 categories are 100% WIN.

| Category | Shape | oneDNN (us) | Aurex (us) | oneDNN peak | Aurex peak | Ratio | Result | err | Dispatched kernel |
|---|---|---:|---:|---:|---:|---|---|---:|---|
| BF16 GEMM | `32x2560x2560 (narrow)` | 70.87 | 71.41 | 5.92 TFLOPS | 5.87 TFLOPS | 0.99x | **TIE** | 0 | `gemm_bf16_esimd_tiled_tail[none]` |
| BF16 GEMM | `64x4096x4096 (narrow)` | 115.24 | 103.73 | 18.63 TFLOPS | 20.70 TFLOPS | 1.11x | **WIN** | 0 | `gemm_bf16_grf256_n64_bk64[none]` |
| BF16 GEMM | `128x2560x2560 (narrow)` | 73.89 | 67.76 | 22.71 TFLOPS | 24.76 TFLOPS | 1.09x | **WIN** | 0 | `gemm_bf16_grf256_sb16k_128x128[none]` |
| BF16 GEMM | `512x2560x2560 (Qwen4)` | 107.78 | 113.22 | 62.26 TFLOPS | 59.27 TFLOPS | 0.95x | **LOSE** | 0 | `gemm_bf16_grf256_sb24k_256x128[none]` |
| BF16 GEMM | `512x4096x4096 (Llama)` | 216.80 | 248.98 | 79.24 TFLOPS | 69.00 TFLOPS | 0.87x | **LOSE** | 0 | `gemm_bf16_grf256_sb24k_256x128[none]` |
| BF16 GEMM | `1024x4096x4096 (LLM)` | 393.72 | 460.82 | 87.27 TFLOPS | 74.56 TFLOPS | 0.85x | **LOSE** | 0 | `gemm_bf16_grf256_sb24k_256x128[none]` |
| BF16 GEMM | `1024x1536x512 (S1)` | 54.61 | 33.48 | 29.49 TFLOPS | 48.11 TFLOPS | 1.63x | **WIN** | 0 | `gemm_bf16_esimd_nopack_dpasw[none]` |
| BF16 GEMM | `1024x3072x1024 (FFN)` | 109.56 | 89.54 | 58.80 TFLOPS | 71.95 TFLOPS | 1.22x | **WIN** | 0 | `gemm_bf16_grf256_sb24k_256x128[none]` |
| BF16 GEMM | `2048x2304x512 (S2)` | 95.16 | 81.85 | 50.78 TFLOPS | 59.03 TFLOPS | 1.16x | **WIN** | 0 | `gemm_bf16_grf256_sb24k_256x128[none]` |
| BF16 GEMM | `2048x4096x2048 (wide)` | 368.32 | 418.06 | 93.29 TFLOPS | 82.19 TFLOPS | 0.88x | **LOSE** | 0 | `gemm_bf16_grf256_sb24k_256x128[none]` |
| BF16 GEMM | `4096x4096x4096 (XL)` | 1622.43 | 1762.33 | 84.71 TFLOPS | 77.99 TFLOPS | 0.92x | **LOSE** | 0 | `gemm_bf16_grf256_sb24k_256x128[none]` |
| BF16 GEMM | `128x32768x2560 (LMHd)` | 462.96 | 456.88 | 46.39 TFLOPS | 47.00 TFLOPS | 1.01x | **TIE** | 0 | `gemm_bf16_grf256_db48k_128x256s_wg64[none]` |
| BF16 GEMM | `137x1024x1024 (oddM)` | 47.41 | 38.93 | 6.06 TFLOPS | 7.38 TFLOPS | 1.22x | **WIN** | 0 | `gemm_bf16_esimd_tiled_tail[none]` |
| BF16 GEMM | `300x2560x1024 (oddM2)` | 57.13 | 47.08 | 27.53 TFLOPS | 33.41 TFLOPS | 1.21x | **WIN** | 0 | `gemm_bf16_grf256_sb16k_128x128g[none]` |
| BF16 GEMM | `1024x1536x512+BiSiLU` | 58.96 | 35.72 | 27.32 TFLOPS | 45.10 TFLOPS | 1.65x | **WIN** | 0 | `gemm_bf16_esimd_nopack_dpasw[bias+silu]` |
| BF16 GEMM | `512x4096x4096+BiSiLU` | 219.17 | 249.12 | 78.39 TFLOPS | 68.96 TFLOPS | 0.88x | **LOSE** | 0 | `gemm_bf16_grf256_sb24k_256x128[bias+silu]` |
| BF16 GEMM | `2048x2304x512+BiRes` | 129.83 | 84.71 | 37.22 TFLOPS | 57.04 TFLOPS | 1.53x | **WIN** | 0 | `gemm_bf16_grf256_sb24k_256x128[bias+residual_add]` |
| BF16 Prepacked GEMM | `1024x1536x512 (S1 pack)` | 54.38 | 31.52 | 29.62 TFLOPS | 51.10 TFLOPS | 1.73x | **WIN** | 0 | `gemm_bf16_esimd_btile192_dpasw[none]` |
| BF16 Prepacked GEMM | `1024x3072x1024 (FFN pk)` | 110.54 | 91.30 | 58.28 TFLOPS | 70.56 TFLOPS | 1.21x | **WIN** | 0 | `gemm_bf16_btile192_grf256[none]` |
| BF16 Prepacked GEMM | `2048x2304x512 (S2 pack)` | 94.97 | 84.09 | 50.88 TFLOPS | 57.46 TFLOPS | 1.13x | **WIN** | 0 | `gemm_bf16_btile192_grf256[none]` |
| BF16 Prepacked GEMM | `2048x3072x2048 (W pack)` | 295.36 | 363.66 | 87.25 TFLOPS | 70.86 TFLOPS | 0.81x | **LOSE** | 0 | `gemm_bf16_btile192_grf256[none]` |
| SwiGLU MLP | `512x3072x1024 (Qwen3)` | 168.33 | 104.21 | 38.27 TFLOPS | 61.82 TFLOPS | 1.62x | **WIN** | 0 | `swiglu_gemm_bf16_esimd_dpasw` |
| SwiGLU MLP | `1024x1536x1024 (S1-MLP)` | 165.69 | 103.70 | 38.88 TFLOPS | 62.13 TFLOPS | 1.60x | **WIN** | 0 | `swiglu_gemm_bf16_esimd_dpasw` |
| SwiGLU MLP | `512x4096x2560 (Qwen4)` | 294.20 | 272.10 | 72.99 TFLOPS | 78.92 TFLOPS | 1.08x | **WIN** | 0 | `swiglu_gemm_bf16_256x128_wg64` |
| SwiGLU MLP | `128x9216x2560 (Q35-4B)` | 350.88 | 324.60 | 34.43 TFLOPS | 37.21 TFLOPS | 1.08x | **WIN** | 0 | `swiglu_gemm_bf16_esimd_dpasw` |
| INT8 GEMM | `1024x1536x512 (S1 ab)` | 52.58 | 25.57 | 30.63 TOPS | 62.98 TOPS | 2.06x | **WIN** | 0 | `gemm_int8_esimd_nopack_bk64_dpasw[none]` |
| INT8 GEMM | `1024x1536x512 (S1 pk)` | 53.21 | 22.43 | 30.27 TOPS | 71.82 TOPS | 2.37x | **WIN** | 0 | `gemm_int8_esimd_btile192_bk64_dpasw[none]` |
| INT8 GEMM | `2048x2304x512 (S2 ab)` | 96.72 | 84.71 | 49.96 TOPS | 57.04 TOPS | 1.14x | **WIN** | 0 | `gemm_int8_esimd_nopack_bk64_dpasw[none]` |
| INT8 GEMM | `2048x2304x512 (S2 pk)` | 97.04 | 73.91 | 49.79 TOPS | 65.37 TOPS | 1.31x | **WIN** | 0 | `gemm_int8_esimd_btile192_bk64_dpasw[none]` |
| INT8 GEMM | `512x4096x4096 (non192)` | 143.98 | 133.42 | 119.32 TOPS | 128.77 TOPS | 1.08x | **WIN** | 0 | `gemm_int8_esimd_grf256_bk64_dpasw[none]` |
| INT8 GEMM | `128x2560x2560 (narrow)` | 67.09 | 60.86 | 25.01 TOPS | 27.57 TOPS | 1.10x | **WIN** | 0 | `gemm_int8_esimd_tiled_tail[none]` |
| BF16 Decode GEMV | `1x4096x4096 (dec r1)` | 107.93 | 100.41 | 311.04 GB/s | 334.35 GB/s | 1.07x | **WIN** | 0 | `gemv_bf16_r1` |
| BF16 Decode GEMV | `4x4096x4096 (dec r4)` | 108.20 | 103.60 | 310.72 GB/s | 324.50 GB/s | 1.04x | **WIN** | 0 | `gemv_bf16_r4` |
| BF16 Decode GEMV | `1x9216x2560 (Q35 FFN)` | 147.74 | 124.29 | 319.54 GB/s | 379.85 GB/s | 1.19x | **WIN** | 0 | `gemv_bf16_r1` |
| BF16 Decode GEMV | `1x32768x2560 (LMHd r1)` | 450.26 | 414.67 | 372.77 GB/s | 404.76 GB/s | 1.09x | **WIN** | 0 | `gemv_bf16_r1` |
| Softmax F32 | `1024x1024 (attn)` | 55.20 | 16.75 | 151.97 GB/s | 500.96 GB/s | 3.30x | **WIN** | 0 | `softmax_f32` |
| Softmax F32 | `1024x4096 (wide)` | 208.21 | 88.92 | 161.16 GB/s | 377.36 GB/s | 2.34x | **WIN** | 0 | `softmax_f32` |
| Softmax F32 | `32x32768 (vocab)` | 212.53 | 56.88 | 39.47 GB/s | 147.48 GB/s | 3.74x | **WIN** | 0 | `softmax_f32` |
| Softmax F32 | `16x151936 (Qwen3V)` | 789.52 | 471.69 | 24.63 GB/s | 41.23 GB/s | 1.67x | **WIN** | 0 | `softmax_f32` |

Reproduce with `cmd /c 'call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" --force >nul 2>&1 && E:\RiderProjects\Aurex\build\bench_vs_onednn.exe'`; `--filter <shape>` runs a single case and `--mult <n>` scales the sample count.

## Next-Session Roadmap (v0.3 / Direction D)

- Design and execute `Aurex::aurex` CMake integration into **Aila**, replacing `oneDNN` matmul/post-op paths and benchmarking end-to-end token latency & prefill throughput on Qwen3 / Qwen3.5 / Qwen4Exp.
