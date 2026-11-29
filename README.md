# Aurex

**Aurex** (*Aurum* + *Xe / Extreme*) is a zero-descriptor-tax, Level Zero & ESIMD native GPU operator library and graph execution runtime built specifically for **Intel Arc (Xe-HPG / DG2)** GPUs on Windows 11 / oneAPI 2026.2+.

Designed as the hardware body to pair with the **Aila** inference engine — replacing `oneDNN`'s descriptor overhead, implicit format reorders, and limited trailing post-ops with hand-tuned ESIMD/SYCL kernels, native Level Zero execution, and a cached Tier-3 Domain-I DAG fusion compiler.

## Architectural Pillars (Empirically Derived from Arc-ISA-Research P1–P14)

1. **Tier-1 Control-Plane Execution (`aurex::GraphBuilder` / `ExecutableGraph`)**:
   - Compiles recorded operator graphs directly into closed **native Level Zero Regular Command Lists** (`zeCommandListClose` + `zeCommandQueueExecuteCommandLists`), using `zeCommandListAppendBarrier` (avoiding per-node `zeEvent` ~2x tax) and fixed-address `GraphControl` indirect scalar tables for zero-rebuild dynamic replays (`~0.484 us/edge` hardware launch gap, 1-replay break-even).
   - Greedy liveness interval allocator packing virtual intermediates into a caller-owned `DeviceArena` (with RAII `DeviceArena::rewind` rollback on Pass 3/4 compile failure), dual-queue compute synchronization, and `CustomL0Callback` injection for external native L0 kernels.
   - Pass 1–4 fusion pipeline (`Epilogue Absorption` + `Horizontal SwiGLU` -> `Domain-I FusedAddRMSNorm` -> `Tier-3 SSA-guarded DAG Fusion`) with unified operand traversal and full write/read/custom-node dependency barriers.
2. **Tier-2 Domain-II Matrix Fusion (`gemm_bf16.cpp`, `gemm_bf16_grf256.cpp`, `gemm_int8.cpp`, `quant_int4_nf4.cpp`)**:
   - Hand-tuned, spill-free **ESIMD XMX `dpasw<8,8>`** cores (`64 B` coalesced staging/epilogue, bit-swapped SLM A layout, peeled K-loop, full-wave `32`-WG `int8 BK=64 BN=192`, adaptive grid swizzle) supporting zero-prepack `RowMajor`, `Btile192`, and C++20 Epilogues.
     - **Fast-path alignment & epilogue constraints**: `Btile192` BF16 fast path requires `M % 256 == 0`, `N % 192 == 0`, `K % 32 == 0`; INT8 fast path requires `K % 64 == 0` and supports `None`/`Bias`/`ResidualAdd`/`BiasResidualAdd` epilogues; unaligned shapes fall through to the boundary-guarded tiled tail kernels below.
   - **Dual-tile horizontal-fused `SwiGLU` GEMM** (`BM=128, BN=128, WG=128, SLM=48 KB`): shares `A` in SLM and computes `SiLU(A@W_gate)* (A@W_up)` in GRF with zero intermediate DRAM round-trips; automatically fused by `GraphBuilder::compile()` from `gemm -> bias/silu` + `gemm -> mul`.
   - **Wide-grid `S2+` (`2048×2304+`) `grf256` multi-resident ESIMD path** (`BM=256, BN=128, WG=32, TM=32, TN=32`, per-kernel `sycl::ext::intel::experimental::grf_size<256>`, `48 KB` SLM -> 2 WGs/DSS co-resident).
   - **Boundary-guarded ESIMD XMX `dpasw<8,8>` tiled tail kernels** (`BM=64, BN=64, WG=32`) for arbitrary unaligned shapes (replacing scalar fallbacks for `bf16`, `int8`, `SwiGLU`, and `4-bit` GEMMs).
   - **Prologue-fused `NF4` / `INT4Sym` weight-only ESIMD XMX `dpasw<8,8>` GEMM** (`BK=64` aligned fast path for `group_size=64`, generic `BK=32` path, rejects odd `K`; `16 B` OWord loads + SIMD16 `slm_gather` NF4 LUT lookup, zero external dequant buffer).
3. **Direction-A & Hybrid Decode Core Operators (`sdpa_bf16.cpp`, `domain1_bf16_ops.cpp`, `quant_int4_nf4.cpp`, `hybrid_decode_ops.cpp`)**:
   - **`bf16` Decode SDPA (`SDPA_ORDER=1`)**: round-robin K/V scan + cross-pass-safe SLM `float4` reduction (`group_local_memory_for_overwrite`, zero `local_accessor` L0 ABI drift), native GQA (`1:1`, `2:1`, `4:1`, `12:1`), `D=64/128/256` + generic fallback, arbitrary tail `seq_len`.
   - **`bf16` Prefill SDPA**: two-sided safe Online-Softmax FlashAttention with GQA and Causal early exit.
   - **`bf16` RMSNorm / FusedAddRMSNorm** (auto-fused in `GraphBuilder`), **RoPE** (full & partial rotary, Aila half-rotation), **BF16 GEMV** (`[M, K]` row-major, `rows=1..4` weight reuse), and **NF4 / INT4Sym GEMV** (Aila `Bnb4BitLinear` nibble & LUT exact match).
   - **Qwen3 / Qwen3.5 Hybrid Decode Ops (`hybrid_decode_ops.cpp`)**: fused `decode_prepare_qkv_bf16`, `decode_prepare_qgkv_partial_bf16`, `sigmoid_mul_bf16`, `gdn_decode_step_bf16` (Gated DeltaNet recurrent step), `copy_embedding_row_bf16`, and `argmax_bf16` — all supporting indirect `GraphControl` dynamic replay inside Tier-1 Regular Command Lists.
4. **Tier-3 Generic Domain-I DAG Fusion Compiler (`aurex::Tier3FusionCompiler`, `tier3_fusion.cpp`)**:
   - Automatically clusters arbitrary contiguous Domain-I pointwise / 1D-broadcast / trailing row-reduction (`RMSNorm`, `Softmax`) subgraphs into a single coalesced OpenCL-C kernel during `GraphBuilder::compile()`.
   - In-process `ocloc64.dll` (`oclocInvoke -spv_only -device dg2`, with `ocloc.exe` fallback) $\rightarrow$ `zeModuleCreate(ZE_MODULE_FORMAT_IL_SPIRV)` $\rightarrow$ `zeModuleGetNativeBinary` persisted to SHA-256 disk cache (`.zebin`) for zero-JIT `ZE_MODULE_FORMAT_NATIVE` reload, directly injected into Tier-1 Regular Command Lists.
5. **Explicit Hardware Copy Engine (`ordinal 1`) & Zero-Cliff Memory Pools (`Context`, `memory.hpp`)**:
   - Dedicated `ordinal 1` (`COPY`-only) Immediate Command List preserving true Compute+Copy hardware overlap (`91.6%–99.95%`), `DeviceArena`, `PinnedHostBuffer`, `UncachedHostBuffer` (TDR-calibrated `max_spins_for_ms` + `DoorbellBlock`), and static `EventPool`.

## Build & Verify (Windows 11 + oneAPI 2026.2 + Level Zero SDK 1.33.1)

```powershell
# Build + run unit tests and the two quick standalone benchmarks
.\build.ps1 -RunTests -RunBench
```

> Note: `-RunBench` runs the two quick standalone benchmarks (`bench_aurex_v02` and `bench_mvp`). Building the 7 oneDNN comparison suites additionally requires `-DAUREX_BUILD_BENCH=ON -DAUREX_BUILD_ONEDNN_BENCH=ON` and Intel oneDNN SDK.

### CMake Options (DG2 AOT & Fast Incremental Builds)

| Option | Default | Description |
| :--- | :---: | :--- |
| `AUREX_SYCL_AOT_DG2` | `OFF` | Compile SYCL/ESIMD kernels AOT for Intel Arc DG2 (`spir64_gen`, `-device dg2`, `-ze-intel-enable-auto-large-GRF-mode`). |
| `AUREX_SYCL_NO_RDC` | `ON` | Disable relocatable device code (`-fno-sycl-rdc`) so `ocloc` runs per-TU during compilation and linking uses plain `-fsycl` (~3× faster incremental AOT builds). |
| `AUREX_SYCL_DEVICE_CODE_SPLIT` | `per_kernel` | Device code split granularity (`per_kernel`, `per_source`, `auto`, `off`). |
| `AUREX_SYCL_MAX_PARALLEL_LINK_JOBS` | `16` | Parallel device-code link jobs when `AUREX_SYCL_NO_RDC=OFF`. |

CMake integration (e.g., from **Aila**):

```cmake
add_subdirectory(path/to/Aurex aurex_build)
target_link_libraries(your_target PRIVATE Aurex::aurex)
```

## Verified GPU Results (Intel Arc A770, Windows 11 25H2, oneAPI 2026.2, Level Zero SDK 1.33.1)

> **Validated Environment**: Windows 11 25H2 + Intel Arc A770 (`Xe-HPG / DG2`, 512 EUs / 32 Xe-cores, Driver `32.0.101.9150`), Intel oneAPI `2026.2.0`, Intel oneDNN `3.13.2`. Linux and newer Xe2/Xe3 architectures are currently unverified.

- **Unit Test Suites (8/8 executables PASS, 0 errors, `0 B` spill/private across 135 `NativeKernelRegistry` `[KernelDiag]` records)**:
  - `test_aurex_mvp` · `test_aurex_v02` (13 test groups incl. fusion dependency safety, Tier-3 SSA conflict guard, Pass 4 `DeviceArena::rewind` rollback, L0 kernel-arg ABI capture/replay, async/scratch lifetime & API boundary guards) · `test_gemm_ext` · `test_norm_tensor` (98 cases) · `test_conv_pool` · `test_fp16` · `test_moe_quant` · `test_tier3_eltwise` (incl. Tier-3 v2 Prologue→Reduction→Epilogue, 3D flatten, Cast fusion, non-adjacent DAG clustering, and 8192-wide SLM staging).
- **Full-Tensor Audited Benchmark vs Intel oneDNN 3.13.2 (7 Suites, 202 Cases)**:
  - Full methodology, dispersion (IQR), GroupNorm layout controls, and 4K charts: [`bench/viz/BENCHMARK_METHODOLOGY.md`](bench/viz/BENCHMARK_METHODOLOGY.md) · [`bench/viz/aurex_vs_onednn_202cases.json`](bench/viz/aurex_vs_onednn_202cases.json).
  - **100% Element Coverage on Final-Output Tensor Verification**: `1,199,755,136 / 1,199,755,136` elements validated across final outputs of all 202 cases, **`mism = 0`**, **`nan_inf = 0`**, **`135/135` `NativeKernelRegistry` kernels with `0 B` register spill / private memory** (Tier-3 runtime-compiled modules follow a separate `Tier3FusionCompiler` module path).
  - **SYCL `command_graph` Coverage**: `202/202` cases on Mode B and `202/202` cases on Mode C (`0` fallbacks).

| Subset | Cases | Mode A (Serialized, Primary) | Mode B (SYCL Graph vs L0 CL) | Mode C (Device-Side Timing) |
| :--- | :---: | :--- | :--- | :--- |
| **All Benchmarks** | `202` | **190W / 7T / 5L** · GM **`1.464×`** · Med `1.315×` | **121W / 36T / 45L** · GM **`1.303×`** · Med `1.051×` | 98W / 44T / 60L · GM **`1.247×`** · Med `1.019×` |
| **Non-Reference Baselines** *(excl. 13 `ocl:ref:any`)* | `189` | **177W / 7T / 5L** · GM **`1.351×`** · Med `1.276×` | **108W / 36T / 45L** · GM **`1.157×`** · Med `1.043×` | 87W / 43T / 59L · GM **`1.112×`** · Med `1.016×` |
| **Dense GEMM Only** *(BF16/FP16/INT8)* | `49` | **42W / 6T / 1L** · GM **`1.234×`** · Med `1.160×` | 16W / 18T / 15L · GM **`0.997×`** · Med `1.002×` | 16W / 9T / 24L · GM **`0.985×`** · Med `1.004×` |
| **Compute-Intensive Kernels** | `94` | **84W / 6T / 4L** · GM **`1.238×`** · Med `1.156×` | 33W / 26T / 35L · GM **`0.984×`** · Med `1.002×` | 26W / 20T / 48L · GM **`0.955×`** · Med `0.959×` |

### Per-Suite Breakdown (202 Cases)

| Suite | Cases | Mode A (W/T/L · GM) | Mode B Graph (W/T/L · GM) | Mode C Device (W/T/L · GM) |
| :--- | :---: | :--- | :--- | :--- |
| `bench_vs_onednn` (BF16/INT8/SwiGLU/GEMV/Softmax) | `39` | 36W / 2T / 1L · **`1.333×`** | 18W / 11T / 10L · **`1.099×`** | 20W / 4T / 15L · **`1.116×`** |
| `bench_gemm_ext_vs_onednn` (NT GEMM & BMM) | `26` | 24W / 2T / 0L · **`1.261×`** | 12W / 7T / 7L · **`1.033×`** | 6W / 9T / 11L · `0.953×` |
| `bench_norm_tensor_vs_onednn` (LN/GN/SM/Red/Glue) | `39` | 38W / 0T / 1L · **`2.116×`** | 31W / 6T / 2L · **`2.587×`** | 26W / 6T / 7L · **`2.239×`** |
| `bench_conv_pool_vs_onednn` (Conv/DW/Deconv/Pool/Resample) | `17` | 16W / 0T / 1L · **`1.521×`** | 8W / 0T / 9L · **`1.016×`** | 8W / 1T / 8L · `0.982×` |
| `bench_fp16_vs_onednn` (FP16 GEMM/GEMV/Norm/SM) | `28` | 26W / 2T / 0L · **`1.378×`** | 14W / 10T / 4L · **`1.272×`** | 14W / 2T / 12L · **`1.200×`** |
| `bench_moe_quant_vs_onednn` (MoE Grouped, W8A16, W8A8) | `19` | 16W / 1T / 2L · **`1.230×`** | 5W / 1T / 13L · `0.955×` | 6W / 6T / 7L · `0.992×` |
| `bench_eltwise_vs_onednn` (Unary/Binary & Tier-3 Fused DAGs) | `34` | **34W / 0T / 0L** · **`1.359×`** | **33W / 1T / 0L** · **`1.186×`** | **18W / 16T / 0L** · **`1.174×`** |

### Headline Highlights (Arc A770)
- **4096³ Dense GEMM (NN & NT, Mode C TFLOPS)**:
  - BF16 NN: **`94.82 TFLOPS`** (Mode A `1.102×` · Mode B `1.079×` · Mode C `1.078×`) | BF16 NT: **`76.63 TFLOPS`** (`1.014× / 1.002× / 1.006×`)
  - FP16 NN: **`93.69 TFLOPS`** (Mode A `1.090×` · Mode B `1.094×` · Mode C `1.068×`) | FP16 NT: **`76.60 TFLOPS`** (`1.029× / 1.010× / 1.008×`)
- **Decode SDPA (`bf16`, `BH=128, S=2048, D=128`, standalone `bench_aurex_v02` A1)**: `385.9–386.0 GB/s` (**`95.8%`** of 403.1 GB/s DRAM roof).
- **Tier-3 v2 Fused DAGs (`2048×4096`, from `aurex_vs_onednn_202cases.json`)**: `Add+GeluErf+LayerNorm (f32)` **`2.34× / 2.73× / 2.66×`** (A/B/C); `Bias+GELU+Mul (f32)` **`2.19× / 2.37× / 2.43×`** (A/B/C).

Reproduce any oneDNN comparison suite (requires `AUREX_BUILD_BENCH=ON` and `AUREX_BUILD_ONEDNN_BENCH=ON`; serialized via repo-local lock in `ops/gpu_lease.py`, which coordinates processes sharing the same lock file and may clean up stale processes/restart the A770 driver on preflight failure):

```powershell
python ops/gpu_lease.py --oneapi -- build\bench_vs_onednn.exe --mode all
```

Use `--filter <substring>` (case-sensitive substring match) to run a single case, `--mode a|b|c|all` to select timing modes, and `--mult <n>` to scale sample counts. Note that `bench/viz/extract_data.py` currently reads fixed author log paths for all 7 suites (`202` cases, `--mode all`) and overwrites `aurex_vs_onednn_202cases.json`.

## Aila Integration Status (v0.3 / Direction D — Completed)

- `Aurex::aurex` is integrated into **Aila** via CMake (`add_subdirectory`), powering BF16/NF4 GEMM/GEMV, SDPA, Norm/RoPE, Qwen3.5 Hybrid decode ops (`hybrid_decode_ops.cpp`), and zero-rebuild Level Zero Regular Command List Decode Graphs (`ExecutableGraph` + `GraphControl`) across unified `Qwen3Backend` and `Qwen35HybridBackend` (with zero oneDNN fallback on the primary decode/prefill paths).
