# Aurex

**Aurex** (*Aurum* + *Xe / Extreme*) is a zero-descriptor-tax, Level Zero & ESIMD native GPU operator library and graph execution runtime built specifically for **Intel Arc (Xe-HPG / DG2)** GPUs on Windows 11 / oneAPI 2026.2+.

Designed as the hardware body to pair with the **Aila** inference engine — replacing `oneDNN`'s descriptor overhead, implicit format reorders, and limited trailing post-ops with hand-tuned ESIMD/SYCL kernels, native Level Zero execution, and a cached Tier-3 Domain-I DAG fusion compiler.

## Architectural Pillars (Empirically Derived from Arc-ISA-Research P1–P14)

1. **Tier-1 Control-Plane Execution (`aurex::GraphBuilder` / `ExecutableGraph`)**:
   - Compiles recorded operator graphs directly into closed **native Level Zero Regular Command Lists** (`zeCommandListClose` + `zeCommandQueueExecuteCommandLists`), using `zeCommandListAppendBarrier` (avoiding per-node `zeEvent` ~2x tax) and fixed-address `GraphControl` indirect scalar tables for zero-rebuild dynamic replays (`~0.484 us/edge` hardware launch gap, 1-replay break-even).
   - Greedy liveness interval allocator packing virtual intermediates into a caller-owned `DeviceArena` (with RAII `DeviceArena::rewind` rollback on Pass 3/4 compile failure), dual-queue compute synchronization, and `CustomL0Callback` injection for external native L0 kernels.
   - Pass 1–4 fusion pipeline (`Epilogue Absorption` + `Horizontal SwiGLU` -> `Domain-I FusedAddRMSNorm` -> `Tier-3 SSA-guarded DAG Fusion`) with unified operand traversal and full write/read/custom-node dependency barriers, plus MLX affine `GraphBuilder` ops (`embedding_lookup_mlx_affine_bf16`, `gemv_mlx_affine_bf16`, `gemv_mlx_affine_gate_up_swiglu_bf16`, `gemm_mlx_affine_bf16` supporting 2/3/4/5/6/8-bit widths).
2. **Tier-2 Domain-II Matrix & Weight-Only Quantization (`gemm_bf16.cpp`, `gemm_bf16_grf256.cpp`, `gemm_ext_bf16.cpp`, `gemm_int8.cpp`, `ops_fp16.cpp`, `ops_fp16_gemm.cpp`, `moe_quant_ops.cpp`, `qsa_gdn_xmx_ops.cpp`, `quant_int4_nf4.cpp`, `quant_nf4_gemm.cpp`, `quant_w4a8_gemm.cpp`, `quant_mlx_affine.cpp`, `quant_mlx_hc_moe.cpp`, `quant_mxfp4.cpp`)**:
   - Hand-tuned, spill-free **ESIMD XMX `dpasw<8,8>`** cores (`64 B` coalesced staging/epilogue, bit-swapped SLM A layout, peeled K-loop, full-wave `32`-WG `int8 BK=64 BN=192`, adaptive grid swizzle) supporting zero-prepack `RowMajor`, `Btile192`, NT GEMM / BMM (`gemm_ext_bf16.cpp`), FP16 GEMM/GEMV/Norm (`ops_fp16.cpp`), MoE/W8 (`moe_quant_ops.cpp`), and C++20 Epilogues.
     - **Fast-path alignment & epilogue constraints**: `BLayout::Btile192` requires `M % 256 == 0`, `N % 192 == 0`, `K % 32 == 0` (BF16) or `M % 256 == 0`, `N % 192 == 0`, `K % 64 == 0` (INT8) — unaligned `BLayout::Btile192` shapes throw `AurexException` in both BF16 and INT8 paths. INT8 fast paths enforce `M % 256 == 0`, `N % 192 == 0`, `K % 64 == 0` for `Btile192` and `256x192` paths (`None`/`Bias`/`ResidualAdd`/`BiasResidualAdd` epilogues), `M % 256 == 0`, `N % 128 == 0`, `K % 64 == 0` for `RowMajor` GRF256 `None`, and `M % 64 == 0`, `N % 64 == 0`, `K % 64 == 0` for `RowMajor` `64x64` `None`. Only unaligned `BLayout::RowMajor` shapes fall back to the boundary-guarded tiled tail kernels below.
   - **Dual-tile horizontal-fused `SwiGLU` GEMM** (`BM=128, BN=128, WG=64, GRF=256, SLM=48 KB`): shares `A` in SLM and computes `SiLU(A@W_gate)* (A@W_up)` in GRF with zero intermediate DRAM round-trips; automatically fused by `GraphBuilder::compile()` from `gemm -> bias/silu` + `gemm -> mul`.
   - **Multi-mode `grf256` ESIMD path (`select_grf256_mode`)**: 6-mode dispatcher (`WG=32`, per-kernel `sycl::ext::intel::experimental::grf_size<256>`) across 4 tile shapes (`64x64` `BK=64`, `128x256` `cab4` / Stream-B, `256x128`, and `128x128` unguarded / `GuardM`).
   - **Boundary-guarded ESIMD XMX `dpasw<8,8>` tiled tail kernels** (`BM=64, BN=64, WG=32`) for arbitrary unaligned shapes (replacing scalar fallbacks for `bf16`, `int8`, `SwiGLU`, and `4-bit` GEMMs).
   - **Prologue-fused `NF4` / `INT4Sym` weight-only ESIMD XMX `dpasw<8,8>` GEMM** (`BK=64` aligned fast path for `group_size=64`, generic `BK=32` path, rejects odd `K`; `16 B` OWord loads + SIMD16 `slm_gather` NF4 LUT lookup, zero external dequant buffer).
   - **MLX Affine 2/3/4/5/6/8-bit Weight-Only Ops (`include/aurex/ops_mlx_quant.hpp`, `quant_mlx_affine.cpp`)**: `quantize_mlx_affine_host`, `dequant_mlx_affine_bf16`, `embedding_lookup_mlx_affine_bf16`, `gemv_mlx_affine_bf16`, `gemv_mlx_affine_gate_up_swiglu_bf16`, `gemm_mlx_affine_bf16`, `gemm_mlx_affine_gate_up_swiglu_bf16`, plus MLX 4-bit Hyper-Connection & MoE ops — supporting `group_size == 64` and native `bits == 4, group_size == 256` ESIMD/XMX fast paths.
   - **OCP MXFP4 (`mlx-mxfp4/v1`, E2M1 + E8M0 `group_size=32`) Ops (`include/aurex/ops_mxfp4.hpp`, `quant_mxfp4.cpp`)**: `quantize_mxfp4_host`, `dequant_mxfp4_bf16`, `gemv_mxfp4_bf16`, `gemm_mxfp4_bf16`, dispatched/routed/grouped MoE W1+`clamped_relu2` and W2 (`moe_mxfp4_w1_clamped_relu2_bf16`, `moe_mxfp4_w2_to_rank_f32`, `grouped_mxfp4_w1_clamped_relu2_bf16`, `grouped_mxfp4_w2_f32`, zero-transpose column-major `grouped_mxfp4_w2_col_f32`, `moe_mxfp4_w1_clamped_relu2_routed_bf16`, `moe_mxfp4_w2_to_rank_routed_f32`), plus 6 Level Zero appenders.
3. **Direction-A, Domain-I & Hybrid Decode Core Operators (`sdpa_bf16.cpp`, `domain1_ops.cpp`, `domain1_bf16_ops.cpp`, `eltwise_ext_ops.cpp`, `norm_tensor_ops.cpp`, `norm_unit_offset_ops.cpp`, `conv_pool_ops.cpp`, `pool_resample_ops.cpp`, `hybrid_decode_ops.cpp`, `hc_moe_decode_ops.cpp`, `qsa_indexer_ops.cpp`, `llm_ext_ops.cpp`)**:
   - **`bf16` Decode SDPA (`SDPA_ORDER=1`) & Split-K GQA SDPA (`sdpa_bf16.cpp`)**: round-robin K/V scan + cross-pass-safe SLM `float4` reduction (`group_local_memory_for_overwrite`, zero `local_accessor` L0 ABI drift), native GQA (`1:1`, `2:1`, `4:1`, `12:1`), `D=64/128/256` + generic fallback, arbitrary tail `seq_len`; plus ESIMD XMX Split-K GQA FlashDecoding (`sdpa_gqa_splitk_bf16` and Level Zero ctrl appender `append_sdpa_gqa_splitk_bf16_ctrl_l0`).
   - **`bf16` Prefill SDPA (`sdpa_prefill_bf16`)**: two-sided safe Online-Softmax FlashAttention with GQA, Causal early exit, optional `sliding_window`, and optional `gate` tensor.
   - **`bf16` / `f32` Norm, Tensor, Conv & Eltwise Ops (`domain1_ops.cpp`, `domain1_bf16_ops.cpp`, `norm_tensor_ops.cpp`, `conv_pool_ops.cpp`, `eltwise_ext_ops.cpp`)**: RMSNorm / FusedAddRMSNorm (auto-fused in `GraphBuilder`), unit-offset RMSNorm (`rms_norm_unit_offset_bf16`) and 3-in-1 fused post-norm + residual add + pre-norm (`post_norm_add_pre_norm_unit_offset_bf16`, `include/aurex/ops_norm_tensor.hpp`), RoPE (full & partial rotary, Aila half-rotation), BF16 GEMV (`[M, K]` row-major, `rows=1..4` weight reuse), and NF4 / INT4Sym GEMV (Aila `Bnb4BitLinear` nibble & LUT exact match).
   - **Qwen3 / Qwen3.5 Hybrid Decode & GDP Ops (`domain1_bf16_ops.cpp`, `hybrid_decode_ops.cpp`, `llm_ext_ops.cpp`)**: `decode_prepare_qkv_bf16` and `append_embedding_lookup_bf16_l0` (`domain1_bf16_ops.cpp`), alongside `decode_prepare_qgkv_partial_bf16`, `sigmoid_mul_bf16`, `gdn_decode_bf16` (Gated DeltaNet recurrent step), `gdp_householder_scan_gated_norm_bf16` (zero-spill ESIMD Gated Delta Product Householder scan + fused gated RMSNorm for `kd == 128, vd == 64, nh` in `1..4`, declared in `include/aurex/ops_llm_ext.hpp`), and `argmax_bf16` (`hybrid_decode_ops.cpp`), plus `embedding_lookup_bf16` (`include/aurex/graph.hpp`, `include/aurex/ops_llm_ext.hpp`). Only the `*_ctrl` graph methods (`GraphBuilder::decode_prepare_qkv_bf16_ctrl`, `decode_prepare_qgkv_partial_bf16_ctrl`, `gdn_decode_bf16_ctrl`) consume `GraphControl` for indirect dynamic replay inside Tier-1 Regular Command Lists; `embedding_lookup_bf16`, `sigmoid_mul_bf16`, and `argmax_bf16` do not consume `GraphControl`.
   - **Qwen4Exp / Hyper-Connection MoE & LLM Extension Ops (`hc_moe_decode_ops.cpp`, `llm_ext_ops.cpp`, `quant_nf4_gemm.cpp`)**: native L0/ESIMD Nested-256 NF4 Grouped MoE decode & prefill GEMM, Hyper-Connection residual mixing, QSA sparse attention / GDN recurrent decode, batched embedding/SwiGLU/multimodal building blocks (`include/aurex/ops_hc_moe.hpp`, `include/aurex/ops_llm_ext.hpp`).
4. **Tier-3 Generic Domain-I DAG Fusion Compiler (`aurex::Tier3FusionCompiler`, `tier3_fusion.cpp`)**:
   - Tier-3 v2 automatically clusters arbitrary Domain-I pointwise / 1D-broadcast / cross-dtype `Cast` (`F32`/`BF16`/`F16`) / `Prologue -> RowReduction -> Epilogue` (`RMSNorm`, `LayerNorm`, `Softmax`) subgraphs into a single coalesced OpenCL-C kernel during `GraphBuilder::compile()`, supporting 2D/3D/4D leading-dim flattening, 8192-wide SLM row staging (`32 KB`), and dependency-safe non-adjacent DAG clustering.
   - In-process `ocloc64.dll` (`oclocInvoke -spv_only -device dg2`, with `ocloc.exe` fallback) $\rightarrow$ `zeModuleCreate(ZE_MODULE_FORMAT_IL_SPIRV)` $\rightarrow$ `zeModuleGetNativeBinary` persisted to SHA-256 disk cache (`.zebin`) for zero-JIT `ZE_MODULE_FORMAT_NATIVE` reload, directly injected into Tier-1 Regular Command Lists.
5. **Explicit Hardware Copy Engine (`ordinal 1`) & Zero-Cliff Memory Pools (`Context`, `memory.hpp`)**:
   - Dedicated `ordinal 1` (`COPY`-only) Immediate Command List preserving true Compute+Copy hardware overlap (`91.6%–99.95%`), `DeviceArena`, `PinnedHostBuffer`, `UncachedHostBuffer` (TDR-calibrated `max_spins_for_ms` + `DoorbellBlock`), and static `EventPool`.

## Build & Verify (Windows 11 + oneAPI 2026.2 + Level Zero SDK 1.33.1)

```powershell
# Compile using the default win-jit preset (safe to run concurrently with other CPU work)
.\build.ps1

# Single-user interactive Windows convenience run: build + ctest + the two quick standalone benchmarks
.\build.ps1 -RunTests -RunBench
```

> **Single-user vs. shared/automated GPU runs**: `build.ps1` wraps `cmake --preset` / `cmake --build --preset` (default `-Preset win-jit`, optional `-Clean` and `-OneApiRoot <dir>`). Its `-RunTests` flag invokes `ctest --preset` (which serializes the 10 tests within that single `ctest` process via `RESOURCE_LOCK aila_gpu`), while `-RunBench` runs the two quick standalone benchmarks (`bench_aurex_mvp` and `bench_aurex_v02`) directly via `cmd.exe` without `ctest`. **Neither flag acquires `ops/gpu_lease.py` (`ops/out/gpu_lease.lock`)**, so shared, automated, or multi-agent runs must build first and wrap GPU execution in `ops/gpu_lease.py`:
> ```powershell
> python ops/gpu_lease.py --oneapi -- ctest --preset win-jit
> python ops/gpu_lease.py --oneapi -- build\bench_aurex_mvp.exe
> python ops/gpu_lease.py --oneapi -- build\bench_aurex_v02.exe
> ```
> Building the 7 oneDNN comparison suites additionally requires `-DAUREX_BUILD_BENCH=ON -DAUREX_BUILD_ONEDNN_BENCH=ON` and the Intel oneDNN SDK.

### CMake Presets & CTest

[`CMakePresets.json`](CMakePresets.json) defines matching configure, build, and test presets (`outputOnFailure: true`) using Ninja + Release builds with `AUREX_BUILD_TESTS=ON`:

| Preset | Host OS | Binary Dir | Compiler | Key Cache Settings |
| :--- | :---: | :--- | :---: | :--- |
| `win-jit` | Windows | `build` | `icx-cl` | `AUREX_SYCL_AOT_DG2=OFF` |
| `win-aot-dg2` | Windows | `build-aot` | `icx-cl` | `AUREX_SYCL_AOT_DG2=ON`, `AUREX_SYCL_NO_RDC=ON`, `AUREX_SYCL_DEVICE_CODE_SPLIT=per_kernel` |
| `linux-aot-dg2` | Linux | `build-dg2` | `icpx` | `AUREX_SYCL_AOT_DG2=ON`, `AUREX_SYCL_NO_RDC=ON`, `AUREX_SYCL_DEVICE_CODE_SPLIT=per_kernel` |

```powershell
cmake --preset win-aot-dg2
cmake --build --preset win-aot-dg2
python ops/gpu_lease.py --oneapi -- ctest --preset win-aot-dg2
```

All 10 CTest targets in `CMakeLists.txt` carry `LABELS "gpu;aurex"`, `RESOURCE_LOCK aila_gpu`, and `TIMEOUT 300`, ensuring CTest runs GPU suites sequentially within a single `ctest` invocation (even with `-j`) and aborts hung tests after 300 s.

### CMake Options (Build, Level Zero & DG2 AOT)

| Option / Cache Variable | Default | Description |
| :--- | :---: | :--- |
| `AUREX_BUILD_TESTS` | `${PROJECT_IS_TOP_LEVEL}` | Build the 10 Aurex GPU verification test executables and register CTest targets (`ON` top-level, `OFF` via `add_subdirectory`). |
| `AUREX_ENABLE_COMPILER_CACHE` | `OFF` | Auto-enable `sccache` or `ccache` as `CMAKE_CXX_COMPILER_LAUNCHER` / `CMAKE_C_COMPILER_LAUNCHER` if found and no launcher is already set. |
| `AUREX_BUILD_BENCH` | `${PROJECT_IS_TOP_LEVEL}` | Build the standalone GPU benchmarks (`bench_aurex_mvp`, `bench_aurex_v02`). |
| `AUREX_BUILD_ONEDNN_BENCH` | `${PROJECT_IS_TOP_LEVEL}` | Build the 7 `*_vs_onednn` comparison suites when `AUREX_BUILD_BENCH=ON` and Intel oneDNN is found. |
| `AUREX_SYCL_AOT_DG2` | `OFF` | Compile SYCL/ESIMD kernels AOT for Intel Arc DG2 (`spir64_gen`, `-device dg2`, `-ze-intel-enable-auto-large-GRF-mode`). |
| `AUREX_SYCL_NO_RDC` | `ON` | Applies **only when `AUREX_SYCL_AOT_DG2=ON`** (`if(AUREX_SYCL_NO_RDC AND AUREX_SYCL_AOT_DG2)`): passes `-fno-sycl-rdc` and `-Xs` per-TU during compilation so `ocloc` runs at `-c` and linking uses plain `-fsycl` (~3× faster incremental AOT builds). |
| `AUREX_SYCL_DEVICE_CODE_SPLIT` | `per_kernel` | Device code split granularity (`per_kernel`, `per_source`, `auto`, `off`). |
| `AUREX_SYCL_MAX_PARALLEL_LINK_JOBS` | `16` | Max parallel device-code link jobs passed to `-fsycl-max-parallel-link-jobs` (`0` = compiler default). Applies whenever per-TU AOT (`AUREX_SYCL_NO_RDC AND AUREX_SYCL_AOT_DG2`) is off — including default JIT builds (`AUREX_SYCL_AOT_DG2=OFF`) as well as RDC AOT builds (`AUREX_SYCL_AOT_DG2=ON`, `AUREX_SYCL_NO_RDC=OFF`). |
| `AUREX_LEVEL_ZERO_ROOT` | `""` | Optional Level Zero SDK root path override (`level_zero/ze_api.h` and `ze_loader`); otherwise auto-discovered from `LEVEL_ZERO_ROOT`, `ZE_ROOT`, or `C:/Program Files/LevelZeroSDK/*` on Windows. |

CMake integration (e.g., from **Aila**):

```cmake
add_subdirectory(path/to/Aurex aurex_build)
target_link_libraries(your_target PRIVATE Aurex::aurex)
```

### Portable CI & Host-Only Verification

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs host-only verification on both `ubuntu-latest` and `windows-latest` without requiring Intel oneAPI, Level Zero, or GPU hardware:

```bash
# Run host-only Python unit tests (script contracts, docs/header drift, static CMake checks)
python -m unittest discover -s tests/python -p "test_*.py" -v

# Run CMake script-mode static invariant checks (CMakePresets.json & GPU CTest metadata)
cmake -P tests/cmake/CheckRepoInvariants.cmake
```

CI also compile-checks every `.py` file with `py_compile`. You can also invoke `python ops/check_docs_drift.py` directly to validate umbrella header, kernel list, and test-banner alignment.

### Two-token routed NF4 projections

The Level Zero Nested256 Gate+Up+SwiGLU and Down append functions in
[ops_hc_moe.hpp](include/aurex/ops_hc_moe.hpp) accept an optional final argument
of type `aurex::detail::RoutedMoeMode`. Use the same mode for both projections.

- `Slot` (B0, default) processes each routed rank independently.
- `Pair` (B1) explicitly shares weight loads for matching experts. Each Top-8 row must contain distinct IDs. Duplicates within a row can leave outputs unwritten or cause concurrent writes. If uniqueness is uncertain, use `Slot` or `TileCachedL1L2`.
- `TileCachedL1L2` (G-C2-77) visits the same output tile across 16 slots and requests L1 and L2 caching (`ca.ca`) for packed Gate+Up and Down weights. It keeps per-rank arithmetic without a matching pass. Cache hits depend on hardware scheduling and routing.

The optimized modes require T=2, Top-8, H=2048 and I=512. Other valid shapes
fall back to `Slot`. The original dimension and alignment requirements still apply.
Invalid mode values raise `AurexException` before shape fallback.
Omit the mode to keep the default `Slot` behavior. Replace earlier experimental
`true` arguments with `RoutedMoeMode::Pair` and `false` with `RoutedMoeMode::Slot`.
The C++ signatures changed. Rebuild and relink callers against the updated headers.

Choose one comparison per run, `--bench-pair` or `--bench-gc2-77`. Add at most one of `--same-rank` or
`--shuffle-ranks` to vary the rank layout. Compare the `moe_chain_*` times
at matching `mix`, `p` (total matches) and `hot` (resident matches). The
reported bandwidth uses logical weight bytes and does not measure DRAM traffic.
For two-token MoE calls, `us/call` measures one invocation. The 40-layer estimate
is shown as `ms/window` and divided by two for `ms/input-token`. Neither figure
accounts for draft acceptance or measures time per generated token.

```powershell
python ops/gpu_lease.py --oneapi -- build\test_moe_quant.exe --bench-gc2-77
python ops/gpu_lease.py --oneapi -- build\test_moe_quant.exe --bench-gc2-77 --reverse-pair
```

## Verified GPU Results (Intel Arc A770, Windows 11 25H2, oneAPI 2026.2, Level Zero SDK 1.33.1)

> **Validated Environment**: Windows 11 25H2 + Intel Arc A770 (`Xe-HPG / DG2`, 512 EUs / 32 Xe-cores, Driver `32.0.101.9150`), Intel oneAPI `2026.2.0`, Intel oneDNN `3.13.2`. Linux x64 (Arc A770 / DG2) builds and passes integration tests through Aila; standalone oneDNN benchmark sweeps are validated on Windows 11, while newer Xe2/Xe3 architectures remain unverified.

- **Unit Test Suites (10 GPU unit test executables; 8/8 core suites verified at 0 errors and `0 B` spill/private across 231 `[KernelDiag]` records on A770, plus `test_mlx_quant` and `test_mxfp4`)**:
  - `test_aurex_mvp` · `test_aurex_v02` (17 test groups, `test_a1_sdpa_decode` through `test_f7_p2_safety_regressions`, incl. Split-K GQA SDPA, fusion dependency safety, Tier-3 SSA conflict guard, Pass 4 `DeviceArena::rewind` rollback, L0 kernel-arg ABI capture/replay, async/scratch lifetime & API/safety regression guards) · `test_gemm_ext` · `test_norm_tensor` (102 cases) · `test_conv_pool` · `test_fp16` · `test_moe_quant` · `test_mlx_quant` · `test_mxfp4` · `test_tier3_eltwise` (incl. Tier-3 v2 Prologue→Reduction→Epilogue, 3D flatten, Cast fusion, non-adjacent DAG clustering, and 8192-wide SLM staging).
- **Full-Tensor Audited Benchmark vs Intel oneDNN 3.13.2 (7 Suites, 202 Cases)**:
  - Full methodology, dispersion (IQR), GroupNorm layout controls, and 4K charts: [`bench/viz/BENCHMARK_METHODOLOGY.md`](bench/viz/BENCHMARK_METHODOLOGY.md) · [`bench/viz/aurex_vs_onednn_202cases.json`](bench/viz/aurex_vs_onednn_202cases.json).
  - **100% Element Coverage on Final-Output Tensor Verification**: `1,199,755,136 / 1,199,755,136` elements validated across final outputs of all 202 cases, **`mism = 0`**, **`nan_inf = 0`**, **`135/135` `aurex::detail::KernelRegistry` kernels across the 7 suites with `0 B` register spill / private memory** (Tier-3 runtime-compiled modules follow a separate `Tier3FusionCompiler` module path).
  - **SYCL `command_graph` Coverage**: `202/202` cases on Mode B and `202/202` cases on Mode C (`0` fallbacks).

| Subset | Cases | Mode A (Serialized, Primary) | Mode B (SYCL Graph vs L0 CL) | Mode C (Device-Side Timing) |
| :--- | :---: | :--- | :--- | :--- |
| **All Benchmarks** | `202` | **185W / 14T / 3L** · GM **`1.487×`** · Med `1.344×` | **117W / 42T / 43L** · GM **`1.310×`** · Med `1.051×` | **106W / 46T / 50L** · GM **`1.278×`** · Med `1.047×` |
| **Non-Reference Baselines** *(excl. 13 `ocl:ref:any`)* | `189` | **172W / 14T / 3L** · GM **`1.371×`** · Med `1.302×` | **105W / 41T / 43L** · GM **`1.163×`** · Med `1.047×` | **93W / 46T / 50L** · GM **`1.139×`** · Med `1.030×` |
| **Dense GEMM Only** *(BF16/FP16/INT8)* | `49` | **40W / 8T / 1L** · GM **`1.230×`** · Med `1.129×` | 14W / 16T / 19L · GM **`0.994×`** · Med `0.998×` | **19W / 8T / 22L** · GM **`1.024×`** · Med `1.005×` |
| **Compute-Intensive Kernels** | `94` | **77W / 14T / 3L** · GM **`1.248×`** · Med `1.173×` | 29W / 27T / 38L · GM **`0.977×`** · Med `0.995×` | 28W / 22T / 44L · GM **`0.976×`** · Med `0.989×` |

### Per-Suite Breakdown (202 Cases)

| Suite | Cases | Mode A (W/T/L · GM) | Mode B Graph (W/T/L · GM) | Mode C Device (W/T/L · GM) |
| :--- | :---: | :--- | :--- | :--- |
| `bench_vs_onednn` (BF16/INT8/SwiGLU/GEMV/Softmax) | `39` | 36W / 2T / 1L · **`1.386×`** | 18W / 10T / 11L · **`1.100×`** | 23W / 5T / 11L · **`1.169×`** |
| `bench_gemm_ext_vs_onednn` (NT GEMM & BMM) | `26` | 22W / 4T / 0L · **`1.202×`** | 10W / 8T / 8L · **`1.022×`** | 5W / 12T / 9L · `0.960×` |
| `bench_norm_tensor_vs_onednn` (LN/GN/SM/Red/Glue) | `39` | **39W / 0T / 0L** · **`2.222×`** | 31W / 6T / 2L · **`2.636×`** | 28W / 6T / 5L · **`2.312×`** |
| `bench_conv_pool_vs_onednn` (Conv/DW/Deconv/Pool/Resample) | `17` | 15W / 0T / 2L · **`1.574×`** | 7W / 1T / 9L · **`1.002×`** | 10W / 1T / 6L · **`1.016×`** |
| `bench_fp16_vs_onednn` (FP16 GEMM/GEMV/Norm/SM) | `28` | 23W / 5T / 0L · **`1.363×`** | 13W / 9T / 6L · **`1.262×`** | 15W / 3T / 10L · **`1.213×`** |
| `bench_moe_quant_vs_onednn` (MoE Grouped, W8A16, W8A8) | `19` | 16W / 3T / 0L · **`1.306×`** | 10W / 2T / 7L · **`1.011×`** | 8W / 3T / 8L · **`1.021×`** |
| `bench_eltwise_vs_onednn` (Unary/Binary & Tier-3 Fused DAGs) | `34` | **34W / 0T / 0L** · **`1.345×`** | **28W / 6T / 0L** · **`1.181×`** | 17W / 16T / 1L · **`1.183×`** |

### Headline Highlights (Arc A770)
- **4096³ Dense GEMM (NN & NT, Mode C TFLOPS)**:
  - BF16 NN: **`94.14 TFLOPS`** (Mode A `1.109×` · Mode B `1.084×` · Mode C `1.072×`) | BF16 NT: **`78.21 TFLOPS`** (`1.024× / 1.012× / 1.020×`)
  - FP16 NN: **`94.39 TFLOPS`** (Mode A `1.119×` · Mode B `1.094×` · Mode C `1.074×`) | FP16 NT: **`77.03 TFLOPS`** (`1.036× / 1.026× / 1.022×`)
- **Decode SDPA (`bf16`, `BH=128, S=2048, D=128`, standalone `bench_aurex_v02` A1)**: `379.7 GB/s` (**`94.2%`** of 403 GB/s DRAM roof, 10×-batched L0 Regular Replay).
- **Tier-3 v2 Fused DAGs (`2048×4096`, from `aurex_vs_onednn_202cases.json`)**: `Add+GeluErf+LayerNorm (f32)` **`2.33× / 2.76× / 2.69×`** (A/B/C); `Bias+GELU+Mul (f32)` **`2.15× / 2.37× / 2.44×`** (A/B/C).

Reproduce any oneDNN comparison suite (requires `AUREX_BUILD_BENCH=ON` and `AUREX_BUILD_ONEDNN_BENCH=ON`; serialized via repo-local lock in `ops/gpu_lease.py`, which coordinates processes sharing the same lock file and may clean up stale processes/restart the A770 driver on preflight failure):

```powershell
python ops/gpu_lease.py --oneapi -- build\bench_vs_onednn.exe --mode all
```

Use `--filter <substring>` (case-sensitive substring match) to run a single case, `--mode a|b|c|all` to select timing modes, and `--mult <n>` to scale sample counts. To regenerate `bench/viz/aurex_vs_onednn_202cases.json` from all 7 `*_vs_onednn.log` files (`202` cases, `--mode all`) and re-render charts:

```bash
# Extract audited JSON (requires --log-dir or AUREX_AUDIT_LOG_DIR; optional --out-dir defaults to bench/viz)
python bench/viz/extract_data.py --log-dir <path/to/logs> [--out-dir <dir>]

# Render bilingual 4K SVG/PNG charts (use --svg-only without a browser, or --browser <path> / AUREX_BROWSER)
python bench/viz/render_benchmark.py --svg-only
python bench/viz/render_benchmark.py --browser <path/to/chromium>
```

`bench/viz/extract_data.py` exits with status `2` if neither `--log-dir` nor `AUREX_AUDIT_LOG_DIR` is provided. The legacy single-locale chart script `bench/viz/render_charts.py` accepts the same `--svg-only`, `--browser <path>`, and `AUREX_BROWSER` options.

## Aila Integration Status (v0.3 / Direction D — Completed)

- `Aurex::aurex` is integrated into **Aila** via CMake (`add_subdirectory`), powering BF16/NF4 GEMM/GEMV, SDPA, Norm/RoPE, Qwen3.5 Hybrid decode ops (`hybrid_decode_ops.cpp`), Qwen4Exp Hyper-Connection / Nested-256 NF4 MoE / QSA ops (`hc_moe_decode_ops.cpp`), reusable LLM/Vision ops (`llm_ext_ops.cpp`), and zero-rebuild Level Zero Regular Command List Decode Graphs (`ExecutableGraph` + `GraphControl`) across `Qwen3Backend`, `Qwen35HybridBackend`, and `Qwen4ExpBnb4Backend` (with zero oneDNN fallback on the primary decode/prefill paths).

### Runtime Environment Variables

| Variable | Description |
| :--- | :--- |
| `AUREX_DEVICE_INDEX` | Explicit Level Zero GPU index override (`0, 1, ...`) |
| `AUREX_CACHE_DIR` | Override directory for Tier-3 `.zebin` SHA-256 disk cache |
| `AUREX_DUMP_ISA_DIR` | Dump per-kernel native `.zebin` binaries during `dump_kernel_diagnostics()` |
