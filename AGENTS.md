# Aurex Agent Guide

Aurex (`Aurex::aurex`) is a C++20 native Level Zero + ESIMD/SYCL GPU operator library and graph execution runtime for Intel Arc (Xe-HPG / DG2, e.g. A770) on Windows 11 / Intel oneAPI 2026.2+. It serves as the compute/graph body integrated into **Aila** via CMake `add_subdirectory`.

For architecture details, operator highlights, and published oneDNN comparisons, see [README.md](README.md). For benchmark timing modes (Mode A/B/C), IQR methodology, and GroupNorm layout controls, see [bench/viz/BENCHMARK_METHODOLOGY.md](bench/viz/BENCHMARK_METHODOLOGY.md).

---

## 1. Build & Verification

### Requirements
- Windows 10/11 x64, Intel oneAPI Base Toolkit 2026.2 (`icx-cl`, `setvars.bat`), Level Zero SDK (`ze_api.h` + `ze_loader.lib`, auto-discovered under `C:/Program Files/LevelZeroSDK/*` or `-DAUREX_LEVEL_ZERO_ROOT=<path>`), CMake >= 3.24, Ninja, Python 3.
- Building the 7 `*_vs_onednn` benchmarks additionally requires Intel oneDNN (`DNNLROOT` or oneAPI 2026.2) with `-DAUREX_BUILD_BENCH=ON -DAUREX_BUILD_ONEDNN_BENCH=ON`.

### Build Commands
```powershell
# Compile using the default win-jit preset (compile-only; safe for concurrent CPU work)
.\build.ps1

# Clean compile or select another preset (e.g. win-aot-dg2)
.\build.ps1 -Clean
.\build.ps1 -Preset win-aot-dg2

# Host-only documentation, umbrella header, and test-banner drift check (no GPU / oneAPI required)
python ops/check_docs_drift.py
```

### Portable CI & Host-Only Verification
[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on `ubuntu-latest` and `windows-latest` without GPU or oneAPI dependencies (compile-checking all `.py` files with `py_compile`, running the Python test suite, and running CMake script-mode invariant checks):
```bash
python -m unittest discover -s tests/python -p "test_*.py" -v
cmake -P tests/cmake/CheckRepoInvariants.cmake
```

> **Do NOT use `.\build.ps1 -RunTests` or `.\build.ps1 -RunBench` in shared, automated, or multi-agent sessions.** Both flags bypass `ops/gpu_lease.py` (`ops/out/gpu_lease.lock`) and its driver health/hang recovery ladder: `-RunTests` invokes `ctest --preset` directly (which only serializes tests within that single `ctest` process via `RESOURCE_LOCK aila_gpu`), and `-RunBench` executes `bench_aurex_mvp.exe` and `bench_aurex_v02.exe` directly via `cmd.exe` without `ctest` or `ops/gpu_lease.py`. Reserve `-RunTests` / `-RunBench` for single-user interactive Windows runs; in agent or parallel sessions, build first and wrap `ctest` or executables with `ops/gpu_lease.py` below.

### CMake Presets & CTest (`CMakePresets.json`)
`CMakePresets.json` defines configure, build, and test presets (`outputOnFailure: true`, Ninja, Release, `AUREX_BUILD_TESTS=ON`):
- `win-jit` (Windows, `build`, `icx-cl`, `AUREX_SYCL_AOT_DG2=OFF`)
- `win-aot-dg2` (Windows, `build-aot`, `icx-cl`, `AUREX_SYCL_AOT_DG2=ON`, `AUREX_SYCL_NO_RDC=ON`, `AUREX_SYCL_DEVICE_CODE_SPLIT=per_kernel`)
- `linux-aot-dg2` (Linux, `build-dg2`, `icpx`, `AUREX_SYCL_AOT_DG2=ON`, `AUREX_SYCL_NO_RDC=ON`, `AUREX_SYCL_DEVICE_CODE_SPLIT=per_kernel`)

```powershell
cmake --preset win-aot-dg2
cmake --build --preset win-aot-dg2
python ops/gpu_lease.py --oneapi -- ctest --preset win-aot-dg2
```
All 10 CTest targets in `CMakeLists.txt` set `LABELS "gpu;aurex"`, `RESOURCE_LOCK aila_gpu`, and `TIMEOUT 300`, serializing GPU tests within a single `ctest` invocation and enforcing a 300 s per-target timeout.

### CMake Options (`CMakeLists.txt`)
All 9 user-configurable `AUREX_*` options and cache variables:
- `AUREX_BUILD_TESTS` (`${PROJECT_IS_TOP_LEVEL}` default): build the 10 GPU verification test executables and register CTest targets (`ON` top-level, `OFF` via `add_subdirectory`).
- `AUREX_ENABLE_COMPILER_CACHE` (`OFF` default): enable `sccache` or `ccache` as `CMAKE_CXX_COMPILER_LAUNCHER` / `CMAKE_C_COMPILER_LAUNCHER` if found and no launcher is already set.
- `AUREX_BUILD_BENCH` (`${PROJECT_IS_TOP_LEVEL}` default): build standalone GPU benchmarks (`bench_aurex_mvp`, `bench_aurex_v02`).
- `AUREX_BUILD_ONEDNN_BENCH` (`${PROJECT_IS_TOP_LEVEL}` default): build the 7 `*_vs_onednn` suites when `AUREX_BUILD_BENCH=ON` and Intel oneDNN is found.
- `AUREX_SYCL_AOT_DG2` (`OFF` default): compile AOT for DG2 (`spir64_gen`, `-device dg2`, `-ze-intel-enable-auto-large-GRF-mode`). Required when verifying AOT spill/performance parity with Aila.
- `AUREX_SYCL_NO_RDC` (`ON` default): takes effect only when `AUREX_SYCL_AOT_DG2=ON` (`if(AUREX_SYCL_NO_RDC AND AUREX_SYCL_AOT_DG2)`), passing `-fno-sycl-rdc` and `-Xs` per-TU during compilation while linking with plain `-fsycl` (avoiding the Windows `icx-cl 2026.2` empty-table device link failure). Under JIT (`AUREX_SYCL_AOT_DG2=OFF`), `-Xs` with all four `-Xfinalizer` flags and `-fsycl-device-code-split` stay on the link line so `clang-offload-wrapper` never drops finalizer flags.
- `AUREX_SYCL_DEVICE_CODE_SPLIT` (`per_kernel` default; `per_source`, `auto`, `off`).
- `AUREX_SYCL_MAX_PARALLEL_LINK_JOBS` (`16` default, `0` = compiler default): active whenever per-TU AOT (`AUREX_SYCL_NO_RDC AND AUREX_SYCL_AOT_DG2`) is off, including default JIT builds (`AUREX_SYCL_AOT_DG2=OFF`) and RDC AOT builds (`AUREX_SYCL_AOT_DG2=ON`, `AUREX_SYCL_NO_RDC=OFF`).
- `AUREX_LEVEL_ZERO_ROOT` (`""` default): optional Level Zero SDK root path override (`level_zero/ze_api.h` + `ze_loader`), checked before `LEVEL_ZERO_ROOT` / `ZE_ROOT` env vars and `C:/Program Files/LevelZeroSDK/*` on Windows.

### Serialized GPU Execution (`ops/gpu_lease.py`)
Serialize every GPU test or benchmark run through the repo-local broker so parallel tasks never contend on the A770:
```powershell
python ops/gpu_lease.py --oneapi -- ctest --preset win-jit
python ops/gpu_lease.py --oneapi -- build\test_aurex_v02.exe
python ops/gpu_lease.py --oneapi -- build\bench_aurex_mvp.exe
python ops/gpu_lease.py --oneapi -- build\bench_vs_onednn.exe --mode all --filter 4096
```
- `ops/gpu_lease.py` enforces FIFO locking among processes using the same lock file (`ops/out/gpu_lease.lock`), checks driver health, and escalates hang recovery (process-tree kill -> `pnputil` A770 driver restart -> circuit breaker `ops/out/gpu_circuit_breaker.json`).
- Path overrides (CLI flags take precedence over environment variables):
  - `--setvars <path>` overrides `AUREX_SETVARS` and `ONEAPI_ROOT` (default: `C:\Program Files (x86)\Intel\oneAPI\setvars.bat`).
  - `--genrun <path>` overrides `AUREX_GENRUN` (external `genrun.exe` canary runner).
  - `--canary-bin <path>` overrides `AUREX_CANARY_BIN` (external `genrun` canary binary).
  - `--canary-exe <path>` overrides `AUREX_CANARY_EXE` (Aurex canary executable; falls back to `build/test_aurex_mvp.exe` or `build-aot/test_aurex_mvp.exe`).
- Platform behavior: `--help` and `--status` run on non-Windows hosts (e.g., Linux/macOS), while GPU lease acquisition, `--health`, `--recover`, and `--reset` remain Windows-only (`msvcrt`/`pnputil`/`taskkill`).
- `--filter <substring>` is a case-sensitive substring match; `--mode a|b|c|all` selects timing modes.

### Unit Test Suites (10 Executables — Must Pass Before Commit)
`test_aurex_mvp`, `test_aurex_v02` (17 groups, `test_a1_sdpa_decode` through `test_f7_p2_safety_regressions`, incl. Split-K GQA SDPA, fusion dependency safety, Tier-3 SSA guard, Pass 4 `DeviceArena::rewind` rollback, L0 kernel-arg ABI, async/scratch lifetimes, and safety regressions), `test_gemm_ext`, `test_norm_tensor` (102 cases), `test_conv_pool`, `test_fp16`, `test_moe_quant`, `test_mlx_quant`, `test_mxfp4`, `test_tier3_eltwise`.

---

## 2. Repository Map & Ownership

| Path | Role |
|---|---|
| `include/aurex/` | Public C++20 headers (`aurex.hpp` directly includes all 16 sibling headers: `context.hpp`, `memory.hpp`, `graph.hpp` incl. 4 MLX affine `GraphBuilder` ops `embedding_lookup_mlx_affine_bf16`/`gemv_mlx_affine_bf16`/`gemv_mlx_affine_gate_up_swiglu_bf16`/`gemm_mlx_affine_bf16`, `fusion.hpp`, `types.hpp`, `ops.hpp` incl. `sdpa_prefill_bf16` `sliding_window`/`gate` & `sdpa_gqa_splitk_bf16`/`append_sdpa_gqa_splitk_bf16_ctrl_l0`, `ops_norm_tensor.hpp` incl. `rms_norm_unit_offset_bf16`/`post_norm_add_pre_norm_unit_offset_bf16`, `ops_llm_ext.hpp` incl. `gdp_householder_scan_gated_norm_bf16` with `nh` in `1..4`, `ops_mlx_quant.hpp`, `ops_mxfp4.hpp`, and remaining `ops_*.hpp`) |
| `src/runtime/context.cpp` | `Context` wrapping in-order SYCL queue + native L0 Regular Command Queue (`compute_ordinal`) + dedicated `COPY`-only Immediate Command List (`copy_ordinal`), external scratch alloc/free hooks, `KernelRegistry` |
| `src/runtime/memory.cpp` | `DeviceArena` (256 B sub-slice bump allocator + `rewind()`), `PinnedHostBuffer`, `UncachedHostBuffer` (TDR-safe `max_spins_for_ms`, `DoorbellBlock`), static `EventPool` |
| `src/runtime/graph_builder.cpp`, `graph_compile.cpp`, `graph_lower.cpp` | `GraphBuilder` (Passes 1–4: Epilogue/SwiGLU -> Domain-I Add+RMSNorm -> Tier-3 DAG -> Liveness Arena -> L0 Regular Command List emission; incl. 2/3/4/5/6/8-bit MLX affine ops) & `ExecutableGraph` |
| `src/runtime/tier3_fusion.cpp` | `Tier3FusionCompiler`: OpenCL-C codegen -> in-process `ocloc64.dll` (or `ocloc.exe` fallback) -> `zeModuleCreate` -> SHA-256 `.zebin` disk cache |
| `src/internal/kernel_registry.hpp` | `KernelRegistry`: extracts and caches native `ze_kernel_handle_t`, verifies `numKernelArgs`, prints `[KernelDiag]` spill/private/SLM stats, optional `.zebin` dump |
| `src/kernels/` | 26 kernel TUs — Domain-II ESIMD XMX GEMMs & Quant (`gemm_bf16.cpp`, `gemm_bf16_grf256.cpp`, `gemm_ext_bf16.cpp`, `gemm_int8.cpp`, `quant_int4_nf4.cpp`, `quant_nf4_gemm.cpp`, `quant_w4a8_gemm.cpp`, `quant_mlx_affine.cpp`, `quant_mlx_hc_moe.cpp` [2/3/4/5/6/8-bit MLX affine GEMV/GEMM/SwiGLU/Embedding/MoE incl. `bits == 4, group_size == 256` fast paths], `quant_mxfp4.cpp` [OCP MXFP4 GEMV/GEMM/MoE, `grouped_mxfp4_w2_col_f32`, routed/dispatched W1/W2 + 6 L0 appenders]), Domain-I / SDPA / Hybrid / MoE / LLM ext (`sdpa_bf16.cpp`, `domain1_ops.cpp`, `domain1_bf16_ops.cpp`, `hybrid_decode_ops.cpp`, `hc_moe_decode_ops.cpp`, `qsa_indexer_ops.cpp`, `llm_ext_ops.cpp`, `norm_tensor_ops.cpp`, `norm_unit_offset_ops.cpp`, `conv_pool_ops.cpp`, `pool_resample_ops.cpp`, `ops_fp16.cpp`, `ops_fp16_gemm.cpp`, `moe_quant_ops.cpp`, `qsa_gdn_xmx_ops.cpp`, `eltwise_ext_ops.cpp`) |
| `tests/` & `bench/` | 10 GPU unit test binaries, 2 standalone benchmarks, 7 `*_vs_onednn` audited suites, `bench/viz/` charts & JSON |

---

## 3. Critical Hardware & Compiler Invariants (DG2 / Arc A770)

Follow these non-negotiable constraints when writing or modifying kernels and runtime code:

1. **Zero Register Spill & Private Memory Gate**:
   - Every kernel registered in `KernelRegistry` must maintain `spillMemSize == 0 B` and `privateMemSize == 0 B` (verified via `ctx.dump_kernel_diagnostics()`).
   - Keep the official IGC ESIMD VC finalizer flags in `CMakeLists.txt`: `-Xfinalizer -SBIDBundle -Xfinalizer -SWSBDepReduction -Xfinalizer -nopresched -Xfinalizer -twoSrcBundleBCR`.
   - Under `AUREX_SYCL_AOT_DG2=ON`, keep `-ze-intel-enable-auto-large-GRF-mode` in `ocloc` options: `icx-cl`'s `spir64_gen` AOT path drops per-kernel `grf_size<256>` properties without it, forcing ESIMD `dpasw` GEMMs into 128-GRF spills.

2. **Strict Level Zero Kernel-Arg ABI**:
   - Always extract native `ze_kernel_handle_t` via `KernelRegistry::get_or_load<KernelT>(ctx, key, expected_args)` with the exact `expected_args` count; any mismatch throws `AurexException`.
   - In SYCL kernels dispatched directly via Level Zero (`zeCommandListAppendLaunchKernel`), allocate SLM with `sycl::ext::oneapi::group_local_memory_for_overwrite` instead of `sycl::local_accessor` (which injects hidden kernel arguments and drifts L0 ABI).
   - Never reuse overlapping SLM slots across barriers without separating read/write regions (see `SoftmaxBf16Reg1024Kernel` WAR race fix in `src/kernels/norm_tensor_ops.cpp`).

3. **Context, Scratch & Graph Lifetime Rules**:
   - `Context` is single-threaded for graph construction, compilation, and submission.
   - `Context::scratch_buffer(bytes)` retains retired allocations until `~Context()` so pre-recorded L0 Regular Command Lists pointing at earlier scratch buffers stay valid; never free retired scratch early.
   - When `Context` wraps an external Aila `sycl::queue`, both `ExternalAllocFn` and `ExternalFreeFn` must be provided together so scratch allocations stay on Aila's USM ledger.
   - `GraphBuilder::compile()` must leave `DeviceArena` cleanly rewound (`DeviceArena::rewind`) if Pass 3 or Pass 4 throws; keep Pass 1–4 dependency barriers intact across reads, writes, Tier-3 clusters, and `CustomL0Callback` nodes.
   - `ExecutableGraph::replay(false)` is asynchronous; any mutation (`update_control`), move-assignment, or destruction must synchronize first when `pending_async_` is set.

4. **Numeric Precision & Fast-Path Boundaries**:
   - Aurex compiles with `/fp:precise` (Windows) / `-fno-fast-math` (Linux); preserve exact IEEE/BF16 semantics.
   - Respect GEMM fast-path preconditions: unaligned `BLayout::Btile192` shapes throw `AurexException` in both BF16 and INT8 paths, while unaligned `BLayout::RowMajor` shapes fall back to boundary-guarded tiled tail kernels:
     - `BLayout::Btile192` BF16 fast path: `M % 256 == 0`, `N % 192 == 0`, `K % 32 == 0` (throws `AurexException` if unaligned).
     - INT8 fast paths: `M % 256 == 0`, `N % 192 == 0`, `K % 64 == 0` for `Btile192` (throws `AurexException` if unaligned) and `256x192` paths (`None` / `Bias` / `ResidualAdd` / `BiasResidualAdd` epilogues); `M % 256 == 0`, `N % 128 == 0`, `K % 64 == 0` for `RowMajor` GRF256 `None`; `M % 64 == 0`, `N % 64 == 0`, `K % 64 == 0` for `RowMajor` `64x64` `None`.
     - `NF4` / `INT4Sym` GEMM: rejects odd `K`; aligned `BK=64` fast path (`group_size=64`) with generic `BK=32` path.
   - Validate all kernel/fusion changes with 100% element coverage against CPU/FP32 or oneDNN references (`mism == 0`, `nan_inf == 0`).

5. **Environment Variables (Active Only)**:
   - `AUREX_DEVICE_INDEX`: explicit Level Zero GPU index override (`0, 1, ...`) in `src/runtime/context.cpp`.
   - `AUREX_CACHE_DIR`: override directory for Tier-3 `.zebin` SHA-256 disk cache in `src/runtime/tier3_fusion.cpp`.
   - `AUREX_DUMP_ISA_DIR`: directory to dump per-kernel native `.zebin` binaries during `dump_kernel_diagnostics()` in `src/internal/kernel_registry.hpp`.

---

## 4. Aila Integration & Commit Hygiene

- **Cross-Repo Contract**: Aila links `Aurex::aurex` via `add_subdirectory` (`AILA_AUREX_DIR`, default `../Aurex`) and calls Aurex for BF16/NF4 GEMM/GEMV, SDPA, Norm/RoPE, `hybrid_decode_ops.cpp`, `hc_moe_decode_ops.cpp`, `llm_ext_ops.cpp`, `quant_nf4_gemm.cpp`, and Level Zero Decode Graphs (`ExecutableGraph` + `GraphControl`). Any change to public headers under `include/aurex/`, `GraphControl` layout, `CustomL0Callback`, or `hybrid_decode_ops.cpp` must be verified against Aila's build and tests as well.
- **No Stale Benchmark Claims**: Never hand-edit summary ratios in `README.md` or `bench/viz/BENCHMARK_METHODOLOGY.md` without matching `bench/viz/aurex_vs_onednn_202cases.json`. `bench/viz/extract_data.py` requires `--log-dir <dir>` or `AUREX_AUDIT_LOG_DIR` (all 7 `*_vs_onednn.log` files, `--mode all`, 202 cases; optional `--out-dir <dir>` defaults to `bench/viz`). Both `bench/viz/render_benchmark.py` and `bench/viz/render_charts.py` support `--svg-only` (skip headless PNG rendering) and `--browser <path>` / `AUREX_BROWSER` (override headless Chromium/Edge/Chrome discovery).
- **Commit Discipline**: Keep generated build artifacts (`build/`, `ops/out/`) untracked, verify all relevant GPU tests pass after the final edit, and commit verified changes cleanly.
