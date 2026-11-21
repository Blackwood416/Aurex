# Aurex

**Aurex** (*Aurum* + *Xe / Extreme*) is a zero-descriptor-tax, Level Zero & ESIMD native GPU operator library and graph execution runtime built specifically for **Intel Arc (Xe-HPG / DG2)** GPUs on Windows 11 / oneAPI 2026.2+.

Designed as the hardware body to pair with the **Aila** inference engine — replacing `oneDNN`'s descriptor overhead, implicit format reorders, and limited trailing post-ops with hand-tuned ESIMD/SYCL kernels and native Level Zero execution.

## Architectural Pillars (Empirically Derived from Arc-ISA-Research P1–P14)

1. **Tier-1 Control-Plane Execution (`aurex::GraphBuilder` / `ExecutableGraph`)**:
   - Compiles recorded operator graphs directly into closed **native Level Zero Regular Command Lists** (`zeCommandListClose` + `zeCommandQueueExecuteCommandLists`), using `zeCommandListAppendBarrier` (avoiding per-node `zeEvent` ~2x tax) and fixed-address `GraphControl` indirect scalar tables for zero-rebuild dynamic replays (`~0.484 us/edge` hardware launch gap, 1-replay break-even).
   - Greedy liveness interval allocator packing virtual intermediates into a caller-owned `DeviceArena`.
2. **Tier-2 Domain-II Matrix Fusion (`src/kernels/gemm_bf16.cpp`, `src/kernels/gemm_int8.cpp`)**:
   - Hand-tuned, spill-free **ESIMD XMX `dpasw<8,8>`** cores (`64 B` coalesced staging/epilogue, bit-swapped SLM A layout, peeled K-loop, full-wave `32`-WG `int8 BK=64 BN=192`, `GEMM_SWIZZLE=2` gated on `GRID_N >= 11 && WGs >= 32`) supporting both zero-prepack `RowMajor` and `Btile192` layouts, plus arbitrary-shape boundary-guarded tail kernels.
   - Compile-time C++20 Epilogues (`Bias`, `SiLU`, `BiasSiLU`, `ResidualAdd`, `BiasResidualAdd`) **automatically absorbed** by `GraphBuilder::compile()` directly into the GRF register writeback pass (zero extra DRAM round-trips, zero runtime JIT stall).
3. **Explicit Hardware Copy Engine (`ordinal 1`) & Zero-Cliff Memory Pools (`aurex::Context`, `aurex::memory`)**:
   - Explicitly pins asynchronous DMA to Level Zero's `COPY`-only Main Copy Engine (`ordinal 1` Immediate Command List), preserving true hardware Compute+Copy overlap (`91.6%–99.95%`) even when `UR_LOADER_USE_LEVEL_ZERO_V2=1` is enabled.
   - `DeviceArena` eliminates the oneAPI 2026.2 UMF `>= 16 MB` allocation cliff (`636–1863 us`).
   - `EventPool` reuses pre-allocated `zeEvent`s via `zeEventHostReset` (`0.10–0.20 us` vs `103–232 us` pool creation).
   - `UncachedHostBuffer` (`ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED`) provides GPU-polled doorbell coherency with built-in TDR-calibrated spin ceilings (`UncachedHostBuffer::max_spins_for_ms`, grounded in measured `1123 ns/spin`).

## Build & Verify (Windows 11 + oneAPI 2026.2 + Level Zero SDK 1.33.1)

```powershell
.\build.ps1 -RunTests -RunBench
```

Or integrate directly into CMake (e.g., from **Aila**):

```cmake
add_subdirectory(path/to/Aurex aurex_build)
target_link_libraries(your_target PRIVATE Aurex::aurex)
```

## Verified GPU Results (Intel Arc A770, Windows 11 25H2, oneAPI 2026.2, Level Zero SDK 1.33.1)

- **Correctness Suite (`test_aurex_mvp.exe`)**: **7/7 groups PASS (`0 errors`)** across L0 topology (`compute_ord=0`, `copy_ord=1`), `DeviceArena`, `EventPool`, 15 `bf16` GEMM configs (S1 RowMajor/Btile192 × all 6 Epilogues + odd tail), 9 `int8` `BK=64` full-wave GEMM configs (exact `int64` match), Domain-I ops (aligned + odd), `GraphBuilder` Auto-Fusion (`7 -> 3` kernels, Arena reuse `196608/327680 B`, 3× dynamic `GraphControl` replays), concurrent `ordinal 1` Copy Engine `8 MB` H2D/D2H + GEMM, and 20/20 TDR-calibrated `UncachedHostBuffer` doorbell handshakes.
- **Benchmark Suite (`bench_aurex_mvp.exe`, 2 independent runs, spot-verified `0` errors)**:
  - `bf16` GEMM `1024x1536x512` (steady-state warm-L3 `20x` batched L0 Regular List):
    - `nopack_dpasw`: **`34.17 / 34.67 us`** (`46.5–47.1 TFLOPS`)
    - `btile192_dpasw`: **`31.51 / 31.57 us`** (`51.0–51.1 TFLOPS`)
    - `GEMM + Bias + SiLU`: Unfused (`3` kernels) `53.38 / 53.90 us` $\rightarrow$ Auto-Fused (`1` kernel) **`33.62 / 33.64 us`** (**`1.59x–1.60x`** speedup; fused Bias+SiLU adds only `+2.1 us`!)
  - `int8` GEMM `1024x1536x512` (`BK=64` full-wave, warm-L3 `20x` batched L0 Regular List):
    - `nopack_bk64_dpasw`: **`25.33 / 25.38 us`** (`63.5–63.6 TOPS`)
    - `btile192_bk64_dpasw`: **`22.39 / 22.40 us`** (`71.9–72.0 TOPS`)
  - Domain-I `ResidualAdd + RMSNorm` `1024x4096 f32` (`64 MB` DRAM traffic, `20x` batched L0 Regular List):
    - Unfused (`2` kernels) `218.48 / 218.76 us` $\rightarrow$ Auto-Fused (`1` kernel) **`205.83 / 206.66 us`** (`324.8–326.1 GB/s`, `1.06x`)
  - `L=64` small-kernel chain (1-shot submit + sync wall time):
    - Eager SYCL `in_order`: `480.90 / 514.80 us` (`7.51–8.04 us/kernel`)
    - Aurex Native L0 Regular List: **`147.60 / 147.70 us`** (`2.31 us/kernel`, **`3.26x–3.49x`** speedup, compile `~695 us`)

## MVP Scope & Next-Session Roadmap

- **v0.1 MVP (implemented & GPU-verified)**:
  - Native Level Zero `Context` (`ordinal 0` Compute Queue + `ordinal 1` Main Copy Engine), `DeviceArena`, `PinnedHostBuffer`, `UncachedHostBuffer` (+ TDR-safe `DoorbellBlock`), static `EventPool`.
  - `GraphBuilder` + `ExecutableGraph` with automatic Epilogue Absorption, `ResidualAdd + RMSNorm` Domain-I fusion, Arena liveness reuse, and `GraphControl` dynamic replay.
  - `bf16` GEMM (`RowMajor` & `Btile192`, all 6 Epilogues + odd tail), `int8` GEMM (`BK=64` full-wave `RowMajor` & `Btile192`, 4 Epilogues + odd tail), `f32` `RMSNorm`, `FusedAddRMSNorm`, `Softmax`, `GEMV`.
- **v0.2 Next Steps (in dedicated Aurex workspace)**:
  - Add `bf16` SDPA (`SDPA_ORDER=1`, 99.5% DRAM roof) and `INT4`/`NF4` weight-only GEMV/GEMM for direct `Aila` drop-in replacement.
  - Add dual-tile `SwiGLU` GEMM Epilogue and `grf256` multi-resident wide-grid (`S2+`) ESIMD GEMM path.
  - Add Tier-3 generic Domain-I DAG codegen (`ocloc` / `zeModuleCreate` + SHA-256 binary cache) for arbitrary pointwise/reduction chains.
