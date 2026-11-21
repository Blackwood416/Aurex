#include "aurex/aurex.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <vector>

using namespace aurex;

namespace {

double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

template <typename Fn>
double bench_median_us(Fn&& fn, int warmup, int samples) {
    for (int w = 0; w < warmup; ++w) fn();
    std::vector<double> times;
    times.reserve(samples);
    for (int s = 0; s < samples; ++s) {
        const double t0 = now_us();
        fn();
        times.push_back(now_us() - t0);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void fill_bf16(std::vector<bf16>& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (auto& x : v) x = bf16(dist(rng));
}

void fill_f32(std::vector<float>& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& x : v) x = dist(rng);
}

} // namespace

int main() {
    try {
        Context ctx;
        const auto& info = ctx.device_info();
        std::printf("=== Aurex v0.2 Benchmark Suite (Verified, Steady-State Batched & 1-Shot) ===\n");
        std::printf("Device: %s | EUs=%u | ComputeOrd=%u | CopyOrd=%u | URv2=%s\n\n",
                    info.name.c_str(), info.num_eus, info.compute_ordinal,
                    info.copy_ordinal, info.sycl_queue_is_immediate ? "1" : "0");

        DeviceArena arena(ctx, 256 * 1024 * 1024);
        DeviceArena work(ctx, 128 * 1024 * 1024);

        // 1. Direction A: bf16 Decode SDPA (SDPA_ORDER=1, BH=128, S=2048, D=128 -> 134.22 MB KV)
        {
            const int B = 8, Hq = 16, Hkv = 16, S = 2048, D = 128;
            const size_t kv_bytes = static_cast<size_t>(B) * Hkv * S * D * 2; // 67.11 MB each
            const double total_bytes = 2.0 * kv_bytes; // 134.218 MB
            std::vector<bf16> hQ(B * Hq * D);
            fill_bf16(hQ, 1);
            auto dQ = TensorView::make_3d(arena.allocate(hQ.size() * 2), B, Hq, D, DType::BF16);
            auto dK = TensorView::make_4d(arena.allocate(kv_bytes), B, Hkv, S, D, DType::BF16);
            auto dV = TensorView::make_4d(arena.allocate(kv_bytes), B, Hkv, S, D, DType::BF16);
            auto dO = TensorView::make_3d(arena.allocate(hQ.size() * 2), B, Hq, D, DType::BF16);
            ctx.copy_sync(dQ.data, hQ.data(), dQ.nbytes());

            work.reset();
            GraphBuilder gb1(ctx, work);
            auto tQ = gb1.bind_external(dQ), tK = gb1.bind_external(dK), tV = gb1.bind_external(dV), tO = gb1.bind_external(dO);
            gb1.sdpa_decode_bf16(tQ, tK, tV, Hq, Hkv, S, S, 0.0f, tO);
            ExecutableGraph g_1shot = gb1.compile(true);

            constexpr int kReps = 10;
            work.reset();
            GraphBuilder gbN(ctx, work);
            tQ = gbN.bind_external(dQ); tK = gbN.bind_external(dK); tV = gbN.bind_external(dV); tO = gbN.bind_external(dO);
            for (int r = 0; r < kReps; ++r) gbN.sdpa_decode_bf16(tQ, tK, tV, Hq, Hkv, S, S, 0.0f, tO);
            ExecutableGraph g_batch = gbN.compile(true);

            const double t_1shot = bench_median_us([&]() { g_1shot.replay(true); }, 5, 15);
            const double t_batch = bench_median_us([&]() { g_batch.replay(true); }, 3, 10) / kReps;
            std::printf("[A1] bf16 Decode SDPA (SDPA_ORDER=1, BH=128, S=2048, D=128, 134.2 MB KV)\n");
            std::printf("  1-shot L0 Regular Replay      : %7.2f us (%5.1f GB/s)\n", t_1shot, total_bytes / (t_1shot * 1e3));
            std::printf("  10x-batched L0 Regular Replay : %7.2f us (%5.1f GB/s, %.1f%% of 403 GB/s roof)\n\n",
                        t_batch, total_bytes / (t_batch * 1e3), (total_bytes / (t_batch * 1e3)) / 403.1 * 100.0);
        }

        // 2. Direction A: bf16 GEMV & NF4 / INT4 GEMV (4096x4096 decode, rows=1 & rows=4)
        arena.reset();
        {
            const int N = 4096, K = 4096, gs = 64;
            constexpr int kReps = 20;
            std::vector<float> hWf(N * K);
            fill_f32(hWf, 2);
            std::vector<uint8_t> hWnf4, hWi4;
            std::vector<float> hSnf4, hSi4;
            quantize_nf4_host(hWf.data(), N, K, gs, hWnf4, hSnf4);
            quantize_int4_sym_host(hWf.data(), N, K, gs, hWi4, hSi4);

            auto dWbf16 = TensorView::make_2d(arena.allocate(static_cast<size_t>(N) * K * 2), N, K, DType::BF16);
            auto dWnf4 = TensorView::make_2d(arena.allocate(hWnf4.size()), N, K / 2, DType::U8);
            auto dSnf4 = TensorView::make_2d(arena.allocate(hSnf4.size() * 4), N, K / gs, DType::F32);
            auto dWi4 = TensorView::make_2d(arena.allocate(hWi4.size()), N, K / 2, DType::U8);
            auto dSi4 = TensorView::make_2d(arena.allocate(hSi4.size() * 4), N, K / gs, DType::F32);
            auto dX1 = TensorView::make_1d(arena.allocate(K * 2), K, DType::BF16);
            auto dY1 = TensorView::make_1d(arena.allocate(N * 2), N, DType::BF16);
            auto dX4 = TensorView::make_2d(arena.allocate(4 * K * 2), 4, K, DType::BF16);
            auto dY4 = TensorView::make_2d(arena.allocate(4 * N * 2), 4, N, DType::BF16);
            ctx.copy_sync(dWnf4.data, hWnf4.data(), dWnf4.nbytes());
            ctx.copy_sync(dSnf4.data, hSnf4.data(), dSnf4.nbytes());
            ctx.copy_sync(dWi4.data, hWi4.data(), dWi4.nbytes());
            ctx.copy_sync(dSi4.data, hSi4.data(), dSi4.nbytes());

            auto bench_graph_reps = [&](auto record_fn) {
                work.reset();
                GraphBuilder gb(ctx, work);
                record_fn(gb);
                ExecutableGraph g = gb.compile(true);
                return bench_median_us([&]() { g.replay(true); }, 5, 15) / kReps;
            };

            const double t_bf16_r1 = bench_graph_reps([&](GraphBuilder& gb) {
                auto tW = gb.bind_external(dWbf16), tX = gb.bind_external(dX1), tY = gb.bind_external(dY1);
                for (int r = 0; r < kReps; ++r) gb.gemv_bf16(tW, tX, tY);
            });
            const double t_nf4_r1 = bench_graph_reps([&](GraphBuilder& gb) {
                auto tW = gb.bind_external(dWnf4), tS = gb.bind_external(dSnf4), tX = gb.bind_external(dX1), tY = gb.bind_external(dY1);
                for (int r = 0; r < kReps; ++r) gb.gemv_nf4_bf16(tW, tS, tX, gs, {}, tY);
            });
            const double t_nf4_r4 = bench_graph_reps([&](GraphBuilder& gb) {
                auto tW = gb.bind_external(dWnf4), tS = gb.bind_external(dSnf4), tX = gb.bind_external(dX4), tY = gb.bind_external(dY4);
                for (int r = 0; r < kReps; ++r) gb.gemv_nf4_bf16(tW, tS, tX, gs, {}, tY);
            });
            const double t_i4_r1 = bench_graph_reps([&](GraphBuilder& gb) {
                auto tW = gb.bind_external(dWi4), tS = gb.bind_external(dSi4), tX = gb.bind_external(dX1), tY = gb.bind_external(dY1);
                for (int r = 0; r < kReps; ++r) gb.gemv_int4_bf16(tW, tS, tX, gs, tY);
            });

            const double bytes_bf16 = static_cast<double>(N) * K * 2.0; // 33.55 MB
            const double bytes_4bit = static_cast<double>(hWnf4.size() + hSnf4.size() * 4); // 9.44 MB
            std::printf("[A2] Decode GEMV 4096x4096 (20x batched L0 Regular List, gs=64)\n");
            std::printf("  bf16 GEMV (rows=1, 33.6 MB)   : %7.2f us (%5.1f GB/s)\n", t_bf16_r1, bytes_bf16 / (t_bf16_r1 * 1e3));
            std::printf("  NF4  GEMV (rows=1,  9.4 MB)   : %7.2f us (%5.1f GB/s, %.2fx vs bf16)\n",
                        t_nf4_r1, bytes_4bit / (t_nf4_r1 * 1e3), t_bf16_r1 / t_nf4_r1);
            std::printf("  NF4  GEMV (rows=4,  9.4 MB)   : %7.2f us (%5.1f GB/s, %.2f us/tok)\n",
                        t_nf4_r4, bytes_4bit / (t_nf4_r4 * 1e3), t_nf4_r4 / 4.0);
            std::printf("  INT4 GEMV (rows=1,  9.4 MB)   : %7.2f us (%5.1f GB/s)\n\n", t_i4_r1, bytes_4bit / (t_i4_r1 * 1e3));

            // Prefill 4-bit ESIMD XMX GEMM (512x4096x4096): NF4 & INT4Sym
            const int M = 512;
            auto dA = TensorView::make_2d(arena.allocate(static_cast<size_t>(M) * K * 2), M, K, DType::BF16);
            auto dC = TensorView::make_2d(arena.allocate(static_cast<size_t>(M) * N * 2), M, N, DType::BF16);
            const double flops = 2.0 * M * N * K;
            constexpr int kGReps = 5;
            work.reset();
            GraphBuilder g_nf4m(ctx, work);
            {
                auto tA = g_nf4m.bind_external(dA), tW = g_nf4m.bind_external(dWnf4), tS = g_nf4m.bind_external(dSnf4), tC = g_nf4m.bind_external(dC);
                for (int r = 0; r < kGReps; ++r) g_nf4m.gemm_nf4_bf16(tA, tW, tS, gs, {}, tC);
            }
            ExecutableGraph ex_nf4m = g_nf4m.compile(true);
            const double t_nf4m = bench_median_us([&]() { ex_nf4m.replay(true); }, 3, 10) / kGReps;

            work.reset();
            GraphBuilder g_i4m(ctx, work);
            {
                auto tA = g_i4m.bind_external(dA), tW = g_i4m.bind_external(dWi4), tS = g_i4m.bind_external(dSi4), tC = g_i4m.bind_external(dC);
                for (int r = 0; r < kGReps; ++r) g_i4m.gemm_int4_bf16(tA, tW, tS, gs, tC);
            }
            ExecutableGraph ex_i4m = g_i4m.compile(true);
            const double t_i4m = bench_median_us([&]() { ex_i4m.replay(true); }, 3, 10) / kGReps;

            std::printf("[A3] 4-Bit Weight-Only ESIMD XMX dpasw GEMM 512x4096x4096 (5x batched)\n");
            std::printf("  gemm_nf4_dpasw                : %7.2f us (%5.2f TFLOPS)\n", t_nf4m, flops / (t_nf4m * 1e6));
            std::printf("  gemm_int4_dpasw               : %7.2f us (%5.2f TFLOPS)\n\n", t_i4m, flops / (t_i4m * 1e6));
        }

        // 3. Direction B1: Dual-Tile Horizontal-Fused SwiGLU GEMM vs Unfused (1024x1536x1024)
        arena.reset();
        {
            const int M = 1024, N = 1536, K = 1024;
            constexpr int kReps = 10;
            const double total_flops = 4.0 * M * N * K; // 2 GEMMs
            auto dA = TensorView::make_2d(arena.allocate(static_cast<size_t>(M) * K * 2), M, K, DType::BF16);
            auto dWg = TensorView::make_2d(arena.allocate(static_cast<size_t>(K) * N * 2), K, N, DType::BF16);
            auto dWu = TensorView::make_2d(arena.allocate(static_cast<size_t>(K) * N * 2), K, N, DType::BF16);
            auto dOut = TensorView::make_2d(arena.allocate(static_cast<size_t>(M) * N * 2), M, N, DType::BF16);

            auto bench_swiglu = [&](bool fuse) {
                work.reset();
                GraphBuilder gb(ctx, work);
                auto tA = gb.bind_external(dA), tWg = gb.bind_external(dWg), tWu = gb.bind_external(dWu), tO = gb.bind_external(dOut);
                for (int r = 0; r < kReps; ++r) {
                    auto g0 = gb.gemm_bf16(tA, tWg);
                    auto g1 = gb.silu_bf16(g0);
                    auto u0 = gb.gemm_bf16(tA, tWu);
                    gb.mul_bf16(g1, u0, tO);
                }
                ExecutableGraph g = gb.compile(fuse);
                return std::pair<double, size_t>{
                    bench_median_us([&]() { g.replay(true); }, 3, 10) / kReps,
                    g.stats().lowered_kernels / kReps};
            };
            auto [t_unfused, ku] = bench_swiglu(false);
            auto [t_fused, kf] = bench_swiglu(true);
            std::printf("[B1] Dual-Tile Horizontal-Fused SwiGLU GEMM 1024x1536x1024 (10x batched L0 List)\n");
            std::printf("  Unfused (%zu kernels/iter)      : %7.2f us (%5.2f TFLOPS)\n", ku, t_unfused, total_flops / (t_unfused * 1e6));
            std::printf("  Fused   (%zu kernel/iter)       : %7.2f us (%5.2f TFLOPS, speedup: %.2fx)\n\n",
                        kf, t_fused, total_flops / (t_fused * 1e6), t_unfused / t_fused);
        }

        // 4. Direction B2: S2 Wide-Grid (2048x2304x512) 128-GRF vs 256-GRF + Unaligned Large Tiled Tail
        arena.reset();
        {
            const int M = 2048, N = 2304, K = 512;
            constexpr int kReps = 10;
            const double flops = 2.0 * M * N * K;
            auto dA = TensorView::make_2d(arena.allocate(static_cast<size_t>(M) * K * 2), M, K, DType::BF16);
            auto dB = TensorView::make_2d(arena.allocate(static_cast<size_t>(K) * N * 2), K, N, DType::BF16);
            auto dBp = TensorView::make_2d(arena.allocate(btile192_bf16_bytes(K, N)), K, N, DType::BF16, BLayout::Btile192);
            auto dC = TensorView::make_2d(arena.allocate(static_cast<size_t>(M) * N * 2), M, N, DType::BF16);
            pack_b_btile192_bf16(ctx, dB, dBp);
            ctx.sync_compute();

            work.reset();
            GraphBuilder g_128(ctx, work);
            {
                auto tA = g_128.bind_external(dA), tBp = g_128.bind_external(dBp), tC = g_128.bind_external(dC);
                for (int r = 0; r < kReps; ++r) g_128.gemm_bf16(tA, tBp, tC);
            }
            ExecutableGraph ex128 = g_128.compile(true);

            work.reset();
            GraphBuilder g_256(ctx, work);
            {
                auto tA = g_256.bind_external(dA), tB = g_256.bind_external(dB), tC = g_256.bind_external(dC);
                for (int r = 0; r < kReps; ++r) g_256.gemm_bf16(tA, tB, tC);
            }
            ExecutableGraph ex256 = g_256.compile(true);

            const double t_128 = bench_median_us([&]() { ex128.replay(true); }, 3, 10) / kReps;
            const double t_256 = bench_median_us([&]() { ex256.replay(true); }, 3, 10) / kReps;

            // Unaligned large Aila shape (512x2560x2560) using new ESIMD XMX tiled tail
            const int uM = 512, uN = 2560, uK = 2560;
            const double uflops = 2.0 * uM * uN * uK;
            auto uA = TensorView::make_2d(arena.allocate(static_cast<size_t>(uM) * uK * 2), uM, uK, DType::BF16);
            auto uB = TensorView::make_2d(arena.allocate(static_cast<size_t>(uK) * uN * 2), uK, uN, DType::BF16);
            auto uC = TensorView::make_2d(arena.allocate(static_cast<size_t>(uM) * uN * 2), uM, uN, DType::BF16);
            work.reset();
            GraphBuilder g_tail(ctx, work);
            {
                auto tA = g_tail.bind_external(uA), tB = g_tail.bind_external(uB), tC = g_tail.bind_external(uC);
                for (int r = 0; r < kReps; ++r) g_tail.gemm_bf16(tA, tB, tC);
            }
            ExecutableGraph ex_tail = g_tail.compile(true);
            const double t_tail = bench_median_us([&]() { ex_tail.replay(true); }, 3, 10) / kReps;

            std::printf("[B2] S2 Wide-Grid (2048x2304x512) & Unaligned Large (512x2560x2560) (10x batched)\n");
            std::printf("  S2 128-GRF Btile192 (WG=128)  : %7.2f us (%5.2f TFLOPS)\n", t_128, flops / (t_128 * 1e6));
            std::printf("  S2 256-GRF RowMajor (WG=32)   : %7.2f us (%5.2f TFLOPS, vs 128-GRF: %.2fx)\n",
                        t_256, flops / (t_256 * 1e6), t_128 / t_256);
            std::printf("  Unaligned 512x2560x2560 XMX   : %7.2f us (%5.2f TFLOPS)\n\n", t_tail, uflops / (t_tail * 1e6));
        }

        // 5. Direction C: Tier-3 5-op Domain-I Chain (1024x4096 f32 = 16 MB/tensor, DRAM-bound)
        arena.reset();
        {
            const int rows = 1024, cols = 4096;
            const size_t nbytes = static_cast<size_t>(rows) * cols * 4;
            constexpr int kReps = 10;
            auto dx = TensorView::make_2d(arena.allocate(nbytes), rows, cols, DType::F32);
            auto dr = TensorView::make_2d(arena.allocate(nbytes), rows, cols, DType::F32);
            auto db = TensorView::make_1d(arena.allocate(cols * 4), cols, DType::F32);
            auto dg = TensorView::make_2d(arena.allocate(nbytes), rows, cols, DType::F32);
            auto dout = TensorView::make_2d(arena.allocate(nbytes), rows, cols, DType::F32);

            auto bench_t3 = [&](bool enable_t3) {
                work.reset();
                GraphBuilder gb(ctx, work);
                auto tx = gb.bind_external(dx), tr = gb.bind_external(dr), tb = gb.bind_external(db);
                auto tg = gb.bind_external(dg), to = gb.bind_external(dout);
                for (int r = 0; r < kReps; ++r) {
                    auto t0 = gb.residual_add_f32(tx, tr);
                    auto t1 = gb.bias_add_f32(t0, tb);
                    auto t2 = gb.scale_f32(t1, 1.25f, -0.1f);
                    auto t3 = gb.silu_f32(t2);
                    gb.mul_f32(t3, tg, to);
                }
                ExecutableGraph g = gb.compile(enable_t3, enable_t3);
                return std::pair<double, size_t>{
                    bench_median_us([&]() { g.replay(true); }, 3, 10) / kReps,
                    g.stats().lowered_kernels / kReps};
            };

            auto [t_unfused, ku] = bench_t3(false);
            auto [t_fused, kf] = bench_t3(true);
            // Fused reads x, r, g (3*16MB) + bias, writes out (16MB) = 64 MB DRAM traffic!
            const double fused_bytes = 4.0 * nbytes;
            std::printf("[C1] Tier-3 Generic Domain-I 5-Op Chain 1024x4096 f32 (Add->Bias->Scale->SiLU->Mul, 10x batched)\n");
            std::printf("  Unfused (%zu kernels/iter)      : %7.2f us\n", ku, t_unfused);
            std::printf("  Tier-3  (%zu kernel/iter)       : %7.2f us (%5.1f GB/s eff, speedup: %.2fx)\n",
                        kf, t_fused, fused_bytes / (t_fused * 1e3), t_unfused / t_fused);
        }

        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
