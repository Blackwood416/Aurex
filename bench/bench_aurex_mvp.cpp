#include "aurex/aurex.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace aurex;

namespace {

double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(
               clock::now().time_since_epoch())
        .count();
}

template <typename Fn>
double bench_median_us(Fn&& fn, int warmup, int samples, int batch) {
    for (int w = 0; w < warmup; ++w) fn(batch);
    std::vector<double> times;
    times.reserve(samples);
    for (int s = 0; s < samples; ++s) {
        const double t0 = now_us();
        fn(batch);
        const double dt = (now_us() - t0) / static_cast<double>(batch);
        times.push_back(dt);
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

void fill_i8(std::vector<int8_t>& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(-10, 10);
    for (auto& x : v) x = static_cast<int8_t>(dist(rng));
}

// Verify one spot element against exact CPU dot product so no silent no-op can ever pass.
void verify_bf16_spot(Context& ctx, const std::vector<bf16>& hA,
                      const std::vector<bf16>& hB, const std::vector<bf16>* hBias,
                      const TensorView& dC, int M, int N, int K, EpilogueKind epi) {
    std::vector<bf16> hC(M * N);
    ctx.copy_sync(hC.data(), dC.data, dC.nbytes());
    int errs = 0;
    for (int r : {0, M / 2, M - 1}) {
        for (int c : {0, N / 2, N - 1}) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(static_cast<float>(hA[r * K + k])) *
                       static_cast<double>(static_cast<float>(hB[k * N + c]));
            }
            if (epi == EpilogueKind::BiasSiLU) {
                acc += static_cast<double>(static_cast<float>((*hBias)[c]));
                acc = acc / (1.0 + std::exp(-acc));
            }
            const float ref = static_cast<float>(bf16(static_cast<float>(acc)));
            const float got = static_cast<float>(hC[r * N + c]);
            if (std::abs(got - ref) > 3e-2f + 3e-2f * std::abs(ref)) ++errs;
        }
    }
    if (errs != 0) {
        throw AurexException("Benchmark sanity check failed (bf16 errors=" +
                             std::to_string(errs) + ")");
    }
}

void verify_int8_spot(Context& ctx, const std::vector<int8_t>& hA,
                      const std::vector<int8_t>& hB, const TensorView& dC,
                      int M, int N, int K) {
    std::vector<int32_t> hC(M * N);
    ctx.copy_sync(hC.data(), dC.data, dC.nbytes());
    int errs = 0;
    for (int r : {0, M / 2, M - 1}) {
        for (int c : {0, N / 2, N - 1}) {
            int64_t acc = 0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<int64_t>(hA[r * K + k]) * hB[k * N + c];
            }
            if (hC[r * N + c] != acc) ++errs;
        }
    }
    if (errs != 0) {
        throw AurexException("Benchmark sanity check failed (int8 errors=" +
                             std::to_string(errs) + ")");
    }
}

} // namespace

int main() {
    try {
        Context ctx;
        const auto& info = ctx.device_info();
        std::printf("=== Aurex v0.1 MVP Benchmark (Verified, Honest Timing) ===\n");
        std::printf("Device: %s | EUs=%u | ComputeOrd=%u | CopyOrd=%u | URv2=%s\n\n",
                    info.name.c_str(), info.num_eus, info.compute_ordinal,
                    info.copy_ordinal, info.sycl_queue_is_immediate ? "1" : "0");

        DeviceArena arena(ctx, 128 * 1024 * 1024);

        // 1. S1 (1024x1536x512) bf16 GEMM (RowMajor, Btile192, Fused Bias+SiLU)
        //    Measured via 20-repeat batched L0 Regular Command List (amortizing WDDM sync
        //    without ever re-submitting the same command list concurrently in flight!).
        {
            const int M = 1024, N = 1536, K = 512;
            const double flops = 2.0 * M * N * K;
            constexpr int kReps = 20;
            std::vector<bf16> hA(M * K), hB(K * N), hBias(N);
            fill_bf16(hA, 1);
            fill_bf16(hB, 2);
            fill_bf16(hBias, 3);

            auto dA = TensorView::make_2d(arena.allocate(M * K * 2), M, K, DType::BF16);
            auto dB = TensorView::make_2d(arena.allocate(K * N * 2), K, N, DType::BF16);
            auto dBp = TensorView::make_2d(arena.allocate(btile192_bf16_bytes(K, N)),
                                           K, N, DType::BF16, BLayout::Btile192);
            auto dBias = TensorView::make_1d(arena.allocate(N * 2), N, DType::BF16);
            auto dC = TensorView::make_2d(arena.allocate(M * N * 2), M, N, DType::BF16);
            ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
            ctx.copy_sync(dB.data, hB.data(), dB.nbytes());
            ctx.copy_sync(dBias.data, hBias.data(), dBias.nbytes());
            pack_b_btile192_bf16(ctx, dB, dBp);
            ctx.sync_compute();

            DeviceArena g_arena(ctx, 64 * 1024 * 1024);
            auto bench_bf16_graph = [&](const TensorView& Bv, bool with_bias_silu, bool fuse) {
                g_arena.reset();
                GraphBuilder gb(ctx, g_arena);
                auto tA = gb.bind_external(dA);
                auto tB = gb.bind_external(Bv);
                auto tBi = gb.bind_external(dBias);
                auto tOut = gb.bind_external(dC);
                for (int r = 0; r < kReps; ++r) {
                    if (!with_bias_silu) {
                        gb.gemm_bf16(tA, tB, tOut);
                    } else {
                        auto y0 = gb.gemm_bf16(tA, tB);
                        auto y1 = gb.bias_add_bf16(y0, tBi);
                        gb.silu_bf16(y1, tOut);
                    }
                }
                ExecutableGraph g = gb.compile(fuse);
                g.replay(true);
                verify_bf16_spot(ctx, hA, hB, &hBias, dC, M, N, K,
                                 with_bias_silu ? EpilogueKind::BiasSiLU : EpilogueKind::None);
                const double t_total = bench_median_us(
                    [&](int) { g.replay(true); }, 5, 20, 1);
                return std::pair<double, GraphStats>{t_total / kReps, g.stats()};
            };

            auto [t_nopack, st0] = bench_bf16_graph(dB, false, true);
            auto [t_btile, st1] = bench_bf16_graph(dBp, false, true);
            auto [t_unfused, st_u] = bench_bf16_graph(dBp, true, false);
            auto [t_fused, st_f] = bench_bf16_graph(dBp, true, true);

            std::printf("[bf16 GEMM 1024x1536x512 (L0 Regular List, 20x batched, verified)]\n");
            std::printf("  nopack_dpasw                  : %7.2f us (%5.2f TFLOPS)\n",
                        t_nopack, flops / (t_nopack * 1e6));
            std::printf("  btile192_dpasw                : %7.2f us (%5.2f TFLOPS)\n",
                        t_btile, flops / (t_btile * 1e6));
            std::printf("  Unfused GEMM+Bias+SiLU (%2zu k) : %7.2f us/iter\n",
                        st_u.lowered_kernels / kReps, t_unfused);
            std::printf("  Fused   GEMM+Bias+SiLU (%2zu k) : %7.2f us/iter (%5.2f TFLOPS, speedup: %.2fx)\n\n",
                        st_f.lowered_kernels / kReps, t_fused, flops / (t_fused * 1e6),
                        t_unfused / t_fused);
        }

        // 2. S1 (1024x1536x512) int8 GEMM (BK=64 full-wave)
        arena.reset();
        {
            const int M = 1024, N = 1536, K = 512;
            const double ops = 2.0 * M * N * K;
            constexpr int kReps = 20;
            std::vector<int8_t> hA(M * K), hB(K * N);
            fill_i8(hA, 4);
            fill_i8(hB, 5);
            auto dA = TensorView::make_2d(arena.allocate(M * K), M, K, DType::I8);
            auto dB = TensorView::make_2d(arena.allocate(K * N), K, N, DType::I8);
            auto dBp = TensorView::make_2d(arena.allocate(btile192_int8_bytes(K, N)),
                                           K, N, DType::I8, BLayout::Btile192);
            auto dC = TensorView::make_2d(arena.allocate(M * N * 4), M, N, DType::I32);
            ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
            ctx.copy_sync(dB.data, hB.data(), dB.nbytes());
            pack_b_btile192_int8(ctx, dB, dBp);
            ctx.sync_compute();

            DeviceArena g_arena(ctx, 16 * 1024 * 1024);
            auto bench_i8 = [&](const TensorView& Bv) {
                g_arena.reset();
                GraphBuilder gb(ctx, g_arena);
                auto tA = gb.bind_external(dA);
                auto tB = gb.bind_external(Bv);
                auto tC = gb.bind_external(dC);
                for (int r = 0; r < kReps; ++r) gb.gemm_int8(tA, tB, tC);
                ExecutableGraph g = gb.compile(true);
                g.replay(true);
                verify_int8_spot(ctx, hA, hB, dC, M, N, K);
                return bench_median_us([&](int) { g.replay(true); }, 5, 20, 1) / kReps;
            };
            const double t_nopack = bench_i8(dB);
            const double t_btile = bench_i8(dBp);
            std::printf("[int8 GEMM 1024x1536x512 (BK=64 full-wave, L0 Regular List, 20x batched, verified)]\n");
            std::printf("  nopack_bk64_dpasw             : %7.2f us (%5.2f TOPS)\n",
                        t_nopack, ops / (t_nopack * 1e6));
            std::printf("  btile192_bk64_dpasw           : %7.2f us (%5.2f TOPS)\n\n",
                        t_btile, ops / (t_btile * 1e6));
        }

        // 3. Domain-I Fused Add+RMSNorm vs Unfused (1024x4096 f32 = 16 MB/tensor -> DRAM bound!)
        arena.reset();
        {
            const int rows = 1024, cols = 4096;
            constexpr int kReps = 20;
            const size_t nbytes = static_cast<size_t>(rows) * cols * 4; // 16 MB
            std::vector<float> hx(rows * cols), hr(rows * cols), hw(cols);
            fill_f32(hx, 6);
            fill_f32(hr, 7);
            fill_f32(hw, 8);
            auto dx = TensorView::make_2d(arena.allocate(nbytes), rows, cols, DType::F32);
            auto dr = TensorView::make_2d(arena.allocate(nbytes), rows, cols, DType::F32);
            auto dw = TensorView::make_1d(arena.allocate(cols * 4), cols, DType::F32);
            auto dy = TensorView::make_2d(arena.allocate(nbytes), rows, cols, DType::F32);
            auto dout = TensorView::make_2d(arena.allocate(nbytes), rows, cols, DType::F32);
            ctx.copy_sync(dx.data, hx.data(), nbytes);
            ctx.copy_sync(dr.data, hr.data(), nbytes);
            ctx.copy_sync(dw.data, hw.data(), cols * 4);

            DeviceArena g_arena(ctx, 16 * 1024 * 1024);
            auto bench_norm = [&](bool fuse) {
                g_arena.reset();
                GraphBuilder gb(ctx, g_arena);
                auto tx = gb.bind_external(dx);
                auto tr = gb.bind_external(dr);
                auto tw = gb.bind_external(dw);
                auto ty = gb.bind_external(dy);
                auto to = gb.bind_external(dout);
                for (int r = 0; r < kReps; ++r) {
                    gb.residual_add_f32(tx, tr, ty);
                    gb.rmsnorm_f32(ty, tw, 1e-5f, to);
                }
                ExecutableGraph g = gb.compile(fuse);
                g.replay(true);
                return bench_median_us([&](int) { g.replay(true); }, 5, 20, 1) / kReps;
            };
            const double t_unfused = bench_norm(false);
            const double t_fused = bench_norm(true);
            // Fused reads x (16M) + r (16M) + w (16K), writes y (16M) + out (16M) = 64 MB
            const double fused_bytes = 4.0 * nbytes + cols * 4.0;
            std::printf("[Domain-I ResidualAdd + RMSNorm 1024x4096 f32 (64 MB DRAM traffic, 20x batched)]\n");
            std::printf("  L0 Graph Unfused (2k/iter)    : %7.2f us\n", t_unfused);
            std::printf("  L0 Graph Fused   (1k/iter)    : %7.2f us (%.1f GB/s eff, speedup: %.2fx)\n\n",
                        t_fused, fused_bytes / (t_fused * 1e3), t_unfused / t_fused);
        }

        // 4. L=64 chain: Native L0 Regular Command List Replay vs Eager SYCL in_order
        arena.reset();
        {
            const int N = 2560, L = 64;
            std::vector<float> hx(N, 0.5f);
            auto d0 = TensorView::make_1d(arena.allocate(N * 4), N, DType::F32);
            auto d1 = TensorView::make_1d(arena.allocate(N * 4), N, DType::F32);
            ctx.copy_sync(d0.data, hx.data(), N * 4);

            DeviceArena g_arena(ctx, 4 * 1024 * 1024);
            GraphBuilder gb(ctx, g_arena);
            auto tcur = gb.bind_external(d0);
            auto tdst = gb.bind_external(d1);
            for (int i = 0; i < L - 1; ++i) tcur = gb.dynamic_scale_step_f32(tcur);
            gb.dynamic_scale_step_f32(tcur, tdst);
            ExecutableGraph g_chain = gb.compile(true);

            const double t_l0_chain = bench_median_us(
                [&](int) { g_chain.replay(true); }, 10, 30, 1);
            const double t_sycl_chain = bench_median_us(
                [&](int) {
                    for (int i = 0; i < L; ++i) {
                        residual_add_f32(ctx, (i & 1) ? d1 : d0, d0, (i & 1) ? d0 : d1);
                    }
                    ctx.sync_compute();
                },
                10, 30, 1);
            std::printf("[L=64 Small-Kernel Chain Wall Time (1-shot submit+sync)]\n");
            std::printf("  Eager SYCL in_order           : %7.2f us (%5.2f us/kernel)\n",
                        t_sycl_chain, t_sycl_chain / L);
            std::printf("  Aurex L0 Regular List         : %7.2f us (%5.2f us/kernel, compile=%.1f us, speedup=%.2fx)\n",
                        t_l0_chain, t_l0_chain / L, g_chain.stats().compile_us,
                        t_sycl_chain / t_l0_chain);
        }

        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
