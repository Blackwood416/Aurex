#include "aurex/aurex.hpp"
#include "test_common.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

using namespace aurex;

namespace {

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

void fill_bf16(std::vector<bf16>& v, uint32_t seed, float lo = -0.5f, float hi = 0.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = bf16(dist(rng));
}

void fill_f32(std::vector<float>& v, uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = dist(rng);
}

void fill_i8(std::vector<int8_t>& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(-12, 12);
    for (auto& x : v) x = static_cast<int8_t>(dist(rng));
}

void fill_i32(std::vector<int32_t>& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int32_t> dist(-100, 100);
    for (auto& x : v) x = dist(rng);
}

int compare_bf16_cpu_gemm(const std::vector<bf16>& A, const std::vector<bf16>& B,
                          const std::vector<bf16>& C_gpu,
                          const std::vector<bf16>* bias,
                          const std::vector<bf16>* res,
                          int M, int N, int K, EpilogueKind epi,
                          double& max_err) {
    int errors = 0;
    max_err = 0.0;
    // Sample all rows for small M, or 64 distributed rows for large M to keep test fast.
    const int row_step = (M > 128) ? (M / 64) : 1;
    for (int r = 0; r < M; r += row_step) {
        for (int c = 0; c < N; ++c) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(static_cast<float>(A[static_cast<size_t>(r) * K + k])) *
                       static_cast<double>(static_cast<float>(B[static_cast<size_t>(k) * N + c]));
            }
            if (epi == EpilogueKind::Bias || epi == EpilogueKind::BiasSiLU ||
                epi == EpilogueKind::BiasResidualAdd) {
                acc += static_cast<double>(static_cast<float>((*bias)[c]));
            }
            if (epi == EpilogueKind::SiLU || epi == EpilogueKind::BiasSiLU) {
                acc = acc / (1.0 + std::exp(-acc));
            }
            if (epi == EpilogueKind::ResidualAdd || epi == EpilogueKind::BiasResidualAdd) {
                acc += static_cast<double>(static_cast<float>((*res)[static_cast<size_t>(r) * N + c]));
            }
            const float ref = static_cast<float>(bf16(static_cast<float>(acc)));
            const float got = static_cast<float>(C_gpu[static_cast<size_t>(r) * N + c]);
            const double diff = std::abs(static_cast<double>(got) - static_cast<double>(ref));
            const double tol = 2e-2 + 2e-2 * std::abs(static_cast<double>(ref));
            if (diff > max_err) max_err = diff;
            if (!(diff <= tol) || std::isnan(got)) ++errors;
        }
    }
    return errors;
}

int compare_int8_cpu_gemm(const std::vector<int8_t>& A, const std::vector<int8_t>& B,
                          const std::vector<int32_t>& C_gpu,
                          const std::vector<int32_t>* bias,
                          const std::vector<int32_t>* res,
                          int M, int N, int K, EpilogueKind epi) {
    int errors = 0;
    const int row_step = (M > 128) ? (M / 64) : 1;
    for (int r = 0; r < M; r += row_step) {
        for (int c = 0; c < N; ++c) {
            int64_t acc = 0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<int64_t>(A[static_cast<size_t>(r) * K + k]) *
                       static_cast<int64_t>(B[static_cast<size_t>(k) * N + c]);
            }
            if (epi == EpilogueKind::Bias || epi == EpilogueKind::BiasResidualAdd) {
                acc += static_cast<int64_t>((*bias)[c]);
            }
            if (epi == EpilogueKind::ResidualAdd || epi == EpilogueKind::BiasResidualAdd) {
                acc += static_cast<int64_t>((*res)[static_cast<size_t>(r) * N + c]);
            }
            if (static_cast<int64_t>(C_gpu[static_cast<size_t>(r) * N + c]) != acc) {
                ++errors;
            }
        }
    }
    return errors;
}

void test_1_context_memory_events(Context& ctx) {
    std::printf("[Test 1] Context, L0 Topology, DeviceArena & Static EventPool...\n");
    const auto& info = ctx.device_info();
    std::printf("  Device: %s (EUs=%u, VRAM=%.2f GiB, compute_ord=%u, copy_ord=%u, dedicated_copy=%s, ur_v2=%s)\n",
                info.name.c_str(), info.num_eus,
                static_cast<double>(info.vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                info.compute_ordinal, info.copy_ordinal,
                info.has_dedicated_copy_engine ? "true" : "false",
                info.sycl_queue_is_immediate ? "true" : "false");
    check_true(info.num_eus > 0, "num_eus > 0");
    check_true(info.queue_groups.size() >= 1, "queue_groups >= 1");

    DeviceArena arena(ctx, 4 * 1024 * 1024);
    void* p0 = arena.allocate(100, 256);
    void* p1 = arena.allocate(500, 256);
    check_true((reinterpret_cast<uintptr_t>(p0) & 255u) == 0, "arena p0 aligned 256B");
    check_true((reinterpret_cast<uintptr_t>(p1) & 255u) == 0, "arena p1 aligned 256B");
    check_true(p1 > p0, "arena bump monotonic");
    arena.reset();
    check_true(arena.used() == 0, "arena reset to 0");

    EventPool pool(ctx, 8, true, false);
    pool.host_signal(0);
    pool.host_sync(0);
    pool.reset(0);
    pool.reset_all();
    std::printf("  [PASS] Test 1\n");
}

void test_2_bf16_gemm(Context& ctx) {
    std::printf("[Test 2] bf16 GEMM (P13 dpasw fast-path RowMajor/Btile192 + all 6 epilogues + odd tail)...\n");
    DeviceArena arena(ctx, 64 * 1024 * 1024);

    // 2a: Aligned S1 (1024x1536x512) RowMajor + Btile192 + all 6 Epilogues
    {
        const int M = 1024, N = 1536, K = 512;
        std::vector<bf16> hA(M * K), hB(K * N), hBias(N), hRes(M * N), hC(M * N);
        fill_bf16(hA, 11);
        fill_bf16(hB, 12);
        fill_bf16(hBias, 13);
        fill_bf16(hRes, 14);

        auto dA = TensorView::make_2d(arena.allocate(M * K * 2), M, K, DType::BF16);
        auto dB = TensorView::make_2d(arena.allocate(K * N * 2), K, N, DType::BF16);
        auto dBp = TensorView::make_2d(arena.allocate(btile192_bf16_bytes(K, N)),
                                       K, N, DType::BF16, BLayout::Btile192);
        auto dBias = TensorView::make_1d(arena.allocate(N * 2), N, DType::BF16);
        auto dRes = TensorView::make_2d(arena.allocate(M * N * 2), M, N, DType::BF16);
        auto dC = TensorView::make_2d(arena.allocate(M * N * 2), M, N, DType::BF16);

        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dB.data, hB.data(), dB.nbytes());
        ctx.copy_sync(dBias.data, hBias.data(), dBias.nbytes());
        ctx.copy_sync(dRes.data, hRes.data(), dRes.nbytes());

        pack_b_btile192_bf16(ctx, dB, dBp);
        ctx.sync_compute();

        const EpilogueKind epis[] = {
            EpilogueKind::None, EpilogueKind::Bias, EpilogueKind::SiLU,
            EpilogueKind::BiasSiLU, EpilogueKind::ResidualAdd, EpilogueKind::BiasResidualAdd};
        for (int lay = 0; lay < 2; ++lay) {
            const TensorView& Bv = (lay == 0) ? dB : dBp;
            for (EpilogueKind epi : epis) {
                gemm_bf16(ctx, dA, Bv, dC, epi, &dBias, &dRes);
                ctx.sync_compute();
                ctx.copy_sync(hC.data(), dC.data, dC.nbytes());
                double max_err = 0.0;
                int errs = compare_bf16_cpu_gemm(hA, hB, hC, &hBias, &hRes, M, N, K, epi, max_err);
                if (errs != 0) {
                    std::fprintf(stderr, "bf16 S1 fail layout=%d epi=%s errs=%d max_err=%.4f\n",
                                 lay, epilogue_name(epi), errs, max_err);
                }
                check_true(errs == 0, "bf16 S1 GEMM 0 errors");
            }
        }
    }

    // 2b: Odd arbitrary shape (73x211x97)
    arena.reset();
    {
        const int M = 73, N = 211, K = 97;
        std::vector<bf16> hA(M * K), hB(K * N), hBias(N), hRes(M * N), hC(M * N);
        fill_bf16(hA, 21);
        fill_bf16(hB, 22);
        fill_bf16(hBias, 23);
        fill_bf16(hRes, 24);
        auto dA = TensorView::make_2d(arena.allocate(M * K * 2), M, K, DType::BF16);
        auto dB = TensorView::make_2d(arena.allocate(K * N * 2), K, N, DType::BF16);
        auto dBias = TensorView::make_1d(arena.allocate(N * 2), N, DType::BF16);
        auto dRes = TensorView::make_2d(arena.allocate(M * N * 2), M, N, DType::BF16);
        auto dC = TensorView::make_2d(arena.allocate(M * N * 2), M, N, DType::BF16);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dB.data, hB.data(), dB.nbytes());
        ctx.copy_sync(dBias.data, hBias.data(), dBias.nbytes());
        ctx.copy_sync(dRes.data, hRes.data(), dRes.nbytes());

        for (EpilogueKind epi : {EpilogueKind::None, EpilogueKind::BiasSiLU,
                                 EpilogueKind::BiasResidualAdd}) {
            gemm_bf16(ctx, dA, dB, dC, epi, &dBias, &dRes);
            ctx.sync_compute();
            ctx.copy_sync(hC.data(), dC.data, dC.nbytes());
            double max_err = 0.0;
            int errs = compare_bf16_cpu_gemm(hA, hB, hC, &hBias, &hRes, M, N, K, epi, max_err);
            check_true(errs == 0, "bf16 odd tail GEMM 0 errors");
        }
    }
    std::printf("  [PASS] Test 2 (12 S1 fast-path + 3 odd-tail variants: 0 errors)\n");
}

void test_3_int8_gemm(Context& ctx) {
    std::printf("[Test 3] int8 GEMM (P13 BK=64 full-wave RowMajor/Btile192 + epilogues + odd tail)...\n");
    DeviceArena arena(ctx, 64 * 1024 * 1024);

    // 3a: Aligned S1 (1024x1536x512)
    {
        const int M = 1024, N = 1536, K = 512;
        std::vector<int8_t> hA(M * K), hB(K * N);
        std::vector<int32_t> hBias(N), hRes(M * N), hC(M * N);
        fill_i8(hA, 31);
        fill_i8(hB, 32);
        fill_i32(hBias, 33);
        fill_i32(hRes, 34);

        auto dA = TensorView::make_2d(arena.allocate(M * K), M, K, DType::I8);
        auto dB = TensorView::make_2d(arena.allocate(K * N), K, N, DType::I8);
        auto dBp = TensorView::make_2d(arena.allocate(btile192_int8_bytes(K, N)),
                                       K, N, DType::I8, BLayout::Btile192);
        auto dBias = TensorView::make_1d(arena.allocate(N * 4), N, DType::I32);
        auto dRes = TensorView::make_2d(arena.allocate(M * N * 4), M, N, DType::I32);
        auto dC = TensorView::make_2d(arena.allocate(M * N * 4), M, N, DType::I32);

        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dB.data, hB.data(), dB.nbytes());
        ctx.copy_sync(dBias.data, hBias.data(), dBias.nbytes());
        ctx.copy_sync(dRes.data, hRes.data(), dRes.nbytes());

        pack_b_btile192_int8(ctx, dB, dBp);
        ctx.sync_compute();

        for (int lay = 0; lay < 2; ++lay) {
            const TensorView& Bv = (lay == 0) ? dB : dBp;
            for (EpilogueKind epi : {EpilogueKind::None, EpilogueKind::Bias,
                                     EpilogueKind::ResidualAdd, EpilogueKind::BiasResidualAdd}) {
                gemm_int8(ctx, dA, Bv, dC, epi, &dBias, &dRes);
                ctx.sync_compute();
                ctx.copy_sync(hC.data(), dC.data, dC.nbytes());
                int errs = compare_int8_cpu_gemm(hA, hB, hC, &hBias, &hRes, M, N, K, epi);
                check_true(errs == 0, "int8 S1 GEMM exact 0 errors");
            }
        }
    }

    // 3b: Odd arbitrary shape (61x199x83)
    arena.reset();
    {
        const int M = 61, N = 199, K = 83;
        std::vector<int8_t> hA(M * K), hB(K * N);
        std::vector<int32_t> hBias(N), hRes(M * N), hC(M * N);
        fill_i8(hA, 41);
        fill_i8(hB, 42);
        fill_i32(hBias, 43);
        fill_i32(hRes, 44);
        auto dA = TensorView::make_2d(arena.allocate(M * K), M, K, DType::I8);
        auto dB = TensorView::make_2d(arena.allocate(K * N), K, N, DType::I8);
        auto dBias = TensorView::make_1d(arena.allocate(N * 4), N, DType::I32);
        auto dRes = TensorView::make_2d(arena.allocate(M * N * 4), M, N, DType::I32);
        auto dC = TensorView::make_2d(arena.allocate(M * N * 4), M, N, DType::I32);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dB.data, hB.data(), dB.nbytes());
        ctx.copy_sync(dBias.data, hBias.data(), dBias.nbytes());
        ctx.copy_sync(dRes.data, hRes.data(), dRes.nbytes());

        gemm_int8(ctx, dA, dB, dC, EpilogueKind::BiasResidualAdd, &dBias, &dRes);
        ctx.sync_compute();
        ctx.copy_sync(hC.data(), dC.data, dC.nbytes());
        int errs = compare_int8_cpu_gemm(hA, hB, hC, &hBias, &hRes, M, N, K,
                                         EpilogueKind::BiasResidualAdd);
        check_true(errs == 0, "int8 odd tail GEMM exact 0 errors");
    }
    std::printf("  [PASS] Test 3 (8 S1 fast-path + odd-tail exact int64 match: 0 errors)\n");
}

void test_4_domain1_ops(Context& ctx) {
    std::printf("[Test 4] Domain-I ops (RMSNorm, FusedAddRMSNorm, Softmax, GEMV, aligned + odd)...\n");
    DeviceArena arena(ctx, 64 * 1024 * 1024);

    for (auto [rows, cols] : std::vector<std::pair<int, int>>{{64, 4096}, {17, 333}}) {
        const int total = rows * cols;
        arena.reset();
        std::vector<float> hx(rows * cols), hr(rows * cols), hw(cols), hy(rows * cols), ho(rows * cols);
        fill_f32(hx, 51);
        fill_f32(hr, 52);
        fill_f32(hw, 53);

        auto dx = TensorView::make_2d(arena.allocate(rows * cols * 4), rows, cols, DType::F32);
        auto dr = TensorView::make_2d(arena.allocate(rows * cols * 4), rows, cols, DType::F32);
        auto dw = TensorView::make_1d(arena.allocate(cols * 4), cols, DType::F32);
        auto dy = TensorView::make_2d(arena.allocate(rows * cols * 4), rows, cols, DType::F32);
        auto dout = TensorView::make_2d(arena.allocate(rows * cols * 4), rows, cols, DType::F32);

        ctx.copy_sync(dx.data, hx.data(), dx.nbytes());
        ctx.copy_sync(dr.data, hr.data(), dr.nbytes());
        ctx.copy_sync(dw.data, hw.data(), dw.nbytes());

        // RMSNorm
        const float eps = 1e-5f;
        rmsnorm_f32(ctx, dx, dw, dout, eps);
        ctx.sync_compute();
        ctx.copy_sync(ho.data(), dout.data, dout.nbytes());
        int errs = 0;
        for (int r = 0; r < rows; ++r) {
            double s = 0.0;
            for (int c = 0; c < cols; ++c) {
                double v = hx[r * cols + c];
                s += v * v;
            }
            double inv = 1.0 / std::sqrt(s / cols + eps);
            for (int c = 0; c < cols; ++c) {
                double ref = hx[r * cols + c] * inv * hw[c];
                if (!std::isfinite(ho[r * cols + c]) || std::abs(ho[r * cols + c] - ref) > 1e-4 + 1e-4 * std::abs(ref)) ++errs;
            }
        }
        check_true(errs == 0, "rmsnorm_f32 0 errors");

        // FusedAddRMSNorm
        fused_add_rmsnorm_f32(ctx, dx, dr, dw, dy, dout, eps);
        ctx.sync_compute();
        ctx.copy_sync(hy.data(), dy.data, dy.nbytes());
        ctx.copy_sync(ho.data(), dout.data, dout.nbytes());
        for (int r = 0; r < rows; ++r) {
            double s = 0.0;
            for (int c = 0; c < cols; ++c) {
                double sum = static_cast<double>(hx[r * cols + c]) + hr[r * cols + c];
                if (std::abs(hy[r * cols + c] - sum) > 1e-5) ++errs;
                s += sum * sum;
            }
            double inv = 1.0 / std::sqrt(s / cols + eps);
            for (int c = 0; c < cols; ++c) {
                double sum = static_cast<double>(hx[r * cols + c]) + hr[r * cols + c];
                double ref = sum * inv * hw[c];
                if (!std::isfinite(ho[r * cols + c]) || std::abs(ho[r * cols + c] - ref) > 1e-4 + 1e-4 * std::abs(ref)) ++errs;
            }
        }
        check_true(errs == 0, "fused_add_rmsnorm_f32 0 errors");

        // Softmax
        softmax_f32(ctx, dx, dout);
        ctx.sync_compute();
        ctx.copy_sync(ho.data(), dout.data, dout.nbytes());
        for (int r = 0; r < rows; ++r) {
            double mx = -1e30;
            for (int c = 0; c < cols; ++c) mx = std::max(mx, static_cast<double>(hx[r * cols + c]));
            double denom = 0.0;
            for (int c = 0; c < cols; ++c) denom += std::exp(hx[r * cols + c] - mx);
            for (int c = 0; c < cols; ++c) {
                double ref = std::exp(hx[r * cols + c] - mx) / denom;
                if (std::abs(ho[r * cols + c] - ref) > 1e-4) ++errs;
            }
        }
        check_true(errs == 0, "softmax_f32 0 errors");

        // GEMV
        auto dvec = TensorView::make_1d(arena.allocate(cols * 4), cols, DType::F32);
        auto dgemv_out = TensorView::make_1d(arena.allocate(rows * 4), rows, DType::F32);
        ctx.copy_sync(dvec.data, hw.data(), dvec.nbytes());
        gemv_f32(ctx, dx, dvec, dgemv_out);
        ctx.sync_compute();
        std::vector<float> hgemv(rows);
        ctx.copy_sync(hgemv.data(), dgemv_out.data, dgemv_out.nbytes());
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int c = 0; c < cols; ++c) acc += static_cast<double>(hx[r * cols + c]) * hw[c];
            if (std::abs(hgemv[r] - acc) > 1e-3 + 1e-3 * std::abs(acc)) ++errs;
        }
        check_true(errs == 0, "gemv_f32 0 errors");

        // Eager mul_f32
        mul_f32(ctx, dx, dr, dout);
        ctx.sync_compute();
        ctx.copy_sync(ho.data(), dout.data, dout.nbytes());
        for (int i = 0; i < total; ++i) {
            const double ref = static_cast<double>(hx[i]) * static_cast<double>(hr[i]);
            if (!std::isfinite(ho[i]) || std::abs(ho[i] - ref) > 1e-4 + 1e-4 * std::abs(ref)) ++errs;
        }
        check_true(errs == 0, "mul_f32 0 errors");

        // Eager bias_add_f32
        bias_add_f32(ctx, dx, dw, dout);
        ctx.sync_compute();
        ctx.copy_sync(ho.data(), dout.data, dout.nbytes());
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const double ref = static_cast<double>(hx[r * cols + c]) + static_cast<double>(hw[c]);
                if (!std::isfinite(ho[r * cols + c]) || std::abs(ho[r * cols + c] - ref) > 1e-4 + 1e-4 * std::abs(ref)) ++errs;
            }
        }
        check_true(errs == 0, "bias_add_f32 0 errors");

        // Eager silu_f32
        silu_f32(ctx, dx, dout);
        ctx.sync_compute();
        ctx.copy_sync(ho.data(), dout.data, dout.nbytes());
        for (int i = 0; i < total; ++i) {
            const double v = static_cast<double>(hx[i]);
            const double ref = v / (1.0 + std::exp(-v));
            if (!std::isfinite(ho[i]) || std::abs(ho[i] - ref) > 1e-4 + 1e-4 * std::abs(ref)) ++errs;
        }
        check_true(errs == 0, "silu_f32 0 errors");

        // Eager gelu_f32 (tanh approximation matching GELUF32Kernel)
        gelu_f32(ctx, dx, dout);
        ctx.sync_compute();
        ctx.copy_sync(ho.data(), dout.data, dout.nbytes());
        for (int i = 0; i < total; ++i) {
            const double v = static_cast<double>(hx[i]);
            constexpr double kSqrt2OverPi = 0.7978845608028654;
            const double ref = 0.5 * v * (1.0 + std::tanh(kSqrt2OverPi * (v + 0.044715 * v * v * v)));
            if (!std::isfinite(ho[i]) || std::abs(ho[i] - ref) > 1e-4 + 1e-4 * std::abs(ref)) ++errs;
        }
        check_true(errs == 0, "gelu_f32 0 errors");
    }
    std::printf("  [PASS] Test 4 (aligned + odd Domain-I ops: 0 errors)\n");
}

void test_5_graph_fusion_and_dynamic_replay(Context& ctx) {
    std::printf("[Test 5] GraphBuilder Auto-Fusion + Arena Reuse + Native L0 Regular List + GraphControl...\n");
    DeviceArena io_arena(ctx, 64 * 1024 * 1024);
    DeviceArena work_arena(ctx, 64 * 1024 * 1024);

    // 5a: FFN + Residual + AddRMSNorm pipeline (7 recorded ops -> fused to 3 kernels!)
    const int M = 256, K1 = 256, N1 = 384, N2 = 192;
    std::vector<bf16> hX(M * K1), hW1(K1 * N1), hB1(N1), hW2(N1 * N2), hRes(M * N2);
    std::vector<float> hFx(64 * 512), hFr(64 * 512), hFw(512);
    fill_bf16(hX, 61);
    fill_bf16(hW1, 62);
    fill_bf16(hB1, 63);
    fill_bf16(hW2, 64);
    fill_bf16(hRes, 65);
    fill_f32(hFx, 66);
    fill_f32(hFr, 67);
    fill_f32(hFw, 68);

    auto dX = TensorView::make_2d(io_arena.allocate(hX.size() * 2), M, K1, DType::BF16);
    auto dW1 = TensorView::make_2d(io_arena.allocate(hW1.size() * 2), K1, N1, DType::BF16);
    auto dB1 = TensorView::make_1d(io_arena.allocate(hB1.size() * 2), N1, DType::BF16);
    auto dW2 = TensorView::make_2d(io_arena.allocate(hW2.size() * 2), N1, N2, DType::BF16);
    auto dRes = TensorView::make_2d(io_arena.allocate(hRes.size() * 2), M, N2, DType::BF16);
    auto dOutFused = TensorView::make_2d(io_arena.allocate(M * N2 * 2), M, N2, DType::BF16);
    auto dOutUnfused = TensorView::make_2d(io_arena.allocate(M * N2 * 2), M, N2, DType::BF16);

    auto dFx = TensorView::make_2d(io_arena.allocate(hFx.size() * 4), 64, 512, DType::F32);
    auto dFr = TensorView::make_2d(io_arena.allocate(hFr.size() * 4), 64, 512, DType::F32);
    auto dFw = TensorView::make_1d(io_arena.allocate(hFw.size() * 4), 512, DType::F32);
    auto dFnormFused = TensorView::make_2d(io_arena.allocate(hFx.size() * 4), 64, 512, DType::F32);
    auto dFnormUnfused = TensorView::make_2d(io_arena.allocate(hFx.size() * 4), 64, 512, DType::F32);

    ctx.copy_sync(dX.data, hX.data(), dX.nbytes());
    ctx.copy_sync(dW1.data, hW1.data(), dW1.nbytes());
    ctx.copy_sync(dB1.data, hB1.data(), dB1.nbytes());
    ctx.copy_sync(dW2.data, hW2.data(), dW2.nbytes());
    ctx.copy_sync(dRes.data, hRes.data(), dRes.nbytes());
    ctx.copy_sync(dFx.data, hFx.data(), dFx.nbytes());
    ctx.copy_sync(dFr.data, hFr.data(), dFr.nbytes());
    ctx.copy_sync(dFw.data, hFw.data(), dFw.nbytes());

    auto build_pipeline = [&](bool enable_fusion, TensorView out_ffn, TensorView out_norm) {
        work_arena.reset();
        GraphBuilder gb(ctx, work_arena);
        auto tX = gb.bind_external(dX);
        auto tW1 = gb.bind_external(dW1);
        auto tB1 = gb.bind_external(dB1);
        auto tW2 = gb.bind_external(dW2);
        auto tRes = gb.bind_external(dRes);
        auto tOutFFN = gb.bind_external(out_ffn);

        auto tFx = gb.bind_external(dFx);
        auto tFr = gb.bind_external(dFr);
        auto tFw = gb.bind_external(dFw);
        auto tOutNorm = gb.bind_external(out_norm);

        // 7 logical ops:
        auto g1 = gb.gemm_bf16(tX, tW1);         // op 1
        auto g1b = gb.bias_add_bf16(g1, tB1);    // op 2 -> absorbed into gemm1!
        auto g1a = gb.silu_bf16(g1b);            // op 3 -> absorbed into gemm1 (BiasSiLU)!
        auto g2 = gb.gemm_bf16(g1a, tW2);        // op 4
        gb.residual_add_bf16(g2, tRes, tOutFFN); // op 5 -> absorbed into gemm2 (ResidualAdd)!

        auto fsum = gb.residual_add_f32(tFx, tFr);            // op 6
        gb.rmsnorm_f32(fsum, tFw, 1e-5f, tOutNorm);           // op 7 -> fused with op 6!

        return gb.compile(enable_fusion);
    };

    ExecutableGraph g_fused = build_pipeline(true, dOutFused, dFnormFused);
    std::printf("  Fused graph: recorded=%zu -> lowered=%zu kernels (absorbed_epi=%zu, fused_d1=%zu, compile=%.1f us, arena=%zu/%zu B)\n",
                g_fused.stats().recorded_ops, g_fused.stats().lowered_kernels,
                g_fused.stats().absorbed_epilogues, g_fused.stats().fused_domain1_ops,
                g_fused.stats().compile_us, g_fused.stats().arena_bytes_used,
                g_fused.stats().arena_bytes_unshared);
    for (size_t i = 0; i < g_fused.stats().lowered_plan.size(); ++i) {
        std::printf("    [%zu] %s\n", i, g_fused.stats().lowered_plan[i].c_str());
    }
    check_true(g_fused.stats().recorded_ops == 7, "recorded_ops == 7");
    check_true(g_fused.stats().absorbed_epilogues == 3, "absorbed_epilogues == 3");
    check_true(g_fused.stats().fused_domain1_ops == 1, "fused_domain1_ops == 1");
    check_true(g_fused.stats().lowered_kernels == 3, "lowered_kernels == 3");

    g_fused.replay(true);
    std::vector<bf16> hOutFused(M * N2), hOutUnfused(M * N2);
    std::vector<float> hNormFused(64 * 512), hNormUnfused(64 * 512);
    ctx.copy_sync(hOutFused.data(), dOutFused.data, dOutFused.nbytes());
    ctx.copy_sync(hNormFused.data(), dFnormFused.data, dFnormFused.nbytes());

    ExecutableGraph g_unfused = build_pipeline(false, dOutUnfused, dFnormUnfused);
    check_true(g_unfused.stats().lowered_kernels == 7, "unfused lowered_kernels == 7");
    check_true(g_unfused.stats().arena_bytes_used < g_unfused.stats().arena_bytes_unshared,
               "arena liveness reuse reduced memory");
    g_unfused.replay(true);
    ctx.copy_sync(hOutUnfused.data(), dOutUnfused.data, dOutUnfused.nbytes());
    ctx.copy_sync(hNormUnfused.data(), dFnormUnfused.data, dFnormUnfused.nbytes());

    // Verify BOTH graphs independently against their exact CPU math models:
    //   - Fused graph rounds once in fp32 after GEMM1+Bias+SiLU (higher precision!)
    //   - Unfused graph rounds to bf16 after each standalone op (GEMM1, Bias, SiLU, GEMM2, Res)
    int ffn_fused_errs = 0, ffn_unfused_errs = 0, norm_errs = 0;
    double max_fused_err = 0.0, max_unfused_err = 0.0, max_norm_diff = 0.0;
    const int row_step = 4; // check 64 distributed rows across M=256
    for (int r = 0; r < M; r += row_step) {
        std::vector<float> mid_fused(N1), mid_unfused(N1);
        for (int j = 0; j < N1; ++j) {
            double acc = 0.0;
            for (int k = 0; k < K1; ++k) {
                acc += static_cast<double>(static_cast<float>(hX[r * K1 + k])) *
                       static_cast<double>(static_cast<float>(hW1[k * N1 + j]));
            }
            const double b = static_cast<double>(static_cast<float>(hB1[j]));
            const double f_val = (acc + b) / (1.0 + std::exp(-(acc + b)));
            mid_fused[j] = static_cast<float>(bf16(static_cast<float>(f_val)));

            const float u0 = static_cast<float>(bf16(static_cast<float>(acc)));
            const float u1 = static_cast<float>(bf16(u0 + static_cast<float>(b)));
            const float u2 = u1 / (1.0f + std::exp(-u1));
            mid_unfused[j] = static_cast<float>(bf16(u2));
        }
        for (int c = 0; c < N2; ++c) {
            double acc_f = 0.0, acc_u = 0.0;
            for (int j = 0; j < N1; ++j) {
                const double w = static_cast<double>(static_cast<float>(hW2[j * N2 + c]));
                acc_f += static_cast<double>(mid_fused[j]) * w;
                acc_u += static_cast<double>(mid_unfused[j]) * w;
            }
            const double res_v = static_cast<double>(static_cast<float>(hRes[r * N2 + c]));
            const float ref_f = static_cast<float>(bf16(static_cast<float>(acc_f + res_v)));
            const float ref_u = static_cast<float>(
                bf16(static_cast<float>(bf16(static_cast<float>(acc_u))) + static_cast<float>(res_v)));
            const float got_f = static_cast<float>(hOutFused[r * N2 + c]);
            const float got_u = static_cast<float>(hOutUnfused[r * N2 + c]);
            const double df = std::abs(static_cast<double>(got_f) - ref_f);
            const double du = std::abs(static_cast<double>(got_u) - ref_u);
            if (df > max_fused_err) max_fused_err = df;
            if (du > max_unfused_err) max_unfused_err = du;
            if (!(df <= 3e-2 + 3e-2 * std::abs(ref_f))) ++ffn_fused_errs;
            if (!(du <= 3e-2 + 3e-2 * std::abs(ref_u))) ++ffn_unfused_errs;
        }
    }
    for (size_t i = 0; i < hNormFused.size(); ++i) {
        const double d = std::abs(hNormFused[i] - hNormUnfused[i]);
        if (d > max_norm_diff) max_norm_diff = d;
        if (d > 1e-4) ++norm_errs;
    }
    std::printf("  CPU verification: fused_errs=%d (max=%.5f), unfused_errs=%d (max=%.5f), norm_errs=%d (max=%.6f)\n",
                ffn_fused_errs, max_fused_err, ffn_unfused_errs, max_unfused_err, norm_errs, max_norm_diff);
    check_true(ffn_fused_errs == 0 && ffn_unfused_errs == 0 && norm_errs == 0,
               "Fused & Unfused Graphs match exact CPU references");

    // 5b: Dynamic GraphControl replay across 3 distinct control updates (ZERO graph rebuild!)
    work_arena.reset();
    std::vector<float> hDynIn(2560), hDynOut(2560);
    fill_f32(hDynIn, 77);
    auto dDynIn = TensorView::make_1d(io_arena.allocate(2560 * 4), 2560, DType::F32);
    auto dDynOut = TensorView::make_1d(io_arena.allocate(2560 * 4), 2560, DType::F32);
    ctx.copy_sync(dDynIn.data, hDynIn.data(), dDynIn.nbytes());

    GraphBuilder gb_dyn(ctx, work_arena);
    auto tid = gb_dyn.bind_external(dDynIn);
    auto tout = gb_dyn.bind_external(dDynOut);
    constexpr int kDepth = 16;
    for (int s = 0; s < kDepth - 1; ++s) tid = gb_dyn.dynamic_scale_step_f32(tid);
    gb_dyn.dynamic_scale_step_f32(tid, tout);
    ExecutableGraph g_dyn = gb_dyn.compile(true);

    for (int r = 0; r < 3; ++r) {
        GraphControl ctrl{};
        ctrl.alpha = 0.98f - 0.01f * static_cast<float>(r);
        ctrl.beta = 0.05f * static_cast<float>(r + 1);
        g_dyn.update_control(ctrl);
        g_dyn.replay(true);
        ctx.copy_sync(hDynOut.data(), dDynOut.data, dDynOut.nbytes());
        int dyn_errs = 0;
        for (int i = 0; i < 2560; ++i) {
            float v = hDynIn[i];
            for (int s = 0; s < kDepth; ++s) {
                v = v * ctrl.alpha + (ctrl.beta + static_cast<float>(s) * 1e-4f);
            }
            if (std::abs(hDynOut[i] - v) > 1e-3f) ++dyn_errs;
        }
        check_true(dyn_errs == 0, "Dynamic GraphControl replay 0 errors");
    }
    std::printf("  [PASS] Test 5 (Auto-Fusion 7->3 kernels + Arena Reuse + 3x Dynamic GraphControl: 0 errors)\n");
}

void test_6_copy_engine_overlap(Context& ctx) {
    std::printf("[Test 6] Dedicated ordinal 1 Main Copy Engine async H2D/D2H + Compute overlap...\n");
    DeviceArena arena(ctx, 48 * 1024 * 1024);
    EventPool events(ctx, 4, true, false);

    const size_t copy_bytes = 8 * 1024 * 1024;
    PinnedHostBuffer h_src(ctx, copy_bytes);
    PinnedHostBuffer h_dst(ctx, copy_bytes);
    auto* src_u32 = h_src.as<uint32_t>();
    auto* dst_u32 = h_dst.as<uint32_t>();
    for (size_t i = 0; i < copy_bytes / 4; ++i) src_u32[i] = static_cast<uint32_t>(i * 2654435761u);
    std::memset(dst_u32, 0, copy_bytes);

    void* d_copy_buf = arena.allocate(copy_bytes);

    // Prepare S1 bf16 GEMM on compute engine concurrently with 8 MB H2D on copy engine.
    const int M = 1024, N = 1536, K = 512;
    std::vector<bf16> hA(M * K), hB(K * N), hC(M * N);
    fill_bf16(hA, 81);
    fill_bf16(hB, 82);
    auto dA = TensorView::make_2d(arena.allocate(M * K * 2), M, K, DType::BF16);
    auto dB = TensorView::make_2d(arena.allocate(K * N * 2), K, N, DType::BF16);
    auto dC = TensorView::make_2d(arena.allocate(M * N * 2), M, N, DType::BF16);
    ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
    ctx.copy_sync(dB.data, hB.data(), dB.nbytes());

    events.reset_all();
    // Issue async H2D on ordinal 1 Copy Engine + GEMM on ordinal 0 Compute Engine concurrently!
    ctx.copy_async(d_copy_buf, h_src.data(), copy_bytes, events.event(0));
    gemm_bf16(ctx, dA, dB, dC);
    ctx.sync_compute();
    events.host_sync(0);

    // Read back via Copy Engine and verify both copy and compute outputs.
    events.reset(1);
    ctx.copy_async(h_dst.data(), d_copy_buf, copy_bytes, events.event(1));
    events.host_sync(1);
    ctx.copy_sync(hC.data(), dC.data, dC.nbytes());

    int copy_errs = 0;
    for (size_t i = 0; i < copy_bytes / 4; ++i) {
        if (dst_u32[i] != src_u32[i]) ++copy_errs;
    }
    double max_err = 0.0;
    int gemm_errs = compare_bf16_cpu_gemm(hA, hB, hC, nullptr, nullptr, M, N, K,
                                          EpilogueKind::None, max_err);
    check_true(copy_errs == 0, "Copy Engine 8 MB H2D/D2H exact 0 errors");
    check_true(gemm_errs == 0, "Concurrent bf16 GEMM 0 errors");
    std::printf("  [PASS] Test 6 (ordinal %u Copy Engine 8 MB + concurrent GEMM: 0 errors)\n",
                ctx.copy_ordinal());
}

void test_7_uncached_doorbell(Context& ctx) {
    std::printf("[Test 7] TDR-calibrated UncachedHostBuffer GPU doorbell ping-pong...\n");
    UncachedHostBuffer db_buf(ctx, sizeof(DoorbellBlock));
    auto* db = db_buf.as<DoorbellBlock>();
    const uint32_t kRounds = 20;
    const uint32_t max_spins = UncachedHostBuffer::max_spins_for_ms(40.0);

    std::atomic<bool> host_ok{true};
    std::thread host_thread([&]() {
        for (uint32_t r = 1; r <= kRounds; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            while (db->gpu_seq < r) {
                if (std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count() > 2000) {
                    host_ok.store(false);
                    return;
                }
            }
            std::atomic_thread_fence(std::memory_order_release);
            db->host_seq = r;
        }
    });

    auto ev = launch_doorbell_pingpong(ctx, db, kRounds, max_spins);
    ev.wait_and_throw();
    host_thread.join();

    check_true(host_ok.load(), "Doorbell host thread did not time out");
    check_true(db->status == 0u, "Doorbell GPU kernel status == 0 (no timeout)");
    check_true(db->gpu_seq == kRounds && db->host_seq == kRounds, "Doorbell reached all rounds");
    std::printf("  [PASS] Test 7 (%u/%u ping-pong rounds, max_spins_40ms=%u, total_spins=%u)\n",
                db->gpu_seq, kRounds, max_spins, db->total_spins);
}

void test_8_external_queue_wrapper(Context& primary_ctx) {
    std::printf("[Test 8] External sycl::queue wrapper + scratch hook...\n");
    struct HookState {
        sycl::queue q;
        size_t allocs = 0;
        size_t frees = 0;
    } state{primary_ctx.sycl_queue(), 0, 0};

    auto alloc_fn = [](size_t bytes, void* user) -> void* {
        auto* s = static_cast<HookState*>(user);
        ++s->allocs;
        return sycl::malloc_device(bytes, s->q);
    };
    auto free_fn = [](void* ptr, void* user) {
        auto* s = static_cast<HookState*>(user);
        ++s->frees;
        sycl::free(ptr, s->q);
    };

    {
        Context wrapped(primary_ctx.sycl_queue(), alloc_fn, free_fn, &state);
        check_true(wrapped.ze_context() == primary_ctx.ze_context(),
                   "Wrapped Context must share ze_context");
        check_true(wrapped.ze_device() == primary_ctx.ze_device(),
                   "Wrapped Context must share ze_device");
        check_true(wrapped.sycl_context() == primary_ctx.sycl_context(),
                   "Wrapped Context must share sycl::context");

        const auto ver = version_info();
        check_true(ver.major == AUREX_VERSION_MAJOR && ver.minor == AUREX_VERSION_MINOR &&
                       ver.patch == AUREX_VERSION_PATCH && ver.abi_version == AUREX_ABI_VERSION,
                   "version_info() must match AUREX_VERSION_* / AUREX_ABI_VERSION");
        GraphControl ctrl_check{};
        ctrl_check.set_rope_delta(-7);
        check_true(ctrl_check.rope_delta() == -7 && ctrl_check.reserved0 == -7,
                   "GraphControl::rope_delta accessor must alias reserved0");
        check_true(l0::sdpa_gqa_splitk_scratch_bytes(8, 1, 4) == sdpa_gqa_splitk_scratch_bytes(8, 1, 4),
                   "Public aurex::l0 and aurex scratch query aliases must match");

        void* p = wrapped.scratch_buffer(1024);
        check_true(p != nullptr && state.allocs == 1 && state.frees == 0,
                   "Wrapped scratch_buffer must route through external allocator");
        check_true((reinterpret_cast<uintptr_t>(p) & 255u) == 0,
                   "Wrapped scratch_buffer must guarantee 256-byte alignment");
        // Verify cross-context USM usage on a tiny GEMM
        const int M = 16, N = 16, K = 16;
        void* dA = sycl::malloc_device(M * K * sizeof(bf16), primary_ctx.sycl_queue());
        void* dB = sycl::malloc_device(K * N * sizeof(bf16), primary_ctx.sycl_queue());
        void* dC = sycl::malloc_device(M * N * sizeof(bf16), primary_ctx.sycl_queue());
        primary_ctx.sycl_queue().fill<bf16>(static_cast<bf16*>(dA), bf16(1.0f), M * K);
        primary_ctx.sycl_queue().fill<bf16>(static_cast<bf16*>(dB), bf16(1.0f), K * N);
        gemm_bf16(wrapped,
                  TensorView::make_2d(dA, M, K, DType::BF16),
                  TensorView::make_2d(dB, K, N, DType::BF16),
                  TensorView::make_2d(dC, M, N, DType::BF16));
        wrapped.sync_compute();
        std::vector<bf16> hC(M * N);
        primary_ctx.sycl_queue().memcpy(hC.data(), dC, M * N * sizeof(bf16)).wait_and_throw();
        check_true(std::abs(static_cast<float>(hC[0]) - 16.0f) < 1e-2f,
                   "Wrapped Context GEMM produced wrong value on shared queue");
        sycl::free(dA, primary_ctx.sycl_queue());
        sycl::free(dB, primary_ctx.sycl_queue());
        sycl::free(dC, primary_ctx.sycl_queue());
    }
    check_true(state.allocs == state.frees && state.frees == 1,
               "Wrapped Context destructor must free external scratch");

    // Verify detach_external_scratch() releases external scratch before host teardown and is idempotent.
    {
        Context detached(primary_ctx.sycl_queue(), alloc_fn, free_fn, &state);
        void* p1 = detached.scratch_buffer(512);
        void* p2 = detached.scratch_buffer(4096);
        check_true(p1 != nullptr && p2 != nullptr &&
                       (reinterpret_cast<uintptr_t>(p1) & 255u) == 0 &&
                       (reinterpret_cast<uintptr_t>(p2) & 255u) == 0,
                   "External scratch chunks must stay 256-byte aligned across growth");
        check_true(detached.has_external_scratch_hooks(),
                   "Context should report active external scratch hooks before detach");
        const int frees_before = state.frees;
        detached.detach_external_scratch();
        check_true(!detached.has_external_scratch_hooks(),
                   "Context must clear external scratch hooks after detach");
        check_true(state.frees == frees_before + 2,
                   "detach_external_scratch() must free active + retired external scratch");
        detached.detach_external_scratch(); // idempotent
        // Fallback allocation after detach must use native L0 without invoking external hooks.
        const int allocs_after_detach = state.allocs;
        void* p_native = detached.scratch_buffer(512);
        check_true(p_native != nullptr && (reinterpret_cast<uintptr_t>(p_native) & 255u) == 0 &&
                       state.allocs == allocs_after_detach,
                   "Post-detach scratch_buffer must fall back to native L0 allocator");
    }
    check_true(state.allocs == state.frees,
               "External scratch alloc/free counts must remain balanced after detach + dtor");
        // Verify custom_l0_node_ex delivers Context& and TensorView metadata during compile/replay.
    {
        DeviceArena ex_arena(primary_ctx, 1u << 20);
        void* d_in = sycl::malloc_device(64 * sizeof(bf16), primary_ctx.sycl_queue());
        void* d_out = sycl::malloc_device(64 * sizeof(bf16), primary_ctx.sycl_queue());
        primary_ctx.sycl_queue().fill<bf16>(static_cast<bf16*>(d_in), bf16(2.5f), 64).wait_and_throw();
        GraphBuilder gb(primary_ctx, ex_arena);
        TensorId tid_in = gb.bind_external(TensorView::make_1d(d_in, 64, DType::BF16));
        TensorId tid_out = gb.bind_external(TensorView::make_1d(d_out, 64, DType::BF16));
        bool saw_meta = false;
        gb.custom_l0_node_ex(
            {tid_in}, {tid_out},
            [&](const CustomL0Context& lctx) {
                saw_meta = (&lctx.ctx == &primary_ctx) &&
                           lctx.inputs.size() == 1 && lctx.outputs.size() == 1 &&
                           lctx.inputs[0].dtype == DType::BF16 && lctx.inputs[0].numel() == 64 &&
                           lctx.outputs[0].dtype == DType::BF16 && lctx.outputs[0].numel() == 64;
                ze_check(zeCommandListAppendMemoryCopy(
                             lctx.cmd_list, lctx.outputs[0].data, lctx.inputs[0].data,
                             lctx.inputs[0].nbytes(), nullptr, 0, nullptr),
                         "custom_l0_node_ex memcpy");
            },
            "test_custom_l0_ex");
        ExecutableGraph g = gb.compile(false, false);
        check_true(saw_meta, "custom_l0_node_ex must pass Context& and resolved TensorView metadata");
        g.replay(true);
        std::vector<bf16> h_out(64);
        primary_ctx.sycl_queue().memcpy(h_out.data(), d_out, 64 * sizeof(bf16)).wait_and_throw();
        check_true(std::abs(static_cast<float>(h_out[0]) - 2.5f) < 1e-3f &&
                       std::abs(static_cast<float>(h_out[63]) - 2.5f) < 1e-3f,
                   "custom_l0_node_ex replay output mismatch");
        sycl::free(d_in, primary_ctx.sycl_queue());
        sycl::free(d_out, primary_ctx.sycl_queue());
    }
    // Regression tests for GraphBuilder bounds, frozen/compiled checks, and ArenaRollbackGuard cleanup.
    {
        auto expect_throws = [](auto&& fn, const char* msg) {
            bool threw = false;
            try {
                fn();
            } catch (const AurexException&) {
                threw = true;
            }
            check_true(threw, msg);
        };

        DeviceArena small_arena(primary_ctx, 4096);
        void* d_buf = sycl::malloc_device(64 * sizeof(bf16), primary_ctx.sycl_queue());
        void* d_out = sycl::malloc_device(64 * sizeof(bf16), primary_ctx.sycl_queue());

        // 1. Invalid axis / permutation / rank checks must throw AurexException (no OOB access)
        {
            GraphBuilder gb(primary_ctx, small_arena);
            auto t2d = gb.bind_external(TensorView::make_2d(d_buf, 8, 8, DType::BF16));
            auto t1d = gb.bind_external(TensorView::make_1d(d_buf, 64, DType::BF16));
            expect_throws([&]() { (void)gb.permute(t2d, {0}); }, "permute short vector must throw");
            expect_throws([&]() { (void)gb.permute(t2d, {0, 5}); }, "permute OOB axis must throw");
            expect_throws([&]() { (void)gb.permute(t2d, {1, 1}); }, "permute duplicate axis must throw");
            expect_throws([&]() { (void)gb.concat({t2d, t2d}, 3); }, "concat OOB axis must throw");
            expect_throws([&]() { (void)gb.concat({t2d, t2d}, -4); }, "concat negative OOB axis must throw");
            expect_throws([&]() { (void)gb.concat({t2d, t1d}, 0); }, "concat rank mismatch must throw");
            expect_throws([&]() { (void)gb.reduce_bf16(t2d, 5, ReduceOp::Sum, false); }, "reduce_bf16 OOB axis must throw");
            expect_throws([&]() { (void)gb.transpose_2d(t1d); }, "transpose_2d on 1D must throw");
            expect_throws([&]() { (void)gb.bmm_bf16(t1d, t2d); }, "bmm_bf16 on 1D A must throw");
            expect_throws([&]() { (void)gb.permute(TensorId{-1}, {0, 1}); }, "permute invalid TensorId must throw");
        }

        // 2. Compiled GraphBuilder must reject further recordings even when explicit `out` is supplied
        {
            GraphBuilder gb(primary_ctx, small_arena);
            auto t_in = gb.bind_external(TensorView::make_2d(d_buf, 8, 8, DType::BF16));
            auto t_out = gb.bind_external(TensorView::make_2d(d_out, 8, 8, DType::BF16));
            gb.silu_bf16(t_in, t_out);
            ExecutableGraph g = gb.compile(false, false);
            (void)g;
            expect_throws([&]() { (void)gb.permute(t_in, {1, 0}, t_out); },
                          "permute with explicit out after compile must throw");
            expect_throws([&]() { (void)gb.concat({t_in}, 0, t_out); },
                          "concat with explicit out after compile must throw");
            expect_throws([&]() { (void)gb.bmm_bf16(t_in, t_in, t_out); },
                          "bmm_bf16 with explicit out after compile must throw");
            expect_throws([&]() { (void)gb.pool2d_bf16(t_in, Pool2dParams{}, t_out); },
                          "pool2d_bf16 with explicit out after compile must throw");
        }

        // 3. Failed compile (arena OOM) must rewind arena offset cleanly for subsequent valid graphs
        {
            const size_t used_before = small_arena.used();
            GraphBuilder gb_oom(primary_ctx, small_arena);
            auto t_in = gb_oom.bind_external(TensorView::make_2d(d_buf, 8, 8, DType::BF16));
            auto v_small = gb_oom.silu_bf16(t_in); // 128B virtual tensor allocated first
            auto v_huge = gb_oom.alloc_virtual_2d(1024, 1024, DType::BF16); // 2 MB > 4 KB arena
            gb_oom.silu_bf16(v_small, v_huge);
            expect_throws([&]() { (void)gb_oom.compile(false, false); },
                          "compile exceeding DeviceArena capacity must throw");
            check_true(small_arena.used() == used_before,
                       "ArenaRollbackGuard must rewind DeviceArena offset on failed compile");
        }

        sycl::free(d_buf, primary_ctx.sycl_queue());
        sycl::free(d_out, primary_ctx.sycl_queue());
    }
    // Regression tests for 0-byte copy_async signaling, scratch_buffer overflow, and EventPool/HostBuffer validation.
    {
        auto expect_throws = [](auto&& fn, const char* msg) {
            bool threw = false;
            try {
                fn();
            } catch (const AurexException&) {
                threw = true;
            }
            check_true(threw, msg);
        };

        // 1. 0-byte copy_async must still signal completion event (no deadlock) and respect wait_events
        {
            EventPool ep(primary_ctx, 3, /*host_visible=*/true);
            ep.reset_all();
            primary_ctx.copy_async(nullptr, nullptr, 0, ep.event(0));
            ep.host_sync(0, 5'000'000'000ULL); // 5s timeout -> would fail/deadlock if unsignaled

            // Chained 0-byte copy waiting on event(1) -> signals event(2)
            ze_event_handle_t wait_ev = ep.event(1);
            primary_ctx.copy_async(nullptr, nullptr, 0, ep.event(2), 1, &wait_ev);
            ep.host_signal(1);
            ep.host_sync(2, 5'000'000'000ULL);

            expect_throws([&]() { primary_ctx.copy_async(nullptr, nullptr, 0, nullptr, 1, nullptr); },
                          "copy_async with num_wait_events > 0 and null wait_events must throw");
        }

        // 2. scratch_buffer overflow checks (native and external paths)
        {
            void* before_ptr = primary_ctx.scratch_buffer(256);
            check_true(before_ptr != nullptr, "native scratch_buffer(256) must succeed");
            expect_throws([&]() { (void)primary_ctx.scratch_buffer(SIZE_MAX); },
                          "scratch_buffer(SIZE_MAX) must throw overflow error");
            expect_throws([&]() { (void)primary_ctx.scratch_buffer(SIZE_MAX - 100); },
                          "scratch_buffer(SIZE_MAX - 100) must throw overflow error");
            check_true(primary_ctx.scratch_buffer(256) == before_ptr,
                       "failed overflow scratch_buffer must not corrupt active scratch");

            Context ext_overflow(primary_ctx.sycl_queue(), alloc_fn, free_fn, &state);
            expect_throws([&]() { (void)ext_overflow.scratch_buffer(SIZE_MAX - 300); },
                          "external scratch_buffer(SIZE_MAX - 300) must throw overflow error");
        }

        // 3. EventPool & HostBuffer negative argument validation
        {
            expect_throws([&]() { EventPool bad(primary_ctx, 0); }, "EventPool(0) must throw");
            expect_throws([&]() { PinnedHostBuffer bad(primary_ctx, 64, 3); },
                          "PinnedHostBuffer non-power-of-two alignment must throw");
            expect_throws([&]() { UncachedHostBuffer bad(primary_ctx, 64, 3); },
                          "UncachedHostBuffer non-power-of-two alignment must throw");
        }
    }
    // Full API coverage for remaining Eager APIs (swiglu_gemm_bf16, decode_prepare_qkv_bf16, split_gate_up_bf16, split_q_gate_bf16)
    // and GraphBuilder APIs (swiglu_gemm_bf16, gemm_int8, sdpa_prefill_bf16, gemv_int4_bf16, gemv_f32).
    {
        aurex::test::TestRunner runner("mvp_api_coverage");
        runner.run_case("Remaining 4 Eager APIs + 5 GraphBuilder APIs", [&]() {
            DeviceArena cov_arena(primary_ctx, 16u << 20);
            // 1. Eager split_gate_up_bf16 & split_q_gate_bf16
            {
                const int seq = 2, ff = 64, nh = 2, hd = 64;
                aurex::test::ScopedDeviceBuffer<bf16> d_gu(primary_ctx, seq * 2 * ff), d_g(primary_ctx, seq * ff), d_u(primary_ctx, seq * ff);
                std::vector<bf16> h_gu(seq * 2 * ff);
                for (int s = 0; s < seq; ++s) {
                    for (int i = 0; i < ff; ++i) {
                        h_gu[s * 2 * ff + i] = bf16(1.0f + 0.02f * static_cast<float>(i) + 0.5f * static_cast<float>(s));
                        h_gu[s * 2 * ff + ff + i] = bf16(-2.0f - 0.02f * static_cast<float>(i) - 0.5f * static_cast<float>(s));
                    }
                }
                d_gu.upload(h_gu);
                split_gate_up_bf16(primary_ctx,
                                   TensorView::make_2d(d_gu.data(), seq, 2 * ff, DType::BF16),
                                   TensorView::make_2d(d_g.data(), seq, ff, DType::BF16),
                                   TensorView::make_2d(d_u.data(), seq, ff, DType::BF16), seq, ff);

                aurex::test::ScopedDeviceBuffer<bf16> d_qg(primary_ctx, seq * nh * 2 * hd), d_q(primary_ctx, seq * nh * hd), d_gt(primary_ctx, seq * nh * hd);
                std::vector<bf16> h_qg(seq * nh * 2 * hd);
                for (int sh = 0; sh < seq * nh; ++sh) {
                    for (int d = 0; d < hd; ++d) {
                        h_qg[sh * 2 * hd + d] = bf16(0.5f + 0.03f * static_cast<float>(d) + 0.25f * static_cast<float>(sh));
                        h_qg[sh * 2 * hd + hd + d] = bf16(-1.5f - 0.02f * static_cast<float>(d) - 0.25f * static_cast<float>(sh));
                    }
                }
                d_qg.upload(h_qg);
                split_q_gate_bf16(primary_ctx,
                                  TensorView::make_2d(d_qg.data(), seq, nh * 2 * hd, DType::BF16),
                                  TensorView::make_2d(d_q.data(), seq, nh * hd, DType::BF16),
                                  TensorView::make_2d(d_gt.data(), seq, nh * hd, DType::BF16), seq, nh, hd);
                primary_ctx.sync_compute();
                auto hg = d_g.download(), hu = d_u.download();
                auto hq = d_q.download(), hgt = d_gt.download();
                int gu_errs = 0;
                for (int s = 0; s < seq; ++s) {
                    for (int i = 0; i < ff; ++i) {
                        if (!(static_cast<float>(hg[s * ff + i]) == static_cast<float>(h_gu[s * 2 * ff + i]))) ++gu_errs;
                        if (!(static_cast<float>(hu[s * ff + i]) == static_cast<float>(h_gu[s * 2 * ff + ff + i]))) ++gu_errs;
                    }
                }
                int qg_errs = 0;
                for (int sh = 0; sh < seq * nh; ++sh) {
                    for (int d = 0; d < hd; ++d) {
                        if (!(static_cast<float>(hq[sh * hd + d]) == static_cast<float>(h_qg[sh * 2 * hd + d]))) ++qg_errs;
                        if (!(static_cast<float>(hgt[sh * hd + d]) == static_cast<float>(h_qg[sh * 2 * hd + hd + d]))) ++qg_errs;
                    }
                }
                runner.check(gu_errs == 0, "Eager split_gate_up_bf16 (full gate + up buffer)");
                runner.check(qg_errs == 0, "Eager split_q_gate_bf16 (full query + gate buffer)");
            }

            // 2. Eager decode_prepare_qkv_bf16
            {
                const int nq = 2, nkv = 2, hd = 64, max_seq = 8, start_pos = 3;
                const float eps = 1e-6f;
                const int half_dim = hd / 2;
                aurex::test::ScopedDeviceBuffer<bf16> d_qkv(primary_ctx, (nq + 2 * nkv) * hd);
                aurex::test::ScopedDeviceBuffer<bf16> d_qn(primary_ctx, hd), d_kn(primary_ctx, hd);
                aurex::test::ScopedDeviceBuffer<float> d_freq(primary_ctx, half_dim);
                aurex::test::ScopedDeviceBuffer<bf16> d_kc(primary_ctx, nkv * max_seq * hd), d_vc(primary_ctx, nkv * max_seq * hd);
                aurex::test::ScopedDeviceBuffer<bf16> d_qout(primary_ctx, nq * hd);
                std::vector<bf16> h_qkv((nq + 2 * nkv) * hd), h_qn(hd), h_kn(hd);
                fill_bf16(h_qkv, 801, -1.0f, 1.0f);
                fill_bf16(h_qn, 802, 0.5f, 1.5f);
                fill_bf16(h_kn, 803, 0.5f, 1.5f);
                std::vector<float> h_freq(half_dim);
                for (int d = 0; d < half_dim; ++d) {
                    h_freq[d] = 1.0f / std::pow(10000.0f, (2.0f * static_cast<float>(d)) / static_cast<float>(hd));
                }
                d_qkv.upload(h_qkv);
                d_qn.upload(h_qn);
                d_kn.upload(h_kn);
                d_freq.upload(h_freq);
                d_kc.upload(std::vector<bf16>(nkv * max_seq * hd, bf16(0.0f)));
                d_vc.upload(std::vector<bf16>(nkv * max_seq * hd, bf16(0.0f)));
                decode_prepare_qkv_bf16(primary_ctx,
                                        TensorView::make_1d(d_qkv.data(), (nq + 2 * nkv) * hd, DType::BF16),
                                        TensorView::make_1d(d_qn.data(), hd, DType::BF16),
                                        TensorView::make_1d(d_kn.data(), hd, DType::BF16),
                                        TensorView::make_1d(d_freq.data(), half_dim, DType::F32),
                                        TensorView::make_3d(d_kc.data(), nkv, max_seq, hd, DType::BF16),
                                        TensorView::make_3d(d_vc.data(), nkv, max_seq, hd, DType::BF16),
                                        TensorView::make_1d(d_qout.data(), nq * hd, DType::BF16),
                                        start_pos, nq, nkv, hd, eps);
                primary_ctx.sync_compute();
                auto hqo = d_qout.download();
                auto hkc = d_kc.download();
                auto hvc = d_vc.download();

                // CPU reference matching DecodePrepareQkvBf16Kernel
                std::vector<bf16> ref_qo(nq * hd);
                std::vector<bf16> ref_kc(nkv * max_seq * hd, bf16(0.0f));
                std::vector<bf16> ref_vc(nkv * max_seq * hd, bf16(0.0f));
                for (int h = 0; h < nq; ++h) {
                    const bf16* q_in = h_qkv.data() + static_cast<size_t>(h) * hd;
                    double sum_sq = 0.0;
                    for (int d = 0; d < hd; ++d) {
                        const double v = static_cast<double>(static_cast<float>(q_in[d]));
                        sum_sq += v * v;
                    }
                    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / hd) + eps);
                    for (int d = 0; d < half_dim; ++d) {
                        const float v0 = static_cast<float>(bf16(static_cast<float>(q_in[d]) * inv_rms * static_cast<float>(h_qn[d])));
                        const float v1 = static_cast<float>(bf16(static_cast<float>(q_in[d + half_dim]) * inv_rms * static_cast<float>(h_qn[d + half_dim])));
                        const float angle = static_cast<float>(start_pos) * h_freq[d];
                        const float c = std::cos(angle), s = std::sin(angle);
                        ref_qo[h * hd + d] = bf16(v0 * c - v1 * s);
                        ref_qo[h * hd + d + half_dim] = bf16(v1 * c + v0 * s);
                    }
                }
                const size_t q_dim = static_cast<size_t>(nq) * hd;
                const size_t kv_dim = static_cast<size_t>(nkv) * hd;
                for (int h = 0; h < nkv; ++h) {
                    const bf16* k_in = h_qkv.data() + q_dim + static_cast<size_t>(h) * hd;
                    const bf16* v_in = h_qkv.data() + q_dim + kv_dim + static_cast<size_t>(h) * hd;
                    const size_t cache_base = (static_cast<size_t>(h) * max_seq + start_pos) * hd;
                    double sum_sq = 0.0;
                    for (int d = 0; d < hd; ++d) {
                        const double v = static_cast<double>(static_cast<float>(k_in[d]));
                        sum_sq += v * v;
                    }
                    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / hd) + eps);
                    for (int d = 0; d < half_dim; ++d) {
                        const float v0 = static_cast<float>(bf16(static_cast<float>(k_in[d]) * inv_rms * static_cast<float>(h_kn[d])));
                        const float v1 = static_cast<float>(bf16(static_cast<float>(k_in[d + half_dim]) * inv_rms * static_cast<float>(h_kn[d + half_dim])));
                        const float angle = static_cast<float>(start_pos) * h_freq[d];
                        const float c = std::cos(angle), s = std::sin(angle);
                        ref_kc[cache_base + d] = bf16(v0 * c - v1 * s);
                        ref_kc[cache_base + d + half_dim] = bf16(v1 * c + v0 * s);
                        ref_vc[cache_base + d] = v_in[d];
                        ref_vc[cache_base + d + half_dim] = v_in[d + half_dim];
                    }
                }
                int q_errs = 0, k_errs = 0, v_errs = 0;
                for (size_t i = 0; i < hqo.size(); ++i) {
                    const float g = static_cast<float>(hqo[i]), r = static_cast<float>(ref_qo[i]);
                    if (!std::isfinite(g) || std::abs(g - r) > 3e-2f + 2e-2f * std::abs(r)) ++q_errs;
                }
                for (size_t i = 0; i < hkc.size(); ++i) {
                    const float g = static_cast<float>(hkc[i]), r = static_cast<float>(ref_kc[i]);
                    if (!std::isfinite(g) || std::abs(g - r) > 3e-2f + 2e-2f * std::abs(r)) ++k_errs;
                }
                for (size_t i = 0; i < hvc.size(); ++i) {
                    if (!(static_cast<float>(hvc[i]) == static_cast<float>(ref_vc[i]))) ++v_errs;
                }
                runner.check(q_errs == 0, "Eager decode_prepare_qkv_bf16 q_out reference");
                runner.check(k_errs == 0, "Eager decode_prepare_qkv_bf16 k_cache reference");
                runner.check(v_errs == 0, "Eager decode_prepare_qkv_bf16 v_cache reference");
            }

            // 3. Eager swiglu_gemm_bf16 + GraphBuilder (swiglu_gemm_bf16, gemm_int8, sdpa_prefill_bf16, gemv_int4_bf16, gemv_f32)
            {
                const int M = 64, N = 64, K = 64;
                aurex::test::ScopedDeviceBuffer<bf16> dA(primary_ctx, M * K), dWg(primary_ctx, K * N), dWu(primary_ctx, K * N);
                aurex::test::ScopedDeviceBuffer<bf16> dSwEager(primary_ctx, M * N), dSwGraph(primary_ctx, M * N);
                dA.upload(std::vector<bf16>(M * K, bf16(0.25f)));
                dWg.upload(std::vector<bf16>(K * N, bf16(0.25f)));
                dWu.upload(std::vector<bf16>(K * N, bf16(0.25f)));
                swiglu_gemm_bf16(primary_ctx,
                                 TensorView::make_2d(dA.data(), M, K, DType::BF16),
                                 TensorView::make_2d(dWg.data(), K, N, DType::BF16),
                                 TensorView::make_2d(dWu.data(), K, N, DType::BF16),
                                 TensorView::make_2d(dSwEager.data(), M, N, DType::BF16));
                primary_ctx.sync_compute();

                aurex::test::ScopedDeviceBuffer<int8_t> dAi8(primary_ctx, M * K), dBi8(primary_ctx, K * N);
                aurex::test::ScopedDeviceBuffer<int32_t> dCi32(primary_ctx, M * N);
                dAi8.upload(std::vector<int8_t>(M * K, int8_t(1)));
                dBi8.upload(std::vector<int8_t>(K * N, int8_t(2)));

                aurex::test::ScopedDeviceBuffer<float> dAf32(primary_ctx, 64 * 64), dXf32(primary_ctx, 64), dYf32(primary_ctx, 64);
                dAf32.upload(std::vector<float>(64 * 64, 0.5f));
                dXf32.upload(std::vector<float>(64, 1.0f));

                // INT4 symmetric nibble: (q + 8), q=+1 -> nibble=9 -> byte=0x99
                aurex::test::ScopedDeviceBuffer<uint8_t> dW4(primary_ctx, 64 * 32);
                aurex::test::ScopedDeviceBuffer<float> dS4(primary_ctx, 64);
                aurex::test::ScopedDeviceBuffer<bf16> dX4(primary_ctx, 64), dY4(primary_ctx, 64);
                dW4.upload(std::vector<uint8_t>(64 * 32, uint8_t(0x99)));
                dS4.upload(std::vector<float>(64, 0.25f));
                dX4.upload(std::vector<bf16>(64, bf16(1.0f)));

                // SDPA prefill: num_heads=2, num_kv_heads=2, seq_q=4, seq_kv=4, head_dim=64
                aurex::test::ScopedDeviceBuffer<bf16> dQp(primary_ctx, 4 * 128), dKp(primary_ctx, 2 * 4 * 64), dVp(primary_ctx, 2 * 4 * 64), dOp(primary_ctx, 4 * 128);
                dQp.upload(std::vector<bf16>(4 * 128, bf16(0.25f)));
                dKp.upload(std::vector<bf16>(2 * 4 * 64, bf16(0.25f)));
                dVp.upload(std::vector<bf16>(2 * 4 * 64, bf16(0.5f)));

                GraphBuilder gb(primary_ctx, cov_arena);
                gb.swiglu_gemm_bf16(gb.bind_external(TensorView::make_2d(dA.data(), M, K, DType::BF16)),
                                    gb.bind_external(TensorView::make_2d(dWg.data(), K, N, DType::BF16)),
                                    gb.bind_external(TensorView::make_2d(dWu.data(), K, N, DType::BF16)),
                                    gb.bind_external(TensorView::make_2d(dSwGraph.data(), M, N, DType::BF16)));
                gb.gemm_int8(gb.bind_external(TensorView::make_2d(dAi8.data(), M, K, DType::I8)),
                             gb.bind_external(TensorView::make_2d(dBi8.data(), K, N, DType::I8)),
                             gb.bind_external(TensorView::make_2d(dCi32.data(), M, N, DType::I32)));
                gb.gemv_f32(gb.bind_external(TensorView::make_2d(dAf32.data(), 64, 64, DType::F32)),
                            gb.bind_external(TensorView::make_1d(dXf32.data(), 64, DType::F32)),
                            gb.bind_external(TensorView::make_1d(dYf32.data(), 64, DType::F32)));
                gb.gemv_int4_bf16(gb.bind_external(TensorView::make_2d(dW4.data(), 64, 32, DType::U8)),
                                  gb.bind_external(TensorView::make_2d(dS4.data(), 64, 1, DType::F32)),
                                  gb.bind_external(TensorView::make_1d(dX4.data(), 64, DType::BF16)),
                                  64, gb.bind_external(TensorView::make_1d(dY4.data(), 64, DType::BF16)));
                gb.sdpa_prefill_bf16(gb.bind_external(TensorView::make_2d(dQp.data(), 4, 128, DType::BF16)),
                                     gb.bind_external(TensorView::make_3d(dKp.data(), 2, 4, 64, DType::BF16)),
                                     gb.bind_external(TensorView::make_3d(dVp.data(), 2, 4, 64, DType::BF16)),
                                     2, 2, 4, 4, true, 0, 4, 0.125f,
                                     gb.bind_external(TensorView::make_2d(dOp.data(), 4, 128, DType::BF16)));

                ExecutableGraph g = gb.compile(false, false);
                g.replay(true);
                auto hSwE = dSwEager.download(), hSwG = dSwGraph.download();
                auto hCi32 = dCi32.download();
                auto hYf32 = dYf32.download();
                auto hY4 = dY4.download();
                auto hOp = dOp.download();
                runner.check(std::abs(static_cast<float>(hSwE[0]) - static_cast<float>(hSwG[0])) < 0.25f &&
                                 static_cast<float>(hSwE[0]) > 10.0f,
                             "Eager & GraphBuilder::swiglu_gemm_bf16");
                runner.check(hCi32[0] == 128, "GraphBuilder::gemm_int8");
                runner.check(std::abs(hYf32[0] - 32.0f) < 1e-3f, "GraphBuilder::gemv_f32");
                runner.check(std::abs(static_cast<float>(hY4[0]) - 16.0f) < 0.5f, "GraphBuilder::gemv_int4_bf16");
                runner.check(std::abs(static_cast<float>(hOp[0]) - 0.5f) < 1e-2f, "GraphBuilder::sdpa_prefill_bf16");
            }
        });
        check_true(runner.summarize() == 0, "mvp_api_coverage must pass with 0 failures");
    }
    std::printf("  [PASS] Test 8 (shared ze_context, 256B external scratch, detach_external_scratch, ABI/l0)\n");
}

} // namespace

int main() {
    try {
        Context ctx;
        test_1_context_memory_events(ctx);
        test_2_bf16_gemm(ctx);
        test_3_int8_gemm(ctx);
        test_4_domain1_ops(ctx);
        test_5_graph_fusion_and_dynamic_replay(ctx);
        test_6_copy_engine_overlap(ctx);
        test_7_uncached_doorbell(ctx);
        test_8_external_queue_wrapper(ctx);
        std::printf("\nALL 8 AUREX MVP TESTS PASSED (0 ERRORS)\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
