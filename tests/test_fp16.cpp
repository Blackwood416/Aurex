#include "aurex/aurex.hpp"
#include "test_common.hpp"
#include "aurex/ops_fp16.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace aurex;

namespace {

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

void fill_f16(std::vector<f16>& v, uint32_t seed, float lo = -0.5f, float hi = 0.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = static_cast<f16>(dist(rng));
}

void fill_f32(std::vector<float>& v, uint32_t seed, float lo = -0.5f, float hi = 0.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = dist(rng);
}

// RAII helper to record & execute a native Level Zero Regular Command List
struct L0CmdList {
    Context& ctx;
    ze_command_list_handle_t handle = nullptr;

    explicit L0CmdList(Context& c) : ctx(c) {
        ze_command_list_desc_t desc{
            ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx.compute_ordinal(), 0};
        ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &desc, &handle),
                 "zeCommandListCreate");
    }
    ~L0CmdList() {
        if (handle) (void)zeCommandListDestroy(handle);
    }
    void close_and_run() {
        ze_check(zeCommandListClose(handle), "zeCommandListClose");
        ctx.execute_command_list(handle, true);
    }
};

double apply_epi_ref(double v, EpilogueKind epi, double b, double res) {
    const int e = static_cast<int>(epi);
    if (e == 1 || e == 3 || e == 5 || e == 7 || e == 9) v += b;
    if (e == 2 || e == 3) {
        v = v / (1.0 + std::exp(-v));
    } else if (e == 6 || e == 7) {
        constexpr double kSqrt2OverPi = 0.7978845608028654;
        v = 0.5 * v * (1.0 + std::tanh(kSqrt2OverPi * (v + 0.044715 * v * v * v)));
    } else if (e == 8 || e == 9) {
        v = std::max(0.0, v);
    }
    if (e == 4 || e == 5) v += res;
    return v;
}

// --- Test 1: FP16 GEMM (NN + NT, F16 + F32 out, all 10 epilogues, all engines + odd sizes, Eager + L0) ---
void test_gemm_f16(Context& ctx) {
    std::printf("[Test 1] FP16 GEMM (NN & NT, F16 & F32 out, all 10 epilogues, all engines + odd, Eager & L0)...\n");
    DeviceArena arena(ctx, 128 * 1024 * 1024);

    struct GemmCase {
        const char* name;
        int M, N, K;
        BLayout layout;
        DType out_dt;
        EpilogueKind epi;
        bool use_l0;
    };

    const GemmCase cases[] = {
        // Cover every NN engine (cab4 128x256, cab4 L1StreamB, 256x128, 128x128 GuardM, 64x64, tail)
        {"NN 512x512x128 F16 cab4 Eager",     512, 512, 128, BLayout::RowMajor,   DType::F16, EpilogueKind::None,            false},
        {"NN 512x512x192 F16 cab4 L0",        512, 512, 192, BLayout::RowMajor,   DType::F16, EpilogueKind::None,            true},
        {"NN 512x512x256 F16 cab4 rem=8",     512, 512, 256, BLayout::RowMajor,   DType::F16, EpilogueKind::None,            true},
        {"NN 512x512x64  F16 cab4 rem=4",     512, 512,  64, BLayout::RowMajor,   DType::F16, EpilogueKind::None,            true},
        {"NN 256x384x128 F16 256x128 L0",     256, 384, 128, BLayout::RowMajor,   DType::F16, EpilogueKind::BiasSiLU,        true},
        {"NN 256x384x192 F32 256x128 Eager",  256, 384, 192, BLayout::RowMajor,   DType::F32, EpilogueKind::None,            false},
        {"NN 137x256x96  F16 128x128g L0",    137, 256,  96, BLayout::RowMajor,   DType::F16, EpilogueKind::BiasGELU,        true},
        {"NN 137x256x96  F32 128x128g L0",    137, 256,  96, BLayout::RowMajor,   DType::F32, EpilogueKind::BiasReLU,        true},
        {"NN 64x128x128  F16 64x64 L0",        64, 128, 128, BLayout::RowMajor,   DType::F16, EpilogueKind::BiasResidualAdd, true},
        {"NN 64x128x128  F32 64x64 Eager",     64, 128, 128, BLayout::RowMajor,   DType::F32, EpilogueKind::SiLU,            false},
        {"NN 37x53x71    F16 odd tail L0",     37,  53,  71, BLayout::RowMajor,   DType::F16, EpilogueKind::BiasSiLU,        true},
        {"NN 37x53x71    F32 odd tail Eager",  37,  53,  71, BLayout::RowMajor,   DType::F32, EpilogueKind::BiasResidualAdd, false},
        {"NN 1x7x13      F16 tiny odd L0",      1,   7,  13, BLayout::RowMajor,   DType::F16, EpilogueKind::None,            true},

        // Native NT cab4 (rem=4, 8, 12, loop>12) + NT F32 + NT odd tail
        {"NT 128x256x64  F16 cab4 rem=4",     128, 256,  64, BLayout::ColMajorNT, DType::F16, EpilogueKind::None,            true},
        {"NT 128x256x128 F16 cab4 rem=8",     128, 256, 128, BLayout::ColMajorNT, DType::F16, EpilogueKind::None,            false},
        {"NT 128x256x192 F16 cab4 rem=12",    128, 256, 192, BLayout::ColMajorNT, DType::F16, EpilogueKind::None,            true},
        {"NT 256x512x320 F16 cab4 loop L0",   256, 512, 320, BLayout::ColMajorNT, DType::F16, EpilogueKind::None,            true},
        {"NT 256x512x256 F32 cab4 L0",        256, 512, 256, BLayout::ColMajorNT, DType::F32, EpilogueKind::None,            true},
        {"NT 256x512x256 F32 cab4 BiasGELU",  256, 512, 256, BLayout::ColMajorNT, DType::F32, EpilogueKind::BiasGELU,        true},
        {"NT 37x53x71    F16 odd tail L0",     37,  53,  71, BLayout::ColMajorNT, DType::F16, EpilogueKind::BiasReLU,        true},
        {"NT 41x77x99    F32 odd tail Eager",  41,  77,  99, BLayout::ColMajorNT, DType::F32, EpilogueKind::GELU,            false},

        // All 10 epilogues explicitly verified on cab4 512x256x128
        {"NN 512x256x128 Epi=Bias",           512, 256, 128, BLayout::RowMajor,   DType::F16, EpilogueKind::Bias,            true},
        {"NN 512x256x128 Epi=SiLU",           512, 256, 128, BLayout::RowMajor,   DType::F16, EpilogueKind::SiLU,            true},
        {"NN 512x256x128 Epi=BiasSiLU",       512, 256, 128, BLayout::RowMajor,   DType::F16, EpilogueKind::BiasSiLU,        true},
        {"NN 512x256x128 Epi=GELU",           512, 256, 128, BLayout::RowMajor,   DType::F16, EpilogueKind::GELU,            true},
        {"NN 512x256x128 Epi=BiasGELU",       512, 256, 128, BLayout::RowMajor,   DType::F16, EpilogueKind::BiasGELU,        true},
        {"NN 512x256x128 Epi=ReLU",           512, 256, 128, BLayout::RowMajor,   DType::F16, EpilogueKind::ReLU,            true},
        {"NN 512x256x128 Epi=BiasReLU",       512, 256, 128, BLayout::RowMajor,   DType::F16, EpilogueKind::BiasReLU,        true},
        {"NN 512x256x128 Epi=ResidualAdd",    512, 256, 128, BLayout::RowMajor,   DType::F16, EpilogueKind::ResidualAdd,     true},
        {"NN 512x256x128 Epi=BiasResidual",   512, 256, 128, BLayout::RowMajor,   DType::F16, EpilogueKind::BiasResidualAdd, true},
        {"NN 512x256x128 F32 Epi=BiasSiLU",   512, 256, 128, BLayout::RowMajor,   DType::F32, EpilogueKind::BiasSiLU,        true},
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto& c = cases[ci];
        arena.reset();
        const bool is_nt = (c.layout == BLayout::ColMajorNT);
        const bool out_f32 = (c.out_dt == DType::F32);
        std::vector<f16> hA(static_cast<size_t>(c.M) * c.K);
        std::vector<f16> hB(static_cast<size_t>(c.K) * c.N);
        fill_f16(hA, 1000 + static_cast<uint32_t>(ci), -0.35f, 0.35f);
        fill_f16(hB, 2000 + static_cast<uint32_t>(ci), -0.35f, 0.35f);

        auto dA = TensorView::make_2d(arena.allocate(hA.size() * 2), c.M, c.K, DType::F16);
        auto dB = is_nt
                      ? TensorView::make_2d(arena.allocate(hB.size() * 2), c.N, c.K, DType::F16, BLayout::ColMajorNT)
                      : TensorView::make_2d(arena.allocate(hB.size() * 2), c.K, c.N, DType::F16, BLayout::RowMajor);
        auto dC = TensorView::make_2d(arena.allocate(static_cast<size_t>(c.M) * c.N * dtype_size(c.out_dt)),
                                      c.M, c.N, c.out_dt);

        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dB.data, hB.data(), dB.nbytes());

        std::vector<f16> hBias16, hRes16;
        std::vector<float> hBias32, hRes32;
        TensorView dBias{}, dRes{};
        const int e = static_cast<int>(c.epi);
        const bool needs_bias = (e == 1 || e == 3 || e == 5 || e == 7 || e == 9);
        const bool needs_res = (e == 4 || e == 5);
        if (needs_bias) {
            dBias = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.N) * dtype_size(c.out_dt)), c.N, c.out_dt);
            if (out_f32) {
                hBias32.resize(c.N);
                fill_f32(hBias32, 3000 + static_cast<uint32_t>(ci));
                ctx.copy_sync(dBias.data, hBias32.data(), dBias.nbytes());
            } else {
                hBias16.resize(c.N);
                fill_f16(hBias16, 3000 + static_cast<uint32_t>(ci));
                ctx.copy_sync(dBias.data, hBias16.data(), dBias.nbytes());
            }
        }
        if (needs_res) {
            dRes = TensorView::make_2d(arena.allocate(static_cast<size_t>(c.M) * c.N * dtype_size(c.out_dt)),
                                      c.M, c.N, c.out_dt);
            if (out_f32) {
                hRes32.resize(static_cast<size_t>(c.M) * c.N);
                fill_f32(hRes32, 4000 + static_cast<uint32_t>(ci));
                ctx.copy_sync(dRes.data, hRes32.data(), dRes.nbytes());
            } else {
                hRes16.resize(static_cast<size_t>(c.M) * c.N);
                fill_f16(hRes16, 4000 + static_cast<uint32_t>(ci));
                ctx.copy_sync(dRes.data, hRes16.data(), dRes.nbytes());
            }
        }

        if (c.use_l0) {
            L0CmdList cl(ctx);
            l0::append_gemm_f16_l0(ctx, cl.handle, dA, dB, dC, c.epi,
                                       needs_bias ? &dBias : nullptr,
                                       needs_res ? &dRes : nullptr);
            cl.close_and_run();
        } else {
            gemm_f16(ctx, dA, dB, dC, c.epi,
                     needs_bias ? &dBias : nullptr,
                     needs_res ? &dRes : nullptr);
            ctx.sync_compute();
        }

        std::vector<f16> hC16;
        std::vector<float> hC32;
        if (out_f32) {
            hC32.resize(static_cast<size_t>(c.M) * c.N);
            ctx.copy_sync(hC32.data(), dC.data, dC.nbytes());
        } else {
            hC16.resize(static_cast<size_t>(c.M) * c.N);
            ctx.copy_sync(hC16.data(), dC.data, dC.nbytes());
        }

        // Verify sampled rows (or all rows for small shapes) against FP64 reference
        const int row_step = (c.M > 64) ? (c.M / 32) : 1;
        const int col_step = (c.N > 64) ? (c.N / 32) : 1;
        int errs = 0;
        double max_diff = 0.0;
        for (int m = 0; m < c.M; m += row_step) {
            for (int n = 0; n < c.N; n += col_step) {
                double acc = 0.0;
                for (int k = 0; k < c.K; ++k) {
                    const double av = static_cast<double>(static_cast<float>(hA[static_cast<size_t>(m) * c.K + k]));
                    const double bv = is_nt
                                          ? static_cast<double>(static_cast<float>(hB[static_cast<size_t>(n) * c.K + k]))
                                          : static_cast<double>(static_cast<float>(hB[static_cast<size_t>(k) * c.N + n]));
                    acc += av * bv;
                }
                const double bv = needs_bias ? (out_f32 ? hBias32[n] : static_cast<float>(hBias16[n])) : 0.0;
                const size_t idx = static_cast<size_t>(m) * c.N + n;
                const double rv = needs_res ? (out_f32 ? hRes32[idx] : static_cast<float>(hRes16[idx])) : 0.0;
                const double ref_f64 = apply_epi_ref(acc, c.epi, bv, rv);
                const float ref = out_f32 ? static_cast<float>(ref_f64)
                                          : static_cast<float>(static_cast<f16>(static_cast<float>(ref_f64)));
                const float got = out_f32 ? hC32[idx] : static_cast<float>(hC16[idx]);
                const double diff = std::abs(static_cast<double>(got) - static_cast<double>(ref));
                max_diff = std::max(max_diff, diff);
                const double tol = out_f32 ? (5e-3 + 2e-3 * std::abs(ref)) : (1.5e-2 + 1.5e-2 * std::abs(ref));
                if (!(diff <= tol) || std::isnan(got)) ++errs;
            }
        }
        if (errs != 0) {
            std::fprintf(stderr, "  [FAIL] %s: errs=%d max_diff=%.5f\n", c.name, errs, max_diff);
        }
        check_true(errs == 0, c.name);
    }
    std::printf("  [PASS] Test 1 (31 FP16 GEMM cases NN/NT + F16/F32 + 10 epilogues + odd + Eager/L0: 0 errors)\n");
}

// --- Test 2: FP16 GEMV (rows=1,2,3,4,5 + aligned & odd, Eager & L0) ---
void test_gemv_f16(Context& ctx) {
    std::printf("[Test 2] FP16 GEMV (rows=1..5, aligned & odd N/K, Eager & L0)...\n");
    DeviceArena arena(ctx, 64 * 1024 * 1024);

    struct Cfg { int rows, N, K; bool use_l0; };
    const Cfg cfgs[] = {
        {1, 2560, 1024, false},
        {1, 1024, 2560, true},
        {2, 1024, 1024, true},
        {3,  512,  768, true},
        {4, 1024, 2048, true},
        {5,  137,  211, true},
        {2,  137,  211, false},
    };
    for (const auto& c : cfgs) {
        arena.reset();
        std::vector<f16> hW(static_cast<size_t>(c.N) * c.K), hX(static_cast<size_t>(c.rows) * c.K), hY(static_cast<size_t>(c.rows) * c.N);
        fill_f16(hW, 500 + c.N + c.rows);
        fill_f16(hX, 600 + c.K + c.rows);
        auto dW = TensorView::make_2d(arena.allocate(hW.size() * 2), c.N, c.K, DType::F16);
        auto dX = (c.rows == 1) ? TensorView::make_1d(arena.allocate(hX.size() * 2), c.K, DType::F16)
                                : TensorView::make_2d(arena.allocate(hX.size() * 2), c.rows, c.K, DType::F16);
        auto dY = (c.rows == 1) ? TensorView::make_1d(arena.allocate(hY.size() * 2), c.N, DType::F16)
                                : TensorView::make_2d(arena.allocate(hY.size() * 2), c.rows, c.N, DType::F16);
        ctx.copy_sync(dW.data, hW.data(), dW.nbytes());
        ctx.copy_sync(dX.data, hX.data(), dX.nbytes());

        if (c.use_l0) {
            L0CmdList cl(ctx);
            l0::append_gemv_f16_l0(ctx, cl.handle, dW, dX, dY);
            cl.close_and_run();
        } else {
            gemv_f16(ctx, dW, dX, dY);
            ctx.sync_compute();
        }
        ctx.copy_sync(hY.data(), dY.data, dY.nbytes());

        int errs = 0;
        for (int r = 0; r < c.rows; ++r) {
            for (int n = 0; n < c.N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < c.K; ++k) {
                    acc += static_cast<double>(static_cast<float>(hX[r * c.K + k])) *
                           static_cast<double>(static_cast<float>(hW[static_cast<size_t>(n) * c.K + k]));
                }
                const float ref = static_cast<float>(static_cast<f16>(static_cast<float>(acc)));
                const float got = static_cast<float>(hY[r * c.N + n]);
                if (!(std::abs(got - ref) <= 1.5e-2f + 1.5e-2f * std::abs(ref)) || std::isnan(got)) ++errs;
            }
        }
        check_true(errs == 0, "gemv_f16 0 errors");
    }
    std::printf("  [PASS] Test 2 (FP16 GEMV rows=1..5 aligned & odd Eager/L0: 0 errors)\n");
}

// --- Test 3: RMSNorm, FusedAddRMSNorm, LayerNorm (all 4 w/b combos), Softmax ---
void test_norms_and_softmax_f16(Context& ctx) {
    std::printf("[Test 3] FP16 RMSNorm, FusedAddRMSNorm, LayerNorm (4 w/b modes), Softmax (Eager & L0)...\n");
    DeviceArena arena(ctx, 64 * 1024 * 1024);

    for (auto [rows, cols] : std::vector<std::pair<int, int>>{{32, 2560}, {13, 333}}) {
        arena.reset();
        const size_t n = static_cast<size_t>(rows) * cols;
        std::vector<f16> hx(n), hr(n), hw(cols), hb(cols), hy(n), ho(n);
        fill_f16(hx, 701 + cols); fill_f16(hr, 702 + cols);
        fill_f16(hw, 703 + cols, 0.5f, 1.5f); fill_f16(hb, 704 + cols);

        auto dx = TensorView::make_2d(arena.allocate(n * 2), rows, cols, DType::F16);
        auto dr = TensorView::make_2d(arena.allocate(n * 2), rows, cols, DType::F16);
        auto dw = TensorView::make_1d(arena.allocate(cols * 2), cols, DType::F16);
        auto db = TensorView::make_1d(arena.allocate(cols * 2), cols, DType::F16);
        auto dy = TensorView::make_2d(arena.allocate(n * 2), rows, cols, DType::F16);
        auto dout = TensorView::make_2d(arena.allocate(n * 2), rows, cols, DType::F16);
        ctx.copy_sync(dx.data, hx.data(), dx.nbytes());
        ctx.copy_sync(dr.data, hr.data(), dr.nbytes());
        ctx.copy_sync(dw.data, hw.data(), dw.nbytes());
        ctx.copy_sync(db.data, hb.data(), db.nbytes());

        // 3a. RMSNorm (Eager + L0)
        const float eps = 1e-6f;
        for (int mode = 0; mode < 2; ++mode) {
            if (mode == 0) { rmsnorm_f16(ctx, dx, dw, dout, eps); ctx.sync_compute(); }
            else { L0CmdList cl(ctx); l0::append_rmsnorm_f16_l0(ctx, cl.handle, dx, dw, dout, eps); cl.close_and_run(); }
            ctx.copy_sync(ho.data(), dout.data, dout.nbytes());
            int errs = 0;
            for (int r = 0; r < rows; ++r) {
                double s = 0.0;
                for (int c = 0; c < cols; ++c) { double v = static_cast<float>(hx[r * cols + c]); s += v * v; }
                double inv = 1.0 / std::sqrt(s / cols + eps);
                for (int c = 0; c < cols; ++c) {
                    float ref = static_cast<float>(static_cast<f16>(static_cast<float>(static_cast<float>(hx[r * cols + c]) * inv * static_cast<float>(hw[c]))));
                    float got = static_cast<float>(ho[r * cols + c]);
                    if (!(std::abs(got - ref) <= 1e-2f + 1e-2f * std::abs(ref))) ++errs;
                }
            }
            check_true(errs == 0, "rmsnorm_f16 0 errors");
        }

        // 3b. FusedAddRMSNorm (Eager + L0)
        for (int mode = 0; mode < 2; ++mode) {
            if (mode == 0) { fused_add_rmsnorm_f16(ctx, dx, dr, dw, dy, dout, eps); ctx.sync_compute(); }
            else { L0CmdList cl(ctx); l0::append_fused_add_rmsnorm_f16_l0(ctx, cl.handle, dx, dr, dw, dy, dout, eps); cl.close_and_run(); }
            ctx.copy_sync(hy.data(), dy.data, dy.nbytes());
            ctx.copy_sync(ho.data(), dout.data, dout.nbytes());
            int errs = 0;
            for (int r = 0; r < rows; ++r) {
                double s = 0.0;
                for (int c = 0; c < cols; ++c) {
                    double sum = static_cast<double>(static_cast<float>(hx[r * cols + c])) +
                                 static_cast<double>(static_cast<float>(hr[r * cols + c]));
                    if (std::abs(static_cast<float>(hy[r * cols + c]) - static_cast<float>(static_cast<f16>(static_cast<float>(sum)))) > 1e-2f) ++errs;
                    s += sum * sum;
                }
                double inv = 1.0 / std::sqrt(s / cols + eps);
                for (int c = 0; c < cols; ++c) {
                    double yv = static_cast<float>(hy[r * cols + c]);
                    float ref = static_cast<float>(static_cast<f16>(static_cast<float>(yv * inv * static_cast<float>(hw[c]))));
                    float got = static_cast<float>(ho[r * cols + c]);
                    if (!(std::abs(got - ref) <= 1e-2f + 1e-2f * std::abs(ref))) ++errs;
                }
            }
            check_true(errs == 0, "fused_add_rmsnorm_f16 0 errors");
        }

        // 3c. LayerNorm (all 4 weight/bias combinations, Eager + L0)
        const float ln_eps = 1e-5f;
        for (int wb = 0; wb < 4; ++wb) {
            const bool hw_flag = (wb & 1) != 0;
            const bool hb_flag = (wb & 2) != 0;
            for (int mode = 0; mode < 2; ++mode) {
                if (mode == 0) {
                    layernorm_f16(ctx, dx, hw_flag ? &dw : nullptr, hb_flag ? &db : nullptr, dout, ln_eps);
                    ctx.sync_compute();
                } else {
                    L0CmdList cl(ctx);
                    l0::append_layernorm_f16_l0(ctx, cl.handle, dx, hw_flag ? &dw : nullptr, hb_flag ? &db : nullptr, dout, ln_eps);
                    cl.close_and_run();
                }
                ctx.copy_sync(ho.data(), dout.data, dout.nbytes());
                int errs = 0;
                for (int r = 0; r < rows; ++r) {
                    double mean = 0.0;
                    for (int c = 0; c < cols; ++c) mean += static_cast<float>(hx[r * cols + c]);
                    mean /= cols;
                    double var = 0.0;
                    for (int c = 0; c < cols; ++c) { double d = static_cast<float>(hx[r * cols + c]) - mean; var += d * d; }
                    var /= cols;
                    double inv = 1.0 / std::sqrt(var + ln_eps);
                    for (int c = 0; c < cols; ++c) {
                        double yv = (static_cast<float>(hx[r * cols + c]) - mean) * inv;
                        if (hw_flag) yv *= static_cast<float>(hw[c]);
                        if (hb_flag) yv += static_cast<float>(hb[c]);
                        float ref = static_cast<float>(static_cast<f16>(static_cast<float>(yv)));
                        float got = static_cast<float>(ho[r * cols + c]);
                        if (!(std::abs(got - ref) <= 1.5e-2f + 1.5e-2f * std::abs(ref))) ++errs;
                    }
                }
                check_true(errs == 0, "layernorm_f16 0 errors");
            }
        }

        // 3d. Softmax (Eager + L0)
        for (int mode = 0; mode < 2; ++mode) {
            if (mode == 0) { softmax_f16(ctx, dx, dout); ctx.sync_compute(); }
            else { L0CmdList cl(ctx); l0::append_softmax_f16_l0(ctx, cl.handle, dx, dout); cl.close_and_run(); }
            ctx.copy_sync(ho.data(), dout.data, dout.nbytes());
            int errs = 0;
            for (int r = 0; r < rows; ++r) {
                double mx = -1e30;
                for (int c = 0; c < cols; ++c) mx = std::max(mx, static_cast<double>(static_cast<float>(hx[r * cols + c])));
                double sm = 0.0;
                for (int c = 0; c < cols; ++c) sm += std::exp(static_cast<double>(static_cast<float>(hx[r * cols + c])) - mx);
                for (int c = 0; c < cols; ++c) {
                    float ref = static_cast<float>(static_cast<f16>(static_cast<float>(std::exp(static_cast<double>(static_cast<float>(hx[r * cols + c])) - mx) / sm)));
                    float got = static_cast<float>(ho[r * cols + c]);
                    if (!(std::abs(got - ref) <= 5e-3f + 5e-3f * std::abs(ref)) || std::isnan(got)) ++errs;
                }
            }
            check_true(errs == 0, "softmax_f16 0 errors");
        }
    }
    std::printf("  [PASS] Test 3 (RMSNorm / FusedAddRMSNorm / LayerNorm x4 / Softmax aligned & odd Eager/L0: 0 errors)\n");
}

// --- Test 4: RoPE F16 (Q+K & Q-only, full & partial rotary, Eager & L0) ---
void test_rope_f16(Context& ctx) {
    std::printf("[Test 4] FP16 RoPE (Q+K & Q-only, full & partial rotary, Eager & L0)...\n");
    DeviceArena arena(ctx, 32 * 1024 * 1024);

    struct RopeCfg { int seq, hq, hkv, dim, rot, start_pos; bool with_k; bool use_l0; };
    const RopeCfg cfgs[] = {
        {17,  8, 2, 128, 128,   13, true,  false},
        { 9, 24, 2, 256,  64, 1024, true,  true},
        {11,  6, 0, 128,  64,    7, false, false},
        { 7,  8, 0,  64,  64,   99, false, true},
    };
    const float theta = 1000000.0f;
    for (const auto& rc : cfgs) {
        arena.reset();
        std::vector<f16> hq(rc.seq * rc.hq * rc.dim);
        fill_f16(hq, 801 + rc.dim + rc.start_pos);
        std::vector<f16> hq_ref = hq;
        auto dq = TensorView::make_2d(arena.allocate(hq.size() * 2), rc.seq, rc.hq * rc.dim, DType::F16);
        ctx.copy_sync(dq.data, hq.data(), dq.nbytes());

        std::vector<f16> hk, hk_ref;
        TensorView dk{};
        if (rc.with_k) {
            hk.resize(rc.seq * rc.hkv * rc.dim);
            fill_f16(hk, 802 + rc.rot);
            hk_ref = hk;
            dk = TensorView::make_2d(arena.allocate(hk.size() * 2), rc.seq, rc.hkv * rc.dim, DType::F16);
            ctx.copy_sync(dk.data, hk.data(), dk.nbytes());
        }

        if (rc.use_l0) {
            L0CmdList cl(ctx);
            l0::append_rope_f16_l0(ctx, cl.handle, dq, rc.with_k ? &dk : nullptr,
                                       rc.hq, rc.hkv, rc.dim, rc.rot, rc.start_pos, theta);
            cl.close_and_run();
        } else {
            rope_f16(ctx, dq, rc.with_k ? &dk : nullptr, rc.hq, rc.hkv, rc.dim, rc.rot, rc.start_pos, theta);
            ctx.sync_compute();
        }
        ctx.copy_sync(hq.data(), dq.data, dq.nbytes());
        if (rc.with_k) ctx.copy_sync(hk.data(), dk.data, dk.nbytes());

        auto ref_rope = [&](std::vector<f16>& arr, int nh) {
            const int half = rc.rot / 2;
            for (int s = 0; s < rc.seq; ++s) {
                const double pos = static_cast<double>(rc.start_pos + s);
                for (int h = 0; h < nh; ++h) {
                    f16* p = arr.data() + (static_cast<size_t>(s) * nh + h) * rc.dim;
                    for (int d = 0; d < half; ++d) {
                        const double angle = pos / std::pow(static_cast<double>(theta), (2.0 * d) / rc.rot);
                        const double c = std::cos(angle), sn = std::sin(angle);
                        const double x0 = static_cast<float>(p[d]), x1 = static_cast<float>(p[d + half]);
                        p[d] = static_cast<f16>(static_cast<float>(x0 * c - x1 * sn));
                        p[d + half] = static_cast<f16>(static_cast<float>(x1 * c + x0 * sn));
                    }
                }
            }
        };
        ref_rope(hq_ref, rc.hq);
        if (rc.with_k) ref_rope(hk_ref, rc.hkv);
        int errs = 0;
        for (size_t i = 0; i < hq.size(); ++i)
            if (std::abs(static_cast<float>(hq[i]) - static_cast<float>(hq_ref[i])) > 1e-2f) ++errs;
        for (size_t i = 0; i < hk.size(); ++i)
            if (std::abs(static_cast<float>(hk[i]) - static_cast<float>(hk_ref[i])) > 1e-2f) ++errs;
        check_true(errs == 0, "rope_f16 0 errors");
    }
    std::printf("  [PASS] Test 4 (FP16 RoPE Q+K & Q-only, full & partial, Eager/L0: 0 errors)\n");
}

// --- Test 5: SDPA Decode F16 (D=64/128/256/48, aligned + odd, GQA, Eager & L0) ---
void test_sdpa_decode_f16(Context& ctx) {
    std::printf("[Test 5] FP16 SDPA Decode (GQA, D=64/128/256/48, aligned + odd, Eager & L0)...\n");
    DeviceArena arena(ctx, 64 * 1024 * 1024);

    struct Cfg { int B, Hq, Hkv, S, maxS, D; bool use_l0; };
    const Cfg cfgs[] = {
        {2, 16, 8, 512, 512, 128, true},
        {1,  8, 2,  97, 128, 128, false},
        {1, 24, 2, 192, 256, 256, true},
        {1, 12, 2, 137, 256, 256, true},
        {2,  8, 2,  64,  64,  64, true},
        {2,  8, 2,  37,  64,  64, false},
        {1,  4, 2,  29,  29,  48, true},
    };
    for (const auto& c : cfgs) {
        arena.reset();
        const int bh = c.B * c.Hq;
        const int kv_bh = c.B * c.Hkv;
        std::vector<f16> hQ(bh * c.D), hK(kv_bh * c.maxS * c.D), hV(kv_bh * c.maxS * c.D), hO(bh * c.D);
        fill_f16(hQ, 901 + c.D + c.S);
        fill_f16(hK, 902 + c.S);
        fill_f16(hV, 903 + c.Hq);

        auto dQ = TensorView::make_3d(arena.allocate(hQ.size() * 2), c.B, c.Hq, c.D, DType::F16);
        auto dK = TensorView::make_4d(arena.allocate(hK.size() * 2), c.B, c.Hkv, c.maxS, c.D, DType::F16);
        auto dV = TensorView::make_4d(arena.allocate(hV.size() * 2), c.B, c.Hkv, c.maxS, c.D, DType::F16);
        auto dO = TensorView::make_3d(arena.allocate(hO.size() * 2), c.B, c.Hq, c.D, DType::F16);
        ctx.copy_sync(dQ.data, hQ.data(), dQ.nbytes());
        ctx.copy_sync(dK.data, hK.data(), dK.nbytes());
        ctx.copy_sync(dV.data, hV.data(), dV.nbytes());

        if (c.use_l0) {
            L0CmdList cl(ctx);
            l0::append_sdpa_decode_f16_l0(ctx, cl.handle, dQ, dK, dV, dO, c.Hq, c.Hkv, c.S, c.maxS, 0.0f);
            cl.close_and_run();
        } else {
            sdpa_decode_f16(ctx, dQ, dK, dV, dO, c.Hq, c.Hkv, c.S, c.maxS, 0.0f);
            ctx.sync_compute();
        }
        ctx.copy_sync(hO.data(), dO.data, dO.nbytes());

        const double scale = 1.0 / std::sqrt(static_cast<double>(c.D));
        int errs = 0;
        for (int idx = 0; idx < bh; ++idx) {
            const int b = idx / c.Hq;
            const int h = idx % c.Hq;
            const int kvh = b * c.Hkv + h / (c.Hq / c.Hkv);
            std::vector<double> scores(c.S);
            double mx = -1e30;
            for (int t = 0; t < c.S; ++t) {
                double dot = 0.0;
                for (int d = 0; d < c.D; ++d) {
                    dot += static_cast<double>(static_cast<float>(hQ[idx * c.D + d])) *
                           static_cast<double>(static_cast<float>(hK[(static_cast<size_t>(kvh) * c.maxS + t) * c.D + d]));
                }
                scores[t] = dot * scale;
                mx = std::max(mx, scores[t]);
            }
            double denom = 0.0;
            for (int t = 0; t < c.S; ++t) { scores[t] = std::exp(scores[t] - mx); denom += scores[t]; }
            for (int d = 0; d < c.D; ++d) {
                double acc = 0.0;
                for (int t = 0; t < c.S; ++t) {
                    acc += (scores[t] / denom) *
                           static_cast<double>(static_cast<float>(hV[(static_cast<size_t>(kvh) * c.maxS + t) * c.D + d]));
                }
                const float ref = static_cast<float>(static_cast<f16>(static_cast<float>(acc)));
                const float got = static_cast<float>(hO[idx * c.D + d]);
                if (!(std::abs(got - ref) <= 1e-2f + 1e-2f * std::abs(ref)) || std::isnan(got)) ++errs;
            }
        }
        check_true(errs == 0, "sdpa_decode_f16 0 errors");
    }
    std::printf("  [PASS] Test 5 (FP16 SDPA Decode 7 configs D=64/128/256/48 aligned/odd Eager/L0: 0 errors)\n");
}

// --- Test 6: FP16 Eltwise (residual_add, mul, bias_add, silu, gelu, Eager & L0) ---
void test_eltwise_f16(Context& ctx) {
    std::printf("[Test 6] FP16 Eltwise (residual_add, mul, bias_add, silu, gelu, Eager & L0)...\n");
    DeviceArena arena(ctx, 16 * 1024 * 1024);

    const int rows = 37, cols = 211;
    const size_t n = static_cast<size_t>(rows) * cols;
    std::vector<f16> ha(n), hb(n), hbi(cols), ho(n);
    fill_f16(ha, 1101, -2.0f, 2.0f);
    fill_f16(hb, 1102, -2.0f, 2.0f);
    fill_f16(hbi, 1103, -1.0f, 1.0f);

    auto da = TensorView::make_2d(arena.allocate(n * 2), rows, cols, DType::F16);
    auto db = TensorView::make_2d(arena.allocate(n * 2), rows, cols, DType::F16);
    auto dbi = TensorView::make_1d(arena.allocate(cols * 2), cols, DType::F16);
    auto dout = TensorView::make_2d(arena.allocate(n * 2), rows, cols, DType::F16);
    ctx.copy_sync(da.data, ha.data(), da.nbytes());
    ctx.copy_sync(db.data, hb.data(), db.nbytes());
    ctx.copy_sync(dbi.data, hbi.data(), dbi.nbytes());

    auto verify = [&](const char* name, auto ref_fn) {
        ctx.copy_sync(ho.data(), dout.data, dout.nbytes());
        int errs = 0;
        for (size_t i = 0; i < n; ++i) {
            const float ref = static_cast<float>(static_cast<f16>(static_cast<float>(ref_fn(i))));
            const float got = static_cast<float>(ho[i]);
            if (!(std::abs(got - ref) <= 1e-2f + 1e-2f * std::abs(ref)) || std::isnan(got)) ++errs;
        }
        check_true(errs == 0, name);
    };

    for (int mode = 0; mode < 2; ++mode) {
        if (mode == 0) { residual_add_f16(ctx, da, db, dout); ctx.sync_compute(); }
        else { L0CmdList cl(ctx); l0::append_residual_add_f16_l0(ctx, cl.handle, da, db, dout); cl.close_and_run(); }
        verify("residual_add_f16", [&](size_t i) { return static_cast<float>(ha[i]) + static_cast<float>(hb[i]); });

        if (mode == 0) { mul_f16(ctx, da, db, dout); ctx.sync_compute(); }
        else { L0CmdList cl(ctx); l0::append_mul_f16_l0(ctx, cl.handle, da, db, dout); cl.close_and_run(); }
        verify("mul_f16", [&](size_t i) { return static_cast<float>(ha[i]) * static_cast<float>(hb[i]); });

        if (mode == 0) { bias_add_f16(ctx, da, dbi, dout); ctx.sync_compute(); }
        else { L0CmdList cl(ctx); l0::append_bias_add_f16_l0(ctx, cl.handle, da, dbi, dout); cl.close_and_run(); }
        verify("bias_add_f16", [&](size_t i) { return static_cast<float>(ha[i]) + static_cast<float>(hbi[i % cols]); });

        if (mode == 0) { silu_f16(ctx, da, dout); ctx.sync_compute(); }
        else { L0CmdList cl(ctx); l0::append_silu_f16_l0(ctx, cl.handle, da, dout); cl.close_and_run(); }
        verify("silu_f16", [&](size_t i) { double v = static_cast<float>(ha[i]); return v / (1.0 + std::exp(-v)); });

        if (mode == 0) { gelu_f16(ctx, da, dout); ctx.sync_compute(); }
        else { L0CmdList cl(ctx); l0::append_gelu_f16_l0(ctx, cl.handle, da, dout); cl.close_and_run(); }
        verify("gelu_f16", [&](size_t i) {
            double v = static_cast<float>(ha[i]);
            return 0.5 * v * (1.0 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
        });
    }
    std::printf("  [PASS] Test 6 (All 5 FP16 Eltwise ops Eager/L0: 0 errors)\n");
}

// --- Test 7: FP16 Batched MatMul (3D F16->F16 & F16->F32, trans_b F/T, broadcast_b F/T) ---
void test_bmm_f16(Context& ctx) {
    std::printf("[Test 7] FP16 BMM (F16 & F32 out, trans_b F/T, broadcast_b F/T)...\n");
    DeviceArena arena(ctx, 32 * 1024 * 1024);

    struct BmmCase {
        const char* name;
        int B, M, N, K;
        bool trans_b;
        bool broadcast_b;
        DType out_dt;
    };
    const BmmCase cases[] = {
        {"3D NN F16->F32 (YOLO attn)", 8, 400, 400, 32, false, false, DType::F32},
        {"3D NT F16->F16",             4,  64,  96, 48, true,  false, DType::F16},
        {"3D NN bcast F16->F32",       6,  45,  37, 29, false, true,  DType::F32},
        {"3D NT bcast F16->F16",       3,  33,  55, 64, true,  true,  DType::F16},
    };

    for (const auto& c : cases) {
        arena.reset();
        const int b_batches = c.broadcast_b ? 1 : c.B;
        const size_t nA = static_cast<size_t>(c.B) * c.M * c.K;
        const size_t nB = static_cast<size_t>(b_batches) * c.K * c.N;
        const size_t nC = static_cast<size_t>(c.B) * c.M * c.N;

        std::vector<f16> hA(nA), hB(nB);
        fill_f16(hA, 1201 + c.M, -0.5f, 0.5f);
        fill_f16(hB, 1301 + c.N, -0.5f, 0.5f);

        auto dA = TensorView::make_3d(arena.allocate(nA * 2), c.B, c.M, c.K, DType::F16);
        auto dB = c.trans_b
            ? TensorView::make_3d(arena.allocate(nB * 2), b_batches, c.N, c.K, DType::F16)
            : TensorView::make_3d(arena.allocate(nB * 2), b_batches, c.K, c.N, DType::F16);
        const size_t out_elem = (c.out_dt == DType::F32) ? 4 : 2;
        auto dC = TensorView::make_3d(arena.allocate(nC * out_elem), c.B, c.M, c.N, c.out_dt);

        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dB.data, hB.data(), dB.nbytes());

        bmm_f16(ctx, dA, dB, dC, c.trans_b, c.broadcast_b);
        ctx.sync_compute();

        auto eval_ref = [&](int b, int m, int n) -> double {
            const int bb = c.broadcast_b ? 0 : b;
            double acc = 0.0;
            for (int k = 0; k < c.K; ++k) {
                const double av = static_cast<float>(hA[(static_cast<size_t>(b) * c.M + m) * c.K + k]);
                const size_t bi = c.trans_b
                    ? (static_cast<size_t>(bb) * c.N + n) * c.K + k
                    : (static_cast<size_t>(bb) * c.K + k) * c.N + n;
                acc += av * static_cast<float>(hB[bi]);
            }
            return acc;
        };

        int errs = 0;
        if (c.out_dt == DType::F32) {
            std::vector<float> hC(nC);
            ctx.copy_sync(hC.data(), dC.data, dC.nbytes());
            for (int b = 0; b < c.B; ++b) {
                for (int m = 0; m < c.M; ++m) {
                    for (int n = 0; n < c.N; ++n) {
                        const double ref = eval_ref(b, m, n);
                        const double got = hC[(static_cast<size_t>(b) * c.M + m) * c.N + n];
                        const double tol = 2e-2 + 1e-2 * std::abs(ref);
                        if (!(std::abs(got - ref) <= tol) || std::isnan(got)) ++errs;
                    }
                }
            }
        } else {
            std::vector<f16> hC(nC);
            ctx.copy_sync(hC.data(), dC.data, dC.nbytes());
            for (int b = 0; b < c.B; ++b) {
                for (int m = 0; m < c.M; ++m) {
                    for (int n = 0; n < c.N; ++n) {
                        const double ref = eval_ref(b, m, n);
                        const double got = static_cast<float>(hC[(static_cast<size_t>(b) * c.M + m) * c.N + n]);
                        const double tol = 2e-2 + 1e-2 * std::abs(ref);
                        if (!(std::abs(got - ref) <= tol) || std::isnan(got)) ++errs;
                    }
                }
            }
        }
        check_true(errs == 0, c.name);
    }
    std::printf("  [PASS] Test 7 (4 BMM FP16 configs F16/F32 out: 0 errors)\n");
}

} // namespace

int main() {
    try {
        Context ctx;
        const auto& info = ctx.device_info();
        std::printf("========================================================================\n");
        std::printf("  Aurex FP16 Operator Line Verification Suite\n");
        std::printf("  Device: %s | EUs=%u | ComputeOrd=%u | CopyOrd=%u\n",
                    info.name.c_str(), info.num_eus, info.compute_ordinal, info.copy_ordinal);
        std::printf("========================================================================\n");

        test_gemm_f16(ctx);
        test_gemv_f16(ctx);
        test_norms_and_softmax_f16(ctx);
        test_rope_f16(ctx);
        test_sdpa_decode_f16(ctx);
        test_eltwise_f16(ctx);
        test_bmm_f16(ctx);
        // Regression: all-masked (-inf) rows in softmax_f16 (vec8 & scalar cols) must produce 0.0f, never NaN.
        {
            for (int cols : {64, 77}) {
                const int rows = 4;
                const size_t n = static_cast<size_t>(rows) * cols;
                std::vector<f16> hx(n, static_cast<f16>(-INFINITY));
                std::vector<f16> ho(n, static_cast<f16>(1.0f));
                void* dx_p = sycl::malloc_device(n * sizeof(f16), ctx.sycl_queue());
                void* do_p = sycl::malloc_device(n * sizeof(f16), ctx.sycl_queue());
                auto dx = TensorView::make_2d(dx_p, rows, cols, DType::F16);
                auto dout = TensorView::make_2d(do_p, rows, cols, DType::F16);
                ctx.copy_sync(dx.data, hx.data(), dx.nbytes());
                softmax_f16(ctx, dx, dout);
                ctx.sync_compute();
                ctx.copy_sync(ho.data(), dout.data, dout.nbytes());
                int bad = 0;
                for (size_t i = 0; i < n; ++i) {
                    float v = static_cast<float>(ho[i]);
                    if (!std::isfinite(v) || v != 0.0f) ++bad;
                }
                sycl::free(dx_p, ctx.sycl_queue());
                sycl::free(do_p, ctx.sycl_queue());
                check_true(bad == 0, "softmax_f16 all -inf row must produce finite zeros (no NaN)");
            }
            std::printf("  [PASS] Test 8 (softmax_f16 all-masked -inf NaN guard: 0 errors)\n");
        }
        // Regression (3d629876 #7): FP16 L0 wrappers validate cmd_list, valid(), dtype, and shapes.
        {
            auto expect_th = [](auto&& fn, const char* msg) {
                bool threw = false;
                try { fn(); } catch (const std::exception&) { threw = true; }
                check_true(threw, msg);
            };
            DeviceArena ga(ctx, 1024 * 1024);
            auto f16_2d = TensorView::make_2d(ga.allocate(64 * 2), 4, 16, DType::F16);
            auto f16_1d = TensorView::make_1d(ga.allocate(16 * 2), 16, DType::F16);
            auto f32_2d = TensorView::make_2d(ga.allocate(64 * 4), 4, 16, DType::F32);
            auto bad_tv = TensorView{};
            ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx.compute_ordinal(), 0};
            ze_command_list_handle_t cl = nullptr;
            ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cld, &cl), "cl fp16 guard");
            expect_th([&]() { l0::append_rmsnorm_f16_l0(ctx, nullptr, f16_2d, f16_1d, f16_2d, 1e-5f); }, "append_rmsnorm_f16_l0 null cl");
            expect_th([&]() { l0::append_rmsnorm_f16_l0(ctx, cl, f32_2d, f16_1d, f16_2d, 1e-5f); }, "append_rmsnorm_f16_l0 wrong dtype");
            expect_th([&]() { l0::append_fused_add_rmsnorm_f16_l0(ctx, cl, f16_2d, f32_2d, f16_1d, f16_2d, f16_2d, 1e-5f); }, "append_fused_add_rmsnorm_f16_l0 wrong dtype");
            expect_th([&]() { l0::append_layernorm_f16_l0(ctx, cl, bad_tv, &f16_1d, nullptr, f16_2d, 1e-5f); }, "append_layernorm_f16_l0 invalid x");
            expect_th([&]() { l0::append_softmax_f16_l0(ctx, cl, f16_1d, f16_2d); }, "append_softmax_f16_l0 1D x");
            expect_th([&]() { l0::append_rope_f16_l0(ctx, cl, f16_2d, nullptr, 2, 0, 8, 9, 0, 10000.0f); }, "append_rope_f16_l0 rotary>head_dim");
            expect_th([&]() { l0::append_residual_add_f16_l0(ctx, cl, f16_2d, f16_1d, f16_2d); }, "append_residual_add_f16_l0 numel mismatch");
            expect_th([&]() { l0::append_mul_f16_l0(ctx, cl, f16_2d, f32_2d, f16_2d); }, "append_mul_f16_l0 dtype mismatch");
            expect_th([&]() { l0::append_bias_add_f16_l0(ctx, cl, f16_2d, bad_tv, f16_2d); }, "append_bias_add_f16_l0 invalid bias");
            expect_th([&]() { l0::append_silu_f16_l0(ctx, cl, f16_2d, f16_1d); }, "append_silu_f16_l0 shape mismatch");
            expect_th([&]() { l0::append_gelu_f16_l0(ctx, cl, f32_2d, f16_2d); }, "append_gelu_f16_l0 dtype mismatch");
            zeCommandListDestroy(cl);
            std::printf("  [PASS] Test 9 (FP16 L0 wrapper validation guards: 0 errors)\n");
        }

        // GraphBuilder lowering coverage for all 9 remaining FP16 methods
        {
            aurex::test::TestRunner runner("fp16_graph_lowering");
            runner.run_case("GraphBuilder FP16 gemv/rms/ln/softmax/rope/sdpa/add/mul/silu", [&]() {
                DeviceArena gb_arena(ctx, 16u << 20);
                const int rows = 2, cols = 64;
                const int nh = 4, hd = 64, seq_kv = 4, max_seq = 8;
                const float eps = 1e-5f;
                const float sdpa_scale = 0.125f;
                aurex::test::ScopedDeviceBuffer<f16> d_x(ctx, rows * cols), d_res(ctx, rows * cols), d_w(ctx, cols);
                aurex::test::ScopedDeviceBuffer<f16> d_wgemv(ctx, 64 * 64), d_xgemv(ctx, 64), d_ygemv(ctx, 64);
                aurex::test::ScopedDeviceBuffer<f16> d_out_sm(ctx, rows * cols);
                aurex::test::ScopedDeviceBuffer<f16> d_q(ctx, nh * hd), d_k(ctx, nh * hd), d_kc(ctx, nh * max_seq * hd), d_vc(ctx, nh * max_seq * hd), d_sdpa(ctx, nh * hd);

                std::vector<f16> h_x(rows * cols), h_res(rows * cols), h_w(cols);
                std::vector<f16> h_wgemv(64 * 64), h_xgemv(64);
                std::vector<f16> h_q(nh * hd), h_k(nh * hd), h_kc(nh * max_seq * hd), h_vc(nh * max_seq * hd);
                fill_f16(h_x, 601, -1.0f, 1.0f);
                fill_f16(h_res, 602, -0.75f, 0.75f);
                fill_f16(h_w, 603, 0.5f, 1.5f);
                fill_f16(h_wgemv, 604, -0.5f, 0.5f);
                fill_f16(h_xgemv, 605, -1.0f, 1.0f);
                fill_f16(h_q, 606, -1.0f, 1.0f);
                fill_f16(h_k, 607, -1.0f, 1.0f);
                fill_f16(h_kc, 608, -1.0f, 1.0f);
                fill_f16(h_vc, 609, -1.0f, 1.0f);
                d_x.upload(h_x);
                d_res.upload(h_res);
                d_w.upload(h_w);
                d_wgemv.upload(h_wgemv);
                d_xgemv.upload(h_xgemv);
                d_q.upload(h_q);
                d_k.upload(h_k);
                d_kc.upload(h_kc);
                d_vc.upload(h_vc);

                GraphBuilder gb(ctx, gb_arena);
                auto tid_x = gb.bind_external(TensorView::make_2d(d_x.data(), rows, cols, DType::F16));
                auto tid_r = gb.bind_external(TensorView::make_2d(d_res.data(), rows, cols, DType::F16));
                auto tid_w = gb.bind_external(TensorView::make_1d(d_w.data(), cols, DType::F16));
                auto tid_sm = gb.bind_external(TensorView::make_2d(d_out_sm.data(), rows, cols, DType::F16));
                auto h = gb.residual_add_f16(tid_x, tid_r);
                h = gb.silu_f16(h);
                h = gb.mul_f16(h, tid_x);
                h = gb.rmsnorm_f16(h, tid_w, eps);
                h = gb.layernorm_f16(h, tid_w, {}, eps);
                gb.softmax_f16(h, tid_sm);

                auto tid_wg = gb.bind_external(TensorView::make_2d(d_wgemv.data(), 64, 64, DType::F16));
                auto tid_xg = gb.bind_external(TensorView::make_1d(d_xgemv.data(), 64, DType::F16));
                auto tid_yg = gb.bind_external(TensorView::make_1d(d_ygemv.data(), 64, DType::F16));
                gb.gemv_f16(tid_wg, tid_xg, tid_yg);

                // Shape [1, nh * hd]: seq_len=1 for rope_f16 and B=1, head_dim=hd for sdpa_decode_f16.
                auto tid_q = gb.bind_external(TensorView::make_2d(d_q.data(), 1, nh * hd, DType::F16));
                auto tid_k = gb.bind_external(TensorView::make_2d(d_k.data(), 1, nh * hd, DType::F16));
                auto tid_kc = gb.bind_external(TensorView::make_3d(d_kc.data(), nh, max_seq, hd, DType::F16));
                auto tid_vc = gb.bind_external(TensorView::make_3d(d_vc.data(), nh, max_seq, hd, DType::F16));
                auto tid_so = gb.bind_external(TensorView::make_2d(d_sdpa.data(), 1, nh * hd, DType::F16));
                gb.rope_f16(tid_q, tid_k, nh, nh, hd, hd, 1, 10000.0f);
                gb.sdpa_decode_f16(tid_q, tid_kc, tid_vc, nh, nh, seq_kv, max_seq, sdpa_scale, tid_so);

                ExecutableGraph g = gb.compile(false, false);
                g.replay(true);
                auto h_yg = d_ygemv.download();
                auto h_sm = d_out_sm.download();
                auto h_q_out = d_q.download();
                auto h_k_out = d_k.download();
                auto h_so = d_sdpa.download();

                // 1. CPU reference for gemv_f16 (full 64 outputs)
                int gemv_errs = 0;
                for (int r = 0; r < 64; ++r) {
                    double acc = 0.0;
                    for (int c = 0; c < 64; ++c) {
                        acc += static_cast<double>(static_cast<float>(h_wgemv[r * 64 + c])) *
                               static_cast<double>(static_cast<float>(h_xgemv[c]));
                    }
                    const float ref = static_cast<float>(static_cast<f16>(static_cast<float>(acc)));
                    const float got = static_cast<float>(h_yg[r]);
                    if (!std::isfinite(got) || std::abs(got - ref) > 5e-2f + 1e-2f * std::abs(ref)) ++gemv_errs;
                }

                // 2. CPU reference for residual_add -> silu -> mul -> rmsnorm -> layernorm -> softmax (full rows*cols)
                auto rnd_f16 = [](double v) -> double {
                    return static_cast<double>(static_cast<float>(static_cast<f16>(static_cast<float>(v))));
                };
                int sm_errs = 0;
                for (int r = 0; r < rows; ++r) {
                    std::vector<double> row(cols);
                    for (int c = 0; c < cols; ++c) {
                        const double xv = static_cast<float>(h_x[r * cols + c]);
                        const double rv = static_cast<float>(h_res[r * cols + c]);
                        double v = rnd_f16(xv + rv);
                        v = rnd_f16(v / (1.0 + std::exp(-v)));
                        v = rnd_f16(v * xv);
                        row[c] = v;
                    }
                    double sum_sq = 0.0;
                    for (int c = 0; c < cols; ++c) sum_sq += row[c] * row[c];
                    const double inv_rms = 1.0 / std::sqrt(sum_sq / cols + eps);
                    for (int c = 0; c < cols; ++c) {
                        row[c] = rnd_f16(row[c] * inv_rms * static_cast<double>(static_cast<float>(h_w[c])));
                    }
                    double mean = 0.0;
                    for (int c = 0; c < cols; ++c) mean += row[c];
                    mean /= cols;
                    double var = 0.0;
                    for (int c = 0; c < cols; ++c) {
                        const double d = row[c] - mean;
                        var += d * d;
                    }
                    const double inv_std = 1.0 / std::sqrt(var / cols + eps);
                    for (int c = 0; c < cols; ++c) {
                        row[c] = rnd_f16((row[c] - mean) * inv_std * static_cast<double>(static_cast<float>(h_w[c])));
                    }
                    double mx = row[0];
                    for (int c = 1; c < cols; ++c) mx = std::max(mx, row[c]);
                    double denom = 0.0;
                    for (int c = 0; c < cols; ++c) denom += std::exp(row[c] - mx);
                    for (int c = 0; c < cols; ++c) {
                        const double ref = std::exp(row[c] - mx) / denom;
                        const double got = static_cast<double>(static_cast<float>(h_sm[r * cols + c]));
                        if (!std::isfinite(got) || std::abs(got - ref) > 1e-2) ++sm_errs;
                    }
                }

                // 3. CPU reference for rope_f16 (in-place on Q and K) + sdpa_decode_f16 (full buffers)
                auto apply_rope_ref = [&](std::vector<f16>& arr) {
                    const int half = hd / 2;
                    for (int h_idx = 0; h_idx < nh; ++h_idx) {
                        f16* p = arr.data() + static_cast<size_t>(h_idx) * hd;
                        for (int d = 0; d < half; ++d) {
                            const double angle = 1.0 / std::pow(10000.0, (2.0 * d) / hd);
                            const double c = std::cos(angle), sn = std::sin(angle);
                            const double x0 = static_cast<float>(p[d]), x1 = static_cast<float>(p[d + half]);
                            p[d] = static_cast<f16>(static_cast<float>(x0 * c - x1 * sn));
                            p[d + half] = static_cast<f16>(static_cast<float>(x1 * c + x0 * sn));
                        }
                    }
                };
                std::vector<f16> h_q_ref = h_q, h_k_ref = h_k;
                apply_rope_ref(h_q_ref);
                apply_rope_ref(h_k_ref);
                int rope_errs = 0;
                for (size_t i = 0; i < h_q_out.size(); ++i) {
                    const float gq = static_cast<float>(h_q_out[i]), rq = static_cast<float>(h_q_ref[i]);
                    const float gk = static_cast<float>(h_k_out[i]), rk = static_cast<float>(h_k_ref[i]);
                    if (!std::isfinite(gq) || std::abs(gq - rq) > 1e-2f) ++rope_errs;
                    if (!std::isfinite(gk) || std::abs(gk - rk) > 1e-2f) ++rope_errs;
                }

                int sdpa_errs = 0;
                for (int h_idx = 0; h_idx < nh; ++h_idx) {
                    std::vector<double> scores(seq_kv);
                    double mx = -1e30;
                    for (int s = 0; s < seq_kv; ++s) {
                        double dot = 0.0;
                        for (int d = 0; d < hd; ++d) {
                            dot += static_cast<double>(static_cast<float>(h_q_ref[h_idx * hd + d])) *
                                   static_cast<double>(static_cast<float>(h_kc[(h_idx * max_seq + s) * hd + d]));
                        }
                        scores[s] = dot * sdpa_scale;
                        mx = std::max(mx, scores[s]);
                    }
                    double denom = 0.0;
                    for (int s = 0; s < seq_kv; ++s) {
                        scores[s] = std::exp(scores[s] - mx);
                        denom += scores[s];
                    }
                    for (int d = 0; d < hd; ++d) {
                        double acc = 0.0;
                        for (int s = 0; s < seq_kv; ++s) {
                            acc += (scores[s] / denom) *
                                   static_cast<double>(static_cast<float>(h_vc[(h_idx * max_seq + s) * hd + d]));
                        }
                        const float ref = static_cast<float>(static_cast<f16>(static_cast<float>(acc)));
                        const float got = static_cast<float>(h_so[h_idx * hd + d]);
                        if (!std::isfinite(got) || std::abs(got - ref) > 1e-2f + 1e-2f * std::abs(ref)) ++sdpa_errs;
                    }
                }

                runner.check(gemv_errs == 0, "GraphBuilder::gemv_f16 full-buffer reference");
                runner.check(sm_errs == 0, "GraphBuilder FP16 norm/softmax chain full-buffer reference");
                runner.check(rope_errs == 0, "GraphBuilder::rope_f16 full-buffer Q/K reference");
                runner.check(sdpa_errs == 0, "GraphBuilder::sdpa_decode_f16 full-buffer reference");
            });
            if (runner.summarize() != 0) return 1;
        }

        std::printf("\n=== Kernel Hardware Diagnostics (spillMemSize / privateMemSize / localMemSize) ===\n");
        ctx.dump_kernel_diagnostics();

        std::printf("\n========================================================================\n");
        std::printf("  ALL FP16 VERIFICATION TESTS PASSED (0 errors)\n");
        std::printf("========================================================================\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
