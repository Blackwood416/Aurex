#include "aurex/aurex.hpp"
#include "aurex/ops_moe_quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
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

void fill_i8(std::vector<int8_t>& v, uint32_t seed, int lo = -40, int hi = 40) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(lo, hi);
    for (auto& x : v) x = static_cast<int8_t>(dist(rng));
}

// Helper to record and replay a native Level Zero Regular Command List once.
template <typename RecordFn>
std::string run_l0_once(Context& ctx, RecordFn&& record_fn) {
    ze_command_list_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
    desc.commandQueueGroupOrdinal = ctx.compute_ordinal();
    desc.flags = 0;
    ze_command_list_handle_t cl = nullptr;
    ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &desc, &cl),
             "zeCommandListCreate(test)");
    std::string kname = record_fn(cl);
    ze_check(zeCommandListClose(cl), "zeCommandListClose(test)");
    ctx.execute_command_list(cl, true);
    ze_check(zeCommandListDestroy(cl), "zeCommandListDestroy(test)");
    return kname;
}

// =========================================================================
// Test 1: MoE Grouped GEMM BF16
// =========================================================================
void test_grouped_gemm_bf16(Context& ctx) {
    std::printf("[Test 1] MoE Grouped GEMM BF16 (uniform / skewed / empty experts / NT & NN / BF16 & F32 / bias / odd / Eager & L0)...\n");
    DeviceArena arena(ctx, 64 * 1024 * 1024);

    struct Case {
        const char* name;
        std::vector<int32_t> counts;
        int N;
        int K;
        bool trans_b;
        bool out_f32;
        bool with_bias;
    };

    const std::vector<Case> cases = {
        {"uniform_nt_bf16",      {64, 64, 64, 64},                   256, 128, true,  false, false},
        {"uniform_nn_bf16_bias", {64, 64, 64, 64},                   256, 128, false, false, true},
        {"large_bm128_nt_bias",  {128, 0, 192, 64},                  256, 128, true,  false, true},
        {"large_bm128_nn_f32",   {128, 128, 0, 130},                 256, 128, false, true,  false},
        {"skewed_empty_nt_bf16", {0, 17, 130, 0, 64, 1, 0, 95},      256, 128, true,  false, true},
        {"skewed_empty_nn_f32",  {128, 0, 0, 33, 7, 65},             128,  96, false, true,  true},
        {"odd_dims_nt_bf16",     {0, 19, 71, 0, 5},                  137,  73, true,  false, true},
        {"odd_dims_nn_f32",      {13, 0, 67, 29},                    141,  67, false, true,  false},
    };

    for (const auto& tc : cases) {
        arena.reset();
        const int E = static_cast<int>(tc.counts.size());
        std::vector<int32_t> h_off(E + 1, 0);
        for (int e = 0; e < E; ++e) h_off[e + 1] = h_off[e] + tc.counts[e];
        const int T = h_off[E];

        std::vector<bf16> hA(static_cast<size_t>(T) * tc.K);
        std::vector<bf16> hW(static_cast<size_t>(E) * tc.N * tc.K);
        std::vector<bf16> hBias(static_cast<size_t>(E) * tc.N);
        fill_bf16(hA, 1001 + tc.N);
        fill_bf16(hW, 2002 + tc.K);
        fill_bf16(hBias, 3003 + E);

        auto dA = TensorView::make_2d(arena.allocate(hA.size() * 2), T, tc.K, DType::BF16);
        auto dW = tc.trans_b
                      ? TensorView::make_3d(arena.allocate(hW.size() * 2), E, tc.N, tc.K, DType::BF16)
                      : TensorView::make_3d(arena.allocate(hW.size() * 2), E, tc.K, tc.N, DType::BF16);
        auto dOff = TensorView::make_1d(arena.allocate(h_off.size() * 4), E + 1, DType::I32);
        auto dBias = TensorView::make_2d(arena.allocate(hBias.size() * 2), E, tc.N, DType::BF16);
        const size_t c_bytes = static_cast<size_t>(T) * tc.N * (tc.out_f32 ? 4 : 2);
        auto dC_eager = TensorView::make_2d(arena.allocate(c_bytes), T, tc.N, tc.out_f32 ? DType::F32 : DType::BF16);
        auto dC_l0 = TensorView::make_2d(arena.allocate(c_bytes), T, tc.N, tc.out_f32 ? DType::F32 : DType::BF16);

        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dW.data, hW.data(), dW.nbytes());
        ctx.copy_sync(dOff.data, h_off.data(), dOff.nbytes());
        ctx.copy_sync(dBias.data, hBias.data(), dBias.nbytes());

        const TensorView* bp = tc.with_bias ? &dBias : nullptr;

        // 1. Eager path
        grouped_gemm_bf16(ctx, dA, dW, dOff, dC_eager, tc.trans_b, bp);
        ctx.sync_compute();

        // 2. Native L0 Command List path
        run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
            return detail::append_grouped_gemm_bf16_l0(ctx, cl, dA, dW, dOff, dC_l0, tc.trans_b, bp);
        });

        // CPU reference
        std::vector<double> ref(static_cast<size_t>(T) * tc.N, 0.0);
        for (int e = 0; e < E; ++e) {
            const int s = h_off[e];
            const int t = h_off[e + 1];
            const size_t w_base = static_cast<size_t>(e) * tc.N * tc.K;
            for (int r = s; r < t; ++r) {
                for (int n = 0; n < tc.N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < tc.K; ++k) {
                        const float a = static_cast<float>(hA[static_cast<size_t>(r) * tc.K + k]);
                        const float w = tc.trans_b
                                            ? static_cast<float>(hW[w_base + static_cast<size_t>(n) * tc.K + k])
                                            : static_cast<float>(hW[w_base + static_cast<size_t>(k) * tc.N + n]);
                        acc += static_cast<double>(a) * static_cast<double>(w);
                    }
                    if (tc.with_bias) acc += static_cast<double>(static_cast<float>(hBias[static_cast<size_t>(e) * tc.N + n]));
                    ref[static_cast<size_t>(r) * tc.N + n] = acc;
                }
            }
        }

        int errs_eager = 0, errs_l0 = 0;
        if (tc.out_f32) {
            std::vector<float> hE(static_cast<size_t>(T) * tc.N), hL(hE.size());
            ctx.copy_sync(hE.data(), dC_eager.data, c_bytes);
            ctx.copy_sync(hL.data(), dC_l0.data, c_bytes);
            for (size_t i = 0; i < ref.size(); ++i) {
                const double tol = 2e-2 + 2e-2 * std::abs(ref[i]);
                if (!(std::abs(hE[i] - ref[i]) <= tol) || std::isnan(hE[i])) ++errs_eager;
                if (!(std::abs(hL[i] - ref[i]) <= tol) || std::isnan(hL[i])) ++errs_l0;
            }
        } else {
            std::vector<bf16> hE(static_cast<size_t>(T) * tc.N), hL(hE.size());
            ctx.copy_sync(hE.data(), dC_eager.data, c_bytes);
            ctx.copy_sync(hL.data(), dC_l0.data, c_bytes);
            for (size_t i = 0; i < ref.size(); ++i) {
                const float rval = static_cast<float>(bf16(static_cast<float>(ref[i])));
                const float ge = static_cast<float>(hE[i]);
                const float gl = static_cast<float>(hL[i]);
                const float tol = 4e-2f + 2.5e-2f * std::abs(rval);
                if (!(std::abs(ge - rval) <= tol) || std::isnan(ge)) ++errs_eager;
                if (!(std::abs(gl - rval) <= tol) || std::isnan(gl)) ++errs_l0;
            }
        }
        if (errs_eager != 0 || errs_l0 != 0) {
            std::fprintf(stderr, "  Grouped GEMM FAIL [%s]: eager_errs=%d l0_errs=%d\n",
                         tc.name, errs_eager, errs_l0);
        }
        check_true(errs_eager == 0 && errs_l0 == 0, "grouped_gemm_bf16 0 errors");
    }
    std::printf("  [PASS] Test 1 (%zu MoE Grouped GEMM cases: Eager & L0 0 errors)\n", cases.size());
}

// =========================================================================
// Test 2: W8A16 Grouped GEMV + Host Quantization Helpers
// =========================================================================
void test_gemv_w8a16(Context& ctx) {
    std::printf("[Test 2] W8A16 Grouped GEMV (rows=1..4, I8 sym & U8 asym/def128, gs=32/64/128, F32/BF16 scales, odd, Eager & L0)...\n");
    DeviceArena arena(ctx, 64 * 1024 * 1024);

    // Quick sanity check of host quantize helpers
    {
        std::vector<float> hw(64 * 128);
        fill_f32(hw, 42, -2.5f, 3.0f);
        std::vector<int8_t> wq_s;
        std::vector<float> sc_s;
        quantize_int8_sym_group_host(hw.data(), 64, 128, 64, wq_s, sc_s);
        float max_err_s = 0.0f;
        for (int n = 0; n < 64; ++n) {
            for (int k = 0; k < 128; ++k) {
                float deq = static_cast<float>(wq_s[n * 128 + k]) * sc_s[n * 2 + k / 64];
                max_err_s = std::max(max_err_s, std::abs(deq - hw[n * 128 + k]));
            }
        }
        check_true(max_err_s < 0.03f, "quantize_int8_sym_group_host accuracy");

        std::vector<uint8_t> wq_u, zp_u;
        std::vector<float> sc_u;
        quantize_uint8_asym_group_host(hw.data(), 64, 128, 64, wq_u, sc_u, zp_u);
        float max_err_u = 0.0f;
        for (int n = 0; n < 64; ++n) {
            for (int k = 0; k < 128; ++k) {
                int g = k / 64;
                float deq = (static_cast<float>(wq_u[n * 128 + k]) - static_cast<float>(zp_u[n * 2 + g])) * sc_u[n * 2 + g];
                max_err_u = std::max(max_err_u, std::abs(deq - hw[n * 128 + k]));
            }
        }
        check_true(max_err_u < 0.03f, "quantize_uint8_asym_group_host accuracy");
    }

    struct Case {
        const char* name;
        int rows, N, K, gs;
        bool is_u8;
        int zp_mode; // 0=none(default 128 for u8), 1=u8, 2=i32, 3=f32
        bool scale_bf16;
        bool out_f32;
        bool with_bias;
    };

    const std::vector<Case> cases = {
        {"fast_i8_r1_gs64_sf32",    1, 1024, 512,  64, false, 0, false, false, false},
        {"fast_i8_r2_gs32_sbf16",   2, 1024, 512,  32, false, 0, true,  false, false},
        {"fast_i8_r4_gs128_sf32",   4, 1024, 512, 128, false, 0, false, false, false},
        {"fast_u8_def128_r1_gs64",  1, 1024, 512,  64, true,  0, false, false, false},
        {"fast_u8_zpu8_r4_gs64",    4, 1024, 512,  64, true,  1, false, false, false},
        {"fast_u8_zpu8_r2_sbf16",   2, 1024, 512, 128, true,  1, true,  false, false},
        {"gen_i8_r3_gs64_bias_f32", 3,  256, 256,  64, false, 0, false, true,  true},
        {"gen_u8_zpi32_r1_gs32",    1,  192, 256,  32, true,  2, false, false, true},
        {"gen_u8_zpf32_r4_odd",     4,   77, 133,  64, true,  3, true,  false, true},
        {"gen_i8_r2_odd_gs32",      2,   93, 145,  32, false, 0, false, true,  false},
    };

    for (const auto& tc : cases) {
        arena.reset();
        const int num_groups = (tc.K + tc.gs - 1) / tc.gs;
        std::vector<float> hWf(static_cast<size_t>(tc.N) * tc.K);
        fill_f32(hWf, 4000 + tc.N + tc.K, -0.6f, 0.8f);

        std::vector<int8_t> hWq_i8;
        std::vector<uint8_t> hWq_u8, hZp_u8;
        std::vector<float> hSc_f32;
        if (tc.is_u8) {
            quantize_uint8_asym_group_host(hWf.data(), tc.N, tc.K, tc.gs, hWq_u8, hSc_f32, hZp_u8);
            if (tc.zp_mode == 0) {
                std::fill(hZp_u8.begin(), hZp_u8.end(), static_cast<uint8_t>(128));
            }
        } else {
            quantize_int8_sym_group_host(hWf.data(), tc.N, tc.K, tc.gs, hWq_i8, hSc_f32);
        }

        std::vector<bf16> hSc_bf16(hSc_f32.size());
        for (size_t i = 0; i < hSc_f32.size(); ++i) hSc_bf16[i] = bf16(hSc_f32[i]);

        std::vector<bf16> hX(static_cast<size_t>(tc.rows) * tc.K);
        std::vector<bf16> hBias(tc.N);
        fill_bf16(hX, 5000 + tc.rows);
        fill_bf16(hBias, 6000 + tc.N);

        auto dW = TensorView::make_2d(arena.allocate(static_cast<size_t>(tc.N) * tc.K),
                                      tc.N, tc.K, tc.is_u8 ? DType::U8 : DType::I8);
        ctx.copy_sync(dW.data, tc.is_u8 ? static_cast<const void*>(hWq_u8.data()) : static_cast<const void*>(hWq_i8.data()), dW.nbytes());

        auto dSc = TensorView::make_2d(
            arena.allocate(hSc_f32.size() * (tc.scale_bf16 ? 2 : 4)),
            tc.N, num_groups, tc.scale_bf16 ? DType::BF16 : DType::F32);
        ctx.copy_sync(dSc.data, tc.scale_bf16 ? static_cast<const void*>(hSc_bf16.data()) : static_cast<const void*>(hSc_f32.data()), dSc.nbytes());

        TensorView dZp;
        const TensorView* zp_ptr = nullptr;
        if (tc.is_u8 && tc.zp_mode != 0) {
            if (tc.zp_mode == 1) {
                dZp = TensorView::make_2d(arena.allocate(hZp_u8.size()), tc.N, num_groups, DType::U8);
                ctx.copy_sync(dZp.data, hZp_u8.data(), dZp.nbytes());
            } else if (tc.zp_mode == 2) {
                std::vector<int32_t> hZp_i32(hZp_u8.begin(), hZp_u8.end());
                dZp = TensorView::make_2d(arena.allocate(hZp_i32.size() * 4), tc.N, num_groups, DType::I32);
                ctx.copy_sync(dZp.data, hZp_i32.data(), dZp.nbytes());
            } else {
                std::vector<float> hZp_f32(hZp_u8.begin(), hZp_u8.end());
                dZp = TensorView::make_2d(arena.allocate(hZp_f32.size() * 4), tc.N, num_groups, DType::F32);
                ctx.copy_sync(dZp.data, hZp_f32.data(), dZp.nbytes());
            }
            zp_ptr = &dZp;
        }

        auto dX = (tc.rows == 1)
                      ? TensorView::make_1d(arena.allocate(hX.size() * 2), tc.K, DType::BF16)
                      : TensorView::make_2d(arena.allocate(hX.size() * 2), tc.rows, tc.K, DType::BF16);
        ctx.copy_sync(dX.data, hX.data(), dX.nbytes());

        const size_t y_bytes = static_cast<size_t>(tc.rows) * tc.N * (tc.out_f32 ? 4 : 2);
        const DType y_dt = tc.out_f32 ? DType::F32 : DType::BF16;
        auto dY_eager = (tc.rows == 1)
                            ? TensorView::make_1d(arena.allocate(y_bytes), tc.N, y_dt)
                            : TensorView::make_2d(arena.allocate(y_bytes), tc.rows, tc.N, y_dt);
        auto dY_l0 = (tc.rows == 1)
                         ? TensorView::make_1d(arena.allocate(y_bytes), tc.N, y_dt)
                         : TensorView::make_2d(arena.allocate(y_bytes), tc.rows, tc.N, y_dt);

        auto dBias = TensorView::make_1d(arena.allocate(hBias.size() * 2), tc.N, DType::BF16);
        ctx.copy_sync(dBias.data, hBias.data(), dBias.nbytes());
        const TensorView* bp = tc.with_bias ? &dBias : nullptr;

        gemv_w8a16_bf16(ctx, dW, dSc, dX, dY_eager, tc.gs, zp_ptr, bp);
        ctx.sync_compute();

        run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
            return detail::append_gemv_w8a16_bf16_l0(ctx, cl, dW, dSc, dX, dY_l0, tc.gs, zp_ptr, bp);
        });

        // CPU reference
        std::vector<double> ref(static_cast<size_t>(tc.rows) * tc.N, 0.0);
        for (int r = 0; r < tc.rows; ++r) {
            for (int n = 0; n < tc.N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < tc.K; ++k) {
                    const int g = k / tc.gs;
                    const float sc = tc.scale_bf16
                                         ? static_cast<float>(hSc_bf16[static_cast<size_t>(n) * num_groups + g])
                                         : hSc_f32[static_cast<size_t>(n) * num_groups + g];
                    float w = 0.0f;
                    if (tc.is_u8) {
                        const float z = static_cast<float>(hZp_u8[static_cast<size_t>(n) * num_groups + g]);
                        w = (static_cast<float>(hWq_u8[static_cast<size_t>(n) * tc.K + k]) - z) * sc;
                    } else {
                        w = static_cast<float>(hWq_i8[static_cast<size_t>(n) * tc.K + k]) * sc;
                    }
                    acc += static_cast<double>(w) * static_cast<double>(static_cast<float>(hX[static_cast<size_t>(r) * tc.K + k]));
                }
                if (tc.with_bias) acc += static_cast<double>(static_cast<float>(hBias[n]));
                ref[static_cast<size_t>(r) * tc.N + n] = acc;
            }
        }

        int errs_e = 0, errs_l = 0;
        if (tc.out_f32) {
            std::vector<float> hE(ref.size()), hL(ref.size());
            ctx.copy_sync(hE.data(), dY_eager.data, y_bytes);
            ctx.copy_sync(hL.data(), dY_l0.data, y_bytes);
            for (size_t i = 0; i < ref.size(); ++i) {
                const double tol = 2e-2 + 2e-2 * std::abs(ref[i]);
                if (!(std::abs(hE[i] - ref[i]) <= tol) || std::isnan(hE[i])) ++errs_e;
                if (!(std::abs(hL[i] - ref[i]) <= tol) || std::isnan(hL[i])) ++errs_l;
            }
        } else {
            std::vector<bf16> hE(ref.size()), hL(ref.size());
            ctx.copy_sync(hE.data(), dY_eager.data, y_bytes);
            ctx.copy_sync(hL.data(), dY_l0.data, y_bytes);
            for (size_t i = 0; i < ref.size(); ++i) {
                const float rval = static_cast<float>(bf16(static_cast<float>(ref[i])));
                const float ge = static_cast<float>(hE[i]);
                const float gl = static_cast<float>(hL[i]);
                const float tol = 4e-2f + 2.5e-2f * std::abs(rval);
                if (!(std::abs(ge - rval) <= tol) || std::isnan(ge)) ++errs_e;
                if (!(std::abs(gl - rval) <= tol) || std::isnan(gl)) ++errs_l;
            }
        }
        if (errs_e != 0 || errs_l != 0) {
            std::fprintf(stderr, "  W8A16 GEMV FAIL [%s]: eager_errs=%d l0_errs=%d\n",
                         tc.name, errs_e, errs_l);
        }
        check_true(errs_e == 0 && errs_l == 0, "gemv_w8a16_bf16 0 errors");
    }
    std::printf("  [PASS] Test 2 (%zu W8A16 GEMV cases: Eager & L0 0 errors)\n", cases.size());
}

// =========================================================================
// Test 3: W8A16 Grouped GEMM (ESIMD XMX dpasw<8,8> on-the-fly dequant)
// =========================================================================
void test_gemm_w8a16(Context& ctx) {
    std::printf("[Test 3] W8A16 Grouped GEMM (aligned Fast + odd Guarded, I8/U8, gs=32/64/128, F32/BF16 scales, bias, F32/BF16 out, Eager & L0)...\n");
    DeviceArena arena(ctx, 64 * 1024 * 1024);

    struct Case {
        const char* name;
        int M, N, K, gs;
        bool is_u8;
        int zp_mode; // 0=none(def 128), 1=u8, 2=i32, 3=f32
        bool scale_bf16;
        bool out_f32;
        bool with_bias;
    };

    const std::vector<Case> cases = {
        {"fast_i8_gs64_sf32",       128, 256, 256,  64, false, 0, false, false, false},
        {"fast_i8_gs32_sbf16",      128, 256, 256,  32, false, 0, true,  false, false},
        {"fast_u8_def128_gs128",    128, 256, 256, 128, true,  0, false, false, false},
        {"fast_u8_zpu8_gs64_sf32",  128, 256, 256,  64, true,  1, false, false, false},
        {"fast256_i8_gs64_sf32",    256, 128, 128,  64, false, 0, false, false, false},
        {"fast256_u8_zpu8_gs64",    256, 128, 128,  64, true,  1, false, false, false},
        {"fast_u8_zpu8_gs32_sbf16",  64, 128, 128,  32, true,  1, true,  false, false},
        {"odd_i8_gs64_bias_bf16",    73, 139, 101,  64, false, 0, false, false, true},
        {"odd_u8_zpi32_gs32_f32",    67, 131,  97,  32, true,  2, true,  true,  true},
        {"odd_u8_zpf32_gs128_bf16",  19,  71, 135, 128, true,  3, false, false, false},
    };

    for (const auto& tc : cases) {
        arena.reset();
        const int num_groups = (tc.K + tc.gs - 1) / tc.gs;
        std::vector<bf16> hA(static_cast<size_t>(tc.M) * tc.K);
        std::vector<float> hWf(static_cast<size_t>(tc.N) * tc.K);
        std::vector<bf16> hBias(tc.N);
        fill_bf16(hA, 7000 + tc.M);
        fill_f32(hWf, 8000 + tc.N, -0.5f, 0.7f);
        fill_bf16(hBias, 9000 + tc.K);

        std::vector<int8_t> hWq_i8;
        std::vector<uint8_t> hWq_u8, hZp_u8;
        std::vector<float> hSc_f32;
        if (tc.is_u8) {
            quantize_uint8_asym_group_host(hWf.data(), tc.N, tc.K, tc.gs, hWq_u8, hSc_f32, hZp_u8);
            if (tc.zp_mode == 0) std::fill(hZp_u8.begin(), hZp_u8.end(), static_cast<uint8_t>(128));
        } else {
            quantize_int8_sym_group_host(hWf.data(), tc.N, tc.K, tc.gs, hWq_i8, hSc_f32);
        }
        std::vector<bf16> hSc_bf16(hSc_f32.size());
        for (size_t i = 0; i < hSc_f32.size(); ++i) hSc_bf16[i] = bf16(hSc_f32[i]);

        auto dA = TensorView::make_2d(arena.allocate(hA.size() * 2), tc.M, tc.K, DType::BF16);
        auto dW = TensorView::make_2d(arena.allocate(static_cast<size_t>(tc.N) * tc.K),
                                      tc.N, tc.K, tc.is_u8 ? DType::U8 : DType::I8);
        auto dSc = TensorView::make_2d(
            arena.allocate(hSc_f32.size() * (tc.scale_bf16 ? 2 : 4)),
            tc.N, num_groups, tc.scale_bf16 ? DType::BF16 : DType::F32);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dW.data, tc.is_u8 ? static_cast<const void*>(hWq_u8.data()) : static_cast<const void*>(hWq_i8.data()), dW.nbytes());
        ctx.copy_sync(dSc.data, tc.scale_bf16 ? static_cast<const void*>(hSc_bf16.data()) : static_cast<const void*>(hSc_f32.data()), dSc.nbytes());

        TensorView dZp;
        const TensorView* zp_ptr = nullptr;
        if (tc.is_u8 && tc.zp_mode != 0) {
            if (tc.zp_mode == 1) {
                dZp = TensorView::make_2d(arena.allocate(hZp_u8.size()), tc.N, num_groups, DType::U8);
                ctx.copy_sync(dZp.data, hZp_u8.data(), dZp.nbytes());
            } else if (tc.zp_mode == 2) {
                std::vector<int32_t> z(hZp_u8.begin(), hZp_u8.end());
                dZp = TensorView::make_2d(arena.allocate(z.size() * 4), tc.N, num_groups, DType::I32);
                ctx.copy_sync(dZp.data, z.data(), dZp.nbytes());
            } else {
                std::vector<float> z(hZp_u8.begin(), hZp_u8.end());
                dZp = TensorView::make_2d(arena.allocate(z.size() * 4), tc.N, num_groups, DType::F32);
                ctx.copy_sync(dZp.data, z.data(), dZp.nbytes());
            }
            zp_ptr = &dZp;
        }

        const size_t c_bytes = static_cast<size_t>(tc.M) * tc.N * (tc.out_f32 ? 4 : 2);
        auto dC_e = TensorView::make_2d(arena.allocate(c_bytes), tc.M, tc.N, tc.out_f32 ? DType::F32 : DType::BF16);
        auto dC_l = TensorView::make_2d(arena.allocate(c_bytes), tc.M, tc.N, tc.out_f32 ? DType::F32 : DType::BF16);
        auto dBias = TensorView::make_1d(arena.allocate(hBias.size() * 2), tc.N, DType::BF16);
        ctx.copy_sync(dBias.data, hBias.data(), dBias.nbytes());
        const TensorView* bp = tc.with_bias ? &dBias : nullptr;

        gemm_w8a16_bf16(ctx, dA, dW, dSc, dC_e, tc.gs, zp_ptr, bp);
        ctx.sync_compute();

        run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
            return detail::append_gemm_w8a16_bf16_l0(ctx, cl, dA, dW, dSc, dC_l, tc.gs, zp_ptr, bp);
        });

        // Pre-dequantize to bf16 to match exact on-the-fly bf16 dpasw semantics
        std::vector<float> hW_deq(static_cast<size_t>(tc.N) * tc.K);
        for (int n = 0; n < tc.N; ++n) {
            for (int k = 0; k < tc.K; ++k) {
                const int g = k / tc.gs;
                const float sc = tc.scale_bf16
                                     ? static_cast<float>(hSc_bf16[static_cast<size_t>(n) * num_groups + g])
                                     : hSc_f32[static_cast<size_t>(n) * num_groups + g];
                float w = tc.is_u8
                              ? (static_cast<float>(hWq_u8[static_cast<size_t>(n) * tc.K + k]) -
                                 static_cast<float>(hZp_u8[static_cast<size_t>(n) * num_groups + g])) * sc
                              : static_cast<float>(hWq_i8[static_cast<size_t>(n) * tc.K + k]) * sc;
                hW_deq[static_cast<size_t>(n) * tc.K + k] = static_cast<float>(bf16(w));
            }
        }

        std::vector<double> ref(static_cast<size_t>(tc.M) * tc.N, 0.0);
        for (int m = 0; m < tc.M; ++m) {
            for (int n = 0; n < tc.N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < tc.K; ++k) {
                    acc += static_cast<double>(static_cast<float>(hA[static_cast<size_t>(m) * tc.K + k])) *
                           static_cast<double>(hW_deq[static_cast<size_t>(n) * tc.K + k]);
                }
                if (tc.with_bias) acc += static_cast<double>(static_cast<float>(hBias[n]));
                ref[static_cast<size_t>(m) * tc.N + n] = acc;
            }
        }

        int errs_e = 0, errs_l = 0;
        if (tc.out_f32) {
            std::vector<float> hE(ref.size()), hL(ref.size());
            ctx.copy_sync(hE.data(), dC_e.data, c_bytes);
            ctx.copy_sync(hL.data(), dC_l.data, c_bytes);
            for (size_t i = 0; i < ref.size(); ++i) {
                const double tol = 3e-2 + 2e-2 * std::abs(ref[i]);
                if (!(std::abs(hE[i] - ref[i]) <= tol) || std::isnan(hE[i])) ++errs_e;
                if (!(std::abs(hL[i] - ref[i]) <= tol) || std::isnan(hL[i])) ++errs_l;
            }
        } else {
            std::vector<bf16> hE(ref.size()), hL(ref.size());
            ctx.copy_sync(hE.data(), dC_e.data, c_bytes);
            ctx.copy_sync(hL.data(), dC_l.data, c_bytes);
            for (size_t i = 0; i < ref.size(); ++i) {
                const float rval = static_cast<float>(bf16(static_cast<float>(ref[i])));
                const float ge = static_cast<float>(hE[i]);
                const float gl = static_cast<float>(hL[i]);
                const float tol = 4e-2f + 2.5e-2f * std::abs(rval);
                if (!(std::abs(ge - rval) <= tol) || std::isnan(ge)) ++errs_e;
                if (!(std::abs(gl - rval) <= tol) || std::isnan(gl)) ++errs_l;
            }
        }
        if (errs_e != 0 || errs_l != 0) {
            std::fprintf(stderr, "  W8A16 GEMM FAIL [%s]: eager_errs=%d l0_errs=%d\n",
                         tc.name, errs_e, errs_l);
        }
        check_true(errs_e == 0 && errs_l == 0, "gemm_w8a16_bf16 0 errors");
    }
    std::printf("  [PASS] Test 3 (%zu W8A16 GEMM cases: Eager & L0 0 errors)\n", cases.size());
}

// =========================================================================
// Test 4: W8A8 Dynamic Quantized GEMM (ESIMD XMX INT8 dpasw<8,8,int32_t>)
// =========================================================================
void test_gemm_w8a8(Context& ctx) {
    std::printf("[Test 4] W8A8 Dynamic Quantized GEMM (aligned Fast + odd Guarded, BF16/F32 out & bias, Eager & L0)...\n");
    DeviceArena arena(ctx, 64 * 1024 * 1024);

    struct Case {
        const char* name;
        int M, N, K;
        bool out_f32;
        int bias_mode; // 0=none, 1=bf16, 2=f32
    };

    const std::vector<Case> cases = {
        {"fast_256x256x256_bf16",        256, 256, 256, false, 0},
        {"fast_256x256x256_bf16_bbf16",  256, 256, 256, false, 1},
        {"fast_128x256x192_f32_bf32",    128, 256, 192, true,  2},
        {"odd_71x135x137_bf16_bbf16",     71, 135, 137, false, 1},
        {"odd_19x83x99_f32_bf32",         19,  83,  99, true,  2},
        {"odd_65x65x65_bf16_none",        65,  65,  65, false, 0},
    };

    for (const auto& tc : cases) {
        arena.reset();
        std::vector<int8_t> hA(static_cast<size_t>(tc.M) * tc.K);
        std::vector<int8_t> hW(static_cast<size_t>(tc.N) * tc.K);
        std::vector<float> hAs(tc.M), hWs(tc.N), hBias_f32(tc.N);
        std::vector<bf16> hBias_bf16(tc.N);
        fill_i8(hA, 1100 + tc.M, -30, 30);
        fill_i8(hW, 1200 + tc.N, -30, 30);
        fill_f32(hAs, 1300 + tc.K, 0.005f, 0.03f);
        fill_f32(hWs, 1400 + tc.N, 0.005f, 0.03f);
        fill_f32(hBias_f32, 1500 + tc.N, -0.5f, 0.5f);
        for (int n = 0; n < tc.N; ++n) hBias_bf16[n] = bf16(hBias_f32[n]);

        auto dA = TensorView::make_2d(arena.allocate(hA.size()), tc.M, tc.K, DType::I8);
        auto dW = TensorView::make_2d(arena.allocate(hW.size()), tc.N, tc.K, DType::I8);
        auto dAs = TensorView::make_1d(arena.allocate(hAs.size() * 4), tc.M, DType::F32);
        auto dWs = TensorView::make_1d(arena.allocate(hWs.size() * 4), tc.N, DType::F32);
        const size_t c_bytes = static_cast<size_t>(tc.M) * tc.N * (tc.out_f32 ? 4 : 2);
        auto dC_e = TensorView::make_2d(arena.allocate(c_bytes), tc.M, tc.N, tc.out_f32 ? DType::F32 : DType::BF16);
        auto dC_l = TensorView::make_2d(arena.allocate(c_bytes), tc.M, tc.N, tc.out_f32 ? DType::F32 : DType::BF16);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dW.data, hW.data(), dW.nbytes());
        ctx.copy_sync(dAs.data, hAs.data(), dAs.nbytes());
        ctx.copy_sync(dWs.data, hWs.data(), dWs.nbytes());

        TensorView dBias;
        const TensorView* bp = nullptr;
        if (tc.bias_mode == 1) {
            dBias = TensorView::make_1d(arena.allocate(hBias_bf16.size() * 2), tc.N, DType::BF16);
            ctx.copy_sync(dBias.data, hBias_bf16.data(), dBias.nbytes());
            bp = &dBias;
        } else if (tc.bias_mode == 2) {
            dBias = TensorView::make_1d(arena.allocate(hBias_f32.size() * 4), tc.N, DType::F32);
            ctx.copy_sync(dBias.data, hBias_f32.data(), dBias.nbytes());
            bp = &dBias;
        }

        gemm_w8a8_bf16(ctx, dA, dAs, dW, dWs, dC_e, bp);
        ctx.sync_compute();

        run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
            return detail::append_gemm_w8a8_bf16_l0(ctx, cl, dA, dAs, dW, dWs, dC_l, bp);
        });

        // Exact integer dot + float scale/bias CPU reference
        std::vector<float> ref(static_cast<size_t>(tc.M) * tc.N, 0.0f);
        for (int m = 0; m < tc.M; ++m) {
            for (int n = 0; n < tc.N; ++n) {
                int32_t acc = 0;
                for (int k = 0; k < tc.K; ++k) {
                    acc += static_cast<int32_t>(hA[static_cast<size_t>(m) * tc.K + k]) *
                           static_cast<int32_t>(hW[static_cast<size_t>(n) * tc.K + k]);
                }
                float val = static_cast<float>(acc) * (hWs[n] * hAs[m]);
                if (tc.bias_mode == 1) val += static_cast<float>(hBias_bf16[n]);
                else if (tc.bias_mode == 2) val += hBias_f32[n];
                ref[static_cast<size_t>(m) * tc.N + n] = val;
            }
        }

        int errs_e = 0, errs_l = 0;
        if (tc.out_f32) {
            std::vector<float> hE(ref.size()), hL(ref.size());
            ctx.copy_sync(hE.data(), dC_e.data, c_bytes);
            ctx.copy_sync(hL.data(), dC_l.data, c_bytes);
            for (size_t i = 0; i < ref.size(); ++i) {
                const float tol = 1e-4f + 1e-4f * std::abs(ref[i]);
                if (!(std::abs(hE[i] - ref[i]) <= tol) || std::isnan(hE[i])) ++errs_e;
                if (!(std::abs(hL[i] - ref[i]) <= tol) || std::isnan(hL[i])) ++errs_l;
            }
        } else {
            std::vector<bf16> hE(ref.size()), hL(ref.size());
            ctx.copy_sync(hE.data(), dC_e.data, c_bytes);
            ctx.copy_sync(hL.data(), dC_l.data, c_bytes);
            for (size_t i = 0; i < ref.size(); ++i) {
                const float rval = static_cast<float>(bf16(ref[i]));
                const float ge = static_cast<float>(hE[i]);
                const float gl = static_cast<float>(hL[i]);
                const float tol = 2e-2f + 1.5e-2f * std::abs(rval);
                if (!(std::abs(ge - rval) <= tol) || std::isnan(ge)) ++errs_e;
                if (!(std::abs(gl - rval) <= tol) || std::isnan(gl)) ++errs_l;
            }
        }
        if (errs_e != 0 || errs_l != 0) {
            std::fprintf(stderr, "  W8A8 GEMM FAIL [%s]: eager_errs=%d l0_errs=%d\n",
                         tc.name, errs_e, errs_l);
        }
        check_true(errs_e == 0 && errs_l == 0, "gemm_w8a8_bf16 0 errors");
    }
    std::printf("  [PASS] Test 4 (%zu W8A8 GEMM cases: Eager & L0 0 errors)\n", cases.size());
}

void test_grouped_swiglu_and_n32_gemm(Context& ctx) {
    std::printf("[Test 5] grouped_swiglu_gemm_bf16 + gemv_w8a16 rows=3 + N%%32==0 GRF256 GEMM...\n");
    DeviceArena arena(ctx, 128 * 1024 * 1024);

    // 5a: grouped_swiglu_gemm_bf16 (aligned Qwen4Exp shape M=192, I=640, K=256 + odd I=100, K=70 + trans_b=false)
    struct SwigluCase { const char* name; std::vector<int> counts; int I, K; bool trans_b; };
    const std::vector<SwigluCase> scases = {
        {"q4e_m192_i640_k256_nt", {192, 192, 192, 192}, 640, 256, true},
        {"q4e_m64_i640_k128_nt",  {64, 0, 64, 192},    640, 128, true},
        {"nn_m128_i128_k128",     {128, 64},           128, 128, false},
        {"odd_i100_k70_nt",       {13, 0, 71, 5},      100,  70, true},
        {"odd_i73_k50_nn",        {17, 65},             73,  50, false},
    };
    for (const auto& tc : scases) {
        arena.reset();
        const int E = static_cast<int>(tc.counts.size());
        std::vector<int32_t> hOff(E + 1, 0);
        for (int e = 0; e < E; ++e) hOff[e + 1] = hOff[e] + tc.counts[e];
        const int T = hOff[E];
        std::vector<bf16> hA(static_cast<size_t>(T) * tc.K);
        std::vector<bf16> hW(static_cast<size_t>(E) * 2 * tc.I * tc.K);
        fill_bf16(hA, 3100 + T);
        fill_bf16(hW, 3200 + tc.I);
        auto dA = TensorView::make_2d(arena.allocate(hA.size() * 2), T, tc.K, DType::BF16);
        auto dW = TensorView::make_3d(arena.allocate(hW.size() * 2), E,
                                      tc.trans_b ? 2 * tc.I : tc.K,
                                      tc.trans_b ? tc.K : 2 * tc.I, DType::BF16);
        auto dOff = TensorView::make_1d(arena.allocate(hOff.size() * 4), E + 1, DType::I32);
        auto dOut = TensorView::make_2d(arena.allocate(static_cast<size_t>(T) * tc.I * 2), T, tc.I, DType::BF16);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dW.data, hW.data(), dW.nbytes());
        ctx.copy_sync(dOff.data, hOff.data(), dOff.nbytes());
        grouped_swiglu_gemm_bf16(ctx, dA, dW, dOff, dOut, tc.trans_b);
        ctx.sycl_queue().wait_and_throw();
        std::vector<bf16> hOut(static_cast<size_t>(T) * tc.I);
        ctx.copy_sync(hOut.data(), dOut.data, dOut.nbytes());
        int errs = 0;
        for (int e = 0; e < E; ++e) {
            const bf16* we = hW.data() + static_cast<size_t>(e) * 2 * tc.I * tc.K;
            for (int r = hOff[e]; r < hOff[e + 1]; ++r) {
                for (int c = 0; c < tc.I; ++c) {
                    float g = 0.0f, u = 0.0f;
                    for (int k = 0; k < tc.K; ++k) {
                        const float av = static_cast<float>(hA[static_cast<size_t>(r) * tc.K + k]);
                        const float wg = tc.trans_b
                            ? static_cast<float>(we[static_cast<size_t>(c) * tc.K + k])
                            : static_cast<float>(we[static_cast<size_t>(k) * (2 * tc.I) + c]);
                        const float wu = tc.trans_b
                            ? static_cast<float>(we[static_cast<size_t>(tc.I + c) * tc.K + k])
                            : static_cast<float>(we[static_cast<size_t>(k) * (2 * tc.I) + tc.I + c]);
                        g += av * wg;
                        u += av * wu;
                    }
                    const float ref = (g / (1.0f + std::exp(-g))) * u;
                    const float got = static_cast<float>(hOut[static_cast<size_t>(r) * tc.I + c]);
                    const float tol = 3e-2f + 3e-2f * std::abs(ref);
                    if (!(std::abs(got - ref) <= tol) || std::isnan(got)) ++errs;
                }
            }
        }
        if (errs != 0) std::fprintf(stderr, "  grouped_swiglu FAIL [%s]: errs=%d\n", tc.name, errs);
        check_true(errs == 0, "grouped_swiglu_gemm_bf16 0 errors");
    }

    // 5b: gemv_w8a16_bf16 rows=3 (fast ESIMD + L0)
    {
        arena.reset();
        const int rows = 3, N = 1024, K = 256, gs = 64, ng = K / gs;
        std::vector<float> hWf(static_cast<size_t>(N) * K);
        std::vector<bf16> hX(static_cast<size_t>(rows) * K);
        fill_f32(hWf, 4444, -0.5f, 0.5f);
        fill_bf16(hX, 5555);
        std::vector<int8_t> hWq;
        std::vector<float> hSc;
        quantize_int8_sym_group_host(hWf.data(), N, K, gs, hWq, hSc);
        auto dW = TensorView::make_2d(arena.allocate(hWq.size()), N, K, DType::I8);
        auto dSc = TensorView::make_2d(arena.allocate(hSc.size() * 4), N, ng, DType::F32);
        auto dX = TensorView::make_2d(arena.allocate(hX.size() * 2), rows, K, DType::BF16);
        auto dY = TensorView::make_2d(arena.allocate(static_cast<size_t>(rows) * N * 2), rows, N, DType::BF16);
        ctx.copy_sync(dW.data, hWq.data(), dW.nbytes());
        ctx.copy_sync(dSc.data, hSc.data(), dSc.nbytes());
        ctx.copy_sync(dX.data, hX.data(), dX.nbytes());
        gemv_w8a16_bf16(ctx, dW, dSc, dX, dY, gs);
        ctx.sycl_queue().wait_and_throw();
        std::vector<bf16> hY(static_cast<size_t>(rows) * N);
        ctx.copy_sync(hY.data(), dY.data, dY.nbytes());
        int errs = 0;
        for (int r = 0; r < rows; ++r) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const float w = static_cast<float>(hWq[static_cast<size_t>(n) * K + k]) *
                                    hSc[static_cast<size_t>(n) * ng + k / gs];
                    acc += static_cast<float>(hX[static_cast<size_t>(r) * K + k]) * w;
                }
                const float got = static_cast<float>(hY[static_cast<size_t>(r) * N + n]);
                if (!(std::abs(got - acc) <= 4e-2f + 2.5e-2f * std::abs(acc)) || std::isnan(got)) ++errs;
            }
        }
        check_true(errs == 0, "gemv_w8a16 rows=3 0 errors");
    }

    // 5c: gemm_bf16 N%32==0 && N%128!=0 (Qwen4Exp linear_all_dim style N=352, M=300, K=128)
    {
        arena.reset();
        const int M = 300, N = 352, K = 128;
        std::vector<bf16> hA(static_cast<size_t>(M) * K), hB(static_cast<size_t>(K) * N);
        fill_bf16(hA, 7777);
        fill_bf16(hB, 8888);
        auto dA = TensorView::make_2d(arena.allocate(hA.size() * 2), M, K, DType::BF16);
        auto dB = TensorView::make_2d(arena.allocate(hB.size() * 2), K, N, DType::BF16);
        auto dC = TensorView::make_2d(arena.allocate(static_cast<size_t>(M) * N * 2), M, N, DType::BF16);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dB.data, hB.data(), dB.nbytes());
        gemm_bf16(ctx, dA, dB, dC);
        ctx.sycl_queue().wait_and_throw();
        std::vector<bf16> hC(static_cast<size_t>(M) * N);
        ctx.copy_sync(hC.data(), dC.data, dC.nbytes());
        int errs = 0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<float>(hA[static_cast<size_t>(m) * K + k]) *
                           static_cast<float>(hB[static_cast<size_t>(k) * N + n]);
                }
                const float got = static_cast<float>(hC[static_cast<size_t>(m) * N + n]);
                if (!(std::abs(got - acc) <= 3e-2f + 2.5e-2f * std::abs(acc)) || std::isnan(got)) ++errs;
            }
        }
        check_true(errs == 0, "gemm_bf16 N%32==0 GRF256 0 errors");
    }
    std::printf("  [PASS] Test 5 (grouped_swiglu + w8a16 rows=3 + N%%32==0 GRF256: 0 errors)\n");
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool do_bench = false;
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--bench") do_bench = true;
        }
        Context ctx;
        const auto& info = ctx.device_info();
        std::printf("=========================================================================\n");
        std::printf("  Aurex Module 5 (MoE Grouped GEMM + W8A16/W8A8 Quant) Unit Tests\n");
        std::printf("  Device: %s | EUs=%u\n", info.name.c_str(), info.num_eus);
        std::printf("=========================================================================\n");

        test_grouped_gemm_bf16(ctx);
        test_gemv_w8a16(ctx);
        test_gemm_w8a16(ctx);
        test_gemm_w8a8(ctx);
        test_grouped_swiglu_and_n32_gemm(ctx);

        if (do_bench) {
            constexpr int N = 248320, K = 2560, G = 64, NG = K / G;
            const size_t w_bytes = static_cast<size_t>(N) * K;
            const size_t s_bytes = static_cast<size_t>(N) * NG * sizeof(float);
            DeviceArena bench_arena(ctx, w_bytes + s_bytes + 16 * 1024 * 1024);
            auto dW = TensorView::make_2d(bench_arena.allocate(w_bytes), N, K, DType::I8);
            auto dS = TensorView::make_2d(bench_arena.allocate(s_bytes), N, NG, DType::F32);
            auto dX = TensorView::make_2d(bench_arena.allocate(4 * K * 2), 4, K, DType::BF16);
            auto dY = TensorView::make_2d(bench_arena.allocate(4 * N * 2), 4, N, DType::BF16);
            ctx.sycl_queue().memset(dW.data, 1, w_bytes);
            ctx.sycl_queue().memset(dS.data, 0, s_bytes);
            ctx.sycl_queue().memset(dX.data, 0, 4 * K * 2);
            ctx.sycl_queue().wait_and_throw();
            const double bytes_total = static_cast<double>(w_bytes + s_bytes);
            std::printf("\n=== W8A16 LM Head Bench (N=%d, K=%d, G=%d, %.1f MiB) ===\n",
                        N, K, G, bytes_total / (1024.0 * 1024.0));
            for (int rows : {1, 2, 3, 4}) {
                auto x_v = TensorView::make_2d(dX.data, rows, K, DType::BF16);
                auto y_v = TensorView::make_2d(dY.data, rows, N, DType::BF16);
                for (int i = 0; i < 5; ++i) gemv_w8a16_bf16(ctx, dW, dS, x_v, y_v, G);
                ctx.sycl_queue().wait_and_throw();
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 30; ++i) gemv_w8a16_bf16(ctx, dW, dS, x_v, y_v, G);
                ctx.sycl_queue().wait_and_throw();
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 30.0;
                const double gbps = (bytes_total / 1e9) / (ms / 1e3);
                std::printf("  rows=%d | %.3f ms (%.1f GB/s)\n", rows, ms, gbps);
            }
        }

        std::printf("\n=== Kernel Hardware Diagnostics ===\n");
        ctx.dump_kernel_diagnostics();
        std::printf("\nALL MODULE 5 (MOE-Q8) TESTS PASSED (0 errors)!\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
