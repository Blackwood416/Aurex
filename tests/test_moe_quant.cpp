#include "aurex/aurex.hpp"
#include "test_common.hpp"
#include "aurex/ops_moe_quant.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <numeric>
#include <random>
#include <string>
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
            return l0::append_grouped_gemm_bf16_l0(ctx, cl, dA, dW, dOff, dC_l0, tc.trans_b, bp);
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
    std::printf("[Test 2] W8A16 Grouped GEMV (rows=1..4,8,15,16, I8 sym & U8 asym/def128, gs=32/64/128, F32/BF16 scales, odd, Eager & L0)...\n");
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
        {"wide_i8_r8_gs64_sf32",    8,  512, 512,  64, false, 0, false, false, false},
        {"wide_i8_r15_gs64_sbf16", 15,  512, 512,  64, false, 0, true,  false, false},
        {"wide_i8_r16_gs64_sf32",  16,  512, 512,  64, false, 0, false, false, false},
        {"wide_i8_r16_gs64_sbf16", 16,  512, 512,  64, false, 0, true,  false, false},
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
            return l0::append_gemv_w8a16_bf16_l0(ctx, cl, dW, dSc, dX, dY_l0, tc.gs, zp_ptr, bp);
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
            return l0::append_gemm_w8a16_bf16_l0(ctx, cl, dA, dW, dSc, dC_l, tc.gs, zp_ptr, bp);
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
            return l0::append_gemm_w8a8_bf16_l0(ctx, cl, dA, dAs, dW, dWs, dC_l, bp);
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

void test_hc_decode_esimd(Context& ctx) {
    std::printf("\n[Test 6] ESIMD Hyper-Connection Decode (Norm + DownInject + UpMix, Eager + L0)...\n");
    constexpr int D = 2560;
    constexpr int G = 4;
    constexpr int K = G * D; // 10240
    constexpr int L = 320;
    constexpr float eps = 1e-6f;
    DeviceArena arena(ctx, 64 * 1024 * 1024);

    std::vector<bf16> hWdown(static_cast<size_t>(L) * K);
    std::vector<bf16> hWinj(static_cast<size_t>(G) * K);
    std::vector<bf16> hWup(static_cast<size_t>(K) * L);
    std::vector<float> hNormW(K);
    fill_bf16(hWdown, 6001, -0.08f, 0.08f);
    fill_bf16(hWinj,  6002, -0.08f, 0.08f);
    fill_bf16(hWup,   6003, -0.08f, 0.08f);
    fill_f32(hNormW,  6004, -0.2f, 0.2f);

    auto* dWdown = static_cast<bf16*>(arena.allocate(hWdown.size() * 2));
    auto* dWinj  = static_cast<bf16*>(arena.allocate(hWinj.size() * 2));
    auto* dWup   = static_cast<bf16*>(arena.allocate(hWup.size() * 2));
    auto* dNormW = static_cast<float*>(arena.allocate(hNormW.size() * 4));
    ctx.copy_sync(dWdown, hWdown.data(), hWdown.size() * 2);
    ctx.copy_sync(dWinj,  hWinj.data(),  hWinj.size() * 2);
    ctx.copy_sync(dWup,   hWup.data(),   hWup.size() * 2);
    ctx.copy_sync(dNormW, hNormW.data(), hNormW.size() * 4);

    for (int rows : {1, 2, 4}) {
        std::vector<bf16> hH0(static_cast<size_t>(rows) * K);
        std::vector<bf16> hY(static_cast<size_t>(rows) * D);
        std::vector<float> hInjIn(static_cast<size_t>(rows) * G);
        fill_bf16(hH0,   6100 + rows, -1.0f, 1.0f);
        fill_bf16(hY,    6200 + rows, -1.0f, 1.0f);
        fill_f32(hInjIn, 6300 + rows, 0.1f, 1.9f);

        std::vector<bf16> refH = hH0;
        std::vector<bf16> refN(static_cast<size_t>(rows) * K);
        for (int r = 0; r < rows; ++r) {
            for (int g = 0; g < G; ++g) {
                double sq = 0.0;
                const size_t sb = (static_cast<size_t>(r) * G + g) * D;
                const size_t yb = static_cast<size_t>(r) * D;
                const float iv = hInjIn[static_cast<size_t>(r) * G + g];
                for (int d = 0; d < D; ++d) {
                    const bf16 nh = bf16(static_cast<float>(refH[sb + d]) + iv * static_cast<float>(hY[yb + d]));
                    refH[sb + d] = nh;
                    const float fv = static_cast<float>(nh);
                    sq += static_cast<double>(fv) * fv;
                }
                const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / D) + eps);
                for (int d = 0; d < D; ++d) {
                    const float w = 1.0f + hNormW[static_cast<size_t>(g) * D + d];
                    refN[sb + d] = bf16(static_cast<float>(refH[sb + d]) * inv_rms * w);
                }
            }
        }
        std::vector<bf16> refAct(static_cast<size_t>(rows) * L);
        std::vector<float> refInj(static_cast<size_t>(rows) * G);
        for (int r = 0; r < rows; ++r) {
            for (int l = 0; l < L; ++l) {
                double dot = 0.0;
                for (int k = 0; k < K; ++k)
                    dot += static_cast<double>(static_cast<float>(hWdown[static_cast<size_t>(l) * K + k])) *
                           static_cast<double>(static_cast<float>(refN[static_cast<size_t>(r) * K + k]));
                const float v = static_cast<float>(bf16(static_cast<float>(dot))) * 0.25f;
                const float s = 1.0f / (1.0f + std::exp(-v));
                refAct[static_cast<size_t>(r) * L + l] = bf16(v * s);
            }
            for (int g = 0; g < G; ++g) {
                double dot = 0.0;
                for (int k = 0; k < K; ++k)
                    dot += static_cast<double>(static_cast<float>(hWinj[static_cast<size_t>(g) * K + k])) *
                           static_cast<double>(static_cast<float>(refN[static_cast<size_t>(r) * K + k]));
                const float v = static_cast<float>(bf16(static_cast<float>(dot))) * 0.25f;
                refInj[static_cast<size_t>(r) * G + g] = 2.0f / (1.0f + std::exp(-v));
            }
        }
        std::vector<bf16> refX(static_cast<size_t>(rows) * D);
        for (int r = 0; r < rows; ++r) {
            for (int d = 0; d < D; ++d) {
                float mixed = 0.0f;
                for (int g = 0; g < G; ++g) {
                    const size_t wrow = static_cast<size_t>(g) * D + d;
                    double dot = 0.0;
                    for (int l = 0; l < L; ++l)
                        dot += static_cast<double>(static_cast<float>(hWup[wrow * L + l])) *
                               static_cast<double>(static_cast<float>(refAct[static_cast<size_t>(r) * L + l]));
                    const float u = static_cast<float>(bf16(static_cast<float>(dot)));
                    const float m = static_cast<float>(bf16(1.0f / (1.0f + std::exp(-u))));
                    mixed += m * static_cast<float>(refN[static_cast<size_t>(r) * K + wrow]);
                }
                refX[static_cast<size_t>(r) * D + d] = bf16(mixed * 0.25f);
            }
        }

        auto* dHe   = static_cast<bf16*>(arena.allocate(hH0.size() * 2));
        auto* dHl   = static_cast<bf16*>(arena.allocate(hH0.size() * 2));
        auto* dY    = static_cast<bf16*>(arena.allocate(hY.size() * 2));
        auto* dInjI = static_cast<float*>(arena.allocate(hInjIn.size() * 4));
        auto* dNe   = static_cast<bf16*>(arena.allocate(refN.size() * 2));
        auto* dNl   = static_cast<bf16*>(arena.allocate(refN.size() * 2));
        auto* dActE = static_cast<bf16*>(arena.allocate(refAct.size() * 2));
        auto* dActL = static_cast<bf16*>(arena.allocate(refAct.size() * 2));
        auto* dInjE = static_cast<float*>(arena.allocate(refInj.size() * 4));
        auto* dInjL = static_cast<float*>(arena.allocate(refInj.size() * 4));
        auto* dXe   = static_cast<bf16*>(arena.allocate(refX.size() * 2));
        auto* dXl   = static_cast<bf16*>(arena.allocate(refX.size() * 2));

        ctx.copy_sync(dHe,   hH0.data(),    hH0.size() * 2);
        ctx.copy_sync(dHl,   hH0.data(),    hH0.size() * 2);
        ctx.copy_sync(dY,    hY.data(),     hY.size() * 2);
        ctx.copy_sync(dInjI, hInjIn.data(), hInjIn.size() * 4);

        hc_inject_add_grouped_rms_norm_bf16(ctx, dHe, dY, dInjI, dNormW, dNe, eps, rows, G, D, true);
        hc_decode_down_inject_bf16(ctx, dNe, dWdown, dWinj, dActE, dInjE, L, D, G, rows);
        hc_decode_up_mix_bf16(ctx, dActE, dWup, dNe, dXe, L, D, G, rows);
        ctx.sync_compute();

        run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
            l0::append_hc_inject_add_grouped_rms_norm_bf16_l0(ctx, cl, dHl, dY, dInjI, dNormW, dNl, eps, rows, G, D, true);
            ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "hc b1");
            l0::append_hc_decode_down_inject_bf16_l0(ctx, cl, dNl, dWdown, dWinj, dActL, dInjL, L, D, G, rows);
            ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "hc b2");
            return l0::append_hc_decode_up_mix_bf16_l0(ctx, cl, dActL, dWup, dNl, dXl, L, D, G, rows);
        });

        std::vector<bf16> outXe(refX.size()), outXl(refX.size());
        std::vector<float> outIe(refInj.size()), outIl(refInj.size());
        ctx.copy_sync(outXe.data(), dXe, outXe.size() * 2);
        ctx.copy_sync(outXl.data(), dXl, outXl.size() * 2);
        ctx.copy_sync(outIe.data(), dInjE, outIe.size() * 4);
        ctx.copy_sync(outIl.data(), dInjL, outIl.size() * 4);

        int errs = 0;
        for (size_t i = 0; i < refX.size(); ++i) {
            const float rf = static_cast<float>(refX[i]);
            const float ef = static_cast<float>(outXe[i]);
            const float lf = static_cast<float>(outXl[i]);
            const float tol = 0.02f + 0.02f * std::abs(rf);
            if (!(std::abs(ef - rf) <= tol) || !(std::abs(lf - rf) <= tol) || std::isnan(ef) || std::isnan(lf)) ++errs;
        }
        for (size_t i = 0; i < refInj.size(); ++i) {
            const float tol = 5e-3f;
            if (!(std::abs(outIe[i] - refInj[i]) <= tol) || !(std::abs(outIl[i] - refInj[i]) <= tol)) ++errs;
        }
        std::printf("  hc_decode rows=%d | errs=%d\n", rows, errs);
        check_true(errs == 0, "ESIMD HC decode mismatch");
    }
    std::printf("  [PASS] ESIMD Hyper-Connection Decode (rows=1,2,4, Eager + L0, 0 errors)\n");
}

void test_hc_w8a16_ple_nf4_quant(Context& ctx) {
    std::printf("\n[Test 6b] ESIMD HC W8A16 (DownInject + UpMix) + PLE L0 + BroadcastAdd + NF4 Quant...\n");
    DeviceArena arena(ctx, 64 * 1024 * 1024);

    // 1. HC W8A16 (D=2048, L=256 & D=2560, L=320; BF16 & F32 scales; rows=1,2,4; Eager + L0)
    for (int cfg_idx = 0; cfg_idx < 2; ++cfg_idx) {
        arena.rewind(0);
        const int D = (cfg_idx == 0) ? 2048 : 2560;
        const int G = 4;
        const int K = G * D;
        const int L = (cfg_idx == 0) ? 256 : 320;
        const bool bf16_sc = (cfg_idx == 0);
        const DType sc_dt = bf16_sc ? DType::BF16 : DType::F32;

        std::vector<float> hWdF(static_cast<size_t>(L) * K), hWuF(static_cast<size_t>(K) * L);
        std::vector<bf16> hWinj(static_cast<size_t>(G) * K);
        fill_f32(hWdF, 6501 + cfg_idx, -0.08f, 0.08f);
        fill_f32(hWuF, 6502 + cfg_idx, -0.08f, 0.08f);
        fill_bf16(hWinj, 6503 + cfg_idx, -0.08f, 0.08f);

        std::vector<int8_t> hWdQ, hWuQ;
        std::vector<float> hSdF, hSuF;
        quantize_int8_sym_group_host(hWdF.data(), L, K, 64, hWdQ, hSdF);
        quantize_int8_sym_group_host(hWuF.data(), K, L, 64, hWuQ, hSuF);

        std::vector<bf16> hSdB(hSdF.size()), hSuB(hSuF.size());
        for (size_t i = 0; i < hSdF.size(); ++i) hSdB[i] = bf16(hSdF[i]);
        for (size_t i = 0; i < hSuF.size(); ++i) hSuB[i] = bf16(hSuF[i]);

        auto* dWdQ = static_cast<int8_t*>(arena.allocate(hWdQ.size()));
        auto* dWuQ = static_cast<int8_t*>(arena.allocate(hWuQ.size()));
        auto* dWinj = static_cast<bf16*>(arena.allocate(hWinj.size() * 2));
        void* dSd = arena.allocate(bf16_sc ? hSdB.size() * 2 : hSdF.size() * 4);
        void* dSu = arena.allocate(bf16_sc ? hSuB.size() * 2 : hSuF.size() * 4);
        ctx.copy_sync(dWdQ, hWdQ.data(), hWdQ.size());
        ctx.copy_sync(dWuQ, hWuQ.data(), hWuQ.size());
        ctx.copy_sync(dWinj, hWinj.data(), hWinj.size() * 2);
        if (bf16_sc) {
            ctx.copy_sync(dSd, hSdB.data(), hSdB.size() * 2);
            ctx.copy_sync(dSu, hSuB.data(), hSuB.size() * 2);
        } else {
            ctx.copy_sync(dSd, hSdF.data(), hSdF.size() * 4);
            ctx.copy_sync(dSu, hSuF.data(), hSuF.size() * 4);
        }

        // Dequantized reference weights matching exact scale dtype.
        std::vector<bf16> hWdRef(hWdF.size()), hWuRef(hWuF.size());
        for (int r = 0; r < L; ++r) {
            for (int k = 0; k < K; ++k) {
                const size_t si = static_cast<size_t>(r) * (K / 64) + (k / 64);
                const float sc = bf16_sc ? static_cast<float>(hSdB[si]) : hSdF[si];
                hWdRef[static_cast<size_t>(r) * K + k] = bf16(static_cast<float>(hWdQ[static_cast<size_t>(r) * K + k]) * sc);
            }
        }
        for (int r = 0; r < K; ++r) {
            for (int k = 0; k < L; ++k) {
                const size_t si = static_cast<size_t>(r) * (L / 64) + (k / 64);
                const float sc = bf16_sc ? static_cast<float>(hSuB[si]) : hSuF[si];
                hWuRef[static_cast<size_t>(r) * L + k] = bf16(static_cast<float>(hWuQ[static_cast<size_t>(r) * L + k]) * sc);
            }
        }
        auto* dWdRef = static_cast<bf16*>(arena.allocate(hWdRef.size() * 2));
        auto* dWuRef = static_cast<bf16*>(arena.allocate(hWuRef.size() * 2));
        ctx.copy_sync(dWdRef, hWdRef.data(), hWdRef.size() * 2);
        ctx.copy_sync(dWuRef, hWuRef.data(), hWuRef.size() * 2);

        for (int rows : {1, 2, 4}) {
            std::vector<bf16> hN(static_cast<size_t>(rows) * K);
            fill_bf16(hN, 6600 + cfg_idx * 10 + rows, -1.0f, 1.0f);
            auto* dN = static_cast<bf16*>(arena.allocate(hN.size() * 2));
            auto* dActR = static_cast<bf16*>(arena.allocate(static_cast<size_t>(rows) * L * 2));
            auto* dActE = static_cast<bf16*>(arena.allocate(static_cast<size_t>(rows) * L * 2));
            auto* dActL = static_cast<bf16*>(arena.allocate(static_cast<size_t>(rows) * L * 2));
            auto* dInjR = static_cast<float*>(arena.allocate(static_cast<size_t>(rows) * G * 4));
            auto* dInjE = static_cast<float*>(arena.allocate(static_cast<size_t>(rows) * G * 4));
            auto* dInjL = static_cast<float*>(arena.allocate(static_cast<size_t>(rows) * G * 4));
            auto* dXR = static_cast<bf16*>(arena.allocate(static_cast<size_t>(rows) * D * 2));
            auto* dXE = static_cast<bf16*>(arena.allocate(static_cast<size_t>(rows) * D * 2));
            auto* dXL = static_cast<bf16*>(arena.allocate(static_cast<size_t>(rows) * D * 2));
            ctx.copy_sync(dN, hN.data(), hN.size() * 2);

            hc_decode_down_inject_bf16(ctx, dN, dWdRef, dWinj, dActR, dInjR, L, D, G, rows);
            hc_decode_up_mix_bf16(ctx, dActR, dWuRef, dN, dXR, L, D, G, rows);
            hc_decode_down_inject_w8a16_bf16(ctx, dN, dWdQ, dSd, sc_dt, dWinj, dActE, dInjE, L, D, G, rows);
            hc_decode_up_mix_w8a16_bf16(ctx, dActE, dWuQ, dSu, sc_dt, dN, dXE, L, D, G, rows);
            ctx.sync_compute();

            run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                l0::append_hc_decode_down_inject_w8a16_bf16_l0(
                    ctx, cl, dN, dWdQ, dSd, sc_dt, dWinj, dActL, dInjL, L, D, G, rows);
                ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "hc_w8 b");
                return l0::append_hc_decode_up_mix_w8a16_bf16_l0(
                    ctx, cl, dActL, dWuQ, dSu, sc_dt, dN, dXL, L, D, G, rows);
            });

            std::vector<bf16> outXR(static_cast<size_t>(rows) * D), outXE(outXR.size()), outXL(outXR.size());
            std::vector<float> outIR(static_cast<size_t>(rows) * G), outIE(outIR.size()), outIL(outIR.size());
            ctx.copy_sync(outXR.data(), dXR, outXR.size() * 2);
            ctx.copy_sync(outXE.data(), dXE, outXE.size() * 2);
            ctx.copy_sync(outXL.data(), dXL, outXL.size() * 2);
            ctx.copy_sync(outIR.data(), dInjR, outIR.size() * 4);
            ctx.copy_sync(outIE.data(), dInjE, outIE.size() * 4);
            ctx.copy_sync(outIL.data(), dInjL, outIL.size() * 4);

            int errs = 0;
            for (size_t i = 0; i < outXR.size(); ++i) {
                const float rf = static_cast<float>(outXR[i]);
                const float ef = static_cast<float>(outXE[i]);
                const float lf = static_cast<float>(outXL[i]);
                const float tol = 0.025f + 0.025f * std::abs(rf);
                if (!(std::abs(ef - rf) <= tol) || !(std::abs(lf - rf) <= tol) ||
                    !(std::abs(ef - lf) <= 1e-4f) || std::isnan(ef)) ++errs;
            }
            for (size_t i = 0; i < outIR.size(); ++i) {
                if (!(std::abs(outIE[i] - outIR[i]) <= 2e-3f) ||
                    !(std::abs(outIL[i] - outIR[i]) <= 2e-3f)) ++errs;
            }
            check_true(errs == 0, "HC W8A16 mismatch");
        }
    }

    // 2. PLE GateValue + DilatedConvSiluAdd + HcInjectAdd1D + BroadcastAddRows (Eager + L0)
    {
        arena.rewind(0);
        constexpr int H = 2048, G = 4, C = H * G;
        for (int rows : {1, 2, 4}) {
            std::vector<bf16> hK(static_cast<size_t>(rows) * C), hQ(static_cast<size_t>(rows) * C),
                              hV(static_cast<size_t>(rows) * H), hGvNorm(static_cast<size_t>(rows) * C),
                              hConvW(static_cast<size_t>(C) * 4), hRes0(static_cast<size_t>(rows) * C),
                              hY(static_cast<size_t>(rows) * H);
            std::vector<float> hState0(9u * C), hInj(static_cast<size_t>(rows) * G);
            fill_bf16(hK, 6701 + rows, -0.5f, 0.5f);
            fill_bf16(hQ, 6702 + rows, -0.5f, 0.5f);
            fill_bf16(hV, 6703 + rows, -0.5f, 0.5f);
            fill_bf16(hGvNorm, 6704 + rows, -0.5f, 0.5f);
            fill_bf16(hConvW, 6705 + rows, -0.3f, 0.3f);
            fill_bf16(hRes0, 6706 + rows, -0.5f, 0.5f);
            fill_bf16(hY, 6707 + rows, -0.5f, 0.5f);
            fill_f32(hState0, 6708 + rows, -0.5f, 0.5f);
            fill_f32(hInj, 6709 + rows, 0.2f, 1.5f);
            const int init_head = 7;

            // CPU Reference
            std::vector<bf16> refGV(hK.size());
            for (int r = 0; r < rows; ++r) {
                for (int s = 0; s < G; ++s) {
                    const size_t base = (static_cast<size_t>(r) * G + s) * H;
                    double dot = 0.0;
                    for (int d = 0; d < H; ++d) dot += double(float(hK[base + d])) * double(float(hQ[base + d]));
                    const float g_raw = float(dot) / std::sqrt(float(H));
                    const float g = (g_raw >= 0.0f ? 1.0f : -1.0f) * std::sqrt(std::max(std::abs(g_raw), 1e-6f));
                    const float gate = 1.0f / (1.0f + std::exp(-g));
                    for (int d = 0; d < H; ++d)
                        refGV[base + d] = bf16(gate * float(hV[static_cast<size_t>(r) * H + d]));
                }
            }
            std::vector<bf16> refRes = hRes0;
            for (int r = 0; r < rows; ++r)
                for (int g = 0; g < G; ++g)
                    for (int d = 0; d < H; ++d)
                        refRes[(static_cast<size_t>(r) * G + g) * H + d] = bf16(
                            float(refRes[(static_cast<size_t>(r) * G + g) * H + d]) +
                            hInj[static_cast<size_t>(r) * G + g] * float(hY[static_cast<size_t>(r) * H + d]));
            std::vector<float> refState = hState0;
            for (int c = 0; c < C; ++c) {
                auto hist = [&](int t, int tap) {
                    const int prior = t - (3 - tap) * 3;
                    if (prior >= 0) return float(hGvNorm[static_cast<size_t>(prior) * C + c]);
                    return hState0[static_cast<size_t>((init_head + prior + 36) % 9) * C + c];
                };
                for (int t = 0; t < rows; ++t) {
                    const size_t off = static_cast<size_t>(t) * C + c;
                    const float cv = hist(t, 0) * float(hConvW[size_t(c) * 4 + 0]) +
                                     hist(t, 1) * float(hConvW[size_t(c) * 4 + 1]) +
                                     hist(t, 2) * float(hConvW[size_t(c) * 4 + 2]) +
                                     float(hGvNorm[off]) * float(hConvW[size_t(c) * 4 + 3]);
                    const float sv = cv / (1.0f + std::exp(-cv));
                    const bf16 pe = bf16(float(refGV[off]) + sv);
                    refRes[off] = bf16(float(refRes[off]) + float(pe));
                }
                for (int t = 0; t < rows; ++t) {
                    refState[static_cast<size_t>((init_head + t) % 9) * C + c] =
                        float(hGvNorm[static_cast<size_t>(t) * C + c]);
                }
            }

            auto* dK = static_cast<bf16*>(arena.allocate(hK.size() * 2));
            auto* dQ = static_cast<bf16*>(arena.allocate(hQ.size() * 2));
            auto* dV = static_cast<bf16*>(arena.allocate(hV.size() * 2));
            auto* dGV = static_cast<bf16*>(arena.allocate(hK.size() * 2));
            auto* dGvN = static_cast<bf16*>(arena.allocate(hGvNorm.size() * 2));
            auto* dCW = static_cast<bf16*>(arena.allocate(hConvW.size() * 2));
            auto* dRes = static_cast<bf16*>(arena.allocate(hRes0.size() * 2));
            auto* dY = static_cast<bf16*>(arena.allocate(hY.size() * 2));
            auto* dInj = static_cast<float*>(arena.allocate(hInj.size() * 4));
            auto* dSt = static_cast<float*>(arena.allocate(hState0.size() * 4));
            auto* dHead = static_cast<int*>(arena.allocate(16));
            ctx.copy_sync(dK, hK.data(), hK.size() * 2);
            ctx.copy_sync(dQ, hQ.data(), hQ.size() * 2);
            ctx.copy_sync(dV, hV.data(), hV.size() * 2);
            ctx.copy_sync(dGvN, hGvNorm.data(), hGvNorm.size() * 2);
            ctx.copy_sync(dCW, hConvW.data(), hConvW.size() * 2);
            ctx.copy_sync(dRes, hRes0.data(), hRes0.size() * 2);
            ctx.copy_sync(dY, hY.data(), hY.size() * 2);
            ctx.copy_sync(dInj, hInj.data(), hInj.size() * 4);
            ctx.copy_sync(dSt, hState0.data(), hState0.size() * 4);
            ctx.copy_sync(dHead, &init_head, sizeof(int));

            run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                l0::append_hc_inject_add_bf16_l0(ctx, cl, dRes, dY, dInj, DType::F32, rows, H, G);
                ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "ple b0");
                l0::append_ple_gate_value_bf16_l0(ctx, cl, dK, dQ, dV, dGV, rows, G, H);
                ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "ple b1");
                return l0::append_ple_dilated_conv_silu_add_bf16_l0(
                    ctx, cl, dGvN, dGV, dSt, 0, dHead, dCW, nullptr, dRes, rows, C);
            });

            std::vector<bf16> outRes(refRes.size());
            std::vector<float> outSt(refState.size());
            ctx.copy_sync(outRes.data(), dRes, outRes.size() * 2);
            ctx.copy_sync(outSt.data(), dSt, outSt.size() * 4);
            int errs = 0;
            for (size_t i = 0; i < refRes.size(); ++i) {
                if (!(std::abs(float(outRes[i]) - float(refRes[i])) <= 0.02f + 0.02f * std::abs(float(refRes[i])))) ++errs;
            }
            for (size_t i = 0; i < refState.size(); ++i) {
                if (!(std::abs(outSt[i] - refState[i]) <= 1e-4f)) ++errs;
            }
            check_true(errs == 0, "PLE L0 mismatch");
        }

        // BroadcastAddRows L0 test
        std::vector<bf16> hDst(C), hSrc(H);
        fill_bf16(hDst, 6801, -1.0f, 1.0f);
        fill_bf16(hSrc, 6802, -1.0f, 1.0f);
        auto* dDst = static_cast<bf16*>(arena.allocate(C * 2));
        auto* dSrc = static_cast<bf16*>(arena.allocate(H * 2));
        ctx.copy_sync(dDst, hDst.data(), C * 2);
        ctx.copy_sync(dSrc, hSrc.data(), H * 2);
        run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
            return l0::append_broadcast_add_rows_bf16_l0(ctx, cl, dDst, dSrc, G, H);
        });
        std::vector<bf16> outDst(C);
        ctx.copy_sync(outDst.data(), dDst, C * 2);
        int berrs = 0;
        for (int i = 0; i < C; ++i) {
            const bf16 exp = bf16(float(hDst[i]) + float(hSrc[i % H]));
            if (outDst[i] != exp) ++berrs;
        }
        check_true(berrs == 0, "BroadcastAddRows L0 mismatch");
    }

    // 3. quantize_bf16_to_nf4_64 + gemv_nf4_bf16 round-trip check
    {
        arena.rewind(0);
        constexpr int N = 256, K = 2048;
        std::vector<bf16> hW(static_cast<size_t>(N) * K), hX(K);
        fill_bf16(hW, 6901, -0.5f, 0.5f);
        fill_bf16(hX, 6902, -0.5f, 0.5f);
        auto* dW = static_cast<bf16*>(arena.allocate(hW.size() * 2));
        auto* dP = static_cast<uint8_t*>(arena.allocate(static_cast<size_t>(N) * (K / 2)));
        auto* dA = static_cast<bf16*>(arena.allocate(static_cast<size_t>(N) * (K / 64) * 2));
        auto* dX = static_cast<bf16*>(arena.allocate(K * 2));
        auto* dY = static_cast<bf16*>(arena.allocate(N * 2));
        ctx.copy_sync(dW, hW.data(), hW.size() * 2);
        ctx.copy_sync(dX, hX.data(), K * 2);
        quantize_bf16_to_nf4_64(ctx, dW, dP, dA, DType::BF16, N, K);
        gemv_nf4_bf16(ctx,
            TensorView::make_2d(dP, N, K / 2, DType::U8),
            TensorView::make_2d(dA, N, K / 64, DType::BF16),
            TensorView::make_1d(dX, K, DType::BF16),
            TensorView::make_1d(dY, N, DType::BF16), 64, nullptr);
        ctx.sync_compute();
        std::vector<uint8_t> outP(static_cast<size_t>(N) * (K / 2));
        std::vector<bf16> outA(static_cast<size_t>(N) * (K / 64));
        std::vector<bf16> outY(N);
        ctx.copy_sync(outP.data(), dP, outP.size());
        ctx.copy_sync(outA.data(), dA, outA.size() * 2);
        ctx.copy_sync(outY.data(), dY, N * 2);
        int q_errs = 0;
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int blk = 0; blk < K / 64; ++blk) {
                const size_t bidx = static_cast<size_t>(n) * (K / 64) + blk;
                const float sc = static_cast<float>(outA[bidx]);
                for (int i = 0; i < 64; i += 2) {
                    const uint8_t byte_v = outP[bidx * 32 + i / 2];
                    const float w0 = kDefaultNf4QuantMap[(byte_v >> 4) & 0xF] * sc;
                    const float w1 = kDefaultNf4QuantMap[byte_v & 0xF] * sc;
                    acc += double(w0) * double(float(hX[blk * 64 + i])) +
                           double(w1) * double(float(hX[blk * 64 + i + 1]));
                }
            }
            const float got = static_cast<float>(outY[n]);
            const float tol = 0.03f + 0.03f * std::abs(float(acc));
            if (!(std::abs(got - float(acc)) <= tol) || std::isnan(got)) ++q_errs;
        }
        std::printf("  quantize_bf16_to_nf4_64 + gemv_nf4_bf16 dequant_match_errs=%d\n", q_errs);
        check_true(q_errs == 0, "NF4 quantize + gemv_nf4_bf16 mismatch");
    }

    // 4. Unaligned M gemm_w8a16_bf16 split check (M=300, N=256, K=512)
    {
        arena.rewind(0);
        constexpr int M = 300, N = 256, K = 512;
        std::vector<bf16> hA(static_cast<size_t>(M) * K);
        std::vector<float> hWf(static_cast<size_t>(N) * K);
        fill_bf16(hA, 6951, -0.5f, 0.5f);
        fill_f32(hWf, 6952, -0.5f, 0.5f);
        std::vector<int8_t> hWq;
        std::vector<float> hSf;
        quantize_int8_sym_group_host(hWf.data(), N, K, 64, hWq, hSf);
        std::vector<bf16> hSb(hSf.size());
        for (size_t i = 0; i < hSf.size(); ++i) hSb[i] = bf16(hSf[i]);
        auto* dA = static_cast<bf16*>(arena.allocate(hA.size() * 2));
        auto* dWq = static_cast<int8_t*>(arena.allocate(hWq.size()));
        auto* dSb = static_cast<bf16*>(arena.allocate(hSb.size() * 2));
        auto* dC = static_cast<bf16*>(arena.allocate(static_cast<size_t>(M) * N * 2));
        ctx.copy_sync(dA, hA.data(), hA.size() * 2);
        ctx.copy_sync(dWq, hWq.data(), hWq.size());
        ctx.copy_sync(dSb, hSb.data(), hSb.size() * 2);
        gemm_w8a16_bf16(ctx,
            TensorView::make_2d(dA, M, K, DType::BF16),
            TensorView::make_2d(dWq, N, K, DType::I8),
            TensorView::make_2d(dSb, N, K / 64, DType::BF16),
            TensorView::make_2d(dC, M, N, DType::BF16), 64);
        ctx.sync_compute();
        std::vector<bf16> outC(static_cast<size_t>(M) * N);
        ctx.copy_sync(outC.data(), dC, outC.size() * 2);
        int errs = 0;
        for (int m : {0, 127, 128, 255, 256, 299}) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    const float sc = static_cast<float>(hSb[size_t(n) * (K / 64) + (k / 64)]);
                    acc += double(float(hA[size_t(m) * K + k])) * double(float(hWq[size_t(n) * K + k]) * sc);
                }
                const float got = static_cast<float>(outC[size_t(m) * N + n]);
                if (!(std::abs(got - float(acc)) <= 0.05f + 0.03f * std::abs(float(acc))) || std::isnan(got)) ++errs;
            }
        }
        check_true(errs == 0, "unaligned M gemm_w8a16_bf16 mismatch");
    }

    // 5. Zero-Barrier Single-Thread ESIMD Router Softmax TopK256 Verification (rows=1 & 2, incl. tie-break)
    {
        arena.rewind(0);
        constexpr int E = 256, topK = 8;
        std::vector<bf16> hSc(2 * E);
        fill_bf16(hSc, 6701, -4.0f, 4.0f);
        // Inject exact tie at max value on row 0 (indices 17 and 149) to verify lower-index tie-break!
        hSc[17] = bf16(5.0f);
        hSc[149] = bf16(5.0f);
        // Full tie must still yield eight distinct IDs in the device mirror.
        std::fill(hSc.begin() + E, hSc.end(), bf16(1.f));
        auto* dSc = static_cast<bf16*>(arena.allocate(2 * E * 2));
        auto* dIdsE = static_cast<int*>(arena.allocate(2 * topK * 4));
        auto* dIdsL = static_cast<int*>(arena.allocate(2 * topK * 4));
        auto* dWE = static_cast<float*>(arena.allocate(2 * topK * 4));
        auto* dWL = static_cast<float*>(arena.allocate(2 * topK * 4));
        ctx.copy_sync(dSc, hSc.data(), 2 * E * 2);

        router_softmax_topk256_bf16(ctx, dSc, dIdsE, dWE, 2, topK, true);
        ctx.sync_compute();
        auto* mirror = static_cast<int*>(arena.allocate(2 * topK * sizeof(int)));
        run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
            return l0::append_router_softmax_topk256_bf16_l0(ctx, cl, dSc, dIdsL, dWL, 2, topK, true, mirror);
        });

        std::vector<int> outIdsE(2 * topK), outIdsL(2 * topK);
        std::vector<float> outWE(2 * topK), outWL(2 * topK);
        ctx.copy_sync(outIdsE.data(), dIdsE, 2 * topK * 4);
        ctx.copy_sync(outIdsL.data(), dIdsL, 2 * topK * 4);
        std::vector<int> gpuIds(2 * topK);
        ctx.copy_sync(gpuIds.data(), mirror, gpuIds.size() * sizeof(int));
        check_true(gpuIds == outIdsL, "topk256 device mirror");
        for (int k = 0; k < topK; ++k)
            check_true(gpuIds[topK + k] == k, "Pair requires unique IDs even on a fully tied row");
        ctx.copy_sync(outWE.data(), dWE, 2 * topK * 4);
        ctx.copy_sync(outWL.data(), dWL, 2 * topK * 4);

        int errs = 0;
        for (int r = 0; r < 2; ++r) {
            std::vector<float> probs(E);
            float mx = -1e38f;
            for (int e = 0; e < E; ++e) mx = std::max(mx, float(hSc[r * E + e]));
            float se = 0.0f;
            for (int e = 0; e < E; ++e) { probs[e] = std::exp(float(hSc[r * E + e]) - mx); se += probs[e]; }
            for (int e = 0; e < E; ++e) probs[e] /= se;
            std::vector<int> perm(E);
            for (int e = 0; e < E; ++e) perm[e] = e;
            std::stable_sort(perm.begin(), perm.end(), [&](int a, int b) { return probs[a] > probs[b]; });
            float tsum = 0.0f;
            for (int k = 0; k < topK; ++k) tsum += probs[perm[k]];
            for (int k = 0; k < topK; ++k) {
                const int idx = r * topK + k;
                if (outIdsE[idx] != perm[k] || outIdsL[idx] != perm[k]) ++errs;
                const float rw = probs[perm[k]] / tsum;
                if (std::abs(outWE[idx] - rw) > 1e-4f || std::abs(outWL[idx] - rw) > 1e-4f) ++errs;
            }
        }
        check_true(outIdsE[0] == 17 && outIdsE[1] == 149, "router_topk256 tie-break mismatch");
        check_true(errs == 0, "router_softmax_topk256_bf16 mismatch");
    }

    std::printf("  [PASS] ESIMD HC W8A16 + PLE L0 + BroadcastAdd + NF4 Quant + RouterTopK256 (0 errors)\n");
}

void test_moe_nested256_esimd(Context& ctx) {
    std::printf("\n[Test 7] ESIMD Nested256 NF4 Grouped MoE Decode (GateUpSwiGLU + DownToRankF32, Eager + L0)...\n");
    constexpr int H = 2560;
    constexpr int I = 640;
    constexpr int topK = 10;
    constexpr int numE = 4;
    DeviceArena arena(ctx, 48 * 1024 * 1024);

    std::vector<float> hNestedQmap(256);
    for (int i = 0; i < 256; ++i) hNestedQmap[i] = -1.0f + (2.0f * i) / 255.0f;
    auto* dNestedQmap = static_cast<float*>(arena.allocate(256 * 4));
    ctx.copy_sync(dNestedQmap, hNestedQmap.data(), 256 * 4);

    std::mt19937 rng(7001);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> f_dist(0.01f, 0.25f);

    std::vector<bf16> hX(H);
    fill_bf16(hX, 7002, -0.5f, 0.5f);
    auto* dX = static_cast<bf16*>(arena.allocate(H * 2));
    ctx.copy_sync(dX, hX.data(), H * 2);

    const size_t gu_packed_bytes = static_cast<size_t>(2 * I) * (H / 2);
    const size_t gu_blocks = static_cast<size_t>(2 * I) * (H / 64);
    const size_t gu_nblocks = (gu_blocks + 255) / 256;
    const size_t dn_packed_bytes = static_cast<size_t>(H) * (I / 2);
    const size_t dn_blocks = static_cast<size_t>(H) * (I / 64);
    const size_t dn_nblocks = (dn_blocks + 255) / 256;

    std::vector<std::vector<uint8_t>> gu_p(numE), dn_p(numE), gu_c(numE), dn_c(numE);
    std::vector<std::vector<float>> gu_na(numE), dn_na(numE);
    std::vector<float> gu_off(numE), dn_off(numE);
    std::vector<MoeNf4NestedSlotDesc> hSlots(numE);

    for (int e = 0; e < numE; ++e) {
        gu_p[e].resize(gu_packed_bytes);
        dn_p[e].resize(dn_packed_bytes);
        gu_c[e].resize(gu_blocks);
        dn_c[e].resize(dn_blocks);
        gu_na[e].resize(gu_nblocks);
        dn_na[e].resize(dn_nblocks);
        for (auto& b : gu_p[e]) b = static_cast<uint8_t>(byte_dist(rng));
        for (auto& b : dn_p[e]) b = static_cast<uint8_t>(byte_dist(rng));
        for (auto& b : gu_c[e]) b = static_cast<uint8_t>(byte_dist(rng));
        for (auto& b : dn_c[e]) b = static_cast<uint8_t>(byte_dist(rng));
        for (auto& v : gu_na[e]) v = f_dist(rng);
        for (auto& v : dn_na[e]) v = f_dist(rng);
        gu_off[e] = 0.05f + 0.01f * e;
        dn_off[e] = 0.04f + 0.01f * e;

        auto* d_gu_p  = static_cast<uint8_t*>(arena.allocate(gu_packed_bytes));
        auto* d_dn_p  = static_cast<uint8_t*>(arena.allocate(dn_packed_bytes));
        auto* d_gu_c  = static_cast<uint8_t*>(arena.allocate(gu_blocks));
        auto* d_dn_c  = static_cast<uint8_t*>(arena.allocate(dn_blocks));
        auto* d_gu_na = static_cast<float*>(arena.allocate(gu_nblocks * 4));
        auto* d_dn_na = static_cast<float*>(arena.allocate(dn_nblocks * 4));
        ctx.copy_sync(d_gu_p,  gu_p[e].data(),  gu_packed_bytes);
        ctx.copy_sync(d_dn_p,  dn_p[e].data(),  dn_packed_bytes);
        ctx.copy_sync(d_gu_c,  gu_c[e].data(),  gu_blocks);
        ctx.copy_sync(d_dn_c,  dn_c[e].data(),  dn_blocks);
        ctx.copy_sync(d_gu_na, gu_na[e].data(), gu_nblocks * 4);
        ctx.copy_sync(d_dn_na, dn_na[e].data(), dn_nblocks * 4);

        hSlots[e].gate_up_packed = d_gu_p;
        hSlots[e].down_packed = d_dn_p;
        hSlots[e].gate_up_nested = {d_gu_c, d_gu_na, dNestedQmap, gu_off[e], 256};
        hSlots[e].down_nested    = {d_dn_c, d_dn_na, dNestedQmap, dn_off[e], 256};
    }

    auto* dSlots = static_cast<MoeNf4NestedSlotDesc*>(arena.allocate(sizeof(MoeNf4NestedSlotDesc) * numE));
    ctx.copy_sync(dSlots, hSlots.data(), sizeof(MoeNf4NestedSlotDesc) * numE);
    const std::vector<int> hRanks = {1, 3, 6, 9};
    auto* dRanks = static_cast<int*>(arena.allocate(sizeof(int) * numE));
    ctx.copy_sync(dRanks, hRanks.data(), sizeof(int) * numE);

    auto* dHe    = static_cast<bf16*>(arena.allocate(static_cast<size_t>(numE) * I * 2));
    auto* dHl    = static_cast<bf16*>(arena.allocate(static_cast<size_t>(numE) * I * 2));
    auto* dDownE = static_cast<float*>(arena.allocate(static_cast<size_t>(topK) * H * 4));
    auto* dDownL = static_cast<float*>(arena.allocate(static_cast<size_t>(topK) * H * 4));
    ctx.sycl_queue().memset(dDownE, 0, static_cast<size_t>(topK) * H * 4);
    ctx.sycl_queue().memset(dDownL, 0, static_cast<size_t>(topK) * H * 4);
    ctx.sync_compute();

    for (int activeN : {2, 4}) {
        moe_nf4_nested256_gate_up_swiglu_bf16(ctx, dSlots, nullptr, nullptr, dNestedQmap, dX, dHe, activeN, H, I);
        moe_nf4_nested256_down_to_rank_f32(ctx, dSlots, nullptr, dRanks, nullptr, dNestedQmap, dHe, dDownE, activeN, topK, I, H);
        ctx.sync_compute();

        run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
            l0::append_moe_nf4_nested256_gate_up_swiglu_bf16_l0(
                ctx, cl, dSlots, nullptr, nullptr, dNestedQmap, dX, dHl, activeN, H, I);
            ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "moe b1");
            return l0::append_moe_nf4_nested256_down_to_rank_f32_l0(
                ctx, cl, dSlots, nullptr, dRanks, nullptr, dNestedQmap, dHl, dDownL, activeN, topK, I, H);
        });

        std::vector<bf16> refH(static_cast<size_t>(activeN) * I);
        std::vector<float> refDown(static_cast<size_t>(topK) * H, 0.0f);
        auto get_sc = [&](const std::vector<uint8_t>& codes, const std::vector<float>& na, float off, size_t idx) {
            return std::fma(std::fma(hNestedQmap[codes[idx]], na[idx >> 8], 0.0f), 1.0f, off);
        };
        for (int e = 0; e < activeN; ++e) {
            for (int r = 0; r < I; ++r) {
                double gsum = 0.0, usum = 0.0;
                for (int k = 0; k < H; k += 2) {
                    const uint8_t gb = gu_p[e][static_cast<size_t>(r) * (H / 2) + (k / 2)];
                    const uint8_t ub = gu_p[e][static_cast<size_t>(r + I) * (H / 2) + (k / 2)];
                    const float gsc = get_sc(gu_c[e], gu_na[e], gu_off[e], static_cast<size_t>(r) * (H / 64) + (k / 64));
                    const float usc = get_sc(gu_c[e], gu_na[e], gu_off[e], static_cast<size_t>(r + I) * (H / 64) + (k / 64));
                    const float x0 = static_cast<float>(hX[k]);
                    const float x1 = static_cast<float>(hX[k + 1]);
                    gsum += x0 * (kDefaultNf4QuantMap[gb >> 4] * gsc) + x1 * (kDefaultNf4QuantMap[gb & 0xF] * gsc);
                    usum += x0 * (kDefaultNf4QuantMap[ub >> 4] * usc) + x1 * (kDefaultNf4QuantMap[ub & 0xF] * usc);
                }
                const float g = static_cast<float>(gsum);
                const float u = static_cast<float>(usum);
                refH[static_cast<size_t>(e) * I + r] = bf16((g / (1.0f + std::exp(-g))) * u);
            }
            for (int r = 0; r < H; ++r) {
                double acc = 0.0;
                for (int k = 0; k < I; k += 2) {
                    const uint8_t db = dn_p[e][static_cast<size_t>(r) * (I / 2) + (k / 2)];
                    const float sc = get_sc(dn_c[e], dn_na[e], dn_off[e], static_cast<size_t>(r) * (I / 64) + (k / 64));
                    const float h0 = static_cast<float>(refH[static_cast<size_t>(e) * I + k]);
                    const float h1 = static_cast<float>(refH[static_cast<size_t>(e) * I + k + 1]);
                    acc += h0 * (kDefaultNf4QuantMap[db >> 4] * sc) + h1 * (kDefaultNf4QuantMap[db & 0xF] * sc);
                }
                refDown[static_cast<size_t>(hRanks[e]) * H + r] = static_cast<float>(acc);
            }
        }

        std::vector<float> outE(static_cast<size_t>(topK) * H), outL(static_cast<size_t>(topK) * H);
        ctx.copy_sync(outE.data(), dDownE, outE.size() * 4);
        ctx.copy_sync(outL.data(), dDownL, outL.size() * 4);

        int errs = 0;
        for (int e = 0; e < activeN; ++e) {
            const size_t base = static_cast<size_t>(hRanks[e]) * H;
            for (int r = 0; r < H; ++r) {
                const float rf = refDown[base + r];
                const float tol = 0.04f + 0.02f * std::abs(rf);
                if (!(std::abs(outE[base + r] - rf) <= tol) || !(std::abs(outL[base + r] - rf) <= tol) ||
                    std::isnan(outE[base + r]) || std::isnan(outL[base + r])) {
                    ++errs;
                }
            }
        }
        std::printf("  moe_n256 active_experts=%d | errs=%d\n", activeN, errs);
        check_true(errs == 0, "ESIMD Nested256 MoE mismatch");
    }
    std::printf("  [PASS] ESIMD Nested256 NF4 Grouped MoE Decode (Eager + L0, 0 errors)\n");
}

void test_gdn_decode_esimd(Context& ctx) {
    std::printf("\n[Test 8] ESIMD Single-Pass GRF GDN Decode (Sigmoid + SiLU, Eager + L0)...\n");
    constexpr int qH = 16, vH = 48, D = 128;
    constexpr int qDim = qH * D;
    constexpr int vDim = vH * D;
    constexpr int qkvDim = 2 * qDim + vDim;
    constexpr int allDim = qkvDim + vDim + 2 * vH;
    constexpr float eps = 1e-6f;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    DeviceArena arena(ctx, 32 * 1024 * 1024);

    std::vector<bf16> hLin(allDim), hConvW(static_cast<size_t>(qkvDim) * 4), hDtBias(vH);
    std::vector<float> hNormW(D), hALog(vH);
    std::vector<float> hState0(static_cast<size_t>(vH) * D * D), hConv0(static_cast<size_t>(3) * qkvDim);
    fill_bf16(hLin,    8001, -0.5f, 0.5f);
    fill_bf16(hConvW,  8002, -0.2f, 0.2f);
    fill_bf16(hDtBias, 8003, -0.2f, 0.2f);
    fill_f32(hNormW,   8004,  0.5f, 1.5f);
    fill_f32(hALog,    8005, -2.0f, 0.0f);
    fill_f32(hState0,  8006, -0.1f, 0.1f);
    fill_f32(hConv0,   8007, -0.5f, 0.5f);

    auto* dLin    = static_cast<bf16*>(arena.allocate(hLin.size() * 2));
    auto* dConvW  = static_cast<bf16*>(arena.allocate(hConvW.size() * 2));
    auto* dDtBias = static_cast<bf16*>(arena.allocate(hDtBias.size() * 2));
    auto* dNormW  = static_cast<float*>(arena.allocate(hNormW.size() * 4));
    auto* dALog   = static_cast<float*>(arena.allocate(hALog.size() * 4));
    auto* dStateE = static_cast<float*>(arena.allocate(hState0.size() * 4));
    auto* dStateL = static_cast<float*>(arena.allocate(hState0.size() * 4));
    auto* dConvE  = static_cast<float*>(arena.allocate(hConv0.size() * 4));
    auto* dConvL  = static_cast<float*>(arena.allocate(hConv0.size() * 4));
    auto* dOutE   = static_cast<bf16*>(arena.allocate(vDim * 2));
    auto* dOutL   = static_cast<bf16*>(arena.allocate(vDim * 2));
    auto* dHead   = static_cast<int*>(arena.allocate(16));
    ctx.copy_sync(dLin,    hLin.data(),    hLin.size() * 2);
    ctx.copy_sync(dConvW,  hConvW.data(),  hConvW.size() * 2);
    ctx.copy_sync(dDtBias, hDtBias.data(), hDtBias.size() * 2);
    ctx.copy_sync(dNormW,  hNormW.data(),  hNormW.size() * 4);
    ctx.copy_sync(dALog,   hALog.data(),   hALog.size() * 4);
    int head_val = 1;
    ctx.copy_sync(dHead, &head_val, sizeof(int));

    for (bool sigmoid_gate : {true, false}) {
        ctx.copy_sync(dStateE, hState0.data(), hState0.size() * 4);
        ctx.copy_sync(dStateL, hState0.data(), hState0.size() * 4);
        ctx.copy_sync(dConvE,  hConv0.data(),  hConv0.size() * 4);
        ctx.copy_sync(dConvL,  hConv0.data(),  hConv0.size() * 4);

        gdn_decode_esimd_bf16(ctx, dLin, dConvW, dNormW, dALog, dDtBias,
                              dStateE, dConvE, dOutE, head_val, nullptr,
                              qH, vH, eps, scale, sigmoid_gate, true);
        ctx.sync_compute();

        run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
            return l0::append_gdn_decode_esimd_bf16_l0(
                ctx, cl, dLin, dConvW, dNormW, dALog, dDtBias,
                dStateL, dConvL, dOutL, 0, dHead,
                qH, vH, eps, scale, sigmoid_gate, true);
        });

        std::vector<float> refS = hState0;
        std::vector<bf16> refOut(vDim);
        auto silu = [](float x) { return x / (1.0f + std::exp(-x)); };
        auto sig  = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
        auto softplus = [](float x) { return x > 20.0f ? x : (x < -20.0f ? std::exp(x) : std::log1p(std::exp(x))); };
        const int r0 = head_val, r1 = (head_val + 1) % 3, r2 = (head_val + 2) % 3;
        auto conv_ch = [&](int c) {
            float v = hConv0[static_cast<size_t>(r0) * qkvDim + c] * static_cast<float>(hConvW[static_cast<size_t>(c) * 4 + 0])
                    + hConv0[static_cast<size_t>(r1) * qkvDim + c] * static_cast<float>(hConvW[static_cast<size_t>(c) * 4 + 1])
                    + hConv0[static_cast<size_t>(r2) * qkvDim + c] * static_cast<float>(hConvW[static_cast<size_t>(c) * 4 + 2])
                    + static_cast<float>(hLin[c])                  * static_cast<float>(hConvW[static_cast<size_t>(c) * 4 + 3]);
            return silu(v);
        };
        for (int hv = 0; hv < vH; ++hv) {
            const int hk = hv / (vH / qH);
            float q[D], k[D], v[D];
            double qsq = 0.0, ksq = 0.0;
            for (int d = 0; d < D; ++d) {
                q[d] = conv_ch(hk * D + d);
                k[d] = conv_ch(qDim + hk * D + d);
                v[d] = conv_ch(2 * qDim + hv * D + d);
                qsq += q[d] * q[d];
                ksq += k[d] * k[d];
            }
            const float qs = 1.0f / std::sqrt(static_cast<float>(qsq) + eps);
            const float ks = 1.0f / std::sqrt(static_cast<float>(ksq) + eps);
            for (int d = 0; d < D; ++d) { q[d] *= qs; k[d] *= ks; }
            const float a = static_cast<float>(hLin[qkvDim + vDim + hv]);
            const float b = static_cast<float>(hLin[qkvDim + vDim + vH + hv]);
            const float beta = sig(b);
            const float decay = std::exp(softplus(a + static_cast<float>(hDtBias[hv])) * (-std::exp(hALog[hv])));
            float* S = refS.data() + static_cast<size_t>(hv) * D * D;
            float ov[D] = {};
            double osq = 0.0;
            for (int dv = 0; dv < D; ++dv) {
                float acc = 0.0f;
                for (int j = 0; j < D; ++j) acc += S[j * D + dv] * decay * k[j];
                const float dval = (v[dv] - acc) * beta;
                float sum = 0.0f;
                for (int j = 0; j < D; ++j) {
                    const float sv = S[j * D + dv] * decay + k[j] * dval;
                    S[j * D + dv] = sv;
                    sum += sv * q[j];
                }
                ov[dv] = sum * scale;
                osq += ov[dv] * ov[dv];
            }
            const float osc = 1.0f / std::sqrt(static_cast<float>(osq / D) + eps);
            for (int dv = 0; dv < D; ++dv) {
                const float z = static_cast<float>(hLin[qkvDim + hv * D + dv]);
                const float g = sigmoid_gate ? sig(z) : silu(z);
                refOut[hv * D + dv] = bf16(ov[dv] * osc * hNormW[dv] * g);
            }
        }

        std::vector<bf16> outE(vDim), outL(vDim);
        std::vector<float> convOutE(hConv0.size()), convOutL(hConv0.size());
        ctx.copy_sync(outE.data(), dOutE, vDim * 2);
        ctx.copy_sync(outL.data(), dOutL, vDim * 2);
        ctx.copy_sync(convOutE.data(), dConvE, hConv0.size() * 4);
        ctx.copy_sync(convOutL.data(), dConvL, hConv0.size() * 4);

        int errs = 0;
        for (int i = 0; i < vDim; ++i) {
            const float rf = static_cast<float>(refOut[i]);
            const float tol = 5e-3f + 0.01f * std::abs(rf);
            if (!(std::abs(static_cast<float>(outE[i]) - rf) <= tol) ||
                !(std::abs(static_cast<float>(outL[i]) - rf) <= tol)) ++errs;
        }
        for (int c = 0; c < qkvDim; ++c) {
            const float expected = static_cast<float>(hLin[c]);
            const size_t idx = static_cast<size_t>(head_val) * qkvDim + c;
            if (convOutE[idx] != expected || convOutL[idx] != expected) ++errs;
        }
        std::printf("  gdn_decode_esimd sigmoid=%d | errs=%d\n", sigmoid_gate ? 1 : 0, errs);
        check_true(errs == 0, "ESIMD GDN decode mismatch");
    }
    std::printf("  [PASS] ESIMD Single-Pass GRF GDN Decode (Sigmoid + SiLU, Eager + L0, 0 errors)\n");
}

void test_moe_front_router_accum_esimd(Context& ctx) {
    std::printf("\n[Test 9] ESIMD MoE Front Fused + Router TopK512 + Ordered Accumulate (Eager + L0)...\n");
    constexpr int H = 2560, E = 512, topK = 10;
    DeviceArena arena(ctx, 16 * 1024 * 1024);

    std::vector<bf16> hRw(static_cast<size_t>(E) * H), hSgw(H), hX(H), hShOut(H);
    fill_bf16(hRw, 9001, -0.1f, 0.1f);
    fill_bf16(hSgw, 9002, -0.1f, 0.1f);
    fill_bf16(hX, 9003, -0.5f, 0.5f);
    fill_bf16(hShOut, 9004, -0.5f, 0.5f);

    auto* dRw     = static_cast<bf16*>(arena.allocate(hRw.size() * 2));
    auto* dSgw    = static_cast<bf16*>(arena.allocate(H * 2));
    auto* dX      = static_cast<bf16*>(arena.allocate(H * 2));
    auto* dXhostE = static_cast<bf16*>(arena.allocate(H * 2));
    auto* dXhostL = static_cast<bf16*>(arena.allocate(H * 2));
    auto* dScoresE = static_cast<bf16*>(arena.allocate(E * 2));
    auto* dScoresL = static_cast<bf16*>(arena.allocate(E * 2));
    auto* dSgE    = static_cast<bf16*>(arena.allocate(64));
    auto* dSgL    = static_cast<bf16*>(arena.allocate(64));
    auto* dIdsE   = static_cast<int*>(arena.allocate(topK * 4));
    auto* dIdsL   = static_cast<int*>(arena.allocate(topK * 4));
    auto* dWE     = static_cast<float*>(arena.allocate(topK * 4));
    auto* dWL     = static_cast<float*>(arena.allocate(topK * 4));
    ctx.copy_sync(dRw, hRw.data(), hRw.size() * 2);
    ctx.copy_sync(dSgw, hSgw.data(), H * 2);
    ctx.copy_sync(dX, hX.data(), H * 2);

    moe_front_fused_bf16(ctx, dRw, dSgw, dX, dScoresE, dSgE, dXhostE, H, E, 1);
    router_softmax_topk512_bf16(ctx, dScoresE, dIdsE, dWE, 1, topK, true);
    ctx.sync_compute();

    run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
        l0::append_moe_front_fused_bf16_l0(ctx, cl, dRw, dSgw, dX, dScoresL, dSgL, dXhostL, H, E, 1);
        ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "front b1");
        return l0::append_router_softmax_topk512_bf16_l0(ctx, cl, dScoresL, dIdsL, dWL, 1, topK, true);
    });

    // CPU reference for front + topk
    std::vector<bf16> refScores(E);
    for (int e = 0; e < E; ++e) {
        double acc = 0.0;
        for (int k = 0; k < H; ++k)
            acc += static_cast<double>(static_cast<float>(hRw[static_cast<size_t>(e) * H + k])) *
                   static_cast<double>(static_cast<float>(hX[k]));
        refScores[e] = bf16(static_cast<float>(acc));
    }
    double sg_acc = 0.0;
    for (int k = 0; k < H; ++k)
        sg_acc += static_cast<double>(static_cast<float>(hSgw[k])) * static_cast<double>(static_cast<float>(hX[k]));
    const bf16 refSg = bf16(static_cast<float>(sg_acc));

    std::vector<bf16> outSE(E), outSL(E), outXhE(H), outXhL(H);
    bf16 outSgE{}, outSgL{};
    std::vector<int> outIdsE(topK), outIdsL(topK);
    std::vector<float> outWE(topK), outWL(topK);
    ctx.copy_sync(outSE.data(), dScoresE, E * 2);
    ctx.copy_sync(outSL.data(), dScoresL, E * 2);
    ctx.copy_sync(outXhE.data(), dXhostE, H * 2);
    ctx.copy_sync(outXhL.data(), dXhostL, H * 2);
    ctx.copy_sync(&outSgE, dSgE, 2);
    ctx.copy_sync(&outSgL, dSgL, 2);
    ctx.copy_sync(outIdsE.data(), dIdsE, topK * 4);
    ctx.copy_sync(outIdsL.data(), dIdsL, topK * 4);
    ctx.copy_sync(outWE.data(), dWE, topK * 4);
    ctx.copy_sync(outWL.data(), dWL, topK * 4);

    int errs = 0;
    for (int e = 0; e < E; ++e) {
        const float rf = static_cast<float>(refScores[e]);
        const float tol = 0.02f + 0.01f * std::abs(rf);
        if (!(std::abs(static_cast<float>(outSE[e]) - rf) <= tol) ||
            !(std::abs(static_cast<float>(outSL[e]) - rf) <= tol)) ++errs;
    }
    if (std::abs(static_cast<float>(outSgE) - static_cast<float>(refSg)) > 0.02f ||
        std::abs(static_cast<float>(outSgL) - static_cast<float>(refSg)) > 0.02f) ++errs;
    for (int k = 0; k < H; ++k) {
        if (outXhE[k] != hX[k] || outXhL[k] != hX[k]) ++errs;
    }
    // Top-K CPU ref from outSE
    std::vector<float> probs(E);
    float mx = -1e38f;
    for (int e = 0; e < E; ++e) mx = std::max(mx, static_cast<float>(outSE[e]));
    float se = 0.0f;
    for (int e = 0; e < E; ++e) { probs[e] = std::exp(static_cast<float>(outSE[e]) - mx); se += probs[e]; }
    for (int e = 0; e < E; ++e) probs[e] /= se;
    std::vector<int> perm(E);
    for (int e = 0; e < E; ++e) perm[e] = e;
    std::stable_sort(perm.begin(), perm.end(), [&](int a, int b) { return probs[a] > probs[b]; });
    float tsum = 0.0f;
    for (int k = 0; k < topK; ++k) tsum += probs[perm[k]];
    for (int k = 0; k < topK; ++k) {
        if (outIdsE[k] != perm[k] || outIdsL[k] != perm[k]) ++errs;
        const float rw = probs[perm[k]] / tsum;
        if (std::abs(outWE[k] - rw) > 1e-4f || std::abs(outWL[k] - rw) > 1e-4f) ++errs;
    }

    // Test Ordered Accumulate with mixed GPU + CPU rows + shared expert
    std::vector<float> hDown(static_cast<size_t>(topK) * H), hCpu(static_cast<size_t>(3) * H);
    fill_f32(hDown, 9010, -1.0f, 1.0f);
    fill_f32(hCpu,  9011, -1.0f, 1.0f);
    std::vector<int> hR2R = {-1, 0, -1, -1, 1, -1, -1, 2, -1, -1};
    auto* dDown  = static_cast<float*>(arena.allocate(hDown.size() * 4));
    auto* dCpu   = static_cast<float*>(arena.allocate(hCpu.size() * 4));
    auto* dR2R   = static_cast<int*>(arena.allocate(topK * 4));
    auto* dShOut = static_cast<bf16*>(arena.allocate(H * 2));
    auto* dYe    = static_cast<bf16*>(arena.allocate(H * 2));
    auto* dYl    = static_cast<bf16*>(arena.allocate(H * 2));
    ctx.copy_sync(dDown, hDown.data(), hDown.size() * 4);
    ctx.copy_sync(dCpu, hCpu.data(), hCpu.size() * 4);
    ctx.copy_sync(dR2R, hR2R.data(), topK * 4);
    ctx.copy_sync(dShOut, hShOut.data(), H * 2);

    moe_ordered_accumulate_bf16(ctx, dDown, dCpu, dR2R, dWE, dShOut, dSgE, dYe, topK, H);
    ctx.sync_compute();
    run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
        return l0::append_moe_ordered_accumulate_bf16_l0(ctx, cl, dDown, dCpu, dR2R, dWE, dShOut, dSgE, dYl, topK, H);
    });

    std::vector<bf16> outYe(H), outYl(H);
    ctx.copy_sync(outYe.data(), dYe, H * 2);
    ctx.copy_sync(outYl.data(), dYl, H * 2);
    const float gate_act = 1.0f / (1.0f + std::exp(-static_cast<float>(outSgE)));
    for (int d = 0; d < H; ++d) {
        float acc = 0.0f;
        for (int k = 0; k < topK; ++k) {
            const float val = (hR2R[k] >= 0) ? hCpu[static_cast<size_t>(hR2R[k]) * H + d]
                                             : hDown[static_cast<size_t>(k) * H + d];
            acc += outWE[k] * val;
        }
        const bf16 refY = bf16(static_cast<float>(bf16(acc)) + gate_act * static_cast<float>(hShOut[d]));
        const float rf = static_cast<float>(refY);
        if (std::abs(static_cast<float>(outYe[d]) - rf) > 0.01f ||
            std::abs(static_cast<float>(outYl[d]) - rf) > 0.01f) ++errs;
    }
    std::printf("  moe_front + topk512 + ordered_acc | errs=%d\n", errs);
    check_true(errs == 0, "ESIMD MoE Front/TopK/Accum mismatch");
    std::printf("  [PASS] ESIMD MoE Front + Router TopK512 + Ordered Accumulate (Eager + L0, 0 errors)\n");
}

} // namespace

void test_phase2_llm_ext_ops(Context& ctx) {
    std::printf("\n=== [Test] Phase 2 LLM Ext ESIMD Ops + SDPA BSHD + Resample F16 + GDN Rows ===\n");
    std::mt19937 rng(20261202);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    DeviceArena arena(ctx, 64 * 1024 * 1024);

    // 1. embedding_lookup_bf16
    {
        const int vocab = 64, hidden = 135, seq = 5;
        std::vector<bf16> hTable(vocab * hidden);
        for (auto& v : hTable) v = bf16(dist(rng));
        std::vector<int32_t> hIds = {3, 0, 63, 17, 42};
        auto* dTable = static_cast<bf16*>(arena.allocate(hTable.size() * 2));
        auto* dIds = static_cast<int32_t*>(arena.allocate(hIds.size() * 4));
        auto* dOut = static_cast<bf16*>(arena.allocate(seq * hidden * 2));
        ctx.copy_sync(dTable, hTable.data(), hTable.size() * 2);
        ctx.copy_sync(dIds, hIds.data(), hIds.size() * 4);
        embedding_lookup_bf16(ctx, TensorView::make_2d(dTable, vocab, hidden, DType::BF16),
                              dIds, TensorView::make_2d(dOut, seq, hidden, DType::BF16), seq, hidden);
        ctx.sync_compute();
        std::vector<bf16> got(seq * hidden);
        ctx.copy_sync(got.data(), dOut, got.size() * 2);
        for (int s = 0; s < seq; ++s) {
            for (int c = 0; c < hidden; ++c) {
                if (got[s * hidden + c] != hTable[hIds[s] * hidden + c]) {
                    throw std::runtime_error("embedding_lookup_bf16 mismatch");
                }
            }
        }
        std::printf("  [PASS] embedding_lookup_bf16 (seq=%d, hidden=%d)\n", seq, hidden);
    }

    // 2. swiglu / fused_gate_up_swiglu / gelu_tanh_gate_mul / gelu_tanh_gate_up_mul
    {
        const int rows = 4, dim = 141;
        std::vector<bf16> hG(rows * dim), hU(rows * dim), hGU(rows * 2 * dim);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < dim; ++c) {
                bf16 g(dist(rng)), u(dist(rng));
                hG[r * dim + c] = g;
                hU[r * dim + c] = u;
                hGU[r * 2 * dim + c] = g;
                hGU[r * 2 * dim + dim + c] = u;
            }
        }
        auto* dG = static_cast<bf16*>(arena.allocate(hG.size() * 2));
        auto* dU = static_cast<bf16*>(arena.allocate(hU.size() * 2));
        auto* dGU = static_cast<bf16*>(arena.allocate(hGU.size() * 2));
        auto* dO1 = static_cast<bf16*>(arena.allocate(hG.size() * 2));
        auto* dO2 = static_cast<bf16*>(arena.allocate(hG.size() * 2));
        ctx.copy_sync(dG, hG.data(), hG.size() * 2);
        ctx.copy_sync(dU, hU.data(), hU.size() * 2);
        ctx.copy_sync(dGU, hGU.data(), hGU.size() * 2);

        swiglu_bf16(ctx, TensorView::make_1d(dG, rows * dim, DType::BF16),
                    TensorView::make_1d(dU, rows * dim, DType::BF16),
                    TensorView::make_1d(dO1, rows * dim, DType::BF16));
        fused_gate_up_swiglu_bf16(ctx, TensorView::make_2d(dGU, rows, 2 * dim, DType::BF16),
                                  TensorView::make_2d(dO2, rows, dim, DType::BF16));
        ctx.sync_compute();
        std::vector<bf16> o1(rows * dim), o2(rows * dim);
        ctx.copy_sync(o1.data(), dO1, o1.size() * 2);
        ctx.copy_sync(o2.data(), dO2, o2.size() * 2);
        for (int i = 0; i < rows * dim; ++i) {
            float g = static_cast<float>(hG[i]), u = static_cast<float>(hU[i]);
            float ref = (g / (1.0f + std::exp(-g))) * u;
            if (std::fabs(static_cast<float>(o1[i]) - ref) > 0.03f || o1[i] != o2[i]) {
                throw std::runtime_error("swiglu_bf16 mismatch");
            }
        }

        gelu_tanh_gate_mul_bf16(ctx, TensorView::make_1d(dG, rows * dim, DType::BF16),
                                TensorView::make_1d(dU, rows * dim, DType::BF16),
                                TensorView::make_1d(dO1, rows * dim, DType::BF16));
        gelu_tanh_gate_up_mul_bf16(ctx, TensorView::make_2d(dGU, rows, 2 * dim, DType::BF16),
                                   TensorView::make_2d(dO2, rows, dim, DType::BF16));
        ctx.sync_compute();
        ctx.copy_sync(o1.data(), dO1, o1.size() * 2);
        ctx.copy_sync(o2.data(), dO2, o2.size() * 2);
        for (int i = 0; i < rows * dim; ++i) {
            float g = static_cast<float>(hG[i]), u = static_cast<float>(hU[i]);
            float v = 0.7978845608028654f * (g + 0.044715f * g * g * g);
            float ref = 0.5f * g * (1.0f + std::tanh(v)) * u;
            if (std::fabs(static_cast<float>(o1[i]) - ref) > 0.03f || o1[i] != o2[i]) {
                throw std::runtime_error("gelu_tanh_gate_mul_bf16 mismatch");
            }
        }
        std::printf("  [PASS] swiglu & gelu_tanh_gate_mul (separate + fused)\n");
    }

    // 3. head_rms_norm_bf16 (BF16 & F32 weight) + rms_norm_unweighted_bf16
    {
        const int heads = 12, hd = 128;
        std::vector<bf16> hX(heads * hd), hWb(hd);
        std::vector<float> hWf(hd);
        for (auto& v : hX) v = bf16(dist(rng));
        for (int i = 0; i < hd; ++i) { hWf[i] = 0.5f + 0.1f * dist(rng); hWb[i] = bf16(hWf[i]); }
        auto* dX = static_cast<bf16*>(arena.allocate(hX.size() * 2));
        auto* dO = static_cast<bf16*>(arena.allocate(hX.size() * 2));
        auto* dWb = static_cast<bf16*>(arena.allocate(hd * 2));
        auto* dWf = static_cast<float*>(arena.allocate(hd * 4));
        ctx.copy_sync(dWb, hWb.data(), hd * 2);
        ctx.copy_sync(dWf, hWf.data(), hd * 4);
        ctx.copy_sync(dX, hX.data(), hX.size() * 2);
        head_rms_norm_bf16(ctx, TensorView::make_2d(dX, heads, hd, DType::BF16),
                           TensorView::make_1d(dWf, hd, DType::F32), 1e-6f, heads, hd);
        ctx.sync_compute();
        std::vector<bf16> got(heads * hd);
        ctx.copy_sync(got.data(), dX, got.size() * 2);
        for (int h = 0; h < heads; ++h) {
            float sq = 0.0f;
            for (int d = 0; d < hd; ++d) { float v = static_cast<float>(hX[h * hd + d]); sq += v * v; }
            float inv = 1.0f / std::sqrt(sq / hd + 1e-6f);
            for (int d = 0; d < hd; ++d) {
                float ref = static_cast<float>(hX[h * hd + d]) * inv * hWf[d];
                if (std::fabs(static_cast<float>(got[h * hd + d]) - ref) > 0.02f) {
                    throw std::runtime_error("head_rms_norm_bf16 mismatch");
                }
            }
        }
        ctx.copy_sync(dX, hX.data(), hX.size() * 2);
        rms_norm_unweighted_bf16(ctx, TensorView::make_2d(dX, heads, hd, DType::BF16),
                                 TensorView::make_2d(dO, heads, hd, DType::BF16), 1e-6f);
        ctx.sync_compute();
        ctx.copy_sync(got.data(), dO, got.size() * 2);
        for (int h = 0; h < heads; ++h) {
            float sq = 0.0f;
            for (int d = 0; d < hd; ++d) { float v = static_cast<float>(hX[h * hd + d]); sq += v * v; }
            float inv = 1.0f / std::sqrt(sq / hd + 1e-6f);
            for (int d = 0; d < hd; ++d) {
                float ref = static_cast<float>(hX[h * hd + d]) * inv;
                if (std::fabs(static_cast<float>(got[h * hd + d]) - ref) > 0.02f) {
                    throw std::runtime_error("rms_norm_unweighted_bf16 mismatch");
                }
            }
        }
        std::printf("  [PASS] head_rms_norm_bf16 & rms_norm_unweighted_bf16\n");
    }

    // 4. split_qkv (+ bias), split_gate_up, split_q_gate, split_qgkv
    {
        const int seq = 3, nh = 4, nkv = 2, hd = 72;
        const int q_dim = nh * hd, kv_dim = nkv * hd, total = q_dim + 2 * kv_dim;
        std::vector<bf16> hQkv(seq * total), hBias(total);
        for (auto& v : hQkv) v = bf16(dist(rng));
        for (auto& v : hBias) v = bf16(dist(rng));
        auto* dQkv = static_cast<bf16*>(arena.allocate(hQkv.size() * 2));
        auto* dBias = static_cast<bf16*>(arena.allocate(hBias.size() * 2));
        auto* dQ = static_cast<bf16*>(arena.allocate(seq * q_dim * 2));
        auto* dK = static_cast<bf16*>(arena.allocate(seq * kv_dim * 2));
        auto* dV = static_cast<bf16*>(arena.allocate(seq * kv_dim * 2));
        ctx.copy_sync(dQkv, hQkv.data(), hQkv.size() * 2);
        ctx.copy_sync(dBias, hBias.data(), hBias.size() * 2);
        auto b_view = TensorView::make_1d(dBias, total, DType::BF16);
        split_qkv_bf16(ctx, TensorView::make_2d(dQkv, seq, total, DType::BF16),
                       TensorView::make_2d(dQ, seq, q_dim, DType::BF16),
                       TensorView::make_2d(dK, seq, kv_dim, DType::BF16),
                       TensorView::make_2d(dV, seq, kv_dim, DType::BF16),
                       seq, q_dim, kv_dim, &b_view);
        ctx.sync_compute();
        std::vector<bf16> gotQ(seq * q_dim), gotK(seq * kv_dim), gotV(seq * kv_dim);
        ctx.copy_sync(gotQ.data(), dQ, gotQ.size() * 2);
        ctx.copy_sync(gotK.data(), dK, gotK.size() * 2);
        ctx.copy_sync(gotV.data(), dV, gotV.size() * 2);
        for (int s = 0; s < seq; ++s) {
            for (int c = 0; c < q_dim; ++c) {
                bf16 ref(static_cast<float>(hQkv[s * total + c]) + static_cast<float>(hBias[c]));
                if (gotQ[s * q_dim + c] != ref) throw std::runtime_error("split_qkv Q mismatch");
            }
            for (int c = 0; c < kv_dim; ++c) {
                bf16 rk(static_cast<float>(hQkv[s * total + q_dim + c]) + static_cast<float>(hBias[q_dim + c]));
                bf16 rv(static_cast<float>(hQkv[s * total + q_dim + kv_dim + c]) + static_cast<float>(hBias[q_dim + kv_dim + c]));
                if (gotK[s * kv_dim + c] != rk || gotV[s * kv_dim + c] != rv) throw std::runtime_error("split_qkv KV mismatch");
            }
        }

        const int qgkv_row = 2 * q_dim + 2 * kv_dim;
        std::vector<bf16> hQgkv(seq * qgkv_row);
        for (auto& v : hQgkv) v = bf16(dist(rng));
        auto* dQgkv = static_cast<bf16*>(arena.allocate(hQgkv.size() * 2));
        auto* dGate = static_cast<bf16*>(arena.allocate(seq * q_dim * 2));
        ctx.copy_sync(dQgkv, hQgkv.data(), hQgkv.size() * 2);
        split_qgkv_bf16(ctx, TensorView::make_2d(dQgkv, seq, qgkv_row, DType::BF16),
                        TensorView::make_2d(dQ, seq, q_dim, DType::BF16),
                        TensorView::make_2d(dGate, seq, q_dim, DType::BF16),
                        TensorView::make_2d(dK, seq, kv_dim, DType::BF16),
                        TensorView::make_2d(dV, seq, kv_dim, DType::BF16),
                        seq, nh, nkv, hd);
        ctx.sync_compute();
        std::vector<bf16> gotGate(seq * q_dim);
        ctx.copy_sync(gotQ.data(), dQ, gotQ.size() * 2);
        ctx.copy_sync(gotGate.data(), dGate, gotGate.size() * 2);
        ctx.copy_sync(gotK.data(), dK, gotK.size() * 2);
        ctx.copy_sync(gotV.data(), dV, gotV.size() * 2);
        for (int s = 0; s < seq; ++s) {
            for (int h = 0; h < nh; ++h) {
                for (int d = 0; d < hd; ++d) {
                    if (gotQ[s * q_dim + h * hd + d] != hQgkv[s * qgkv_row + h * 2 * hd + d] ||
                        gotGate[s * q_dim + h * hd + d] != hQgkv[s * qgkv_row + h * 2 * hd + hd + d]) {
                        throw std::runtime_error("split_qgkv Q/Gate mismatch");
                    }
                }
            }
        }
        std::printf("  [PASS] split_qkv_bf16 (with bias) & split_qgkv_bf16\n");
    }

    // 5. copy_to_kv_cache_bf16 & copy_to_kv_cache_int8
    {
        const int seq = 4, nh = 2, hd = 128, max_seq = 16, start_pos = 3;
        std::vector<bf16> hSrc(seq * nh * hd);
        for (auto& v : hSrc) v = bf16(dist(rng));
        auto* dSrc = static_cast<bf16*>(arena.allocate(hSrc.size() * 2));
        auto* dCache = static_cast<bf16*>(arena.allocate(nh * max_seq * hd * 2));
        auto* dCacheI8 = static_cast<int8_t*>(arena.allocate(nh * max_seq * hd));
        auto* dScale = static_cast<float*>(arena.allocate(nh * max_seq * 4));
        ctx.copy_sync(dSrc, hSrc.data(), hSrc.size() * 2);
        copy_to_kv_cache_bf16(ctx, TensorView::make_2d(dSrc, seq, nh * hd, DType::BF16),
                              TensorView::make_3d(dCache, nh, max_seq, hd, DType::BF16),
                              seq, start_pos, nh, hd, max_seq);
        copy_to_kv_cache_int8(ctx, TensorView::make_2d(dSrc, seq, nh * hd, DType::BF16),
                              TensorView::make_3d(dCacheI8, nh, max_seq, hd, DType::I8),
                              dScale, seq, start_pos, nh, hd, max_seq);
        ctx.sync_compute();
        std::vector<bf16> gotC(nh * max_seq * hd);
        std::vector<int8_t> gotI8(nh * max_seq * hd);
        std::vector<float> gotS(nh * max_seq);
        ctx.copy_sync(gotC.data(), dCache, gotC.size() * 2);
        ctx.copy_sync(gotI8.data(), dCacheI8, gotI8.size());
        ctx.copy_sync(gotS.data(), dScale, gotS.size() * 4);
        for (int s = 0; s < seq; ++s) {
            for (int h = 0; h < nh; ++h) {
                float sc = gotS[h * max_seq + start_pos + s];
                for (int d = 0; d < hd; ++d) {
                    bf16 expected = hSrc[(s * nh + h) * hd + d];
                    size_t idx = (static_cast<size_t>(h) * max_seq + start_pos + s) * hd + d;
                    if (gotC[idx] != expected) throw std::runtime_error("copy_to_kv_cache_bf16 mismatch");
                    float deq = static_cast<float>(gotI8[idx]) * sc;
                    if (std::fabs(deq - static_cast<float>(expected)) > sc * 1.1f + 1e-4f) {
                        throw std::runtime_error("copy_to_kv_cache_int8 mismatch");
                    }
                }
            }
        }
        std::printf("  [PASS] copy_to_kv_cache_bf16 & copy_to_kv_cache_int8\n");
    }

    // 6. argmax_rows_bf16 & greedy_stats_bf16
    {
        const int rows = 3, vocab = 4099;
        std::vector<bf16> hLogits(rows * vocab);
        for (auto& v : hLogits) v = bf16(dist(rng));
        hLogits[0 * vocab + 1234] = bf16(9.5f);
        hLogits[0 * vocab + 2000] = bf16(9.5f); // tie-break must pick 1234
        hLogits[1 * vocab + 4098] = bf16(7.0f);
        hLogits[1 * vocab + 10]   = bf16(5.0f);
        hLogits[2 * vocab + 55]   = bf16(std::numeric_limits<float>::quiet_NaN());
        hLogits[2 * vocab + 777]  = bf16(8.0f);
        auto* dLogits = static_cast<bf16*>(arena.allocate(hLogits.size() * 2));
        auto* dIds = static_cast<int32_t*>(arena.allocate(rows * 4));
        auto* dPart = static_cast<GreedyStatsResult*>(arena.allocate(rows * kGreedyStatsGroups * sizeof(GreedyStatsResult)));
        auto* dRes = static_cast<GreedyStatsResult*>(arena.allocate(rows * sizeof(GreedyStatsResult)));
        ctx.copy_sync(dLogits, hLogits.data(), hLogits.size() * 2);
        argmax_rows_bf16(ctx, TensorView::make_2d(dLogits, rows, vocab, DType::BF16), dIds, rows, vocab);
        greedy_stats_bf16(ctx, dLogits, vocab, dPart, dRes, rows);
        ctx.sync_compute();
        std::vector<int32_t> gotIds(rows);
        std::vector<GreedyStatsResult> gotRes(rows);
        ctx.copy_sync(gotIds.data(), dIds, rows * 4);
        ctx.copy_sync(gotRes.data(), dRes, rows * sizeof(GreedyStatsResult));
        if (gotIds[0] != 1234 || gotIds[1] != 4098 || gotIds[2] != 777) {
            throw std::runtime_error("argmax_rows_bf16 mismatch");
        }
        if (gotRes[0].index != 1234 || gotRes[0].nonfinite != 0 ||
            gotRes[1].index != 4098 || gotRes[2].index != 777 || gotRes[2].nonfinite == 0) {
            throw std::runtime_error("greedy_stats_bf16 mismatch");
        }
        float margin1 = 0.0f;
        std::memcpy(&margin1, &gotRes[1].margin_bits, sizeof(float));
        if (std::fabs(margin1 - 2.0f) > 0.05f) {
            throw std::runtime_error("greedy_stats_bf16 margin mismatch");
        }
        std::printf("  [PASS] argmax_rows_bf16 & greedy_stats_bf16 (tie-break, NaN, margin)\n");
    }

    // 7. dequant_nf4_bf16 (transpose=true 8x8 + transpose=false, F32 & BF16 absmax)
    {
        const int N = 32, K = 128, bs = 64;
        std::vector<float> wRef(N * K);
        for (auto& v : wRef) v = dist(rng);
        std::vector<uint8_t> packed;
        std::vector<float> absmax;
        quantize_nf4_host(wRef.data(), N, K, bs, packed, absmax);
        auto* dPack = static_cast<uint8_t*>(arena.allocate(packed.size()));
        auto* dAbs = static_cast<float*>(arena.allocate(absmax.size() * 4));
        auto* dOutT = static_cast<bf16*>(arena.allocate(N * K * 2));
        auto* dOutNT = static_cast<bf16*>(arena.allocate(N * K * 2));
        ctx.copy_sync(dPack, packed.data(), packed.size());
        ctx.copy_sync(dAbs, absmax.data(), absmax.size() * 4);
        dequant_nf4_bf16(ctx, dPack, dAbs, DType::F32, dOutT, 0, N, K, bs, true, nullptr);
        dequant_nf4_bf16(ctx, dPack, dAbs, DType::F32, dOutNT, 0, N, K, bs, false, nullptr);
        ctx.sync_compute();
        std::vector<bf16> gotT(N * K), gotNT(N * K);
        ctx.copy_sync(gotT.data(), dOutT, gotT.size() * 2);
        ctx.copy_sync(gotNT.data(), dOutNT, gotNT.size() * 2);
        for (int r = 0; r < N; ++r) {
            for (int k = 0; k < K; ++k) {
                if (gotT[k * N + r] != gotNT[r * K + k]) {
                    throw std::runtime_error("dequant_nf4_bf16 transpose parity mismatch");
                }
            }
        }
        // Non-divisible K % blocksize != 0 (e.g., Gemma4Vision K=4304, bs=64 -> K%bs==16)
        // verifying flat bitsandbytes absmax[flat / blocksize] indexing with row_offset > 0.
        const int Nu = 16, Ku = 144, bsu = 64; // 144 % 64 == 16
        const size_t total_u = static_cast<size_t>(Nu) * Ku;
        const size_t nblk_u = (total_u + bsu - 1) / bsu;
        static constexpr float kNf4LutTest[16] = {
            -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
            -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
            0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
            0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
        };
        std::vector<uint8_t> hPackU(total_u / 2);
        std::vector<float> hAbsU(nblk_u);
        for (size_t i = 0; i < hPackU.size(); ++i) hPackU[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFF);
        for (size_t i = 0; i < nblk_u; ++i) hAbsU[i] = 0.25f + 0.03f * static_cast<float>(i % 17);
        auto* dPackU = static_cast<uint8_t*>(arena.allocate(hPackU.size()));
        auto* dAbsU = static_cast<float*>(arena.allocate(hAbsU.size() * 4));
        const int row_off = 3, slice_rows = 10;
        auto* dOutUT = static_cast<bf16*>(arena.allocate(slice_rows * Ku * 2));
        auto* dOutUNT = static_cast<bf16*>(arena.allocate(slice_rows * Ku * 2));
        ctx.copy_sync(dPackU, hPackU.data(), hPackU.size());
        ctx.copy_sync(dAbsU, hAbsU.data(), hAbsU.size() * 4);
        dequant_nf4_bf16(ctx, dPackU, dAbsU, DType::F32, dOutUT, row_off, slice_rows, Ku, bsu, true, nullptr);
        dequant_nf4_bf16(ctx, dPackU, dAbsU, DType::F32, dOutUNT, row_off, slice_rows, Ku, bsu, false, nullptr);
        ctx.sync_compute();
        std::vector<bf16> gotUT(slice_rows * Ku), gotUNT(slice_rows * Ku);
        ctx.copy_sync(gotUT.data(), dOutUT, gotUT.size() * 2);
        ctx.copy_sync(gotUNT.data(), dOutUNT, gotUNT.size() * 2);
        for (int r = 0; r < slice_rows; ++r) {
            const int gr = row_off + r;
            for (int k = 0; k < Ku; ++k) {
                const size_t flat = static_cast<size_t>(gr) * Ku + k;
                const uint8_t b = hPackU[flat / 2];
                const int nib = ((flat & 1u) == 0u) ? (b >> 4) : (b & 0x0Fu);
                const bf16 ref = bf16(kNf4LutTest[nib] * hAbsU[flat / bsu]);
                if (gotUNT[r * Ku + k] != ref || gotUT[k * slice_rows + r] != ref) {
                    throw std::runtime_error("dequant_nf4_bf16 non-divisible flat absmax mismatch");
                }
            }
        }
        std::printf("  [PASS] dequant_nf4_bf16 (8x8 coalesced transpose, row-major & non-divisible flat absmax)\n");
    }

    // 8. sdpa_prefill_bshd_bf16 (bidi D=72 + masked D=64)
    {
        for (int hd : {64, 72}) {
            const int sq = 11, skv = 13, nh = 4, nkv = 2;
            const bool use_mask = (hd == 64);
            std::vector<bf16> hQ(sq * nh * hd), hK(skv * nkv * hd), hV(skv * nkv * hd);
            std::vector<float> hMask(sq * skv, 0.0f);
            for (auto& v : hQ) v = bf16(dist(rng) * 0.5f);
            for (auto& v : hK) v = bf16(dist(rng) * 0.5f);
            for (auto& v : hV) v = bf16(dist(rng) * 0.5f);
            if (use_mask) {
                for (int q = 0; q < sq; ++q)
                    for (int k = 0; k < skv; ++k)
                        hMask[q * skv + k] = (k > q + 2) ? -1e30f : 0.0f;
            }
            auto* dQ = static_cast<bf16*>(arena.allocate(hQ.size() * 2));
            auto* dK = static_cast<bf16*>(arena.allocate(hK.size() * 2));
            auto* dV = static_cast<bf16*>(arena.allocate(hV.size() * 2));
            auto* dO = static_cast<bf16*>(arena.allocate(hQ.size() * 2));
            auto* dM = static_cast<float*>(arena.allocate(hMask.size() * 4));
            ctx.copy_sync(dQ, hQ.data(), hQ.size() * 2);
            ctx.copy_sync(dK, hK.data(), hK.size() * 2);
            ctx.copy_sync(dV, hV.data(), hV.size() * 2);
            ctx.copy_sync(dM, hMask.data(), hMask.size() * 4);
            auto m_view = TensorView::make_2d(dM, sq, skv, DType::F32);
            const float sc = use_mask ? 1.0f : (1.0f / std::sqrt(static_cast<float>(hd)));
            sdpa_prefill_bshd_bf16(ctx,
                                   TensorView::make_2d(dQ, sq, nh * hd, DType::BF16),
                                   TensorView::make_2d(dK, skv, nkv * hd, DType::BF16),
                                   TensorView::make_2d(dV, skv, nkv * hd, DType::BF16),
                                   TensorView::make_2d(dO, sq, nh * hd, DType::BF16),
                                   nh, nkv, sq, skv, false, 0, sc,
                                   use_mask ? &m_view : nullptr);
            ctx.sync_compute();
            std::vector<bf16> got(sq * nh * hd);
            ctx.copy_sync(got.data(), dO, got.size() * 2);
            for (int q = 0; q < sq; ++q) {
                for (int h = 0; h < nh; ++h) {
                    const int kvh = h / (nh / nkv);
                    std::vector<float> s(skv);
                    float mx = -1e30f;
                    for (int k = 0; k < skv; ++k) {
                        float dot = 0.0f;
                        for (int d = 0; d < hd; ++d)
                            dot += static_cast<float>(hQ[(q * nh + h) * hd + d]) *
                                   static_cast<float>(hK[(k * nkv + kvh) * hd + d]);
                        s[k] = dot * sc + (use_mask ? hMask[q * skv + k] : 0.0f);
                        mx = std::max(mx, s[k]);
                    }
                    float l = 0.0f;
                    for (int k = 0; k < skv; ++k) { s[k] = std::exp(s[k] - mx); l += s[k]; }
                    for (int d = 0; d < hd; ++d) {
                        float ref = 0.0f;
                        for (int k = 0; k < skv; ++k)
                            ref += (s[k] / l) * static_cast<float>(hV[(k * nkv + kvh) * hd + d]);
                        if (std::fabs(static_cast<float>(got[(q * nh + h) * hd + d]) - ref) > 0.025f) {
                            throw std::runtime_error("sdpa_prefill_bshd_bf16 mismatch");
                        }
                    }
                }
            }
        }
        std::printf("  [PASS] sdpa_prefill_bshd_bf16 (bidi D=72 & masked D=64)\n");
    }

    // 9. resample2d_f16 (2x nearest)
    {
        const int C = 4, H = 5, W = 7;
        std::vector<f16> hIn(C * H * W);
        for (auto& v : hIn) v = f16(dist(rng));
        auto* dIn = static_cast<f16*>(arena.allocate(hIn.size() * 2));
        auto* dOut = static_cast<f16*>(arena.allocate(C * 2 * H * 2 * W * 2));
        ctx.copy_sync(dIn, hIn.data(), hIn.size() * 2);
        resample2d_f16(ctx,
                       TensorView::make_4d(dIn, 1, C, H, W, DType::F16),
                       TensorView::make_4d(dOut, 1, C, 2 * H, 2 * W, DType::F16),
                       ResampleMode::Nearest, false);
        ctx.sync_compute();
        std::vector<f16> got(C * 4 * H * W);
        ctx.copy_sync(got.data(), dOut, got.size() * 2);
        for (int c = 0; c < C; ++c)
            for (int oh = 0; oh < 2 * H; ++oh)
                for (int ow = 0; ow < 2 * W; ++ow) {
                    f16 ref = hIn[(c * H + (oh / 2)) * W + (ow / 2)];
                    if (got[(c * 2 * H + oh) * (2 * W) + ow] != ref) {
                        throw std::runtime_error("resample2d_f16 mismatch");
                    }
                }
        std::printf("  [PASS] resample2d_f16 (2x nearest)\n");
    }

    // 10. gdn_decode_rows_esimd_bf16 (rows=3 bitwise parity vs single-row gdn_decode_esimd_bf16)
    {
        constexpr int D = 128, qH = 4, vH = 8, rows = 3;
        constexpr int qDim = qH * D, vDim = vH * D, qkvDim = 2 * qDim + vDim;
        constexpr int linStride = qkvDim + vDim + 2 * vH;
        std::vector<bf16> hLin(rows * linStride), hConvW(qkvDim * 4), hDtBias(vH);
        std::vector<float> hNormW(D), hALog(vH);
        for (auto& v : hLin) v = bf16(dist(rng) * 0.25f);
        for (auto& v : hConvW) v = bf16(dist(rng) * 0.25f);
        for (auto& v : hDtBias) v = bf16(dist(rng) * 0.25f);
        for (auto& v : hNormW) v = 0.5f + 0.1f * dist(rng);
        for (auto& v : hALog) v = -1.0f + 0.2f * dist(rng);
        auto* dLin = static_cast<bf16*>(arena.allocate(hLin.size() * 2));
        auto* dConvW = static_cast<bf16*>(arena.allocate(hConvW.size() * 2));
        auto* dDtBias = static_cast<bf16*>(arena.allocate(hDtBias.size() * 2));
        auto* dNormW = static_cast<float*>(arena.allocate(hNormW.size() * 4));
        auto* dALog = static_cast<float*>(arena.allocate(hALog.size() * 4));
        ctx.copy_sync(dLin, hLin.data(), hLin.size() * 2);
        ctx.copy_sync(dConvW, hConvW.data(), hConvW.size() * 2);
        ctx.copy_sync(dDtBias, hDtBias.data(), hDtBias.size() * 2);
        ctx.copy_sync(dNormW, hNormW.data(), hNormW.size() * 4);
        ctx.copy_sync(dALog, hALog.data(), hALog.size() * 4);

        GdnDecodeRowState batchStates[rows]{};
        GdnDecodeRowState refStates[rows]{};
        for (int r = 0; r < rows; ++r) {
            std::vector<float> s0(vH * D * D), c0(3 * qkvDim);
            for (auto& v : s0) v = dist(rng) * 0.1f;
            for (auto& v : c0) v = dist(rng) * 0.1f;
            batchStates[r].state = static_cast<float*>(arena.allocate(s0.size() * 4));
            batchStates[r].conv_state = static_cast<float*>(arena.allocate(c0.size() * 4));
            batchStates[r].conv_head = r;
            refStates[r].state = static_cast<float*>(arena.allocate(s0.size() * 4));
            refStates[r].conv_state = static_cast<float*>(arena.allocate(c0.size() * 4));
            refStates[r].conv_head = r;
            ctx.copy_sync(batchStates[r].state, s0.data(), s0.size() * 4);
            ctx.copy_sync(batchStates[r].conv_state, c0.data(), c0.size() * 4);
            ctx.copy_sync(refStates[r].state, s0.data(), s0.size() * 4);
            ctx.copy_sync(refStates[r].conv_state, c0.data(), c0.size() * 4);
        }
        auto* dOutBatch = static_cast<bf16*>(arena.allocate(rows * vDim * 2));
        auto* dOutRef = static_cast<bf16*>(arena.allocate(rows * vDim * 2));
        gdn_decode_rows_esimd_bf16(ctx, dLin, dConvW, dNormW, dALog, dDtBias,
                                   batchStates, dOutBatch, rows, qH, vH, 1e-6f, 0.0f, false, true);
        for (int r = 0; r < rows; ++r) {
            gdn_decode_esimd_bf16(ctx, dLin + static_cast<size_t>(r) * linStride,
                                  dConvW, dNormW, dALog, dDtBias,
                                  refStates[r].state, refStates[r].conv_state,
                                  dOutRef + static_cast<size_t>(r) * vDim,
                                  r, nullptr, qH, vH, 1e-6f, 0.0f, false, true);
        }
        ctx.sync_compute();
        std::vector<bf16> outB(rows * vDim), outR(rows * vDim);
        ctx.copy_sync(outB.data(), dOutBatch, outB.size() * 2);
        ctx.copy_sync(outR.data(), dOutRef, outR.size() * 2);
        if (std::memcmp(outB.data(), outR.data(), outB.size() * 2) != 0) {
            throw std::runtime_error("gdn_decode_rows_esimd_bf16 output bitwise mismatch");
        }
        std::printf("  [PASS] gdn_decode_rows_esimd_bf16 (rows=%d bitwise parity vs single-row)\n", rows);
    }

    // 11. Phase 3: hc_mix_reduce_bf16, hc_inject_add_bf16, generic HC grouped_rms/down_inject/up_mix
    {
        const int rows = 2, G = 4, D = 37;
        std::vector<bf16> hN(rows * G * D), hMix(rows * G * D), hY(rows * D), hH(rows * G * D);
        std::vector<float> hInjF(rows * G), hNormW(G * D);
        std::vector<bf16> hInjB(rows * G);
        for (auto& v : hN) v = bf16(dist(rng) * 0.5f);
        for (auto& v : hMix) v = bf16(dist(rng) * 0.5f);
        for (auto& v : hY) v = bf16(dist(rng) * 0.5f);
        for (auto& v : hH) v = bf16(dist(rng) * 0.5f);
        for (size_t i = 0; i < hInjF.size(); ++i) { hInjF[i] = 0.5f + 0.2f * dist(rng); hInjB[i] = bf16(hInjF[i]); }
        for (auto& v : hNormW) v = 0.1f * dist(rng);

        auto* dN = static_cast<bf16*>(arena.allocate(hN.size() * 2));
        auto* dMix = static_cast<bf16*>(arena.allocate(hMix.size() * 2));
        auto* dOut = static_cast<bf16*>(arena.allocate(rows * D * 2));
        auto* dH = static_cast<bf16*>(arena.allocate(hH.size() * 2));
        auto* dY = static_cast<bf16*>(arena.allocate(hY.size() * 2));
        auto* dInjF = static_cast<float*>(arena.allocate(hInjF.size() * 4));
        auto* dInjB = static_cast<bf16*>(arena.allocate(hInjB.size() * 2));
        auto* dNormW = static_cast<float*>(arena.allocate(hNormW.size() * 4));
        auto* dNormOut = static_cast<bf16*>(arena.allocate(hH.size() * 2));
        ctx.copy_sync(dN, hN.data(), hN.size() * 2);
        ctx.copy_sync(dMix, hMix.data(), hMix.size() * 2);
        ctx.copy_sync(dY, hY.data(), hY.size() * 2);
        ctx.copy_sync(dInjF, hInjF.data(), hInjF.size() * 4);
        ctx.copy_sync(dInjB, hInjB.data(), hInjB.size() * 2);
        ctx.copy_sync(dNormW, hNormW.data(), hNormW.size() * 4);

        for (bool sig : {false, true}) {
            hc_mix_reduce_bf16(ctx, dN, dMix, dOut, rows, D, G, sig);
            ctx.sync_compute();
            std::vector<bf16> got(rows * D);
            ctx.copy_sync(got.data(), dOut, got.size() * 2);
            for (int r = 0; r < rows; ++r) {
                for (int d = 0; d < D; ++d) {
                    float s = 0.0f;
                    for (int g = 0; g < G; ++g) {
                        size_t off = (static_cast<size_t>(r) * G + g) * D + d;
                        float m = static_cast<float>(hMix[off]);
                        if (sig) m = static_cast<float>(bf16(1.0f / (1.0f + std::exp(-m))));
                        s += m * static_cast<float>(hN[off]);
                    }
                    float ref = static_cast<float>(bf16(s / G));
                    if (std::fabs(static_cast<float>(got[r * D + d]) - ref) > 0.015f) {
                        throw std::runtime_error("hc_mix_reduce_bf16 mismatch");
                    }
                }
            }
        }
        ctx.copy_sync(dH, hH.data(), hH.size() * 2);
        hc_inject_add_bf16(ctx, dH, dY, dInjF, DType::F32, rows, D, G);
        hc_inject_add_bf16(ctx, dH, dY, dInjB, DType::BF16, rows, D, G);
        hc_inject_add_grouped_rms_norm_bf16(ctx, dH, nullptr, nullptr, dNormW, dNormOut, 1e-6f, rows, G, D, true);
        ctx.sync_compute();
        std::vector<bf16> gotH(hH.size()), gotN(hH.size());
        ctx.copy_sync(gotH.data(), dH, gotH.size() * 2);
        ctx.copy_sync(gotN.data(), dNormOut, gotN.size() * 2);
        for (int r = 0; r < rows; ++r) {
            for (int g = 0; g < G; ++g) {
                double sq = 0.0;
                for (int d = 0; d < D; ++d) {
                    size_t off = (static_cast<size_t>(r) * G + g) * D + d;
                    bf16 h1 = bf16(static_cast<float>(hH[off]) + hInjF[r * G + g] * static_cast<float>(hY[r * D + d]));
                    bf16 h2 = bf16(static_cast<float>(h1) + static_cast<float>(hInjB[r * G + g]) * static_cast<float>(hY[r * D + d]));
                    if (gotH[off] != h2) throw std::runtime_error("hc_inject_add_bf16 mismatch");
                    sq += static_cast<double>(static_cast<float>(h2)) * static_cast<float>(h2);
                }
                float inv = 1.0f / std::sqrt(static_cast<float>(sq / D) + 1e-6f);
                for (int d = 0; d < D; ++d) {
                    size_t off = (static_cast<size_t>(r) * G + g) * D + d;
                    float ref = static_cast<float>(gotH[off]) * inv * (1.0f + hNormW[g * D + d]);
                    if (std::fabs(static_cast<float>(gotN[off]) - ref) > 0.02f) {
                        throw std::runtime_error("hc_inject_add_grouped_rms_norm_bf16 odd D mismatch");
                    }
                }
            }
        }
        // Generic HC down_inject & up_mix (odd lowrank=19, groups=3, D=21)
        const int lr = 19, gg = 3, dd = 21, rr = 2;
        std::vector<bf16> gn(rr * gg * dd), gwd(lr * gg * dd), gwi(gg * gg * dd), gwu(gg * dd * lr);
        for (auto& v : gn) v = bf16(dist(rng) * 0.25f);
        for (auto& v : gwd) v = bf16(dist(rng) * 0.25f);
        for (auto& v : gwi) v = bf16(dist(rng) * 0.25f);
        for (auto& v : gwu) v = bf16(dist(rng) * 0.25f);
        auto* dGn = static_cast<bf16*>(arena.allocate(gn.size() * 2));
        auto* dGwd = static_cast<bf16*>(arena.allocate(gwd.size() * 2));
        auto* dGwi = static_cast<bf16*>(arena.allocate(gwi.size() * 2));
        auto* dGwu = static_cast<bf16*>(arena.allocate(gwu.size() * 2));
        auto* dGact = static_cast<bf16*>(arena.allocate((rr * lr + 4) * 2));
        auto* dGinj = static_cast<float*>(arena.allocate(rr * gg * 4));
        auto* dGx = static_cast<bf16*>(arena.allocate(rr * dd * 2));
        ctx.copy_sync(dGn, gn.data(), gn.size() * 2);
        ctx.copy_sync(dGwd, gwd.data(), gwd.size() * 2);
        ctx.copy_sync(dGwi, gwi.data(), gwi.size() * 2);
        ctx.copy_sync(dGwu, gwu.data(), gwu.size() * 2);
        hc_decode_down_inject_bf16(ctx, dGn, dGwd, dGwi, dGact + 1, dGinj, lr, dd, gg, rr);
        hc_decode_up_mix_bf16(ctx, dGact + 1, dGwu, dGn, dGx, lr, dd, gg, rr);
        ctx.sync_compute();
        std::vector<bf16> gotGact(rr * lr), gotGx(rr * dd);
        ctx.copy_sync(gotGact.data(), dGact + 1, gotGact.size() * 2);
        ctx.copy_sync(gotGx.data(), dGx, gotGx.size() * 2);
        for (int r = 0; r < rr; ++r) {
            for (int i = 0; i < lr; ++i) {
                float acc = 0.0f;
                for (int k = 0; k < gg * dd; ++k)
                    acc += static_cast<float>(gwd[i * gg * dd + k]) * static_cast<float>(gn[r * gg * dd + k]);
                float v = static_cast<float>(bf16(acc)) / gg;
                float ref = v / (1.0f + std::exp(-v));
                if (std::fabs(static_cast<float>(gotGact[r * lr + i]) - ref) > 0.02f) {
                    throw std::runtime_error("hc_decode_down_inject_bf16 generic mismatch");
                }
            }
            for (int d = 0; d < dd; ++d) {
                float mixs = 0.0f;
                for (int g = 0; g < gg; ++g) {
                    float acc = 0.0f;
                    for (int k = 0; k < lr; ++k)
                        acc += static_cast<float>(gwu[(g * dd + d) * lr + k]) * static_cast<float>(gotGact[r * lr + k]);
                    float u = static_cast<float>(bf16(acc));
                    float m = static_cast<float>(bf16(1.0f / (1.0f + std::exp(-u))));
                    mixs += m * static_cast<float>(gn[r * gg * dd + g * dd + d]);
                }
                if (std::fabs(static_cast<float>(gotGx[r * dd + d]) - mixs / gg) > 0.02f) {
                    throw std::runtime_error("hc_decode_up_mix_bf16 generic mismatch");
                }
            }
        }
        std::printf("  [PASS] Phase 3 HC ops (mix_reduce, inject_add, generic grouped_rms/down_inject/up_mix)\n");
    }

    // 12. Phase 3: moe_ordered_accumulate_rows_bf16 + moe_merge_compact_down_q36_f32
    {
        const int T = 3, topK = 4, H = 53;
        std::vector<float> hDown(T * topK * H), hW(T * topK), hCpu(2 * H);
        std::vector<bf16> hSh(T * H), hSg(T);
        for (auto& v : hDown) v = dist(rng) * 0.5f;
        for (auto& v : hW) v = 0.25f + 0.1f * dist(rng);
        for (auto& v : hCpu) v = dist(rng) * 0.5f;
        for (auto& v : hSh) v = bf16(dist(rng) * 0.5f);
        for (auto& v : hSg) v = bf16(dist(rng));
        auto* dDown = static_cast<float*>(arena.allocate(hDown.size() * 4));
        auto* dW = static_cast<float*>(arena.allocate(hW.size() * 4));
        auto* dCpu = static_cast<float*>(arena.allocate(hCpu.size() * 4));
        auto* dSh = static_cast<bf16*>(arena.allocate(hSh.size() * 2));
        auto* dSg = static_cast<bf16*>(arena.allocate(hSg.size() * 2));
        auto* dY = static_cast<bf16*>(arena.allocate(T * H * 2));
        ctx.copy_sync(dDown, hDown.data(), hDown.size() * 4);
        ctx.copy_sync(dW, hW.data(), hW.size() * 4);
        ctx.copy_sync(dCpu, hCpu.data(), hCpu.size() * 4);
        ctx.copy_sync(dSh, hSh.data(), hSh.size() * 2);
        ctx.copy_sync(dSg, hSg.data(), hSg.size() * 2);

        MoeCpuHostRowsDesc hr[3]{};
        for (int t = 0; t < T; ++t) {
            hr[t].values = dCpu;
            hr[t].rows = 2;
            hr[t].rank_to_row[1] = (t % 2);
            hr[t].has_host_weights = 1;
            for (int k = 0; k < topK; ++k) hr[t].host_weights[k] = hW[t * topK + k];
        }
        moe_ordered_accumulate_rows_bf16(ctx, dDown, nullptr, dY, T, topK, H, dSh, dSg, hr);
        ctx.sync_compute();
        std::vector<bf16> gotY(T * H);
        ctx.copy_sync(gotY.data(), dY, gotY.size() * 2);
        for (int t = 0; t < T; ++t) {
            float ga = 1.0f / (1.0f + std::exp(-static_cast<float>(hSg[t])));
            for (int d = 0; d < H; ++d) {
                float acc = 0.0f;
                for (int k = 0; k < topK; ++k) {
                    int cr = hr[t].rank_to_row[k];
                    float val = (cr >= 0) ? hCpu[cr * H + d] : hDown[(t * topK + k) * H + d];
                    acc += hW[t * topK + k] * val;
                }
                bf16 r = bf16(acc);
                float ref = static_cast<float>(bf16(static_cast<float>(r) + ga * static_cast<float>(hSh[t * H + d])));
                if (std::fabs(static_cast<float>(gotY[t * H + d]) - ref) > 0.02f) {
                    throw std::runtime_error("moe_ordered_accumulate_rows_bf16 mismatch");
                }
            }
        }

        // Q36 compact merge
        const int acts = 4, Hm = 32, tm = 2, km = 2;
        std::vector<float> hMd(acts * Hm), hMw(tm * km, 0.5f);
        for (auto& v : hMd) v = dist(rng) * 0.5f;
        std::vector<int> hTok = {0, 1, 0, 1};
        std::vector<int> hInv = {0, 2, 1, 3};
        auto* dMd = static_cast<float*>(arena.allocate(hMd.size() * 4));
        auto* dMw = static_cast<float*>(arena.allocate(hMw.size() * 4));
        auto* dTok = static_cast<int*>(arena.allocate(hTok.size() * 4));
        auto* dInv = static_cast<int*>(arena.allocate(hInv.size() * 4));
        auto* dSum = static_cast<int64_t*>(arena.allocate(tm * Hm * 8));
        auto* dBad = static_cast<int*>(arena.allocate(4));
        ctx.copy_sync(dMd, hMd.data(), hMd.size() * 4);
        ctx.copy_sync(dMw, hMw.data(), hMw.size() * 4);
        ctx.copy_sync(dTok, hTok.data(), hTok.size() * 4);
        ctx.copy_sync(dInv, hInv.data(), hInv.size() * 4);
        ctx.sycl_queue().memset(dSum, 0, tm * Hm * 8);
        ctx.sycl_queue().memset(dBad, 0, 4);
        moe_merge_compact_down_q36_f32(ctx, dMd, dTok, dInv, dMw, dSum, dBad, 0, acts, km, Hm);
        ctx.sync_compute();
        std::vector<int64_t> gotSum(tm * Hm);
        int gotBad = -1;
        ctx.copy_sync(gotSum.data(), dSum, gotSum.size() * 8);
        ctx.copy_sync(&gotBad, dBad, 4);
        if (gotBad != 0) throw std::runtime_error("moe_merge_compact_down_q36_f32 unexpected invalid");
        for (int t = 0; t < tm; ++t) {
            for (int j = 0; j < Hm; ++j) {
                int64_t ref = 0;
                for (int k = 0; k < km; ++k) {
                    int p = hInv[t * km + k];
                    ref += static_cast<int64_t>(std::nearbyint(0.5f * hMd[p * Hm + j] * 68719476736.0f));
                }
                if (std::llabs(gotSum[t * Hm + j] - ref) > 1) {
                    throw std::runtime_error("moe_merge_compact_down_q36_f32 sum mismatch");
                }
            }
        }
        std::printf("  [PASS] moe_ordered_accumulate_rows_bf16 & moe_merge_compact_down_q36_f32\n");
    }

    // 13. Phase 3: quantize_q8_64_bf16 & fused_gate_up_swiglu_f32_to_16
    {
        const size_t nblk = 6;
        std::vector<bf16> hIn(nblk * 64);
        for (auto& v : hIn) v = bf16(dist(rng) * 3.0f);
        for (int i = 0; i < 64; ++i) hIn[64 + i] = bf16(0.0f); // zero block
        hIn[2 * 64 + 7] = bf16(std::numeric_limits<float>::quiet_NaN());
        hIn[2 * 64 + 9] = bf16(std::numeric_limits<float>::infinity());
        // Extreme finite BF16 max + exact half-tie (63.5 -> 64) in block 3
        for (int i = 0; i < 64; ++i) hIn[3 * 64 + i] = bf16(0.0f);
        auto bf16_from_bits = [](uint16_t b) { bf16 v; std::memcpy(&v, &b, 2); return v; };
        hIn[3 * 64 + 0] = bf16_from_bits(0x7f7fu);
        hIn[3 * 64 + 1] = bf16_from_bits(0xff7fu);
        hIn[3 * 64 + 2] = bf16_from_bits(0x7effu);
        hIn[3 * 64 + 3] = bf16_from_bits(0xfeffu);
        hIn[3 * 64 + 4] = bf16_from_bits(0x7f80u);
        hIn[3 * 64 + 5] = bf16_from_bits(0x7fc1u);
        std::vector<int> hSel = {0, -1, 1}; // 2 blocks/rank -> rank 1 (blocks 2,3) skipped
        auto* dIn = static_cast<bf16*>(arena.allocate(hIn.size() * 2));
        auto* dQ8 = static_cast<int8_t*>(arena.allocate(hIn.size()));
        auto* dSc = static_cast<float*>(arena.allocate(nblk * 4));
        auto* dSel = static_cast<int*>(arena.allocate(hSel.size() * 4));
        ctx.copy_sync(dIn, hIn.data(), hIn.size() * 2);
        ctx.copy_sync(dSel, hSel.data(), hSel.size() * 4);
        ctx.sycl_queue().memset(dQ8, 0x55, hIn.size());
        quantize_q8_64_bf16(ctx, dIn, dQ8, dSc, nblk, dSel, 2);
        ctx.sync_compute();
        std::vector<int8_t> gotQ(hIn.size());
        std::vector<float> gotS(nblk);
        ctx.copy_sync(gotQ.data(), dQ8, gotQ.size());
        ctx.copy_sync(gotS.data(), dSc, gotS.size() * 4);
        if (gotQ[2 * 64] != 0x55) throw std::runtime_error("quantize_q8_64_bf16 did not skip masked rank");
        if (gotS[1] != 0.0f || gotQ[64] != 0) throw std::runtime_error("quantize_q8_64_bf16 zero block mismatch");
        quantize_q8_64_bf16(ctx, dIn, dQ8, dSc, nblk);
        ctx.sync_compute();
        ctx.copy_sync(gotQ.data(), dQ8, gotQ.size());
        ctx.copy_sync(gotS.data(), dSc, gotS.size() * 4);
        if (gotQ[2 * 64 + 7] != 0 || gotQ[2 * 64 + 9] != 0) {
            throw std::runtime_error("quantize_q8_64_bf16 NaN/Inf not zeroed");
        }
        if (gotQ[3 * 64 + 0] != 127 || gotQ[3 * 64 + 1] != -127 ||
            gotQ[3 * 64 + 2] != 64  || gotQ[3 * 64 + 3] != -64  ||
            gotQ[3 * 64 + 4] != 0   || gotQ[3 * 64 + 5] != 0) {
            throw std::runtime_error("quantize_q8_64_bf16 extreme max/half-tie mismatch");
        }
        for (size_t b = 0; b < nblk; ++b) {
            float mx = 0.0f;
            for (int i = 0; i < 64; ++i) {
                float f = static_cast<float>(hIn[b * 64 + i]);
                if (std::isfinite(f)) mx = std::max(mx, std::fabs(f));
            }
            if (std::fabs(gotS[b] - mx / 127.0f) > 1e-6f) throw std::runtime_error("quantize_q8_64_bf16 scale mismatch");
        }

        // fused_gate_up_swiglu_f32_to_16 (BF16 & F16)
        const int r = 3, inter = 71;
        std::vector<float> hGu(r * 2 * inter);
        for (auto& v : hGu) v = dist(rng) * 2.0f;
        auto* dGu = static_cast<float*>(arena.allocate(hGu.size() * 4));
        auto* dOB = static_cast<bf16*>(arena.allocate(r * inter * 2));
        auto* dOH = static_cast<f16*>(arena.allocate(r * inter * 2));
        ctx.copy_sync(dGu, hGu.data(), hGu.size() * 4);
        fused_gate_up_swiglu_f32_to_16(ctx, dGu, dOB, DType::BF16, r, inter);
        fused_gate_up_swiglu_f32_to_16(ctx, dGu, dOH, DType::F16, r, inter);
        ctx.sync_compute();
        std::vector<bf16> gotOB(r * inter);
        std::vector<f16> gotOH(r * inter);
        ctx.copy_sync(gotOB.data(), dOB, gotOB.size() * 2);
        ctx.copy_sync(gotOH.data(), dOH, gotOH.size() * 2);
        for (int i = 0; i < r; ++i) {
            for (int j = 0; j < inter; ++j) {
                float g = hGu[i * 2 * inter + j];
                float u = hGu[i * 2 * inter + inter + j];
                float ref = (g / (1.0f + std::exp(-g))) * u;
                if (std::fabs(static_cast<float>(gotOB[i * inter + j]) - ref) > 0.03f ||
                    std::fabs(static_cast<float>(gotOH[i * inter + j]) - ref) > 0.02f) {
                    throw std::runtime_error("fused_gate_up_swiglu_f32_to_16 mismatch");
                }
            }
        }
        std::printf("  [PASS] quantize_q8_64_bf16 & fused_gate_up_swiglu_f32_to_16 (BF16 + F16)\n");
    }
    // 35B-A3B geometry coverage: HC (D=2048, L=256, G=4) + Router Softmax Top-K (256 experts, top_k=8) Eager + L0
    {
        constexpr int D = 2048, G = 4, K = G * D, L = 256, E = 256, TopK = 8;
        constexpr float eps = 1e-6f;
        std::vector<bf16> hH0(K), hY(D), hWd(static_cast<size_t>(L) * K), hWi(static_cast<size_t>(G) * K),
                          hWu(static_cast<size_t>(K) * L), hRs(2 * E);
        std::vector<float> hNw(K), hIj(G);
        fill_bf16(hH0, 9101, -1.0f, 1.0f);
        fill_bf16(hY,  9102, -1.0f, 1.0f);
        fill_bf16(hWd, 9103, -0.08f, 0.08f);
        fill_bf16(hWi, 9104, -0.08f, 0.08f);
        fill_bf16(hWu, 9105, -0.08f, 0.08f);
        fill_bf16(hRs, 9106, -3.0f, 3.0f);
        fill_f32(hNw,  9107, -0.2f, 0.2f);
        fill_f32(hIj,  9108, 0.1f, 1.9f);
        hRs[17] = hRs[123] = bf16(4.5f); // tie-break test: 17 must beat 123

        auto* dHe = static_cast<bf16*>(arena.allocate(K * 2));
        auto* dHl = static_cast<bf16*>(arena.allocate(K * 2));
        auto* dY  = static_cast<bf16*>(arena.allocate(D * 2));
        auto* dIj = static_cast<float*>(arena.allocate(G * 4));
        auto* dNw = static_cast<float*>(arena.allocate(K * 4));
        auto* dWd = static_cast<bf16*>(arena.allocate(hWd.size() * 2));
        auto* dWi = static_cast<bf16*>(arena.allocate(hWi.size() * 2));
        auto* dWu = static_cast<bf16*>(arena.allocate(hWu.size() * 2));
        auto* dNe = static_cast<bf16*>(arena.allocate(K * 2));
        auto* dNl = static_cast<bf16*>(arena.allocate(K * 2));
        auto* dAe = static_cast<bf16*>(arena.allocate(L * 2));
        auto* dAl = static_cast<bf16*>(arena.allocate(L * 2));
        auto* dIe = static_cast<float*>(arena.allocate(G * 4));
        auto* dIl = static_cast<float*>(arena.allocate(G * 4));
        auto* dXe = static_cast<bf16*>(arena.allocate(D * 2));
        auto* dXl = static_cast<bf16*>(arena.allocate(D * 2));
        auto* dRs = static_cast<bf16*>(arena.allocate(hRs.size() * 2));
        auto* dIdE = static_cast<int*>(arena.allocate(2 * TopK * 4));
        auto* dIdL = static_cast<int*>(arena.allocate(2 * TopK * 4));
        auto* dWtE = static_cast<float*>(arena.allocate(2 * TopK * 4));
        auto* dWtL = static_cast<float*>(arena.allocate(2 * TopK * 4));

        ctx.copy_sync(dHe, hH0.data(), K * 2);
        ctx.copy_sync(dHl, hH0.data(), K * 2);
        ctx.copy_sync(dY,  hY.data(),  D * 2);
        ctx.copy_sync(dIj, hIj.data(), G * 4);
        ctx.copy_sync(dNw, hNw.data(), K * 4);
        ctx.copy_sync(dWd, hWd.data(), hWd.size() * 2);
        ctx.copy_sync(dWi, hWi.data(), hWi.size() * 2);
        ctx.copy_sync(dWu, hWu.data(), hWu.size() * 2);
        ctx.copy_sync(dRs, hRs.data(), hRs.size() * 2);

        hc_inject_add_grouped_rms_norm_bf16(ctx, dHe, dY, dIj, dNw, dNe, eps, 1, G, D, true);
        hc_decode_down_inject_bf16(ctx, dNe, dWd, dWi, dAe, dIe, L, D, G, 1);
        hc_decode_up_mix_bf16(ctx, dAe, dWu, dNe, dXe, L, D, G, 1);
        router_softmax_topk256_bf16(ctx, dRs, dIdE, dWtE, 2, TopK, true);
        ctx.sync_compute();

        run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
            l0::append_hc_inject_add_grouped_rms_norm_bf16_l0(ctx, cl, dHl, dY, dIj, dNw, dNl, eps, 1, G, D, true);
            ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "hc35 b1");
            l0::append_hc_decode_down_inject_bf16_l0(ctx, cl, dNl, dWd, dWi, dAl, dIl, L, D, G, 1);
            ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "hc35 b2");
            l0::append_hc_decode_up_mix_bf16_l0(ctx, cl, dAl, dWu, dNl, dXl, L, D, G, 1);
            ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "hc35 b3");
            return l0::append_router_softmax_topk256_bf16_l0(ctx, cl, dRs, dIdL, dWtL, 2, TopK, true);
        });

        std::vector<bf16> gXe(D), gXl(D);
        std::vector<int> gIdE(2 * TopK), gIdL(2 * TopK);
        std::vector<float> gWtE(2 * TopK), gWtL(2 * TopK);
        ctx.copy_sync(gXe.data(), dXe, D * 2);
        ctx.copy_sync(gXl.data(), dXl, D * 2);
        ctx.copy_sync(gIdE.data(), dIdE, 2 * TopK * 4);
        ctx.copy_sync(gIdL.data(), dIdL, 2 * TopK * 4);
        ctx.copy_sync(gWtE.data(), dWtE, 2 * TopK * 4);
        ctx.copy_sync(gWtL.data(), dWtL, 2 * TopK * 4);
        check_true(std::memcmp(gXe.data(), gXl.data(), D * 2) == 0, "HC 2048/256 Eager==L0");
        check_true(std::memcmp(gIdE.data(), gIdL.data(), 2 * TopK * 4) == 0, "TopK256 ids Eager==L0");
        check_true(std::memcmp(gWtE.data(), gWtL.data(), 2 * TopK * 4) == 0, "TopK256 weights Eager==L0");
        // Verify CPU reference for token 0 & token 1 of TopK256
        for (int t = 0; t < 2; ++t) {
            float mx = -1e30f;
            for (int e = 0; e < E; ++e) mx = std::max(mx, static_cast<float>(hRs[t * E + e]));
            std::vector<std::pair<float, int>> sc(E);
            double sum = 0.0;
            for (int e = 0; e < E; ++e) {
                float p = std::exp(static_cast<float>(hRs[t * E + e]) - mx);
                sc[e] = {p, e};
                sum += p;
            }
            for (auto& kv : sc) kv.first /= static_cast<float>(sum);
            std::stable_sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            float ts = 0.0f;
            for (int k = 0; k < TopK; ++k) ts += sc[k].first;
            for (int k = 0; k < TopK; ++k) {
                check_true(gIdE[t * TopK + k] == sc[k].second, "TopK256 id matches CPU ref");
                check_true(std::fabs(gWtE[t * TopK + k] - sc[k].first / ts) <= 1e-4f, "TopK256 weight matches CPU ref");
            }
        }
        std::printf("  [PASS] 35B-A3B HC (D=2048, L=256) & Router TopK256 (Eager + L0, 0 errors)\n");
    }

    // Sub-test 7: append_copy_row_by_ctrl_bf16_l0 (rows=1 and rows=2, zero spill)
    {
        constexpr int RowElems = 128;
        constexpr int Cap = 16;
        std::vector<bf16> hSrc(2 * RowElems);
        for (int i = 0; i < 2 * RowElems; ++i) {
            hSrc[i] = bf16(static_cast<float>(i % 97) * 0.125f - 3.0f);
        }
        std::vector<bf16> hZero(Cap * RowElems, bf16(0.0f));
        DeviceArena arena(ctx, 256 * 1024);
        auto* dSrc = static_cast<bf16*>(arena.allocate(2 * RowElems * sizeof(bf16)));
        auto* dDst = static_cast<bf16*>(arena.allocate(Cap * RowElems * sizeof(bf16)));
        auto* dCtrl = static_cast<GraphControl*>(arena.allocate(sizeof(GraphControl)));
        ctx.copy_sync(dSrc, hSrc.data(), hSrc.size() * sizeof(bf16));
        ctx.copy_sync(dDst, hZero.data(), hZero.size() * sizeof(bf16));
        GraphControl ctrl{};
        ctrl.step = 5;
        ctrl.seq_len = 7;
        ctx.copy_sync(dCtrl, &ctrl, sizeof(ctrl));

        run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
            return l0::append_copy_row_by_ctrl_bf16_l0(ctx, cl, dSrc, dDst, dCtrl, RowElems, 2, 0);
        });
        std::vector<bf16> hOut(Cap * RowElems);
        ctx.copy_sync(hOut.data(), dDst, hOut.size() * sizeof(bf16));
        check_true(std::memcmp(&hOut[5 * RowElems], &hSrc[0], 2 * RowElems * sizeof(bf16)) == 0,
                   "copy_row_by_ctrl_bf16_l0 rows=2 mismatch");
        check_true(std::memcmp(&hOut[4 * RowElems], &hZero[0], RowElems * sizeof(bf16)) == 0,
                   "copy_row_by_ctrl_bf16_l0 touched preceding row");
        check_true(std::memcmp(&hOut[7 * RowElems], &hZero[0], RowElems * sizeof(bf16)) == 0,
                   "copy_row_by_ctrl_bf16_l0 touched following row");
        std::printf("  [PASS] copy_row_by_ctrl_bf16_l0 (rows=2, exact match)\n");
    }

    // 15. Fused 2-step sequential GDN decode (exact parity vs 2x 1-step GDN decode)
    {
        constexpr int Q = 16, V = 32, D = 128;
        const int qkv = (2 * Q + V) * D;
        const int vdim = V * D;
        const int stride = qkv + vdim + 2 * V;
        std::vector<bf16> hLin(2 * stride), hCw(qkv * 4), hDt(V);
        std::vector<float> hNw(D), hAl(V), hSt(V * D * D), hCv(3 * qkv);
        fill_bf16(hLin, 15001, -0.5f, 0.5f);
        fill_bf16(hCw,  15002, -0.3f, 0.3f);
        fill_bf16(hDt,  15003, -0.5f, 0.5f);
        fill_f32(hNw,   15004, 0.5f, 1.5f);
        fill_f32(hAl,   15005, -2.0f, 0.0f);
        fill_f32(hSt,   15006, -0.2f, 0.2f);
        fill_f32(hCv,   15007, -0.5f, 0.5f);

        DeviceArena g_arena(ctx, 24 * 1024 * 1024);
        auto* dLin = static_cast<bf16*>(g_arena.allocate(hLin.size() * 2));
        auto* dCw  = static_cast<bf16*>(g_arena.allocate(hCw.size() * 2));
        auto* dDt  = static_cast<bf16*>(g_arena.allocate(hDt.size() * 2));
        auto* dNw  = static_cast<float*>(g_arena.allocate(hNw.size() * 4));
        auto* dAl  = static_cast<float*>(g_arena.allocate(hAl.size() * 4));
        auto* dSt1 = static_cast<float*>(g_arena.allocate(hSt.size() * 4));
        auto* dCv1 = static_cast<float*>(g_arena.allocate(hCv.size() * 4));
        auto* dSt2 = static_cast<float*>(g_arena.allocate(hSt.size() * 4));
        auto* dCv2 = static_cast<float*>(g_arena.allocate(hCv.size() * 4));
        auto* dO1  = static_cast<bf16*>(g_arena.allocate(2 * vdim * 2));
        auto* dO2  = static_cast<bf16*>(g_arena.allocate(2 * vdim * 2));
        auto* dHead = static_cast<int*>(g_arena.allocate(8));
        int hHead[2] = {1, 2};
        ctx.copy_sync(dLin, hLin.data(), hLin.size() * 2);
        ctx.copy_sync(dCw,  hCw.data(),  hCw.size() * 2);
        ctx.copy_sync(dDt,  hDt.data(),  hDt.size() * 2);
        ctx.copy_sync(dNw,  hNw.data(),  hNw.size() * 4);
        ctx.copy_sync(dAl,  hAl.data(),  hAl.size() * 4);
        ctx.copy_sync(dSt1, hSt.data(),  hSt.size() * 4);
        ctx.copy_sync(dCv1, hCv.data(),  hCv.size() * 4);
        ctx.copy_sync(dSt2, hSt.data(),  hSt.size() * 4);
        ctx.copy_sync(dCv2, hCv.data(),  hCv.size() * 4);
        ctx.copy_sync(dHead, hHead, sizeof(hHead));

        run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
            l0::append_gdn_decode_esimd_bf16_l0(ctx, cl, dLin, dCw, dNw, dAl, dDt, dSt1, dCv1, dO1, 0, &dHead[0], Q, V, 1e-6f, 0.0f, true, true);
            ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "gdn1 b");
            return l0::append_gdn_decode_esimd_bf16_l0(ctx, cl, dLin + stride, dCw, dNw, dAl, dDt, dSt1, dCv1, dO1 + vdim, 0, &dHead[1], Q, V, 1e-6f, 0.0f, true, true);
        });
        run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
            return l0::append_gdn_decode_2step_esimd_bf16_l0(ctx, cl, dLin, dCw, dNw, dAl, dDt, dSt2, dCv2, dO2, 0, &dHead[0], Q, V, 1e-6f, 0.0f, true, true);
        });

        std::vector<bf16> o1(2 * vdim), o2(2 * vdim);
        std::vector<float> s1(hSt.size()), s2(hSt.size()), c1(hCv.size()), c2(hCv.size());
        ctx.copy_sync(o1.data(), dO1, o1.size() * 2);
        ctx.copy_sync(o2.data(), dO2, o2.size() * 2);
        ctx.copy_sync(s1.data(), dSt1, s1.size() * 4);
        ctx.copy_sync(s2.data(), dSt2, s2.size() * 4);
        ctx.copy_sync(c1.data(), dCv1, c1.size() * 4);
        ctx.copy_sync(c2.data(), dCv2, c2.size() * 4);
        int errs = 0;
        for (size_t i = 0; i < o1.size(); ++i) {
            if (std::abs(static_cast<float>(o1[i]) - static_cast<float>(o2[i])) > 1e-3f) ++errs;
        }
        for (size_t i = 0; i < s1.size(); ++i) {
            if (std::abs(s1[i] - s2[i]) > 1e-5f) ++errs;
        }
        for (size_t i = 0; i < c1.size(); ++i) {
            if (c1[i] != c2[i]) ++errs;
        }
        check_true(errs == 0, "gdn_decode_2step_esimd_bf16_l0 parity mismatch");

        // Also verify out-of-place state_in -> state for both 1-step and 2-step eager APIs (MTP rollback path).
        auto* dStRef = static_cast<float*>(arena.allocate(hSt.size() * 4));
        ctx.copy_sync(dStRef, hSt.data(), hSt.size() * 4);
        ctx.sycl_queue().memset(dSt2, 0, hSt.size() * 4);
        ctx.copy_sync(dCv2, hCv.data(), hCv.size() * 4);
        gdn_decode_2step_esimd_bf16(ctx, dLin, dCw, dNw, dAl, dDt, dSt2, dCv2, dO2, 1, nullptr, Q, V, 1e-6f, 0.0f, true, true, dStRef);
        ctx.sync_compute();
        ctx.copy_sync(o2.data(), dO2, o2.size() * 2);
        ctx.copy_sync(s2.data(), dSt2, s2.size() * 4);
        ctx.copy_sync(c2.data(), dCv2, c2.size() * 4);
        for (size_t i = 0; i < o1.size(); ++i) {
            if (std::abs(static_cast<float>(o1[i]) - static_cast<float>(o2[i])) > 1e-3f) ++errs;
        }
        for (size_t i = 0; i < s1.size(); ++i) {
            if (std::abs(s1[i] - s2[i]) > 1e-5f) ++errs;
        }
        for (size_t i = 0; i < c1.size(); ++i) {
            if (c1[i] != c2[i]) ++errs;
        }
        // Verify 1-step out-of-place state_in -> state matches in-place 1-step.
        ctx.copy_sync(dSt1, hSt.data(), hSt.size() * 4);
        ctx.copy_sync(dCv1, hCv.data(), hCv.size() * 4);
        ctx.sycl_queue().memset(dSt2, 0, hSt.size() * 4);
        ctx.copy_sync(dCv2, hCv.data(), hCv.size() * 4);
        gdn_decode_esimd_bf16(ctx, dLin, dCw, dNw, dAl, dDt, dSt1, dCv1, dO1, 1, nullptr, Q, V, 1e-6f, 0.0f, true, true);
        gdn_decode_esimd_bf16(ctx, dLin, dCw, dNw, dAl, dDt, dSt2, dCv2, dO2, 1, nullptr, Q, V, 1e-6f, 0.0f, true, true, dStRef);
        ctx.sync_compute();
        ctx.copy_sync(o1.data(), dO1, vdim * 2);
        ctx.copy_sync(o2.data(), dO2, vdim * 2);
        ctx.copy_sync(s1.data(), dSt1, s1.size() * 4);
        ctx.copy_sync(s2.data(), dSt2, s2.size() * 4);
        for (size_t i = 0; i < static_cast<size_t>(vdim); ++i) {
            if (o1[i] != o2[i]) ++errs;
        }
        for (size_t i = 0; i < s1.size(); ++i) {
            if (s1[i] != s2[i]) ++errs;
        }
        check_true(errs == 0, "gdn_decode out-of-place state_in parity mismatch");
        std::printf("  [PASS] gdn_decode_2step & out-of-place state_in (exact parity vs 1-step, 0 errors)\n");
    }
}

// Neither projection may silently route an integer (e.g. 2) through a bool overload.
template<class T>
concept AcceptsRoutedMode = requires(Context& ctx, ze_command_list_handle_t cl, T mode) {
    l0::append_moe_nf4_nested256_gate_up_swiglu_routed_bf16_l0(
        ctx, cl, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 2, 8, 2048, 512, mode);
} || requires(Context& ctx, ze_command_list_handle_t cl, T mode) {
    l0::append_moe_nf4_nested256_down_to_rank_routed_f32_l0(
        ctx, cl, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 2, 8, 512, 2048, mode);
};
static_assert(!AcceptsRoutedMode<bool>);
static_assert(!AcceptsRoutedMode<int>);

// Sparse NF4 rows contain exactly one +1 or -1. Unit nested scales make
// Gate, Up and Down independent CPU lookups, including BF16 rounding at h.
template<int H, int I>
void test_pair_replay(Context& ctx) {
    constexpr int K = 8, N = 2 * K;
    DeviceArena arena(ctx, 32 * 1024 * 1024);
    auto* ids = static_cast<int*>(arena.allocate(N * sizeof(int)));
    auto* map = static_cast<int*>(arena.allocate(N * sizeof(int)));
    auto* codes = static_cast<uint8_t*>(arena.allocate(2 * I * H / 64));
    auto* zeros = static_cast<float*>(arena.allocate(256 * sizeof(float)));
    auto* x = static_cast<bf16*>(arena.allocate(2 * H * sizeof(bf16)));
    auto* h = static_cast<bf16*>(arena.allocate(N * I * sizeof(bf16)));
    auto* y = static_cast<float*>(arena.allocate(N * H * sizeof(float)));
    auto* slots = static_cast<MoeNf4NestedSlotDesc*>(arena.allocate(N * sizeof(MoeNf4NestedSlotDesc)));
    ctx.sycl_queue().memset(codes, 0, 2 * I * H / 64);
    ctx.sycl_queue().memset(zeros, 0, 256 * sizeof(float)).wait_and_throw();
    std::vector<MoeNf4NestedSlotDesc> desc(N);
    auto col = [](int s, int r, int width) { return (s * 101 + r * 37 + r / 64) % width; };
    auto sign = [](int s, int r) { return ((s + r / 3) & 1) ? -1 : 1; };
    auto matrix = [&](int s, int rows, int width) {
        std::vector<uint8_t> w(rows * width / 2, 0x77);
        for (int r = 0; r < rows; ++r) {
            const int k = col(s, r, width);
            const int nib = sign(s, r) > 0 ? 15 : 0;
            w[(r * width + k) / 2] = uint8_t((k & 1) ? 0x70 | nib : (nib << 4) | 7);
        }
        auto* p = static_cast<uint8_t*>(arena.allocate(w.size()));
        ctx.copy_sync(p, w.data(), w.size());
        return p;
    };
    for (int s = 0; s < N; ++s) {
        desc[s].gate_up_packed = matrix(s, 2 * I, H);
        desc[s].down_packed = matrix(s, H, I);
        desc[s].gate_up_nested = {codes, zeros, zeros, 1.f, 256};
        desc[s].down_nested = desc[s].gate_up_nested;
    }
    ctx.copy_sync(slots, desc.data(), N * sizeof(desc[0]));
    std::mt19937 rng(72513);
    std::vector<int> route(N), resident(N);
    std::vector<bf16> input(2 * H), got_h(N * I);
    std::vector<float> got_y(N * H);
    int runs = 0;
    using Mode = l0::RoutedMoeMode;
    auto exercise = [&](int tokens, int top, Mode request, bool duplicates) {
        const bool supported = H == 2048 && I == 512 && tokens == 2 && top == K;
        const bool pair = supported && request == Mode::Pair;
        const bool gc2 = supported && request == Mode::TileCachedL1L2;
        GraphBuilder gb(ctx, arena);
        gb.custom_l0_node({}, {}, [&](ze_command_list_handle_t cl, const auto&, const auto&) {
            auto gu = l0::append_moe_nf4_nested256_gate_up_swiglu_routed_bf16_l0(
                ctx, cl, slots, map, ids, zeros, x, h, tokens, top, H, I, request);
            ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "pair replay barrier");
            auto dn = l0::append_moe_nf4_nested256_down_to_rank_routed_f32_l0(
                ctx, cl, slots, map, ids, zeros, h, y, tokens, top, I, H, request);
            check_true(gu == (gc2 ? "esimd_moe_n256_gu_gc2_77" :
                              pair ? "esimd_moe_n256_gu_pair" : "esimd_moe_n256_gu_routed") &&
                       dn == (gc2 ? "esimd_moe_n256_down_gc2_77" :
                              pair ? "esimd_moe_n256_down_pair" : "esimd_moe_n256_down_routed_f32"),
                       "routed projection dispatch");
        }, "paired projections");
        auto graph = gb.compile(false, false);
        for (int pass = 0; pass < ((pair || gc2) ? 4 : 1); ++pass) {
            for (int overlap = 0; overlap <= (tokens == 2 && top == K && request != Mode::Slot ? K : 0); ++overlap) {
                std::iota(route.begin(), route.end(), 0);
                std::iota(resident.begin(), resident.end(), 0);
                std::shuffle(resident.begin(), resident.end(), rng);
                for (int j = 0; j < overlap; ++j) route[K + j] = j;
                if (pass) std::shuffle(route.begin() + K, route.end(), rng);
                if (pass == 2) for (int& s : resident) if (rng() & 1) s = -1;
                if (pass == 3) std::fill(resident.begin(), resident.end(), -1);
                // Duplicates violate the pairing contract. All per-slot modes
                // must still compute each rank, including both duplicated rows.
                if (duplicates) route[1] = route[K] = route[K + 1] = route[0];
                for (auto& v : input) v = bf16(float(1 + rng() % 4));
                std::fill(got_h.begin(), got_h.end(), bf16(-128.f));
                std::fill(got_y.begin(), got_y.end(), -129.f);
                ctx.copy_sync(ids, route.data(), N * sizeof(int));
                ctx.copy_sync(map, resident.data(), N * sizeof(int));
                ctx.copy_sync(x, input.data(), input.size() * sizeof(bf16));
                ctx.copy_sync(h, got_h.data(), got_h.size() * sizeof(bf16));
                ctx.copy_sync(y, got_y.data(), got_y.size() * sizeof(float));
                graph.replay(true);
                ctx.copy_sync(got_h.data(), h, got_h.size() * sizeof(bf16));
                ctx.copy_sync(got_y.data(), y, got_y.size() * sizeof(float));
                for (int j = 0; j < N; ++j) {
                    const int s = j < tokens * top ? resident[route[j]] : -1;
                    float ref[I];
                    for (int r = 0; r < I; ++r) {
                        ref[r] = -128.f;
                        if (s >= 0) {
                            auto dot = [&](int row) {
                                return sign(s, row) * float(input[j / top * H + col(s, row, H)]);
                            };
                            const float g = dot(r);
                            ref[r] = float(bf16(g / (1.f + std::exp(-g)) * dot(r + I)));
                        }
                        check_true(float(got_h[j * I + r]) == ref[r], "Gate+Up CPU oracle / cold sentinel");
                    }
                    for (int r = 0; r < H; ++r) {
                        const float expected = s < 0 ? -129.f : sign(s, r) * ref[col(s, r, I)];
                        check_true(got_y[j * H + r] == expected, "Down replay / cold sentinel");
                    }
                }
                ++runs;
            }
        }
    };
    for (auto mode : {Mode::Pair, Mode::TileCachedL1L2}) {
        exercise(2, K, mode, false);
        if constexpr (H == 2048 && I == 512) {
            exercise(1, K, mode, false);
            exercise(2, 4, mode, false);
        }
    }
    if constexpr (H == 2048 && I == 512) {
        exercise(2, K, Mode::Slot, true);
        // Check the original call syntax on a shape eligible for all three modes.
        run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
            auto gu = l0::append_moe_nf4_nested256_gate_up_swiglu_routed_bf16_l0(
                ctx, cl, slots, map, ids, zeros, x, h, 2, K, H, I);
            ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "default projection barrier");
            auto dn = l0::append_moe_nf4_nested256_down_to_rank_routed_f32_l0(
                ctx, cl, slots, map, ids, zeros, h, y, 2, K, I, H);
            // Invalid modes must fail before either optimized dispatch or shape fallback.
            auto expect_invalid = [](auto append) {
                try {
                    append();
                } catch (const AurexException& e) {
                    check_true(std::string(e.what()).find("Invalid RoutedMoeMode") != std::string::npos,
                               "unexpected projection error");
                    return;
                }
                check_true(false, "invalid routed mode was accepted");
            };
            for (int tokens : {1, 2}) {
                const auto invalid = static_cast<Mode>(99);
                expect_invalid([&] {
                    l0::append_moe_nf4_nested256_gate_up_swiglu_routed_bf16_l0(
                        ctx, cl, slots, map, ids, zeros, x, h, tokens, K, H, I, invalid);
                });
                expect_invalid([&] {
                    l0::append_moe_nf4_nested256_down_to_rank_routed_f32_l0(
                        ctx, cl, slots, map, ids, zeros, h, y, tokens, K, I, H, invalid);
                });
            }
            check_true(gu == "esimd_moe_n256_gu_routed" && dn == "esimd_moe_n256_down_routed_f32",
                       "omitting the mode must select Slot");
            return dn;
        });
        exercise(2, K, Mode::TileCachedL1L2, true);
    }
    std::printf("  [PASS] %d graph replays: CPU Gate+Up/Down, H=%d I=%d\n", runs, H, I);
}

void test_wave1b_sampling_routed_qsa(Context& ctx) {
    std::printf("\n=== [Test 10] Wave 1B: ESIMD Radix TopK/TopP Sampling, Routed MoE & Sparse QSA/INT8 SDPA ===\n");
    DeviceArena arena(ctx, 64 * 1024 * 1024);

    // 1. ESIMD Radix Top-K / Top-P Sampling (realistic V=248320 + degenerate ties/NaN/-inf)
    {
        constexpr int V = 248320;
        constexpr int K = 20;
        constexpr int R = 2;
        std::vector<bf16> hLogits(static_cast<size_t>(R) * V);
        std::mt19937 rng(10001);
        std::normal_distribution<float> nd(0.0f, 3.0f);
        for (int i = 0; i < V; ++i) hLogits[i] = bf16(nd(rng));
        // Row 1: degenerate all-equal + injected -inf & NaN + a few higher peaks
        for (int i = 0; i < V; ++i) hLogits[V + i] = bf16(0.5f);
        hLogits[V + 5] = bf16(std::numeric_limits<float>::quiet_NaN());
        hLogits[V + 7] = bf16(-std::numeric_limits<float>::infinity());
        hLogits[V + 100000] = bf16(4.0f);
        hLogits[V + 200000] = bf16(4.0f);
        hLogits[V + 50] = bf16(2.0f);

        auto* dLogits = static_cast<bf16*>(arena.allocate(hLogits.size() * 2));
        auto* dRes    = static_cast<int32_t*>(arena.allocate(R * 4));
        auto* dTopIds = static_cast<int32_t*>(arena.allocate(R * K * 4));
        auto* dTopPr  = static_cast<float*>(arena.allocate(R * K * 4));
        ctx.copy_sync(dLogits, hLogits.data(), hLogits.size() * 2);

        const float inv_temp = 1.0f / 0.7f;
        const float top_p = 0.9f;
        const float ru[2] = {0.37f, 0.73f};
        sample_topk_topp_rows_bf16(ctx, dLogits, R, V, inv_temp, K, top_p, ru, dRes, dTopIds, dTopPr);
        ctx.sync_compute();

        std::vector<int32_t> gRes(R), gIds(R * K);
        std::vector<float> gPr(R * K);
        ctx.copy_sync(gRes.data(), dRes, R * 4);
        ctx.copy_sync(gIds.data(), dTopIds, R * K * 4);
        ctx.copy_sync(gPr.data(), dTopPr, R * K * 4);

        for (int r = 0; r < R; ++r) {
            std::vector<std::pair<float, int>> cands;
            cands.reserve(V);
            for (int i = 0; i < V; ++i) {
                float fv = static_cast<float>(hLogits[static_cast<size_t>(r) * V + i]);
                if (!std::isnan(fv) && !(std::isinf(fv) && fv < 0.0f)) {
                    cands.push_back({fv * inv_temp, i});
                }
            }
            std::partial_sort(cands.begin(), cands.begin() + K, cands.end(),
                [](const auto& a, const auto& b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                });
            float max_v = cands[0].first;
            std::vector<float> probs(K);
            float sum = 0.0f;
            for (int i = 0; i < K; ++i) { probs[i] = std::exp(cands[i].first - max_v); sum += probs[i]; }
            for (int i = 0; i < K; ++i) probs[i] /= sum;
            float cdf = 0.0f;
            int keep = 0;
            for (int i = 0; i < K; ++i) { cdf += probs[i]; keep = i + 1; if (cdf >= top_p) break; }
            float ksum = 0.0f;
            for (int i = 0; i < keep; ++i) ksum += probs[i];
            for (int i = 0; i < keep; ++i) probs[i] /= ksum;
            float cs = 0.0f;
            int ref_tok = cands[keep - 1].second;
            for (int i = 0; i < keep; ++i) { cs += probs[i]; if (ru[r] <= cs) { ref_tok = cands[i].second; break; } }

            int errs = 0;
            if (gRes[r] != ref_tok) ++errs;
            for (int i = 0; i < K; ++i) {
                const int exp_id = (i < keep) ? cands[i].second : -1;
                const float exp_p = (i < keep) ? probs[i] : 0.0f;
                if (gIds[r * K + i] != exp_id) ++errs;
                if (std::abs(gPr[r * K + i] - exp_p) > 2e-4f) ++errs;
            }
            if (errs != 0) {
                std::fprintf(stderr, "  sample_topk_topp row=%d FAIL: got_tok=%d ref_tok=%d errs=%d\n",
                             r, gRes[r], ref_tok, errs);
            }
            check_true(errs == 0, "sample_topk_topp_rows_bf16 mismatch");
        }
        std::printf("  [PASS] sample_topk_topp_rows_bf16 (V=248320, K=20, normal + all-ties/NaN/-inf, 0 errors)\n");
        // All-NaN logits must return sentinel -1 (and empty topk ids/probs), never token 0.
        {
            std::vector<bf16> allNan(V, bf16(std::numeric_limits<float>::quiet_NaN()));
            allNan[0] = bf16(std::numeric_limits<float>::infinity());
            allNan[1] = bf16(-std::numeric_limits<float>::infinity());
            ctx.copy_sync(dLogits, allNan.data(), allNan.size() * 2);
            const float u_nan[1] = {0.5f};
            sample_topk_topp_rows_bf16(ctx, dLogits, 1, V, inv_temp, K, top_p, u_nan, dRes, dTopIds, dTopPr);
            ctx.sync_compute();
            int32_t nanRes = 0;
            std::vector<int32_t> nanIds(K, 0);
            std::vector<float> nanPr(K, 1.0f);
            ctx.copy_sync(&nanRes, dRes, 4);
            ctx.copy_sync(nanIds.data(), dTopIds, K * 4);
            ctx.copy_sync(nanPr.data(), dTopPr, K * 4);
            check_true(nanRes == -1, "all-NaN sample_topk_topp_rows_bf16 must return -1");
            for (int i = 0; i < K; ++i) {
                check_true(nanIds[i] == -1 && nanPr[i] == 0.0f,
                           "all-NaN sample_topk_topp_rows_bf16 topk outputs must be -1 / 0.0");
            }
            std::printf("  [PASS] sample_topk_topp_rows_bf16 all-NaN sentinel (-1)\n");
        }
    }

    // 2. Device-Routed MoE Nested256 (hit + miss(-1) mixed, rows=2, Eager + L0)
    {
        arena.rewind(0);
        constexpr int H = 2048, I = 512, topK = 8, rows = 2, numExperts = 16, numSlots = 4;
        std::vector<float> hQmap(256);
        for (int i = 0; i < 256; ++i) hQmap[i] = -1.0f + (2.0f * i) / 255.0f;
        auto* dQmap = static_cast<float*>(arena.allocate(256 * 4));
        ctx.copy_sync(dQmap, hQmap.data(), 256 * 4);

        const size_t gu_wb = size_t(2 * I) * (H / 2);
        const size_t gu_cb = size_t(2 * I) * (H / 64);
        const size_t gu_nb = (gu_cb + 255) / 256;
        const size_t dn_wb = size_t(H) * (I / 2);
        const size_t dn_cb = size_t(H) * (I / 64);
        const size_t dn_nb = (dn_cb + 255) / 256;

        std::mt19937 rng(10002);
        std::uniform_int_distribution<int> bd(0, 255);
        std::uniform_real_distribution<float> fd(0.01f, 0.2f);
        std::vector<MoeNf4NestedSlotDesc> hSlots(numSlots);
        for (int s = 0; s < numSlots; ++s) {
            std::vector<uint8_t> gup(gu_wb), dnp(dn_wb), guc(gu_cb), dnc(dn_cb);
            std::vector<float> guna(gu_nb), dnna(dn_nb);
            for (auto& b : gup) b = uint8_t(bd(rng));
            for (auto& b : dnp) b = uint8_t(bd(rng));
            for (auto& b : guc) b = uint8_t(bd(rng));
            for (auto& b : dnc) b = uint8_t(bd(rng));
            for (auto& v : guna) v = fd(rng);
            for (auto& v : dnna) v = fd(rng);
            auto* dgup = static_cast<uint8_t*>(arena.allocate(gu_wb));
            auto* ddnp = static_cast<uint8_t*>(arena.allocate(dn_wb));
            auto* dguc = static_cast<uint8_t*>(arena.allocate(gu_cb));
            auto* ddnc = static_cast<uint8_t*>(arena.allocate(dn_cb));
            auto* dguna = static_cast<float*>(arena.allocate(gu_nb * 4));
            auto* ddnna = static_cast<float*>(arena.allocate(dn_nb * 4));
            ctx.copy_sync(dgup, gup.data(), gu_wb); ctx.copy_sync(ddnp, dnp.data(), dn_wb);
            ctx.copy_sync(dguc, guc.data(), gu_cb); ctx.copy_sync(ddnc, dnc.data(), dn_cb);
            ctx.copy_sync(dguna, guna.data(), gu_nb * 4); ctx.copy_sync(ddnna, dnna.data(), dn_nb * 4);
            hSlots[s].gate_up_packed = dgup; hSlots[s].down_packed = ddnp;
            hSlots[s].gate_up_nested = {dguc, dguna, dQmap, 0.03f, 256};
            hSlots[s].down_nested = {ddnc, ddnna, dQmap, 0.02f, 256};
        }
        auto* dSlots = static_cast<MoeNf4NestedSlotDesc*>(arena.allocate(numSlots * sizeof(MoeNf4NestedSlotDesc)));
        ctx.copy_sync(dSlots, hSlots.data(), numSlots * sizeof(MoeNf4NestedSlotDesc));

        std::vector<int> hSlotMap(numExperts, -1);
        hSlotMap[2] = 0; hSlotMap[5] = 1; hSlotMap[9] = 2; hSlotMap[14] = 3;
        std::vector<int> hRouterIds = {2, 7, 9, 14, 0, 3, 6, 10,   5, 2, 1, 9, 8, 12, 7, 11}; // ranks with 7 and 1 are cold (-1)!
        auto* dSlotMap = static_cast<int*>(arena.allocate(numExperts * 4));
        auto* dRouterIds = static_cast<int*>(arena.allocate(rows * topK * 4));
        ctx.copy_sync(dSlotMap, hSlotMap.data(), numExperts * 4);
        ctx.copy_sync(dRouterIds, hRouterIds.data(), rows * topK * 4);

        std::vector<bf16> hX(rows * H);
        fill_bf16(hX, 10003, -0.5f, 0.5f);
        auto* dX = static_cast<bf16*>(arena.allocate(rows * H * 2));
        ctx.copy_sync(dX, hX.data(), rows * H * 2);

        auto* dHRef = static_cast<bf16*>(arena.allocate(rows * topK * I * 2));
        auto* dHRtE = static_cast<bf16*>(arena.allocate(rows * topK * I * 2));
        auto* dHRtL = static_cast<bf16*>(arena.allocate(rows * topK * I * 2));
        auto* dDnRef = static_cast<float*>(arena.allocate(rows * topK * H * 4));
        auto* dDnRtE = static_cast<float*>(arena.allocate(rows * topK * H * 4));
        auto* dDnRtL = static_cast<float*>(arena.allocate(rows * topK * H * 4));

        // Fill sentinel on miss ranks to verify routed kernels never clobber cold slots!
        std::vector<float> hInit(rows * topK * H, 123.5f);
        ctx.copy_sync(dDnRef, hInit.data(), hInit.size() * 4);
        ctx.copy_sync(dDnRtE, hInit.data(), hInit.size() * 4);
        ctx.copy_sync(dDnRtL, hInit.data(), hInit.size() * 4);

        // Reference via existing non-routed kernels with selected[i] = slotMap[routerIds[i]]
        std::vector<int> hSel(rows * topK), hRanks(rows * topK), hToks(rows * topK);
        for (int i = 0; i < rows * topK; ++i) {
            hSel[i] = hSlotMap[hRouterIds[i]];
            hRanks[i] = i % topK;
            hToks[i] = i / topK;
        }
        auto* dSel = static_cast<int*>(arena.allocate(rows * topK * 4));
        auto* dRanks = static_cast<int*>(arena.allocate(rows * topK * 4));
        auto* dToks = static_cast<int*>(arena.allocate(rows * topK * 4));
        ctx.copy_sync(dSel, hSel.data(), rows * topK * 4);
        ctx.copy_sync(dRanks, hRanks.data(), rows * topK * 4);
        ctx.copy_sync(dToks, hToks.data(), rows * topK * 4);

        moe_nf4_nested256_gate_up_swiglu_bf16(ctx, dSlots, dSel, dToks, dQmap, dX, dHRef, rows * topK, H, I);
        moe_nf4_nested256_down_to_rank_f32(ctx, dSlots, dSel, dRanks, dToks, dQmap, dHRef, dDnRef, rows * topK, topK, I, H);
        moe_nf4_nested256_gate_up_swiglu_routed_bf16(ctx, dSlots, dSlotMap, dRouterIds, dQmap, dX, dHRtE, rows, topK, H, I);
        moe_nf4_nested256_down_to_rank_routed_f32(ctx, dSlots, dSlotMap, dRouterIds, dQmap, dHRtE, dDnRtE, rows, topK, I, H);
        ctx.sync_compute();

        run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
            l0::append_moe_nf4_nested256_gate_up_swiglu_routed_bf16_l0(
                ctx, cl, dSlots, dSlotMap, dRouterIds, dQmap, dX, dHRtL, rows, topK, H, I,
                l0::RoutedMoeMode::Pair);
            ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "routed b");
            return l0::append_moe_nf4_nested256_down_to_rank_routed_f32_l0(
                ctx, cl, dSlots, dSlotMap, dRouterIds, dQmap, dHRtL, dDnRtL, rows, topK, I, H,
                l0::RoutedMoeMode::Pair);
        });

        std::vector<bf16> hE(rows * topK * I), hL(hE.size());
        ctx.copy_sync(hE.data(), dHRtE, hE.size() * sizeof(bf16));
        ctx.copy_sync(hL.data(), dHRtL, hL.size() * sizeof(bf16));
        for (size_t i = 0; i < hE.size(); ++i)
            if (hSel[i / I] >= 0)
                check_true(float(hE[i]) == float(hL[i]), "cross-rank gate/up mismatch");
        std::vector<float> oRef(hInit.size()), oE(hInit.size()), oL(hInit.size());
        ctx.copy_sync(oRef.data(), dDnRef, oRef.size() * 4);
        ctx.copy_sync(oE.data(), dDnRtE, oE.size() * 4);
        ctx.copy_sync(oL.data(), dDnRtL, oL.size() * 4);
        int errs = 0;
        for (size_t i = 0; i < oRef.size(); ++i) {
            if (!std::isfinite(oRef[i]) || oE[i] != oRef[i] || oL[i] != oRef[i]) ++errs;
        }
        check_true(errs == 0, "moe_nf4_nested256 routed parity mismatch");
        std::printf("  [PASS] moe_nf4_nested256_routed (hit+miss mixed, rows=2, Eager + L0 bitwise parity, 0 errors)\n");
    }

    // Exact CPU oracle. NF4 0/F decode to -1/+1, scale is one, and the
    // integer dot products are exact in FP32 regardless of reduction order.
    {
        arena.rewind(0);
        constexpr int H = 2048, I = 512, K = 8, N = 2 * K;
        auto alloc = [&](size_t bytes) { return arena.allocate(bytes); };
        auto* weights = static_cast<uint8_t*>(alloc(N * H * I / 2));
        auto* codes = static_cast<uint8_t*>(alloc(H * I / 64));
        auto* zeros = static_cast<float*>(alloc(256 * sizeof(float)));
        auto* input = static_cast<bf16*>(alloc(N * I * sizeof(bf16)));
        auto* output = static_cast<float*>(alloc(N * H * sizeof(float)));
        auto* ids = static_cast<int*>(alloc(N * sizeof(int)));
        auto* map = static_cast<int*>(alloc(N * sizeof(int)));
        auto* slots = static_cast<MoeNf4NestedSlotDesc*>(alloc(N * sizeof(MoeNf4NestedSlotDesc)));
        std::vector<MoeNf4NestedSlotDesc> desc(N);
        std::vector<bf16> x(N * I);
        std::vector<uint8_t> packed(N * H * I / 2);
        std::vector<float> y(N * H);
        int route[N], identity[N];
        for (int e = 0; e < N; ++e) {
            identity[e] = e;
            desc[e].down_packed = weights + e * H * I / 2;
            desc[e].down_nested = {codes, zeros, zeros, 1.0f, 256};
            for (int j = 0; j < I; ++j) x[e * I + j] = bf16(float(e + 1));
            for (int r = 0; r < H; ++r) {
                const int positive = (r + 13 * e) % (I / 2 + 1);
                for (int j = 0; j < I / 2; ++j)
                    packed[(e * H + r) * (I / 2) + j] = j < positive ? 0xff : 0;
            }
        }
        ctx.sycl_queue().memset(codes, 0, H * I / 64);
        ctx.sycl_queue().memset(zeros, 0, 256 * sizeof(float));
        ctx.sync_compute();
        ctx.copy_sync(weights, packed.data(), packed.size());
        ctx.copy_sync(input, x.data(), x.size() * sizeof(bf16));
        ctx.copy_sync(map, identity, sizeof(identity));
        ctx.copy_sync(slots, desc.data(), desc.size() * sizeof(desc[0]));
        for (int pairs = 0; pairs <= K; ++pairs) {
            for (int j = 0; j < N; ++j)
                route[j] = j >= K && j < K + pairs ? N - 1 - j : j;
            ctx.copy_sync(ids, route, sizeof(route));
            ctx.sycl_queue().memset(output, 0xff, y.size() * sizeof(float)).wait_and_throw();
            run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_moe_nf4_nested256_down_to_rank_routed_f32_l0(
                    ctx, cl, slots, map, ids, zeros, input, output, 2, K, I, H,
                    l0::RoutedMoeMode::Pair);
            });
            ctx.copy_sync(y.data(), output, y.size() * sizeof(float));
            for (int j = 0; j < N; ++j) {
                for (int r = 0; r < H; ++r) {
                    const int positive = (r + 13 * route[j]) % (I / 2 + 1);
                    const float ref = float((4 * positive - I) * (j + 1));
                    check_true(y[j * H + r] == ref, "routed down cross-rank CPU oracle");
                }
            }
        }
        std::printf("  [PASS] routed down CPU oracle: 0..8 overlaps, 294912 outputs\n");
    }

    // 3. Zero-Spill ESIMD GQA-Fused Sparse QSA & INT8/BF16 KV SDPA (D=256, H=16/24, KV=2, Eager + L0)
    {
        auto run_qsa_case = [&](const char* name, int num_heads, int num_kv, bool is_int8,
                                bool sparse, bool with_gate, int rows, int start_pos) {
            arena.rewind(0);
            constexpr int D = 256;
            constexpr int kv_cap = 2600;
            constexpr int block_topk = 512;
            constexpr int ab_stride = block_topk + 4;
            const float scale = 1.0f / std::sqrt(float(D));

            std::vector<bf16> hQ(size_t(rows) * num_heads * D);
            std::vector<bf16> hZ(size_t(rows) * num_heads * D);
            fill_bf16(hQ, 10100 + num_heads + (is_int8 ? 1 : 0), -0.4f, 0.4f);
            fill_bf16(hZ, 10200 + rows, -1.0f, 1.0f);

            std::vector<bf16> hK_bf16, hV_bf16;
            std::vector<int8_t> hK_i8, hV_i8;
            std::vector<float> hKs(size_t(num_kv) * kv_cap, 1.0f), hVs(size_t(num_kv) * kv_cap, 1.0f);
            void* dK = nullptr; void* dV = nullptr;
            float* dKs = nullptr; float* dVs = nullptr;
            if (is_int8) {
                hK_i8.resize(size_t(num_kv) * kv_cap * D);
                hV_i8.resize(size_t(num_kv) * kv_cap * D);
                fill_i8(hK_i8, 10300, -100, 100);
                fill_i8(hV_i8, 10400, -100, 100);
                fill_f32(hKs, 10500, 0.002f, 0.01f);
                fill_f32(hVs, 10600, 0.002f, 0.01f);
                dK = arena.allocate(hK_i8.size());
                dV = arena.allocate(hV_i8.size());
                dKs = static_cast<float*>(arena.allocate(hKs.size() * 4));
                dVs = static_cast<float*>(arena.allocate(hVs.size() * 4));
                ctx.copy_sync(dK, hK_i8.data(), hK_i8.size());
                ctx.copy_sync(dV, hV_i8.data(), hV_i8.size());
                ctx.copy_sync(dKs, hKs.data(), hKs.size() * 4);
                ctx.copy_sync(dVs, hVs.data(), hVs.size() * 4);
            } else {
                hK_bf16.resize(size_t(num_kv) * kv_cap * D);
                hV_bf16.resize(size_t(num_kv) * kv_cap * D);
                fill_bf16(hK_bf16, 10300, -0.4f, 0.4f);
                fill_bf16(hV_bf16, 10400, -0.4f, 0.4f);
                dK = arena.allocate(hK_bf16.size() * 2);
                dV = arena.allocate(hV_bf16.size() * 2);
                ctx.copy_sync(dK, hK_bf16.data(), hK_bf16.size() * 2);
                ctx.copy_sync(dV, hV_bf16.data(), hV_bf16.size() * 2);
            }

            std::vector<int> hAB(size_t(rows) * ab_stride, 0);
            int* dAB = nullptr;
            if (sparse) {
                for (int r = 0; r < rows; ++r) {
                    const int vis = start_pos + r + 1;
                    const int total_blks = vis / 4;
                    const int nb = std::min(total_blks, block_topk);
                    for (int b = 0; b < nb; ++b) {
                        hAB[r * ab_stride + b] = (b * 3 + r) % total_blks;
                    }
                    const int rem = vis % 4;
                    for (int t = 0; t < rem; ++t) {
                        hAB[r * ab_stride + nb + t] = total_blks * 4 + t;
                    }
                }
                dAB = static_cast<int*>(arena.allocate(hAB.size() * 4));
                ctx.copy_sync(dAB, hAB.data(), hAB.size() * 4);
            }

            auto* dQ = static_cast<bf16*>(arena.allocate(hQ.size() * 2));
            auto* dZ = static_cast<bf16*>(arena.allocate(hZ.size() * 2));
            auto* dOe = static_cast<bf16*>(arena.allocate(hQ.size() * 2));
            auto* dOl = static_cast<bf16*>(arena.allocate(hQ.size() * 2));
            auto* dPart = static_cast<float*>(arena.allocate(size_t(rows) * num_heads * 64 * 272 * 4));
            auto* dCtrl = static_cast<GraphControl*>(arena.allocate(size_t(rows) * sizeof(GraphControl)));
            ctx.copy_sync(dQ, hQ.data(), hQ.size() * 2);
            ctx.copy_sync(dZ, hZ.data(), hZ.size() * 2);

            std::vector<GraphControl> hCtrl(rows);
            for (int r = 0; r < rows; ++r) {
                hCtrl[r].step = start_pos + r;
                hCtrl[r].seq_len = start_pos + r + 1;
            }
            ctx.copy_sync(dCtrl, hCtrl.data(), hCtrl.size() * sizeof(GraphControl));

            const int eff_r0 = sparse ? (std::min((start_pos + 1) / 4, block_topk) * 4 + ((start_pos + 1) % 4)) : (start_pos + 1);
            sdpa_decode_qsa_d256_bf16(
                ctx, dQ, dK, dV, is_int8 ? DType::I8 : DType::BF16,
                dKs, dVs, with_gate ? dZ : nullptr, dOe, dPart,
                rows, num_heads, num_kv, kv_cap,
                eff_r0, sparse ? block_topk : 0, dAB, sparse ? ab_stride : 0,
                nullptr, (rows > 1 && sparse) ? start_pos : -1, scale);
            ctx.sync_compute();

            run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_sdpa_decode_qsa_d256_ctrl_l0(
                    ctx, cl, dQ, dK, dV, is_int8 ? DType::I8 : DType::BF16,
                    dKs, dVs, with_gate ? dZ : nullptr, dOl, dPart, dCtrl,
                    rows, num_heads, num_kv, kv_cap, 32,
                    sparse ? block_topk : 0, dAB, sparse ? ab_stride : 0, scale);
            });

            std::vector<bf16> outE(hQ.size()), outL(hQ.size());
            ctx.copy_sync(outE.data(), dOe, outE.size() * 2);
            ctx.copy_sync(outL.data(), dOl, outL.size() * 2);

            int errs = 0;
            const int hpk = num_heads / num_kv;
            for (int r = 0; r < rows; ++r) {
                const int vis = start_pos + r + 1;
                const int nb = sparse ? std::min(vis / 4, block_topk) : 0;
                const int eff = sparse ? (nb * 4 + (vis % 4)) : vis;
                for (int h = 0; h < num_heads; ++h) {
                    const int kvh = h / hpk;
                    const bf16* qp = hQ.data() + (size_t(r) * num_heads + h) * D;
                    std::vector<double> scores(eff);
                    double mx = -1e300;
                    for (int t = 0; t < eff; ++t) {
                        int ct = t;
                        if (sparse) {
                            ct = (t < nb * 4) ? (hAB[r * ab_stride + (t / 4)] * 4 + (t & 3))
                                              : hAB[r * ab_stride + nb + (t - nb * 4)];
                        }
                        double dot = 0.0;
                        if (is_int8) {
                            const int8_t* kp = hK_i8.data() + (size_t(kvh) * kv_cap + ct) * D;
                            const float ks = hKs[size_t(kvh) * kv_cap + ct];
                            for (int d = 0; d < D; ++d) dot += double(float(qp[d])) * (double(kp[d]) * ks);
                        } else {
                            const bf16* kp = hK_bf16.data() + (size_t(kvh) * kv_cap + ct) * D;
                            for (int d = 0; d < D; ++d) dot += double(float(qp[d])) * double(float(kp[d]));
                        }
                        scores[t] = dot * scale;
                        if (scores[t] > mx) mx = scores[t];
                    }
                    double sum = 0.0;
                    std::vector<double> w(eff);
                    for (int t = 0; t < eff; ++t) { w[t] = std::exp(scores[t] - mx); sum += w[t]; }
                    for (int d = 0; d < D; ++d) {
                        double acc = 0.0;
                        for (int t = 0; t < eff; ++t) {
                            int ct = t;
                            if (sparse) {
                                ct = (t < nb * 4) ? (hAB[r * ab_stride + (t / 4)] * 4 + (t & 3))
                                                  : hAB[r * ab_stride + nb + (t - nb * 4)];
                            }
                            double vv = is_int8
                                ? (double(hV_i8[(size_t(kvh) * kv_cap + ct) * D + d]) * hVs[size_t(kvh) * kv_cap + ct])
                                : double(float(hV_bf16[(size_t(kvh) * kv_cap + ct) * D + d]));
                            acc += (w[t] / sum) * vv;
                        }
                        if (with_gate) {
                            const double zv = double(float(hZ[(size_t(r) * num_heads + h) * D + d]));
                            acc *= 1.0 / (1.0 + std::exp(-zv));
                        }
                        const float rf = float(bf16(float(acc)));
                        const float ef = float(outE[(size_t(r) * num_heads + h) * D + d]);
                        const float lf = float(outL[(size_t(r) * num_heads + h) * D + d]);
                        const float tol = 1.5e-2f + 2e-2f * std::abs(rf);
                        if (!(std::abs(ef - rf) <= tol) || !(std::abs(lf - rf) <= tol) || std::isnan(ef) || std::isnan(lf)) {
                            ++errs;
                        }
                    }
                }
            }
            if (errs != 0) std::fprintf(stderr, "  sdpa_qsa_d256 [%s] FAIL: errs=%d\n", name, errs);
            check_true(errs == 0, "sdpa_decode_qsa_d256_bf16 mismatch");
        };

        run_qsa_case("bf16_dense_h16_r1_gate",  16, 2, false, false, true,  1, 258);
        run_qsa_case("i8_sparse_h16_r1_gate",   16, 2, true,  true,  true,  1, 2306);
        run_qsa_case("i8_sparse_h16_r2_gate",   16, 2, true,  true,  true,  2, 2306);
        run_qsa_case("i8_sparse_h24_r1_nogate", 24, 2, true,  true,  false, 1, 2306);
        std::printf("  [PASS] sdpa_decode_qsa_d256_bf16 (BF16 dense + INT8 sparse, H=16/24, rows=1..2, gate, Eager + L0, 0 errors)\n");
    }

    // 4. [Test 11] 262K QSA Indexer, INT8/Streamed QGKV & KV Stream Resolve L0 Emitters
    std::printf("\n=== [Test 11] 262K QGKV Ext (BF16/INT8 + Stream), QSA Indexer & KV Stream Resolve L0 ===\n");
    {
        // 4a. append_decode_prepare_qgkv_partial_ext_ctrl_l0 (BF16/INT8 x Direct/Streamed, rows=2)
        const int nhq = 16, nhkv = 2, D = 256, rot = 64, rows = 2, cap = 64, start_pos = 13;
        const float theta = 1000000.0f, eps = 1e-6f;
        const int qkv_stride = nhq * D * 2 + 2 * nhkv * D;
        std::vector<bf16> hQkv(rows * qkv_stride), hQn(D), hKn(D);
        fill_bf16(hQkv, 21001, -1.5f, 1.5f);
        fill_bf16(hQn, 21002, 0.5f, 1.5f);
        fill_bf16(hKn, 21003, 0.5f, 1.5f);

        auto run_qgkv_ext = [&](bool is_i8, bool streamed, int rope_delta = 0) {
            arena.rewind(0);
            auto* dQkv = static_cast<bf16*>(arena.allocate(hQkv.size() * 2));
            auto* dQn = static_cast<bf16*>(arena.allocate(D * 2));
            auto* dKn = static_cast<bf16*>(arena.allocate(D * 2));
            auto* dQ = static_cast<bf16*>(arena.allocate(rows * nhq * D * 2));
            auto* dG = static_cast<bf16*>(arena.allocate(rows * nhq * D * 2));
            const size_t kv_bytes = size_t(nhkv) * cap * D * (is_i8 ? 1u : 2u);
            void* dK = arena.allocate(kv_bytes);
            void* dV = arena.allocate(kv_bytes);
            float* dKs = is_i8 ? static_cast<float*>(arena.allocate(nhkv * cap * 4)) : nullptr;
            float* dVs = is_i8 ? static_cast<float*>(arena.allocate(nhkv * cap * 4)) : nullptr;
            auto* dCtrl = static_cast<GraphControl*>(arena.allocate(rows * sizeof(GraphControl)));
            ctx.copy_sync(dQkv, hQkv.data(), hQkv.size() * 2);
            ctx.copy_sync(dQn, hQn.data(), D * 2);
            ctx.copy_sync(dKn, hKn.data(), D * 2);
            ctx.sycl_queue().memset(dK, 0, kv_bytes);
            ctx.sycl_queue().memset(dV, 0, kv_bytes);
            if (is_i8) {
                ctx.sycl_queue().memset(dKs, 0, nhkv * cap * 4);
                ctx.sycl_queue().memset(dVs, 0, nhkv * cap * 4);
            }
            GraphControl hCtrl[2]{};
            hCtrl[0].step = start_pos;     hCtrl[0].seq_len = start_pos + 1;
            hCtrl[1].step = start_pos + 1; hCtrl[1].seq_len = start_pos + 2;
            for (auto& row : hCtrl) row.reserved0 = rope_delta;
            ctx.copy_sync(dCtrl, hCtrl, sizeof(hCtrl));

            l0::KvStreamWriteDesc* dStream = nullptr;
            void* dHostK = nullptr; void* dHostV = nullptr;
            float* dHostKs = nullptr; float* dHostVs = nullptr;
            int32_t* dPt = nullptr;
            if (streamed) {
                dHostK = arena.allocate(kv_bytes);
                dHostV = arena.allocate(kv_bytes);
                ctx.sycl_queue().memset(dHostK, 0, kv_bytes);
                ctx.sycl_queue().memset(dHostV, 0, kv_bytes);
                if (is_i8) {
                    dHostKs = static_cast<float*>(arena.allocate(nhkv * cap * 4));
                    dHostVs = static_cast<float*>(arena.allocate(nhkv * cap * 4));
                    ctx.sycl_queue().memset(dHostKs, 0, nhkv * cap * 4);
                    ctx.sycl_queue().memset(dHostVs, 0, nhkv * cap * 4);
                }
                std::vector<int32_t> hPt(cap / 4, -1);
                hPt[start_pos >> 2] = 5; // mapped block 3 -> physical slot 5
                dPt = static_cast<int32_t*>(arena.allocate(hPt.size() * 4));
                ctx.copy_sync(dPt, hPt.data(), hPt.size() * 4);
                l0::KvStreamWriteDesc hSd{};
                hSd.host_k[0] = dHostK; hSd.host_v[0] = dHostV;
                hSd.host_k_scale[0] = dHostKs; hSd.host_v_scale[0] = dHostVs;
                hSd.page_table = dPt;
                hSd.host_capacity = cap;
                hSd.segment_tokens = cap;
                hSd.last_segment_tokens = cap;
                hSd.num_segments = 1;
                dStream = static_cast<l0::KvStreamWriteDesc*>(arena.allocate(sizeof(hSd)));
                ctx.copy_sync(dStream, &hSd, sizeof(hSd));
            }
            ctx.sync_compute();

            run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_decode_prepare_qgkv_partial_ext_ctrl_l0(
                    ctx, cl, dQkv, dQn, dKn, dQ, dG, dK, dV,
                    is_i8 ? DType::I8 : DType::BF16, dKs, dVs, dStream, dCtrl,
                    rows, nhq, nhkv, D, rot, cap, theta, eps);
            });

            std::vector<bf16> gotQ(rows * nhq * D), gotG(rows * nhq * D);
            ctx.copy_sync(gotQ.data(), dQ, gotQ.size() * 2);
            ctx.copy_sync(gotG.data(), dG, gotG.size() * 2);

            int errs = 0;
            for (int r = 0; r < rows; ++r) {
                const int pos = start_pos + r;
                const bf16* rqkv = hQkv.data() + size_t(r) * qkv_stride;
                for (int h = 0; h < nhq; ++h) {
                    const bf16* pin = rqkv + h * D * 2;
                    float ss = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        const float v = float(pin[d]);
                        ss += v * v;
                        if (gotG[(r * nhq + h) * D + d] != pin[D + d]) ++errs;
                    }
                    const float inv = 1.0f / std::sqrt(ss / D + eps);
                    std::vector<float> ref(D);
                    for (int d = 0; d < D; ++d) ref[d] = float(bf16(float(pin[d]) * inv * float(hQn[d])));
                    for (int d = 0; d < rot / 2; ++d) {
                        const float freq = 1.0f / std::pow(theta, (2.0f * d) / float(rot));
                        const float ang = float(pos + rope_delta) * freq;
                        const float c = std::cos(ang), s = std::sin(ang);
                        const float r0 = ref[d], r1 = ref[d + rot / 2];
                        ref[d] = float(bf16(r0 * c - r1 * s));
                        ref[d + rot / 2] = float(bf16(r1 * c + r0 * s));
                    }
                    for (int d = 0; d < D; ++d) {
                        const float g = float(gotQ[(r * nhq + h) * D + d]);
                        if (std::abs(g - ref[d]) > 2e-2f + 2e-2f * std::abs(ref[d])) ++errs;
                    }
                }
            }
            // Verify K/V written (both slot and host if streamed)
            if (is_i8) {
                std::vector<int8_t> gotK(nhkv * cap * D), gotV(nhkv * cap * D);
                std::vector<float> gotKs(nhkv * cap), gotVs(nhkv * cap);
                ctx.copy_sync(gotK.data(), streamed ? dHostK : dK, gotK.size());
                ctx.copy_sync(gotV.data(), streamed ? dHostV : dV, gotV.size());
                ctx.copy_sync(gotKs.data(), streamed ? dHostKs : dKs, gotKs.size() * 4);
                ctx.copy_sync(gotVs.data(), streamed ? dHostVs : dVs, gotVs.size() * 4);
                std::vector<int8_t> slotK(nhkv * cap * D);
                if (streamed) ctx.copy_sync(slotK.data(), dK, slotK.size());
                for (int r = 0; r < rows; ++r) {
                    const int pos = start_pos + r;
                    const int phys = streamed ? (5 * 4 + (pos & 3)) : pos;
                    const bf16* rqkv = hQkv.data() + size_t(r) * qkv_stride;
                    for (int h = 0; h < nhkv; ++h) {
                        const bf16* kin = rqkv + nhq * D * 2 + h * D;
                        const bf16* vin = rqkv + nhq * D * 2 + nhkv * D + h * D;
                        float ss = 0.0f;
                        for (int d = 0; d < D; ++d) ss += float(kin[d]) * float(kin[d]);
                        const float inv = 1.0f / std::sqrt(ss / D + eps);
                        std::vector<float> rk(D);
                        for (int d = 0; d < D; ++d) rk[d] = float(bf16(float(kin[d]) * inv * float(hKn[d])));
                        for (int d = 0; d < rot / 2; ++d) {
                            const float freq = 1.0f / std::pow(theta, (2.0f * d) / float(rot));
                            const float ang = float(pos + rope_delta) * freq;
                            const float c = std::cos(ang), s = std::sin(ang);
                            const float r0 = rk[d], r1 = rk[d + rot / 2];
                            rk[d] = float(bf16(r0 * c - r1 * s));
                            rk[d + rot / 2] = float(bf16(r1 * c + r0 * s));
                        }
                        const float ks = gotKs[h * cap + pos];
                        const float vs = gotVs[h * cap + pos];
                        for (int d = 0; d < D; ++d) {
                            const float dk = float(gotK[(h * cap + pos) * D + d]) * ks;
                            const float dv = float(gotV[(h * cap + pos) * D + d]) * vs;
                            if (std::abs(dk - rk[d]) > 4e-2f + 3e-2f * std::abs(rk[d])) ++errs;
                            if (std::abs(dv - float(vin[d])) > 4e-2f + 3e-2f * std::abs(float(vin[d]))) ++errs;
                            if (streamed && slotK[(h * cap + phys) * D + d] != gotK[(h * cap + pos) * D + d]) ++errs;
                        }
                    }
                }
            }
            check_true(errs == 0, "append_decode_prepare_qgkv_partial_ext_ctrl_l0 mismatch");
        };
        run_qgkv_ext(false, false);
        run_qgkv_ext(false, true);
        run_qgkv_ext(true,  false);
        run_qgkv_ext(true,  true);
        run_qgkv_ext(false, false, -7);
        run_qgkv_ext(true,  true, -7);
        std::printf("  [PASS] decode_prepare_qgkv_partial_ext_ctrl_l0 (BF16/INT8 x Direct/Streamed, rows=2, 0 errors)\n");

        // 4b. append_qsa_prepare_q_compress_k_ctrl_l0 (crossing 4-token block boundary with tail_only=true, rows=2)
        for (int rope_delta : {0, -5}) {
            arena.rewind(0);
            const int start_p = 11; // block 2 has tokens 8,9,10 already; rows=2 writes 11 (completes block 2!) and 12 (tail 0 of block 3)
            std::vector<bf16> hIdxQk(2 * 640), hQn128(128), hKn128(128), hIdxKInit(8 * 128);
            fill_bf16(hIdxQk, 22001, -1.5f, 1.5f);
            fill_bf16(hQn128, 22002, 0.5f, 1.5f);
            fill_bf16(hKn128, 22003, 0.5f, 1.5f);
            fill_bf16(hIdxKInit, 22004, -1.0f, 1.0f);

            auto* dQk = static_cast<bf16*>(arena.allocate(hIdxQk.size() * 2));
            auto* dQn1 = static_cast<bf16*>(arena.allocate(128 * 2));
            auto* dKn1 = static_cast<bf16*>(arena.allocate(128 * 2));
            auto* dIdxK = static_cast<bf16*>(arena.allocate(8 * 128 * 2));
            auto* dCompK = static_cast<bf16*>(arena.allocate(16 * 128 * 2));
            auto* dQOut = static_cast<bf16*>(arena.allocate(2 * 512 * 2));
            auto* dCtrl = static_cast<GraphControl*>(arena.allocate(2 * sizeof(GraphControl)));
            ctx.copy_sync(dQk, hIdxQk.data(), hIdxQk.size() * 2);
            ctx.copy_sync(dQn1, hQn128.data(), 128 * 2);
            ctx.copy_sync(dKn1, hKn128.data(), 128 * 2);
            ctx.copy_sync(dIdxK, hIdxKInit.data(), hIdxKInit.size() * 2);
            ctx.sycl_queue().memset(dCompK, 0, 16 * 128 * 2);
            GraphControl hc[2]{};
            hc[0].step = start_p;     hc[0].seq_len = start_p + 1;
            hc[1].step = start_p + 1; hc[1].seq_len = start_p + 2;
            for (auto& row : hc) row.reserved0 = rope_delta;
            ctx.copy_sync(dCtrl, hc, sizeof(hc));
            ctx.sync_compute();

            run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_qsa_prepare_q_compress_k_ctrl_l0(
                    ctx, cl, dQk, dQn1, dKn1, dIdxK, dCompK, dQOut, dCtrl, 2, theta, /*tail_only=*/true);
            });

            std::vector<bf16> gotIdxK(8 * 128), gotCompK(16 * 128), gotQOut(2 * 512);
            ctx.copy_sync(gotIdxK.data(), dIdxK, gotIdxK.size() * 2);
            ctx.copy_sync(gotCompK.data(), dCompK, gotCompK.size() * 2);
            ctx.copy_sync(gotQOut.data(), dQOut, gotQOut.size() * 2);

            int errs = 0;
            // The logical rotation changes for both rows across the block boundary.
            for (int r = 0; r < 2; ++r) {
                for (int h = 0; h < 4; ++h) {
                    const auto* q = hIdxQk.data() + r * 640 + h * 128;
                    float sum = 0.0f;
                    for (int d = 0; d < 128; ++d) sum += float(q[d]) * float(q[d]);
                    const float scale = 1.0f / std::sqrt(sum / 128.0f + eps);
                    for (int d = 0; d < 128; ++d) {
                        float ref = float(q[d]) * scale * float(hQn128[d]);
                        if (d < 64) {
                            const float angle = float(start_p + r + rope_delta) /
                                std::pow(theta, float(d % 32) / 32.0f);
                            const float pair = float(q[d ^ 32]) * scale * float(hQn128[d ^ 32]);
                            ref = ref * std::cos(angle) + (d < 32 ? -pair : pair) * std::sin(angle);
                        }
                        const float got = float(gotQOut[r * 512 + h * 128 + d]);
                        if (!std::isfinite(got) || std::abs(got - ref) > 0.02f + 0.02f * std::abs(ref)) ++errs;
                    }
                }
            }
            // Verify tail compaction: token 12 (row 1 K) moved to indexer_k[0]
            for (int d = 0; d < 128; ++d) {
                if (gotIdxK[d] != hIdxQk[640 + 512 + d]) ++errs;
            }
            // Verify compressed block 2 = RoPE(RMSNorm(mean(init[0..2], row0_k)), pos=8+delta)
            std::vector<float> pk(128);
            float ss = 0.0f;
            for (int d = 0; d < 128; ++d) {
                float avg = (float(hIdxKInit[0 * 128 + d]) + float(hIdxKInit[1 * 128 + d]) +
                             float(hIdxKInit[2 * 128 + d]) + float(hIdxQk[512 + d])) * 0.25f;
                pk[d] = float(bf16(avg));
                ss += pk[d] * pk[d];
            }
            const float inv = 1.0f / std::sqrt(ss / 128.0f + 1e-6f);
            std::vector<float> nk(128);
            for (int d = 0; d < 128; ++d) nk[d] = (pk[d] * inv) * float(hKn128[d]);
            for (int d = 0; d < 32; ++d) {
                const float freq = 1.0f / std::pow(theta, (2.0f * d) / 64.0f);
                const float ang = float(8 + rope_delta) * freq;
                const float c = std::cos(ang), s = std::sin(ang);
                const float v0 = nk[d], v1 = nk[d + 32];
                nk[d] = float(bf16(v0 * c - v1 * s));
                nk[d + 32] = float(bf16(v1 * c + v0 * s));
            }
            for (int d = 64; d < 128; ++d) nk[d] = float(bf16(nk[d]));
            for (int d = 0; d < 128; ++d) {
                const float g = float(gotCompK[2 * 128 + d]);
                if (std::abs(g - nk[d]) > 2e-2f + 2e-2f * std::abs(nk[d])) ++errs;
            }
            // Also verify K-only path compiles and executes cleanly (0 errors)
            run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_qsa_prepare_q_compress_k_ctrl_l0(
                    ctx, cl, dQk, nullptr, dKn1, dIdxK, dCompK, nullptr, dCtrl, 1, theta, /*tail_only=*/true);
            });
            check_true(errs == 0, "append_qsa_prepare_q_compress_k_ctrl_l0 mismatch");
            std::printf("  [PASS] qsa_prepare_q_compress_k_ctrl_l0 (Q+K, K-only, block compress + tail_only wrap, 0 errors)\n");
        }

        // 4c. append_qsa_score_and_select_blocks_ctrl_l0 (sparse 650 blocks -> top 512, rows=2)
        {
            arena.rewind(0);
            const int n_blks = 650, btopk = 512, vis0 = n_blks * 4 + 2, stride_sc = 1024, ab_str = btopk + 4;
            std::vector<bf16> hIq(2 * 512), hCk(n_blks * 128);
            fill_bf16(hIq, 23001, -1.0f, 1.0f);
            fill_bf16(hCk, 23002, -1.0f, 1.0f);
            auto* dIq = static_cast<bf16*>(arena.allocate(hIq.size() * 2));
            auto* dCk = static_cast<bf16*>(arena.allocate(hCk.size() * 2));
            auto* dSc = static_cast<float*>(arena.allocate(2 * stride_sc * 4));
            auto* dAb = static_cast<int32_t*>(arena.allocate(2 * ab_str * 4));
            auto* dCtrl = static_cast<GraphControl*>(arena.allocate(2 * sizeof(GraphControl)));
            ctx.copy_sync(dIq, hIq.data(), hIq.size() * 2);
            ctx.copy_sync(dCk, hCk.data(), hCk.size() * 2);
            GraphControl hc[2]{};
            hc[0].step = vis0 - 1; hc[0].seq_len = vis0;
            hc[1].step = vis0;     hc[1].seq_len = vis0 + 1;
            ctx.copy_sync(dCtrl, hc, sizeof(hc));
            ctx.sync_compute();

            run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_qsa_score_and_select_blocks_ctrl_l0(
                    ctx, cl, dIq, dCk, dSc, dAb, dCtrl, 2, stride_sc, btopk);
            });

            std::vector<float> gotSc(2 * stride_sc);
            std::vector<int32_t> gotAb(2 * ab_str);
            ctx.copy_sync(gotSc.data(), dSc, gotSc.size() * 4);
            ctx.copy_sync(gotAb.data(), dAb, gotAb.size() * 4);

            int errs = 0;
            for (int r = 0; r < 2; ++r) {
                std::vector<std::pair<float, int>> items(n_blks);
                for (int b = 0; b < n_blks; ++b) {
                    float tot = 0.0f;
                    for (int h = 0; h < 4; ++h) {
                        float dot = 0.0f;
                        for (int d = 0; d < 128; ++d) {
                            dot += float(hIq[r * 512 + h * 128 + d]) * float(hCk[b * 128 + d]);
                        }
                        if (dot > 0.0f) tot += dot;
                    }
                    const float ref_s = tot * 0.08838834764831845f;
                    const float gs = gotSc[r * stride_sc + b];
                    if (std::abs(gs - ref_s) > 1e-3f + 1e-3f * std::abs(ref_s)) ++errs;
                    items[b] = {gs, b}; // verify exact radix selector on GPU scores
                }
                std::partial_sort(items.begin(), items.begin() + btopk, items.end(),
                    [](const auto& a, const auto& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                    });
                std::vector<int> ref_sel(btopk);
                for (int i = 0; i < btopk; ++i) ref_sel[i] = items[i].second;
                std::sort(ref_sel.begin(), ref_sel.end());
                for (int i = 0; i < btopk; ++i) {
                    if (gotAb[r * ab_str + i] != ref_sel[i]) ++errs;
                }
                const int tail = (vis0 + r) & 3;
                for (int t = 0; t < tail; ++t) {
                    if (gotAb[r * ab_str + btopk + t] != n_blks * 4 + t) ++errs;
                }
            }
            check_true(errs == 0, "append_qsa_score_and_select_blocks_ctrl_l0 mismatch");
            std::printf("  [PASS] qsa_score_and_select_blocks_ctrl_l0 (650->512 sparse radix, rows=2, exact match, 0 errors)\n");
        }

        // 4d. append_qsa_kv_stream_resolve_ctrl_l0 (INT8 + BF16 miss copy & hit resolve)
        {
            auto run_stream_resolve = [&](bool is_i8) {
                arena.rewind(0);
                const int n_slots = 512, n_blks = 1024, btopk = 16, kv_h = 2, hd = 256;
                const int host_cap = n_blks * 4, slot_toks = n_slots * 4;
                const size_t elem_b = is_i8 ? 1u : 2u;
                auto* dPt = static_cast<int32_t*>(arena.allocate(n_blks * 4));
                auto* dSb = static_cast<int32_t*>(arena.allocate(n_slots * 4));
                auto* dSs = static_cast<int32_t*>(arena.allocate(n_slots * 4));
                auto* dSr = static_cast<int32_t*>(arena.allocate(n_slots * 4));
                auto* dMb = static_cast<int32_t*>(arena.allocate(n_slots * 4));
                auto* dMs = static_cast<int32_t*>(arena.allocate(n_slots * 4));
                auto* dCtl = static_cast<int32_t*>(arena.allocate(16 * 4));
                std::vector<int32_t> neg1_b(n_blks, -1), neg1_s(n_slots, -1), zero_s(n_slots, 0), zero_c(16, 0);
                ctx.copy_sync(dPt, neg1_b.data(), n_blks * 4);
                ctx.copy_sync(dSb, neg1_s.data(), n_slots * 4);
                ctx.copy_sync(dSs, neg1_s.data(), n_slots * 4);
                ctx.copy_sync(dSr, zero_s.data(), n_slots * 4);
                ctx.copy_sync(dCtl, zero_c.data(), 16 * 4);

                void* dHostK = arena.allocate(size_t(kv_h) * host_cap * hd * elem_b);
                void* dHostV = arena.allocate(size_t(kv_h) * host_cap * hd * elem_b);
                void* dSlotK = arena.allocate(size_t(kv_h) * slot_toks * hd * elem_b);
                void* dSlotV = arena.allocate(size_t(kv_h) * slot_toks * hd * elem_b);
                float* dHostKs = is_i8 ? static_cast<float*>(arena.allocate(kv_h * host_cap * 4)) : nullptr;
                float* dHostVs = is_i8 ? static_cast<float*>(arena.allocate(kv_h * host_cap * 4)) : nullptr;
                float* dSlotKs = is_i8 ? static_cast<float*>(arena.allocate(kv_h * slot_toks * 4)) : nullptr;
                float* dSlotVs = is_i8 ? static_cast<float*>(arena.allocate(kv_h * slot_toks * 4)) : nullptr;

                std::vector<uint8_t> hHK(size_t(kv_h) * host_cap * hd * elem_b);
                for (size_t i = 0; i < hHK.size(); ++i) hHK[i] = static_cast<uint8_t>((i * 131 + 17) & 0x7F);
                ctx.copy_sync(dHostK, hHK.data(), hHK.size());
                ctx.copy_sync(dHostV, hHK.data(), hHK.size());
                ctx.sycl_queue().memset(dSlotK, 0, size_t(kv_h) * slot_toks * hd * elem_b);
                ctx.sycl_queue().memset(dSlotV, 0, size_t(kv_h) * slot_toks * hd * elem_b);
                std::vector<float> hHKs(kv_h * host_cap);
                if (is_i8) {
                    for (size_t i = 0; i < hHKs.size(); ++i) hHKs[i] = 0.01f * float((i % 97) + 1);
                    ctx.copy_sync(dHostKs, hHKs.data(), hHKs.size() * 4);
                    ctx.copy_sync(dHostVs, hHKs.data(), hHKs.size() * 4);
                }

                l0::QsaKvStreamMapDesc hMap{dPt, dSb, dSs, dSr, dMb, dMs, dCtl, n_blks, n_slots};
                l0::KvStreamWriteDesc hSd{};
                hSd.host_k[0] = dHostK; hSd.host_v[0] = dHostV;
                hSd.host_k_scale[0] = dHostKs; hSd.host_v_scale[0] = dHostVs;
                hSd.page_table = dPt;
                hSd.host_capacity = host_cap;
                hSd.segment_tokens = host_cap;
                hSd.last_segment_tokens = host_cap;
                hSd.num_segments = 1;
                auto* dMap = static_cast<l0::QsaKvStreamMapDesc*>(arena.allocate(sizeof(hMap)));
                auto* dSd = static_cast<l0::KvStreamWriteDesc*>(arena.allocate(sizeof(hSd)));
                ctx.copy_sync(dMap, &hMap, sizeof(hMap));
                ctx.copy_sync(dSd, &hSd, sizeof(hSd));

                const int ab_str = btopk + 4;
                std::vector<int32_t> hLog(2 * ab_str, 0);
                for (int i = 0; i < btopk; ++i) {
                    hLog[i] = i * 5 + 3;
                    hLog[ab_str + i] = i * 5 + 3;
                }
                auto* dLog = static_cast<int32_t*>(arena.allocate(hLog.size() * 4));
                auto* dRes = static_cast<int32_t*>(arena.allocate(hLog.size() * 4));
                auto* dCtrl = static_cast<GraphControl*>(arena.allocate(2 * sizeof(GraphControl)));
                ctx.copy_sync(dLog, hLog.data(), hLog.size() * 4);
                GraphControl hc[2]{};
                hc[0].step = 400; hc[0].seq_len = 401;
                hc[1].step = 401; hc[1].seq_len = 402;
                ctx.copy_sync(dCtrl, hc, sizeof(hc));
                ctx.sync_compute();

                run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                    return l0::append_qsa_kv_stream_resolve_ctrl_l0(
                        ctx, cl, dMap, dSd, dSlotK, dSlotV, is_i8 ? DType::I8 : DType::BF16,
                        dSlotKs, dSlotVs, dLog, dRes, dCtrl, 2, kv_h, slot_toks, hd, btopk);
                });

                std::vector<int32_t> gotRes(2 * ab_str), gotCtl(16);
                ctx.copy_sync(gotRes.data(), dRes, gotRes.size() * 4);
                ctx.copy_sync(gotCtl.data(), dCtl, 16 * 4);
                std::vector<uint8_t> gotSK(size_t(kv_h) * slot_toks * hd * elem_b);
                ctx.copy_sync(gotSK.data(), dSlotK, gotSK.size());
                std::vector<float> gotSKs(is_i8 ? kv_h * slot_toks : 0);
                if (is_i8) ctx.copy_sync(gotSKs.data(), dSlotKs, gotSKs.size() * 4);

                int errs = 0;
                if (gotCtl[2] != btopk + 1) ++errs; // 16 active blocks + 1 tail block (100)
                for (int i = 0; i < btopk; ++i) {
                    const int sl = gotRes[i];
                    const int lb = hLog[i];
                    if (sl < 0 || sl >= n_slots || gotRes[ab_str + i] != sl) { ++errs; continue; }
                    for (int h = 0; h < kv_h; ++h) {
                        for (int t = 0; t < 4; ++t) {
                            const size_t s_off = (size_t(h) * slot_toks + sl * 4 + t) * hd * elem_b;
                            const size_t h_off = (size_t(h) * host_cap + lb * 4 + t) * hd * elem_b;
                            if (std::memcmp(gotSK.data() + s_off, hHK.data() + h_off, hd * elem_b) != 0) ++errs;
                            if (is_i8 && gotSKs[h * slot_toks + sl * 4 + t] != hHKs[h * host_cap + lb * 4 + t]) ++errs;
                        }
                    }
                }
                // Run a second time: all blocks must be hits (ctl[2] == 0)!
                run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                    return l0::append_qsa_kv_stream_resolve_ctrl_l0(
                        ctx, cl, dMap, dSd, dSlotK, dSlotV, is_i8 ? DType::I8 : DType::BF16,
                        dSlotKs, dSlotVs, dLog, dRes, dCtrl, 2, kv_h, slot_toks, hd, btopk);
                });
                ctx.copy_sync(gotCtl.data(), dCtl, 16 * 4);
                if (gotCtl[2] != 0) ++errs;
                check_true(errs == 0, "append_qsa_kv_stream_resolve_ctrl_l0 mismatch");
            };
            run_stream_resolve(false);
            run_stream_resolve(true);
            std::printf("  [PASS] qsa_kv_stream_resolve_ctrl_l0 (BF16 + INT8 miss copy & hit resolve, rows=2, 0 errors)\n");
        }
    }
}

void test_sdpa_prefill_qsa_d256(Context& ctx) {
    std::printf("\n=== [Test] ESIMD XMX dpas<8,GTile> QSA Sparse Prefill SDPA (D=256) ===\n");
    constexpr int D = 256;
    auto run_case = [&](int count, int num_heads, int kv_heads, int max_seq,
                        int start_pos, int block_topk, bool kv_int8, bool has_gate,
                        bool use_valid_counts) {
        const int heads_per_kv = num_heads / kv_heads;
        const int stride_ab = block_topk;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<bf16> hQ(static_cast<size_t>(count) * num_heads * D);
        std::vector<bf16> hG(static_cast<size_t>(count) * num_heads * D);
        std::vector<bf16> hKbf(static_cast<size_t>(kv_heads) * max_seq * D);
        std::vector<bf16> hVbf(static_cast<size_t>(kv_heads) * max_seq * D);
        fill_bf16(hQ, 4201 + count + num_heads, -0.5f, 0.5f);
        fill_bf16(hG, 4202 + count, -1.5f, 1.5f);
        fill_bf16(hKbf, 4203 + max_seq, -0.5f, 0.5f);
        fill_bf16(hVbf, 4204 + max_seq, -0.5f, 0.5f);

        std::vector<int8_t> hKi8(hKbf.size()), hVi8(hVbf.size());
        std::vector<float> hKs(static_cast<size_t>(kv_heads) * max_seq), hVs(hKs.size());
        for (int kh = 0; kh < kv_heads; ++kh) {
            for (int t = 0; t < max_seq; ++t) {
                float km = 1e-6f, vm = 1e-6f;
                const size_t base = (static_cast<size_t>(kh) * max_seq + t) * D;
                for (int d = 0; d < D; ++d) {
                    km = std::max(km, std::abs(static_cast<float>(hKbf[base + d])));
                    vm = std::max(vm, std::abs(static_cast<float>(hVbf[base + d])));
                }
                const float ks = km / 127.0f, vs = vm / 127.0f;
                hKs[static_cast<size_t>(kh) * max_seq + t] = ks;
                hVs[static_cast<size_t>(kh) * max_seq + t] = vs;
                for (int d = 0; d < D; ++d) {
                    hKi8[base + d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(static_cast<float>(hKbf[base + d]) / ks)), -127, 127));
                    hVi8[base + d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(static_cast<float>(hVbf[base + d]) / vs)), -127, 127));
                }
            }
        }

        std::vector<int32_t> hAB(static_cast<size_t>(count) * stride_ab, 0);
        std::vector<int32_t> hVC(static_cast<size_t>(count) * 2, 0);
        std::mt19937 rng(7777 + count + (kv_int8 ? 11 : 0));
        for (int r = 0; r < count; ++r) {
            const int vis = start_pos + r + 1;
            const int ncomp = vis / 4;
            const bool sparse = (ncomp > block_topk);
            const int nab = sparse ? block_topk : ncomp;
            hVC[r * 2 + 0] = nab;
            hVC[r * 2 + 1] = vis - ncomp * 4;
            if (sparse) {
                std::vector<int> perm(ncomp);
                for (int b = 0; b < ncomp; ++b) perm[b] = b;
                std::shuffle(perm.begin(), perm.end(), rng);
                for (int b = 0; b < block_topk; ++b) {
                    hAB[static_cast<size_t>(r) * stride_ab + b] = perm[b];
                }
            }
        }

        DeviceArena arena(ctx, 32 * 1024 * 1024);
        auto* dQ = static_cast<bf16*>(arena.allocate(hQ.size() * 2));
        auto* dG = has_gate ? static_cast<bf16*>(arena.allocate(hG.size() * 2)) : nullptr;
        auto* dO = static_cast<bf16*>(arena.allocate(hQ.size() * 2));
        void* dK = arena.allocate(kv_int8 ? hKi8.size() : hKbf.size() * 2);
        void* dV = arena.allocate(kv_int8 ? hVi8.size() : hVbf.size() * 2);
        float* dKs = kv_int8 ? static_cast<float*>(arena.allocate(hKs.size() * 4)) : nullptr;
        float* dVs = kv_int8 ? static_cast<float*>(arena.allocate(hVs.size() * 4)) : nullptr;
        auto* dAB = static_cast<int32_t*>(arena.allocate(hAB.size() * 4));
        auto* dVC = use_valid_counts ? static_cast<int32_t*>(arena.allocate(hVC.size() * 4)) : nullptr;
        ctx.copy_sync(dQ, hQ.data(), hQ.size() * 2);
        if (has_gate) ctx.copy_sync(dG, hG.data(), hG.size() * 2);
        if (kv_int8) {
            ctx.copy_sync(dK, hKi8.data(), hKi8.size());
            ctx.copy_sync(dV, hVi8.data(), hVi8.size());
            ctx.copy_sync(dKs, hKs.data(), hKs.size() * 4);
            ctx.copy_sync(dVs, hVs.data(), hVs.size() * 4);
        } else {
            ctx.copy_sync(dK, hKbf.data(), hKbf.size() * 2);
            ctx.copy_sync(dV, hVbf.data(), hVbf.size() * 2);
        }
        ctx.copy_sync(dAB, hAB.data(), hAB.size() * 4);
        if (use_valid_counts) ctx.copy_sync(dVC, hVC.data(), hVC.size() * 4);

        sdpa_prefill_qsa_d256_bf16(
            ctx, dQ, dK, dV, kv_int8 ? DType::I8 : DType::BF16,
            dKs, dVs, dG, dO, dAB, stride_ab, dVC,
            count, num_heads, kv_heads, max_seq, start_pos, block_topk, scale);
        ctx.sync_compute();

        std::vector<bf16> got(hQ.size());
        ctx.copy_sync(got.data(), dO, got.size() * 2);

        float max_abs = 0.0f;
        for (int r = 0; r < count; ++r) {
            const int vis = start_pos + r + 1;
            const int ncomp = vis / 4;
            const bool sparse = (ncomp > block_topk);
            const int nab = sparse ? block_topk : ncomp;
            const int tstart = ncomp * 4;
            const int tlen = vis - tstart;
            std::vector<int> toks;
            toks.reserve(static_cast<size_t>(nab) * 4 + tlen);
            for (int b = 0; b < nab; ++b) {
                const int blk = sparse ? hAB[static_cast<size_t>(r) * stride_ab + b] : b;
                for (int c = 0; c < 4; ++c) toks.push_back(blk * 4 + c);
            }
            for (int t = 0; t < tlen; ++t) toks.push_back(tstart + t);

            for (int h = 0; h < num_heads; ++h) {
                const int kh = h / heads_per_kv;
                const size_t q_off = (static_cast<size_t>(r) * num_heads + h) * D;
                std::vector<float> scores(toks.size());
                float mx = -1e30f;
                for (size_t ti = 0; ti < toks.size(); ++ti) {
                    const int tok = toks[ti];
                    const size_t kv_off = (static_cast<size_t>(kh) * max_seq + tok) * D;
                    float dot = 0.0f;
                    const float ks = kv_int8 ? hKs[static_cast<size_t>(kh) * max_seq + tok] : 1.0f;
                    for (int d = 0; d < D; ++d) {
                        const float kf = kv_int8 ? (static_cast<float>(hKi8[kv_off + d]) * ks)
                                                 : static_cast<float>(hKbf[kv_off + d]);
                        dot += static_cast<float>(hQ[q_off + d]) * kf;
                    }
                    scores[ti] = dot * scale;
                    mx = std::max(mx, scores[ti]);
                }
                float sum = 0.0f;
                for (float& s : scores) {
                    s = std::exp(std::max(-88.0f, s - mx));
                    sum += s;
                }
                const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                for (int d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (size_t ti = 0; ti < toks.size(); ++ti) {
                        const int tok = toks[ti];
                        const size_t kv_off = (static_cast<size_t>(kh) * max_seq + tok) * D;
                        const float vs = kv_int8 ? hVs[static_cast<size_t>(kh) * max_seq + tok] : 1.0f;
                        const float vf = kv_int8 ? (static_cast<float>(hVi8[kv_off + d]) * vs)
                                                 : static_cast<float>(hVbf[kv_off + d]);
                        acc += scores[ti] * vf;
                    }
                    float ref = static_cast<float>(bf16(acc * inv_sum));
                    if (has_gate) {
                        const float g = static_cast<float>(hG[q_off + d]);
                        ref = static_cast<float>(bf16(ref * (1.0f / (1.0f + std::exp(-g)))));
                    }
                    max_abs = std::max(max_abs, std::abs(static_cast<float>(got[q_off + d]) - ref));
                }
            }
        }
        std::printf("  sdpa_prefill_qsa(cnt=%2d,H=%2d,KV=%d,start=%2d,topk=%2d,%s,%s,vc=%d) | max_abs=%.5f\n",
                    count, num_heads, kv_heads, start_pos, block_topk,
                    kv_int8 ? "I8  " : "BF16", has_gate ? "gate" : "nogt",
                    use_valid_counts ? 1 : 0, max_abs);
        check_true(max_abs < 0.015f, "sdpa_prefill_qsa_d256_bf16 mismatch");
    };

    // Dense + sparse boundary crossing, arbitrary tails (0..3), G=8 (35B) & G=4 (80B), BF16 & INT8, gate & no-gate
    run_case(17, 16, 2, 128, 0,  8, false, true,  false);
    run_case(15, 16, 2, 128, 40, 8, false, false, true);
    run_case(17, 16, 2, 128, 35, 8, true,  true,  true);
    run_case(13, 16, 4, 128, 30, 6, false, true,  false);
    run_case(13, 16, 4, 128, 30, 6, true,  false, true);
    std::printf("  [PASS] ESIMD XMX dpas<8,GTile> QSA Sparse Prefill SDPA (all 5 variants)\n");

    // Also test gdn_chunk_scan_xmx_f32 vs exact FP32 gdn_chunk_scan_f32
    {
        constexpr int heads = 4, count = 41, D = 128, P = 386;
        std::vector<float> hPrep(size_t(count) * heads * P), hState0(size_t(heads) * D * D);
        fill_f32(hPrep, 5501, -0.3f, 0.3f);
        fill_f32(hState0, 5502, -0.2f, 0.2f);
        // Normalize q, k and set realistic beta/decay
        for (int t = 0; t < count; ++t) {
            for (int h = 0; h < heads; ++h) {
                float* r = hPrep.data() + (size_t(t) * heads + h) * P;
                float qn = 0.0f, kn = 0.0f;
                for (int d = 0; d < D; ++d) { qn += r[d] * r[d]; kn += r[D + d] * r[D + d]; }
                qn = 1.0f / std::sqrt(qn + 1e-6f);
                kn = 1.0f / std::sqrt(kn + 1e-6f);
                for (int d = 0; d < D; ++d) { r[d] *= qn; r[D + d] *= kn; }
                r[3 * D + 0] = 0.25f;
                r[3 * D + 1] = 0.92f;
            }
        }
        DeviceArena arena(ctx, 16 * 1024 * 1024);
        auto dPrep = TensorView::make_1d(arena.allocate(hPrep.size() * 4), int64_t(hPrep.size()), DType::F32);
        auto dSref = TensorView::make_3d(arena.allocate(hState0.size() * 4), heads, D, D, DType::F32);
        auto dSxmx = TensorView::make_3d(arena.allocate(hState0.size() * 4), heads, D, D, DType::F32);
        auto dRref = TensorView::make_3d(arena.allocate(size_t(count) * heads * D * 4), count, heads, D, DType::F32);
        auto dRxmx = TensorView::make_3d(arena.allocate(size_t(count) * heads * D * 4), count, heads, D, DType::F32);
        ctx.copy_sync(dPrep.data, hPrep.data(), dPrep.nbytes());
        ctx.copy_sync(dSref.data, hState0.data(), dSref.nbytes());
        ctx.copy_sync(dSxmx.data, hState0.data(), dSxmx.nbytes());
        gdn_chunk_scan_f32(ctx, dPrep, dSref, dRref, heads, count);
        gdn_chunk_scan_xmx_f32(ctx, dPrep, dSxmx, dRxmx, heads, count);
        ctx.sync_compute();
        std::vector<float> sRef(hState0.size()), sXmx(hState0.size()), rRef(size_t(count) * heads * D), rXmx(size_t(count) * heads * D);
        ctx.copy_sync(sRef.data(), dSref.data, dSref.nbytes());
        ctx.copy_sync(sXmx.data(), dSxmx.data, dSxmx.nbytes());
        ctx.copy_sync(rRef.data(), dRref.data, dRref.nbytes());
        ctx.copy_sync(rXmx.data(), dRxmx.data, dRxmx.nbytes());
        double s_err = 0, s_ref = 0, r_err = 0, r_ref = 0;
        for (size_t i = 0; i < sRef.size(); ++i) { double d = sXmx[i] - sRef[i]; s_err += d * d; s_ref += double(sRef[i]) * sRef[i]; }
        for (size_t i = 0; i < rRef.size(); ++i) { double d = rXmx[i] - rRef[i]; r_err += d * d; r_ref += double(rRef[i]) * rRef[i]; }
        const double st_nrmse = std::sqrt(s_err / std::max(s_ref, 1e-12));
        const double raw_nrmse = std::sqrt(r_err / std::max(r_ref, 1e-12));
        std::printf("  gdn_chunk_scan_xmx_f32 (H=%d,T=%d) | st_nrmse=%.6f raw_nrmse=%.6f\n", heads, count, st_nrmse, raw_nrmse);
        check_true(st_nrmse < 5e-3 && raw_nrmse < 5e-3, "gdn_chunk_scan_xmx_f32 accuracy mismatch");
        std::printf("  [PASS] ESIMD XMX dpas<8,8> GDN Chunk Scan (H=%d, T=%d)\n", heads, count);
    }

    // Test LargeTile Grouped SwiGLU GEMM + Partial-M LargeTile Grouped GEMM (variable expert rows)
    {
        constexpr int E = 4, H = 256, I = 256;
        const std::vector<int32_t> hOff = {0, 173, 309, 511, 690}; // skewed non-multiple-of-128 rows!
        const int T = hOff.back();
        std::vector<bf16> hA(size_t(T) * H), hWgu(size_t(E) * 2 * I * H), hWdn(size_t(E) * H * I);
        fill_bf16(hA, 6101, -0.4f, 0.4f);
        fill_bf16(hWgu, 6102, -0.25f, 0.25f);
        fill_bf16(hWdn, 6103, -0.25f, 0.25f);
        DeviceArena arena(ctx, 16 * 1024 * 1024);
        auto dA   = TensorView::make_2d(arena.allocate(hA.size() * 2), T, H, DType::BF16);
        auto dWgu = TensorView::make_3d(arena.allocate(hWgu.size() * 2), E, 2 * I, H, DType::BF16);
        auto dWdn = TensorView::make_3d(arena.allocate(hWdn.size() * 2), E, H, I, DType::BF16);
        auto dOff = TensorView::make_1d(arena.allocate(hOff.size() * 4), E + 1, DType::I32);
        auto dA2  = TensorView::make_2d(arena.allocate(size_t(T) * I * 2), T, I, DType::BF16);
        auto dC2  = TensorView::make_2d(arena.allocate(size_t(T) * H * 4), T, H, DType::F32);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dWgu.data, hWgu.data(), dWgu.nbytes());
        ctx.copy_sync(dWdn.data, hWdn.data(), dWdn.nbytes());
        ctx.copy_sync(dOff.data, hOff.data(), dOff.nbytes());

        grouped_swiglu_gemm_bf16(ctx, dA, dWgu, dOff, dA2, true);
        grouped_gemm_bf16(ctx, dA2, dWdn, dOff, dC2, true);
        ctx.sync_compute();

        std::vector<bf16> gA2(size_t(T) * I);
        std::vector<float> gC2(size_t(T) * H);
        ctx.copy_sync(gA2.data(), dA2.data, dA2.nbytes());
        ctx.copy_sync(gC2.data(), dC2.data, dC2.nbytes());

        float max_e1 = 0.0f, max_e2 = 0.0f;
        for (int e = 0; e < E; ++e) {
            for (int r : {hOff[e], (hOff[e] + hOff[e + 1]) / 2, hOff[e + 1] - 1}) {
                std::vector<float> a2_ref(I);
                for (int j = 0; j < I; ++j) {
                    float g = 0.0f, u = 0.0f;
                    const size_t wg_off = (size_t(e) * 2 * I + j) * H;
                    const size_t wu_off = (size_t(e) * 2 * I + I + j) * H;
                    for (int k = 0; k < H; ++k) {
                        const float av = float(hA[size_t(r) * H + k]);
                        g += av * float(hWgu[wg_off + k]);
                        u += av * float(hWgu[wu_off + k]);
                    }
                    const float ref = float(bf16((g / (1.0f + std::exp(-g))) * u));
                    a2_ref[j] = ref;
                    max_e1 = std::max(max_e1, std::abs(float(gA2[size_t(r) * I + j]) - ref));
                }
                for (int c = 0; c < H; ++c) {
                    float acc = 0.0f;
                    const size_t wd_off = (size_t(e) * H + c) * I;
                    for (int j = 0; j < I; ++j) acc += a2_ref[j] * float(hWdn[wd_off + j]);
                    max_e2 = std::max(max_e2, std::abs(gC2[size_t(r) * H + c] - acc));
                }
            }
        }
        std::printf("  grouped_swiglu_large + down_partialM | max_e1=%.5f max_e2=%.5f\n", max_e1, max_e2);
        check_true(max_e1 < 0.05f && max_e2 < 0.08f, "GroupedSwigluGemmLargeBf16 mismatch");
        std::printf("  [PASS] LargeTile Grouped SwiGLU (BM=128,BN=128) + Partial-M LargeTile Down GEMM\n");
    }
}

// =========================================================================
// Test 14: Single-Stream TG Ops
//   14a. Multi-step ESIMD GDN 3-step & 4-step (sigmoid & silu, all conv_head=0..2, Eager + L0)
//   14b. Multi-row ESIMD Argmax+Margin (rows=1..4, V=248320 + odd tails + ties + NaN/Inf)
//   14c. Monolithic L0 WaitOnEvents/HostSignal + Coherent Ordered Accumulate (3 epochs x 2 stages)
// =========================================================================
void test_wave1_to_3_tg_ops(Context& ctx) {
    std::printf("[Test 14] Single-Stream TG Ops (GDN 3/4-Step, Argmax+Margin, Monolithic L0 Coherent Accumulate)...\n");
    DeviceArena arena(ctx, 128 * 1024 * 1024);

    // 14a. Multi-Step ESIMD GDN 3-step & 4-step (sigmoid & silu, conv_head=0,1,2, Eager + L0)
    {
        auto run_gdn_kstep = [&](int steps, bool sig_gate, int conv_head) {
            arena.rewind(0);
            constexpr int q_heads = 4, v_heads = 8, D = 128;
            const int q_dim = q_heads * D;
            const int v_dim = v_heads * D;
            const int qkv_dim = 2 * q_dim + v_dim;
            const int lin_stride = qkv_dim + v_dim + 2 * v_heads;
            const float eps = 1e-6f;
            const float scale = 1.0f / std::sqrt(float(D));

            std::vector<bf16> hLin(steps * lin_stride), hConvW(qkv_dim * 4), hDtBias(v_heads);
            std::vector<float> hNormW(D), hALog(v_heads), hState(v_heads * D * D), hConvS(3 * qkv_dim);
            fill_bf16(hLin, 14200 + steps * 7 + conv_head, -0.5f, 0.5f);
            fill_bf16(hConvW, 14210, -0.4f, 0.4f);
            fill_bf16(hDtBias, 14220, -0.5f, 0.5f);
            fill_f32(hNormW, 14230, 0.5f, 1.5f);
            fill_f32(hALog, 14240, -1.5f, 0.5f);
            fill_f32(hState, 14250, -0.3f, 0.3f);
            fill_f32(hConvS, 14260, -0.4f, 0.4f);

            auto* dLin = static_cast<bf16*>(arena.allocate(hLin.size() * 2));
            auto* dConvW = static_cast<bf16*>(arena.allocate(hConvW.size() * 2));
            auto* dNormW = static_cast<float*>(arena.allocate(hNormW.size() * 4));
            auto* dALog = static_cast<float*>(arena.allocate(hALog.size() * 4));
            auto* dDtBias = static_cast<bf16*>(arena.allocate(hDtBias.size() * 2));
            auto* dSRef = static_cast<float*>(arena.allocate(hState.size() * 4));
            auto* dSEag = static_cast<float*>(arena.allocate(hState.size() * 4));
            auto* dSL0 = static_cast<float*>(arena.allocate(hState.size() * 4));
            auto* dCRef = static_cast<float*>(arena.allocate(hConvS.size() * 4));
            auto* dCEag = static_cast<float*>(arena.allocate(hConvS.size() * 4));
            auto* dCL0 = static_cast<float*>(arena.allocate(hConvS.size() * 4));
            auto* dORef = static_cast<bf16*>(arena.allocate(steps * v_dim * 2));
            auto* dOEag = static_cast<bf16*>(arena.allocate(steps * v_dim * 2));
            auto* dOL0 = static_cast<bf16*>(arena.allocate(steps * v_dim * 2));
            auto* dHead = static_cast<int*>(arena.allocate(16));

            ctx.copy_sync(dLin, hLin.data(), hLin.size() * 2);
            ctx.copy_sync(dConvW, hConvW.data(), hConvW.size() * 2);
            ctx.copy_sync(dNormW, hNormW.data(), hNormW.size() * 4);
            ctx.copy_sync(dALog, hALog.data(), hALog.size() * 4);
            ctx.copy_sync(dDtBias, hDtBias.data(), hDtBias.size() * 2);
            ctx.copy_sync(dSRef, hState.data(), hState.size() * 4);
            ctx.copy_sync(dSEag, hState.data(), hState.size() * 4);
            ctx.copy_sync(dSL0, hState.data(), hState.size() * 4);
            ctx.copy_sync(dCRef, hConvS.data(), hConvS.size() * 4);
            ctx.copy_sync(dCEag, hConvS.data(), hConvS.size() * 4);
            ctx.copy_sync(dCL0, hConvS.data(), hConvS.size() * 4);
            ctx.copy_sync(dHead, &conv_head, sizeof(int));

            for (int s = 0; s < steps; ++s) {
                gdn_decode_esimd_bf16(
                    ctx, dLin + size_t(s) * lin_stride, dConvW, dNormW, dALog, dDtBias,
                    dSRef, dCRef, dORef + size_t(s) * v_dim,
                    (conv_head + s) % 3, nullptr, q_heads, v_heads, eps, scale, sig_gate, true);
            }
            if (steps == 3) {
                gdn_decode_3step_esimd_bf16(
                    ctx, dLin, dConvW, dNormW, dALog, dDtBias, dSEag, dCEag, dOEag,
                    conv_head, nullptr, q_heads, v_heads, eps, scale, sig_gate, true);
            } else {
                gdn_decode_4step_esimd_bf16(
                    ctx, dLin, dConvW, dNormW, dALog, dDtBias, dSEag, dCEag, dOEag,
                    conv_head, nullptr, q_heads, v_heads, eps, scale, sig_gate, true);
            }
            ctx.sync_compute();

            run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                if (steps == 3) {
                    l0::append_gdn_decode_3step_esimd_bf16_l0(
                        ctx, cl, dLin, dConvW, dNormW, dALog, dDtBias, dSL0, dCL0, dOL0,
                        0, dHead, q_heads, v_heads, eps, scale, sig_gate, /*commit_history=*/false);
                } else {
                    l0::append_gdn_decode_4step_esimd_bf16_l0(
                        ctx, cl, dLin, dConvW, dNormW, dALog, dDtBias, dSL0, dCL0, dOL0,
                        0, dHead, q_heads, v_heads, eps, scale, sig_gate, /*commit_history=*/false);
                }
                ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "b gdnk");
                return l0::append_gdn_commit_conv_history_esimd_l0(
                    ctx, cl, dLin, dCL0, 0, dHead, q_heads, v_heads, steps);
            });

            std::vector<bf16> oRef(steps * v_dim), oEag(steps * v_dim), oL0(steps * v_dim);
            std::vector<float> sRef(hState.size()), sEag(hState.size()), sL0(hState.size());
            std::vector<float> cRef(hConvS.size()), cEag(hConvS.size()), cL0(hConvS.size());
            ctx.copy_sync(oRef.data(), dORef, oRef.size() * 2);
            ctx.copy_sync(oEag.data(), dOEag, oEag.size() * 2);
            ctx.copy_sync(oL0.data(), dOL0, oL0.size() * 2);
            ctx.copy_sync(sRef.data(), dSRef, sRef.size() * 4);
            ctx.copy_sync(sEag.data(), dSEag, sEag.size() * 4);
            ctx.copy_sync(sL0.data(), dSL0, sL0.size() * 4);
            ctx.copy_sync(cRef.data(), dCRef, cRef.size() * 4);
            ctx.copy_sync(cEag.data(), dCEag, cEag.size() * 4);
            ctx.copy_sync(cL0.data(), dCL0, cL0.size() * 4);

            int errs = 0;
            for (size_t i = 0; i < oRef.size(); ++i) {
                const float r = float(oRef[i]);
                if (std::abs(float(oEag[i]) - r) > 5e-3f + 5e-3f * std::abs(r) ||
                    std::abs(float(oL0[i]) - r) > 5e-3f + 5e-3f * std::abs(r)) ++errs;
            }
            for (size_t i = 0; i < sRef.size(); ++i) {
                const float r = sRef[i];
                if (std::abs(sEag[i] - r) > 2e-4f + 2e-4f * std::abs(r) ||
                    std::abs(sL0[i] - r) > 2e-4f + 2e-4f * std::abs(r)) ++errs;
            }
            for (size_t i = 0; i < cRef.size(); ++i) {
                if (cEag[i] != cRef[i] || cL0[i] != cRef[i]) ++errs;
            }
            if (errs != 0) {
                std::fprintf(stderr, "  GDN %d-step FAIL (sig=%d head=%d): errs=%d\n", steps, int(sig_gate), conv_head, errs);
            }
            check_true(errs == 0, "gdn_decode_kstep mismatch");
        };
        for (int steps : {3, 4}) {
            for (bool sig : {true, false}) {
                for (int head : {0, 1, 2}) {
                    run_gdn_kstep(steps, sig, head);
                }
            }
        }
        std::printf("  [PASS] 14b: Multi-Step ESIMD GDN 3-step & 4-step (sigmoid/silu x conv_head=0..2, Eager+L0, 0 errors)\n");
    }

    // 14c. Multi-row ESIMD Argmax+Margin (rows=1..4, V=248320 + odd tails + ties + NaN/Inf)
    {
        auto run_argmax_case = [&](int rows, int V, bool edge_cases) {
            arena.rewind(0);
            std::vector<bf16> hLogits(size_t(rows) * V);
            fill_bf16(hLogits, 14300 + rows * 13 + V, -12.0f, 12.0f);
            if (edge_cases && rows == 4 && V >= 33) {
                hLogits[0 * V + 17] = bf16(25.0f);
                hLogits[0 * V + 31] = bf16(25.0f);
                hLogits[1 * V + 5] = sycl::bit_cast<bf16>(uint16_t(0x7FC0u));
                hLogits[1 * V + 12] = bf16(19.5f);
                hLogits[1 * V + 29] = bf16(18.0f);
                for (int i = 0; i < V; ++i) hLogits[2 * V + i] = bf16(-5.0f - float(i % 7));
                hLogits[2 * V + 11] = sycl::bit_cast<bf16>(uint16_t(0x8000u));
                hLogits[2 * V + 22] = bf16(-1.5f);
                hLogits[3 * V + 3] = sycl::bit_cast<bf16>(uint16_t(0x7F80u));
                hLogits[3 * V + 19] = bf16(21.0f);
            }

            auto* dLogits = static_cast<bf16*>(arena.allocate(hLogits.size() * 2));
            auto* dScratch = static_cast<int32_t*>(arena.allocate(size_t(rows) * 320 * 4));
            auto* dOut = static_cast<ArgmaxMarginResult*>(arena.allocate(size_t(rows) * sizeof(ArgmaxMarginResult)));
            PinnedHostBuffer hOutBuf(ctx, size_t(rows) * sizeof(ArgmaxMarginResult));
            ctx.copy_sync(dLogits, hLogits.data(), hLogits.size() * 2);

            run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_argmax_margin_rows_bf16_l0(
                    ctx, cl, dLogits, dScratch, dOut, hOutBuf.as<ArgmaxMarginResult>(), rows, V);
            });

            const auto* got = hOutBuf.as<ArgmaxMarginResult>();
            int errs = 0;
            for (int r = 0; r < rows; ++r) {
                float ref_v1 = -std::numeric_limits<float>::infinity();
                int ref_i1 = -1;
                float ref_v2 = -std::numeric_limits<float>::infinity();
                int ref_nf = 0;
                for (int i = 0; i < V; ++i) {
                    const uint16_t raw = sycl::bit_cast<uint16_t>(hLogits[size_t(r) * V + i]);
                    if ((raw & 0x7FFFu) >= 0x7F80u) ref_nf = 1;
                    if ((raw & 0x7FFFu) > 0x7F80u) continue;
                    const float fv = float(hLogits[size_t(r) * V + i]);
                    if (ref_i1 < 0 || fv > ref_v1) {
                        ref_v2 = ref_v1;
                        ref_v1 = fv;
                        ref_i1 = i;
                    } else if (fv > ref_v2) {
                        ref_v2 = fv;
                    }
                }
                if (ref_i1 < 0) ref_i1 = 0;
                if (got[r].index != ref_i1 || got[r].top1 != ref_v1 ||
                    got[r].top2 != ref_v2 || got[r].nonfinite != ref_nf) {
                    std::vector<int32_t> dbgSc(size_t(rows) * 320);
                    ctx.copy_sync(dbgSc.data(), dScratch, dbgSc.size() * 4);
                    const int32_t* rs = dbgSc.data() + size_t(r) * 320;
                    std::fprintf(stderr,
                        "  ArgmaxMargin FAIL (rows=%d,V=%d,r=%d): got=(%d,%.4f,%.4f,%d) ref=(%d,%.4f,%.4f,%d) sc[0]=(%d,%d,%d,%d) sc[1]=(%d,%d)\n",
                        rows, V, r, got[r].index, got[r].top1, got[r].top2, got[r].nonfinite,
                        ref_i1, ref_v1, ref_v2, ref_nf,
                        rs[0], rs[64], rs[128], rs[192], rs[1], rs[65]);
                    ++errs;
                }
            }
            check_true(errs == 0, "append_argmax_margin_rows_bf16_l0 mismatch");
        };
        run_argmax_case(1, 248320, false);
        run_argmax_case(2, 248320, false);
        run_argmax_case(3, 248320, false);
        run_argmax_case(4, 248320, true);
        run_argmax_case(4, 31, false);
        run_argmax_case(4, 33, true);
        std::printf("  [PASS] 14c: Multi-Row Argmax+Margin (rows=1..4, V=248320/31/33, ties/NaN/Inf, 0 errors)\n");
    }

    // 14c. Monolithic L0 WaitOnEvents/HostSignal + Coherent Ordered Accumulate (3 epochs x 2 stages)
    {
        arena.rewind(0);
        constexpr int topK = 4, H = 2048;
        EventPool evPool(ctx, 6, true, false);
        PinnedHostBuffer cpuValsBuf(ctx, size_t(topK) * H * sizeof(float));
        PinnedHostBuffer r2rBuf(ctx, 16 * sizeof(int));
        PinnedHostBuffer wBuf(ctx, 16 * sizeof(float));

        auto* hCpuVals = cpuValsBuf.as<float>();
        auto* hR2r = r2rBuf.as<int>();
        auto* hW = wBuf.as<float>();

        auto* dDown = static_cast<float*>(arena.allocate(size_t(topK) * H * sizeof(float)));
        auto* dOut0 = static_cast<bf16*>(arena.allocate(H * sizeof(bf16)));
        auto* dOut1 = static_cast<bf16*>(arena.allocate(H * sizeof(bf16)));
        std::vector<float> hDown(size_t(topK) * H, 1.0f);
        ctx.copy_sync(dDown, hDown.data(), hDown.size() * sizeof(float));

        ze_command_list_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx.compute_ordinal(), 0};
        ze_command_list_handle_t cl = nullptr;
        ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &desc, &cl), "mono cl create");
        ze_event_handle_t evGpu0 = evPool.event(0), evCpu0 = evPool.event(1);
        ze_event_handle_t evGpu1 = evPool.event(2), evCpu1 = evPool.event(3);
        ze_event_handle_t evDone = evPool.event(4);
        // Stage 0
        ze_check(zeCommandListAppendBarrier(cl, evGpu0, 0, nullptr), "mono sig0");
        ze_check(zeCommandListAppendWaitOnEvents(cl, 1, &evCpu0), "mono wait0");
        l0::append_moe_ordered_accumulate_bf16_l0(
            ctx, cl, dDown, hCpuVals, hR2r, hW, nullptr, nullptr, dOut0, topK, H);
        ze_check(zeCommandListAppendBarrier(cl, evGpu1, 0, nullptr), "mono sig1");
        // Stage 1 (reuses exact same hCpuVals/hR2r/hW addresses -> tests GPU L1/L2 uncached coherency!)
        ze_check(zeCommandListAppendWaitOnEvents(cl, 1, &evCpu1), "mono wait1");
        l0::append_moe_ordered_accumulate_bf16_l0(
            ctx, cl, dDown, hCpuVals, hR2r, hW, nullptr, nullptr, dOut1, topK, H);
        ze_check(zeCommandListAppendBarrier(cl, evDone, 0, nullptr), "mono done");
        ze_check(zeCommandListClose(cl), "mono cl close");

        for (uint32_t epoch = 1; epoch <= 3; ++epoch) {
            evPool.reset_all();
            ze_check(zeCommandQueueExecuteCommandLists(ctx.ze_compute_queue(), 1, &cl, nullptr), "mono exec");
            for (int st = 0; st < 2; ++st) {
                evPool.host_sync(static_cast<uint32_t>(st * 2));
                const float cpu_val = float(epoch * 10 + st + 1);
                for (int d = 0; d < H; ++d) hCpuVals[d] = cpu_val;
                hR2r[0] = 0;  hR2r[1] = -1; hR2r[2] = -1; hR2r[3] = -1;
                hW[0] = 0.5f; hW[1] = 0.25f; hW[2] = 0.125f; hW[3] = 0.125f;
                std::atomic_thread_fence(std::memory_order_release);
                _mm_sfence();
                evPool.host_signal(static_cast<uint32_t>(st * 2 + 1));
            }
            evPool.host_sync(4);

            std::vector<bf16> g0(H), g1(H);
            ctx.copy_sync(g0.data(), dOut0, H * 2);
            ctx.copy_sync(g1.data(), dOut1, H * 2);
            const bf16 exp0(float(epoch * 10 + 1) * 0.5f + 1.0f * 0.5f);
            const bf16 exp1(float(epoch * 10 + 2) * 0.5f + 1.0f * 0.5f);
            int errs = 0;
            for (int d = 0; d < H; ++d) {
                if (g0[d] != exp0 || g1[d] != exp1) ++errs;
            }
            if (errs != 0) {
                std::fprintf(stderr, "  Monolithic coherency FAIL epoch=%u: g0=%.3f(exp %.3f) g1=%.3f(exp %.3f) errs=%d\n",
                             epoch, float(g0[0]), float(exp0), float(g1[0]), float(exp1), errs);
            }
            check_true(errs == 0, "monolithic L0 WaitOnEvents + coherent ordered accumulate mismatch");
        }
        ze_check(zeCommandListDestroy(cl), "mono cl destroy");
        std::printf("  [PASS] 14c: Monolithic L0 WaitOnEvents/HostSignal + Coherent Ordered Accumulate (3 epochs x 2 stages, 0 errors)\n");
    }
}

enum class PairOrder { Reverse, Same, Shuffled };

const char* routed_mode_name(l0::RoutedMoeMode mode) {
    using Mode = l0::RoutedMoeMode;
    switch (mode) {
    case Mode::TileCachedL1L2: return "gc2_77";
    case Mode::Pair: return "pair";
    default: return "slot";
    }
}

template<class Bench>
void bench_routed_moe(Context& ctx, DeviceArena& arena, Bench& bench_l0, bool reverse_pair, PairOrder order, l0::RoutedMoeMode candidate_mode) {
    using Mode = l0::RoutedMoeMode;
    // Routed MoE Nested256 (H=2048, I=512, numE=8 and 16)
    for (int numE : {8, 16}) {
        arena.rewind(0);
        constexpr int H = 2048, I = 512, topK = 8, C = 4;
        const size_t gu_wb = size_t(2 * I) * (H / 2);
        const size_t gu_cb = size_t(2 * I) * (H / 64);
        const size_t dn_wb = size_t(H) * (I / 2);
        const size_t dn_cb = size_t(H) * (I / 64);
        const size_t exp_bytes = gu_wb + gu_cb + dn_wb + dn_cb;
        auto* dQmap = static_cast<float*>(arena.allocate(256 * 4));
        auto* dNabs = static_cast<float*>(arena.allocate(256 * 4));
        auto* dX = static_cast<bf16*>(arena.allocate(2 * H * 2));
        auto* dH = static_cast<bf16*>(arena.allocate(numE * I * 2));
        auto* dDn = static_cast<float*>(arena.allocate(2 * topK * H * 4));
        auto* dPool = static_cast<uint8_t*>(arena.allocate(size_t(C * numE) * exp_bytes));
        PinnedHostBuffer hSlotsBuf(ctx, size_t(C * numE) * sizeof(MoeNf4NestedSlotDesc));
        PinnedHostBuffer hRanksBuf(ctx, size_t(numE) * sizeof(int));
        PinnedHostBuffer hToksBuf(ctx, size_t(numE) * sizeof(int));
        auto* hSlots = static_cast<MoeNf4NestedSlotDesc*>(hSlotsBuf.data());
        auto* hRanks = static_cast<int*>(hRanksBuf.data());
        auto* hToks = static_cast<int*>(hToksBuf.data());
        for (int i = 0; i < numE; ++i) { hRanks[i] = i % topK; hToks[i] = i / topK; }
        for (int c = 0; c < C; ++c) {
            for (int i = 0; i < numE; ++i) {
                uint8_t* base = dPool + size_t(c * numE + i) * exp_bytes;
                auto& sd = hSlots[c * numE + i];
                sd.gate_up_packed = base;
                sd.gate_up_nested.codes = base + gu_wb;
                sd.gate_up_nested.nested_absmax = dNabs;
                sd.gate_up_nested.nested_quant_map = dQmap;
                sd.gate_up_nested.offset = 0.0f;
                sd.gate_up_nested.blocksize = 256;
                sd.down_packed = base + gu_wb + gu_cb;
                sd.down_nested.codes = base + gu_wb + gu_cb + dn_wb;
                sd.down_nested.nested_absmax = dNabs;
                sd.down_nested.nested_quant_map = dQmap;
                sd.down_nested.offset = 0.0f;
                sd.down_nested.blocksize = 256;
            }
        }
        // Reproducible nonzero inputs, NF4 bytes, code indices and positive scales.
        std::mt19937 rng(7729);
        std::vector<uint8_t> pool(size_t(C * numE) * exp_bytes);
        for (auto& b : pool) b = uint8_t(rng());
        std::vector<bf16> input(2 * H);
        fill_bf16(input, 193);
        std::vector<float> qmap(256), absmax(256);
        std::iota(qmap.begin(), qmap.end(), 0.f);
        for (auto& v : qmap) v = (v + 1.f) / 256.f;
        fill_f32(absmax, 927, 0.02f, 0.15f);
        ctx.copy_sync(dPool, pool.data(), pool.size());
        ctx.copy_sync(dX, input.data(), input.size() * sizeof(bf16));
        ctx.copy_sync(dQmap, qmap.data(), qmap.size() * sizeof(float));
        ctx.copy_sync(dNabs, absmax.data(), absmax.size() * sizeof(float));
        const int tokens_per_call = numE / topK;
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "moe_n256_gu (E=%d,H=2048,I=512)", numE);
        bench_l0(lbl, C, 32, double(numE) * (gu_wb + gu_cb), 40, [&](ze_command_list_handle_t cl, int c) {
            l0::append_moe_nf4_nested256_gate_up_swiglu_bf16_l0(
                ctx, cl, hSlots + c * numE, nullptr, numE > 8 ? hToks : nullptr, dQmap, dX, dH, numE, H, I);
        }, tokens_per_call);
        std::snprintf(lbl, sizeof(lbl), "moe_n256_dn (E=%d,I=512,H=2048)", numE);
        bench_l0(lbl, C, 32, double(numE) * (dn_wb + dn_cb), 40, [&](ze_command_list_handle_t cl, int c) {
            l0::append_moe_nf4_nested256_down_to_rank_f32_l0(
                ctx, cl, hSlots + c * numE, nullptr, hRanks, numE > 8 ? hToks : nullptr, dQmap, dH, dDn, numE, topK, I, H);
        }, tokens_per_call);

        // Also benchmark the routed variants (used in Aila L0 decode!)
        auto* dMap = static_cast<int*>(arena.allocate(256 * 4));
        auto* dRids = static_cast<int*>(arena.allocate(numE * 4));
        std::vector<int> hMap(256, -1), hRids(numE);
        // Keep all logical ranks. Mixed residency drops every fourth expert;
        // count resident matches separately from the routing intersection.
        for (int mixed = 0; mixed <= (numE == 16); ++mixed) {
            for (int e = 0; e < numE; ++e) hMap[e] = mixed && e % 4 == 3 ? -1 : e;
            ctx.copy_sync(dMap, hMap.data(), hMap.size() * sizeof(int));
            for (int pairs = 0; pairs <= (numE == 16 ? topK : 0); ++pairs) {
                std::iota(hRids.begin(), hRids.end(), 0);
                for (int j = 0; j < numE - topK; ++j)
                    hRids[topK + j] = (j < pairs ? topK : numE) - 1 - j;
                // Change rank positions only. Preserve the same expert set and hit count.
                if (numE == 16) {
                    if (order == PairOrder::Same) std::reverse(hRids.begin(), hRids.begin() + topK);
                    if (order == PairOrder::Shuffled) {
                        std::mt19937 order_rng(8924 + pairs);
                        std::shuffle(hRids.begin(), hRids.begin() + topK, order_rng);
                        std::shuffle(hRids.begin() + topK, hRids.end(), order_rng);
                    }
                }
                ctx.copy_sync(dRids, hRids.data(), numE * sizeof(int));
                int hits = 0, shared = 0;
                for (int j = 0; j < numE; ++j) {
                    if (hMap[hRids[j]] < 0) continue;
                    ++hits;
                    if (j >= topK && hRids[j] < topK) ++shared;
                }
                for (int mode = 0; mode < (numE == 16 ? 2 : 1); ++mode) {
                    const bool candidate = numE == 16 && mode == (reverse_pair ? 0 : 1);
                    const auto policy = candidate ? candidate_mode : Mode::Slot;
                    const int reads = hits - (policy == Mode::Pair ? shared : 0);
                    auto gu = [&](ze_command_list_handle_t cl, int c) {
                        l0::append_moe_nf4_nested256_gate_up_swiglu_routed_bf16_l0(
                            ctx, cl, hSlots + c * numE, dMap, dRids, dQmap, dX, dH, numE / topK, topK, H, I, policy);
                    };
                    auto dn = [&](ze_command_list_handle_t cl, int c) {
                        l0::append_moe_nf4_nested256_down_to_rank_routed_f32_l0(
                            ctx, cl, hSlots + c * numE, dMap, dRids, dQmap, dH, dDn, numE / topK, topK, I, H, policy);
                    };
                    // Bytes are logical packed weights + codes, not DRAM counters.
                    auto measure = [&](const char* op, size_t bytes, auto record) {
                        std::snprintf(lbl, sizeof(lbl), "moe_%s_%s E=%d mix=%d p=%d hot=%d hits=%d",
                                      op, routed_mode_name(policy), numE, mixed, pairs, shared, hits);
                        bench_l0(lbl, C, 32, double(reads) * bytes, 40, record, tokens_per_call);
                    };
                    measure("gu", gu_wb + gu_cb, gu);
                    measure("dn", dn_wb + dn_cb, dn);
                    measure("chain", exp_bytes, [&](ze_command_list_handle_t cl, int c) {
                        gu(cl, c);
                        ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "GU -> Down");
                        dn(cl, c);
                    });
                }
            }
        }
    }
}


static void test_batch2_moe_safety_regressions(Context& ctx) {
    std::printf("[Test Batch2] MoE/Quant Safety Regressions (GDN odd heads, NN grouped N%%64!=0, offsets clamp, W8A16 L0, QSA D256)...\n");
    DeviceArena arena(ctx, 32 * 1024 * 1024);

    auto expect_throws = [](auto&& fn, const char* msg) {
        bool threw = false;
        try {
            fn();
        } catch (const AurexException&) {
            threw = true;
        }
        check_true(threw, msg);
    };

    // 1. GDN Chunk Scan XMX with odd heads=3, count=19 (verifies 8B-aligned kP=386 OWORD loads)
    {
        arena.reset();
        const int heads = 3, count = 19, D = 128, P = 3 * D + 2;
        std::vector<float> hP(static_cast<size_t>(count) * heads * P);
        std::vector<float> hS0(static_cast<size_t>(heads) * D * D);
        fill_f32(hP, 7101, -0.15f, 0.15f);
        fill_f32(hS0, 7102, -0.1f, 0.1f);
        for (int t = 0; t < count; ++t) {
            for (int h = 0; h < heads; ++h) {
                float* r = hP.data() + (static_cast<size_t>(t) * heads + h) * P;
                r[3 * D + 0] = 0.25f; // beta
                r[3 * D + 1] = 0.92f; // alpha (decay)
            }
        }
        std::vector<float> refS = hS0;
        std::vector<float> refOut(static_cast<size_t>(count) * heads * D, 0.0f);
        for (int t = 0; t < count; ++t) {
            for (int h = 0; h < heads; ++h) {
                const float* r = hP.data() + (static_cast<size_t>(t) * heads + h) * P;
                const float* q = r;
                const float* k = r + D;
                const float* v = r + 2 * D;
                const float beta = r[3 * D + 0];
                const float alpha = r[3 * D + 1];
                float* S = refS.data() + static_cast<size_t>(h) * D * D;
                for (int i = 0; i < D * D; ++i) S[i] *= alpha;
                std::vector<float> ks(D, 0.0f);
                for (int i = 0; i < D; ++i) {
                    const float ki = k[i];
                    for (int j = 0; j < D; ++j) ks[j] += ki * S[i * D + j];
                }
                std::vector<float> delta(D, 0.0f);
                for (int j = 0; j < D; ++j) delta[j] = beta * (v[j] - ks[j]);
                for (int i = 0; i < D; ++i) {
                    const float ki = k[i];
                    for (int j = 0; j < D; ++j) S[i * D + j] += ki * delta[j];
                }
                float* out = refOut.data() + (static_cast<size_t>(t) * heads + h) * D;
                for (int i = 0; i < D; ++i) {
                    const float qi = q[i];
                    for (int j = 0; j < D; ++j) out[j] += qi * S[i * D + j];
                }
            }
        }
        auto dP = TensorView::make_3d(arena.allocate(hP.size() * 4), count, heads, P, DType::F32);
        auto dS = TensorView::make_3d(arena.allocate(hS0.size() * 4), heads, D, D, DType::F32);
        auto dO = TensorView::make_3d(arena.allocate(refOut.size() * 4), count, heads, D, DType::F32);
        ctx.copy_sync(dP.data, hP.data(), dP.nbytes());
        ctx.copy_sync(dS.data, hS0.data(), dS.nbytes());
        gdn_chunk_scan_xmx_f32(ctx, dP, dS, dO, heads, count);
        ctx.sync_compute();
        std::vector<float> hO(refOut.size());
        ctx.copy_sync(hO.data(), dO.data, dO.nbytes());
        float max_diff = 0.0f;
        for (size_t i = 0; i < refOut.size(); ++i) {
            check_true(std::isfinite(hO[i]), "Batch2 GDN odd-head output must be finite");
            max_diff = std::max(max_diff, std::abs(hO[i] - refOut[i]));
        }
        check_true(max_diff < 5e-2f, "Batch2 GDN odd-head output mismatch vs CPU ref");
    }

    // 2. Non-transposed grouped_gemm_bf16 (N=96, N%64!=0) & grouped_swiglu_gemm_bf16 (I=96, I%64!=0)
    // plus out-of-range offsets clamping guard.
    {
        arena.reset();
        const int E = 2, T = 10, N = 96, K = 64;
        std::vector<bf16> hA(T * K), hW(E * K * N);
        fill_bf16(hA, 7201, -0.5f, 0.5f);
        fill_bf16(hW, 7202, -0.5f, 0.5f);
        std::vector<int32_t> hOff = {0, 4, 10};
        auto dA = TensorView::make_2d(arena.allocate(hA.size() * 2), T, K, DType::BF16);
        auto dW = TensorView::make_3d(arena.allocate(hW.size() * 2), E, K, N, DType::BF16);
        auto dOff = TensorView::make_1d(arena.allocate(hOff.size() * 4), E + 1, DType::I32);
        auto dC = TensorView::make_2d(arena.allocate(T * N * 2), T, N, DType::BF16);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dW.data, hW.data(), dW.nbytes());
        ctx.copy_sync(dOff.data, hOff.data(), dOff.nbytes());
        grouped_gemm_bf16(ctx, dA, dW, dOff, dC, false, nullptr);
        ctx.sync_compute();
        std::vector<bf16> hC(T * N);
        ctx.copy_sync(hC.data(), dC.data, dC.nbytes());
        for (int e = 0; e < E; ++e) {
            for (int r = hOff[e]; r < hOff[e + 1]; ++r) {
                for (int n = 0; n < N; ++n) {
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        acc += static_cast<float>(hA[r * K + k]) *
                               static_cast<float>(hW[(e * K + k) * N + n]);
                    }
                    check_true(std::abs(static_cast<float>(hC[r * N + n]) - acc) < 0.08f + 0.02f * std::abs(acc),
                               "Batch2 NN grouped_gemm_bf16 N=96 mismatch");
                }
            }
        }

        // Clamped out-of-range offsets must not page fault
        std::vector<int32_t> badOff = {-5, 4, 999};
        ctx.copy_sync(dOff.data, badOff.data(), dOff.nbytes());
        grouped_gemm_bf16(ctx, dA, dW, dOff, dC, false, nullptr);
        ctx.sync_compute();

        // Grouped SwiGLU NN with I=96 (I%64!=0)
        const int I = 96;
        std::vector<bf16> hWsw(E * K * (2 * I));
        fill_bf16(hWsw, 7205, -0.4f, 0.4f);
        auto dWsw = TensorView::make_3d(arena.allocate(hWsw.size() * 2), E, K, 2 * I, DType::BF16);
        auto dOsw = TensorView::make_2d(arena.allocate(T * I * 2), T, I, DType::BF16);
        ctx.copy_sync(dWsw.data, hWsw.data(), dWsw.nbytes());
        ctx.copy_sync(dOff.data, hOff.data(), dOff.nbytes());
        grouped_swiglu_gemm_bf16(ctx, dA, dWsw, dOff, dOsw, false);
        ctx.sync_compute();
        std::vector<bf16> hOsw(T * I);
        ctx.copy_sync(hOsw.data(), dOsw.data, dOsw.nbytes());
        for (int e = 0; e < E; ++e) {
            for (int r = hOff[e]; r < hOff[e + 1]; ++r) {
                for (int i = 0; i < I; ++i) {
                    float g = 0.0f, u = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        const float av = static_cast<float>(hA[r * K + k]);
                        g += av * static_cast<float>(hWsw[(e * K + k) * (2 * I) + i]);
                        u += av * static_cast<float>(hWsw[(e * K + k) * (2 * I) + I + i]);
                    }
                    const float ref = (g / (1.0f + std::exp(-g))) * u;
                    check_true(std::abs(static_cast<float>(hOsw[r * I + i]) - ref) < 0.08f + 0.03f * std::abs(ref),
                               "Batch2 NN grouped_swiglu_gemm_bf16 I=96 mismatch");
                }
            }
        }
    }

    // 3. Positive dimension guards (K==0 / N==0) and L0 W8A16 IO + null cmd_list validation
    {
        arena.reset();
        void* p = arena.allocate(64 * 64 * 2);
        auto dW0 = TensorView::make_2d(p, 64, 0, DType::I8);
        auto dS0 = TensorView::make_2d(p, 64, 0, DType::F32);
        auto dX0 = TensorView::make_2d(p, 1, 0, DType::BF16);
        auto dY0 = TensorView::make_2d(p, 1, 64, DType::BF16);
        expect_throws([&]() { gemv_w8a16_bf16(ctx, dW0, dS0, dX0, dY0, 64); },
                      "Batch2 gemv_w8a16_bf16 must reject K==0");

        auto dW = TensorView::make_2d(arena.allocate(64 * 64), 64, 64, DType::I8);
        auto dS = TensorView::make_2d(arena.allocate(64 * 4), 64, 1, DType::F32);
        auto dX_bad = TensorView::make_2d(arena.allocate(64 * 2), 1, 32, DType::BF16);
        auto dY = TensorView::make_2d(arena.allocate(64 * 2), 1, 64, DType::BF16);
        ze_command_list_desc_t cl_desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx.compute_ordinal(), 0};
        ze_command_list_handle_t cl = nullptr;
        ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cl_desc, &cl), "cl create b2");
        expect_throws([&]() { l0::append_gemv_w8a16_bf16_l0(ctx, nullptr, dW, dS, dY, dY, 64); },
                      "Batch2 append_gemv_w8a16_bf16_l0 must reject null cmd_list");
        expect_throws([&]() { l0::append_gemv_w8a16_bf16_l0(ctx, cl, dW, dS, dX_bad, dY, 64); },
                      "Batch2 append_gemv_w8a16_bf16_l0 must reject mismatched x");
        expect_throws([&]() { l0::append_gemm_w8a16_bf16_l0(ctx, cl, dX_bad, dW, dS, dY, 64); },
                      "Batch2 append_gemm_w8a16_bf16_l0 must reject mismatched A");
        zeCommandListDestroy(cl);
    }

    // 4. QSA D256 prefill host upper-bound checks & device OOB active_blocks safety
    {
        arena.reset();
        const int count = 4, num_heads = 4, kv_heads = 1, max_seq = 16, D = 256;
        auto* dQ = static_cast<bf16*>(arena.allocate(count * num_heads * D * 2));
        auto* dK = static_cast<bf16*>(arena.allocate(kv_heads * max_seq * D * 2));
        auto* dV = static_cast<bf16*>(arena.allocate(kv_heads * max_seq * D * 2));
        auto* dO = static_cast<bf16*>(arena.allocate(count * num_heads * D * 2));
        ctx.sycl_queue().memset(dQ, 0, count * num_heads * D * 2);
        ctx.sycl_queue().memset(dK, 0, kv_heads * max_seq * D * 2);
        ctx.sycl_queue().memset(dV, 0, kv_heads * max_seq * D * 2);
        ctx.sync_compute();

        expect_throws([&]() {
            sdpa_prefill_qsa_d256_bf16(ctx, dQ, dK, dV, DType::BF16, nullptr, nullptr, nullptr, dO,
                                       nullptr, 0, nullptr, count, num_heads, kv_heads, max_seq, 14, 16, 1.0f / 16.0f);
        }, "Batch2 QSA D256 must reject start_pos + count > max_seq_len");

        expect_throws([&]() {
            sdpa_prefill_qsa_d256_bf16(ctx, dQ, dK, dV, DType::BF16, nullptr, nullptr, nullptr, dO,
                                       nullptr, 0, nullptr, count, num_heads, kv_heads, max_seq, 12, 2, 1.0f / 16.0f);
        }, "Batch2 QSA D256 must reject null active_blocks when sparse");

        // Device OOB block index in active_blocks must be guarded without page fault
        std::vector<int32_t> hBlks(count * 2, 9999);
        auto* dBlks = static_cast<int32_t*>(arena.allocate(hBlks.size() * 4));
        ctx.copy_sync(dBlks, hBlks.data(), hBlks.size() * 4);
        sdpa_prefill_qsa_d256_bf16(ctx, dQ, dK, dV, DType::BF16, nullptr, nullptr, nullptr, dO,
                                   dBlks, 2, nullptr, count, num_heads, kv_heads, max_seq, 12, 2, 1.0f / 16.0f);
        ctx.sync_compute();
    }

    std::printf("  [PASS] Test Batch2 (MoE/Quant/GDN/QSA safety regressions: 0 errors)\n");
}

int main(int argc, char** argv) {
    try {
        bool do_bench = false;
        PairOrder order = PairOrder::Reverse;
        bool do_bench_35b = false, pair_only = false, reverse_pair = false;
        auto candidate_mode = l0::RoutedMoeMode::Pair;
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--bench") do_bench = true;
            if (arg == "--bench-gc2-77" || arg == "--bench-pair") {
                const auto requested = arg == "--bench-gc2-77" ? l0::RoutedMoeMode::TileCachedL1L2
                                                               : l0::RoutedMoeMode::Pair;
                if (pair_only && requested != candidate_mode)
                    throw AurexException("--bench-pair and --bench-gc2-77 are mutually exclusive");
                pair_only = do_bench_35b = true;
                candidate_mode = requested;
            }
            if (arg == "--same-rank" || arg == "--shuffle-ranks") {
                const auto requested = arg == "--same-rank" ? PairOrder::Same : PairOrder::Shuffled;
                if (order != PairOrder::Reverse && order != requested)
                    throw AurexException("--same-rank and --shuffle-ranks are mutually exclusive");
                order = requested;
            }
            if (arg == "--reverse-pair") reverse_pair = true;
            if (arg == "--bench-35b") do_bench_35b = true;
        }
        Context ctx;
        const auto& info = ctx.device_info();
        std::printf("=========================================================================\n");
        std::printf("  Aurex Module 5 (MoE Grouped GEMM + W8A16/W8A8 Quant) Unit Tests\n");
        std::printf("  Device: %s | EUs=%u\n", info.name.c_str(), info.num_eus);
        std::printf("=========================================================================\n");

        if (!do_bench_35b) {
            test_grouped_gemm_bf16(ctx);
            test_gemv_w8a16(ctx);
            test_gemm_w8a16(ctx);
            test_gemm_w8a8(ctx);
            test_grouped_swiglu_and_n32_gemm(ctx);
            test_hc_decode_esimd(ctx);
            test_hc_w8a16_ple_nf4_quant(ctx);
            test_moe_nested256_esimd(ctx);
            test_gdn_decode_esimd(ctx);
            test_moe_front_router_accum_esimd(ctx);
            test_phase2_llm_ext_ops(ctx);
            test_wave1b_sampling_routed_qsa(ctx);
            test_pair_replay<2048, 512>(ctx);
            test_pair_replay<1024, 512>(ctx);
            test_pair_replay<2048, 256>(ctx);
            test_sdpa_prefill_qsa_d256(ctx);
            test_wave1_to_3_tg_ops(ctx);
            test_batch2_moe_safety_regressions(ctx);
        }

        if (do_bench_35b) {
            std::printf("\n=== Qwen4-35B-A3B Native L0 Kernel Microbench ===\n");
            std::printf("MoE rank order=%s, first mode=%s\n",
                        order == PairOrder::Same ? "same" : order == PairOrder::Shuffled ? "shuffled" : "reverse",
                        reverse_pair ? routed_mode_name(candidate_mode) : "slot");
            DeviceArena arena(ctx, 160 * 1024 * 1024);

            auto bench_l0 = [&](const char* name, int copies, int repeats_per_run, double bytes_per_call,
                                int calls_per_window, auto record_one, int tokens_per_call = 1) {
                ze_command_list_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx.compute_ordinal(), 0};
                ze_command_list_handle_t cl = nullptr;
                ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &desc, &cl), "cl create");
                for (int it = 0; it < repeats_per_run; ++it) {
                    record_one(cl, it % copies);
                    ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "b");
                }
                ze_check(zeCommandListClose(cl), "cl close");
                ze_command_queue_handle_t q = ctx.ze_compute_queue();
                for (int w = 0; w < 3; ++w) {
                    ze_check(zeCommandQueueExecuteCommandLists(q, 1, &cl, nullptr), "exec warmup");
                    ze_check(zeCommandQueueSynchronize(q, UINT64_MAX), "sync warmup");
                }
                constexpr int kRuns = 10;
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < kRuns; ++r) {
                    ze_check(zeCommandQueueExecuteCommandLists(q, 1, &cl, nullptr), "exec");
                    ze_check(zeCommandQueueSynchronize(q, UINT64_MAX), "sync");
                }
                const auto t1 = std::chrono::steady_clock::now();
                ze_check(zeCommandListDestroy(cl), "cl destroy");
                const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() /
                                  static_cast<double>(kRuns * repeats_per_run);
                const double gbps = (bytes_per_call > 0.0) ? (bytes_per_call / 1e3) / us : 0.0;
                const double ms = us * calls_per_window / 1000.0;
                if (tokens_per_call > 1) {
                    std::printf("  %-36s | %6.2f us/call | %6.1f GB/s | x%-2d = %5.3f ms/window | %5.3f ms/input-token\n",
                                name, us, gbps, calls_per_window, ms, ms / tokens_per_call);
                } else {
                    std::printf("  %-36s | %6.2f us | %6.1f GB/s | x%-2d = %5.3f ms/tok\n",
                                name, us, gbps, calls_per_window, ms);
                }
            };

            if (pair_only) {
                bench_routed_moe(ctx, arena, bench_l0, reverse_pair, order, candidate_mode);
                return 0;
            }

            // 1. Hyper-Connection (H=2048, G=4, R=256)
            for (int rows : {1, 2}) {
                arena.rewind(0);
                constexpr int G = 4, D = 2048, R = 256, C = 10;
                auto* dH = static_cast<bf16*>(arena.allocate(rows * G * D * 2));
                auto* dY = static_cast<bf16*>(arena.allocate(rows * D * 2));
                auto* dInj = static_cast<float*>(arena.allocate(rows * G * 4));
                auto* dNW = static_cast<float*>(arena.allocate(G * D * 4));
                auto* dN = static_cast<bf16*>(arena.allocate(rows * G * D * 2));
                auto* dAct = static_cast<bf16*>(arena.allocate(rows * R * 2));
                auto* dX = static_cast<bf16*>(arena.allocate(rows * D * 2));
                auto* dWd = static_cast<bf16*>(arena.allocate(static_cast<size_t>(C) * R * G * D * 2));
                auto* dWi = static_cast<bf16*>(arena.allocate(static_cast<size_t>(C) * G * G * D * 2));
                auto* dWu = static_cast<bf16*>(arena.allocate(static_cast<size_t>(C) * G * D * R * 2));
                ctx.sycl_queue().memset(dH, 0, rows * G * D * 2);
                ctx.sycl_queue().memset(dNW, 0, G * D * 4);
                ctx.sycl_queue().memset(dN, 0, rows * G * D * 2);
                ctx.sycl_queue().memset(dAct, 0, rows * R * 2);
                ctx.sycl_queue().wait_and_throw();
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "hc_norm (H=2048,G=4) r=%d", rows);
                bench_l0(lbl, 1, 80, rows * (G * D * 6 + D * 2) + G * D * 4, 81, [&](ze_command_list_handle_t cl, int) {
                    l0::append_hc_inject_add_grouped_rms_norm_bf16_l0(ctx, cl, dH, dY, dInj, dNW, dN, 1e-6f, rows, G, D, true);
                });
                std::snprintf(lbl, sizeof(lbl), "hc_down (R=256,K=8192) r=%d", rows);
                bench_l0(lbl, C, 40, (R + G) * G * D * 2.0, 81, [&](ze_command_list_handle_t cl, int c) {
                    l0::append_hc_decode_down_inject_bf16_l0(ctx, cl, dN, dWd + size_t(c) * R * G * D,
                        dWi + size_t(c) * G * G * D, dAct, dInj, R, D, G, rows);
                });
                std::snprintf(lbl, sizeof(lbl), "hc_up (D=2048,G=4,R=256) r=%d", rows);
                bench_l0(lbl, C, 40, G * D * R * 2.0, 81, [&](ze_command_list_handle_t cl, int c) {
                    l0::append_hc_decode_up_mix_bf16_l0(ctx, cl, dAct, dWu + size_t(c) * G * D * R, dN, dX, R, D, G, rows);
                });
                auto* dWdq = static_cast<int8_t*>(arena.allocate(static_cast<size_t>(C) * R * G * D));
                auto* dSdq = static_cast<bf16*>(arena.allocate(static_cast<size_t>(C) * R * (G * D / 64) * 2));
                auto* dWuq = static_cast<int8_t*>(arena.allocate(static_cast<size_t>(C) * G * D * R));
                auto* dSuq = static_cast<bf16*>(arena.allocate(static_cast<size_t>(C) * G * D * (R / 64) * 2));
                std::snprintf(lbl, sizeof(lbl), "hc_down_w8 (R=256,K=8192) r=%d", rows);
                bench_l0(lbl, C, 40, R * G * D * 1.03125 + G * G * D * 2.0, 81, [&](ze_command_list_handle_t cl, int c) {
                    l0::append_hc_decode_down_inject_w8a16_bf16_l0(
                        ctx, cl, dN, dWdq + size_t(c) * R * G * D,
                        dSdq + size_t(c) * R * (G * D / 64), DType::BF16,
                        dWi + size_t(c) * G * G * D, dAct, dInj, R, D, G, rows);
                });
                std::snprintf(lbl, sizeof(lbl), "hc_up_w8 (D=2048,G=4,R=256) r=%d", rows);
                bench_l0(lbl, C, 40, G * D * R * 1.03125, 81, [&](ze_command_list_handle_t cl, int c) {
                    l0::append_hc_decode_up_mix_w8a16_bf16_l0(
                        ctx, cl, dAct, dWuq + size_t(c) * G * D * R,
                        dSuq + size_t(c) * G * D * (R / 64), DType::BF16,
                        dN, dX, R, D, G, rows);
                });
            }

            // 1b. 8K Prefill HC W8A16 GEMM vs BF16 GEMM (M=7627, [256,8192] & [8192,256])
            {
                arena.rewind(0);
                constexpr int M = 7627, H4 = 8192, R = 256;
                auto dA_dn = TensorView::make_2d(arena.allocate(size_t(M) * H4 * 2), M, H4, DType::BF16);
                auto dC_dn = TensorView::make_2d(arena.allocate(size_t(M) * R * 2), M, R, DType::BF16);
                auto dWq_dn = TensorView::make_2d(arena.allocate(size_t(R) * H4), R, H4, DType::I8);
                auto dSq_dn = TensorView::make_2d(arena.allocate(size_t(R) * (H4 / 64) * 2), R, H4 / 64, DType::BF16);
                auto dWq_up = TensorView::make_2d(arena.allocate(size_t(H4) * R), H4, R, DType::I8);
                auto dSq_up = TensorView::make_2d(arena.allocate(size_t(H4) * (R / 64) * 2), H4, R / 64, DType::BF16);
                ctx.sycl_queue().memset(dA_dn.data, 0, size_t(M) * H4 * 2);
                ctx.sycl_queue().memset(dWq_dn.data, 1, size_t(R) * H4);
                ctx.sycl_queue().memset(dWq_up.data, 1, size_t(H4) * R);
                ctx.sync_compute();
                for (int w = 0; w < 3; ++w) {
                    gemm_w8a16_bf16(ctx, dA_dn, dWq_dn, dSq_dn, dC_dn, 64);
                    gemm_w8a16_bf16(ctx, dC_dn, dWq_up, dSq_up, dA_dn, 64);
                }
                ctx.sync_compute();
                const auto t0 = std::chrono::steady_clock::now();
                constexpr int kReps = 10;
                for (int i = 0; i < kReps; ++i) {
                    gemm_w8a16_bf16(ctx, dA_dn, dWq_dn, dSq_dn, dC_dn, 64);
                    gemm_w8a16_bf16(ctx, dC_dn, dWq_up, dSq_up, dA_dn, 64);
                }
                ctx.sync_compute();
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kReps;
                const double flops = 2.0 * 2.0 * M * H4 * R;
                std::printf("  %-36s | %6.2f ms (%.1f TFLOPs) | x81 = %5.1f ms/p8k\n",
                            "hc_prefill_w8a16 (M=7627, dn+up)", ms, (flops / 1e9) / ms, ms * 81.0);
            }

            // 2. NF4 GEMVs (BF16 absmax, group_size=64, standard map)
            struct Nf4Case { const char* name; int N; int K; int calls; bool gate_up; };
            const Nf4Case nf4_cases[] = {
                {"linear_all [10272,2048]", 10272, 2048, 30, false},
                {"linear_o   [2048,4096]",  2048,  4096, 30, false},
                {"full_qkv   [9216,2048]",  9216,  2048, 10, false},
                {"full_o     [2048,4096]",  2048,  4096, 10, false},
                {"shared_gu  [ff=512,2048]", 1024, 2048, 40, true},
                {"shared_dn  [2048,512]",   2048,   512, 40, false},
            };
            for (const auto& tc : nf4_cases) {
                const size_t wb = static_cast<size_t>(tc.N) * (tc.K / 2);
                const size_t sb = static_cast<size_t>(tc.N) * (tc.K / 64) * 2;
                const int copies = std::max(4, std::min(64, static_cast<int>((48 * 1024 * 1024) / (wb + sb))));
                for (int rows : {1, 2}) {
                    arena.rewind(0);
                    auto* dW = static_cast<uint8_t*>(arena.allocate(size_t(copies) * wb));
                    auto* dS = static_cast<bf16*>(arena.allocate(size_t(copies) * sb));
                    auto* dX = static_cast<bf16*>(arena.allocate(rows * tc.K * 2));
                    auto* dY = static_cast<bf16*>(arena.allocate(rows * tc.N * 2));
                    ctx.sycl_queue().memset(dX, 0, rows * tc.K * 2);
                    ctx.sycl_queue().wait_and_throw();
                    char lbl[64];
                    std::snprintf(lbl, sizeof(lbl), "%s r=%d", tc.name, rows);
                    bench_l0(lbl, copies, std::max(40, copies), double(wb + sb), tc.calls,
                             [&](ze_command_list_handle_t cl, int c) {
                        auto w_v = TensorView::make_2d(dW + size_t(c) * wb, tc.N, tc.K / 2, DType::U8);
                        auto s_v = TensorView::make_2d(reinterpret_cast<uint8_t*>(dS) + size_t(c) * sb, tc.N, tc.K / 64, DType::BF16);
                        auto x_v = (rows == 1) ? TensorView::make_1d(dX, tc.K, DType::BF16)
                                               : TensorView::make_2d(dX, rows, tc.K, DType::BF16);
                        const int outN = tc.gate_up ? (tc.N / 2) : tc.N;
                        auto y_v = (rows == 1) ? TensorView::make_1d(dY, outN, DType::BF16)
                                               : TensorView::make_2d(dY, rows, outN, DType::BF16);
                        if (tc.gate_up) {
                            l0::append_gemv_nf4_gate_up_swiglu_bf16_l0(ctx, cl, w_v, s_v, x_v, y_v, 64, nullptr);
                        } else {
                            l0::append_gemv_nf4_bf16_l0(ctx, cl, w_v, s_v, x_v, y_v, 64, nullptr);
                        }
                    });
                }
            }

            // 3. Router (moe_front_fused E=256, H=2048 + topk256)
            for (int rows : {1, 2}) {
                arena.rewind(0);
                constexpr int H = 2048, E = 256, C = 32;
                const size_t rw_b = size_t(E) * H * 2;
                const size_t sg_b = size_t(H) * 2;
                auto* dRw = static_cast<bf16*>(arena.allocate(size_t(C) * rw_b));
                auto* dSgw = static_cast<bf16*>(arena.allocate(size_t(C) * sg_b));
                auto* dX = static_cast<bf16*>(arena.allocate(rows * H * 2));
                auto* dSc = static_cast<bf16*>(arena.allocate(rows * E * 2));
                auto* dSg = static_cast<bf16*>(arena.allocate(rows * 2));
                auto* dIds = static_cast<int*>(arena.allocate(rows * 8 * 4));
                auto* dWts = static_cast<float*>(arena.allocate(rows * 8 * 4));
                ctx.sycl_queue().memset(dX, 0, rows * H * 2);
                ctx.sycl_queue().memset(dSc, 0, rows * E * 2);
                ctx.sycl_queue().wait_and_throw();
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "moe_front (E=256,H=2048) r=%d", rows);
                bench_l0(lbl, C, 64, double(rw_b + sg_b), 40, [&](ze_command_list_handle_t cl, int c) {
                    l0::append_moe_front_fused_bf16_l0(ctx, cl, dRw + size_t(c) * E * H,
                        dSgw + size_t(c) * H, dX, dSc, dSg, nullptr, H, E, rows);
                });
                std::snprintf(lbl, sizeof(lbl), "router_topk256 r=%d", rows);
                bench_l0(lbl, 1, 80, double(rows * E * 2), 40, [&](ze_command_list_handle_t cl, int) {
                    l0::append_router_softmax_topk256_bf16_l0(ctx, cl, dSc, dIds, dWts, rows, 8, true);
                });
            }

            // 4. GDN decode (q=16, v=32, D=128)
            {
                arena.rewind(0);
                constexpr int Q = 16, V = 32, D = 128, C = 16;
                const int qkv = (2 * Q + V) * D;
                const int lin_dim = qkv + V * D + 2 * V;
                const size_t st_b = size_t(V) * D * D * 4;
                const size_t cv_b = size_t(3) * qkv * 4;
                auto* dLin = static_cast<bf16*>(arena.allocate(2 * lin_dim * 2));
                auto* dCw = static_cast<bf16*>(arena.allocate(qkv * 4 * 2));
                auto* dNw = static_cast<float*>(arena.allocate(D * 4));
                auto* dAl = static_cast<float*>(arena.allocate(V * 4));
                auto* dDt = static_cast<bf16*>(arena.allocate(V * 2));
                auto* dSt = static_cast<float*>(arena.allocate(size_t(C) * st_b));
                auto* dCv = static_cast<float*>(arena.allocate(size_t(C) * cv_b));
                auto* dOut = static_cast<bf16*>(arena.allocate(2 * V * D * 2));
                auto* dHead = static_cast<int*>(arena.allocate(8));
                ctx.sycl_queue().memset(dLin, 0, 2 * lin_dim * 2);
                ctx.sycl_queue().memset(dSt, 0, size_t(C) * st_b);
                ctx.sycl_queue().memset(dCv, 0, size_t(C) * cv_b);
                ctx.sycl_queue().memset(dHead, 0, 8);
                ctx.sycl_queue().wait_and_throw();
                bench_l0("gdn_decode (q=16,v=32,D=128) 1-step", C, 48, double(st_b * 2), 30,
                         [&](ze_command_list_handle_t cl, int c) {
                    l0::append_gdn_decode_esimd_bf16_l0(ctx, cl, dLin, dCw, dNw, dAl, dDt,
                        dSt + size_t(c) * V * D * D, dCv + size_t(c) * 3 * qkv,
                        dOut, 0, dHead, Q, V, 1e-6f, 0.0f, true, true);
                });
                bench_l0("gdn_decode (q=16,v=32,D=128) 2-step", C, 48, double(st_b * 2), 30,
                         [&](ze_command_list_handle_t cl, int c) {
                    l0::append_gdn_decode_2step_esimd_bf16_l0(ctx, cl, dLin, dCw, dNw, dAl, dDt,
                        dSt + size_t(c) * V * D * D, dCv + size_t(c) * 3 * qkv,
                        dOut, 0, dHead, Q, V, 1e-6f, 0.0f, true, true);
                });
            }

            bench_routed_moe(ctx, arena, bench_l0, reverse_pair, order, candidate_mode);

            // 6. ESIMD GQA-Fused QSA SDPA (H=16, KV=2, D=256: BF16 S=256 & INT8 Sparse S=2051)
            {
                arena.rewind(0);
                constexpr int H = 16, KV = 2, D = 256, cap = 2200, C = 10;
                auto* dQ = static_cast<bf16*>(arena.allocate(H * D * 2));
                auto* dZ = static_cast<bf16*>(arena.allocate(H * D * 2));
                auto* dO = static_cast<bf16*>(arena.allocate(H * D * 2));
                auto* dP = static_cast<float*>(arena.allocate(H * 128 * 272 * 4));
                auto* dKbf = static_cast<bf16*>(arena.allocate(size_t(C) * KV * 256 * D * 2));
                auto* dVbf = static_cast<bf16*>(arena.allocate(size_t(C) * KV * 256 * D * 2));
                auto* dKi8 = static_cast<int8_t*>(arena.allocate(size_t(C) * KV * cap * D));
                auto* dVi8 = static_cast<int8_t*>(arena.allocate(size_t(C) * KV * cap * D));
                auto* dKs = static_cast<float*>(arena.allocate(size_t(C) * KV * cap * 4));
                auto* dVs = static_cast<float*>(arena.allocate(size_t(C) * KV * cap * 4));
                auto* dAB = static_cast<int*>(arena.allocate(516 * 4));
                auto* dCtrl256 = static_cast<GraphControl*>(arena.allocate(sizeof(GraphControl)));
                auto* dCtrl2051 = static_cast<GraphControl*>(arena.allocate(sizeof(GraphControl)));
                std::vector<int> hAB(516);
                for (int i = 0; i < 512; ++i) hAB[i] = i;
                hAB[512] = 2048; hAB[513] = 2049; hAB[514] = 2050; hAB[515] = 0;
                ctx.copy_sync(dAB, hAB.data(), 516 * 4);
                GraphControl c256{}; c256.seq_len = 256;
                GraphControl c2051{}; c2051.seq_len = 2051;
                ctx.copy_sync(dCtrl256, &c256, sizeof(c256));
                ctx.copy_sync(dCtrl2051, &c2051, sizeof(c2051));
                ctx.sycl_queue().memset(dQ, 0, H * D * 2);
                ctx.sycl_queue().memset(dZ, 0, H * D * 2);
                ctx.sycl_queue().memset(dKbf, 0, size_t(C) * KV * 256 * D * 2);
                ctx.sycl_queue().memset(dVbf, 0, size_t(C) * KV * 256 * D * 2);
                ctx.sycl_queue().memset(dKi8, 0, size_t(C) * KV * cap * D);
                ctx.sycl_queue().memset(dVi8, 0, size_t(C) * KV * cap * D);
                ctx.sycl_queue().memset(dKs, 0, size_t(C) * KV * cap * 4);
                ctx.sycl_queue().memset(dVs, 0, size_t(C) * KV * cap * 4);
                ctx.sycl_queue().wait_and_throw();

                bench_l0("sdpa_qsa256 BF16+gate S=256 sp=32", C, 40, double(KV * 256 * D * 2 * 2), 10,
                         [&](ze_command_list_handle_t cl, int c) {
                    l0::append_sdpa_decode_qsa_d256_ctrl_l0(
                        ctx, cl, dQ, dKbf + size_t(c) * KV * 256 * D, dVbf + size_t(c) * KV * 256 * D,
                        DType::BF16, nullptr, nullptr, dZ, dO, dP, dCtrl256,
                        1, H, KV, 256, 32, 0, nullptr, 0, 1.0f / 16.0f);
                });
                bench_l0("sdpa_qsa256 I8+gate S=2051 sp=64", C, 40, double(KV * 2051 * D * 2), 10,
                         [&](ze_command_list_handle_t cl, int c) {
                    l0::append_sdpa_decode_qsa_d256_ctrl_l0(
                        ctx, cl, dQ, dKi8 + size_t(c) * KV * cap * D, dVi8 + size_t(c) * KV * cap * D,
                        DType::I8, dKs + size_t(c) * KV * cap, dVs + size_t(c) * KV * cap,
                        dZ, dO, dP, dCtrl2051,
                        1, H, KV, cap, 64, 512, dAB, 516, 1.0f / 16.0f);
                });
                bench_l0("sdpa_qsa256 I8+gate S=2051 sp=128", C, 40, double(KV * 2051 * D * 2), 10,
                         [&](ze_command_list_handle_t cl, int c) {
                    l0::append_sdpa_decode_qsa_d256_ctrl_l0(
                        ctx, cl, dQ, dKi8 + size_t(c) * KV * cap * D, dVi8 + size_t(c) * KV * cap * D,
                        DType::I8, dKs + size_t(c) * KV * cap, dVs + size_t(c) * KV * cap,
                        dZ, dO, dP, dCtrl2051,
                        1, H, KV, cap, 128, 512, dAB, 516, 1.0f / 16.0f);
                });
            }

            // 7. ESIMD Radix Top-K / Top-P Sampling (V=248320, K=20)
            {
                arena.rewind(0);
                constexpr int V = 248320, K = 20;
                std::vector<bf16> hL(V);
                fill_bf16(hL, 10777, -6.0f, 6.0f);
                auto* dL = static_cast<bf16*>(arena.allocate(V * 2));
                auto* dOut = static_cast<int32_t*>(arena.allocate(16));
                ctx.copy_sync(dL, hL.data(), V * 2);
                for (int w = 0; w < 5; ++w) sample_topk_topp_bf16(ctx, dL, V, 1.0f / 0.7f, K, 0.9f, 0.42f, dOut);
                ctx.sync_compute();
                const auto t0 = std::chrono::steady_clock::now();
                constexpr int kReps = 50;
                for (int i = 0; i < kReps; ++i) sample_topk_topp_bf16(ctx, dL, V, 1.0f / 0.7f, K, 0.9f, 0.42f, dOut);
                ctx.sync_compute();
                const auto t1 = std::chrono::steady_clock::now();
                const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kReps;
                std::printf("  %-36s | %6.2f us | %6.1f GB/s | x%-2d = %5.3f ms/tok\n",
                            "sample_topk_topp (V=248320,K=20)", us, (double(V * 2) / 1e3) / us, 1, us / 1000.0);
            }

            // 8. 8K Prefill QSA Sparse XMX SDPA (1024-row sparse tile, H=16, KV=2, D=256, topk=512)
            {
                arena.rewind(0);
                constexpr int cnt = 1024, H = 16, KV = 2, D = 256, maxS = 7680, topk = 512;
                auto* dQ = static_cast<bf16*>(arena.allocate(size_t(cnt) * H * D * 2));
                auto* dG = static_cast<bf16*>(arena.allocate(size_t(cnt) * H * D * 2));
                auto* dO = static_cast<bf16*>(arena.allocate(size_t(cnt) * H * D * 2));
                auto* dKbf = static_cast<bf16*>(arena.allocate(size_t(KV) * maxS * D * 2));
                auto* dVbf = static_cast<bf16*>(arena.allocate(size_t(KV) * maxS * D * 2));
                auto* dKi8 = static_cast<int8_t*>(arena.allocate(size_t(KV) * maxS * D));
                auto* dVi8 = static_cast<int8_t*>(arena.allocate(size_t(KV) * maxS * D));
                auto* dKs = static_cast<float*>(arena.allocate(size_t(KV) * maxS * 4));
                auto* dVs = static_cast<float*>(arena.allocate(size_t(KV) * maxS * 4));
                auto* dAB = static_cast<int32_t*>(arena.allocate(size_t(cnt) * topk * 4));
                std::vector<int32_t> hAB(size_t(cnt) * topk);
                for (int r = 0; r < cnt; ++r) {
                    for (int b = 0; b < topk; ++b) hAB[size_t(r) * topk + b] = (b * 3 + (r & 7)) % 1500;
                }
                ctx.copy_sync(dAB, hAB.data(), hAB.size() * 4);
                ctx.sycl_queue().memset(dQ, 0, size_t(cnt) * H * D * 2);
                ctx.sycl_queue().memset(dG, 0, size_t(cnt) * H * D * 2);
                ctx.sycl_queue().memset(dKbf, 0, size_t(KV) * maxS * D * 2);
                ctx.sycl_queue().memset(dVbf, 0, size_t(KV) * maxS * D * 2);
                ctx.sycl_queue().memset(dKi8, 0, size_t(KV) * maxS * D);
                ctx.sycl_queue().memset(dVi8, 0, size_t(KV) * maxS * D);
                ctx.sycl_queue().memset(dKs, 0, size_t(KV) * maxS * 4);
                ctx.sycl_queue().memset(dVs, 0, size_t(KV) * maxS * 4);
                ctx.sycl_queue().wait_and_throw();

                for (bool i8 : {false, true}) {
                    for (int w = 0; w < 2; ++w) {
                        sdpa_prefill_qsa_d256_bf16(
                            ctx, dQ, i8 ? (void*)dKi8 : (void*)dKbf, i8 ? (void*)dVi8 : (void*)dVbf,
                            i8 ? DType::I8 : DType::BF16, i8 ? dKs : nullptr, i8 ? dVs : nullptr,
                            dG, dO, dAB, topk, nullptr, cnt, H, KV, maxS, 6000, topk, 1.0f / 16.0f);
                    }
                    ctx.sync_compute();
                    const auto t0 = std::chrono::steady_clock::now();
                    constexpr int kReps = 5;
                    for (int i = 0; i < kReps; ++i) {
                        sdpa_prefill_qsa_d256_bf16(
                            ctx, dQ, i8 ? (void*)dKi8 : (void*)dKbf, i8 ? (void*)dVi8 : (void*)dVbf,
                            i8 ? DType::I8 : DType::BF16, i8 ? dKs : nullptr, i8 ? dVs : nullptr,
                            dG, dO, dAB, topk, nullptr, cnt, H, KV, maxS, 6000, topk, 1.0f / 16.0f);
                    }
                    ctx.sync_compute();
                    const auto t1 = std::chrono::steady_clock::now();
                    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kReps;
                    std::printf("  %-36s | %6.2f ms/tile | est 8K x10L = %6.1f ms\n",
                                i8 ? "qsa_prefill_xmx (I8,1024r,topk512)" : "qsa_prefill_xmx (BF16,1024r,topk512)",
                                ms, ms * 7.45 * 10.0);
                }
            }

            // 9. 8K Prefill GDN Chunk Scan (heads=32, count=7627, x30 layers)
            {
                DeviceArena gdn_arena(ctx, 520ull * 1024 * 1024);
                constexpr int heads = 32, cnt = 7627, P = 386, D = 128;
                auto* dPrep = static_cast<float*>(gdn_arena.allocate(size_t(cnt) * heads * P * 4));
                auto* dState = static_cast<float*>(gdn_arena.allocate(size_t(heads) * D * D * 4));
                auto* dRaw = static_cast<float*>(gdn_arena.allocate(size_t(cnt) * heads * D * 4));
                ctx.sycl_queue().memset(dPrep, 0, size_t(cnt) * heads * P * 4);
                ctx.sycl_queue().memset(dState, 0, size_t(heads) * D * D * 4);
                ctx.sycl_queue().wait_and_throw();
                auto p_v = TensorView::make_1d(dPrep, int64_t(cnt) * heads * P, DType::F32);
                auto s_v = TensorView::make_3d(dState, heads, D, D, DType::F32);
                auto r_v = TensorView::make_3d(dRaw, cnt, heads, D, DType::F32);
                gdn_chunk_scan_f32(ctx, p_v, s_v, r_v, heads, cnt);
                ctx.sync_compute();
                const auto t0 = std::chrono::steady_clock::now();
                constexpr int kReps = 5;
                for (int i = 0; i < kReps; ++i) gdn_chunk_scan_f32(ctx, p_v, s_v, r_v, heads, cnt);
                ctx.sync_compute();
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kReps;
                std::printf("  %-36s | %6.2f ms/layer | x30L = %6.1f ms\n",
                            "gdn_chunk_scan (H=32,T=7627)", ms, ms * 30.0);

                gdn_chunk_scan_xmx_f32(ctx, p_v, s_v, r_v, heads, cnt);
                ctx.sync_compute();
                const auto tx0 = std::chrono::steady_clock::now();
                for (int i = 0; i < kReps; ++i) gdn_chunk_scan_xmx_f32(ctx, p_v, s_v, r_v, heads, cnt);
                ctx.sync_compute();
                const auto tx1 = std::chrono::steady_clock::now();
                const double msx = std::chrono::duration<double, std::milli>(tx1 - tx0).count() / kReps;
                std::printf("  %-36s | %6.2f ms/layer | x30L = %6.1f ms\n",
                            "gdn_chunk_scan_xmx (H=32,T=7627)", msx, msx * 30.0);
            }

            // 10. 8K Prefill Grouped MoE XMX Chunk (16 experts, 3840 variable rows, H=2048, I=512)
            {
                DeviceArena moe_arena(ctx, 256ull * 1024 * 1024);
                constexpr int E = 16, H = 2048, I = 512, T = 3840;
                std::vector<int32_t> hOff(E + 1);
                hOff[0] = 0;
                for (int e = 0; e < E; ++e) {
                    const int cnt_e = (e == E - 1) ? (T - hOff[e]) : (200 + (e % 5) * 20);
                    hOff[e + 1] = hOff[e] + cnt_e;
                }
                auto dA   = TensorView::make_2d(moe_arena.allocate(size_t(T) * H * 2), T, H, DType::BF16);
                auto dWgu = TensorView::make_3d(moe_arena.allocate(size_t(E) * 2 * I * H * 2), E, 2 * I, H, DType::BF16);
                auto dWdn = TensorView::make_3d(moe_arena.allocate(size_t(E) * H * I * 2), E, H, I, DType::BF16);
                auto dOff = TensorView::make_1d(moe_arena.allocate(hOff.size() * 4), E + 1, DType::I32);
                auto dA2  = TensorView::make_2d(moe_arena.allocate(size_t(T) * I * 2), T, I, DType::BF16);
                auto dC2  = TensorView::make_2d(moe_arena.allocate(size_t(T) * H * 4), T, H, DType::F32);
                ctx.copy_sync(dOff.data, hOff.data(), dOff.nbytes());
                ctx.sycl_queue().memset(dA.data, 0, dA.nbytes());
                ctx.sycl_queue().memset(dWgu.data, 0, dWgu.nbytes());
                ctx.sycl_queue().memset(dWdn.data, 0, dWdn.nbytes());
                ctx.sycl_queue().wait_and_throw();

                for (int w = 0; w < 3; ++w) {
                    grouped_swiglu_gemm_bf16(ctx, dA, dWgu, dOff, dA2, true);
                    grouped_gemm_bf16(ctx, dA2, dWdn, dOff, dC2, true);
                }
                ctx.sync_compute();
                constexpr int kReps = 16;
                const auto tg0 = std::chrono::steady_clock::now();
                for (int i = 0; i < kReps; ++i) grouped_swiglu_gemm_bf16(ctx, dA, dWgu, dOff, dA2, true);
                ctx.sync_compute();
                const auto tg1 = std::chrono::steady_clock::now();
                for (int i = 0; i < kReps; ++i) grouped_gemm_bf16(ctx, dA2, dWdn, dOff, dC2, true);
                ctx.sync_compute();
                const auto tg2 = std::chrono::steady_clock::now();
                const double ms_gu = std::chrono::duration<double, std::milli>(tg1 - tg0).count() / kReps;
                const double ms_dn = std::chrono::duration<double, std::milli>(tg2 - tg1).count() / kReps;
                const double tf_gu = (2.0 * T * (2.0 * I) * H / 1e12) / (ms_gu / 1e3);
                const double tf_dn = (2.0 * T * H * I / 1e12) / (ms_dn / 1e3);
                std::printf("  %-36s | %5.3f ms (%4.1f TF) | x640 = %5.1f ms\n",
                            "moe_prefill_swiglu (16E,3840r)", ms_gu, tf_gu, ms_gu * 640.0);
                std::printf("  %-36s | %5.3f ms (%4.1f TF) | x640 = %5.1f ms\n",
                            "moe_prefill_down   (16E,3840r)", ms_dn, tf_dn, ms_dn * 640.0);
            }

            // GraphBuilder lowering coverage (grouped_gemm_bf16, gemv_w8a16_bf16, gemm_w8a16_bf16, gemm_w8a8_bf16)
        // + Eager API coverage (ple_gate_value_bf16, ple_dilated_conv_silu_add_bf16)
        {
            aurex::test::TestRunner runner("moe_quant_graph_and_ple_eager");
            runner.run_case("GraphBuilder MoE/W8A16/W8A8 + Eager PLE ops", [&]() {
                DeviceArena gb_arena(ctx, 16u << 20);
                // Grouped GEMM: E=2, M=8 (4+4), N=64, K=64, trans_b=true -> W[E, N, K]
                aurex::test::ScopedDeviceBuffer<bf16> d_ga(ctx, 8 * 64), d_gw(ctx, 2 * 64 * 64), d_go(ctx, 8 * 64);
                aurex::test::ScopedDeviceBuffer<int32_t> d_offs(ctx, 3);
                d_ga.upload(std::vector<bf16>(8 * 64, bf16(0.5f)));
                d_gw.upload(std::vector<bf16>(2 * 64 * 64, bf16(0.5f)));
                d_offs.upload(std::vector<int32_t>{0, 4, 8});

                // W8A16: W_q[64, 64] I8, scales[64, 1] F32, x[64] BF16, a[4, 64] BF16
                aurex::test::ScopedDeviceBuffer<int8_t> d_wq(ctx, 64 * 64), d_aq(ctx, 4 * 64);
                aurex::test::ScopedDeviceBuffer<float> d_ws(ctx, 64), d_as(ctx, 4);
                aurex::test::ScopedDeviceBuffer<bf16> d_x16(ctx, 64), d_a16(ctx, 4 * 64);
                aurex::test::ScopedDeviceBuffer<bf16> d_o_gv(ctx, 64), d_o_gm(ctx, 4 * 64), d_o_w88(ctx, 4 * 64);
                d_wq.upload(std::vector<int8_t>(64 * 64, int8_t(2)));
                d_aq.upload(std::vector<int8_t>(4 * 64, int8_t(2)));
                d_ws.upload(std::vector<float>(64, 0.25f));
                d_as.upload(std::vector<float>(4, 0.25f));
                d_x16.upload(std::vector<bf16>(64, bf16(0.5f)));
                d_a16.upload(std::vector<bf16>(4 * 64, bf16(0.5f)));

                GraphBuilder gb(ctx, gb_arena);
                gb.grouped_gemm_bf16(
                    gb.bind_external(TensorView::make_2d(d_ga.data(), 8, 64, DType::BF16)),
                    gb.bind_external(TensorView::make_3d(d_gw.data(), 2, 64, 64, DType::BF16)),
                    gb.bind_external(TensorView::make_1d(d_offs.data(), 3, DType::I32)),
                    gb.bind_external(TensorView::make_2d(d_go.data(), 8, 64, DType::BF16)), true);
                auto tid_wq = gb.bind_external(TensorView::make_2d(d_wq.data(), 64, 64, DType::I8));
                auto tid_ws2d = gb.bind_external(TensorView::make_2d(d_ws.data(), 64, 1, DType::F32));
                auto tid_ws1d = gb.bind_external(TensorView::make_1d(d_ws.data(), 64, DType::F32));
                gb.gemv_w8a16_bf16(tid_wq, tid_ws2d,
                                   gb.bind_external(TensorView::make_1d(d_x16.data(), 64, DType::BF16)),
                                   64, {}, {}, gb.bind_external(TensorView::make_1d(d_o_gv.data(), 64, DType::BF16)));
                gb.gemm_w8a16_bf16(gb.bind_external(TensorView::make_2d(d_a16.data(), 4, 64, DType::BF16)),
                                   tid_wq, tid_ws2d, 64, {}, {},
                                   gb.bind_external(TensorView::make_2d(d_o_gm.data(), 4, 64, DType::BF16)));
                gb.gemm_w8a8_bf16(gb.bind_external(TensorView::make_2d(d_aq.data(), 4, 64, DType::I8)),
                                  gb.bind_external(TensorView::make_1d(d_as.data(), 4, DType::F32)),
                                  tid_wq, tid_ws1d, {},
                                  gb.bind_external(TensorView::make_2d(d_o_w88.data(), 4, 64, DType::BF16)));

                ExecutableGraph g = gb.compile(false, false);
                g.replay(true);
                auto h_go = d_go.download();
                auto h_gv = d_o_gv.download();
                auto h_gm = d_o_gm.download();
                auto h_w88 = d_o_w88.download();
                // 64 * 0.5 * 0.5 = 16.0
                runner.check(std::abs(static_cast<float>(h_go[0]) - 16.0f) < 0.25f, "GraphBuilder::grouped_gemm_bf16");
                runner.check(std::abs(static_cast<float>(h_gv[0]) - 16.0f) < 0.25f, "GraphBuilder::gemv_w8a16_bf16");
                runner.check(std::abs(static_cast<float>(h_gm[0]) - 16.0f) < 0.25f, "GraphBuilder::gemm_w8a16_bf16");
                runner.check(std::abs(static_cast<float>(h_w88[0]) - 16.0f) < 0.25f, "GraphBuilder::gemm_w8a8_bf16");

                // Eager PLE APIs: ple_gate_value_bf16 + ple_dilated_conv_silu_add_bf16
                const int ple_rows = 1, hc = 4, H = 64, ch = hc * H;
                aurex::test::ScopedDeviceBuffer<bf16> d_ple_k(ctx, ple_rows * ch), d_ple_q(ctx, ple_rows * ch);
                aurex::test::ScopedDeviceBuffer<bf16> d_ple_v(ctx, ple_rows * H), d_ple_gv(ctx, ple_rows * ch);
                aurex::test::ScopedDeviceBuffer<float> d_cstate(ctx, 9 * ch);
                aurex::test::ScopedDeviceBuffer<bf16> d_cw(ctx, 4 * ch), d_ple_out(ctx, ple_rows * ch);
                d_ple_k.upload(std::vector<bf16>(ple_rows * ch, bf16(0.25f)));
                d_ple_q.upload(std::vector<bf16>(ple_rows * ch, bf16(0.25f)));
                d_ple_v.upload(std::vector<bf16>(ple_rows * H, bf16(1.0f)));
                d_cstate.upload(std::vector<float>(9 * ch, 0.0f));
                d_cw.upload(std::vector<bf16>(4 * ch, bf16(0.5f)));
                ple_gate_value_bf16(ctx, d_ple_k.data(), d_ple_q.data(), d_ple_v.data(),
                                    d_ple_gv.data(), ple_rows, hc, H);
                ple_dilated_conv_silu_add_bf16(ctx, d_ple_gv.data(), d_ple_gv.data(), d_cstate.data(),
                                               0, nullptr, d_cw.data(), d_ple_out.data(), nullptr, ple_rows, ch);
                ctx.sync_compute();
                auto h_gv_ple = d_ple_gv.download();
                auto h_out_ple = d_ple_out.download();
                runner.check(std::isfinite(static_cast<float>(h_gv_ple[0])) && static_cast<float>(h_gv_ple[0]) > 0.5f,
                             "Eager ple_gate_value_bf16");
                runner.check(std::isfinite(static_cast<float>(h_out_ple[0])) && static_cast<float>(h_out_ple[0]) > 0.0f,
                             "Eager ple_dilated_conv_silu_add_bf16");
            });
            if (runner.summarize() != 0) return 1;
        }

        std::printf("\n=== Kernel Hardware Diagnostics ===\n");
            ctx.dump_kernel_diagnostics();
            return 0;
        }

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
