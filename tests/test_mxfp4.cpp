#include "aurex/aurex.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#if defined(_M_X64) || defined(__x86_64__)
#include <xmmintrin.h>
#include <pmmintrin.h>
#endif

using namespace aurex;

namespace {

int g_failures = 0;

constexpr float kFp4Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

float ref_e8m0(uint8_t e) {
    const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    return std::bit_cast<float>(bits);
}

float ref_clamped_relu2(float x, float clamp_scale) {
    const float c = static_cast<float>(bf16(clamp_scale * std::tanh(x / clamp_scale)));
    const float r = (c > 0.0f) ? c : 0.0f;
    return static_cast<float>(bf16(r * r));
}

std::vector<float> ref_dequant(const std::vector<uint32_t>& packed,
                               const std::vector<uint8_t>& scales,
                               int N, int K) {
    const int pcols = K / 8;
    const int ng = K / 32;
    std::vector<float> out(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            const uint32_t word = packed[static_cast<size_t>(n) * pcols + (k >> 3)];
            const uint32_t code = (word >> ((k & 7) * 4)) & 0xFu;
            const float sc = ref_e8m0(scales[static_cast<size_t>(n) * ng + (k >> 5)]);
            out[static_cast<size_t>(n) * K + k] = kFp4Lut[code] * sc;
        }
    }
    return out;
}

void check_f32_exact(const char* name, const std::vector<float>& got,
                     const std::vector<float>& ref) {
    int mism = 0, nan_inf = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { ++nan_inf; continue; }
        if (std::bit_cast<uint32_t>(got[i]) != std::bit_cast<uint32_t>(ref[i])) {
            if (mism < 8) {
                std::printf("  [%s] i=%zu got=0x%08X (%.3e) ref=0x%08X (%.3e)\n",
                            name, i, std::bit_cast<uint32_t>(got[i]), got[i],
                            std::bit_cast<uint32_t>(ref[i]), ref[i]);
            }
            ++mism;
        }
    }
    if (mism > 0 || nan_inf > 0) {
        std::printf("[FAIL] %s: mism=%d/%zu nan_inf=%d\n", name, mism, got.size(), nan_inf);
        ++g_failures;
    } else {
        std::printf("[PASS] %s: bit-exact %zu elems\n", name, got.size());
    }
}

void check_close_f32(const char* name, const std::vector<float>& got,
                     const std::vector<float>& ref, float atol, float rtol) {
    int mism = 0, nan_inf = 0;
    float max_abs = 0.0f, max_rel = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { ++nan_inf; continue; }
        const float d = std::abs(got[i] - ref[i]);
        const float tol = atol + rtol * std::abs(ref[i]);
        max_abs = std::max(max_abs, d);
        if (std::abs(ref[i]) > 1e-6f) max_rel = std::max(max_rel, d / std::abs(ref[i]));
        if (d > tol) ++mism;
    }
    if (mism > 0 || nan_inf > 0) {
        std::printf("[FAIL] %s: mism=%d/%zu nan_inf=%d max_abs=%.6f max_rel=%.6f\n",
                    name, mism, got.size(), nan_inf, max_abs, max_rel);
        ++g_failures;
    } else {
        std::printf("[PASS] %s: max_abs=%.6f max_rel=%.6f\n", name, max_abs, max_rel);
    }
}

void check_close_bf16(const char* name, const std::vector<bf16>& got,
                      const std::vector<float>& ref, float atol, float rtol) {
    std::vector<float> gf(got.size());
    for (size_t i = 0; i < got.size(); ++i) gf[i] = static_cast<float>(got[i]);
    check_close_f32(name, gf, ref, atol, rtol);
}

void test_dequant_edges(Context& ctx) {
    // Include all 16 E2M1 nibbles and E8M0 edge values: 0 (subnormal 2^-127), 1, 120, 127, 134, 150, 254?
    // Keep 0..140 so FP32/BF16 stays finite.
    const int N = 4, K = 64;
    std::vector<uint32_t> packed(static_cast<size_t>(N) * (K / 8));
    std::vector<uint8_t> scales(static_cast<size_t>(N) * (K / 32));
    std::mt19937 rng(7);
    for (int n = 0; n < N; ++n) {
        scales[n * 2 + 0] = (n == 0) ? 0u : (n == 1 ? 1u : (n == 2 ? 127u : 134u));
        scales[n * 2 + 1] = (n == 0) ? 126u : (n == 1 ? 120u : (n == 2 ? 128u : 130u));
        for (int w = 0; w < K / 8; ++w) {
            uint32_t word = 0u;
            for (int j = 0; j < 8; ++j) {
                const uint32_t code = static_cast<uint32_t>((n * 64 + w * 8 + j) & 15);
                word |= (code << (j * 4));
            }
            packed[n * (K / 8) + w] = word;
        }
    }
    const auto w_ref = ref_dequant(packed, scales, N, K);

    DeviceArena arena(ctx, 16 * 1024 * 1024);
    auto* d_w = arena.allocate(packed.size() * 4, 64);
    auto* d_s = arena.allocate(scales.size(), 64);
    auto* d_f32 = arena.allocate(w_ref.size() * 4, 64);
    auto* d_f32_t = arena.allocate(w_ref.size() * 4, 64);
    auto* d_bf16 = arena.allocate(w_ref.size() * 2, 64);
    ctx.copy_sync(d_w, packed.data(), packed.size() * 4);
    ctx.copy_sync(d_s, scales.data(), scales.size());

    auto vw = TensorView::make_2d(d_w, N, K / 8, DType::U32);
    auto vs = TensorView::make_2d(d_s, N, K / 32, DType::U8);

    dequant_mxfp4_bf16(ctx, vw, vs, TensorView::make_2d(d_f32, N, K, DType::F32), false);
    dequant_mxfp4_bf16(ctx, vw, vs, TensorView::make_2d(d_f32_t, K, N, DType::F32), true);
    dequant_mxfp4_bf16(ctx, vw, vs, TensorView::make_2d(d_bf16, N, K, DType::BF16), false);
    ctx.sync_compute();

    std::vector<float> got_f32(w_ref.size()), got_f32_t(w_ref.size());
    std::vector<bf16> got_bf16(w_ref.size());
    ctx.copy_sync(got_f32.data(), d_f32, got_f32.size() * 4);
    ctx.copy_sync(got_f32_t.data(), d_f32_t, got_f32_t.size() * 4);
    ctx.copy_sync(got_bf16.data(), d_bf16, got_bf16.size() * 2);

    check_f32_exact("dequant_mxfp4_f32_edges", got_f32, w_ref);
    std::vector<float> w_ref_t(w_ref.size());
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            w_ref_t[k * N + n] = w_ref[n * K + k];
    check_f32_exact("dequant_mxfp4_f32_transpose", got_f32_t, w_ref_t);
    check_close_bf16("dequant_mxfp4_bf16_edges", got_bf16, w_ref, 1e-3f, 1e-2f);
}

void test_gemv_gemm(Context& ctx, int M, int N, int K, const char* tag) {
    std::mt19937 rng(123 + M * 11 + N * 5 + K);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> w_src(static_cast<size_t>(N) * K);
    for (auto& v : w_src) v = dist(rng);

    std::vector<uint32_t> packed;
    std::vector<uint8_t> scales;
    quantize_mxfp4_host(w_src.data(), N, K, packed, scales);
    const auto w_ref = ref_dequant(packed, scales, N, K);

    std::vector<bf16> x_h(static_cast<size_t>(M) * K);
    std::vector<float> x_eff(x_h.size());
    for (size_t i = 0; i < x_h.size(); ++i) {
        x_h[i] = bf16(dist(rng));
        x_eff[i] = static_cast<float>(x_h[i]);
    }
    std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += x_eff[static_cast<size_t>(m) * K + k] * w_ref[static_cast<size_t>(n) * K + k];
            }
            y_ref[static_cast<size_t>(m) * N + n] = acc;
        }
    }

    DeviceArena arena(ctx, 128 * 1024 * 1024);
    auto* d_w = arena.allocate(packed.size() * 4, 64);
    auto* d_s = arena.allocate(scales.size(), 64);
    auto* d_x = arena.allocate(x_h.size() * 2, 64);
    auto* d_yb = arena.allocate(static_cast<size_t>(M) * N * 2, 64);
    auto* d_yf = arena.allocate(static_cast<size_t>(M) * N * 4, 64);
    ctx.copy_sync(d_w, packed.data(), packed.size() * 4);
    ctx.copy_sync(d_s, scales.data(), scales.size());
    ctx.copy_sync(d_x, x_h.data(), x_h.size() * 2);

    auto vw = TensorView::make_2d(d_w, N, K / 8, DType::U32);
    auto vs = TensorView::make_2d(d_s, N, K / 32, DType::U8);
    auto vx = TensorView::make_2d(d_x, M, K, DType::BF16);
    auto vyb = TensorView::make_2d(d_yb, M, N, DType::BF16);
    auto vyf = TensorView::make_2d(d_yf, M, N, DType::F32);

    if (M <= 4) {
        gemv_mxfp4_bf16(ctx, vw, vs, vx, vyb);
        gemv_mxfp4_bf16(ctx, vw, vs, vx, vyf);
    } else {
        gemm_mxfp4_bf16(ctx, vx, vw, vs, vyb);
        gemm_mxfp4_bf16(ctx, vx, vw, vs, vyf);
    }
    ctx.sync_compute();

    std::vector<bf16> got_b(y_ref.size());
    std::vector<float> got_f(y_ref.size());
    ctx.copy_sync(got_b.data(), d_yb, got_b.size() * 2);
    ctx.copy_sync(got_f.data(), d_yf, got_f.size() * 4);

    check_close_bf16((std::string(tag) + "_bf16").c_str(), got_b, y_ref, 5e-2f, 2e-2f);
    check_close_f32((std::string(tag) + "_f32").c_str(), got_f, y_ref, 5e-2f, 2e-2f);
}

void test_moe_mxfp4(Context& ctx, int L, int Eh, const char* tag) {
    constexpr int num_experts = 4;
    constexpr int num_tokens = 3;
    constexpr int top_k = 2;
    constexpr float clamp_scale = 16.0f;

    std::mt19937 rng(999 + L + Eh);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    std::vector<std::vector<uint32_t>> w1p(num_experts), w2p(num_experts);
    std::vector<std::vector<uint8_t>> w1s(num_experts), w2s(num_experts);
    std::vector<std::vector<float>> w1r(num_experts), w2r(num_experts);

    DeviceArena arena(ctx, 128 * 1024 * 1024);
    std::vector<MoeMxfp4SlotDesc> slots_h(num_experts);
    for (int e = 0; e < num_experts; ++e) {
        std::vector<float> w1(static_cast<size_t>(Eh) * L), w2(static_cast<size_t>(L) * Eh);
        for (auto& v : w1) v = dist(rng);
        for (auto& v : w2) v = dist(rng);
        quantize_mxfp4_host(w1.data(), Eh, L, w1p[e], w1s[e]);
        quantize_mxfp4_host(w2.data(), L, Eh, w2p[e], w2s[e]);
        w1r[e] = ref_dequant(w1p[e], w1s[e], Eh, L);
        w2r[e] = ref_dequant(w2p[e], w2s[e], L, Eh);

        auto* dw1 = arena.allocate(w1p[e].size() * 4, 64);
        auto* ds1 = arena.allocate(w1s[e].size(), 64);
        auto* dw2 = arena.allocate(w2p[e].size() * 4, 64);
        auto* ds2 = arena.allocate(w2s[e].size(), 64);
        ctx.copy_sync(dw1, w1p[e].data(), w1p[e].size() * 4);
        ctx.copy_sync(ds1, w1s[e].data(), w1s[e].size());
        ctx.copy_sync(dw2, w2p[e].data(), w2p[e].size() * 4);
        ctx.copy_sync(ds2, w2s[e].data(), w2s[e].size());
        slots_h[e] = {static_cast<const uint32_t*>(dw1), static_cast<const uint8_t*>(ds1),
                      static_cast<const uint32_t*>(dw2), static_cast<const uint8_t*>(ds2)};
    }
    auto* d_slots = static_cast<MoeMxfp4SlotDesc*>(arena.allocate(slots_h.size() * sizeof(MoeMxfp4SlotDesc), 64));
    ctx.copy_sync(d_slots, slots_h.data(), slots_h.size() * sizeof(MoeMxfp4SlotDesc));

    // Dispatches: include empty expert (e=1) for grouped test
    const std::vector<int> sel_slots = {0, 2, 0, 3, 2, 3};
    const std::vector<int> ranks     = {0, 1, 0, 1, 0, 1};
    const std::vector<int> tok_ids   = {0, 0, 1, 1, 2, 2};
    const int num_disp = static_cast<int>(sel_slots.size());

    std::vector<bf16> x_h(static_cast<size_t>(num_tokens) * L);
    for (auto& v : x_h) v = bf16(dist(rng) * 3.0f);

    std::vector<float> h_ref(static_cast<size_t>(num_disp) * Eh);
    std::vector<float> acc_ref(static_cast<size_t>(num_tokens) * top_k * L, 0.0f);
    for (int d = 0; d < num_disp; ++d) {
        const int e = sel_slots[d], t = tok_ids[d], r = ranks[d];
        std::vector<bf16> h_row(Eh);
        for (int i = 0; i < Eh; ++i) {
            float dot = 0.0f;
            for (int k = 0; k < L; ++k) {
                dot += static_cast<float>(x_h[t * L + k]) * w1r[e][i * L + k];
            }
            const float val = ref_clamped_relu2(dot, clamp_scale);
            h_ref[d * Eh + i] = val;
            h_row[i] = bf16(val);
        }
        for (int l = 0; l < L; ++l) {
            float dot = 0.0f;
            for (int k = 0; k < Eh; ++k) {
                dot += static_cast<float>(h_row[k]) * w2r[e][l * Eh + k];
            }
            acc_ref[(t * top_k + r) * L + l] = dot;
        }
    }

    auto* d_x = static_cast<bf16*>(arena.allocate(x_h.size() * 2, 64));
    auto* d_sel = static_cast<int*>(arena.allocate(sel_slots.size() * 4, 64));
    auto* d_ranks = static_cast<int*>(arena.allocate(ranks.size() * 4, 64));
    auto* d_toks = static_cast<int*>(arena.allocate(tok_ids.size() * 4, 64));
    auto* d_h = static_cast<bf16*>(arena.allocate(h_ref.size() * 2, 64));
    auto* d_acc = static_cast<float*>(arena.allocate(acc_ref.size() * 4, 64));
    ctx.copy_sync(d_x, x_h.data(), x_h.size() * 2);
    ctx.copy_sync(d_sel, sel_slots.data(), sel_slots.size() * 4);
    ctx.copy_sync(d_ranks, ranks.data(), ranks.size() * 4);
    ctx.copy_sync(d_toks, tok_ids.data(), tok_ids.size() * 4);

    moe_mxfp4_w1_clamped_relu2_bf16(ctx, d_slots, d_sel, d_toks, d_x, d_h,
                                    num_disp, L, Eh, clamp_scale);
    moe_mxfp4_w2_to_rank_f32(ctx, d_slots, d_sel, d_ranks, d_toks, d_h, d_acc,
                             num_disp, top_k, Eh, L);
    ctx.sync_compute();

    std::vector<bf16> got_h(h_ref.size());
    std::vector<float> got_acc(acc_ref.size());
    ctx.copy_sync(got_h.data(), d_h, got_h.size() * 2);
    ctx.copy_sync(got_acc.data(), d_acc, got_acc.size() * 4);
    check_close_bf16((std::string(tag) + "_disp_w1").c_str(), got_h, h_ref, 5e-2f, 3e-2f);
    check_close_f32((std::string(tag) + "_disp_w2").c_str(), got_acc, acc_ref, 5e-2f, 3e-2f);

    // Grouped test: expert 0 gets 2 rows, expert 1 gets 0 rows (empty bucket!), expert 2 gets 2 rows, expert 3 gets 2 rows
    const std::vector<int32_t> offsets = {0, 2, 2, 4, 6};
    const std::vector<int> grp_e = {0, 0, 2, 2, 3, 3};
    const std::vector<int> grp_t = {0, 1, 0, 2, 1, 2};
    std::vector<bf16> ga_h(static_cast<size_t>(num_disp) * L);
    std::vector<float> gh_ref(static_cast<size_t>(num_disp) * Eh);
    std::vector<float> go_ref(static_cast<size_t>(num_disp) * L);
    for (int r = 0; r < num_disp; ++r) {
        const int e = grp_e[r], t = grp_t[r];
        for (int k = 0; k < L; ++k) ga_h[r * L + k] = x_h[t * L + k];
        std::vector<bf16> h_row(Eh);
        for (int i = 0; i < Eh; ++i) {
            float dot = 0.0f;
            for (int k = 0; k < L; ++k) dot += static_cast<float>(ga_h[r * L + k]) * w1r[e][i * L + k];
            const float val = ref_clamped_relu2(dot, clamp_scale);
            gh_ref[r * Eh + i] = val;
            h_row[i] = bf16(val);
        }
        for (int l = 0; l < L; ++l) {
            float dot = 0.0f;
            for (int k = 0; k < Eh; ++k) dot += static_cast<float>(h_row[k]) * w2r[e][l * Eh + k];
            go_ref[r * L + l] = dot;
        }
    }
    auto* d_ga = static_cast<bf16*>(arena.allocate(ga_h.size() * 2, 64));
    auto* d_off = static_cast<int32_t*>(arena.allocate(offsets.size() * 4, 64));
    auto* d_gh = static_cast<bf16*>(arena.allocate(gh_ref.size() * 2, 64));
    auto* d_go = static_cast<float*>(arena.allocate(go_ref.size() * 4, 64));
    ctx.copy_sync(d_ga, ga_h.data(), ga_h.size() * 2);
    ctx.copy_sync(d_off, offsets.data(), offsets.size() * 4);

    grouped_mxfp4_w1_clamped_relu2_bf16(ctx, d_ga, d_slots, d_off, d_gh,
                                        num_experts, num_disp, Eh, L, clamp_scale);
    grouped_mxfp4_w2_f32(ctx, d_gh, d_slots, d_off, d_go,
                         num_experts, num_disp, L, Eh);
    ctx.sync_compute();

    std::vector<bf16> got_gh(gh_ref.size());
    std::vector<float> got_go(go_ref.size());
    ctx.copy_sync(got_gh.data(), d_gh, got_gh.size() * 2);
    ctx.copy_sync(got_go.data(), d_go, got_go.size() * 4);
    check_close_bf16((std::string(tag) + "_grp_w1").c_str(), got_gh, gh_ref, 5e-2f, 3e-2f);
    check_close_f32((std::string(tag) + "_grp_w2").c_str(), got_go, go_ref, 5e-2f, 3e-2f);
}

void run_inferref_export(Context& ctx, const char* dir) {
    const int M = 16, N = 64, K = 64;
    std::vector<uint32_t> packed(static_cast<size_t>(N) * (K / 8));
    std::vector<uint8_t> scales(static_cast<size_t>(N) * (K / 32));
    for (int n = 0; n < N; ++n) {
        // Cover e=0 (subnormal), e=1, e=120, e=126, e=127, e=128, e=130
        static constexpr uint8_t kEdgeE[7] = {0, 1, 120, 126, 127, 128, 130};
        scales[n * 2 + 0] = kEdgeE[n % 7];
        scales[n * 2 + 1] = kEdgeE[(n + 3) % 7];
        for (int w = 0; w < K / 8; ++w) {
            uint32_t word = 0u;
            for (int j = 0; j < 8; ++j) {
                const uint32_t code = static_cast<uint32_t>((n * 5 + w * 8 + j) & 15);
                word |= (code << (j * 4));
            }
            packed[n * (K / 8) + w] = word;
        }
    }
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<bf16> x_h(static_cast<size_t>(M) * K);
    for (auto& v : x_h) v = bf16(dist(rng));

    // Also build a normal-scale matrix for linear/matmul check (avoid e=0 underflow ambiguity)
    std::vector<uint8_t> scales_lin(static_cast<size_t>(N) * (K / 32));
    for (int i = 0; i < N * 2; ++i) scales_lin[i] = static_cast<uint8_t>(124 + (i % 6));

    DeviceArena arena(ctx, 16 * 1024 * 1024);
    auto* d_w = arena.allocate(packed.size() * 4, 64);
    auto* d_s = arena.allocate(scales.size(), 64);
    auto* d_sl = arena.allocate(scales_lin.size(), 64);
    auto* d_x = arena.allocate(x_h.size() * 2, 64);
    auto* d_deq = arena.allocate(static_cast<size_t>(N) * K * 4, 64);
    auto* d_y = arena.allocate(static_cast<size_t>(M) * N * 2, 64);
    auto* d_yv = arena.allocate(static_cast<size_t>(N) * 2, 64);

    ctx.copy_sync(d_w, packed.data(), packed.size() * 4);
    ctx.copy_sync(d_s, scales.data(), scales.size());
    ctx.copy_sync(d_sl, scales_lin.data(), scales_lin.size());
    ctx.copy_sync(d_x, x_h.data(), x_h.size() * 2);

    auto vw = TensorView::make_2d(d_w, N, K / 8, DType::U32);
    auto vs = TensorView::make_2d(d_s, N, K / 32, DType::U8);
    auto vsl = TensorView::make_2d(d_sl, N, K / 32, DType::U8);
    dequant_mxfp4_bf16(ctx, vw, vs, TensorView::make_2d(d_deq, N, K, DType::F32), false);
    gemm_mxfp4_bf16(ctx, TensorView::make_2d(d_x, M, K, DType::BF16), vw, vsl,
                    TensorView::make_2d(d_y, M, N, DType::BF16));
    gemv_mxfp4_bf16(ctx, vw, vsl, TensorView::make_1d(d_x, K, DType::BF16),
                    TensorView::make_1d(d_yv, N, DType::BF16));
    ctx.sync_compute();

    auto write_bin = [&](const char* fname, const void* ptr, size_t bytes) {
        std::string p = std::string(dir) + "/" + fname;
        std::ofstream ofs(p, std::ios::binary);
        ofs.write(static_cast<const char*>(ptr), static_cast<std::streamsize>(bytes));
    };
    std::vector<float> deq(static_cast<size_t>(N) * K);
    std::vector<bf16> y(static_cast<size_t>(M) * N), yv(N);
    ctx.copy_sync(deq.data(), d_deq, deq.size() * 4);
    ctx.copy_sync(y.data(), d_y, y.size() * 2);
    ctx.copy_sync(yv.data(), d_yv, yv.size() * 2);

    write_bin("packed_u32.bin", packed.data(), packed.size() * 4);
    write_bin("scales_edge_u8.bin", scales.data(), scales.size());
    write_bin("scales_lin_u8.bin", scales_lin.data(), scales_lin.size());
    write_bin("x_bf16.bin", x_h.data(), x_h.size() * 2);
    write_bin("deq_f32.bin", deq.data(), deq.size() * 4);
    write_bin("y_gemm_bf16.bin", y.data(), y.size() * 2);
    write_bin("y_gemv_bf16.bin", yv.data(), yv.size() * 2);
    std::printf("[EXPORT] InferRef parity vectors written to %s\n", dir);
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
#if defined(_M_X64) || defined(__x86_64__)
    // icx-cl enables host FTZ/DAZ at -O2; disable them so the CPU reference
    // preserves exact IEEE-754 subnormals for E8M0 e == 0 (2^-127).
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_OFF);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_OFF);
#endif
    try {
        Context ctx;
        if (argc >= 3 && std::strcmp(argv[1], "--inferref-export") == 0) {
            run_inferref_export(ctx, argv[2]);
            return 0;
        }
        std::printf("=== Aurex OCP MXFP4 Verification ===\n");
        test_dequant_edges(ctx);
        test_gemv_gemm(ctx, 1, 256, 768, "gemv_r1_256x768");
        test_gemv_gemm(ctx, 2, 128, 768, "gemv_r2_128x768");
        test_gemv_gemm(ctx, 3, 128, 256, "gemv_r3_128x256");
        test_gemv_gemm(ctx, 4, 256, 768, "gemv_r4_256x768");
        test_gemv_gemm(ctx, 1, 128, 96,  "gemv_fb_r1_128x96");
        test_gemv_gemm(ctx, 17, 128, 768, "gemm_m17_128x768");
        test_gemv_gemm(ctx, 64, 256, 256, "gemm_m64_256x256");
        test_gemv_gemm(ctx, 128, 128, 96, "gemm_fb_m128_128x96");
        test_moe_mxfp4(ctx, 128, 256, "moe_128x256");
        test_moe_mxfp4(ctx, 768, 4096, "moe_nano_768x4096");

        std::printf("\n--- Kernel Diagnostics (spill/private gate) ---\n");
        ctx.dump_kernel_diagnostics();

        if (g_failures > 0) {
            std::printf("\n[FAILED] %d checks failed.\n", g_failures);
            return 1;
        }
        std::printf("\n[ALL PASS] test_mxfp4\n");
        return 0;
    } catch (const std::exception& e) {
        std::printf("[EXCEPTION] %s\n", e.what());
        return 2;
    }
}
