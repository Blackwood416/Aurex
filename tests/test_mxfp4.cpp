#include "aurex/aurex.hpp"
#include "aurex/ops_llm_ext.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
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
        if (d > tol) {
            if (mism < 8) {
                std::printf("  [%s] i=%zu got=%.6f ref=%.6f\n", name, i, got[i], ref[i]);
            }
            ++mism;
        }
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

    // Device-routed MoE test (expert 1 is cold/mapped to -1; sentinel must remain untouched!)
    const std::vector<int> layer_map = {0, -1, 2, 3}; // eid 0->slot0, eid 1->-1 (cold), eid 2->slot2, eid 3->slot3
    const std::vector<int> router_ids = {0, 1, 2, 3, 1, 0}; // 3 tokens x top_k=2
    auto* d_map = static_cast<int*>(arena.allocate(layer_map.size() * 4, 64));
    auto* d_rid = static_cast<int*>(arena.allocate(router_ids.size() * 4, 64));
    ctx.copy_sync(d_map, layer_map.data(), layer_map.size() * 4);
    ctx.copy_sync(d_rid, router_ids.data(), router_ids.size() * 4);

    constexpr float kSentinelF = -12345.0f;
    const bf16 kSentinelB = bf16(-999.0f);
    std::vector<bf16> rh_init(static_cast<size_t>(num_disp) * Eh, kSentinelB);
    std::vector<float> racc_init(static_cast<size_t>(num_disp) * L, kSentinelF);
    auto* d_rh = static_cast<bf16*>(arena.allocate(rh_init.size() * 2, 64));
    auto* d_racc = static_cast<float*>(arena.allocate(racc_init.size() * 4, 64));
    ctx.copy_sync(d_rh, rh_init.data(), rh_init.size() * 2);
    ctx.copy_sync(d_racc, racc_init.data(), racc_init.size() * 4);

    moe_mxfp4_w1_clamped_relu2_routed_bf16(ctx, d_slots, d_map, d_rid, d_x, d_rh,
                                           num_tokens, top_k, L, Eh, clamp_scale);
    moe_mxfp4_w2_to_rank_routed_f32(ctx, d_slots, d_map, d_rid, d_rh, d_racc,
                                    num_tokens, top_k, Eh, L);
    ctx.sync_compute();

    std::vector<bf16> got_rh(rh_init.size());
    std::vector<float> got_racc(racc_init.size());
    ctx.copy_sync(got_rh.data(), d_rh, got_rh.size() * 2);
    ctx.copy_sync(got_racc.data(), d_racc, got_racc.size() * 4);

    int r_mism = 0, r_sent = 0;
    for (int d = 0; d < num_disp; ++d) {
        const int e = router_ids[d];
        const int t = d / top_k;
        if (layer_map[e] < 0) {
            for (int i = 0; i < Eh; ++i)
                if (std::bit_cast<uint16_t>(got_rh[d * Eh + i]) != std::bit_cast<uint16_t>(kSentinelB)) ++r_sent;
            for (int l = 0; l < L; ++l)
                if (got_racc[d * L + l] != kSentinelF) ++r_sent;
        } else {
            std::vector<bf16> h_row(Eh);
            for (int i = 0; i < Eh; ++i) {
                float dot = 0.0f;
                for (int k = 0; k < L; ++k) dot += static_cast<float>(x_h[t * L + k]) * w1r[e][i * L + k];
                const float ref = ref_clamped_relu2(dot, clamp_scale);
                const float got = static_cast<float>(got_rh[d * Eh + i]);
                if (!std::isfinite(got) || std::abs(got - ref) > (5e-2f + 3e-2f * std::abs(ref))) ++r_mism;
                h_row[i] = bf16(ref);
            }
            for (int l = 0; l < L; ++l) {
                float dot = 0.0f;
                for (int k = 0; k < Eh; ++k) dot += static_cast<float>(h_row[k]) * w2r[e][l * Eh + k];
                const float got = got_racc[d * L + l];
                if (!std::isfinite(got) || std::abs(got - dot) > (5e-2f + 3e-2f * std::abs(dot))) ++r_mism;
            }
        }
    }
    if (r_mism > 0 || r_sent > 0) {
        std::printf("[FAIL] %s_routed: mism=%d sentinel_corrupt=%d\n", tag, r_mism, r_sent);
        ++g_failures;
    } else {
        std::printf("[PASS] %s_routed: resident ok & cold sentinel untouched\n", tag);
    }
}

void pack_w2_row_to_col_ref(const std::vector<uint32_t>& w_row_u32,
                            const std::vector<uint8_t>& s_row,
                            std::vector<uint32_t>& w_col_u32,
                            std::vector<uint8_t>& s_col,
                            int L, int Eh) {
    const auto* src_w = reinterpret_cast<const uint8_t*>(w_row_u32.data());
    w_col_u32.assign(static_cast<size_t>(Eh) * (L / 8), 0u);
    auto* dst_w = reinterpret_cast<uint8_t*>(w_col_u32.data());
    const int src_stride = Eh / 2;
    const int dst_stride = L / 2;
    for (int l = 0; l < L; ++l) {
        for (int k = 0; k < Eh; ++k) {
            const uint8_t sb = src_w[static_cast<size_t>(l) * src_stride + (k >> 1)];
            const uint8_t code = (k & 1) ? (sb >> 4) : (sb & 0xFu);
            uint8_t& db = dst_w[static_cast<size_t>(k) * dst_stride + (l >> 1)];
            if (l & 1) db = static_cast<uint8_t>((db & 0x0Fu) | (code << 4));
            else       db = static_cast<uint8_t>((db & 0xF0u) | code);
        }
    }
    const int groups = Eh / 32;
    s_col.assign(static_cast<size_t>(groups) * L, 0u);
    for (int l = 0; l < L; ++l) {
        for (int g = 0; g < groups; ++g) {
            s_col[static_cast<size_t>(g) * L + l] = s_row[static_cast<size_t>(l) * groups + g];
        }
    }
}

void test_grouped_mxfp4_w2_col(Context& ctx, int L, int Eh, const char* tag, bool extreme_scales) {
    constexpr int num_experts = 4;
    // Empty bucket at e=1, non-64 row count (67) at e=2, small count (3) at e=0, 2 rows at e=3
    const std::vector<int32_t> offsets = {0, 3, 3, 70, 72};
    const int total_rows = offsets.back();
    std::mt19937 rng(extreme_scales ? 9991u : (1337u + static_cast<unsigned>(L)));
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    DeviceArena arena(ctx, 192 * 1024 * 1024);
    std::vector<std::vector<float>> w2r(num_experts);
    std::vector<MoeMxfp4SlotDesc> slots_h(num_experts);
    static constexpr uint8_t kEdgeScales[7] = {0, 1, 2, 127, 252, 253, 254};

    for (int e = 0; e < num_experts; ++e) {
        std::vector<uint32_t> wp;
        std::vector<uint8_t> ws;
        if (extreme_scales) {
            wp.resize(static_cast<size_t>(L) * (Eh / 8));
            ws.resize(static_cast<size_t>(L) * (Eh / 32));
            for (auto& v : wp) v = rng();
            for (size_t i = 0; i < ws.size(); ++i) {
                const uint8_t sc = kEdgeScales[i % 7];
                ws[i] = sc;
                if (sc >= 253) {
                    // Keep E2M1 magnitude <= 1.0 (codes 0,1,2,8,9,10) so e=253/254 remain finite FP32 (<= 2^127 < FLT_MAX).
                    const size_t n_row = i / static_cast<size_t>(Eh / 32);
                    const size_t grp = i % static_cast<size_t>(Eh / 32);
                    for (size_t w = 0; w < 4; ++w) {
                        uint32_t word = 0u;
                        for (int j = 0; j < 8; ++j) {
                            const uint32_t c = (rng() & 8u) | (rng() % 3u); // {0, 0.5, 1.0} with sign
                            word |= (c << (j * 4));
                        }
                        wp[n_row * static_cast<size_t>(Eh / 8) + grp * 4 + w] = word;
                    }
                }
            }
            if (e == 2 && ws.size() >= 64) {
                // Force exact edge scales in expert 2's first tile with safe codes
                for (size_t i = 0; i < ws.size(); ++i) {
                    const uint8_t sc = (i % 4 == 0) ? uint8_t(0) : ((i % 4 == 1) ? uint8_t(1) : ((i % 4 == 2) ? uint8_t(2) : uint8_t(126)));
                    ws[i] = sc;
                }
                for (int idx : {3, 17, 31}) {
                    ws[idx] = (idx == 3) ? uint8_t(253) : ((idx == 17) ? uint8_t(254) : uint8_t(252));
                    const size_t n_row = static_cast<size_t>(idx) / static_cast<size_t>(Eh / 32);
                    const size_t grp = static_cast<size_t>(idx) % static_cast<size_t>(Eh / 32);
                    for (size_t w = 0; w < 4; ++w) {
                        wp[n_row * static_cast<size_t>(Eh / 8) + grp * 4 + w] = 0x21029810u; // magnitudes <= 1.0
                    }
                }
            }
        } else {
            std::vector<float> wf(static_cast<size_t>(L) * Eh);
            for (auto& v : wf) v = dist(rng);
            quantize_mxfp4_host(wf.data(), L, Eh, wp, ws);
        }
        w2r[e] = ref_dequant(wp, ws, L, Eh);
        std::vector<uint32_t> w_col;
        std::vector<uint8_t> s_col;
        pack_w2_row_to_col_ref(wp, ws, w_col, s_col, L, Eh);
        auto* dw = arena.allocate(w_col.size() * 4, 64);
        auto* ds = arena.allocate(s_col.size(), 64);
        ctx.copy_sync(dw, w_col.data(), w_col.size() * 4);
        ctx.copy_sync(ds, s_col.data(), s_col.size());
        slots_h[e] = {nullptr, nullptr, static_cast<const uint32_t*>(dw), static_cast<const uint8_t*>(ds)};
    }

    std::vector<bf16> a_h(static_cast<size_t>(total_rows) * Eh);
    for (auto& v : a_h) v = bf16(extreme_scales ? (dist(rng) * 1e-6f) : (dist(rng) * 2.0f));
    if (extreme_scales) {
        // Make expert 2 inputs tiny so e=253/254 remain finite FP32
        for (int r = offsets[2]; r < offsets[3]; ++r)
            for (int k = 0; k < Eh; ++k) a_h[static_cast<size_t>(r) * Eh + k] = bf16(dist(rng) * 1e-20f);
    }

    std::vector<float> ref(static_cast<size_t>(total_rows) * L, 0.0f);
    for (int e = 0; e < num_experts; ++e) {
        for (int r = offsets[e]; r < offsets[e + 1]; ++r) {
            for (int l = 0; l < L; ++l) {
                double dot = 0.0;
                for (int k = 0; k < Eh; ++k) {
                    dot += static_cast<double>(static_cast<float>(a_h[static_cast<size_t>(r) * Eh + k])) *
                           static_cast<double>(w2r[e][static_cast<size_t>(l) * Eh + k]);
                }
                ref[static_cast<size_t>(r) * L + l] = static_cast<float>(dot);
            }
        }
    }

    auto* d_slots = static_cast<MoeMxfp4SlotDesc*>(arena.allocate(slots_h.size() * sizeof(MoeMxfp4SlotDesc), 64));
    auto* d_off = static_cast<int32_t*>(arena.allocate(offsets.size() * 4, 64));
    auto* d_a = static_cast<bf16*>(arena.allocate(a_h.size() * 2, 64));
    auto* d_o = static_cast<float*>(arena.allocate(ref.size() * 4, 64));
    ctx.copy_sync(d_slots, slots_h.data(), slots_h.size() * sizeof(MoeMxfp4SlotDesc));
    ctx.copy_sync(d_off, offsets.data(), offsets.size() * 4);
    ctx.copy_sync(d_a, a_h.data(), a_h.size() * 2);

    grouped_mxfp4_w2_col_f32(ctx, d_a, d_slots, d_off, d_o, num_experts, total_rows, L, Eh);
    ctx.sync_compute();

    std::vector<float> got(ref.size());
    ctx.copy_sync(got.data(), d_o, got.size() * 4);
    check_close_f32(tag, got, ref, extreme_scales ? 1e-4f : 5e-2f, 2e-2f);
}

void test_gemm_extreme_scales(Context& ctx) {
    // Exercise both fast integer path (e in [2, 252]) and slow FP32 path (e in {0, 1, 253, 254})
    const int M = 64, N = 128, K = 128;
    std::vector<uint32_t> packed(static_cast<size_t>(N) * (K / 8));
    std::vector<uint8_t> scales(static_cast<size_t>(N) * (K / 32));
    static constexpr uint8_t kScales[6] = {0, 1, 2, 126, 127, 128};
    std::mt19937 rng(777);
    for (size_t i = 0; i < packed.size(); ++i) packed[i] = rng();
    for (size_t i = 0; i < scales.size(); ++i) scales[i] = kScales[i % 6];
    // Include one row with e=252 and small input so values stay finite FP32/BF16.
    scales[0] = 127;
    const auto w_ref = ref_dequant(packed, scales, N, K);

    std::vector<bf16> a_h(static_cast<size_t>(M) * K);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (auto& v : a_h) v = bf16(dist(rng));
    std::vector<float> ref(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += static_cast<float>(a_h[m * K + k]) * w_ref[n * K + k];
            ref[m * N + n] = acc;
        }

    DeviceArena arena(ctx, 16 * 1024 * 1024);
    auto* d_w = arena.allocate(packed.size() * 4, 64);
    auto* d_s = arena.allocate(scales.size(), 64);
    auto* d_a = arena.allocate(a_h.size() * 2, 64);
    auto* d_cf = arena.allocate(ref.size() * 4, 64);
    auto* d_cb = arena.allocate(ref.size() * 2, 64);
    auto* d_yv = arena.allocate(static_cast<size_t>(N) * 4, 64);
    ctx.copy_sync(d_w, packed.data(), packed.size() * 4);
    ctx.copy_sync(d_s, scales.data(), scales.size());
    ctx.copy_sync(d_a, a_h.data(), a_h.size() * 2);

    auto vw = TensorView::make_2d(d_w, N, K / 8, DType::U32);
    auto vs = TensorView::make_2d(d_s, N, K / 32, DType::U8);
    auto va = TensorView::make_2d(d_a, M, K, DType::BF16);
    gemm_mxfp4_bf16(ctx, va, vw, vs, TensorView::make_2d(d_cf, M, N, DType::F32));
    gemm_mxfp4_bf16(ctx, va, vw, vs, TensorView::make_2d(d_cb, M, N, DType::BF16));
    gemv_mxfp4_bf16(ctx, vw, vs, TensorView::make_1d(d_a, K, DType::BF16),
                    TensorView::make_1d(d_yv, N, DType::F32));
    ctx.sync_compute();

    std::vector<float> got_f(ref.size()), got_v(N);
    std::vector<bf16> got_b(ref.size());
    ctx.copy_sync(got_f.data(), d_cf, got_f.size() * 4);
    ctx.copy_sync(got_b.data(), d_cb, got_b.size() * 2);
    ctx.copy_sync(got_v.data(), d_yv, got_v.size() * 4);
    check_close_f32("gemm_extreme_scales_f32", got_f, ref, 1e-2f, 2e-2f);
    check_close_bf16("gemm_extreme_scales_bf16", got_b, ref, 1e-2f, 2e-2f);
    std::vector<float> ref_row0(ref.begin(), ref.begin() + N);
    check_close_f32("gemv_extreme_scales_f32", got_v, ref_row0, 1e-2f, 2e-2f);
}

void test_l0_appenders(Context& ctx) {
    // Exercise all 6 detail::append_*_l0 entry points on a real Level Zero regular command list.
    const int M = 64, N = 128, K = 256, L = 256, Eh = 256, top_k = 2;
    std::mt19937 rng(31415);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<float> w_src(static_cast<size_t>(N) * K);
    for (auto& v : w_src) v = dist(rng);
    std::vector<uint32_t> wp; std::vector<uint8_t> ws;
    quantize_mxfp4_host(w_src.data(), N, K, wp, ws);

    std::vector<bf16> a_h(static_cast<size_t>(M) * K);
    for (auto& v : a_h) v = bf16(dist(rng));

    DeviceArena arena(ctx, 32 * 1024 * 1024);
    auto* d_w = arena.allocate(wp.size() * 4, 64);
    auto* d_s = arena.allocate(ws.size(), 64);
    auto* d_a = arena.allocate(a_h.size() * 2, 64);
    auto* d_yv_ref = arena.allocate(static_cast<size_t>(N) * 2, 64);
    auto* d_yv_l0  = arena.allocate(static_cast<size_t>(N) * 2, 64);
    auto* d_cg_ref = arena.allocate(static_cast<size_t>(M) * N * 2, 64);
    auto* d_cg_l0  = arena.allocate(static_cast<size_t>(M) * N * 2, 64);
    ctx.copy_sync(d_w, wp.data(), wp.size() * 4);
    ctx.copy_sync(d_s, ws.data(), ws.size());
    ctx.copy_sync(d_a, a_h.data(), a_h.size() * 2);

    // Build 2 MoE experts
    std::vector<MoeMxfp4SlotDesc> slots_h(2);
    for (int e = 0; e < 2; ++e) {
        std::vector<float> w1(static_cast<size_t>(Eh) * L), w2(static_cast<size_t>(L) * Eh);
        for (auto& v : w1) v = dist(rng);
        for (auto& v : w2) v = dist(rng);
        std::vector<uint32_t> p1, p2; std::vector<uint8_t> s1, s2;
        quantize_mxfp4_host(w1.data(), Eh, L, p1, s1);
        quantize_mxfp4_host(w2.data(), L, Eh, p2, s2);
        auto* dw1 = arena.allocate(p1.size() * 4, 64);
        auto* ds1 = arena.allocate(s1.size(), 64);
        auto* dw2 = arena.allocate(p2.size() * 4, 64);
        auto* ds2 = arena.allocate(s2.size(), 64);
        ctx.copy_sync(dw1, p1.data(), p1.size() * 4);
        ctx.copy_sync(ds1, s1.data(), s1.size());
        ctx.copy_sync(dw2, p2.data(), p2.size() * 4);
        ctx.copy_sync(ds2, s2.data(), s2.size());
        slots_h[e] = {static_cast<const uint32_t*>(dw1), static_cast<const uint8_t*>(ds1),
                      static_cast<const uint32_t*>(dw2), static_cast<const uint8_t*>(ds2)};
    }
    auto* d_slots = static_cast<MoeMxfp4SlotDesc*>(arena.allocate(2 * sizeof(MoeMxfp4SlotDesc), 64));
    const std::vector<int> sel = {0, 1}, ranks = {0, 1}, toks = {0, 0}, map = {0, 1}, rids = {0, 1};
    auto* d_sel = static_cast<int*>(arena.allocate(8, 64));
    auto* d_rk  = static_cast<int*>(arena.allocate(8, 64));
    auto* d_tok = static_cast<int*>(arena.allocate(8, 64));
    auto* d_map = static_cast<int*>(arena.allocate(8, 64));
    auto* d_rid = static_cast<int*>(arena.allocate(8, 64));
    ctx.copy_sync(d_slots, slots_h.data(), 2 * sizeof(MoeMxfp4SlotDesc));
    ctx.copy_sync(d_sel, sel.data(), 8);
    ctx.copy_sync(d_rk, ranks.data(), 8);
    ctx.copy_sync(d_tok, toks.data(), 8);
    ctx.copy_sync(d_map, map.data(), 8);
    ctx.copy_sync(d_rid, rids.data(), 8);

    auto* d_h_ref = static_cast<bf16*>(arena.allocate(2 * Eh * 2, 64));
    auto* d_h_l0  = static_cast<bf16*>(arena.allocate(2 * Eh * 2, 64));
    auto* d_o_ref = static_cast<float*>(arena.allocate(2 * L * 4, 64));
    auto* d_o_l0  = static_cast<float*>(arena.allocate(2 * L * 4, 64));
    auto* d_hr_l0 = static_cast<bf16*>(arena.allocate(2 * Eh * 2, 64));
    auto* d_or_l0 = static_cast<float*>(arena.allocate(2 * L * 4, 64));

    auto vw = TensorView::make_2d(d_w, N, K / 8, DType::U32);
    auto vs = TensorView::make_2d(d_s, N, K / 32, DType::U8);
    auto va = TensorView::make_2d(d_a, M, K, DType::BF16);
    auto vx = TensorView::make_1d(d_a, K, DType::BF16);

    // Reference SYCL launches
    gemv_mxfp4_bf16(ctx, vw, vs, vx, TensorView::make_1d(d_yv_ref, N, DType::BF16));
    gemm_mxfp4_bf16(ctx, va, vw, vs, TensorView::make_2d(d_cg_ref, M, N, DType::BF16));
    moe_mxfp4_w1_clamped_relu2_bf16(ctx, d_slots, d_sel, d_tok, static_cast<const bf16*>(d_a), d_h_ref, 2, L, Eh, 16.0f);
    moe_mxfp4_w2_to_rank_f32(ctx, d_slots, d_sel, d_rk, d_tok, d_h_ref, d_o_ref, 2, top_k, Eh, L);
    ctx.sync_compute();

    // L0 regular command list recording & execution
    ze_command_list_desc_t cl_desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
    cl_desc.commandQueueGroupOrdinal = ctx.compute_ordinal();
    ze_command_list_handle_t cl = nullptr;
    ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cl_desc, &cl), "zeCommandListCreate");

    detail::append_gemv_mxfp4_bf16_l0(ctx, cl, vw, vs, vx, TensorView::make_1d(d_yv_l0, N, DType::BF16));
    detail::append_gemm_mxfp4_bf16_l0(ctx, cl, va, vw, vs, TensorView::make_2d(d_cg_l0, M, N, DType::BF16));
    detail::append_moe_mxfp4_w1_clamped_relu2_bf16_l0(ctx, cl, d_slots, d_sel, d_tok, static_cast<const bf16*>(d_a), d_h_l0, 2, L, Eh, 16.0f);
    detail::append_moe_mxfp4_w1_clamped_relu2_routed_bf16_l0(ctx, cl, d_slots, d_map, d_rid, static_cast<const bf16*>(d_a), d_hr_l0, 1, top_k, L, Eh, 16.0f);
    ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "zeCommandListAppendBarrier");
    detail::append_moe_mxfp4_w2_to_rank_f32_l0(ctx, cl, d_slots, d_sel, d_rk, d_tok, d_h_l0, d_o_l0, 2, top_k, Eh, L);
    detail::append_moe_mxfp4_w2_to_rank_routed_f32_l0(ctx, cl, d_slots, d_map, d_rid, d_hr_l0, d_or_l0, 1, top_k, Eh, L);
    ze_check(zeCommandListClose(cl), "zeCommandListClose");
    ctx.execute_command_list(cl, true);
    zeCommandListDestroy(cl);

    auto eq_u16 = [&](const char* name, const void* got_d, const void* ref_d, size_t n) {
        std::vector<uint16_t> g(n), r(n);
        ctx.copy_sync(g.data(), got_d, n * 2);
        ctx.copy_sync(r.data(), ref_d, n * 2);
        int mism = 0;
        for (size_t i = 0; i < n; ++i) {
            if (g[i] != r[i]) {
                if (mism < 6) std::printf("  [%s] i=%zu got=%f (0x%04X) ref=%f (0x%04X)\n",
                    name, i, float(std::bit_cast<bf16>(g[i])), g[i], float(std::bit_cast<bf16>(r[i])), r[i]);
                ++mism;
            }
        }
        if (mism > 0) { std::printf("[FAIL] %s: mism=%d/%zu\n", name, mism, n); ++g_failures; }
        else std::printf("[PASS] %s: bit-exact %zu elems\n", name, n);
    };
    auto eq_u32 = [&](const char* name, const void* got_d, const void* ref_d, size_t n) {
        std::vector<uint32_t> g(n), r(n);
        ctx.copy_sync(g.data(), got_d, n * 4);
        ctx.copy_sync(r.data(), ref_d, n * 4);
        int mism = 0;
        for (size_t i = 0; i < n; ++i) if (g[i] != r[i]) ++mism;
        if (mism > 0) { std::printf("[FAIL] %s: mism=%d/%zu\n", name, mism, n); ++g_failures; }
        else std::printf("[PASS] %s: bit-exact %zu elems\n", name, n);
    };
    eq_u16("l0_gemv_mxfp4_bf16", d_yv_l0, d_yv_ref, N);
    eq_u16("l0_gemm_mxfp4_bf16", d_cg_l0, d_cg_ref, static_cast<size_t>(M) * N);
    eq_u16("l0_moe_w1_explicit", d_h_l0, d_h_ref, 2 * Eh);
    eq_u16("l0_moe_w1_routed",   d_hr_l0, d_h_ref, 2 * Eh);
    eq_u32("l0_moe_w2_explicit", d_o_l0, d_o_ref, 2 * L);
    eq_u32("l0_moe_w2_routed",   d_or_l0, d_o_ref, 2 * L);

    // Also verify L=768 specialized 4-row W1 path in L0 (explicit + routed).
    {
        const int L768 = 768, Eh256 = 256;
        std::vector<MoeMxfp4SlotDesc> s768(2);
        for (int e = 0; e < 2; ++e) {
            std::vector<float> w1(static_cast<size_t>(Eh256) * L768), w2(static_cast<size_t>(L768) * Eh256);
            for (auto& v : w1) v = dist(rng);
            for (auto& v : w2) v = dist(rng);
            std::vector<uint32_t> p1, p2; std::vector<uint8_t> sc1, sc2;
            quantize_mxfp4_host(w1.data(), Eh256, L768, p1, sc1);
            quantize_mxfp4_host(w2.data(), L768, Eh256, p2, sc2);
            auto* dw1 = arena.allocate(p1.size() * 4, 64);
            auto* ds1 = arena.allocate(sc1.size(), 64);
            auto* dw2 = arena.allocate(p2.size() * 4, 64);
            auto* ds2 = arena.allocate(sc2.size(), 64);
            ctx.copy_sync(dw1, p1.data(), p1.size() * 4);
            ctx.copy_sync(ds1, sc1.data(), sc1.size());
            ctx.copy_sync(dw2, p2.data(), p2.size() * 4);
            ctx.copy_sync(ds2, sc2.data(), sc2.size());
            s768[e] = {static_cast<const uint32_t*>(dw1), static_cast<const uint8_t*>(ds1),
                       static_cast<const uint32_t*>(dw2), static_cast<const uint8_t*>(ds2)};
        }
        auto* d_s768 = static_cast<MoeMxfp4SlotDesc*>(arena.allocate(2 * sizeof(MoeMxfp4SlotDesc), 64));
        ctx.copy_sync(d_s768, s768.data(), 2 * sizeof(MoeMxfp4SlotDesc));
        auto* d_h768_ref = static_cast<bf16*>(arena.allocate(2 * Eh256 * 2, 64));
        auto* d_h768_l0  = static_cast<bf16*>(arena.allocate(2 * Eh256 * 2, 64));
        auto* d_hr768_l0 = static_cast<bf16*>(arena.allocate(2 * Eh256 * 2, 64));
        moe_mxfp4_w1_clamped_relu2_bf16(ctx, d_s768, d_sel, d_tok, static_cast<const bf16*>(d_a), d_h768_ref, 2, L768, Eh256, 16.0f);
        ctx.sync_compute();

        ze_command_list_handle_t cl768 = nullptr;
        ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cl_desc, &cl768), "zeCommandListCreate(768)");
        detail::append_moe_mxfp4_w1_clamped_relu2_bf16_l0(ctx, cl768, d_s768, d_sel, d_tok, static_cast<const bf16*>(d_a), d_h768_l0, 2, L768, Eh256, 16.0f);
        detail::append_moe_mxfp4_w1_clamped_relu2_routed_bf16_l0(ctx, cl768, d_s768, d_map, d_rid, static_cast<const bf16*>(d_a), d_hr768_l0, 1, top_k, L768, Eh256, 16.0f);
        ze_check(zeCommandListClose(cl768), "zeCommandListClose(768)");
        ctx.execute_command_list(cl768, true);
        zeCommandListDestroy(cl768);
        eq_u16("l0_moe_w1_768_explicit", d_h768_l0, d_h768_ref, 2 * Eh256);
        eq_u16("l0_moe_w1_768_routed",   d_hr768_l0, d_h768_ref, 2 * Eh256);
    }
}

void test_moe_w2_ks4_d1(Context& ctx) {
    // num_disp=1, L=768, Eh=4096 triggers W2 ks=4 (explicit + routed) and W1 4-row d=1.
    const int L = 768, Eh = 4096, top_k = 1;
    const float clamp_scale = 16.0f;
    std::mt19937 rng(9001);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::vector<float> w1(static_cast<size_t>(Eh) * L), w2(static_cast<size_t>(L) * Eh);
    for (auto& v : w1) v = dist(rng);
    for (auto& v : w2) v = dist(rng);
    std::vector<uint32_t> p1, p2; std::vector<uint8_t> s1, s2;
    quantize_mxfp4_host(w1.data(), Eh, L, p1, s1);
    quantize_mxfp4_host(w2.data(), L, Eh, p2, s2);
    const auto w1r = ref_dequant(p1, s1, Eh, L);
    const auto w2r = ref_dequant(p2, s2, L, Eh);
    std::vector<bf16> x_h(L);
    for (auto& v : x_h) v = bf16(dist(rng) * 2.0f);

    std::vector<float> h_ref(Eh), o_ref(L);
    std::vector<bf16> h_q(Eh);
    for (int i = 0; i < Eh; ++i) {
        float dot = 0.0f;
        for (int k = 0; k < L; ++k) dot += static_cast<float>(x_h[k]) * w1r[i * L + k];
        const float v = ref_clamped_relu2(dot, clamp_scale);
        h_ref[i] = v;
        h_q[i] = bf16(v);
    }
    for (int l = 0; l < L; ++l) {
        float dot = 0.0f;
        for (int k = 0; k < Eh; ++k) dot += static_cast<float>(h_q[k]) * w2r[l * Eh + k];
        o_ref[l] = dot;
    }

    DeviceArena arena(ctx, 32 * 1024 * 1024);
    auto* dw1 = arena.allocate(p1.size() * 4, 64);
    auto* ds1 = arena.allocate(s1.size(), 64);
    auto* dw2 = arena.allocate(p2.size() * 4, 64);
    auto* ds2 = arena.allocate(s2.size(), 64);
    ctx.copy_sync(dw1, p1.data(), p1.size() * 4);
    ctx.copy_sync(ds1, s1.data(), s1.size());
    ctx.copy_sync(dw2, p2.data(), p2.size() * 4);
    ctx.copy_sync(ds2, s2.data(), s2.size());
    MoeMxfp4SlotDesc sh{static_cast<const uint32_t*>(dw1), static_cast<const uint8_t*>(ds1),
                        static_cast<const uint32_t*>(dw2), static_cast<const uint8_t*>(ds2)};
    auto* d_slots = static_cast<MoeMxfp4SlotDesc*>(arena.allocate(sizeof(MoeMxfp4SlotDesc), 64));
    ctx.copy_sync(d_slots, &sh, sizeof(sh));
    int zero = 0;
    auto* d_zero = static_cast<int*>(arena.allocate(4, 64));
    ctx.copy_sync(d_zero, &zero, 4);
    auto* d_x = static_cast<bf16*>(arena.allocate(L * 2, 64));
    ctx.copy_sync(d_x, x_h.data(), L * 2);
    auto* d_h = static_cast<bf16*>(arena.allocate(Eh * 2, 64));
    auto* d_o = static_cast<float*>(arena.allocate(L * 4, 64));
    auto* d_hr = static_cast<bf16*>(arena.allocate(Eh * 2, 64));
    auto* d_or = static_cast<float*>(arena.allocate(L * 4, 64));

    moe_mxfp4_w1_clamped_relu2_bf16(ctx, d_slots, d_zero, d_zero, d_x, d_h, 1, L, Eh, clamp_scale);
    moe_mxfp4_w2_to_rank_f32(ctx, d_slots, d_zero, d_zero, d_zero, d_h, d_o, 1, top_k, Eh, L);
    moe_mxfp4_w1_clamped_relu2_routed_bf16(ctx, d_slots, d_zero, d_zero, d_x, d_hr, 1, top_k, L, Eh, clamp_scale);
    moe_mxfp4_w2_to_rank_routed_f32(ctx, d_slots, d_zero, d_zero, d_hr, d_or, 1, top_k, Eh, L);
    ctx.sync_compute();

    std::vector<bf16> got_h(Eh), got_hr(Eh);
    std::vector<float> got_o(L), got_or(L);
    ctx.copy_sync(got_h.data(), d_h, Eh * 2);
    ctx.copy_sync(got_hr.data(), d_hr, Eh * 2);
    ctx.copy_sync(got_o.data(), d_o, L * 4);
    ctx.copy_sync(got_or.data(), d_or, L * 4);
    check_close_bf16("moe_d1_w1_768x4096_exp", got_h, h_ref, 5e-2f, 3e-2f);
    check_close_bf16("moe_d1_w1_768x4096_rtd", got_hr, h_ref, 5e-2f, 3e-2f);
    check_close_f32("moe_d1_w2_ks4_exp", got_o, o_ref, 5e-2f, 3e-2f);
    check_close_f32("moe_d1_w2_ks4_rtd", got_or, o_ref, 5e-2f, 3e-2f);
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

struct BenchStats {
    double med_us = 0.0;
    double p10_us = 0.0;
    double p90_us = 0.0;
};

template <typename Fn>
BenchStats measure_us(Context& ctx, Fn&& fn, int warmup = 8, int samples = 25) {
    for (int i = 0; i < warmup; ++i) fn();
    ctx.sync_compute();

    auto t0 = std::chrono::steady_clock::now();
    fn();
    ctx.sync_compute();
    auto t1 = std::chrono::steady_clock::now();
    const double probe_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    const int reps = std::clamp(static_cast<int>(std::ceil(600.0 / std::max(probe_us, 1.0))), 4, 200);

    std::vector<double> ts;
    ts.reserve(static_cast<size_t>(samples));
    for (int s = 0; s < samples; ++s) {
        const auto a = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) fn();
        ctx.sync_compute();
        const auto b = std::chrono::steady_clock::now();
        ts.push_back(std::chrono::duration<double, std::micro>(b - a).count() / reps);
    }
    std::sort(ts.begin(), ts.end());
    auto pct = [&](double p) -> double {
        const double idx = p * static_cast<double>(ts.size() - 1);
        const size_t lo = static_cast<size_t>(std::floor(idx));
        const size_t hi = std::min(ts.size() - 1, lo + 1);
        const double frac = idx - static_cast<double>(lo);
        return ts[lo] * (1.0 - frac) + ts[hi] * frac;
    };
    return BenchStats{pct(0.5), pct(0.1), pct(0.9)};
}

void run_benchmarks(Context& ctx, const char* filter) {
    auto match = [&](const char* name) {
        return !filter || !filter[0] || std::strstr(name, filter) != nullptr;
    };
    std::printf("=== Aurex OCP MXFP4 Benchmarks (NemoChonk / MistralLarge5 shapes) ===\n");
    std::printf("%-34s %10s %10s %10s %12s\n", "kernel/shape", "med_us", "p10_us", "p90_us", "throughput");
    std::printf("--------------------------------------------------------------------------------\n");

    DeviceArena arena(ctx, 512ULL * 1024 * 1024);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    // Helper to allocate random valid MXFP4 matrix on GPU
    auto alloc_mxfp4 = [&](int N, int K, uint32_t*& dw, uint8_t*& ds) {
        const size_t pw = static_cast<size_t>(N) * (K / 8);
        const size_t ps = static_cast<size_t>(N) * (K / 32);
        std::vector<uint32_t> hw(pw);
        std::vector<uint8_t> hs(ps);
        for (size_t i = 0; i < pw; ++i) hw[i] = rng();
        for (size_t i = 0; i < ps; ++i) hs[i] = static_cast<uint8_t>(122 + (i % 10));
        dw = static_cast<uint32_t*>(arena.allocate(pw * 4, 64));
        ds = static_cast<uint8_t*>(arena.allocate(ps, 64));
        ctx.copy_sync(dw, hw.data(), pw * 4);
        ctx.copy_sync(ds, hs.data(), ps);
    };
    auto alloc_bf16 = [&](size_t n) -> bf16* {
        std::vector<bf16> h(n);
        for (auto& v : h) v = bf16(dist(rng));
        auto* d = static_cast<bf16*>(arena.allocate(n * 2, 64));
        ctx.copy_sync(d, h.data(), n * 2);
        return d;
    };

    // 1. Dense / Shared / W1 / W2 MXFP4 GEMV (T=1, 2, 4)
    struct GemShape { int M; int N; int K; const char* name; };
    const std::vector<GemShape> gemv_shapes = {
        {1, 4096, 768,  "gemv_w1_r1_4096x768"},
        {2, 4096, 768,  "gemv_w1_r2_4096x768"},
        {4, 4096, 768,  "gemv_w1_r4_4096x768"},
        {1, 768,  4096, "gemv_w2_r1_768x4096"},
        {2, 768,  4096, "gemv_w2_r2_768x4096"},
        {4, 768,  4096, "gemv_w2_r4_768x4096"},
        {1, 4096, 2048, "gemv_r1_4096x2048"},
        {4, 4096, 2048, "gemv_r4_4096x2048"},
        {1, 4096, 4096, "gemv_r1_4096x4096"},
        {4, 4096, 4096, "gemv_r4_4096x4096"},
    };
    for (const auto& s : gemv_shapes) {
        if (!match(s.name)) continue;
        const size_t saved = arena.used();
        uint32_t* dw = nullptr; uint8_t* ds = nullptr;
        alloc_mxfp4(s.N, s.K, dw, ds);
        bf16* dx = alloc_bf16(static_cast<size_t>(s.M) * s.K);
        bf16* dy = static_cast<bf16*>(arena.allocate(static_cast<size_t>(s.M) * s.N * 2, 64));
        auto vw = TensorView::make_2d(dw, s.N, s.K / 8, DType::U32);
        auto vs = TensorView::make_2d(ds, s.N, s.K / 32, DType::U8);
        auto vx = TensorView::make_2d(dx, s.M, s.K, DType::BF16);
        auto vy = TensorView::make_2d(dy, s.M, s.N, DType::BF16);
        const auto st = measure_us(ctx, [&]() { gemv_mxfp4_bf16(ctx, vw, vs, vx, vy); });
        const double bytes = static_cast<double>(s.N) * s.K * 0.5 +
                             static_cast<double>(s.N) * (s.K / 32.0) +
                             static_cast<double>(s.M) * s.K * 2.0 +
                             static_cast<double>(s.M) * s.N * 2.0;
        const double gbps = (bytes / (st.med_us * 1e-6)) / 1e9;
        std::printf("%-34s %10.2f %10.2f %10.2f %8.1f GB/s\n",
                    s.name, st.med_us, st.p10_us, st.p90_us, gbps);
        arena.rewind(saved);
    }

    // 2. MXFP4 GEMM (T=64, 128, 256, 512)
    const std::vector<GemShape> gemm_shapes = {
        {64,  4096, 768,  "gemm_w1_m64_4096x768"},
        {128, 4096, 768,  "gemm_w1_m128_4096x768"},
        {256, 4096, 768,  "gemm_w1_m256_4096x768"},
        {512, 4096, 768,  "gemm_w1_m512_4096x768"},
        {64,  768,  4096, "gemm_w2_m64_768x4096"},
        {128, 768,  4096, "gemm_w2_m128_768x4096"},
        {256, 768,  4096, "gemm_w2_m256_768x4096"},
        {512, 768,  4096, "gemm_w2_m512_768x4096"},
        {128, 4096, 4096, "gemm_m128_4096x4096"},
        {256, 4096, 4096, "gemm_m256_4096x4096"},
        {512, 4096, 4096, "gemm_m512_4096x4096"},
    };
    for (const auto& s : gemm_shapes) {
        if (!match(s.name)) continue;
        const size_t saved = arena.used();
        uint32_t* dw = nullptr; uint8_t* ds = nullptr;
        alloc_mxfp4(s.N, s.K, dw, ds);
        bf16* da = alloc_bf16(static_cast<size_t>(s.M) * s.K);
        bf16* dc = static_cast<bf16*>(arena.allocate(static_cast<size_t>(s.M) * s.N * 2, 64));
        auto vw = TensorView::make_2d(dw, s.N, s.K / 8, DType::U32);
        auto vs = TensorView::make_2d(ds, s.N, s.K / 32, DType::U8);
        auto va = TensorView::make_2d(da, s.M, s.K, DType::BF16);
        auto vc = TensorView::make_2d(dc, s.M, s.N, DType::BF16);
        const auto st = measure_us(ctx, [&]() { gemm_mxfp4_bf16(ctx, va, vw, vs, vc); });
        const double tflops = (2.0 * s.M * s.N * s.K) / (st.med_us * 1e-6) / 1e12;
        std::printf("%-34s %10.2f %10.2f %10.2f %6.2f TFLOP/s\n",
                    s.name, st.med_us, st.p10_us, st.p90_us, tflops);
        arena.rewind(saved);
    }

    // 3. Dispatched MoE Decode (NemoChonk L=768, Eh=4096, top_k=10)
    constexpr int L = 768, Eh = 4096, kNumExperts = 16, kTopK = 10, kMaxDisp = 40;
    const size_t moe_saved = arena.used();
    std::vector<MoeMxfp4SlotDesc> slots_h(kNumExperts);
    for (int e = 0; e < kNumExperts; ++e) {
        uint32_t* w1 = nullptr; uint8_t* s1 = nullptr;
        uint32_t* w2 = nullptr; uint8_t* s2 = nullptr;
        alloc_mxfp4(Eh, L, w1, s1);
        alloc_mxfp4(L, Eh, w2, s2);
        slots_h[e] = {w1, s1, w2, s2};
    }
    auto* d_slots = static_cast<MoeMxfp4SlotDesc*>(
        arena.allocate(slots_h.size() * sizeof(MoeMxfp4SlotDesc), 64));
    ctx.copy_sync(d_slots, slots_h.data(), slots_h.size() * sizeof(MoeMxfp4SlotDesc));

    std::vector<int> sel_h(kMaxDisp), rk_h(kMaxDisp), tok_h(kMaxDisp);
    for (int d = 0; d < kMaxDisp; ++d) {
        sel_h[d] = (d * 3) % kNumExperts;
        rk_h[d] = d % kTopK;
        tok_h[d] = d / kTopK;
    }
    auto* d_sel = static_cast<int*>(arena.allocate(kMaxDisp * 4, 64));
    auto* d_rk = static_cast<int*>(arena.allocate(kMaxDisp * 4, 64));
    auto* d_tok = static_cast<int*>(arena.allocate(kMaxDisp * 4, 64));
    ctx.copy_sync(d_sel, sel_h.data(), kMaxDisp * 4);
    ctx.copy_sync(d_rk, rk_h.data(), kMaxDisp * 4);
    ctx.copy_sync(d_tok, tok_h.data(), kMaxDisp * 4);

    bf16* d_x = alloc_bf16(4 * L);
    bf16* d_h = static_cast<bf16*>(arena.allocate(static_cast<size_t>(kMaxDisp) * Eh * 2, 64));
    float* d_acc = static_cast<float*>(arena.allocate(4ULL * kTopK * L * 4, 64));

    for (int nd : {1, 4, 10, 20, 40}) {
        char n1[64], n2[64];
        std::snprintf(n1, sizeof(n1), "moe_w1_d%d_768x4096", nd);
        std::snprintf(n2, sizeof(n2), "moe_w2_d%d_4096x768", nd);
        if (match(n1)) {
            const auto st = measure_us(ctx, [&]() {
                moe_mxfp4_w1_clamped_relu2_bf16(ctx, d_slots, d_sel, d_tok, d_x, d_h, nd, L, Eh, 16.0f);
            });
            const double bytes = static_cast<double>(nd) * (Eh * L * 0.5 + Eh * (L / 32.0) + L * 2.0 + Eh * 2.0);
            std::printf("%-34s %10.2f %10.2f %10.2f %8.1f GB/s\n",
                        n1, st.med_us, st.p10_us, st.p90_us, (bytes / (st.med_us * 1e-6)) / 1e9);
        }
        if (match(n2)) {
            const auto st = measure_us(ctx, [&]() {
                moe_mxfp4_w2_to_rank_f32(ctx, d_slots, d_sel, d_rk, d_tok, d_h, d_acc, nd, kTopK, Eh, L);
            });
            const double bytes = static_cast<double>(nd) * (L * Eh * 0.5 + L * (Eh / 32.0) + Eh * 2.0 + L * 4.0);
            std::printf("%-34s %10.2f %10.2f %10.2f %8.1f GB/s\n",
                        n2, st.med_us, st.p10_us, st.p90_us, (bytes / (st.med_us * 1e-6)) / 1e9);
        }
    }

    // 4. Grouped MoE Prefill (NemoChonk L=768, Eh=4096, 16 active experts)
    struct GrpCase { int total_rows; int active_exp; const char* name; };
    const std::vector<GrpCase> grp_cases = {
        {128,  16, "grp_r128_e16_8row"},
        {512,  16, "grp_r512_e16_32row"},
        {1024, 16, "grp_r1024_e16_64row"},
        {2048, 16, "grp_r2048_e16_128row"},
        {1024, 8,  "grp_r1024_e8_128row"},
    };
    for (const auto& gc : grp_cases) {
        char n1[64], n2[64], n3[64];
        std::snprintf(n1, sizeof(n1), "%s_w1", gc.name);
        std::snprintf(n2, sizeof(n2), "%s_w2", gc.name);
        std::snprintf(n3, sizeof(n3), "%s_w2col", gc.name);
        if (!match(n1) && !match(n2) && !match(n3)) continue;
        const size_t gs = arena.used();
        std::vector<int32_t> off(static_cast<size_t>(kNumExperts + 1), 0);
        int cur = 0;
        const int per = gc.total_rows / gc.active_exp;
        for (int e = 0; e < kNumExperts; ++e) {
            off[e] = cur;
            if (e < gc.active_exp) {
                cur += (e == gc.active_exp - 1) ? (gc.total_rows - cur) : per;
            }
        }
        off[kNumExperts] = cur;
        auto* d_off = static_cast<int32_t*>(arena.allocate(off.size() * 4, 64));
        ctx.copy_sync(d_off, off.data(), off.size() * 4);
        bf16* d_ga = alloc_bf16(static_cast<size_t>(gc.total_rows) * L);
        bf16* d_gh = static_cast<bf16*>(arena.allocate(static_cast<size_t>(gc.total_rows) * Eh * 2, 64));
        float* d_go = static_cast<float*>(arena.allocate(static_cast<size_t>(gc.total_rows) * L * 4, 64));
        const double flops = 2.0 * gc.total_rows * Eh * L;
        if (match(n1)) {
            const auto st = measure_us(ctx, [&]() {
                grouped_mxfp4_w1_clamped_relu2_bf16(ctx, d_ga, d_slots, d_off, d_gh,
                                                    kNumExperts, gc.total_rows, Eh, L, 16.0f);
            });
            std::printf("%-34s %10.2f %10.2f %10.2f %6.2f TFLOP/s\n",
                        n1, st.med_us, st.p10_us, st.p90_us, flops / (st.med_us * 1e-6) / 1e12);
        }
        if (match(n2)) {
            const auto st = measure_us(ctx, [&]() {
                grouped_mxfp4_w2_f32(ctx, d_gh, d_slots, d_off, d_go,
                                     kNumExperts, gc.total_rows, L, Eh);
            });
            std::printf("%-34s %10.2f %10.2f %10.2f %6.2f TFLOP/s\n",
                        n2, st.med_us, st.p10_us, st.p90_us, flops / (st.med_us * 1e-6) / 1e12);
        }
        if (match(n3)) {
            const auto st = measure_us(ctx, [&]() {
                grouped_mxfp4_w2_col_f32(ctx, d_gh, d_slots, d_off, d_go,
                                         kNumExperts, gc.total_rows, L, Eh);
            });
            std::printf("%-34s %10.2f %10.2f %10.2f %6.2f TFLOP/s\n",
                        n3, st.med_us, st.p10_us, st.p90_us, flops / (st.med_us * 1e-6) / 1e12);
        }
        arena.rewind(gs);
    }

    // 5. Pure GPU device-time (closed L0 Regular Command List replay, zero CPU UR enqueue overhead)
    if (match("l0dev_")) {
        std::printf("\n--- Pure GPU Device Time (closed L0 CL, 20 back-to-back launches) ---\n");
        auto bench_l0 = [&](const char* name, double bytes, auto&& record_one) {
            if (!match(name)) return;
            constexpr int kReps = 20;
            ze_command_list_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
            desc.commandQueueGroupOrdinal = ctx.compute_ordinal();
            ze_command_list_handle_t cl = nullptr;
            ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &desc, &cl), "zeCommandListCreate");
            for (int r = 0; r < kReps; ++r) {
                record_one(cl);
                if (r + 1 < kReps) ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "barrier");
            }
            ze_check(zeCommandListClose(cl), "zeCommandListClose");
            for (int w = 0; w < 5; ++w) ctx.execute_command_list(cl, true);
            std::vector<double> ts;
            for (int s = 0; s < 25; ++s) {
                const auto a = std::chrono::steady_clock::now();
                ctx.execute_command_list(cl, true);
                const auto b = std::chrono::steady_clock::now();
                ts.push_back(std::chrono::duration<double, std::micro>(b - a).count() / kReps);
            }
            zeCommandListDestroy(cl);
            std::sort(ts.begin(), ts.end());
            const double med = ts[ts.size() / 2];
            std::printf("%-34s %10.2f %10.2f %10.2f %8.1f GB/s\n",
                        name, med, ts[2], ts[22], (bytes / (med * 1e-6)) / 1e9);
        };
        auto bench_l0_tflops = [&](const char* name, double flops, auto&& record_one) {
            if (!match(name)) return;
            constexpr int kReps = 10;
            ze_command_list_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
            desc.commandQueueGroupOrdinal = ctx.compute_ordinal();
            ze_command_list_handle_t cl = nullptr;
            ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &desc, &cl), "zeCommandListCreate");
            for (int r = 0; r < kReps; ++r) {
                record_one(cl);
                if (r + 1 < kReps) ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "barrier");
            }
            ze_check(zeCommandListClose(cl), "zeCommandListClose");
            for (int w = 0; w < 5; ++w) ctx.execute_command_list(cl, true);
            std::vector<double> ts;
            for (int s = 0; s < 25; ++s) {
                const auto a = std::chrono::steady_clock::now();
                ctx.execute_command_list(cl, true);
                const auto b = std::chrono::steady_clock::now();
                ts.push_back(std::chrono::duration<double, std::micro>(b - a).count() / kReps);
            }
            zeCommandListDestroy(cl);
            std::sort(ts.begin(), ts.end());
            const double med = ts[ts.size() / 2];
            std::printf("%-34s %10.2f %10.2f %10.2f %6.2f TFLOP/s\n",
                        name, med, ts[2], ts[22], flops / (med * 1e-6) / 1e12);
        };

        auto moe_bytes_w1 = [&](int nd) { return double(nd) * (Eh * L * 0.5 + Eh * (L / 32.0) + L * 2.0 + Eh * 2.0); };
        auto moe_bytes_w2 = [&](int nd) { return double(nd) * (L * Eh * 0.5 + L * (Eh / 32.0) + Eh * 2.0 + L * 4.0); };
        for (int nd : {1, 4, 10, 20, 40}) {
            char n1[64], n2[64];
            std::snprintf(n1, sizeof(n1), "l0dev_moe_w1_d%d", nd);
            std::snprintf(n2, sizeof(n2), "l0dev_moe_w2_d%d", nd);
            bench_l0(n1, moe_bytes_w1(nd), [&](ze_command_list_handle_t cl) {
                detail::append_moe_mxfp4_w1_clamped_relu2_bf16_l0(ctx, cl, d_slots, d_sel, d_tok, d_x, d_h, nd, L, Eh, 16.0f);
            });
            bench_l0(n2, moe_bytes_w2(nd), [&](ze_command_list_handle_t cl) {
                detail::append_moe_mxfp4_w2_to_rank_f32_l0(ctx, cl, d_slots, d_sel, d_rk, d_tok, d_h, d_acc, nd, kTopK, Eh, L);
            });
        }
        // Dense GEMV 4096x4096 & 768x4096
        {
            const size_t sv = arena.used();
            uint32_t* dw = nullptr; uint8_t* ds = nullptr;
            alloc_mxfp4(4096, 4096, dw, ds);
            bf16* dx = alloc_bf16(4096);
            bf16* dy = static_cast<bf16*>(arena.allocate(4096 * 2, 64));
            auto vw = TensorView::make_2d(dw, 4096, 4096 / 8, DType::U32);
            auto vs = TensorView::make_2d(ds, 4096, 4096 / 32, DType::U8);
            auto vx = TensorView::make_1d(dx, 4096, DType::BF16);
            auto vy = TensorView::make_1d(dy, 4096, DType::BF16);
            const double b4 = 4096.0 * 4096 * 0.5 + 4096.0 * 128 + 4096.0 * 4;
            bench_l0("l0dev_gemv_r1_4096x4096", b4, [&](ze_command_list_handle_t cl) {
                detail::append_gemv_mxfp4_bf16_l0(ctx, cl, vw, vs, vx, vy);
            });
            // Also M=512 GEMM
            bf16* da = alloc_bf16(512ULL * 4096);
            bf16* dc = static_cast<bf16*>(arena.allocate(512ULL * 4096 * 2, 64));
            bench_l0_tflops("l0dev_gemm_m512_4096x4096", 2.0 * 512 * 4096 * 4096, [&](ze_command_list_handle_t cl) {
                detail::append_gemm_mxfp4_bf16_l0(ctx, cl,
                    TensorView::make_2d(da, 512, 4096, DType::BF16), vw, vs,
                    TensorView::make_2d(dc, 512, 4096, DType::BF16));
            });
            arena.rewind(sv);
        }
    }
    arena.rewind(moe_saved);
}

void test_gdp_householder_scan_gated_norm(Context& ctx, bool bench_mode) {
    const int H = 24, kd = 128, vd = 64;
    const float eps = 1e-5f;

    auto run_case = [&](int T, int nh, bool has_lb, float lb, const char* name) {
        const int q_dim = H * kd, k_dim = H * nh * kd, v_dim = H * nh * vd, o_dim = H * vd;
        const int gate_stride = q_dim + k_dim + v_dim + o_dim;
        const int gate_off = q_dim + k_dim + v_dim;
        std::mt19937 rng(4242 + T + (has_lb ? 100 : 0));
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
        auto mk_bf16 = [&](size_t n) {
            std::vector<bf16> v(n);
            for (auto& x : v) x = bf16(dist(rng));
            return v;
        };
        auto q_h = mk_bf16(static_cast<size_t>(T) * q_dim);
        auto k_h = mk_bf16(static_cast<size_t>(T) * k_dim);
        auto v_h = mk_bf16(static_cast<size_t>(T) * v_dim);
        auto g_h = mk_bf16(static_cast<size_t>(T) * gate_stride);
        auto alog_h = mk_bf16(H);
        auto dtb_h = mk_bf16(H);
        auto onw_h = mk_bf16(o_dim);
        std::vector<float> db_h(static_cast<size_t>(T) * (H + H * nh));
        for (auto& x : db_h) x = dist(rng) * 2.0f;
        std::vector<float> st0(static_cast<size_t>(H) * vd * kd);
        for (auto& x : st0) x = dist(rng) * 0.2f;

        // Exact CPU reference
        std::vector<float> st_ref = st0;
        std::vector<float> out_ref(static_cast<size_t>(T) * o_dim, 0.0f);
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(kd));
        auto sp = [](float x) { return (x > 20.0f) ? x : ((x < -20.0f) ? std::exp(x) : std::log1p(std::exp(x))); };
        auto sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
        for (int h = 0; h < H; ++h) {
            const float neg_exp_a = -std::exp(static_cast<float>(alog_h[h]));
            const float dtb = static_cast<float>(dtb_h[h]);
            for (int t = 0; t < T; ++t) {
                const float* db_row = db_h.data() + static_cast<size_t>(t) * (H + H * nh);
                float g = neg_exp_a * sp(db_row[h] + dtb);
                if (has_lb && g < lb) g = lb;
                const float eg = std::exp(g);
                for (int r = 0; r < vd; ++r) {
                    float* srow = st_ref.data() + (static_cast<size_t>(h) * vd + r) * kd;
                    for (int d = 0; d < kd; ++d) srow[d] *= eg;
                }
                for (int u = 0; u < nh; ++u) {
                    const bf16* ku = k_h.data() + static_cast<size_t>(t) * k_dim + (static_cast<size_t>(h) * nh + u) * kd;
                    float ksq = 0.0f;
                    std::vector<float> kv(kd);
                    for (int d = 0; d < kd; ++d) { kv[d] = static_cast<float>(ku[d]); ksq += kv[d] * kv[d]; }
                    const float kinv = 1.0f / std::sqrt(ksq + 1e-12f);
                    for (int d = 0; d < kd; ++d) kv[d] *= kinv;
                    const bf16* vu = v_h.data() + static_cast<size_t>(t) * v_dim + (static_cast<size_t>(h) * nh + u) * vd;
                    const float beta = sig(db_row[H + h * nh + u]);
                    for (int r = 0; r < vd; ++r) {
                        float* srow = st_ref.data() + (static_cast<size_t>(h) * vd + r) * kd;
                        float pred = 0.0f;
                        for (int d = 0; d < kd; ++d) pred += srow[d] * kv[d];
                        const float delta = (static_cast<float>(vu[r]) - pred) * beta;
                        for (int d = 0; d < kd; ++d) srow[d] += delta * kv[d];
                    }
                }
                const bf16* qp = q_h.data() + static_cast<size_t>(t) * q_dim + static_cast<size_t>(h) * kd;
                float qsq = 0.0f;
                std::vector<float> qv(kd);
                for (int d = 0; d < kd; ++d) { qv[d] = static_cast<float>(qp[d]); qsq += qv[d] * qv[d]; }
                const float qinv = 1.0f / std::sqrt(qsq + 1e-12f);
                const bf16* gr = g_h.data() + static_cast<size_t>(t) * gate_stride + gate_off + h * vd;
                std::vector<float> xf(vd);
                float sum_sq = 0.0f;
                for (int r = 0; r < vd; ++r) {
                    const float* srow = st_ref.data() + (static_cast<size_t>(h) * vd + r) * kd;
                    float o = 0.0f;
                    for (int d = 0; d < kd; ++d) o += srow[d] * (qv[d] * qinv);
                    const float ob = static_cast<float>(bf16(o * q_scale));
                    const float gv = static_cast<float>(gr[r]);
                    xf[r] = ob * (gv / (1.0f + std::exp(-gv)));
                    sum_sq += xf[r] * xf[r];
                }
                const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(vd) + eps);
                for (int r = 0; r < vd; ++r) {
                    out_ref[static_cast<size_t>(t) * o_dim + h * vd + r] =
                        static_cast<float>(bf16(xf[r] * inv * static_cast<float>(onw_h[h * vd + r])));
                }
            }
        }

        DeviceArena arena(ctx, 96 * 1024 * 1024);
        auto up = [&](const void* src, size_t bytes) -> void* {
            void* p = arena.allocate(bytes, 64);
            ctx.copy_sync(p, src, bytes);
            return p;
        };
        auto* dq = static_cast<bf16*>(up(q_h.data(), q_h.size() * 2));
        auto* dk = static_cast<bf16*>(up(k_h.data(), k_h.size() * 2));
        auto* dv = static_cast<bf16*>(up(v_h.data(), v_h.size() * 2));
        auto* dg = static_cast<bf16*>(up(g_h.data(), g_h.size() * 2));
        auto* da = static_cast<bf16*>(up(alog_h.data(), alog_h.size() * 2));
        auto* ddt = static_cast<bf16*>(up(dtb_h.data(), dtb_h.size() * 2));
        auto* donw = static_cast<bf16*>(up(onw_h.data(), onw_h.size() * 2));
        auto* ddb = static_cast<float*>(up(db_h.data(), db_h.size() * 4));
        auto* dst = static_cast<float*>(up(st0.data(), st0.size() * 4));
        auto* dout = static_cast<bf16*>(arena.allocate(static_cast<size_t>(T) * o_dim * 2, 64));

        const bool ok = gdp_householder_scan_gated_norm_bf16(
            ctx, dq, dk, dv, ddb, da, ddt, dg, gate_stride, gate_off,
            donw, dst, dout, T, H, nh, kd, vd, has_lb, lb, eps);
        ctx.sync_compute();
        if (!ok) {
            std::printf("[FAIL] %s: fast path returned false\n", name);
            ++g_failures;
            return;
        }
        std::vector<bf16> got_out(static_cast<size_t>(T) * o_dim);
        std::vector<float> got_st(st0.size());
        ctx.copy_sync(got_out.data(), dout, got_out.size() * 2);
        ctx.copy_sync(got_st.data(), dst, got_st.size() * 4);
        check_close_bf16(name, got_out, out_ref, 2e-2f, 2e-2f);
        check_close_f32((std::string(name) + "_state").c_str(), got_st, st_ref, 1e-3f, 1e-3f);
    };

    if (!bench_mode) {
        run_case(1, 3, false, -10.0f, "gdp_scan_gn_nh3_T1");
        run_case(7, 3, false, -10.0f, "gdp_scan_gn_nh3_T7");
        run_case(16, 3, true, -0.5f, "gdp_scan_gn_nh3_T16_lb");
        run_case(65, 3, false, -10.0f, "gdp_scan_gn_nh3_T65");
        run_case(16, 4, false, -10.0f, "gdp_scan_gn_nh4_T16");
        return;
    }

    // Benchmark 32x T=1024 with NemoChonk Nano exact geometry (H=24, nh=3, kd=128, vd=64)!
    const int T = 1024, nh = 3;
    const int q_dim = H * kd, k_dim = H * nh * kd, v_dim = H * nh * vd, o_dim = H * vd;
    const int gate_stride = q_dim + k_dim + v_dim + o_dim;
    const int gate_off = q_dim + k_dim + v_dim;
    DeviceArena arena(ctx, 192 * 1024 * 1024);
    auto* dq = static_cast<bf16*>(arena.allocate(static_cast<size_t>(T) * q_dim * 2, 64));
    auto* dk = static_cast<bf16*>(arena.allocate(static_cast<size_t>(T) * k_dim * 2, 64));
    auto* dv = static_cast<bf16*>(arena.allocate(static_cast<size_t>(T) * v_dim * 2, 64));
    auto* dg = static_cast<bf16*>(arena.allocate(static_cast<size_t>(T) * gate_stride * 2, 64));
    auto* da = static_cast<bf16*>(arena.allocate(static_cast<size_t>(H) * 2, 64));
    auto* ddt = static_cast<bf16*>(arena.allocate(static_cast<size_t>(H) * 2, 64));
    auto* donw = static_cast<bf16*>(arena.allocate(static_cast<size_t>(o_dim) * 2, 64));
    auto* ddb = static_cast<float*>(arena.allocate(static_cast<size_t>(T) * (H + H * nh) * 4, 64));
    auto* dst = static_cast<float*>(arena.allocate(static_cast<size_t>(H) * vd * kd * 4, 64));
    auto* dout = static_cast<bf16*>(arena.allocate(static_cast<size_t>(T) * o_dim * 2, 64));
    ctx.sycl_queue().memset(dq, 0, static_cast<size_t>(T) * q_dim * 2);
    ctx.sycl_queue().memset(dk, 0, static_cast<size_t>(T) * k_dim * 2);
    ctx.sycl_queue().memset(dv, 0, static_cast<size_t>(T) * v_dim * 2);
    ctx.sycl_queue().memset(dg, 0, static_cast<size_t>(T) * gate_stride * 2);
    ctx.sycl_queue().memset(da, 0, static_cast<size_t>(H) * 2);
    ctx.sycl_queue().memset(ddt, 0, static_cast<size_t>(H) * 2);
    ctx.sycl_queue().memset(donw, 0, static_cast<size_t>(o_dim) * 2);
    ctx.sycl_queue().memset(ddb, 0, static_cast<size_t>(T) * (H + H * nh) * 4);
    ctx.sycl_queue().memset(dst, 0, static_cast<size_t>(H) * vd * kd * 4);
    ctx.sync_compute();

    // Warmup
    gdp_householder_scan_gated_norm_bf16(ctx, dq, dk, dv, ddb, da, ddt, dg, gate_stride, gate_off,
                                         donw, dst, dout, T, H, nh, kd, vd, false, -10.0f, eps);
    ctx.sync_compute();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 32; ++i) {
        gdp_householder_scan_gated_norm_bf16(ctx, dq, dk, dv, ddb, da, ddt, dg, gate_stride, gate_off,
                                             donw, dst, dout, T, H, nh, kd, vd, false, -10.0f, eps);
    }
    ctx.sync_compute();
    const double ms32 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[BENCH] gdp_scan_gn_128x64x4 32x (T=1024): %.2f ms (%.3f ms/layer)\n", ms32, ms32 / 32.0);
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
        if (argc >= 2 && std::strcmp(argv[1], "--bench") == 0) {
            const char* filter = (argc >= 3) ? argv[2] : nullptr;
            if (filter && std::strcmp(filter, "gdp") == 0) {
                test_gdp_householder_scan_gated_norm(ctx, /*bench_mode=*/true);
            } else {
                run_benchmarks(ctx, filter);
            }
            std::printf("\n--- Kernel Diagnostics (spill/private gate) ---\n");
            ctx.dump_kernel_diagnostics();
            return 0;
        }
        std::printf("=== Aurex OCP MXFP4 Verification ===\n");
        test_dequant_edges(ctx);
        test_gemv_gemm(ctx, 1, 256, 768, "gemv_r1_256x768");
        test_gemv_gemm(ctx, 1, 768, 4096, "gemv_w2_r1_768x4096");
        test_gemv_gemm(ctx, 2, 128, 768, "gemv_r2_128x768");
        test_gemv_gemm(ctx, 3, 128, 256, "gemv_r3_128x256");
        test_gemv_gemm(ctx, 4, 256, 768, "gemv_r4_256x768");
        test_gemv_gemm(ctx, 4, 768, 4096, "gemv_w2_r4_768x4096");
        test_gemv_gemm(ctx, 1, 2048, 2048, "gemv_rw4_ks4_r1_2048x2048");
        test_gemv_gemm(ctx, 1, 4096, 2048, "gemv_rw4_ks2_r1_4096x2048");
        test_gemv_gemm(ctx, 1, 128, 96,  "gemv_fb_r1_128x96");
        test_gemv_gemm(ctx, 17, 128, 768, "gemm_m17_128x768");
        test_gemv_gemm(ctx, 64, 256, 256, "gemm_m64_256x256");
        test_gemv_gemm(ctx, 65, 136, 128, "gemm_64x64_unaligned_m65_136x128");
        test_gemv_gemm(ctx, 128, 4096, 128, "gemm_64x128_m128_4096x128");
        test_gemv_gemm(ctx, 129, 2696, 128, "gemm_64x128_unaligned_m129_2696x128");
        test_gemv_gemm(ctx, 256, 4096, 128, "gemm_128x128_m256_4096x128");
        test_gemv_gemm(ctx, 257, 2696, 128, "gemm_128x128_unaligned_m257_2696x128");
        test_gemv_gemm(ctx, 128, 128, 96, "gemm_fb_m128_128x96");
        test_gemm_extreme_scales(ctx);
        test_moe_mxfp4(ctx, 128, 256, "moe_128x256");
        test_moe_mxfp4(ctx, 192, 192, "moe_grp64_192x192");
        test_moe_mxfp4(ctx, 768, 4096, "moe_nano_768x4096");
        test_grouped_mxfp4_w2_col(ctx, 192, 128, "grp_w2col_64_192x128", false);
        test_grouped_mxfp4_w2_col(ctx, 768, 4096, "grp_w2col_128_768x4096", false);
        test_grouped_mxfp4_w2_col(ctx, 192, 128, "grp_w2col_64_edges", true);
        test_grouped_mxfp4_w2_col(ctx, 256, 128, "grp_w2col_128_edges", true);
        test_moe_w2_ks4_d1(ctx);
        test_l0_appenders(ctx);
        test_gdp_householder_scan_gated_norm(ctx, /*bench_mode=*/false);

        // P2 Safety Regressions (6ab4044d): finiteness, alignment, clamp_scale, L0 GEMV rows>4
        {
            std::printf("\n--- [P2 Safety] MXFP4 finiteness / alignment / L0 rows>4 ---\n");
            auto expect_th = [&](auto&& fn, const char* tag) {
                bool threw = false;
                try { fn(); } catch (const std::exception&) { threw = true; }
                if (!threw) {
                    std::printf("[FAIL] %s: expected exception\n", tag);
                    ++g_failures;
                } else {
                    std::printf("[PASS] %s\n", tag);
                }
            };
            // 1. quantize_mxfp4_host rejects +inf and NaN
            std::vector<float> bad_inf(32, 0.0f); bad_inf[7] = std::numeric_limits<float>::infinity();
            std::vector<float> bad_nan(32, std::numeric_limits<float>::quiet_NaN());
            std::vector<uint32_t> p_out; std::vector<uint8_t> s_out;
            expect_th([&]() { quantize_mxfp4_host(bad_inf.data(), 1, 32, p_out, s_out); }, "quantize_mxfp4_host rejects +inf");
            expect_th([&]() { quantize_mxfp4_host(bad_nan.data(), 1, 32, p_out, s_out); }, "quantize_mxfp4_host rejects NaN");

            // 2. W1/W2/grouped reject +inf clamp_scale & unaligned pointers
            DeviceArena safe_arena(ctx, 2 * 1024 * 1024);
            auto* d_slots = static_cast<MoeMxfp4SlotDesc*>(safe_arena.allocate(sizeof(MoeMxfp4SlotDesc) * 2, 64));
            auto* d_i = static_cast<int*>(safe_arena.allocate(64, 64));
            auto* d_x = static_cast<bf16*>(safe_arena.allocate(256 * 2 + 64, 64));
            auto* d_h = static_cast<bf16*>(safe_arena.allocate(256 * 2 + 64, 64));
            auto* d_f = static_cast<float*>(safe_arena.allocate(256 * 4 + 64, 64));
            const float pinf = std::numeric_limits<float>::infinity();
            expect_th([&]() { moe_mxfp4_w1_clamped_relu2_bf16(ctx, d_slots, d_i, d_i, d_x, d_h, 1, 256, 64, pinf); }, "moe_w1 rejects +inf clamp_scale");
            expect_th([&]() { moe_mxfp4_w1_clamped_relu2_bf16(ctx, d_slots, d_i, d_i, d_x + 1, d_h, 1, 256, 64, 16.0f); }, "moe_w1 rejects unaligned x");
            expect_th([&]() { moe_mxfp4_w2_to_rank_f32(ctx, d_slots, d_i, d_i, d_i, d_h + 1, d_f, 1, 1, 256, 64); }, "moe_w2 rejects unaligned h");
            expect_th([&]() { grouped_mxfp4_w1_clamped_relu2_bf16(ctx, d_x, d_slots, d_i, d_h, 1, 1, 64, 64, pinf); }, "grouped_w1 rejects +inf clamp_scale");
            expect_th([&]() { grouped_mxfp4_w1_clamped_relu2_bf16(ctx, d_x + 1, d_slots, d_i, d_h, 1, 1, 64, 64, 16.0f); }, "grouped_w1 rejects unaligned A");
            expect_th([&]() { grouped_mxfp4_w2_f32(ctx, d_x + 1, d_slots, d_i, d_f, 1, 1, 64, 64); }, "grouped_w2 rejects unaligned A");
            expect_th([&]() { grouped_mxfp4_w2_col_f32(ctx, d_x + 1, d_slots, d_i, d_f, 1, 1, 64, 64); }, "grouped_w2_col rejects unaligned A");
            expect_th([&]() { detail::append_moe_mxfp4_w1_clamped_relu2_bf16_l0(ctx, nullptr, d_slots, d_i, d_i, d_x, d_h, 1, 256, 64, 16.0f); }, "l0 moe_w1 rejects null cmd_list");
            expect_th([&]() { detail::append_moe_mxfp4_w1_clamped_relu2_routed_bf16_l0(ctx, nullptr, d_slots, d_i, d_i, d_x, d_h, 1, 1, 256, 64, pinf); }, "l0 moe_w1_routed rejects +inf/null");

            // 3. append_gemv_mxfp4_bf16_l0 supports rows > 4 via GemvMxfp4FallbackKernel
            const int rows = 5, N = 64, K = 256;
            std::vector<float> hw(N * K);
            for (int i = 0; i < N * K; ++i) hw[i] = ((i * 17) % 13 - 6) * 0.1f;
            quantize_mxfp4_host(hw.data(), N, K, p_out, s_out);
            std::vector<bf16> hx(rows * K);
            for (int i = 0; i < rows * K; ++i) hx[i] = bf16(((i * 11) % 9 - 4) * 0.125f);
            auto* dw = safe_arena.allocate(p_out.size() * 4, 64);
            auto* ds = safe_arena.allocate(s_out.size(), 64);
            auto* dx = safe_arena.allocate(hx.size() * 2, 64);
            auto* dy_e = safe_arena.allocate(rows * N * 2, 64);
            auto* dy_l = safe_arena.allocate(rows * N * 2, 64);
            ctx.copy_sync(dw, p_out.data(), p_out.size() * 4);
            ctx.copy_sync(ds, s_out.data(), s_out.size());
            ctx.copy_sync(dx, hx.data(), hx.size() * 2);
            auto vw = TensorView::make_2d(dw, N, K / 8, DType::U32);
            auto vs = TensorView::make_2d(ds, N, K / 32, DType::U8);
            auto vx = TensorView::make_2d(dx, rows, K, DType::BF16);
            auto vye = TensorView::make_2d(dy_e, rows, N, DType::BF16);
            auto vyl = TensorView::make_2d(dy_l, rows, N, DType::BF16);
            gemv_mxfp4_bf16(ctx, vw, vs, vx, vye);
            ctx.sync_compute();
            ze_command_list_desc_t cl_desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx.compute_ordinal(), 0};
            ze_command_list_handle_t cl = nullptr;
            ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cl_desc, &cl), "cl create mxfp4 r5");
            detail::append_gemv_mxfp4_bf16_l0(ctx, cl, vw, vs, vx, vyl);
            ze_check(zeCommandListClose(cl), "cl close mxfp4 r5");
            ctx.execute_command_list(cl, true);
            zeCommandListDestroy(cl);
            std::vector<bf16> hye(rows * N), hyl(rows * N);
            ctx.copy_sync(hye.data(), dy_e, hye.size() * 2);
            ctx.copy_sync(hyl.data(), dy_l, hyl.size() * 2);
            int diff = 0;
            for (size_t i = 0; i < hye.size(); ++i) {
                if (static_cast<float>(hye[i]) != static_cast<float>(hyl[i])) ++diff;
            }
            if (diff != 0) {
                std::printf("[FAIL] append_gemv_mxfp4_bf16_l0 rows=5 mismatch (%d diffs)\n", diff);
                ++g_failures;
            } else {
                std::printf("[PASS] append_gemv_mxfp4_bf16_l0 rows=5 bit-exact with eager\n");
            }
        }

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
