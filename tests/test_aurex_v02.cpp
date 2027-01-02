#include "aurex/aurex.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace aurex;

namespace aurex::detail {
std::string append_gemm_bf16_grf256_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& A, const TensorView& B,
                                       const TensorView& C, EpilogueKind epi,
                                       const TensorView* bias, const TensorView* residual);
std::string append_gemm_int8_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& A, const TensorView& B,
                                const TensorView& C, EpilogueKind epi,
                                const TensorView* bias, const TensorView* residual);
std::string append_gemm_int4_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& A, const TensorView& W_packed,
                                     const TensorView& scales, const TensorView& C,
                                     int group_size, bool s4_ba = false);
std::string append_sdpa_prefill_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& Q, const TensorView& K,
                                        const TensorView& V, const TensorView& Out,
                                        int num_heads, int num_kv_heads,
                                        int seq_len_q, int seq_len_kv,
                                        bool causal = true, int start_pos = 0,
                                        int kv_stride = 0, float scale = 0.0f);
std::string append_bias_add_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& x, const TensorView& bias,
                                    const TensorView& out);
std::string append_rmsnorm_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& x, const TensorView& weight,
                                  const TensorView& out, float eps);
std::string append_softmax_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& x, const TensorView& out);
} // namespace aurex::detail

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
    std::uniform_int_distribution<int> dist(-10, 10);
    for (auto& x : v) x = static_cast<int8_t>(dist(rng));
}

// --- Test A1: bf16 Decode SDPA (SDPA_ORDER=1 aligned + tail + GQA + D=64/128/256 + generic) ---
void test_a1_sdpa_decode(Context& ctx) {
    std::printf("[Test A1] bf16 Decode SDPA (SDPA_ORDER=1, GQA, D=64/128/256/48, aligned + odd)...\n");
    DeviceArena arena(ctx, 64 * 1024 * 1024);

    struct Cfg { int B, Hq, Hkv, S, maxS, D; };
    const Cfg cfgs[] = {
        {2, 16, 8, 512, 512, 128},  // Aligned ORDER=1 fast path, GQA 2:1
        {1, 24, 2, 193, 256, 256},  // Qwen4Exp GQA 12:1, D=256, odd seq + padded kv_stride
        {2, 8, 2, 37, 64, 64},      // D=64, GQA 4:1, odd short seq
        {1, 4, 2, 29, 29, 48},      // Generic fallback D=48
    };

    for (const auto& c : cfgs) {
        arena.reset();
        const int bh = c.B * c.Hq;
        const int kv_bh = c.B * c.Hkv;
        std::vector<bf16> hQ(bh * c.D), hK(kv_bh * c.maxS * c.D), hV(kv_bh * c.maxS * c.D), hO(bh * c.D);
        fill_bf16(hQ, 101 + c.D);
        fill_bf16(hK, 202 + c.S);
        fill_bf16(hV, 303 + c.Hq);

        auto dQ = TensorView::make_3d(arena.allocate(hQ.size() * 2), c.B, c.Hq, c.D, DType::BF16);
        auto dK = TensorView::make_4d(arena.allocate(hK.size() * 2), c.B, c.Hkv, c.maxS, c.D, DType::BF16);
        auto dV = TensorView::make_4d(arena.allocate(hV.size() * 2), c.B, c.Hkv, c.maxS, c.D, DType::BF16);
        auto dO = TensorView::make_3d(arena.allocate(hO.size() * 2), c.B, c.Hq, c.D, DType::BF16);
        ctx.copy_sync(dQ.data, hQ.data(), dQ.nbytes());
        ctx.copy_sync(dK.data, hK.data(), dK.nbytes());
        ctx.copy_sync(dV.data, hV.data(), dV.nbytes());

        // Test via GraphBuilder (native L0 Regular Command List + ABI check!)
        DeviceArena work(ctx, 4 * 1024 * 1024);
        GraphBuilder gb(ctx, work);
        auto tQ = gb.bind_external(dQ), tK = gb.bind_external(dK), tV = gb.bind_external(dV), tO = gb.bind_external(dO);
        gb.sdpa_decode_bf16(tQ, tK, tV, c.Hq, c.Hkv, c.S, c.maxS, 0.0f, tO);
        ExecutableGraph g = gb.compile(true);
        g.replay(true);
        ctx.copy_sync(hO.data(), dO.data, dO.nbytes());

        const double scale = 1.0 / std::sqrt(static_cast<double>(c.D));
        int errs = 0;
        double max_err = 0.0;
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
            for (int t = 0; t < c.S; ++t) {
                scores[t] = std::exp(scores[t] - mx);
                denom += scores[t];
            }
            for (int d = 0; d < c.D; ++d) {
                double acc = 0.0;
                for (int t = 0; t < c.S; ++t) {
                    acc += (scores[t] / denom) *
                           static_cast<double>(static_cast<float>(hV[(static_cast<size_t>(kvh) * c.maxS + t) * c.D + d]));
                }
                const float ref = static_cast<float>(bf16(static_cast<float>(acc)));
                const float got = static_cast<float>(hO[idx * c.D + d]);
                const double diff = std::abs(static_cast<double>(got) - ref);
                max_err = std::max(max_err, diff);
                if (!(diff <= 2e-2 + 2e-2 * std::abs(ref)) || std::isnan(got)) ++errs;
            }
        }
        if (errs != 0) {
            std::fprintf(stderr, "SDPA decode fail D=%d S=%d errs=%d max_err=%.4f\n", c.D, c.S, errs, max_err);
        }
        check_true(errs == 0, "sdpa_decode_bf16 0 errors");
    }
    std::printf("  [PASS] Test A1 (4 decode configs incl. ORDER=1 D=128/256/64 & GQA 12:1: 0 errors)\n");
}

// --- Test A2: bf16 Prefill SDPA (Causal + Bidi + GQA) ---
void test_a2_sdpa_prefill(Context& ctx) {
    std::printf("[Test A2] bf16 Prefill SDPA (Online-Softmax FlashAttention, Causal/Bidi + GQA)...\n");
    DeviceArena arena(ctx, 32 * 1024 * 1024);

    struct Cfg { int Sq, Skv, start_pos, Hq, Hkv, D; bool causal; };
    const Cfg cfgs[] = {
        {64, 96, 32, 8, 2, 128, true},
        {19, 35, 0, 4, 2, 256, false},
        {17, 23, 6, 4, 2, 64, true},
    };
    for (const auto& c : cfgs) {
        arena.reset();
        std::vector<bf16> hQ(c.Sq * c.Hq * c.D), hK(c.Hkv * c.Skv * c.D), hV(c.Hkv * c.Skv * c.D), hO(hQ.size());
        fill_bf16(hQ, 401 + c.D);
        fill_bf16(hK, 402 + c.Sq);
        fill_bf16(hV, 403 + c.Skv);
        auto dQ = TensorView::make_2d(arena.allocate(hQ.size() * 2), c.Sq, c.Hq * c.D, DType::BF16);
        auto dK = TensorView::make_3d(arena.allocate(hK.size() * 2), c.Hkv, c.Skv, c.D, DType::BF16);
        auto dV = TensorView::make_3d(arena.allocate(hV.size() * 2), c.Hkv, c.Skv, c.D, DType::BF16);
        auto dO = TensorView::make_2d(arena.allocate(hO.size() * 2), c.Sq, c.Hq * c.D, DType::BF16);
        ctx.copy_sync(dQ.data, hQ.data(), dQ.nbytes());
        ctx.copy_sync(dK.data, hK.data(), dK.nbytes());
        ctx.copy_sync(dV.data, hV.data(), dV.nbytes());

        sdpa_prefill_bf16(ctx, dQ, dK, dV, dO, c.Hq, c.Hkv, c.Sq, c.Skv, c.causal, c.start_pos);
        ctx.sync_compute();
        ctx.copy_sync(hO.data(), dO.data, dO.nbytes());

        const double scale = 1.0 / std::sqrt(static_cast<double>(c.D));
        int errs = 0;
        for (int q = 0; q < c.Sq; ++q) {
            const int max_k = c.causal ? std::min(c.Skv - 1, c.start_pos + q) : (c.Skv - 1);
            for (int h = 0; h < c.Hq; ++h) {
                const int kvh = h / (c.Hq / c.Hkv);
                std::vector<double> sc(max_k + 1);
                double mx = -1e30;
                for (int t = 0; t <= max_k; ++t) {
                    double dot = 0.0;
                    for (int d = 0; d < c.D; ++d) {
                        dot += static_cast<double>(static_cast<float>(hQ[(q * c.Hq + h) * c.D + d])) *
                               static_cast<double>(static_cast<float>(hK[(kvh * c.Skv + t) * c.D + d]));
                    }
                    sc[t] = dot * scale;
                    mx = std::max(mx, sc[t]);
                }
                double denom = 0.0;
                for (int t = 0; t <= max_k; ++t) { sc[t] = std::exp(sc[t] - mx); denom += sc[t]; }
                for (int d = 0; d < c.D; ++d) {
                    double acc = 0.0;
                    for (int t = 0; t <= max_k; ++t) {
                        acc += (sc[t] / denom) * static_cast<double>(static_cast<float>(hV[(kvh * c.Skv + t) * c.D + d]));
                    }
                    const float ref = static_cast<float>(bf16(static_cast<float>(acc)));
                    const float got = static_cast<float>(hO[(q * c.Hq + h) * c.D + d]);
                    if (!(std::abs(got - ref) <= 2e-2 + 2e-2 * std::abs(ref)) || std::isnan(got)) ++errs;
                }
            }
        }
        check_true(errs == 0, "sdpa_prefill_bf16 0 errors");
    }

    // ESIMD XMX dpas<8, GTile> D=128 GQA + sliding-window ring + fused sigmoid(gate) tests.
    struct ExtCfg { int Sq, Skv, kv_stride, start_pos, Hq, Hkv, sw; bool causal, has_gate; const char* name; };
    const ExtCfg ext_cfgs[] = {
        {64, 192, 192, 128, 32, 2,  0, true,  true,  "GQA16 full+gate"},
        {64, 256,  96, 192, 32, 2, 80, true,  true,  "GQA16 sw_ring+gate"},
        {32,  96,  96,  64, 16, 4,  0, true,  false, "GQA4 full no-gate"},
    };
    for (const auto& c : ext_cfgs) {
        arena.reset();
        const int D = 128;
        std::vector<bf16> hQ(c.Sq * c.Hq * D), hG(hQ.size()), hK(c.Hkv * c.kv_stride * D),
                          hV(c.Hkv * c.kv_stride * D), hO(hQ.size());
        fill_bf16(hQ, 501 + c.start_pos);
        fill_bf16(hG, 601 + c.sw);
        fill_bf16(hK, 701 + c.kv_stride);
        fill_bf16(hV, 801 + c.Hq);
        auto dQ = TensorView::make_2d(arena.allocate(hQ.size() * 2, 64), c.Sq, c.Hq * D, DType::BF16);
        auto dG = TensorView::make_2d(arena.allocate(hG.size() * 2, 64), c.Sq, c.Hq * D, DType::BF16);
        auto dK = TensorView::make_3d(arena.allocate(hK.size() * 2, 64), c.Hkv, c.kv_stride, D, DType::BF16);
        auto dV = TensorView::make_3d(arena.allocate(hV.size() * 2, 64), c.Hkv, c.kv_stride, D, DType::BF16);
        auto dO = TensorView::make_2d(arena.allocate(hO.size() * 2, 64), c.Sq, c.Hq * D, DType::BF16);
        ctx.copy_sync(dQ.data, hQ.data(), dQ.nbytes());
        ctx.copy_sync(dG.data, hG.data(), dG.nbytes());
        ctx.copy_sync(dK.data, hK.data(), dK.nbytes());
        ctx.copy_sync(dV.data, hV.data(), dV.nbytes());

        sdpa_prefill_bf16(ctx, dQ, dK, dV, dO, c.Hq, c.Hkv, c.Sq, c.Skv,
                          c.causal, c.start_pos, c.kv_stride, 0.0f,
                          c.sw, c.has_gate ? &dG : nullptr);
        ctx.sync_compute();
        ctx.copy_sync(hO.data(), dO.data, dO.nbytes());

        const double scale = 1.0 / std::sqrt(static_cast<double>(D));
        int errs = 0;
        double max_err = 0.0;
        for (int q = 0; q < c.Sq; ++q) {
            const int q_abs = c.start_pos + q;
            const int t_begin = (c.sw > 0) ? std::max(0, q_abs - c.sw + 1) : 0;
            const int t_end = c.causal ? std::min(c.Skv, q_abs + 1) : c.Skv;
            const int n_tok = std::max(0, t_end - t_begin);
            for (int h = 0; h < c.Hq; ++h) {
                const int kvh = h / (c.Hq / c.Hkv);
                std::vector<double> sc(n_tok);
                double mx = -1e30;
                for (int i = 0; i < n_tok; ++i) {
                    const int slot = (c.sw > 0) ? ((t_begin + i) % c.kv_stride) : (t_begin + i);
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += static_cast<double>(static_cast<float>(hQ[(q * c.Hq + h) * D + d])) *
                               static_cast<double>(static_cast<float>(hK[(kvh * c.kv_stride + slot) * D + d]));
                    }
                    sc[i] = dot * scale;
                    mx = std::max(mx, sc[i]);
                }
                double denom = 0.0;
                for (int i = 0; i < n_tok; ++i) { sc[i] = std::exp(sc[i] - mx); denom += sc[i]; }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int i = 0; i < n_tok; ++i) {
                        const int slot = (c.sw > 0) ? ((t_begin + i) % c.kv_stride) : (t_begin + i);
                        acc += (sc[i] / denom) * static_cast<double>(static_cast<float>(hV[(kvh * c.kv_stride + slot) * D + d]));
                    }
                    float ref = static_cast<float>(bf16(static_cast<float>(acc)));
                    if (c.has_gate) {
                        const float gv = static_cast<float>(hG[(q * c.Hq + h) * D + d]);
                        const float sig = 1.0f / (1.0f + std::exp(-gv));
                        ref = static_cast<float>(bf16(ref * sig));
                    }
                    const float got = static_cast<float>(hO[(q * c.Hq + h) * D + d]);
                    const double err = std::abs(got - ref);
                    max_err = std::max(max_err, err);
                    if (!(err <= 3e-2 + 3e-2 * std::abs(ref)) || std::isnan(got)) ++errs;
                }
            }
        }
        std::printf("  [Check] %s errs=%d max_err=%.4e\n", c.name, errs, max_err);
        check_true(errs == 0, (std::string("esimd sdpa_prefill ") + c.name + " 0 errors").c_str());
    }
    std::printf("  [PASS] Test A2 (Prefill Causal & Bidi + GQA D=64/128/256 + ESIMD D128 sw/gate: 0 errors)\n");
}

// --- Test A2b: ESIMD XMX Split-K GQA FlashDecoding (Eager + L0 d_start_pos + Microbench) ---
void test_a2b_sdpa_gqa_splitk(Context& ctx) {
    std::printf("[Test A2b] ESIMD XMX Split-K GQA FlashDecoding (Eager + L0 ctrl + 16K bench)...\n");
    constexpr int D = 128;
    struct Case {
        int seq_q, Hq, Hkv, start_pos, kv_stride, sw;
        bool has_gate;
        const char* name;
    };
    const Case cases[] = {
        {1,  32, 2,    5,  128,    0, false, "seq1_sp5_full_nogate"},
        {1,  32, 2, 2047, 2064,    0,  true, "seq1_sp2047_full_gate"},
        {4,  32, 2, 4096, 4128,    0,  true, "seq4_sp4096_full_gate"},
        {8,  32, 2,  600,  288,  256,  true, "seq8_sp600_sw256_gate"},
        {12, 32, 2, 1024, 1056,    0,  true, "seq12_sp1024_full_gate"},
        {16, 32, 2, 2040, 2080, 2048,  true, "seq16_sp2040_sw2048_gate"},
    };

    auto verify_cpu = [&](const std::vector<bf16>& hQ, const std::vector<bf16>& hK,
                          const std::vector<bf16>& hV, const std::vector<bf16>& hG,
                          const std::vector<bf16>& hO,
                          int seq_q, int Hq, int Hkv, int start_pos, int kv_stride,
                          int sw, bool has_gate, double& max_err_out) -> int {
        const int gqa = Hq / Hkv;
        const double scale = 1.0 / std::sqrt(static_cast<double>(D));
        int errs = 0;
        double max_err = 0.0;
        for (int q = 0; q < seq_q; ++q) {
            const int q_abs = start_pos + q;
            const int t_begin = (sw > 0) ? std::max(0, q_abs - sw + 1) : 0;
            const int t_end = q_abs + 1;
            const int n_tok = t_end - t_begin;
            for (int h = 0; h < Hq; ++h) {
                const int kvh = h / gqa;
                std::vector<double> sc(static_cast<size_t>(n_tok));
                double mx = -1e30;
                for (int i = 0; i < n_tok; ++i) {
                    const int slot = (sw > 0) ? ((t_begin + i) % kv_stride) : (t_begin + i);
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += static_cast<double>(static_cast<float>(hQ[(q * Hq + h) * D + d])) *
                               static_cast<double>(static_cast<float>(hK[(kvh * kv_stride + slot) * D + d]));
                    }
                    sc[static_cast<size_t>(i)] = dot * scale;
                    mx = std::max(mx, sc[static_cast<size_t>(i)]);
                }
                double denom = 0.0;
                for (auto& x : sc) { x = std::exp(x - mx); denom += x; }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int i = 0; i < n_tok; ++i) {
                        const int slot = (sw > 0) ? ((t_begin + i) % kv_stride) : (t_begin + i);
                        acc += (sc[static_cast<size_t>(i)] / denom) *
                               static_cast<double>(static_cast<float>(hV[(kvh * kv_stride + slot) * D + d]));
                    }
                    float ref = static_cast<float>(bf16(static_cast<float>(acc)));
                    if (has_gate) {
                        const float gv = static_cast<float>(hG[(q * Hq + h) * D + d]);
                        const float sig = 1.0f / (1.0f + std::exp(-gv));
                        ref = static_cast<float>(bf16(ref * sig));
                    }
                    const float got = static_cast<float>(hO[(q * Hq + h) * D + d]);
                    const double err = std::abs(got - ref);
                    max_err = std::max(max_err, err);
                    if (!(err <= 3e-2 + 3e-2 * std::abs(ref)) || std::isnan(got) || std::isinf(got)) ++errs;
                }
            }
        }
        max_err_out = max_err;
        return errs;
    };

    DeviceArena arena(ctx, 64 * 1024 * 1024);
    for (int ci = 0; ci < static_cast<int>(sizeof(cases) / sizeof(cases[0])); ++ci) {
        const auto& c = cases[ci];
        arena.reset();
        std::vector<bf16> hQ(static_cast<size_t>(c.seq_q) * c.Hq * D);
        std::vector<bf16> hG(c.has_gate ? hQ.size() : 0);
        std::vector<bf16> hK(static_cast<size_t>(c.Hkv) * c.kv_stride * D);
        std::vector<bf16> hV(hK.size());
        std::vector<bf16> hO(hQ.size());
        fill_bf16(hQ, 910 + ci * 7);
        fill_bf16(hK, 911 + ci * 7);
        fill_bf16(hV, 912 + ci * 7);
        if (c.has_gate) fill_bf16(hG, 913 + ci * 7);

        auto dQ = TensorView::make_2d(arena.allocate(hQ.size() * 2, 256), c.seq_q, c.Hq * D, DType::BF16);
        auto dK = TensorView::make_3d(arena.allocate(hK.size() * 2, 256), c.Hkv, c.kv_stride, D, DType::BF16);
        auto dV = TensorView::make_3d(arena.allocate(hV.size() * 2, 256), c.Hkv, c.kv_stride, D, DType::BF16);
        auto dO = TensorView::make_2d(arena.allocate(hO.size() * 2, 256), c.seq_q, c.Hq * D, DType::BF16);
        TensorView dG{};
        if (c.has_gate) {
            dG = TensorView::make_2d(arena.allocate(hG.size() * 2, 256), c.seq_q, c.Hq * D, DType::BF16);
            ctx.copy_sync(dG.data, hG.data(), dG.nbytes());
        }
        ctx.copy_sync(dQ.data, hQ.data(), dQ.nbytes());
        ctx.copy_sync(dK.data, hK.data(), dK.nbytes());
        ctx.copy_sync(dV.data, hV.data(), dV.nbytes());

        sdpa_gqa_splitk_bf16(ctx, dQ, dK, dV, dO, c.Hq, c.Hkv, c.seq_q, c.start_pos, c.kv_stride,
                             0.0f, c.sw, c.has_gate ? &dG : nullptr);
        ctx.sync_compute();
        ctx.copy_sync(hO.data(), dO.data, dO.nbytes());

        double max_err = 0.0;
        const int errs = verify_cpu(hQ, hK, hV, hG, hO, c.seq_q, c.Hq, c.Hkv,
                                    c.start_pos, c.kv_stride, c.sw, c.has_gate, max_err);
        std::printf("  [Check] %s errs=%d max_err=%.4e\n", c.name, errs, max_err);
        check_true(errs == 0, (std::string("splitk eager ") + c.name + " 0 errors").c_str());
    }

    // Native L0 d_start_pos indirect replay test (record once, replay at 3, 300, 2500)
    {
        arena.reset();
        constexpr int seq_q = 4, Hq = 32, Hkv = 2, kv_stride = 3072;
        std::vector<bf16> hQ(seq_q * Hq * D), hG(hQ.size()), hK(Hkv * kv_stride * D), hV(hK.size()), hO(hQ.size());
        fill_bf16(hQ, 1201); fill_bf16(hG, 1202); fill_bf16(hK, 1203); fill_bf16(hV, 1204);
        auto dQ = TensorView::make_2d(arena.allocate(hQ.size() * 2, 256), seq_q, Hq * D, DType::BF16);
        auto dG = TensorView::make_2d(arena.allocate(hG.size() * 2, 256), seq_q, Hq * D, DType::BF16);
        auto dK = TensorView::make_3d(arena.allocate(hK.size() * 2, 256), Hkv, kv_stride, D, DType::BF16);
        auto dV = TensorView::make_3d(arena.allocate(hV.size() * 2, 256), Hkv, kv_stride, D, DType::BF16);
        auto dO = TensorView::make_2d(arena.allocate(hO.size() * 2, 256), seq_q, Hq * D, DType::BF16);
        const int num_splits = l0::sdpa_gqa_splitk_num_splits(seq_q, 0);
        const size_t scratch_bytes = l0::sdpa_gqa_splitk_scratch_bytes(Hq, seq_q, num_splits);
        void* dScratch = arena.allocate(scratch_bytes, 256);
        int32_t* d_pos = static_cast<int32_t*>(arena.allocate(sizeof(int32_t), 256));

        ctx.copy_sync(dQ.data, hQ.data(), dQ.nbytes());
        ctx.copy_sync(dG.data, hG.data(), dG.nbytes());
        ctx.copy_sync(dK.data, hK.data(), dK.nbytes());
        ctx.copy_sync(dV.data, hV.data(), dV.nbytes());

        DeviceArena work(ctx, 1024 * 1024);
        GraphBuilder gb(ctx, work);
        auto tQ = gb.bind_external(dQ);
        auto tK = gb.bind_external(dK);
        auto tV = gb.bind_external(dV);
        auto tG = gb.bind_external(dG);
        auto tO = gb.bind_external(dO);
        gb.custom_l0_node({tQ, tK, tV, tG}, {tO},
                          [&](ze_command_list_handle_t cl, const std::vector<void*>&, const std::vector<void*>&) {
                              (void)l0::append_sdpa_gqa_splitk_bf16_ctrl_l0(
                                  ctx, cl, dQ, dK, dV, dO, d_pos, Hq, Hkv, seq_q, kv_stride,
                                  0.0f, 0, &dG, dScratch);
                          },
                          "sdpa_splitk_ctrl");
        ExecutableGraph g = gb.compile(true);
        for (int sp : {3, 300, 2500}) {
            ctx.copy_sync(d_pos, &sp, sizeof(int32_t));
            g.replay(true);
            ctx.copy_sync(hO.data(), dO.data, dO.nbytes());
            double max_err = 0.0;
            const int errs = verify_cpu(hQ, hK, hV, hG, hO, seq_q, Hq, Hkv, sp, kv_stride, 0, true, max_err);
            std::printf("  [Check] l0_ctrl_sp%d errs=%d max_err=%.4e\n", sp, errs, max_err);
            check_true(errs == 0, "splitk L0 d_start_pos replay 0 errors");
        }
    }

    // 16K single-layer microbench (seq=4, Hq=32, Hkv=2, start_pos=16384, kv_stride=16400)
    {
        arena.reset();
        constexpr int seq_q = 4, Hq = 32, Hkv = 2, start_pos = 16384, kv_stride = 16400;
        std::vector<bf16> hQ(seq_q * Hq * D, bf16(0.05f));
        std::vector<bf16> hG(hQ.size(), bf16(0.25f));
        std::vector<bf16> hK(static_cast<size_t>(Hkv) * kv_stride * D, bf16(0.02f));
        std::vector<bf16> hV(hK.size(), bf16(0.03f));
        auto dQ = TensorView::make_2d(arena.allocate(hQ.size() * 2, 256), seq_q, Hq * D, DType::BF16);
        auto dG = TensorView::make_2d(arena.allocate(hG.size() * 2, 256), seq_q, Hq * D, DType::BF16);
        auto dK = TensorView::make_3d(arena.allocate(hK.size() * 2, 256), Hkv, kv_stride, D, DType::BF16);
        auto dV = TensorView::make_3d(arena.allocate(hV.size() * 2, 256), Hkv, kv_stride, D, DType::BF16);
        auto dO = TensorView::make_2d(arena.allocate(hQ.size() * 2, 256), seq_q, Hq * D, DType::BF16);
        ctx.copy_sync(dQ.data, hQ.data(), dQ.nbytes());
        ctx.copy_sync(dG.data, hG.data(), dG.nbytes());
        ctx.copy_sync(dK.data, hK.data(), dK.nbytes());
        ctx.copy_sync(dV.data, hV.data(), dV.nbytes());
        for (int w = 0; w < 5; ++w) {
            sdpa_gqa_splitk_bf16(ctx, dQ, dK, dV, dO, Hq, Hkv, seq_q, start_pos, kv_stride, 0.0f, 0, &dG);
        }
        ctx.sync_compute();
        const int iters = 20;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            sdpa_gqa_splitk_bf16(ctx, dQ, dK, dV, dO, Hq, Hkv, seq_q, start_pos, kv_stride, 0.0f, 0, &dG);
        }
        ctx.sync_compute();
        const auto t1 = std::chrono::steady_clock::now();
        const double avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        const double kv_mb = static_cast<double>(2ULL * Hkv * (start_pos + seq_q) * D * 2ULL) / (1024.0 * 1024.0);
        std::printf("  [Bench] seq=4 pos=16384 (%.2f MB KV): %.4f ms/layer (%.1f GB/s eff)\n",
                    kv_mb, avg_ms, (kv_mb / 1024.0) / (avg_ms * 1e-3));
    }
    std::printf("  [PASS] Test A2b (ESIMD XMX Split-K GQA FlashDecoding: 0 errors)\n");
}

// --- Test A3: bf16 RMSNorm / FusedAddRMSNorm / RoPE / GEMV ---
void test_a3_bf16_domain1(Context& ctx) {
    std::printf("[Test A3] bf16 RMSNorm, FusedAddRMSNorm, RoPE (full + partial), GEMV (rows=1,2,4 + odd)...\n");
    DeviceArena arena(ctx, 64 * 1024 * 1024);

    // 1. RMSNorm & FusedAddRMSNorm (aligned 32x2560 + odd 13x333)
    for (auto [rows, cols] : std::vector<std::pair<int, int>>{{32, 2560}, {13, 333}}) {
        arena.reset();
        std::vector<bf16> hx(rows * cols), hr(rows * cols), hw(cols), hy(rows * cols), ho(rows * cols);
        fill_bf16(hx, 501); fill_bf16(hr, 502); fill_bf16(hw, 503);
        auto dx = TensorView::make_2d(arena.allocate(hx.size() * 2), rows, cols, DType::BF16);
        auto dr = TensorView::make_2d(arena.allocate(hr.size() * 2), rows, cols, DType::BF16);
        auto dw = TensorView::make_1d(arena.allocate(hw.size() * 2), cols, DType::BF16);
        auto dy = TensorView::make_2d(arena.allocate(hy.size() * 2), rows, cols, DType::BF16);
        auto dout = TensorView::make_2d(arena.allocate(ho.size() * 2), rows, cols, DType::BF16);
        ctx.copy_sync(dx.data, hx.data(), dx.nbytes());
        ctx.copy_sync(dr.data, hr.data(), dr.nbytes());
        ctx.copy_sync(dw.data, hw.data(), dw.nbytes());

        const float eps = 1e-6f;
        rmsnorm_bf16(ctx, dx, dw, dout, eps);
        ctx.sync_compute();
        ctx.copy_sync(ho.data(), dout.data, dout.nbytes());
        int errs = 0;
        for (int r = 0; r < rows; ++r) {
            double s = 0.0;
            for (int c = 0; c < cols; ++c) { double v = static_cast<float>(hx[r * cols + c]); s += v * v; }
            double inv = 1.0 / std::sqrt(s / cols + eps);
            for (int c = 0; c < cols; ++c) {
                float ref = static_cast<float>(bf16(static_cast<float>(static_cast<float>(hx[r * cols + c]) * inv * static_cast<float>(hw[c]))));
                float got = static_cast<float>(ho[r * cols + c]);
                if (std::abs(got - ref) > 2e-2f + 2e-2f * std::abs(ref)) ++errs;
            }
        }
        check_true(errs == 0, "rmsnorm_bf16 0 errors");

        // FusedAddRMSNorm via GraphBuilder (auto-fuse ResidualAddBF16 + RmsNormBF16!)
        DeviceArena work(ctx, 8 * 1024 * 1024);
        GraphBuilder gb(ctx, work);
        auto tx = gb.bind_external(dx), tr = gb.bind_external(dr), tw = gb.bind_external(dw);
        auto ty = gb.bind_external(dy), to = gb.bind_external(dout);
        gb.residual_add_bf16(tx, tr, ty);
        gb.rmsnorm_bf16(ty, tw, eps, to);
        ExecutableGraph g = gb.compile(true);
        check_true(g.stats().lowered_kernels == 1 && g.stats().fused_domain1_ops == 1,
                   "bf16 Add+RMSNorm auto-fused into 1 kernel");
        g.replay(true);
        ctx.copy_sync(hy.data(), dy.data, dy.nbytes());
        ctx.copy_sync(ho.data(), dout.data, dout.nbytes());
        for (int r = 0; r < rows; ++r) {
            double s = 0.0;
            for (int c = 0; c < cols; ++c) {
                double sum = static_cast<double>(static_cast<float>(hx[r * cols + c])) +
                             static_cast<double>(static_cast<float>(hr[r * cols + c]));
                if (std::abs(static_cast<float>(hy[r * cols + c]) - static_cast<float>(bf16(static_cast<float>(sum)))) > 2e-2f) ++errs;
                s += sum * sum;
            }
            double inv = 1.0 / std::sqrt(s / cols + eps);
            for (int c = 0; c < cols; ++c) {
                double sum = static_cast<double>(static_cast<float>(hy[r * cols + c]));
                float ref = static_cast<float>(bf16(static_cast<float>(sum * inv * static_cast<float>(hw[c]))));
                float got = static_cast<float>(ho[r * cols + c]);
                if (std::abs(got - ref) > 2e-2f + 2e-2f * std::abs(ref)) ++errs;
            }
        }
        check_true(errs == 0, "fused_add_rmsnorm_bf16 0 errors");
    }

    // 2. RoPE (Full rotary D=128 + Qwen4Exp Partial rotary D=256 rot=64)
    struct RopeCfg { int seq, hq, hkv, dim, rot, start_pos; };
    for (const auto& rc : std::vector<RopeCfg>{{17, 8, 2, 128, 128, 13}, {9, 24, 2, 256, 64, 1024}}) {
        arena.reset();
        std::vector<bf16> hq(rc.seq * rc.hq * rc.dim), hk(rc.seq * rc.hkv * rc.dim);
        fill_bf16(hq, 601 + rc.dim); fill_bf16(hk, 602 + rc.rot);
        std::vector<bf16> hq_ref = hq, hk_ref = hk;

        auto dq = TensorView::make_2d(arena.allocate(hq.size() * 2), rc.seq, rc.hq * rc.dim, DType::BF16);
        auto dk = TensorView::make_2d(arena.allocate(hk.size() * 2), rc.seq, rc.hkv * rc.dim, DType::BF16);
        ctx.copy_sync(dq.data, hq.data(), dq.nbytes());
        ctx.copy_sync(dk.data, hk.data(), dk.nbytes());

        const float theta = 1000000.0f;
        rope_bf16(ctx, dq, &dk, rc.hq, rc.hkv, rc.dim, rc.rot, rc.start_pos, theta);
        ctx.sync_compute();
        ctx.copy_sync(hq.data(), dq.data, dq.nbytes());
        ctx.copy_sync(hk.data(), dk.data, dk.nbytes());

        auto ref_rope = [&](std::vector<bf16>& arr, int nh) {
            const int half = rc.rot / 2;
            for (int s = 0; s < rc.seq; ++s) {
                const double pos = static_cast<double>(rc.start_pos + s);
                for (int h = 0; h < nh; ++h) {
                    bf16* p = arr.data() + (static_cast<size_t>(s) * nh + h) * rc.dim;
                    for (int d = 0; d < half; ++d) {
                        const double angle = pos / std::pow(static_cast<double>(theta), (2.0 * d) / rc.rot);
                        const double c = std::cos(angle), sn = std::sin(angle);
                        const double x0 = static_cast<float>(p[d]), x1 = static_cast<float>(p[d + half]);
                        p[d] = bf16(static_cast<float>(x0 * c - x1 * sn));
                        p[d + half] = bf16(static_cast<float>(x1 * c + x0 * sn));
                    }
                }
            }
        };
        ref_rope(hq_ref, rc.hq);
        ref_rope(hk_ref, rc.hkv);
        int errs = 0;
        for (size_t i = 0; i < hq.size(); ++i)
            if (std::abs(static_cast<float>(hq[i]) - static_cast<float>(hq_ref[i])) > 2e-2f) ++errs;
        for (size_t i = 0; i < hk.size(); ++i)
            if (std::abs(static_cast<float>(hk[i]) - static_cast<float>(hk_ref[i])) > 2e-2f) ++errs;
        check_true(errs == 0, "rope_bf16 0 errors");
    }

    // 3. bf16 GEMV (aligned rows=1,4 + odd rows=3)
    for (auto [rows, M, K] : std::vector<std::tuple<int, int, int>>{{1, 2560, 1024}, {4, 1024, 2560}, {3, 137, 211}}) {
        arena.reset();
        std::vector<bf16> hW(M * K), hX(rows * K), hY(rows * M);
        fill_bf16(hW, 701 + M); fill_bf16(hX, 702 + rows);
        auto dW = TensorView::make_2d(arena.allocate(hW.size() * 2), M, K, DType::BF16);
        auto dX = (rows == 1) ? TensorView::make_1d(arena.allocate(hX.size() * 2), K, DType::BF16)
                              : TensorView::make_2d(arena.allocate(hX.size() * 2), rows, K, DType::BF16);
        auto dY = (rows == 1) ? TensorView::make_1d(arena.allocate(hY.size() * 2), M, DType::BF16)
                              : TensorView::make_2d(arena.allocate(hY.size() * 2), rows, M, DType::BF16);
        ctx.copy_sync(dW.data, hW.data(), dW.nbytes());
        ctx.copy_sync(dX.data, hX.data(), dX.nbytes());
        gemv_bf16(ctx, dW, dX, dY);
        ctx.sync_compute();
        ctx.copy_sync(hY.data(), dY.data, dY.nbytes());
        int errs = 0;
        for (int r = 0; r < rows; ++r) {
            for (int m = 0; m < M; ++m) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(static_cast<float>(hX[r * K + k])) *
                           static_cast<double>(static_cast<float>(hW[m * K + k]));
                }
                float ref = static_cast<float>(bf16(static_cast<float>(acc)));
                float got = static_cast<float>(hY[r * M + m]);
                if (!(std::abs(got - ref) <= 2e-2f + 2e-2f * std::abs(ref))) ++errs;
            }
        }
        check_true(errs == 0, "gemv_bf16 0 errors");
    }
    std::printf("  [PASS] Test A3 (bf16 RMSNorm/FusedAddRMSNorm/RoPE/GEMV aligned + odd: 0 errors)\n");
}

// --- Test A4: INT4 / NF4 Weight-Only GEMV & ESIMD XMX GEMM ---
void test_a4_int4_nf4(Context& ctx) {
    std::printf("[Test A4] INT4 / NF4 weight-only GEMV & ESIMD XMX dpasw GEMM (aligned + odd)...\n");
    DeviceArena arena(ctx, 64 * 1024 * 1024);

    auto dequant_ref = [](QuantKind kind, const std::vector<uint8_t>& packed,
                          const std::vector<float>& scales, int N, int K, int gs) {
        std::vector<float> out(static_cast<size_t>(N) * K);
        const int half_k = K / 2;
        const int ng = (K + gs - 1) / gs;
        for (int n = 0; n < N; ++n) {
            for (int b = 0; b < half_k; ++b) {
                const uint8_t byte_v = packed[static_cast<size_t>(n) * half_k + b];
                const int k0 = b * 2, k1 = k0 + 1;
                const uint32_t c0 = (byte_v >> 4) & 0xFu;
                const uint32_t c1 = byte_v & 0xFu;
                const float s0 = scales[static_cast<size_t>(n) * ng + k0 / gs];
                const float s1 = scales[static_cast<size_t>(n) * ng + k1 / gs];
                if (kind == QuantKind::NF4) {
                    out[static_cast<size_t>(n) * K + k0] = static_cast<float>(bf16(kDefaultNf4QuantMap[c0] * s0));
                    out[static_cast<size_t>(n) * K + k1] = static_cast<float>(bf16(kDefaultNf4QuantMap[c1] * s1));
                } else {
                    // Compare against exact FP32 dequantization (q - 8) * scale; ESIMD INT4Sym GEMV
                    // accumulates in FP32 without intermediate BF16 weight rounding.
                    out[static_cast<size_t>(n) * K + k0] = static_cast<float>(static_cast<int>(c0) - 8) * s0;
                    out[static_cast<size_t>(n) * K + k1] = static_cast<float>(static_cast<int>(c1) - 8) * s1;
                }
            }
        }
        return out;
    };

    for (QuantKind kind : {QuantKind::NF4, QuantKind::INT4Sym}) {
        // GEMV (rows=1 & rows=4, aligned + odd N)
        for (auto [rows, N, K, gs] : std::vector<std::tuple<int, int, int, int>>{
                 {1, 512, 1024, 64}, {4, 137, 192, 64}, {1, 129, 130, 32},
                 {2, 129, 192, 64}, {3, 137, 192, 64}}) {
            arena.reset();
            std::vector<float> hWf(N * K);
            fill_f32(hWf, 801 + N);
            std::vector<uint8_t> hWp;
            std::vector<float> hSc;
            if (kind == QuantKind::NF4) quantize_nf4_host(hWf.data(), N, K, gs, hWp, hSc);
            else quantize_int4_sym_host(hWf.data(), N, K, gs, hWp, hSc);
            std::vector<float> hWdq = dequant_ref(kind, hWp, hSc, N, K, gs);

            std::vector<bf16> hX(rows * K), hY(rows * N);
            fill_bf16(hX, 802 + rows);
            auto dWp = TensorView::make_2d(arena.allocate(hWp.size()), N, K / 2, DType::U8);
            auto dSc = TensorView::make_2d(arena.allocate(hSc.size() * 4), N, (K + gs - 1) / gs, DType::F32);
            auto dX = (rows == 1) ? TensorView::make_1d(arena.allocate(hX.size() * 2), K, DType::BF16)
                                  : TensorView::make_2d(arena.allocate(hX.size() * 2), rows, K, DType::BF16);
            auto dY = (rows == 1) ? TensorView::make_1d(arena.allocate(hY.size() * 2), N, DType::BF16)
                                  : TensorView::make_2d(arena.allocate(hY.size() * 2), rows, N, DType::BF16);
            ctx.copy_sync(dWp.data, hWp.data(), dWp.nbytes());
            ctx.copy_sync(dSc.data, hSc.data(), dSc.nbytes());
            ctx.copy_sync(dX.data, hX.data(), dX.nbytes());

            if (kind == QuantKind::NF4) gemv_nf4_bf16(ctx, dWp, dSc, dX, dY, gs);
            else gemv_int4_bf16(ctx, dWp, dSc, dX, dY, gs);
            ctx.sync_compute();
            ctx.copy_sync(hY.data(), dY.data, dY.nbytes());

            int errs = 0;
            for (int r = 0; r < rows; ++r) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k)
                        acc += static_cast<double>(static_cast<float>(hX[r * K + k])) * hWdq[n * K + k];
                    float ref = static_cast<float>(bf16(static_cast<float>(acc)));
                    float got = static_cast<float>(hY[r * N + n]);
                    if (!(std::abs(got - ref) <= 2e-2f + 2e-2f * std::abs(ref))) ++errs;
                }
            }
            check_true(errs == 0, "4-bit GEMV 0 errors");
        }

        // ESIMD XMX dpasw GEMM (aligned 128x256x256 + odd 73x139x192)
        for (auto [M, N, K, gs] : std::vector<std::tuple<int, int, int, int>>{
                 {128, 256, 256, 64}, {73, 139, 192, 64}, {67, 131, 140, 32}}) {
            arena.reset();
            std::vector<float> hWf(N * K);
            fill_f32(hWf, 901 + M + N);
            std::vector<uint8_t> hWp;
            std::vector<float> hSc;
            if (kind == QuantKind::NF4) quantize_nf4_host(hWf.data(), N, K, gs, hWp, hSc);
            else quantize_int4_sym_host(hWf.data(), N, K, gs, hWp, hSc);
            std::vector<float> hWdq = dequant_ref(kind, hWp, hSc, N, K, gs);

            std::vector<bf16> hA(M * K), hC(M * N);
            fill_bf16(hA, 902 + K);
            auto dA = TensorView::make_2d(arena.allocate(hA.size() * 2), M, K, DType::BF16);
            auto dWp = TensorView::make_2d(arena.allocate(hWp.size()), N, K / 2, DType::U8);
            auto dSc = TensorView::make_2d(arena.allocate(hSc.size() * 4), N, (K + gs - 1) / gs, DType::F32);
            auto dC = TensorView::make_2d(arena.allocate(hC.size() * 2), M, N, DType::BF16);
            ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
            ctx.copy_sync(dWp.data, hWp.data(), dWp.nbytes());
            ctx.copy_sync(dSc.data, hSc.data(), dSc.nbytes());

            // Test via GraphBuilder (verifies L0 native ABI!)
            DeviceArena work(ctx, 4 * 1024 * 1024);
            GraphBuilder gb(ctx, work);
            auto tA = gb.bind_external(dA), tW = gb.bind_external(dWp), tS = gb.bind_external(dSc), tC = gb.bind_external(dC);
            if (kind == QuantKind::NF4) gb.gemm_nf4_bf16(tA, tW, tS, gs, {}, tC);
            else gb.gemm_int4_bf16(tA, tW, tS, gs, tC);
            ExecutableGraph g = gb.compile(true);
            g.replay(true);
            ctx.copy_sync(hC.data(), dC.data, dC.nbytes());

            int errs = 0;
            for (int r = 0; r < M; ++r) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k)
                        acc += static_cast<double>(static_cast<float>(hA[r * K + k])) * hWdq[n * K + k];
                    float ref = static_cast<float>(bf16(static_cast<float>(acc)));
                    float got = static_cast<float>(hC[r * N + n]);
                    if (!(std::abs(got - ref) <= 3e-2f + 3e-2f * std::abs(ref))) ++errs;
                }
            }
            check_true(errs == 0, "4-bit ESIMD XMX GEMM 0 errors");
        }
    }

    // A3: misaligned base pointers must bypass Gemm4BitFastEsimdKernel (overaligned<64>/<16>
    // loads are UB there) and take the generic dpasw fallback for eager and L0 paths.
    for (QuantKind kind : {QuantKind::NF4, QuantKind::INT4Sym}) {
        const int M = 64, N = 64, K = 128, gs = 64;
        arena.reset();
        std::vector<float> hWf(N * K);
        fill_f32(hWf, 1101 + M);
        std::vector<uint8_t> hWp;
        std::vector<float> hSc;
        if (kind == QuantKind::NF4) quantize_nf4_host(hWf.data(), N, K, gs, hWp, hSc);
        else quantize_int4_sym_host(hWf.data(), N, K, gs, hWp, hSc);
        std::vector<float> hWdq = dequant_ref(kind, hWp, hSc, N, K, gs);
        std::vector<bf16> hA(M * K), hCe(M * N), hCg(M * N);
        fill_bf16(hA, 1102 + N);

        // +4B offsets: still 4B-aligned for the generic kernel's scalar/uint32 loads,
        // but neither 64B-aligned (A) nor 16B-aligned (W_packed).
        uint8_t* raw_a = static_cast<uint8_t*>(arena.allocate(hA.size() * 2 + 64, 256));
        uint8_t* raw_w = static_cast<uint8_t*>(arena.allocate(hWp.size() + 64, 256));
        auto dA = TensorView::make_2d(raw_a + 4, M, K, DType::BF16);
        auto dWp = TensorView::make_2d(raw_w + 4, N, K / 2, DType::U8);
        auto dSc = TensorView::make_2d(arena.allocate(hSc.size() * 4, 256), N, (K + gs - 1) / gs, DType::F32);
        auto dCe = TensorView::make_2d(arena.allocate(hCe.size() * 2, 256), M, N, DType::BF16);
        auto dCg = TensorView::make_2d(arena.allocate(hCg.size() * 2, 256), M, N, DType::BF16);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dWp.data, hWp.data(), dWp.nbytes());
        ctx.copy_sync(dSc.data, hSc.data(), dSc.nbytes());

        if (kind == QuantKind::NF4) gemm_nf4_bf16(ctx, dA, dWp, dSc, dCe, gs);
        else gemm_int4_bf16(ctx, dA, dWp, dSc, dCe, gs);
        ctx.sync_compute();
        ctx.copy_sync(hCe.data(), dCe.data, dCe.nbytes());

        DeviceArena work(ctx, 4 * 1024 * 1024);
        GraphBuilder gb(ctx, work);
        auto tA = gb.bind_external(dA), tW = gb.bind_external(dWp), tS = gb.bind_external(dSc), tC = gb.bind_external(dCg);
        if (kind == QuantKind::NF4) gb.gemm_nf4_bf16(tA, tW, tS, gs, {}, tC);
        else gb.gemm_int4_bf16(tA, tW, tS, gs, tC);
        ExecutableGraph g = gb.compile(true);
        g.replay(true);
        ctx.copy_sync(hCg.data(), dCg.data, dCg.nbytes());

        int errs = 0;
        for (int r = 0; r < M; ++r) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k)
                    acc += static_cast<double>(static_cast<float>(hA[r * K + k])) * hWdq[n * K + k];
                float ref = static_cast<float>(bf16(static_cast<float>(acc)));
                const float tol = 3e-2f + 3e-2f * std::abs(ref);
                if (!(std::abs(static_cast<float>(hCe[r * N + n]) - ref) <= tol)) ++errs;
                if (!(std::abs(static_cast<float>(hCg[r * N + n]) - ref) <= tol)) ++errs;
            }
        }
        check_true(errs == 0, "A3: misaligned A/W inputs take generic GEMM fallback (eager + L0)");
    }

    // A4: rows == 3 dispatch for the INT4Sym GEMV L0 fallback (K % 256 != 0 forces the
    // generic Gemv4BitKernel path instead of the ESIMD kernels).
    {
        const int rows = 3, N = 137, K = 192, gs = 64;
        arena.reset();
        std::vector<float> hWf(N * K);
        fill_f32(hWf, 1201 + N);
        std::vector<uint8_t> hWp;
        std::vector<float> hSc;
        quantize_int4_sym_host(hWf.data(), N, K, gs, hWp, hSc);
        std::vector<float> hWdq = dequant_ref(QuantKind::INT4Sym, hWp, hSc, N, K, gs);
        std::vector<bf16> hX(rows * K), hY(rows * N);
        fill_bf16(hX, 1202 + rows);
        auto dWp = TensorView::make_2d(arena.allocate(hWp.size(), 256), N, K / 2, DType::U8);
        auto dSc = TensorView::make_2d(arena.allocate(hSc.size() * 4, 256), N, (K + gs - 1) / gs, DType::F32);
        auto dX = TensorView::make_2d(arena.allocate(hX.size() * 2, 256), rows, K, DType::BF16);
        auto dY = TensorView::make_2d(arena.allocate(hY.size() * 2, 256), rows, N, DType::BF16);
        ctx.copy_sync(dWp.data, hWp.data(), dWp.nbytes());
        ctx.copy_sync(dSc.data, hSc.data(), dSc.nbytes());
        ctx.copy_sync(dX.data, hX.data(), dX.nbytes());

        DeviceArena work(ctx, 4 * 1024 * 1024);
        GraphBuilder gb(ctx, work);
        auto tW = gb.bind_external(dWp), tS = gb.bind_external(dSc), tX = gb.bind_external(dX), tY = gb.bind_external(dY);
        gb.gemv_int4_bf16(tW, tS, tX, gs, tY);
        ExecutableGraph g = gb.compile(true);
        g.replay(true);
        ctx.copy_sync(hY.data(), dY.data, dY.nbytes());

        int errs = 0;
        for (int r = 0; r < rows; ++r) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k)
                    acc += static_cast<double>(static_cast<float>(hX[r * K + k])) * hWdq[n * K + k];
                float ref = static_cast<float>(bf16(static_cast<float>(acc)));
                if (!(std::abs(static_cast<float>(hY[r * N + n]) - ref) <= 2e-2f + 2e-2f * std::abs(ref))) ++errs;
            }
        }
        check_true(errs == 0, "A4: INT4Sym L0 GEMV rows==3 dispatch 0 errors");
    }

    // BK=256 Dual 16x256, SplitK=4 (AILA_I4_16X256_SK=4 default), and Phase 3 fused PostNorm/RmsNorm L0.
    {
        const int M = 4, N = 128, K = 4096, gs = 64;
        arena.reset();
        std::vector<float> hW0f(N * K), hW1f(N * K);
        fill_f32(hW0f, 1301);
        fill_f32(hW1f, 1302);
        std::vector<uint8_t> hWp0, hWp1;
        std::vector<float> hSc0, hSc1;
        quantize_int4_sym_host(hW0f.data(), N, K, gs, hWp0, hSc0);
        quantize_int4_sym_host(hW1f.data(), N, K, gs, hWp1, hSc1);
        std::vector<float> hW0dq = dequant_ref(QuantKind::INT4Sym, hWp0, hSc0, N, K, gs);
        std::vector<float> hW1dq = dequant_ref(QuantKind::INT4Sym, hWp1, hSc1, N, K, gs);
        std::vector<bf16> hA(M * K), hC0(M * N), hC1(M * N), hCs(M * N);
        fill_bf16(hA, 1303);

        auto dWp0 = TensorView::make_2d(arena.allocate(hWp0.size(), 256), N, K / 2, DType::U8);
        auto dWp1 = TensorView::make_2d(arena.allocate(hWp1.size(), 256), N, K / 2, DType::U8);
        auto dSc0 = TensorView::make_2d(arena.allocate(hSc0.size() * 4, 256), N, K / gs, DType::F32);
        auto dSc1 = TensorView::make_2d(arena.allocate(hSc1.size() * 4, 256), N, K / gs, DType::F32);
        auto dA = TensorView::make_2d(arena.allocate(hA.size() * 2, 256), M, K, DType::BF16);
        auto dC0 = TensorView::make_2d(arena.allocate(hC0.size() * 2, 256), M, N, DType::BF16);
        auto dC1 = TensorView::make_2d(arena.allocate(hC1.size() * 2, 256), M, N, DType::BF16);
        auto dCs = TensorView::make_2d(arena.allocate(hCs.size() * 2, 256), M, N, DType::BF16);
        const size_t sk_bytes = static_cast<size_t>(4) * M * N * sizeof(float);
        auto* dPart = static_cast<float*>(arena.allocate(sk_bytes, 256));

        ctx.copy_sync(dWp0.data, hWp0.data(), dWp0.nbytes());
        ctx.copy_sync(dWp1.data, hWp1.data(), dWp1.nbytes());
        ctx.copy_sync(dSc0.data, hSc0.data(), dSc0.nbytes());
        ctx.copy_sync(dSc1.data, hSc1.data(), dSc1.nbytes());
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());

        std::vector<bf16> hHid(M * N), hPw(N), hNw(N), hHidOut(M * N), hNrmOut(M * N);
        fill_bf16(hHid, 1304);
        fill_bf16(hPw, 1305);
        fill_bf16(hNw, 1306);
        auto* dHid = static_cast<bf16*>(arena.allocate(hHid.size() * 2, 256));
        auto* dPw = static_cast<bf16*>(arena.allocate(hPw.size() * 2, 256));
        auto* dNw = static_cast<bf16*>(arena.allocate(hNw.size() * 2, 256));
        auto* dNrm = static_cast<bf16*>(arena.allocate(hNrmOut.size() * 2, 256));
        ctx.copy_sync(dHid, hHid.data(), hHid.size() * 2);
        ctx.copy_sync(dPw, hPw.data(), hPw.size() * 2);
        ctx.copy_sync(dNw, hNw.data(), hNw.size() * 2);

        ze_command_list_desc_t cl_desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx.compute_ordinal(), 0};
        ze_command_list_handle_t cl = nullptr;
        ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cl_desc, &cl), "cl create b256");
        bool ok_dual = aurex::detail::append_gemm_int4_dual_16x256_l0(ctx, cl, dWp0, dSc0, dC0, dWp1, dSc1, dC1, dA, gs);
        bool ok_sk = aurex::detail::append_gemm_int4_16x128_splitk_l0(ctx, cl, dWp0, dSc0, dA, dCs, dPart, sk_bytes, gs);
        ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "b256 barrier");
        constexpr float eps = 1e-5f;
        bool ok_p3 = aurex::detail::append_gemm_int4_16x256_splitk_post_norm_rms_l0(
            ctx, cl, dWp0, dSc0, dA, dHid, dPw, dNw, dNrm, eps, eps, dPart, sk_bytes, gs);
        check_true(ok_dual && ok_sk && ok_p3, "BK=256 dual / SplitK / Phase 3 L0 append succeeded");
        ze_check(zeCommandListClose(cl), "cl close b256");
        ctx.execute_command_list(cl, true);
        ze_check(zeCommandListDestroy(cl), "cl destroy b256");

        ctx.copy_sync(hC0.data(), dC0.data, dC0.nbytes());
        ctx.copy_sync(hC1.data(), dC1.data, dC1.nbytes());
        ctx.copy_sync(hCs.data(), dCs.data, dCs.nbytes());
        ctx.copy_sync(hHidOut.data(), dHid, hHidOut.size() * 2);
        ctx.copy_sync(hNrmOut.data(), dNrm, hNrmOut.size() * 2);

        int errs_dual = 0, errs_sk = 0, errs_p3 = 0;
        for (int m = 0; m < M; ++m) {
            std::vector<float> proj(N, 0.0f);
            double sum_p = 0.0;
            for (int n = 0; n < N; ++n) {
                double a0 = 0.0, a1 = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double ax = static_cast<double>(static_cast<float>(hA[m * K + k]));
                    a0 += ax * hW0dq[n * K + k];
                    a1 += ax * hW1dq[n * K + k];
                }
                const float r0 = static_cast<float>(a0);
                const float r1 = static_cast<float>(a1);
                proj[n] = r0;
                sum_p += static_cast<double>(r0) * r0;
                const float tol0 = 5e-2f + 2.5e-2f * std::abs(r0);
                const float tol1 = 5e-2f + 2.5e-2f * std::abs(r1);
                if (!(std::abs(static_cast<float>(hC0[m * N + n]) - r0) <= tol0)) ++errs_dual;
                if (!(std::abs(static_cast<float>(hC1[m * N + n]) - r1) <= tol1)) ++errs_dual;
                if (!(std::abs(static_cast<float>(hCs[m * N + n]) - r0) <= tol0)) ++errs_sk;
            }
            const float inv_post = 1.0f / std::sqrt(static_cast<float>(sum_p / N) + eps);
            std::vector<float> hnew(N, 0.0f);
            double sum_h = 0.0;
            for (int n = 0; n < N; ++n) {
                const float res = static_cast<float>(hHid[m * N + n]) +
                                  proj[n] * inv_post * static_cast<float>(hPw[n]);
                hnew[n] = res;
                sum_h += static_cast<double>(res) * res;
                if (!(std::abs(static_cast<float>(hHidOut[m * N + n]) - res) <= 5e-2f + 2.5e-2f * std::abs(res))) ++errs_p3;
            }
            const float inv_next = 1.0f / std::sqrt(static_cast<float>(sum_h / N) + eps);
            for (int n = 0; n < N; ++n) {
                const float nr = hnew[n] * inv_next * static_cast<float>(hNw[n]);
                if (!(std::abs(static_cast<float>(hNrmOut[m * N + n]) - nr) <= 5e-2f + 2.5e-2f * std::abs(nr))) ++errs_p3;
            }
        }
        check_true(errs_dual == 0, "BK=256 Dual 16x256 L0 0 errors");
        check_true(errs_sk == 0, "BK=256 SplitK=4 L0 0 errors");
        check_true(errs_p3 == 0, "BK=256 SplitK Phase 3 PostNorm+RmsNorm L0 0 errors");
    }

    // Native oneDNN s4 format_tag::ba (s4_ba=true) roundtrip: GEMV, GEMM (16x128), and BK=256 SplitK + Phase 3.
    {
        const int M = 4, N = 128, K = 4096, gs = 64;
        arena.reset();
        std::vector<float> hWf(N * K);
        fill_f32(hWf, 1401);
        std::vector<uint8_t> hWp;
        std::vector<float> hSc;
        quantize_int4_sym_host(hWf.data(), N, K, gs, hWp, hSc);
        std::vector<float> hWdq = dequant_ref(QuantKind::INT4Sym, hWp, hSc, N, K, gs);
        std::vector<uint8_t> hWp_ba(hWp.size());
        for (size_t i = 0; i < hWp.size(); ++i) {
            const uint8_t even_q = static_cast<uint8_t>((hWp[i] >> 4) & 0xFu);
            const uint8_t odd_q = static_cast<uint8_t>(hWp[i] & 0xFu);
            hWp_ba[i] = static_cast<uint8_t>((even_q ^ 0x8u) | ((odd_q ^ 0x8u) << 4));
        }
        std::vector<bf16> hA(M * K), hY_gemv(N), hC_gemm(M * N), hC_sk(M * N);
        fill_bf16(hA, 1402);

        auto dWp = TensorView::make_2d(arena.allocate(hWp_ba.size(), 256), N, K / 2, DType::U8);
        auto dSc = TensorView::make_2d(arena.allocate(hSc.size() * 4, 256), N, K / gs, DType::F32);
        auto dX1 = TensorView::make_1d(arena.allocate(K * 2, 256), K, DType::BF16);
        auto dY1 = TensorView::make_1d(arena.allocate(N * 2, 256), N, DType::BF16);
        auto dA = TensorView::make_2d(arena.allocate(hA.size() * 2, 256), M, K, DType::BF16);
        auto dCg = TensorView::make_2d(arena.allocate(hC_gemm.size() * 2, 256), M, N, DType::BF16);
        auto dCs = TensorView::make_2d(arena.allocate(hC_sk.size() * 2, 256), M, N, DType::BF16);
        const size_t sk_bytes = static_cast<size_t>(4) * M * N * sizeof(float);
        auto* dPart = static_cast<float*>(arena.allocate(sk_bytes, 256));

        ctx.copy_sync(dWp.data, hWp_ba.data(), dWp.nbytes());
        ctx.copy_sync(dSc.data, hSc.data(), dSc.nbytes());
        ctx.copy_sync(dX1.data, hA.data(), K * 2);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());

        gemv_int4_bf16(ctx, dWp, dSc, dX1, dY1, gs, /*s4_ba=*/true);
        gemm_int4_bf16(ctx, dA, dWp, dSc, dCg, gs, /*s4_ba=*/true);
        ctx.sync_compute();

        ze_command_list_desc_t cl_desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx.compute_ordinal(), 0};
        ze_command_list_handle_t cl = nullptr;
        ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cl_desc, &cl), "cl create s4ba");
        bool ok_sk = l0::append_gemm_int4_16x128_splitk_l0(ctx, cl, dWp, dSc, dA, dCs, dPart, sk_bytes, gs, /*s4_ba=*/true);
        check_true(ok_sk, "s4_ba SplitK L0 append succeeded");
        ze_check(zeCommandListClose(cl), "cl close s4ba");
        ctx.execute_command_list(cl, true);
        ze_check(zeCommandListDestroy(cl), "cl destroy s4ba");

        ctx.copy_sync(hY_gemv.data(), dY1.data, dY1.nbytes());
        ctx.copy_sync(hC_gemm.data(), dCg.data, dCg.nbytes());
        ctx.copy_sync(hC_sk.data(), dCs.data, dCs.nbytes());

        int errs_s4 = 0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(static_cast<float>(hA[m * K + k])) * hWdq[n * K + k];
                }
                const float ref = static_cast<float>(acc);
                const float tol = 5e-2f + 2.5e-2f * std::abs(ref);
                if (m == 0 && !(std::abs(static_cast<float>(hY_gemv[n]) - ref) <= tol)) ++errs_s4;
                if (!(std::abs(static_cast<float>(hC_gemm[m * N + n]) - ref) <= tol)) ++errs_s4;
                if (!(std::abs(static_cast<float>(hC_sk[m * N + n]) - ref) <= tol)) ++errs_s4;
            }
        }
        check_true(errs_s4 == 0, "s4_ba GEMV + GEMM + BK=256 SplitK L0 0 errors");
    }


    // Verify PR #17 eager APIs: quantize_bf16_to_int4_sym_64 + gemv_int4_gate_up_swiglu_bf16 + gemm_int4_gate_up_swiglu_bf16
    {
        arena.reset();
        const int ff_dim = 128, N_gu = 2 * ff_dim, K = 256, M = 4, gs = 64;
        std::vector<bf16> hW_bf16(N_gu * K, bf16(0.5f));
        std::vector<bf16> hX(M * K, bf16(0.25f));
        auto dW_src = TensorView::make_2d(arena.allocate(hW_bf16.size() * 2, 256), N_gu, K, DType::BF16);
        auto dW_q = TensorView::make_2d(arena.allocate(N_gu * (K / 2), 256), N_gu, K / 2, DType::U8);
        auto dS_q = TensorView::make_2d(arena.allocate(N_gu * (K / gs) * 4, 256), N_gu, K / gs, DType::F32);
        auto dX1 = TensorView::make_1d(arena.allocate(K * 2, 256), K, DType::BF16);
        auto dY1 = TensorView::make_1d(arena.allocate(ff_dim * 2, 256), ff_dim, DType::BF16);
        auto dXm = TensorView::make_2d(arena.allocate(M * K * 2, 256), M, K, DType::BF16);
        auto dYm = TensorView::make_2d(arena.allocate(M * ff_dim * 2, 256), M, ff_dim, DType::BF16);

        ctx.copy_sync(dW_src.data, hW_bf16.data(), dW_src.nbytes());
        ctx.copy_sync(dX1.data, hX.data(), K * 2);
        ctx.copy_sync(dXm.data, hX.data(), dXm.nbytes());

        quantize_bf16_to_int4_sym_64(ctx, dW_src.ptr<bf16>(), dW_q.ptr<uint8_t>(),
                                     dS_q.data, DType::F32, N_gu, K);
        gemv_int4_gate_up_swiglu_bf16(ctx, dW_q, dS_q, dX1, dY1, gs);
        gemm_int4_gate_up_swiglu_bf16(ctx, dXm, dW_q, dS_q, dYm, gs);
        ctx.sync_compute();

        std::vector<bf16> hY1(ff_dim), hYm(M * ff_dim);
        ctx.copy_sync(hY1.data(), dY1.data, dY1.nbytes());
        ctx.copy_sync(hYm.data(), dYm.data, dYm.nbytes());
        // dot(0.25, 0.5) over K=256 -> 32.0; SiLU(32.0) * 32.0 ~= 1024.0
        const float y1 = static_cast<float>(hY1[0]);
        const float ym = static_cast<float>(hYm[0]);
        check_true(std::isfinite(y1) && std::isfinite(ym) &&
                       std::abs(y1 - 1024.0f) < 64.0f &&
                       std::abs(y1 - ym) < 16.0f,
                   "quantize_bf16_to_int4_sym_64 + gemv/gemm_int4_gate_up_swiglu_bf16 match");
    }
    // Verify native W4A8 (s8 x s4) ESIMD XMX Prefill GEMM family + per-row BF16->s8 quantization (eager + L0)
    {
        // 1. quantize_bf16_to_s8_per_row: exact CPU reference across all 5 kernel paths + edge cases + L0
        auto run_quant_case = [&](int M, int K, bool use_l0) {
            arena.reset();
            std::vector<bf16> hSrc(size_t(M) * K);
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < K; ++k) {
                    if (m == 0) {
                        hSrc[size_t(m) * K + k] = bf16(0.0f); // all-zero row
                    } else if (m == 1) {
                        hSrc[size_t(m) * K + k] = bf16(-0.0f); // negative-zero row
                    } else {
                        float v = std::sin(float((m * 131 + k * 17) % 1009) * 0.031f) * (0.25f + 2.5f * float(m % 7));
                        hSrc[size_t(m) * K + k] = bf16(v);
                    }
                }
            }
            auto dSrc = TensorView::make_2d(arena.allocate(hSrc.size() * 2, 256), M, K, DType::BF16);
            auto dDst = TensorView::make_2d(arena.allocate(hSrc.size(), 256), M, K, DType::I8);
            auto dSc  = TensorView::make_1d(arena.allocate(size_t(M) * 4, 256), M, DType::F32);
            ctx.copy_sync(dSrc.data, hSrc.data(), dSrc.nbytes());

            if (!use_l0) {
                quantize_bf16_to_s8_per_row(ctx, dSrc, dDst, dSc);
                ctx.sync_compute();
            } else {
                ze_command_list_desc_t cld{};
                cld.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
                cld.commandQueueGroupOrdinal = ctx.compute_ordinal();
                ze_command_list_handle_t cl = nullptr;
                ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cld, &cl), "w4a8_q_cl");
                std::string kname = l0::append_quantize_bf16_to_s8_per_row_l0(ctx, cl, dSrc, dDst, dSc);
                check_true(!kname.empty(), "append_quantize_bf16_to_s8_per_row_l0 returned key");
                ze_check(zeCommandListClose(cl), "w4a8_q_close");
                ze_check(zeCommandQueueExecuteCommandLists(ctx.ze_compute_queue(), 1, &cl, nullptr), "w4a8_q_exec");
                ze_check(zeCommandQueueSynchronize(ctx.ze_compute_queue(), UINT64_MAX), "w4a8_q_sync");
                zeCommandListDestroy(cl);
            }

            std::vector<int8_t> hDst(size_t(M) * K);
            std::vector<float> hSc(M);
            ctx.copy_sync(hDst.data(), dDst.data, dDst.nbytes());
            ctx.copy_sync(hSc.data(), dSc.data, dSc.nbytes());

            int errs = 0;
            for (int m = 0; m < M; ++m) {
                float rmax = 0.0f;
                for (int k = 0; k < K; ++k) {
                    float a = std::fabs(static_cast<float>(hSrc[size_t(m) * K + k]));
                    if (a > rmax) rmax = a;
                }
                float ref_sc = (rmax > 0.0f) ? (rmax / 127.0f) : 1.0f;
                float inv_sc = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
                if (std::fabs(hSc[m] - ref_sc) > std::max(1e-6f, ref_sc * 1e-5f)) ++errs;
                for (int k = 0; k < K; ++k) {
                    float x = static_cast<float>(hSrc[size_t(m) * K + k]);
                    float qf = std::nearbyint(x * inv_sc);
                    qf = std::max(-127.0f, std::min(127.0f, qf));
                    int8_t ref_q = static_cast<int8_t>(static_cast<int>(qf));
                    if (std::abs(int(hDst[size_t(m) * K + k]) - int(ref_q)) > 1) ++errs;
                }
            }
            check_true(errs == 0, "quantize_bf16_to_s8_per_row exact match");
        };

        for (int K : {64, 72, 1664, 6656, 14336, 26624}) {
            run_quant_case(4, K, false);
            run_quant_case(4, K, true);
        }

        // 2. gemm_w4a8_int4_bf16 + gemm_w4a8_int4_gate_up_swiglu_bf16 exact CPU reference
        auto run_w4a8_case = [&](int M, int N, int K, bool s4_ba, bool scale_bf16, bool fused_swiglu, bool use_l0) {
            arena.reset();
            const int Nw = fused_swiglu ? (2 * N) : N;
            const int ng = K / 64;
            std::vector<int8_t> hA(size_t(M) * K);
            std::vector<float> hAs(M);
            std::vector<uint8_t> hW(size_t(Nw) * (K / 2));
            std::vector<float> hWs_f32(size_t(Nw) * ng);
            std::vector<bf16> hWs_bf16(size_t(Nw) * ng);

            for (size_t i = 0; i < hA.size(); ++i)
                hA[i] = static_cast<int8_t>(((i * 37 + 13) % 255) - 127);
            for (int m = 0; m < M; ++m)
                hAs[m] = 0.008f + 0.0015f * float(m % 13);
            for (int n = 0; n < Nw; ++n) {
                for (int g = 0; g < ng; ++g) {
                    float s = 0.02f + 0.007f * float((n * 5 + g * 3) % 11);
                    if (scale_bf16) {
                        hWs_bf16[size_t(n) * ng + g] = bf16(s);
                        hWs_f32[size_t(n) * ng + g] = static_cast<float>(hWs_bf16[size_t(n) * ng + g]);
                    } else {
                        hWs_f32[size_t(n) * ng + g] = s;
                    }
                }
                for (int k = 0; k < K; k += 2) {
                    int q0 = ((n * 13 + k * 7 + 3) % 15) - 7;       // -7..7
                    int q1 = ((n * 17 + (k + 1) * 5 + 1) % 16) - 8; // -8..7
                    if (s4_ba) {
                        hW[size_t(n) * (K / 2) + k / 2] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
                    } else {
                        hW[size_t(n) * (K / 2) + k / 2] = static_cast<uint8_t>(((q0 + 8) << 4) | (q1 + 8));
                    }
                }
            }

            auto dA  = TensorView::make_2d(arena.allocate(hA.size(), 256), M, K, DType::I8);
            auto dAs = TensorView::make_1d(arena.allocate(size_t(M) * 4, 256), M, DType::F32);
            auto dW  = TensorView::make_2d(arena.allocate(hW.size(), 256), Nw, K / 2, DType::U8);
            auto dWs = scale_bf16
                ? TensorView::make_2d(arena.allocate(hWs_bf16.size() * 2, 256), Nw, ng, DType::BF16)
                : TensorView::make_2d(arena.allocate(hWs_f32.size() * 4, 256), Nw, ng, DType::F32);
            auto dC  = TensorView::make_2d(arena.allocate(size_t(M) * N * 2, 256), M, N, DType::BF16);

            ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
            ctx.copy_sync(dAs.data, hAs.data(), dAs.nbytes());
            ctx.copy_sync(dW.data, hW.data(), dW.nbytes());
            if (scale_bf16) ctx.copy_sync(dWs.data, hWs_bf16.data(), dWs.nbytes());
            else ctx.copy_sync(dWs.data, hWs_f32.data(), dWs.nbytes());

            if (!use_l0) {
                if (fused_swiglu) gemm_w4a8_int4_gate_up_swiglu_bf16(ctx, dA, dAs, dW, dWs, dC, 64, s4_ba);
                else gemm_w4a8_int4_bf16(ctx, dA, dAs, dW, dWs, dC, 64, s4_ba);
                ctx.sync_compute();
            } else {
                ze_command_list_desc_t cld{};
                cld.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
                cld.commandQueueGroupOrdinal = ctx.compute_ordinal();
                ze_command_list_handle_t cl = nullptr;
                ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cld, &cl), "w4a8_g_cl");
                std::string kname = fused_swiglu
                    ? l0::append_gemm_w4a8_int4_gate_up_swiglu_bf16_l0(ctx, cl, dA, dAs, dW, dWs, dC, 64, s4_ba)
                    : l0::append_gemm_w4a8_int4_bf16_l0(ctx, cl, dA, dAs, dW, dWs, dC, 64, s4_ba);
                check_true(!kname.empty(), "w4a8 L0 appender returned key");
                ze_check(zeCommandListClose(cl), "w4a8_g_close");
                ze_check(zeCommandQueueExecuteCommandLists(ctx.ze_compute_queue(), 1, &cl, nullptr), "w4a8_g_exec");
                ze_check(zeCommandQueueSynchronize(ctx.ze_compute_queue(), UINT64_MAX), "w4a8_g_sync");
                zeCommandListDestroy(cl);
            }

            std::vector<bf16> hC(size_t(M) * N);
            ctx.copy_sync(hC.data(), dC.data, dC.nbytes());

            auto dot_row = [&](int m, int wn) -> float {
                float sum = 0.0f;
                for (int g = 0; g < ng; ++g) {
                    int32_t acc = 0;
                    for (int kk = 0; kk < 64; ++kk) {
                        int k = g * 64 + kk;
                        uint8_t b = hW[size_t(wn) * (K / 2) + k / 2];
                        int8_t w = 0;
                        if (s4_ba) {
                            w = (k & 1) ? (static_cast<int8_t>(b) >> 4)
                                        : (static_cast<int8_t>(b << 4) >> 4);
                        } else {
                            w = static_cast<int8_t>(((k & 1) ? (b & 0xF) : (b >> 4)) - 8);
                        }
                        acc += int32_t(hA[size_t(m) * K + k]) * int32_t(w);
                    }
                    sum += static_cast<float>(acc) * hWs_f32[size_t(wn) * ng + g];
                }
                return sum * hAs[m];
            };

            int errs = 0;
            // Sample all elements for small/medium cases, stride check for large K=6656 case
            const int step_m = (M * N > 65536) ? 7 : 1;
            const int step_n = (M * N > 65536) ? 13 : 1;
            for (int m = 0; m < M; m += step_m) {
                for (int n = 0; n < N; n += step_n) {
                    float ref = 0.0f;
                    if (fused_swiglu) {
                        float g = dot_row(m, n);
                        float u = dot_row(m, N + n);
                        ref = (g / (1.0f + std::exp(-g))) * u;
                    } else {
                        ref = dot_row(m, n);
                    }
                    float got = static_cast<float>(hC[size_t(m) * N + n]);
                    float ref_bf = static_cast<float>(bf16(ref));
                    float tol = std::max(2e-2f, std::fabs(ref_bf) * 0.015f);
                    if (!std::isfinite(got) || std::fabs(got - ref_bf) > tol) {
                        if (errs < 3) {
                            std::printf("  [W4A8 MISMATCH] M=%d N=%d K=%d s4ba=%d bf16=%d sw=%d l0=%d (%d,%d) got=%f ref=%f\n",
                                        M, N, K, int(s4_ba), int(scale_bf16), int(fused_swiglu), int(use_l0), m, n, got, ref_bf);
                        }
                        ++errs;
                    }
                }
            }
            check_true(errs == 0, "W4A8 GEMM/SwiGLU CPU reference 0 errors");
        };

        // Low-M (16x64): M=1, M=17 odd, M=32 DFlash-2 conv_p (K=6656, N=1664)
        for (bool s4_ba : {false, true}) {
            for (bool bf16_sc : {false, true}) {
                run_w4a8_case(17, 77, 192, s4_ba, bf16_sc, false, false);
                run_w4a8_case(17, 77, 192, s4_ba, bf16_sc, false, true);
                run_w4a8_case(17, 70, 192, s4_ba, bf16_sc, true, false);
                run_w4a8_case(17, 70, 192, s4_ba, bf16_sc, true, true);
                // Low-M 16x32 K-Split=2 (K=256, nk=4)
                run_w4a8_case(32, 77, 256, s4_ba, bf16_sc, false, false);
                run_w4a8_case(32, 77, 256, s4_ba, bf16_sc, false, true);
                // Large-M fast aligned 128x128 (GEMM) & 128x64 (SwiGLU), nk=4 (fast unguarded path)
                run_w4a8_case(256, 256, 256, s4_ba, bf16_sc, false, false);
                run_w4a8_case(256, 256, 256, s4_ba, bf16_sc, false, true);
                run_w4a8_case(256, 128, 256, s4_ba, bf16_sc, true, false);
                run_w4a8_case(256, 128, 256, s4_ba, bf16_sc, true, true);
                // Large-M nk=5 (tests nk%4!=0 guarded tail!)
                run_w4a8_case(256, 256, 320, s4_ba, bf16_sc, false, false);
                run_w4a8_case(256, 256, 320, s4_ba, bf16_sc, false, true);
                run_w4a8_case(256, 128, 320, s4_ba, bf16_sc, true, false);
                run_w4a8_case(256, 128, 320, s4_ba, bf16_sc, true, true);
                // Large-M odd guarded 128x128_g / 128x64_g
                run_w4a8_case(131, 140, 192, s4_ba, bf16_sc, false, false);
                run_w4a8_case(131, 140, 192, s4_ba, bf16_sc, false, true);
                run_w4a8_case(131, 70, 192, s4_ba, bf16_sc, true, false);
                run_w4a8_case(131, 70, 192, s4_ba, bf16_sc, true, true);
            }
        }
        // DFlash-2 conv_p real shape (M=32, K=6656, N=1664) + M=1 corner
        run_w4a8_case(1, 64, 128, true, true, false, false);
        run_w4a8_case(32, 1664, 6656, true, true, false, true);
        run_w4a8_case(32, 1664, 6656, false, false, false, false);

        // Negative validation guards
        arena.reset();
        auto dBadA = TensorView::make_2d(arena.allocate(256, 256), 2, 64, DType::I8);
        auto dBadAs = TensorView::make_1d(arena.allocate(64, 256), 2, DType::F32);
        auto dBadW = TensorView::make_2d(arena.allocate(1024, 256), 8, 32, DType::U8);
        auto dBadWs = TensorView::make_2d(arena.allocate(64, 256), 8, 1, DType::F32);
        auto dBadC = TensorView::make_2d(arena.allocate(256, 256), 2, 8, DType::BF16);
        {
            bool threw = false;
            try { gemm_w4a8_int4_bf16(ctx, dBadA, dBadAs, dBadW, dBadWs, dBadC, 32, false); }
            catch (const AurexException&) { threw = true; }
            check_true(threw, "gemm_w4a8_int4_bf16 must reject group_size != 64");
        }
        auto dBadQSrc = TensorView::make_2d(arena.allocate(64, 256), 2, 12, DType::BF16);
        auto dBadQDst = TensorView::make_2d(arena.allocate(64, 256), 2, 12, DType::I8);
        {
            bool threw = false;
            try { quantize_bf16_to_s8_per_row(ctx, dBadQSrc, dBadQDst, dBadAs); }
            catch (const AurexException&) { threw = true; }
            check_true(threw, "quantize_bf16_to_s8_per_row must reject K % 8 != 0");
        }
    }

    std::printf("  [PASS] Test A4 (NF4 + INT4Sym GEMV & ESIMD XMX GEMM aligned + odd: 0 errors)\n");
}

// --- Test B1: Dual-Tile Horizontal-Fused SwiGLU GEMM + Graph Auto-Fusion ---
void test_b1_swiglu_gemm(Context& ctx) {
    std::printf("[Test B1] Dual-Tile Horizontal-Fused SwiGLU GEMM (aligned, odd, packed & Graph Auto-Fusion)...\n");
    DeviceArena arena(ctx, 64 * 1024 * 1024);

    for (auto [M, N, K] : std::vector<std::tuple<int, int, int>>{{256, 256, 128}, {73, 141, 97}}) {
        arena.reset();
        std::vector<bf16> hA(M * K), hWg(K * N), hWu(K * N), hBg(N), hBu(N), hOut(M * N);
        fill_bf16(hA, 1001 + M); fill_bf16(hWg, 1002 + N); fill_bf16(hWu, 1003 + K);
        fill_bf16(hBg, 1004); fill_bf16(hBu, 1005);

        auto dA = TensorView::make_2d(arena.allocate(hA.size() * 2), M, K, DType::BF16);
        auto dWg = TensorView::make_2d(arena.allocate(hWg.size() * 2), K, N, DType::BF16);
        auto dWu = TensorView::make_2d(arena.allocate(hWu.size() * 2), K, N, DType::BF16);
        auto dBg = TensorView::make_1d(arena.allocate(hBg.size() * 2), N, DType::BF16);
        auto dBu = TensorView::make_1d(arena.allocate(hBu.size() * 2), N, DType::BF16);
        auto dOut = TensorView::make_2d(arena.allocate(hOut.size() * 2), M, N, DType::BF16);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dWg.data, hWg.data(), dWg.nbytes());
        ctx.copy_sync(dWu.data, hWu.data(), dWu.nbytes());
        ctx.copy_sync(dBg.data, hBg.data(), dBg.nbytes());
        ctx.copy_sync(dBu.data, hBu.data(), dBu.nbytes());

        // Test GraphBuilder automatic horizontal SwiGLU fusion (5 logical ops -> 1 kernel!).
        DeviceArena work(ctx, 16 * 1024 * 1024);
        GraphBuilder gb(ctx, work);
        auto tA = gb.bind_external(dA), tWg = gb.bind_external(dWg), tWu = gb.bind_external(dWu);
        auto tBg = gb.bind_external(dBg), tBu = gb.bind_external(dBu), tOut = gb.bind_external(dOut);
        auto g0 = gb.gemm_bf16(tA, tWg);
        auto g1 = gb.bias_add_bf16(g0, tBg);
        auto g2 = gb.silu_bf16(g1);
        auto u0 = gb.gemm_bf16(tA, tWu);
        auto u1 = gb.bias_add_bf16(u0, tBu);
        gb.mul_bf16(g2, u1, tOut);
        ExecutableGraph g = gb.compile(true);
        check_true(g.stats().recorded_ops == 6 && g.stats().lowered_kernels == 1 &&
                       g.stats().fused_swiglu_ops == 1,
                   "SwiGLU 6-op graph auto-fused into 1 kernel");
        g.replay(true);
        ctx.copy_sync(hOut.data(), dOut.data, dOut.nbytes());

        int errs = 0;
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < N; ++c) {
                double ag = static_cast<float>(hBg[c]), au = static_cast<float>(hBu[c]);
                for (int k = 0; k < K; ++k) {
                    const double a = static_cast<float>(hA[r * K + k]);
                    ag += a * static_cast<float>(hWg[k * N + c]);
                    au += a * static_cast<float>(hWu[k * N + c]);
                }
                const double val = (ag / (1.0 + std::exp(-ag))) * au;
                const float ref = static_cast<float>(bf16(static_cast<float>(val)));
                const float got = static_cast<float>(hOut[r * N + c]);
                if (!(std::abs(got - ref) <= 3e-2f + 3e-2f * std::abs(ref))) ++errs;
            }
        }
        check_true(errs == 0, "SwiGLU fused GEMM 0 errors");

        // Also test packed W_gate_up[K, 2*N] API
        std::vector<bf16> hWpack(K * 2 * N);
        for (int k = 0; k < K; ++k) {
            for (int c = 0; c < N; ++c) {
                hWpack[k * (2 * N) + c] = hWg[k * N + c];
                hWpack[k * (2 * N) + N + c] = hWu[k * N + c];
            }
        }
        auto dWpack = TensorView::make_2d(arena.allocate(hWpack.size() * 2), K, 2 * N, DType::BF16);
        ctx.copy_sync(dWpack.data, hWpack.data(), dWpack.nbytes());
        swiglu_gemm_packed_bf16(ctx, dA, dWpack, dOut);
        ctx.sync_compute();
        ctx.copy_sync(hOut.data(), dOut.data, dOut.nbytes());
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < N; ++c) {
                double ag = 0.0, au = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double a = static_cast<float>(hA[r * K + k]);
                    ag += a * static_cast<float>(hWg[k * N + c]);
                    au += a * static_cast<float>(hWu[k * N + c]);
                }
                const float ref = static_cast<float>(bf16(static_cast<float>((ag / (1.0 + std::exp(-ag))) * au)));
                const float got = static_cast<float>(hOut[r * N + c]);
                if (!(std::abs(got - ref) <= 3e-2f + 3e-2f * std::abs(ref))) ++errs;
            }
        }
        check_true(errs == 0, "SwiGLU packed GEMM 0 errors");
    }
    std::printf("  [PASS] Test B1 (SwiGLU aligned + odd + packed + 6->1 Graph Auto-Fusion: 0 errors)\n");
}

// --- Test B2: S2+ grf256 ESIMD GEMM + Large Unaligned ESIMD Tiled Tail (bf16 & int8) ---
void test_b2_grf256_and_tiled_tail(Context& ctx) {
    std::printf("[Test B2] S2+ grf256 Multi-Resident ESIMD GEMM + Unaligned Large ESIMD Tiled Tail...\n");
    DeviceArena arena(ctx, 128 * 1024 * 1024);

    // 1. S2 (2048x2304x512) grf256 with BiasSiLU + BiasResidualAdd
    {
        const int M = 2048, N = 2304, K = 512;
        std::vector<bf16> hA(M * K), hB(K * N), hBias(N), hRes(M * N), hC(M * N);
        fill_bf16(hA, 1101); fill_bf16(hB, 1102); fill_bf16(hBias, 1103); fill_bf16(hRes, 1104);
        auto dA = TensorView::make_2d(arena.allocate(hA.size() * 2), M, K, DType::BF16);
        auto dB = TensorView::make_2d(arena.allocate(hB.size() * 2), K, N, DType::BF16);
        auto dBias = TensorView::make_1d(arena.allocate(hBias.size() * 2), N, DType::BF16);
        auto dRes = TensorView::make_2d(arena.allocate(hRes.size() * 2), M, N, DType::BF16);
        auto dC = TensorView::make_2d(arena.allocate(hC.size() * 2), M, N, DType::BF16);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dB.data, hB.data(), dB.nbytes());
        ctx.copy_sync(dBias.data, hBias.data(), dBias.nbytes());
        ctx.copy_sync(dRes.data, hRes.data(), dRes.nbytes());

        for (EpilogueKind epi : {EpilogueKind::None, EpilogueKind::BiasSiLU, EpilogueKind::BiasResidualAdd}) {
            DeviceArena work(ctx, 4 * 1024 * 1024);
            GraphBuilder gb(ctx, work);
            auto tA = gb.bind_external(dA), tB = gb.bind_external(dB), tC = gb.bind_external(dC);
            auto tBi = gb.bind_external(dBias), tRe = gb.bind_external(dRes);
            gb.gemm_bf16(tA, tB, tC, epi, tBi, tRe);
            ExecutableGraph g = gb.compile(true);
            check_true(g.stats().lowered_plan[0].find("grf256") != std::string::npos,
                       "S2 auto-routed to grf256 path");
            g.replay(true);
            ctx.copy_sync(hC.data(), dC.data, dC.nbytes());

            int errs = 0;
            for (int r = 0; r < M; r += 64) {
                for (int c = 0; c < N; c += 17) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k)
                        acc += static_cast<double>(static_cast<float>(hA[static_cast<size_t>(r) * K + k])) *
                               static_cast<double>(static_cast<float>(hB[static_cast<size_t>(k) * N + c]));
                    if (epi == EpilogueKind::BiasSiLU || epi == EpilogueKind::BiasResidualAdd)
                        acc += static_cast<float>(hBias[c]);
                    if (epi == EpilogueKind::BiasSiLU) acc = acc / (1.0 + std::exp(-acc));
                    if (epi == EpilogueKind::BiasResidualAdd)
                        acc += static_cast<float>(hRes[static_cast<size_t>(r) * N + c]);
                    float ref = static_cast<float>(bf16(static_cast<float>(acc)));
                    float got = static_cast<float>(hC[static_cast<size_t>(r) * N + c]);
                    if (!(std::abs(got - ref) <= 3e-2f + 3e-2f * std::abs(ref))) ++errs;
                }
            }
            check_true(errs == 0, "S2 grf256 GEMM 0 errors");
        }
    }

    // 2. Large unaligned Aila shape bf16 (300x2560x512) & odd int8 (197x313x195)
    arena.reset();
    {
        const int M = 300, N = 2560, K = 512;
        std::vector<bf16> hA(M * K), hB(K * N), hC(M * N);
        fill_bf16(hA, 1201); fill_bf16(hB, 1202);
        auto dA = TensorView::make_2d(arena.allocate(hA.size() * 2), M, K, DType::BF16);
        auto dB = TensorView::make_2d(arena.allocate(hB.size() * 2), K, N, DType::BF16);
        auto dC = TensorView::make_2d(arena.allocate(hC.size() * 2), M, N, DType::BF16);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dB.data, hB.data(), dB.nbytes());
        gemm_bf16(ctx, dA, dB, dC);
        ctx.sync_compute();
        ctx.copy_sync(hC.data(), dC.data, dC.nbytes());
        int errs = 0;
        for (int r = 0; r < M; r += 11) {
            for (int c = 0; c < N; c += 19) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k)
                    acc += static_cast<double>(static_cast<float>(hA[r * K + k])) *
                           static_cast<double>(static_cast<float>(hB[k * N + c]));
                float ref = static_cast<float>(bf16(static_cast<float>(acc)));
                float got = static_cast<float>(hC[r * N + c]);
                if (!(std::abs(got - ref) <= 3e-2f + 3e-2f * std::abs(ref))) ++errs;
            }
        }
        check_true(errs == 0, "Large unaligned bf16 ESIMD tiled tail 0 errors");
    }
    arena.reset();
    {
        const int M = 197, N = 313, K = 195;
        std::vector<int8_t> hA(M * K), hB(K * N);
        std::vector<int32_t> hC(M * N);
        fill_i8(hA, 1203); fill_i8(hB, 1204);
        auto dA = TensorView::make_2d(arena.allocate(hA.size()), M, K, DType::I8);
        auto dB = TensorView::make_2d(arena.allocate(hB.size()), K, N, DType::I8);
        auto dC = TensorView::make_2d(arena.allocate(hC.size() * 4), M, N, DType::I32);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dB.data, hB.data(), dB.nbytes());
        gemm_int8(ctx, dA, dB, dC);
        ctx.sync_compute();
        ctx.copy_sync(hC.data(), dC.data, dC.nbytes());
        int errs = 0;
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < N; ++c) {
                int64_t acc = 0;
                for (int k = 0; k < K; ++k) acc += static_cast<int64_t>(hA[r * K + k]) * hB[k * N + c];
                if (hC[r * N + c] != acc) ++errs;
            }
        }
        check_true(errs == 0, "Odd int8 ESIMD tiled tail exact int64 0 errors");
    }
    std::printf("  [PASS] Test B2 (S2 grf256 + unaligned bf16/int8 ESIMD tiled tail: 0 errors)\n");
}

// --- Test C1: Tier-3 Generic Domain-I DAG Fusion + ocloc + Persistent Disk Cache ---
void test_c1_tier3_fusion(Context& ctx) {
    std::printf("[Test C1] Tier-3 Generic Domain-I DAG Fusion (OpenCL-C + ocloc + .zebin disk cache)...\n");
    namespace fs = std::filesystem;
    const fs::path test_cache = fs::temp_directory_path() / "aurex_v02_test_tier3_cache";
    std::error_code ec;
    fs::remove_all(test_cache, ec);
    ctx.tier3_compiler().clear_memory_cache();
    ctx.tier3_compiler().set_cache_dir(test_cache.string());

    DeviceArena io_arena(ctx, 64 * 1024 * 1024);
    DeviceArena work_arena(ctx, 32 * 1024 * 1024);

    // 1. 5-op pointwise/broadcast chain: (x + r) -> bias -> scale -> silu -> mul(g) (aligned + odd!)
    for (auto [rows, cols] : std::vector<std::pair<int, int>>{{128, 1024}, {17, 333}}) {
        io_arena.reset();
        std::vector<float> hx(rows * cols), hr(rows * cols), hb(cols), hg(rows * cols), ho(rows * cols);
        fill_f32(hx, 1301 + rows); fill_f32(hr, 1302); fill_f32(hb, 1303); fill_f32(hg, 1304);
        auto dx = TensorView::make_2d(io_arena.allocate(hx.size() * 4), rows, cols, DType::F32);
        auto dr = TensorView::make_2d(io_arena.allocate(hr.size() * 4), rows, cols, DType::F32);
        auto db = TensorView::make_1d(io_arena.allocate(hb.size() * 4), cols, DType::F32);
        auto dg = TensorView::make_2d(io_arena.allocate(hg.size() * 4), rows, cols, DType::F32);
        auto dout = TensorView::make_2d(io_arena.allocate(ho.size() * 4), rows, cols, DType::F32);
        ctx.copy_sync(dx.data, hx.data(), dx.nbytes());
        ctx.copy_sync(dr.data, hr.data(), dr.nbytes());
        ctx.copy_sync(db.data, hb.data(), db.nbytes());
        ctx.copy_sync(dg.data, hg.data(), dg.nbytes());

        work_arena.reset();
        GraphBuilder gb(ctx, work_arena);
        auto tx = gb.bind_external(dx), tr = gb.bind_external(dr), tb = gb.bind_external(db);
        auto tg = gb.bind_external(dg), to = gb.bind_external(dout);
        auto t0 = gb.residual_add_f32(tx, tr);
        auto t1 = gb.bias_add_f32(t0, tb);
        auto t2 = gb.scale_f32(t1, 1.25f, -0.1f);
        auto t3 = gb.silu_f32(t2);
        gb.mul_f32(t3, tg, to);
        ExecutableGraph exec = gb.compile(true, true);
        check_true(exec.stats().lowered_kernels == 1 && exec.stats().tier3_fused_clusters == 1 &&
                       exec.stats().tier3_eliminated_ops == 4 && exec.stats().arena_bytes_used == 0,
                   "Tier-3 5-op chain fused into 1 kernel with 0 arena bytes");
        exec.replay(true);
        ctx.copy_sync(ho.data(), dout.data, dout.nbytes());

        int errs = 0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const int idx = r * cols + c;
                double v = (static_cast<double>(hx[idx]) + hr[idx] + hb[c]) * 1.25 - 0.1;
                v = (v / (1.0 + std::exp(-v))) * hg[idx];
                if (std::abs(ho[idx] - v) > 1e-4 + 1e-4 * std::abs(v)) ++errs;
            }
        }
        check_true(errs == 0, "Tier-3 5-op pointwise chain 0 errors");
    }

    // 2. 4-op trailing row-reduction chain: (x + r) -> bias -> gelu -> rmsnorm(w, eps)
    //    AND verify cold compile -> memory cache hit -> disk .zebin cache hit!
    {
        const int rows = 32, cols = 512;
        io_arena.reset();
        std::vector<float> hx(rows * cols), hr(rows * cols), hb(cols), hw(cols), ho(rows * cols);
        fill_f32(hx, 1401); fill_f32(hr, 1402); fill_f32(hb, 1403); fill_f32(hw, 1404);
        auto dx = TensorView::make_2d(io_arena.allocate(hx.size() * 4), rows, cols, DType::F32);
        auto dr = TensorView::make_2d(io_arena.allocate(hr.size() * 4), rows, cols, DType::F32);
        auto db = TensorView::make_1d(io_arena.allocate(hb.size() * 4), cols, DType::F32);
        auto dw = TensorView::make_1d(io_arena.allocate(hw.size() * 4), cols, DType::F32);
        auto dout = TensorView::make_2d(io_arena.allocate(ho.size() * 4), rows, cols, DType::F32);
        ctx.copy_sync(dx.data, hx.data(), dx.nbytes());
        ctx.copy_sync(dr.data, hr.data(), dr.nbytes());
        ctx.copy_sync(db.data, hb.data(), db.nbytes());
        ctx.copy_sync(dw.data, hw.data(), dw.nbytes());

        const float eps = 1e-5f;
        auto build_red_graph = [&]() {
            work_arena.reset();
            GraphBuilder gb(ctx, work_arena);
            auto tx = gb.bind_external(dx), tr = gb.bind_external(dr);
            auto tb = gb.bind_external(db), tw = gb.bind_external(dw), to = gb.bind_external(dout);
            auto t0 = gb.residual_add_f32(tx, tr);
            auto t1 = gb.bias_add_f32(t0, tb);
            auto t2 = gb.gelu_f32(t1);
            gb.rmsnorm_f32(t2, tw, eps, to);
            return gb.compile(true, true);
        };

        const size_t jit_before = ctx.tier3_compiler().stats().jit_compiles;
        ExecutableGraph g1 = build_red_graph();
        check_true(g1.stats().lowered_kernels == 1 && g1.stats().tier3_fused_clusters == 1,
                   "Tier-3 4-op reduction chain fused into 1 kernel");
        check_true(ctx.tier3_compiler().stats().jit_compiles == jit_before + 1, "Cold JIT recorded");

        // Memory cache hit
        const size_t mem_before = ctx.tier3_compiler().stats().memory_hits;
        ExecutableGraph g2 = build_red_graph();
        check_true(ctx.tier3_compiler().stats().memory_hits == mem_before + 1, "Memory cache hit");

        // Clear memory cache -> simulate fresh process -> disk .zebin native binary hit!
        ctx.tier3_compiler().clear_memory_cache();
        const size_t disk_before = ctx.tier3_compiler().stats().disk_hits;
        ExecutableGraph g3 = build_red_graph();
        check_true(ctx.tier3_compiler().stats().disk_hits == disk_before + 1, "Persistent disk .zebin cache hit");

        g3.replay(true);
        ctx.copy_sync(ho.data(), dout.data, dout.nbytes());

        int errs = 0;
        for (int r = 0; r < rows; ++r) {
            std::vector<double> pre(cols);
            double sum_sq = 0.0;
            for (int c = 0; c < cols; ++c) {
                double v = static_cast<double>(hx[r * cols + c]) + hr[r * cols + c] + hb[c];
                double inner = 0.7978845608028654 * (v + 0.044715 * v * v * v);
                double g = 0.5 * v * (1.0 + std::tanh(inner));
                pre[c] = g;
                sum_sq += g * g;
            }
            double inv = 1.0 / std::sqrt(sum_sq / cols + eps);
            for (int c = 0; c < cols; ++c) {
                double ref = pre[c] * inv * hw[c];
                if (std::abs(ho[r * cols + c] - ref) > 2e-4 + 2e-4 * std::abs(ref)) ++errs;
            }
        }
        check_true(errs == 0, "Tier-3 4-op GELU+RMSNorm fused chain 0 errors");
        std::printf("  Cache stats: jit=%zu, mem_hits=%zu, disk_hits=%zu\n",
                    ctx.tier3_compiler().stats().jit_compiles,
                    ctx.tier3_compiler().stats().memory_hits,
                    ctx.tier3_compiler().stats().disk_hits);
    }

    fs::remove_all(test_cache, ec);
    std::printf("  [PASS] Test C1 (Tier-3 Pointwise + Reduction DAG Fusion + Disk .zebin Cache: 0 errors)\n");
}

// --- Test D1: End-to-end GraphBuilder Integration across All 6 New Modules ---
void test_d1_all_modules_graph_integration(Context& ctx) {
    std::printf("[Test D1] GraphBuilder Integration (Pass 1a Epilogue/GELU, Pass 2.5 Tier3+LN, BMM/Conv/FP16/MoE)...\n");
    DeviceArena io(ctx, 16 * 1024 * 1024);
    DeviceArena work(ctx, 8 * 1024 * 1024);

    // Subgraph A: GemmBF16NT -> Bias -> GELU (Pass 1a = BiasGELU) + ResidualAdd -> GELU -> LayerNorm (Pass 2.5 = 1 kernel)
    {
        io.reset();
        work.reset();
        const int M = 32, K = 64, N = 64;
        std::vector<bf16> hA(M * K), hB_nt(N * K), hBias(N), hRes(M * N), hW(N), hLnB(N), hOut(M * N);
        fill_bf16(hA, 501);
        fill_bf16(hB_nt, 502);
        fill_bf16(hBias, 503, -0.2f, 0.2f);
        fill_bf16(hRes, 504);
        fill_bf16(hW, 505, 0.5f, 1.5f);
        fill_bf16(hLnB, 506, -0.2f, 0.2f);

        auto dA = TensorView::make_2d(io.allocate(hA.size() * 2), M, K, DType::BF16);
        auto dB = TensorView::make_2d(io.allocate(hB_nt.size() * 2), N, K, DType::BF16, BLayout::ColMajorNT);
        auto dBias = TensorView::make_1d(io.allocate(hBias.size() * 2), N, DType::BF16);
        auto dRes = TensorView::make_2d(io.allocate(hRes.size() * 2), M, N, DType::BF16);
        auto dW = TensorView::make_1d(io.allocate(hW.size() * 2), N, DType::BF16);
        auto dLnB = TensorView::make_1d(io.allocate(hLnB.size() * 2), N, DType::BF16);
        auto dOut = TensorView::make_2d(io.allocate(hOut.size() * 2), M, N, DType::BF16);

        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dB.data, hB_nt.data(), dB.nbytes());
        ctx.copy_sync(dBias.data, hBias.data(), dBias.nbytes());
        ctx.copy_sync(dRes.data, hRes.data(), dRes.nbytes());
        ctx.copy_sync(dW.data, hW.data(), dW.nbytes());
        ctx.copy_sync(dLnB.data, hLnB.data(), dLnB.nbytes());

        GraphBuilder gb(ctx, work);
        auto tA = gb.bind_external(dA), tB = gb.bind_external(dB), tb = gb.bind_external(dBias);
        auto tR = gb.bind_external(dRes), tW = gb.bind_external(dW), tLB = gb.bind_external(dLnB), tO = gb.bind_external(dOut);

        auto g0 = gb.gemm_bf16(tA, tB); // tests ColMajorNT routing via gemm_bf16!
        auto g1 = gb.bias_add_bf16(g0, tb);
        auto g2 = gb.gelu_bf16(g1);
        auto r0 = gb.residual_add_bf16(g2, tR);
        auto r1 = gb.relu_bf16(r0);
        gb.layernorm_bf16(r1, tW, tLB, 1e-5f, tO);

        ExecutableGraph ex = gb.compile(true, true);
        check_true(ex.stats().absorbed_epilogues >= 2, "Pass 1a absorbed Bias + GELU into GemmBF16NT");
        check_true(ex.stats().tier3_fused_clusters >= 1, "Pass 2.5 fused Add+ReLU+LayerNorm into Tier-3 cluster");
        check_true(ex.stats().lowered_kernels == 2, "Lowered 6 ops down to 2 kernels");
        ex.replay(true);
        ctx.copy_sync(hOut.data(), dOut.data, dOut.nbytes());

        int errs = 0;
        for (int m = 0; m < M; ++m) {
            std::vector<double> row(N);
            double mean = 0.0;
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(static_cast<float>(hA[m * K + k])) *
                           static_cast<double>(static_cast<float>(hB_nt[n * K + k]));
                }
                acc += static_cast<double>(static_cast<float>(hBias[n]));
                double inner = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc);
                double gelu = 0.5 * acc * (1.0 + std::tanh(inner));
                double added = static_cast<double>(static_cast<float>(bf16(static_cast<float>(gelu)))) +
                               static_cast<double>(static_cast<float>(hRes[m * N + n]));
                double relu = std::max(added, 0.0);
                row[n] = relu;
                mean += relu;
            }
            mean /= N;
            double var = 0.0;
            for (int n = 0; n < N; ++n) var += (row[n] - mean) * (row[n] - mean);
            var /= N;
            double inv = 1.0 / std::sqrt(var + 1e-5);
            for (int n = 0; n < N; ++n) {
                double ref = (row[n] - mean) * inv * static_cast<float>(hW[n]) + static_cast<float>(hLnB[n]);
                double got = static_cast<float>(hOut[m * N + n]);
                if (!(std::abs(got - ref) <= 5e-2 + 5e-2 * std::abs(ref)) || std::isnan(got)) ++errs;
            }
        }
        check_true(errs == 0, "Subgraph A (GemmBF16NT+BiasGELU -> Tier3 Add+ReLU+LayerNorm) 0 errors");
    }

    // Subgraph B: Vision Conv2D -> MaxPool2D -> Resample2D & BMM / FP16 / GroupedGEMM recording & arena reuse
    {
        io.reset();
        work.reset();
        const int N = 1, C = 16, H = 8, W = 8;
        std::vector<bf16> hIn(N * C * H * W), hWeight(C * C * 3 * 3), hResImg(N * C * H * W);
        fill_bf16(hIn, 601, -0.4f, 0.4f);
        fill_bf16(hWeight, 602, -0.2f, 0.2f);
        auto dIn = TensorView::make_4d(io.allocate(hIn.size() * 2), N, C, H, W, DType::BF16);
        auto dWt = TensorView::make_4d(io.allocate(hWeight.size() * 2), C, C, 3, 3, DType::BF16);
        auto dOutImg = TensorView::make_4d(io.allocate(hResImg.size() * 2), N, C, H, W, DType::BF16);
        ctx.copy_sync(dIn.data, hIn.data(), dIn.nbytes());
        ctx.copy_sync(dWt.data, hWeight.data(), dWt.nbytes());

        // FP16 GEMM + Bias + GELU absorption
        const int FM = 32, FK = 64, FN = 64;
        std::vector<f16> hfA(FM * FK), hfB(FK * FN), hfBias(FN), hfOut(FM * FN);
        for (int i = 0; i < FM * FK; ++i) hfA[i] = f16((i % 13 - 6) * 0.05f);
        for (int i = 0; i < FK * FN; ++i) hfB[i] = f16((i % 11 - 5) * 0.05f);
        for (int i = 0; i < FN; ++i) hfBias[i] = f16((i % 7 - 3) * 0.1f);
        auto dfA = TensorView::make_2d(io.allocate(hfA.size() * 2), FM, FK, DType::F16);
        auto dfB = TensorView::make_2d(io.allocate(hfB.size() * 2), FK, FN, DType::F16);
        auto dfBias = TensorView::make_1d(io.allocate(hfBias.size() * 2), FN, DType::F16);
        auto dfOut = TensorView::make_2d(io.allocate(hfOut.size() * 2), FM, FN, DType::F16);
        ctx.copy_sync(dfA.data, hfA.data(), dfA.nbytes());
        ctx.copy_sync(dfB.data, hfB.data(), dfB.nbytes());
        ctx.copy_sync(dfBias.data, hfBias.data(), dfBias.nbytes());

        // Concat two virtual slices
        auto dCatOut = TensorView::make_2d(io.allocate(FM * 2 * FN * 2), FM, 2 * FN, DType::BF16);

        GraphBuilder gb(ctx, work);
        auto tIn = gb.bind_external(dIn), tWt = gb.bind_external(dWt), tImgOut = gb.bind_external(dOutImg);
        Conv2dParams cp{1, 1, 1, 1, 1, 1, 1, ActKind::SiLU};
        auto c0 = gb.conv2d_bf16(tIn, tWt, {}, cp);
        Pool2dParams pp{PoolKind::Max, 2, 2, 2, 2, 0, 0};
        auto p0 = gb.pool2d_bf16(c0, pp);
        gb.resample2d_bf16(p0, H, W, ResampleMode::Nearest, false, tImgOut);

        auto tfA = gb.bind_external(dfA), tfB = gb.bind_external(dfB);
        auto tfBias = gb.bind_external(dfBias), tfOut = gb.bind_external(dfOut);
        auto fm0 = gb.gemm_f16(tfA, tfB);
        auto fm1 = gb.bias_add_f16(fm0, tfBias);
        gb.gelu_f16(fm1, tfOut);

        auto bf_from_f16 = gb.cast_tensor(tfOut, DType::BF16);
        auto tCatOut = gb.bind_external(dCatOut);
        gb.concat({bf_from_f16, bf_from_f16}, 1, tCatOut);

        ExecutableGraph ex = gb.compile(true, true);
        check_true(ex.stats().absorbed_epilogues >= 2, "Pass 1a absorbed F16 Bias+GELU");
        ex.replay(true);

        ctx.copy_sync(hResImg.data(), dOutImg.data, dOutImg.nbytes());
        ctx.copy_sync(hfOut.data(), dfOut.data, dfOut.nbytes());
        std::vector<bf16> hCatOut(FM * 2 * FN);
        ctx.copy_sync(hCatOut.data(), dCatOut.data, dCatOut.nbytes());

        int errs = 0;
        for (int m = 0; m < FM; ++m) {
            for (int n = 0; n < FN; ++n) {
                double acc = 0.0;
                for (int k = 0; k < FK; ++k) {
                    acc += static_cast<float>(hfA[m * FK + k]) * static_cast<float>(hfB[k * FN + n]);
                }
                acc += static_cast<float>(hfBias[n]);
                double inner = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc);
                double ref = 0.5 * acc * (1.0 + std::tanh(inner));
                double got = static_cast<float>(hfOut[m * FN + n]);
                if (!(std::abs(got - ref) <= 2e-2 + 2e-2 * std::abs(ref)) || std::isnan(got)) ++errs;
                if (std::abs(static_cast<float>(hCatOut[m * 2 * FN + n]) - got) > 2e-2 ||
                    std::abs(static_cast<float>(hCatOut[m * 2 * FN + FN + n]) - got) > 2e-2) ++errs;
            }
        }
        check_true(errs == 0, "Subgraph B (Conv2D->Pool2D->Resample2D + FP16 BiasGELU + Cast->Concat) 0 errors");
        for (auto v : hResImg) {
            if (std::isnan(static_cast<float>(v))) ++errs;
        }
        check_true(errs == 0, "Vision subgraph finite output");
    }

    std::printf("  [PASS] Test D1 (All 6 New Operator Modules Integrated into GraphBuilder & L0: 0 errors)\n");
}

// =========================================================================
// Test E1: P0/P1 Graph Fusion Dependency Safety, Async/Scratch Lifetime & API Guards
// (Covers G-01, R-01, R-02, G-02, G-03 from read-only review)
// =========================================================================
void test_e1_graph_safety_and_lifetime(Context& ctx) {
    std::printf("[Test E1] Graph Fusion Dependencies (G-01), Async/Scratch Lifetime (R-01/R-02), Guards (G-02/G-03)...\n");

    // --- G-01a: Dual GEMM + ResidualAdd (r produced AFTER first GEMM must NOT be absorbed early!) ---
    {
        DeviceArena io(ctx, 16 * 1024 * 1024);
        DeviceArena work_f(ctx, 16 * 1024 * 1024);
        DeviceArena work_u(ctx, 16 * 1024 * 1024);
        const int M = 64, K = 64, N = 64;
        std::vector<bf16> hX(M * K), hW(K * N), hY(M * K), hV(K * N);
        fill_bf16(hX, 701, -0.5f, 0.5f);
        fill_bf16(hW, 702, -0.5f, 0.5f);
        fill_bf16(hY, 703, -0.5f, 0.5f);
        fill_bf16(hV, 704, -0.5f, 0.5f);

        auto dX = TensorView::make_2d(io.allocate(hX.size() * 2), M, K, DType::BF16);
        auto dW = TensorView::make_2d(io.allocate(hW.size() * 2), K, N, DType::BF16);
        auto dY = TensorView::make_2d(io.allocate(hY.size() * 2), M, K, DType::BF16);
        auto dV = TensorView::make_2d(io.allocate(hV.size() * 2), K, N, DType::BF16);
        auto dOutF = TensorView::make_2d(io.allocate(M * N * 2), M, N, DType::BF16);
        auto dOutU = TensorView::make_2d(io.allocate(M * N * 2), M, N, DType::BF16);
        ctx.copy_sync(dX.data, hX.data(), dX.nbytes());
        ctx.copy_sync(dW.data, hW.data(), dW.nbytes());
        ctx.copy_sync(dY.data, hY.data(), dY.nbytes());
        ctx.copy_sync(dV.data, hV.data(), dV.nbytes());

        // Poison work_f so reading uninitialized virtual `r` would immediately produce garbage.
        std::vector<bf16> hPoison(M * N * 4, bf16(99.0f));
        ctx.copy_sync(work_f.base(), hPoison.data(), hPoison.size() * 2);

        GraphBuilder gbf(ctx, work_f);
        auto ta = gbf.gemm_bf16(gbf.bind_external(dX), gbf.bind_external(dW));
        auto tr = gbf.gemm_bf16(gbf.bind_external(dY), gbf.bind_external(dV));
        gbf.residual_add_bf16(ta, tr, gbf.bind_external(dOutF));
        auto ex_f = gbf.compile(true, true);
        // Must NOT absorb ResidualAdd into first GEMM (r is produced after first GEMM);
        // absorbing into second GEMM (tr) IS safe because `ta` is already ready before `tr`.
        ex_f.replay(true);

        GraphBuilder gbu(ctx, work_u);
        auto ua = gbu.gemm_bf16(gbu.bind_external(dX), gbu.bind_external(dW));
        auto ur = gbu.gemm_bf16(gbu.bind_external(dY), gbu.bind_external(dV));
        gbu.residual_add_bf16(ua, ur, gbu.bind_external(dOutU));
        auto ex_u = gbu.compile(false, false);
        ex_u.replay(true);

        std::vector<bf16> gotF(M * N), gotU(M * N);
        ctx.copy_sync(gotF.data(), dOutF.data, dOutF.nbytes());
        ctx.copy_sync(gotU.data(), dOutU.data, dOutU.nbytes());
        int errs = 0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double a_ref = 0.0, r_ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    a_ref += static_cast<float>(hX[m * K + k]) * static_cast<float>(hW[k * N + n]);
                    r_ref += static_cast<float>(hY[m * K + k]) * static_cast<float>(hV[k * N + n]);
                }
                double ref = a_ref + r_ref;
                double gf = static_cast<float>(gotF[m * N + n]);
                double gu = static_cast<float>(gotU[m * N + n]);
                if (!(std::abs(gf - ref) <= 5e-2 + 3e-2 * std::abs(ref)) || std::isnan(gf)) ++errs;
                if (!(std::abs(gf - gu) <= 5e-2 + 3e-2 * std::abs(gu))) ++errs;
            }
        }
        check_true(errs == 0, "G-01a: Dual GEMM + ResidualAdd safe dependency ordering (0 errors)");
    }

    // --- G-01b: GEMM + Bias produced AFTER GEMM (must reject absorption) ---
    {
        DeviceArena io(ctx, 16 * 1024 * 1024);
        DeviceArena work_f(ctx, 16 * 1024 * 1024);
        DeviceArena work_u(ctx, 16 * 1024 * 1024);
        const int M = 64, K = 64, N = 64;
        std::vector<bf16> hX(M * K), hW(K * N), hBsrc(M * N);
        fill_bf16(hX, 711, -0.4f, 0.4f);
        fill_bf16(hW, 712, -0.4f, 0.4f);
        fill_bf16(hBsrc, 713, -0.5f, 0.5f);
        auto dX = TensorView::make_2d(io.allocate(hX.size() * 2), M, K, DType::BF16);
        auto dW = TensorView::make_2d(io.allocate(hW.size() * 2), K, N, DType::BF16);
        auto dBsrc = TensorView::make_2d(io.allocate(hBsrc.size() * 2), M, N, DType::BF16);
        auto dOutF = TensorView::make_2d(io.allocate(M * N * 2), M, N, DType::BF16);
        auto dOutU = TensorView::make_2d(io.allocate(M * N * 2), M, N, DType::BF16);
        ctx.copy_sync(dX.data, hX.data(), dX.nbytes());
        ctx.copy_sync(dW.data, hW.data(), dW.nbytes());
        ctx.copy_sync(dBsrc.data, hBsrc.data(), dBsrc.nbytes());

        GraphBuilder gbf(ctx, work_f);
        auto ta = gbf.gemm_bf16(gbf.bind_external(dX), gbf.bind_external(dW));
        auto tb = gbf.reduce_bf16(gbf.bind_external(dBsrc), 0, ReduceOp::Mean);
        gbf.bias_add_bf16(ta, tb, gbf.bind_external(dOutF));
        auto ex_f = gbf.compile(true, true);
        check_true(ex_f.stats().absorbed_epilogues == 0, "G-01b: Rejected unsafe Bias absorption when bias produced after GEMM");
        ex_f.replay(true);

        GraphBuilder gbu(ctx, work_u);
        auto ua = gbu.gemm_bf16(gbu.bind_external(dX), gbu.bind_external(dW));
        auto ub = gbu.reduce_bf16(gbu.bind_external(dBsrc), 0, ReduceOp::Mean);
        gbu.bias_add_bf16(ua, ub, gbu.bind_external(dOutU));
        auto ex_u = gbu.compile(false, false);
        ex_u.replay(true);

        std::vector<bf16> gotF(M * N), gotU(M * N);
        ctx.copy_sync(gotF.data(), dOutF.data, dOutF.nbytes());
        ctx.copy_sync(gotU.data(), dOutU.data, dOutU.nbytes());
        int errs = 0;
        for (size_t i = 0; i < gotF.size(); ++i) {
            if (std::abs(static_cast<float>(gotF[i]) - static_cast<float>(gotU[i])) > 1e-3f) ++errs;
        }
        check_true(errs == 0, "G-01b: GEMM + post-produced Bias matches unfused (0 errors)");
    }

    // --- G-01c: External output alias read by intervening op (must NOT write out early) ---
    {
        DeviceArena io(ctx, 16 * 1024 * 1024);
        DeviceArena work_f(ctx, 16 * 1024 * 1024);
        DeviceArena work_u(ctx, 16 * 1024 * 1024);
        const int M = 64, K = 64, N = 64;
        std::vector<bf16> hX(M * K), hW(K * N), hInit(M * N);
        fill_bf16(hX, 721, -0.4f, 0.4f);
        fill_bf16(hW, 722, -0.4f, 0.4f);
        fill_bf16(hInit, 723, 0.5f, 1.5f);
        auto dX = TensorView::make_2d(io.allocate(hX.size() * 2), M, K, DType::BF16);
        auto dW = TensorView::make_2d(io.allocate(hW.size() * 2), K, N, DType::BF16);
        auto dExtF = TensorView::make_2d(io.allocate(M * N * 2), M, N, DType::BF16);
        auto dSideF = TensorView::make_2d(io.allocate(M * N * 2), M, N, DType::BF16);
        auto dExtU = TensorView::make_2d(io.allocate(M * N * 2), M, N, DType::BF16);
        auto dSideU = TensorView::make_2d(io.allocate(M * N * 2), M, N, DType::BF16);
        ctx.copy_sync(dX.data, hX.data(), dX.nbytes());
        ctx.copy_sync(dW.data, hW.data(), dW.nbytes());
        ctx.copy_sync(dExtF.data, hInit.data(), dExtF.nbytes());
        ctx.copy_sync(dExtU.data, hInit.data(), dExtU.nbytes());

        GraphBuilder gbf(ctx, work_f);
        auto tx = gbf.bind_external(dX), tw = gbf.bind_external(dW);
        auto text = gbf.bind_external(dExtF), tside = gbf.bind_external(dSideF);
        auto ta = gbf.gemm_bf16(tx, tw);
        gbf.silu_bf16(text, tside);   // Reads original dExtF BEFORE it is overwritten!
        gbf.silu_bf16(ta, text);      // Overwrites dExtF
        auto ex_f = gbf.compile(true, true);
        check_true(ex_f.stats().absorbed_epilogues == 0, "G-01c: Rejected early write over aliased external output");
        ex_f.replay(true);

        GraphBuilder gbu(ctx, work_u);
        auto ux = gbu.bind_external(dX), uw = gbu.bind_external(dW);
        auto uext = gbu.bind_external(dExtU), uside = gbu.bind_external(dSideU);
        auto ua = gbu.gemm_bf16(ux, uw);
        gbu.silu_bf16(uext, uside);
        gbu.silu_bf16(ua, uext);
        auto ex_u = gbu.compile(false, false);
        ex_u.replay(true);

        std::vector<bf16> sF(M * N), sU(M * N);
        ctx.copy_sync(sF.data(), dSideF.data, dSideF.nbytes());
        ctx.copy_sync(sU.data(), dSideU.data, dSideU.nbytes());
        int errs = 0;
        for (size_t i = 0; i < sF.size(); ++i) {
            if (std::abs(static_cast<float>(sF[i]) - static_cast<float>(sU[i])) > 1e-3f) ++errs;
        }
        check_true(errs == 0, "G-01c: External output WAR dependency preserved (0 errors)");
    }

    // --- G-01d: SwiGLU with intervening in-place RoPE on shared input X (must NOT defer GEMM past RoPE) ---
    {
        DeviceArena io(ctx, 16 * 1024 * 1024);
        DeviceArena work_f(ctx, 16 * 1024 * 1024);
        DeviceArena work_u(ctx, 16 * 1024 * 1024);
        const int M = 64, K = 64, N = 64;
        std::vector<bf16> hX(M * K), hWg(K * N), hWu(K * N);
        fill_bf16(hX, 731, -0.5f, 0.5f);
        fill_bf16(hWg, 732, -0.3f, 0.3f);
        fill_bf16(hWu, 733, -0.3f, 0.3f);
        auto dXF = TensorView::make_2d(io.allocate(hX.size() * 2), M, K, DType::BF16);
        auto dXU = TensorView::make_2d(io.allocate(hX.size() * 2), M, K, DType::BF16);
        auto dWg = TensorView::make_2d(io.allocate(hWg.size() * 2), K, N, DType::BF16);
        auto dWu = TensorView::make_2d(io.allocate(hWu.size() * 2), K, N, DType::BF16);
        auto dOF = TensorView::make_2d(io.allocate(M * N * 2), M, N, DType::BF16);
        auto dOU = TensorView::make_2d(io.allocate(M * N * 2), M, N, DType::BF16);
        ctx.copy_sync(dXF.data, hX.data(), dXF.nbytes());
        ctx.copy_sync(dXU.data, hX.data(), dXU.nbytes());
        ctx.copy_sync(dWg.data, hWg.data(), dWg.nbytes());
        ctx.copy_sync(dWu.data, hWu.data(), dWu.nbytes());

        GraphBuilder gbf(ctx, work_f);
        auto tx = gbf.bind_external(dXF), twg = gbf.bind_external(dWg), twu = gbf.bind_external(dWu);
        auto g0 = gbf.silu_bf16(gbf.gemm_bf16(tx, twg));
        auto u0 = gbf.gemm_bf16(tx, twu);
        gbf.rope_bf16(tx, {}, 1, 0, K, K, 7); // In-place mutates tx BEFORE mul!
        gbf.mul_bf16(g0, u0, gbf.bind_external(dOF));
        auto ex_f = gbf.compile(true, true);
        check_true(ex_f.stats().fused_swiglu_ops == 0, "G-01d: Rejected unsafe SwiGLU deferral across in-place RoPE");
        ex_f.replay(true);

        GraphBuilder gbu(ctx, work_u);
        auto ux = gbu.bind_external(dXU), uwg = gbu.bind_external(dWg), uwu = gbu.bind_external(dWu);
        auto ug0 = gbu.silu_bf16(gbu.gemm_bf16(ux, uwg));
        auto uu0 = gbu.gemm_bf16(ux, uwu);
        gbu.rope_bf16(ux, {}, 1, 0, K, K, 7);
        gbu.mul_bf16(ug0, uu0, gbu.bind_external(dOU));
        auto ex_u = gbu.compile(false, false);
        ex_u.replay(true);

        std::vector<bf16> gotF(M * N), gotU(M * N);
        ctx.copy_sync(gotF.data(), dOF.data, dOF.nbytes());
        ctx.copy_sync(gotU.data(), dOU.data, dOU.nbytes());
        int errs = 0;
        for (size_t i = 0; i < gotF.size(); ++i) {
            if (std::abs(static_cast<float>(gotF[i]) - static_cast<float>(gotU[i])) > 2e-2f) ++errs;
        }
        check_true(errs == 0, "G-01d: SwiGLU + intervening RoPE matches unfused (0 errors)");
    }

    // --- R-01: Async replay(false) -> immediate update_control & immediate destruction/move-assign ---
    {
        DeviceArena io(ctx, 16 * 1024 * 1024);
        DeviceArena work(ctx, 16 * 1024 * 1024);
        const int rows = 512, cols = 1024;
        const size_t n = static_cast<size_t>(rows) * cols;
        std::vector<float> hx(n, 1.5f), hout(n, 0.0f);
        auto dX = TensorView::make_2d(io.allocate(n * 4), rows, cols, DType::F32);
        auto dO = TensorView::make_2d(io.allocate(n * 4), rows, cols, DType::F32);
        ctx.copy_sync(dX.data, hx.data(), n * 4);

        {
            GraphBuilder gb(ctx, work);
            gb.dynamic_scale_step_f32(gb.bind_external(dX), gb.bind_external(dO));
            ExecutableGraph eg = gb.compile(true, true);

            for (int iter = 1; iter <= 5; ++iter) {
                GraphControl ctrl{};
                ctrl.alpha = static_cast<float>(iter) * 0.5f;
                ctrl.beta = 0.25f;
                eg.update_control(ctrl);
                eg.replay(false); // async submission; next update_control / ~ExecutableGraph must sync safely
            }
            GraphControl final_ctrl{};
            final_ctrl.alpha = 3.0f;
            final_ctrl.beta = -0.5f;
            eg.update_control(final_ctrl);
            eg.replay(true);
            ctx.copy_sync(hout.data(), dO.data, n * 4);
            int errs = 0;
            for (size_t i = 0; i < n; ++i) {
                if (std::abs(hout[i] - (1.5f * 3.0f - 0.5f)) > 1e-4f) ++errs;
            }
            check_true(errs == 0, "R-01: async replay(false) + update_control synchronization (0 errors)");

            // Immediate destroy while async work is in-flight
            eg.replay(false);
        }
        ctx.sync_all();
        check_true(true, "R-01: ExecutableGraph destruction after async replay(false) safe");
    }

    // --- R-02: Persistent ReduceBF16 graphs (two separate graphs + two reduces in one graph) ---
    {
        DeviceArena io(ctx, 32 * 1024 * 1024);
        DeviceArena workA(ctx, 16 * 1024 * 1024);
        DeviceArena workB(ctx, 16 * 1024 * 1024);
        DeviceArena workDual(ctx, 16 * 1024 * 1024);

        const int R = 128, C1 = 128, C2 = 2048;
        std::vector<bf16> hIn1(R * C1), hIn2(R * C2);
        fill_bf16(hIn1, 741, -1.0f, 1.0f);
        fill_bf16(hIn2, 742, -1.0f, 1.0f);
        auto dIn1 = TensorView::make_2d(io.allocate(hIn1.size() * 2), R, C1, DType::BF16);
        auto dIn2 = TensorView::make_2d(io.allocate(hIn2.size() * 2), R, C2, DType::BF16);
        auto dOut1 = TensorView::make_1d(io.allocate(C1 * 2), C1, DType::BF16);
        auto dOut2 = TensorView::make_1d(io.allocate(C2 * 2), C2, DType::BF16);
        auto dDual1 = TensorView::make_1d(io.allocate(C1 * 2), C1, DType::BF16);
        auto dDual2 = TensorView::make_1d(io.allocate(C2 * 2), C2, DType::BF16);
        ctx.copy_sync(dIn1.data, hIn1.data(), dIn1.nbytes());
        ctx.copy_sync(dIn2.data, hIn2.data(), dIn2.nbytes());

        // Compile Graph A (small reduce), then Graph B (larger reduce), then force Context::scratch_buffer growth.
        GraphBuilder gbA(ctx, workA);
        gbA.reduce_bf16(gbA.bind_external(dIn1), 0, ReduceOp::Mean, false, gbA.bind_external(dOut1));
        auto exA = gbA.compile(true, true);

        GraphBuilder gbB(ctx, workB);
        gbB.reduce_bf16(gbB.bind_external(dIn2), 0, ReduceOp::Mean, false, gbB.bind_external(dOut2));
        auto exB = gbB.compile(true, true);

        // Force eager Context::scratch_buffer growth far beyond both graphs
        (void)ctx.scratch_buffer(4 * 1024 * 1024);

        // Also compile a single graph containing both small and large ReduceBF16
        GraphBuilder gbD(ctx, workDual);
        gbD.reduce_bf16(gbD.bind_external(dIn1), 0, ReduceOp::Mean, false, gbD.bind_external(dDual1));
        gbD.reduce_bf16(gbD.bind_external(dIn2), 0, ReduceOp::Mean, false, gbD.bind_external(dDual2));
        auto exD = gbD.compile(true, true);

        exB.replay(true);
        exA.replay(true);
        exD.replay(true);

        std::vector<bf16> o1(C1), o2(C2), du1(C1), du2(C2);
        ctx.copy_sync(o1.data(), dOut1.data, dOut1.nbytes());
        ctx.copy_sync(o2.data(), dOut2.data, dOut2.nbytes());
        ctx.copy_sync(du1.data(), dDual1.data, dDual1.nbytes());
        ctx.copy_sync(du2.data(), dDual2.data, dDual2.nbytes());
        int errs = 0;
        for (int c = 0; c < C1; ++c) {
            double s = 0.0;
            for (int r = 0; r < R; ++r) s += static_cast<float>(hIn1[r * C1 + c]);
            double ref = s / R;
            if (std::abs(static_cast<float>(o1[c]) - ref) > 2e-2) ++errs;
            if (std::abs(static_cast<float>(du1[c]) - ref) > 2e-2) ++errs;
        }
        for (int c = 0; c < C2; ++c) {
            double s = 0.0;
            for (int r = 0; r < R; ++r) s += static_cast<float>(hIn2[r * C2 + c]);
            double ref = s / R;
            if (std::abs(static_cast<float>(o2[c]) - ref) > 2e-2) ++errs;
            if (std::abs(static_cast<float>(du2[c]) - ref) > 2e-2) ++errs;
        }
        check_true(errs == 0, "R-02: Persistent ReduceBF16 graphs immune to scratch growth (0 errors)");
    }

    // --- G-02 & G-03: One-shot GraphBuilder guard + TensorView/DeviceArena negative input checks ---
    {
        DeviceArena arena(ctx, 1024 * 1024, 256);
        auto dA = TensorView::make_2d(arena.allocate(64 * 64 * 2), 64, 64, DType::BF16);
        auto dO = TensorView::make_2d(arena.allocate(64 * 64 * 2), 64, 64, DType::BF16);

        GraphBuilder gb(ctx, arena);
        auto ta = gb.bind_external(dA), to = gb.bind_external(dO);
        gb.silu_bf16(ta, to);
        auto ex = gb.compile(true, true);
        // resolved_tensor remains valid after compile()
        check_true(gb.resolved_tensor(to).data == dO.data, "G-02: resolved_tensor readable after compile()");
        bool threw_second_compile = false;
        try { (void)gb.compile(false, false); } catch (const AurexException&) { threw_second_compile = true; }
        check_true(threw_second_compile, "G-02: second compile() rejected");
        bool threw_post_add = false;
        try { (void)gb.silu_bf16(ta, to); } catch (const AurexException&) { threw_post_add = true; }
        check_true(threw_post_add, "G-02: op recording after compile() rejected");

        // Negative / invalid TensorView checks
        TensorView bad_neg = TensorView::make_2d(dA.data, -4, -4, DType::BF16);
        check_true(!bad_neg.valid() && bad_neg.numel() == 0, "G-03: negative 2D dims rejected");
        TensorView bad_ndim = dA;
        bad_ndim.ndim = 5;
        check_true(!bad_ndim.valid() && bad_ndim.numel() == 0, "G-03: ndim=5 rejected");

        bool threw_bad_align = false;
        try { (void)arena.allocate(64, 300); } catch (const AurexException&) { threw_bad_align = true; }
        check_true(threw_bad_align, "G-03: non-power-of-two alignment rejected");
        bool threw_over_align = false;
        try { (void)arena.allocate(64, 512); } catch (const AurexException&) { threw_over_align = true; }
        check_true(threw_over_align, "G-03: alignment > base_alignment rejected");
        bool threw_overflow = false;
        try { (void)arena.allocate(SIZE_MAX - 16, 256); } catch (const AurexException&) { threw_overflow = true; }
        check_true(threw_overflow, "G-03: arena size overflow rejected");
    }

    std::printf("  [PASS] Test E1 (G-01 / R-01 / R-02 / G-02 / G-03 All Safety & Lifetime Tests PASSED)\n");
}

// --- Test F1: CustomL0Node + SwiGLUGemmPackedBF16 + explicit FusedAddRmsNormBF16 (WP-4.1) ---
void test_f1_custom_l0_and_packed_swiglu(Context& ctx) {
    std::printf("[Test F1] CustomL0Node (barrier + Arena liveness + multi-replay) + SwiGLUGemmPackedBF16 + FusedAddRmsNormBF16...\n");
    DeviceArena arena(ctx, 32 * 1024 * 1024, 256);

    // 1. CustomL0Node between GEMM (virtual out) -> CustomL0Node (L0 memcpy into virtual out) -> RMSNorm
    {
        constexpr int M = 64, K = 64, N = 64;
        std::vector<bf16> hA(M * K), hB(K * N), hW(N), hRef(M * N), hGot(M * N);
        fill_bf16(hA, 701, -0.4f, 0.4f);
        fill_bf16(hB, 702, -0.4f, 0.4f);
        fill_bf16(hW, 703, 0.5f, 1.5f);

        auto dA = TensorView::make_2d(arena.allocate(hA.size() * 2), M, K, DType::BF16);
        auto dB = TensorView::make_2d(arena.allocate(hB.size() * 2), K, N, DType::BF16);
        auto dW = TensorView::make_1d(arena.allocate(hW.size() * 2), N, DType::BF16);
        auto dRef = TensorView::make_2d(arena.allocate(hRef.size() * 2), M, N, DType::BF16);
        auto dTmpRef = TensorView::make_2d(arena.allocate(hRef.size() * 2), M, N, DType::BF16);
        auto dOut = TensorView::make_2d(arena.allocate(hGot.size() * 2), M, N, DType::BF16);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dB.data, hB.data(), dB.nbytes());
        ctx.copy_sync(dW.data, hW.data(), dW.nbytes());

        // Eager reference: gemm -> rmsnorm
        gemm_bf16(ctx, dA, dB, dTmpRef);
        rmsnorm_bf16(ctx, dTmpRef, dW, dRef, 1e-6f);
        ctx.sycl_queue().wait_and_throw();
        ctx.copy_sync(hRef.data(), dRef.data, dRef.nbytes());

        // Graph with CustomL0Node bridging virtual Arena tensors (tMid -> tCopy) via L0 memcpy
        DeviceArena work(ctx, 4 * 1024 * 1024, 256);
        GraphBuilder gb(ctx, work);
        auto tA = gb.bind_external(dA);
        auto tB = gb.bind_external(dB);
        auto tW = gb.bind_external(dW);
        auto tOut = gb.bind_external(dOut);
        auto tMid = gb.gemm_bf16(tA, tB); // virtual arena tensor
        auto tCopy = gb.alloc_virtual_2d(M, N, DType::BF16);
        int callback_invocations = 0;
        gb.custom_l0_node(
            {tMid}, {tCopy},
            [&](ze_command_list_handle_t cl, const std::vector<void*>& ins, const std::vector<void*>& outs) {
                ++callback_invocations;
                check_true(ins.size() == 1 && outs.size() == 1 && ins[0] != nullptr && outs[0] != nullptr,
                           "F1: CustomL0Node resolved non-null Arena pointers");
                check_true(ins[0] != outs[0], "F1: CustomL0Node input and output Arena slots must be disjoint");
                const ze_result_t zr = zeCommandListAppendMemoryCopy(
                    cl, outs[0], ins[0], static_cast<size_t>(M) * N * sizeof(bf16), nullptr, 0, nullptr);
                check_true(zr == ZE_RESULT_SUCCESS, "F1: zeCommandListAppendMemoryCopy succeeded");
            },
            "custom_l0_copy");
        gb.rmsnorm_bf16(tCopy, tW, 1e-6f, tOut);

        ExecutableGraph g = gb.compile(true, true);
        check_true(callback_invocations == 1, "F1: CustomL0Node callback invoked exactly once during compile");
        check_true(g.stats().lowered_kernels == 3, "F1: CustomL0Node preserved as barrier (3 lowered kernels)");

        // Replay twice to verify zero-callback static command list replay
        g.replay(true);
        g.replay(true);
        check_true(callback_invocations == 1, "F1: replay must not re-invoke host callback");

        ctx.copy_sync(hGot.data(), dOut.data, dOut.nbytes());
        int errs = 0;
        for (size_t i = 0; i < hRef.size(); ++i) {
            if (std::abs(static_cast<float>(hGot[i]) - static_cast<float>(hRef[i])) > 1e-2f) ++errs;
        }
        check_true(errs == 0, "F1: CustomL0Node graph output matches eager reference");
    }

    // 2. GraphBuilder::swiglu_gemm_packed_bf16 vs eager swiglu_gemm_packed_bf16
    {
        constexpr int M = 128, K = 128, N = 128;
        std::vector<bf16> hA(M * K), hWgu(K * 2 * N), hRef(M * N), hGot(M * N);
        fill_bf16(hA, 801, -0.3f, 0.3f);
        fill_bf16(hWgu, 802, -0.3f, 0.3f);

        auto dA = TensorView::make_2d(arena.allocate(hA.size() * 2), M, K, DType::BF16);
        auto dWgu = TensorView::make_2d(arena.allocate(hWgu.size() * 2), K, 2 * N, DType::BF16);
        auto dRef = TensorView::make_2d(arena.allocate(hRef.size() * 2), M, N, DType::BF16);
        auto dGot = TensorView::make_2d(arena.allocate(hGot.size() * 2), M, N, DType::BF16);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dWgu.data, hWgu.data(), dWgu.nbytes());

        swiglu_gemm_packed_bf16(ctx, dA, dWgu, dRef);
        ctx.sycl_queue().wait_and_throw();
        ctx.copy_sync(hRef.data(), dRef.data, dRef.nbytes());

        DeviceArena work(ctx, 4 * 1024 * 1024, 256);
        GraphBuilder gb(ctx, work);
        auto tA = gb.bind_external(dA), tW = gb.bind_external(dWgu), tO = gb.bind_external(dGot);
        gb.swiglu_gemm_packed_bf16(tA, tW, tO);
        ExecutableGraph g = gb.compile(true, true);
        g.replay(true);
        ctx.copy_sync(hGot.data(), dGot.data, dGot.nbytes());

        int errs = 0;
        for (size_t i = 0; i < hRef.size(); ++i) {
            if (std::abs(static_cast<float>(hGot[i]) - static_cast<float>(hRef[i])) > 1e-2f) ++errs;
        }
        check_true(errs == 0, "F1: GraphBuilder::swiglu_gemm_packed_bf16 matches eager");
    }

    // 3. Explicit GraphBuilder::fused_add_rmsnorm_bf16 (in-place y_sum_out == x)
    {
        constexpr int R = 4, C = 256;
        std::vector<bf16> hX(R * C), hRes(R * C), hW(C), hSumRef(R * C), hNormRef(R * C), hSumGot(R * C), hNormGot(R * C);
        fill_bf16(hX, 901, -0.5f, 0.5f);
        fill_bf16(hRes, 902, -0.5f, 0.5f);
        fill_bf16(hW, 903, 0.5f, 1.5f);

        auto dX1 = TensorView::make_2d(arena.allocate(hX.size() * 2), R, C, DType::BF16);
        auto dX2 = TensorView::make_2d(arena.allocate(hX.size() * 2), R, C, DType::BF16);
        auto dRes = TensorView::make_2d(arena.allocate(hRes.size() * 2), R, C, DType::BF16);
        auto dW = TensorView::make_1d(arena.allocate(hW.size() * 2), C, DType::BF16);
        auto dNormRef = TensorView::make_2d(arena.allocate(hNormRef.size() * 2), R, C, DType::BF16);
        auto dNormGot = TensorView::make_2d(arena.allocate(hNormGot.size() * 2), R, C, DType::BF16);
        ctx.copy_sync(dX1.data, hX.data(), dX1.nbytes());
        ctx.copy_sync(dX2.data, hX.data(), dX2.nbytes());
        ctx.copy_sync(dRes.data, hRes.data(), dRes.nbytes());
        ctx.copy_sync(dW.data, hW.data(), dW.nbytes());

        fused_add_rmsnorm_bf16(ctx, dX1, dRes, dW, dX1, dNormRef, 1e-6f);
        ctx.sycl_queue().wait_and_throw();
        ctx.copy_sync(hSumRef.data(), dX1.data, dX1.nbytes());
        ctx.copy_sync(hNormRef.data(), dNormRef.data, dNormRef.nbytes());

        DeviceArena work(ctx, 4 * 1024 * 1024, 256);
        GraphBuilder gb(ctx, work);
        auto tX = gb.bind_external(dX2), tRes = gb.bind_external(dRes), tW = gb.bind_external(dW), tN = gb.bind_external(dNormGot);
        gb.fused_add_rmsnorm_bf16(tX, tRes, tW, 1e-6f, tX, tN);
        ExecutableGraph g = gb.compile(true, true);
        g.replay(true);
        ctx.copy_sync(hSumGot.data(), dX2.data, dX2.nbytes());
        ctx.copy_sync(hNormGot.data(), dNormGot.data, dNormGot.nbytes());

        int errs = 0;
        for (size_t i = 0; i < hSumRef.size(); ++i) {
            if (hSumGot[i] != hSumRef[i] || hNormGot[i] != hNormRef[i]) ++errs;
        }
        check_true(errs == 0, "F1: GraphBuilder::fused_add_rmsnorm_bf16 bitwise matches eager");
    }

    std::printf("  [PASS] Test F1 (CustomL0Node + SwiGLUGemmPackedBF16 + FusedAddRmsNormBF16: 0 errors)\n");
}

// --- Test F2: Zero-Rebuild Dynamic-Control Autoregressive Decode Graph (WP-4.2 Foundation) ---
void test_f2_dynamic_decode_graph(Context& ctx) {
    std::printf("[Test F2] Dynamic-Control Decode Graph (Embedding + PrepareQKV + SDPA_Ctrl + GateUpSwiGLU, 3 steps, 0 rebuilds)...\n");
    constexpr int V = 16, H = 128, Hq = 2, Hkv = 1, D = 128, FF = 256, MaxSeq = 16;
    constexpr int QD = Hq * D, KVD = Hkv * D, QKVD = QD + 2 * KVD;
    constexpr float eps = 1e-6f;

    DeviceArena arena(ctx, 16 * 1024 * 1024, 256);
    std::vector<bf16> hEmbed(V * H), hLn1(H), hLn2(H), hLnF(H), hQN(D), hKN(D);
    std::vector<bf16> hWqkv(QKVD * H), hWo(H * QD), hWgu(2 * FF * H), hWd(H * FF), hWlm(V * H);
    std::vector<float> hRope(D / 2);
    fill_bf16(hEmbed, 1001, -0.3f, 0.3f);
    fill_bf16(hLn1, 1002, 0.8f, 1.2f);
    fill_bf16(hLn2, 1003, 0.8f, 1.2f);
    fill_bf16(hLnF, 1004, 0.8f, 1.2f);
    fill_bf16(hQN, 1005, 0.8f, 1.2f);
    fill_bf16(hKN, 1006, 0.8f, 1.2f);
    fill_bf16(hWqkv, 1007, -0.15f, 0.15f);
    fill_bf16(hWo, 1008, -0.15f, 0.15f);
    fill_bf16(hWgu, 1009, -0.15f, 0.15f);
    fill_bf16(hWd, 1010, -0.15f, 0.15f);
    fill_bf16(hWlm, 1011, -0.15f, 0.15f);
    for (int d = 0; d < D / 2; ++d) {
        hRope[d] = 1.0f / std::pow(1000000.0f, static_cast<float>(2 * d) / static_cast<float>(D));
    }

    auto alloc_upload_2d = [&](const std::vector<bf16>& h, int64_t r, int64_t c, BLayout lay = BLayout::RowMajor) {
        auto v = TensorView::make_2d(arena.allocate(h.size() * 2), r, c, DType::BF16, lay);
        ctx.copy_sync(v.data, h.data(), v.nbytes());
        return v;
    };
    auto alloc_upload_1d = [&](const std::vector<bf16>& h) {
        auto v = TensorView::make_1d(arena.allocate(h.size() * 2), static_cast<int64_t>(h.size()), DType::BF16);
        ctx.copy_sync(v.data, h.data(), v.nbytes());
        return v;
    };

    auto dEmbed = alloc_upload_2d(hEmbed, V, H);
    auto dLn1 = alloc_upload_1d(hLn1), dLn2 = alloc_upload_1d(hLn2), dLnF = alloc_upload_1d(hLnF);
    auto dQN = alloc_upload_1d(hQN), dKN = alloc_upload_1d(hKN);
    auto dWqkv = alloc_upload_2d(hWqkv, QKVD, H, BLayout::ColMajorNT);
    auto dWo = alloc_upload_2d(hWo, H, QD, BLayout::ColMajorNT);
    auto dWgu = alloc_upload_2d(hWgu, 2 * FF, H, BLayout::ColMajorNT);
    auto dWd = alloc_upload_2d(hWd, H, FF, BLayout::ColMajorNT);
    auto dWlm = alloc_upload_2d(hWlm, V, H, BLayout::ColMajorNT);
    auto dRope = TensorView::make_1d(arena.allocate(hRope.size() * 4), D / 2, DType::F32);
    ctx.copy_sync(dRope.data, hRope.data(), dRope.nbytes());

    auto dTok = TensorView::make_1d(arena.allocate(4), 1, DType::I32);
    auto dKc = TensorView::make_3d(arena.allocate(static_cast<size_t>(Hkv) * MaxSeq * D * 2), Hkv, MaxSeq, D, DType::BF16);
    auto dVc = TensorView::make_3d(arena.allocate(static_cast<size_t>(Hkv) * MaxSeq * D * 2), Hkv, MaxSeq, D, DType::BF16);
    auto dLogits = TensorView::make_2d(arena.allocate(V * 2), 1, V, DType::BF16);
    ctx.sycl_queue().memset(dKc.data, 0, dKc.nbytes());
    ctx.sycl_queue().memset(dVc.data, 0, dVc.nbytes());
    ctx.sycl_queue().wait_and_throw();

    DeviceArena work(ctx, 4 * 1024 * 1024, 256);
    GraphBuilder gb(ctx, work);
    auto tEmbed = gb.bind_external(dEmbed), tTok = gb.bind_external(dTok);
    auto tLn1 = gb.bind_external(dLn1), tLn2 = gb.bind_external(dLn2), tLnF = gb.bind_external(dLnF);
    auto tQN = gb.bind_external(dQN), tKN = gb.bind_external(dKN), tRope = gb.bind_external(dRope);
    auto tWqkv = gb.bind_external(dWqkv), tWo = gb.bind_external(dWo);
    auto tWgu = gb.bind_external(dWgu), tWd = gb.bind_external(dWd), tWlm = gb.bind_external(dWlm);
    auto tKc = gb.bind_external(dKc), tVc = gb.bind_external(dVc), tLogits = gb.bind_external(dLogits);

    auto tHidden = gb.embedding_lookup_bf16(tEmbed, tTok);
    auto tNormed = gb.rmsnorm_bf16(tHidden, tLn1, eps);
    auto tQkv = gb.gemv_bf16(tWqkv, tNormed);
    auto tQ = gb.decode_prepare_qkv_bf16_ctrl(tQkv, tQN, tKN, tRope, tKc, tVc, Hq, Hkv, D, eps);
    auto tAttn = gb.sdpa_decode_bf16_ctrl(tQ, tKc, tVc, Hq, Hkv, MaxSeq);
    auto tO = gb.gemv_bf16(tWo, tAttn);
    auto tNorm2 = gb.fused_add_rmsnorm_bf16(tHidden, tO, tLn2, eps, tHidden);
    auto tGu = gb.gemv_bf16(tWgu, tNorm2);
    auto tAct = gb.fused_gate_up_swiglu_bf16(tGu);
    auto tDown = gb.gemv_bf16(tWd, tAct);
    auto tNormF = gb.fused_add_rmsnorm_bf16(tHidden, tDown, tLnF, eps, tHidden);
    gb.gemv_bf16(tWlm, tNormF, tLogits);

    ExecutableGraph g = gb.compile(true, true);
    check_true(g.device_control_ptr() != nullptr, "F2: GraphControl allocated");

    // Step through 3 autoregressive positions without recompiling!
    const int32_t tokens[3] = {2, 7, 11};
    std::vector<std::vector<float>> ref_k(MaxSeq, std::vector<float>(Hkv * D, 0.0f));
    std::vector<std::vector<float>> ref_v(MaxSeq, std::vector<float>(Hkv * D, 0.0f));

    for (int step = 0; step < 3; ++step) {
        ctx.copy_sync(dTok.data, &tokens[step], sizeof(int32_t));
        GraphControl ctrl{};
        ctrl.step = step;
        ctrl.seq_len = step + 1;
        g.update_control(ctrl);
        g.replay(true);

        std::vector<bf16> hLogits(V);
        ctx.copy_sync(hLogits.data(), dLogits.data, dLogits.nbytes());

        // CPU reference for this step
        std::vector<float> hid(H);
        for (int i = 0; i < H; ++i) hid[i] = static_cast<float>(hEmbed[tokens[step] * H + i]);
        auto cpu_rms = [&](const std::vector<float>& x, const std::vector<bf16>& w) {
            float ss = 0.0f;
            for (float v : x) ss += v * v;
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(x.size()) + eps);
            std::vector<float> y(x.size());
            for (size_t i = 0; i < x.size(); ++i) y[i] = static_cast<float>(bf16(x[i] * inv * static_cast<float>(w[i])));
            return y;
        };
        auto cpu_gemv = [](const std::vector<bf16>& W, int N_out, int K_in, const std::vector<float>& x) {
            std::vector<float> y(N_out, 0.0f);
            for (int n = 0; n < N_out; ++n) {
                double s = 0.0;
                for (int k = 0; k < K_in; ++k) s += static_cast<float>(W[n * K_in + k]) * x[k];
                y[n] = static_cast<float>(bf16(static_cast<float>(s)));
            }
            return y;
        };

        auto n1 = cpu_rms(hid, hLn1);
        auto qkv = cpu_gemv(hWqkv, QKVD, H, n1);
        std::vector<float> q_rot(QD);
        for (int h = 0; h < Hq; ++h) {
            std::vector<float> qh(qkv.begin() + h * D, qkv.begin() + (h + 1) * D);
            qh = cpu_rms(qh, hQN);
            for (int d = 0; d < D / 2; ++d) {
                const float ang = static_cast<float>(step) * hRope[d];
                const float c = std::cos(ang), s = std::sin(ang);
                q_rot[h * D + d] = qh[d] * c - qh[d + D / 2] * s;
                q_rot[h * D + d + D / 2] = qh[d + D / 2] * c + qh[d] * s;
            }
        }
        for (int h = 0; h < Hkv; ++h) {
            std::vector<float> kh(qkv.begin() + QD + h * D, qkv.begin() + QD + (h + 1) * D);
            kh = cpu_rms(kh, hKN);
            for (int d = 0; d < D / 2; ++d) {
                const float ang = static_cast<float>(step) * hRope[d];
                const float c = std::cos(ang), s = std::sin(ang);
                ref_k[step][h * D + d] = kh[d] * c - kh[d + D / 2] * s;
                ref_k[step][h * D + d + D / 2] = kh[d + D / 2] * c + kh[d] * s;
                ref_v[step][h * D + d] = qkv[QD + KVD + h * D + d];
                ref_v[step][h * D + d + D / 2] = qkv[QD + KVD + h * D + d + D / 2];
            }
        }
        std::vector<float> attn(QD, 0.0f);
        const float sc = 1.0f / std::sqrt(static_cast<float>(D));
        for (int h = 0; h < Hq; ++h) {
            const int kvh = h / (Hq / Hkv);
            std::vector<double> scores(step + 1);
            double mx = -1e30;
            for (int t = 0; t <= step; ++t) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += q_rot[h * D + d] * ref_k[t][kvh * D + d];
                scores[t] = dot * sc;
                mx = std::max(mx, scores[t]);
            }
            double denom = 0.0;
            for (int t = 0; t <= step; ++t) { scores[t] = std::exp(scores[t] - mx); denom += scores[t]; }
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int t = 0; t <= step; ++t) acc += (scores[t] / denom) * ref_v[t][kvh * D + d];
                attn[h * D + d] = static_cast<float>(bf16(static_cast<float>(acc)));
            }
        }
        auto o_out = cpu_gemv(hWo, H, QD, attn);
        for (int i = 0; i < H; ++i) hid[i] += o_out[i];
        auto n2 = cpu_rms(hid, hLn2);
        auto gu = cpu_gemv(hWgu, 2 * FF, H, n2);
        std::vector<float> act(FF);
        for (int i = 0; i < FF; ++i) {
            const float gv = gu[i];
            act[i] = static_cast<float>(bf16((gv / (1.0f + std::exp(-gv))) * gu[FF + i]));
        }
        auto down = cpu_gemv(hWd, H, FF, act);
        for (int i = 0; i < H; ++i) hid[i] += down[i];
        auto nf = cpu_rms(hid, hLnF);
        auto ref_logits = cpu_gemv(hWlm, V, H, nf);

        int errs = 0;
        for (int v = 0; v < V; ++v) {
            const float got = static_cast<float>(hLogits[v]);
            const float tol = 0.08f + 0.04f * std::abs(ref_logits[v]);
            if (std::abs(got - ref_logits[v]) > tol || std::isnan(got)) ++errs;
        }
        check_true(errs == 0, "F2: dynamic decode graph step logits match CPU reference");
    }
    std::printf("  [PASS] Test F2 (Dynamic-Control 3-step Autoregressive Decode Graph: 0 errors, arena=%zu B)\n",
                g.stats().arena_bytes_used);
}

// --- Test F3: Hybrid Decode Graph (Grouped GDN + Gated Full-Attn Partial RoPE + Fused BF16 SwiGLU GEMV, 4 steps, 0 rebuilds) ---
void test_f3_hybrid_decode_graph(Context& ctx) {
    std::printf("[Test F3] Hybrid Decode Graph (Grouped GDN + Gated FullAttn PartialRoPE + GemvBf16GateUpSwiGLU, 4 steps, 0 rebuilds)...\n");
    constexpr int V = 16, H = 128, FF = 256, MaxSeq = 16;
    // Layer 0: Grouped DeltaNet (q_heads=1, v_heads=2, head_dim=128, kernel=4, conv_rows=3)
    constexpr int LqH = 1, LvH = 2, LD = 128;
    constexpr int LQkvD = (2 * LqH + LvH) * LD; // 512
    constexpr int LZD = LvH * LD;               // 256
    constexpr int LAllD = LQkvD + LZD + 2 * LvH; // 772
    // Layer 1: Gated Full Attention (Hq=2, Hkv=1, D=256, rotary_dim=64)
    constexpr int FHq = 2, FHkv = 1, FD = 256, FRot = 64;
    constexpr int FQD = FHq * FD, FKVD = FHkv * FD;
    constexpr int FQkvD = 2 * FQD + 2 * FKVD; // 1536
    constexpr float eps = 1e-6f;
    constexpr float theta = 10000000.0f;

    DeviceArena arena(ctx, 16 * 1024 * 1024, 256);
    std::vector<bf16> hEmbed(V * H), hLn0a(H), hLn0b(H), hLn1a(H), hLn1b(H), hLnF(H);
    std::vector<bf16> hWlinAll(LAllD * H), hWlinO(H * LZD), hWgu0(2 * FF * H), hWd0(H * FF);
    std::vector<bf16> hConvW(LQkvD * 4), hDtBias(LvH);
    std::vector<float> hNormW(LD), hALog(LvH);
    std::vector<bf16> hWqkv(FQkvD * H), hWo(H * FQD), hQN(FD), hKN(FD), hWgu1(2 * FF * H), hWd1(H * FF), hWlm(V * H);

    fill_bf16(hEmbed, 2001, -0.3f, 0.3f);
    fill_bf16(hLn0a, 2002, 0.8f, 1.2f);
    fill_bf16(hLn0b, 2003, 0.8f, 1.2f);
    fill_bf16(hLn1a, 2004, 0.8f, 1.2f);
    fill_bf16(hLn1b, 2005, 0.8f, 1.2f);
    fill_bf16(hLnF, 2006, 0.8f, 1.2f);
    fill_bf16(hWlinAll, 2007, -0.12f, 0.12f);
    fill_bf16(hWlinO, 2008, -0.12f, 0.12f);
    fill_bf16(hWgu0, 2009, -0.12f, 0.12f);
    fill_bf16(hWd0, 2010, -0.12f, 0.12f);
    fill_bf16(hConvW, 2011, -0.25f, 0.25f);
    fill_bf16(hDtBias, 2012, -0.5f, 0.5f);
    fill_f32(hNormW, 2013, 0.8f, 1.2f);
    fill_f32(hALog, 2014, -1.0f, 0.5f);
    fill_bf16(hWqkv, 2015, -0.12f, 0.12f);
    fill_bf16(hWo, 2016, -0.12f, 0.12f);
    fill_bf16(hQN, 2017, 0.8f, 1.2f);
    fill_bf16(hKN, 2018, 0.8f, 1.2f);
    fill_bf16(hWgu1, 2019, -0.12f, 0.12f);
    fill_bf16(hWd1, 2020, -0.12f, 0.12f);
    fill_bf16(hWlm, 2021, -0.12f, 0.12f);

    auto up2d = [&](const std::vector<bf16>& h, int64_t r, int64_t c, BLayout lay = BLayout::RowMajor) {
        auto v = TensorView::make_2d(arena.allocate(h.size() * 2), r, c, DType::BF16, lay);
        ctx.copy_sync(v.data, h.data(), v.nbytes());
        return v;
    };
    auto up1d_bf16 = [&](const std::vector<bf16>& h) {
        auto v = TensorView::make_1d(arena.allocate(h.size() * 2), static_cast<int64_t>(h.size()), DType::BF16);
        ctx.copy_sync(v.data, h.data(), v.nbytes());
        return v;
    };
    auto up1d_f32 = [&](const std::vector<float>& h) {
        auto v = TensorView::make_1d(arena.allocate(h.size() * 4), static_cast<int64_t>(h.size()), DType::F32);
        ctx.copy_sync(v.data, h.data(), v.nbytes());
        return v;
    };

    auto dEmbed = up2d(hEmbed, V, H);
    auto dLn0a = up1d_bf16(hLn0a), dLn0b = up1d_bf16(hLn0b);
    auto dLn1a = up1d_bf16(hLn1a), dLn1b = up1d_bf16(hLn1b), dLnF = up1d_bf16(hLnF);
    auto dWlinAll = up2d(hWlinAll, LAllD, H, BLayout::ColMajorNT);
    auto dWlinO = up2d(hWlinO, H, LZD, BLayout::ColMajorNT);
    auto dWgu0 = up2d(hWgu0, 2 * FF, H, BLayout::ColMajorNT);
    auto dWd0 = up2d(hWd0, H, FF, BLayout::ColMajorNT);
    auto dConvW = up2d(hConvW, LQkvD, 4);
    auto dNormW = up1d_f32(hNormW), dALog = up1d_f32(hALog), dDtBias = up1d_bf16(hDtBias);
    auto dWqkv = up2d(hWqkv, FQkvD, H, BLayout::ColMajorNT);
    auto dWo = up2d(hWo, H, FQD, BLayout::ColMajorNT);
    auto dQN = up1d_bf16(hQN), dKN = up1d_bf16(hKN);
    auto dWgu1 = up2d(hWgu1, 2 * FF, H, BLayout::ColMajorNT);
    auto dWd1 = up2d(hWd1, H, FF, BLayout::ColMajorNT);
    auto dWlm = up2d(hWlm, V, H, BLayout::ColMajorNT);

    // Graph-owned persistent states vs Eager reference states
    auto alloc_zero = [&](size_t bytes) {
        void* p = arena.allocate(bytes, 256);
        ctx.sycl_queue().memset(p, 0, bytes);
        return p;
    };
    auto dTok = TensorView::make_1d(arena.allocate(4), 1, DType::I32);
    auto dStateG = TensorView::make_3d(alloc_zero(static_cast<size_t>(LvH) * LD * LD * 4), LvH, LD, LD, DType::F32);
    auto dConvSG = TensorView::make_2d(alloc_zero(static_cast<size_t>(3) * LQkvD * 4), 3, LQkvD, DType::F32);
    auto dKcG = TensorView::make_3d(alloc_zero(static_cast<size_t>(FHkv) * MaxSeq * FD * 2), FHkv, MaxSeq, FD, DType::BF16);
    auto dVcG = TensorView::make_3d(alloc_zero(static_cast<size_t>(FHkv) * MaxSeq * FD * 2), FHkv, MaxSeq, FD, DType::BF16);
    auto dLogitsG = TensorView::make_2d(arena.allocate(V * 2), 1, V, DType::BF16);

    auto dStateE = TensorView::make_3d(alloc_zero(static_cast<size_t>(LvH) * LD * LD * 4), LvH, LD, LD, DType::F32);
    auto dConvSE = TensorView::make_2d(alloc_zero(static_cast<size_t>(3) * LQkvD * 4), 3, LQkvD, DType::F32);
    auto dKcE = TensorView::make_3d(alloc_zero(static_cast<size_t>(FHkv) * MaxSeq * FD * 2), FHkv, MaxSeq, FD, DType::BF16);
    auto dVcE = TensorView::make_3d(alloc_zero(static_cast<size_t>(FHkv) * MaxSeq * FD * 2), FHkv, MaxSeq, FD, DType::BF16);
    auto dHidE = TensorView::make_2d(arena.allocate(H * 2), 1, H, DType::BF16);
    auto dNormE = TensorView::make_2d(arena.allocate(H * 2), 1, H, DType::BF16);
    auto dLinAllE = TensorView::make_2d(arena.allocate(LAllD * 2), 1, LAllD, DType::BF16);
    auto dLinOutE = TensorView::make_2d(arena.allocate(LZD * 2), 1, LZD, DType::BF16);
    auto dResTmpE = TensorView::make_2d(arena.allocate(H * 2), 1, H, DType::BF16);
    auto dActE = TensorView::make_2d(arena.allocate(FF * 2), 1, FF, DType::BF16);
    auto dFQkvE = TensorView::make_2d(arena.allocate(FQkvD * 2), 1, FQkvD, DType::BF16);
    auto dQE = TensorView::make_2d(arena.allocate(FQD * 2), 1, FQD, DType::BF16);
    auto dGateE = TensorView::make_2d(arena.allocate(FQD * 2), 1, FQD, DType::BF16);
    auto dAttnE = TensorView::make_2d(arena.allocate(FQD * 2), 1, FQD, DType::BF16);
    auto dLogitsE = TensorView::make_2d(arena.allocate(V * 2), 1, V, DType::BF16);
    ctx.sycl_queue().wait_and_throw();

    // Compile Hybrid Graph
    DeviceArena work(ctx, 4 * 1024 * 1024, 256);
    GraphBuilder gb(ctx, work);
    auto tEmbed = gb.bind_external(dEmbed), tTok = gb.bind_external(dTok);
    auto tLn0a = gb.bind_external(dLn0a), tLn0b = gb.bind_external(dLn0b);
    auto tLn1a = gb.bind_external(dLn1a), tLn1b = gb.bind_external(dLn1b), tLnF = gb.bind_external(dLnF);
    auto tWlinAll = gb.bind_external(dWlinAll), tWlinO = gb.bind_external(dWlinO);
    auto tWgu0 = gb.bind_external(dWgu0), tWd0 = gb.bind_external(dWd0);
    auto tConvW = gb.bind_external(dConvW), tNormW = gb.bind_external(dNormW);
    auto tALog = gb.bind_external(dALog), tDtBias = gb.bind_external(dDtBias);
    auto tState = gb.bind_external(dStateG), tConvS = gb.bind_external(dConvSG);
    auto tWqkv = gb.bind_external(dWqkv), tWo = gb.bind_external(dWo);
    auto tQN = gb.bind_external(dQN), tKN = gb.bind_external(dKN);
    auto tKc = gb.bind_external(dKcG), tVc = gb.bind_external(dVcG);
    auto tWgu1 = gb.bind_external(dWgu1), tWd1 = gb.bind_external(dWd1), tWlm = gb.bind_external(dWlm);
    auto tLogits = gb.bind_external(dLogitsG);

    auto tHidden = gb.embedding_lookup_bf16(tEmbed, tTok);
    auto tNorm = gb.rmsnorm_bf16(tHidden, tLn0a, eps);
    // Layer 0: DeltaNet + FFN
    auto tLinAll = gb.gemv_bf16(tWlinAll, tNorm);
    auto tLinOut = gb.gdn_decode_bf16_ctrl(tLinAll, tConvW, tNormW, tALog, tDtBias, tState, tConvS, LqH, LvH, eps);
    auto tO0 = gb.gemv_bf16(tWlinO, tLinOut);
    tNorm = gb.fused_add_rmsnorm_bf16(tHidden, tO0, tLn0b, eps, tHidden);
    auto tAct0 = gb.gemv_bf16_gate_up_swiglu(tWgu0, tNorm);
    auto tDown0 = gb.gemv_bf16(tWd0, tAct0);
    tNorm = gb.fused_add_rmsnorm_bf16(tHidden, tDown0, tLn1a, eps, tHidden);
    // Layer 1: Gated Full Attention (Partial RoPE) + FFN
    auto tFQkv = gb.gemv_bf16(tWqkv, tNorm);
    auto tGate = gb.alloc_virtual_2d(1, FQD, DType::BF16);
    auto tQ = gb.decode_prepare_qgkv_partial_bf16_ctrl(
        tFQkv, tQN, tKN, tKc, tVc, tGate, FHq, FHkv, FD, FRot, theta, eps);
    auto tAttn = gb.sdpa_decode_bf16_ctrl(tQ, tKc, tVc, FHq, FHkv, MaxSeq);
    auto tGated = gb.sigmoid_mul_bf16(tAttn, tGate, tAttn);
    auto tO1 = gb.gemv_bf16(tWo, tGated);
    tNorm = gb.fused_add_rmsnorm_bf16(tHidden, tO1, tLn1b, eps, tHidden);
    auto tAct1 = gb.gemv_bf16_gate_up_swiglu(tWgu1, tNorm);
    auto tDown1 = gb.gemv_bf16(tWd1, tAct1);
    tNorm = gb.fused_add_rmsnorm_bf16(tHidden, tDown1, tLnF, eps, tHidden);
    gb.gemv_bf16(tWlm, tNorm, tLogits);

    ExecutableGraph g = gb.compile(true, false);
    check_true(g.device_control_ptr() != nullptr, "F3: Hybrid GraphControl allocated");

    // Step through 4 autoregressive positions (wraps conv_head 0->1->2->0!) and verify BITWISE match vs eager!
    const int32_t tokens[4] = {1, 5, 9, 13};
    for (int step = 0; step < 4; ++step) {
        const int conv_head = step % 3;
        ctx.copy_sync(dTok.data, &tokens[step], sizeof(int32_t));
        GraphControl ctrl{};
        ctrl.step = step;
        ctrl.seq_len = step + 1;
        ctrl.slots[0] = conv_head;
        g.update_control(ctrl);
        g.replay(true);

        // Eager reference using symmetric Aurex eager APIs
        ctx.copy_sync(dHidE.data, hEmbed.data() + static_cast<size_t>(tokens[step]) * H, H * sizeof(bf16));
        rmsnorm_bf16(ctx, dHidE, dLn0a, dNormE, eps);
        gemv_bf16(ctx, dWlinAll, dNormE, dLinAllE);
        gdn_decode_bf16(ctx, dLinAllE, dConvW, dNormW, dALog, dDtBias, dStateE, dConvSE, dLinOutE, conv_head, LqH, LvH, eps);
        gemv_bf16(ctx, dWlinO, dLinOutE, dResTmpE);
        fused_add_rmsnorm_bf16(ctx, dHidE, dResTmpE, dLn0b, dHidE, dNormE, eps);
        gemv_bf16_gate_up_swiglu(ctx, dWgu0, dNormE, dActE);
        gemv_bf16(ctx, dWd0, dActE, dResTmpE);
        fused_add_rmsnorm_bf16(ctx, dHidE, dResTmpE, dLn1a, dHidE, dNormE, eps);
        gemv_bf16(ctx, dWqkv, dNormE, dFQkvE);
        decode_prepare_qgkv_partial_bf16(ctx, dFQkvE, dQN, dKN, dKcE, dVcE, dQE, dGateE, step, FHq, FHkv, FD, FRot, theta, eps);
        sdpa_decode_bf16(ctx, dQE, dKcE, dVcE, dAttnE, FHq, FHkv, step + 1, MaxSeq);
        sigmoid_mul_bf16(ctx, dAttnE, dGateE, dAttnE);
        gemv_bf16(ctx, dWo, dAttnE, dResTmpE);
        fused_add_rmsnorm_bf16(ctx, dHidE, dResTmpE, dLn1b, dHidE, dNormE, eps);
        gemv_bf16_gate_up_swiglu(ctx, dWgu1, dNormE, dActE);
        gemv_bf16(ctx, dWd1, dActE, dResTmpE);
        fused_add_rmsnorm_bf16(ctx, dHidE, dResTmpE, dLnF, dHidE, dNormE, eps);
        gemv_bf16(ctx, dWlm, dNormE, dLogitsE);
        ctx.sycl_queue().wait_and_throw();

        std::vector<bf16> hG(V), hE(V);
        ctx.copy_sync(hG.data(), dLogitsG.data, dLogitsG.nbytes());
        ctx.copy_sync(hE.data(), dLogitsE.data, dLogitsE.nbytes());
        int errs = 0;
        for (int v = 0; v < V; ++v) {
            if (hG[v] != hE[v]) ++errs;
        }
        check_true(errs == 0, "F3: Hybrid decode graph step logits BITWISE match eager");
    }
    std::printf("  [PASS] Test F3 (Hybrid 4-step Grouped GDN + Gated FullAttn Decode Graph: 0 bitwise errors, arena=%zu B)\n",
                g.stats().arena_bytes_used);
}

// =========================================================================
// Test F4: Review P0 Regressions
//   - P0-1: Generic BF16 SDPA decode (non-64/128/256 head_dim=48) SLM barrier
//   - P0-2: fused_add_rmsnorm_bf16 auto-allocating both y_sum_out & norm_out
//   - P0-3: Pass 1a barrier across CustomL0Node overwriting a virtual tensor
// =========================================================================
void test_f4_review_p0_regressions(Context& ctx) {
    std::printf("[Test F4] Review P0 Regressions (Generic SDPA SLM, Auto-Alloc AddRmsNorm, CustomL0Node Pass 1 Barrier)...\n");

    // 1. Generic BF16 SDPA decode (head_dim=48, seq_len=96, GQA 4:2)
    {
        DeviceArena io(ctx, 4 * 1024 * 1024);
        const int Hq = 4, Hkv = 2, D = 48, S = 96, Cap = 128;
        std::vector<bf16> hQ(Hq * D), hK(Hkv * Cap * D), hV(Hkv * Cap * D);
        fill_bf16(hQ, 9101, -0.5f, 0.5f);
        fill_bf16(hK, 9102, -0.5f, 0.5f);
        fill_bf16(hV, 9103, -0.5f, 0.5f);
        auto dQ = TensorView::make_2d(io.allocate(hQ.size() * 2), 1, Hq * D, DType::BF16);
        auto dK = TensorView::make_3d(io.allocate(hK.size() * 2), Hkv, Cap, D, DType::BF16);
        auto dV = TensorView::make_3d(io.allocate(hV.size() * 2), Hkv, Cap, D, DType::BF16);
        auto dO = TensorView::make_2d(io.allocate(Hq * D * 2), 1, Hq * D, DType::BF16);
        ctx.copy_sync(dQ.data, hQ.data(), dQ.nbytes());
        ctx.copy_sync(dK.data, hK.data(), dK.nbytes());
        ctx.copy_sync(dV.data, hV.data(), dV.nbytes());

        sdpa_decode_bf16(ctx, dQ, dK, dV, dO, Hq, Hkv, S, Cap, 0.0f);
        ctx.sycl_queue().wait_and_throw();
        std::vector<bf16> hO(Hq * D);
        ctx.copy_sync(hO.data(), dO.data, dO.nbytes());

        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        int errs = 0;
        for (int h = 0; h < Hq; ++h) {
            const int kvh = h / (Hq / Hkv);
            std::vector<float> scores(S);
            float m = -1e30f;
            for (int t = 0; t < S; ++t) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) {
                    dot += static_cast<float>(hQ[h * D + d]) *
                           static_cast<float>(hK[(kvh * Cap + t) * D + d]);
                }
                scores[t] = dot * scale;
                m = std::max(m, scores[t]);
            }
            float sum = 0.0f;
            for (int t = 0; t < S; ++t) {
                scores[t] = std::exp(scores[t] - m);
                sum += scores[t];
            }
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int t = 0; t < S; ++t) {
                    acc += (scores[t] / sum) * static_cast<float>(hV[(kvh * Cap + t) * D + d]);
                }
                const float got = static_cast<float>(hO[h * D + d]);
                if (std::isnan(got) || std::abs(got - acc) > 2e-2f + 2e-2f * std::abs(acc)) ++errs;
            }
        }
        check_true(errs == 0, "F4-1: Generic BF16 SDPA decode (D=48) matches reference");
    }

    // 2. fused_add_rmsnorm_bf16 auto-allocating both outputs under vector growth
    {
        DeviceArena io(ctx, 4 * 1024 * 1024);
        DeviceArena work(ctx, 4 * 1024 * 1024);
        const int N = 64;
        std::vector<bf16> hX(N), hR(N), hW(N);
        fill_bf16(hX, 9201, -0.5f, 0.5f);
        fill_bf16(hR, 9202, -0.5f, 0.5f);
        fill_bf16(hW, 9203, 0.5f, 1.5f);
        auto dX = TensorView::make_2d(io.allocate(N * 2), 1, N, DType::BF16);
        auto dR = TensorView::make_2d(io.allocate(N * 2), 1, N, DType::BF16);
        auto dW = TensorView::make_1d(io.allocate(N * 2), N, DType::BF16);
        auto dOut = TensorView::make_2d(io.allocate(N * 2), 1, N, DType::BF16);
        ctx.copy_sync(dX.data, hX.data(), dX.nbytes());
        ctx.copy_sync(dR.data, hR.data(), dR.nbytes());
        ctx.copy_sync(dW.data, hW.data(), dW.nbytes());

        GraphBuilder gb(ctx, work);
        auto tX = gb.bind_external(dX);
        auto tR = gb.bind_external(dR);
        auto tW = gb.bind_external(dW);
        auto tOut = gb.bind_external(dOut);
        // Trigger multiple auto-allocations so tensors_ reallocates across ensure_out_like calls.
        TensorId cur = tX;
        for (int i = 0; i < 16; ++i) {
            cur = gb.fused_add_rmsnorm_bf16(cur, tR, tW, 1e-6f, TensorId{});
        }
        gb.silu_bf16(cur, tOut);
        ExecutableGraph ex = gb.compile(true, false);
        ex.replay(true);
        std::vector<bf16> hOut(N);
        ctx.copy_sync(hOut.data(), dOut.data, dOut.nbytes());
        int nan_cnt = 0;
        for (auto v : hOut) if (std::isnan(static_cast<float>(v))) ++nan_cnt;
        check_true(nan_cnt == 0, "F4-2: Auto-alloc fused_add_rmsnorm_bf16 produces finite output");
    }

    // 3. Pass 1a must NOT fuse GEMM -> CustomL0Node(overwrites t) -> SiLU(reads t)
    {
        DeviceArena io(ctx, 4 * 1024 * 1024);
        DeviceArena work(ctx, 4 * 1024 * 1024);
        const int M = 16, K = 32, N = 32;
        std::vector<bf16> hA(M * K, bf16(0.25f)), hB(K * N, bf16(0.25f)), hFill(M * N, bf16(2.0f));
        auto dA = TensorView::make_2d(io.allocate(hA.size() * 2), M, K, DType::BF16);
        auto dB = TensorView::make_2d(io.allocate(hB.size() * 2), K, N, DType::BF16);
        auto dFill = TensorView::make_2d(io.allocate(hFill.size() * 2), M, N, DType::BF16);
        auto dOut = TensorView::make_2d(io.allocate(M * N * 2), M, N, DType::BF16);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dB.data, hB.data(), dB.nbytes());
        ctx.copy_sync(dFill.data, hFill.data(), dFill.nbytes());

        GraphBuilder gb(ctx, work);
        auto tA = gb.bind_external(dA);
        auto tB = gb.bind_external(dB);
        auto tFill = gb.bind_external(dFill);
        auto tOut = gb.bind_external(dOut);
        auto tMid = gb.gemm_bf16(tA, tB);
        bool saw_non_null = false;
        gb.custom_l0_node(
            {tFill}, {tMid},
            [&, bytes = dFill.nbytes()](ze_command_list_handle_t cl,
                                        const std::vector<void*>& ins,
                                        const std::vector<void*>& outs) {
                saw_non_null = (!ins.empty() && ins[0] != nullptr && !outs.empty() && outs[0] != nullptr);
                if (saw_non_null) {
                    zeCommandListAppendMemoryCopy(cl, outs[0], ins[0], bytes, nullptr, 0, nullptr);
                }
            },
            "overwrite_tMid");
        gb.silu_bf16(tMid, tOut);

        ExecutableGraph ex = gb.compile(true, false);
        check_true(saw_non_null, "F4-3: CustomL0Node output virtual tensor was NOT eliminated to nullptr");
        check_true(ex.stats().absorbed_epilogues == 0, "F4-3: Pass 1a did not absorb SiLU across CustomL0Node");
        ex.replay(true);
        std::vector<bf16> hOut(M * N);
        ctx.copy_sync(hOut.data(), dOut.data, dOut.nbytes());
        const float expected = 2.0f / (1.0f + std::exp(-2.0f));
        int errs = 0;
        for (auto v : hOut) {
            if (std::abs(static_cast<float>(v) - expected) > 2e-2f) ++errs;
        }
        check_true(errs == 0, "F4-3: SiLU observed CustomL0Node overwritten value");
    }

    // 4. P1-9: Odd-K (K=19, rows=2) GemvBf16GateUpSwiGLU avoids unaligned vec8 load
    {
        DeviceArena io(ctx, 2 * 1024 * 1024);
        const int rows = 2, ff = 24, K = 19;
        std::vector<bf16> hW(2 * ff * K), hX(rows * K);
        fill_bf16(hW, 9301, -0.4f, 0.4f);
        fill_bf16(hX, 9302, -0.5f, 0.5f);
        auto dW = TensorView::make_2d(io.allocate(hW.size() * 2), 2 * ff, K, DType::BF16, BLayout::ColMajorNT);
        auto dX = TensorView::make_2d(io.allocate(hX.size() * 2), rows, K, DType::BF16);
        auto dY = TensorView::make_2d(io.allocate(rows * ff * 2), rows, ff, DType::BF16);
        ctx.copy_sync(dW.data, hW.data(), dW.nbytes());
        ctx.copy_sync(dX.data, hX.data(), dX.nbytes());
        gemv_bf16_gate_up_swiglu(ctx, dW, dX, dY);
        ctx.sycl_queue().wait_and_throw();
        std::vector<bf16> hY(rows * ff);
        ctx.copy_sync(hY.data(), dY.data, dY.nbytes());
        int errs = 0;
        for (int r = 0; r < rows; ++r) {
            for (int n = 0; n < ff; ++n) {
                float g = 0.0f, u = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const float xv = static_cast<float>(hX[r * K + k]);
                    g += xv * static_cast<float>(hW[n * K + k]);
                    u += xv * static_cast<float>(hW[(ff + n) * K + k]);
                }
                const float ref = (g / (1.0f + std::exp(-g))) * u;
                const float got = static_cast<float>(hY[r * ff + n]);
                if (std::isnan(got) || std::abs(got - ref) > 2e-2f + 2e-2f * std::abs(ref)) ++errs;
            }
        }
        check_true(errs == 0, "F4-4: Odd-K (K=19, rows=2) gemv_bf16_gate_up_swiglu matches reference");
    }

    // 5. P1-10: Pass 2.5 (Tier-3) must NOT fuse an in-place overwrite of an active cluster tensor
    {
        DeviceArena io(ctx, 2 * 1024 * 1024);
        DeviceArena work_t3(ctx, 2 * 1024 * 1024);
        DeviceArena work_ref(ctx, 2 * 1024 * 1024);
        const int rows = 16, cols = 64;
        std::vector<bf16> hX(rows * cols);
        fill_bf16(hX, 9401, -0.5f, 0.5f);
        auto dX_t3 = TensorView::make_2d(io.allocate(hX.size() * 2), rows, cols, DType::BF16);
        auto dX_ref = TensorView::make_2d(io.allocate(hX.size() * 2), rows, cols, DType::BF16);
        auto dO_t3 = TensorView::make_2d(io.allocate(hX.size() * 2), rows, cols, DType::BF16);
        auto dO_ref = TensorView::make_2d(io.allocate(hX.size() * 2), rows, cols, DType::BF16);
        ctx.copy_sync(dX_t3.data, hX.data(), dX_t3.nbytes());
        ctx.copy_sync(dX_ref.data, hX.data(), dX_ref.nbytes());

        GraphBuilder gb_t3(ctx, work_t3);
        auto tx = gb_t3.bind_external(dX_t3);
        auto to = gb_t3.bind_external(dO_t3);
        auto t1 = gb_t3.silu_bf16(tx);
        gb_t3.scale_bf16(t1, 1.5f, 0.0f, tx);   // In-place overwrite of external input tx
        gb_t3.mul_bf16(t1, tx, to);
        ExecutableGraph ex_t3 = gb_t3.compile(true, true);
        ex_t3.replay(true);

        GraphBuilder gb_ref(ctx, work_ref);
        auto rx = gb_ref.bind_external(dX_ref);
        auto ro = gb_ref.bind_external(dO_ref);
        auto r1 = gb_ref.silu_bf16(rx);
        gb_ref.scale_bf16(r1, 1.5f, 0.0f, rx);
        gb_ref.mul_bf16(r1, rx, ro);
        ExecutableGraph ex_ref = gb_ref.compile(false, false);
        ex_ref.replay(true);

        std::vector<bf16> got_t3(rows * cols), got_ref(rows * cols);
        ctx.copy_sync(got_t3.data(), dO_t3.data, dO_t3.nbytes());
        ctx.copy_sync(got_ref.data(), dO_ref.data, dO_ref.nbytes());
        int errs = 0;
        for (size_t i = 0; i < got_t3.size(); ++i) {
            if (std::abs(static_cast<float>(got_t3[i]) - static_cast<float>(got_ref[i])) > 2e-2f) ++errs;
        }
        check_true(errs == 0, "F4-5: Tier-3 SSA guard preserves in-place overwrite semantics");
    }

    // 6. P1-11: Failed Pass 4 compile rolls back shared DeviceArena bump offset
    {
        DeviceArena io(ctx, 1024 * 1024);
        DeviceArena shared_work(ctx, 1024 * 1024);
        (void)shared_work.allocate(4096, 256);
        const size_t before_used = shared_work.used();

        const int rows = 8, cols = 64;
        auto dX = TensorView::make_2d(io.allocate(rows * cols * 2), rows, cols, DType::BF16);
        GraphBuilder gb(ctx, shared_work);
        auto tx = gb.bind_external(dX);
        auto tmid = gb.silu_bf16(tx);
        gb.custom_l0_node(
            {tmid}, {},
            [](ze_command_list_handle_t, const std::vector<void*>&, const std::vector<void*>&) {
                throw AurexException("synthetic Pass 4 failure");
            },
            "failing_node");

        bool threw = false;
        try {
            (void)gb.compile(false, false);
        } catch (const AurexException&) {
            threw = true;
        }
        check_true(threw, "F4-6: Pass 4 callback failure throws as expected");
        check_true(shared_work.used() == before_used,
                   "F4-6: Shared DeviceArena bump offset rolled back after Pass 4 failure");
    }

    // 7. P2-3: numKernelArgs ABI check for representative L0-captured decode/elementwise kernels
    {
        DeviceArena io(ctx, 1024 * 1024);
        DeviceArena work(ctx, 1024 * 1024);
        const int rows = 2, cols = 64;
        auto dX = TensorView::make_2d(io.allocate(rows * cols * 2), rows, cols, DType::BF16);
        auto dR = TensorView::make_2d(io.allocate(rows * cols * 2), rows, cols, DType::BF16);
        auto dW = TensorView::make_1d(io.allocate(cols * 2), cols, DType::BF16);
        auto dOut = TensorView::make_2d(io.allocate(rows * cols * 2), rows, cols, DType::BF16);
        GraphBuilder gb(ctx, work);
        auto tx = gb.bind_external(dX);
        auto tr = gb.bind_external(dR);
        auto tw = gb.bind_external(dW);
        auto to = gb.bind_external(dOut);
        auto tn = gb.fused_add_rmsnorm_bf16(tx, tr, tw, 1e-6f, TensorId{});
        gb.silu_bf16(tn, to);
        ExecutableGraph ex = gb.compile(true, false);
        ex.replay(true);
        check_true(ex.stats().lowered_kernels == 2,
                   "F4-7: L0 kernel-arg ABI capture & replay succeeded for fused_add_rmsnorm + silu");
    }

    std::printf("  [PASS] Test F4 (All Aurex P0 + P1 + P2 Regressions Verified)\n");
}

// --- Test F5: ESIMD NF4 GEMV/GEMM/SwiGLU (F32 & BF16 scales), GDN Chunk Scan & Argmax ---
void test_f5_esimd_nf4_gdn_argmax(Context& ctx) {
    std::printf("[Test F5] ESIMD NF4 GEMV/GEMM/SwiGLU (F32/BF16), GDN Chunk Scan & Argmax...\n");
    DeviceArena arena(ctx, 128 * 1024 * 1024);

    auto dequant_nf4_ref = [](const std::vector<uint8_t>& wp, const std::vector<float>& sc,
                              int N, int K, int gs, const float* lut) {
        const int half_k = K / 2;
        const int ng = K / gs;
        std::vector<float> out(static_cast<size_t>(N) * K);
        for (int n = 0; n < N; ++n) {
            for (int b = 0; b < half_k; ++b) {
                const uint8_t pv = wp[static_cast<size_t>(n) * half_k + b];
                const int k0 = b * 2, k1 = k0 + 1;
                const float s0 = sc[static_cast<size_t>(n) * ng + k0 / gs];
                const float s1 = sc[static_cast<size_t>(n) * ng + k1 / gs];
                out[static_cast<size_t>(n) * K + k0] = lut[(pv >> 4) & 0xFu] * s0;
                out[static_cast<size_t>(n) * K + k1] = lut[pv & 0xFu] * s1;
            }
        }
        return out;
    };

    // 1. ESIMD NF4 GEMV (F32 & BF16 scales, Standard & Custom LUT, rows=1 & rows=4, Eager + L0 Graph)
    const float custom_lut[16] = {
        -0.98f, -0.71f, -0.51f, -0.38f, -0.27f, -0.19f, -0.08f, 0.01f,
         0.09f,  0.17f,  0.25f,  0.35f,  0.45f,  0.58f,  0.74f, 0.99f};
    for (bool scale_bf16 : {false, true}) {
        for (bool use_custom : {false, true}) {
            const float* lut = use_custom ? custom_lut : kDefaultNf4QuantMap.data();
            for (auto [rows, N, K] : std::vector<std::tuple<int, int, int>>{
                     {1, 512, 512}, {1, 256, 768}, {1, 256, 4096}, {4, 256, 512},
                     // Unaligned tail workgroup K-split regressions (KSplit=2 & KSplit=4)
                     {1, 33, 4096}, {1, 13, 10240}, {2, 33, 4096}}) {
                arena.reset();
                std::vector<float> hWf(static_cast<size_t>(N) * K);
                fill_f32(hWf, 5100 + N + K + (scale_bf16 ? 7 : 0));
                std::vector<uint8_t> hWp;
                std::vector<float> hScF32;
                quantize_nf4_host(hWf.data(), N, K, 64, hWp, hScF32, lut);
                std::vector<float> hScEff = hScF32;
                std::vector<bf16> hScBf16(hScF32.size());
                if (scale_bf16) {
                    for (size_t i = 0; i < hScF32.size(); ++i) {
                        hScBf16[i] = bf16(hScF32[i]);
                        hScEff[i] = static_cast<float>(hScBf16[i]);
                    }
                }
                std::vector<float> hWdq = dequant_nf4_ref(hWp, hScEff, N, K, 64, lut);
                std::vector<bf16> hX(static_cast<size_t>(rows) * K), hYe(static_cast<size_t>(rows) * N), hYg(static_cast<size_t>(rows) * N);
                fill_bf16(hX, 5200 + rows + K);

                auto dWp = TensorView::make_2d(arena.allocate(hWp.size(), 256), N, K / 2, DType::U8);
                auto dSc = scale_bf16
                    ? TensorView::make_2d(arena.allocate(hScBf16.size() * 2, 256), N, K / 64, DType::BF16)
                    : TensorView::make_2d(arena.allocate(hScF32.size() * 4, 256), N, K / 64, DType::F32);
                auto dX = (rows == 1) ? TensorView::make_1d(arena.allocate(hX.size() * 2, 256), K, DType::BF16)
                                      : TensorView::make_2d(arena.allocate(hX.size() * 2, 256), rows, K, DType::BF16);
                auto dYe = (rows == 1) ? TensorView::make_1d(arena.allocate(hYe.size() * 2, 256), N, DType::BF16)
                                       : TensorView::make_2d(arena.allocate(hYe.size() * 2, 256), rows, N, DType::BF16);
                auto dYg = (rows == 1) ? TensorView::make_1d(arena.allocate(hYg.size() * 2, 256), N, DType::BF16)
                                       : TensorView::make_2d(arena.allocate(hYg.size() * 2, 256), rows, N, DType::BF16);
                TensorView dQm;
                if (use_custom) {
                    dQm = TensorView::make_1d(arena.allocate(16 * 4, 256), 16, DType::F32);
                    ctx.copy_sync(dQm.data, custom_lut, dQm.nbytes());
                }
                ctx.copy_sync(dWp.data, hWp.data(), dWp.nbytes());
                if (scale_bf16) ctx.copy_sync(dSc.data, hScBf16.data(), dSc.nbytes());
                else ctx.copy_sync(dSc.data, hScF32.data(), dSc.nbytes());
                ctx.copy_sync(dX.data, hX.data(), dX.nbytes());

                gemv_nf4_bf16(ctx, dWp, dSc, dX, dYe, 64, use_custom ? &dQm : nullptr);
                ctx.sync_compute();
                ctx.copy_sync(hYe.data(), dYe.data, dYe.nbytes());

                DeviceArena work(ctx, 4 * 1024 * 1024);
                GraphBuilder gb(ctx, work);
                auto tW = gb.bind_external(dWp), tS = gb.bind_external(dSc), tX = gb.bind_external(dX), tY = gb.bind_external(dYg);
                auto tQ = use_custom ? gb.bind_external(dQm) : TensorId{};
                gb.gemv_nf4_bf16(tW, tS, tX, 64, tQ, tY);
                ExecutableGraph g = gb.compile(true);
                check_true(g.stats().lowered_plan[0].find("esimd_nf4_") != std::string::npos,
                           "F5-1: GEMV L0 routed to ESIMD NF4 fast path");
                g.replay(true);
                ctx.copy_sync(hYg.data(), dYg.data, dYg.nbytes());

                int errs = 0;
                for (int r = 0; r < rows; ++r) {
                    for (int n = 0; n < N; ++n) {
                        double acc = 0.0;
                        for (int k = 0; k < K; ++k) {
                            acc += static_cast<double>(static_cast<float>(hX[static_cast<size_t>(r) * K + k])) *
                                   hWdq[static_cast<size_t>(n) * K + k];
                        }
                        const float ref = static_cast<float>(bf16(static_cast<float>(acc)));
                        const float ge = static_cast<float>(hYe[static_cast<size_t>(r) * N + n]);
                        const float gg = static_cast<float>(hYg[static_cast<size_t>(r) * N + n]);
                        const float tol = 3e-2f + 2.5e-2f * std::abs(ref);
                        if (!(std::abs(ge - ref) <= tol) || !(std::abs(gg - ref) <= tol)) ++errs;
                    }
                }
                check_true(errs == 0, "F5-1: ESIMD NF4 GEMV Eager + L0 0 errors");
            }
        }
    }

    // 2. ESIMD NF4 GateUpSwiGLU GEMV (regular fused, custom LUT KSplit=2 unaligned tail, wide FFN ff_dim=4096)
    for (auto [ff_dim, K, rows, scale_bf16, use_custom] : std::vector<std::tuple<int, int, int, bool, bool>>{
             {512, 512, 1, true, false}, {512, 512, 2, false, false}, {4096, 512, 1, true, false},
             {33, 4096, 1, false, true}, {33, 4096, 1, true, true},
             // A4: F32-absmax fallback path (K % 256 != 0) with multi-row batches
             {512, 128, 2, false, false}, {512, 128, 3, false, false}}) {
        arena.reset();
        const int N2 = 2 * ff_dim;
        const float* lut = use_custom ? custom_lut : kDefaultNf4QuantMap.data();
        std::vector<float> hWf(static_cast<size_t>(N2) * K);
        fill_f32(hWf, 5300 + ff_dim + rows + (use_custom ? 13 : 0));
        std::vector<uint8_t> hWp;
        std::vector<float> hScF32;
        quantize_nf4_host(hWf.data(), N2, K, 64, hWp, hScF32, lut);
        std::vector<float> hScEff = hScF32;
        std::vector<bf16> hScBf16(hScF32.size());
        if (scale_bf16) {
            for (size_t i = 0; i < hScF32.size(); ++i) {
                hScBf16[i] = bf16(hScF32[i]);
                hScEff[i] = static_cast<float>(hScBf16[i]);
            }
        }
        std::vector<float> hWdq = dequant_nf4_ref(hWp, hScEff, N2, K, 64, lut);
        std::vector<bf16> hX(static_cast<size_t>(rows) * K), hYe(static_cast<size_t>(rows) * ff_dim), hYg(static_cast<size_t>(rows) * ff_dim);
        fill_bf16(hX, 5350 + ff_dim);

        auto dWp = TensorView::make_2d(arena.allocate(hWp.size(), 256), N2, K / 2, DType::U8);
        auto dSc = scale_bf16
            ? TensorView::make_2d(arena.allocate(hScBf16.size() * 2, 256), N2, K / 64, DType::BF16)
            : TensorView::make_2d(arena.allocate(hScF32.size() * 4, 256), N2, K / 64, DType::F32);
        auto dX = (rows == 1) ? TensorView::make_1d(arena.allocate(hX.size() * 2, 256), K, DType::BF16)
                              : TensorView::make_2d(arena.allocate(hX.size() * 2, 256), rows, K, DType::BF16);
        auto dYe = (rows == 1) ? TensorView::make_1d(arena.allocate(hYe.size() * 2, 256), ff_dim, DType::BF16)
                               : TensorView::make_2d(arena.allocate(hYe.size() * 2, 256), rows, ff_dim, DType::BF16);
        auto dYg = (rows == 1) ? TensorView::make_1d(arena.allocate(hYg.size() * 2, 256), ff_dim, DType::BF16)
                               : TensorView::make_2d(arena.allocate(hYg.size() * 2, 256), rows, ff_dim, DType::BF16);
        TensorView dQm;
        if (use_custom) {
            dQm = TensorView::make_1d(arena.allocate(16 * 4, 256), 16, DType::F32);
            ctx.copy_sync(dQm.data, custom_lut, dQm.nbytes());
        }
        ctx.copy_sync(dWp.data, hWp.data(), dWp.nbytes());
        if (scale_bf16) ctx.copy_sync(dSc.data, hScBf16.data(), dSc.nbytes());
        else ctx.copy_sync(dSc.data, hScF32.data(), dSc.nbytes());
        ctx.copy_sync(dX.data, hX.data(), dX.nbytes());

        gemv_nf4_gate_up_swiglu_bf16(ctx, dWp, dSc, dX, dYe, 64, use_custom ? &dQm : nullptr);
        ctx.sync_compute();
        ctx.copy_sync(hYe.data(), dYe.data, dYe.nbytes());

        DeviceArena work(ctx, 4 * 1024 * 1024);
        GraphBuilder gb(ctx, work);
        auto tW = gb.bind_external(dWp), tS = gb.bind_external(dSc), tX = gb.bind_external(dX), tY = gb.bind_external(dYg);
        auto tQ = use_custom ? gb.bind_external(dQm) : TensorId{};
        gb.gemv_nf4_gate_up_swiglu_bf16(tW, tS, tX, 64, tQ, tY);
        ExecutableGraph g = gb.compile(true);
        if (ff_dim >= 4096 && rows == 1 && !use_custom) {
            check_true(g.stats().lowered_kernels == 2, "F5-2: Wide NF4 FFN lowered to 256B GEMV + SwiGLU");
        } else {
            check_true(g.stats().lowered_kernels == 1, "F5-2: Compact NF4 FFN fused in 1 kernel");
        }
        g.replay(true);
        ctx.copy_sync(hYg.data(), dYg.data, dYg.nbytes());

        int errs = 0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < ff_dim; ++c) {
                double ag = 0.0, au = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double xv = static_cast<float>(hX[static_cast<size_t>(r) * K + k]);
                    ag += xv * hWdq[static_cast<size_t>(c) * K + k];
                    au += xv * hWdq[static_cast<size_t>(ff_dim + c) * K + k];
                }
                const float ref = static_cast<float>(bf16(static_cast<float>((ag / (1.0 + std::exp(-ag))) * au)));
                const float ge = static_cast<float>(hYe[static_cast<size_t>(r) * ff_dim + c]);
                const float gg = static_cast<float>(hYg[static_cast<size_t>(r) * ff_dim + c]);
                const float tol = 4e-2f + 3e-2f * std::abs(ref);
                if (!(std::abs(ge - ref) <= tol) || !(std::abs(gg - ref) <= tol)) ++errs;
            }
        }
        check_true(errs == 0, "F5-2: ESIMD NF4 GateUpSwiGLU GEMV 0 errors");
    }

    // 3. ESIMD XMX NF4 GEMM (64x128, 128x128, 128x256, guarded & unguarded, F32 & BF16 scales)
    //    + Fused gemm_nf4_gate_up_swiglu_bf16 (Eager & L0 Graph)
    for (auto [M, N, K, scale_bf16] : std::vector<std::tuple<int, int, int, bool>>{
             {64, 256, 256, true}, {37, 313, 256, false},
             {128, 256, 256, true}, {137, 313, 256, true},
             {256, 4096, 256, true}, {201, 4096, 256, false}}) {
        arena.reset();
        std::vector<float> hWf(static_cast<size_t>(N) * K);
        fill_f32(hWf, 5400 + M + N);
        std::vector<uint8_t> hWp;
        std::vector<float> hScF32;
        quantize_nf4_host(hWf.data(), N, K, 64, hWp, hScF32);
        std::vector<float> hScEff = hScF32;
        std::vector<bf16> hScBf16(hScF32.size());
        if (scale_bf16) {
            for (size_t i = 0; i < hScF32.size(); ++i) {
                hScBf16[i] = bf16(hScF32[i]);
                hScEff[i] = static_cast<float>(hScBf16[i]);
            }
        }
        std::vector<float> hWdq = dequant_nf4_ref(hWp, hScEff, N, K, 64, kDefaultNf4QuantMap.data());
        std::vector<bf16> hA(static_cast<size_t>(M) * K), hC(static_cast<size_t>(M) * N);
        fill_bf16(hA, 5450 + M);

        auto dA = TensorView::make_2d(arena.allocate(hA.size() * 2, 256), M, K, DType::BF16);
        auto dWp = TensorView::make_2d(arena.allocate(hWp.size(), 256), N, K / 2, DType::U8);
        auto dSc = scale_bf16
            ? TensorView::make_2d(arena.allocate(hScBf16.size() * 2, 256), N, K / 64, DType::BF16)
            : TensorView::make_2d(arena.allocate(hScF32.size() * 4, 256), N, K / 64, DType::F32);
        auto dC = TensorView::make_2d(arena.allocate(hC.size() * 2, 256), M, N, DType::BF16);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dWp.data, hWp.data(), dWp.nbytes());
        if (scale_bf16) ctx.copy_sync(dSc.data, hScBf16.data(), dSc.nbytes());
        else ctx.copy_sync(dSc.data, hScF32.data(), dSc.nbytes());

        DeviceArena work(ctx, 4 * 1024 * 1024);
        GraphBuilder gb(ctx, work);
        auto tA = gb.bind_external(dA), tW = gb.bind_external(dWp), tS = gb.bind_external(dSc), tC = gb.bind_external(dC);
        gb.gemm_nf4_bf16(tA, tW, tS, 64, {}, tC);
        ExecutableGraph g = gb.compile(true);
        g.replay(true);
        ctx.copy_sync(hC.data(), dC.data, dC.nbytes());

        int errs = 0;
        const int r_step = (M > 128) ? 7 : 3;
        const int c_step = (N > 512) ? 19 : 3;
        for (int r = 0; r < M; r += r_step) {
            for (int c = 0; c < N; c += c_step) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(static_cast<float>(hA[static_cast<size_t>(r) * K + k])) *
                           hWdq[static_cast<size_t>(c) * K + k];
                }
                const float ref = static_cast<float>(bf16(static_cast<float>(acc)));
                const float got = static_cast<float>(hC[static_cast<size_t>(r) * N + c]);
                if (!(std::abs(got - ref) <= 3e-2f + 3e-2f * std::abs(ref))) ++errs;
            }
        }
        check_true(errs == 0, "F5-3: ESIMD XMX NF4 GEMM 3-tier L0 0 errors");
    }

    for (auto [M, ff_dim, K, scale_bf16] : std::vector<std::tuple<int, int, int, bool>>{
             {256, 512, 256, true}, {137, 256, 256, false}}) {
        arena.reset();
        const int N2 = 2 * ff_dim;
        std::vector<float> hWf(static_cast<size_t>(N2) * K);
        fill_f32(hWf, 5500 + M + ff_dim);
        std::vector<uint8_t> hWp;
        std::vector<float> hScF32;
        quantize_nf4_host(hWf.data(), N2, K, 64, hWp, hScF32);
        std::vector<float> hScEff = hScF32;
        std::vector<bf16> hScBf16(hScF32.size());
        if (scale_bf16) {
            for (size_t i = 0; i < hScF32.size(); ++i) {
                hScBf16[i] = bf16(hScF32[i]);
                hScEff[i] = static_cast<float>(hScBf16[i]);
            }
        }
        std::vector<float> hWdq = dequant_nf4_ref(hWp, hScEff, N2, K, 64, kDefaultNf4QuantMap.data());
        std::vector<bf16> hA(static_cast<size_t>(M) * K), hOe(static_cast<size_t>(M) * ff_dim), hOg(static_cast<size_t>(M) * ff_dim);
        fill_bf16(hA, 5550 + M);

        auto dA = TensorView::make_2d(arena.allocate(hA.size() * 2, 256), M, K, DType::BF16);
        auto dWp = TensorView::make_2d(arena.allocate(hWp.size(), 256), N2, K / 2, DType::U8);
        auto dSc = scale_bf16
            ? TensorView::make_2d(arena.allocate(hScBf16.size() * 2, 256), N2, K / 64, DType::BF16)
            : TensorView::make_2d(arena.allocate(hScF32.size() * 4, 256), N2, K / 64, DType::F32);
        auto dOe = TensorView::make_2d(arena.allocate(hOe.size() * 2, 256), M, ff_dim, DType::BF16);
        auto dOg = TensorView::make_2d(arena.allocate(hOg.size() * 2, 256), M, ff_dim, DType::BF16);
        ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
        ctx.copy_sync(dWp.data, hWp.data(), dWp.nbytes());
        if (scale_bf16) ctx.copy_sync(dSc.data, hScBf16.data(), dSc.nbytes());
        else ctx.copy_sync(dSc.data, hScF32.data(), dSc.nbytes());

        gemm_nf4_gate_up_swiglu_bf16(ctx, dA, dWp, dSc, dOe, 64);
        ctx.sync_compute();
        ctx.copy_sync(hOe.data(), dOe.data, dOe.nbytes());

        DeviceArena work(ctx, 4 * 1024 * 1024);
        GraphBuilder gb(ctx, work);
        auto tA = gb.bind_external(dA), tW = gb.bind_external(dWp), tS = gb.bind_external(dSc), tO = gb.bind_external(dOg);
        gb.gemm_nf4_gate_up_swiglu_bf16(tA, tW, tS, 64, tO);
        ExecutableGraph g = gb.compile(true);
        g.replay(true);
        ctx.copy_sync(hOg.data(), dOg.data, dOg.nbytes());

        int errs = 0;
        int e_vs_g_diffs = 0;
        double max_diff = 0.0;
        for (int r = 0; r < M; r += 3) {
            for (int c = 0; c < ff_dim; c += 3) {
                double ag = 0.0, au = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double a = static_cast<float>(hA[static_cast<size_t>(r) * K + k]);
                    const double wg = static_cast<float>(bf16(hWdq[static_cast<size_t>(c) * K + k]));
                    const double wu = static_cast<float>(bf16(hWdq[static_cast<size_t>(ff_dim + c) * K + k]));
                    ag += a * wg;
                    au += a * wu;
                }
                const float ref = static_cast<float>(bf16(static_cast<float>((ag / (1.0 + std::exp(-ag))) * au)));
                const float ge = static_cast<float>(hOe[static_cast<size_t>(r) * ff_dim + c]);
                const float gg = static_cast<float>(hOg[static_cast<size_t>(r) * ff_dim + c]);
                if (ge != gg) ++e_vs_g_diffs;
                const double diff = std::max(std::abs(ge - ref), std::abs(gg - ref));
                max_diff = std::max(max_diff, diff);
                const float tol = 4e-2f + 3e-2f * std::abs(ref);
                if (!(std::abs(ge - ref) <= tol) || !(std::abs(gg - ref) <= tol)) {
                    if (errs < 3) {
                        std::fprintf(stderr, "  [F5-3 SwiGLU mismatch] M=%d ff=%d bf16s=%d r=%d c=%d ag=%.4f au=%.4f ref=%.4f ge=%.4f gg=%.4f\n",
                                     M, ff_dim, scale_bf16 ? 1 : 0, r, c, ag, au, ref, ge, gg);
                    }
                    ++errs;
                }
            }
        }
        check_true(e_vs_g_diffs == 0 && errs == 0, "F5-3: Fused NF4 GateUpSwiGLU GEMM Eager + L0 0 errors");
    }

    // 4. Register-Resident ESIMD GDN Chunk Scan vs FP64 CPU recurrence reference
    {
        arena.reset();
        constexpr int D = 128;
        constexpr int P = 3 * D + 2;
        const int heads = 4;
        const int count = 37; // 2 full 16-token chunks + 5-token tail
        std::vector<float> hPrep(static_cast<size_t>(count) * heads * P);
        std::vector<float> hStateInit(static_cast<size_t>(heads) * D * D);
        std::vector<float> hStateGot(hStateInit.size());
        std::vector<float> hRawGot(static_cast<size_t>(count) * heads * D);
        fill_f32(hPrep, 5601, 0.12f);
        fill_f32(hStateInit, 5602, 0.05f);
        for (int t = 0; t < count; ++t) {
            for (int h = 0; h < heads; ++h) {
                float* row = hPrep.data() + (static_cast<size_t>(t) * heads + h) * P;
                // Keep beta in (0.05, 0.25) and decay in (0.85, 0.99) for stable recurrence
                row[3 * D + 0] = 0.05f + 0.2f * std::abs(row[3 * D + 0]);
                row[3 * D + 1] = 0.85f + 0.14f * std::abs(row[3 * D + 1]);
            }
        }

        auto dPrep = TensorView::make_1d(arena.allocate(hPrep.size() * 4, 256), static_cast<int64_t>(hPrep.size()), DType::F32);
        auto dState = TensorView::make_3d(arena.allocate(hStateInit.size() * 4, 256), heads, D, D, DType::F32);
        auto dRaw = TensorView::make_3d(arena.allocate(hRawGot.size() * 4, 256), count, heads, D, DType::F32);
        ctx.copy_sync(dPrep.data, hPrep.data(), dPrep.nbytes());
        ctx.copy_sync(dState.data, hStateInit.data(), dState.nbytes());

        gdn_chunk_scan_f32(ctx, dPrep, dState, dRaw, heads, count);
        ctx.sync_compute();
        ctx.copy_sync(hStateGot.data(), dState.data, dState.nbytes());
        ctx.copy_sync(hRawGot.data(), dRaw.data, dRaw.nbytes());

        std::vector<double> refState(hStateInit.begin(), hStateInit.end());
        std::vector<double> refRaw(hRawGot.size(), 0.0);
        for (int t = 0; t < count; ++t) {
            for (int h = 0; h < heads; ++h) {
                const float* row = hPrep.data() + (static_cast<size_t>(t) * heads + h) * P;
                const double beta = row[3 * D + 0];
                const double decay = row[3 * D + 1];
                double* S = refState.data() + static_cast<size_t>(h) * D * D;
                double* O = refRaw.data() + (static_cast<size_t>(t) * heads + h) * D;
                for (int v = 0; v < D; ++v) {
                    double pred = 0.0;
                    for (int j = 0; j < D; ++j) pred += S[j * D + v] * decay * row[D + j];
                    const double delta = (row[2 * D + v] - pred) * beta;
                    double out_v = 0.0;
                    for (int j = 0; j < D; ++j) {
                        const double ns = S[j * D + v] * decay + row[D + j] * delta;
                        S[j * D + v] = ns;
                        out_v += ns * row[j];
                    }
                    O[v] = out_v;
                }
            }
        }
        double st_err = 0.0, st_ref = 0.0, raw_err = 0.0, raw_ref = 0.0;
        for (size_t i = 0; i < hStateGot.size(); ++i) {
            const double d = static_cast<double>(hStateGot[i]) - refState[i];
            st_err += d * d;
            st_ref += refState[i] * refState[i];
        }
        for (size_t i = 0; i < hRawGot.size(); ++i) {
            const double d = static_cast<double>(hRawGot[i]) - refRaw[i];
            raw_err += d * d;
            raw_ref += refRaw[i] * refRaw[i];
        }
        const double st_nrmse = std::sqrt(st_err / std::max(st_ref, 1e-12));
        const double raw_nrmse = std::sqrt(raw_err / std::max(raw_ref, 1e-12));
        check_true(st_nrmse < 1e-5 && raw_nrmse < 1e-5,
                   "F5-4: ESIMD gdn_chunk_scan_f32 matches FP64 recurrence");
    }

    // 5. 2-Pass Order-Preserving ESIMD Argmax (Eager + L0 Graph + pinned host_out + NaN/Inf/-0.0)
    {
        auto run_argmax_case = [&](const std::vector<uint16_t>& raw_bits, int32_t expected, const char* label) {
            arena.reset();
            auto dLogits = TensorView::make_1d(arena.allocate(raw_bits.size() * 2, 256),
                                               static_cast<int64_t>(raw_bits.size()), DType::BF16);
            auto dOutE = TensorView::make_1d(arena.allocate(sizeof(int32_t), 256), 1, DType::I32);
            auto dOutG = TensorView::make_1d(arena.allocate(sizeof(int32_t), 256), 1, DType::I32);
            ctx.copy_sync(dLogits.data, raw_bits.data(), dLogits.nbytes());

            argmax_bf16(ctx, dLogits, dOutE);
            ctx.sync_compute();
            int32_t got_e = -1;
            ctx.copy_sync(&got_e, dOutE.data, sizeof(int32_t));
            check_true(got_e == expected, label);

            int32_t* pinned_host = sycl::malloc_host<int32_t>(1, ctx.sycl_queue());
            *pinned_host = -777;
            DeviceArena work(ctx, 256 * 1024);
            GraphBuilder gb(ctx, work);
            auto tL = gb.bind_external(dLogits);
            auto tO = gb.bind_external(dOutG);
            gb.argmax_bf16(tL, tO, pinned_host);
            ExecutableGraph g = gb.compile(true);
            g.replay(true);
            int32_t got_g = -1;
            ctx.copy_sync(&got_g, dOutG.data, sizeof(int32_t));
            const int32_t got_h = *pinned_host;
            sycl::free(pinned_host, ctx.sycl_queue());
            check_true(got_g == expected && got_h == expected, label);
        };

        auto f2u = [](float v) -> uint16_t { return sycl::bit_cast<uint16_t>(bf16(v)); };

        // 248320 vocab peak + cross-WG tie-break
        std::vector<uint16_t> big(248320, f2u(-1.5f));
        big[123456] = f2u(12.25f);
        big[200001] = f2u(12.25f); // tie: smaller index 123456 must win
        run_argmax_case(big, 123456, "F5-5: Argmax 248320 vocab + cross-WG tie-break");

        // Unaligned tail (1003)
        std::vector<uint16_t> tail(1003, f2u(-2.0f));
        tail[1002] = f2u(3.5f);
        run_argmax_case(tail, 1002, "F5-5: Argmax unaligned tail 1003");

        // Mixed NaN + valid negative
        std::vector<uint16_t> mix_nan(513, 0x7FC0u);
        mix_nan[311] = f2u(-42.0f);
        run_argmax_case(mix_nan, 311, "F5-5: Argmax ignores NaN");

        // All NaN -> 0
        std::vector<uint16_t> all_nan(129, 0x7FC1u);
        run_argmax_case(all_nan, 0, "F5-5: Argmax all-NaN returns 0");

        // All -inf -> 0
        std::vector<uint16_t> all_ninf(97, 0xFF80u);
        run_argmax_case(all_ninf, 0, "F5-5: Argmax all -inf returns 0");

        // -0.0 vs +0.0 tie-break
        std::vector<uint16_t> zeros(65, f2u(-1.0f));
        zeros[17] = 0x8000u; // -0.0
        zeros[40] = 0x0000u; // +0.0
        run_argmax_case(zeros, 17, "F5-5: Argmax -0.0 == +0.0 smaller index wins");
    }

    std::printf("  [PASS] Test F5 (ESIMD NF4 GEMV/GEMM/SwiGLU, GDN Chunk Scan & Argmax: 0 errors)\n");
}

void test_f6_batch2_safety_regressions(Context& ctx) {
    std::printf("[Test F6] Batch 2 Safety Regressions (NF4 GateUp tail/multi-row L0 + GEMM dispatcher guards)...\n");
    DeviceArena arena(ctx, 16 * 1024 * 1024);

    auto expect_throws = [](auto&& fn, const char* msg) {
        bool threw = false;
        try {
            fn();
        } catch (const AurexException&) {
            threw = true;
        }
        check_true(threw, msg);
    };

    // F6-1: NF4 Gate+Up SwiGLU GEMV with K % group_size != 0 (partial tail group & non-4B packed tail)
    // and multi-row fallback (rows=1,2,3,5) in both Eager and Native L0 paths.
    {
        const int ff_dim = 32;
        const int K = 70;          // half_k = 35 (3 trailing bytes!), num_groups = ceil(70/64) = 2
        const int group_size = 64;
        const int half_k = K / 2;
        const int num_groups = (K + group_size - 1) / group_size;

        std::vector<float> hW_f32(static_cast<size_t>(2 * ff_dim) * K);
        fill_f32(hW_f32, 6011, -0.4f, 0.4f);
        std::vector<uint8_t> hWp;
        std::vector<float> hScales;
        quantize_nf4_host(hW_f32.data(), 2 * ff_dim, K, group_size, hWp, hScales);

        for (int rows : {1, 2, 3, 5}) {
            arena.reset();
            std::vector<bf16> hX(static_cast<size_t>(rows) * K);
            fill_bf16(hX, 6100 + rows, -0.5f, 0.5f);

            // Exact CPU reference matching NF4 packing (high nibble = even, low nibble = odd).
            std::vector<float> ref(static_cast<size_t>(rows) * ff_dim, 0.0f);
            for (int r = 0; r < rows; ++r) {
                for (int o = 0; o < ff_dim; ++o) {
                    float g_acc = 0.0f, u_acc = 0.0f;
                    for (int b = 0; b < half_k; ++b) {
                        const uint8_t gb = hWp[static_cast<size_t>(o) * half_k + b];
                        const uint8_t ub = hWp[static_cast<size_t>(ff_dim + o) * half_k + b];
                        const int k0 = b * 2;
                        const int k1 = k0 + 1;
                        const float gs0 = hScales[static_cast<size_t>(o) * num_groups + (k0 / group_size)];
                        const float gs1 = hScales[static_cast<size_t>(o) * num_groups + (k1 / group_size)];
                        const float us0 = hScales[static_cast<size_t>(ff_dim + o) * num_groups + (k0 / group_size)];
                        const float us1 = hScales[static_cast<size_t>(ff_dim + o) * num_groups + (k1 / group_size)];
                        const float x0 = static_cast<float>(hX[static_cast<size_t>(r) * K + k0]);
                        const float x1 = static_cast<float>(hX[static_cast<size_t>(r) * K + k1]);
                        g_acc += x0 * (kDefaultNf4QuantMap[gb >> 4] * gs0) + x1 * (kDefaultNf4QuantMap[gb & 0xFu] * gs1);
                        u_acc += x0 * (kDefaultNf4QuantMap[ub >> 4] * us0) + x1 * (kDefaultNf4QuantMap[ub & 0xFu] * us1);
                    }
                    const float silu_g = g_acc / (1.0f + std::exp(-g_acc));
                    ref[static_cast<size_t>(r) * ff_dim + o] = static_cast<float>(bf16(silu_g * u_acc));
                }
            }

            auto dWp = TensorView::make_2d(arena.allocate(hWp.size()), 2 * ff_dim, half_k, DType::U8);
            auto dSc = TensorView::make_2d(arena.allocate(hScales.size() * sizeof(float)), 2 * ff_dim, num_groups, DType::F32);
            auto dX = TensorView::make_2d(arena.allocate(hX.size() * sizeof(bf16)), rows, K, DType::BF16);
            auto dY_eager = TensorView::make_2d(arena.allocate(static_cast<size_t>(rows) * ff_dim * sizeof(bf16)), rows, ff_dim, DType::BF16);
            auto dY_l0 = TensorView::make_2d(arena.allocate(static_cast<size_t>(rows) * ff_dim * sizeof(bf16)), rows, ff_dim, DType::BF16);
            ctx.copy_sync(dWp.data, hWp.data(), dWp.nbytes());
            ctx.copy_sync(dSc.data, hScales.data(), dSc.nbytes());
            ctx.copy_sync(dX.data, hX.data(), dX.nbytes());
            ctx.sycl_queue().memset(dY_eager.data, 0x55, dY_eager.nbytes()).wait_and_throw();
            ctx.sycl_queue().memset(dY_l0.data, 0x55, dY_l0.nbytes()).wait_and_throw();

            gemv_nf4_gate_up_swiglu_bf16(ctx, dWp, dSc, dX, dY_eager, group_size, nullptr);
            ctx.sync_compute();

            ze_command_list_desc_t cl_desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx.compute_ordinal(), 0};
            ze_command_list_handle_t cl = nullptr;
            ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cl_desc, &cl), "cl create f6");
            (void)l0::append_gemv_nf4_gate_up_swiglu_bf16_l0(ctx, cl, dWp, dSc, dX, dY_l0, group_size, nullptr);
            ze_check(zeCommandListClose(cl), "cl close f6");
            ctx.execute_command_list(cl, true);
            zeCommandListDestroy(cl);

            std::vector<bf16> hYe(ref.size()), hYl(ref.size());
            ctx.copy_sync(hYe.data(), dY_eager.data, dY_eager.nbytes());
            ctx.copy_sync(hYl.data(), dY_l0.data, dY_l0.nbytes());
            for (size_t i = 0; i < ref.size(); ++i) {
                const float re = ref[i];
                const float tol = 0.05f + 0.03f * std::abs(re);
                check_true(std::abs(static_cast<float>(hYe[i]) - re) <= tol,
                           "F6-1: NF4 GateUp eager tail/multi-row mismatch");
                check_true(std::abs(static_cast<float>(hYl[i]) - re) <= tol,
                           "F6-1: NF4 GateUp L0 multi-row fallback mismatch");
            }
        }

        // Validation guards on NF4/INT4 Eager & L0
        arena.reset();
        auto dWp = TensorView::make_2d(arena.allocate(64 * 32), 64, 32, DType::U8);
        auto dWpOdd = TensorView::make_2d(arena.allocate(63 * 32), 63, 32, DType::U8);
        auto dSc = TensorView::make_2d(arena.allocate(64 * sizeof(float)), 64, 1, DType::F32);
        auto dScOdd = TensorView::make_2d(arena.allocate(63 * sizeof(float)), 63, 1, DType::F32);
        auto dX = TensorView::make_2d(arena.allocate(2 * 64 * sizeof(bf16)), 2, 64, DType::BF16);
        auto dY = TensorView::make_2d(arena.allocate(2 * 64 * sizeof(bf16)), 2, 64, DType::BF16);
        auto dYgu = TensorView::make_2d(arena.allocate(2 * 32 * sizeof(bf16)), 2, 32, DType::BF16);
        auto dShortMap = TensorView::make_1d(arena.allocate(8 * sizeof(float)), 8, DType::F32);

        expect_throws([&]() { gemv_nf4_bf16(ctx, dWp, dSc, dX, dY, 0, nullptr); },
                      "F6-1: gemv_nf4_bf16 must reject group_size <= 0");
        expect_throws([&]() { gemv_nf4_bf16(ctx, dWp, dSc, dX, dY, 64, &dShortMap); },
                      "F6-1: gemv_nf4_bf16 must reject quant_map < 16");
        expect_throws([&]() { gemv_nf4_gate_up_swiglu_bf16(ctx, dWpOdd, dScOdd, dX, dYgu, 64, nullptr); },
                      "F6-1: gemv_nf4_gate_up_swiglu_bf16 must reject odd W rows");
        expect_throws([&]() { l0::append_gemv_nf4_bf16_l0(ctx, nullptr, dWp, dSc, dX, dY, 64, nullptr); },
                      "F6-1: append_gemv_nf4_bf16_l0 must reject null cmd_list");
        expect_throws([&]() { l0::append_gemv_nf4_gate_up_swiglu_bf16_l0(ctx, nullptr, dWp, dSc, dX, dYgu, 64, nullptr); },
                      "F6-1: append_gemv_nf4_gate_up_swiglu_bf16_l0 must reject null cmd_list");
        expect_throws([&]() { detail::append_gemm_int4_bf16_l0(ctx, nullptr, dX, dWp, dSc, dY, 64); },
                      "F6-1: append_gemm_int4_bf16_l0 must reject null cmd_list");
    }

    // F6-2: GEMM dispatcher validation guards (grf256, tiled_tail, int8, gemm_ext, gemm_f16)
    {
        arena.reset();
        auto dA = TensorView::make_2d(arena.allocate(64 * 64 * 2), 64, 64, DType::BF16);
        auto dB = TensorView::make_2d(arena.allocate(64 * 64 * 2), 64, 64, DType::BF16);
        auto dC = TensorView::make_2d(arena.allocate(64 * 64 * 2), 64, 64, DType::BF16);
        auto dB_unalignedN = TensorView::make_2d(arena.allocate(64 * 33 * 2), 64, 33, DType::BF16);
        auto dC_unalignedN = TensorView::make_2d(arena.allocate(64 * 33 * 2), 64, 33, DType::BF16);
        auto dB_btile = TensorView::make_2d(dB.data, 64, 64, DType::BF16, BLayout::Btile192);
        auto dB_nt = TensorView::make_2d(dB.data, 64, 64, DType::BF16, BLayout::ColMajorNT);

        // gemm_bf16_grf256: unaligned N, missing bias, null L0 cmd_list
        expect_throws([&]() { gemm_bf16_grf256(ctx, dA, dB_unalignedN, dC_unalignedN); },
                      "F6-2: gemm_bf16_grf256 must reject N % 32 != 0");
        expect_throws([&]() { gemm_bf16_grf256(ctx, dA, dB, dC, EpilogueKind::Bias, nullptr, nullptr); },
                      "F6-2: gemm_bf16_grf256 must reject null bias when EpilogueKind::Bias");
        expect_throws([&]() { detail::append_gemm_bf16_grf256_l0(ctx, nullptr, dA, dB, dC, EpilogueKind::None, nullptr, nullptr); },
                      "F6-2: append_gemm_bf16_grf256_l0 must reject null cmd_list");

        // gemm_bf16_tiled_tail: Btile192 / ColMajorNT / GELU
        expect_throws([&]() { gemm_bf16_tiled_tail(ctx, dA, dB_btile, dC); },
                      "F6-2: gemm_bf16_tiled_tail must reject Btile192");
        expect_throws([&]() { gemm_bf16_tiled_tail(ctx, dA, dB_nt, dC); },
                      "F6-2: gemm_bf16_tiled_tail must reject ColMajorNT");
        expect_throws([&]() { gemm_bf16_tiled_tail(ctx, dA, dB, dC, EpilogueKind::GELU); },
                      "F6-2: gemm_bf16_tiled_tail must reject GELU epilogue");

        // gemm_int8: GELU / BiasReLU / ColMajorNT / null L0 cmd_list
        auto dAi8 = TensorView::make_2d(arena.allocate(64 * 64), 64, 64, DType::I8);
        auto dBi8 = TensorView::make_2d(arena.allocate(64 * 64), 64, 64, DType::I8);
        auto dBi8_nt = TensorView::make_2d(dBi8.data, 64, 64, DType::I8, BLayout::ColMajorNT);
        auto dCi32 = TensorView::make_2d(arena.allocate(64 * 64 * 4), 64, 64, DType::I32);
        auto dBi32 = TensorView::make_1d(arena.allocate(64 * 4), 64, DType::I32);
        expect_throws([&]() { gemm_int8(ctx, dAi8, dBi8, dCi32, EpilogueKind::GELU); },
                      "F6-2: gemm_int8 must reject GELU");
        expect_throws([&]() { gemm_int8(ctx, dAi8, dBi8, dCi32, EpilogueKind::BiasReLU, &dBi32); },
                      "F6-2: gemm_int8 must reject BiasReLU");
        expect_throws([&]() { gemm_int8(ctx, dAi8, dBi8_nt, dCi32); },
                      "F6-2: gemm_int8 must reject ColMajorNT");
        expect_throws([&]() { detail::append_gemm_int8_l0(ctx, nullptr, dAi8, dBi8, dCi32, EpilogueKind::None, nullptr, nullptr); },
                      "F6-2: append_gemm_int8_l0 must reject null cmd_list");

        // gemm_bf16_ext: Btile192 & invalid EpilogueKind
        expect_throws([&]() { gemm_bf16_ext(ctx, dA, dB_btile, dC, EpilogueKind::GELU, nullptr, nullptr, 1.0f, false); },
                      "F6-2: gemm_bf16_ext must reject Btile192");
        expect_throws([&]() { gemm_bf16_ext(ctx, dA, dB, dC, static_cast<EpilogueKind>(99), nullptr, nullptr, 1.0f, false); },
                      "F6-2: gemm_bf16_ext must reject invalid EpilogueKind");
        expect_throws([&]() { l0::append_gemm_bf16_ext_l0(ctx, nullptr, dA, dB, dC, EpilogueKind::GELU, nullptr, nullptr, 1.0f, false); },
                      "F6-2: append_gemm_bf16_ext_l0 must reject null cmd_list");

        // gemm_f16: invalid EpilogueKind & null L0 cmd_list
        auto dAf16 = TensorView::make_2d(arena.allocate(128 * 64 * 2), 128, 64, DType::F16);
        auto dBf16 = TensorView::make_2d(arena.allocate(64 * 256 * 2), 64, 256, DType::F16);
        auto dCf16 = TensorView::make_2d(arena.allocate(128 * 256 * 2), 128, 256, DType::F16);
        expect_throws([&]() { gemm_f16(ctx, dAf16, dBf16, dCf16, static_cast<EpilogueKind>(99)); },
                      "F6-2: gemm_f16 must reject invalid EpilogueKind");
        expect_throws([&]() { l0::append_gemm_f16_l0(ctx, nullptr, dAf16, dBf16, dCf16); },
                      "F6-2: append_gemm_f16_l0 must reject null cmd_list");
    }

    std::printf("  [PASS] Test F6 (Batch 2 NF4 GateUp & GEMM dispatcher safety regressions: 0 errors)\n");
}

// --- Test F7: Aurex Safety P2 Regressions (SDPA Split-K/Prefill, TopK odd vocab, KV/Domain1/MoE/Hybrid L0 guards) ---
void test_f7_p2_safety_regressions(Context& ctx) {
    std::printf("[Test F7] P2 Safety Regressions (SDPA Split-K/Prefill, TopK odd vocab, KV/Domain1/MoE/Hybrid L0 guards)...\n");
    auto expect_throws = [](auto&& fn, const char* msg) {
        bool threw = false;
        try { fn(); } catch (const std::exception&) { threw = true; }
        check_true(threw, msg);
    };

    DeviceArena arena(ctx, 16 * 1024 * 1024);
    ze_command_list_desc_t cl_desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx.compute_ordinal(), 0};
    ze_command_list_handle_t cl = nullptr;
    ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cl_desc, &cl), "cl create F7");

    // 1. Split-K & Prefill SDPA guards (35eea00e)
    {
        constexpr int Hq = 8, Hkv = 2, D = 128, seq_q = 4, kv_stride = 32;
        auto dQ = TensorView::make_2d(arena.allocate(seq_q * Hq * D * 2, 256), seq_q, Hq * D, DType::BF16);
        auto dQ1d = TensorView::make_1d(dQ.data, seq_q * Hq * D, DType::BF16);
        auto dQbad = TensorView::make_2d(dQ.data, seq_q, Hq * D + 1, DType::BF16);
        auto dK = TensorView::make_3d(arena.allocate(Hkv * kv_stride * D * 2, 256), Hkv, kv_stride, D, DType::BF16);
        auto dV = TensorView::make_3d(arena.allocate(Hkv * kv_stride * D * 2, 256), Hkv, kv_stride, D, DType::BF16);
        auto dO = TensorView::make_2d(arena.allocate(seq_q * Hq * D * 2, 256), seq_q, Hq * D, DType::BF16);
        auto dObad = TensorView::make_2d(dO.data, seq_q, Hq * D + 1, DType::BF16);

        expect_throws([&]() { sdpa_gqa_splitk_bf16(ctx, dQ, dK, dV, dO, Hq, Hkv, seq_q, kv_stride, kv_stride); },
                      "F7-1: splitk must reject start_pos + seq_len_q > kv_stride");
        expect_throws([&]() { sdpa_gqa_splitk_bf16(ctx, dQ, dK, dV, dO, Hq, Hkv, seq_q, -1, kv_stride); },
                      "F7-1: splitk must reject negative start_pos");
        expect_throws([&]() { sdpa_gqa_splitk_bf16(ctx, dQ1d, dK, dV, dO, Hq, Hkv, seq_q, 0, kv_stride); },
                      "F7-1: splitk must reject non-2D Q");
        expect_throws([&]() { sdpa_gqa_splitk_bf16(ctx, dQbad, dK, dV, dObad, Hq, Hkv, seq_q, 0, kv_stride); },
                      "F7-1: splitk must reject non-divisible Q.shape[1]");
        expect_throws([&]() { sdpa_gqa_splitk_bf16(ctx, dQ, dK, dV, dO, Hq, Hkv, seq_q, kv_stride, kv_stride, 0.0f, kv_stride); },
                      "F7-1: splitk must reject multi-token sliding wrap aliasing");
        auto* d_sp_tmp = static_cast<int32_t*>(arena.allocate(64, 64));
        expect_throws([&]() {
            l0::append_sdpa_gqa_splitk_bf16_ctrl_l0(ctx, cl, dQ, dK, dV, dO, d_sp_tmp, Hq, Hkv, seq_q, kv_stride, 0.0f, kv_stride);
        }, "F7-1: splitk ctrl L0 must reject kv_stride < sliding_window + seq_len_q - 1");
        expect_throws([&]() {
            l0::append_sdpa_gqa_splitk_bf16_ctrl_l0(ctx, cl, dQ, dK, dV, dO, nullptr, Hq, Hkv, seq_q, kv_stride);
        }, "F7-1: splitk ctrl L0 must reject null d_start_pos");
        expect_throws([&]() { sdpa_prefill_bf16(ctx, dQ1d, dK, dV, dO, Hq, Hkv, seq_q, seq_q); },
                      "F7-1: sdpa_prefill_bf16 must reject non-2D Q");
        expect_throws([&]() { sdpa_prefill_bf16(ctx, dQbad, dK, dV, dObad, Hq, Hkv, seq_q, seq_q); },
                      "F7-1: sdpa_prefill_bf16 must reject non-divisible Q.shape[1]");
        expect_throws([&]() { sdpa_prefill_bshd_bf16(ctx, dQbad, dK, dV, dObad, Hq, Hkv, seq_q, seq_q); },
                      "F7-1: sdpa_prefill_bshd_bf16 must reject non-divisible Q.shape[1]");
        expect_throws([&]() { detail::append_sdpa_prefill_bf16_l0(ctx, nullptr, dQ, dK, dV, dO, Hq, Hkv, seq_q, seq_q); },
                      "F7-1: append_sdpa_prefill_bf16_l0 must reject null cmd_list");

        // Device-side OOB clamp check: runtime *d_start_pos > kv_stride in non-sliding Split-K must not fault
        std::vector<bf16> hQ(seq_q * Hq * D, bf16(0.1f)), hKV(Hkv * kv_stride * D, bf16(0.1f));
        ctx.copy_sync(dQ.data, hQ.data(), dQ.nbytes());
        ctx.copy_sync(dK.data, hKV.data(), dK.nbytes());
        ctx.copy_sync(dV.data, hKV.data(), dV.nbytes());
        auto* d_sp = static_cast<int32_t*>(arena.allocate(64, 64));
        const int32_t oob_sp = kv_stride + 16;
        ctx.copy_sync(d_sp, &oob_sp, sizeof(oob_sp));
        ze_command_list_handle_t cl_oob = nullptr;
        ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cl_desc, &cl_oob), "cl oob");
        l0::append_sdpa_gqa_splitk_bf16_ctrl_l0(ctx, cl_oob, dQ, dK, dV, dO, d_sp, Hq, Hkv, seq_q, kv_stride);
        ze_check(zeCommandListClose(cl_oob), "cl oob close");
        ctx.execute_command_list(cl_oob, true);
        zeCommandListDestroy(cl_oob);
        std::vector<bf16> hO(seq_q * Hq * D);
        ctx.copy_sync(hO.data(), dO.data, dO.nbytes());
        for (size_t i = 0; i < hO.size(); ++i) {
            check_true(std::isfinite(static_cast<float>(hO[i])), "F7-1: clamped Split-K output must be finite");
        }
    }

    // 2. sample_topk_topp_rows_bf16 with odd vocab_size > 64 and rows > 1 (0bf72b45 #4)
    {
        const int rows = 3;
        const int vocab = 131; // odd: row 1 starts at 2-byte aligned address
        std::vector<bf16> hLogits(rows * vocab, bf16(-4.0f));
        const int expected[3] = {17, 130, 65};
        for (int r = 0; r < rows; ++r) {
            hLogits[r * vocab + expected[r]] = bf16(12.0f);
        }
        auto* dLogits = static_cast<bf16*>(arena.allocate(hLogits.size() * 2, 64));
        auto* dRes = static_cast<int32_t*>(arena.allocate(rows * 4, 64));
        ctx.copy_sync(dLogits, hLogits.data(), hLogits.size() * 2);
        const float rand_u[3] = {0.5f, 0.5f, 0.5f};
        sample_topk_topp_rows_bf16(ctx, dLogits, rows, vocab, 1.0f, 4, 1.0f, rand_u, dRes).wait_and_throw();
        int32_t got[3] = {-1, -1, -1};
        ctx.copy_sync(got, dRes, sizeof(got));
        for (int r = 0; r < rows; ++r) {
            check_true(got[r] == expected[r], "F7-2: sample_topk_topp_rows_bf16 odd vocab multi-row match");
        }
    }

    // 3. KV-cache copy, domain1, hc_moe_decode L0, hybrid_decode L0 guards (3d629876)
    {
        auto b2d = TensorView::make_2d(arena.allocate(4 * 16 * 2, 64), 4, 16, DType::BF16);
        auto b1d = TensorView::make_1d(arena.allocate(16 * 2, 64), 16, DType::BF16);
        auto f2d = TensorView::make_2d(arena.allocate(4 * 16 * 4, 64), 4, 16, DType::F32);
        auto i8_3d = TensorView::make_3d(arena.allocate(2 * 8 * 16, 64), 2, 8, 16, DType::I8);
        auto b3d = TensorView::make_3d(arena.allocate(2 * 8 * 16 * 2, 64), 2, 8, 16, DType::BF16);
        auto* d_sc = static_cast<float*>(arena.allocate(64, 64));
        TensorView empty_tv{};

        expect_throws([&]() { copy_to_kv_cache_bf16(ctx, b2d, b3d, 4, 6, 2, 16, 8); }, "F7-3: copy_to_kv_cache_bf16 OOB");
        expect_throws([&]() { copy_to_kv_cache_bf16(ctx, f2d, b3d, 2, 0, 2, 16, 8); }, "F7-3: copy_to_kv_cache_bf16 wrong dtype");
        expect_throws([&]() { copy_to_kv_cache_int8(ctx, b2d, i8_3d, d_sc, 4, 6, 2, 16, 8); }, "F7-3: copy_to_kv_cache_int8 OOB");
        expect_throws([&]() { copy_to_kv_cache_int8(ctx, b2d, b3d, d_sc, 2, 0, 2, 16, 8); }, "F7-3: copy_to_kv_cache_int8 wrong dtype");

        expect_throws([&]() { bias_add_bf16(ctx, b1d, b1d, b1d); }, "F7-3: bias_add_bf16 1D x");
        expect_throws([&]() { silu_bf16(ctx, f2d, b2d); }, "F7-3: silu_bf16 dtype mismatch");
        expect_throws([&]() { residual_add_bf16(ctx, b2d, b1d, b2d); }, "F7-3: residual_add_bf16 size mismatch");
        expect_throws([&]() { residual_add_f32(ctx, f2d, b2d, f2d); }, "F7-3: residual_add_f32 dtype mismatch");
        expect_throws([&]() { mul_bf16(ctx, b2d, empty_tv, b2d); }, "F7-3: mul_bf16 invalid tensor");
        expect_throws([&]() { scale_f32(ctx, b2d, 1.0f, 0.0f, f2d); }, "F7-3: scale_f32 dtype mismatch");
        expect_throws([&]() { detail::append_bias_add_bf16_l0(ctx, nullptr, b2d, b1d, b2d); }, "F7-3: append_bias_add_bf16_l0 null cl");
        expect_throws([&]() { detail::append_rmsnorm_f32_l0(ctx, cl, b2d, f2d, f2d, 1e-5f); }, "F7-3: append_rmsnorm_f32_l0 dtype mismatch");
        expect_throws([&]() { detail::append_softmax_f32_l0(ctx, cl, b1d, f2d); }, "F7-3: append_softmax_f32_l0 1D");

        auto* d_slots = static_cast<MoeNf4NestedSlotDesc*>(arena.allocate(sizeof(MoeNf4NestedSlotDesc), 64));
        auto* d_i = static_cast<int*>(arena.allocate(64, 64));
        auto* d_bf = static_cast<bf16*>(arena.allocate(256 * 2, 64));
        auto* d_f = static_cast<float*>(arena.allocate(256 * 4, 64));
        expect_throws([&]() {
            l0::append_moe_nf4_nested256_gate_up_swiglu_routed_bf16_l0(
                ctx, cl, d_slots, d_i, d_i, nullptr, d_bf, d_bf, 0, 2, 256, 32);
        }, "F7-3: routed NF4 GU L0 rejects num_tokens=0");
        expect_throws([&]() {
            l0::append_moe_nf4_nested256_down_to_rank_routed_f32_l0(
                ctx, cl, nullptr, d_i, d_i, nullptr, d_bf, d_f, 1, 2, 128, 128);
        }, "F7-3: routed NF4 Down L0 rejects null slots");
        expect_throws([&]() {
            l0::append_moe_nf4_nested256_gate_up_swiglu_bf16_l0(
                ctx, cl, d_slots, d_i, d_i, nullptr, d_bf, d_bf, 1, 128, 32);
        }, "F7-3: NF4 GU L0 rejects hidden%256!=0");

        auto* d_ctrl = static_cast<GraphControl*>(arena.allocate(sizeof(GraphControl), 64));
        expect_throws([&]() {
            l0::append_decode_prepare_qgkv_partial_bf16_ctrl_l0(
                ctx, cl, b2d, b1d, b1d, b3d, b3d, b2d, b2d, d_ctrl, 2, 1, 16, 0, 10000.0f, 1e-5f);
        }, "F7-3: partial bf16 ctrl L0 rejects rotary_dim=0");
        expect_throws([&]() {
            l0::append_decode_prepare_qgkv_partial_ext_ctrl_l0(
                ctx, cl, d_bf, d_bf, d_bf, d_bf, d_bf, d_bf, d_bf, DType::BF16,
                nullptr, nullptr, nullptr, d_ctrl, 1, 0, 1, 64, 32, 16, 10000.0f, 1e-5f);
        }, "F7-3: partial ext ctrl L0 rejects num_heads_q=0");
        expect_throws([&]() {
            l0::append_decode_prepare_qgkv_partial_ext_ctrl_l0(
                ctx, cl, d_bf, d_bf, d_bf, d_bf, d_bf, d_bf, d_bf, DType::BF16,
                nullptr, nullptr, nullptr, d_ctrl, 1, 2, 1, 64, 128, 16, 10000.0f, 1e-5f);
        }, "F7-3: partial ext ctrl L0 rejects rotary_dim>head_dim");
    }

    zeCommandListDestroy(cl);
    std::printf("  [PASS] Test F7 (P2 safety regressions: SDPA/TopK/KV/Domain1/MoE/Hybrid L0: 0 errors)\n");
}

} // namespace

int main() {
    try {
        Context ctx;
        const auto& info = ctx.device_info();
        std::printf("=== Aurex v0.2 Verification Suite ===\n");
        std::printf("Device: %s (EUs=%u, compute_ord=%u, copy_ord=%u)\n\n",
                    info.name.c_str(), info.num_eus, info.compute_ordinal, info.copy_ordinal);
        test_a1_sdpa_decode(ctx);
        test_a2_sdpa_prefill(ctx);
        test_a2b_sdpa_gqa_splitk(ctx);
        test_a3_bf16_domain1(ctx);
        test_a4_int4_nf4(ctx);
        test_b1_swiglu_gemm(ctx);
        test_b2_grf256_and_tiled_tail(ctx);
        test_c1_tier3_fusion(ctx);
        test_d1_all_modules_graph_integration(ctx);
        test_e1_graph_safety_and_lifetime(ctx);
        test_f1_custom_l0_and_packed_swiglu(ctx);
        test_f2_dynamic_decode_graph(ctx);
        test_f3_hybrid_decode_graph(ctx);
        test_f4_review_p0_regressions(ctx);
        test_f5_esimd_nf4_gdn_argmax(ctx);
        test_f6_batch2_safety_regressions(ctx);
        test_f7_p2_safety_regressions(ctx);
        std::printf("\n--- Kernel Registry Diagnostics ---\n");
        ctx.dump_kernel_diagnostics();
        std::printf("\nALL 17 AUREX v0.2 TESTS PASSED (0 ERRORS)\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
