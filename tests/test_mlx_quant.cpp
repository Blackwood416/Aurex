#include "aurex/aurex.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace aurex;

namespace {

int g_failures = 0;

void check_close(const char* name, const std::vector<bf16>& got,
                 const std::vector<float>& ref, float atol, float rtol) {
    if (got.size() != ref.size()) {
        std::printf("[FAIL] %s: size mismatch %zu vs %zu\n", name, got.size(), ref.size());
        ++g_failures;
        return;
    }
    int mism = 0;
    int nan_inf = 0;
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        const float g = static_cast<float>(got[i]);
        const float r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++nan_inf;
            continue;
        }
        const float diff = std::abs(g - r);
        const float tol = atol + rtol * std::abs(r);
        max_abs = std::max(max_abs, diff);
        if (std::abs(r) > 1e-6f) {
            max_rel = std::max(max_rel, diff / std::abs(r));
        }
        if (diff > tol) {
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

std::vector<float> ref_dequant_mlx(const std::vector<uint32_t>& packed,
                                   const std::vector<float>& scales,
                                   const std::vector<float>& biases,
                                   int N, int K, int bits, int group_size) {
    const uint32_t mask = (1u << bits) - 1u;
    const int packed_cols = static_cast<int>((static_cast<int64_t>(K) * bits) / 32);
    const int num_groups = K / group_size;
    std::vector<float> out(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n) {
        const uint32_t* p_row = packed.data() + static_cast<size_t>(n) * packed_cols;
        for (int k = 0; k < K; ++k) {
            const size_t bit_pos = static_cast<size_t>(k) * static_cast<size_t>(bits);
            const size_t w_idx = bit_pos >> 5;
            const uint32_t b_off = static_cast<uint32_t>(bit_pos & 31u);
            uint32_t raw = p_row[w_idx] >> b_off;
            if (b_off + static_cast<uint32_t>(bits) > 32u) {
                raw |= (p_row[w_idx + 1] << (32u - b_off));
            }
            const uint32_t q = raw & mask;
            const size_t gi = static_cast<size_t>(n) * num_groups + (k / group_size);
            out[static_cast<size_t>(n) * K + k] = static_cast<float>(q) * scales[gi] + biases[gi];
        }
    }
    return out;
}

template <bool ParamBf16>
void run_suite(Context& ctx, int bits, int group_size, int M, int N, int K, const char* tag) {
    std::mt19937 rng(42 + bits * 100 + group_size + M * 7 + N * 3);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> w_f32(static_cast<size_t>(N) * K);
    for (auto& v : w_f32) v = dist(rng);

    std::vector<uint32_t> packed;
    std::vector<float> scales_f32, biases_f32;
    quantize_mlx_affine_host(w_f32.data(), N, K, bits, group_size, packed, scales_f32, biases_f32);

    std::vector<bf16> scales_bf16(scales_f32.size()), biases_bf16(biases_f32.size());
    std::vector<float> scales_eff(scales_f32.size()), biases_eff(biases_f32.size());
    for (size_t i = 0; i < scales_f32.size(); ++i) {
        scales_bf16[i] = bf16(scales_f32[i]);
        biases_bf16[i] = bf16(biases_f32[i]);
        scales_eff[i] = ParamBf16 ? static_cast<float>(scales_bf16[i]) : scales_f32[i];
        biases_eff[i] = ParamBf16 ? static_cast<float>(biases_bf16[i]) : biases_f32[i];
    }

    const std::vector<float> w_ref = ref_dequant_mlx(packed, scales_eff, biases_eff, N, K, bits, group_size);

    std::vector<bf16> x_h(static_cast<size_t>(M) * K);
    std::vector<float> x_eff(x_h.size());
    for (size_t i = 0; i < x_h.size(); ++i) {
        x_h[i] = bf16(dist(rng));
        x_eff[i] = static_cast<float>(x_h[i]);
    }

    const int packed_cols = static_cast<int>((static_cast<int64_t>(K) * bits) / 32);
    const int num_groups = K / group_size;

    DeviceArena arena(ctx, 64 * 1024 * 1024);
    auto* d_w = arena.allocate(packed.size() * sizeof(uint32_t), 64);
    auto* d_s = arena.allocate(scales_f32.size() * (ParamBf16 ? sizeof(bf16) : sizeof(float)), 64);
    auto* d_b = arena.allocate(biases_f32.size() * (ParamBf16 ? sizeof(bf16) : sizeof(float)), 64);
    auto* d_x = arena.allocate(x_h.size() * sizeof(bf16), 64);
    auto* d_y = arena.allocate(static_cast<size_t>(M) * N * sizeof(bf16), 64);
    auto* d_deq = arena.allocate(static_cast<size_t>(N) * K * sizeof(bf16), 64);

    ctx.copy_sync(d_w, packed.data(), packed.size() * sizeof(uint32_t));
    if constexpr (ParamBf16) {
        ctx.copy_sync(d_s, scales_bf16.data(), scales_bf16.size() * sizeof(bf16));
        ctx.copy_sync(d_b, biases_bf16.data(), biases_bf16.size() * sizeof(bf16));
    } else {
        ctx.copy_sync(d_s, scales_f32.data(), scales_f32.size() * sizeof(float));
        ctx.copy_sync(d_b, biases_f32.data(), biases_f32.size() * sizeof(float));
    }
    ctx.copy_sync(d_x, x_h.data(), x_h.size() * sizeof(bf16));

    const DType p_dt = ParamBf16 ? DType::BF16 : DType::F32;
    auto vw = TensorView::make_2d(d_w, N, packed_cols, DType::U32);
    auto vs = TensorView::make_2d(d_s, N, num_groups, p_dt);
    auto vb = TensorView::make_2d(d_b, N, num_groups, p_dt);
    auto vx = TensorView::make_2d(d_x, M, K, DType::BF16);
    auto vy = TensorView::make_2d(d_y, M, N, DType::BF16);
    auto vdeq = TensorView::make_2d(d_deq, N, K, DType::BF16);

    // 1. Dequant check
    dequant_mlx_affine_bf16(ctx, vw, vs, vb, vdeq, bits, group_size, false);
    ctx.sync_compute();
    std::vector<bf16> got_deq(static_cast<size_t>(N) * K);
    ctx.copy_sync(got_deq.data(), d_deq, got_deq.size() * sizeof(bf16));
    std::string label = std::string(tag) + "_dequant";
    check_close(label.c_str(), got_deq, w_ref, 2e-2f, 2e-2f);

    // 2. Reference matmul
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

    // 3. Eager GEMV or GEMM
    if (M <= 4) {
        gemv_mlx_affine_bf16(ctx, vw, vs, vb, vx, vy, bits, group_size);
    } else {
        gemm_mlx_affine_bf16(ctx, vx, vw, vs, vb, vy, bits, group_size);
    }
    ctx.sync_compute();
    std::vector<bf16> got_y(static_cast<size_t>(M) * N);
    ctx.copy_sync(got_y.data(), d_y, got_y.size() * sizeof(bf16));
    label = std::string(tag) + (M <= 4 ? "_gemv_eager" : "_gemm_eager");
    check_close(label.c_str(), got_y, y_ref, 5e-2f, 2e-2f);

    // 4. GraphBuilder L0 replay
    {
        DeviceArena g_arena(ctx, 16 * 1024 * 1024);
        GraphBuilder gb(ctx, g_arena);
        auto tw = gb.bind_external(vw);
        auto ts = gb.bind_external(vs);
        auto tb = gb.bind_external(vb);
        auto tx = gb.bind_external(vx);
        auto ty = gb.bind_external(vy);
        if (M <= 4) {
            gb.gemv_mlx_affine_bf16(tw, ts, tb, tx, bits, group_size, ty);
        } else {
            gb.gemm_mlx_affine_bf16(tx, tw, ts, tb, bits, group_size, ty);
        }
        auto exec = gb.compile(false, false);
        exec.replay(true);
        ctx.copy_sync(got_y.data(), d_y, got_y.size() * sizeof(bf16));
        label = std::string(tag) + (M <= 4 ? "_gemv_l0" : "_gemm_l0");
        check_close(label.c_str(), got_y, y_ref, 5e-2f, 2e-2f);
    }

    // 5. Fused Gate+Up SwiGLU (when M <= 4 and N is even)
    if (M <= 4 && (N % 2) == 0) {
        const int ff = N / 2;
        std::vector<float> swiglu_ref(static_cast<size_t>(M) * ff);
        for (int m = 0; m < M; ++m) {
            for (int f = 0; f < ff; ++f) {
                const float g = y_ref[static_cast<size_t>(m) * N + f];
                const float u = y_ref[static_cast<size_t>(m) * N + ff + f];
                swiglu_ref[static_cast<size_t>(m) * ff + f] = (g / (1.0f + std::exp(-g))) * u;
            }
        }
        auto* d_sw = arena.allocate(static_cast<size_t>(M) * ff * sizeof(bf16), 64);
        auto vsw = TensorView::make_2d(d_sw, M, ff, DType::BF16);
        gemv_mlx_affine_gate_up_swiglu_bf16(ctx, vw, vs, vb, vx, vsw, bits, group_size);
        ctx.sync_compute();
        std::vector<bf16> got_sw(static_cast<size_t>(M) * ff);
        ctx.copy_sync(got_sw.data(), d_sw, got_sw.size() * sizeof(bf16));
        label = std::string(tag) + "_swiglu_eager";
        check_close(label.c_str(), got_sw, swiglu_ref, 5e-2f, 3e-2f);

        DeviceArena g_arena(ctx, 16 * 1024 * 1024);
        GraphBuilder gb(ctx, g_arena);
        auto tw = gb.bind_external(vw);
        auto ts = gb.bind_external(vs);
        auto tb = gb.bind_external(vb);
        auto tx = gb.bind_external(vx);
        auto tsw = gb.bind_external(vsw);
        gb.gemv_mlx_affine_gate_up_swiglu_bf16(tw, ts, tb, tx, bits, group_size, tsw);
        auto exec = gb.compile(false, false);
        exec.replay(true);
        ctx.copy_sync(got_sw.data(), d_sw, got_sw.size() * sizeof(bf16));
        label = std::string(tag) + "_swiglu_l0";
        check_close(label.c_str(), got_sw, swiglu_ref, 5e-2f, 3e-2f);
    }

    // 6. Quantized Embedding Lookup (eager + L0)
    if (M <= 4) {
        std::vector<int32_t> ids = {0, std::min(N - 1, 7), std::min(N - 1, N / 2)};
        const int cnt = static_cast<int>(ids.size());
        auto* d_ids = arena.allocate(ids.size() * sizeof(int32_t), 64);
        auto* d_emb = arena.allocate(static_cast<size_t>(cnt) * K * sizeof(bf16), 64);
        ctx.copy_sync(d_ids, ids.data(), ids.size() * sizeof(int32_t));
        auto vids = TensorView::make_1d(d_ids, cnt, DType::I32);
        auto vemb = TensorView::make_2d(d_emb, cnt, K, DType::BF16);

        std::vector<float> emb_ref(static_cast<size_t>(cnt) * K);
        for (int r = 0; r < cnt; ++r) {
            std::copy_n(w_ref.data() + static_cast<size_t>(ids[r]) * K, K,
                        emb_ref.data() + static_cast<size_t>(r) * K);
        }

        embedding_lookup_mlx_affine_bf16(ctx, vw, vs, vb, vids, vemb, bits, group_size);
        ctx.sync_compute();
        std::vector<bf16> got_emb(static_cast<size_t>(cnt) * K);
        ctx.copy_sync(got_emb.data(), d_emb, got_emb.size() * sizeof(bf16));
        label = std::string(tag) + "_embed_eager";
        check_close(label.c_str(), got_emb, emb_ref, 2e-2f, 2e-2f);

        DeviceArena g_arena(ctx, 16 * 1024 * 1024);
        GraphBuilder gb(ctx, g_arena);
        auto tw = gb.bind_external(vw);
        auto ts = gb.bind_external(vs);
        auto tb = gb.bind_external(vb);
        auto tid = gb.bind_external(vids);
        auto temb = gb.bind_external(vemb);
        gb.embedding_lookup_mlx_affine_bf16(tw, ts, tb, tid, bits, group_size, temb);
        auto exec = gb.compile(false, false);
        exec.replay(true);
        ctx.copy_sync(got_emb.data(), d_emb, got_emb.size() * sizeof(bf16));
        label = std::string(tag) + "_embed_l0";
        check_close(label.c_str(), got_emb, emb_ref, 2e-2f, 2e-2f);
    }
}

void run_hc_mlx4_test(Context& ctx, int rows, int group_dim, int lowrank, const char* tag) {
    constexpr int kGroups = 4;
    const int hc_dim = kGroups * group_dim;
    std::mt19937 rng(20261223u ^ static_cast<uint32_t>(rows * 37 + lowrank * 13));
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<bf16> h_N(static_cast<size_t>(rows) * hc_dim);
    for (auto& v : h_N) v = bf16(dist(rng));

    std::vector<float> w_down_f(static_cast<size_t>(lowrank) * hc_dim);
    std::vector<float> w_up_f(static_cast<size_t>(hc_dim) * lowrank);
    std::vector<bf16> w_inj(static_cast<size_t>(kGroups) * hc_dim);
    for (auto& v : w_down_f) v = dist(rng);
    for (auto& v : w_up_f) v = dist(rng);
    for (auto& v : w_inj) v = bf16(dist(rng));

    std::vector<uint32_t> wd_p, wu_p;
    std::vector<float> sd_f, bd_f, su_f, bu_f;
    quantize_mlx_affine_host(w_down_f.data(), lowrank, hc_dim, 4, 64, wd_p, sd_f, bd_f);
    quantize_mlx_affine_host(w_up_f.data(), hc_dim, lowrank, 4, 64, wu_p, su_f, bu_f);

    std::vector<bf16> sd_b(sd_f.size()), bd_b(bd_f.size()), su_b(su_f.size()), bu_b(bu_f.size());
    for (size_t i = 0; i < sd_f.size(); ++i) { sd_b[i] = bf16(sd_f[i]); bd_b[i] = bf16(bd_f[i]); }
    for (size_t i = 0; i < su_f.size(); ++i) { su_b[i] = bf16(su_f[i]); bu_b[i] = bf16(bu_f[i]); }

    auto deq_ref = [](const std::vector<uint32_t>& p, const std::vector<bf16>& s,
                      const std::vector<bf16>& b, int N, int K) {
        std::vector<float> out(static_cast<size_t>(N) * K);
        const int ng = K / 64;
        const int nw = K / 8;
        for (int n = 0; n < N; ++n) {
            for (int w = 0; w < nw; ++w) {
                const uint32_t word = p[static_cast<size_t>(n) * nw + w];
                const int g = (w * 8) / 64;
                const float sc = static_cast<float>(s[static_cast<size_t>(n) * ng + g]);
                const float bi = static_cast<float>(b[static_cast<size_t>(n) * ng + g]);
                for (int j = 0; j < 8; ++j) {
                    out[static_cast<size_t>(n) * K + w * 8 + j] =
                        static_cast<float>((word >> (4 * j)) & 0xFu) * sc + bi;
                }
            }
        }
        return out;
    };
    auto wd_ref = deq_ref(wd_p, sd_b, bd_b, lowrank, hc_dim);
    auto wu_ref = deq_ref(wu_p, su_b, bu_b, hc_dim, lowrank);

    // CPU reference
    std::vector<float> act_ref(static_cast<size_t>(rows) * lowrank);
    std::vector<float> inj_ref(static_cast<size_t>(rows) * kGroups);
    std::vector<float> x_ref(static_cast<size_t>(rows) * group_dim);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < lowrank; ++i) {
            float acc = 0.0f;
            for (int k = 0; k < hc_dim; ++k)
                acc += wd_ref[static_cast<size_t>(i) * hc_dim + k] * static_cast<float>(h_N[static_cast<size_t>(r) * hc_dim + k]);
            float v = static_cast<float>(bf16(acc)) * 0.25f;
            act_ref[static_cast<size_t>(r) * lowrank + i] = static_cast<float>(bf16(v / (1.0f + std::exp(-v))));
        }
        for (int g = 0; g < kGroups; ++g) {
            float acc = 0.0f;
            for (int k = 0; k < hc_dim; ++k)
                acc += static_cast<float>(w_inj[static_cast<size_t>(g) * hc_dim + k]) * static_cast<float>(h_N[static_cast<size_t>(r) * hc_dim + k]);
            float v = static_cast<float>(bf16(acc)) * 0.25f;
            inj_ref[static_cast<size_t>(r) * kGroups + g] = 2.0f / (1.0f + std::exp(-v));
        }
        for (int d = 0; d < group_dim; ++d) {
            float mix = 0.0f;
            for (int g = 0; g < kGroups; ++g) {
                const size_t idx = static_cast<size_t>(g) * group_dim + d;
                float dot = 0.0f;
                for (int k = 0; k < lowrank; ++k)
                    dot += wu_ref[idx * lowrank + k] * act_ref[static_cast<size_t>(r) * lowrank + k];
                float u = static_cast<float>(bf16(dot));
                float m = static_cast<float>(bf16(1.0f / (1.0f + std::exp(-u))));
                mix += m * static_cast<float>(h_N[static_cast<size_t>(r) * hc_dim + idx]);
            }
            x_ref[static_cast<size_t>(r) * group_dim + d] = mix * 0.25f;
        }
    }

    DeviceArena arena(ctx, 64 * 1024 * 1024);
    auto* d_N = static_cast<bf16*>(arena.allocate(h_N.size() * sizeof(bf16), 64));
    auto* d_wd = arena.allocate(wd_p.size() * sizeof(uint32_t), 64);
    auto* d_sd = static_cast<bf16*>(arena.allocate(sd_b.size() * sizeof(bf16), 64));
    auto* d_bd = static_cast<bf16*>(arena.allocate(bd_b.size() * sizeof(bf16), 64));
    auto* d_wi = static_cast<bf16*>(arena.allocate(w_inj.size() * sizeof(bf16), 64));
    auto* d_wu = arena.allocate(wu_p.size() * sizeof(uint32_t), 64);
    auto* d_su = static_cast<bf16*>(arena.allocate(su_b.size() * sizeof(bf16), 64));
    auto* d_bu = static_cast<bf16*>(arena.allocate(bu_b.size() * sizeof(bf16), 64));
    auto* d_act = static_cast<bf16*>(arena.allocate(act_ref.size() * sizeof(bf16), 64));
    auto* d_inj = static_cast<float*>(arena.allocate(inj_ref.size() * sizeof(float), 64));
    auto* d_x = static_cast<bf16*>(arena.allocate(x_ref.size() * sizeof(bf16), 64));

    ctx.copy_sync(d_N, h_N.data(), h_N.size() * sizeof(bf16));
    ctx.copy_sync(d_wd, wd_p.data(), wd_p.size() * sizeof(uint32_t));
    ctx.copy_sync(d_sd, sd_b.data(), sd_b.size() * sizeof(bf16));
    ctx.copy_sync(d_bd, bd_b.data(), bd_b.size() * sizeof(bf16));
    ctx.copy_sync(d_wi, w_inj.data(), w_inj.size() * sizeof(bf16));
    ctx.copy_sync(d_wu, wu_p.data(), wu_p.size() * sizeof(uint32_t));
    ctx.copy_sync(d_su, su_b.data(), su_b.size() * sizeof(bf16));
    ctx.copy_sync(d_bu, bu_b.data(), bu_b.size() * sizeof(bf16));

    // Eager SYCL
    hc_decode_down_inject_mlx4_bf16(ctx, d_N, d_wd, d_sd, d_bd, d_wi, d_act, d_inj, lowrank, group_dim, kGroups, rows);
    hc_decode_up_mix_mlx4_bf16(ctx, d_act, d_wu, d_su, d_bu, d_N, d_x, lowrank, group_dim, kGroups, rows);
    ctx.sync_compute();

    std::vector<bf16> got_act(act_ref.size()), got_x(x_ref.size());
    std::vector<float> got_inj(inj_ref.size());
    ctx.copy_sync(got_act.data(), d_act, got_act.size() * sizeof(bf16));
    ctx.copy_sync(got_inj.data(), d_inj, got_inj.size() * sizeof(float));
    ctx.copy_sync(got_x.data(), d_x, got_x.size() * sizeof(bf16));
    check_close((std::string(tag) + "_down_eager").c_str(), got_act, act_ref, 3e-2f, 2e-2f);
    check_close((std::string(tag) + "_up_eager").c_str(), got_x, x_ref, 3e-2f, 2e-2f);

    // Native L0 command list
    ze_command_list_desc_t cl_desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx.compute_ordinal(), 0};
    ze_command_list_handle_t cl = nullptr;
    if (zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cl_desc, &cl) != ZE_RESULT_SUCCESS) {
        std::printf("[FAIL] %s: zeCommandListCreate failed\n", tag);
        ++g_failures;
        return;
    }
    detail::append_hc_decode_down_inject_mlx4_bf16_l0(ctx, cl, d_N, d_wd, d_sd, d_bd, d_wi, d_act, d_inj, lowrank, group_dim, kGroups, rows);
    zeCommandListAppendBarrier(cl, nullptr, 0, nullptr);
    detail::append_hc_decode_up_mix_mlx4_bf16_l0(ctx, cl, d_act, d_wu, d_su, d_bu, d_N, d_x, lowrank, group_dim, kGroups, rows);
    zeCommandListClose(cl);
    zeCommandQueueExecuteCommandLists(ctx.ze_compute_queue(), 1, &cl, nullptr);
    ctx.sync_compute();
    zeCommandListDestroy(cl);

    ctx.copy_sync(got_act.data(), d_act, got_act.size() * sizeof(bf16));
    ctx.copy_sync(got_x.data(), d_x, got_x.size() * sizeof(bf16));
    check_close((std::string(tag) + "_down_l0").c_str(), got_act, act_ref, 3e-2f, 2e-2f);
    check_close((std::string(tag) + "_up_l0").c_str(), got_x, x_ref, 3e-2f, 2e-2f);
}

void run_moe_mlx4_test(Context& ctx, int num_tokens, int top_k, int hidden, int intermediate, const char* tag) {
    constexpr int kNumResSlots = 4;
    constexpr int kNumTotalExperts = 16;
    std::mt19937 rng(9876543u ^ static_cast<uint32_t>(hidden + num_tokens * 19));
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);

    std::vector<bf16> h_x(static_cast<size_t>(num_tokens) * hidden);
    for (auto& v : h_x) v = bf16(dist(rng));

    DeviceArena arena(ctx, 128 * 1024 * 1024);
    std::vector<MoeMlx4SlotDesc> h_slots(kNumResSlots);
    std::vector<std::vector<float>> gu_refs(kNumResSlots), dn_refs(kNumResSlots);

    auto deq_ref = [](const std::vector<uint32_t>& p, const std::vector<bf16>& s,
                      const std::vector<bf16>& b, int N, int K) {
        std::vector<float> out(static_cast<size_t>(N) * K);
        const int ng = K / 64, nw = K / 8;
        for (int n = 0; n < N; ++n)
            for (int w = 0; w < nw; ++w) {
                const uint32_t word = p[static_cast<size_t>(n) * nw + w];
                const int g = (w * 8) / 64;
                const float sc = static_cast<float>(s[static_cast<size_t>(n) * ng + g]);
                const float bi = static_cast<float>(b[static_cast<size_t>(n) * ng + g]);
                for (int j = 0; j < 8; ++j)
                    out[static_cast<size_t>(n) * K + w * 8 + j] =
                        static_cast<float>((word >> (4 * j)) & 0xFu) * sc + bi;
            }
        return out;
    };

    for (int s = 0; s < kNumResSlots; ++s) {
        std::vector<float> gu_f(static_cast<size_t>(2 * intermediate) * hidden);
        std::vector<float> dn_f(static_cast<size_t>(hidden) * intermediate);
        for (auto& v : gu_f) v = dist(rng);
        for (auto& v : dn_f) v = dist(rng);
        std::vector<uint32_t> gup, dnp;
        std::vector<float> gus, gub, dns, dnb;
        quantize_mlx_affine_host(gu_f.data(), 2 * intermediate, hidden, 4, 64, gup, gus, gub);
        quantize_mlx_affine_host(dn_f.data(), hidden, intermediate, 4, 64, dnp, dns, dnb);
        std::vector<bf16> gus_b(gus.size()), gub_b(gub.size()), dns_b(dns.size()), dnb_b(dnb.size());
        for (size_t i = 0; i < gus.size(); ++i) { gus_b[i] = bf16(gus[i]); gub_b[i] = bf16(gub[i]); }
        for (size_t i = 0; i < dns.size(); ++i) { dns_b[i] = bf16(dns[i]); dnb_b[i] = bf16(dnb[i]); }
        gu_refs[s] = deq_ref(gup, gus_b, gub_b, 2 * intermediate, hidden);
        dn_refs[s] = deq_ref(dnp, dns_b, dnb_b, hidden, intermediate);

        auto* d_guw = static_cast<uint32_t*>(arena.allocate(gup.size() * sizeof(uint32_t), 64));
        auto* d_gus = static_cast<bf16*>(arena.allocate(gus_b.size() * sizeof(bf16), 64));
        auto* d_gub = static_cast<bf16*>(arena.allocate(gub_b.size() * sizeof(bf16), 64));
        auto* d_dnw = static_cast<uint32_t*>(arena.allocate(dnp.size() * sizeof(uint32_t), 64));
        auto* d_dns = static_cast<bf16*>(arena.allocate(dns_b.size() * sizeof(bf16), 64));
        auto* d_dnb = static_cast<bf16*>(arena.allocate(dnb_b.size() * sizeof(bf16), 64));
        ctx.copy_sync(d_guw, gup.data(), gup.size() * sizeof(uint32_t));
        ctx.copy_sync(d_gus, gus_b.data(), gus_b.size() * sizeof(bf16));
        ctx.copy_sync(d_gub, gub_b.data(), gub_b.size() * sizeof(bf16));
        ctx.copy_sync(d_dnw, dnp.data(), dnp.size() * sizeof(uint32_t));
        ctx.copy_sync(d_dns, dns_b.data(), dns_b.size() * sizeof(bf16));
        ctx.copy_sync(d_dnb, dnb_b.data(), dnb_b.size() * sizeof(bf16));
        h_slots[s] = MoeMlx4SlotDesc{d_guw, d_gus, d_gub, d_dnw, d_dns, d_dnb};
    }

    // Slot map: experts 1, 4, 7, 11 resident; others cold (-1)
    std::vector<int> h_slot_map(kNumTotalExperts, -1);
    h_slot_map[1] = 0; h_slot_map[4] = 1; h_slot_map[7] = 2; h_slot_map[11] = 3;
    std::vector<int> h_router_ids(static_cast<size_t>(num_tokens) * top_k);
    for (int i = 0; i < num_tokens * top_k; ++i) {
        static constexpr int pattern[8] = {1, 2, 4, 5, 7, 9, 11, 13};
        h_router_ids[i] = pattern[i % 8];
    }

    // Reference
    const int total_slots = num_tokens * top_k;
    std::vector<float> h_ref(static_cast<size_t>(total_slots) * intermediate, 0.0f);
    std::vector<float> down_ref(static_cast<size_t>(total_slots) * hidden, -7.25f);
    for (int idx = 0; idx < total_slots; ++idx) {
        const int slot = h_slot_map[h_router_ids[idx]];
        if (slot < 0) continue;
        const int tok = idx / top_k;
        for (int r = 0; r < intermediate; ++r) {
            float g = 0.0f, u = 0.0f;
            for (int k = 0; k < hidden; ++k) {
                const float xv = static_cast<float>(h_x[static_cast<size_t>(tok) * hidden + k]);
                g += gu_refs[slot][static_cast<size_t>(r) * hidden + k] * xv;
                u += gu_refs[slot][static_cast<size_t>(r + intermediate) * hidden + k] * xv;
            }
            const float sw = (g / (1.0f + std::exp(-g))) * u;
            h_ref[static_cast<size_t>(idx) * intermediate + r] = static_cast<float>(bf16(sw));
        }
        for (int o = 0; o < hidden; ++o) {
            float acc = 0.0f;
            for (int r = 0; r < intermediate; ++r) {
                acc += dn_refs[slot][static_cast<size_t>(o) * intermediate + r] *
                       h_ref[static_cast<size_t>(idx) * intermediate + r];
            }
            down_ref[static_cast<size_t>(idx) * hidden + o] = acc;
        }
    }

    auto* d_slots = static_cast<MoeMlx4SlotDesc*>(arena.allocate(h_slots.size() * sizeof(MoeMlx4SlotDesc), 64));
    auto* d_map = static_cast<int*>(arena.allocate(h_slot_map.size() * sizeof(int), 64));
    auto* d_rids = static_cast<int*>(arena.allocate(h_router_ids.size() * sizeof(int), 64));
    auto* d_x = static_cast<bf16*>(arena.allocate(h_x.size() * sizeof(bf16), 64));
    auto* d_h = static_cast<bf16*>(arena.allocate(h_ref.size() * sizeof(bf16), 64));
    auto* d_down = static_cast<float*>(arena.allocate(down_ref.size() * sizeof(float), 64));
    ctx.copy_sync(d_slots, h_slots.data(), h_slots.size() * sizeof(MoeMlx4SlotDesc));
    ctx.copy_sync(d_map, h_slot_map.data(), h_slot_map.size() * sizeof(int));
    ctx.copy_sync(d_rids, h_router_ids.data(), h_router_ids.size() * sizeof(int));
    ctx.copy_sync(d_x, h_x.data(), h_x.size() * sizeof(bf16));

    // Sentinel fill to verify cold experts are untouched!
    std::vector<float> init_down(down_ref.size(), -7.25f);
    ctx.copy_sync(d_down, init_down.data(), init_down.size() * sizeof(float));

    // Routed L0 test
    ze_command_list_desc_t cl_desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx.compute_ordinal(), 0};
    ze_command_list_handle_t cl = nullptr;
    zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cl_desc, &cl);
    detail::append_moe_mlx4_gate_up_swiglu_routed_bf16_l0(ctx, cl, d_slots, d_map, d_rids, d_x, d_h, num_tokens, top_k, hidden, intermediate);
    zeCommandListAppendBarrier(cl, nullptr, 0, nullptr);
    detail::append_moe_mlx4_down_to_rank_routed_f32_l0(ctx, cl, d_slots, d_map, d_rids, d_h, d_down, num_tokens, top_k, intermediate, hidden);
    zeCommandListClose(cl);
    zeCommandQueueExecuteCommandLists(ctx.ze_compute_queue(), 1, &cl, nullptr);
    ctx.sync_compute();
    zeCommandListDestroy(cl);

    std::vector<float> got_down(down_ref.size());
    ctx.copy_sync(got_down.data(), d_down, got_down.size() * sizeof(float));
    float max_diff = 0.0f;
    int bad = 0;
    for (size_t i = 0; i < down_ref.size(); ++i) {
        const float d = std::fabs(got_down[i] - down_ref[i]);
        if (d > max_diff) max_diff = d;
        if (d > 4e-2f + 2e-2f * std::fabs(down_ref[i])) ++bad;
    }
    if (bad == 0) {
        std::printf("[PASS] %s_routed_l0 (max_diff=%.5f)\n", tag, max_diff);
    } else {
        std::printf("[FAIL] %s_routed_l0 (bad=%d max_diff=%.5f)\n", tag, bad, max_diff);
        ++g_failures;
    }

    // Explicit slots eager test (only resident slots)
    std::vector<int> h_sel, h_toks, h_ranks;
    for (int idx = 0; idx < total_slots; ++idx) {
        const int sl = h_slot_map[h_router_ids[idx]];
        if (sl >= 0) {
            h_sel.push_back(sl);
            h_toks.push_back(idx / top_k);
            h_ranks.push_back(idx % top_k);
        }
    }
    auto* d_sel = static_cast<int*>(arena.allocate(h_sel.size() * sizeof(int), 64));
    auto* d_toks = static_cast<int*>(arena.allocate(h_toks.size() * sizeof(int), 64));
    auto* d_ranks = static_cast<int*>(arena.allocate(h_ranks.size() * sizeof(int), 64));
    ctx.copy_sync(d_sel, h_sel.data(), h_sel.size() * sizeof(int));
    ctx.copy_sync(d_toks, h_toks.data(), h_toks.size() * sizeof(int));
    ctx.copy_sync(d_ranks, h_ranks.data(), h_ranks.size() * sizeof(int));
    ctx.copy_sync(d_down, init_down.data(), init_down.size() * sizeof(float));

    auto ev = moe_mlx4_gate_up_swiglu_bf16(ctx, d_slots, d_sel, d_toks, d_x, d_h,
                                           static_cast<int>(h_sel.size()), hidden, intermediate);
    moe_mlx4_down_to_rank_f32(ctx, d_slots, d_sel, d_ranks, d_toks, d_h, d_down,
                              static_cast<int>(h_sel.size()), top_k, intermediate, hidden, &ev);
    ctx.sync_compute();
    ctx.copy_sync(got_down.data(), d_down, got_down.size() * sizeof(float));
    max_diff = 0.0f; bad = 0;
    for (size_t i = 0; i < down_ref.size(); ++i) {
        const float d = std::fabs(got_down[i] - down_ref[i]);
        if (d > max_diff) max_diff = d;
        if (d > 4e-2f + 2e-2f * std::fabs(down_ref[i])) ++bad;
    }
    if (bad == 0) {
        std::printf("[PASS] %s_explicit_eager (max_diff=%.5f)\n", tag, max_diff);
    } else {
        std::printf("[FAIL] %s_explicit_eager (bad=%d max_diff=%.5f)\n", tag, bad, max_diff);
        ++g_failures;
    }
}

void run_grouped_mlx4_prefill_test(Context& ctx, int hidden, int intermediate, const char* tag) {
    // Variable token counts across 6 experts including 0-token, <64, ==64, and >64 (>1 M-tile).
    const std::vector<int> counts = {19, 0, 73, 64, 5, 131};
    const int num_experts = static_cast<int>(counts.size());
    std::vector<int32_t> h_offsets(num_experts + 1, 0);
    for (int e = 0; e < num_experts; ++e) h_offsets[e + 1] = h_offsets[e] + counts[e];
    const int total_tokens = h_offsets.back();

    std::mt19937 rng(777 + hidden + intermediate);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<bf16> h_x(static_cast<size_t>(total_tokens) * hidden);
    for (auto& v : h_x) v = bf16(dist(rng));

    DeviceArena arena(ctx, 128 * 1024 * 1024);
    std::vector<MoeMlx4SlotDesc> h_slots(num_experts);
    std::vector<std::vector<float>> gu_refs(num_experts), dn_refs(num_experts);

    for (int e = 0; e < num_experts; ++e) {
        std::vector<float> gu_w(static_cast<size_t>(2 * intermediate) * hidden);
        std::vector<float> dn_w(static_cast<size_t>(hidden) * intermediate);
        for (auto& v : gu_w) v = dist(rng);
        for (auto& v : dn_w) v = dist(rng);

        std::vector<uint32_t> gup, dnp;
        std::vector<float> gus, gub, dns, dnb;
        quantize_mlx_affine_host(gu_w.data(), 2 * intermediate, hidden, 4, 64, gup, gus, gub);
        quantize_mlx_affine_host(dn_w.data(), hidden, intermediate, 4, 64, dnp, dns, dnb);

        std::vector<bf16> gus_b(gus.size()), gub_b(gub.size()), dns_b(dns.size()), dnb_b(dnb.size());
        std::vector<float> gus_e(gus.size()), gub_e(gub.size()), dns_e(dns.size()), dnb_e(dnb.size());
        for (size_t i = 0; i < gus.size(); ++i) {
            gus_b[i] = bf16(gus[i]); gub_b[i] = bf16(gub[i]);
            gus_e[i] = static_cast<float>(gus_b[i]); gub_e[i] = static_cast<float>(gub_b[i]);
        }
        for (size_t i = 0; i < dns.size(); ++i) {
            dns_b[i] = bf16(dns[i]); dnb_b[i] = bf16(dnb[i]);
            dns_e[i] = static_cast<float>(dns_b[i]); dnb_e[i] = static_cast<float>(dnb_b[i]);
        }
        gu_refs[e] = ref_dequant_mlx(gup, gus_e, gub_e, 2 * intermediate, hidden, 4, 64);
        dn_refs[e] = ref_dequant_mlx(dnp, dns_e, dnb_e, hidden, intermediate, 4, 64);

        auto* d_guw = static_cast<uint32_t*>(arena.allocate(gup.size() * sizeof(uint32_t), 64));
        auto* d_gus = static_cast<bf16*>(arena.allocate(gus_b.size() * sizeof(bf16), 64));
        auto* d_gub = static_cast<bf16*>(arena.allocate(gub_b.size() * sizeof(bf16), 64));
        auto* d_dnw = static_cast<uint32_t*>(arena.allocate(dnp.size() * sizeof(uint32_t), 64));
        auto* d_dns = static_cast<bf16*>(arena.allocate(dns_b.size() * sizeof(bf16), 64));
        auto* d_dnb = static_cast<bf16*>(arena.allocate(dnb_b.size() * sizeof(bf16), 64));
        ctx.copy_sync(d_guw, gup.data(), gup.size() * sizeof(uint32_t));
        ctx.copy_sync(d_gus, gus_b.data(), gus_b.size() * sizeof(bf16));
        ctx.copy_sync(d_gub, gub_b.data(), gub_b.size() * sizeof(bf16));
        ctx.copy_sync(d_dnw, dnp.data(), dnp.size() * sizeof(uint32_t));
        ctx.copy_sync(d_dns, dns_b.data(), dns_b.size() * sizeof(bf16));
        ctx.copy_sync(d_dnb, dnb_b.data(), dnb_b.size() * sizeof(bf16));
        h_slots[e] = MoeMlx4SlotDesc{d_guw, d_gus, d_gub, d_dnw, d_dns, d_dnb};
    }

    auto* d_slots = static_cast<MoeMlx4SlotDesc*>(arena.allocate(h_slots.size() * sizeof(MoeMlx4SlotDesc), 64));
    auto* d_off = static_cast<int32_t*>(arena.allocate(h_offsets.size() * sizeof(int32_t), 64));
    auto* d_x = static_cast<bf16*>(arena.allocate(h_x.size() * sizeof(bf16), 64));
    auto* d_h = static_cast<bf16*>(arena.allocate(static_cast<size_t>(total_tokens) * intermediate * sizeof(bf16), 64));
    auto* d_out = static_cast<float*>(arena.allocate(static_cast<size_t>(total_tokens) * hidden * sizeof(float), 64));
    ctx.copy_sync(d_slots, h_slots.data(), h_slots.size() * sizeof(MoeMlx4SlotDesc));
    ctx.copy_sync(d_off, h_offsets.data(), h_offsets.size() * sizeof(int32_t));
    ctx.copy_sync(d_x, h_x.data(), h_x.size() * sizeof(bf16));

    auto ev_gu = grouped_swiglu_gemm_mlx4_bf16(
        ctx, d_x, d_slots, d_off, d_h, num_experts, total_tokens, intermediate, hidden);
    (void)grouped_gemm_mlx4_down_f32(
        ctx, d_h, d_slots, d_off, d_out, num_experts, total_tokens, hidden, intermediate, &ev_gu);
    ctx.sync_compute();

    std::vector<bf16> got_h(static_cast<size_t>(total_tokens) * intermediate);
    std::vector<float> got_out(static_cast<size_t>(total_tokens) * hidden);
    ctx.copy_sync(got_h.data(), d_h, got_h.size() * sizeof(bf16));
    ctx.copy_sync(got_out.data(), d_out, got_out.size() * sizeof(float));

    // Spot-check all rows of expert 0, 2, 4, and sample rows of expert 5 against exact CPU ref.
    std::vector<float> ref_h(got_h.size(), 0.0f);
    std::vector<float> ref_out(got_out.size(), 0.0f);
    for (int e = 0; e < num_experts; ++e) {
        for (int r = h_offsets[e]; r < h_offsets[e + 1]; ++r) {
            for (int i = 0; i < intermediate; ++i) {
                float g = 0.0f, u = 0.0f;
                for (int k = 0; k < hidden; ++k) {
                    const float xv = static_cast<float>(h_x[static_cast<size_t>(r) * hidden + k]);
                    g += xv * gu_refs[e][static_cast<size_t>(i) * hidden + k];
                    u += xv * gu_refs[e][static_cast<size_t>(i + intermediate) * hidden + k];
                }
                ref_h[static_cast<size_t>(r) * intermediate + i] =
                    static_cast<float>(bf16((g / (1.0f + std::exp(-g))) * u));
            }
            for (int n = 0; n < hidden; ++n) {
                float acc = 0.0f;
                for (int i = 0; i < intermediate; ++i) {
                    acc += ref_h[static_cast<size_t>(r) * intermediate + i] *
                           dn_refs[e][static_cast<size_t>(n) * intermediate + i];
                }
                ref_out[static_cast<size_t>(r) * hidden + n] = acc;
            }
        }
    }

    float max_dh = 0.0f, max_do = 0.0f;
    int bad_h = 0, bad_o = 0;
    for (size_t i = 0; i < got_h.size(); ++i) {
        const float d = std::fabs(static_cast<float>(got_h[i]) - ref_h[i]);
        if (d > max_dh) max_dh = d;
        if (d > 4e-2f + 3e-2f * std::fabs(ref_h[i])) ++bad_h;
    }
    for (size_t i = 0; i < got_out.size(); ++i) {
        const float d = std::fabs(got_out[i] - ref_out[i]);
        if (d > max_do) max_do = d;
        if (d > 6e-2f + 3e-2f * std::fabs(ref_out[i])) ++bad_o;
    }
    if (bad_h == 0 && bad_o == 0) {
        std::printf("[PASS] %s_grouped_xmx (rows=%d max_dh=%.5f max_do=%.5f)\n",
                    tag, total_tokens, max_dh, max_do);
    } else {
        std::printf("[FAIL] %s_grouped_xmx (bad_h=%d bad_o=%d max_dh=%.5f max_do=%.5f)\n",
                    tag, bad_h, bad_o, max_dh, max_do);
        ++g_failures;
    }
}

    void test_gemv_r7_r8_one(Context& ctx, int bits, int M, int N, int K, const char* tag) {
        std::mt19937 rng(1234 + bits * 97 + M * 13 + N * 5 + K);
        std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
        std::vector<float> w_f32(static_cast<size_t>(N) * K);
        for (auto& v : w_f32) v = dist(rng);
        std::vector<uint32_t> packed;
        std::vector<float> scales_f32, biases_f32;
        quantize_mlx_affine_host(w_f32.data(), N, K, bits, 64, packed, scales_f32, biases_f32);
        std::vector<bf16> scales_b(scales_f32.size()), biases_b(biases_f32.size());
        std::vector<float> scales_e(scales_f32.size()), biases_e(biases_f32.size());
        for (size_t i = 0; i < scales_f32.size(); ++i) {
            scales_b[i] = bf16(scales_f32[i]); biases_b[i] = bf16(biases_f32[i]);
            scales_e[i] = static_cast<float>(scales_b[i]); biases_e[i] = static_cast<float>(biases_b[i]);
        }
        auto w_ref = ref_dequant_mlx(packed, scales_e, biases_e, N, K, bits, 64);
        std::vector<bf16> x_h(static_cast<size_t>(M) * K);
        std::vector<float> x_e(x_h.size());
        for (size_t i = 0; i < x_h.size(); ++i) { x_h[i] = bf16(dist(rng)); x_e[i] = static_cast<float>(x_h[i]); }
        std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                const float* xr = x_e.data() + static_cast<size_t>(m) * K;
                const float* wr = w_ref.data() + static_cast<size_t>(n) * K;
                for (int k = 0; k < K; ++k) acc += xr[k] * wr[k];
                y_ref[static_cast<size_t>(m) * N + n] = acc;
            }
        }
        const int packed_cols = static_cast<int>((static_cast<int64_t>(K) * bits) / 32);
        const int ng = K / 64;
        DeviceArena arena(ctx, 96 * 1024 * 1024);
        auto* d_w = arena.allocate(packed.size() * sizeof(uint32_t), 64);
        auto* d_s = arena.allocate(scales_b.size() * sizeof(bf16), 64);
        auto* d_b = arena.allocate(biases_b.size() * sizeof(bf16), 64);
        auto* d_x = arena.allocate(x_h.size() * sizeof(bf16), 64);
        auto* d_y = arena.allocate(static_cast<size_t>(M) * N * sizeof(bf16), 64);
        ctx.copy_sync(d_w, packed.data(), packed.size() * sizeof(uint32_t));
        ctx.copy_sync(d_s, scales_b.data(), scales_b.size() * sizeof(bf16));
        ctx.copy_sync(d_b, biases_b.data(), biases_b.size() * sizeof(bf16));
        ctx.copy_sync(d_x, x_h.data(), x_h.size() * sizeof(bf16));
        auto vw = TensorView::make_2d(d_w, N, packed_cols, DType::U32);
        auto vs = TensorView::make_2d(d_s, N, ng, DType::BF16);
        auto vb = TensorView::make_2d(d_b, N, ng, DType::BF16);
        auto vx = TensorView::make_2d(d_x, M, K, DType::BF16);
        auto vy = TensorView::make_2d(d_y, M, N, DType::BF16);

        gemv_mlx_affine_bf16(ctx, vw, vs, vb, vx, vy, bits, 64);
        ctx.sync_compute();
        std::vector<bf16> got_y(static_cast<size_t>(M) * N);
        ctx.copy_sync(got_y.data(), d_y, got_y.size() * sizeof(bf16));
        check_close((std::string(tag) + "_eager").c_str(), got_y, y_ref, 5e-2f, 2e-2f);

        DeviceArena g_arena(ctx, 4 * 1024 * 1024);
        GraphBuilder gb(ctx, g_arena);
        gb.gemv_mlx_affine_bf16(gb.bind_external(vw), gb.bind_external(vs),
                                gb.bind_external(vb), gb.bind_external(vx),
                                bits, 64, gb.bind_external(vy));
        auto exec = gb.compile(false, false);
        exec.replay(true);
        ctx.copy_sync(got_y.data(), d_y, got_y.size() * sizeof(bf16));
        check_close((std::string(tag) + "_l0").c_str(), got_y, y_ref, 5e-2f, 2e-2f);
    }

    void test_gate_up_swiglu_r8_one(Context& ctx, int bits, int ff_dim, int K, const char* tag) {
        constexpr int M = 8;
        const int N2 = ff_dim * 2;
        std::mt19937 rng(4321 + bits * 131 + ff_dim + K);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        std::vector<float> w_f32(static_cast<size_t>(N2) * K);
        for (auto& v : w_f32) v = dist(rng);
        std::vector<uint32_t> packed;
        std::vector<float> scales_f32, biases_f32;
        quantize_mlx_affine_host(w_f32.data(), N2, K, bits, 64, packed, scales_f32, biases_f32);
        std::vector<bf16> scales_b(scales_f32.size()), biases_b(biases_f32.size());
        std::vector<float> scales_e(scales_f32.size()), biases_e(biases_f32.size());
        for (size_t i = 0; i < scales_f32.size(); ++i) {
            scales_b[i] = bf16(scales_f32[i]); biases_b[i] = bf16(biases_f32[i]);
            scales_e[i] = static_cast<float>(scales_b[i]); biases_e[i] = static_cast<float>(biases_b[i]);
        }
        auto w_ref = ref_dequant_mlx(packed, scales_e, biases_e, N2, K, bits, 64);
        std::vector<bf16> x_h(static_cast<size_t>(M) * K);
        std::vector<float> x_e(x_h.size());
        for (size_t i = 0; i < x_h.size(); ++i) { x_h[i] = bf16(dist(rng)); x_e[i] = static_cast<float>(x_h[i]); }
        std::vector<float> sw_ref(static_cast<size_t>(M) * ff_dim, 0.0f);
        for (int m = 0; m < M; ++m) {
            const float* xr = x_e.data() + static_cast<size_t>(m) * K;
            for (int f = 0; f < ff_dim; ++f) {
                float g = 0.0f, u = 0.0f;
                const float* gr = w_ref.data() + static_cast<size_t>(f) * K;
                const float* ur = w_ref.data() + static_cast<size_t>(f + ff_dim) * K;
                for (int k = 0; k < K; ++k) { g += xr[k] * gr[k]; u += xr[k] * ur[k]; }
                sw_ref[static_cast<size_t>(m) * ff_dim + f] = (g / (1.0f + std::exp(-g))) * u;
            }
        }
        const int packed_cols = static_cast<int>((static_cast<int64_t>(K) * bits) / 32);
        const int ng = K / 64;
        DeviceArena arena(ctx, 128 * 1024 * 1024);
        auto* d_w = arena.allocate(packed.size() * sizeof(uint32_t), 64);
        auto* d_s = arena.allocate(scales_b.size() * sizeof(bf16), 64);
        auto* d_b = arena.allocate(biases_b.size() * sizeof(bf16), 64);
        auto* d_x = arena.allocate(x_h.size() * sizeof(bf16), 64);
        auto* d_y = arena.allocate(static_cast<size_t>(M) * ff_dim * sizeof(bf16), 64);
        ctx.copy_sync(d_w, packed.data(), packed.size() * sizeof(uint32_t));
        ctx.copy_sync(d_s, scales_b.data(), scales_b.size() * sizeof(bf16));
        ctx.copy_sync(d_b, biases_b.data(), biases_b.size() * sizeof(bf16));
        ctx.copy_sync(d_x, x_h.data(), x_h.size() * sizeof(bf16));
        auto vw = TensorView::make_2d(d_w, N2, packed_cols, DType::U32);
        auto vs = TensorView::make_2d(d_s, N2, ng, DType::BF16);
        auto vb = TensorView::make_2d(d_b, N2, ng, DType::BF16);
        auto vx = TensorView::make_2d(d_x, M, K, DType::BF16);
        auto vy = TensorView::make_2d(d_y, M, ff_dim, DType::BF16);

        gemv_mlx_affine_gate_up_swiglu_bf16(ctx, vw, vs, vb, vx, vy, bits, 64);
        ctx.sync_compute();
        std::vector<bf16> got(static_cast<size_t>(M) * ff_dim);
        ctx.copy_sync(got.data(), d_y, got.size() * sizeof(bf16));
        check_close((std::string(tag) + "_eager").c_str(), got, sw_ref, 5e-2f, 3e-2f);

        DeviceArena g_arena(ctx, 4 * 1024 * 1024);
        GraphBuilder gb(ctx, g_arena);
        gb.gemv_mlx_affine_gate_up_swiglu_bf16(gb.bind_external(vw), gb.bind_external(vs),
                                               gb.bind_external(vb), gb.bind_external(vx),
                                               bits, 64, gb.bind_external(vy));
        auto exec = gb.compile(false, false);
        exec.replay(true);
        ctx.copy_sync(got.data(), d_y, got.size() * sizeof(bf16));
        check_close((std::string(tag) + "_l0").c_str(), got, sw_ref, 5e-2f, 3e-2f);
    }

    } // namespace

int main() {
    Context ctx;
    std::printf("=== Aurex MLX Affine 4-bit / 8-bit Kernel & L0 Graph Tests ===\n");

    // 4-bit BF16 params (native Qwen3-0.6B / Qwen3.5-0.8B shapes)
    run_suite<true>(ctx, 4, 64, 1, 1024, 1024, "mlx4_bf16_m1_1024x1024");
    run_suite<true>(ctx, 4, 64, 1, 6144, 1024, "mlx4_bf16_m1_6144x1024");
    run_suite<true>(ctx, 4, 64, 1, 1024, 3072, "mlx4_bf16_m1_1024x3072");
    run_suite<true>(ctx, 4, 64, 1, 1024, 3584, "mlx4_bf16_m1_1024x3584");
    run_suite<true>(ctx, 4, 64, 2, 2048, 1024, "mlx4_bf16_m2_2048x1024");
    run_suite<true>(ctx, 4, 64, 4, 1024, 3584, "mlx4_bf16_m4_1024x3584");
    run_suite<true>(ctx, 4, 64, 13, 1024, 1024, "mlx4_bf16_m13_unaligned");
    run_suite<true>(ctx, 4, 64, 128, 3584, 1024, "mlx4_bf16_m128_3584x1024");
    run_suite<true>(ctx, 4, 64, 71, 1024, 3072, "mlx4_bf16_m71_1024x3072");

    // 8-bit BF16 params
    run_suite<true>(ctx, 8, 64, 1, 1024, 1024, "mlx8_bf16_m1_1024x1024");
    run_suite<true>(ctx, 8, 64, 1, 1024, 3584, "mlx8_bf16_m1_1024x3584");
    run_suite<true>(ctx, 8, 64, 3, 2048, 1024, "mlx8_bf16_m3_2048x1024");
    run_suite<true>(ctx, 8, 64, 19, 1024, 1024, "mlx8_bf16_m19_unaligned");
    run_suite<true>(ctx, 8, 64, 128, 3584, 1024, "mlx8_bf16_m128_3584x1024");

    // 2-bit BF16 params
    run_suite<true>(ctx, 2, 64, 1, 1024, 1024, "mlx2_bf16_m1_1024x1024");
    run_suite<true>(ctx, 2, 64, 2, 2048, 1024, "mlx2_bf16_m2_2048x1024");
    run_suite<true>(ctx, 2, 64, 17, 1024, 1024, "mlx2_bf16_m17_unaligned");
    run_suite<true>(ctx, 2, 64, 128, 3584, 1024, "mlx2_bf16_m128_3584x1024");

    // 3-bit BF16 params (native Qwen3-0.6B / Qwen3.5-0.8B 3-bit shapes)
    run_suite<true>(ctx, 3, 64, 1, 1024, 1024, "mlx3_bf16_m1_1024x1024");
    run_suite<true>(ctx, 3, 64, 1, 6144, 1024, "mlx3_bf16_m1_6144x1024");
    run_suite<true>(ctx, 3, 64, 1, 1024, 3072, "mlx3_bf16_m1_1024x3072");
    run_suite<true>(ctx, 3, 64, 1, 1024, 3584, "mlx3_bf16_m1_1024x3584");
    run_suite<true>(ctx, 3, 64, 3, 2048, 1024, "mlx3_bf16_m3_2048x1024");
    run_suite<true>(ctx, 3, 64, 13, 1024, 1024, "mlx3_bf16_m13_unaligned");
    run_suite<true>(ctx, 3, 64, 128, 3584, 1024, "mlx3_bf16_m128_3584x1024");
    run_suite<true>(ctx, 3, 64, 71, 1024, 3072, "mlx3_bf16_m71_1024x3072");

    // 5-bit BF16 params
    run_suite<true>(ctx, 5, 64, 1, 1024, 1024, "mlx5_bf16_m1_1024x1024");
    run_suite<true>(ctx, 5, 64, 4, 1024, 3072, "mlx5_bf16_m4_1024x3072");
    run_suite<true>(ctx, 5, 64, 19, 1024, 1024, "mlx5_bf16_m19_unaligned");
    run_suite<true>(ctx, 5, 64, 128, 3584, 1024, "mlx5_bf16_m128_3584x1024");

    // 6-bit BF16 params (native Qwen3-0.6B / Qwen3.5-0.8B 6-bit shapes)
    run_suite<true>(ctx, 6, 64, 1, 1024, 1024, "mlx6_bf16_m1_1024x1024");
    run_suite<true>(ctx, 6, 64, 1, 6144, 1024, "mlx6_bf16_m1_6144x1024");
    run_suite<true>(ctx, 6, 64, 1, 1024, 3072, "mlx6_bf16_m1_1024x3072");
    run_suite<true>(ctx, 6, 64, 1, 1024, 3584, "mlx6_bf16_m1_1024x3584");
    run_suite<true>(ctx, 6, 64, 2, 2048, 1024, "mlx6_bf16_m2_2048x1024");
    run_suite<true>(ctx, 6, 64, 15, 1024, 1024, "mlx6_bf16_m15_unaligned");
    run_suite<true>(ctx, 6, 64, 128, 3584, 1024, "mlx6_bf16_m128_3584x1024");
    run_suite<true>(ctx, 6, 64, 71, 1024, 3072, "mlx6_bf16_m71_1024x3072");

    // F32 params + group_size=32/128 fallback paths
    run_suite<false>(ctx, 3, 64, 1, 256, 512, "mlx3_f32_m1_256x512");
    run_suite<false>(ctx, 6, 64, 16, 128, 256, "mlx6_f32_m16_128x256");
    run_suite<true>(ctx, 3, 32, 1, 128, 192, "mlx3_bf16_gs32_fb");
    run_suite<true>(ctx, 5, 128, 2, 128, 256, "mlx5_bf16_gs128_fb");
    run_suite<false>(ctx, 4, 64, 1, 256, 512, "mlx4_f32_m1_256x512");
    run_suite<false>(ctx, 8, 64, 16, 128, 256, "mlx8_f32_m16_128x256");
    run_suite<true>(ctx, 4, 32, 1, 128, 192, "mlx4_bf16_gs32_fb");
    run_suite<true>(ctx, 8, 128, 2, 128, 256, "mlx8_bf16_gs128_fb");

    // Qwen4-35B-A3B & Qwen3.8-Flash-Next MLX 4-bit HC & MoE tests (eager + native L0)
    run_hc_mlx4_test(ctx, 1, 2048, 256, "hc_mlx4_35b_r1");
    run_hc_mlx4_test(ctx, 2, 2048, 256, "hc_mlx4_35b_r2");
    run_hc_mlx4_test(ctx, 1, 2560, 320, "hc_mlx4_38_r1");
    run_moe_mlx4_test(ctx, 1, 8, 2048, 512, "moe_mlx4_35b_t1");
    run_moe_mlx4_test(ctx, 2, 8, 2048, 512, "moe_mlx4_35b_t2");
    run_moe_mlx4_test(ctx, 1, 8, 2560, 640, "moe_mlx4_38_t1");
    run_grouped_mlx4_prefill_test(ctx, 256, 128, "grouped_mlx4_256x128");
    run_grouped_mlx4_prefill_test(ctx, 512, 256, "grouped_mlx4_512x256");
    run_suite<true>(ctx, 4, 64, 512, 256, 512, "mlx4_bf16_m512_256x512_smallgrid");

    // DFlash2 single-pass 7-row (LM Head / Selector) and 8-row (Backbone / GateUpSwiGLU) tests
    std::printf("\n=== Single-Pass 7-Row / 8-Row MLX Affine GEMV & SwiGLU Tests ===\n");
    for (int bits : {2, 3, 4, 5, 6, 8}) {
        const std::string p = "mlx" + std::to_string(bits);
        test_gemv_r7_r8_one(ctx, bits, 7, 8192, 2048, (p + "_r7_lmhead_8192x2048").c_str());
        test_gemv_r7_r8_one(ctx, bits, 7, 256, 2048, (p + "_r7_sel_256x2048").c_str());
        test_gemv_r7_r8_one(ctx, bits, 8, 2048, 2048, (p + "_r8_q_2048x2048").c_str());
        test_gemv_r7_r8_one(ctx, bits, 8, 256, 2048, (p + "_r8_kv_256x2048").c_str());
        test_gemv_r7_r8_one(ctx, bits, 8, 2048, 6144, (p + "_r8_dn_2048x6144").c_str());
        test_gemv_r7_r8_one(ctx, bits, 8, 2048, 10240, (p + "_r8_fc_2048x10240").c_str());
        test_gate_up_swiglu_r8_one(ctx, bits, 6144, 2048, (p + "_r8_gu_6144x2048").c_str());
    }

    std::printf("\n=== Kernel Diagnostics (Spill & Private Mem Gate) ===\n");
    ctx.dump_kernel_diagnostics();

    if (g_failures > 0) {
        std::printf("\nFAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("\nALL MLX QUANT TESTS PASSED!\n");
    return 0;
}
