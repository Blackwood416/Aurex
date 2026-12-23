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
    const int pack_factor = 32 / bits;
    const uint32_t mask = (1u << bits) - 1u;
    const int packed_cols = K / pack_factor;
    const int num_groups = K / group_size;
    std::vector<float> out(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            const uint32_t word = packed[static_cast<size_t>(n) * packed_cols + (k / pack_factor)];
            const uint32_t q = (word >> ((k % pack_factor) * bits)) & mask;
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

    const int packed_cols = K / (32 / bits);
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

    // F32 params + group_size=32/128 fallback paths
    run_suite<false>(ctx, 4, 64, 1, 256, 512, "mlx4_f32_m1_256x512");
    run_suite<false>(ctx, 8, 64, 16, 128, 256, "mlx8_f32_m16_128x256");
    run_suite<true>(ctx, 4, 32, 1, 128, 192, "mlx4_bf16_gs32_fb");
    run_suite<true>(ctx, 8, 128, 2, 128, 256, "mlx8_bf16_gs128_fb");

    std::printf("\n=== Kernel Diagnostics (Spill & Private Mem Gate) ===\n");
    ctx.dump_kernel_diagnostics();

    if (g_failures > 0) {
        std::printf("\nFAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("\nALL MLX QUANT TESTS PASSED!\n");
    return 0;
}
