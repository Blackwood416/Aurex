#include "aurex/aurex.hpp"
#include "test_common.hpp"
#include "aurex/ops_gemm_ext.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace aurex;

namespace {

int g_pass = 0;
int g_fail = 0;

void fill_bf16(std::vector<bf16>& v, uint32_t seed, float lo = -0.5f, float hi = 0.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& x : v) x = bf16(d(rng));
}

float apply_epi_cpu(float val, EpilogueKind epi, float bias_val, float res_val) {
    if (epi == EpilogueKind::Bias || epi == EpilogueKind::BiasSiLU ||
        epi == EpilogueKind::BiasGELU || epi == EpilogueKind::BiasReLU ||
        epi == EpilogueKind::BiasResidualAdd) {
        val += bias_val;
    }
    if (epi == EpilogueKind::SiLU || epi == EpilogueKind::BiasSiLU) {
        val = val / (1.0f + std::exp(-val));
    } else if (epi == EpilogueKind::GELU || epi == EpilogueKind::BiasGELU) {
        const float z = 0.7978845608f * (val + 0.044715f * val * val * val);
        val = 0.5f * val * (1.0f + std::tanh(z));
    } else if (epi == EpilogueKind::ReLU || epi == EpilogueKind::BiasReLU) {
        val = std::max(val, 0.0f);
    }
    if (epi == EpilogueKind::ResidualAdd || epi == EpilogueKind::BiasResidualAdd) {
        val += res_val;
    }
    return val;
}

int compare_bf16_ref(const std::vector<bf16>& got, const std::vector<float>& ref,
                     float& max_abs, float& max_rel) {
    max_abs = 0.0f;
    max_rel = 0.0f;
    int errs = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float g = static_cast<float>(got[i]);
        const float r = ref[i];
        const float diff = std::abs(g - r);
        const float mag = std::max(std::abs(g), std::abs(r));
        const float tol = 3.5e-2f + 2.5e-2f * mag;
        if (diff > max_abs) max_abs = diff;
        if (mag > 1e-4f && (diff / mag) > max_rel) max_rel = diff / mag;
        if (!(diff <= tol) || std::isnan(g) || std::isinf(g)) {
            if (errs < 3) {
                std::printf("    MISMATCH idx=%zu got=%.5f ref=%.5f diff=%.5f tol=%.5f\n",
                            i, g, r, diff, tol);
            }
            ++errs;
        }
    }
    return errs;
}

struct L0CmdListGuard {
    ze_command_list_handle_t list = nullptr;
    L0CmdListGuard(Context& ctx) {
        ze_command_list_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
        desc.commandQueueGroupOrdinal = ctx.compute_ordinal();
        ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &desc, &list),
                 "zeCommandListCreate");
    }
    ~L0CmdListGuard() {
        if (list) zeCommandListDestroy(list);
    }
    void close_and_run(Context& ctx) {
        ze_check(zeCommandListClose(list), "zeCommandListClose");
        ctx.execute_command_list(list, true);
    }
};

void test_gemm_2d(Context& ctx, DeviceArena& arena, const std::string& name,
                  int M, int N, int K, bool is_nt, EpilogueKind epi, float alpha,
                  BLayout b_layout = BLayout::RowMajor, bool sample_check_only = false) {
    arena.reset();
    const size_t nA = static_cast<size_t>(M) * K;
    const size_t nB = static_cast<size_t>(N) * K;
    const size_t nC = static_cast<size_t>(M) * N;

    std::vector<bf16> hA(nA), hB(nB), hBias(N), hRes(nC);
    fill_bf16(hA, 1001 + M * 7 + K);
    fill_bf16(hB, 2002 + N * 13 + K);
    fill_bf16(hBias, 3003 + N, -0.3f, 0.3f);
    fill_bf16(hRes, 4004 + M + N, -0.5f, 0.5f);

    auto dA = TensorView::make_2d(arena.allocate(nA * 2), M, K, DType::BF16);
    auto dB = is_nt ? TensorView::make_2d(arena.allocate(nB * 2), N, K, DType::BF16, b_layout)
                    : TensorView::make_2d(arena.allocate(nB * 2), K, N, DType::BF16, b_layout);
    auto dC_eager = TensorView::make_2d(arena.allocate(nC * 2), M, N, DType::BF16);
    auto dC_l0    = TensorView::make_2d(arena.allocate(nC * 2), M, N, DType::BF16);
    auto dBias    = TensorView::make_1d(arena.allocate(static_cast<size_t>(N) * 2), N, DType::BF16);
    auto dRes     = TensorView::make_2d(arena.allocate(nC * 2), M, N, DType::BF16);

    ctx.copy_sync(dA.data, hA.data(), nA * 2);
    ctx.copy_sync(dB.data, hB.data(), nB * 2);
    ctx.copy_sync(dBias.data, hBias.data(), static_cast<size_t>(N) * 2);
    ctx.copy_sync(dRes.data, hRes.data(), nC * 2);

    const TensorView* bias_ptr =
        (epi == EpilogueKind::Bias || epi == EpilogueKind::BiasSiLU ||
         epi == EpilogueKind::BiasGELU || epi == EpilogueKind::BiasReLU ||
         epi == EpilogueKind::BiasResidualAdd) ? &dBias : nullptr;
    const TensorView* res_ptr =
        (epi == EpilogueKind::ResidualAdd || epi == EpilogueKind::BiasResidualAdd) ? &dRes : nullptr;

    // 1. Eager path
    if (is_nt) {
        gemm_bf16_nt(ctx, dA, dB, dC_eager, epi, bias_ptr, res_ptr, alpha);
    } else {
        gemm_bf16_ext(ctx, dA, dB, dC_eager, epi, bias_ptr, res_ptr, alpha, false);
    }
    ctx.sync_compute();

    // 2. Native L0 Command List path
    L0CmdListGuard cmd(ctx);
    std::string kernel_tag;
    if (is_nt) {
        kernel_tag = l0::append_gemm_bf16_nt_l0(ctx, cmd.list, dA, dB, dC_l0, epi, bias_ptr, res_ptr, alpha);
    } else {
        kernel_tag = l0::append_gemm_bf16_ext_l0(ctx, cmd.list, dA, dB, dC_l0, epi, bias_ptr, res_ptr, alpha, false);
    }
    cmd.close_and_run(ctx);

    std::vector<bf16> out_eager(nC), out_l0(nC);
    ctx.copy_sync(out_eager.data(), dC_eager.data, nC * 2);
    ctx.copy_sync(out_l0.data(), dC_l0.data, nC * 2);

    // Check eager vs L0 bit-exact match
    int l0_diff = 0;
    for (size_t i = 0; i < nC; ++i) {
        if (static_cast<float>(out_eager[i]) != static_cast<float>(out_l0[i])) ++l0_diff;
    }

    // CPU reference check
    int errs = 0;
    float max_abs = 0.0f, max_rel = 0.0f;
    if (!sample_check_only) {
        std::vector<float> ref(nC, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const float av = static_cast<float>(hA[static_cast<size_t>(m) * K + k]);
                    const float bv = is_nt ? static_cast<float>(hB[static_cast<size_t>(n) * K + k])
                                           : static_cast<float>(hB[static_cast<size_t>(k) * N + n]);
                    acc += av * bv;
                }
                const float bv_epi = static_cast<float>(hBias[n]);
                const float rv_epi = static_cast<float>(hRes[static_cast<size_t>(m) * N + n]);
                ref[static_cast<size_t>(m) * N + n] = apply_epi_cpu(alpha * acc, epi, bv_epi, rv_epi);
            }
        }
        errs = compare_bf16_ref(out_l0, ref, max_abs, max_rel);
    } else {
        // Sampled reference check for huge LM-head shapes (e.g. 128x8192x128)
        std::mt19937 rng(777);
        std::uniform_int_distribution<int> dm(0, M - 1), dn(0, N - 1);
        std::vector<bf16> sub_got;
        std::vector<float> sub_ref;
        sub_got.reserve(256);
        sub_ref.reserve(256);
        for (int s = 0; s < 256; ++s) {
            const int m = (s < 4) ? (s * (M - 1) / 3) : dm(rng);
            const int n = (s < 4) ? (s * (N - 1) / 3) : dn(rng);
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float av = static_cast<float>(hA[static_cast<size_t>(m) * K + k]);
                const float bv = is_nt ? static_cast<float>(hB[static_cast<size_t>(n) * K + k])
                                       : static_cast<float>(hB[static_cast<size_t>(k) * N + n]);
                acc += av * bv;
            }
            const float bv_epi = static_cast<float>(hBias[n]);
            const float rv_epi = static_cast<float>(hRes[static_cast<size_t>(m) * N + n]);
            sub_got.push_back(out_l0[static_cast<size_t>(m) * N + n]);
            sub_ref.push_back(apply_epi_cpu(alpha * acc, epi, bv_epi, rv_epi));
        }
        errs = compare_bf16_ref(sub_got, sub_ref, max_abs, max_rel);
    }

    const bool ok = (errs == 0 && l0_diff == 0);
    std::printf("  [%s] %-42s | maxAbs=%.4f l0Diff=%d | %s\n",
                ok ? "PASS" : "FAIL", name.c_str(), max_abs, l0_diff, kernel_tag.c_str());
    if (ok) ++g_pass;
    else ++g_fail;
}

void test_bmm(Context& ctx, DeviceArena& arena, const std::string& name,
              int ndim, int b0, int b1, int M, int N, int K,
              bool trans_b, float alpha, bool broadcast_b, bool b_is_2d = false) {
    arena.reset();
    const int batch = (ndim == 3) ? b0 : (b0 * b1);
    const int b_batch = broadcast_b ? 1 : batch;
    const size_t nA = static_cast<size_t>(batch) * M * K;
    const size_t nB = static_cast<size_t>(b_batch) * K * N;
    const size_t nC = static_cast<size_t>(batch) * M * N;

    std::vector<bf16> hA(nA), hB(nB);
    fill_bf16(hA, 5001 + batch * 11 + M);
    fill_bf16(hB, 6002 + b_batch * 17 + N);

    TensorView dA = (ndim == 3)
                        ? TensorView::make_3d(arena.allocate(nA * 2), b0, M, K, DType::BF16)
                        : TensorView::make_4d(arena.allocate(nA * 2), b0, b1, M, K, DType::BF16);
    TensorView dB;
    const int bd0 = trans_b ? N : K;
    const int bd1 = trans_b ? K : N;
    if (b_is_2d) {
        dB = TensorView::make_2d(arena.allocate(nB * 2), bd0, bd1, DType::BF16);
    } else if (ndim == 3) {
        dB = TensorView::make_3d(arena.allocate(nB * 2), b_batch, bd0, bd1, DType::BF16);
    } else {
        const int bb0 = broadcast_b ? 1 : b0;
        const int bb1 = broadcast_b ? 1 : b1;
        dB = TensorView::make_4d(arena.allocate(nB * 2), bb0, bb1, bd0, bd1, DType::BF16);
    }
    TensorView dC_eager = (ndim == 3)
                              ? TensorView::make_3d(arena.allocate(nC * 2), b0, M, N, DType::BF16)
                              : TensorView::make_4d(arena.allocate(nC * 2), b0, b1, M, N, DType::BF16);
    TensorView dC_l0 = (ndim == 3)
                           ? TensorView::make_3d(arena.allocate(nC * 2), b0, M, N, DType::BF16)
                           : TensorView::make_4d(arena.allocate(nC * 2), b0, b1, M, N, DType::BF16);

    ctx.copy_sync(dA.data, hA.data(), nA * 2);
    ctx.copy_sync(dB.data, hB.data(), nB * 2);

    // 1. Eager path
    bmm_bf16(ctx, dA, dB, dC_eager, trans_b, alpha, broadcast_b);
    ctx.sync_compute();

    // 2. Native L0 Command List path
    L0CmdListGuard cmd(ctx);
    const std::string kernel_tag =
        l0::append_bmm_bf16_l0(ctx, cmd.list, dA, dB, dC_l0, trans_b, alpha, broadcast_b);
    cmd.close_and_run(ctx);

    std::vector<bf16> out_eager(nC), out_l0(nC);
    ctx.copy_sync(out_eager.data(), dC_eager.data, nC * 2);
    ctx.copy_sync(out_l0.data(), dC_l0.data, nC * 2);

    int l0_diff = 0;
    for (size_t i = 0; i < nC; ++i) {
        if (static_cast<float>(out_eager[i]) != static_cast<float>(out_l0[i])) ++l0_diff;
    }

    std::vector<float> ref(nC, 0.0f);
    for (int b = 0; b < batch; ++b) {
        const size_t a_off = static_cast<size_t>(b) * M * K;
        const size_t b_off = broadcast_b ? 0 : static_cast<size_t>(b) * K * N;
        const size_t c_off = static_cast<size_t>(b) * M * N;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const float av = static_cast<float>(hA[a_off + static_cast<size_t>(m) * K + k]);
                    const float bv = trans_b
                                         ? static_cast<float>(hB[b_off + static_cast<size_t>(n) * K + k])
                                         : static_cast<float>(hB[b_off + static_cast<size_t>(k) * N + n]);
                    acc += av * bv;
                }
                ref[c_off + static_cast<size_t>(m) * N + n] = alpha * acc;
            }
        }
    }

    float max_abs = 0.0f, max_rel = 0.0f;
    const int errs = compare_bf16_ref(out_l0, ref, max_abs, max_rel);
    const bool ok = (errs == 0 && l0_diff == 0);
    std::printf("  [%s] %-42s | maxAbs=%.4f l0Diff=%d | %s\n",
                ok ? "PASS" : "FAIL", name.c_str(), max_abs, l0_diff, kernel_tag.c_str());
    if (ok) ++g_pass;
    else ++g_fail;
}

} // namespace

int main() {
    try {
        Context ctx;
        const auto& info = ctx.device_info();
        std::printf("==========================================================================================\n");
        std::printf("  Aurex GEMM-Ext Unit Tests (BF16 GEMM NT / Ext Epilogues / 3D & 4D BMM)\n");
        std::printf("  Device: %s | EUs=%u\n", info.name.c_str(), info.num_eus);
        std::printf("==========================================================================================\n");

        DeviceArena arena(ctx, 256 * 1024 * 1024);

        // 1. GEMM NT Engine Geometry Coverage (CAB4 rem=4/8/loop, StreamB, DB128, GuardM, N64, Tail)
        std::printf("\n--- [1] GEMM BF16 NT: Engine Geometry & Alignment Sweep ---\n");
        test_gemm_2d(ctx, arena, "NT CAB4 128x256x64  (rem=4)",   128, 256,  64, true, EpilogueKind::None, 1.0f, BLayout::ColMajorNT);
        test_gemm_2d(ctx, arena, "NT CAB4 128x256x128 (rem=8)",   128, 256, 128, true, EpilogueKind::None, 1.0f, BLayout::ColMajorNT);
        test_gemm_2d(ctx, arena, "NT CAB4 256x512x192 (loop+4)",  256, 512, 192, true, EpilogueKind::None, 1.0f, BLayout::RowMajor);
        test_gemm_2d(ctx, arena, "NT CAB4 256x512x256 (loop+8)",  256, 512, 256, true, EpilogueKind::None, 0.5f, BLayout::ColMajorNT);
        test_gemm_2d(ctx, arena, "NT CAB4S 128x8192x128 (LMHd)",  128, 8192, 128, true, EpilogueKind::None, 1.0f, BLayout::ColMajorNT, true);
        test_gemm_2d(ctx, arena, "NT DB128 128x128x32 (nk=1)",    128, 128,  32, true, EpilogueKind::None, 1.0f);
        test_gemm_2d(ctx, arena, "NT DB128 256x384x96 (nk=3)",    256, 384,  96, true, EpilogueKind::None, 1.0f);
        test_gemm_2d(ctx, arena, "NT DB128G 137x256x64 (oddM)",   137, 256,  64, true, EpilogueKind::None, 1.0f);
        test_gemm_2d(ctx, arena, "NT N64 32x128x128 (narrowM)",    32, 128, 128, true, EpilogueKind::None, 1.0f);
        test_gemm_2d(ctx, arena, "NT N64 64x256x64  (narrowM)",    64, 256,  64, true, EpilogueKind::None, 1.0f);
        test_gemm_2d(ctx, arena, "NT Tail 1x1x1 (tiny)",            1,   1,   1, true, EpilogueKind::None, 1.0f);
        test_gemm_2d(ctx, arena, "NT Tail 7x13x19 (odd small)",     7,  13,  19, true, EpilogueKind::None, 0.75f);
        test_gemm_2d(ctx, arena, "NT Tail 65x67x35 (odd med)",     65,  67,  35, true, EpilogueKind::None, 1.0f);
        test_gemm_2d(ctx, arena, "NT Tail 137x193x97 (odd large)",137, 193,  97, true, EpilogueKind::None, -0.5f);
        test_gemm_2d(ctx, arena, "NT NarrowN4 512x4x1024 (HC)",   512,   4,1024, true, EpilogueKind::None, 1.0f);
        test_gemm_2d(ctx, arena, "NT NarrowN1 512x1x2048 (ShG)",  512,   1,2048, true, EpilogueKind::None, 1.0f);
        test_gemm_2d(ctx, arena, "NT NarrowN3 77x3x256 + BiSiLU",  77,   3, 256, true, EpilogueKind::BiasSiLU, 0.5f);
        test_gemm_2d(ctx, arena, "NT NarrowN4 129x4x512 + BiRes", 129,   4, 512, true, EpilogueKind::BiasResidualAdd, 0.75f);
        test_gemm_2d(ctx, arena, "NT SmallGrid 512x256x256 (Rtr)",512, 256, 256, true, EpilogueKind::None, 1.0f);

        // 2. GEMM NT Full 10 Epilogues + Alpha (Aligned CAB4 + DB128 + N64 + Odd Tail)
        std::printf("\n--- [2] GEMM BF16 NT: All 10 Epilogues + Alpha ---\n");
        const EpilogueKind all_epis[] = {
            EpilogueKind::None, EpilogueKind::Bias,
            EpilogueKind::SiLU, EpilogueKind::BiasSiLU,
            EpilogueKind::GELU, EpilogueKind::BiasGELU,
            EpilogueKind::ReLU, EpilogueKind::BiasReLU,
            EpilogueKind::ResidualAdd, EpilogueKind::BiasResidualAdd,
        };
        for (EpilogueKind e : all_epis) {
            test_gemm_2d(ctx, arena, std::string("NT CAB4 128x256x128 + ") + epilogue_name(e),
                         128, 256, 128, true, e, 0.5f);
        }
        test_gemm_2d(ctx, arena, "NT DB128 128x128x64 + bias+gelu",  128, 128, 64, true, EpilogueKind::BiasGELU, 0.25f);
        test_gemm_2d(ctx, arena, "NT DB128G 137x128x64 + bias+relu", 137, 128, 64, true, EpilogueKind::BiasReLU, 1.25f);
        test_gemm_2d(ctx, arena, "NT N64 32x128x128 + bias+gelu",     32, 128, 128, true, EpilogueKind::BiasGELU, 1.0f);
        for (EpilogueKind e : all_epis) {
            test_gemm_2d(ctx, arena, std::string("NT Tail 73x85x41 + ") + epilogue_name(e),
                         73, 85, 41, true, e, 0.35f);
        }

        // 3. GEMM Ext NN (GELU/BiasGELU/ReLU/BiasReLU + alpha + legacy forwarding)
        std::printf("\n--- [3] GEMM BF16 Ext (NN): GELU / ReLU / Alpha ---\n");
        test_gemm_2d(ctx, arena, "NN Ext CAB4 128x256x128 + gelu",       128, 256, 128, false, EpilogueKind::GELU, 1.0f);
        test_gemm_2d(ctx, arena, "NN Ext CAB4 128x256x192 + bias+gelu",  128, 256, 192, false, EpilogueKind::BiasGELU, 0.5f);
        test_gemm_2d(ctx, arena, "NN Ext DB128 128x128x64 + bias+relu",  128, 128,  64, false, EpilogueKind::BiasReLU, 1.0f);
        test_gemm_2d(ctx, arena, "NN Ext N64 48x128x128 + relu+alpha",    48, 128, 128, false, EpilogueKind::ReLU, 0.75f);
        test_gemm_2d(ctx, arena, "NN Ext Tail 53x71x39 + bias+gelu",      53,  71,  39, false, EpilogueKind::BiasGELU, 0.6f);
        test_gemm_2d(ctx, arena, "NN Ext LegacyFwd 128x256x128+BiSiLU",  128, 256, 128, false, EpilogueKind::BiasSiLU, 1.0f);

        // 4. Batched GEMM BF16 (3D & 4D, NN & NT, broadcast_b, alpha, odd shapes)
        std::printf("\n--- [4] Batched GEMM BF16 (3D & 4D, NN/NT, Broadcast, Alpha, Odd) ---\n");
        test_bmm(ctx, arena, "BMM 3D NN CAB4 [8,256,128]@[8,128,512]",     3, 8, 1, 256, 512, 128, false, 1.0f,   false);
        test_bmm(ctx, arena, "BMM 3D NT CAB4 [8,256,128]@[8,512,128]T",    3, 8, 1, 256, 512, 128, true,  0.125f, false);
        test_bmm(ctx, arena, "BMM 3D NN DB128 [8,128,96]@[8,96,128]",      3, 8, 1, 128, 128,  96, false, 0.5f,   false);
        test_bmm(ctx, arena, "BMM 3D NT DB128 [8,128,96]@[8,128,96]T",     3, 8, 1, 128, 128,  96, true,  0.5f,   false);
        test_bmm(ctx, arena, "BMM 3D NN N64 [6,64,128]@[6,128,64]",        3, 6, 1,  64,  64, 128, false, 1.0f,   false);
        test_bmm(ctx, arena, "BMM 3D NT N64 [6,64,128]@[6,64,128]T",       3, 6, 1,  64,  64, 128, true,  0.25f,  false);
        test_bmm(ctx, arena, "BMM 3D NN Tail [3,37,51]@[3,51,29]",         3, 3, 1,  37,  29,  51, false, 1.0f,   false);
        test_bmm(ctx, arena, "BMM 3D NT Tail [5,19,33]@[5,71,33]T",        3, 5, 1,  19,  71,  33, true,  0.125f, false);
        test_bmm(ctx, arena, "BMM 4D QKT [2,4,256,64]@[2,4,256,64]T",      4, 2, 4, 256, 256,  64, true,  0.125f, false);
        test_bmm(ctx, arena, "BMM 4D PV  [2,4,256,256]@[2,4,256,64]",      4, 2, 4, 256,  64, 256, false, 1.0f,   false);
        test_bmm(ctx, arena, "BMM 4D Odd [2,3,25,37]@[2,3,41,37]T",        4, 2, 3,  25,  41,  37, true,  0.5f,   false);
        test_bmm(ctx, arena, "BMM 3D BcastB NN [5,128,64]@[1,64,128]",     3, 5, 1, 128, 128,  64, false, 1.0f,   true);
        test_bmm(ctx, arena, "BMM 3D BcastB NT [4,64,128]@[1,64,128]T",    3, 4, 1,  64,  64, 128, true,  0.5f,   true);
        test_bmm(ctx, arena, "BMM 4D BcastB [2,3,65,33]@[1,1,33,45]",      4, 2, 3,  65,  45,  33, false, 1.0f,   true);
        test_bmm(ctx, arena, "BMM 3D Bcast2D [4,128,64]@[256,64]T",        3, 4, 1, 128, 256,  64, true,  1.0f,   true, true);

        // GraphBuilder lowering coverage for gemm_bf16_nt, gemm_bf16_ext, bmm_bf16 via RAII test_common.hpp
        {
            aurex::test::TestRunner runner("gemm_ext_graph_lowering");
            runner.run_case("GraphBuilder::gemm_bf16_nt + gemm_bf16_ext + bmm_bf16", [&]() {
                DeviceArena gb_arena(ctx, 16u << 20);
                const int M = 64, N = 64, K = 64;
                aurex::test::ScopedDeviceBuffer<bf16> dA(ctx, M * K);
                aurex::test::ScopedDeviceBuffer<bf16> dB(ctx, N * K);
                aurex::test::ScopedDeviceBuffer<bf16> dOutNt(ctx, M * N);
                aurex::test::ScopedDeviceBuffer<bf16> dOutExt(ctx, M * N);
                aurex::test::ScopedDeviceBuffer<bf16> dBmmA(ctx, 2 * M * K);
                aurex::test::ScopedDeviceBuffer<bf16> dBmmB(ctx, 2 * K * N);
                aurex::test::ScopedDeviceBuffer<bf16> dBmmOut(ctx, 2 * M * N);
                dA.upload(std::vector<bf16>(M * K, bf16(0.5f)));
                dB.upload(std::vector<bf16>(N * K, bf16(0.5f)));
                dBmmA.upload(std::vector<bf16>(2 * M * K, bf16(0.25f)));
                dBmmB.upload(std::vector<bf16>(2 * K * N, bf16(0.5f)));

                GraphBuilder gb(ctx, gb_arena);
                auto tidA = gb.bind_external(TensorView::make_2d(dA.data(), M, K, DType::BF16));
                auto tidB = gb.bind_external(TensorView::make_2d(dB.data(), N, K, DType::BF16, BLayout::ColMajorNT));
                auto tidOutNt = gb.bind_external(TensorView::make_2d(dOutNt.data(), M, N, DType::BF16));
                auto tidOutExt = gb.bind_external(TensorView::make_2d(dOutExt.data(), M, N, DType::BF16));
                auto tidBmmA = gb.bind_external(TensorView::make_3d(dBmmA.data(), 2, M, K, DType::BF16));
                auto tidBmmB = gb.bind_external(TensorView::make_3d(dBmmB.data(), 2, K, N, DType::BF16));
                auto tidBmmOut = gb.bind_external(TensorView::make_3d(dBmmOut.data(), 2, M, N, DType::BF16));

                gb.gemm_bf16_nt(tidA, tidB, tidOutNt, EpilogueKind::None, {}, {}, 1.0f);
                gb.gemm_bf16_ext(tidA, tidB, tidOutExt, EpilogueKind::None, {}, {}, 0.5f, true);
                gb.bmm_bf16(tidBmmA, tidBmmB, tidBmmOut, false, 1.0f, false);

                ExecutableGraph g = gb.compile(false, false);
                g.replay(true);
                auto hNt = dOutNt.download();
                auto hExt = dOutExt.download();
                auto hBmm = dBmmOut.download();
                runner.check(std::abs(static_cast<float>(hNt[0]) - 16.0f) < 0.25f, "GraphBuilder::gemm_bf16_nt value");
                runner.check(std::abs(static_cast<float>(hExt[0]) - 8.0f) < 0.25f, "GraphBuilder::gemm_bf16_ext value");
                runner.check(std::abs(static_cast<float>(hBmm[0]) - 8.0f) < 0.25f, "GraphBuilder::bmm_bf16 batch 0 value");
                runner.check(std::abs(static_cast<float>(hBmm[M * N]) - 8.0f) < 0.25f, "GraphBuilder::bmm_bf16 batch 1 value");
            });
            if (runner.summarize() == 0) {
                ++g_pass;
            } else {
                ++g_fail;
            }
        }

        std::printf("\n==========================================================================================\n");
        std::printf("  SUMMARY: %d PASSED, %d FAILED (total=%d)\n", g_pass, g_fail, g_pass + g_fail);
        std::printf("==========================================================================================\n");
        std::printf("\n=== Kernel Hardware Diagnostics (spillMemSize / localMemSize) ===\n");
        ctx.dump_kernel_diagnostics();

        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
