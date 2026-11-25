#include "aurex/aurex.hpp"
#include "aurex/ops_gemm_ext.hpp"

#include <dnnl.hpp>
#include <dnnl_sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace aurex;

namespace {

double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

template <typename Fn>
double median_us(Fn&& fn, int warmup, int samples) {
    for (int w = 0; w < warmup; ++w) fn();
    std::vector<double> t;
    t.reserve(samples);
    for (int s = 0; s < samples; ++s) {
        const double t0 = now_us();
        fn();
        t.push_back(now_us() - t0);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

void fill_bf16(std::vector<bf16>& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-0.4f, 0.4f);
    for (auto& x : v) x = bf16(d(rng));
}

void tile_fill_device(Context& ctx, void* dst, size_t elems, const std::vector<bf16>& src) {
    for (size_t off = 0; off < elems; off += src.size()) {
        const size_t chunk = std::min(src.size(), elems - off);
        ctx.copy_sync(static_cast<bf16*>(dst) + off, src.data(), chunk * sizeof(bf16));
    }
}

int verify_bf16_pair(Context& ctx, const TensorView& dA, const TensorView& dB, size_t n) {
    const size_t check_n = std::min<size_t>(n, 65536);
    std::vector<bf16> ha(check_n), hb(check_n);
    ctx.copy_sync(ha.data(), dA.data, check_n * sizeof(bf16));
    ctx.copy_sync(hb.data(), dB.data, check_n * sizeof(bf16));
    int errs = 0;
    for (size_t i = 0; i < check_n; ++i) {
        const float a = static_cast<float>(ha[i]);
        const float b = static_cast<float>(hb[i]);
        const float diff = std::abs(a - b);
        const float tol = 4e-2f + 3e-2f * std::max(std::abs(a), std::abs(b));
        if (!(diff <= tol) || std::isnan(a) || std::isnan(b)) ++errs;
    }
    return errs;
}

struct RowSummary {
    std::string category;
    std::string name;
    double onednn_us;
    double aurex_us;
    double tflops_onednn;
    double tflops_aurex;
    std::string aurex_path;
    int verify_errs;
};

std::vector<RowSummary> g_results;
const char* g_case_filter = nullptr;
int g_sample_mult = 1;

bool match_filter(const char* label) {
    return !g_case_filter || std::strstr(label, g_case_filter) != nullptr;
}

void record_row(const std::string& cat, const std::string& name,
                double onednn_us, double aurex_us,
                double flops, const std::string& aurex_path, int errs) {
    const double tf_dnn = flops / (onednn_us * 1e6);
    const double tf_aur = flops / (aurex_us * 1e6);
    const double ratio = onednn_us / aurex_us;
    const char* tag = (ratio >= 1.03) ? "WIN " : (ratio <= 0.97 ? "LOSE" : "TIE ");
    std::printf("  %-28s | oneDNN %8.2f us (%6.2f TFLOPS) | Aurex %8.2f us (%6.2f TFLOPS) | %5.2fx [%s] err=%d | %s\n",
                name.c_str(), onednn_us, tf_dnn, aurex_us, tf_aur, ratio, tag, errs, aurex_path.c_str());
    g_results.push_back({cat, name, onednn_us, aurex_us, tf_dnn, tf_aur, aurex_path, errs});
}

struct L0BatchList {
    ze_command_list_handle_t list = nullptr;
    L0BatchList(Context& ctx) {
        ze_command_list_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
        desc.commandQueueGroupOrdinal = ctx.compute_ordinal();
        ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &desc, &list),
                 "zeCommandListCreate");
    }
    ~L0BatchList() {
        if (list) zeCommandListDestroy(list);
    }
    void close() {
        ze_check(zeCommandListClose(list), "zeCommandListClose");
    }
};

// =========================================================================
// [1] & [2] BF16 GEMM NT (Zero-Transpose B[N, K] vs oneDNN matmul format_tag::ba)
// =========================================================================
void bench_gemm_nt_sweep(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                         DeviceArena& arena) {
    std::printf("\n=== [1] BF16 GEMM NT (A[M,K] @ B[N,K]^T vs oneDNN matmul ba, Batched L0) ===\n");
    struct Case { const char* cat; const char* label; int M, N, K; int reps; EpilogueKind epi; };
    const Case cases[] = {
        {"GEMM_NT", "32x2560x2560 (narrow)",   32,  2560, 2560, 10, EpilogueKind::None},
        {"GEMM_NT", "64x4096x4096 (narrow)",   64,  4096, 4096, 10, EpilogueKind::None},
        {"GEMM_NT", "128x2560x2560 (narrow)", 128,  2560, 2560, 10, EpilogueKind::None},
        {"GEMM_NT", "512x2560x2560 (Qwen4)",  512,  2560, 2560, 10, EpilogueKind::None},
        {"GEMM_NT", "512x4096x4096 (Llama)",  512,  4096, 4096,  6, EpilogueKind::None},
        {"GEMM_NT", "1024x3072x1024 (FFN)",  1024,  3072, 1024, 10, EpilogueKind::None},
        {"GEMM_NT", "1024x4096x4096 (LLM)",  1024,  4096, 4096,  5, EpilogueKind::None},
        {"GEMM_NT", "2048x4096x2048 (wide)", 2048,  4096, 2048,  5, EpilogueKind::None},
        {"GEMM_NT", "4096x4096x4096 (XL)",   4096,  4096, 4096,  3, EpilogueKind::None},
        {"GEMM_NT", "128x32768x2560 (LMHd)",  128, 32768, 2560,  5, EpilogueKind::None},
        {"GEMM_NT", "300x2560x1024 (oddM)",   300,  2560, 1024, 10, EpilogueKind::None},
        // Epilogues vs oneDNN post-ops
        {"NT_EPI",  "512x4096x4096+BiGELU",   512,  4096, 4096,  6, EpilogueKind::BiasGELU},
        {"NT_EPI",  "1024x4096x4096+BiGELU", 1024,  4096, 4096,  5, EpilogueKind::BiasGELU},
        {"NT_EPI",  "512x4096x4096+BiSiLU",   512,  4096, 4096,  6, EpilogueKind::BiasSiLU},
        {"NT_EPI",  "1024x3072x1024+BiReLU", 1024,  3072, 1024, 10, EpilogueKind::BiasReLU},
        {"NT_EPI",  "2048x2304x512+BiRes",   2048,  2304,  512, 10, EpilogueKind::BiasResidualAdd},
    };

    bool printed_epi_hdr = false;
    for (const auto& c : cases) {
        if (!match_filter(c.label)) continue;
        if (std::strcmp(c.cat, "NT_EPI") == 0 && !printed_epi_hdr) {
            std::printf("\n=== [2] BF16 GEMM NT + Fused Epilogues (Bias+GELU/SiLU/ReLU/Res vs oneDNN) ===\n");
            printed_epi_hdr = true;
        }
        arena.reset();
        const size_t nA = static_cast<size_t>(c.M) * c.K;
        const size_t nB = static_cast<size_t>(c.N) * c.K;
        const size_t nC = static_cast<size_t>(c.M) * c.N;
        std::vector<bf16> hA(std::min<size_t>(nA, 1 << 20));
        std::vector<bf16> hB(std::min<size_t>(nB, 1 << 20));
        fill_bf16(hA, 11 + c.M);
        fill_bf16(hB, 12 + c.N);

        auto dA = TensorView::make_2d(arena.allocate(nA * 2), c.M, c.K, DType::BF16);
        auto dB = TensorView::make_2d(arena.allocate(nB * 2), c.N, c.K, DType::BF16, BLayout::ColMajorNT);
        auto dC_aur = TensorView::make_2d(arena.allocate(nC * 2), c.M, c.N, DType::BF16);
        auto dC_dnn = TensorView::make_2d(arena.allocate(nC * 2), c.M, c.N, DType::BF16);
        auto dBias = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.N) * 2), c.N, DType::BF16);
        auto dRes = TensorView::make_2d(arena.allocate(nC * 2), c.M, c.N, DType::BF16);

        tile_fill_device(ctx, dA.data, nA, hA);
        tile_fill_device(ctx, dB.data, nB, hB);
        if (c.epi != EpilogueKind::None) {
            std::vector<bf16> hBi(c.N);
            fill_bf16(hBi, 13);
            ctx.copy_sync(dBias.data, hBi.data(), dBias.nbytes());
            if (c.epi == EpilogueKind::BiasResidualAdd) {
                tile_fill_device(ctx, dRes.data, nC, hA);
            }
        }

        // oneDNN matmul: A[M, K] (ab) @ B[K, N] (ba = [N, K] row-major!)
        using dt = dnnl::memory::data_type;
        using tag = dnnl::memory::format_tag;
        auto a_md = dnnl::memory::desc({c.M, c.K}, dt::bf16, tag::ab);
        auto b_md = dnnl::memory::desc({c.K, c.N}, dt::bf16, tag::ba);
        auto c_md = dnnl::memory::desc({c.M, c.N}, dt::bf16, tag::ab);
        auto bi_md = dnnl::memory::desc({1, c.N}, dt::bf16, tag::ab);

        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        dnnl::post_ops pops;
        if (c.epi == EpilogueKind::BiasGELU) {
            pops.append_eltwise(dnnl::algorithm::eltwise_gelu_tanh, 0.0f, 0.0f);
        } else if (c.epi == EpilogueKind::BiasSiLU) {
            pops.append_eltwise(dnnl::algorithm::eltwise_swish, 1.0f, 0.0f);
        } else if (c.epi == EpilogueKind::BiasReLU) {
            pops.append_eltwise(dnnl::algorithm::eltwise_relu, 0.0f, 0.0f);
        } else if (c.epi == EpilogueKind::BiasResidualAdd) {
            pops.append_binary(dnnl::algorithm::binary_add, c_md);
        }
        if (pops.len() > 0) attr.set_post_ops(pops);

        const bool has_bias = (c.epi != EpilogueKind::None);
        dnnl::matmul::primitive_desc pd = has_bias
            ? dnnl::matmul::primitive_desc(eng, a_md, b_md, bi_md, c_md, attr)
            : dnnl::matmul::primitive_desc(eng, a_md, b_md, c_md, attr);
        dnnl::matmul prim(pd);

        auto sp_md = pd.scratchpad_desc();
        void* sp_ptr = sp_md.get_size() > 0 ? arena.allocate(sp_md.get_size(), 256) : nullptr;
        auto a_mem = dnnl::sycl_interop::make_memory(a_md, eng, dnnl::sycl_interop::memory_kind::usm, dA.data);
        auto b_mem = dnnl::sycl_interop::make_memory(b_md, eng, dnnl::sycl_interop::memory_kind::usm, dB.data);
        auto c_mem = dnnl::sycl_interop::make_memory(c_md, eng, dnnl::sycl_interop::memory_kind::usm, dC_dnn.data);
        auto sp_mem = dnnl::sycl_interop::make_memory(sp_md, eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);
        auto bi_mem = dnnl::sycl_interop::make_memory(bi_md, eng, dnnl::sycl_interop::memory_kind::usm, dBias.data);
        auto res_mem = dnnl::sycl_interop::make_memory(c_md, eng, dnnl::sycl_interop::memory_kind::usm, dRes.data);

        std::unordered_map<int, dnnl::memory> args = {
            {DNNL_ARG_SRC, a_mem}, {DNNL_ARG_WEIGHTS, b_mem},
            {DNNL_ARG_DST, c_mem}, {DNNL_ARG_SCRATCHPAD, sp_mem}};
        if (has_bias) args[DNNL_ARG_BIAS] = bi_mem;
        if (c.epi == EpilogueKind::BiasResidualAdd) {
            args[DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1] = res_mem;
        }

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r) prim.execute(strm, args);
            strm.wait();
        }, 3, 10 * g_sample_mult) / c.reps;

        // Aurex Native L0 Regular Command List (batched c.reps)
        L0BatchList cmd(ctx);
        std::string path_tag;
        for (int r = 0; r < c.reps; ++r) {
            path_tag = detail::append_gemm_bf16_nt_l0(
                ctx, cmd.list, dA, dB, dC_aur, c.epi,
                has_bias ? &dBias : nullptr,
                (c.epi == EpilogueKind::BiasResidualAdd) ? &dRes : nullptr,
                1.0f);
            if (r + 1 < c.reps) {
                ze_check(zeCommandListAppendBarrier(cmd.list, nullptr, 0, nullptr), "l0 barrier");
            }
        }
        cmd.close();
        const double t_aur = median_us([&]() {
            ctx.execute_command_list(cmd.list, true);
        }, 3, 10 * g_sample_mult) / c.reps;

        const int errs = verify_bf16_pair(ctx, dC_aur, dC_dnn, nC);
        record_row(c.cat, c.label, t_dnn, t_aur, 2.0 * c.M * c.N * c.K, path_tag, errs);
    }
}

// =========================================================================
// [3] & [4] BF16 Batched GEMM (4D Attention QK^T / PV & 3D MoE vs oneDNN)
// =========================================================================
void bench_bmm_sweep(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                     DeviceArena& arena) {
    std::printf("\n=== [3] BF16 Batched GEMM (4D Attention QK^T / PV & 3D MoE vs oneDNN) ===\n");
    struct Case {
        const char* cat;
        const char* label;
        int ndim, b0, b1, M, N, K;
        bool trans_b;
        float alpha;
        bool broadcast_b;
        int reps;
    };
    const Case cases[] = {
        // 4D Attention QK^T (NT + 1/sqrt(d))
        {"BMM_QKT", "QKT [1,16,512,64]T",    4, 1, 16,  512,  512,   64, true,  0.125f,     false, 15},
        {"BMM_QKT", "QKT [1,32,1024,128]T",  4, 1, 32, 1024, 1024,  128, true,  0.0883883f, false,  6},
        {"BMM_QKT", "QKT [1,8,2048,128]T",   4, 1,  8, 2048, 2048,  128, true,  0.0883883f, false,  5},
        // 4D Attention PV (NN)
        {"BMM_PV",  "PV  [1,16,512,512]x64", 4, 1, 16,  512,   64,  512, false, 1.0f,       false, 15},
        {"BMM_PV",  "PV  [1,32,1024^2]x128", 4, 1, 32, 1024,  128, 1024, false, 1.0f,       false,  6},
        {"BMM_PV",  "PV  [1,8,2048^2]x128",  4, 1,  8, 2048,  128, 2048, false, 1.0f,       false,  5},
        // 3D MoE / Batched Linear (NN, NT, Broadcast-B)
        {"BMM_MOE", "MoE [8,256,1024]x1024", 3, 8,  1,  256, 1024, 1024, false, 1.0f,       false,  8},
        {"BMM_MOE", "MoE [8,256,1024]x2048T",3, 8,  1,  256, 2048, 1024, true,  1.0f,       false,  6},
        {"BMM_MOE", "MoE [16,128,2048]^2 T", 3,16,  1,  128, 2048, 2048, true,  1.0f,       false,  4},
        {"BMM_MOE", "BcastB [8,512,1024]^2", 3, 8,  1,  512, 1024, 1024, false, 1.0f,       true,   6},
    };

    for (const auto& c : cases) {
        if (!match_filter(c.label)) continue;
        arena.reset();
        const int batch = (c.ndim == 3) ? c.b0 : (c.b0 * c.b1);
        const int b_batch = c.broadcast_b ? 1 : batch;
        const size_t nA = static_cast<size_t>(batch) * c.M * c.K;
        const size_t nB = static_cast<size_t>(b_batch) * c.K * c.N;
        const size_t nC = static_cast<size_t>(batch) * c.M * c.N;

        std::vector<bf16> hA(std::min<size_t>(nA, 1 << 20));
        std::vector<bf16> hB(std::min<size_t>(nB, 1 << 20));
        fill_bf16(hA, 71 + c.M + batch);
        fill_bf16(hB, 72 + c.N + b_batch);

        TensorView dA = (c.ndim == 3)
                            ? TensorView::make_3d(arena.allocate(nA * 2), c.b0, c.M, c.K, DType::BF16)
                            : TensorView::make_4d(arena.allocate(nA * 2), c.b0, c.b1, c.M, c.K, DType::BF16);
        const int bd0 = c.trans_b ? c.N : c.K;
        const int bd1 = c.trans_b ? c.K : c.N;
        TensorView dB = (c.ndim == 3)
                            ? TensorView::make_3d(arena.allocate(nB * 2), b_batch, bd0, bd1, DType::BF16)
                            : TensorView::make_4d(arena.allocate(nB * 2), c.broadcast_b ? 1 : c.b0,
                                                  c.broadcast_b ? 1 : c.b1, bd0, bd1, DType::BF16);
        TensorView dC_aur = (c.ndim == 3)
                                ? TensorView::make_3d(arena.allocate(nC * 2), c.b0, c.M, c.N, DType::BF16)
                                : TensorView::make_4d(arena.allocate(nC * 2), c.b0, c.b1, c.M, c.N, DType::BF16);
        TensorView dC_dnn = (c.ndim == 3)
                                ? TensorView::make_3d(arena.allocate(nC * 2), c.b0, c.M, c.N, DType::BF16)
                                : TensorView::make_4d(arena.allocate(nC * 2), c.b0, c.b1, c.M, c.N, DType::BF16);

        tile_fill_device(ctx, dA.data, nA, hA);
        tile_fill_device(ctx, dB.data, nB, hB);

        // oneDNN 3D/4D matmul
        using dt = dnnl::memory::data_type;
        using tag = dnnl::memory::format_tag;
        dnnl::memory::desc a_md, b_md, c_md;
        if (c.ndim == 3) {
            a_md = dnnl::memory::desc({c.b0, c.M, c.K}, dt::bf16, tag::abc);
            b_md = dnnl::memory::desc({b_batch, c.K, c.N}, dt::bf16, c.trans_b ? tag::acb : tag::abc);
            c_md = dnnl::memory::desc({c.b0, c.M, c.N}, dt::bf16, tag::abc);
        } else {
            a_md = dnnl::memory::desc({c.b0, c.b1, c.M, c.K}, dt::bf16, tag::abcd);
            b_md = dnnl::memory::desc({c.broadcast_b ? 1 : c.b0, c.broadcast_b ? 1 : c.b1, c.K, c.N},
                                      dt::bf16, c.trans_b ? tag::abdc : tag::abcd);
            c_md = dnnl::memory::desc({c.b0, c.b1, c.M, c.N}, dt::bf16, tag::abcd);
        }

        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        if (c.alpha != 1.0f) {
            dnnl::post_ops pops;
            pops.append_eltwise(dnnl::algorithm::eltwise_linear, c.alpha, 0.0f);
            attr.set_post_ops(pops);
        }

        dnnl::matmul::primitive_desc pd(eng, a_md, b_md, c_md, attr);
        dnnl::matmul prim(pd);
        auto sp_md = pd.scratchpad_desc();
        void* sp_ptr = sp_md.get_size() > 0 ? arena.allocate(sp_md.get_size(), 256) : nullptr;
        auto a_mem = dnnl::sycl_interop::make_memory(a_md, eng, dnnl::sycl_interop::memory_kind::usm, dA.data);
        auto b_mem = dnnl::sycl_interop::make_memory(b_md, eng, dnnl::sycl_interop::memory_kind::usm, dB.data);
        auto c_mem = dnnl::sycl_interop::make_memory(c_md, eng, dnnl::sycl_interop::memory_kind::usm, dC_dnn.data);
        auto sp_mem = dnnl::sycl_interop::make_memory(sp_md, eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);
        std::unordered_map<int, dnnl::memory> args = {
            {DNNL_ARG_SRC, a_mem}, {DNNL_ARG_WEIGHTS, b_mem},
            {DNNL_ARG_DST, c_mem}, {DNNL_ARG_SCRATCHPAD, sp_mem}};

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r) prim.execute(strm, args);
            strm.wait();
        }, 3, 10 * g_sample_mult) / c.reps;

        // Aurex Native L0 Regular Command List
        L0BatchList cmd(ctx);
        std::string path_tag;
        for (int r = 0; r < c.reps; ++r) {
            path_tag = detail::append_bmm_bf16_l0(
                ctx, cmd.list, dA, dB, dC_aur, c.trans_b, c.alpha, c.broadcast_b);
            if (r + 1 < c.reps) {
                ze_check(zeCommandListAppendBarrier(cmd.list, nullptr, 0, nullptr), "l0 barrier");
            }
        }
        cmd.close();
        const double t_aur = median_us([&]() {
            ctx.execute_command_list(cmd.list, true);
        }, 3, 10 * g_sample_mult) / c.reps;

        const int errs = verify_bf16_pair(ctx, dC_aur, dC_dnn, nC);
        const double flops = 2.0 * static_cast<double>(batch) * c.M * c.N * c.K;
        record_row(c.cat, c.label, t_dnn, t_aur, flops, path_tag, errs);
    }
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--filter") == 0 && i + 1 < argc) {
            g_case_filter = argv[++i];
        } else if (std::strcmp(argv[i], "--mult") == 0 && i + 1 < argc) {
            g_sample_mult = std::max(1, std::atoi(argv[++i]));
        }
    }
    try {
        Context ctx;
        const auto& info = ctx.device_info();
        const auto* ver = dnnl_version();
        std::printf("==========================================================================================================\n");
        std::printf("  Aurex GEMM-Ext (NT & BMM) vs Intel oneDNN %d.%d.%d Head-to-Head Benchmark (Intel Arc A770)\n",
                    ver->major, ver->minor, ver->patch);
        std::printf("  Device: %s | EUs=%u | ComputeOrd=%u | CopyOrd=%u\n",
                    info.name.c_str(), info.num_eus, info.compute_ordinal, info.copy_ordinal);
        std::printf("==========================================================================================================\n");

        dnnl::engine eng = dnnl::sycl_interop::make_engine(ctx.sycl_device(), ctx.sycl_context());
        dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, ctx.sycl_queue());

        DeviceArena arena(ctx, 768 * 1024 * 1024);

        bench_gemm_nt_sweep(ctx, eng, strm, arena);
        bench_bmm_sweep(ctx, eng, strm, arena);

        int wins = 0, ties = 0, losses = 0, total_errs = 0;
        for (const auto& r : g_results) {
            const double ratio = r.onednn_us / r.aurex_us;
            if (ratio >= 1.03) ++wins;
            else if (ratio <= 0.97) ++losses;
            else ++ties;
            total_errs += r.verify_errs;
        }
        std::printf("\n==========================================================================================================\n");
        std::printf("  SCOREBOARD: %d WIN | %d TIE | %d LOSE (total=%zu cases, cross-check errors=%d)\n",
                    wins, ties, losses, g_results.size(), total_errs);
        if (losses > 0) {
            std::printf("  GAPS TO INSPECT:\n");
            for (const auto& r : g_results) {
                if (r.onednn_us / r.aurex_us <= 0.97) {
                    std::printf("    - [%s] %-28s : oneDNN %.2f us vs Aurex %.2f us (%.2fx) via %s\n",
                                r.category.c_str(), r.name.c_str(), r.onednn_us, r.aurex_us,
                                r.onednn_us / r.aurex_us, r.aurex_path.c_str());
                }
            }
        }
        std::printf("==========================================================================================================\n");
        std::printf("\n=== Kernel Hardware Diagnostics (spillMemSize / localMemSize) ===\n");
        ctx.dump_kernel_diagnostics();
        return total_errs == 0 ? 0 : 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
