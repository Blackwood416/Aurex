#include "bench_audit_common.hpp"
#include "aurex/ops_gemm_ext.hpp"

using namespace aurex;
using namespace aurex::bench_audit;

namespace {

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

// =========================================================================
// [1] & [2] BF16 GEMM NT (Zero-Transpose B[N, K] vs oneDNN matmul format_tag::ba)
// =========================================================================
void bench_gemm_nt_sweep(AuditRuntime& rt, DeviceArena& arena) {
    std::printf("\n=== [1] BF16 GEMM NT (A[M,K] @ B[N,K]^T vs oneDNN matmul ba, Mode A/B/C) ===\n");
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
        {"NT_EPI",  "512x4096x4096+BiGELU",   512,  4096, 4096,  6, EpilogueKind::BiasGELU},
        {"NT_EPI",  "1024x4096x4096+BiGELU", 1024,  4096, 4096,  5, EpilogueKind::BiasGELU},
        {"NT_EPI",  "512x4096x4096+BiSiLU",   512,  4096, 4096,  6, EpilogueKind::BiasSiLU},
        {"NT_EPI",  "1024x3072x1024+BiReLU", 1024,  3072, 1024, 10, EpilogueKind::BiasReLU},
        {"NT_EPI",  "2048x2304x512+BiRes",   2048,  2304,  512, 10, EpilogueKind::BiasResidualAdd},
    };
    auto& ctx = rt.ctx;
    auto& eng = rt.eng;

    bool printed_epi_hdr = false;
    for (const auto& c : cases) {
        if (!rt.cfg.match_filter(c.label)) continue;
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

        auto t_dnn = rt.measure_dnn_prim(c.reps, prim, args);
        std::string path_tag;
        auto t_aur = rt.measure_aur_l0(c.reps, [&](ze_command_list_handle_t cl) {
            return detail::append_gemm_bf16_nt_l0(
                ctx, cl, dA, dB, dC_aur, c.epi,
                has_bias ? &dBias : nullptr,
                (c.epi == EpilogueKind::BiasResidualAdd) ? &dRes : nullptr,
                1.0f);
        }, path_tag, true);

        auto acc = verify_full_bf16(ctx, dC_aur.data, dC_dnn.data, nC);
        rt.record(c.cat, c.label, t_dnn, t_aur, 2.0 * c.M * c.N * c.K, "TFLOPS",
                  pd.impl_info_str(), path_tag, acc);
    }
}

// =========================================================================
// [3] & [4] BF16 Batched GEMM (4D Attention QK^T / PV & 3D MoE vs oneDNN)
// =========================================================================
void bench_bmm_sweep(AuditRuntime& rt, DeviceArena& arena) {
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
        {"BMM_QKT", "QKT [1,16,512,64]T",    4, 1, 16,  512,  512,   64, true,  0.125f,     false, 15},
        {"BMM_QKT", "QKT [1,32,1024,128]T",  4, 1, 32, 1024, 1024,  128, true,  0.0883883f, false,  6},
        {"BMM_QKT", "QKT [1,8,2048,128]T",   4, 1,  8, 2048, 2048,  128, true,  0.0883883f, false,  5},
        {"BMM_PV",  "PV  [1,16,512,512]x64", 4, 1, 16,  512,   64,  512, false, 1.0f,       false, 15},
        {"BMM_PV",  "PV  [1,32,1024^2]x128", 4, 1, 32, 1024,  128, 1024, false, 1.0f,       false,  6},
        {"BMM_PV",  "PV  [1,8,2048^2]x128",  4, 1,  8, 2048,  128, 2048, false, 1.0f,       false,  5},
        {"BMM_MOE", "MoE [8,256,1024]x1024", 3, 8,  1,  256, 1024, 1024, false, 1.0f,       false,  8},
        {"BMM_MOE", "MoE [8,256,1024]x2048T",3, 8,  1,  256, 2048, 1024, true,  1.0f,       false,  6},
        {"BMM_MOE", "MoE [16,128,2048]^2 T", 3,16,  1,  128, 2048, 2048, true,  1.0f,       false,  4},
        {"BMM_MOE", "BcastB [8,512,1024]^2", 3, 8,  1,  512, 1024, 1024, false, 1.0f,       true,   6},
    };
    auto& ctx = rt.ctx;
    auto& eng = rt.eng;

    for (const auto& c : cases) {
        if (!rt.cfg.match_filter(c.label)) continue;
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

        auto t_dnn = rt.measure_dnn_prim(c.reps, prim, args);
        std::string path_tag;
        auto t_aur = rt.measure_aur_l0(c.reps, [&](ze_command_list_handle_t cl) {
            return detail::append_bmm_bf16_l0(ctx, cl, dA, dB, dC_aur, c.trans_b, c.alpha, c.broadcast_b);
        }, path_tag, true);

        auto acc = verify_full_bf16(ctx, dC_aur.data, dC_dnn.data, nC);
        const double flops = 2.0 * static_cast<double>(batch) * c.M * c.N * c.K;
        rt.record(c.cat, c.label, t_dnn, t_aur, flops, "TFLOPS", pd.impl_info_str(), path_tag, acc);
    }
}

} // namespace

int main(int argc, char** argv) {
    AuditConfig cfg;
    cfg.parse_cli(argc, argv);
    try {
        Context ctx;
        const auto& info = ctx.device_info();
        const auto* ver = dnnl_version();
        AuditRuntime rt(ctx, cfg);

        std::printf("==========================================================================================================\n");
        std::printf("  Aurex GEMM-Ext (NT & BMM) vs Intel oneDNN %d.%d.%d Head-to-Head Benchmark (Intel Arc A770)\n",
                    ver->major, ver->minor, ver->patch);
        std::printf("  Device: %s | EUs=%u | ComputeOrd=%u | CopyOrd=%u | TimerHz=%llu\n",
                    info.name.c_str(), info.num_eus, info.compute_ordinal, info.copy_ordinal,
                    static_cast<unsigned long long>(info.timer_resolution_hz));
        std::printf("==========================================================================================================\n");

        DeviceArena arena(ctx, 768 * 1024 * 1024);

        bench_gemm_nt_sweep(rt, arena);
        bench_bmm_sweep(rt, arena);

        const int rc = rt.print_scoreboard();
        std::printf("\n=== Kernel Hardware Diagnostics (spillMemSize / localMemSize) ===\n");
        ctx.dump_kernel_diagnostics();
        return rc;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
