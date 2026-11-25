#include "bench_audit_common.hpp"

using namespace aurex;
using namespace aurex::bench_audit;

namespace {

void fill_bf16(std::vector<bf16>& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-0.4f, 0.4f);
    for (auto& x : v) x = bf16(d(rng));
}

void fill_f32(std::vector<float>& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    for (auto& x : v) x = d(rng);
}

void fill_i8(std::vector<int8_t>& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> d(-8, 8);
    for (auto& x : v) x = static_cast<int8_t>(d(rng));
}

// =========================================================================
// 1. BF16 GEMM Sweep (RowMajor zero-prepack + Epilogues)
// =========================================================================
void bench_bf16_gemm_sweep(AuditRuntime& rt, DeviceArena& arena, DeviceArena& work) {
    std::printf("\n=== [1] BF16 GEMM (RowMajor Zero-Prepack, Mode A/B/C) ===\n");
    struct Case { const char* label; int M, N, K; int reps; EpilogueKind epi; };
    const Case cases[] = {
        {"32x2560x2560 (narrow)",   32,  2560, 2560, 10, EpilogueKind::None},
        {"64x4096x4096 (narrow)",   64,  4096, 4096, 10, EpilogueKind::None},
        {"128x2560x2560 (narrow)", 128,  2560, 2560, 10, EpilogueKind::None},
        {"512x2560x2560 (Qwen4)",  512,  2560, 2560, 10, EpilogueKind::None},
        {"512x4096x4096 (Llama)",  512,  4096, 4096,  6, EpilogueKind::None},
        {"1024x4096x4096 (LLM)",  1024,  4096, 4096,  5, EpilogueKind::None},
        {"1024x1536x512 (S1)",    1024,  1536,  512, 20, EpilogueKind::None},
        {"1024x3072x1024 (FFN)",  1024,  3072, 1024, 10, EpilogueKind::None},
        {"2048x2304x512 (S2)",    2048,  2304,  512, 10, EpilogueKind::None},
        {"2048x4096x2048 (wide)", 2048,  4096, 2048,  5, EpilogueKind::None},
        {"4096x4096x4096 (XL)",   4096,  4096, 4096,  3, EpilogueKind::None},
        {"128x32768x2560 (LMHd)",  128, 32768, 2560,  5, EpilogueKind::None},
        {"137x1024x1024 (oddM)",   137,  1024, 1024, 10, EpilogueKind::None},
        {"300x2560x1024 (oddM2)",  300,  2560, 1024, 10, EpilogueKind::None},
        {"1024x1536x512+BiSiLU",  1024,  1536,  512, 20, EpilogueKind::BiasSiLU},
        {"512x4096x4096+BiSiLU",   512,  4096, 4096,  6, EpilogueKind::BiasSiLU},
        {"2048x2304x512+BiRes",   2048,  2304,  512, 10, EpilogueKind::BiasResidualAdd},
    };
    auto& ctx = rt.ctx;
    auto& eng = rt.eng;

    for (const auto& c : cases) {
        if (!rt.cfg.match_filter(c.label)) continue;
        arena.reset();
        const size_t nA = static_cast<size_t>(c.M) * c.K;
        const size_t nB = static_cast<size_t>(c.K) * c.N;
        const size_t nC = static_cast<size_t>(c.M) * c.N;
        std::vector<bf16> hA(std::min<size_t>(nA, 1 << 20));
        std::vector<bf16> hB(std::min<size_t>(nB, 1 << 20));
        fill_bf16(hA, 11 + c.M);
        fill_bf16(hB, 12 + c.N);

        auto dA = TensorView::make_2d(arena.allocate(nA * 2), c.M, c.K, DType::BF16);
        auto dB = TensorView::make_2d(arena.allocate(nB * 2), c.K, c.N, DType::BF16);
        auto dC_aur = TensorView::make_2d(arena.allocate(nC * 2), c.M, c.N, DType::BF16);
        auto dC_dnn = TensorView::make_2d(arena.allocate(nC * 2), c.M, c.N, DType::BF16);
        auto dBias = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.N) * 2), c.N, DType::BF16);
        auto dRes = TensorView::make_2d(arena.allocate(nC * 2), c.M, c.N, DType::BF16);

        for (size_t off = 0; off < nA; off += hA.size()) {
            const size_t chunk = std::min(hA.size(), nA - off);
            ctx.copy_sync(static_cast<bf16*>(dA.data) + off, hA.data(), chunk * 2);
        }
        for (size_t off = 0; off < nB; off += hB.size()) {
            const size_t chunk = std::min(hB.size(), nB - off);
            ctx.copy_sync(static_cast<bf16*>(dB.data) + off, hB.data(), chunk * 2);
        }
        if (c.epi != EpilogueKind::None) {
            std::vector<bf16> hBi(c.N);
            fill_bf16(hBi, 13);
            ctx.copy_sync(dBias.data, hBi.data(), dBias.nbytes());
            if (c.epi == EpilogueKind::BiasResidualAdd) {
                for (size_t off = 0; off < nC; off += hA.size()) {
                    const size_t chunk = std::min(hA.size(), nC - off);
                    ctx.copy_sync(static_cast<bf16*>(dRes.data) + off, hA.data(), chunk * 2);
                }
            }
        }

        using dt = dnnl::memory::data_type;
        using tag = dnnl::memory::format_tag;
        auto a_md = dnnl::memory::desc({c.M, c.K}, dt::bf16, tag::ab);
        auto b_md = dnnl::memory::desc({c.K, c.N}, dt::bf16, tag::ab);
        auto c_md = dnnl::memory::desc({c.M, c.N}, dt::bf16, tag::ab);
        auto bi_md = dnnl::memory::desc({1, c.N}, dt::bf16, tag::ab);

        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        dnnl::post_ops pops;
        if (c.epi == EpilogueKind::BiasSiLU) {
            pops.append_eltwise(dnnl::algorithm::eltwise_swish, 1.0f, 0.0f);
        } else if (c.epi == EpilogueKind::BiasResidualAdd) {
            pops.append_binary(dnnl::algorithm::binary_add, c_md);
        }
        if (pops.len() > 0) attr.set_post_ops(pops);

        dnnl::matmul::primitive_desc pd =
            (c.epi == EpilogueKind::BiasSiLU || c.epi == EpilogueKind::BiasResidualAdd)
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
        if (c.epi == EpilogueKind::BiasSiLU || c.epi == EpilogueKind::BiasResidualAdd) {
            args[DNNL_ARG_BIAS] = bi_mem;
        }
        if (c.epi == EpilogueKind::BiasResidualAdd) {
            args[DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1] = res_mem;
        }

        auto t_dnn = rt.measure_dnn_prim(c.reps, prim, args);
        std::string path;
        auto t_aur = rt.measure_aur_graph(work, c.reps, [&](GraphBuilder& gb) {
            auto tA = gb.bind_external(dA), tB = gb.bind_external(dB), tC = gb.bind_external(dC_aur);
            auto tBi = gb.bind_external(dBias), tRe = gb.bind_external(dRes);
            gb.gemm_bf16(tA, tB, tC, c.epi,
                         (c.epi != EpilogueKind::None) ? tBi : TensorId{},
                         (c.epi == EpilogueKind::BiasResidualAdd) ? tRe : TensorId{});
        }, path);

        auto acc = verify_full_bf16(ctx, dC_aur.data, dC_dnn.data, nC);
        const double flops = 2.0 * c.M * c.N * c.K;
        rt.record("BF16_GEMM", c.label, t_dnn, t_aur, flops, "TFLOPS", pd.impl_info_str(), path, acc);
    }
}

// =========================================================================
// 2. BF16 Prepacked GEMM (Btile192 vs oneDNN format_tag::any prepacked)
// =========================================================================
void bench_bf16_prepacked(AuditRuntime& rt, DeviceArena& arena, DeviceArena& work) {
    std::printf("\n=== [2] BF16 Prepacked GEMM (Aurex Btile192 vs oneDNN format_tag::any) ===\n");
    struct Case { const char* label; int M, N, K; int reps; };
    const Case cases[] = {
        {"1024x1536x512 (S1 pack)",  1024, 1536,  512, 20},
        {"1024x3072x1024 (FFN pk)",  1024, 3072, 1024, 10},
        {"2048x2304x512 (S2 pack)",  2048, 2304,  512, 10},
        {"2048x3072x2048 (W pack)",  2048, 3072, 2048,  5},
    };
    auto& ctx = rt.ctx;
    auto& eng = rt.eng;
    auto& strm = rt.strm;

    for (const auto& c : cases) {
        if (!rt.cfg.match_filter(c.label)) continue;
        arena.reset();
        const size_t nA = static_cast<size_t>(c.M) * c.K;
        const size_t nB = static_cast<size_t>(c.K) * c.N;
        const size_t nC = static_cast<size_t>(c.M) * c.N;
        std::vector<bf16> hA(std::min<size_t>(nA, 1 << 20)), hB(std::min<size_t>(nB, 1 << 20));
        fill_bf16(hA, 21 + c.M); fill_bf16(hB, 22 + c.N);

        auto dA = TensorView::make_2d(arena.allocate(nA * 2), c.M, c.K, DType::BF16);
        auto dB = TensorView::make_2d(arena.allocate(nB * 2), c.K, c.N, DType::BF16);
        auto dBp = TensorView::make_2d(arena.allocate(btile192_bf16_bytes(c.K, c.N)), c.K, c.N, DType::BF16, BLayout::Btile192);
        auto dC_aur = TensorView::make_2d(arena.allocate(nC * 2), c.M, c.N, DType::BF16);
        auto dC_dnn = TensorView::make_2d(arena.allocate(nC * 2), c.M, c.N, DType::BF16);
        for (size_t off = 0; off < nA; off += hA.size())
            ctx.copy_sync(static_cast<bf16*>(dA.data) + off, hA.data(), std::min(hA.size(), nA - off) * 2);
        for (size_t off = 0; off < nB; off += hB.size())
            ctx.copy_sync(static_cast<bf16*>(dB.data) + off, hB.data(), std::min(hB.size(), nB - off) * 2);
        pack_b_btile192_bf16(ctx, dB, dBp);
        ctx.sync_compute();

        using dt = dnnl::memory::data_type;
        using tag = dnnl::memory::format_tag;
        auto a_md = dnnl::memory::desc({c.M, c.K}, dt::bf16, tag::ab);
        auto b_any = dnnl::memory::desc({c.K, c.N}, dt::bf16, tag::any);
        auto b_ab = dnnl::memory::desc({c.K, c.N}, dt::bf16, tag::ab);
        auto c_md = dnnl::memory::desc({c.M, c.N}, dt::bf16, tag::ab);
        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        dnnl::matmul::primitive_desc pd(eng, a_md, b_any, c_md, attr);
        dnnl::matmul prim(pd);

        auto b_opt_md = pd.weights_desc();
        void* b_opt_ptr = arena.allocate(b_opt_md.get_size(), 256);
        auto b_src_mem = dnnl::sycl_interop::make_memory(b_ab, eng, dnnl::sycl_interop::memory_kind::usm, dB.data);
        auto b_opt_mem = dnnl::sycl_interop::make_memory(b_opt_md, eng, dnnl::sycl_interop::memory_kind::usm, b_opt_ptr);
        dnnl::reorder(b_src_mem, b_opt_mem).execute(strm, b_src_mem, b_opt_mem);
        strm.wait();

        auto sp_md = pd.scratchpad_desc();
        void* sp_ptr = sp_md.get_size() > 0 ? arena.allocate(sp_md.get_size(), 256) : nullptr;
        auto a_mem = dnnl::sycl_interop::make_memory(a_md, eng, dnnl::sycl_interop::memory_kind::usm, dA.data);
        auto c_mem = dnnl::sycl_interop::make_memory(c_md, eng, dnnl::sycl_interop::memory_kind::usm, dC_dnn.data);
        auto sp_mem = dnnl::sycl_interop::make_memory(sp_md, eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);
        std::unordered_map<int, dnnl::memory> args = {
            {DNNL_ARG_SRC, a_mem}, {DNNL_ARG_WEIGHTS, b_opt_mem},
            {DNNL_ARG_DST, c_mem}, {DNNL_ARG_SCRATCHPAD, sp_mem}};

        auto t_dnn = rt.measure_dnn_prim(c.reps, prim, args);
        std::string path;
        auto t_aur = rt.measure_aur_graph(work, c.reps, [&](GraphBuilder& gb) {
            auto tA = gb.bind_external(dA), tBp = gb.bind_external(dBp), tC = gb.bind_external(dC_aur);
            gb.gemm_bf16(tA, tBp, tC);
        }, path);

        auto acc = verify_full_bf16(ctx, dC_aur.data, dC_dnn.data, nC);
        rt.record("BF16_PACK", c.label, t_dnn, t_aur, 2.0 * c.M * c.N * c.K, "TFLOPS",
                  pd.impl_info_str(), path, acc);
    }
}

// =========================================================================
// 3. SwiGLU MLP (Aurex Dual-Tile Single Kernel vs oneDNN 2x matmul + swish + binary_mul)
// =========================================================================
void bench_swiglu_vs_onednn(AuditRuntime& rt, DeviceArena& arena, DeviceArena& work) {
    std::printf("\n=== [3] SwiGLU MLP (Aurex Single-Kernel vs oneDNN Matmul[Swish] + Matmul[Mul]) ===\n");
    struct Case { const char* label; int M, N, K; int reps; };
    const Case cases[] = {
        {"512x3072x1024 (Qwen3)",    512, 3072, 1024, 10},
        {"1024x1536x1024 (S1-MLP)", 1024, 1536, 1024, 10},
        {"512x4096x2560 (Qwen4)",    512, 4096, 2560,  5},
        {"128x9216x2560 (Q35-4B)",   128, 9216, 2560,  5},
    };
    auto& ctx = rt.ctx;
    auto& eng = rt.eng;

    for (const auto& c : cases) {
        if (!rt.cfg.match_filter(c.label)) continue;
        arena.reset();
        const size_t nA = static_cast<size_t>(c.M) * c.K;
        const size_t nW = static_cast<size_t>(c.K) * c.N;
        const size_t nO = static_cast<size_t>(c.M) * c.N;
        std::vector<bf16> hA(std::min<size_t>(nA, 1 << 20)), hWg(std::min<size_t>(nW, 1 << 20)), hWu(std::min<size_t>(nW, 1 << 20));
        fill_bf16(hA, 31); fill_bf16(hWg, 32); fill_bf16(hWu, 33);

        auto dA = TensorView::make_2d(arena.allocate(nA * 2), c.M, c.K, DType::BF16);
        auto dWg = TensorView::make_2d(arena.allocate(nW * 2), c.K, c.N, DType::BF16);
        auto dWu = TensorView::make_2d(arena.allocate(nW * 2), c.K, c.N, DType::BF16);
        auto dTmp = TensorView::make_2d(arena.allocate(nO * 2), c.M, c.N, DType::BF16);
        auto dO_aur = TensorView::make_2d(arena.allocate(nO * 2), c.M, c.N, DType::BF16);
        auto dO_dnn = TensorView::make_2d(arena.allocate(nO * 2), c.M, c.N, DType::BF16);
        for (size_t off = 0; off < nA; off += hA.size())
            ctx.copy_sync(static_cast<bf16*>(dA.data) + off, hA.data(), std::min(hA.size(), nA - off) * 2);
        for (size_t off = 0; off < nW; off += hWg.size()) {
            const size_t ch = std::min(hWg.size(), nW - off);
            ctx.copy_sync(static_cast<bf16*>(dWg.data) + off, hWg.data(), ch * 2);
            ctx.copy_sync(static_cast<bf16*>(dWu.data) + off, hWu.data(), ch * 2);
        }

        using dt = dnnl::memory::data_type;
        using tag = dnnl::memory::format_tag;
        auto a_md = dnnl::memory::desc({c.M, c.K}, dt::bf16, tag::ab);
        auto w_md = dnnl::memory::desc({c.K, c.N}, dt::bf16, tag::ab);
        auto o_md = dnnl::memory::desc({c.M, c.N}, dt::bf16, tag::ab);

        dnnl::primitive_attr attr1, attr2;
        attr1.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        attr2.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        dnnl::post_ops p1, p2;
        p1.append_eltwise(dnnl::algorithm::eltwise_swish, 1.0f, 0.0f);
        p2.append_binary(dnnl::algorithm::binary_mul, o_md);
        attr1.set_post_ops(p1);
        attr2.set_post_ops(p2);

        dnnl::matmul::primitive_desc pd1(eng, a_md, w_md, o_md, attr1);
        dnnl::matmul::primitive_desc pd2(eng, a_md, w_md, o_md, attr2);
        dnnl::matmul m1(pd1), m2(pd2);
        const size_t sp_sz = std::max(pd1.scratchpad_desc().get_size(), pd2.scratchpad_desc().get_size());
        void* sp_ptr = sp_sz > 0 ? arena.allocate(sp_sz, 256) : nullptr;

        auto a_mem = dnnl::sycl_interop::make_memory(a_md, eng, dnnl::sycl_interop::memory_kind::usm, dA.data);
        auto wg_mem = dnnl::sycl_interop::make_memory(w_md, eng, dnnl::sycl_interop::memory_kind::usm, dWg.data);
        auto wu_mem = dnnl::sycl_interop::make_memory(w_md, eng, dnnl::sycl_interop::memory_kind::usm, dWu.data);
        auto tmp_mem = dnnl::sycl_interop::make_memory(o_md, eng, dnnl::sycl_interop::memory_kind::usm, dTmp.data);
        auto o_mem = dnnl::sycl_interop::make_memory(o_md, eng, dnnl::sycl_interop::memory_kind::usm, dO_dnn.data);
        auto sp1 = dnnl::sycl_interop::make_memory(pd1.scratchpad_desc(), eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);
        auto sp2 = dnnl::sycl_interop::make_memory(pd2.scratchpad_desc(), eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);

        std::unordered_map<int, dnnl::memory> args1 = {
            {DNNL_ARG_SRC, a_mem}, {DNNL_ARG_WEIGHTS, wg_mem}, {DNNL_ARG_DST, tmp_mem}, {DNNL_ARG_SCRATCHPAD, sp1}};
        std::unordered_map<int, dnnl::memory> args2 = {
            {DNNL_ARG_SRC, a_mem}, {DNNL_ARG_WEIGHTS, wu_mem}, {DNNL_ARG_DST, o_mem},
            {DNNL_ARG_SCRATCHPAD, sp2}, {DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, tmp_mem}};

        auto t_dnn = rt.measure_dnn_multi(c.reps, [&](dnnl::stream& s, std::vector<sycl::event>* evs) {
            if (evs) {
                evs->push_back(dnnl::sycl_interop::execute(m1, s, args1));
                evs->push_back(dnnl::sycl_interop::execute(m2, s, args2));
            } else {
                m1.execute(s, args1);
                m2.execute(s, args2);
            }
        });

        std::string path;
        auto t_aur = rt.measure_aur_graph(work, c.reps, [&](GraphBuilder& gb) {
            auto tA = gb.bind_external(dA), tWg = gb.bind_external(dWg), tWu = gb.bind_external(dWu), tO = gb.bind_external(dO_aur);
            gb.swiglu_gemm_bf16(tA, tWg, tWu, tO);
        }, path);

        auto acc = verify_full_bf16(ctx, dO_aur.data, dO_dnn.data, nO);
        const std::string impl = std::string(pd1.impl_info_str()) + " + " + pd2.impl_info_str();
        rt.record("SWIGLU", c.label, t_dnn, t_aur, 4.0 * c.M * c.N * c.K, "TFLOPS", impl, path, acc);
    }
}

// =========================================================================
// 4. INT8 GEMM (s8 x s8 -> s32)
// =========================================================================
void bench_int8_gemm_sweep(AuditRuntime& rt, DeviceArena& arena, DeviceArena& work) {
    std::printf("\n=== [4] INT8 GEMM (I8 x I8 -> I32, RowMajor & Btile192) ===\n");
    struct Case { const char* label; int M, N, K; int reps; bool prepack; };
    const Case cases[] = {
        {"1024x1536x512 (S1 ab)",   1024, 1536,  512, 20, false},
        {"1024x1536x512 (S1 pk)",   1024, 1536,  512, 20, true},
        {"2048x2304x512 (S2 ab)",   2048, 2304,  512, 10, false},
        {"2048x2304x512 (S2 pk)",   2048, 2304,  512, 10, true},
        {"512x4096x4096 (non192)",   512, 4096, 4096,  6, false},
        {"128x2560x2560 (narrow)",   128, 2560, 2560, 10, false},
    };
    auto& ctx = rt.ctx;
    auto& eng = rt.eng;
    auto& strm = rt.strm;

    for (const auto& c : cases) {
        if (!rt.cfg.match_filter(c.label)) continue;
        arena.reset();
        const size_t nA = static_cast<size_t>(c.M) * c.K;
        const size_t nB = static_cast<size_t>(c.K) * c.N;
        const size_t nC = static_cast<size_t>(c.M) * c.N;
        std::vector<int8_t> hA(std::min<size_t>(nA, 1 << 20)), hB(std::min<size_t>(nB, 1 << 20));
        fill_i8(hA, 41 + c.M); fill_i8(hB, 42 + c.N);

        auto dA = TensorView::make_2d(arena.allocate(nA), c.M, c.K, DType::I8);
        auto dB = TensorView::make_2d(arena.allocate(nB), c.K, c.N, DType::I8);
        auto dC_aur = TensorView::make_2d(arena.allocate(nC * 4), c.M, c.N, DType::I32);
        auto dC_dnn = TensorView::make_2d(arena.allocate(nC * 4), c.M, c.N, DType::I32);
        for (size_t off = 0; off < nA; off += hA.size())
            ctx.copy_sync(static_cast<int8_t*>(dA.data) + off, hA.data(), std::min(hA.size(), nA - off));
        for (size_t off = 0; off < nB; off += hB.size())
            ctx.copy_sync(static_cast<int8_t*>(dB.data) + off, hB.data(), std::min(hB.size(), nB - off));

        TensorView B_aur = dB;
        if (c.prepack) {
            B_aur = TensorView::make_2d(arena.allocate(btile192_int8_bytes(c.K, c.N)), c.K, c.N, DType::I8, BLayout::Btile192);
            pack_b_btile192_int8(ctx, dB, B_aur);
            ctx.sync_compute();
        }

        using dt = dnnl::memory::data_type;
        using tag = dnnl::memory::format_tag;
        auto a_md = dnnl::memory::desc({c.M, c.K}, dt::s8, tag::ab);
        auto b_md = dnnl::memory::desc({c.K, c.N}, dt::s8, c.prepack ? tag::any : tag::ab);
        auto c_md = dnnl::memory::desc({c.M, c.N}, dt::s32, tag::ab);
        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        dnnl::matmul::primitive_desc pd(eng, a_md, b_md, c_md, attr);
        dnnl::matmul prim(pd);

        dnnl::memory b_mem;
        if (c.prepack) {
            auto b_ab = dnnl::memory::desc({c.K, c.N}, dt::s8, tag::ab);
            auto b_opt_md = pd.weights_desc();
            void* b_opt_ptr = arena.allocate(b_opt_md.get_size(), 256);
            auto b_src = dnnl::sycl_interop::make_memory(b_ab, eng, dnnl::sycl_interop::memory_kind::usm, dB.data);
            b_mem = dnnl::sycl_interop::make_memory(b_opt_md, eng, dnnl::sycl_interop::memory_kind::usm, b_opt_ptr);
            dnnl::reorder(b_src, b_mem).execute(strm, b_src, b_mem);
            strm.wait();
        } else {
            b_mem = dnnl::sycl_interop::make_memory(b_md, eng, dnnl::sycl_interop::memory_kind::usm, dB.data);
        }

        auto sp_md = pd.scratchpad_desc();
        void* sp_ptr = sp_md.get_size() > 0 ? arena.allocate(sp_md.get_size(), 256) : nullptr;
        auto a_mem = dnnl::sycl_interop::make_memory(a_md, eng, dnnl::sycl_interop::memory_kind::usm, dA.data);
        auto c_mem = dnnl::sycl_interop::make_memory(c_md, eng, dnnl::sycl_interop::memory_kind::usm, dC_dnn.data);
        auto sp_mem = dnnl::sycl_interop::make_memory(sp_md, eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);
        std::unordered_map<int, dnnl::memory> args = {
            {DNNL_ARG_SRC, a_mem}, {DNNL_ARG_WEIGHTS, b_mem},
            {DNNL_ARG_DST, c_mem}, {DNNL_ARG_SCRATCHPAD, sp_mem}};

        auto t_dnn = rt.measure_dnn_prim(c.reps, prim, args);
        std::string path;
        auto t_aur = rt.measure_aur_graph(work, c.reps, [&](GraphBuilder& gb) {
            auto tA = gb.bind_external(dA), tB = gb.bind_external(B_aur), tC = gb.bind_external(dC_aur);
            gb.gemm_int8(tA, tB, tC);
        }, path);

        auto acc = verify_full_i32(ctx, dC_aur.data, dC_dnn.data, nC);
        rt.record("INT8_GEMM", c.label, t_dnn, t_aur, 2.0 * c.M * c.N * c.K, "TOPS",
                  pd.impl_info_str(), path, acc);
    }
}

// =========================================================================
// 5. BF16 Decode GEMV (M=1, M=4 vs oneDNN matmul with transposed ba weights)
// =========================================================================
void bench_gemv_vs_onednn(AuditRuntime& rt, DeviceArena& arena, DeviceArena& work) {
    std::printf("\n=== [5] BF16 Decode GEMV (M=1 & M=4, W[N, K] RowMajor vs oneDNN matmul ba) ===\n");
    struct Case { const char* label; int rows, N, K; int reps; };
    const Case cases[] = {
        {"1x4096x4096 (dec r1)",    1,  4096, 4096, 20},
        {"4x4096x4096 (dec r4)",    4,  4096, 4096, 20},
        {"1x9216x2560 (Q35 FFN)",   1,  9216, 2560, 20},
        {"1x32768x2560 (LMHd r1)",  1, 32768, 2560, 10},
    };
    auto& ctx = rt.ctx;
    auto& eng = rt.eng;

    for (const auto& c : cases) {
        if (!rt.cfg.match_filter(c.label)) continue;
        arena.reset();
        const size_t nW = static_cast<size_t>(c.N) * c.K;
        const size_t nX = static_cast<size_t>(c.rows) * c.K;
        const size_t nY = static_cast<size_t>(c.rows) * c.N;
        std::vector<bf16> hW(std::min<size_t>(nW, 1 << 20)), hX(nX);
        fill_bf16(hW, 51); fill_bf16(hX, 52);

        auto dW = TensorView::make_2d(arena.allocate(nW * 2), c.N, c.K, DType::BF16);
        auto dX = (c.rows == 1) ? TensorView::make_1d(arena.allocate(nX * 2), c.K, DType::BF16)
                                : TensorView::make_2d(arena.allocate(nX * 2), c.rows, c.K, DType::BF16);
        auto dY_aur = (c.rows == 1) ? TensorView::make_1d(arena.allocate(nY * 2), c.N, DType::BF16)
                                    : TensorView::make_2d(arena.allocate(nY * 2), c.rows, c.N, DType::BF16);
        auto dY_dnn = TensorView::make_2d(arena.allocate(nY * 2), c.rows, c.N, DType::BF16);
        for (size_t off = 0; off < nW; off += hW.size())
            ctx.copy_sync(static_cast<bf16*>(dW.data) + off, hW.data(), std::min(hW.size(), nW - off) * 2);
        ctx.copy_sync(dX.data, hX.data(), nX * 2);

        using dt = dnnl::memory::data_type;
        using tag = dnnl::memory::format_tag;
        auto x_md = dnnl::memory::desc({c.rows, c.K}, dt::bf16, tag::ab);
        auto w_md = dnnl::memory::desc({c.K, c.N}, dt::bf16, tag::ba);
        auto y_md = dnnl::memory::desc({c.rows, c.N}, dt::bf16, tag::ab);
        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        dnnl::matmul::primitive_desc pd(eng, x_md, w_md, y_md, attr);
        dnnl::matmul prim(pd);
        auto sp_md = pd.scratchpad_desc();
        void* sp_ptr = sp_md.get_size() > 0 ? arena.allocate(sp_md.get_size(), 256) : nullptr;
        auto x_mem = dnnl::sycl_interop::make_memory(x_md, eng, dnnl::sycl_interop::memory_kind::usm, dX.data);
        auto w_mem = dnnl::sycl_interop::make_memory(w_md, eng, dnnl::sycl_interop::memory_kind::usm, dW.data);
        auto y_mem = dnnl::sycl_interop::make_memory(y_md, eng, dnnl::sycl_interop::memory_kind::usm, dY_dnn.data);
        auto sp_mem = dnnl::sycl_interop::make_memory(sp_md, eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);
        std::unordered_map<int, dnnl::memory> args = {
            {DNNL_ARG_SRC, x_mem}, {DNNL_ARG_WEIGHTS, w_mem},
            {DNNL_ARG_DST, y_mem}, {DNNL_ARG_SCRATCHPAD, sp_mem}};

        auto t_dnn = rt.measure_dnn_prim(c.reps, prim, args);
        std::string path;
        auto t_aur = rt.measure_aur_graph(work, c.reps, [&](GraphBuilder& gb) {
            auto tW = gb.bind_external(dW), tX = gb.bind_external(dX), tY = gb.bind_external(dY_aur);
            gb.gemv_bf16(tW, tX, tY);
        }, path);

        auto acc = verify_full_bf16(ctx, dY_aur.data, dY_dnn.data, nY);
        const double bytes = static_cast<double>(nW + nX + nY) * 2.0;
        rt.record("BF16_GEMV", c.label, t_dnn, t_aur, bytes, "GB/s", pd.impl_info_str(), path, acc);
    }
}

// =========================================================================
// 6. Softmax F32 (vs oneDNN softmax_forward)
// =========================================================================
void bench_softmax_vs_onednn(AuditRuntime& rt, DeviceArena& arena, DeviceArena& work) {
    std::printf("\n=== [6] Softmax F32 (vs oneDNN softmax_forward) ===\n");
    struct Case { const char* label; int rows, cols; int reps; };
    const Case cases[] = {
        {"1024x1024 (attn)",    1024,  1024, 20},
        {"1024x4096 (wide)",    1024,  4096, 20},
        {"32x32768 (vocab)",      32, 32768, 20},
        {"16x151936 (Qwen3V)",    16, 151936, 10},
    };
    auto& ctx = rt.ctx;
    auto& eng = rt.eng;

    for (const auto& c : cases) {
        if (!rt.cfg.match_filter(c.label)) continue;
        arena.reset();
        const size_t n = static_cast<size_t>(c.rows) * c.cols;
        std::vector<float> hx(n);
        fill_f32(hx, 61 + c.cols);
        auto dx = TensorView::make_2d(arena.allocate(n * 4), c.rows, c.cols, DType::F32);
        auto do_aur = TensorView::make_2d(arena.allocate(n * 4), c.rows, c.cols, DType::F32);
        auto do_dnn = TensorView::make_2d(arena.allocate(n * 4), c.rows, c.cols, DType::F32);
        ctx.copy_sync(dx.data, hx.data(), n * 4);

        using dt = dnnl::memory::data_type;
        using tag = dnnl::memory::format_tag;
        auto md = dnnl::memory::desc({c.rows, c.cols}, dt::f32, tag::ab);
        dnnl::softmax_forward::primitive_desc pd(
            eng, dnnl::prop_kind::forward_inference, dnnl::algorithm::softmax_accurate, md, md, 1);
        dnnl::softmax_forward prim(pd);
        auto src_mem = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dx.data);
        auto dst_mem = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);
        std::unordered_map<int, dnnl::memory> args = {{DNNL_ARG_SRC, src_mem}, {DNNL_ARG_DST, dst_mem}};

        auto t_dnn = rt.measure_dnn_prim(c.reps, prim, args);
        std::string path;
        auto t_aur = rt.measure_aur_graph(work, c.reps, [&](GraphBuilder& gb) {
            auto tx = gb.bind_external(dx), to = gb.bind_external(do_aur);
            gb.softmax_f32(tx, to);
        }, path);

        auto acc = verify_full_f32(ctx, do_aur.data, do_dnn.data, n, 2e-4, 2e-4);
        const double bytes = 2.0 * n * 4.0;
        rt.record("SOFTMAX_F32", c.label, t_dnn, t_aur, bytes, "GB/s", pd.impl_info_str(), path, acc);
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

        std::printf("====================================================================================================\n");
        std::printf("  Aurex v0.2 vs Intel oneDNN %d.%d.%d Head-to-Head Benchmark (Intel Arc A770)\n",
                    ver->major, ver->minor, ver->patch);
        std::printf("  Device: %s | EUs=%u | ComputeOrd=%u | CopyOrd=%u | TimerHz=%llu\n",
                    info.name.c_str(), info.num_eus, info.compute_ordinal, info.copy_ordinal,
                    static_cast<unsigned long long>(info.timer_resolution_hz));
        std::printf("====================================================================================================\n");

        DeviceArena arena(ctx, 512 * 1024 * 1024);
        DeviceArena work(ctx, 64 * 1024 * 1024);

        bench_bf16_gemm_sweep(rt, arena, work);
        bench_bf16_prepacked(rt, arena, work);
        bench_swiglu_vs_onednn(rt, arena, work);
        bench_int8_gemm_sweep(rt, arena, work);
        bench_gemv_vs_onednn(rt, arena, work);
        bench_softmax_vs_onednn(rt, arena, work);

        const int rc = rt.print_scoreboard();
        std::printf("\n=== Kernel Hardware Diagnostics (spillMemSize / localMemSize) ===\n");
        ctx.dump_kernel_diagnostics();
        return rc;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
