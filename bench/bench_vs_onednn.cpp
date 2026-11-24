#include "aurex/aurex.hpp"

#include <dnnl.hpp>
#include <dnnl_sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <random>
#include <string>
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

struct RowSummary {
    std::string category;
    std::string name;
    double onednn_us;
    double aurex_us;
    double metric_onednn;
    double metric_aurex;
    std::string unit;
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
                double work_units, const std::string& unit,
                const std::string& aurex_path, int errs) {
    const double m_dnn = (unit == "TFLOPS" || unit == "TOPS")
                             ? (work_units / (onednn_us * 1e6))
                             : (work_units / (onednn_us * 1e3));
    const double m_aur = (unit == "TFLOPS" || unit == "TOPS")
                             ? (work_units / (aurex_us * 1e6))
                             : (work_units / (aurex_us * 1e3));
    const double ratio = onednn_us / aurex_us;
    const char* tag = (ratio >= 1.03) ? "WIN " : (ratio <= 0.97 ? "LOSE" : "TIE ");
    std::printf("  %-26s | oneDNN %8.2f us (%6.2f %s) | Aurex %8.2f us (%6.2f %s) | %5.2fx [%s] err=%d | %s\n",
                name.c_str(), onednn_us, m_dnn, unit.c_str(),
                aurex_us, m_aur, unit.c_str(), ratio, tag, errs, aurex_path.c_str());
    g_results.push_back({cat, name, onednn_us, aurex_us, m_dnn, m_aur, unit, aurex_path, errs});
}

// Verify bf16 GPU outputs match each other within bf16 dot tolerance.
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

int verify_i32_pair(Context& ctx, const TensorView& dA, const TensorView& dB, size_t n) {
    const size_t check_n = std::min<size_t>(n, 65536);
    std::vector<int32_t> ha(check_n), hb(check_n);
    ctx.copy_sync(ha.data(), dA.data, check_n * sizeof(int32_t));
    ctx.copy_sync(hb.data(), dB.data, check_n * sizeof(int32_t));
    int errs = 0;
    for (size_t i = 0; i < check_n; ++i) {
        if (ha[i] != hb[i]) ++errs;
    }
    return errs;
}

int verify_f32_pair(Context& ctx, const TensorView& dA, const TensorView& dB, size_t n) {
    const size_t check_n = std::min<size_t>(n, 65536);
    std::vector<float> ha(check_n), hb(check_n);
    ctx.copy_sync(ha.data(), dA.data, check_n * sizeof(float));
    ctx.copy_sync(hb.data(), dB.data, check_n * sizeof(float));
    int errs = 0;
    for (size_t i = 0; i < check_n; ++i) {
        const float a = ha[i], b = hb[i];
        if (!(std::abs(a - b) <= 2e-4f + 2e-4f * std::abs(b)) || std::isnan(a)) ++errs;
    }
    return errs;
}

// =========================================================================
// 1. BF16 GEMM Sweep (RowMajor zero-prepack + Epilogues)
// =========================================================================
void bench_bf16_gemm_sweep(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                           DeviceArena& arena, DeviceArena& work) {
    std::printf("\n=== [1] BF16 GEMM (RowMajor Zero-Prepack, Steady-State Batched) ===\n");
    struct Case { const char* label; int M, N, K; int reps; EpilogueKind epi; };
    const Case cases[] = {
        // Narrow M (LLM short prefill)
        {"32x2560x2560 (narrow)",   32,  2560, 2560, 10, EpilogueKind::None},
        {"64x4096x4096 (narrow)",   64,  4096, 4096, 10, EpilogueKind::None},
        {"128x2560x2560 (narrow)", 128,  2560, 2560, 10, EpilogueKind::None},
        // Mainstream LLM non-192-aligned
        {"512x2560x2560 (Qwen4)",  512,  2560, 2560, 10, EpilogueKind::None},
        {"512x4096x4096 (Llama)",  512,  4096, 4096,  6, EpilogueKind::None},
        {"1024x4096x4096 (LLM)",  1024,  4096, 4096,  5, EpilogueKind::None},
        // S1 & 192-aligned
        {"1024x1536x512 (S1)",    1024,  1536,  512, 20, EpilogueKind::None},
        {"1024x3072x1024 (FFN)",  1024,  3072, 1024, 10, EpilogueKind::None},
        // S2 & Wide grids
        {"2048x2304x512 (S2)",    2048,  2304,  512, 10, EpilogueKind::None},
        {"2048x4096x2048 (wide)", 2048,  4096, 2048,  5, EpilogueKind::None},
        {"4096x4096x4096 (XL)",   4096,  4096, 4096,  3, EpilogueKind::None},
        // Wide vocab LM head & odd shapes
        {"128x32768x2560 (LMHd)",  128, 32768, 2560,  5, EpilogueKind::None},
        {"137x1024x1024 (oddM)",   137,  1024, 1024, 10, EpilogueKind::None},
        {"300x2560x1024 (oddM2)",  300,  2560, 1024, 10, EpilogueKind::None},
        // Epilogues vs oneDNN post_ops
        {"1024x1536x512+BiSiLU",  1024,  1536,  512, 20, EpilogueKind::BiasSiLU},
        {"512x4096x4096+BiSiLU",   512,  4096, 4096,  6, EpilogueKind::BiasSiLU},
        {"2048x2304x512+BiRes",   2048,  2304,  512, 10, EpilogueKind::BiasResidualAdd},
    };

    for (const auto& c : cases) {
        if (!match_filter(c.label)) continue;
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

        // Tile-fill device buffers quickly so values are valid non-zero bf16 (no NaN/denorms).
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

        // --- oneDNN matmul (format_tag::ab = RowMajor zero-prepack) ---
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

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r) prim.execute(strm, args);
            strm.wait();
        }, 3, 10 * g_sample_mult) / c.reps;

        // --- Aurex (Native L0 Regular Command List, batched c.reps) ---
        work.reset();
        GraphBuilder gb(ctx, work);
        auto tA = gb.bind_external(dA), tB = gb.bind_external(dB), tC = gb.bind_external(dC_aur);
        auto tBi = gb.bind_external(dBias), tRe = gb.bind_external(dRes);
        for (int r = 0; r < c.reps; ++r) {
            gb.gemm_bf16(tA, tB, tC, c.epi,
                         (c.epi != EpilogueKind::None) ? tBi : TensorId{},
                         (c.epi == EpilogueKind::BiasResidualAdd) ? tRe : TensorId{});
        }
        ExecutableGraph ex = gb.compile(true);
        const double t_aur = median_us([&]() { ex.replay(true); }, 3, 10 * g_sample_mult) / c.reps;

        const int errs = verify_bf16_pair(ctx, dC_aur, dC_dnn, nC);
        const double flops = 2.0 * c.M * c.N * c.K;
        record_row("BF16_GEMM", c.label, t_dnn, t_aur, flops, "TFLOPS",
                   ex.stats().lowered_plan.empty() ? "" : ex.stats().lowered_plan[0], errs);
    }
}

// =========================================================================
// 2. BF16 Prepacked GEMM (Btile192 vs oneDNN format_tag::any prepacked)
// =========================================================================
void bench_bf16_prepacked(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                          DeviceArena& arena, DeviceArena& work) {
    std::printf("\n=== [2] BF16 Prepacked GEMM (Aurex Btile192 vs oneDNN format_tag::any) ===\n");
    struct Case { const char* label; int M, N, K; int reps; };
    const Case cases[] = {
        {"1024x1536x512 (S1 pack)",  1024, 1536,  512, 20},
        {"1024x3072x1024 (FFN pk)",  1024, 3072, 1024, 10},
        {"2048x2304x512 (S2 pack)",  2048, 2304,  512, 10},
        {"2048x3072x2048 (W pack)",  2048, 3072, 2048,  5},
    };
    for (const auto& c : cases) {
        if (!match_filter(c.label)) continue;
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

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r) prim.execute(strm, args);
            strm.wait();
        }, 3, 10) / c.reps;

        work.reset();
        GraphBuilder gb(ctx, work);
        auto tA = gb.bind_external(dA), tBp = gb.bind_external(dBp), tC = gb.bind_external(dC_aur);
        for (int r = 0; r < c.reps; ++r) gb.gemm_bf16(tA, tBp, tC);
        ExecutableGraph ex = gb.compile(true);
        const double t_aur = median_us([&]() { ex.replay(true); }, 3, 10 * g_sample_mult) / c.reps;

        const int errs = verify_bf16_pair(ctx, dC_aur, dC_dnn, nC);
        record_row("BF16_PACK", c.label, t_dnn, t_aur, 2.0 * c.M * c.N * c.K, "TFLOPS",
                   ex.stats().lowered_plan[0], errs);
    }
}

// =========================================================================
// 3. SwiGLU MLP (Aurex Dual-Tile Single Kernel vs oneDNN 2x matmul + swish + binary_mul)
// =========================================================================
void bench_swiglu_vs_onednn(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                            DeviceArena& arena, DeviceArena& work) {
    std::printf("\n=== [3] SwiGLU MLP (Aurex Single-Kernel vs oneDNN Matmul[Swish] + Matmul[Mul]) ===\n");
    struct Case { const char* label; int M, N, K; int reps; };
    const Case cases[] = {
        {"512x3072x1024 (Qwen3)",    512, 3072, 1024, 10},
        {"1024x1536x1024 (S1-MLP)", 1024, 1536, 1024, 10},
        {"512x4096x2560 (Qwen4)",    512, 4096, 2560,  5},
        {"128x9216x2560 (Q35-4B)",   128, 9216, 2560,  5},
    };
    for (const auto& c : cases) {
        if (!match_filter(c.label)) continue;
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

        // Best possible oneDNN 2-kernel SwiGLU:
        //   1) gate_silu = matmul(A, Wg) with fused eltwise_swish post-op
        //   2) out       = matmul(A, Wu) with fused binary_mul(gate_silu) post-op!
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

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r) {
                m1.execute(strm, args1);
                m2.execute(strm, args2);
            }
            strm.wait();
        }, 3, 10) / c.reps;

        work.reset();
        GraphBuilder gb(ctx, work);
        auto tA = gb.bind_external(dA), tWg = gb.bind_external(dWg), tWu = gb.bind_external(dWu), tO = gb.bind_external(dO_aur);
        for (int r = 0; r < c.reps; ++r) gb.swiglu_gemm_bf16(tA, tWg, tWu, tO);
        ExecutableGraph ex = gb.compile(true);
        const double t_aur = median_us([&]() { ex.replay(true); }, 3, 10) / c.reps;

        const int errs = verify_bf16_pair(ctx, dO_aur, dO_dnn, nO);
        record_row("SWIGLU", c.label, t_dnn, t_aur, 4.0 * c.M * c.N * c.K, "TFLOPS",
                   ex.stats().lowered_plan[0], errs);
    }
}

// =========================================================================
// 4. INT8 GEMM (s8 x s8 -> s32)
// =========================================================================
void bench_int8_gemm_sweep(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                           DeviceArena& arena, DeviceArena& work) {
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
    for (const auto& c : cases) {
        if (!match_filter(c.label)) continue;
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

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r) prim.execute(strm, args);
            strm.wait();
        }, 3, 10) / c.reps;

        work.reset();
        GraphBuilder gb(ctx, work);
        auto tA = gb.bind_external(dA), tB = gb.bind_external(B_aur), tC = gb.bind_external(dC_aur);
        for (int r = 0; r < c.reps; ++r) gb.gemm_int8(tA, tB, tC);
        ExecutableGraph ex = gb.compile(true);
        const double t_aur = median_us([&]() { ex.replay(true); }, 3, 10) / c.reps;

        const int errs = verify_i32_pair(ctx, dC_aur, dC_dnn, nC);
        record_row("INT8_GEMM", c.label, t_dnn, t_aur, 2.0 * c.M * c.N * c.K, "TOPS",
                   ex.stats().lowered_plan[0], errs);
    }
}

// =========================================================================
// 5. BF16 Decode GEMV (M=1, M=4 vs oneDNN matmul with transposed ba weights)
// =========================================================================
void bench_gemv_vs_onednn(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                          DeviceArena& arena, DeviceArena& work) {
    std::printf("\n=== [5] BF16 Decode GEMV (M=1 & M=4, W[N, K] RowMajor vs oneDNN matmul ba) ===\n");
    struct Case { const char* label; int rows, N, K; int reps; };
    const Case cases[] = {
        {"1x4096x4096 (dec r1)",    1,  4096, 4096, 20},
        {"4x4096x4096 (dec r4)",    4,  4096, 4096, 20},
        {"1x9216x2560 (Q35 FFN)",   1,  9216, 2560, 20},
        {"1x32768x2560 (LMHd r1)",  1, 32768, 2560, 10},
    };
    for (const auto& c : cases) {
        if (!match_filter(c.label)) continue;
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

        // oneDNN matmul: X[rows, K] @ W[K, N] where W is stored in ba format (i.e. [N, K] row-major!)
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

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r) prim.execute(strm, args);
            strm.wait();
        }, 3, 10) / c.reps;

        work.reset();
        GraphBuilder gb(ctx, work);
        auto tW = gb.bind_external(dW), tX = gb.bind_external(dX), tY = gb.bind_external(dY_aur);
        for (int r = 0; r < c.reps; ++r) gb.gemv_bf16(tW, tX, tY);
        ExecutableGraph ex = gb.compile(true);
        const double t_aur = median_us([&]() { ex.replay(true); }, 3, 10) / c.reps;

        const int errs = verify_bf16_pair(ctx, dY_aur, dY_dnn, nY);
        const double bytes = static_cast<double>(nW + nX + nY) * 2.0;
        record_row("BF16_GEMV", c.label, t_dnn, t_aur, bytes, "GB/s",
                   ex.stats().lowered_plan[0], errs);
    }
}

// =========================================================================
// 6. Softmax F32 (vs oneDNN softmax_forward)
// =========================================================================
void bench_softmax_vs_onednn(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                             DeviceArena& arena, DeviceArena& work) {
    std::printf("\n=== [6] Softmax F32 (vs oneDNN softmax_forward) ===\n");
    struct Case { const char* label; int rows, cols; int reps; };
    const Case cases[] = {
        {"1024x1024 (attn)",    1024,  1024, 20},
        {"1024x4096 (wide)",    1024,  4096, 20},
        {"32x32768 (vocab)",      32, 32768, 20},
        {"16x151936 (Qwen3V)",    16, 151936, 10},
    };
    for (const auto& c : cases) {
        if (!match_filter(c.label)) continue;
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

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r) prim.execute(strm, {{DNNL_ARG_SRC, src_mem}, {DNNL_ARG_DST, dst_mem}});
            strm.wait();
        }, 3, 10) / c.reps;

        work.reset();
        GraphBuilder gb(ctx, work);
        auto tx = gb.bind_external(dx), to = gb.bind_external(do_aur);
        for (int r = 0; r < c.reps; ++r) gb.softmax_f32(tx, to);
        ExecutableGraph ex = gb.compile(true);
        const double t_aur = median_us([&]() { ex.replay(true); }, 3, 10) / c.reps;

        const int errs = verify_f32_pair(ctx, do_aur, do_dnn, n);
        const double bytes = 2.0 * n * 4.0;
        record_row("SOFTMAX_F32", c.label, t_dnn, t_aur, bytes, "GB/s",
                   ex.stats().lowered_plan[0], errs);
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
        std::printf("====================================================================================================\n");
        std::printf("  Aurex v0.2 vs Intel oneDNN %d.%d.%d Head-to-Head Benchmark (Intel Arc A770)\n",
                    ver->major, ver->minor, ver->patch);
        std::printf("  Device: %s | EUs=%u | ComputeOrd=%u | CopyOrd=%u\n",
                    info.name.c_str(), info.num_eus, info.compute_ordinal, info.copy_ordinal);
        std::printf("====================================================================================================\n");

        dnnl::engine eng = dnnl::sycl_interop::make_engine(ctx.sycl_device(), ctx.sycl_context());
        dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, ctx.sycl_queue());

        DeviceArena arena(ctx, 512 * 1024 * 1024);
        DeviceArena work(ctx, 64 * 1024 * 1024);

        bench_bf16_gemm_sweep(ctx, eng, strm, arena, work);
        bench_bf16_prepacked(ctx, eng, strm, arena, work);
        bench_swiglu_vs_onednn(ctx, eng, strm, arena, work);
        bench_int8_gemm_sweep(ctx, eng, strm, arena, work);
        bench_gemv_vs_onednn(ctx, eng, strm, arena, work);
        bench_softmax_vs_onednn(ctx, eng, strm, arena, work);

        int wins = 0, ties = 0, losses = 0, total_errs = 0;
        for (const auto& r : g_results) {
            const double ratio = r.onednn_us / r.aurex_us;
            if (ratio >= 1.03) ++wins;
            else if (ratio <= 0.97) ++losses;
            else ++ties;
            total_errs += r.verify_errs;
        }
        std::printf("\n====================================================================================================\n");
        std::printf("  SCOREBOARD: %d WIN | %d TIE | %d LOSE (total=%zu cases, cross-check errors=%d)\n",
                    wins, ties, losses, g_results.size(), total_errs);
        if (losses > 0) {
            std::printf("  GAPS TO CLOSE:\n");
            for (const auto& r : g_results) {
                if (r.onednn_us / r.aurex_us <= 0.97) {
                    std::printf("    - [%s] %-26s : oneDNN %.2f us vs Aurex %.2f us (%.2fx) via %s\n",
                                r.category.c_str(), r.name.c_str(), r.onednn_us, r.aurex_us,
                                r.onednn_us / r.aurex_us, r.aurex_path.c_str());
                }
            }
        }
        std::printf("====================================================================================================\n");
        std::printf("\n=== Kernel Hardware Diagnostics (spillMemSize / localMemSize) ===\n");
        ctx.dump_kernel_diagnostics();
        return total_errs == 0 ? 0 : 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
