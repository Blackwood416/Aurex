#include "aurex/aurex.hpp"
#include "aurex/ops_fp16.hpp"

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

void fill_f16(std::vector<f16>& v, uint32_t seed, float lo = -0.35f, float hi = 0.35f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& x : v) x = static_cast<f16>(d(rng));
}

void fill_f32(std::vector<float>& v, uint32_t seed, float lo = -0.5f, float hi = 0.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& x : v) x = d(rng);
}

struct L0BatchList {
    Context& ctx;
    ze_command_list_handle_t handle = nullptr;

    explicit L0BatchList(Context& c) : ctx(c) {
        ze_command_list_desc_t desc{
            ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx.compute_ordinal(), 0};
        ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &desc, &handle),
                 "zeCommandListCreate");
    }
    ~L0BatchList() {
        if (handle) (void)zeCommandListDestroy(handle);
    }
    void close() { ze_check(zeCommandListClose(handle), "zeCommandListClose"); }
    void replay() { ctx.execute_command_list(handle, true); }
};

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
    const double m_dnn = (unit == "TFLOPS") ? (work_units / (onednn_us * 1e6))
                                            : (work_units / (onednn_us * 1e3));
    const double m_aur = (unit == "TFLOPS") ? (work_units / (aurex_us * 1e6))
                                            : (work_units / (aurex_us * 1e3));
    const double ratio = onednn_us / aurex_us;
    const char* tag = (ratio >= 1.03) ? "WIN " : (ratio <= 0.97 ? "LOSE" : "TIE ");
    std::printf("  %-26s | oneDNN %8.2f us (%6.2f %s) | Aurex %8.2f us (%6.2f %s) | %5.2fx [%s] err=%d | %s\n",
                name.c_str(), onednn_us, m_dnn, unit.c_str(),
                aurex_us, m_aur, unit.c_str(), ratio, tag, errs, aurex_path.c_str());
    g_results.push_back({cat, name, onednn_us, aurex_us, m_dnn, m_aur, unit, aurex_path, errs});
}

int verify_f16_pair(Context& ctx, const TensorView& dA, const TensorView& dB, size_t n) {
    const size_t check_n = std::min<size_t>(n, 65536);
    std::vector<f16> ha(check_n), hb(check_n);
    ctx.copy_sync(ha.data(), dA.data, check_n * sizeof(f16));
    ctx.copy_sync(hb.data(), dB.data, check_n * sizeof(f16));
    int errs = 0;
    for (size_t i = 0; i < check_n; ++i) {
        const float a = static_cast<float>(ha[i]);
        const float b = static_cast<float>(hb[i]);
        const float diff = std::abs(a - b);
        const float tol = 2.5e-2f + 2e-2f * std::max(std::abs(a), std::abs(b));
        if (!(diff <= tol) || std::isnan(a) || std::isnan(b)) ++errs;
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
        const float tol = 1e-2f + 1e-2f * std::max(std::abs(a), std::abs(b));
        if (!(std::abs(a - b) <= tol) || std::isnan(a) || std::isnan(b)) ++errs;
    }
    return errs;
}

// =========================================================================
// 1. FP16 GEMM Sweep (NN, NT, F16->F32, Epilogues)
// =========================================================================
void bench_f16_gemm_sweep(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                          DeviceArena& arena) {
    std::printf("\n=== [1] FP16 GEMM (NN / NT / F16->F32 / Epilogues vs oneDNN f16 matmul) ===\n");
    struct Case {
        const char* label;
        int M, N, K;
        int reps;
        BLayout layout;
        DType out_dt;
        EpilogueKind epi;
    };
    const Case cases[] = {
        // Core NN shapes
        {"64x4096x4096 (narrow)",    64,  4096, 4096, 10, BLayout::RowMajor,   DType::F16, EpilogueKind::None},
        {"128x32768x2560 (LMHd)",   128, 32768, 2560,  5, BLayout::RowMajor,   DType::F16, EpilogueKind::None},
        {"512x4096x4096 (NN)",      512,  4096, 4096,  6, BLayout::RowMajor,   DType::F16, EpilogueKind::None},
        {"1024x4096x4096 (NN)",    1024,  4096, 4096,  5, BLayout::RowMajor,   DType::F16, EpilogueKind::None},
        {"2048x4096x2048 (NN)",    2048,  4096, 2048,  5, BLayout::RowMajor,   DType::F16, EpilogueKind::None},
        {"4096x4096x4096 (NN XL)", 4096,  4096, 4096,  3, BLayout::RowMajor,   DType::F16, EpilogueKind::None},
        {"300x2560x1024 (oddM)",    300,  2560, 1024, 10, BLayout::RowMajor,   DType::F16, EpilogueKind::None},
        // Epilogues
        {"512x4096x4096+BiSiLU",    512,  4096, 4096,  6, BLayout::RowMajor,   DType::F16, EpilogueKind::BiasSiLU},
        {"1024x4096x4096+BiGELU",  1024,  4096, 4096,  5, BLayout::RowMajor,   DType::F16, EpilogueKind::BiasGELU},
        // Native NT (ColMajorNT: A @ B^T)
        {"512x4096x4096 (NT)",      512,  4096, 4096,  6, BLayout::ColMajorNT, DType::F16, EpilogueKind::None},
        {"1024x4096x4096 (NT)",    1024,  4096, 4096,  5, BLayout::ColMajorNT, DType::F16, EpilogueKind::None},
        {"2048x4096x2048 (NT)",    2048,  4096, 2048,  5, BLayout::ColMajorNT, DType::F16, EpilogueKind::None},
        {"4096x4096x4096 (NT XL)", 4096,  4096, 4096,  3, BLayout::ColMajorNT, DType::F16, EpilogueKind::None},
        // F16 x F16 -> F32 (Aila MoeExpertXmx)
        {"512x4096x4096 (f16->f32)",  512, 4096, 4096, 6, BLayout::RowMajor,   DType::F32, EpilogueKind::None},
        {"1024x4096x4096 (f16->f32)",1024, 4096, 4096, 5, BLayout::RowMajor,   DType::F32, EpilogueKind::None},
        {"2048x4096x2048 (NT->f32)", 2048, 4096, 2048, 5, BLayout::ColMajorNT, DType::F32, EpilogueKind::None},
    };

    for (const auto& c : cases) {
        if (!match_filter(c.label)) continue;
        arena.reset();
        const bool is_nt = (c.layout == BLayout::ColMajorNT);
        const bool out_f32 = (c.out_dt == DType::F32);
        const size_t nA = static_cast<size_t>(c.M) * c.K;
        const size_t nB = static_cast<size_t>(c.K) * c.N;
        const size_t nC = static_cast<size_t>(c.M) * c.N;

        std::vector<f16> hA(std::min<size_t>(nA, 1 << 20));
        std::vector<f16> hB(std::min<size_t>(nB, 1 << 20));
        fill_f16(hA, 11 + c.M);
        fill_f16(hB, 12 + c.N);

        auto dA = TensorView::make_2d(arena.allocate(nA * 2), c.M, c.K, DType::F16);
        auto dB = is_nt ? TensorView::make_2d(arena.allocate(nB * 2), c.N, c.K, DType::F16, BLayout::ColMajorNT)
                        : TensorView::make_2d(arena.allocate(nB * 2), c.K, c.N, DType::F16, BLayout::RowMajor);
        auto dC_aur = TensorView::make_2d(arena.allocate(nC * dtype_size(c.out_dt)), c.M, c.N, c.out_dt);
        auto dC_dnn = TensorView::make_2d(arena.allocate(nC * dtype_size(c.out_dt)), c.M, c.N, c.out_dt);
        auto dBias = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.N) * dtype_size(c.out_dt)), c.N, c.out_dt);

        for (size_t off = 0; off < nA; off += hA.size())
            ctx.copy_sync(static_cast<f16*>(dA.data) + off, hA.data(), std::min(hA.size(), nA - off) * 2);
        for (size_t off = 0; off < nB; off += hB.size())
            ctx.copy_sync(static_cast<f16*>(dB.data) + off, hB.data(), std::min(hB.size(), nB - off) * 2);
        if (c.epi != EpilogueKind::None) {
            if (out_f32) {
                std::vector<float> hBi(c.N);
                fill_f32(hBi, 13);
                ctx.copy_sync(dBias.data, hBi.data(), dBias.nbytes());
            } else {
                std::vector<f16> hBi(c.N);
                fill_f16(hBi, 13);
                ctx.copy_sync(dBias.data, hBi.data(), dBias.nbytes());
            }
        }

        using dt = dnnl::memory::data_type;
        using tag = dnnl::memory::format_tag;
        auto a_md = dnnl::memory::desc({c.M, c.K}, dt::f16, tag::ab);
        auto b_md = dnnl::memory::desc({c.K, c.N}, dt::f16, is_nt ? tag::ba : tag::ab);
        auto c_md = dnnl::memory::desc({c.M, c.N}, out_f32 ? dt::f32 : dt::f16, tag::ab);
        auto bi_md = dnnl::memory::desc({1, c.N}, out_f32 ? dt::f32 : dt::f16, tag::ab);

        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        dnnl::post_ops pops;
        if (c.epi == EpilogueKind::BiasSiLU) {
            pops.append_eltwise(dnnl::algorithm::eltwise_swish, 1.0f, 0.0f);
        } else if (c.epi == EpilogueKind::BiasGELU) {
            pops.append_eltwise(dnnl::algorithm::eltwise_gelu_tanh, 0.0f, 0.0f);
        }
        if (pops.len() > 0) attr.set_post_ops(pops);

        dnnl::matmul::primitive_desc pd =
            (c.epi != EpilogueKind::None)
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

        std::unordered_map<int, dnnl::memory> args = {
            {DNNL_ARG_SRC, a_mem}, {DNNL_ARG_WEIGHTS, b_mem},
            {DNNL_ARG_DST, c_mem}, {DNNL_ARG_SCRATCHPAD, sp_mem}};
        if (c.epi != EpilogueKind::None) args[DNNL_ARG_BIAS] = bi_mem;

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r) prim.execute(strm, args);
            strm.wait();
        }, 3, 10 * g_sample_mult) / c.reps;

        L0BatchList cl(ctx);
        std::string path;
        for (int r = 0; r < c.reps; ++r) {
            path = detail::append_gemm_f16_l0(ctx, cl.handle, dA, dB, dC_aur, c.epi,
                                              c.epi != EpilogueKind::None ? &dBias : nullptr, nullptr);
            if (r + 1 < c.reps) ze_check(zeCommandListAppendBarrier(cl.handle, nullptr, 0, nullptr), "bar");
        }
        cl.close();
        const double t_aur = median_us([&]() { cl.replay(); }, 3, 10 * g_sample_mult) / c.reps;

        const int errs = out_f32 ? verify_f32_pair(ctx, dC_aur, dC_dnn, nC)
                                 : verify_f16_pair(ctx, dC_aur, dC_dnn, nC);
        record_row("FP16_GEMM", c.label, t_dnn, t_aur, 2.0 * c.M * c.N * c.K, "TFLOPS", path, errs);
    }
}

// =========================================================================
// 2. FP16 GEMV (rows=1, 4 vs oneDNN f16 matmul ba)
// =========================================================================
void bench_f16_gemv(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                    DeviceArena& arena) {
    std::printf("\n=== [2] FP16 Decode GEMV (rows=1 & 4 vs oneDNN f16 matmul ba) ===\n");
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
        std::vector<f16> hW(std::min<size_t>(nW, 1 << 20)), hX(nX);
        fill_f16(hW, 51); fill_f16(hX, 52);

        auto dW = TensorView::make_2d(arena.allocate(nW * 2), c.N, c.K, DType::F16);
        auto dX = (c.rows == 1) ? TensorView::make_1d(arena.allocate(nX * 2), c.K, DType::F16)
                                : TensorView::make_2d(arena.allocate(nX * 2), c.rows, c.K, DType::F16);
        auto dY_aur = (c.rows == 1) ? TensorView::make_1d(arena.allocate(nY * 2), c.N, DType::F16)
                                    : TensorView::make_2d(arena.allocate(nY * 2), c.rows, c.N, DType::F16);
        auto dY_dnn = TensorView::make_2d(arena.allocate(nY * 2), c.rows, c.N, DType::F16);
        for (size_t off = 0; off < nW; off += hW.size())
            ctx.copy_sync(static_cast<f16*>(dW.data) + off, hW.data(), std::min(hW.size(), nW - off) * 2);
        ctx.copy_sync(dX.data, hX.data(), nX * 2);

        using dt = dnnl::memory::data_type;
        using tag = dnnl::memory::format_tag;
        auto x_md = dnnl::memory::desc({c.rows, c.K}, dt::f16, tag::ab);
        auto w_md = dnnl::memory::desc({c.K, c.N}, dt::f16, tag::ba);
        auto y_md = dnnl::memory::desc({c.rows, c.N}, dt::f16, tag::ab);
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
        }, 3, 10 * g_sample_mult) / c.reps;

        L0BatchList cl(ctx);
        std::string path;
        for (int r = 0; r < c.reps; ++r) {
            path = detail::append_gemv_f16_l0(ctx, cl.handle, dW, dX, dY_aur);
            if (r + 1 < c.reps) ze_check(zeCommandListAppendBarrier(cl.handle, nullptr, 0, nullptr), "bar");
        }
        cl.close();
        const double t_aur = median_us([&]() { cl.replay(); }, 3, 10 * g_sample_mult) / c.reps;

        const int errs = verify_f16_pair(ctx, dY_aur, dY_dnn, nY);
        const double bytes = static_cast<double>(nW + nX + nY) * 2.0;
        record_row("FP16_GEMV", c.label, t_dnn, t_aur, bytes, "GB/s", path, errs);
    }
}

// =========================================================================
// 3. FP16 LayerNorm (vs oneDNN layer_normalization_forward f16)
// =========================================================================
void bench_f16_layernorm(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                         DeviceArena& arena) {
    std::printf("\n=== [3] FP16 LayerNorm (vs oneDNN layer_normalization_forward f16) ===\n");
    struct Case { const char* label; int rows, cols; int reps; };
    const Case cases[] = {
        {"1024x1024 (LN)",   1024, 1024, 20},
        {"1024x4096 (LN)",   1024, 4096, 20},
        {"2048x4096 (LN)",   2048, 4096, 10},
        {"4096x2560 (LN)",   4096, 2560, 10},
    };
    const float eps = 1e-5f;
    for (const auto& c : cases) {
        if (!match_filter(c.label)) continue;
        arena.reset();
        const size_t n = static_cast<size_t>(c.rows) * c.cols;
        std::vector<f16> hx(n), hw(c.cols), hb(c.cols);
        std::vector<float> hw_f32(c.cols), hb_f32(c.cols);
        fill_f16(hx, 71 + c.cols);
        fill_f16(hw, 72 + c.cols, 0.5f, 1.5f);
        fill_f16(hb, 73 + c.cols);
        for (int i = 0; i < c.cols; ++i) {
            hw_f32[i] = static_cast<float>(hw[i]);
            hb_f32[i] = static_cast<float>(hb[i]);
        }

        auto dx = TensorView::make_2d(arena.allocate(n * 2), c.rows, c.cols, DType::F16);
        auto dw = TensorView::make_1d(arena.allocate(c.cols * 2), c.cols, DType::F16);
        auto db = TensorView::make_1d(arena.allocate(c.cols * 2), c.cols, DType::F16);
        auto dw_f32 = arena.allocate(c.cols * 4);
        auto db_f32 = arena.allocate(c.cols * 4);
        auto do_aur = TensorView::make_2d(arena.allocate(n * 2), c.rows, c.cols, DType::F16);
        auto do_dnn = TensorView::make_2d(arena.allocate(n * 2), c.rows, c.cols, DType::F16);
        ctx.copy_sync(dx.data, hx.data(), n * 2);
        ctx.copy_sync(dw.data, hw.data(), c.cols * 2);
        ctx.copy_sync(db.data, hb.data(), c.cols * 2);
        ctx.copy_sync(dw_f32, hw_f32.data(), c.cols * 4);
        ctx.copy_sync(db_f32, hb_f32.data(), c.cols * 4);

        using dt = dnnl::memory::data_type;
        using tag = dnnl::memory::format_tag;
        auto md = dnnl::memory::desc({c.rows, c.cols}, dt::f16, tag::ab);
        auto ss_md = dnnl::memory::desc({c.cols}, dt::f32, tag::a);
        dnnl::layer_normalization_forward::primitive_desc pd(
            eng, dnnl::prop_kind::forward_inference, md, md, eps,
            dnnl::normalization_flags::use_scale | dnnl::normalization_flags::use_shift);
        dnnl::layer_normalization_forward prim(pd);
        auto src_mem = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dx.data);
        auto dst_mem = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);
        auto sc_mem = dnnl::sycl_interop::make_memory(ss_md, eng, dnnl::sycl_interop::memory_kind::usm, dw_f32);
        auto sh_mem = dnnl::sycl_interop::make_memory(ss_md, eng, dnnl::sycl_interop::memory_kind::usm, db_f32);
        std::unordered_map<int, dnnl::memory> args = {
            {DNNL_ARG_SRC, src_mem}, {DNNL_ARG_DST, dst_mem},
            {DNNL_ARG_SCALE, sc_mem}, {DNNL_ARG_SHIFT, sh_mem}};

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r) prim.execute(strm, args);
            strm.wait();
        }, 3, 10 * g_sample_mult) / c.reps;

        L0BatchList cl(ctx);
        std::string path;
        for (int r = 0; r < c.reps; ++r) {
            path = detail::append_layernorm_f16_l0(ctx, cl.handle, dx, &dw, &db, do_aur, eps);
            if (r + 1 < c.reps) ze_check(zeCommandListAppendBarrier(cl.handle, nullptr, 0, nullptr), "bar");
        }
        cl.close();
        const double t_aur = median_us([&]() { cl.replay(); }, 3, 10 * g_sample_mult) / c.reps;

        const int errs = verify_f16_pair(ctx, do_aur, do_dnn, n);
        const double bytes = 2.0 * n * 2.0;
        record_row("FP16_LN", c.label, t_dnn, t_aur, bytes, "GB/s", path, errs);
    }
}

// =========================================================================
// 4. FP16 Softmax (vs oneDNN softmax_forward f16)
// =========================================================================
void bench_f16_softmax(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                       DeviceArena& arena) {
    std::printf("\n=== [4] FP16 Softmax (vs oneDNN softmax_forward f16) ===\n");
    struct Case { const char* label; int rows, cols; int reps; };
    const Case cases[] = {
        {"1024x1024 (attn)",    1024,   1024, 20},
        {"1024x4096 (wide)",    1024,   4096, 20},
        {"32x32768 (vocab)",      32,  32768, 20},
        {"16x151936 (Qwen3V)",    16, 151936, 10},
    };
    for (const auto& c : cases) {
        if (!match_filter(c.label)) continue;
        arena.reset();
        const size_t n = static_cast<size_t>(c.rows) * c.cols;
        std::vector<f16> hx(n);
        fill_f16(hx, 61 + c.cols, -1.0f, 1.0f);
        auto dx = TensorView::make_2d(arena.allocate(n * 2), c.rows, c.cols, DType::F16);
        auto do_aur = TensorView::make_2d(arena.allocate(n * 2), c.rows, c.cols, DType::F16);
        auto do_dnn = TensorView::make_2d(arena.allocate(n * 2), c.rows, c.cols, DType::F16);
        ctx.copy_sync(dx.data, hx.data(), n * 2);

        using dt = dnnl::memory::data_type;
        using tag = dnnl::memory::format_tag;
        auto md = dnnl::memory::desc({c.rows, c.cols}, dt::f16, tag::ab);
        dnnl::softmax_forward::primitive_desc pd(
            eng, dnnl::prop_kind::forward_inference, dnnl::algorithm::softmax_accurate, md, md, 1);
        dnnl::softmax_forward prim(pd);
        auto src_mem = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dx.data);
        auto dst_mem = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r) prim.execute(strm, {{DNNL_ARG_SRC, src_mem}, {DNNL_ARG_DST, dst_mem}});
            strm.wait();
        }, 3, 10 * g_sample_mult) / c.reps;

        L0BatchList cl(ctx);
        std::string path;
        for (int r = 0; r < c.reps; ++r) {
            path = detail::append_softmax_f16_l0(ctx, cl.handle, dx, do_aur);
            if (r + 1 < c.reps) ze_check(zeCommandListAppendBarrier(cl.handle, nullptr, 0, nullptr), "bar");
        }
        cl.close();
        const double t_aur = median_us([&]() { cl.replay(); }, 3, 10 * g_sample_mult) / c.reps;

        const int errs = verify_f16_pair(ctx, do_aur, do_dnn, n);
        const double bytes = 2.0 * n * 2.0;
        record_row("FP16_SM", c.label, t_dnn, t_aur, bytes, "GB/s", path, errs);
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
        std::printf("  Aurex FP16 Line vs Intel oneDNN %d.%d.%d Head-to-Head Benchmark (Intel Arc A770)\n",
                    ver->major, ver->minor, ver->patch);
        std::printf("  Device: %s | EUs=%u | ComputeOrd=%u | CopyOrd=%u\n",
                    info.name.c_str(), info.num_eus, info.compute_ordinal, info.copy_ordinal);
        std::printf("====================================================================================================\n");

        dnnl::engine eng = dnnl::sycl_interop::make_engine(ctx.sycl_device(), ctx.sycl_context());
        dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, ctx.sycl_queue());

        DeviceArena arena(ctx, 512 * 1024 * 1024);

        bench_f16_gemm_sweep(ctx, eng, strm, arena);
        bench_f16_gemv(ctx, eng, strm, arena);
        bench_f16_layernorm(ctx, eng, strm, arena);
        bench_f16_softmax(ctx, eng, strm, arena);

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
            std::printf("  GAPS:\n");
            for (const auto& r : g_results) {
                if (r.onednn_us / r.aurex_us <= 0.97) {
                    std::printf("    - [%s] %-26s : oneDNN %.2f us vs Aurex %.2f us (%.2fx) via %s\n",
                                r.category.c_str(), r.name.c_str(), r.onednn_us, r.aurex_us,
                                r.onednn_us / r.aurex_us, r.aurex_path.c_str());
                }
            }
        }
        std::printf("====================================================================================================\n");
        std::printf("\n=== Kernel Hardware Diagnostics (spillMemSize / privateMemSize / localMemSize) ===\n");
        ctx.dump_kernel_diagnostics();
        return total_errs == 0 ? 0 : 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
