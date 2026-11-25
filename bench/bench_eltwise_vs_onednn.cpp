#include "aurex/aurex.hpp"
#include "aurex/ops_eltwise_ext.hpp"
#include "internal/kernel_registry.hpp"

#include <dnnl.hpp>
#include <dnnl_sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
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

void fill_bf16(std::vector<bf16>& v, uint32_t seed, float lo = -1.5f, float hi = 1.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& x : v) x = bf16(d(rng));
}

void fill_f32(std::vector<float>& v, uint32_t seed, float lo = -1.5f, float hi = 1.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& x : v) x = d(rng);
}

struct RowSummary {
    std::string category;
    std::string name;
    double onednn_us;
    double aurex_us;
    double gbs_onednn;
    double gbs_aurex;
    std::string aurex_path;
    int verify_errs;
};

std::vector<RowSummary> g_results;

void record_row(const std::string& cat, const std::string& name,
                double onednn_us, double aurex_us,
                double bytes, const std::string& aurex_path, int errs) {
    const double gbs_dnn = bytes / (onednn_us * 1e3);
    const double gbs_aur = bytes / (aurex_us * 1e3);
    const double ratio = onednn_us / aurex_us;
    const char* tag = (ratio >= 1.03) ? "WIN " : (ratio <= 0.97 ? "LOSE" : "TIE ");
    std::printf("  %-28s | oneDNN %7.2f us (%6.1f GB/s) | Aurex %7.2f us (%6.1f GB/s) | %5.2fx [%s] err=%d | %s\n",
                name.c_str(), onednn_us, gbs_dnn, aurex_us, gbs_aur,
                ratio, tag, errs, aurex_path.c_str());
    g_results.push_back({cat, name, onednn_us, aurex_us, gbs_dnn, gbs_aur, aurex_path, errs});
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
        const float tol = 3e-2f + 2.5e-2f * std::max(std::abs(a), std::abs(b));
        if (!(std::abs(a - b) <= tol) || std::isnan(a) || std::isnan(b)) ++errs;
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
        const float tol = 5e-4f + 5e-4f * std::max(std::abs(a), std::abs(b));
        if (!(std::abs(a - b) <= tol) || std::isnan(a) || std::isnan(b)) ++errs;
    }
    return errs;
}

// Helper: build a closed L0 Regular Command List with `reps` launches and benchmark steady-state replay.
template <typename AppendFn>
double bench_l0_batched(Context& ctx, int reps, AppendFn&& append_fn, std::string& out_label) {
    ze_command_list_desc_t cl_desc{
        ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx.compute_ordinal(), 0};
    ze_command_list_handle_t cl = nullptr;
    ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cl_desc, &cl),
             "zeCommandListCreate(bench)");
    for (int r = 0; r < reps; ++r) {
        std::string lbl = append_fn(cl);
        if (r == 0) out_label = lbl;
        if (r + 1 < reps) {
            ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "barrier");
        }
    }
    ze_check(zeCommandListClose(cl), "zeCommandListClose(bench)");
    const double us = median_us([&]() { ctx.execute_command_list(cl, true); }, 3, 15) / reps;
    ze_check(zeCommandListDestroy(cl), "zeCommandListDestroy(bench)");
    return us;
}

// =========================================================================
// 1. Standalone Eltwise (Unary) vs oneDNN eltwise_forward (BF16 & F32)
// =========================================================================
void bench_eltwise_unary(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                         DeviceArena& arena) {
    std::printf("\n=== [1] Standalone Eltwise (Unary) vs oneDNN eltwise_forward (2048x4096 = 8.39M elems) ===\n");
    constexpr int rows = 2048, cols = 4096;
    constexpr size_t n = static_cast<size_t>(rows) * cols;
    constexpr int reps = 20;

    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;
    using alg = dnnl::algorithm;

    struct UnaryCase {
        const char* name;
        alg dnn_alg;
        float alpha;
        float lo, hi;
        std::function<std::string(ze_command_list_handle_t, const TensorView&, const TensorView&)> aur_bf16;
        std::function<std::string(ze_command_list_handle_t, const TensorView&, const TensorView&)> aur_f32;
    };

    const std::vector<UnaryCase> cases = {
        {"ReLU", alg::eltwise_relu, 0.0f, -2.0f, 2.0f,
         [&](auto cl, auto& x, auto& o) { return detail::append_relu_bf16_l0(ctx, cl, x, o); },
         [&](auto cl, auto& x, auto& o) { return detail::append_relu_f32_l0(ctx, cl, x, o); }},
        {"GELU_tanh", alg::eltwise_gelu_tanh, 0.0f, -2.5f, 2.5f,
         [&](auto cl, auto& x, auto& o) { return detail::append_gelu_bf16_l0(ctx, cl, x, o); },
         [&](auto cl, auto& x, auto& o) { return detail::append_gelu_f32_l0(ctx, cl, x, o); }},
        {"GELU_erf", alg::eltwise_gelu_erf, 0.0f, -2.5f, 2.5f,
         [&](auto cl, auto& x, auto& o) { return detail::append_gelu_erf_bf16_l0(ctx, cl, x, o); },
         [&](auto cl, auto& x, auto& o) { return detail::append_gelu_erf_f32_l0(ctx, cl, x, o); }},
        {"Sigmoid", alg::eltwise_logistic, 0.0f, -3.0f, 3.0f,
         [&](auto cl, auto& x, auto& o) { return detail::append_sigmoid_bf16_l0(ctx, cl, x, o); },
         [&](auto cl, auto& x, auto& o) { return detail::append_sigmoid_f32_l0(ctx, cl, x, o); }},
        {"Tanh", alg::eltwise_tanh, 0.0f, -2.5f, 2.5f,
         [&](auto cl, auto& x, auto& o) { return detail::append_tanh_bf16_l0(ctx, cl, x, o); },
         [&](auto cl, auto& x, auto& o) { return detail::append_tanh_f32_l0(ctx, cl, x, o); }},
        {"SiLU", alg::eltwise_swish, 1.0f, -2.5f, 2.5f,
         [&](auto cl, auto& x, auto& o) { return detail::append_silu_bf16_l0(ctx, cl, x, o); },
         [&](auto cl, auto& x, auto& o) { return detail::append_silu_f32_l0(ctx, cl, x, o); }},
        {"Exp", alg::eltwise_exp, 0.0f, -2.0f, 2.0f,
         [&](auto cl, auto& x, auto& o) { return detail::append_exp_bf16_l0(ctx, cl, x, o); },
         [&](auto cl, auto& x, auto& o) { return detail::append_exp_f32_l0(ctx, cl, x, o); }},
        {"Sqrt", alg::eltwise_sqrt, 0.0f, 0.1f, 8.0f,
         [&](auto cl, auto& x, auto& o) { return detail::append_sqrt_bf16_l0(ctx, cl, x, o); },
         [&](auto cl, auto& x, auto& o) { return detail::append_sqrt_f32_l0(ctx, cl, x, o); }},
    };

    for (bool is_bf16 : {true, false}) {
        const DType a_dt = is_bf16 ? DType::BF16 : DType::F32;
        const dt d_dt = is_bf16 ? dt::bf16 : dt::f32;
        const size_t elem_sz = is_bf16 ? 2 : 4;
        const double bytes = 2.0 * static_cast<double>(n) * static_cast<double>(elem_sz);

        for (const auto& c : cases) {
            arena.reset();
            auto dx = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);
            auto do_aur = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);
            auto do_dnn = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);

            if (is_bf16) {
                std::vector<bf16> hx(std::min<size_t>(n, 1 << 20));
                fill_bf16(hx, 101, c.lo, c.hi);
                for (size_t off = 0; off < n; off += hx.size()) {
                    const size_t ch = std::min(hx.size(), n - off);
                    ctx.copy_sync(static_cast<bf16*>(dx.data) + off, hx.data(), ch * 2);
                }
            } else {
                std::vector<float> hx(std::min<size_t>(n, 1 << 20));
                fill_f32(hx, 102, c.lo, c.hi);
                for (size_t off = 0; off < n; off += hx.size()) {
                    const size_t ch = std::min(hx.size(), n - off);
                    ctx.copy_sync(static_cast<float*>(dx.data) + off, hx.data(), ch * 4);
                }
            }

            auto md = dnnl::memory::desc({rows, cols}, d_dt, tag::ab);
            dnnl::eltwise_forward::primitive_desc pd(
                eng, dnnl::prop_kind::forward_inference, c.dnn_alg, md, md, c.alpha, 0.0f);
            dnnl::eltwise_forward prim(pd);
            auto src_mem = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dx.data);
            auto dst_mem = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);

            const double t_dnn = median_us([&]() {
                for (int r = 0; r < reps; ++r) {
                    prim.execute(strm, {{DNNL_ARG_SRC, src_mem}, {DNNL_ARG_DST, dst_mem}});
                }
                strm.wait();
            }, 3, 15) / reps;

            std::string label;
            const double t_aur = bench_l0_batched(ctx, reps, [&](ze_command_list_handle_t cl) {
                return is_bf16 ? c.aur_bf16(cl, dx, do_aur) : c.aur_f32(cl, dx, do_aur);
            }, label);

            const int errs = is_bf16 ? verify_bf16_pair(ctx, do_aur, do_dnn, n)
                                     : verify_f32_pair(ctx, do_aur, do_dnn, n);
            const std::string row_name = std::string(c.name) + (is_bf16 ? " (bf16)" : " (f32)");
            record_row("ELTWISE", row_name, t_dnn, t_aur, bytes, label, errs);
        }
    }
}

// =========================================================================
// 2. Standalone Binary vs oneDNN binary (Sub/Div/Max/Min, BF16 & F32, Elem & 1D Bcast)
// =========================================================================
void bench_binary_ops(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                      DeviceArena& arena) {
    std::printf("\n=== [2] Standalone Binary vs oneDNN binary (2048x4096 Same-Shape & 1D Broadcast) ===\n");
    constexpr int rows = 2048, cols = 4096;
    constexpr size_t n = static_cast<size_t>(rows) * cols;
    constexpr int reps = 20;

    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;
    using alg = dnnl::algorithm;

    struct BinCase {
        const char* name;
        alg dnn_alg;
        bool bcast_1d;
        float lo, hi;
        std::function<std::string(ze_command_list_handle_t, const TensorView&, const TensorView&, const TensorView&)> aur_bf16;
        std::function<std::string(ze_command_list_handle_t, const TensorView&, const TensorView&, const TensorView&)> aur_f32;
    };

    const std::vector<BinCase> cases = {
        {"Sub", alg::binary_sub, false, -2.0f, 2.0f,
         [&](auto cl, auto& a, auto& b, auto& o) { return detail::append_sub_bf16_l0(ctx, cl, a, b, o); },
         [&](auto cl, auto& a, auto& b, auto& o) { return detail::append_sub_f32_l0(ctx, cl, a, b, o); }},
        {"Div", alg::binary_div, false, 0.5f, 3.0f,
         [&](auto cl, auto& a, auto& b, auto& o) { return detail::append_div_bf16_l0(ctx, cl, a, b, o); },
         [&](auto cl, auto& a, auto& b, auto& o) { return detail::append_div_f32_l0(ctx, cl, a, b, o); }},
        {"Max", alg::binary_max, false, -2.0f, 2.0f,
         [&](auto cl, auto& a, auto& b, auto& o) { return detail::append_max_bf16_l0(ctx, cl, a, b, o); },
         [&](auto cl, auto& a, auto& b, auto& o) { return detail::append_max_f32_l0(ctx, cl, a, b, o); }},
        {"Min", alg::binary_min, false, -2.0f, 2.0f,
         [&](auto cl, auto& a, auto& b, auto& o) { return detail::append_min_bf16_l0(ctx, cl, a, b, o); },
         [&](auto cl, auto& a, auto& b, auto& o) { return detail::append_min_f32_l0(ctx, cl, a, b, o); }},
        {"Sub_1Dbcast", alg::binary_sub, true, -2.0f, 2.0f,
         [&](auto cl, auto& a, auto& b, auto& o) { return detail::append_sub_bf16_l0(ctx, cl, a, b, o); },
         [&](auto cl, auto& a, auto& b, auto& o) { return detail::append_sub_f32_l0(ctx, cl, a, b, o); }},
        {"Div_1Dbcast", alg::binary_div, true, 0.5f, 3.0f,
         [&](auto cl, auto& a, auto& b, auto& o) { return detail::append_div_bf16_l0(ctx, cl, a, b, o); },
         [&](auto cl, auto& a, auto& b, auto& o) { return detail::append_div_f32_l0(ctx, cl, a, b, o); }},
    };

    for (bool is_bf16 : {true, false}) {
        const DType a_dt = is_bf16 ? DType::BF16 : DType::F32;
        const dt d_dt = is_bf16 ? dt::bf16 : dt::f32;
        const size_t elem_sz = is_bf16 ? 2 : 4;

        for (const auto& c : cases) {
            arena.reset();
            const size_t nb = c.bcast_1d ? static_cast<size_t>(cols) : n;
            auto da = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);
            auto db = c.bcast_1d ? TensorView::make_1d(arena.allocate(nb * elem_sz), cols, a_dt)
                                 : TensorView::make_2d(arena.allocate(nb * elem_sz), rows, cols, a_dt);
            auto do_aur = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);
            auto do_dnn = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);

            if (is_bf16) {
                std::vector<bf16> ha(std::min<size_t>(n, 1 << 20)), hb(std::min<size_t>(nb, 1 << 20));
                fill_bf16(ha, 201, c.lo, c.hi);
                fill_bf16(hb, 202, c.lo, c.hi);
                for (size_t off = 0; off < n; off += ha.size())
                    ctx.copy_sync(static_cast<bf16*>(da.data) + off, ha.data(), std::min(ha.size(), n - off) * 2);
                for (size_t off = 0; off < nb; off += hb.size())
                    ctx.copy_sync(static_cast<bf16*>(db.data) + off, hb.data(), std::min(hb.size(), nb - off) * 2);
            } else {
                std::vector<float> ha(std::min<size_t>(n, 1 << 20)), hb(std::min<size_t>(nb, 1 << 20));
                fill_f32(ha, 203, c.lo, c.hi);
                fill_f32(hb, 204, c.lo, c.hi);
                for (size_t off = 0; off < n; off += ha.size())
                    ctx.copy_sync(static_cast<float*>(da.data) + off, ha.data(), std::min(ha.size(), n - off) * 4);
                for (size_t off = 0; off < nb; off += hb.size())
                    ctx.copy_sync(static_cast<float*>(db.data) + off, hb.data(), std::min(hb.size(), nb - off) * 4);
            }

            auto md_a = dnnl::memory::desc({rows, cols}, d_dt, tag::ab);
            auto md_b = c.bcast_1d ? dnnl::memory::desc({1, cols}, d_dt, tag::ab) : md_a;
            dnnl::binary::primitive_desc pd(eng, c.dnn_alg, md_a, md_b, md_a);
            dnnl::binary prim(pd);
            auto m_a = dnnl::sycl_interop::make_memory(md_a, eng, dnnl::sycl_interop::memory_kind::usm, da.data);
            auto m_b = dnnl::sycl_interop::make_memory(md_b, eng, dnnl::sycl_interop::memory_kind::usm, db.data);
            auto m_o = dnnl::sycl_interop::make_memory(md_a, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);

            const double t_dnn = median_us([&]() {
                for (int r = 0; r < reps; ++r) {
                    prim.execute(strm, {{DNNL_ARG_SRC_0, m_a}, {DNNL_ARG_SRC_1, m_b}, {DNNL_ARG_DST, m_o}});
                }
                strm.wait();
            }, 3, 15) / reps;

            std::string label;
            const double t_aur = bench_l0_batched(ctx, reps, [&](ze_command_list_handle_t cl) {
                return is_bf16 ? c.aur_bf16(cl, da, db, do_aur) : c.aur_f32(cl, da, db, do_aur);
            }, label);

            const int errs = is_bf16 ? verify_bf16_pair(ctx, do_aur, do_dnn, n)
                                     : verify_f32_pair(ctx, do_aur, do_dnn, n);
            const double bytes = static_cast<double>(n + nb + n) * static_cast<double>(elem_sz);
            const std::string row_name = std::string(c.name) + (is_bf16 ? " (bf16)" : " (f32)");
            record_row("BINARY", row_name, t_dnn, t_aur, bytes, label, errs);
        }
    }
}

// =========================================================================
// 3. Tier-3 Fused DAGs vs oneDNN Multi-Step Unfused Execution
// =========================================================================
void bench_tier3_fused_dags(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                            DeviceArena& arena) {
    std::printf("\n=== [3] Tier-3 Fused DAGs vs oneDNN Multi-Step Execution (2048x4096) ===\n");
    constexpr int rows = 2048, cols = 4096;
    constexpr size_t n = static_cast<size_t>(rows) * cols;
    constexpr int reps = 15;
    constexpr float eps = 1e-5f;

    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;
    using alg = dnnl::algorithm;
    auto& compiler = ctx.tier3_compiler();

    for (bool is_bf16 : {true, false}) {
        const DType a_dt = is_bf16 ? DType::BF16 : DType::F32;
        const dt d_dt = is_bf16 ? dt::bf16 : dt::f32;
        const size_t elem_sz = is_bf16 ? 2 : 4;
        const char* dt_tag = is_bf16 ? "bf16" : "f32";

        // --- DAG 1: ResidualAdd + LayerNorm (with F32 gamma/beta) ---
        {
            arena.reset();
            auto dx = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);
            auto dr = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);
            auto dtmp = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);
            auto dw = TensorView::make_1d(arena.allocate(cols * 4), cols, DType::F32);
            auto db = TensorView::make_1d(arena.allocate(cols * 4), cols, DType::F32);
            auto do_aur = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);
            auto do_dnn = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);

            if (is_bf16) {
                std::vector<bf16> hx(std::min<size_t>(n, 1 << 20)), hr(std::min<size_t>(n, 1 << 20));
                fill_bf16(hx, 301, -1.0f, 1.0f); fill_bf16(hr, 302, -1.0f, 1.0f);
                for (size_t off = 0; off < n; off += hx.size()) {
                    const size_t ch = std::min(hx.size(), n - off);
                    ctx.copy_sync(static_cast<bf16*>(dx.data) + off, hx.data(), ch * 2);
                    ctx.copy_sync(static_cast<bf16*>(dr.data) + off, hr.data(), ch * 2);
                }
            } else {
                std::vector<float> hx(std::min<size_t>(n, 1 << 20)), hr(std::min<size_t>(n, 1 << 20));
                fill_f32(hx, 303, -1.0f, 1.0f); fill_f32(hr, 304, -1.0f, 1.0f);
                for (size_t off = 0; off < n; off += hx.size()) {
                    const size_t ch = std::min(hx.size(), n - off);
                    ctx.copy_sync(static_cast<float*>(dx.data) + off, hx.data(), ch * 4);
                    ctx.copy_sync(static_cast<float*>(dr.data) + off, hr.data(), ch * 4);
                }
            }
            std::vector<float> hw(cols), hb(cols);
            fill_f32(hw, 305, 0.5f, 1.5f);
            fill_f32(hb, 306, -0.3f, 0.3f);
            ctx.copy_sync(dw.data, hw.data(), cols * 4);
            ctx.copy_sync(db.data, hb.data(), cols * 4);

            // oneDNN 2-step: binary_add(x, r -> tmp) + layer_normalization(tmp, w, b -> dst)
            auto md = dnnl::memory::desc({rows, cols}, d_dt, tag::ab);
            auto w_md = dnnl::memory::desc({cols}, dt::f32, tag::a);
            dnnl::binary::primitive_desc add_pd(eng, alg::binary_add, md, md, md);
            dnnl::binary add_prim(add_pd);
            dnnl::layer_normalization_forward::primitive_desc ln_pd(
                eng, dnnl::prop_kind::forward_inference, md, md, dt::f32, eps,
                dnnl::normalization_flags::use_scale | dnnl::normalization_flags::use_shift);
            dnnl::layer_normalization_forward ln_prim(ln_pd);

            auto mx = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dx.data);
            auto mr = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dr.data);
            auto mtmp = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dtmp.data);
            auto mw = dnnl::sycl_interop::make_memory(w_md, eng, dnnl::sycl_interop::memory_kind::usm, dw.data);
            auto mb = dnnl::sycl_interop::make_memory(w_md, eng, dnnl::sycl_interop::memory_kind::usm, db.data);
            auto mo = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);

            const double t_dnn = median_us([&]() {
                for (int r = 0; r < reps; ++r) {
                    add_prim.execute(strm, {{DNNL_ARG_SRC_0, mx}, {DNNL_ARG_SRC_1, mr}, {DNNL_ARG_DST, mtmp}});
                    ln_prim.execute(strm, {{DNNL_ARG_SRC, mtmp}, {DNNL_ARG_SCALE, mw},
                                           {DNNL_ARG_SHIFT, mb}, {DNNL_ARG_DST, mo}});
                }
                strm.wait();
            }, 3, 12) / reps;

            // Aurex Tier-3 single fused kernel (Add + LayerNorm)
            Tier3ClusterSpec spec;
            spec.rows = rows;
            spec.cols = cols;
            spec.has_row_reduction = true;
            spec.reduction_kind = Tier3OpKind::LayerNorm;
            spec.values = {
                {a_dt,       true,  false, false}, // 0: x
                {a_dt,       true,  false, false}, // 1: r
                {a_dt,       false, false, false}, // 2: sum
                {DType::F32, true,  false, true},  // 3: w
                {DType::F32, true,  false, true},  // 4: b
                {a_dt,       false, true,  false}, // 5: out
            };
            spec.nodes = {
                {Tier3OpKind::Add,       0, 1, 2, 0.0f, 0.0f, -1},
                {Tier3OpKind::LayerNorm, 2, 3, 5, eps,  0.0f,  4},
            };
            const auto& compiled = compiler.compile_or_load(spec);
            std::string label;
            const double t_aur = bench_l0_batched(ctx, reps, [&](ze_command_list_handle_t cl) {
                compiler.append_to_command_list(cl, compiled, {dx.data, dr.data, dw.data, db.data},
                                                {do_aur.data}, rows, cols);
                return "tier3_add_ln_" + std::string(dt_tag);
            }, label);

            const int errs = is_bf16 ? verify_bf16_pair(ctx, do_aur, do_dnn, n)
                                     : verify_f32_pair(ctx, do_aur, do_dnn, n);
            // Effective external DRAM traffic of fused op: read x, r, w, b; write out
            const double bytes = static_cast<double>(3 * n * elem_sz + 2 * cols * 4);
            record_row("TIER3_DAG", std::string("Add+LayerNorm (") + dt_tag + ")",
                       t_dnn, t_aur, bytes, label, errs);
        }

        // --- DAG 2: BiasAdd + GELU_tanh + Mul (Pointwise 3-op fused vs oneDNN 3-step) ---
        {
            arena.reset();
            auto dx = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);
            auto db = TensorView::make_1d(arena.allocate(cols * elem_sz), cols, a_dt);
            auto dg = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);
            auto dt1 = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);
            auto dt2 = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);
            auto do_aur = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);
            auto do_dnn = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);

            if (is_bf16) {
                std::vector<bf16> hx(std::min<size_t>(n, 1 << 20)), hg(std::min<size_t>(n, 1 << 20)), hb(cols);
                fill_bf16(hx, 401, -1.5f, 1.5f); fill_bf16(hg, 402, -1.5f, 1.5f); fill_bf16(hb, 403, -0.5f, 0.5f);
                for (size_t off = 0; off < n; off += hx.size()) {
                    const size_t ch = std::min(hx.size(), n - off);
                    ctx.copy_sync(static_cast<bf16*>(dx.data) + off, hx.data(), ch * 2);
                    ctx.copy_sync(static_cast<bf16*>(dg.data) + off, hg.data(), ch * 2);
                }
                ctx.copy_sync(db.data, hb.data(), cols * 2);
            } else {
                std::vector<float> hx(std::min<size_t>(n, 1 << 20)), hg(std::min<size_t>(n, 1 << 20)), hb(cols);
                fill_f32(hx, 404, -1.5f, 1.5f); fill_f32(hg, 405, -1.5f, 1.5f); fill_f32(hb, 406, -0.5f, 0.5f);
                for (size_t off = 0; off < n; off += hx.size()) {
                    const size_t ch = std::min(hx.size(), n - off);
                    ctx.copy_sync(static_cast<float*>(dx.data) + off, hx.data(), ch * 4);
                    ctx.copy_sync(static_cast<float*>(dg.data) + off, hg.data(), ch * 4);
                }
                ctx.copy_sync(db.data, hb.data(), cols * 4);
            }

            // oneDNN 3-step: binary_add(x, bias) -> eltwise_gelu_tanh -> binary_mul(gate)
            auto md = dnnl::memory::desc({rows, cols}, d_dt, tag::ab);
            auto b_md = dnnl::memory::desc({1, cols}, d_dt, tag::ab);
            dnnl::binary badd_prim(dnnl::binary::primitive_desc(eng, alg::binary_add, md, b_md, md));
            dnnl::eltwise_forward gelu_prim(dnnl::eltwise_forward::primitive_desc(
                eng, dnnl::prop_kind::forward_inference, alg::eltwise_gelu_tanh, md, md));
            dnnl::binary mul_prim(dnnl::binary::primitive_desc(eng, alg::binary_mul, md, md, md));

            auto mx = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dx.data);
            auto mb = dnnl::sycl_interop::make_memory(b_md, eng, dnnl::sycl_interop::memory_kind::usm, db.data);
            auto mg = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dg.data);
            auto mt1 = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dt1.data);
            auto mt2 = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dt2.data);
            auto mo = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);

            const double t_dnn = median_us([&]() {
                for (int r = 0; r < reps; ++r) {
                    badd_prim.execute(strm, {{DNNL_ARG_SRC_0, mx}, {DNNL_ARG_SRC_1, mb}, {DNNL_ARG_DST, mt1}});
                    gelu_prim.execute(strm, {{DNNL_ARG_SRC, mt1}, {DNNL_ARG_DST, mt2}});
                    mul_prim.execute(strm, {{DNNL_ARG_SRC_0, mt2}, {DNNL_ARG_SRC_1, mg}, {DNNL_ARG_DST, mo}});
                }
                strm.wait();
            }, 3, 12) / reps;

            // Aurex Tier-3 single fused kernel
            Tier3ClusterSpec spec;
            spec.rows = rows;
            spec.cols = cols;
            spec.has_row_reduction = false;
            spec.values = {
                {a_dt, true,  false, false}, // 0: x
                {a_dt, true,  false, true},  // 1: bias (1D)
                {a_dt, true,  false, false}, // 2: gate
                {a_dt, false, false, false}, // 3: x+bias
                {a_dt, false, false, false}, // 4: gelu
                {a_dt, false, true,  false}, // 5: out
            };
            spec.nodes = {
                {Tier3OpKind::BiasAdd, 0,  1, 3, 0.0f, 0.0f, -1},
                {Tier3OpKind::GELU,    3, -1, 4, 0.0f, 0.0f, -1},
                {Tier3OpKind::Mul,     4,  2, 5, 0.0f, 0.0f, -1},
            };
            const auto& compiled = compiler.compile_or_load(spec);
            std::string label;
            const double t_aur = bench_l0_batched(ctx, reps, [&](ze_command_list_handle_t cl) {
                compiler.append_to_command_list(cl, compiled, {dx.data, db.data, dg.data},
                                                {do_aur.data}, rows, cols);
                return "tier3_bias_gelu_mul_" + std::string(dt_tag);
            }, label);

            const int errs = is_bf16 ? verify_bf16_pair(ctx, do_aur, do_dnn, n)
                                     : verify_f32_pair(ctx, do_aur, do_dnn, n);
            const double bytes = static_cast<double>(3 * n + cols) * static_cast<double>(elem_sz);
            record_row("TIER3_DAG", std::string("Bias+GELU+Mul (") + dt_tag + ")",
                       t_dnn, t_aur, bytes, label, errs);
        }

        // --- DAG 3: Add + GELU_erf + LayerNorm (3-op fused vs oneDNN 3-step) ---
        {
            arena.reset();
            auto dx = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);
            auto dr = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);
            auto dt1 = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);
            auto dt2 = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);
            auto dw = TensorView::make_1d(arena.allocate(cols * 4), cols, DType::F32);
            auto db = TensorView::make_1d(arena.allocate(cols * 4), cols, DType::F32);
            auto do_aur = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);
            auto do_dnn = TensorView::make_2d(arena.allocate(n * elem_sz), rows, cols, a_dt);

            if (is_bf16) {
                std::vector<bf16> hx(std::min<size_t>(n, 1 << 20)), hr(std::min<size_t>(n, 1 << 20));
                fill_bf16(hx, 501, -1.0f, 1.0f); fill_bf16(hr, 502, -1.0f, 1.0f);
                for (size_t off = 0; off < n; off += hx.size()) {
                    const size_t ch = std::min(hx.size(), n - off);
                    ctx.copy_sync(static_cast<bf16*>(dx.data) + off, hx.data(), ch * 2);
                    ctx.copy_sync(static_cast<bf16*>(dr.data) + off, hr.data(), ch * 2);
                }
            } else {
                std::vector<float> hx(std::min<size_t>(n, 1 << 20)), hr(std::min<size_t>(n, 1 << 20));
                fill_f32(hx, 503, -1.0f, 1.0f); fill_f32(hr, 504, -1.0f, 1.0f);
                for (size_t off = 0; off < n; off += hx.size()) {
                    const size_t ch = std::min(hx.size(), n - off);
                    ctx.copy_sync(static_cast<float*>(dx.data) + off, hx.data(), ch * 4);
                    ctx.copy_sync(static_cast<float*>(dr.data) + off, hr.data(), ch * 4);
                }
            }
            std::vector<float> hw(cols), hb(cols);
            fill_f32(hw, 505, 0.5f, 1.5f);
            fill_f32(hb, 506, -0.3f, 0.3f);
            ctx.copy_sync(dw.data, hw.data(), cols * 4);
            ctx.copy_sync(db.data, hb.data(), cols * 4);

            auto md = dnnl::memory::desc({rows, cols}, d_dt, tag::ab);
            auto w_md = dnnl::memory::desc({cols}, dt::f32, tag::a);
            dnnl::binary add_prim(dnnl::binary::primitive_desc(eng, alg::binary_add, md, md, md));
            dnnl::eltwise_forward gelu_prim(dnnl::eltwise_forward::primitive_desc(
                eng, dnnl::prop_kind::forward_inference, alg::eltwise_gelu_erf, md, md));
            dnnl::layer_normalization_forward ln_prim(dnnl::layer_normalization_forward::primitive_desc(
                eng, dnnl::prop_kind::forward_inference, md, md, dt::f32, eps,
                dnnl::normalization_flags::use_scale | dnnl::normalization_flags::use_shift));

            auto mx = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dx.data);
            auto mr = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dr.data);
            auto mt1 = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dt1.data);
            auto mt2 = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dt2.data);
            auto mw = dnnl::sycl_interop::make_memory(w_md, eng, dnnl::sycl_interop::memory_kind::usm, dw.data);
            auto mb = dnnl::sycl_interop::make_memory(w_md, eng, dnnl::sycl_interop::memory_kind::usm, db.data);
            auto mo = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);

            const double t_dnn = median_us([&]() {
                for (int r = 0; r < reps; ++r) {
                    add_prim.execute(strm, {{DNNL_ARG_SRC_0, mx}, {DNNL_ARG_SRC_1, mr}, {DNNL_ARG_DST, mt1}});
                    gelu_prim.execute(strm, {{DNNL_ARG_SRC, mt1}, {DNNL_ARG_DST, mt2}});
                    ln_prim.execute(strm, {{DNNL_ARG_SRC, mt2}, {DNNL_ARG_SCALE, mw},
                                           {DNNL_ARG_SHIFT, mb}, {DNNL_ARG_DST, mo}});
                }
                strm.wait();
            }, 3, 12) / reps;

            Tier3ClusterSpec spec;
            spec.rows = rows;
            spec.cols = cols;
            spec.has_row_reduction = true;
            spec.reduction_kind = Tier3OpKind::LayerNorm;
            spec.values = {
                {a_dt,       true,  false, false}, // 0: x
                {a_dt,       true,  false, false}, // 1: r
                {a_dt,       false, false, false}, // 2: sum
                {a_dt,       false, false, false}, // 3: gelu_erf
                {DType::F32, true,  false, true},  // 4: w
                {DType::F32, true,  false, true},  // 5: b
                {a_dt,       false, true,  false}, // 6: out
            };
            spec.nodes = {
                {Tier3OpKind::Add,       0,  1, 2, 0.0f, 0.0f, -1},
                {Tier3OpKind::GeluErf,   2, -1, 3, 0.0f, 0.0f, -1},
                {Tier3OpKind::LayerNorm, 3,  4, 6, eps,  0.0f,  5},
            };
            const auto& compiled = compiler.compile_or_load(spec);
            std::string label;
            const double t_aur = bench_l0_batched(ctx, reps, [&](ze_command_list_handle_t cl) {
                compiler.append_to_command_list(cl, compiled, {dx.data, dr.data, dw.data, db.data},
                                                {do_aur.data}, rows, cols);
                return "tier3_add_geluerf_ln_" + std::string(dt_tag);
            }, label);

            const int errs = is_bf16 ? verify_bf16_pair(ctx, do_aur, do_dnn, n)
                                     : verify_f32_pair(ctx, do_aur, do_dnn, n);
            const double bytes = static_cast<double>(3 * n * elem_sz + 2 * cols * 4);
            record_row("TIER3_DAG", std::string("Add+GeluErf+LN (") + dt_tag + ")",
                       t_dnn, t_aur, bytes, label, errs);
        }
    }
}

} // namespace

int main() {
    try {
        Context ctx;
        const auto& info = ctx.device_info();
        const auto* ver = dnnl_version();
        std::printf("========================================================================================================\n");
        std::printf("  Aurex Eltwise/Binary & Tier-3 Fusion vs Intel oneDNN %d.%d.%d (Intel Arc A770)\n",
                    ver->major, ver->minor, ver->patch);
        std::printf("  Device: %s | EUs=%u | ComputeOrd=%u | CopyOrd=%u\n",
                    info.name.c_str(), info.num_eus, info.compute_ordinal, info.copy_ordinal);
        std::printf("========================================================================================================\n");

        dnnl::engine eng = dnnl::sycl_interop::make_engine(ctx.sycl_device(), ctx.sycl_context());
        dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, ctx.sycl_queue());

        DeviceArena arena(ctx, 512 * 1024 * 1024);

        bench_eltwise_unary(ctx, eng, strm, arena);
        bench_binary_ops(ctx, eng, strm, arena);
        bench_tier3_fused_dags(ctx, eng, strm, arena);

        int wins = 0, ties = 0, losses = 0, total_errs = 0;
        for (const auto& r : g_results) {
            const double ratio = r.onednn_us / r.aurex_us;
            if (ratio >= 1.03) ++wins;
            else if (ratio <= 0.97) ++losses;
            else ++ties;
            total_errs += r.verify_errs;
        }
        std::printf("\n========================================================================================================\n");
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
        std::printf("========================================================================================================\n");
        std::printf("\n=== Kernel Hardware Diagnostics (spillMemSize / privateMemSize / localMemSize) ===\n");
        ctx.dump_kernel_diagnostics();
        return total_errs == 0 ? 0 : 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
