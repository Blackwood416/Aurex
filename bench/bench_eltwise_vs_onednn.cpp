#include "bench_audit_common.hpp"
#include "aurex/ops_eltwise_ext.hpp"
#include "internal/kernel_registry.hpp"

#include <functional>

using namespace aurex;
using namespace aurex::bench_audit;

namespace {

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

// =========================================================================
// 1. Standalone Eltwise (Unary) vs oneDNN eltwise_forward (BF16 & F32)
// =========================================================================
void bench_eltwise_unary(AuditRuntime& rt, DeviceArena& arena) {
    std::printf("\n=== [1] Standalone Eltwise (Unary) vs oneDNN eltwise_forward (2048x4096 = 8.39M elems) ===\n");
    constexpr int rows = 2048, cols = 4096;
    constexpr size_t n = static_cast<size_t>(rows) * cols;
    constexpr int reps = 20;

    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;
    using alg = dnnl::algorithm;
    auto& ctx = rt.ctx;
    auto& eng = rt.eng;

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
            const std::string row_name = std::string(c.name) + (is_bf16 ? " (bf16)" : " (f32)");
            if (!rt.cfg.match_filter(row_name.c_str())) continue;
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
            std::unordered_map<int, dnnl::memory> args = {{DNNL_ARG_SRC, src_mem}, {DNNL_ARG_DST, dst_mem}};

            auto t_dnn = rt.measure_dnn_prim(reps, prim, args, 3, 15);
            std::string label;
            auto t_aur = rt.measure_aur_l0(reps, [&](ze_command_list_handle_t cl) {
                return is_bf16 ? c.aur_bf16(cl, dx, do_aur) : c.aur_f32(cl, dx, do_aur);
            }, label, true, 3, 15);

            auto acc = is_bf16 ? verify_full_bf16(ctx, do_aur.data, do_dnn.data, n, 3e-2, 2.5e-2)
                               : verify_full_f32(ctx, do_aur.data, do_dnn.data, n, 5e-4, 5e-4);
            rt.record("ELTWISE", row_name, t_dnn, t_aur, bytes, "GB/s", pd.impl_info_str(), label, acc);
        }
    }
}

// =========================================================================
// 2. Standalone Binary vs oneDNN binary (Sub/Div/Max/Min, BF16 & F32, Elem & 1D Bcast)
// =========================================================================
void bench_binary_ops(AuditRuntime& rt, DeviceArena& arena) {
    std::printf("\n=== [2] Standalone Binary vs oneDNN binary (2048x4096 Same-Shape & 1D Broadcast) ===\n");
    constexpr int rows = 2048, cols = 4096;
    constexpr size_t n = static_cast<size_t>(rows) * cols;
    constexpr int reps = 20;

    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;
    using alg = dnnl::algorithm;
    auto& ctx = rt.ctx;
    auto& eng = rt.eng;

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
            const std::string row_name = std::string(c.name) + (is_bf16 ? " (bf16)" : " (f32)");
            if (!rt.cfg.match_filter(row_name.c_str())) continue;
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
            std::unordered_map<int, dnnl::memory> args = {
                {DNNL_ARG_SRC_0, m_a}, {DNNL_ARG_SRC_1, m_b}, {DNNL_ARG_DST, m_o}};

            auto t_dnn = rt.measure_dnn_prim(reps, prim, args, 3, 15);
            std::string label;
            auto t_aur = rt.measure_aur_l0(reps, [&](ze_command_list_handle_t cl) {
                return is_bf16 ? c.aur_bf16(cl, da, db, do_aur) : c.aur_f32(cl, da, db, do_aur);
            }, label, true, 3, 15);

            auto acc = is_bf16 ? verify_full_bf16(ctx, do_aur.data, do_dnn.data, n, 3e-2, 2.5e-2)
                               : verify_full_f32(ctx, do_aur.data, do_dnn.data, n, 5e-4, 5e-4);
            const double bytes = static_cast<double>(n + nb + n) * static_cast<double>(elem_sz);
            rt.record("BINARY", row_name, t_dnn, t_aur, bytes, "GB/s", pd.impl_info_str(), label, acc);
        }
    }
}

// =========================================================================
// 3. Tier-3 Fused DAGs vs oneDNN Multi-Step Unfused Execution
// =========================================================================
void bench_tier3_fused_dags(AuditRuntime& rt, DeviceArena& arena) {
    std::printf("\n=== [3] Tier-3 Fused DAGs vs oneDNN Multi-Step Execution (2048x4096) ===\n");
    constexpr int rows = 2048, cols = 4096;
    constexpr size_t n = static_cast<size_t>(rows) * cols;
    constexpr int reps = 15;
    constexpr float eps = 1e-5f;

    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;
    using alg = dnnl::algorithm;
    auto& ctx = rt.ctx;
    auto& eng = rt.eng;
    auto& compiler = ctx.tier3_compiler();

    for (bool is_bf16 : {true, false}) {
        const DType a_dt = is_bf16 ? DType::BF16 : DType::F32;
        const dt d_dt = is_bf16 ? dt::bf16 : dt::f32;
        const size_t elem_sz = is_bf16 ? 2 : 4;
        const char* dt_tag = is_bf16 ? "bf16" : "f32";

        // --- DAG 1: ResidualAdd + LayerNorm ---
        if (rt.cfg.match_filter((std::string("Add+LayerNorm (") + dt_tag + ")").c_str())) {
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

            std::unordered_map<int, dnnl::memory> a1 = {{DNNL_ARG_SRC_0, mx}, {DNNL_ARG_SRC_1, mr}, {DNNL_ARG_DST, mtmp}};
            std::unordered_map<int, dnnl::memory> a2 = {{DNNL_ARG_SRC, mtmp}, {DNNL_ARG_SCALE, mw}, {DNNL_ARG_SHIFT, mb}, {DNNL_ARG_DST, mo}};

            auto t_dnn = rt.measure_dnn_multi(reps, [&](dnnl::stream& s, std::vector<sycl::event>* evs) {
                if (evs) {
                    evs->push_back(dnnl::sycl_interop::execute(add_prim, s, a1));
                    evs->push_back(dnnl::sycl_interop::execute(ln_prim, s, a2));
                } else {
                    add_prim.execute(s, a1);
                    ln_prim.execute(s, a2);
                }
            }, 3, 12);

            Tier3ClusterSpec spec;
            spec.rows = rows;
            spec.cols = cols;
            spec.has_row_reduction = true;
            spec.reduction_kind = Tier3OpKind::LayerNorm;
            spec.values = {
                {a_dt,       true,  false, false},
                {a_dt,       true,  false, false},
                {a_dt,       false, false, false},
                {DType::F32, true,  false, true},
                {DType::F32, true,  false, true},
                {a_dt,       false, true,  false},
            };
            spec.nodes = {
                {Tier3OpKind::Add,       0, 1, 2, 0.0f, 0.0f, -1},
                {Tier3OpKind::LayerNorm, 2, 3, 5, eps,  0.0f,  4},
            };
            const auto& compiled = compiler.compile_or_load(spec);
            std::string label;
            auto t_aur = rt.measure_aur_l0(reps, [&](ze_command_list_handle_t cl) {
                compiler.append_to_command_list(cl, compiled, {dx.data, dr.data, dw.data, db.data},
                                                {do_aur.data}, rows, cols);
                return "tier3_add_ln_" + std::string(dt_tag);
            }, label, true, 3, 12);

            auto acc = is_bf16 ? verify_full_bf16(ctx, do_aur.data, do_dnn.data, n, 3e-2, 2.5e-2)
                               : verify_full_f32(ctx, do_aur.data, do_dnn.data, n, 5e-4, 5e-4);
            const double bytes = static_cast<double>(3 * n * elem_sz + 2 * cols * 4);
            const std::string impl = std::string(add_pd.impl_info_str()) + " + " + ln_pd.impl_info_str();
            rt.record("TIER3_DAG", std::string("Add+LayerNorm (") + dt_tag + ")",
                      t_dnn, t_aur, bytes, "GB/s", impl, label, acc);
        }

        // --- DAG 2: BiasAdd + GELU_tanh + Mul ---
        if (rt.cfg.match_filter((std::string("Bias+GELU+Mul (") + dt_tag + ")").c_str())) {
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

            auto md = dnnl::memory::desc({rows, cols}, d_dt, tag::ab);
            auto b_md = dnnl::memory::desc({1, cols}, d_dt, tag::ab);
            auto badd_pd = dnnl::binary::primitive_desc(eng, alg::binary_add, md, b_md, md);
            auto gelu_pd = dnnl::eltwise_forward::primitive_desc(
                eng, dnnl::prop_kind::forward_inference, alg::eltwise_gelu_tanh, md, md);
            auto mul_pd = dnnl::binary::primitive_desc(eng, alg::binary_mul, md, md, md);
            dnnl::binary badd_prim(badd_pd);
            dnnl::eltwise_forward gelu_prim(gelu_pd);
            dnnl::binary mul_prim(mul_pd);

            auto mx = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dx.data);
            auto mb = dnnl::sycl_interop::make_memory(b_md, eng, dnnl::sycl_interop::memory_kind::usm, db.data);
            auto mg = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dg.data);
            auto mt1 = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dt1.data);
            auto mt2 = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dt2.data);
            auto mo = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);

            std::unordered_map<int, dnnl::memory> a1 = {{DNNL_ARG_SRC_0, mx}, {DNNL_ARG_SRC_1, mb}, {DNNL_ARG_DST, mt1}};
            std::unordered_map<int, dnnl::memory> a2 = {{DNNL_ARG_SRC, mt1}, {DNNL_ARG_DST, mt2}};
            std::unordered_map<int, dnnl::memory> a3 = {{DNNL_ARG_SRC_0, mt2}, {DNNL_ARG_SRC_1, mg}, {DNNL_ARG_DST, mo}};

            auto t_dnn = rt.measure_dnn_multi(reps, [&](dnnl::stream& s, std::vector<sycl::event>* evs) {
                if (evs) {
                    evs->push_back(dnnl::sycl_interop::execute(badd_prim, s, a1));
                    evs->push_back(dnnl::sycl_interop::execute(gelu_prim, s, a2));
                    evs->push_back(dnnl::sycl_interop::execute(mul_prim, s, a3));
                } else {
                    badd_prim.execute(s, a1);
                    gelu_prim.execute(s, a2);
                    mul_prim.execute(s, a3);
                }
            }, 3, 12);

            Tier3ClusterSpec spec;
            spec.rows = rows;
            spec.cols = cols;
            spec.has_row_reduction = false;
            spec.values = {
                {a_dt, true,  false, false},
                {a_dt, true,  false, true},
                {a_dt, true,  false, false},
                {a_dt, false, false, false},
                {a_dt, false, false, false},
                {a_dt, false, true,  false},
            };
            spec.nodes = {
                {Tier3OpKind::BiasAdd, 0,  1, 3, 0.0f, 0.0f, -1},
                {Tier3OpKind::GELU,    3, -1, 4, 0.0f, 0.0f, -1},
                {Tier3OpKind::Mul,     4,  2, 5, 0.0f, 0.0f, -1},
            };
            const auto& compiled = compiler.compile_or_load(spec);
            std::string label;
            auto t_aur = rt.measure_aur_l0(reps, [&](ze_command_list_handle_t cl) {
                compiler.append_to_command_list(cl, compiled, {dx.data, db.data, dg.data},
                                                {do_aur.data}, rows, cols);
                return "tier3_bias_gelu_mul_" + std::string(dt_tag);
            }, label, true, 3, 12);

            auto acc = is_bf16 ? verify_full_bf16(ctx, do_aur.data, do_dnn.data, n, 3e-2, 2.5e-2)
                               : verify_full_f32(ctx, do_aur.data, do_dnn.data, n, 5e-4, 5e-4);
            const double bytes = static_cast<double>(3 * n + cols) * static_cast<double>(elem_sz);
            const std::string impl = std::string(badd_pd.impl_info_str()) + " + " +
                                     gelu_pd.impl_info_str() + " + " + mul_pd.impl_info_str();
            rt.record("TIER3_DAG", std::string("Bias+GELU+Mul (") + dt_tag + ")",
                      t_dnn, t_aur, bytes, "GB/s", impl, label, acc);
        }

        // --- DAG 3: Add + GELU_erf + LayerNorm ---
        if (rt.cfg.match_filter((std::string("Add+GeluErf+LN (") + dt_tag + ")").c_str())) {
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
            auto add_pd = dnnl::binary::primitive_desc(eng, alg::binary_add, md, md, md);
            auto gelu_pd = dnnl::eltwise_forward::primitive_desc(
                eng, dnnl::prop_kind::forward_inference, alg::eltwise_gelu_erf, md, md);
            auto ln_pd = dnnl::layer_normalization_forward::primitive_desc(
                eng, dnnl::prop_kind::forward_inference, md, md, dt::f32, eps,
                dnnl::normalization_flags::use_scale | dnnl::normalization_flags::use_shift);
            dnnl::binary add_prim(add_pd);
            dnnl::eltwise_forward gelu_prim(gelu_pd);
            dnnl::layer_normalization_forward ln_prim(ln_pd);

            auto mx = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dx.data);
            auto mr = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dr.data);
            auto mt1 = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dt1.data);
            auto mt2 = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dt2.data);
            auto mw = dnnl::sycl_interop::make_memory(w_md, eng, dnnl::sycl_interop::memory_kind::usm, dw.data);
            auto mb = dnnl::sycl_interop::make_memory(w_md, eng, dnnl::sycl_interop::memory_kind::usm, db.data);
            auto mo = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);

            std::unordered_map<int, dnnl::memory> a1 = {{DNNL_ARG_SRC_0, mx}, {DNNL_ARG_SRC_1, mr}, {DNNL_ARG_DST, mt1}};
            std::unordered_map<int, dnnl::memory> a2 = {{DNNL_ARG_SRC, mt1}, {DNNL_ARG_DST, mt2}};
            std::unordered_map<int, dnnl::memory> a3 = {{DNNL_ARG_SRC, mt2}, {DNNL_ARG_SCALE, mw}, {DNNL_ARG_SHIFT, mb}, {DNNL_ARG_DST, mo}};

            auto t_dnn = rt.measure_dnn_multi(reps, [&](dnnl::stream& s, std::vector<sycl::event>* evs) {
                if (evs) {
                    evs->push_back(dnnl::sycl_interop::execute(add_prim, s, a1));
                    evs->push_back(dnnl::sycl_interop::execute(gelu_prim, s, a2));
                    evs->push_back(dnnl::sycl_interop::execute(ln_prim, s, a3));
                } else {
                    add_prim.execute(s, a1);
                    gelu_prim.execute(s, a2);
                    ln_prim.execute(s, a3);
                }
            }, 3, 12);

            Tier3ClusterSpec spec;
            spec.rows = rows;
            spec.cols = cols;
            spec.has_row_reduction = true;
            spec.reduction_kind = Tier3OpKind::LayerNorm;
            spec.values = {
                {a_dt,       true,  false, false},
                {a_dt,       true,  false, false},
                {a_dt,       false, false, false},
                {a_dt,       false, false, false},
                {DType::F32, true,  false, true},
                {DType::F32, true,  false, true},
                {a_dt,       false, true,  false},
            };
            spec.nodes = {
                {Tier3OpKind::Add,       0,  1, 2, 0.0f, 0.0f, -1},
                {Tier3OpKind::GeluErf,   2, -1, 3, 0.0f, 0.0f, -1},
                {Tier3OpKind::LayerNorm, 3,  4, 6, eps,  0.0f,  5},
            };
            const auto& compiled = compiler.compile_or_load(spec);
            std::string label;
            auto t_aur = rt.measure_aur_l0(reps, [&](ze_command_list_handle_t cl) {
                compiler.append_to_command_list(cl, compiled, {dx.data, dr.data, dw.data, db.data},
                                                {do_aur.data}, rows, cols);
                return "tier3_add_geluerf_ln_" + std::string(dt_tag);
            }, label, true, 3, 12);

            auto acc = is_bf16 ? verify_full_bf16(ctx, do_aur.data, do_dnn.data, n, 3e-2, 2.5e-2)
                               : verify_full_f32(ctx, do_aur.data, do_dnn.data, n, 5e-4, 5e-4);
            const double bytes = static_cast<double>(3 * n * elem_sz + 2 * cols * 4);
            const std::string impl = std::string(add_pd.impl_info_str()) + " + " +
                                     gelu_pd.impl_info_str() + " + " + ln_pd.impl_info_str();
            rt.record("TIER3_DAG", std::string("Add+GeluErf+LN (") + dt_tag + ")",
                      t_dnn, t_aur, bytes, "GB/s", impl, label, acc);
        }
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

        std::printf("========================================================================================================\n");
        std::printf("  Aurex Eltwise/Binary & Tier-3 Fusion vs Intel oneDNN %d.%d.%d (Intel Arc A770)\n",
                    ver->major, ver->minor, ver->patch);
        std::printf("  Device: %s | EUs=%u | ComputeOrd=%u | CopyOrd=%u | TimerHz=%llu\n",
                    info.name.c_str(), info.num_eus, info.compute_ordinal, info.copy_ordinal,
                    static_cast<unsigned long long>(info.timer_resolution_hz));
        std::printf("========================================================================================================\n");

        DeviceArena arena(ctx, 512 * 1024 * 1024);

        bench_eltwise_unary(rt, arena);
        bench_binary_ops(rt, arena);
        bench_tier3_fused_dags(rt, arena);

        const int rc = rt.print_scoreboard();
        std::printf("\n=== Kernel Hardware Diagnostics (spillMemSize / privateMemSize / localMemSize) ===\n");
        ctx.dump_kernel_diagnostics();
        return rc;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
