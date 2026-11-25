#include "bench_audit_common.hpp"
#include "aurex/ops_norm_tensor.hpp"

using namespace aurex;
using namespace aurex::bench_audit;

namespace {

void fill_bf16(std::vector<bf16>& v, uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& x : v) x = bf16(d(rng));
}

void fill_f32(std::vector<float>& v, uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& x : v) x = d(rng);
}

void tile_copy_bf16(Context& ctx, void* dst, const std::vector<bf16>& src, size_t n) {
    for (size_t off = 0; off < n; off += src.size()) {
        const size_t ch = std::min(src.size(), n - off);
        ctx.copy_sync(static_cast<bf16*>(dst) + off, src.data(), ch * sizeof(bf16));
    }
}

void tile_copy_f32(Context& ctx, void* dst, const std::vector<float>& src, size_t n) {
    for (size_t off = 0; off < n; off += src.size()) {
        const size_t ch = std::min(src.size(), n - off);
        ctx.copy_sync(static_cast<float*>(dst) + off, src.data(), ch * sizeof(float));
    }
}

// =========================================================================
// 1. LayerNorm (BF16 & F32) vs oneDNN layer_normalization_forward
// =========================================================================
void bench_layernorm(AuditRuntime& rt, DeviceArena& arena) {
    std::printf("\n=== [1] LayerNorm (BF16 & F32 vs oneDNN layer_normalization_forward) ===\n");
    struct Case { const char* label; int rows, cols, reps; bool is_bf16; };
    const Case cases[] = {
        {"LN_BF16 1024x768 (BERT)",    1024,  768, 25, true},
        {"LN_BF16 1024x1024 (ViT)",    1024, 1024, 25, true},
        {"LN_BF16 1024x2560 (Qwen4)",  1024, 2560, 20, true},
        {"LN_BF16 2048x4096 (Llama)",  2048, 4096, 15, true},
        {"LN_BF16 1024x8192 (70B)",    1024, 8192, 15, true},
        {"LN_F32  1024x1024 (ViT)",    1024, 1024, 20, false},
        {"LN_F32  1024x4096 (Llama)",  1024, 4096, 15, false},
        {"LN_F32  2048x4096 (2K)",     2048, 4096, 10, false},
    };
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;
    auto& ctx = rt.ctx;
    auto& eng = rt.eng;

    for (const auto& c : cases) {
        if (!rt.cfg.match_filter(c.label)) continue;
        arena.reset();
        const size_t n = static_cast<size_t>(c.rows) * c.cols;
        const float eps = 1e-5f;
        const auto flags = dnnl::normalization_flags::use_scale | dnnl::normalization_flags::use_shift;

        if (c.is_bf16) {
            std::vector<bf16> hx(std::min<size_t>(n, 1 << 20)), hw(c.cols), hb(c.cols);
            fill_bf16(hx, 11 + c.cols);
            fill_bf16(hw, 12 + c.cols, 0.5f, 1.5f);
            fill_bf16(hb, 13 + c.cols, -0.5f, 0.5f);

            auto dx = TensorView::make_2d(arena.allocate(n * 2), c.rows, c.cols, DType::BF16);
            auto dw = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.cols) * 2), c.cols, DType::BF16);
            auto db = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.cols) * 2), c.cols, DType::BF16);
            auto do_aur = TensorView::make_2d(arena.allocate(n * 2), c.rows, c.cols, DType::BF16);
            auto do_dnn = TensorView::make_2d(arena.allocate(n * 2), c.rows, c.cols, DType::BF16);
            tile_copy_bf16(ctx, dx.data, hx, n);
            ctx.copy_sync(dw.data, hw.data(), dw.nbytes());
            ctx.copy_sync(db.data, hb.data(), db.nbytes());

            auto md = dnnl::memory::desc({c.rows, c.cols}, dt::bf16, tag::ab);
            dnnl::primitive_attr attr;
            attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
            dnnl::layer_normalization_forward::primitive_desc pd(
                eng, dnnl::prop_kind::forward_inference, md, md, dt::bf16, eps, flags, attr, true);
            bool ss_bf16 = static_cast<bool>(pd);
            void* dnn_w_ptr = dw.data;
            void* dnn_b_ptr = db.data;
            if (!ss_bf16) {
                pd = dnnl::layer_normalization_forward::primitive_desc(
                    eng, dnnl::prop_kind::forward_inference, md, md, dt::f32, eps, flags, attr);
                std::vector<float> hwf(c.cols), hbf(c.cols);
                for (int i = 0; i < c.cols; ++i) {
                    hwf[i] = static_cast<float>(hw[i]);
                    hbf[i] = static_cast<float>(hb[i]);
                }
                dnn_w_ptr = arena.allocate(static_cast<size_t>(c.cols) * 4);
                dnn_b_ptr = arena.allocate(static_cast<size_t>(c.cols) * 4);
                ctx.copy_sync(dnn_w_ptr, hwf.data(), static_cast<size_t>(c.cols) * 4);
                ctx.copy_sync(dnn_b_ptr, hbf.data(), static_cast<size_t>(c.cols) * 4);
            }
            dnnl::layer_normalization_forward prim(pd);
            auto sp_md = pd.scratchpad_desc();
            void* sp_ptr = sp_md.get_size() > 0 ? arena.allocate(sp_md.get_size(), 256) : nullptr;
            auto ss_md = dnnl::memory::desc({c.cols}, ss_bf16 ? dt::bf16 : dt::f32, tag::a);
            auto src_m = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dx.data);
            auto dst_m = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);
            auto w_m = dnnl::sycl_interop::make_memory(ss_md, eng, dnnl::sycl_interop::memory_kind::usm, dnn_w_ptr);
            auto b_m = dnnl::sycl_interop::make_memory(ss_md, eng, dnnl::sycl_interop::memory_kind::usm, dnn_b_ptr);
            auto sp_m = dnnl::sycl_interop::make_memory(sp_md, eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);
            std::unordered_map<int, dnnl::memory> args = {
                {DNNL_ARG_SRC, src_m}, {DNNL_ARG_DST, dst_m},
                {DNNL_ARG_SCALE, w_m}, {DNNL_ARG_SHIFT, b_m}, {DNNL_ARG_SCRATCHPAD, sp_m}};

            auto t_dnn = rt.measure_dnn_prim(c.reps, prim, args);
            std::string path;
            auto t_aur = rt.measure_aur_l0(c.reps, [&](ze_command_list_handle_t cl) {
                return detail::append_layernorm_bf16_l0(ctx, cl, dx, &dw, &db, do_aur, eps);
            }, path, false);
            auto acc = verify_full_bf16(ctx, do_aur.data, do_dnn.data, n, 3e-2, 3e-2);
            const double bytes = (2.0 * n + 2.0 * c.cols) * 2.0;
            rt.record("LAYERNORM", c.label, t_dnn, t_aur, bytes, "GB/s", pd.impl_info_str(), path, acc);
        } else {
            std::vector<float> hx(std::min<size_t>(n, 1 << 20)), hw(c.cols), hb(c.cols);
            fill_f32(hx, 21 + c.cols);
            fill_f32(hw, 22 + c.cols, 0.5f, 1.5f);
            fill_f32(hb, 23 + c.cols, -0.5f, 0.5f);

            auto dx = TensorView::make_2d(arena.allocate(n * 4), c.rows, c.cols, DType::F32);
            auto dw = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.cols) * 4), c.cols, DType::F32);
            auto db = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.cols) * 4), c.cols, DType::F32);
            auto do_aur = TensorView::make_2d(arena.allocate(n * 4), c.rows, c.cols, DType::F32);
            auto do_dnn = TensorView::make_2d(arena.allocate(n * 4), c.rows, c.cols, DType::F32);
            tile_copy_f32(ctx, dx.data, hx, n);
            ctx.copy_sync(dw.data, hw.data(), dw.nbytes());
            ctx.copy_sync(db.data, hb.data(), db.nbytes());

            auto md = dnnl::memory::desc({c.rows, c.cols}, dt::f32, tag::ab);
            auto ss_md = dnnl::memory::desc({c.cols}, dt::f32, tag::a);
            dnnl::primitive_attr attr;
            attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
            dnnl::layer_normalization_forward::primitive_desc pd(
                eng, dnnl::prop_kind::forward_inference, md, md, eps, flags, attr);
            dnnl::layer_normalization_forward prim(pd);
            auto sp_md = pd.scratchpad_desc();
            void* sp_ptr = sp_md.get_size() > 0 ? arena.allocate(sp_md.get_size(), 256) : nullptr;
            auto src_m = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dx.data);
            auto dst_m = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);
            auto w_m = dnnl::sycl_interop::make_memory(ss_md, eng, dnnl::sycl_interop::memory_kind::usm, dw.data);
            auto b_m = dnnl::sycl_interop::make_memory(ss_md, eng, dnnl::sycl_interop::memory_kind::usm, db.data);
            auto sp_m = dnnl::sycl_interop::make_memory(sp_md, eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);
            std::unordered_map<int, dnnl::memory> args = {
                {DNNL_ARG_SRC, src_m}, {DNNL_ARG_DST, dst_m},
                {DNNL_ARG_SCALE, w_m}, {DNNL_ARG_SHIFT, b_m}, {DNNL_ARG_SCRATCHPAD, sp_m}};

            auto t_dnn = rt.measure_dnn_prim(c.reps, prim, args);
            std::string path;
            auto t_aur = rt.measure_aur_l0(c.reps, [&](ze_command_list_handle_t cl) {
                return detail::append_layernorm_f32_l0(ctx, cl, dx, &dw, &db, do_aur, eps);
            }, path, false);
            auto acc = verify_full_f32(ctx, do_aur.data, do_dnn.data, n, 2e-4, 2e-4);
            const double bytes = (2.0 * n + 2.0 * c.cols) * 4.0;
            rt.record("LAYERNORM", c.label, t_dnn, t_aur, bytes, "GB/s", pd.impl_info_str(), path, acc);
        }
    }
}

// =========================================================================
// 2. GroupNorm (BF16 & F32) vs oneDNN group_normalization_forward
// =========================================================================
void bench_groupnorm(AuditRuntime& rt, DeviceArena& arena) {
    std::printf("\n=== [2] GroupNorm (BF16 & F32 vs oneDNN group_normalization_forward) ===\n");
    struct Case { const char* label; int N, C, H, W, G, reps; bool is_bf16; };
    const Case cases[] = {
        {"GN_BF16 4x256x56x56 G32",    4,  256, 56, 56, 32, 15, true},
        {"GN_BF16 4x320x64x64 G32",    4,  320, 64, 64, 32, 10, true},
        {"GN_BF16 4x640x32x32 G32",    4,  640, 32, 32, 32, 15, true},
        {"GN_BF16 8x1280x16x16 G32",   8, 1280, 16, 16, 32, 15, true},
        {"GN_F32  4x256x56x56 G32",    4,  256, 56, 56, 32, 10, false},
        {"GN_F32  4x640x32x32 G32",    4,  640, 32, 32, 32, 15, false},
    };
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;
    auto& ctx = rt.ctx;
    auto& eng = rt.eng;

    for (const auto& c : cases) {
        if (!rt.cfg.match_filter(c.label)) continue;
        arena.reset();
        const size_t n = static_cast<size_t>(c.N) * c.C * c.H * c.W;
        const float eps = 1e-5f;
        const auto flags = dnnl::normalization_flags::use_scale | dnnl::normalization_flags::use_shift;

        if (c.is_bf16) {
            std::vector<bf16> hx(std::min<size_t>(n, 1 << 20)), hw(c.C), hb(c.C);
            fill_bf16(hx, 31 + c.C);
            fill_bf16(hw, 32 + c.C, 0.5f, 1.5f);
            fill_bf16(hb, 33 + c.C, -0.5f, 0.5f);
            std::vector<float> hwf(c.C), hbf(c.C);
            for (int i = 0; i < c.C; ++i) {
                hwf[i] = static_cast<float>(hw[i]);
                hbf[i] = static_cast<float>(hb[i]);
            }

            auto dx = TensorView::make_4d(arena.allocate(n * 2), c.N, c.C, c.H, c.W, DType::BF16);
            auto dw = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.C) * 2), c.C, DType::BF16);
            auto db = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.C) * 2), c.C, DType::BF16);
            void* dw_f32 = arena.allocate(static_cast<size_t>(c.C) * 4);
            void* db_f32 = arena.allocate(static_cast<size_t>(c.C) * 4);
            auto do_aur = TensorView::make_4d(arena.allocate(n * 2), c.N, c.C, c.H, c.W, DType::BF16);
            auto do_dnn = TensorView::make_4d(arena.allocate(n * 2), c.N, c.C, c.H, c.W, DType::BF16);
            tile_copy_bf16(ctx, dx.data, hx, n);
            ctx.copy_sync(dw.data, hw.data(), dw.nbytes());
            ctx.copy_sync(db.data, hb.data(), db.nbytes());
            ctx.copy_sync(dw_f32, hwf.data(), static_cast<size_t>(c.C) * 4);
            ctx.copy_sync(db_f32, hbf.data(), static_cast<size_t>(c.C) * 4);

            auto md = dnnl::memory::desc({c.N, c.C, c.H, c.W}, dt::bf16, tag::nchw);
            dnnl::primitive_attr attr;
            attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
            dnnl::group_normalization_forward::primitive_desc pd(
                eng, dnnl::prop_kind::forward_inference, md, md, c.G, eps, flags, attr);
            dnnl::group_normalization_forward prim(pd);
            auto sp_md = pd.scratchpad_desc();
            void* sp_ptr = sp_md.get_size() > 0 ? arena.allocate(sp_md.get_size(), 256) : nullptr;
            auto ss_md = dnnl::memory::desc({c.C}, dt::f32, tag::a);
            auto src_m = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dx.data);
            auto dst_m = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);
            auto w_m = dnnl::sycl_interop::make_memory(ss_md, eng, dnnl::sycl_interop::memory_kind::usm, dw_f32);
            auto b_m = dnnl::sycl_interop::make_memory(ss_md, eng, dnnl::sycl_interop::memory_kind::usm, db_f32);
            auto sp_m = dnnl::sycl_interop::make_memory(sp_md, eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);
            std::unordered_map<int, dnnl::memory> args = {
                {DNNL_ARG_SRC, src_m}, {DNNL_ARG_DST, dst_m},
                {DNNL_ARG_SCALE, w_m}, {DNNL_ARG_SHIFT, b_m}, {DNNL_ARG_SCRATCHPAD, sp_m}};

            auto t_dnn = rt.measure_dnn_prim(c.reps, prim, args);
            std::string path;
            auto t_aur = rt.measure_aur_l0(c.reps, [&](ze_command_list_handle_t cl) {
                return detail::append_groupnorm_bf16_l0(ctx, cl, dx, c.G, &dw, &db, do_aur, eps);
            }, path, false);
            auto acc = verify_full_bf16(ctx, do_aur.data, do_dnn.data, n, 3e-2, 3e-2);
            const double bytes = 2.0 * n * 2.0;
            rt.record("GROUPNORM", c.label, t_dnn, t_aur, bytes, "GB/s", pd.impl_info_str(), path, acc);
        } else {
            std::vector<float> hx(std::min<size_t>(n, 1 << 20)), hw(c.C), hb(c.C);
            fill_f32(hx, 41 + c.C);
            fill_f32(hw, 42 + c.C, 0.5f, 1.5f);
            fill_f32(hb, 43 + c.C, -0.5f, 0.5f);

            auto dx = TensorView::make_4d(arena.allocate(n * 4), c.N, c.C, c.H, c.W, DType::F32);
            auto dw = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.C) * 4), c.C, DType::F32);
            auto db = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.C) * 4), c.C, DType::F32);
            auto do_aur = TensorView::make_4d(arena.allocate(n * 4), c.N, c.C, c.H, c.W, DType::F32);
            auto do_dnn = TensorView::make_4d(arena.allocate(n * 4), c.N, c.C, c.H, c.W, DType::F32);
            tile_copy_f32(ctx, dx.data, hx, n);
            ctx.copy_sync(dw.data, hw.data(), dw.nbytes());
            ctx.copy_sync(db.data, hb.data(), db.nbytes());

            auto md = dnnl::memory::desc({c.N, c.C, c.H, c.W}, dt::f32, tag::nchw);
            auto ss_md = dnnl::memory::desc({c.C}, dt::f32, tag::a);
            dnnl::primitive_attr attr;
            attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
            dnnl::group_normalization_forward::primitive_desc pd(
                eng, dnnl::prop_kind::forward_inference, md, md, c.G, eps, flags, attr);
            dnnl::group_normalization_forward prim(pd);
            auto sp_md = pd.scratchpad_desc();
            void* sp_ptr = sp_md.get_size() > 0 ? arena.allocate(sp_md.get_size(), 256) : nullptr;
            auto src_m = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dx.data);
            auto dst_m = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);
            auto w_m = dnnl::sycl_interop::make_memory(ss_md, eng, dnnl::sycl_interop::memory_kind::usm, dw.data);
            auto b_m = dnnl::sycl_interop::make_memory(ss_md, eng, dnnl::sycl_interop::memory_kind::usm, db.data);
            auto sp_m = dnnl::sycl_interop::make_memory(sp_md, eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);
            std::unordered_map<int, dnnl::memory> args = {
                {DNNL_ARG_SRC, src_m}, {DNNL_ARG_DST, dst_m},
                {DNNL_ARG_SCALE, w_m}, {DNNL_ARG_SHIFT, b_m}, {DNNL_ARG_SCRATCHPAD, sp_m}};

            auto t_dnn = rt.measure_dnn_prim(c.reps, prim, args);
            std::string path;
            auto t_aur = rt.measure_aur_l0(c.reps, [&](ze_command_list_handle_t cl) {
                return detail::append_groupnorm_f32_l0(ctx, cl, dx, c.G, &dw, &db, do_aur, eps);
            }, path, false);
            auto acc = verify_full_f32(ctx, do_aur.data, do_dnn.data, n, 2e-4, 2e-4);
            const double bytes = 2.0 * n * 4.0;
            rt.record("GROUPNORM", c.label, t_dnn, t_aur, bytes, "GB/s", pd.impl_info_str(), path, acc);
        }
    }
}

// =========================================================================
// 2b. GroupNorm Layout Control Experiment (nchw vs nhwc vs blocked vs any)
// =========================================================================
void bench_groupnorm_layout_control(AuditRuntime& rt, DeviceArena& arena) {
    std::printf("\n=== [2b] GroupNorm Layout Control Experiment (4x256x56x56 G32: nchw vs nhwc vs blocked vs any) ===\n");
    constexpr int N = 4, C = 256, H = 56, W = 56, G = 32, reps = 10;
    constexpr size_t n = static_cast<size_t>(N) * C * H * W;
    const float eps = 1e-5f;
    const auto flags = dnnl::normalization_flags::use_scale | dnnl::normalization_flags::use_shift;
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;
    auto& ctx = rt.ctx;
    auto& eng = rt.eng;

    struct LayoutSpec { const char* name; tag src_tag; tag dst_tag; };
    const LayoutSpec layouts[] = {
        {"tag::nchw + dst::nchw",    tag::nchw,    tag::nchw},
        {"tag::nhwc + dst::nhwc",    tag::nhwc,    tag::nhwc},
        {"tag::any  + dst::any ",    tag::any,     tag::any},
        {"tag::nchw + dst::any ",    tag::nchw,    tag::any},
        {"tag::nhwc + dst::any ",    tag::nhwc,    tag::any},
        {"tag::nChw16c + dst::any",  tag::aBcd16b, tag::any},
        {"tag::nChw8c  + dst::any",  tag::aBcd8b,  tag::any},
    };

    for (bool is_bf16 : {true, false}) {
        arena.reset();
        const char* dt_str = is_bf16 ? "BF16" : "F32 ";
        const size_t eb = is_bf16 ? 2 : 4;
        void* d_x = arena.allocate(n * eb);
        void* d_o_aur = arena.allocate(n * eb);
        void* d_o_dnn = arena.allocate(n * eb);
        void* d_w = arena.allocate(static_cast<size_t>(C) * 4);
        void* d_b = arena.allocate(static_cast<size_t>(C) * 4);

        auto dx_tv = TensorView::make_4d(d_x, N, C, H, W, is_bf16 ? DType::BF16 : DType::F32);
        auto do_tv = TensorView::make_4d(d_o_aur, N, C, H, W, is_bf16 ? DType::BF16 : DType::F32);
        TensorView dw_tv = TensorView::make_1d(arena.allocate(static_cast<size_t>(C) * eb), C, dx_tv.dtype);
        TensorView db_tv = TensorView::make_1d(arena.allocate(static_cast<size_t>(C) * eb), C, dx_tv.dtype);

        std::vector<float> hwf(C, 1.0f), hbf(C, 0.0f);
        ctx.copy_sync(d_w, hwf.data(), C * 4);
        ctx.copy_sync(d_b, hbf.data(), C * 4);

        if (is_bf16) {
            std::vector<bf16> hx(std::min<size_t>(n, 1 << 20));
            fill_bf16(hx, 31 + C);
            tile_copy_bf16(ctx, d_x, hx, n);
            std::vector<bf16> hwb(C, bf16(1.0f)), hbb(C, bf16(0.0f));
            ctx.copy_sync(dw_tv.data, hwb.data(), dw_tv.nbytes());
            ctx.copy_sync(db_tv.data, hbb.data(), db_tv.nbytes());
        } else {
            std::vector<float> hx(std::min<size_t>(n, 1 << 20));
            fill_f32(hx, 41 + C);
            tile_copy_f32(ctx, d_x, hx, n);
            ctx.copy_sync(dw_tv.data, hwf.data(), dw_tv.nbytes());
            ctx.copy_sync(db_tv.data, hbf.data(), db_tv.nbytes());
        }

        std::string aur_path;
        auto t_aur = rt.measure_aur_l0(reps, [&](ze_command_list_handle_t cl) {
            return is_bf16 ? detail::append_groupnorm_bf16_l0(ctx, cl, dx_tv, G, &dw_tv, &db_tv, do_tv, eps)
                           : detail::append_groupnorm_f32_l0(ctx, cl, dx_tv, G, &dw_tv, &db_tv, do_tv, eps);
        }, aur_path, false);
        std::printf("  [GN_CTRL %s Aurex %s] A=%7.2f us | B=%7.2f us | C=%7.2f us | path=%s\n",
                    dt_str, "nchw", t_aur.a_us, t_aur.b_us, t_aur.c_us, aur_path.c_str());

        for (const auto& ls : layouts) {
            try {
                auto src_md = dnnl::memory::desc({N, C, H, W}, is_bf16 ? dt::bf16 : dt::f32, ls.src_tag);
                auto dst_md = dnnl::memory::desc({N, C, H, W}, is_bf16 ? dt::bf16 : dt::f32, ls.dst_tag);
                auto ss_md = dnnl::memory::desc({C}, dt::f32, tag::a);
                dnnl::primitive_attr attr;
                attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
                dnnl::group_normalization_forward::primitive_desc pd(
                    eng, dnnl::prop_kind::forward_inference, src_md, dst_md, G, eps, flags, attr);
                dnnl::group_normalization_forward prim(pd);
                auto sp_md = pd.scratchpad_desc();
                void* sp_ptr = sp_md.get_size() > 0 ? arena.allocate(sp_md.get_size(), 256) : nullptr;
                auto src_m = dnnl::sycl_interop::make_memory(pd.src_desc(), eng, dnnl::sycl_interop::memory_kind::usm, d_x);
                auto dst_m = dnnl::sycl_interop::make_memory(pd.dst_desc(), eng, dnnl::sycl_interop::memory_kind::usm, d_o_dnn);
                auto w_m = dnnl::sycl_interop::make_memory(ss_md, eng, dnnl::sycl_interop::memory_kind::usm, d_w);
                auto b_m = dnnl::sycl_interop::make_memory(ss_md, eng, dnnl::sycl_interop::memory_kind::usm, d_b);
                auto sp_m = dnnl::sycl_interop::make_memory(sp_md, eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);
                std::unordered_map<int, dnnl::memory> args = {
                    {DNNL_ARG_SRC, src_m}, {DNNL_ARG_DST, dst_m},
                    {DNNL_ARG_SCALE, w_m}, {DNNL_ARG_SHIFT, b_m}, {DNNL_ARG_SCRATCHPAD, sp_m}};
                auto t_dnn = rt.measure_dnn_prim(reps, prim, args);
                const std::string impl = pd.impl_info_str();
                std::printf("  [GN_CTRL %s %-24s] A: dnn %8.2f (aur ratio %6.2fx) | B: dnn %8.2f (%6.2fx) | C: dnn %8.2f (%6.2fx) | impl=%s%s\n",
                            dt_str, ls.name,
                            t_dnn.a_us, t_dnn.a_us / t_aur.a_us,
                            t_dnn.b_us, t_dnn.b_us / t_aur.b_us,
                            t_dnn.c_us, t_dnn.c_us / t_aur.c_us,
                            impl.c_str(), is_ref_impl(impl) ? " [REF]" : "");
            } catch (const std::exception& ex) {
                std::printf("  [GN_CTRL %s %-24s] UNSUPPORTED (%s)\n", dt_str, ls.name, ex.what());
            }
        }
    }
}

// =========================================================================
// 3. BF16 Softmax vs oneDNN softmax_forward (BF16)
// =========================================================================
void bench_softmax_bf16(AuditRuntime& rt, DeviceArena& arena) {
    std::printf("\n=== [3] BF16 Softmax (vs oneDNN softmax_forward BF16) ===\n");
    struct Case { const char* label; int rows, cols, reps; };
    const Case cases[] = {
        {"SM_BF16 16384x128 (small)",  16384,    128, 25},
        {"SM_BF16 4096x512 (attn)",     4096,    512, 25},
        {"SM_BF16 2048x1024 (attn1K)",  2048,   1024, 25},
        {"SM_BF16 1024x4096 (wide4K)",  1024,   4096, 20},
        {"SM_BF16 64x32768 (vocab)",      64,  32768, 20},
        {"SM_BF16 16x151936 (Qwen3V)",    16, 151936, 15},
    };
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;
    auto& ctx = rt.ctx;
    auto& eng = rt.eng;

    for (const auto& c : cases) {
        if (!rt.cfg.match_filter(c.label)) continue;
        arena.reset();
        const size_t n = static_cast<size_t>(c.rows) * c.cols;
        std::vector<bf16> hx(std::min<size_t>(n, 1 << 20));
        fill_bf16(hx, 51 + c.cols, -3.0f, 3.0f);

        auto dx = TensorView::make_2d(arena.allocate(n * 2), c.rows, c.cols, DType::BF16);
        auto do_aur = TensorView::make_2d(arena.allocate(n * 2), c.rows, c.cols, DType::BF16);
        auto do_dnn = TensorView::make_2d(arena.allocate(n * 2), c.rows, c.cols, DType::BF16);
        tile_copy_bf16(ctx, dx.data, hx, n);

        auto md = dnnl::memory::desc({c.rows, c.cols}, dt::bf16, tag::ab);
        dnnl::softmax_forward::primitive_desc pd(
            eng, dnnl::prop_kind::forward_inference, dnnl::algorithm::softmax_accurate, md, md, 1);
        dnnl::softmax_forward prim(pd);
        auto src_m = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, dx.data);
        auto dst_m = dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);
        std::unordered_map<int, dnnl::memory> args = {{DNNL_ARG_SRC, src_m}, {DNNL_ARG_DST, dst_m}};

        auto t_dnn = rt.measure_dnn_prim(c.reps, prim, args);
        std::string path;
        auto t_aur = rt.measure_aur_l0(c.reps, [&](ze_command_list_handle_t cl) {
            return detail::append_softmax_bf16_l0(ctx, cl, dx, do_aur);
        }, path, false);
        auto acc = verify_full_bf16(ctx, do_aur.data, do_dnn.data, n, 2e-2, 2e-2);
        const double bytes = 2.0 * n * 2.0;
        rt.record("SOFTMAX_BF16", c.label, t_dnn, t_aur, bytes, "GB/s", pd.impl_info_str(), path, acc);
    }
}

// =========================================================================
// 4. Generic Reduction vs oneDNN reduction
// =========================================================================
void bench_reduction(AuditRuntime& rt, DeviceArena& arena) {
    std::printf("\n=== [4] Reduction (Sum/Mean/Max vs oneDNN reduction) ===\n");
    struct Case {
        const char* label;
        std::vector<int64_t> shape;
        int axis;
        ReduceOp op;
        int reps;
        bool is_bf16;
    };
    const Case cases[] = {
        {"RED_BF16 2048x4096 ax1 Sum",     {2048, 4096},   1, ReduceOp::Sum,  20, true},
        {"RED_BF16 2048x4096 ax1 Mean",    {2048, 4096},   1, ReduceOp::Mean, 20, true},
        {"RED_BF16 2048x4096 ax1 Max",     {2048, 4096},   1, ReduceOp::Max,  20, true},
        {"RED_BF16 1024x4096 ax0 Mean",    {1024, 4096},   0, ReduceOp::Mean, 20, true},
        {"RED_F32  2048x4096 ax1 Sum",     {2048, 4096},   1, ReduceOp::Sum,  15, false},
        {"RED_F32  1024x4096 ax0 Mean",    {1024, 4096},   0, ReduceOp::Mean, 15, false},
        {"RED_F32  64x128x512 ax1 Max",    {64, 128, 512}, 1, ReduceOp::Max,  15, false},
    };
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;
    auto& ctx = rt.ctx;
    auto& eng = rt.eng;

    for (const auto& c : cases) {
        if (!rt.cfg.match_filter(c.label)) continue;
        arena.reset();
        const int ndim = static_cast<int>(c.shape.size());
        size_t n_in = 1;
        dnnl::memory::dims src_dims, dst_dims;
        for (int i = 0; i < ndim; ++i) {
            n_in *= static_cast<size_t>(c.shape[i]);
            src_dims.push_back(c.shape[i]);
            dst_dims.push_back(i == c.axis ? 1 : c.shape[i]);
        }
        const size_t n_out = n_in / static_cast<size_t>(c.shape[c.axis]);
        const tag ttag = (ndim == 2) ? tag::ab : tag::abc;
        const dnnl::algorithm alg =
            (c.op == ReduceOp::Sum) ? dnnl::algorithm::reduction_sum :
            (c.op == ReduceOp::Mean) ? dnnl::algorithm::reduction_mean :
            (c.op == ReduceOp::Max) ? dnnl::algorithm::reduction_max :
                                      dnnl::algorithm::reduction_min;

        const size_t eb = c.is_bf16 ? 2 : 4;
        auto mk_in = [&](void* p, DType d) {
            if (ndim == 2) return TensorView::make_2d(p, c.shape[0], c.shape[1], d);
            return TensorView::make_3d(p, c.shape[0], c.shape[1], c.shape[2], d);
        };

        auto din = mk_in(arena.allocate(n_in * eb), c.is_bf16 ? DType::BF16 : DType::F32);
        auto do_aur = TensorView::make_1d(arena.allocate(n_out * eb), static_cast<int64_t>(n_out), din.dtype);
        auto do_dnn = TensorView::make_1d(arena.allocate(n_out * eb), static_cast<int64_t>(n_out), din.dtype);

        if (c.is_bf16) {
            std::vector<bf16> hx(std::min<size_t>(n_in, 1 << 20));
            fill_bf16(hx, 61 + static_cast<uint32_t>(n_out), -0.5f, 0.5f);
            tile_copy_bf16(ctx, din.data, hx, n_in);
        } else {
            std::vector<float> hx(std::min<size_t>(n_in, 1 << 20));
            fill_f32(hx, 62 + static_cast<uint32_t>(n_out), -0.5f, 0.5f);
            tile_copy_f32(ctx, din.data, hx, n_in);
        }

        auto ddt = c.is_bf16 ? dt::bf16 : dt::f32;
        auto src_md = dnnl::memory::desc(src_dims, ddt, ttag);
        auto dst_md = dnnl::memory::desc(dst_dims, ddt, ttag);
        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        dnnl::reduction::primitive_desc pd(eng, alg, src_md, dst_md, 0.0f, 0.0f, attr);
        dnnl::reduction prim(pd);
        auto sp_md = pd.scratchpad_desc();
        void* sp_ptr = sp_md.get_size() > 0 ? arena.allocate(sp_md.get_size(), 256) : nullptr;
        auto src_m = dnnl::sycl_interop::make_memory(src_md, eng, dnnl::sycl_interop::memory_kind::usm, din.data);
        auto dst_m = dnnl::sycl_interop::make_memory(dst_md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);
        auto sp_m = dnnl::sycl_interop::make_memory(sp_md, eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);
        std::unordered_map<int, dnnl::memory> args = {
            {DNNL_ARG_SRC, src_m}, {DNNL_ARG_DST, dst_m}, {DNNL_ARG_SCRATCHPAD, sp_m}};

        auto t_dnn = rt.measure_dnn_prim(c.reps, prim, args);
        std::string path;
        auto t_aur = rt.measure_aur_l0(c.reps, [&](ze_command_list_handle_t cl) {
            return c.is_bf16 ? detail::append_reduce_bf16_l0(ctx, cl, din, do_aur, c.axis, c.op)
                             : detail::append_reduce_f32_l0(ctx, cl, din, do_aur, c.axis, c.op);
        }, path, false);
        auto acc = c.is_bf16 ? verify_full_bf16(ctx, do_aur.data, do_dnn.data, n_out, 5e-2, 3e-2)
                             : verify_full_f32(ctx, do_aur.data, do_dnn.data, n_out, 1e-3, 5e-4);
        const double bytes = static_cast<double>(n_in + n_out) * static_cast<double>(eb);
        rt.record("REDUCTION", c.label, t_dnn, t_aur, bytes, "GB/s", pd.impl_info_str(), path, acc);
    }
}

// =========================================================================
// 5. Transpose / Permute / Cast vs oneDNN reorder
// =========================================================================
void bench_reorder_glue(AuditRuntime& rt, DeviceArena& arena) {
    std::printf("\n=== [5] Transpose 2D / Permute / Cast (vs oneDNN reorder) ===\n");
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;
    auto& ctx = rt.ctx;
    auto& eng = rt.eng;

    // 5a. 2D Transpose
    {
        struct Case { const char* label; int M, N, reps; bool is_bf16; };
        const Case cases[] = {
            {"TR2D_BF16 4096x4096",    4096, 4096, 15, true},
            {"TR2D_F32  4096x4096",    4096, 4096, 10, false},
        };
        for (const auto& c : cases) {
            if (!rt.cfg.match_filter(c.label)) continue;
            arena.reset();
            const size_t n = static_cast<size_t>(c.M) * c.N;
            const size_t eb = c.is_bf16 ? 2 : 4;
            const DType adt = c.is_bf16 ? DType::BF16 : DType::F32;
            const dt ddt = c.is_bf16 ? dt::bf16 : dt::f32;
            auto din = TensorView::make_2d(arena.allocate(n * eb), c.M, c.N, adt);
            auto do_aur = TensorView::make_2d(arena.allocate(n * eb), c.N, c.M, adt);
            auto do_dnn = TensorView::make_2d(arena.allocate(n * eb), c.N, c.M, adt);
            if (c.is_bf16) { std::vector<bf16> h(1 << 20); fill_bf16(h, 71); tile_copy_bf16(ctx, din.data, h, n); }
            else { std::vector<float> h(1 << 20); fill_f32(h, 72); tile_copy_f32(ctx, din.data, h, n); }

            auto src_md = dnnl::memory::desc({c.M, c.N}, ddt, tag::ab);
            auto dst_md = dnnl::memory::desc({c.M, c.N}, ddt, tag::ba);
            dnnl::reorder::primitive_desc pd(eng, src_md, eng, dst_md);
            dnnl::reorder prim(pd);
            auto src_m = dnnl::sycl_interop::make_memory(src_md, eng, dnnl::sycl_interop::memory_kind::usm, din.data);
            auto dst_m = dnnl::sycl_interop::make_memory(dst_md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);
            std::unordered_map<int, dnnl::memory> args = {{DNNL_ARG_FROM, src_m}, {DNNL_ARG_TO, dst_m}};

            auto t_dnn = rt.measure_dnn_prim(c.reps, prim, args);
            std::string path;
            auto t_aur = rt.measure_aur_l0(c.reps, [&](ze_command_list_handle_t cl) {
                return detail::append_transpose_2d_l0(ctx, cl, din, do_aur);
            }, path, false);
            auto acc = verify_full_bytes(ctx, do_aur.data, do_dnn.data, n * eb);
            rt.record("TRANSPOSE_2D", c.label, t_dnn, t_aur, 2.0 * n * eb, "GB/s", pd.impl_info_str(), path, acc);
        }
    }

    // 5b. NCHW <-> NHWC & BSHD <-> BHSD
    {
        struct Case {
            const char* label;
            std::vector<int64_t> in_sh;
            std::vector<int> perm;
            tag src_tag;
            tag dst_tag;
            int reps;
            bool is_bf16;
        };
        const Case cases[] = {
            {"NCHW->NHWC 16x256x56x56 BF16", {16, 256, 56, 56}, {0, 2, 3, 1}, tag::nchw, tag::nhwc, 10, true},
            {"NHWC->NCHW 16x56x56x256 BF16", {16, 56, 56, 256}, {0, 3, 1, 2}, tag::nhwc, tag::nchw, 10, true},
            {"NCHW->NHWC 8x256x56x56 F32",   {8, 256, 56, 56},  {0, 2, 3, 1}, tag::nchw, tag::nhwc, 10, false},
            {"BSHD->BHSD 8x1024x32x128 B16", {8, 1024, 32, 128},{0, 2, 1, 3}, tag::abcd, tag::acbd, 10, true},
        };
        for (const auto& c : cases) {
            if (!rt.cfg.match_filter(c.label)) continue;
            arena.reset();
            const size_t n = static_cast<size_t>(c.in_sh[0] * c.in_sh[1] * c.in_sh[2] * c.in_sh[3]);
            const size_t eb = c.is_bf16 ? 2 : 4;
            const DType adt = c.is_bf16 ? DType::BF16 : DType::F32;
            const dt ddt = c.is_bf16 ? dt::bf16 : dt::f32;
            std::vector<int64_t> out_sh(4);
            for (int i = 0; i < 4; ++i) out_sh[i] = c.in_sh[c.perm[i]];

            auto din = TensorView::make_4d(arena.allocate(n * eb), c.in_sh[0], c.in_sh[1], c.in_sh[2], c.in_sh[3], adt);
            auto do_aur = TensorView::make_4d(arena.allocate(n * eb), out_sh[0], out_sh[1], out_sh[2], out_sh[3], adt);
            auto do_dnn = TensorView::make_4d(arena.allocate(n * eb), out_sh[0], out_sh[1], out_sh[2], out_sh[3], adt);
            if (c.is_bf16) { std::vector<bf16> h(1 << 20); fill_bf16(h, 73); tile_copy_bf16(ctx, din.data, h, n); }
            else { std::vector<float> h(1 << 20); fill_f32(h, 74); tile_copy_f32(ctx, din.data, h, n); }

            dnnl::memory::dims logical_dims = (c.src_tag == tag::nhwc)
                ? dnnl::memory::dims{c.in_sh[0], c.in_sh[3], c.in_sh[1], c.in_sh[2]}
                : dnnl::memory::dims{c.in_sh[0], c.in_sh[1], c.in_sh[2], c.in_sh[3]};
            auto src_md = dnnl::memory::desc(logical_dims, ddt, c.src_tag);
            auto dst_md = dnnl::memory::desc(logical_dims, ddt, c.dst_tag);
            dnnl::reorder::primitive_desc pd(eng, src_md, eng, dst_md);
            dnnl::reorder prim(pd);
            auto src_m = dnnl::sycl_interop::make_memory(src_md, eng, dnnl::sycl_interop::memory_kind::usm, din.data);
            auto dst_m = dnnl::sycl_interop::make_memory(dst_md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);
            std::unordered_map<int, dnnl::memory> args = {{DNNL_ARG_FROM, src_m}, {DNNL_ARG_TO, dst_m}};

            auto t_dnn = rt.measure_dnn_prim(c.reps, prim, args);
            std::string path;
            auto t_aur = rt.measure_aur_l0(c.reps, [&](ze_command_list_handle_t cl) {
                return detail::append_permute_l0(ctx, cl, din, do_aur, c.perm);
            }, path, false);
            auto acc = verify_full_bytes(ctx, do_aur.data, do_dnn.data, n * eb);
            rt.record("PERMUTE", c.label, t_dnn, t_aur, 2.0 * n * eb, "GB/s", pd.impl_info_str(), path, acc);
        }
    }

    // 5c. Cast F32 <-> BF16
    {
        struct Case { const char* label; int64_t n; int reps; bool f32_to_bf16; };
        const Case cases[] = {
            {"CAST F32->BF16 (16M)",  16LL * 1024 * 1024, 15, true},
            {"CAST BF16->F32 (16M)",  16LL * 1024 * 1024, 15, false},
        };
        for (const auto& c : cases) {
            if (!rt.cfg.match_filter(c.label)) continue;
            arena.reset();
            const size_t n = static_cast<size_t>(c.n);
            const DType src_adt = c.f32_to_bf16 ? DType::F32 : DType::BF16;
            const DType dst_adt = c.f32_to_bf16 ? DType::BF16 : DType::F32;
            const dt src_ddt = c.f32_to_bf16 ? dt::f32 : dt::bf16;
            const dt dst_ddt = c.f32_to_bf16 ? dt::bf16 : dt::f32;
            auto din = TensorView::make_1d(arena.allocate(n * dtype_size(src_adt)), c.n, src_adt);
            auto do_aur = TensorView::make_1d(arena.allocate(n * dtype_size(dst_adt)), c.n, dst_adt);
            auto do_dnn = TensorView::make_1d(arena.allocate(n * dtype_size(dst_adt)), c.n, dst_adt);
            if (c.f32_to_bf16) { std::vector<float> h(1 << 20); fill_f32(h, 81); tile_copy_f32(ctx, din.data, h, n); }
            else { std::vector<bf16> h(1 << 20); fill_bf16(h, 82); tile_copy_bf16(ctx, din.data, h, n); }

            auto src_md = dnnl::memory::desc({c.n}, src_ddt, tag::a);
            auto dst_md = dnnl::memory::desc({c.n}, dst_ddt, tag::a);
            dnnl::reorder::primitive_desc pd(eng, src_md, eng, dst_md);
            dnnl::reorder prim(pd);
            auto src_m = dnnl::sycl_interop::make_memory(src_md, eng, dnnl::sycl_interop::memory_kind::usm, din.data);
            auto dst_m = dnnl::sycl_interop::make_memory(dst_md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);
            std::unordered_map<int, dnnl::memory> args = {{DNNL_ARG_FROM, src_m}, {DNNL_ARG_TO, dst_m}};

            auto t_dnn = rt.measure_dnn_prim(c.reps, prim, args);
            std::string path;
            auto t_aur = rt.measure_aur_l0(c.reps, [&](ze_command_list_handle_t cl) {
                return detail::append_cast_tensor_l0(ctx, cl, din, do_aur);
            }, path, false);
            auto acc = c.f32_to_bf16 ? verify_full_bf16(ctx, do_aur.data, do_dnn.data, n, 1e-3, 1e-2)
                                     : verify_full_f32(ctx, do_aur.data, do_dnn.data, n, 1e-6, 1e-6);
            const double bytes = static_cast<double>(n) * (dtype_size(src_adt) + dtype_size(dst_adt));
            rt.record("CAST", c.label, t_dnn, t_aur, bytes, "GB/s", pd.impl_info_str(), path, acc);
        }
    }
}

// =========================================================================
// 6. Concat vs oneDNN concat
// =========================================================================
void bench_concat(AuditRuntime& rt, DeviceArena& arena) {
    std::printf("\n=== [6] Concat (vs oneDNN concat) ===\n");
    struct Case {
        const char* label;
        std::vector<int64_t> base_shape;
        int axis;
        std::vector<int64_t> ax_sizes;
        int reps;
        bool is_bf16;
    };
    const Case cases[] = {
        {"CAT2 BF16 16x(128+128)x56x56", {16, 0, 56, 56}, 1, {128, 128},       15, true},
        {"CAT4 BF16 16x(64*4)x56x56",    {16, 0, 56, 56}, 1, {64, 64, 64, 64}, 15, true},
        {"CAT2 F32  2048x(2048+2048)",   {2048, 0},       1, {2048, 2048},     15, false},
        {"CAT3 BF16 32x1024x(256*3)",    {32, 1024, 0},   2, {256, 256, 256},  15, true},
    };
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;
    auto& ctx = rt.ctx;
    auto& eng = rt.eng;

    for (const auto& c : cases) {
        if (!rt.cfg.match_filter(c.label)) continue;
        arena.reset();
        const int ndim = static_cast<int>(c.base_shape.size());
        const size_t eb = c.is_bf16 ? 2 : 4;
        const DType adt = c.is_bf16 ? DType::BF16 : DType::F32;
        const dt ddt = c.is_bf16 ? dt::bf16 : dt::f32;
        const tag ttag = (ndim == 2) ? tag::ab : (ndim == 3 ? tag::abc : tag::nchw);

        auto mk = [&](void* p, const std::vector<int64_t>& sh) {
            if (ndim == 2) return TensorView::make_2d(p, sh[0], sh[1], adt);
            if (ndim == 3) return TensorView::make_3d(p, sh[0], sh[1], sh[2], adt);
            return TensorView::make_4d(p, sh[0], sh[1], sh[2], sh[3], adt);
        };

        std::vector<TensorView> ins;
        std::vector<dnnl::memory::desc> src_mds;
        std::vector<dnnl::memory> src_mems;
        int64_t sum_ax = 0;
        std::vector<bf16> hbf(1 << 20);
        std::vector<float> hf(1 << 20);
        if (c.is_bf16) fill_bf16(hbf, 91);
        else fill_f32(hf, 92);

        for (size_t k = 0; k < c.ax_sizes.size(); ++k) {
            auto sh = c.base_shape;
            sh[c.axis] = c.ax_sizes[k];
            sum_ax += c.ax_sizes[k];
            size_t num = 1;
            dnnl::memory::dims d;
            for (auto v : sh) { num *= static_cast<size_t>(v); d.push_back(v); }
            auto tv = mk(arena.allocate(num * eb), sh);
            if (c.is_bf16) tile_copy_bf16(ctx, tv.data, hbf, num);
            else tile_copy_f32(ctx, tv.data, hf, num);
            ins.push_back(tv);
            auto md = dnnl::memory::desc(d, ddt, ttag);
            src_mds.push_back(md);
            src_mems.push_back(dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, tv.data));
        }

        auto out_sh = c.base_shape;
        out_sh[c.axis] = sum_ax;
        size_t out_num = 1;
        dnnl::memory::dims out_d;
        for (auto v : out_sh) { out_num *= static_cast<size_t>(v); out_d.push_back(v); }
        auto do_aur = mk(arena.allocate(out_num * eb), out_sh);
        auto do_dnn = mk(arena.allocate(out_num * eb), out_sh);

        auto dst_md = dnnl::memory::desc(out_d, ddt, ttag);
        dnnl::concat::primitive_desc pd(eng, dst_md, c.axis, src_mds);
        dnnl::concat prim(pd);
        auto dst_m = dnnl::sycl_interop::make_memory(dst_md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);
        std::unordered_map<int, dnnl::memory> args = {{DNNL_ARG_DST, dst_m}};
        for (int k = 0; k < static_cast<int>(src_mems.size()); ++k) {
            args[DNNL_ARG_MULTIPLE_SRC + k] = src_mems[k];
        }

        auto t_dnn = rt.measure_dnn_prim(c.reps, prim, args);
        std::string path;
        auto t_aur = rt.measure_aur_l0(c.reps, [&](ze_command_list_handle_t cl) {
            return detail::append_concat_l0(ctx, cl, ins, do_aur, c.axis);
        }, path, false);
        auto acc = verify_full_bytes(ctx, do_aur.data, do_dnn.data, out_num * eb);
        rt.record("CONCAT", c.label, t_dnn, t_aur, 2.0 * out_num * eb, "GB/s", pd.impl_info_str(), path, acc);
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
        std::printf("  Aurex Module-2 (Norm/Softmax/Reduce/TensorGlue) vs Intel oneDNN %d.%d.%d (Intel Arc A770)\n",
                    ver->major, ver->minor, ver->patch);
        std::printf("  Device: %s | EUs=%u | ComputeOrd=%u | CopyOrd=%u | TimerHz=%llu\n",
                    info.name.c_str(), info.num_eus, info.compute_ordinal, info.copy_ordinal,
                    static_cast<unsigned long long>(info.timer_resolution_hz));
        std::printf("====================================================================================================\n");

        DeviceArena arena(ctx, 512 * 1024 * 1024);

        bench_layernorm(rt, arena);
        bench_groupnorm(rt, arena);
        if (!cfg.filter || std::strstr("GN_CTRL", cfg.filter)) {
            bench_groupnorm_layout_control(rt, arena);
        }
        bench_softmax_bf16(rt, arena);
        bench_reduction(rt, arena);
        bench_reorder_glue(rt, arena);
        bench_concat(rt, arena);

        const int rc = rt.print_scoreboard();
        std::printf("\n=== Kernel Hardware Diagnostics (spillMemSize / localMemSize) ===\n");
        ctx.dump_kernel_diagnostics();
        return rc;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
