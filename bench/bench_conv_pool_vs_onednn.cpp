#include "aurex/aurex.hpp"
#include "aurex/ops_conv_pool.hpp"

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
    std::uniform_real_distribution<float> d(-0.35f, 0.35f);
    for (auto& x : v) x = bf16(d(rng));
}

void fill_f32(std::vector<float>& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-0.5f, 0.5f);
    for (auto& x : v) x = d(rng);
}

template <typename T>
void upload_tiled(Context& ctx, void* dst, size_t n, const std::vector<T>& pat) {
    for (size_t off = 0; off < n; off += pat.size()) {
        const size_t chunk = std::min(pat.size(), n - off);
        ctx.copy_sync(static_cast<T*>(dst) + off, pat.data(), chunk * sizeof(T));
    }
}

int verify_bf16_pair(Context& ctx, const TensorView& dA, const TensorView& dB, size_t n) {
    const size_t check_n = std::min<size_t>(n, 131072);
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

int verify_f32_pair(Context& ctx, const TensorView& dA, const TensorView& dB, size_t n) {
    const size_t check_n = std::min<size_t>(n, 131072);
    std::vector<float> ha(check_n), hb(check_n);
    ctx.copy_sync(ha.data(), dA.data, check_n * sizeof(float));
    ctx.copy_sync(hb.data(), dB.data, check_n * sizeof(float));
    int errs = 0;
    for (size_t i = 0; i < check_n; ++i) {
        const float a = ha[i], b = hb[i];
        if (!(std::abs(a - b) <= 3e-4f + 3e-4f * std::max(std::abs(a), std::abs(b))) || std::isnan(a)) ++errs;
    }
    return errs;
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

void record_row(const std::string& cat, const std::string& name,
                double onednn_us, double aurex_us,
                double work_units, const std::string& unit,
                const std::string& aurex_path, int errs) {
    const double m_dnn = (unit == "TFLOPS")
                             ? (work_units / (onednn_us * 1e6))
                             : (work_units / (onednn_us * 1e3));
    const double m_aur = (unit == "TFLOPS")
                             ? (work_units / (aurex_us * 1e6))
                             : (work_units / (aurex_us * 1e3));
    const double ratio = onednn_us / aurex_us;
    const char* tag = (ratio >= 1.03) ? "WIN " : (ratio <= 0.97 ? "LOSE" : "TIE ");
    std::printf("  %-30s | oneDNN %8.2f us (%6.2f %s) | Aurex %8.2f us (%6.2f %s) | %5.2fx [%s] err=%d | %s\n",
                name.c_str(), onednn_us, m_dnn, unit.c_str(),
                aurex_us, m_aur, unit.c_str(), ratio, tag, errs, aurex_path.c_str());
    g_results.push_back({cat, name, onednn_us, aurex_us, m_dnn, m_aur, unit, aurex_path, errs});
}

template <typename Fn>
double bench_l0_batched(Context& ctx, int reps, Fn&& append_once, std::string& path_out) {
    ze_command_list_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
    desc.commandQueueGroupOrdinal = ctx.compute_ordinal();
    desc.flags = 0;
    ze_command_list_handle_t cl = nullptr;
    ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &desc, &cl),
             "zeCommandListCreate");
    for (int r = 0; r < reps; ++r) {
        std::string p = append_once(cl);
        if (r == 0) path_out = std::move(p);
    }
    ze_check(zeCommandListClose(cl), "zeCommandListClose");
    const double t = median_us([&]() { ctx.execute_command_list(cl, true); }, 3, 10) / reps;
    ze_check(zeCommandListDestroy(cl), "zeCommandListDestroy");
    return t;
}

void append_onednn_act(dnnl::primitive_attr& attr, ActKind act) {
    if (act == ActKind::None) return;
    dnnl::post_ops pops;
    switch (act) {
        case ActKind::ReLU: pops.append_eltwise(dnnl::algorithm::eltwise_relu, 0.0f, 0.0f); break;
        case ActKind::SiLU: pops.append_eltwise(dnnl::algorithm::eltwise_swish, 1.0f, 0.0f); break;
        case ActKind::GELU: pops.append_eltwise(dnnl::algorithm::eltwise_gelu_tanh, 0.0f, 0.0f); break;
        case ActKind::GELUErf: pops.append_eltwise(dnnl::algorithm::eltwise_gelu_erf, 0.0f, 0.0f); break;
        case ActKind::Sigmoid: pops.append_eltwise(dnnl::algorithm::eltwise_logistic, 0.0f, 0.0f); break;
        case ActKind::Tanh: pops.append_eltwise(dnnl::algorithm::eltwise_tanh, 0.0f, 0.0f); break;
        default: break;
    }
    if (pops.len() > 0) attr.set_post_ops(pops);
}

// =========================================================================
// 1. Conv2D BF16 Benchmark (YOLO / Vision / Depthwise / Audio Frontend)
// =========================================================================
void bench_conv2d(Context& ctx, dnnl::engine& eng, dnnl::stream& strm, DeviceArena& arena) {
    std::printf("\n=== [1] Conv2D BF16 (NCHW Zero-Prepack, Steady-State Batched) ===\n");
    struct Case {
        const char* label;
        int N, C_in, H, W, C_out, KH, KW;
        Conv2dParams p;
        bool use_bias;
        int reps;
    };
    const Case cases[] = {
        {"1x64x160x160 3x3s1->64",      1,  64, 160, 160,  64, 3, 3, {1,1,1,1,1,1,1,ActKind::None}, false, 10},
        {"1x128x80x80 3x3s2->256",      1, 128,  80,  80, 256, 3, 3, {2,2,1,1,1,1,1,ActKind::None}, false, 10},
        {"1x256x40x40 1x1->256",        1, 256,  40,  40, 256, 1, 1, {1,1,0,0,1,1,1,ActKind::None}, false, 20},
        {"1x256x80x80 3x3s1+BiSiLU",    1, 256,  80,  80, 256, 3, 3, {1,1,1,1,1,1,1,ActKind::SiLU}, true,   6},
        {"1x128x80x80 DW 3x3s1",        1, 128,  80,  80, 128, 3, 3, {1,1,1,1,1,1,128,ActKind::None}, false, 30},
        {"1x1x80x300 3x3s2+GELU->64",   1,   1,  80, 300,  64, 3, 3, {2,2,1,1,1,1,1,ActKind::GELU}, true,  30},
    };

    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    for (const auto& c : cases) {
        arena.reset();
        const int OH = conv_out_dim(c.H, c.KH, c.p.stride_h, c.p.pad_h, c.p.pad_h, c.p.dilation_h);
        const int OW = conv_out_dim(c.W, c.KW, c.p.stride_w, c.p.pad_w, c.p.pad_w, c.p.dilation_w);
        const int ic_g = c.C_in / c.p.groups;
        const size_t n_in = static_cast<size_t>(c.N) * c.C_in * c.H * c.W;
        const size_t n_w = static_cast<size_t>(c.C_out) * ic_g * c.KH * c.KW;
        const size_t n_out = static_cast<size_t>(c.N) * c.C_out * OH * OW;

        std::vector<bf16> pat_in(std::min<size_t>(n_in, 1 << 18));
        std::vector<bf16> pat_w(std::min<size_t>(n_w, 1 << 18));
        std::vector<bf16> h_b(c.C_out);
        fill_bf16(pat_in, 101 + c.C_in);
        fill_bf16(pat_w, 102 + c.C_out);
        fill_bf16(h_b, 103 + c.H);

        auto din = TensorView::make_4d(arena.allocate(n_in * 2), c.N, c.C_in, c.H, c.W, DType::BF16);
        auto dw = TensorView::make_4d(arena.allocate(n_w * 2), c.C_out, ic_g, c.KH, c.KW, DType::BF16);
        auto db = TensorView::make_1d(arena.allocate(c.C_out * 2), c.C_out, DType::BF16);
        auto do_aur = TensorView::make_4d(arena.allocate(n_out * 2), c.N, c.C_out, OH, OW, DType::BF16);
        auto do_dnn = TensorView::make_4d(arena.allocate(n_out * 2), c.N, c.C_out, OH, OW, DType::BF16);
        upload_tiled(ctx, din.data, n_in, pat_in);
        upload_tiled(ctx, dw.data, n_w, pat_w);
        ctx.copy_sync(db.data, h_b.data(), db.nbytes());

        auto src_md = dnnl::memory::desc({c.N, c.C_in, c.H, c.W}, dt::bf16, tag::nchw);
        auto dst_md = dnnl::memory::desc({c.N, c.C_out, OH, OW}, dt::bf16, tag::nchw);
        auto wei_md = (c.p.groups == 1)
                          ? dnnl::memory::desc({c.C_out, c.C_in, c.KH, c.KW}, dt::bf16, tag::oihw)
                          : dnnl::memory::desc({c.p.groups, c.C_out / c.p.groups, ic_g, c.KH, c.KW},
                                               dt::bf16, tag::goihw);
        auto bias_md = dnnl::memory::desc({c.C_out}, dt::bf16, tag::a);

        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        append_onednn_act(attr, c.p.act);

        dnnl::convolution_forward::primitive_desc pd =
            c.use_bias
                ? dnnl::convolution_forward::primitive_desc(
                      eng, dnnl::prop_kind::forward_inference, dnnl::algorithm::convolution_direct,
                      src_md, wei_md, bias_md, dst_md,
                      {c.p.stride_h, c.p.stride_w}, {c.p.pad_h, c.p.pad_w}, {c.p.pad_h, c.p.pad_w}, attr)
                : dnnl::convolution_forward::primitive_desc(
                      eng, dnnl::prop_kind::forward_inference, dnnl::algorithm::convolution_direct,
                      src_md, wei_md, dst_md,
                      {c.p.stride_h, c.p.stride_w}, {c.p.pad_h, c.p.pad_w}, {c.p.pad_h, c.p.pad_w}, attr);
        dnnl::convolution_forward prim(pd);

        auto sp_md = pd.scratchpad_desc();
        void* sp_ptr = sp_md.get_size() > 0 ? arena.allocate(sp_md.get_size(), 256) : nullptr;
        auto src_m = dnnl::sycl_interop::make_memory(src_md, eng, dnnl::sycl_interop::memory_kind::usm, din.data);
        auto wei_m = dnnl::sycl_interop::make_memory(wei_md, eng, dnnl::sycl_interop::memory_kind::usm, dw.data);
        auto dst_m = dnnl::sycl_interop::make_memory(dst_md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);
        auto sp_m = dnnl::sycl_interop::make_memory(sp_md, eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);
        auto bi_m = dnnl::sycl_interop::make_memory(bias_md, eng, dnnl::sycl_interop::memory_kind::usm, db.data);
        std::unordered_map<int, dnnl::memory> args = {
            {DNNL_ARG_SRC, src_m}, {DNNL_ARG_WEIGHTS, wei_m},
            {DNNL_ARG_DST, dst_m}, {DNNL_ARG_SCRATCHPAD, sp_m}};
        if (c.use_bias) args[DNNL_ARG_BIAS] = bi_m;

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r) prim.execute(strm, args);
            strm.wait();
        }, 3, 10) / c.reps;

        std::string path;
        const double t_aur = bench_l0_batched(ctx, c.reps, [&](ze_command_list_handle_t cl) {
            return detail::append_conv2d_bf16_l0(ctx, cl, din, dw, c.use_bias ? &db : nullptr, do_aur, c.p);
        }, path);

        const int errs = verify_bf16_pair(ctx, do_aur, do_dnn, n_out);
        if (c.p.groups == c.C_in) {
            const double bytes = static_cast<double>(n_in + n_w + n_out) * 2.0;
            record_row("CONV2D_DW", c.label, t_dnn, t_aur, bytes, "GB/s", path, errs);
        } else {
            const double flops = 2.0 * c.N * c.C_out * OH * OW * ic_g * c.KH * c.KW;
            record_row("CONV2D_BF16", c.label, t_dnn, t_aur, flops, "TFLOPS", path, errs);
        }
    }
}

// =========================================================================
// 2. Conv1D BF16 Benchmark (Standard + Causal Depthwise)
// =========================================================================
void bench_conv1d(Context& ctx, dnnl::engine& eng, dnnl::stream& strm, DeviceArena& arena) {
    std::printf("\n=== [2] Conv1D BF16 (NCW Standard + Causal Depthwise) ===\n");
    struct Case {
        const char* label;
        int N, C_in, L, C_out, K;
        Conv1dParams p;
        int reps;
    };
    const Case cases[] = {
        {"1x256x1024 K=3s1p1->256",       1, 256, 1024, 256, 3, {1, 1, 1, 1, 1, ActKind::None}, 20},
        {"1x512x1024 DW K=7 Causal",      1, 512, 1024, 512, 7, {1, 6, 0, 1, 512, ActKind::SiLU}, 30},
    };
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    for (const auto& c : cases) {
        arena.reset();
        const int OL = conv_out_dim(c.L, c.K, c.p.stride, c.p.pad_left, c.p.pad_right, c.p.dilation);
        const int ic_g = c.C_in / c.p.groups;
        const size_t n_in = static_cast<size_t>(c.N) * c.C_in * c.L;
        const size_t n_w = static_cast<size_t>(c.C_out) * ic_g * c.K;
        const size_t n_out = static_cast<size_t>(c.N) * c.C_out * OL;

        std::vector<bf16> pat_in(std::min<size_t>(n_in, 1 << 18));
        std::vector<bf16> pat_w(std::min<size_t>(n_w, 1 << 18));
        fill_bf16(pat_in, 201 + c.C_in);
        fill_bf16(pat_w, 202 + c.K);

        auto din = TensorView::make_3d(arena.allocate(n_in * 2), c.N, c.C_in, c.L, DType::BF16);
        auto dw = TensorView::make_3d(arena.allocate(n_w * 2), c.C_out, ic_g, c.K, DType::BF16);
        auto do_aur = TensorView::make_3d(arena.allocate(n_out * 2), c.N, c.C_out, OL, DType::BF16);
        auto do_dnn = TensorView::make_3d(arena.allocate(n_out * 2), c.N, c.C_out, OL, DType::BF16);
        upload_tiled(ctx, din.data, n_in, pat_in);
        upload_tiled(ctx, dw.data, n_w, pat_w);

        auto src_md = dnnl::memory::desc({c.N, c.C_in, c.L}, dt::bf16, tag::ncw);
        auto dst_md = dnnl::memory::desc({c.N, c.C_out, OL}, dt::bf16, tag::ncw);
        auto wei_md = (c.p.groups == 1)
                          ? dnnl::memory::desc({c.C_out, c.C_in, c.K}, dt::bf16, tag::oiw)
                          : dnnl::memory::desc({c.p.groups, c.C_out / c.p.groups, ic_g, c.K},
                                               dt::bf16, tag::goiw);
        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        append_onednn_act(attr, c.p.act);

        dnnl::convolution_forward::primitive_desc pd(
            eng, dnnl::prop_kind::forward_inference, dnnl::algorithm::convolution_direct,
            src_md, wei_md, dst_md, {c.p.stride}, {c.p.pad_left}, {c.p.pad_right}, attr);
        dnnl::convolution_forward prim(pd);
        auto sp_md = pd.scratchpad_desc();
        void* sp_ptr = sp_md.get_size() > 0 ? arena.allocate(sp_md.get_size(), 256) : nullptr;
        auto src_m = dnnl::sycl_interop::make_memory(src_md, eng, dnnl::sycl_interop::memory_kind::usm, din.data);
        auto wei_m = dnnl::sycl_interop::make_memory(wei_md, eng, dnnl::sycl_interop::memory_kind::usm, dw.data);
        auto dst_m = dnnl::sycl_interop::make_memory(dst_md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);
        auto sp_m = dnnl::sycl_interop::make_memory(sp_md, eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r)
                prim.execute(strm, {{DNNL_ARG_SRC, src_m}, {DNNL_ARG_WEIGHTS, wei_m},
                                    {DNNL_ARG_DST, dst_m}, {DNNL_ARG_SCRATCHPAD, sp_m}});
            strm.wait();
        }, 3, 10) / c.reps;

        std::string path;
        const double t_aur = bench_l0_batched(ctx, c.reps, [&](ze_command_list_handle_t cl) {
            return detail::append_conv1d_bf16_l0(ctx, cl, din, dw, nullptr, do_aur, c.p);
        }, path);

        const int errs = verify_bf16_pair(ctx, do_aur, do_dnn, n_out);
        if (c.p.groups == c.C_in) {
            const double bytes = static_cast<double>(n_in + n_w + n_out) * 2.0;
            record_row("CONV1D_DW", c.label, t_dnn, t_aur, bytes, "GB/s", path, errs);
        } else {
            const double flops = 2.0 * c.N * c.C_out * OL * ic_g * c.K;
            record_row("CONV1D_BF16", c.label, t_dnn, t_aur, flops, "TFLOPS", path, errs);
        }
    }
}

// =========================================================================
// 3. Deconv2D (ConvTranspose2D) BF16 Benchmark
// =========================================================================
void bench_deconv2d(Context& ctx, dnnl::engine& eng, dnnl::stream& strm, DeviceArena& arena) {
    std::printf("\n=== [3] Deconv2D (ConvTranspose2D) BF16 (NCHW / IOHW) ===\n");
    struct Case {
        const char* label;
        int N, C_in, H, W, C_out, KH, KW;
        ConvTranspose2dParams p;
        int reps;
    };
    const Case cases[] = {
        {"1x128x40x40 4x4s2p1->64",   1, 128, 40, 40, 64, 4, 4, {2,2,1,1,0,0,1,1,1,ActKind::None}, 10},
        {"1x64x80x80 4x4s2p1->64",    1,  64, 80, 80, 64, 4, 4, {2,2,1,1,0,0,1,1,1,ActKind::ReLU}, 10},
    };
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    for (const auto& c : cases) {
        arena.reset();
        const int OH = conv_transpose_out_dim(c.H, c.KH, c.p.stride_h, c.p.pad_h, c.p.output_pad_h, c.p.dilation_h);
        const int OW = conv_transpose_out_dim(c.W, c.KW, c.p.stride_w, c.p.pad_w, c.p.output_pad_w, c.p.dilation_w);
        const size_t n_in = static_cast<size_t>(c.N) * c.C_in * c.H * c.W;
        const size_t n_w = static_cast<size_t>(c.C_in) * c.C_out * c.KH * c.KW;
        const size_t n_out = static_cast<size_t>(c.N) * c.C_out * OH * OW;

        std::vector<bf16> pat_in(std::min<size_t>(n_in, 1 << 18));
        std::vector<bf16> pat_w(std::min<size_t>(n_w, 1 << 18));
        fill_bf16(pat_in, 301 + c.H);
        fill_bf16(pat_w, 302 + c.C_out);

        auto din = TensorView::make_4d(arena.allocate(n_in * 2), c.N, c.C_in, c.H, c.W, DType::BF16);
        auto dw = TensorView::make_4d(arena.allocate(n_w * 2), c.C_in, c.C_out, c.KH, c.KW, DType::BF16);
        auto do_aur = TensorView::make_4d(arena.allocate(n_out * 2), c.N, c.C_out, OH, OW, DType::BF16);
        auto do_dnn = TensorView::make_4d(arena.allocate(n_out * 2), c.N, c.C_out, OH, OW, DType::BF16);
        upload_tiled(ctx, din.data, n_in, pat_in);
        upload_tiled(ctx, dw.data, n_w, pat_w);

        auto src_md = dnnl::memory::desc({c.N, c.C_in, c.H, c.W}, dt::bf16, tag::nchw);
        auto dst_md = dnnl::memory::desc({c.N, c.C_out, OH, OW}, dt::bf16, tag::nchw);
        // Logical dims {OC, IC, KH, KW}, physical layout IOHW matches Aurex/PyTorch zero-copy!
        auto wei_md = dnnl::memory::desc({c.C_out, c.C_in, c.KH, c.KW}, dt::bf16, tag::iohw);
        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        append_onednn_act(attr, c.p.act);

        dnnl::deconvolution_forward::primitive_desc pd(
            eng, dnnl::prop_kind::forward_inference, dnnl::algorithm::deconvolution_direct,
            src_md, wei_md, dst_md, {c.p.stride_h, c.p.stride_w},
            {c.p.pad_h, c.p.pad_w}, {c.p.pad_h - c.p.output_pad_h, c.p.pad_w - c.p.output_pad_w}, attr);
        dnnl::deconvolution_forward prim(pd);
        auto sp_md = pd.scratchpad_desc();
        void* sp_ptr = sp_md.get_size() > 0 ? arena.allocate(sp_md.get_size(), 256) : nullptr;
        auto src_m = dnnl::sycl_interop::make_memory(src_md, eng, dnnl::sycl_interop::memory_kind::usm, din.data);
        auto wei_m = dnnl::sycl_interop::make_memory(wei_md, eng, dnnl::sycl_interop::memory_kind::usm, dw.data);
        auto dst_m = dnnl::sycl_interop::make_memory(dst_md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);
        auto sp_m = dnnl::sycl_interop::make_memory(sp_md, eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r)
                prim.execute(strm, {{DNNL_ARG_SRC, src_m}, {DNNL_ARG_WEIGHTS, wei_m},
                                    {DNNL_ARG_DST, dst_m}, {DNNL_ARG_SCRATCHPAD, sp_m}});
            strm.wait();
        }, 3, 10) / c.reps;

        std::string path;
        const double t_aur = bench_l0_batched(ctx, c.reps, [&](ze_command_list_handle_t cl) {
            return detail::append_conv_transpose2d_bf16_l0(ctx, cl, din, dw, nullptr, do_aur, c.p);
        }, path);

        const int errs = verify_bf16_pair(ctx, do_aur, do_dnn, n_out);
        const double flops = 2.0 * c.N * c.C_in * c.H * c.W * c.C_out * c.KH * c.KW;
        record_row("DECONV2D_BF16", c.label, t_dnn, t_aur, flops, "TFLOPS", path, errs);
    }
}

// =========================================================================
// 4. Pooling 2D Benchmark (MaxPool2D & AvgPool2D)
// =========================================================================
void bench_pool2d(Context& ctx, dnnl::engine& eng, dnnl::stream& strm, DeviceArena& arena) {
    std::printf("\n=== [4] Pooling 2D (MaxPool2D / AvgPool2D Include & Exclude Pad) ===\n");
    struct Case {
        const char* label;
        int N, C, H, W;
        PoolKind kind;
        int kh, kw, sh, sw, ph, pw;
        bool is_bf16;
        int reps;
    };
    const Case cases[] = {
        {"Max 1x64x160x160 2x2s2 bf16",   1,  64, 160, 160, PoolKind::Max,           2, 2, 2, 2, 0, 0, true,  30},
        {"Max 1x256x40x40 5x5s1p2 bf16",  1, 256,  40,  40, PoolKind::Max,           5, 5, 1, 1, 2, 2, true,  30},
        {"AvgEx 1x128x80x80 3x3s2p1 bf",  1, 128,  80,  80, PoolKind::AvgExcludePad, 3, 3, 2, 2, 1, 1, true,  30},
        {"AvgIn 1x128x80x80 2x2s2 f32",   1, 128,  80,  80, PoolKind::AvgIncludePad, 2, 2, 2, 2, 0, 0, false, 30},
    };
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    for (const auto& c : cases) {
        arena.reset();
        const int OH = pool_out_dim(c.H, c.kh, c.sh, c.ph);
        const int OW = pool_out_dim(c.W, c.kw, c.sw, c.pw);
        const size_t n_in = static_cast<size_t>(c.N) * c.C * c.H * c.W;
        const size_t n_out = static_cast<size_t>(c.N) * c.C * OH * OW;
        const size_t elem_b = c.is_bf16 ? 2 : 4;
        const DType adt = c.is_bf16 ? DType::BF16 : DType::F32;

        auto din = TensorView::make_4d(arena.allocate(n_in * elem_b), c.N, c.C, c.H, c.W, adt);
        auto do_aur = TensorView::make_4d(arena.allocate(n_out * elem_b), c.N, c.C, OH, OW, adt);
        auto do_dnn = TensorView::make_4d(arena.allocate(n_out * elem_b), c.N, c.C, OH, OW, adt);
        if (c.is_bf16) {
            std::vector<bf16> pat(std::min<size_t>(n_in, 1 << 18));
            fill_bf16(pat, 401 + c.H);
            upload_tiled(ctx, din.data, n_in, pat);
        } else {
            std::vector<float> pat(std::min<size_t>(n_in, 1 << 18));
            fill_f32(pat, 402 + c.H);
            upload_tiled(ctx, din.data, n_in, pat);
        }

        const auto d_dt = c.is_bf16 ? dt::bf16 : dt::f32;
        auto src_md = dnnl::memory::desc({c.N, c.C, c.H, c.W}, d_dt, tag::nchw);
        auto dst_md = dnnl::memory::desc({c.N, c.C, OH, OW}, d_dt, tag::nchw);
        const auto algo = (c.kind == PoolKind::Max)
                              ? dnnl::algorithm::pooling_max
                              : (c.kind == PoolKind::AvgIncludePad
                                     ? dnnl::algorithm::pooling_avg_include_padding
                                     : dnnl::algorithm::pooling_avg_exclude_padding);
        dnnl::pooling_forward::primitive_desc pd(
            eng, dnnl::prop_kind::forward_inference, algo, src_md, dst_md,
            {c.sh, c.sw}, {c.kh, c.kw}, {0, 0}, {c.ph, c.pw}, {c.ph, c.pw});
        dnnl::pooling_forward prim(pd);
        auto src_m = dnnl::sycl_interop::make_memory(src_md, eng, dnnl::sycl_interop::memory_kind::usm, din.data);
        auto dst_m = dnnl::sycl_interop::make_memory(dst_md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r)
                prim.execute(strm, {{DNNL_ARG_SRC, src_m}, {DNNL_ARG_DST, dst_m}});
            strm.wait();
        }, 3, 10) / c.reps;

        std::string path;
        const double t_aur = bench_l0_batched(ctx, c.reps, [&](ze_command_list_handle_t cl) {
            return c.is_bf16
                       ? detail::append_pool2d_bf16_l0(ctx, cl, din, do_aur, c.kind, c.kh, c.kw, c.sh, c.sw, c.ph, c.pw)
                       : detail::append_pool2d_f32_l0(ctx, cl, din, do_aur, c.kind, c.kh, c.kw, c.sh, c.sw, c.ph, c.pw);
        }, path);

        const int errs = c.is_bf16 ? verify_bf16_pair(ctx, do_aur, do_dnn, n_out)
                                   : verify_f32_pair(ctx, do_aur, do_dnn, n_out);
        const double bytes = static_cast<double>(n_in + n_out) * elem_b;
        record_row("POOL2D", c.label, t_dnn, t_aur, bytes, "GB/s", path, errs);
    }
}

// =========================================================================
// 5. Resample 2D Benchmark (Nearest & Bilinear)
// =========================================================================
void bench_resample2d(Context& ctx, dnnl::engine& eng, dnnl::stream& strm, DeviceArena& arena) {
    std::printf("\n=== [5] Resample / Interpolate 2D (Nearest & Bilinear) ===\n");
    struct Case {
        const char* label;
        int N, C, H, W, OH, OW;
        ResampleMode mode;
        bool is_bf16;
        int reps;
    };
    const Case cases[] = {
        {"Nearest2x 1x256x40x40 bf16",   1, 256, 40, 40,  80,  80, ResampleMode::Nearest,  true,  30},
        {"Bilinear2x 1x128x80x80 bf16",  1, 128, 80, 80, 160, 160, ResampleMode::Bilinear, true,  30},
        {"Bilinear2x 1x64x80x80 f32",    1,  64, 80, 80, 160, 160, ResampleMode::Bilinear, false, 30},
    };
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    for (const auto& c : cases) {
        arena.reset();
        const size_t n_in = static_cast<size_t>(c.N) * c.C * c.H * c.W;
        const size_t n_out = static_cast<size_t>(c.N) * c.C * c.OH * c.OW;
        const size_t elem_b = c.is_bf16 ? 2 : 4;
        const DType adt = c.is_bf16 ? DType::BF16 : DType::F32;

        auto din = TensorView::make_4d(arena.allocate(n_in * elem_b), c.N, c.C, c.H, c.W, adt);
        auto do_aur = TensorView::make_4d(arena.allocate(n_out * elem_b), c.N, c.C, c.OH, c.OW, adt);
        auto do_dnn = TensorView::make_4d(arena.allocate(n_out * elem_b), c.N, c.C, c.OH, c.OW, adt);
        if (c.is_bf16) {
            std::vector<bf16> pat(std::min<size_t>(n_in, 1 << 18));
            fill_bf16(pat, 501 + c.OH);
            upload_tiled(ctx, din.data, n_in, pat);
        } else {
            std::vector<float> pat(std::min<size_t>(n_in, 1 << 18));
            fill_f32(pat, 502 + c.OH);
            upload_tiled(ctx, din.data, n_in, pat);
        }

        const auto d_dt = c.is_bf16 ? dt::bf16 : dt::f32;
        auto src_md = dnnl::memory::desc({c.N, c.C, c.H, c.W}, d_dt, tag::nchw);
        auto dst_md = dnnl::memory::desc({c.N, c.C, c.OH, c.OW}, d_dt, tag::nchw);
        const auto algo = (c.mode == ResampleMode::Nearest)
                              ? dnnl::algorithm::resampling_nearest
                              : dnnl::algorithm::resampling_linear;
        dnnl::resampling_forward::primitive_desc pd(
            eng, dnnl::prop_kind::forward_inference, algo, src_md, dst_md);
        dnnl::resampling_forward prim(pd);
        auto src_m = dnnl::sycl_interop::make_memory(src_md, eng, dnnl::sycl_interop::memory_kind::usm, din.data);
        auto dst_m = dnnl::sycl_interop::make_memory(dst_md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r)
                prim.execute(strm, {{DNNL_ARG_SRC, src_m}, {DNNL_ARG_DST, dst_m}});
            strm.wait();
        }, 3, 10) / c.reps;

        std::string path;
        const double t_aur = bench_l0_batched(ctx, c.reps, [&](ze_command_list_handle_t cl) {
            return c.is_bf16
                       ? detail::append_resample2d_bf16_l0(ctx, cl, din, do_aur, c.mode, false)
                       : detail::append_resample2d_f32_l0(ctx, cl, din, do_aur, c.mode, false);
        }, path);

        const int errs = c.is_bf16 ? verify_bf16_pair(ctx, do_aur, do_dnn, n_out)
                                   : verify_f32_pair(ctx, do_aur, do_dnn, n_out);
        const double bytes = static_cast<double>(n_in + n_out) * elem_b;
        record_row("RESAMPLE2D", c.label, t_dnn, t_aur, bytes, "GB/s", path, errs);
    }
}

} // namespace

int main() {
    try {
        Context ctx;
        const auto& info = ctx.device_info();
        const auto* ver = dnnl_version();
        std::printf("========================================================================================================\n");
        std::printf("  Aurex Conv+Pool+Resample vs Intel oneDNN %d.%d.%d Head-to-Head Benchmark (Intel Arc A770)\n",
                    ver->major, ver->minor, ver->patch);
        std::printf("  Device: %s | EUs=%u | ComputeOrd=%u | CopyOrd=%u\n",
                    info.name.c_str(), info.num_eus, info.compute_ordinal, info.copy_ordinal);
        std::printf("========================================================================================================\n");

        dnnl::engine eng = dnnl::sycl_interop::make_engine(ctx.sycl_device(), ctx.sycl_context());
        dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, ctx.sycl_queue());

        DeviceArena arena(ctx, 256 * 1024 * 1024);

        bench_conv2d(ctx, eng, strm, arena);
        bench_conv1d(ctx, eng, strm, arena);
        bench_deconv2d(ctx, eng, strm, arena);
        bench_pool2d(ctx, eng, strm, arena);
        bench_resample2d(ctx, eng, strm, arena);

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
        std::printf("========================================================================================================\n");
        std::printf("\n=== Kernel Hardware Diagnostics (spillMemSize / privateMemSize / localMemSize) ===\n");
        ctx.dump_kernel_diagnostics();
        return total_errs == 0 ? 0 : 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
