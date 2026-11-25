#include "aurex/aurex.hpp"
#include "aurex/ops_norm_tensor.hpp"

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

struct L0Batch {
    ze_command_list_handle_t cl = nullptr;
    std::string kernel_key;

    ~L0Batch() {
        if (cl) (void)zeCommandListDestroy(cl);
    }

    template <typename EmitterFn>
    void record(Context& ctx, int reps, EmitterFn&& emitter) {
        if (cl) {
            (void)zeCommandListDestroy(cl);
            cl = nullptr;
        }
        ze_command_list_desc_t desc{
            ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx.compute_ordinal(), 0};
        ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &desc, &cl),
                 "zeCommandListCreate(bench)");
        for (int r = 0; r < reps; ++r) {
            std::string k = emitter(cl);
            if (r == 0) kernel_key = std::move(k);
        }
        ze_check(zeCommandListClose(cl), "zeCommandListClose(bench)");
    }
};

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
const char* g_filter = nullptr;

bool match_filter(const char* label) {
    return !g_filter || std::strstr(label, g_filter) != nullptr;
}

void record_row(const std::string& cat, const std::string& name,
                double onednn_us, double aurex_us, double bytes,
                const std::string& path, int errs) {
    const double gbs_dnn = bytes / (onednn_us * 1e3);
    const double gbs_aur = bytes / (aurex_us * 1e3);
    const double ratio = onednn_us / aurex_us;
    const char* tag = (ratio >= 1.03) ? "WIN " : (ratio <= 0.97 ? "LOSE" : "TIE ");
    std::printf("  %-28s | oneDNN %8.2f us (%6.1f GB/s) | Aurex %8.2f us (%6.1f GB/s) | %5.2fx [%s] err=%d | %s\n",
                name.c_str(), onednn_us, gbs_dnn, aurex_us, gbs_aur,
                ratio, tag, errs, path.c_str());
    g_results.push_back({cat, name, onednn_us, aurex_us, gbs_dnn, gbs_aur, path, errs});
}

int verify_bf16_pair(Context& ctx, const void* dA, const void* dB, size_t n,
                     float abs_tol = 3e-2f, float rel_tol = 3e-2f) {
    const size_t chk = std::min<size_t>(n, 65536);
    std::vector<bf16> ha(chk), hb(chk);
    ctx.copy_sync(ha.data(), dA, chk * 2);
    ctx.copy_sync(hb.data(), dB, chk * 2);
    int errs = 0;
    for (size_t i = 0; i < chk; ++i) {
        const float a = static_cast<float>(ha[i]);
        const float b = static_cast<float>(hb[i]);
        if (!(std::abs(a - b) <= abs_tol + rel_tol * std::max(std::abs(a), std::abs(b))) ||
            std::isnan(a) || std::isnan(b)) {
            ++errs;
        }
    }
    return errs;
}

int verify_f32_pair(Context& ctx, const void* dA, const void* dB, size_t n,
                    float abs_tol = 2e-4f, float rel_tol = 2e-4f) {
    const size_t chk = std::min<size_t>(n, 65536);
    std::vector<float> ha(chk), hb(chk);
    ctx.copy_sync(ha.data(), dA, chk * 4);
    ctx.copy_sync(hb.data(), dB, chk * 4);
    int errs = 0;
    for (size_t i = 0; i < chk; ++i) {
        const float a = ha[i], b = hb[i];
        if (!(std::abs(a - b) <= abs_tol + rel_tol * std::max(std::abs(a), std::abs(b))) ||
            std::isnan(a) || std::isnan(b)) {
            ++errs;
        }
    }
    return errs;
}

int verify_bytes_exact(Context& ctx, const void* dA, const void* dB, size_t nbytes) {
    const size_t chk = std::min<size_t>(nbytes, 262144);
    std::vector<uint8_t> ha(chk), hb(chk);
    ctx.copy_sync(ha.data(), dA, chk);
    ctx.copy_sync(hb.data(), dB, chk);
    int errs = 0;
    for (size_t i = 0; i < chk; ++i) {
        if (ha[i] != hb[i]) ++errs;
    }
    return errs;
}

// =========================================================================
// 1. LayerNorm (BF16 & F32) vs oneDNN layer_normalization_forward
// =========================================================================
void bench_layernorm(Context& ctx, dnnl::engine& eng, dnnl::stream& strm, DeviceArena& arena) {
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

    for (const auto& c : cases) {
        if (!match_filter(c.label)) continue;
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

            const double t_dnn = median_us([&]() {
                for (int r = 0; r < c.reps; ++r) prim.execute(strm, args);
                strm.wait();
            }, 3, 10) / c.reps;

            L0Batch batch;
            batch.record(ctx, c.reps, [&](ze_command_list_handle_t cl) {
                return detail::append_layernorm_bf16_l0(ctx, cl, dx, &dw, &db, do_aur, eps);
            });
            const double t_aur = median_us([&]() { ctx.execute_command_list(batch.cl, true); }, 3, 10) / c.reps;

            const int errs = verify_bf16_pair(ctx, do_aur.data, do_dnn.data, n);
            const double bytes = (2.0 * n + 2.0 * c.cols) * 2.0;
            record_row("LAYERNORM", c.label, t_dnn, t_aur, bytes, batch.kernel_key, errs);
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

            const double t_dnn = median_us([&]() {
                for (int r = 0; r < c.reps; ++r) prim.execute(strm, args);
                strm.wait();
            }, 3, 10) / c.reps;

            L0Batch batch;
            batch.record(ctx, c.reps, [&](ze_command_list_handle_t cl) {
                return detail::append_layernorm_f32_l0(ctx, cl, dx, &dw, &db, do_aur, eps);
            });
            const double t_aur = median_us([&]() { ctx.execute_command_list(batch.cl, true); }, 3, 10) / c.reps;

            const int errs = verify_f32_pair(ctx, do_aur.data, do_dnn.data, n);
            const double bytes = (2.0 * n + 2.0 * c.cols) * 4.0;
            record_row("LAYERNORM", c.label, t_dnn, t_aur, bytes, batch.kernel_key, errs);
        }
    }
}

// =========================================================================
// 2. GroupNorm (BF16 & F32) vs oneDNN group_normalization_forward
// =========================================================================
void bench_groupnorm(Context& ctx, dnnl::engine& eng, dnnl::stream& strm, DeviceArena& arena) {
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

    for (const auto& c : cases) {
        if (!match_filter(c.label)) continue;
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

            const double t_dnn = median_us([&]() {
                for (int r = 0; r < c.reps; ++r) prim.execute(strm, args);
                strm.wait();
            }, 3, 10) / c.reps;

            L0Batch batch;
            batch.record(ctx, c.reps, [&](ze_command_list_handle_t cl) {
                return detail::append_groupnorm_bf16_l0(ctx, cl, dx, c.G, &dw, &db, do_aur, eps);
            });
            const double t_aur = median_us([&]() { ctx.execute_command_list(batch.cl, true); }, 3, 10) / c.reps;

            const int errs = verify_bf16_pair(ctx, do_aur.data, do_dnn.data, n);
            const double bytes = 2.0 * n * 2.0;
            record_row("GROUPNORM", c.label, t_dnn, t_aur, bytes, batch.kernel_key, errs);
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

            const double t_dnn = median_us([&]() {
                for (int r = 0; r < c.reps; ++r) prim.execute(strm, args);
                strm.wait();
            }, 3, 10) / c.reps;

            L0Batch batch;
            batch.record(ctx, c.reps, [&](ze_command_list_handle_t cl) {
                return detail::append_groupnorm_f32_l0(ctx, cl, dx, c.G, &dw, &db, do_aur, eps);
            });
            const double t_aur = median_us([&]() { ctx.execute_command_list(batch.cl, true); }, 3, 10) / c.reps;

            const int errs = verify_f32_pair(ctx, do_aur.data, do_dnn.data, n);
            const double bytes = 2.0 * n * 4.0;
            record_row("GROUPNORM", c.label, t_dnn, t_aur, bytes, batch.kernel_key, errs);
        }
    }
}

// =========================================================================
// 3. BF16 Softmax vs oneDNN softmax_forward (BF16)
// =========================================================================
void bench_softmax_bf16(Context& ctx, dnnl::engine& eng, dnnl::stream& strm, DeviceArena& arena) {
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

    for (const auto& c : cases) {
        if (!match_filter(c.label)) continue;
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

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r) prim.execute(strm, {{DNNL_ARG_SRC, src_m}, {DNNL_ARG_DST, dst_m}});
            strm.wait();
        }, 3, 10) / c.reps;

        L0Batch batch;
        batch.record(ctx, c.reps, [&](ze_command_list_handle_t cl) {
            return detail::append_softmax_bf16_l0(ctx, cl, dx, do_aur);
        });
        const double t_aur = median_us([&]() { ctx.execute_command_list(batch.cl, true); }, 3, 10) / c.reps;

        const int errs = verify_bf16_pair(ctx, do_aur.data, do_dnn.data, n, 2e-2f, 2e-2f);
        const double bytes = 2.0 * n * 2.0;
        record_row("SOFTMAX_BF16", c.label, t_dnn, t_aur, bytes, batch.kernel_key, errs);
    }
}

// =========================================================================
// 4. Generic Reduction vs oneDNN reduction
// =========================================================================
void bench_reduction(Context& ctx, dnnl::engine& eng, dnnl::stream& strm, DeviceArena& arena) {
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

    for (const auto& c : cases) {
        if (!match_filter(c.label)) continue;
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

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r)
                prim.execute(strm, {{DNNL_ARG_SRC, src_m}, {DNNL_ARG_DST, dst_m}, {DNNL_ARG_SCRATCHPAD, sp_m}});
            strm.wait();
        }, 3, 10) / c.reps;

        L0Batch batch;
        batch.record(ctx, c.reps, [&](ze_command_list_handle_t cl) {
            return c.is_bf16 ? detail::append_reduce_bf16_l0(ctx, cl, din, do_aur, c.axis, c.op)
                             : detail::append_reduce_f32_l0(ctx, cl, din, do_aur, c.axis, c.op);
        });
        const double t_aur = median_us([&]() { ctx.execute_command_list(batch.cl, true); }, 3, 10) / c.reps;

        const int errs = c.is_bf16 ? verify_bf16_pair(ctx, do_aur.data, do_dnn.data, n_out, 5e-2f, 3e-2f)
                                   : verify_f32_pair(ctx, do_aur.data, do_dnn.data, n_out, 1e-3f, 5e-4f);
        const double bytes = static_cast<double>(n_in + n_out) * static_cast<double>(eb);
        record_row("REDUCTION", c.label, t_dnn, t_aur, bytes, batch.kernel_key, errs);
    }
}

// =========================================================================
// 5. Transpose / Permute / Cast vs oneDNN reorder
// =========================================================================
void bench_reorder_glue(Context& ctx, dnnl::engine& eng, dnnl::stream& strm, DeviceArena& arena) {
    std::printf("\n=== [5] Transpose 2D / Permute / Cast (vs oneDNN reorder) ===\n");
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    // 5a. 2D Transpose
    {
        struct Case { const char* label; int M, N, reps; bool is_bf16; };
        const Case cases[] = {
            {"TR2D_BF16 4096x4096",    4096, 4096, 15, true},
            {"TR2D_F32  4096x4096",    4096, 4096, 10, false},
        };
        for (const auto& c : cases) {
            if (!match_filter(c.label)) continue;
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

            const double t_dnn = median_us([&]() {
                for (int r = 0; r < c.reps; ++r) prim.execute(strm, src_m, dst_m);
                strm.wait();
            }, 3, 10) / c.reps;

            L0Batch batch;
            batch.record(ctx, c.reps, [&](ze_command_list_handle_t cl) {
                return detail::append_transpose_2d_l0(ctx, cl, din, do_aur);
            });
            const double t_aur = median_us([&]() { ctx.execute_command_list(batch.cl, true); }, 3, 10) / c.reps;
            const int errs = verify_bytes_exact(ctx, do_aur.data, do_dnn.data, n * eb);
            record_row("TRANSPOSE_2D", c.label, t_dnn, t_aur, 2.0 * n * eb, batch.kernel_key, errs);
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
            if (!match_filter(c.label)) continue;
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

            // Logical dims for oneDNN (nchw logical order = {N, C, H, W})
            dnnl::memory::dims logical_dims = (c.src_tag == tag::nhwc)
                ? dnnl::memory::dims{c.in_sh[0], c.in_sh[3], c.in_sh[1], c.in_sh[2]}
                : dnnl::memory::dims{c.in_sh[0], c.in_sh[1], c.in_sh[2], c.in_sh[3]};
            auto src_md = dnnl::memory::desc(logical_dims, ddt, c.src_tag);
            auto dst_md = dnnl::memory::desc(logical_dims, ddt, c.dst_tag);
            dnnl::reorder::primitive_desc pd(eng, src_md, eng, dst_md);
            dnnl::reorder prim(pd);
            auto src_m = dnnl::sycl_interop::make_memory(src_md, eng, dnnl::sycl_interop::memory_kind::usm, din.data);
            auto dst_m = dnnl::sycl_interop::make_memory(dst_md, eng, dnnl::sycl_interop::memory_kind::usm, do_dnn.data);

            const double t_dnn = median_us([&]() {
                for (int r = 0; r < c.reps; ++r) prim.execute(strm, src_m, dst_m);
                strm.wait();
            }, 3, 10) / c.reps;

            L0Batch batch;
            batch.record(ctx, c.reps, [&](ze_command_list_handle_t cl) {
                return detail::append_permute_l0(ctx, cl, din, do_aur, c.perm);
            });
            const double t_aur = median_us([&]() { ctx.execute_command_list(batch.cl, true); }, 3, 10) / c.reps;
            const int errs = verify_bytes_exact(ctx, do_aur.data, do_dnn.data, n * eb);
            record_row("PERMUTE", c.label, t_dnn, t_aur, 2.0 * n * eb, batch.kernel_key, errs);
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
            if (!match_filter(c.label)) continue;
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

            const double t_dnn = median_us([&]() {
                for (int r = 0; r < c.reps; ++r) prim.execute(strm, src_m, dst_m);
                strm.wait();
            }, 3, 10) / c.reps;

            L0Batch batch;
            batch.record(ctx, c.reps, [&](ze_command_list_handle_t cl) {
                return detail::append_cast_tensor_l0(ctx, cl, din, do_aur);
            });
            const double t_aur = median_us([&]() { ctx.execute_command_list(batch.cl, true); }, 3, 10) / c.reps;

            const int errs = c.f32_to_bf16 ? verify_bf16_pair(ctx, do_aur.data, do_dnn.data, n, 1e-3f, 1e-2f)
                                           : verify_f32_pair(ctx, do_aur.data, do_dnn.data, n, 1e-6f, 1e-6f);
            const double bytes = static_cast<double>(n) * (dtype_size(src_adt) + dtype_size(dst_adt));
            record_row("CAST", c.label, t_dnn, t_aur, bytes, batch.kernel_key, errs);
        }
    }
}

// =========================================================================
// 6. Concat vs oneDNN concat
// =========================================================================
void bench_concat(Context& ctx, dnnl::engine& eng, dnnl::stream& strm, DeviceArena& arena) {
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

    for (const auto& c : cases) {
        if (!match_filter(c.label)) continue;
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

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r) prim.execute(strm, args);
            strm.wait();
        }, 3, 10) / c.reps;

        L0Batch batch;
        batch.record(ctx, c.reps, [&](ze_command_list_handle_t cl) {
            return detail::append_concat_l0(ctx, cl, ins, do_aur, c.axis);
        });
        const double t_aur = median_us([&]() { ctx.execute_command_list(batch.cl, true); }, 3, 10) / c.reps;

        const int errs = verify_bytes_exact(ctx, do_aur.data, do_dnn.data, out_num * eb);
        record_row("CONCAT", c.label, t_dnn, t_aur, 2.0 * out_num * eb, batch.kernel_key, errs);
    }
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--filter") == 0 && i + 1 < argc) {
            g_filter = argv[++i];
        }
    }
    try {
        Context ctx;
        const auto& info = ctx.device_info();
        const auto* ver = dnnl_version();
        std::printf("====================================================================================================\n");
        std::printf("  Aurex Module-2 (Norm/Softmax/Reduce/TensorGlue) vs Intel oneDNN %d.%d.%d (Intel Arc A770)\n",
                    ver->major, ver->minor, ver->patch);
        std::printf("  Device: %s | EUs=%u | ComputeOrd=%u | CopyOrd=%u\n",
                    info.name.c_str(), info.num_eus, info.compute_ordinal, info.copy_ordinal);
        std::printf("====================================================================================================\n");

        dnnl::engine eng = dnnl::sycl_interop::make_engine(ctx.sycl_device(), ctx.sycl_context());
        dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, ctx.sycl_queue());
        DeviceArena arena(ctx, 512 * 1024 * 1024);

        bench_layernorm(ctx, eng, strm, arena);
        bench_groupnorm(ctx, eng, strm, arena);
        bench_softmax_bf16(ctx, eng, strm, arena);
        bench_reduction(ctx, eng, strm, arena);
        bench_reorder_glue(ctx, eng, strm, arena);
        bench_concat(ctx, eng, strm, arena);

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
                    std::printf("    - [%s] %-28s : oneDNN %.2f us vs Aurex %.2f us (%.2fx) via %s\n",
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
