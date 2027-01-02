#include "aurex/aurex.hpp"
#include "test_common.hpp"
#include "aurex/ops_norm_tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace aurex;

namespace {

int g_pass = 0;
int g_fail = 0;

void report(const char* name, int errs, float max_diff = 0.0f) {
    if (errs == 0) {
        ++g_pass;
        std::printf("  [PASS] %-52s (max_diff=%.3e)\n", name, max_diff);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %-52s (errs=%d, max_diff=%.3e)\n", name, errs, max_diff);
    }
}

// Helper: execute one L0 emitter through a native Regular Command List.
template <typename EmitterFn>
std::string run_l0_once(Context& ctx, EmitterFn&& emitter) {
    ze_command_list_desc_t desc{
        ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx.compute_ordinal(), 0};
    ze_command_list_handle_t cl = nullptr;
    ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &desc, &cl),
             "zeCommandListCreate(test)");
    std::string key;
    try {
        key = emitter(cl);
        ze_check(zeCommandListClose(cl), "zeCommandListClose(test)");
        ctx.execute_command_list(cl, true);
    } catch (...) {
        (void)zeCommandListDestroy(cl);
        throw;
    }
    ze_check(zeCommandListDestroy(cl), "zeCommandListDestroy(test)");
    return key;
}

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -2.0f, float hi = 2.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

std::vector<bf16> to_bf16(const std::vector<float>& f) {
    std::vector<bf16> v(f.size());
    for (size_t i = 0; i < f.size(); ++i) v[i] = bf16(f[i]);
    return v;
}

// =========================================================================
// 1. LayerNorm Tests (BF16 & F32, aligned/odd, weight/bias/nullptr, Eager & L0)
// =========================================================================
void test_layernorm(Context& ctx, DeviceArena& arena) {
    std::printf("\n=== [1] LayerNorm (BF16 & F32, Eager + L0) ===\n");
    struct Case {
        const char* label;
        std::vector<int64_t> shape;
        bool has_w;
        bool has_b;
        bool is_bf16;
        bool use_l0;
        float offset;
    };
    const Case cases[] = {
        {"LN_BF16 16x768 w+b Eager",         {16, 768},     true,  true,  true,  false, 0.0f},
        {"LN_BF16 16x768 w+b L0",            {16, 768},     true,  true,  true,  true,  0.0f},
        {"LN_BF16 8x2560 w+b Eager",         {8, 2560},     true,  true,  true,  false, 100.0f},
        {"LN_BF16 8x2560 w+b L0",            {8, 2560},     true,  true,  true,  true,  100.0f},
        {"LN_BF16 11x333 odd w+b Eager",     {11, 333},     true,  true,  true,  false, 0.0f},
        {"LN_BF16 11x333 odd w-only L0",     {11, 333},     true,  false, true,  true,  0.0f},
        {"LN_BF16 5x129 odd b-only Eager",   {5, 129},      false, true,  true,  false, 0.0f},
        {"LN_BF16 4x8x512 3D no-wb L0",      {4, 8, 512},   false, false, true,  true,  0.0f},
        {"LN_F32  16x512 w+b Eager",         {16, 512},     true,  true,  false, false, 0.0f},
        {"LN_F32  16x512 w+b L0",            {16, 512},     true,  true,  false, true,  0.0f},
        {"LN_F32  8x4096 w+b L0 (shift)",    {8, 4096},     true,  true,  false, true,  1000.0f},
        {"LN_F32  9x777 odd no-wb Eager",    {9, 777},      false, false, false, false, 0.0f},
        {"LN_F32  3x5x17 3D w-only L0",      {3, 5, 17},    true,  false, false, true,  0.0f},
    };

    for (const auto& c : cases) {
        arena.reset();
        const int64_t cols = c.shape.back();
        int64_t total = 1;
        for (auto d : c.shape) total *= d;
        const int64_t rows = total / cols;
        const float eps = 1e-5f;

        auto hx_f = rand_f32(static_cast<size_t>(total), 101 + static_cast<uint32_t>(cols));
        for (auto& v : hx_f) v += c.offset;
        auto hw_f = rand_f32(static_cast<size_t>(cols), 202, 0.5f, 1.5f);
        auto hb_f = rand_f32(static_cast<size_t>(cols), 303, -0.5f, 0.5f);

        auto make_tv = [&](void* ptr, DType dt) {
            if (c.shape.size() == 2) return TensorView::make_2d(ptr, c.shape[0], c.shape[1], dt);
            return TensorView::make_3d(ptr, c.shape[0], c.shape[1], c.shape[2], dt);
        };

        if (c.is_bf16) {
            auto hx = to_bf16(hx_f);
            auto hw = to_bf16(hw_f);
            auto hb = to_bf16(hb_f);
            auto dx = make_tv(arena.allocate(hx.size() * 2), DType::BF16);
            auto do_tv = make_tv(arena.allocate(hx.size() * 2), DType::BF16);
            auto dw = TensorView::make_1d(arena.allocate(hw.size() * 2), cols, DType::BF16);
            auto db = TensorView::make_1d(arena.allocate(hb.size() * 2), cols, DType::BF16);
            ctx.copy_sync(dx.data, hx.data(), dx.nbytes());
            ctx.copy_sync(dw.data, hw.data(), dw.nbytes());
            ctx.copy_sync(db.data, hb.data(), db.nbytes());

            const TensorView* pw = c.has_w ? &dw : nullptr;
            const TensorView* pb = c.has_b ? &db : nullptr;
            if (c.use_l0) {
                run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                    return l0::append_layernorm_bf16_l0(ctx, cl, dx, pw, pb, do_tv, eps);
                });
            } else {
                layernorm_bf16(ctx, dx, pw, pb, do_tv, eps);
                ctx.sync_compute();
            }

            std::vector<bf16> ho(static_cast<size_t>(total));
            ctx.copy_sync(ho.data(), do_tv.data, do_tv.nbytes());

            int errs = 0;
            float max_diff = 0.0f;
            for (int64_t r = 0; r < rows; ++r) {
                double mean = 0.0;
                for (int64_t j = 0; j < cols; ++j) mean += static_cast<double>(static_cast<float>(hx[r * cols + j]));
                mean /= static_cast<double>(cols);
                double var = 0.0;
                for (int64_t j = 0; j < cols; ++j) {
                    double d = static_cast<double>(static_cast<float>(hx[r * cols + j])) - mean;
                    var += d * d;
                }
                var /= static_cast<double>(cols);
                double inv_std = 1.0 / std::sqrt(var + static_cast<double>(eps));
                for (int64_t j = 0; j < cols; ++j) {
                    double ref = (static_cast<double>(static_cast<float>(hx[r * cols + j])) - mean) * inv_std;
                    if (c.has_w) ref *= static_cast<double>(static_cast<float>(hw[j]));
                    if (c.has_b) ref += static_cast<double>(static_cast<float>(hb[j]));
                    float got = static_cast<float>(ho[r * cols + j]);
                    float diff = std::abs(got - static_cast<float>(ref));
                    max_diff = std::max(max_diff, diff);
                    float tol = 2e-2f + 2e-2f * std::abs(static_cast<float>(ref));
                    if (!(diff <= tol) || std::isnan(got)) ++errs;
                }
            }
            report(c.label, errs, max_diff);
        } else {
            auto dx = make_tv(arena.allocate(hx_f.size() * 4), DType::F32);
            auto do_tv = make_tv(arena.allocate(hx_f.size() * 4), DType::F32);
            auto dw = TensorView::make_1d(arena.allocate(hw_f.size() * 4), cols, DType::F32);
            auto db = TensorView::make_1d(arena.allocate(hb_f.size() * 4), cols, DType::F32);
            ctx.copy_sync(dx.data, hx_f.data(), dx.nbytes());
            ctx.copy_sync(dw.data, hw_f.data(), dw.nbytes());
            ctx.copy_sync(db.data, hb_f.data(), db.nbytes());

            const TensorView* pw = c.has_w ? &dw : nullptr;
            const TensorView* pb = c.has_b ? &db : nullptr;
            if (c.use_l0) {
                run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                    return l0::append_layernorm_f32_l0(ctx, cl, dx, pw, pb, do_tv, eps);
                });
            } else {
                layernorm_f32(ctx, dx, pw, pb, do_tv, eps);
                ctx.sync_compute();
            }

            std::vector<float> ho(static_cast<size_t>(total));
            ctx.copy_sync(ho.data(), do_tv.data, do_tv.nbytes());

            int errs = 0;
            float max_diff = 0.0f;
            for (int64_t r = 0; r < rows; ++r) {
                double mean = 0.0;
                for (int64_t j = 0; j < cols; ++j) mean += static_cast<double>(hx_f[r * cols + j]);
                mean /= static_cast<double>(cols);
                double var = 0.0;
                for (int64_t j = 0; j < cols; ++j) {
                    double d = static_cast<double>(hx_f[r * cols + j]) - mean;
                    var += d * d;
                }
                var /= static_cast<double>(cols);
                double inv_std = 1.0 / std::sqrt(var + static_cast<double>(eps));
                for (int64_t j = 0; j < cols; ++j) {
                    double ref = (static_cast<double>(hx_f[r * cols + j]) - mean) * inv_std;
                    if (c.has_w) ref *= static_cast<double>(hw_f[j]);
                    if (c.has_b) ref += static_cast<double>(hb_f[j]);
                    float got = ho[r * cols + j];
                    float diff = std::abs(got - static_cast<float>(ref));
                    max_diff = std::max(max_diff, diff);
                    float tol = 1e-4f + 1e-4f * std::abs(static_cast<float>(ref));
                    if (!(diff <= tol) || std::isnan(got)) ++errs;
                }
            }
            report(c.label, errs, max_diff);
        }
    }
}

// =========================================================================
// 2. GroupNorm Tests (BF16 & F32, 3D & 4D, aligned/odd, Eager & L0)
// =========================================================================
void test_groupnorm(Context& ctx, DeviceArena& arena) {
    std::printf("\n=== [2] GroupNorm (BF16 & F32, 3D/4D, Eager + L0) ===\n");
    struct Case {
        const char* label;
        int N, C, H, W, G; // W == 0 => 3D [N, C, H]
        bool has_w, has_b, is_bf16, use_l0;
    };
    const Case cases[] = {
        {"GN_BF16 [2,32,32,32] G=8 w+b Eager",   2, 32, 32, 32, 8, true,  true,  true,  false},
        {"GN_BF16 [2,32,32,32] G=8 w+b L0",      2, 32, 32, 32, 8, true,  true,  true,  true},
        {"GN_BF16 [2,64,16,16] G=16 w+b L0",     2, 64, 16, 16, 16, true, true,  true,  true},
        {"GN_BF16 [3,12,7,7] odd G=3 w+b Eager", 3, 12,  7,  7, 3, true,  true,  true,  false},
        {"GN_BF16 [2,16,25] 3D G=4 no-wb L0",    2, 16, 25,  0, 4, false, false, true,  true},
        {"GN_F32  [2,32,32,32] G=8 w+b Eager",   2, 32, 32, 32, 8, true,  true,  false, false},
        {"GN_F32  [2,32,32,32] G=8 w+b L0",      2, 32, 32, 32, 8, true,  true,  false, true},
        {"GN_F32  [2,64,8,8] G=32 w-only L0",    2, 64,  8,  8, 32, true, false, false, true},
        {"GN_F32  [2,15,13] 3D odd G=5 b-only",  2, 15, 13,  0, 5, false, true,  false, false},
    };

    for (const auto& c : cases) {
        arena.reset();
        const int spatial = (c.W == 0) ? c.H : (c.H * c.W);
        const size_t total = static_cast<size_t>(c.N) * c.C * spatial;
        const float eps = 1e-5f;

        auto hx_f = rand_f32(total, 401 + c.C);
        auto hw_f = rand_f32(static_cast<size_t>(c.C), 402, 0.5f, 1.5f);
        auto hb_f = rand_f32(static_cast<size_t>(c.C), 403, -0.5f, 0.5f);

        auto make_tv = [&](void* ptr, DType dt) {
            if (c.W == 0) return TensorView::make_3d(ptr, c.N, c.C, c.H, dt);
            return TensorView::make_4d(ptr, c.N, c.C, c.H, c.W, dt);
        };

        const int cpg = c.C / c.G;
        if (c.is_bf16) {
            auto hx = to_bf16(hx_f);
            auto hw = to_bf16(hw_f);
            auto hb = to_bf16(hb_f);
            auto dx = make_tv(arena.allocate(total * 2), DType::BF16);
            auto do_tv = make_tv(arena.allocate(total * 2), DType::BF16);
            auto dw = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.C) * 2), c.C, DType::BF16);
            auto db = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.C) * 2), c.C, DType::BF16);
            ctx.copy_sync(dx.data, hx.data(), dx.nbytes());
            ctx.copy_sync(dw.data, hw.data(), dw.nbytes());
            ctx.copy_sync(db.data, hb.data(), db.nbytes());

            const TensorView* pw = c.has_w ? &dw : nullptr;
            const TensorView* pb = c.has_b ? &db : nullptr;
            if (c.use_l0) {
                run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                    return l0::append_groupnorm_bf16_l0(ctx, cl, dx, c.G, pw, pb, do_tv, eps);
                });
            } else {
                groupnorm_bf16(ctx, dx, c.G, pw, pb, do_tv, eps);
                ctx.sync_compute();
            }

            std::vector<bf16> ho(total);
            ctx.copy_sync(ho.data(), do_tv.data, do_tv.nbytes());
            int errs = 0;
            float max_diff = 0.0f;
            for (int n = 0; n < c.N; ++n) {
                for (int g = 0; g < c.G; ++g) {
                    const size_t base = static_cast<size_t>(n * c.G + g) * cpg * spatial;
                    const int glen = cpg * spatial;
                    double mean = 0.0;
                    for (int i = 0; i < glen; ++i) mean += static_cast<float>(hx[base + i]);
                    mean /= glen;
                    double var = 0.0;
                    for (int i = 0; i < glen; ++i) {
                        double d = static_cast<float>(hx[base + i]) - mean;
                        var += d * d;
                    }
                    var /= glen;
                    double inv_std = 1.0 / std::sqrt(var + eps);
                    for (int gc = 0; gc < cpg; ++gc) {
                        int ch = g * cpg + gc;
                        double w = c.has_w ? static_cast<float>(hw[ch]) : 1.0;
                        double b = c.has_b ? static_cast<float>(hb[ch]) : 0.0;
                        for (int s = 0; s < spatial; ++s) {
                            size_t idx = base + static_cast<size_t>(gc) * spatial + s;
                            double ref = (static_cast<float>(hx[idx]) - mean) * inv_std * w + b;
                            float got = static_cast<float>(ho[idx]);
                            float diff = std::abs(got - static_cast<float>(ref));
                            max_diff = std::max(max_diff, diff);
                            if (!(diff <= 2e-2f + 2e-2f * std::abs(static_cast<float>(ref))) || std::isnan(got)) ++errs;
                        }
                    }
                }
            }
            report(c.label, errs, max_diff);
        } else {
            auto dx = make_tv(arena.allocate(total * 4), DType::F32);
            auto do_tv = make_tv(arena.allocate(total * 4), DType::F32);
            auto dw = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.C) * 4), c.C, DType::F32);
            auto db = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.C) * 4), c.C, DType::F32);
            ctx.copy_sync(dx.data, hx_f.data(), dx.nbytes());
            ctx.copy_sync(dw.data, hw_f.data(), dw.nbytes());
            ctx.copy_sync(db.data, hb_f.data(), db.nbytes());

            const TensorView* pw = c.has_w ? &dw : nullptr;
            const TensorView* pb = c.has_b ? &db : nullptr;
            if (c.use_l0) {
                run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                    return l0::append_groupnorm_f32_l0(ctx, cl, dx, c.G, pw, pb, do_tv, eps);
                });
            } else {
                groupnorm_f32(ctx, dx, c.G, pw, pb, do_tv, eps);
                ctx.sync_compute();
            }

            std::vector<float> ho(total);
            ctx.copy_sync(ho.data(), do_tv.data, do_tv.nbytes());
            int errs = 0;
            float max_diff = 0.0f;
            for (int n = 0; n < c.N; ++n) {
                for (int g = 0; g < c.G; ++g) {
                    const size_t base = static_cast<size_t>(n * c.G + g) * cpg * spatial;
                    const int glen = cpg * spatial;
                    double mean = 0.0;
                    for (int i = 0; i < glen; ++i) mean += hx_f[base + i];
                    mean /= glen;
                    double var = 0.0;
                    for (int i = 0; i < glen; ++i) {
                        double d = hx_f[base + i] - mean;
                        var += d * d;
                    }
                    var /= glen;
                    double inv_std = 1.0 / std::sqrt(var + eps);
                    for (int gc = 0; gc < cpg; ++gc) {
                        int ch = g * cpg + gc;
                        double w = c.has_w ? hw_f[ch] : 1.0;
                        double b = c.has_b ? hb_f[ch] : 0.0;
                        for (int s = 0; s < spatial; ++s) {
                            size_t idx = base + static_cast<size_t>(gc) * spatial + s;
                            double ref = (hx_f[idx] - mean) * inv_std * w + b;
                            float got = ho[idx];
                            float diff = std::abs(got - static_cast<float>(ref));
                            max_diff = std::max(max_diff, diff);
                            if (!(diff <= 1e-4f + 1e-4f * std::abs(static_cast<float>(ref))) || std::isnan(got)) ++errs;
                        }
                    }
                }
            }
            report(c.label, errs, max_diff);
        }
    }
}

// =========================================================================
// 3. BF16 Softmax Tests (small, reg1024, odd, large, 151936, Eager & L0)
// =========================================================================
void test_softmax_bf16(Context& ctx, DeviceArena& arena) {
    std::printf("\n=== [3] BF16 Softmax (Eager + L0) ===\n");
    struct Case { const char* label; int rows, cols; bool use_l0; };
    const Case cases[] = {
        {"SM_BF16 32x17 odd-small Eager",     32,     17, false},
        {"SM_BF16 64x128 small L0",           64,    128, true},
        {"SM_BF16 32x512 reg1024 Eager",      32,    512, false},
        {"SM_BF16 32x1024 reg1024 L0",        32,   1024, true},
        {"SM_BF16 17x333 odd-med L0",         17,    333, true},
        {"SM_BF16 16x4096 online Eager",      16,   4096, false},
        {"SM_BF16 16x4096 online L0",         16,   4096, true},
        {"SM_BF16 4x32768 vocab L0",           4,  32768, true},
        {"SM_BF16 2x151936 Qwen3V L0",         2, 151936, true},
    };

    for (const auto& c : cases) {
        arena.reset();
        const size_t n = static_cast<size_t>(c.rows) * c.cols;
        auto hx = to_bf16(rand_f32(n, 501 + c.cols, -4.0f, 4.0f));
        auto dx = TensorView::make_2d(arena.allocate(n * 2), c.rows, c.cols, DType::BF16);
        auto do_tv = TensorView::make_2d(arena.allocate(n * 2), c.rows, c.cols, DType::BF16);
        ctx.copy_sync(dx.data, hx.data(), dx.nbytes());

        if (c.use_l0) {
            run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_softmax_bf16_l0(ctx, cl, dx, do_tv);
            });
        } else {
            softmax_bf16(ctx, dx, do_tv);
            ctx.sync_compute();
        }

        std::vector<bf16> ho(n);
        ctx.copy_sync(ho.data(), do_tv.data, do_tv.nbytes());
        int errs = 0;
        float max_diff = 0.0f;
        for (int r = 0; r < c.rows; ++r) {
            double rmax = -1e30;
            for (int j = 0; j < c.cols; ++j) rmax = std::max(rmax, static_cast<double>(static_cast<float>(hx[r * c.cols + j])));
            double rsum = 0.0;
            for (int j = 0; j < c.cols; ++j) rsum += std::exp(static_cast<double>(static_cast<float>(hx[r * c.cols + j])) - rmax);
            for (int j = 0; j < c.cols; ++j) {
                float ref = static_cast<float>(std::exp(static_cast<double>(static_cast<float>(hx[r * c.cols + j])) - rmax) / rsum);
                float got = static_cast<float>(ho[r * c.cols + j]);
                float diff = std::abs(got - ref);
                max_diff = std::max(max_diff, diff);
                if (!(diff <= 1.5e-2f + 2e-2f * ref) || std::isnan(got)) ++errs;
            }
        }
        report(c.label, errs, max_diff);
    }
}

// =========================================================================
// 4. Generic Reduction Tests (BF16 & F32, Sum/Mean/Max/Min, 1D~4D, Eager+L0)
// =========================================================================
void test_reduce(Context& ctx, DeviceArena& arena) {
    std::printf("\n=== [4] Generic Reduction (BF16 & F32, Sum/Mean/Max/Min) ===\n");
    struct Case {
        const char* label;
        std::vector<int64_t> shape;
        int axis;
        ReduceOp op;
        bool is_bf16;
        bool use_l0;
    };
    const Case cases[] = {
        {"RED_F32  1D[1029] ax=0 Sum Eager",         {1029},         0, ReduceOp::Sum,  false, false},
        {"RED_F32  2D[512,64] ax=-1 Mean L0 (sm)",   {512, 64},     -1, ReduceOp::Mean, false, true},
        {"RED_F32  2D[32,2048] ax=1 Max L0",         {32, 2048},     1, ReduceOp::Max,  false, true},
        {"RED_F32  2D[32,333] ax=1 Min Eager",       {32, 333},      1, ReduceOp::Min,  false, false},
        {"RED_F32  2D[128,256] ax=0 Sum L0 (tiled)", {128, 256},     0, ReduceOp::Sum,  false, true},
        {"RED_F32  3D[64,32,512] ax=1 Mean L0 (co)", {64, 32, 512},  1, ReduceOp::Mean, false, true},
        {"RED_F32  4D[4,8,16,13] ax=2 Max Eager",    {4, 8, 16, 13}, 2, ReduceOp::Max,  false, false},
        {"RED_BF16 2D[512,96] ax=1 Sum L0 (sm)",     {512, 96},      1, ReduceOp::Sum,  true,  true},
        {"RED_BF16 2D[16,1024] ax=1 Mean L0",        {16, 1024},     1, ReduceOp::Mean, true,  true},
        {"RED_BF16 2D[16,517] ax=1 Max Eager",       {16, 517},      1, ReduceOp::Max,  true,  false},
        {"RED_BF16 2D[64,128] ax=0 Min L0 (tiled)",  {64, 128},      0, ReduceOp::Min,  true,  true},
        {"RED_BF16 3D[64,16,512] ax=1 Sum L0 (co)",  {64, 16, 512},  1, ReduceOp::Sum,  true,  true},
    };

    for (const auto& c : cases) {
        arena.reset();
        const int ndim = static_cast<int>(c.shape.size());
        const int ax = c.axis < 0 ? c.axis + ndim : c.axis;
        int64_t outer = 1, rlen = c.shape[ax], inner = 1;
        for (int i = 0; i < ax; ++i) outer *= c.shape[i];
        for (int i = ax + 1; i < ndim; ++i) inner *= c.shape[i];
        const size_t n_in = static_cast<size_t>(outer * rlen * inner);
        const size_t n_out = static_cast<size_t>(outer * inner);

        auto make_in = [&](void* p, DType dt) {
            if (ndim == 1) return TensorView::make_1d(p, c.shape[0], dt);
            if (ndim == 2) return TensorView::make_2d(p, c.shape[0], c.shape[1], dt);
            if (ndim == 3) return TensorView::make_3d(p, c.shape[0], c.shape[1], c.shape[2], dt);
            return TensorView::make_4d(p, c.shape[0], c.shape[1], c.shape[2], c.shape[3], dt);
        };

        auto hx_f = rand_f32(n_in, 601 + static_cast<uint32_t>(n_in), -1.0f, 1.0f);
        if (c.is_bf16) {
            auto hx = to_bf16(hx_f);
            auto din = make_in(arena.allocate(n_in * 2), DType::BF16);
            auto dout = TensorView::make_1d(arena.allocate(n_out * 2), static_cast<int64_t>(n_out), DType::BF16);
            ctx.copy_sync(din.data, hx.data(), din.nbytes());
            if (c.use_l0) {
                run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                    return l0::append_reduce_bf16_l0(ctx, cl, din, dout, c.axis, c.op);
                });
            } else {
                reduce_bf16(ctx, din, dout, c.axis, c.op);
                ctx.sync_compute();
            }
            std::vector<bf16> ho(n_out);
            ctx.copy_sync(ho.data(), dout.data, dout.nbytes());
            int errs = 0;
            float max_diff = 0.0f;
            for (int64_t o = 0; o < outer; ++o) {
                for (int64_t i = 0; i < inner; ++i) {
                    double acc = (c.op == ReduceOp::Max) ? -1e30 : (c.op == ReduceOp::Min ? 1e30 : 0.0);
                    for (int64_t r = 0; r < rlen; ++r) {
                        double v = static_cast<float>(hx[(o * rlen + r) * inner + i]);
                        if (c.op == ReduceOp::Sum || c.op == ReduceOp::Mean) acc += v;
                        else if (c.op == ReduceOp::Max) acc = std::max(acc, v);
                        else acc = std::min(acc, v);
                    }
                    if (c.op == ReduceOp::Mean) acc /= static_cast<double>(rlen);
                    float ref = static_cast<float>(acc);
                    float got = static_cast<float>(ho[o * inner + i]);
                    float diff = std::abs(got - ref);
                    max_diff = std::max(max_diff, diff);
                    if (!(diff <= 2e-2f + 2e-2f * std::abs(ref)) || std::isnan(got)) ++errs;
                }
            }
            report(c.label, errs, max_diff);
        } else {
            auto din = make_in(arena.allocate(n_in * 4), DType::F32);
            auto dout = TensorView::make_1d(arena.allocate(n_out * 4), static_cast<int64_t>(n_out), DType::F32);
            ctx.copy_sync(din.data, hx_f.data(), din.nbytes());
            if (c.use_l0) {
                run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                    return l0::append_reduce_f32_l0(ctx, cl, din, dout, c.axis, c.op);
                });
            } else {
                reduce_f32(ctx, din, dout, c.axis, c.op);
                ctx.sync_compute();
            }
            std::vector<float> ho(n_out);
            ctx.copy_sync(ho.data(), dout.data, dout.nbytes());
            int errs = 0;
            float max_diff = 0.0f;
            for (int64_t o = 0; o < outer; ++o) {
                for (int64_t i = 0; i < inner; ++i) {
                    double acc = (c.op == ReduceOp::Max) ? -1e30 : (c.op == ReduceOp::Min ? 1e30 : 0.0);
                    for (int64_t r = 0; r < rlen; ++r) {
                        double v = hx_f[(o * rlen + r) * inner + i];
                        if (c.op == ReduceOp::Sum || c.op == ReduceOp::Mean) acc += v;
                        else if (c.op == ReduceOp::Max) acc = std::max(acc, v);
                        else acc = std::min(acc, v);
                    }
                    if (c.op == ReduceOp::Mean) acc /= static_cast<double>(rlen);
                    float ref = static_cast<float>(acc);
                    float got = ho[o * inner + i];
                    float diff = std::abs(got - ref);
                    max_diff = std::max(max_diff, diff);
                    if (!(diff <= 2e-4f + 2e-4f * std::abs(ref)) || std::isnan(got)) ++errs;
                }
            }
            report(c.label, errs, max_diff);
        }
    }
}

// =========================================================================
// 5. Transpose 2D & Permute Tests (All 5 DTypes, Fast Paths + General 4D)
// =========================================================================
void test_transpose_permute(Context& ctx, DeviceArena& arena) {
    std::printf("\n=== [5] Transpose 2D & Permute (F32/BF16/F16/I8/U8, Eager + L0) ===\n");
    const DType dts[] = {DType::F32, DType::BF16, DType::F16, DType::I8, DType::U8};

    // 5a. Transpose 2D across all 5 dtypes (aligned + odd)
    for (DType dt : dts) {
        for (int odd = 0; odd < 2; ++odd) {
            arena.reset();
            const int M = odd ? 137 : 256;
            const int N = odd ? 293 : 512;
            const size_t eb = dtype_size(dt);
            const size_t n = static_cast<size_t>(M) * N;
            std::vector<uint8_t> hin(n * eb), hout(n * eb, 0);
            for (size_t i = 0; i < hin.size(); ++i) hin[i] = static_cast<uint8_t>((i * 131 + 7) & 0xFF);

            auto din = TensorView::make_2d(arena.allocate(hin.size()), M, N, dt);
            auto dout = TensorView::make_2d(arena.allocate(hout.size()), N, M, dt);
            ctx.copy_sync(din.data, hin.data(), hin.size());
            if (odd) {
                run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                    return l0::append_transpose_2d_l0(ctx, cl, din, dout);
                });
            } else {
                transpose_2d(ctx, din, dout);
                ctx.sync_compute();
            }
            ctx.copy_sync(hout.data(), dout.data, hout.size());
            int errs = 0;
            for (int r = 0; r < M; ++r) {
                for (int c = 0; c < N; ++c) {
                    if (std::memcmp(&hin[(static_cast<size_t>(r) * N + c) * eb],
                                    &hout[(static_cast<size_t>(c) * M + r) * eb], eb) != 0) {
                        ++errs;
                    }
                }
            }
            std::string lbl = std::string("TR2D_") + dtype_name(dt) + (odd ? " 137x293 L0" : " 256x512 Eager");
            report(lbl.c_str(), errs);
        }
    }

    // 5b. Permute (Identity, 3D, NCHW<->NHWC, BSHD<->BHSD aligned/odd, General 4D)
    struct PCase {
        const char* label;
        std::vector<int64_t> shape;
        std::vector<int> perm;
        DType dt;
        bool use_l0;
    };
    const PCase pcases[] = {
        {"PERM identity [4,16,32] BF16 L0",        {4, 16, 32},      {0, 1, 2},    DType::BF16, true},
        {"PERM 3D [0,2,1] [4,37,53] F32 Eager",    {4, 37, 53},      {0, 2, 1},    DType::F32,  false},
        {"PERM 3D [1,2,0] [5,7,11] F16 L0",        {5, 7, 11},       {1, 2, 0},    DType::F16,  true},
        {"PERM 3D [2,0,1] [5,7,11] I8 L0",         {5, 7, 11},       {2, 0, 1},    DType::I8,   true},
        {"PERM NCHW->NHWC [2,64,28,28] BF16 L0",   {2, 64, 28, 28},  {0, 2, 3, 1}, DType::BF16, true},
        {"PERM NHWC->NCHW [2,28,28,64] F32 Eager", {2, 28, 28, 64},  {0, 3, 1, 2}, DType::F32,  false},
        {"PERM NCHW->NHWC [2,17,13,11] U8 L0",     {2, 17, 13, 11},  {0, 2, 3, 1}, DType::U8,   true},
        {"PERM BSHD->BHSD [2,64,8,128] BF16 L0",   {2, 64, 8, 128},  {0, 2, 1, 3}, DType::BF16, true},
        {"PERM BHSD->BSHD [2,8,64,65] odd F32 L0", {2, 8, 64, 65},   {0, 2, 1, 3}, DType::F32,  true},
        {"PERM BSHD->BHSD [2,17,5,19] odd I8 Eag", {2, 17, 5, 19},   {0, 2, 1, 3}, DType::I8,   false},
        {"PERM Gen4D [3,1,0,2] [3,5,7,11] BF16",   {3, 5, 7, 11},    {3, 1, 0, 2}, DType::BF16, true},
        {"PERM Gen4D [2,3,1,0] [3,4,5,6] F32 Eag", {3, 4, 5, 6},     {2, 3, 1, 0}, DType::F32,  false},
        {"PERM Gen4D [2,0,3,1] [3,4,5,6] U8 L0",   {3, 4, 5, 6},     {2, 0, 3, 1}, DType::U8,   true},
    };

    for (const auto& c : pcases) {
        arena.reset();
        const int ndim = static_cast<int>(c.shape.size());
        const size_t eb = dtype_size(c.dt);
        std::vector<int64_t> out_shape(ndim);
        int64_t total = 1;
        for (int i = 0; i < ndim; ++i) {
            out_shape[i] = c.shape[c.perm[i]];
            total *= c.shape[i];
        }
        std::vector<uint8_t> hin(static_cast<size_t>(total) * eb);
        std::vector<uint8_t> hout(hin.size(), 0);
        for (size_t i = 0; i < hin.size(); ++i) hin[i] = static_cast<uint8_t>((i * 73 + 19) & 0xFF);

        auto mk = [&](void* ptr, const std::vector<int64_t>& sh) {
            if (ndim == 2) return TensorView::make_2d(ptr, sh[0], sh[1], c.dt);
            if (ndim == 3) return TensorView::make_3d(ptr, sh[0], sh[1], sh[2], c.dt);
            return TensorView::make_4d(ptr, sh[0], sh[1], sh[2], sh[3], c.dt);
        };
        auto din = mk(arena.allocate(hin.size()), c.shape);
        auto dout = mk(arena.allocate(hout.size()), out_shape);
        ctx.copy_sync(din.data, hin.data(), hin.size());
        if (c.use_l0) {
            run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_permute_l0(ctx, cl, din, dout, c.perm);
            });
        } else {
            permute(ctx, din, dout, c.perm);
            ctx.sync_compute();
        }
        ctx.copy_sync(hout.data(), dout.data, hout.size());

        // CPU reference
        std::vector<int64_t> in_st(ndim, 1), out_st(ndim, 1);
        for (int i = ndim - 2; i >= 0; --i) {
            in_st[i] = in_st[i + 1] * c.shape[i + 1];
            out_st[i] = out_st[i + 1] * out_shape[i + 1];
        }
        int errs = 0;
        for (int64_t idx = 0; idx < total; ++idx) {
            int64_t rem = idx;
            int64_t src_idx = 0;
            for (int d = 0; d < ndim; ++d) {
                int64_t coord = rem / out_st[d];
                rem %= out_st[d];
                src_idx += coord * in_st[c.perm[d]];
            }
            if (std::memcmp(&hin[static_cast<size_t>(src_idx) * eb],
                            &hout[static_cast<size_t>(idx) * eb], eb) != 0) {
                ++errs;
            }
        }
        report(c.label, errs);
    }
}

// =========================================================================
// 6. Cast Tensor Tests (ALL 25 combinations of F32/BF16/F16/I8/U8)
// =========================================================================
double read_as_double(const void* buf, size_t idx, DType dt) {
    switch (dt) {
        case DType::F32:  return static_cast<double>(static_cast<const float*>(buf)[idx]);
        case DType::BF16: return static_cast<double>(static_cast<float>(static_cast<const bf16*>(buf)[idx]));
        case DType::F16:  return static_cast<double>(static_cast<float>(static_cast<const f16*>(buf)[idx]));
        case DType::I8:   return static_cast<double>(static_cast<const int8_t*>(buf)[idx]);
        case DType::U8:   return static_cast<double>(static_cast<const uint8_t*>(buf)[idx]);
        default: return 0.0;
    }
}

void test_cast_tensor(Context& ctx, DeviceArena& arena) {
    std::printf("\n=== [6] Cast Tensor (All 25 Combinations, Odd Tail + Saturation, Eager + L0) ===\n");
    const DType dts[] = {DType::F32, DType::BF16, DType::F16, DType::I8, DType::U8};
    const int64_t N = 1031; // odd tail (1031 = 128*8 + 7)
    int combo_idx = 0;

    for (DType src_dt : dts) {
        for (DType dst_dt : dts) {
            arena.reset();
            const size_t src_bytes = static_cast<size_t>(N) * dtype_size(src_dt);
            const size_t dst_bytes = static_cast<size_t>(N) * dtype_size(dst_dt);
            std::vector<uint8_t> hsrc(src_bytes), hdst(dst_bytes, 0);

            // Populate values spanning negative, zero, positive, and saturation range
            auto base_vals = rand_f32(static_cast<size_t>(N), 701 + combo_idx, -150.0f, 280.0f);
            for (int64_t i = 0; i < N; ++i) {
                float v = base_vals[i];
                if (src_dt == DType::F32) reinterpret_cast<float*>(hsrc.data())[i] = v;
                else if (src_dt == DType::BF16) reinterpret_cast<bf16*>(hsrc.data())[i] = bf16(v);
                else if (src_dt == DType::F16) reinterpret_cast<f16*>(hsrc.data())[i] = f16(v);
                else if (src_dt == DType::I8) reinterpret_cast<int8_t*>(hsrc.data())[i] = static_cast<int8_t>((i % 255) - 128);
                else if (src_dt == DType::U8) reinterpret_cast<uint8_t*>(hsrc.data())[i] = static_cast<uint8_t>(i % 256);
            }

            auto din = TensorView::make_1d(arena.allocate(src_bytes), N, src_dt);
            auto dout = TensorView::make_1d(arena.allocate(dst_bytes), N, dst_dt);
            ctx.copy_sync(din.data, hsrc.data(), src_bytes);

            const bool use_l0 = (combo_idx & 1) != 0;
            if (use_l0) {
                run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                    return l0::append_cast_tensor_l0(ctx, cl, din, dout);
                });
            } else {
                cast_tensor(ctx, din, dout);
                ctx.sync_compute();
            }
            ctx.copy_sync(hdst.data(), dout.data, dst_bytes);

            int errs = 0;
            float max_diff = 0.0f;
            for (int64_t i = 0; i < N; ++i) {
                double sv = read_as_double(hsrc.data(), static_cast<size_t>(i), src_dt);
                double ref = sv;
                if (dst_dt == DType::I8) {
                    if (src_dt == DType::U8) ref = std::min(127.0, sv);
                    else ref = std::rint(std::clamp(sv, -128.0, 127.0));
                } else if (dst_dt == DType::U8) {
                    if (src_dt == DType::I8) ref = std::max(0.0, sv);
                    else ref = std::rint(std::clamp(sv, 0.0, 255.0));
                } else if (dst_dt == DType::BF16) {
                    ref = static_cast<double>(static_cast<float>(bf16(static_cast<float>(sv))));
                } else if (dst_dt == DType::F16) {
                    ref = static_cast<double>(static_cast<float>(f16(static_cast<float>(sv))));
                }
                double got = read_as_double(hdst.data(), static_cast<size_t>(i), dst_dt);
                float diff = static_cast<float>(std::abs(got - ref));
                max_diff = std::max(max_diff, diff);
                float tol = (dst_dt == DType::BF16 || dst_dt == DType::F16)
                                ? (1e-2f + 1e-2f * static_cast<float>(std::abs(ref)))
                                : 1e-5f;
                if (!(diff <= tol) || std::isnan(got)) ++errs;
            }
            std::string lbl = std::string("CAST ") + dtype_name(src_dt) + " -> " +
                              dtype_name(dst_dt) + (use_l0 ? " (L0)" : " (Eager)");
            report(lbl.c_str(), errs, max_diff);
            ++combo_idx;
        }
    }
}

// =========================================================================
// 7. Concat Tests (K=1,2,3,4,6 inputs, multi-axis, all 5 dtypes, aligned+odd)
// =========================================================================
void test_concat(Context& ctx, DeviceArena& arena) {
    std::printf("\n=== [7] Concat (K=1..6, Multi-Axis, All 5 DTypes, Eager + L0) ===\n");
    struct Case {
        const char* label;
        std::vector<int64_t> base_shape;
        int axis;
        std::vector<int64_t> ax_sizes;
        DType dt;
        bool use_l0;
    };
    const Case cases[] = {
        {"CAT 2-in ax=1 [4,*,16,16] BF16 v16 L0",  {4, 0, 16, 16},  1, {32, 48},             DType::BF16, true},
        {"CAT 3-in ax=-1 [16,32,*] F32 v16 Eag",   {16, 32, 0},    -1, {16, 32, 48},         DType::F32,  false},
        {"CAT 4-in ax=1 [8,*,14,14] F16 b4 L0",    {8, 0, 14, 14},  1, {6, 10, 14, 18},      DType::F16,  true},
        {"CAT 2-in ax=0 [*,37] odd I8 b1 Eag",     {0, 37},         0, {13, 29},             DType::I8,   false},
        {"CAT 3-in ax=1 [7,*,13] odd U8 b1 L0",    {7, 0, 13},      1, {3, 5, 7},            DType::U8,   true},
        {"CAT 6-in ax=2 [2,4,*,8] BF16 v16 L0",    {2, 4, 0, 8},    2, {4, 6, 8, 2, 10, 12}, DType::BF16, true},
        {"CAT 1-in ax=0 [17,19] F32 Eager",        {0, 19},         0, {17},                 DType::F32,  false},
    };

    for (const auto& c : cases) {
        arena.reset();
        const int ndim = static_cast<int>(c.base_shape.size());
        const int ax = c.axis < 0 ? c.axis + ndim : c.axis;
        const size_t eb = dtype_size(c.dt);

        auto mk = [&](void* ptr, const std::vector<int64_t>& sh) {
            if (ndim == 1) return TensorView::make_1d(ptr, sh[0], c.dt);
            if (ndim == 2) return TensorView::make_2d(ptr, sh[0], sh[1], c.dt);
            if (ndim == 3) return TensorView::make_3d(ptr, sh[0], sh[1], sh[2], c.dt);
            return TensorView::make_4d(ptr, sh[0], sh[1], sh[2], sh[3], c.dt);
        };

        std::vector<TensorView> ins;
        std::vector<std::vector<uint8_t>> hins;
        int64_t sum_ax = 0;
        for (size_t k = 0; k < c.ax_sizes.size(); ++k) {
            auto sh = c.base_shape;
            sh[ax] = c.ax_sizes[k];
            sum_ax += c.ax_sizes[k];
            int64_t num = 1;
            for (auto d : sh) num *= d;
            std::vector<uint8_t> buf(static_cast<size_t>(num) * eb);
            for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i * 29 + k * 53 + 11) & 0xFF);
            auto tv = mk(arena.allocate(buf.size()), sh);
            ctx.copy_sync(tv.data, buf.data(), buf.size());
            ins.push_back(tv);
            hins.push_back(std::move(buf));
        }

        auto out_sh = c.base_shape;
        out_sh[ax] = sum_ax;
        int64_t out_num = 1;
        for (auto d : out_sh) out_num *= d;
        std::vector<uint8_t> hout(static_cast<size_t>(out_num) * eb, 0);
        auto dout = mk(arena.allocate(hout.size()), out_sh);

        if (c.use_l0) {
            run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_concat_l0(ctx, cl, ins, dout, c.axis);
            });
        } else {
            concat(ctx, ins, dout, c.axis);
            ctx.sync_compute();
        }
        ctx.copy_sync(hout.data(), dout.data, hout.size());

        // CPU reference
        int64_t outer = 1, inner = 1;
        for (int i = 0; i < ax; ++i) outer *= out_sh[i];
        for (int i = ax + 1; i < ndim; ++i) inner *= out_sh[i];
        const size_t inner_b = static_cast<size_t>(inner) * eb;
        const size_t out_row_b = static_cast<size_t>(sum_ax) * inner_b;

        int errs = 0;
        size_t dst_col_b = 0;
        for (size_t k = 0; k < ins.size(); ++k) {
            const size_t sl_b = static_cast<size_t>(c.ax_sizes[k]) * inner_b;
            for (int64_t o = 0; o < outer; ++o) {
                if (std::memcmp(&hins[k][static_cast<size_t>(o) * sl_b],
                                &hout[static_cast<size_t>(o) * out_row_b + dst_col_b], sl_b) != 0) {
                    ++errs;
                }
            }
            dst_col_b += sl_b;
        }
        report(c.label, errs);
    }
}

void test_rms_unit_and_fused_3in1(Context& ctx, DeviceArena& arena) {
    std::printf("\n=== [8] RMSNorm Unit-Offset & Fused 3-in-1 Post+Add+Pre (BF16, Eager + L0) ===\n");
    auto check_case = [&](const char* label, int rows, int cols, bool unit_next, bool use_l0) {
        arena.reset();
        auto hp = rand_f32(static_cast<size_t>(rows) * cols, 101u + cols + rows, -1.5f, 1.5f);
        auto hh = rand_f32(static_cast<size_t>(rows) * cols, 202u + cols + rows, -1.5f, 1.5f);
        auto hpw = rand_f32(cols, 303u, -0.5f, 0.5f);
        auto hnw = rand_f32(cols, 404u, -0.5f, 0.5f);
        auto bp = to_bf16(hp), bh = to_bf16(hh), bpw = to_bf16(hpw), bnw = to_bf16(hnw);
        auto* dp = arena.allocate(bp.size() * 2, 64);
        auto* dh = arena.allocate(bh.size() * 2, 64);
        auto* dpw = arena.allocate(bpw.size() * 2, 64);
        auto* dnw = arena.allocate(bnw.size() * 2, 64);
        auto* dn = arena.allocate(bp.size() * 2, 64);
        auto* dr = arena.allocate(bp.size() * 2, 64);
        ctx.copy_sync(dp, bp.data(), bp.size() * 2);
        ctx.copy_sync(dh, bh.data(), bh.size() * 2);
        ctx.copy_sync(dpw, bpw.data(), bpw.size() * 2);
        ctx.copy_sync(dnw, bnw.data(), bnw.size() * 2);
        auto vp = TensorView::make_2d(dp, rows, cols, DType::BF16);
        auto vh = TensorView::make_2d(dh, rows, cols, DType::BF16);
        auto vpw = TensorView::make_1d(dpw, cols, DType::BF16);
        auto vnw = TensorView::make_1d(dnw, cols, DType::BF16);
        auto vn = TensorView::make_2d(dn, rows, cols, DType::BF16);
        auto vr = TensorView::make_2d(dr, rows, cols, DType::BF16);

        const float peps = 1e-8f, neps = 1e-5f;
        if (use_l0) {
            run_l0_once(ctx, [&](ze_command_list_handle_t cl) {
                l0::append_rms_norm_unit_offset_bf16_l0(ctx, cl, vp, &vpw, vr, peps, true);
                zeCommandListAppendBarrier(cl, nullptr, 0, nullptr);
                return l0::append_post_norm_add_pre_norm_unit_offset_bf16_l0(
                    ctx, cl, vp, &vpw, vh, &vnw, &vn, peps, neps, true, unit_next);
            });
        } else {
            rms_norm_unit_offset_bf16(ctx, vp, &vpw, vr, peps, true);
            post_norm_add_pre_norm_unit_offset_bf16(ctx, vp, &vpw, vh, &vnw, &vn, peps, neps, true, unit_next);
            ctx.sync_compute();
        }
        std::vector<bf16> got_r(bp.size()), got_h(bh.size()), got_n(bp.size());
        ctx.copy_sync(got_r.data(), dr, got_r.size() * 2);
        ctx.copy_sync(got_h.data(), dh, got_h.size() * 2);
        ctx.copy_sync(got_n.data(), dn, got_n.size() * 2);

        int errs = 0;
        float max_d = 0.0f;
        for (int r = 0; r < rows; ++r) {
            double sp = 0.0;
            for (int c = 0; c < cols; ++c) {
                double v = static_cast<float>(bp[r * cols + c]);
                sp += v * v;
            }
            float inv_p = 1.0f / std::sqrt(static_cast<float>(sp / cols) + peps);
            std::vector<float> hnew(cols);
            double sh = 0.0;
            for (int c = 0; c < cols; ++c) {
                float pn = static_cast<float>(bp[r * cols + c]) * inv_p * (1.0f + static_cast<float>(bpw[c]));
                float dr_e = std::abs(static_cast<float>(got_r[r * cols + c]) - static_cast<float>(bf16(pn)));
                max_d = std::max(max_d, dr_e);
                if (dr_e > 2e-2f) ++errs;
                float hb = static_cast<float>(bf16(static_cast<float>(bh[r * cols + c]) + static_cast<float>(bf16(pn))));
                hnew[c] = hb;
                sh += static_cast<double>(hb) * hb;
                float dh_e = std::abs(static_cast<float>(got_h[r * cols + c]) - hb);
                max_d = std::max(max_d, dh_e);
                if (dh_e > 2e-2f) ++errs;
            }
            float inv_h = 1.0f / std::sqrt(static_cast<float>(sh / cols) + neps);
            for (int c = 0; c < cols; ++c) {
                float nw = static_cast<float>(bnw[c]);
                float yn = hnew[c] * inv_h * (unit_next ? (1.0f + nw) : nw);
                float dn_e = std::abs(static_cast<float>(got_n[r * cols + c]) - static_cast<float>(bf16(yn)));
                max_d = std::max(max_d, dn_e);
                if (dn_e > 2e-2f) ++errs;
            }
        }
        report(label, errs, max_d);
    };
    check_case("RMSUnit+3in1 1x6656 unit_next Eager",   1, 6656, true,  false);
    check_case("RMSUnit+3in1 16x6656 unit_next L0",    16, 6656, true,  true);
    check_case("RMSUnit+3in1 12x6656 final_norm L0",   12, 6656, false, true);
    check_case("RMSUnit+3in1 5x333 odd unit_next L0",   5,  333, true,  true);
}

} // namespace

int main() {
    try {
        Context ctx;
        const auto& info = ctx.device_info();
        std::printf("===========================================================================\n");
        std::printf("  Aurex Module-2 Unit Tests (Norm + BF16 Softmax + Reduce + Tensor Glue)\n");
        std::printf("  Device: %s | EUs=%u\n", info.name.c_str(), info.num_eus);
        std::printf("===========================================================================\n");

        DeviceArena arena(ctx, 128 * 1024 * 1024);

        test_layernorm(ctx, arena);
        test_groupnorm(ctx, arena);
        test_softmax_bf16(ctx, arena);
        test_reduce(ctx, arena);
        test_transpose_permute(ctx, arena);
        test_cast_tensor(ctx, arena);
        test_concat(ctx, arena);
        test_rms_unit_and_fused_3in1(ctx, arena);

        // GraphBuilder lowering coverage for groupnorm_bf16/f32, softmax_bf16, reduce_f32, transpose_2d, permute
        {
            aurex::test::TestRunner runner("norm_tensor_graph_lowering");
            runner.run_case("GraphBuilder groupnorm/softmax/reduce_f32/transpose_2d/permute", [&]() {
                DeviceArena gb_arena(ctx, 8u << 20);
                const int C = 4, H = 4, W = 4, num_groups = 2, sm_rows = 2, sm_cols = 32;
                const float eps = 1e-5f;
                aurex::test::ScopedDeviceBuffer<bf16> d_gn16(ctx, C * H * W), d_sm16(ctx, sm_rows * sm_cols), d_sm16_out(ctx, sm_rows * sm_cols);
                aurex::test::ScopedDeviceBuffer<bf16> d_t2_out(ctx, sm_cols * sm_rows), d_p_out(ctx, C * H * W);
                aurex::test::ScopedDeviceBuffer<float> d_gn32(ctx, C * H * W), d_r32_out(ctx, C * H);
                auto h_gn16 = to_bf16(rand_f32(C * H * W, 901, -1.5f, 1.5f));
                auto h_gn32 = rand_f32(C * H * W, 902, -1.5f, 1.5f);
                auto h_sm16 = to_bf16(rand_f32(sm_rows * sm_cols, 903, -2.0f, 2.0f));
                d_gn16.upload(h_gn16);
                d_gn32.upload(h_gn32);
                d_sm16.upload(h_sm16);

                GraphBuilder gb(ctx, gb_arena);
                auto tid_g16 = gb.bind_external(TensorView::make_4d(d_gn16.data(), 1, C, H, W, DType::BF16));
                auto tid_g32 = gb.bind_external(TensorView::make_4d(d_gn32.data(), 1, C, H, W, DType::F32));
                auto tid_s16 = gb.bind_external(TensorView::make_2d(d_sm16.data(), sm_rows, sm_cols, DType::BF16));
                auto y_g16 = gb.groupnorm_bf16(tid_g16, num_groups);
                gb.permute(y_g16, {0, 2, 3, 1}, gb.bind_external(TensorView::make_4d(d_p_out.data(), 1, H, W, C, DType::BF16)));
                auto y_g32 = gb.groupnorm_f32(tid_g32, num_groups);
                gb.reduce_f32(y_g32, 3, ReduceOp::Sum, false,
                              gb.bind_external(TensorView::make_3d(d_r32_out.data(), 1, C, H, DType::F32)));
                auto y_sm = gb.softmax_bf16(tid_s16, gb.bind_external(TensorView::make_2d(d_sm16_out.data(), sm_rows, sm_cols, DType::BF16)));
                gb.transpose_2d(y_sm, gb.bind_external(TensorView::make_2d(d_t2_out.data(), sm_cols, sm_rows, DType::BF16)));

                ExecutableGraph g = gb.compile(false, false);
                g.replay(true);
                auto h_p = d_p_out.download();
                auto h_sm = d_sm16_out.download();
                auto h_t2 = d_t2_out.download();
                auto h_r32 = d_r32_out.download();

                // 1. CPU reference: groupnorm_bf16 -> permute({0, 2, 3, 1})
                std::vector<bf16> ref_gn16(C * H * W);
                const int cpg = C / num_groups;
                const int gsize = cpg * H * W;
                for (int grp = 0; grp < num_groups; ++grp) {
                    const int base = grp * gsize;
                    double mean = 0.0;
                    for (int i = 0; i < gsize; ++i) mean += static_cast<double>(static_cast<float>(h_gn16[base + i]));
                    mean /= gsize;
                    double var = 0.0;
                    for (int i = 0; i < gsize; ++i) {
                        const double d = static_cast<double>(static_cast<float>(h_gn16[base + i])) - mean;
                        var += d * d;
                    }
                    const double inv_std = 1.0 / std::sqrt(var / gsize + eps);
                    for (int i = 0; i < gsize; ++i) {
                        const double v = (static_cast<double>(static_cast<float>(h_gn16[base + i])) - mean) * inv_std;
                        ref_gn16[base + i] = bf16(static_cast<float>(v));
                    }
                }
                int p_errs = 0;
                for (int h_i = 0; h_i < H; ++h_i) {
                    for (int w_i = 0; w_i < W; ++w_i) {
                        for (int c_i = 0; c_i < C; ++c_i) {
                            const float got = static_cast<float>(h_p[(h_i * W + w_i) * C + c_i]);
                            const float ref = static_cast<float>(ref_gn16[(c_i * H + h_i) * W + w_i]);
                            if (!std::isfinite(got) || std::abs(got - ref) > 3e-2f + 2e-2f * std::abs(ref)) ++p_errs;
                        }
                    }
                }

                // 2. CPU reference: groupnorm_f32 -> reduce_f32(axis=3, Sum)
                std::vector<double> ref_gn32(C * H * W);
                for (int grp = 0; grp < num_groups; ++grp) {
                    const int base = grp * gsize;
                    double mean = 0.0;
                    for (int i = 0; i < gsize; ++i) mean += static_cast<double>(h_gn32[base + i]);
                    mean /= gsize;
                    double var = 0.0;
                    for (int i = 0; i < gsize; ++i) {
                        const double d = static_cast<double>(h_gn32[base + i]) - mean;
                        var += d * d;
                    }
                    const double inv_std = 1.0 / std::sqrt(var / gsize + eps);
                    for (int i = 0; i < gsize; ++i) {
                        ref_gn32[base + i] = (static_cast<double>(h_gn32[base + i]) - mean) * inv_std;
                    }
                }
                int r32_errs = 0;
                for (int c_i = 0; c_i < C; ++c_i) {
                    for (int h_i = 0; h_i < H; ++h_i) {
                        double ref_sum = 0.0;
                        for (int w_i = 0; w_i < W; ++w_i) ref_sum += ref_gn32[(c_i * H + h_i) * W + w_i];
                        const float got = h_r32[c_i * H + h_i];
                        if (!std::isfinite(got) || std::abs(got - ref_sum) > 1e-4 + 1e-4 * std::abs(ref_sum)) ++r32_errs;
                    }
                }

                // 3. CPU reference: softmax_bf16 & transpose_2d
                int sm_errs = 0, t2_errs = 0;
                for (int r = 0; r < sm_rows; ++r) {
                    double mx = static_cast<float>(h_sm16[r * sm_cols]);
                    for (int c = 1; c < sm_cols; ++c) mx = std::max(mx, static_cast<double>(static_cast<float>(h_sm16[r * sm_cols + c])));
                    double denom = 0.0;
                    for (int c = 0; c < sm_cols; ++c) denom += std::exp(static_cast<double>(static_cast<float>(h_sm16[r * sm_cols + c])) - mx);
                    for (int c = 0; c < sm_cols; ++c) {
                        const double ref = std::exp(static_cast<double>(static_cast<float>(h_sm16[r * sm_cols + c])) - mx) / denom;
                        const double got = static_cast<double>(static_cast<float>(h_sm[r * sm_cols + c]));
                        if (!std::isfinite(got) || std::abs(got - ref) > 1e-2) ++sm_errs;
                        if (!(static_cast<float>(h_t2[c * sm_rows + r]) == static_cast<float>(h_sm[r * sm_cols + c]))) ++t2_errs;
                    }
                }

                runner.check(p_errs == 0, "GraphBuilder::groupnorm_bf16 + permute full-buffer reference");
                runner.check(r32_errs == 0, "GraphBuilder::groupnorm_f32 + reduce_f32 full-buffer reference");
                runner.check(sm_errs == 0, "GraphBuilder::softmax_bf16 full-buffer reference");
                runner.check(t2_errs == 0, "GraphBuilder::transpose_2d full-buffer reference");
            });
            if (runner.summarize() == 0) {
                ++g_pass;
            } else {
                ++g_fail;
            }
        }

        std::printf("\n=== Kernel Hardware Diagnostics (spillMemSize / localMemSize) ===\n");
        ctx.dump_kernel_diagnostics();

        std::printf("\n===========================================================================\n");
        std::printf("  SUMMARY: %d PASSED, %d FAILED (total=%d)\n", g_pass, g_fail, g_pass + g_fail);
        std::printf("===========================================================================\n");
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
