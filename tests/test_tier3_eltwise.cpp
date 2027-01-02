#include "aurex/aurex.hpp"
#include "test_common.hpp"
#include "aurex/ops_eltwise_ext.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace aurex;

namespace {

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

void fill_f32(std::vector<float>& v, uint32_t seed, float lo = -1.5f, float hi = 1.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& x : v) x = d(rng);
}

void fill_bf16(std::vector<bf16>& v, uint32_t seed, float lo = -1.5f, float hi = 1.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& x : v) x = bf16(d(rng));
}

void fill_f16(std::vector<f16>& v, uint32_t seed, float lo = -1.5f, float hi = 1.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& x : v) x = f16(d(rng));
}

template <typename T>
double to_f64(T v) {
    return static_cast<double>(static_cast<float>(v));
}

double ref_gelu_tanh(double x) {
    const double inner = 0.7978845608028654 * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + std::tanh(inner));
}

double ref_gelu_erf(double x) {
    return 0.5 * x * (1.0 + std::erf(x * 0.7071067811865475));
}

double ref_sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

// Helper to run an L0 append function through a fresh Regular Command List.
template <typename AppendFn>
void run_l0_once(Context& ctx, AppendFn&& fn) {
    ze_command_list_desc_t cl_desc{
        ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx.compute_ordinal(), 0};
    ze_command_list_handle_t cl = nullptr;
    ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cl_desc, &cl),
             "zeCommandListCreate(test)");
    try {
        fn(cl);
        ze_check(zeCommandListClose(cl), "zeCommandListClose(test)");
        ctx.execute_command_list(cl, true);
        ze_check(zeCommandListDestroy(cl), "zeCommandListDestroy(test)");
    } catch (...) {
        if (cl) (void)zeCommandListDestroy(cl);
        throw;
    }
}

// =========================================================================
// Test 1: Tier-3 Fusion - All New Unary & Binary Ops (F32 / BF16 / F16)
// =========================================================================
template <typename T>
void test_tier3_all_pointwise_typed(Context& ctx, DType dt, const char* dt_label,
                                    float atol, float rtol) {
    DeviceArena arena(ctx, 32 * 1024 * 1024);
    auto& compiler = ctx.tier3_compiler();

    for (auto [rows, cols] : std::vector<std::pair<int, int>>{{64, 512}, {17, 333}}) {
        arena.reset();
        const size_t n = static_cast<size_t>(rows) * cols;
        std::vector<float> ha_f(n), hb_f(n), hbc_f(cols);
        fill_f32(ha_f, 101 + rows, -1.5f, 1.5f);
        fill_f32(hb_f, 102 + cols, 0.5f, 2.0f);   // strictly positive for Div/Log/Sqrt/Rsqrt
        fill_f32(hbc_f, 103 + rows, -0.5f, 0.5f); // 1D broadcast

        std::vector<T> ha(n), hb(n), hbc(cols), ho1(n), ho2(n);
        for (size_t i = 0; i < n; ++i) {
            ha[i] = static_cast<T>(ha_f[i]);
            hb[i] = static_cast<T>(hb_f[i]);
        }
        for (int c = 0; c < cols; ++c) hbc[c] = static_cast<T>(hbc_f[c]);

        void* da = arena.allocate(n * sizeof(T));
        void* db = arena.allocate(n * sizeof(T));
        void* dbc = arena.allocate(cols * sizeof(T));
        void* do1 = arena.allocate(n * sizeof(T));
        void* do2 = arena.allocate(n * sizeof(T));
        ctx.copy_sync(da, ha.data(), n * sizeof(T));
        ctx.copy_sync(db, hb.data(), n * sizeof(T));
        ctx.copy_sync(dbc, hbc.data(), cols * sizeof(T));

        // Cluster A: Exercises Sub, Div, Max, Min, ReLU, Sigmoid, Tanh, Abs, Neg, Clamp, GeluErf
        // Inputs: 0=a, 1=b, 2=bc(1d)
        // v3  = Sub(a, bc)              (1D broadcast Sub!)
        // v4  = Div(v3, b)
        // v5  = Max(v4, b)
        // v6  = Min(v5, a)
        // v7  = Abs(v6)
        // v8  = Neg(v7)
        // v9  = Clamp(v8, -0.8, 0.8)
        // v10 = GeluErf(v9)
        // v11 = Tanh(v10)
        // v12 = Sigmoid(v11)
        // v13 = ReLU(v12 - 0.52) -> via Scale(1, -0.52) then ReLU (output 1)
        Tier3ClusterSpec specA;
        specA.rows = rows;
        specA.cols = cols;
        specA.has_row_reduction = false;
        specA.values.resize(15);
        for (auto& vs : specA.values) vs.dtype = dt;
        specA.values[0].is_input = true;
        specA.values[1].is_input = true;
        specA.values[2].is_input = true;
        specA.values[2].is_1d_broadcast = true;
        specA.values[14].is_output = true;

        specA.nodes = {
            {Tier3OpKind::Sub,     0,  2,  3,  0.0f,  0.0f, -1},
            {Tier3OpKind::Div,     3,  1,  4,  0.0f,  0.0f, -1},
            {Tier3OpKind::Max,     4,  1,  5,  0.0f,  0.0f, -1},
            {Tier3OpKind::Min,     5,  0,  6,  0.0f,  0.0f, -1},
            {Tier3OpKind::Abs,     6, -1,  7,  0.0f,  0.0f, -1},
            {Tier3OpKind::Neg,     7, -1,  8,  0.0f,  0.0f, -1},
            {Tier3OpKind::Clamp,   8, -1,  9, -0.8f,  0.8f, -1},
            {Tier3OpKind::GeluErf, 9, -1, 10,  0.0f,  0.0f, -1},
            {Tier3OpKind::Tanh,   10, -1, 11,  0.0f,  0.0f, -1},
            {Tier3OpKind::Sigmoid,11, -1, 12,  0.0f,  0.0f, -1},
            {Tier3OpKind::Scale,  12, -1, 13,  1.0f, -0.52f, -1},
            {Tier3OpKind::ReLU,   13, -1, 14,  0.0f,  0.0f, -1},
        };

        const auto& kA = compiler.compile_or_load(specA);
        check_true(kA.wg_size <= 128, "Tier-3 pointwise WG <= 128");
        if (dt == DType::F16) {
            check_true(kA.ocl_source.find("#pragma OPENCL EXTENSION cl_khr_fp16 : enable") != std::string::npos,
                       "Tier-3 F16 enables cl_khr_fp16");
        }
        compiler.execute_eager(kA, {da, db, dbc}, {do1}, rows, cols, true);
        ctx.copy_sync(ho1.data(), do1, n * sizeof(T));

        int errsA = 0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const size_t idx = static_cast<size_t>(r) * cols + c;
                double a = to_f64(ha[idx]);
                double b = to_f64(hb[idx]);
                double bc = to_f64(hbc[c]);
                double v = a - bc;
                v = v / b;
                v = std::max(v, b);
                v = std::min(v, a);
                v = std::fabs(v);
                v = -v;
                v = std::min(std::max(v, -0.8), 0.8);
                v = ref_gelu_erf(v);
                v = std::tanh(v);
                v = ref_sigmoid(v);
                v = v - 0.52;
                v = std::max(v, 0.0);
                double got = to_f64(ho1[idx]);
                if (!(std::fabs(got - v) <= atol + rtol * std::fabs(v)) || std::isnan(got)) ++errsA;
            }
        }
        if (errsA != 0) {
            std::fprintf(stderr, "Tier-3 ClusterA [%s %dx%d] errs=%d\n", dt_label, rows, cols, errsA);
        }
        check_true(errsA == 0, "Tier-3 pointwise ClusterA 0 errors");

        // Cluster B: Exercises Exp, Log, Sqrt, Rsqrt on strictly positive input b
        // v1 = Exp(b * 0.25) -> via Scale(b, 0.25, 0) -> Exp -> Sqrt -> Log -> Add(1.5) -> Rsqrt
        Tier3ClusterSpec specB;
        specB.rows = rows;
        specB.cols = cols;
        specB.has_row_reduction = false;
        specB.values.resize(7);
        for (auto& vs : specB.values) vs.dtype = dt;
        specB.values[0].is_input = true;
        specB.values[6].is_output = true;
        specB.nodes = {
            {Tier3OpKind::Scale, 0, -1, 1, 0.25f, 0.0f, -1},
            {Tier3OpKind::Exp,   1, -1, 2, 0.0f,  0.0f, -1},
            {Tier3OpKind::Sqrt,  2, -1, 3, 0.0f,  0.0f, -1},
            {Tier3OpKind::Log,   3, -1, 4, 0.0f,  0.0f, -1},
            {Tier3OpKind::Scale, 4, -1, 5, 1.0f,  1.5f, -1},
            {Tier3OpKind::Rsqrt, 5, -1, 6, 0.0f,  0.0f, -1},
        };
        const auto& kB = compiler.compile_or_load(specB);
        check_true(kB.wg_size <= 128, "Tier-3 pointwise math WG <= 128");
        compiler.execute_eager(kB, {db}, {do2}, rows, cols, true);
        ctx.copy_sync(ho2.data(), do2, n * sizeof(T));

        int errsB = 0;
        for (size_t i = 0; i < n; ++i) {
            double v = to_f64(hb[i]) * 0.25;
            v = std::exp(v);
            v = std::sqrt(v);
            v = std::log(v);
            v = v + 1.5;
            v = 1.0 / std::sqrt(v);
            double got = to_f64(ho2[i]);
            if (!(std::fabs(got - v) <= atol + rtol * std::fabs(v)) || std::isnan(got)) ++errsB;
        }
        if (errsB != 0) {
            std::fprintf(stderr, "Tier-3 ClusterB [%s %dx%d] errs=%d\n", dt_label, rows, cols, errsB);
        }
        check_true(errsB == 0, "Tier-3 pointwise ClusterB (Exp/Sqrt/Log/Rsqrt) 0 errors");
    }
}

void test_1_tier3_pointwise(Context& ctx) {
    std::printf("[Test 1] Tier-3 All New Unary/Binary Ops (F32 / BF16 / F16, aligned + odd)...\n");
    test_tier3_all_pointwise_typed<float>(ctx, DType::F32, "F32", 2e-4f, 2e-4f);
    test_tier3_all_pointwise_typed<bf16>(ctx, DType::BF16, "BF16", 2.5e-2f, 2.5e-2f);
    test_tier3_all_pointwise_typed<f16>(ctx, DType::F16, "F16", 1e-2f, 1e-2f);
    std::printf("  [PASS] Test 1 (Tier-3 Sub/Div/Max/Min/ReLU/Sigmoid/Tanh/Exp/Log/Sqrt/Rsqrt/Abs/Neg/Clamp/GeluErf F32/BF16/F16: 0 errors)\n");
}

// =========================================================================
// Test 2: Tier-3 Fused Add + GELU + LayerNorm (with/without weight & bias,
//         F32 / BF16 / F16, aligned + odd, large mean stability, disk cache)
// =========================================================================
template <typename T>
void test_tier3_layernorm_typed(Context& ctx, DType dt, const char* dt_label,
                                bool use_weight, bool use_bias, bool materialize_sum,
                                float atol, float rtol, float mean_shift = 0.0f) {
    DeviceArena arena(ctx, 64 * 1024 * 1024);
    auto& compiler = ctx.tier3_compiler();

    for (auto [rows, cols] : std::vector<std::pair<int, int>>{{64, 512}, {19, 333}, {512, 4096}}) {
        arena.reset();
        const size_t n = static_cast<size_t>(rows) * cols;
        std::vector<float> hx_f(n), hr_f(n), hw_f(cols), hb_f(cols);
        fill_f32(hx_f, 201 + rows, -1.0f + mean_shift, 1.0f + mean_shift);
        fill_f32(hr_f, 202 + cols, -0.5f, 0.5f);
        fill_f32(hw_f, 203 + rows, 0.5f, 1.5f);
        fill_f32(hb_f, 204 + cols, -0.3f, 0.3f);

        std::vector<T> hx(n), hr(n), hw(cols), hb(cols), hsum(n), hout(n);
        for (size_t i = 0; i < n; ++i) {
            hx[i] = static_cast<T>(hx_f[i]);
            hr[i] = static_cast<T>(hr_f[i]);
        }
        for (int c = 0; c < cols; ++c) {
            hw[c] = static_cast<T>(hw_f[c]);
            hb[c] = static_cast<T>(hb_f[c]);
        }

        void* dx = arena.allocate(n * sizeof(T));
        void* dr = arena.allocate(n * sizeof(T));
        void* dw = arena.allocate(cols * sizeof(T));
        void* db = arena.allocate(cols * sizeof(T));
        void* dsum = arena.allocate(n * sizeof(T));
        void* dout = arena.allocate(n * sizeof(T));
        ctx.copy_sync(dx, hx.data(), n * sizeof(T));
        ctx.copy_sync(dr, hr.data(), n * sizeof(T));
        ctx.copy_sync(dw, hw.data(), cols * sizeof(T));
        ctx.copy_sync(db, hb.data(), cols * sizeof(T));

        // Values:
        // 0: x (in)
        // 1: r (in)
        // 2: sum = Add(0, 1) (optional output)
        // 3: gelu = GELU(2)
        // optional w_vid (in, 1d_bcast), optional b_vid (in, 1d_bcast)
        // out_vid = LayerNorm(3, w_vid, b_vid, eps) (out)
        Tier3ClusterSpec spec;
        spec.rows = rows;
        spec.cols = cols;
        spec.has_row_reduction = true;
        spec.reduction_kind = Tier3OpKind::LayerNorm;

        auto add_val = [&](bool is_in, bool is_out, bool is_1d) -> int32_t {
            int32_t id = static_cast<int32_t>(spec.values.size());
            spec.values.push_back(Tier3ValueSpec{dt, is_in, is_out, is_1d});
            return id;
        };

        int32_t v_x = add_val(true, false, false);
        int32_t v_r = add_val(true, false, false);
        int32_t v_sum = add_val(false, materialize_sum, false);
        int32_t v_gelu = add_val(false, false, false);
        int32_t v_w = use_weight ? add_val(true, false, true) : -1;
        int32_t v_b = use_bias ? add_val(true, false, true) : -1;
        int32_t v_out = add_val(false, true, false);

        const float eps = 1e-5f;
        spec.nodes = {
            {Tier3OpKind::Add,       v_x,   v_r, v_sum,  0.0f, 0.0f, -1},
            {Tier3OpKind::GELU,      v_sum,  -1, v_gelu, 0.0f, 0.0f, -1},
            {Tier3OpKind::LayerNorm, v_gelu, v_w, v_out, eps,  0.0f, v_b},
        };

        std::vector<void*> in_ptrs = {dx, dr};
        if (use_weight) in_ptrs.push_back(dw);
        if (use_bias) in_ptrs.push_back(db);
        std::vector<void*> out_ptrs;
        if (materialize_sum) out_ptrs.push_back(dsum);
        out_ptrs.push_back(dout);

        const auto& compiled = compiler.compile_or_load(spec);
        check_true(compiled.wg_size <= 256, "Tier-3 LayerNorm WG <= 256 (<=16 HW threads @ SG=16)");
        ze_kernel_properties_t kprops{ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES};
        if (zeKernelGetProperties(compiled.ze_kernel, &kprops) == ZE_RESULT_SUCCESS) {
            check_true(kprops.spillMemSize == 0 && kprops.privateMemSize == 0,
                       "Tier-3 register-cached LayerNorm zero spill & zero privateMemSize");
        }
        compiler.execute_eager(compiled, in_ptrs, out_ptrs, rows, cols, true);
        ctx.copy_sync(hout.data(), dout, n * sizeof(T));
        if (materialize_sum) ctx.copy_sync(hsum.data(), dsum, n * sizeof(T));

        int errs = 0;
        for (int r = 0; r < rows; ++r) {
            std::vector<double> gvals(cols);
            double mean = 0.0;
            for (int c = 0; c < cols; ++c) {
                const size_t idx = static_cast<size_t>(r) * cols + c;
                double s = to_f64(hx[idx]) + to_f64(hr[idx]);
                if (materialize_sum) {
                    double got_s = to_f64(hsum[idx]);
                    if (!(std::fabs(got_s - s) <= atol + rtol * std::fabs(s))) ++errs;
                }
                double g = ref_gelu_tanh(s);
                gvals[c] = g;
                mean += g;
            }
            mean /= static_cast<double>(cols);
            double var = 0.0;
            for (int c = 0; c < cols; ++c) {
                double d = gvals[c] - mean;
                var += d * d;
            }
            var /= static_cast<double>(cols);
            double inv = 1.0 / std::sqrt(var + eps);
            for (int c = 0; c < cols; ++c) {
                double ref = (gvals[c] - mean) * inv;
                if (use_weight) ref *= to_f64(hw[c]);
                if (use_bias) ref += to_f64(hb[c]);
                double got = to_f64(hout[static_cast<size_t>(r) * cols + c]);
                if (!(std::fabs(got - ref) <= atol + rtol * std::fabs(ref)) || std::isnan(got)) ++errs;
            }
        }
        if (errs != 0) {
            std::fprintf(stderr, "Tier-3 Add+GELU+LN [%s w=%d b=%d mat=%d %dx%d] errs=%d\n",
                         dt_label, (int)use_weight, (int)use_bias, (int)materialize_sum, rows, cols, errs);
        }
        check_true(errs == 0, "Tier-3 Add+GELU+LayerNorm 0 errors");
    }
}

void test_2_tier3_layernorm_and_cache(Context& ctx) {
    std::printf("[Test 2] Tier-3 Fused Add+GELU+LayerNorm (w+b / w-only / none, F32/BF16/F16, Welford stability + disk cache)...\n");
    namespace fs = std::filesystem;
    const fs::path test_cache = fs::temp_directory_path() / "aurex_tier3_eltwise_test_cache";
    std::error_code ec;
    fs::remove_all(test_cache, ec);
    auto& compiler = ctx.tier3_compiler();
    compiler.clear_memory_cache();
    compiler.set_cache_dir(test_cache.string());

    // F32: weight+bias, weight-only, no weight/bias, materialized residual sum, large mean shift (200 & 1000)
    test_tier3_layernorm_typed<float>(ctx, DType::F32, "F32", true,  true,  false, 5e-4f, 5e-4f);
    test_tier3_layernorm_typed<float>(ctx, DType::F32, "F32", true,  false, false, 5e-4f, 5e-4f);
    test_tier3_layernorm_typed<float>(ctx, DType::F32, "F32", false, false, true,  5e-4f, 5e-4f);
    test_tier3_layernorm_typed<float>(ctx, DType::F32, "F32-shift200",  true, true, false, 2e-3f, 2e-3f, 200.0f);
    test_tier3_layernorm_typed<float>(ctx, DType::F32, "F32-shift1000", true, true, false, 2e-3f, 2e-3f, 1000.0f);

    // Verify cols > 4096 streaming fallback path (F32 Add+GELU+LayerNorm on 16x6144)
    {
        DeviceArena arena(ctx, 16 * 1024 * 1024);
        const int rows = 16, cols = 6144;
        const size_t n = static_cast<size_t>(rows) * cols;
        std::vector<float> hx(n), hr(n), hw(cols), hb(cols), hout(n);
        fill_f32(hx, 701, -1.0f, 1.0f);
        fill_f32(hr, 702, -0.5f, 0.5f);
        fill_f32(hw, 703, 0.5f, 1.5f);
        fill_f32(hb, 704, -0.3f, 0.3f);
        void* dx = arena.allocate(n * sizeof(float));
        void* dr = arena.allocate(n * sizeof(float));
        void* dw = arena.allocate(cols * sizeof(float));
        void* db = arena.allocate(cols * sizeof(float));
        void* dout = arena.allocate(n * sizeof(float));
        ctx.copy_sync(dx, hx.data(), n * sizeof(float));
        ctx.copy_sync(dr, hr.data(), n * sizeof(float));
        ctx.copy_sync(dw, hw.data(), cols * sizeof(float));
        ctx.copy_sync(db, hb.data(), cols * sizeof(float));
        Tier3ClusterSpec spec;
        spec.rows = rows;
        spec.cols = cols;
        spec.has_row_reduction = true;
        spec.reduction_kind = Tier3OpKind::LayerNorm;
        spec.values = {
            {DType::F32, true,  false, false}, // 0: x
            {DType::F32, true,  false, false}, // 1: r
            {DType::F32, false, false, false}, // 2: sum
            {DType::F32, false, false, false}, // 3: gelu
            {DType::F32, true,  false, true},  // 4: w
            {DType::F32, true,  false, true},  // 5: b
            {DType::F32, false, true,  false}, // 6: out
        };
        spec.nodes = {
            {Tier3OpKind::Add,       0,  1, 2, 0.0f, 0.0f, -1},
            {Tier3OpKind::GELU,      2, -1, 3, 0.0f, 0.0f, -1},
            {Tier3OpKind::LayerNorm, 3,  4, 6, 1e-5f, 0.0f, 5},
        };
        const auto& compiled = compiler.compile_or_load(spec);
        check_true(compiled.max_cols == 8192, "Tier-3 4096 < cols <= 8192 uses SLM-staged tier (max_cols == 8192)");
        compiler.execute_eager(compiled, {dx, dr, dw, db}, {dout}, rows, cols, true);
        ctx.copy_sync(hout.data(), dout, n * sizeof(float));
        int errs = 0;
        for (int r = 0; r < rows; ++r) {
            std::vector<double> gvals(cols);
            double mean = 0.0;
            for (int c = 0; c < cols; ++c) {
                const size_t idx = static_cast<size_t>(r) * cols + c;
                double g = ref_gelu_tanh(static_cast<double>(hx[idx]) + static_cast<double>(hr[idx]));
                gvals[c] = g;
                mean += g;
            }
            mean /= static_cast<double>(cols);
            double var = 0.0;
            for (int c = 0; c < cols; ++c) {
                double d = gvals[c] - mean;
                var += d * d;
            }
            var /= static_cast<double>(cols);
            double inv = 1.0 / std::sqrt(var + 1e-5);
            for (int c = 0; c < cols; ++c) {
                double ref = (gvals[c] - mean) * inv * hw[c] + hb[c];
                double got = hout[static_cast<size_t>(r) * cols + c];
                if (!(std::fabs(got - ref) <= 5e-4 + 5e-4 * std::fabs(ref)) || std::isnan(got)) ++errs;
            }
        }
        check_true(errs == 0, "Tier-3 cols=6144 streaming fallback 0 errors");
    }

    // BF16: weight+bias, weight-only, no weight/bias
    test_tier3_layernorm_typed<bf16>(ctx, DType::BF16, "BF16", true,  true,  true,  3e-2f, 3e-2f);
    test_tier3_layernorm_typed<bf16>(ctx, DType::BF16, "BF16", true,  false, false, 3e-2f, 3e-2f);
    test_tier3_layernorm_typed<bf16>(ctx, DType::BF16, "BF16", false, false, false, 3e-2f, 3e-2f);

    // F16: weight+bias, weight-only, no weight/bias
    test_tier3_layernorm_typed<f16>(ctx, DType::F16, "F16", true,  true,  false, 1.5e-2f, 1.5e-2f);
    test_tier3_layernorm_typed<f16>(ctx, DType::F16, "F16", true,  false, false, 1.5e-2f, 1.5e-2f);
    test_tier3_layernorm_typed<f16>(ctx, DType::F16, "F16", false, false, false, 1.5e-2f, 1.5e-2f);

    // Verify Cold JIT -> Memory Cache Hit -> Disk .zebin Cache Hit on F16 Add+GELU+LayerNorm
    {
        Tier3ClusterSpec spec;
        spec.rows = 32;
        spec.cols = 256;
        spec.has_row_reduction = true;
        spec.reduction_kind = Tier3OpKind::LayerNorm;
        spec.values = {
            {DType::F16, true,  false, false}, // 0: x
            {DType::F16, true,  false, false}, // 1: r
            {DType::F16, false, false, false}, // 2: sum
            {DType::F16, false, false, false}, // 3: gelu_erf
            {DType::F16, true,  false, true},  // 4: w
            {DType::F16, true,  false, true},  // 5: b
            {DType::F16, false, true,  false}, // 6: out
        };
        spec.nodes = {
            {Tier3OpKind::Add,       0,  1, 2, 0.0f, 0.0f, -1},
            {Tier3OpKind::GeluErf,   2, -1, 3, 0.0f, 0.0f, -1},
            {Tier3OpKind::LayerNorm, 3,  4, 6, 1e-5f, 0.0f, 5},
        };

        const size_t jit0 = compiler.stats().jit_compiles;
        const auto& k1 = compiler.compile_or_load(spec);
        check_true(compiler.stats().jit_compiles == jit0 + 1 && !k1.from_memory_cache && !k1.from_disk_cache,
                   "Cold JIT miss recorded");

        const size_t mem0 = compiler.stats().memory_hits;
        const auto& k2 = compiler.compile_or_load(spec);
        check_true(compiler.stats().memory_hits == mem0 + 1 && k2.from_memory_cache,
                   "In-memory cache hit recorded");

        compiler.clear_memory_cache();
        const size_t disk0 = compiler.stats().disk_hits;
        const auto& k3 = compiler.compile_or_load(spec);
        check_true(compiler.stats().disk_hits == disk0 + 1 && k3.from_disk_cache,
                   "Persistent disk .zebin cache hit recorded");
    }

    fs::remove_all(test_cache, ec);
    std::printf("  [PASS] Test 2 (Tier-3 Add+GELU+LayerNorm F32/BF16/F16 + Welford + Disk Cache: 0 errors)\n");
}

// =========================================================================
// Test 3: Standalone Unary Operators (BF16 & F32, Aligned + Odd, Eager + L0)
// =========================================================================
void test_3_standalone_unary(Context& ctx) {
    std::printf("[Test 3] Standalone Unary Eltwise Library (all 22 BF16/F32 ops, aligned + odd, Eager & L0)...\n");
    DeviceArena arena(ctx, 32 * 1024 * 1024);

    const std::vector<std::pair<int, int>> shapes = {{64, 1024}, {17, 333}, {1, 13}};

    auto check_unary_bf16 = [&](const char* name, float lo, float hi,
                                std::function<void(const TensorView&, const TensorView&)> eager_fn,
                                std::function<void(ze_command_list_handle_t, const TensorView&, const TensorView&)> l0_fn,
                                std::function<double(double)> ref_fn,
                                float atol = 2e-2f, float rtol = 2e-2f) {
        for (auto [rows, cols] : shapes) {
            arena.reset();
            const size_t n = static_cast<size_t>(rows) * cols;
            std::vector<bf16> hx(n), ho_e(n), ho_l(n);
            fill_bf16(hx, 301 + rows + cols, lo, hi);
            auto dx = TensorView::make_2d(arena.allocate(n * 2), rows, cols, DType::BF16);
            auto do_e = TensorView::make_2d(arena.allocate(n * 2), rows, cols, DType::BF16);
            auto do_l = TensorView::make_2d(arena.allocate(n * 2), rows, cols, DType::BF16);
            ctx.copy_sync(dx.data, hx.data(), dx.nbytes());

            eager_fn(dx, do_e);
            ctx.sync_compute();
            run_l0_once(ctx, [&](ze_command_list_handle_t cl) { l0_fn(cl, dx, do_l); });

            ctx.copy_sync(ho_e.data(), do_e.data, do_e.nbytes());
            ctx.copy_sync(ho_l.data(), do_l.data, do_l.nbytes());

            int errs = 0;
            for (size_t i = 0; i < n; ++i) {
                const double ref = ref_fn(to_f64(hx[i]));
                const double ge = to_f64(ho_e[i]);
                const double gl = to_f64(ho_l[i]);
                if (!(std::fabs(ge - ref) <= atol + rtol * std::fabs(ref)) || std::isnan(ge)) ++errs;
                if (!(std::fabs(gl - ref) <= atol + rtol * std::fabs(ref)) || std::isnan(gl)) ++errs;
            }
            if (errs != 0) {
                std::fprintf(stderr, "Unary BF16 %s [%dx%d] errs=%d\n", name, rows, cols, errs);
            }
            check_true(errs == 0, name);
        }
    };

    auto check_unary_f32 = [&](const char* name, float lo, float hi,
                               std::function<void(const TensorView&, const TensorView&)> eager_fn,
                               std::function<void(ze_command_list_handle_t, const TensorView&, const TensorView&)> l0_fn,
                               std::function<double(double)> ref_fn,
                               float atol = 1e-4f, float rtol = 1e-4f) {
        for (auto [rows, cols] : shapes) {
            arena.reset();
            const size_t n = static_cast<size_t>(rows) * cols;
            std::vector<float> hx(n), ho_e(n), ho_l(n);
            fill_f32(hx, 401 + rows + cols, lo, hi);
            auto dx = TensorView::make_2d(arena.allocate(n * 4), rows, cols, DType::F32);
            auto do_e = TensorView::make_2d(arena.allocate(n * 4), rows, cols, DType::F32);
            auto do_l = TensorView::make_2d(arena.allocate(n * 4), rows, cols, DType::F32);
            ctx.copy_sync(dx.data, hx.data(), dx.nbytes());

            eager_fn(dx, do_e);
            ctx.sync_compute();
            run_l0_once(ctx, [&](ze_command_list_handle_t cl) { l0_fn(cl, dx, do_l); });

            ctx.copy_sync(ho_e.data(), do_e.data, do_e.nbytes());
            ctx.copy_sync(ho_l.data(), do_l.data, do_l.nbytes());

            int errs = 0;
            for (size_t i = 0; i < n; ++i) {
                const double ref = ref_fn(static_cast<double>(hx[i]));
                const double ge = static_cast<double>(ho_e[i]);
                const double gl = static_cast<double>(ho_l[i]);
                if (!(std::fabs(ge - ref) <= atol + rtol * std::fabs(ref)) || std::isnan(ge)) ++errs;
                if (!(std::fabs(gl - ref) <= atol + rtol * std::fabs(ref)) || std::isnan(gl)) ++errs;
            }
            if (errs != 0) {
                std::fprintf(stderr, "Unary F32 %s [%dx%d] errs=%d\n", name, rows, cols, errs);
            }
            check_true(errs == 0, name);
        }
    };

    // BF16 Unary (12 ops)
    check_unary_bf16("gelu_bf16", -3.0f, 3.0f,
                     [&](auto& x, auto& o) { gelu_bf16(ctx, x, o); },
                     [&](auto cl, auto& x, auto& o) { l0::append_gelu_bf16_l0(ctx, cl, x, o); },
                     ref_gelu_tanh);
    check_unary_bf16("gelu_erf_bf16", -3.0f, 3.0f,
                     [&](auto& x, auto& o) { gelu_erf_bf16(ctx, x, o); },
                     [&](auto cl, auto& x, auto& o) { l0::append_gelu_erf_bf16_l0(ctx, cl, x, o); },
                     ref_gelu_erf);
    check_unary_bf16("relu_bf16", -3.0f, 3.0f,
                     [&](auto& x, auto& o) { relu_bf16(ctx, x, o); },
                     [&](auto cl, auto& x, auto& o) { l0::append_relu_bf16_l0(ctx, cl, x, o); },
                     [](double v) { return std::max(v, 0.0); });
    check_unary_bf16("sigmoid_bf16", -4.0f, 4.0f,
                     [&](auto& x, auto& o) { sigmoid_bf16(ctx, x, o); },
                     [&](auto cl, auto& x, auto& o) { l0::append_sigmoid_bf16_l0(ctx, cl, x, o); },
                     ref_sigmoid);
    check_unary_bf16("tanh_bf16", -3.0f, 3.0f,
                     [&](auto& x, auto& o) { tanh_bf16(ctx, x, o); },
                     [&](auto cl, auto& x, auto& o) { l0::append_tanh_bf16_l0(ctx, cl, x, o); },
                     [](double v) { return std::tanh(v); });
    check_unary_bf16("exp_bf16", -2.0f, 2.0f,
                     [&](auto& x, auto& o) { exp_bf16(ctx, x, o); },
                     [&](auto cl, auto& x, auto& o) { l0::append_exp_bf16_l0(ctx, cl, x, o); },
                     [](double v) { return std::exp(v); });
    check_unary_bf16("log_bf16", 0.1f, 5.0f,
                     [&](auto& x, auto& o) { log_bf16(ctx, x, o); },
                     [&](auto cl, auto& x, auto& o) { l0::append_log_bf16_l0(ctx, cl, x, o); },
                     [](double v) { return std::log(v); });
    check_unary_bf16("sqrt_bf16", 0.05f, 10.0f,
                     [&](auto& x, auto& o) { sqrt_bf16(ctx, x, o); },
                     [&](auto cl, auto& x, auto& o) { l0::append_sqrt_bf16_l0(ctx, cl, x, o); },
                     [](double v) { return std::sqrt(v); });
    check_unary_bf16("rsqrt_bf16", 0.1f, 10.0f,
                     [&](auto& x, auto& o) { rsqrt_bf16(ctx, x, o); },
                     [&](auto cl, auto& x, auto& o) { l0::append_rsqrt_bf16_l0(ctx, cl, x, o); },
                     [](double v) { return 1.0 / std::sqrt(v); });
    check_unary_bf16("abs_bf16", -3.0f, 3.0f,
                     [&](auto& x, auto& o) { abs_bf16(ctx, x, o); },
                     [&](auto cl, auto& x, auto& o) { l0::append_abs_bf16_l0(ctx, cl, x, o); },
                     [](double v) { return std::fabs(v); });
    check_unary_bf16("neg_bf16", -3.0f, 3.0f,
                     [&](auto& x, auto& o) { neg_bf16(ctx, x, o); },
                     [&](auto cl, auto& x, auto& o) { l0::append_neg_bf16_l0(ctx, cl, x, o); },
                     [](double v) { return -v; });
    check_unary_bf16("clamp_bf16", -3.0f, 3.0f,
                     [&](auto& x, auto& o) { clamp_bf16(ctx, x, -0.75f, 1.25f, o); },
                     [&](auto cl, auto& x, auto& o) { l0::append_clamp_bf16_l0(ctx, cl, x, -0.75f, 1.25f, o); },
                     [](double v) { return std::min(std::max(v, -0.75), 1.25); });
    check_unary_bf16("scale_bf16", -3.0f, 3.0f,
                     [&](auto& x, auto& o) { scale_bf16(ctx, x, 1.75f, -0.4f, o); },
                     [&](auto cl, auto& x, auto& o) { l0::append_scale_bf16_l0(ctx, cl, x, 1.75f, -0.4f, o); },
                     [](double v) { return v * 1.75 - 0.4; });

    // F32 Unary (11 ops)
    check_unary_f32("gelu_erf_f32", -3.0f, 3.0f,
                    [&](auto& x, auto& o) { gelu_erf_f32(ctx, x, o); },
                    [&](auto cl, auto& x, auto& o) { l0::append_gelu_erf_f32_l0(ctx, cl, x, o); },
                    ref_gelu_erf);
    check_unary_f32("relu_f32", -3.0f, 3.0f,
                    [&](auto& x, auto& o) { relu_f32(ctx, x, o); },
                    [&](auto cl, auto& x, auto& o) { l0::append_relu_f32_l0(ctx, cl, x, o); },
                    [](double v) { return std::max(v, 0.0); });
    check_unary_f32("sigmoid_f32", -4.0f, 4.0f,
                    [&](auto& x, auto& o) { sigmoid_f32(ctx, x, o); },
                    [&](auto cl, auto& x, auto& o) { l0::append_sigmoid_f32_l0(ctx, cl, x, o); },
                    ref_sigmoid);
    check_unary_f32("tanh_f32", -3.0f, 3.0f,
                    [&](auto& x, auto& o) { tanh_f32(ctx, x, o); },
                    [&](auto cl, auto& x, auto& o) { l0::append_tanh_f32_l0(ctx, cl, x, o); },
                    [](double v) { return std::tanh(v); });
    check_unary_f32("exp_f32", -2.0f, 2.0f,
                    [&](auto& x, auto& o) { exp_f32(ctx, x, o); },
                    [&](auto cl, auto& x, auto& o) { l0::append_exp_f32_l0(ctx, cl, x, o); },
                    [](double v) { return std::exp(v); });
    check_unary_f32("log_f32", 0.1f, 5.0f,
                    [&](auto& x, auto& o) { log_f32(ctx, x, o); },
                    [&](auto cl, auto& x, auto& o) { l0::append_log_f32_l0(ctx, cl, x, o); },
                    [](double v) { return std::log(v); });
    check_unary_f32("sqrt_f32", 0.05f, 10.0f,
                    [&](auto& x, auto& o) { sqrt_f32(ctx, x, o); },
                    [&](auto cl, auto& x, auto& o) { l0::append_sqrt_f32_l0(ctx, cl, x, o); },
                    [](double v) { return std::sqrt(v); });
    check_unary_f32("rsqrt_f32", 0.1f, 10.0f,
                    [&](auto& x, auto& o) { rsqrt_f32(ctx, x, o); },
                    [&](auto cl, auto& x, auto& o) { l0::append_rsqrt_f32_l0(ctx, cl, x, o); },
                    [](double v) { return 1.0 / std::sqrt(v); });
    check_unary_f32("abs_f32", -3.0f, 3.0f,
                    [&](auto& x, auto& o) { abs_f32(ctx, x, o); },
                    [&](auto cl, auto& x, auto& o) { l0::append_abs_f32_l0(ctx, cl, x, o); },
                    [](double v) { return std::fabs(v); });
    check_unary_f32("neg_f32", -3.0f, 3.0f,
                    [&](auto& x, auto& o) { neg_f32(ctx, x, o); },
                    [&](auto cl, auto& x, auto& o) { l0::append_neg_f32_l0(ctx, cl, x, o); },
                    [](double v) { return -v; });
    check_unary_f32("clamp_f32", -3.0f, 3.0f,
                    [&](auto& x, auto& o) { clamp_f32(ctx, x, -0.75f, 1.25f, o); },
                    [&](auto cl, auto& x, auto& o) { l0::append_clamp_f32_l0(ctx, cl, x, -0.75f, 1.25f, o); },
                    [](double v) { return std::min(std::max(v, -0.75), 1.25); });

    std::printf("  [PASS] Test 3 (All Standalone Unary Ops BF16/F32, Eager + L0, Aligned + Odd: 0 errors)\n");
}

// =========================================================================
// Test 4: Standalone Binary Operators (BF16 & F32, Same-Shape + 1D Bcast)
// =========================================================================
void test_4_standalone_binary(Context& ctx) {
    std::printf("[Test 4] Standalone Binary Library (Sub/Div/Max/Min BF16/F32, Same-Shape + 1D R/L Broadcast, Eager & L0)...\n");
    DeviceArena arena(ctx, 32 * 1024 * 1024);

    const std::vector<std::pair<int, int>> shapes = {{64, 1024}, {17, 333}, {5, 13}};

    auto check_binary_bf16 = [&](const char* name, float b_lo, float b_hi,
                                 std::function<void(const TensorView&, const TensorView&, const TensorView&)> eager_fn,
                                 std::function<void(ze_command_list_handle_t, const TensorView&, const TensorView&, const TensorView&)> l0_fn,
                                 std::function<double(double, double)> ref_fn) {
        for (auto [rows, cols] : shapes) {
            const size_t n = static_cast<size_t>(rows) * cols;
            for (int mode = 0; mode < 3; ++mode) { // 0=same, 1=bcast_right, 2=bcast_left
                arena.reset();
                const size_t na = (mode == 2) ? static_cast<size_t>(cols) : n;
                const size_t nb = (mode == 1) ? static_cast<size_t>(cols) : n;
                std::vector<bf16> ha(na), hb(nb), ho_e(n), ho_l(n);
                fill_bf16(ha, 501 + rows + mode, b_lo, b_hi);
                fill_bf16(hb, 502 + cols + mode, b_lo, b_hi);

                auto da = (mode == 2) ? TensorView::make_1d(arena.allocate(na * 2), cols, DType::BF16)
                                      : TensorView::make_2d(arena.allocate(na * 2), rows, cols, DType::BF16);
                auto db = (mode == 1) ? TensorView::make_1d(arena.allocate(nb * 2), cols, DType::BF16)
                                      : TensorView::make_2d(arena.allocate(nb * 2), rows, cols, DType::BF16);
                auto do_e = TensorView::make_2d(arena.allocate(n * 2), rows, cols, DType::BF16);
                auto do_l = TensorView::make_2d(arena.allocate(n * 2), rows, cols, DType::BF16);
                ctx.copy_sync(da.data, ha.data(), da.nbytes());
                ctx.copy_sync(db.data, hb.data(), db.nbytes());

                eager_fn(da, db, do_e);
                ctx.sync_compute();
                run_l0_once(ctx, [&](ze_command_list_handle_t cl) { l0_fn(cl, da, db, do_l); });

                ctx.copy_sync(ho_e.data(), do_e.data, do_e.nbytes());
                ctx.copy_sync(ho_l.data(), do_l.data, do_l.nbytes());

                int errs = 0;
                for (int r = 0; r < rows; ++r) {
                    for (int c = 0; c < cols; ++c) {
                        const size_t idx = static_cast<size_t>(r) * cols + c;
                        const double av = to_f64(mode == 2 ? ha[c] : ha[idx]);
                        const double bv = to_f64(mode == 1 ? hb[c] : hb[idx]);
                        const double ref = ref_fn(av, bv);
                        const double ge = to_f64(ho_e[idx]);
                        const double gl = to_f64(ho_l[idx]);
                        if (!(std::fabs(ge - ref) <= 2e-2 + 2e-2 * std::fabs(ref)) || std::isnan(ge)) ++errs;
                        if (!(std::fabs(gl - ref) <= 2e-2 + 2e-2 * std::fabs(ref)) || std::isnan(gl)) ++errs;
                    }
                }
                if (errs != 0) {
                    std::fprintf(stderr, "Binary BF16 %s mode=%d [%dx%d] errs=%d\n",
                                 name, mode, rows, cols, errs);
                }
                check_true(errs == 0, name);
            }
        }
    };

    auto check_binary_f32 = [&](const char* name, float b_lo, float b_hi,
                                std::function<void(const TensorView&, const TensorView&, const TensorView&)> eager_fn,
                                std::function<void(ze_command_list_handle_t, const TensorView&, const TensorView&, const TensorView&)> l0_fn,
                                std::function<double(double, double)> ref_fn) {
        for (auto [rows, cols] : shapes) {
            const size_t n = static_cast<size_t>(rows) * cols;
            for (int mode = 0; mode < 3; ++mode) {
                arena.reset();
                const size_t na = (mode == 2) ? static_cast<size_t>(cols) : n;
                const size_t nb = (mode == 1) ? static_cast<size_t>(cols) : n;
                std::vector<float> ha(na), hb(nb), ho_e(n), ho_l(n);
                fill_f32(ha, 601 + rows + mode, b_lo, b_hi);
                fill_f32(hb, 602 + cols + mode, b_lo, b_hi);

                auto da = (mode == 2) ? TensorView::make_1d(arena.allocate(na * 4), cols, DType::F32)
                                      : TensorView::make_2d(arena.allocate(na * 4), rows, cols, DType::F32);
                auto db = (mode == 1) ? TensorView::make_1d(arena.allocate(nb * 4), cols, DType::F32)
                                      : TensorView::make_2d(arena.allocate(nb * 4), rows, cols, DType::F32);
                auto do_e = TensorView::make_2d(arena.allocate(n * 4), rows, cols, DType::F32);
                auto do_l = TensorView::make_2d(arena.allocate(n * 4), rows, cols, DType::F32);
                ctx.copy_sync(da.data, ha.data(), da.nbytes());
                ctx.copy_sync(db.data, hb.data(), db.nbytes());

                eager_fn(da, db, do_e);
                ctx.sync_compute();
                run_l0_once(ctx, [&](ze_command_list_handle_t cl) { l0_fn(cl, da, db, do_l); });

                ctx.copy_sync(ho_e.data(), do_e.data, do_e.nbytes());
                ctx.copy_sync(ho_l.data(), do_l.data, do_l.nbytes());

                int errs = 0;
                for (int r = 0; r < rows; ++r) {
                    for (int c = 0; c < cols; ++c) {
                        const size_t idx = static_cast<size_t>(r) * cols + c;
                        const double av = static_cast<double>(mode == 2 ? ha[c] : ha[idx]);
                        const double bv = static_cast<double>(mode == 1 ? hb[c] : hb[idx]);
                        const double ref = ref_fn(av, bv);
                        const double ge = static_cast<double>(ho_e[idx]);
                        const double gl = static_cast<double>(ho_l[idx]);
                        if (!(std::fabs(ge - ref) <= 1e-4 + 1e-4 * std::fabs(ref)) || std::isnan(ge)) ++errs;
                        if (!(std::fabs(gl - ref) <= 1e-4 + 1e-4 * std::fabs(ref)) || std::isnan(gl)) ++errs;
                    }
                }
                if (errs != 0) {
                    std::fprintf(stderr, "Binary F32 %s mode=%d [%dx%d] errs=%d\n",
                                 name, mode, rows, cols, errs);
                }
                check_true(errs == 0, name);
            }
        }
    };

    check_binary_bf16("sub_bf16", -2.0f, 2.0f,
                      [&](auto& a, auto& b, auto& o) { sub_bf16(ctx, a, b, o); },
                      [&](auto cl, auto& a, auto& b, auto& o) { l0::append_sub_bf16_l0(ctx, cl, a, b, o); },
                      [](double a, double b) { return a - b; });
    check_binary_f32("sub_f32", -2.0f, 2.0f,
                     [&](auto& a, auto& b, auto& o) { sub_f32(ctx, a, b, o); },
                     [&](auto cl, auto& a, auto& b, auto& o) { l0::append_sub_f32_l0(ctx, cl, a, b, o); },
                     [](double a, double b) { return a - b; });

    check_binary_bf16("div_bf16", 0.4f, 3.0f,
                      [&](auto& a, auto& b, auto& o) { div_bf16(ctx, a, b, o); },
                      [&](auto cl, auto& a, auto& b, auto& o) { l0::append_div_bf16_l0(ctx, cl, a, b, o); },
                      [](double a, double b) { return a / b; });
    check_binary_f32("div_f32", 0.4f, 3.0f,
                     [&](auto& a, auto& b, auto& o) { div_f32(ctx, a, b, o); },
                     [&](auto cl, auto& a, auto& b, auto& o) { l0::append_div_f32_l0(ctx, cl, a, b, o); },
                     [](double a, double b) { return a / b; });

    check_binary_bf16("max_bf16", -2.0f, 2.0f,
                      [&](auto& a, auto& b, auto& o) { max_bf16(ctx, a, b, o); },
                      [&](auto cl, auto& a, auto& b, auto& o) { l0::append_max_bf16_l0(ctx, cl, a, b, o); },
                      [](double a, double b) { return std::max(a, b); });
    check_binary_f32("max_f32", -2.0f, 2.0f,
                     [&](auto& a, auto& b, auto& o) { max_f32(ctx, a, b, o); },
                     [&](auto cl, auto& a, auto& b, auto& o) { l0::append_max_f32_l0(ctx, cl, a, b, o); },
                     [](double a, double b) { return std::max(a, b); });

    check_binary_bf16("min_bf16", -2.0f, 2.0f,
                      [&](auto& a, auto& b, auto& o) { min_bf16(ctx, a, b, o); },
                      [&](auto cl, auto& a, auto& b, auto& o) { l0::append_min_bf16_l0(ctx, cl, a, b, o); },
                      [](double a, double b) { return std::min(a, b); });
    check_binary_f32("min_f32", -2.0f, 2.0f,
                     [&](auto& a, auto& b, auto& o) { min_f32(ctx, a, b, o); },
                     [&](auto cl, auto& a, auto& b, auto& o) { l0::append_min_f32_l0(ctx, cl, a, b, o); },
                     [](double a, double b) { return std::min(a, b); });

    std::printf("  [PASS] Test 4 (All Standalone Binary Ops Sub/Div/Max/Min BF16/F32, Same + 1D R/L Bcast: 0 errors)\n");
}

// =========================================================================
// Test 5: Tier-3 v2 Features (Reduction+Epilogue, 3D/4D Flatten, Cast Fusion,
//         Non-Adjacent Clustering, SLM-Staged 8192 & Streaming 12288)
// =========================================================================
void test_5_tier3_v2_features(Context& ctx) {
    std::printf("[Test 5] Tier-3 v2 (Prologue+Red+Epilogue, 3D/4D Flatten, Cast Fusion, Non-Adjacent, Streaming 12288)...\n");

    // 5a: Prologue -> LayerNorm -> Epilogue (Add -> LayerNorm -> SiLU -> Mul) via GraphBuilder
    {
        DeviceArena arena(ctx, 16 * 1024 * 1024);
        const int rows = 32, cols = 512;
        const size_t n = static_cast<size_t>(rows) * cols;
        std::vector<float> hx(n), hr(n), hw(cols), hb(cols), hg(n), hout(n);
        fill_f32(hx, 801, -1.0f, 1.0f);
        fill_f32(hr, 802, -0.5f, 0.5f);
        fill_f32(hw, 803, 0.5f, 1.5f);
        fill_f32(hb, 804, -0.3f, 0.3f);
        fill_f32(hg, 805, -1.0f, 1.0f);

        auto dx = TensorView::make_2d(arena.allocate(n * 4), rows, cols, DType::F32);
        auto dr = TensorView::make_2d(arena.allocate(n * 4), rows, cols, DType::F32);
        auto dw = TensorView::make_1d(arena.allocate(cols * 4), cols, DType::F32);
        auto db = TensorView::make_1d(arena.allocate(cols * 4), cols, DType::F32);
        auto dg = TensorView::make_2d(arena.allocate(n * 4), rows, cols, DType::F32);
        auto dout = TensorView::make_2d(arena.allocate(n * 4), rows, cols, DType::F32);
        ctx.copy_sync(dx.data, hx.data(), n * 4);
        ctx.copy_sync(dr.data, hr.data(), n * 4);
        ctx.copy_sync(dw.data, hw.data(), cols * 4);
        ctx.copy_sync(db.data, hb.data(), cols * 4);
        ctx.copy_sync(dg.data, hg.data(), n * 4);

        DeviceArena work(ctx, 16 * 1024 * 1024);
        GraphBuilder gb(ctx, work);
        auto tx = gb.bind_external(dx), tr = gb.bind_external(dr);
        auto tw = gb.bind_external(dw), tb = gb.bind_external(db);
        auto tg = gb.bind_external(dg), to = gb.bind_external(dout);
        auto tsum = gb.residual_add_f32(tx, tr);
        auto tln  = gb.layernorm_f32(tsum, tw, tb, 1e-5f);
        auto tact = gb.silu_f32(tln);
        gb.mul_f32(tact, tg, to);
        auto eg = gb.compile(true, true);
        check_true(eg.stats().tier3_fused_clusters == 1, "5a: Prologue+LN+Epilogue fused into 1 cluster");
        check_true(eg.stats().tier3_eliminated_ops == 3, "5a: 3 ops eliminated");
        eg.replay(true);
        ctx.copy_sync(hout.data(), dout.data, n * 4);

        int errs = 0;
        for (int r = 0; r < rows; ++r) {
            std::vector<double> vals(cols);
            double mean = 0.0;
            for (int c = 0; c < cols; ++c) {
                vals[c] = static_cast<double>(hx[r * cols + c]) + static_cast<double>(hr[r * cols + c]);
                mean += vals[c];
            }
            mean /= cols;
            double var = 0.0;
            for (int c = 0; c < cols; ++c) { double d = vals[c] - mean; var += d * d; }
            var /= cols;
            double inv = 1.0 / std::sqrt(var + 1e-5);
            for (int c = 0; c < cols; ++c) {
                double ln = (vals[c] - mean) * inv * hw[c] + hb[c];
                double silu = ln / (1.0 + std::exp(-ln));
                double ref = silu * hg[r * cols + c];
                if (!(std::fabs(hout[r * cols + c] - ref) <= 5e-4 + 5e-4 * std::fabs(ref))) ++errs;
            }
        }
        check_true(errs == 0, "5a: Prologue+LN+Epilogue 0 errors");
    }

    // 5b: 3D Tensor Auto-Flatten + Reduction-Start + Cast Fusion (3D Softmax[F32] -> Scale -> Cast[BF16])
    {
        DeviceArena arena(ctx, 16 * 1024 * 1024);
        const int B = 2, S = 16, D = 128;
        const size_t n = static_cast<size_t>(B) * S * D;
        std::vector<float> hx(n);
        std::vector<bf16> hout(n);
        fill_f32(hx, 811, -2.0f, 2.0f);

        auto dx = TensorView::make_3d(arena.allocate(n * 4), B, S, D, DType::F32);
        auto dout = TensorView::make_3d(arena.allocate(n * 2), B, S, D, DType::BF16);
        ctx.copy_sync(dx.data, hx.data(), n * 4);

        DeviceArena work(ctx, 16 * 1024 * 1024);
        GraphBuilder gb(ctx, work);
        auto tx = gb.bind_external(dx), to = gb.bind_external(dout);
        auto tsm = gb.softmax_f32(tx);
        auto tsc = gb.scale_f32(tsm, 2.5f, 0.1f);
        gb.cast_tensor(tsc, DType::BF16, to);
        auto eg = gb.compile(true, true);
        check_true(eg.stats().tier3_fused_clusters == 1, "5b: 3D Softmax+Scale+Cast fused into 1 cluster");
        check_true(eg.stats().tier3_eliminated_ops == 2, "5b: 2 ops eliminated");
        eg.replay(true);
        ctx.copy_sync(hout.data(), dout.data, n * 2);

        int errs = 0;
        for (int r = 0; r < B * S; ++r) {
            double mx = -1e30;
            for (int c = 0; c < D; ++c) mx = std::max(mx, static_cast<double>(hx[r * D + c]));
            double sum = 0.0;
            for (int c = 0; c < D; ++c) sum += std::exp(static_cast<double>(hx[r * D + c]) - mx);
            for (int c = 0; c < D; ++c) {
                double ref = (std::exp(static_cast<double>(hx[r * D + c]) - mx) / sum) * 2.5 + 0.1;
                double got = to_f64(hout[r * D + c]);
                if (!(std::fabs(got - ref) <= 2e-2 + 2e-2 * std::fabs(ref))) ++errs;
            }
        }
        check_true(errs == 0, "5b: 3D Softmax+Scale+Cast 0 errors");
    }

    // 5c: Non-Adjacent Topological Clustering (interleaved unrelated op does not break fusion)
    {
        DeviceArena arena(ctx, 16 * 1024 * 1024);
        const int rows = 32, cols = 256;
        const size_t n = static_cast<size_t>(rows) * cols;
        std::vector<float> ha(n), hb(n), hc(n), ho1(n), ho2(n);
        fill_f32(ha, 821, -1.0f, 1.0f);
        fill_f32(hb, 822, -1.0f, 1.0f);
        fill_f32(hc, 823, -1.0f, 1.0f);

        auto da = TensorView::make_2d(arena.allocate(n * 4), rows, cols, DType::F32);
        auto db = TensorView::make_2d(arena.allocate(n * 4), rows, cols, DType::F32);
        auto dc = TensorView::make_2d(arena.allocate(n * 4), rows, cols, DType::F32);
        auto do1 = TensorView::make_2d(arena.allocate(n * 4), rows, cols, DType::F32);
        auto do2 = TensorView::make_2d(arena.allocate(n * 4), rows, cols, DType::F32);
        ctx.copy_sync(da.data, ha.data(), n * 4);
        ctx.copy_sync(db.data, hb.data(), n * 4);
        ctx.copy_sync(dc.data, hc.data(), n * 4);

        DeviceArena work(ctx, 16 * 1024 * 1024);
        GraphBuilder gb(ctx, work);
        auto ta = gb.bind_external(da), tb = gb.bind_external(db), tc = gb.bind_external(dc);
        auto to1 = gb.bind_external(do1), to2 = gb.bind_external(do2);
        auto t1 = gb.residual_add_f32(ta, tb);
        gb.relu_f32(tc, to2); // unrelated intervening op!
        gb.silu_f32(t1, to1); // consumes t1 -> should still fuse with t1!
        auto eg = gb.compile(true, true);
        check_true(eg.stats().tier3_fused_clusters == 1, "5c: Non-adjacent Add+SiLU fused across unrelated ReLU");
        eg.replay(true);
        ctx.copy_sync(ho1.data(), do1.data, n * 4);
        ctx.copy_sync(ho2.data(), do2.data, n * 4);

        int errs = 0;
        for (size_t i = 0; i < n; ++i) {
            double s = static_cast<double>(ha[i]) + static_cast<double>(hb[i]);
            double r1 = s / (1.0 + std::exp(-s));
            double r2 = std::max(0.0, static_cast<double>(hc[i]));
            if (!(std::fabs(ho1[i] - r1) <= 1e-4 + 1e-4 * std::fabs(r1))) ++errs;
            if (!(std::fabs(ho2[i] - r2) <= 1e-5)) ++errs;
        }
        check_true(errs == 0, "5c: Non-adjacent fusion 0 errors");
    }

    // 5d: Streaming fallback (cols = 12288 > 8192) with Softmax + Scale Epilogue (unmaterialized softmax)
    {
        DeviceArena arena(ctx, 16 * 1024 * 1024);
        const int rows = 8, cols = 12288;
        const size_t n = static_cast<size_t>(rows) * cols;
        std::vector<float> hx(n), hout(n);
        fill_f32(hx, 831, -2.0f, 2.0f);
        auto dx = TensorView::make_2d(arena.allocate(n * 4), rows, cols, DType::F32);
        auto dout = TensorView::make_2d(arena.allocate(n * 4), rows, cols, DType::F32);
        ctx.copy_sync(dx.data, hx.data(), n * 4);

        Tier3ClusterSpec spec;
        spec.rows = rows;
        spec.cols = cols;
        spec.has_row_reduction = true;
        spec.reduction_kind = Tier3OpKind::Softmax;
        spec.reduction_node_idx = 0;
        spec.values = {
            {DType::F32, true,  false, false}, // 0: x
            {DType::F32, false, false, false}, // 1: sm (unmaterialized!)
            {DType::F32, false, true,  false}, // 2: out
        };
        spec.nodes = {
            {Tier3OpKind::Softmax, 0, -1, 1, 0.0f, 0.0f, -1},
            {Tier3OpKind::Scale,   1, -1, 2, 3.0f, 0.5f, -1},
        };
        auto& compiler = ctx.tier3_compiler();
        const auto& compiled = compiler.compile_or_load(spec);
        check_true(compiled.max_cols == 0, "5d: cols=12288 uses streaming fallback (max_cols == 0)");
        compiler.execute_eager(compiled, {dx.data}, {dout.data}, rows, cols, true);
        ctx.copy_sync(hout.data(), dout.data, n * 4);

        int errs = 0;
        for (int r = 0; r < rows; ++r) {
            double mx = -1e30;
            for (int c = 0; c < cols; ++c) mx = std::max(mx, static_cast<double>(hx[r * cols + c]));
            double sum = 0.0;
            for (int c = 0; c < cols; ++c) sum += std::exp(static_cast<double>(hx[r * cols + c]) - mx);
            for (int c = 0; c < cols; ++c) {
                double ref = (std::exp(static_cast<double>(hx[r * cols + c]) - mx) / sum) * 3.0 + 0.5;
                if (!(std::fabs(hout[r * cols + c] - ref) <= 2e-4 + 2e-4 * std::fabs(ref))) ++errs;
            }
        }
        check_true(errs == 0, "5d: Streaming cols=12288 Softmax+Scale Epilogue 0 errors");
    }

    std::printf("  [PASS] Test 5 (Tier-3 v2: Prologue+Red+Epilogue, 3D Flatten, Cast, Non-Adjacent, SLM 6144 & Streaming 12288: 0 errors)\n");
}

} // namespace

int main() {
    try {
        Context ctx;
        const auto& info = ctx.device_info();
        std::printf("=== Aurex Tier-3 Fusion & Eltwise/Binary Verification Suite ===\n");
        std::printf("Device: %s (EUs=%u, compute_ord=%u, copy_ord=%u)\n",
                    info.name.c_str(), info.num_eus, info.compute_ordinal, info.copy_ordinal);

        test_1_tier3_pointwise(ctx);
        test_2_tier3_layernorm_and_cache(ctx);
        test_3_standalone_unary(ctx);
        test_4_standalone_binary(ctx);
        test_5_tier3_v2_features(ctx);
        // Regression Test 6: Tier-3 async execute_eager lifetime & GraphBuilder fusion aliasing/norm-weight guards
        {
            // 6a. Async execute_eager (sync=false) followed by immediate clear_memory_cache()
            {
                const int64_t rows = 16, cols = 256;
                const size_t n = static_cast<size_t>(rows * cols);
                std::vector<float> hx(n), hy(n), hout(n, 0.0f);
                for (size_t i = 0; i < n; ++i) {
                    hx[i] = static_cast<float>((i % 31) - 15) * 0.1f;
                    hy[i] = static_cast<float>((i % 19) - 9) * 0.1f;
                }
                DeviceArena a(ctx, 4 * 1024 * 1024);
                auto dx = TensorView::make_2d(a.allocate(n * sizeof(float)), rows, cols, DType::F32);
                auto dy = TensorView::make_2d(a.allocate(n * sizeof(float)), rows, cols, DType::F32);
                auto dout = TensorView::make_2d(a.allocate(n * sizeof(float)), rows, cols, DType::F32);
                ctx.copy_sync(dx.data, hx.data(), dx.nbytes());
                ctx.copy_sync(dy.data, hy.data(), dy.nbytes());

                Tier3ClusterSpec spec;
                spec.rows = rows; spec.cols = cols;
                spec.values = {
                    {DType::F32, true, false, false},
                    {DType::F32, true, false, false},
                    {DType::F32, false, true, false},
                };
                Tier3NodeSpec nd;
                nd.kind = Tier3OpKind::Add;
                nd.in0 = 0; nd.in1 = 1; nd.out = 2;
                spec.nodes.push_back(nd);

                auto& compiler = ctx.tier3_compiler();
                const auto& compiled = compiler.compile_or_load(spec);
                compiler.execute_eager(compiled, {dx.data, dy.data}, {dout.data}, rows, cols, /*sync=*/false);
                compiler.clear_memory_cache();
                ctx.copy_sync(hout.data(), dout.data, dout.nbytes());
                int errs = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (std::fabs(hout[i] - (hx[i] + hy[i])) > 1e-5f) ++errs;
                }
                check_true(errs == 0, "6a: Tier-3 async execute_eager + clear_memory_cache 0 errors");
            }
            // 6b. Pass 1a epilogue aliasing (GEMM output -> SiLU back into A) must NOT corrupt A
            {
                const int64_t M = 64, N = 64, K = 64;
                DeviceArena a(ctx, 8 * 1024 * 1024);
                DeviceArena work_f(ctx, 4 * 1024 * 1024);
                DeviceArena work_u(ctx, 4 * 1024 * 1024);
                auto dA = TensorView::make_2d(a.allocate(static_cast<size_t>(M * K) * 2), M, K, DType::BF16);
                auto dB = TensorView::make_2d(a.allocate(static_cast<size_t>(K * N) * 2), K, N, DType::BF16);
                auto dRefA = TensorView::make_2d(a.allocate(static_cast<size_t>(M * K) * 2), M, K, DType::BF16);
                std::vector<bf16> hA(M * K), hB(K * N);
                for (size_t i = 0; i < hA.size(); ++i) hA[i] = bf16(((int)(i % 13) - 6) * 0.05f);
                for (size_t i = 0; i < hB.size(); ++i) hB[i] = bf16(((int)(i % 11) - 5) * 0.05f);
                ctx.copy_sync(dA.data, hA.data(), dA.nbytes());
                ctx.copy_sync(dRefA.data, hA.data(), dRefA.nbytes());
                ctx.copy_sync(dB.data, hB.data(), dB.nbytes());

                GraphBuilder gb_f(ctx, work_f);
                auto tA = gb_f.bind_external(dA);
                auto tB = gb_f.bind_external(dB);
                auto tC = gb_f.gemm_bf16(tA, tB);
                gb_f.silu_bf16(tC, tA); // overwrites A after GEMM!
                auto eg_f = gb_f.compile(/*enable_fusion=*/true);
                check_true(eg_f.stats().absorbed_epilogues == 0, "6b: Pass 1a must reject epilogue aliasing GEMM input A");
                eg_f.replay(true);

                GraphBuilder gb_u(ctx, work_u);
                auto uA = gb_u.bind_external(dRefA);
                auto uB = gb_u.bind_external(dB);
                auto uC = gb_u.gemm_bf16(uA, uB);
                gb_u.silu_bf16(uC, uA);
                auto eg_u = gb_u.compile(/*enable_fusion=*/false);
                eg_u.replay(true);

                std::vector<bf16> out_f(M * K), out_u(M * K);
                ctx.copy_sync(out_f.data(), dA.data, dA.nbytes());
                ctx.copy_sync(out_u.data(), dRefA.data, dRefA.nbytes());
                int diffs = 0;
                for (size_t i = 0; i < out_f.size(); ++i) {
                    if (static_cast<float>(out_f[i]) != static_cast<float>(out_u[i])) ++diffs;
                }
                check_true(diffs == 0, "6b: Pass 1a aliased GEMM->SiLU matches unfused bit-exact");
            }
            // 6c. Pass 2.5 cluster-produced RmsNorm weight (rows=1) must NOT generate invalid OpenCL-C
            {
                const int64_t rows = 1, cols = 64;
                DeviceArena a(ctx, 4 * 1024 * 1024);
                DeviceArena wf(ctx, 4 * 1024 * 1024);
                DeviceArena wu(ctx, 4 * 1024 * 1024);
                auto dX = TensorView::make_2d(a.allocate(static_cast<size_t>(cols) * 4), rows, cols, DType::F32);
                auto dW = TensorView::make_2d(a.allocate(static_cast<size_t>(cols) * 4), rows, cols, DType::F32);
                auto dOutF = TensorView::make_2d(a.allocate(static_cast<size_t>(cols) * 4), rows, cols, DType::F32);
                auto dOutU = TensorView::make_2d(a.allocate(static_cast<size_t>(cols) * 4), rows, cols, DType::F32);
                std::vector<float> hX(cols), hW(cols);
                for (int i = 0; i < cols; ++i) { hX[i] = 0.25f + i * 0.01f; hW[i] = 1.0f + (i % 5) * 0.1f; }
                ctx.copy_sync(dX.data, hX.data(), dX.nbytes());
                ctx.copy_sync(dW.data, hW.data(), dW.nbytes());

                GraphBuilder gbf(ctx, wf);
                auto tx = gbf.bind_external(dX);
                auto tw = gbf.bind_external(dW);
                auto tw2 = gbf.scale_f32(tw, 2.0f);
                gbf.rmsnorm_f32(tx, tw2, 1e-5f, gbf.bind_external(dOutF));
                auto egf = gbf.compile(true, true);
                egf.replay(true);

                GraphBuilder gbu(ctx, wu);
                auto ux = gbu.bind_external(dX);
                auto uw = gbu.bind_external(dW);
                auto uw2 = gbu.scale_f32(uw, 2.0f);
                gbu.rmsnorm_f32(ux, uw2, 1e-5f, gbu.bind_external(dOutU));
                auto egu = gbu.compile(false, false);
                egu.replay(true);

                std::vector<float> of(cols), ou(cols);
                ctx.copy_sync(of.data(), dOutF.data, dOutF.nbytes());
                ctx.copy_sync(ou.data(), dOutU.data, dOutU.nbytes());
                int errs = 0;
                for (int i = 0; i < cols; ++i) {
                    if (std::fabs(of[i] - ou[i]) > 1e-5f) ++errs;
                }
                check_true(errs == 0, "6c: Pass 2.5 cluster-produced RmsNorm weight compiles & matches unfused");
            }
            std::printf("  [PASS] Test 6 (Tier-3 async lifetime + GraphBuilder aliasing & norm-weight guards: 0 errors)\n");
        }

        // GraphBuilder lowering coverage for all 28 BF16 & F32 eltwise/binary methods (disable fusion to exercise every op node)
        {
            aurex::test::TestRunner runner("eltwise_graph_lowering");
            runner.run_case("GraphBuilder 14 BF16 + 14 F32 eltwise/binary ops", [&]() {
                DeviceArena gb_arena(ctx, 8u << 20);
                const int R = 4, C = 64, N = R * C;
                aurex::test::ScopedDeviceBuffer<bf16> d_a16(ctx, N), d_b16(ctx, N), d_out16(ctx, N);
                aurex::test::ScopedDeviceBuffer<float> d_a32(ctx, N), d_b32(ctx, N), d_out32(ctx, N);
                // Choose non-uniform inputs in [2.4, 3.4] and [1.55, 1.75] so every intermediate stays
                // strictly inside the non-saturated domain of clamp(0.25, 4.0), max(x, b), and min(x, a).
                std::vector<float> h_a32(N), h_b32(N);
                std::vector<bf16> h_a16(N), h_b16(N);
                for (int i = 0; i < N; ++i) {
                    const float fa = 2.4f + static_cast<float>(i) / static_cast<float>(N - 1);
                    const float fb = 1.55f + 0.20f * static_cast<float>((i * 37) % N) / static_cast<float>(N - 1);
                    h_a32[i] = fa;
                    h_b32[i] = fb;
                    h_a16[i] = bf16(fa);
                    h_b16[i] = bf16(fb);
                }
                d_a16.upload(h_a16);
                d_b16.upload(h_b16);
                d_a32.upload(h_a32);
                d_b32.upload(h_b32);

                GraphBuilder gb(ctx, gb_arena);
                auto a16 = gb.bind_external(TensorView::make_2d(d_a16.data(), R, C, DType::BF16));
                auto b16 = gb.bind_external(TensorView::make_2d(d_b16.data(), R, C, DType::BF16));
                auto o16 = gb.bind_external(TensorView::make_2d(d_out16.data(), R, C, DType::BF16));
                auto x16 = gb.gelu_erf_bf16(a16);
                x16 = gb.sigmoid_bf16(x16);
                x16 = gb.tanh_bf16(x16);
                x16 = gb.exp_bf16(x16);
                x16 = gb.log_bf16(x16);
                x16 = gb.abs_bf16(x16);
                x16 = gb.clamp_bf16(x16, 0.25f, 4.0f);
                x16 = gb.sqrt_bf16(x16);
                x16 = gb.rsqrt_bf16(x16);
                x16 = gb.neg_bf16(x16);
                x16 = gb.sub_bf16(a16, x16);
                x16 = gb.div_bf16(x16, b16);
                x16 = gb.max_bf16(x16, b16);
                gb.min_bf16(x16, a16, o16);

                auto a32 = gb.bind_external(TensorView::make_2d(d_a32.data(), R, C, DType::F32));
                auto b32 = gb.bind_external(TensorView::make_2d(d_b32.data(), R, C, DType::F32));
                auto o32 = gb.bind_external(TensorView::make_2d(d_out32.data(), R, C, DType::F32));
                auto x32 = gb.gelu_erf_f32(a32);
                x32 = gb.sigmoid_f32(x32);
                x32 = gb.tanh_f32(x32);
                x32 = gb.exp_f32(x32);
                x32 = gb.log_f32(x32);
                x32 = gb.abs_f32(x32);
                x32 = gb.clamp_f32(x32, 0.25f, 4.0f);
                x32 = gb.sqrt_f32(x32);
                x32 = gb.rsqrt_f32(x32);
                x32 = gb.neg_f32(x32);
                x32 = gb.sub_f32(a32, x32);
                x32 = gb.div_f32(x32, b32);
                x32 = gb.max_f32(x32, b32);
                gb.min_f32(x32, a32, o32);

                ExecutableGraph g = gb.compile(/*enable_fusion=*/false, /*enable_tier3_jit=*/false);
                g.replay(true);
                auto h16 = d_out16.download();
                auto h32 = d_out32.download();

                auto eval_chain = [](double a, double b, bool round_bf16) -> double {
                    auto rnd = [&](double v) -> double {
                        return round_bf16 ? static_cast<double>(static_cast<float>(bf16(static_cast<float>(v)))) : v;
                    };
                    double x = rnd(ref_gelu_erf(a));
                    x = rnd(ref_sigmoid(x));
                    x = rnd(std::tanh(x));
                    x = rnd(std::exp(x));
                    x = rnd(std::log(x));
                    x = rnd(std::abs(x));
                    x = rnd(std::clamp(x, 0.25, 4.0));
                    x = rnd(std::sqrt(x));
                    x = rnd(1.0 / std::sqrt(x));
                    x = rnd(-x);
                    x = rnd(a - x);
                    x = rnd(x / b);
                    x = rnd(std::max(x, b));
                    x = rnd(std::min(x, a));
                    return x;
                };

                int errs16 = 0, errs32 = 0;
                for (int i = 0; i < N; ++i) {
                    const double ref16 = eval_chain(static_cast<double>(static_cast<float>(h_a16[i])),
                                                    static_cast<double>(static_cast<float>(h_b16[i])), true);
                    const double got16 = static_cast<double>(static_cast<float>(h16[i]));
                    if (!std::isfinite(got16) || std::abs(got16 - ref16) > 5e-2 + 3e-2 * std::abs(ref16)) ++errs16;

                    const double ref32 = eval_chain(static_cast<double>(h_a32[i]),
                                                    static_cast<double>(h_b32[i]), false);
                    const double got32 = static_cast<double>(h32[i]);
                    if (!std::isfinite(got32) || std::abs(got32 - ref32) > 1e-4 + 1e-4 * std::abs(ref32)) ++errs32;
                }
                runner.check(errs16 == 0, "BF16 14-op eltwise graph chain full-buffer reference");
                runner.check(errs32 == 0, "F32 14-op eltwise graph chain full-buffer reference");
            });
            if (runner.summarize() != 0) return 1;
        }

        std::printf("\n=== Kernel Hardware Diagnostics ===\n");
        ctx.dump_kernel_diagnostics();
        std::printf("\nALL TIER-3 & ELTWISE/BINARY TESTS PASSED (0 errors)!\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
