#include "aurex/ops.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/ext/oneapi/group_local_memory.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace aurex {

namespace {

// All Domain-I kernels below use group_local_memory_for_overwrite (NOT local_accessor)
// so their Level Zero ABI has ZERO hidden accessor arguments!

// --- RMSNorm F32 (WG=64, sub-group=16 -> 4 sub-groups, P12 tuned WG=64) ---
struct RmsNormF32Kernel {
    const float* x;
    const float* weight;
    float* out;
    int cols;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(grp);
        const int row = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const float* x_row = x + static_cast<size_t>(row) * cols;
        float* o_row = out + static_cast<size_t>(row) * cols;

        float sum_sq = 0.0f;
        if ((cols & 15) == 0) {
            const int nvec = cols / 16;
            const auto* xv = reinterpret_cast<const sycl::vec<float, 16>*>(x_row);
            for (int v = lid; v < nvec; v += 64) {
                sycl::vec<float, 16> d = xv[v];
#pragma unroll
                for (int i = 0; i < 16; ++i) sum_sq += d[i] * d[i];
            }
        } else {
            for (int c = lid; c < cols; c += 64) {
                const float v = x_row[c];
                sum_sq += v * v;
            }
        }

        const float sg_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>{});
        if (lane == 0) (*smem)[sg_id] = sg_sum;
        sycl::group_barrier(grp);

        float total_sq = 0.0f;
        if (sg_id == 0) {
            const float val = (lane < 4) ? (*smem)[lane] : 0.0f;
            const float tot = sycl::reduce_over_group(sg, val, sycl::plus<float>{});
            if (lane == 0) (*smem)[0] = sycl::rsqrt(tot / static_cast<float>(cols) + eps);
        }
        sycl::group_barrier(grp);
        const float inv_rms = (*smem)[0];

        if ((cols & 15) == 0) {
            const int nvec = cols / 16;
            const auto* xv = reinterpret_cast<const sycl::vec<float, 16>*>(x_row);
            const auto* wv = reinterpret_cast<const sycl::vec<float, 16>*>(weight);
            auto* ov = reinterpret_cast<sycl::vec<float, 16>*>(o_row);
            for (int v = lid; v < nvec; v += 64) {
                ov[v] = xv[v] * inv_rms * wv[v];
            }
        } else {
            for (int c = lid; c < cols; c += 64) {
                o_row[c] = x_row[c] * inv_rms * weight[c];
            }
        }
    }
};

// --- Fused ResidualAdd + RMSNorm F32 (single DRAM pass!) ---
struct FusedAddRmsNormF32Kernel {
    const float* x;
    const float* residual;
    const float* weight;
    float* y_sum_out;
    float* norm_out;
    int cols;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(grp);
        const int row = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const size_t base = static_cast<size_t>(row) * cols;
        const float* x_row = x + base;
        const float* r_row = residual + base;
        float* y_row = y_sum_out + base;
        float* n_row = norm_out + base;

        float sum_sq = 0.0f;
        if ((cols & 15) == 0) {
            const int nvec = cols / 16;
            const auto* xv = reinterpret_cast<const sycl::vec<float, 16>*>(x_row);
            const auto* rv = reinterpret_cast<const sycl::vec<float, 16>*>(r_row);
            auto* yv = reinterpret_cast<sycl::vec<float, 16>*>(y_row);
            for (int v = lid; v < nvec; v += 64) {
                sycl::vec<float, 16> s = xv[v] + rv[v];
                yv[v] = s;
#pragma unroll
                for (int i = 0; i < 16; ++i) sum_sq += s[i] * s[i];
            }
        } else {
            for (int c = lid; c < cols; c += 64) {
                const float s = x_row[c] + r_row[c];
                y_row[c] = s;
                sum_sq += s * s;
            }
        }

        const float sg_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>{});
        if (lane == 0) (*smem)[sg_id] = sg_sum;
        sycl::group_barrier(grp);

        if (sg_id == 0) {
            const float val = (lane < 4) ? (*smem)[lane] : 0.0f;
            const float tot = sycl::reduce_over_group(sg, val, sycl::plus<float>{});
            if (lane == 0) (*smem)[0] = sycl::rsqrt(tot / static_cast<float>(cols) + eps);
        }
        sycl::group_barrier(grp);
        const float inv_rms = (*smem)[0];

        if ((cols & 15) == 0) {
            const int nvec = cols / 16;
            const auto* yv = reinterpret_cast<const sycl::vec<float, 16>*>(y_row);
            const auto* wv = reinterpret_cast<const sycl::vec<float, 16>*>(weight);
            auto* nv = reinterpret_cast<sycl::vec<float, 16>*>(n_row);
            for (int v = lid; v < nvec; v += 64) {
                nv[v] = yv[v] * inv_rms * wv[v];
            }
        } else {
            for (int c = lid; c < cols; c += 64) {
                n_row[c] = y_row[c] * inv_rms * weight[c];
            }
        }
    }
};

// --- Softmax F32 (WG=256, sub-group=16 -> 16 sub-groups, P12 tuned WG=256) ---
struct SoftmaxF32Kernel {
    const float* x;
    float* out;
    int cols;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);
        const int row = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const float* x_row = x + static_cast<size_t>(row) * cols;
        float* o_row = out + static_cast<size_t>(row) * cols;

        float lmax = -INFINITY;
        for (int c = lid; c < cols; c += 256) {
            const float v = x_row[c];
            if (v > lmax) lmax = v;
        }
        const float sg_max = sycl::reduce_over_group(sg, lmax, sycl::maximum<float>{});
        if (lane == 0) (*smem)[sg_id] = sg_max;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            const float rmax = sycl::reduce_over_group(sg, (*smem)[lane], sycl::maximum<float>{});
            if (lane == 0) (*smem)[0] = rmax;
        }
        sycl::group_barrier(grp);
        const float row_max = (*smem)[0];
        sycl::group_barrier(grp);

        float lsum = 0.0f;
        for (int c = lid; c < cols; c += 256) {
            const float e = (row_max > -INFINITY) ? sycl::exp(x_row[c] - row_max) : 0.0f;
            o_row[c] = e;
            lsum += e;
        }
        const float sg_sum = sycl::reduce_over_group(sg, lsum, sycl::plus<float>{});
        if (lane == 0) (*smem)[sg_id] = sg_sum;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            const float rsum = sycl::reduce_over_group(sg, (*smem)[lane], sycl::plus<float>{});
            if (lane == 0) (*smem)[0] = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
        }
        sycl::group_barrier(grp);
        const float inv_sum = (*smem)[0];

        for (int c = lid; c < cols; c += 256) {
            o_row[c] *= inv_sum;
        }
    }
};

// --- GEMV F32 (A[M,K] * x[K] -> y[M], sub-group=16 per row, 16 rows per WG=256, vec16 fast path) ---
struct GemvF32Kernel {
    const float* A;
    const float* x;
    float* y;
    int M;
    int K;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int row = static_cast<int>(it.get_group(0)) * 16 + sg_id;
        if (row >= M) return;

        const float* a_row = A + static_cast<size_t>(row) * K;
        float acc = 0.0f;
        if ((K & 15) == 0) {
            const int nvec = K / 16;
            const auto* av = reinterpret_cast<const sycl::vec<float, 16>*>(a_row);
            const auto* xv = reinterpret_cast<const sycl::vec<float, 16>*>(x);
            sycl::vec<float, 16> vacc(0.0f);
            for (int v = lane; v < nvec; v += 16) {
                vacc += av[v] * xv[v];
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) acc += vacc[i];
        } else {
            for (int k = lane; k < K; k += 16) {
                acc += a_row[k] * x[k];
            }
        }
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>{});
        if (lane == 0) y[row] = sum;
    }
};

// --- Standalone Elementwise Kernels (also used by unfused Graph comparison) ---
struct BiasAddBf16Kernel {
    const bf16* x;
    const bf16* bias;
    bf16* out;
    int total;
    int cols;

    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= total) return;
        const int c = idx % cols;
        out[idx] = bf16(static_cast<float>(x[idx]) + static_cast<float>(bias[c]));
    }
};

struct SiLUBf16Kernel {
    const bf16* x;
    bf16* out;
    int total;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int base = static_cast<int>(it.get_global_linear_id()) * 8;
        if (base >= total) return;
        const bool aligned16 =
            (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
        if (aligned16 && base + 8 <= total) {
            const auto vx = *reinterpret_cast<const sycl::vec<bf16, 8>*>(x + base);
            const sycl::vec<float, 8> vf = vx.template convert<float>();
            sycl::vec<float, 8> vo;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                vo[i] = vf[i] / (1.0f + sycl::exp(-vf[i]));
            }
            *reinterpret_cast<sycl::vec<bf16, 8>*>(out + base) = vo.template convert<bf16>();
        } else {
            const int end = (base + 8 < total) ? (base + 8) : total;
            for (int i = base; i < end; ++i) {
                const float v = static_cast<float>(x[i]);
                out[i] = bf16(v / (1.0f + sycl::exp(-v)));
            }
        }
    }
};

struct ResidualAddBf16Kernel {
    const bf16* x;
    const bf16* res;
    bf16* out;
    int total;

    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= total) return;
        out[idx] = bf16(static_cast<float>(x[idx]) + static_cast<float>(res[idx]));
    }
};

struct ResidualAddF32Kernel {
    const float* x;
    const float* res;
    float* out;
    int total;

    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= total) return;
        out[idx] = x[idx] + res[idx];
    }
};

// --- Fixed-address GraphControl dynamic replay step ---
struct DynamicScaleStepF32Kernel {
    const float* in;
    float* out;
    const GraphControl* ctrl;
    int total;
    int step_idx;

    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= total) return;
        const float alpha = ctrl->alpha;
        const float beta = ctrl->beta + static_cast<float>(step_idx) * 1e-4f;
        out[idx] = in[idx] * alpha + beta;
    }
};

// --- TDR-calibrated UncachedHost doorbell ping-pong kernel ---
struct DoorbellPingPongKernel {
    DoorbellBlock* db;
    uint32_t rounds;
    uint32_t max_spins;

    void operator()(sycl::nd_item<1> it) const {
        if (it.get_global_linear_id() != 0) return;
        uint32_t total_spins = 0;
        for (uint32_t r = 1; r <= rounds; ++r) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel,
                             sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                gpu_sig(const_cast<uint32_t&>(db->gpu_seq));
            gpu_sig.store(r, sycl::memory_order::release);

            sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel,
                             sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                host_sig(const_cast<uint32_t&>(db->host_seq));

            uint32_t spins = 0;
            bool ok = false;
            while (spins < max_spins) {
                if (host_sig.load(sycl::memory_order::acquire) == r) {
                    ok = true;
                    break;
                }
                ++spins;
            }
            total_spins += spins;
            if (!ok) {
                db->status = 1u;
                db->total_spins = total_spins;
                return;
            }
        }
        db->status = 0u;
        db->total_spins = total_spins;
    }
};

} // namespace

// --- Eager Public APIs ---

void rmsnorm_f32(Context& ctx, const TensorView& x, const TensorView& weight,
                 const TensorView& out, float eps) {
    if (!x.valid() || !weight.valid() || !out.valid() || x.ndim != 2 || out.ndim != 2 ||
        x.dtype != DType::F32 || weight.dtype != DType::F32 || out.dtype != DType::F32) {
        throw AurexException("rmsnorm_f32 invalid tensor arguments");
    }
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    constexpr int wg = 64;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * wg), sycl::range<1>(wg)),
        RmsNormF32Kernel{x.ptr<float>(), weight.ptr<float>(), out.ptr<float>(), cols, eps});
}

void fused_add_rmsnorm_f32(Context& ctx, const TensorView& x,
                           const TensorView& residual, const TensorView& weight,
                           const TensorView& y_sum_out, const TensorView& norm_out,
                           float eps) {
    if (!x.valid() || !residual.valid() || !weight.valid() ||
        !y_sum_out.valid() || !norm_out.valid() || x.dtype != DType::F32) {
        throw AurexException("fused_add_rmsnorm_f32 invalid tensor arguments");
    }
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    constexpr int wg = 64;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * wg), sycl::range<1>(wg)),
        FusedAddRmsNormF32Kernel{x.ptr<float>(), residual.ptr<float>(),
                                 weight.ptr<float>(), y_sum_out.ptr<float>(),
                                 norm_out.ptr<float>(), cols, eps});
}

void softmax_f32(Context& ctx, const TensorView& x, const TensorView& out) {
    if (!x.valid() || !out.valid() || x.ndim != 2 || out.ndim != 2 ||
        x.dtype != DType::F32 || out.dtype != DType::F32) {
        throw AurexException("softmax_f32 invalid tensor arguments");
    }
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    constexpr int wg = 256;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * wg), sycl::range<1>(wg)),
        SoftmaxF32Kernel{x.ptr<float>(), out.ptr<float>(), cols});
}

void gemv_f32(Context& ctx, const TensorView& A, const TensorView& x, const TensorView& y) {
    if (!A.valid() || !x.valid() || !y.valid() || A.ndim != 2 ||
        A.dtype != DType::F32 || x.dtype != DType::F32 || y.dtype != DType::F32) {
        throw AurexException("gemv_f32 invalid tensor arguments");
    }
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    constexpr int wg = 256; // 16 sub-groups of 16 -> 16 rows/WG
    const int wgs = (M + 15) / 16;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        GemvF32Kernel{A.ptr<float>(), x.ptr<float>(), y.ptr<float>(), M, K});
}

void bias_add_bf16(Context& ctx, const TensorView& x, const TensorView& bias,
                   const TensorView& out) {
    if (!x.valid() || !bias.valid() || !out.valid() ||
        x.dtype != DType::BF16 || bias.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        x.ndim < 2 || x.numel() <= 0 || out.numel() != x.numel()) {
        throw AurexException("bias_add_bf16: invalid tensor arguments");
    }
    const int cols = static_cast<int>(x.shape[x.ndim - 1]);
    if (cols <= 0 || bias.numel() < cols) {
        throw AurexException("bias_add_bf16: invalid cols or bias size");
    }
    const int total = static_cast<int>(x.numel());
    constexpr int wg = 256;
    const int wgs = (total + wg - 1) / wg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        BiasAddBf16Kernel{x.ptr<bf16>(), bias.ptr<bf16>(), out.ptr<bf16>(), total, cols});
}

void silu_bf16(Context& ctx, const TensorView& x, const TensorView& out) {
    if (!x.valid() || !out.valid() || x.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        x.numel() <= 0 || out.numel() != x.numel()) {
        throw AurexException("silu_bf16: invalid tensor arguments");
    }
    const int total = static_cast<int>(x.numel());
    constexpr int wg = 128;
    const int n_work = (total + 7) / 8;
    const int wgs = std::max(1, (n_work + wg - 1) / wg);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        SiLUBf16Kernel{x.ptr<bf16>(), out.ptr<bf16>(), total});
}

void residual_add_bf16(Context& ctx, const TensorView& x,
                       const TensorView& residual, const TensorView& out) {
    if (!x.valid() || !residual.valid() || !out.valid() ||
        x.dtype != DType::BF16 || residual.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        x.numel() <= 0 || residual.numel() != x.numel() || out.numel() != x.numel()) {
        throw AurexException("residual_add_bf16: invalid tensor arguments");
    }
    const int total = static_cast<int>(x.numel());
    constexpr int wg = 256;
    const int wgs = (total + wg - 1) / wg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        ResidualAddBf16Kernel{x.ptr<bf16>(), residual.ptr<bf16>(), out.ptr<bf16>(), total});
}

void residual_add_f32(Context& ctx, const TensorView& x,
                      const TensorView& residual, const TensorView& out) {
    if (!x.valid() || !residual.valid() || !out.valid() ||
        x.dtype != DType::F32 || residual.dtype != DType::F32 || out.dtype != DType::F32 ||
        x.numel() <= 0 || residual.numel() != x.numel() || out.numel() != x.numel()) {
        throw AurexException("residual_add_f32: invalid tensor arguments");
    }
    const int total = static_cast<int>(x.numel());
    constexpr int wg = 256;
    const int wgs = (total + wg - 1) / wg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        ResidualAddF32Kernel{x.ptr<float>(), residual.ptr<float>(), out.ptr<float>(), total});
}

sycl::event launch_doorbell_pingpong(Context& ctx, DoorbellBlock* doorbell,
                                     uint32_t rounds, uint32_t max_spins) {
    if (!doorbell) {
        throw AurexException("launch_doorbell_pingpong requires non-null DoorbellBlock*");
    }
    return ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
        DoorbellPingPongKernel{doorbell, rounds, max_spins});
}

// --- Native Level Zero Regular Command List Emitters ---

namespace detail {

std::string append_bias_add_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& x, const TensorView& bias,
                                    const TensorView& out) {
    if (!cmd_list || !x.valid() || !bias.valid() || !out.valid() ||
        x.dtype != DType::BF16 || bias.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        x.ndim < 2 || x.numel() <= 0 || out.numel() != x.numel()) {
        throw AurexException("append_bias_add_bf16_l0: invalid arguments");
    }
    const int cols = static_cast<int>(x.shape[x.ndim - 1]);
    if (cols <= 0 || bias.numel() < cols) {
        throw AurexException("append_bias_add_bf16_l0: invalid cols or bias size");
    }
    const bf16* xp = x.ptr<bf16>();
    const bf16* bp = bias.ptr<bf16>();
    bf16* op = out.ptr<bf16>();
    const int total = static_cast<int>(x.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<BiasAddBf16Kernel>(ctx, "bias_add_bf16", 5).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "bias_add arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "bias_add arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "bias_add arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(total), &total), "bias_add arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cols), &cols), "bias_add arg4");
    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((total + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(bias_add)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(bias_add)");
    return "bias_add_bf16";
}

std::string append_silu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, const TensorView& out) {
    if (!cmd_list || !x.valid() || !out.valid() ||
        x.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        x.numel() <= 0 || out.numel() != x.numel()) {
        throw AurexException("append_silu_bf16_l0: invalid arguments");
    }
    const bf16* xp = x.ptr<bf16>();
    bf16* op = out.ptr<bf16>();
    const int total = static_cast<int>(x.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<SiLUBf16Kernel>(ctx, "silu_bf16", 3).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "silu arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "silu arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(total), &total), "silu arg2");
    constexpr uint32_t wg = 128;
    const uint32_t n_work = static_cast<uint32_t>((total + 7) / 8);
    const uint32_t wgs = std::max(1u, (n_work + wg - 1u) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(silu)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(silu)");
    return "silu_bf16";
}

std::string append_residual_add_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& x, const TensorView& residual,
                                       const TensorView& out) {
    if (!cmd_list || !x.valid() || !residual.valid() || !out.valid() ||
        x.dtype != DType::F32 || residual.dtype != DType::F32 || out.dtype != DType::F32 ||
        x.numel() <= 0 || residual.numel() != x.numel() || out.numel() != x.numel()) {
        throw AurexException("append_residual_add_f32_l0: invalid arguments");
    }
    const float* xp = x.ptr<float>();
    const float* rp = residual.ptr<float>();
    float* op = out.ptr<float>();
    const int total = static_cast<int>(x.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<ResidualAddF32Kernel>(ctx, "res_add_f32", 4).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "res_f32 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(rp), &rp), "res_f32 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "res_f32 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(total), &total), "res_f32 arg3");
    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((total + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(res_f32)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(res_f32)");
    return "residual_add_f32";
}

std::string append_rmsnorm_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& x, const TensorView& weight,
                                  const TensorView& out, float eps) {
    if (!cmd_list || !x.valid() || !weight.valid() || !out.valid() ||
        x.ndim != 2 || out.ndim != 2 ||
        x.dtype != DType::F32 || weight.dtype != DType::F32 || out.dtype != DType::F32 ||
        x.shape[0] <= 0 || x.shape[1] <= 0 ||
        out.shape[0] != x.shape[0] || out.shape[1] != x.shape[1] ||
        weight.numel() < x.shape[1]) {
        throw AurexException("append_rmsnorm_f32_l0: invalid arguments");
    }
    const float* xp = x.ptr<float>();
    const float* wp = weight.ptr<float>();
    float* op = out.ptr<float>();
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<RmsNormF32Kernel>(ctx, "rmsnorm_f32", 5).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "rms arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "rms arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "rms arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(cols), &cols), "rms arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(eps), &eps), "rms arg4");
    ze_check(zeKernelSetGroupSize(zk, 64, 1, 1), "setGroupSize(rmsnorm)");
    ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(rmsnorm)");
    return "rmsnorm_f32";
}

std::string append_fused_add_rmsnorm_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                            const TensorView& x,
                                            const TensorView& residual,
                                            const TensorView& weight,
                                            const TensorView& y_sum_out,
                                            const TensorView& norm_out,
                                            float eps) {
    if (!cmd_list || !x.valid() || !residual.valid() || !weight.valid() ||
        !y_sum_out.valid() || !norm_out.valid() ||
        x.ndim != 2 || residual.ndim != 2 || y_sum_out.ndim != 2 || norm_out.ndim != 2 ||
        x.dtype != DType::F32 || residual.dtype != DType::F32 || weight.dtype != DType::F32 ||
        y_sum_out.dtype != DType::F32 || norm_out.dtype != DType::F32 ||
        x.shape[0] <= 0 || x.shape[1] <= 0 ||
        residual.shape[0] != x.shape[0] || residual.shape[1] != x.shape[1] ||
        y_sum_out.shape[0] != x.shape[0] || y_sum_out.shape[1] != x.shape[1] ||
        norm_out.shape[0] != x.shape[0] || norm_out.shape[1] != x.shape[1] ||
        weight.numel() < x.shape[1]) {
        throw AurexException("append_fused_add_rmsnorm_f32_l0: invalid arguments");
    }
    const float* xp = x.ptr<float>();
    const float* rp = residual.ptr<float>();
    const float* wp = weight.ptr<float>();
    float* yp = y_sum_out.ptr<float>();
    float* np = norm_out.ptr<float>();
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<FusedAddRmsNormF32Kernel>(ctx, "fused_add_rmsnorm_f32", 7)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "frms arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(rp), &rp), "frms arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(wp), &wp), "frms arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(yp), &yp), "frms arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(np), &np), "frms arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(cols), &cols), "frms arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(eps), &eps), "frms arg6");
    ze_check(zeKernelSetGroupSize(zk, 64, 1, 1), "setGroupSize(fused_add_rmsnorm)");
    ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(fused_add_rmsnorm)");
    return "fused_add_rmsnorm_f32";
}

std::string append_softmax_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& x, const TensorView& out) {
    if (!cmd_list || !x.valid() || !out.valid() ||
        x.ndim != 2 || out.ndim != 2 ||
        x.dtype != DType::F32 || out.dtype != DType::F32 ||
        x.shape[0] <= 0 || x.shape[1] <= 0 ||
        out.shape[0] != x.shape[0] || out.shape[1] != x.shape[1]) {
        throw AurexException("append_softmax_f32_l0: invalid arguments");
    }
    const float* xp = x.ptr<float>();
    float* op = out.ptr<float>();
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<SoftmaxF32Kernel>(ctx, "softmax_f32", 3).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "sm arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "sm arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(cols), &cols), "sm arg2");
    ze_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(softmax)");
    ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(softmax)");
    return "softmax_f32";
}

std::string append_gemv_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& A, const TensorView& x,
                               const TensorView& y) {
    if (!cmd_list || !A.valid() || !x.valid() || !y.valid() ||
        A.ndim != 2 || A.dtype != DType::F32 || x.dtype != DType::F32 || y.dtype != DType::F32 ||
        A.shape[0] <= 0 || A.shape[1] <= 0 ||
        x.numel() < A.shape[1] || y.numel() < A.shape[0]) {
        throw AurexException("append_gemv_f32_l0: invalid arguments");
    }
    const float* ap = A.ptr<float>();
    const float* xp = x.ptr<float>();
    float* yp = y.ptr<float>();
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<GemvF32Kernel>(ctx, "gemv_f32", 5).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "gemv arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(xp), &xp), "gemv arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(yp), &yp), "gemv arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(M), &M), "gemv arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(K), &K), "gemv arg4");
    const uint32_t wgs = static_cast<uint32_t>((M + 15) / 16);
    ze_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(gemv)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(gemv)");
    return "gemv_f32";
}

std::string append_dynamic_scale_step_f32_l0(Context& ctx,
                                             ze_command_list_handle_t cmd_list,
                                             const TensorView& in,
                                             const TensorView& out,
                                             const GraphControl* d_ctrl,
                                             int32_t step_idx) {
    // Ensure device image instantiation of DynamicScaleStepF32Kernel in this TU.
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            DynamicScaleStepF32Kernel{nullptr, nullptr, nullptr, 0, 0});
    }
    const float* ip = in.ptr<float>();
    float* op = out.ptr<float>();
    const int total = static_cast<int>(in.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<DynamicScaleStepF32Kernel>(ctx, "dyn_scale_step_f32", 5)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ip), &ip), "dyn arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "dyn arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(d_ctrl), &d_ctrl), "dyn arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(total), &total), "dyn arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(step_idx), &step_idx), "dyn arg4");
    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((total + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(dyn_step)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(dyn_step)");
    return "dynamic_scale_step_f32#" + std::to_string(step_idx);
}

} // namespace detail

namespace l0 {

std::string append_residual_add_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& x, const TensorView& residual,
                                        const TensorView& out) {
    if (!cmd_list || !x.valid() || !residual.valid() || !out.valid() ||
        x.dtype != DType::BF16 || residual.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        x.numel() <= 0 || residual.numel() != x.numel() || out.numel() != x.numel()) {
        throw AurexException("append_residual_add_bf16_l0: invalid arguments");
    }
    const bf16* xp = x.ptr<bf16>();
    const bf16* rp = residual.ptr<bf16>();
    bf16* op = out.ptr<bf16>();
    const int total = static_cast<int>(x.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<ResidualAddBf16Kernel>(ctx, "res_add_bf16", 4).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "res_bf16 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(rp), &rp), "res_bf16 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "res_bf16 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(total), &total), "res_bf16 arg3");
    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((total + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(res_bf16)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(res_bf16)");
    return "residual_add_bf16";
}

} // namespace l0
} // namespace aurex
