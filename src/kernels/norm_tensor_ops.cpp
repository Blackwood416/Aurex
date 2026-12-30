#include "aurex/ops_norm_tensor.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/ext/oneapi/group_local_memory.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace aurex {

namespace {

constexpr float kLog2E = 1.4426950408889634074f;
constexpr float kNegInf = -3.402823466e+38f;
constexpr float kPosInf = 3.402823466e+38f;

inline bool is_supported_tensor_dtype(DType dt) noexcept {
    return dt == DType::F32 || dt == DType::BF16 || dt == DType::F16 ||
           dt == DType::I8 || dt == DType::U8;
}

inline int normalize_axis(int axis, int ndim, const char* op_name) {
    int a = axis < 0 ? (axis + ndim) : axis;
    if (a < 0 || a >= ndim) {
        throw AurexException(std::string(op_name) + ": axis out of range");
    }
    return a;
}

inline void check_same_shape(const TensorView& a, const TensorView& b, const char* op_name) {
    if (a.ndim != b.ndim) {
        throw AurexException(std::string(op_name) + ": ndim mismatch");
    }
    for (int i = 0; i < a.ndim; ++i) {
        if (a.shape[i] != b.shape[i]) {
            throw AurexException(std::string(op_name) + ": shape mismatch");
        }
    }
}

// =========================================================================
// 1. LayerNorm Kernels (F32 shifted variance, WG=64 or WG=128, SG=16)
// =========================================================================

template <int WG>
struct LayerNormBf16Kernel {
    const bf16* x;
    const bf16* weight;
    const bf16* bias;
    bf16* out;
    int cols;
    float eps;
    uint32_t flags; // bit0: has_weight, bit1: has_bias

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        static_assert(WG == 64 || WG == 128);
        constexpr int kNumSG = WG / 16;
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);

        const int row = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const bf16* x_row = x + static_cast<size_t>(row) * cols;
        bf16* o_row = out + static_cast<size_t>(row) * cols;
        const float x0 = static_cast<float>(x_row[0]);

        float sum_d = 0.0f;
        float sum_d2 = 0.0f;
        if ((cols & 7) == 0) {
            const int nvec = cols >> 3;
            const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(x_row);
            for (int v = lid; v < nvec; v += WG) {
                const sycl::vec<float, 8> d = xv[v].template convert<float>() - x0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sum_d += d[i];
                    sum_d2 = sycl::fma(d[i], d[i], sum_d2);
                }
            }
        } else {
            for (int c = lid; c < cols; c += WG) {
                const float d = static_cast<float>(x_row[c]) - x0;
                sum_d += d;
                sum_d2 = sycl::fma(d, d, sum_d2);
            }
        }

        const float sg_d = sycl::reduce_over_group(sg, sum_d, sycl::plus<float>{});
        const float sg_d2 = sycl::reduce_over_group(sg, sum_d2, sycl::plus<float>{});
        if (lane == 0) {
            (*smem)[sg_id] = sg_d;
            (*smem)[8 + sg_id] = sg_d2;
        }
        sycl::group_barrier(grp);

        if (sg_id == 0) {
            const float vd = (lane < kNumSG) ? (*smem)[lane] : 0.0f;
            const float vd2 = (lane < kNumSG) ? (*smem)[8 + lane] : 0.0f;
            const float tot_d = sycl::reduce_over_group(sg, vd, sycl::plus<float>{});
            const float tot_d2 = sycl::reduce_over_group(sg, vd2, sycl::plus<float>{});
            if (lane == 0) {
                const float inv_n = 1.0f / static_cast<float>(cols);
                const float mean_d = tot_d * inv_n;
                const float var = sycl::fmax(0.0f, tot_d2 * inv_n - mean_d * mean_d);
                (*smem)[0] = x0 + mean_d;
                (*smem)[1] = sycl::rsqrt(var + eps);
            }
        }
        sycl::group_barrier(grp);

        const float mean = (*smem)[0];
        const float inv_std = (*smem)[1];
        const bool has_w = (flags & 1u) != 0u;
        const bool has_b = (flags & 2u) != 0u;

        if ((cols & 7) == 0) {
            const int nvec = cols >> 3;
            const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(x_row);
            const auto* wv = reinterpret_cast<const sycl::vec<bf16, 8>*>(weight);
            const auto* bv = reinterpret_cast<const sycl::vec<bf16, 8>*>(bias);
            auto* ov = reinterpret_cast<sycl::vec<bf16, 8>*>(o_row);
            for (int v = lid; v < nvec; v += WG) {
                sycl::vec<float, 8> y = (xv[v].template convert<float>() - mean) * inv_std;
                if (has_w) y *= wv[v].template convert<float>();
                if (has_b) y += bv[v].template convert<float>();
                ov[v] = y.template convert<bf16>();
            }
        } else {
            for (int c = lid; c < cols; c += WG) {
                float y = (static_cast<float>(x_row[c]) - mean) * inv_std;
                if (has_w) y *= static_cast<float>(weight[c]);
                if (has_b) y += static_cast<float>(bias[c]);
                o_row[c] = bf16(y);
            }
        }
    }
};

template <int WG>
struct LayerNormF32Kernel {
    const float* x;
    const float* weight;
    const float* bias;
    float* out;
    int cols;
    float eps;
    uint32_t flags;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        static_assert(WG == 64 || WG == 128);
        constexpr int kNumSG = WG / 16;
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);

        const int row = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const float* x_row = x + static_cast<size_t>(row) * cols;
        float* o_row = out + static_cast<size_t>(row) * cols;
        const float x0 = x_row[0];

        float sum_d = 0.0f;
        float sum_d2 = 0.0f;
        if ((cols & 3) == 0) {
            const int nvec = cols >> 2;
            const auto* xv = reinterpret_cast<const sycl::vec<float, 4>*>(x_row);
            for (int v = lid; v < nvec; v += WG) {
                const sycl::vec<float, 4> d = xv[v] - x0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sum_d += d[i];
                    sum_d2 = sycl::fma(d[i], d[i], sum_d2);
                }
            }
        } else {
            for (int c = lid; c < cols; c += WG) {
                const float d = x_row[c] - x0;
                sum_d += d;
                sum_d2 = sycl::fma(d, d, sum_d2);
            }
        }

        const float sg_d = sycl::reduce_over_group(sg, sum_d, sycl::plus<float>{});
        const float sg_d2 = sycl::reduce_over_group(sg, sum_d2, sycl::plus<float>{});
        if (lane == 0) {
            (*smem)[sg_id] = sg_d;
            (*smem)[8 + sg_id] = sg_d2;
        }
        sycl::group_barrier(grp);

        if (sg_id == 0) {
            const float vd = (lane < kNumSG) ? (*smem)[lane] : 0.0f;
            const float vd2 = (lane < kNumSG) ? (*smem)[8 + lane] : 0.0f;
            const float tot_d = sycl::reduce_over_group(sg, vd, sycl::plus<float>{});
            const float tot_d2 = sycl::reduce_over_group(sg, vd2, sycl::plus<float>{});
            if (lane == 0) {
                const float inv_n = 1.0f / static_cast<float>(cols);
                const float mean_d = tot_d * inv_n;
                const float var = sycl::fmax(0.0f, tot_d2 * inv_n - mean_d * mean_d);
                (*smem)[0] = x0 + mean_d;
                (*smem)[1] = sycl::rsqrt(var + eps);
            }
        }
        sycl::group_barrier(grp);

        const float mean = (*smem)[0];
        const float inv_std = (*smem)[1];
        const bool has_w = (flags & 1u) != 0u;
        const bool has_b = (flags & 2u) != 0u;

        if ((cols & 3) == 0) {
            const int nvec = cols >> 2;
            const auto* xv = reinterpret_cast<const sycl::vec<float, 4>*>(x_row);
            const auto* wv = reinterpret_cast<const sycl::vec<float, 4>*>(weight);
            const auto* bv = reinterpret_cast<const sycl::vec<float, 4>*>(bias);
            auto* ov = reinterpret_cast<sycl::vec<float, 4>*>(o_row);
            for (int v = lid; v < nvec; v += WG) {
                sycl::vec<float, 4> y = (xv[v] - mean) * inv_std;
                if (has_w) y *= wv[v];
                if (has_b) y += bv[v];
                ov[v] = y;
            }
        } else {
            for (int c = lid; c < cols; c += WG) {
                float y = (x_row[c] - mean) * inv_std;
                if (has_w) y *= weight[c];
                if (has_b) y += bias[c];
                o_row[c] = y;
            }
        }
    }
};

// =========================================================================
// 2. GroupNorm Kernels (WG=128, SG=16, contiguous per-(n,g) reduction)
// =========================================================================

struct GroupNormBf16Kernel {
    const bf16* x;
    const bf16* weight;
    const bf16* bias;
    bf16* out;
    int num_groups;
    int c_per_g;
    int spatial;
    float eps;
    uint32_t flags;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kWG = 128;
        constexpr int kNumSG = 8;
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);

        const int wg_id = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const int g = wg_id % num_groups;
        const int group_elems = c_per_g * spatial;
        const size_t base = static_cast<size_t>(wg_id) * group_elems;
        const bf16* xg = x + base;
        bf16* og = out + base;
        const float x0 = static_cast<float>(xg[0]);

        float sum_d = 0.0f;
        float sum_d2 = 0.0f;
        if ((group_elems & 7) == 0) {
            const int nvec = group_elems >> 3;
            const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(xg);
            for (int v = lid; v < nvec; v += kWG) {
                const sycl::vec<float, 8> d = xv[v].template convert<float>() - x0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sum_d += d[i];
                    sum_d2 = sycl::fma(d[i], d[i], sum_d2);
                }
            }
        } else {
            for (int idx = lid; idx < group_elems; idx += kWG) {
                const float d = static_cast<float>(xg[idx]) - x0;
                sum_d += d;
                sum_d2 = sycl::fma(d, d, sum_d2);
            }
        }

        const float sg_d = sycl::reduce_over_group(sg, sum_d, sycl::plus<float>{});
        const float sg_d2 = sycl::reduce_over_group(sg, sum_d2, sycl::plus<float>{});
        if (lane == 0) {
            (*smem)[sg_id] = sg_d;
            (*smem)[8 + sg_id] = sg_d2;
        }
        sycl::group_barrier(grp);

        if (sg_id == 0) {
            const float vd = (lane < kNumSG) ? (*smem)[lane] : 0.0f;
            const float vd2 = (lane < kNumSG) ? (*smem)[8 + lane] : 0.0f;
            const float tot_d = sycl::reduce_over_group(sg, vd, sycl::plus<float>{});
            const float tot_d2 = sycl::reduce_over_group(sg, vd2, sycl::plus<float>{});
            if (lane == 0) {
                const float inv_n = 1.0f / static_cast<float>(group_elems);
                const float mean_d = tot_d * inv_n;
                const float var = sycl::fmax(0.0f, tot_d2 * inv_n - mean_d * mean_d);
                (*smem)[0] = x0 + mean_d;
                (*smem)[1] = sycl::rsqrt(var + eps);
            }
        }
        sycl::group_barrier(grp);

        const float mean = (*smem)[0];
        const float inv_std = (*smem)[1];
        const bool has_w = (flags & 1u) != 0u;
        const bool has_b = (flags & 2u) != 0u;
        const int c_base = g * c_per_g;

        if ((spatial & 7) == 0 && spatial >= kWG * 8) {
            const int svec = spatial >> 3;
            for (int gc = 0; gc < c_per_g; ++gc) {
                const int c = c_base + gc;
                const float w = has_w ? static_cast<float>(weight[c]) : 1.0f;
                const float b = has_b ? static_cast<float>(bias[c]) : 0.0f;
                const float alpha = inv_std * w;
                const float beta = b - mean * alpha;
                const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(
                    xg + static_cast<size_t>(gc) * spatial);
                auto* ov = reinterpret_cast<sycl::vec<bf16, 8>*>(
                    og + static_cast<size_t>(gc) * spatial);
                for (int v = lid; v < svec; v += kWG) {
                    const sycl::vec<float, 8> y = xv[v].template convert<float>() * alpha + beta;
                    ov[v] = y.template convert<bf16>();
                }
            }
        } else if ((spatial & 7) == 0) {
            const int svec = spatial >> 3;
            const int nvec = group_elems >> 3;
            const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(xg);
            auto* ov = reinterpret_cast<sycl::vec<bf16, 8>*>(og);
            for (int v = lid; v < nvec; v += kWG) {
                const int gc = v / svec;
                const int c = c_base + gc;
                const float w = has_w ? static_cast<float>(weight[c]) : 1.0f;
                const float b = has_b ? static_cast<float>(bias[c]) : 0.0f;
                const float alpha = inv_std * w;
                const float beta = b - mean * alpha;
                const sycl::vec<float, 8> y = xv[v].template convert<float>() * alpha + beta;
                ov[v] = y.template convert<bf16>();
            }
        } else {
            for (int idx = lid; idx < group_elems; idx += kWG) {
                const int gc = idx / spatial;
                const int c = c_base + gc;
                const float w = has_w ? static_cast<float>(weight[c]) : 1.0f;
                const float b = has_b ? static_cast<float>(bias[c]) : 0.0f;
                const float alpha = inv_std * w;
                const float beta = b - mean * alpha;
                og[idx] = bf16(sycl::fma(static_cast<float>(xg[idx]), alpha, beta));
            }
        }
    }
};

struct GroupNormF32Kernel {
    const float* x;
    const float* weight;
    const float* bias;
    float* out;
    int num_groups;
    int c_per_g;
    int spatial;
    float eps;
    uint32_t flags;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kWG = 128;
        constexpr int kNumSG = 8;
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);

        const int wg_id = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const int g = wg_id % num_groups;
        const int group_elems = c_per_g * spatial;
        const size_t base = static_cast<size_t>(wg_id) * group_elems;
        const float* xg = x + base;
        float* og = out + base;
        const float x0 = xg[0];

        float sum_d = 0.0f;
        float sum_d2 = 0.0f;
        if ((group_elems & 3) == 0) {
            const int nvec = group_elems >> 2;
            const auto* xv = reinterpret_cast<const sycl::vec<float, 4>*>(xg);
            for (int v = lid; v < nvec; v += kWG) {
                const sycl::vec<float, 4> d = xv[v] - x0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sum_d += d[i];
                    sum_d2 = sycl::fma(d[i], d[i], sum_d2);
                }
            }
        } else {
            for (int idx = lid; idx < group_elems; idx += kWG) {
                const float d = xg[idx] - x0;
                sum_d += d;
                sum_d2 = sycl::fma(d, d, sum_d2);
            }
        }

        const float sg_d = sycl::reduce_over_group(sg, sum_d, sycl::plus<float>{});
        const float sg_d2 = sycl::reduce_over_group(sg, sum_d2, sycl::plus<float>{});
        if (lane == 0) {
            (*smem)[sg_id] = sg_d;
            (*smem)[8 + sg_id] = sg_d2;
        }
        sycl::group_barrier(grp);

        if (sg_id == 0) {
            const float vd = (lane < kNumSG) ? (*smem)[lane] : 0.0f;
            const float vd2 = (lane < kNumSG) ? (*smem)[8 + lane] : 0.0f;
            const float tot_d = sycl::reduce_over_group(sg, vd, sycl::plus<float>{});
            const float tot_d2 = sycl::reduce_over_group(sg, vd2, sycl::plus<float>{});
            if (lane == 0) {
                const float inv_n = 1.0f / static_cast<float>(group_elems);
                const float mean_d = tot_d * inv_n;
                const float var = sycl::fmax(0.0f, tot_d2 * inv_n - mean_d * mean_d);
                (*smem)[0] = x0 + mean_d;
                (*smem)[1] = sycl::rsqrt(var + eps);
            }
        }
        sycl::group_barrier(grp);

        const float mean = (*smem)[0];
        const float inv_std = (*smem)[1];
        const bool has_w = (flags & 1u) != 0u;
        const bool has_b = (flags & 2u) != 0u;
        const int c_base = g * c_per_g;

        if ((spatial & 3) == 0 && spatial >= kWG * 4) {
            const int svec = spatial >> 2;
            for (int gc = 0; gc < c_per_g; ++gc) {
                const int c = c_base + gc;
                const float w = has_w ? weight[c] : 1.0f;
                const float b = has_b ? bias[c] : 0.0f;
                const float alpha = inv_std * w;
                const float beta = b - mean * alpha;
                const auto* xv = reinterpret_cast<const sycl::vec<float, 4>*>(
                    xg + static_cast<size_t>(gc) * spatial);
                auto* ov = reinterpret_cast<sycl::vec<float, 4>*>(
                    og + static_cast<size_t>(gc) * spatial);
                for (int v = lid; v < svec; v += kWG) {
                    ov[v] = xv[v] * alpha + beta;
                }
            }
        } else if ((spatial & 3) == 0) {
            const int svec = spatial >> 2;
            const int nvec = group_elems >> 2;
            const auto* xv = reinterpret_cast<const sycl::vec<float, 4>*>(xg);
            auto* ov = reinterpret_cast<sycl::vec<float, 4>*>(og);
            for (int v = lid; v < nvec; v += kWG) {
                const int gc = v / svec;
                const int c = c_base + gc;
                const float w = has_w ? weight[c] : 1.0f;
                const float b = has_b ? bias[c] : 0.0f;
                const float alpha = inv_std * w;
                const float beta = b - mean * alpha;
                ov[v] = xv[v] * alpha + beta;
            }
        } else {
            for (int idx = lid; idx < group_elems; idx += kWG) {
                const int gc = idx / spatial;
                const int c = c_base + gc;
                const float w = has_w ? weight[c] : 1.0f;
                const float b = has_b ? bias[c] : 0.0f;
                const float alpha = inv_std * w;
                const float beta = b - mean * alpha;
                og[idx] = sycl::fma(xg[idx], alpha, beta);
            }
        }
    }
};

// =========================================================================
// 3. BF16 Softmax Kernels (WG=128, SG=16, F32 reduction)
// =========================================================================

// Small cols (<= 128): 1 sub-group per row, 8 rows per WG=128, register-cached single pass.
// Vectorized fast paths: vec<bf16,8> (256B coalesced load/store for 64 < cols <= 128, cols%8==0)
// and vec<bf16,4> (128B coalesced load/store for cols <= 64, cols%4==0).
struct SoftmaxBf16SmallKernel {
    const bf16* x;
    bf16* out;
    int rows;
    int cols;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int row = static_cast<int>(it.get_group(0)) * 8 + sg_id;
        if (row >= rows) return;

        const bf16* x_row = x + static_cast<size_t>(row) * cols;
        bf16* o_row = out + static_cast<size_t>(row) * cols;
        const uintptr_t ptr_or = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out);

        if (cols > 64 && (cols & 7) == 0 && (ptr_or & 15u) == 0u) {
            const int nvec = cols >> 3;
            const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(x_row);
            auto* ov = reinterpret_cast<sycl::vec<bf16, 8>*>(o_row);
            sycl::vec<float, 8> d(kNegInf);
            float lmax = kNegInf;
            if (lane < nvec) {
                d = xv[lane].template convert<float>();
#pragma unroll
                for (int i = 0; i < 8; ++i) lmax = sycl::fmax(lmax, d[i]);
            }
            const float row_max = sycl::reduce_over_group(sg, lmax, sycl::maximum<float>{});
            float lsum = 0.0f;
            if (lane < nvec) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float e = sycl::native::exp2((d[i] - row_max) * kLog2E);
                    d[i] = e;
                    lsum += e;
                }
            }
            const float inv_sum = 1.0f / sycl::reduce_over_group(sg, lsum, sycl::plus<float>{});
            if (lane < nvec) {
                ov[lane] = (d * inv_sum).template convert<bf16>();
            }
            return;
        }

        if (cols <= 64 && (cols & 3) == 0 && (ptr_or & 7u) == 0u) {
            const int nvec = cols >> 2;
            const auto* xv = reinterpret_cast<const sycl::vec<bf16, 4>*>(x_row);
            auto* ov = reinterpret_cast<sycl::vec<bf16, 4>*>(o_row);
            sycl::vec<float, 4> d(kNegInf);
            float lmax = kNegInf;
            if (lane < nvec) {
                d = xv[lane].template convert<float>();
#pragma unroll
                for (int i = 0; i < 4; ++i) lmax = sycl::fmax(lmax, d[i]);
            }
            const float row_max = sycl::reduce_over_group(sg, lmax, sycl::maximum<float>{});
            float lsum = 0.0f;
            if (lane < nvec) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float e = sycl::native::exp2((d[i] - row_max) * kLog2E);
                    d[i] = e;
                    lsum += e;
                }
            }
            const float inv_sum = 1.0f / sycl::reduce_over_group(sg, lsum, sycl::plus<float>{});
            if (lane < nvec) {
                ov[lane] = (d * inv_sum).template convert<bf16>();
            }
            return;
        }

        float vals[8];
        float lmax = kNegInf;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = lane + i * 16;
            if (c < cols) {
                const float v = static_cast<float>(x_row[c]);
                vals[i] = v;
                lmax = sycl::fmax(lmax, v);
            } else {
                vals[i] = kNegInf;
            }
        }
        const float row_max = sycl::reduce_over_group(sg, lmax, sycl::maximum<float>{});

        float lsum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = lane + i * 16;
            if (c < cols) {
                const float e = sycl::native::exp2((vals[i] - row_max) * kLog2E);
                vals[i] = e;
                lsum += e;
            }
        }
        const float inv_sum = 1.0f / sycl::reduce_over_group(sg, lsum, sycl::plus<float>{});

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = lane + i * 16;
            if (c < cols) {
                o_row[c] = bf16(vals[i] * inv_sum);
            }
        }
    }
};

// Medium aligned cols (128 < cols <= 1024, cols % 8 == 0): WG=128, 1 vec8/thread, single pass!
struct SoftmaxBf16Reg1024Kernel {
    const bf16* x;
    bf16* out;
    int cols;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        // Separate SLM halves [0..7] (max) and [8..15] (sum) so fast subgroups cannot overwrite smem[0]
        // while slower subgroups are still reading row_max from smem[0].
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);

        const int row = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const int nvec = cols >> 3;
        const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(
            x + static_cast<size_t>(row) * cols);
        auto* ov = reinterpret_cast<sycl::vec<bf16, 8>*>(
            out + static_cast<size_t>(row) * cols);

        sycl::vec<float, 8> d(kNegInf);
        float lmax = kNegInf;
        if (lid < nvec) {
            d = xv[lid].template convert<float>();
#pragma unroll
            for (int i = 0; i < 8; ++i) lmax = sycl::fmax(lmax, d[i]);
        }

        const float sg_max = sycl::reduce_over_group(sg, lmax, sycl::maximum<float>{});
        if (lane == 0) (*smem)[sg_id] = sg_max;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            const float mv = (lane < 8) ? (*smem)[lane] : kNegInf;
            const float rm = sycl::reduce_over_group(sg, mv, sycl::maximum<float>{});
            if (lane == 0) (*smem)[0] = rm;
        }
        sycl::group_barrier(grp);
        const float row_max = (*smem)[0];

        float lsum = 0.0f;
        if (lid < nvec) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float e = sycl::native::exp2((d[i] - row_max) * kLog2E);
                d[i] = e;
                lsum += e;
            }
        }

        const float sg_sum = sycl::reduce_over_group(sg, lsum, sycl::plus<float>{});
        if (lane == 0) (*smem)[8 + sg_id] = sg_sum;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            const float sv = (lane < 8) ? (*smem)[8 + lane] : 0.0f;
            const float rs = sycl::reduce_over_group(sg, sv, sycl::plus<float>{});
            if (lane == 0) (*smem)[8] = 1.0f / rs;
        }
        sycl::group_barrier(grp);
        const float inv_sum = (*smem)[8];

        if (lid < nvec) {
            ov[lid] = (d * inv_sum).template convert<bf16>();
        }
    }
};

// General / Large cols (cols > 1024 or odd cols): WG=128, 2-pass Online Softmax, vec<bf16,8> + scalar fallback.
struct SoftmaxBf16OnlineKernel {
    const bf16* x;
    bf16* out;
    int cols;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kWG = 128;
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);

        const int row = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const bf16* x_row = x + static_cast<size_t>(row) * cols;
        bf16* o_row = out + static_cast<size_t>(row) * cols;

        float lmax = kNegInf;
        float lsum = 0.0f;

        if ((cols & 7) == 0) {
            const int nvec = cols >> 3;
            const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(x_row);
            for (int v = lid; v < nvec; v += kWG) {
                const sycl::vec<float, 8> d = xv[v].template convert<float>();
                float vmax = d[0];
#pragma unroll
                for (int i = 1; i < 8; ++i) vmax = sycl::fmax(vmax, d[i]);
                if (vmax > lmax) {
                    lsum = (lsum > 0.0f) ? (lsum * sycl::native::exp2((lmax - vmax) * kLog2E)) : 0.0f;
                    lmax = vmax;
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    lsum += sycl::native::exp2((d[i] - lmax) * kLog2E);
                }
            }
        } else {
            for (int c = lid; c < cols; c += kWG) {
                const float v = static_cast<float>(x_row[c]);
                if (v > lmax) {
                    lsum = (lsum > 0.0f) ? (lsum * sycl::native::exp2((lmax - v) * kLog2E)) : 0.0f;
                    lmax = v;
                }
                lsum += sycl::native::exp2((v - lmax) * kLog2E);
            }
        }

        const float sg_m = sycl::reduce_over_group(sg, lmax, sycl::maximum<float>{});
        const float scaled_d =
            (lsum > 0.0f) ? (lsum * sycl::native::exp2((lmax - sg_m) * kLog2E)) : 0.0f;
        const float sg_d = sycl::reduce_over_group(sg, scaled_d, sycl::plus<float>{});
        if (lane == 0) {
            (*smem)[sg_id] = sg_m;
            (*smem)[8 + sg_id] = sg_d;
        }
        sycl::group_barrier(grp);

        if (sg_id == 0) {
            const float m_i = (lane < 8) ? (*smem)[lane] : kNegInf;
            const float d_i = (lane < 8) ? (*smem)[8 + lane] : 0.0f;
            const float row_m = sycl::reduce_over_group(sg, m_i, sycl::maximum<float>{});
            const float d_sc =
                (lane < 8 && d_i > 0.0f) ? (d_i * sycl::native::exp2((m_i - row_m) * kLog2E)) : 0.0f;
            const float row_d = sycl::reduce_over_group(sg, d_sc, sycl::plus<float>{});
            if (lane == 0) {
                (*smem)[0] = row_m;
                (*smem)[1] = 1.0f / row_d;
            }
        }
        sycl::group_barrier(grp);

        const float row_max = (*smem)[0];
        const float inv_sum = (*smem)[1];

        if ((cols & 7) == 0) {
            const int nvec = cols >> 3;
            const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(x_row);
            auto* ov = reinterpret_cast<sycl::vec<bf16, 8>*>(o_row);
            for (int v = lid; v < nvec; v += kWG) {
                const sycl::vec<float, 8> d = xv[v].template convert<float>();
                sycl::vec<float, 8> res;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    res[i] = sycl::native::exp2((d[i] - row_max) * kLog2E) * inv_sum;
                }
                ov[v] = res.template convert<bf16>();
            }
        } else {
            for (int c = lid; c < cols; c += kWG) {
                const float v = static_cast<float>(x_row[c]);
                o_row[c] = bf16(sycl::native::exp2((v - row_max) * kLog2E) * inv_sum);
            }
        }
    }
};

// =========================================================================
// 4. Generic Reduction Kernels (WG=128, SG=16, OpKind: 0=Sum,1=Mean,2=Max,3=Min)
// =========================================================================

template <int OpKind>
inline float reduce_init() noexcept {
    if constexpr (OpKind == 0 || OpKind == 1) return 0.0f;
    else if constexpr (OpKind == 2) return kNegInf;
    else return kPosInf;
}

template <int OpKind>
inline float reduce_combine(float a, float b) noexcept {
    if constexpr (OpKind == 0 || OpKind == 1) return a + b;
    else if constexpr (OpKind == 2) return sycl::fmax(a, b);
    else return sycl::fmin(a, b);
}

template <int OpKind, typename SG>
inline float reduce_sg(SG sg, float v) noexcept {
    if constexpr (OpKind == 0 || OpKind == 1) return sycl::reduce_over_group(sg, v, sycl::plus<float>{});
    else if constexpr (OpKind == 2) return sycl::reduce_over_group(sg, v, sycl::maximum<float>{});
    else return sycl::reduce_over_group(sg, v, sycl::minimum<float>{});
}

template <int OpKind>
inline float reduce_finalize(float v, int reduce_len) noexcept {
    if constexpr (OpKind == 1) return v / static_cast<float>(reduce_len);
    else return v;
}

// Last-dim small (inner == 1, outer >= 256, reduce_len <= 128): 1 SG per row, 8 rows/WG=128.
template <typename T, int OpKind>
struct ReduceLastDimSmallKernel {
    const T* in;
    T* out;
    int outer;
    int reduce_len;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int row = static_cast<int>(it.get_group(0)) * 8 + sg_id;
        if (row >= outer) return;

        const T* row_ptr = in + static_cast<size_t>(row) * reduce_len;
        float acc = reduce_init<OpKind>();
        for (int c = lane; c < reduce_len; c += 16) {
            acc = reduce_combine<OpKind>(acc, static_cast<float>(row_ptr[c]));
        }
        const float res = reduce_sg<OpKind>(sg, acc);
        if (lane == 0) {
            out[row] = static_cast<T>(reduce_finalize<OpKind>(res, reduce_len));
        }
    }
};

// Last-dim general (inner == 1): 1 WG=128 per row, vectorized vec<bf16,8>/vec<float,4>.
template <typename T, int OpKind>
struct ReduceLastDimKernel {
    const T* in;
    T* out;
    int reduce_len;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kWG = 128;
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        // Separate SLM halves [0..7] (max) and [8..15] (sum) so fast subgroups cannot overwrite smem[0]
        // while slower subgroups are still reading row_max from smem[0].
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);

        const int row = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const T* row_ptr = in + static_cast<size_t>(row) * reduce_len;
        float acc = reduce_init<OpKind>();

        if constexpr (std::is_same_v<T, bf16>) {
            if ((reduce_len & 7) == 0) {
                const int nvec = reduce_len >> 3;
                const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(row_ptr);
                for (int v = lid; v < nvec; v += kWG) {
                    const sycl::vec<float, 8> d = xv[v].template convert<float>();
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc = reduce_combine<OpKind>(acc, d[i]);
                }
            } else {
                for (int c = lid; c < reduce_len; c += kWG) {
                    acc = reduce_combine<OpKind>(acc, static_cast<float>(row_ptr[c]));
                }
            }
        } else {
            if ((reduce_len & 3) == 0) {
                const int nvec = reduce_len >> 2;
                const auto* xv = reinterpret_cast<const sycl::vec<float, 4>*>(row_ptr);
                for (int v = lid; v < nvec; v += kWG) {
                    const sycl::vec<float, 4> d = xv[v];
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc = reduce_combine<OpKind>(acc, d[i]);
                }
            } else {
                for (int c = lid; c < reduce_len; c += kWG) {
                    acc = reduce_combine<OpKind>(acc, row_ptr[c]);
                }
            }
        }

        const float sg_v = reduce_sg<OpKind>(sg, acc);
        if (lane == 0) (*smem)[sg_id] = sg_v;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            const float vv = (lane < 8) ? (*smem)[lane] : reduce_init<OpKind>();
            const float tot = reduce_sg<OpKind>(sg, vv);
            if (lane == 0) {
                out[row] = static_cast<T>(reduce_finalize<OpKind>(tot, reduce_len));
            }
        }
    }
};

// Non-last-dim high-parallelism (reduce_len < 32): 1 thread per (o, i), zero barriers.
template <typename T, int OpKind>
struct ReduceStridedCoalescedKernel {
    const T* in;
    T* out;
    int outer;
    int reduce_len;
    int inner;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        const int total_out = outer * inner;
        if (idx >= total_out) return;

        const int o = idx / inner;
        const int i = idx - o * inner;
        const size_t stride = static_cast<size_t>(inner);
        const T* p = in + static_cast<size_t>(o) * reduce_len * stride + i;

        float acc = reduce_init<OpKind>();
        for (int r = 0; r < reduce_len; ++r) {
            acc = reduce_combine<OpKind>(acc, static_cast<float>(*p));
            p += stride;
        }
        out[idx] = static_cast<T>(reduce_finalize<OpKind>(acc, reduce_len));
    }
};

// Horizontal row-strip atomic reduction: each WG sweeps a short contiguous strip of rows across
// wide contiguous inner columns (512–1024 cols/WG = 1–4 KB contiguous per row across all DRAM
// channels) with 2x-batched loads and relaxed device float atomics.
template <typename T, int OpKind, int VecW, int WG, bool ScaleInPlace>
struct ReduceStridedRowAtomicKernel {
    const T* in;
    float* acc_out;
    int outer;
    int reduce_len;
    int inner_v; // inner / VecW
    int cb_n;    // ceil(inner_v / WG)
    int rb_n;    // row blocks per outer

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int wg = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int per_outer = cb_n * rb_n;
        const int o = wg / per_outer;
        if (o >= outer) return;
        const int rem = wg - o * per_outer;
        const int rb = rem / cb_n;
        const int cb = rem - rb * cb_n;
        const int iv = cb * WG + lid;
        if (iv >= inner_v) return;

        const int chunk = (reduce_len + rb_n - 1) / rb_n;
        const int r0 = rb * chunk;
        const int r1 = sycl::min(reduce_len, r0 + chunk);
        if (r0 >= r1) return;

        const size_t stride = static_cast<size_t>(inner_v);
        const auto* inv = reinterpret_cast<const sycl::vec<T, VecW>*>(in);
        const auto* p = inv + (static_cast<size_t>(o) * reduce_len + r0) * stride + iv;

        sycl::vec<float, VecW> a0(reduce_init<OpKind>());
        sycl::vec<float, VecW> a1(reduce_init<OpKind>());
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            const auto d0 = p[0].template convert<float>();
            const auto d1 = p[stride].template convert<float>();
#pragma unroll
            for (int k = 0; k < VecW; ++k) {
                a0[k] = reduce_combine<OpKind>(a0[k], d0[k]);
                a1[k] = reduce_combine<OpKind>(a1[k], d1[k]);
            }
            p += stride * 2;
        }
        sycl::vec<float, VecW> acc;
#pragma unroll
        for (int k = 0; k < VecW; ++k) {
            acc[k] = reduce_combine<OpKind>(a0[k], a1[k]);
        }
        if (r < r1) {
            const auto d = (*p).template convert<float>();
#pragma unroll
            for (int k = 0; k < VecW; ++k) {
                acc[k] = reduce_combine<OpKind>(acc[k], d[k]);
            }
        }

        const float scale = (OpKind == 1 && ScaleInPlace) ? (1.0f / static_cast<float>(reduce_len)) : 1.0f;
        const size_t out_base = (static_cast<size_t>(o) * inner_v + iv) * VecW;
#pragma unroll
        for (int k = 0; k < VecW; ++k) {
            sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                at(acc_out[out_base + k]);
            if constexpr (OpKind == 0 || OpKind == 1) {
                at.fetch_add(ScaleInPlace ? (acc[k] * scale) : acc[k]);
            } else if constexpr (OpKind == 2) {
                at.fetch_max(acc[k]);
            } else {
                at.fetch_min(acc[k]);
            }
        }
    }
};

struct ReduceFinalizeF32ToBf16Kernel {
    const float* scratch;
    bf16* out;
    int total;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= total) return;
        out[idx] = bf16(scratch[idx] * scale);
    }
};

// Cache-line-aligned 2D-tiled non-last-dim reduction with contiguous row-chunks + WG-staggered
// slice rotation (eliminates power-of-2 DRAM bank/channel thrashing):
//   - BF16: VecW=2 (16 lanes x 4B = 64B full cache line / SG)
//   - F32 : VecW=1 (16 lanes x 4B = 64B full cache line / SG)
//   - Slices=8 (WG=128) for high outer*inner_tiles (>512); Slices=16 (WG=256) for smaller grids.
template <typename T, int OpKind, int VecW, int Slices>
struct ReduceStridedTiledContigKernel {
    const T* in;
    T* out;
    int outer;
    int reduce_len;
    int inner_v; // inner / VecW

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[Slices][16][VecW]>(grp);

        const int wg_id = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int lane_i = lid & 15;
        const int slice_r = lid >> 4; // 0 .. Slices-1

        const int inner_tiles = (inner_v + 15) >> 4;
        const int o = wg_id / inner_tiles;
        const int tile_i = wg_id - o * inner_tiles;
        if (o >= outer) return;
        const int iv = tile_i * 16 + lane_i;

        const int chunk = (reduce_len + Slices - 1) / Slices;
        const int s_rot = (slice_r + wg_id) & (Slices - 1);
        const int r0 = s_rot * chunk;
        const int r1 = sycl::min(reduce_len, r0 + chunk);

        float acc[VecW];
#pragma unroll
        for (int k = 0; k < VecW; ++k) acc[k] = reduce_init<OpKind>();

        if (iv < inner_v && r0 < r1) {
            const size_t stride = static_cast<size_t>(inner_v);
            const size_t s2 = stride * 2;
            const size_t s3 = stride * 3;
            const size_t s4 = stride * 4;
            if constexpr (VecW == 1) {
                const T* p = in + (static_cast<size_t>(o) * reduce_len + r0) * stride + iv;
                float a0 = reduce_init<OpKind>(), a1 = reduce_init<OpKind>();
                float a2 = reduce_init<OpKind>(), a3 = reduce_init<OpKind>();
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    const float v0 = static_cast<float>(p[0]);
                    const float v1 = static_cast<float>(p[stride]);
                    const float v2 = static_cast<float>(p[s2]);
                    const float v3 = static_cast<float>(p[s3]);
                    a0 = reduce_combine<OpKind>(a0, v0);
                    a1 = reduce_combine<OpKind>(a1, v1);
                    a2 = reduce_combine<OpKind>(a2, v2);
                    a3 = reduce_combine<OpKind>(a3, v3);
                    p += s4;
                }
                float a = reduce_combine<OpKind>(
                    reduce_combine<OpKind>(a0, a1),
                    reduce_combine<OpKind>(a2, a3));
                for (; r < r1; ++r) {
                    a = reduce_combine<OpKind>(a, static_cast<float>(*p));
                    p += stride;
                }
                acc[0] = a;
            } else {
                const auto* inv = reinterpret_cast<const sycl::vec<T, VecW>*>(in);
                const auto* p = inv + (static_cast<size_t>(o) * reduce_len + r0) * stride + iv;
                sycl::vec<float, VecW> a0(reduce_init<OpKind>()), a1(reduce_init<OpKind>());
                sycl::vec<float, VecW> a2(reduce_init<OpKind>()), a3(reduce_init<OpKind>());
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    const auto d0 = p[0].template convert<float>();
                    const auto d1 = p[stride].template convert<float>();
                    const auto d2 = p[s2].template convert<float>();
                    const auto d3 = p[s3].template convert<float>();
#pragma unroll
                    for (int k = 0; k < VecW; ++k) {
                        a0[k] = reduce_combine<OpKind>(a0[k], d0[k]);
                        a1[k] = reduce_combine<OpKind>(a1[k], d1[k]);
                        a2[k] = reduce_combine<OpKind>(a2[k], d2[k]);
                        a3[k] = reduce_combine<OpKind>(a3[k], d3[k]);
                    }
                    p += s4;
                }
#pragma unroll
                for (int k = 0; k < VecW; ++k) {
                    acc[k] = reduce_combine<OpKind>(
                        reduce_combine<OpKind>(a0[k], a1[k]),
                        reduce_combine<OpKind>(a2[k], a3[k]));
                }
                for (; r < r1; ++r) {
                    const auto d = (*p).template convert<float>();
#pragma unroll
                    for (int k = 0; k < VecW; ++k) {
                        acc[k] = reduce_combine<OpKind>(acc[k], d[k]);
                    }
                    p += stride;
                }
            }
        }

#pragma unroll
        for (int k = 0; k < VecW; ++k) {
            (*smem)[slice_r][lane_i][k] = acc[k];
        }
        sycl::group_barrier(grp);

        if (slice_r == 0 && iv < inner_v) {
            float tot[VecW];
#pragma unroll
            for (int k = 0; k < VecW; ++k) tot[k] = (*smem)[0][lane_i][k];
#pragma unroll
            for (int s = 1; s < Slices; ++s) {
#pragma unroll
                for (int k = 0; k < VecW; ++k) {
                    tot[k] = reduce_combine<OpKind>(tot[k], (*smem)[s][lane_i][k]);
                }
            }
            if constexpr (VecW == 1) {
                out[static_cast<size_t>(o) * inner_v + iv] =
                    static_cast<T>(reduce_finalize<OpKind>(tot[0], reduce_len));
            } else {
                sycl::vec<float, VecW> res;
#pragma unroll
                for (int k = 0; k < VecW; ++k) {
                    res[k] = reduce_finalize<OpKind>(tot[k], reduce_len);
                }
                auto* outv = reinterpret_cast<sycl::vec<T, VecW>*>(out);
                outv[static_cast<size_t>(o) * inner_v + iv] = res.template convert<T>();
            }
        }
    }
};

// =========================================================================
// 5. Transpose 2D / Permute Kernels (WG=128, SLM conflict-free)
// =========================================================================

// Batched 2D Transpose: in[B, M, N] -> out[B, N, M], WG=128.
// Tile=32, Pad=33 (4B); Tile=32, Pad=34 (2B); Tile=64, Pad=65 (1B).
template <typename ElemT, int Tile, int Pad>
struct BatchedTranspose2DKernel {
    const ElemT* in;
    ElemT* out;
    int batch;
    int M;
    int N;

    void operator()(sycl::nd_item<1> it) const {
        static_assert((Tile == 32 || Tile == 64) && (128 % Tile == 0));
        constexpr int kRowsPerStep = 128 / Tile;
        auto grp = it.get_group();
        auto tile = sycl::ext::oneapi::group_local_memory_for_overwrite<ElemT[Tile][Pad]>(grp);

        const int lid = static_cast<int>(it.get_local_id(0));
        const int lx = lid & (Tile - 1);
        const int ly = lid / Tile;

        const int tiles_n = (N + Tile - 1) / Tile;
        const int tiles_m = (M + Tile - 1) / Tile;
        const int tiles_per_batch = tiles_m * tiles_n;
        const int tile_id = static_cast<int>(it.get_group(0));
        const int b = tile_id / tiles_per_batch;
        if (b >= batch) return;
        const int rem = tile_id - b * tiles_per_batch;
        const int tm = rem / tiles_n;
        const int tn = (rem - tm * tiles_n + tm) % tiles_n;

        const size_t batch_off = static_cast<size_t>(b) * M * N;
        const ElemT* in_b = in + batch_off;
        ElemT* out_b = out + batch_off;

        const int in_col = tn * Tile + lx;
        const int in_row_base = tm * Tile + ly;
        if (in_col < N) {
#pragma unroll
            for (int k = 0; k < Tile; k += kRowsPerStep) {
                const int r = in_row_base + k;
                if (r < M) {
                    (*tile)[ly + k][lx] = in_b[static_cast<size_t>(r) * N + in_col];
                }
            }
        }
        sycl::group_barrier(grp);

        const int out_col = tm * Tile + lx;
        const int out_row_base = tn * Tile + ly;
        if (out_col < M) {
#pragma unroll
            for (int k = 0; k < Tile; k += kRowsPerStep) {
                const int r = out_row_base + k;
                if (r < N) {
                    out_b[static_cast<size_t>(r) * M + out_col] = (*tile)[lx][ly + k];
                }
            }
        }
    }
};

// High-bandwidth 2x2-blocked uint32_t Batched 2D Transpose for 2-byte types (BF16/F16)
// when M and N are even: 64x64 uint16_t tile (=32x32 of 2x2 blocks), WG=128,
// 128B coalesced uint32_t loads/stores, zero SLM bank conflicts, diagonal tile swizzle.
struct BatchedTranspose2DB2VecKernel {
    const uint32_t* in;
    uint32_t* out;
    int batch;
    int M2; // M / 2
    int N2; // N / 2

    void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto tile0 = sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[32][33]>(grp);
        auto tile1 = sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[32][33]>(grp);

        const int lid = static_cast<int>(it.get_local_id(0));
        const int lx = lid & 31;
        const int ly = lid >> 5; // 0..3

        const int tiles_n = (N2 + 31) >> 5;
        const int tiles_m = (M2 + 31) >> 5;
        const int tiles_per_batch = tiles_m * tiles_n;
        const int tile_id = static_cast<int>(it.get_group(0));
        const int b = tile_id / tiles_per_batch;
        if (b >= batch) return;
        const int rem = tile_id - b * tiles_per_batch;
        const int tm = rem / tiles_n;
        const int tn = (rem - tm * tiles_n + tm) % tiles_n;

        const size_t batch_u32 = static_cast<size_t>(b) * (2 * M2) * N2;
        const uint32_t* in_b = in + batch_u32;
        uint32_t* out_b = out + batch_u32;

        const int cn = tn * 32 + lx;
        const int rm_base = tm * 32 + ly;
        if (cn < N2) {
#pragma unroll
            for (int k = 0; k < 32; k += 4) {
                const int rm = rm_base + k;
                if (rm < M2) {
                    const size_t r0 = static_cast<size_t>(rm * 2) * N2 + cn;
                    const uint32_t p0 = in_b[r0];
                    const uint32_t p1 = in_b[r0 + N2];
                    (*tile0)[ly + k][lx] = (p0 & 0xFFFFu) | (p1 << 16);
                    (*tile1)[ly + k][lx] = (p0 >> 16) | (p1 & 0xFFFF0000u);
                }
            }
        }
        sycl::group_barrier(grp);

        const int out_rm = tm * 32 + lx;
        const int out_cn_base = tn * 32 + ly;
        if (out_rm < M2) {
#pragma unroll
            for (int k = 0; k < 32; k += 4) {
                const int out_cn = out_cn_base + k;
                if (out_cn < N2) {
                    const size_t r0 = static_cast<size_t>(out_cn * 2) * M2 + out_rm;
                    out_b[r0] = (*tile0)[lx][ly + k];
                    out_b[r0 + M2] = (*tile1)[lx][ly + k];
                }
            }
        }
    }
};

// Fast BSHD <-> BHSD permute ([0, 2, 1, 3]): in[B, D1, D2, Inner] -> out[B, D2, D1, Inner].
template <typename CopyT>
struct SwapMiddle4DKernel {
    const CopyT* in;
    CopyT* out;
    int B;
    int D1;
    int D2;
    int inner;

    void operator()(sycl::nd_item<1> it) const {
        const size_t total = static_cast<size_t>(B) * D1 * D2 * inner;
        const size_t idx = static_cast<size_t>(it.get_global_linear_id());
        if (idx >= total) return;

        const int i = static_cast<int>(idx % inner);
        size_t tmp = idx / inner;
        const int d1 = static_cast<int>(tmp % D1);
        tmp /= D1;
        const int d2 = static_cast<int>(tmp % D2);
        const int b = static_cast<int>(tmp / D2);

        const size_t src_idx =
            (((static_cast<size_t>(b) * D1 + d1) * D2 + d2) * inner) + i;
        out[idx] = in[src_idx];
    }
};

// General 4D Permute (WG=128). Flat scalar args for 100% deterministic L0 ABI.
template <typename ElemT>
struct Permute4DKernel {
    const ElemT* in;
    ElemT* out;
    int out_d1;
    int out_d2;
    int out_d3;
    int64_t in_s0;
    int64_t in_s1;
    int64_t in_s2;
    int64_t in_s3;
    int64_t total;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t idx = static_cast<int64_t>(it.get_global_linear_id());
        if (idx >= total) return;

        const int64_t c3 = idx % out_d3;
        int64_t tmp = idx / out_d3;
        const int64_t c2 = tmp % out_d2;
        tmp /= out_d2;
        const int64_t c1 = tmp % out_d1;
        const int64_t c0 = tmp / out_d1;

        const int64_t src_idx = c0 * in_s0 + c1 * in_s1 + c2 * in_s2 + c3 * in_s3;
        out[idx] = in[src_idx];
    }
};

// =========================================================================
// 6. Vectorized Copy & Cast Kernels (WG=128)
// =========================================================================

template <typename CopyT>
struct CopyLinearKernel {
    const CopyT* in;
    CopyT* out;
    int64_t count;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t idx = static_cast<int64_t>(it.get_global_linear_id());
        if (idx >= count) return;
        out[idx] = in[idx];
    }
};

template <typename SrcT, typename DstT>
inline DstT cast_scalar(SrcT v) noexcept {
    if constexpr (std::is_same_v<SrcT, DstT>) {
        return v;
    } else if constexpr (std::is_same_v<SrcT, int8_t> && std::is_same_v<DstT, uint8_t>) {
        return static_cast<uint8_t>(v < 0 ? 0 : v);
    } else if constexpr (std::is_same_v<SrcT, uint8_t> && std::is_same_v<DstT, int8_t>) {
        return static_cast<int8_t>(v > 127 ? 127 : v);
    } else if constexpr (std::is_same_v<DstT, int8_t>) {
        const float f = sycl::rint(sycl::clamp(static_cast<float>(v), -128.0f, 127.0f));
        return static_cast<int8_t>(f);
    } else if constexpr (std::is_same_v<DstT, uint8_t>) {
        const float f = sycl::rint(sycl::clamp(static_cast<float>(v), 0.0f, 255.0f));
        return static_cast<uint8_t>(f);
    } else {
        return static_cast<DstT>(static_cast<float>(v));
    }
}

template <typename SrcT, typename DstT>
struct CastVec8Kernel {
    const SrcT* in;
    DstT* out;
    int64_t total;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t tid = static_cast<int64_t>(it.get_global_linear_id());
        const int64_t nvec = total >> 3;
        if (tid < nvec) {
            const auto* iv = reinterpret_cast<const sycl::vec<SrcT, 8>*>(in);
            auto* ov = reinterpret_cast<sycl::vec<DstT, 8>*>(out);
            const sycl::vec<SrcT, 8> sv = iv[tid];
            if constexpr ((std::is_same_v<SrcT, float> && std::is_same_v<DstT, bf16>) ||
                          (std::is_same_v<SrcT, bf16> && std::is_same_v<DstT, float>) ||
                          (std::is_same_v<SrcT, float> && std::is_same_v<DstT, f16>) ||
                          (std::is_same_v<SrcT, f16> && std::is_same_v<DstT, float>)) {
                ov[tid] = sv.template convert<DstT>();
            } else {
                const sycl::vec<DstT, 8> dv(
                    cast_scalar<SrcT, DstT>(sv[0]),
                    cast_scalar<SrcT, DstT>(sv[1]),
                    cast_scalar<SrcT, DstT>(sv[2]),
                    cast_scalar<SrcT, DstT>(sv[3]),
                    cast_scalar<SrcT, DstT>(sv[4]),
                    cast_scalar<SrcT, DstT>(sv[5]),
                    cast_scalar<SrcT, DstT>(sv[6]),
                    cast_scalar<SrcT, DstT>(sv[7]));
                ov[tid] = dv;
            }
        }
        const int64_t tail = total & 7;
        if (tid < tail) {
            const int64_t idx = (nvec << 3) + tid;
            out[idx] = cast_scalar<SrcT, DstT>(in[idx]);
        }
    }
};

// =========================================================================
// 7. Concat Kernels (WG=128, dtype-agnostic coalesced byte/vec16 granularity)
// =========================================================================

template <typename CopyT>
struct Concat2Kernel {
    const CopyT* in0;
    const CopyT* in1;
    CopyT* out;
    int64_t outer;
    int64_t len0;
    int64_t len1;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t out_row = len0 + len1;
        const int64_t total = outer * out_row;
        const int64_t idx = static_cast<int64_t>(it.get_global_linear_id());
        if (idx >= total) return;

        const int64_t o = idx / out_row;
        const int64_t c = idx - o * out_row;
        if (c < len0) {
            out[idx] = in0[o * len0 + c];
        } else {
            out[idx] = in1[o * len1 + (c - len0)];
        }
    }
};

template <typename CopyT>
struct Concat3Kernel {
    const CopyT* in0;
    const CopyT* in1;
    const CopyT* in2;
    CopyT* out;
    int64_t outer;
    int64_t len0;
    int64_t len1;
    int64_t len2;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t off2 = len0 + len1;
        const int64_t out_row = off2 + len2;
        const int64_t total = outer * out_row;
        const int64_t idx = static_cast<int64_t>(it.get_global_linear_id());
        if (idx >= total) return;

        const int64_t o = idx / out_row;
        const int64_t c = idx - o * out_row;
        if (c < len0) {
            out[idx] = in0[o * len0 + c];
        } else if (c < off2) {
            out[idx] = in1[o * len1 + (c - len0)];
        } else {
            out[idx] = in2[o * len2 + (c - off2)];
        }
    }
};

template <typename CopyT>
struct Concat4Kernel {
    const CopyT* in0;
    const CopyT* in1;
    const CopyT* in2;
    const CopyT* in3;
    CopyT* out;
    int64_t outer;
    int64_t len0;
    int64_t len1;
    int64_t len2;
    int64_t len3;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t off2 = len0 + len1;
        const int64_t off3 = off2 + len2;
        const int64_t out_row = off3 + len3;
        const int64_t total = outer * out_row;
        const int64_t idx = static_cast<int64_t>(it.get_global_linear_id());
        if (idx >= total) return;

        const int64_t o = idx / out_row;
        const int64_t c = idx - o * out_row;
        if (c < len0) {
            out[idx] = in0[o * len0 + c];
        } else if (c < off2) {
            out[idx] = in1[o * len1 + (c - len0)];
        } else if (c < off3) {
            out[idx] = in2[o * len2 + (c - off2)];
        } else {
            out[idx] = in3[o * len3 + (c - off3)];
        }
    }
};

template <typename CopyT>
struct ConcatSliceKernel {
    const CopyT* in;
    CopyT* out;
    int64_t outer;
    int64_t slice_len;
    int64_t out_row_len;
    int64_t dst_col_off;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t total = outer * slice_len;
        const int64_t idx = static_cast<int64_t>(it.get_global_linear_id());
        if (idx >= total) return;

        const int64_t o = idx / slice_len;
        const int64_t c = idx - o * slice_len;
        out[o * out_row_len + dst_col_off + c] = in[idx];
    }
};

// =========================================================================
// Helper Dispatchers (Eager + L0 share identical validation & routing)
// =========================================================================

using Vec16B = sycl::vec<uint32_t, 4>;

inline void validate_layernorm(const TensorView& x, const TensorView* weight,
                               const TensorView* bias, const TensorView& out,
                               DType dt, const char* name, int& rows, int& cols,
                               uint32_t& flags) {
    if (!x.valid() || !out.valid() || x.dtype != dt || out.dtype != dt) {
        throw AurexException(std::string(name) + ": invalid x/out tensor or dtype");
    }
    check_same_shape(x, out, name);
    cols = static_cast<int>(x.shape[x.ndim - 1]);
    rows = static_cast<int>(x.numel() / cols);
    flags = 0u;
    if (weight && weight->valid()) {
        if (weight->dtype != dt || weight->numel() != cols) {
            throw AurexException(std::string(name) + ": invalid weight tensor");
        }
        flags |= 1u;
    }
    if (bias && bias->valid()) {
        if (bias->dtype != dt || bias->numel() != cols) {
            throw AurexException(std::string(name) + ": invalid bias tensor");
        }
        flags |= 2u;
    }
}

inline void validate_groupnorm(const TensorView& x, int num_groups,
                               const TensorView* weight, const TensorView* bias,
                               const TensorView& out, DType dt, const char* name,
                               int& N, int& C, int& spatial, uint32_t& flags) {
    if (!x.valid() || !out.valid() || x.dtype != dt || out.dtype != dt ||
        (x.ndim != 3 && x.ndim != 4)) {
        throw AurexException(std::string(name) + ": requires valid 3D or 4D tensor");
    }
    check_same_shape(x, out, name);
    N = static_cast<int>(x.shape[0]);
    C = static_cast<int>(x.shape[1]);
    spatial = (x.ndim == 3) ? static_cast<int>(x.shape[2])
                            : static_cast<int>(x.shape[2] * x.shape[3]);
    if (num_groups <= 0 || (C % num_groups) != 0) {
        throw AurexException(std::string(name) + ": C must be divisible by num_groups");
    }
    flags = 0u;
    if (weight && weight->valid()) {
        if (weight->dtype != dt || weight->numel() != C) {
            throw AurexException(std::string(name) + ": invalid weight tensor");
        }
        flags |= 1u;
    }
    if (bias && bias->valid()) {
        if (bias->dtype != dt || bias->numel() != C) {
            throw AurexException(std::string(name) + ": invalid bias tensor");
        }
        flags |= 2u;
    }
}

inline void validate_reduce(const TensorView& in, const TensorView& out,
                            int axis, DType dt, const char* name,
                            int& outer, int& reduce_len, int& inner) {
    if (!in.valid() || !out.valid() || in.dtype != dt || out.dtype != dt ||
        in.ndim < 1 || in.ndim > 4) {
        throw AurexException(std::string(name) + ": invalid in/out tensor");
    }
    const int ax = normalize_axis(axis, in.ndim, name);
    int64_t o = 1, r = in.shape[ax], inn = 1;
    for (int i = 0; i < ax; ++i) o *= in.shape[i];
    for (int i = ax + 1; i < in.ndim; ++i) inn *= in.shape[i];
    if (out.numel() != o * inn) {
        throw AurexException(std::string(name) + ": out numel mismatch");
    }
    outer = static_cast<int>(o);
    reduce_len = static_cast<int>(r);
    inner = static_cast<int>(inn);
}

// Eager / L0 Reduce dispatchers
template <typename T, int OpKind>
void launch_reduce_eager(Context& ctx, const T* in, T* out,
                         int outer, int reduce_len, int inner) {
    constexpr int kWG = 128;
    if (inner == 1) {
        if (outer >= 256 && reduce_len <= 128) {
            const int wgs = (outer + 7) / 8;
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kWG), sycl::range<1>(kWG)),
                ReduceLastDimSmallKernel<T, OpKind>{in, out, outer, reduce_len});
        } else {
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(outer) * kWG), sycl::range<1>(kWG)),
                ReduceLastDimKernel<T, OpKind>{in, out, reduce_len});
        }
    } else {
        const int total_out = outer * inner;
        constexpr int kAtVecW = std::is_same_v<T, bf16> ? 2 : 4;
        constexpr uintptr_t kAtMask = static_cast<uintptr_t>(sizeof(T) * kAtVecW - 1);
        const bool can_row_atomic =
            (reduce_len >= 64) && (inner >= 64) && ((inner & (kAtVecW - 1)) == 0) &&
            (((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(out)) & kAtMask) == 0u) &&
            (std::is_same_v<T, float> || total_out <= 1048576);
        if (can_row_atomic) {
            const int inner_v = inner / kAtVecW;
            const bool use_wg128 = (inner_v <= 128);
            const int wg = use_wg128 ? 128 : 256;
            const int cb_n = (inner_v + wg - 1) / wg;
            const int target_wgs = (outer >= 16) ? 512 : 256;
            const int max_rb = std::max(1, reduce_len / 16);
            const int rb_n = std::max(1, std::min(max_rb, std::max(4, target_wgs / std::max(1, outer * cb_n))));
            const size_t wgs = static_cast<size_t>(outer) * cb_n * rb_n;
            const float init_v = reduce_init<OpKind>();
            float* acc_ptr = nullptr;
            if constexpr (std::is_same_v<T, float>) {
                acc_ptr = out;
            } else {
                acc_ptr = static_cast<float*>(ctx.scratch_buffer(static_cast<size_t>(total_out) * sizeof(float)));
            }
            ctx.sycl_queue().fill<float>(acc_ptr, init_v, static_cast<size_t>(total_out));
            if (use_wg128) {
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(wgs * 128), sycl::range<1>(128)),
                    ReduceStridedRowAtomicKernel<T, OpKind, kAtVecW, 128, std::is_same_v<T, float>>{
                        in, acc_ptr, outer, reduce_len, inner_v, cb_n, rb_n});
            } else {
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(wgs * 256), sycl::range<1>(256)),
                    ReduceStridedRowAtomicKernel<T, OpKind, kAtVecW, 256, std::is_same_v<T, float>>{
                        in, acc_ptr, outer, reduce_len, inner_v, cb_n, rb_n});
            }
            if constexpr (std::is_same_v<T, bf16>) {
                const int fwgs = (total_out + kWG - 1) / kWG;
                const float fscale = (OpKind == 1) ? (1.0f / static_cast<float>(reduce_len)) : 1.0f;
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(fwgs) * kWG), sycl::range<1>(kWG)),
                    ReduceFinalizeF32ToBf16Kernel{acc_ptr, out, total_out, fscale});
            }
            return;
        }
        if (reduce_len < 32) {
            const int wgs = (total_out + kWG - 1) / kWG;
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kWG), sycl::range<1>(kWG)),
                ReduceStridedCoalescedKernel<T, OpKind>{in, out, outer, reduce_len, inner});
        } else {
            const bool can_v2 = std::is_same_v<T, bf16> && ((inner & 1) == 0) &&
                                (((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(out)) & 3u) == 0u);
            if (can_v2) {
                const int inner_v = inner >> 1;
                const int inner_tiles = (inner_v + 15) >> 4;
                const int wgs = outer * inner_tiles;
                if (wgs <= 512 && reduce_len >= 128) {
                    constexpr int kWG256 = 256;
                    ctx.sycl_queue().parallel_for(
                        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kWG256), sycl::range<1>(kWG256)),
                        ReduceStridedTiledContigKernel<T, OpKind, 2, 16>{in, out, outer, reduce_len, inner_v});
                } else {
                    ctx.sycl_queue().parallel_for(
                        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kWG), sycl::range<1>(kWG)),
                        ReduceStridedTiledContigKernel<T, OpKind, 2, 8>{in, out, outer, reduce_len, inner_v});
                }
            } else {
                const int inner_tiles = (inner + 15) >> 4;
                const int wgs = outer * inner_tiles;
                if (wgs <= 512 && reduce_len >= 128) {
                    constexpr int kWG256 = 256;
                    ctx.sycl_queue().parallel_for(
                        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kWG256), sycl::range<1>(kWG256)),
                        ReduceStridedTiledContigKernel<T, OpKind, 1, 16>{in, out, outer, reduce_len, inner});
                } else {
                    ctx.sycl_queue().parallel_for(
                        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kWG), sycl::range<1>(kWG)),
                        ReduceStridedTiledContigKernel<T, OpKind, 1, 8>{in, out, outer, reduce_len, inner});
                }
            }
        }
    }
}

template <typename T, int OpKind>
std::string append_reduce_l0_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const T* in, T* out,
                                  int outer, int reduce_len, int inner,
                                  const char* dt_tag, const char* op_tag,
                                  void* ext_scratch = nullptr) {
    constexpr uint32_t kWG = 128;
    if (inner == 1) {
        if (outer >= 256 && reduce_len <= 128) {
            const std::string key = std::string("reduce_last_sm_") + dt_tag + "_" + op_tag;
            ze_kernel_handle_t zk =
                ctx.kernel_registry()
                    .get_or_load<ReduceLastDimSmallKernel<T, OpKind>>(ctx, key, 4)
                    .ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(in), &in), "red_sm arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(out), &out), "red_sm arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(outer), &outer), "red_sm arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(reduce_len), &reduce_len), "red_sm arg3");
            ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "setGroupSize(red_sm)");
            ze_group_count_t d{static_cast<uint32_t>((outer + 7) / 8), 1, 1};
            ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                     "append(red_sm)");
            return key;
        }
        const std::string key = std::string("reduce_last_") + dt_tag + "_" + op_tag;
        ze_kernel_handle_t zk =
            ctx.kernel_registry()
                .get_or_load<ReduceLastDimKernel<T, OpKind>>(ctx, key, 3)
                .ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(in), &in), "red_last arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(out), &out), "red_last arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(reduce_len), &reduce_len), "red_last arg2");
        ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "setGroupSize(red_last)");
        ze_group_count_t d{static_cast<uint32_t>(outer), 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(red_last)");
        return key;
    }

    const int total_out = outer * inner;
    constexpr int kAtVecW = std::is_same_v<T, bf16> ? 2 : 4;
    constexpr uintptr_t kAtMask = static_cast<uintptr_t>(sizeof(T) * kAtVecW - 1);
    const bool can_row_atomic =
        (reduce_len >= 64) && (inner >= 64) && ((inner & (kAtVecW - 1)) == 0) &&
        (((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(out)) & kAtMask) == 0u) &&
        (std::is_same_v<T, float> || total_out <= 1048576);
    if (can_row_atomic) {
        const int inner_v = inner / kAtVecW;
        const bool use_wg128 = (inner_v <= 128);
        const uint32_t wg = use_wg128 ? 128u : 256u;
        const int cb_n = (inner_v + static_cast<int>(wg) - 1) / static_cast<int>(wg);
        const int target_wgs = (outer >= 16) ? 512 : 256;
        const int max_rb = std::max(1, reduce_len / 16);
        const int rb_n = std::max(1, std::min(max_rb, std::max(4, target_wgs / std::max(1, outer * cb_n))));
        const uint32_t wgs = static_cast<uint32_t>(outer) * static_cast<uint32_t>(cb_n) * static_cast<uint32_t>(rb_n);
        const float init_v = reduce_init<OpKind>();
        float* acc_ptr = nullptr;
        if constexpr (std::is_same_v<T, float>) {
            acc_ptr = out;
        } else {
            acc_ptr = ext_scratch
                          ? static_cast<float*>(ext_scratch)
                          : static_cast<float*>(ctx.scratch_buffer(static_cast<size_t>(total_out) * sizeof(float)));
        }
        ze_check(zeCommandListAppendMemoryFill(
                     cmd_list, acc_ptr, &init_v, sizeof(float),
                     static_cast<size_t>(total_out) * sizeof(float), nullptr, 0, nullptr),
                 "red_at fill");
        ze_check(zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr), "red_at b0");

        const std::string key = std::string("reduce_rowat_") + (use_wg128 ? "w128_" : "w256_") + dt_tag + "_" + op_tag;
        ze_kernel_handle_t zk = use_wg128
            ? ctx.kernel_registry()
                  .get_or_load<ReduceStridedRowAtomicKernel<T, OpKind, kAtVecW, 128, std::is_same_v<T, float>>>(ctx, key, 7)
                  .ze_kernel
            : ctx.kernel_registry()
                  .get_or_load<ReduceStridedRowAtomicKernel<T, OpKind, kAtVecW, 256, std::is_same_v<T, float>>>(ctx, key, 7)
                  .ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(in), &in), "red_at arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(acc_ptr), &acc_ptr), "red_at arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(outer), &outer), "red_at arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(reduce_len), &reduce_len), "red_at arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(inner_v), &inner_v), "red_at arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(cb_n), &cb_n), "red_at arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(rb_n), &rb_n), "red_at arg6");
        ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(red_at)");
        ze_group_count_t d{wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(red_at)");

        if constexpr (std::is_same_v<T, bf16>) {
            ze_check(zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr), "red_at b1");
            const std::string fkey = "reduce_fin_bf16";
            ze_kernel_handle_t fzk =
                ctx.kernel_registry().get_or_load<ReduceFinalizeF32ToBf16Kernel>(ctx, fkey, 4).ze_kernel;
            const float fscale = (OpKind == 1) ? (1.0f / static_cast<float>(reduce_len)) : 1.0f;
            ze_check(zeKernelSetArgumentValue(fzk, 0, sizeof(acc_ptr), &acc_ptr), "red_fin arg0");
            ze_check(zeKernelSetArgumentValue(fzk, 1, sizeof(out), &out), "red_fin arg1");
            ze_check(zeKernelSetArgumentValue(fzk, 2, sizeof(total_out), &total_out), "red_fin arg2");
            ze_check(zeKernelSetArgumentValue(fzk, 3, sizeof(fscale), &fscale), "red_fin arg3");
            ze_check(zeKernelSetGroupSize(fzk, kWG, 1, 1), "setGroupSize(red_fin)");
            ze_group_count_t fd{static_cast<uint32_t>((total_out + kWG - 1) / kWG), 1, 1};
            ze_check(zeCommandListAppendLaunchKernel(cmd_list, fzk, &fd, nullptr, 0, nullptr), "append(red_fin)");
        }
        return key;
    }

    if (reduce_len < 32) {
        const std::string key = std::string("reduce_strided_") + dt_tag + "_" + op_tag;
        ze_kernel_handle_t zk =
            ctx.kernel_registry()
                .get_or_load<ReduceStridedCoalescedKernel<T, OpKind>>(ctx, key, 5)
                .ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(in), &in), "red_str arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(out), &out), "red_str arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(outer), &outer), "red_str arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(reduce_len), &reduce_len), "red_str arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(inner), &inner), "red_str arg4");
        ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "setGroupSize(red_str)");
        ze_group_count_t d{static_cast<uint32_t>((total_out + kWG - 1) / kWG), 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(red_str)");
        return key;
    }

    const bool can_v2 = std::is_same_v<T, bf16> && ((inner & 1) == 0) &&
                        (((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(out)) & 3u) == 0u);
    if (can_v2) {
        const int inner_v = inner >> 1;
        const uint32_t inner_tiles = static_cast<uint32_t>((inner_v + 15) >> 4);
        const uint32_t wgs = static_cast<uint32_t>(outer) * inner_tiles;
        if (wgs <= 512u && reduce_len >= 128) {
            constexpr uint32_t kWG256 = 256;
            const std::string key = std::string("reduce_tiled_v2s16_") + dt_tag + "_" + op_tag;
            ze_kernel_handle_t zk =
                ctx.kernel_registry()
                    .get_or_load<ReduceStridedTiledContigKernel<T, OpKind, 2, 16>>(ctx, key, 5)
                    .ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(in), &in), "red_tv2s16 arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(out), &out), "red_tv2s16 arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(outer), &outer), "red_tv2s16 arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(reduce_len), &reduce_len), "red_tv2s16 arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(inner_v), &inner_v), "red_tv2s16 arg4");
            ze_check(zeKernelSetGroupSize(zk, kWG256, 1, 1), "setGroupSize(red_tv2s16)");
            ze_group_count_t d{wgs, 1, 1};
            ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                     "append(red_tv2s16)");
            return key;
        }
        const std::string key = std::string("reduce_tiled_v2s8_") + dt_tag + "_" + op_tag;
        ze_kernel_handle_t zk =
            ctx.kernel_registry()
                .get_or_load<ReduceStridedTiledContigKernel<T, OpKind, 2, 8>>(ctx, key, 5)
                .ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(in), &in), "red_tv2s8 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(out), &out), "red_tv2s8 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(outer), &outer), "red_tv2s8 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(reduce_len), &reduce_len), "red_tv2s8 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(inner_v), &inner_v), "red_tv2s8 arg4");
        ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "setGroupSize(red_tv2s8)");
        ze_group_count_t d{wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(red_tv2s8)");
        return key;
    }

    const uint32_t inner_tiles = static_cast<uint32_t>((inner + 15) >> 4);
    const uint32_t wgs = static_cast<uint32_t>(outer) * inner_tiles;
    if (wgs <= 512u && reduce_len >= 128) {
        constexpr uint32_t kWG256 = 256;
        const std::string key = std::string("reduce_tiled_s16_") + dt_tag + "_" + op_tag;
        ze_kernel_handle_t zk =
            ctx.kernel_registry()
                .get_or_load<ReduceStridedTiledContigKernel<T, OpKind, 1, 16>>(ctx, key, 5)
                .ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(in), &in), "red_ts16 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(out), &out), "red_ts16 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(outer), &outer), "red_ts16 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(reduce_len), &reduce_len), "red_ts16 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(inner), &inner), "red_ts16 arg4");
        ze_check(zeKernelSetGroupSize(zk, kWG256, 1, 1), "setGroupSize(red_ts16)");
        ze_group_count_t d{wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(red_ts16)");
        return key;
    }

    const std::string key = std::string("reduce_tiled_s8_") + dt_tag + "_" + op_tag;
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<ReduceStridedTiledContigKernel<T, OpKind, 1, 8>>(ctx, key, 5)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(in), &in), "red_ts8 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(out), &out), "red_ts8 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(outer), &outer), "red_ts8 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(reduce_len), &reduce_len), "red_ts8 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(inner), &inner), "red_ts8 arg4");
    ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "setGroupSize(red_ts8)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(red_ts8)");
    return key;
}

// Batched 2D Transpose dispatchers (by byte width 4/2/1)
template <typename ElemT, int Tile, int Pad>
void launch_batched_transpose_eager(Context& ctx, const void* in, void* out,
                                    int batch, int M, int N) {
    constexpr int kWG = 128;
    const size_t tiles = static_cast<size_t>(batch) *
                         static_cast<size_t>((M + Tile - 1) / Tile) *
                         static_cast<size_t>((N + Tile - 1) / Tile);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(tiles * kWG), sycl::range<1>(kWG)),
        BatchedTranspose2DKernel<ElemT, Tile, Pad>{
            static_cast<const ElemT*>(in), static_cast<ElemT*>(out), batch, M, N});
}

template <typename ElemT, int Tile, int Pad>
std::string append_batched_transpose_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const void* in, void* out,
                                        int batch, int M, int N, const char* key) {
    constexpr uint32_t kWG = 128;
    const auto* ip = static_cast<const ElemT*>(in);
    auto* op = static_cast<ElemT*>(out);
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<BatchedTranspose2DKernel<ElemT, Tile, Pad>>(ctx, key, 5)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ip), &ip), "tr2d arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "tr2d arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(batch), &batch), "tr2d arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(M), &M), "tr2d arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "tr2d arg4");
    ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "setGroupSize(tr2d)");
    const uint32_t tiles = static_cast<uint32_t>(
        static_cast<size_t>(batch) *
        static_cast<size_t>((M + Tile - 1) / Tile) *
        static_cast<size_t>((N + Tile - 1) / Tile));
    ze_group_count_t d{tiles, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(tr2d)");
    return key;
}

void dispatch_batched_transpose_eager(Context& ctx, const void* in, void* out,
                                      size_t elem_bytes, int batch, int M, int N) {
    if (elem_bytes == 4) {
        launch_batched_transpose_eager<uint32_t, 32, 33>(ctx, in, out, batch, M, N);
    } else if (elem_bytes == 2) {
        const uintptr_t ptr_or = reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(out);
        if ((M & 1) == 0 && (N & 1) == 0 && (ptr_or & 3u) == 0u) {
            constexpr int kWG = 128;
            const int M2 = M >> 1;
            const int N2 = N >> 1;
            const size_t tiles = static_cast<size_t>(batch) *
                                 static_cast<size_t>((M2 + 31) >> 5) *
                                 static_cast<size_t>((N2 + 31) >> 5);
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(tiles * kWG), sycl::range<1>(kWG)),
                BatchedTranspose2DB2VecKernel{
                    static_cast<const uint32_t*>(in), static_cast<uint32_t*>(out), batch, M2, N2});
        } else {
            launch_batched_transpose_eager<uint16_t, 32, 34>(ctx, in, out, batch, M, N);
        }
    } else if (elem_bytes == 1) {
        launch_batched_transpose_eager<uint8_t, 64, 65>(ctx, in, out, batch, M, N);
    } else {
        throw AurexException("transpose: unsupported element byte width");
    }
}

std::string dispatch_batched_transpose_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                          const void* in, void* out,
                                          size_t elem_bytes, int batch, int M, int N) {
    if (elem_bytes == 4) {
        return append_batched_transpose_l0<uint32_t, 32, 33>(
            ctx, cmd_list, in, out, batch, M, N, "transpose2d_b4");
    }
    if (elem_bytes == 2) {
        const uintptr_t ptr_or = reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(out);
        if ((M & 1) == 0 && (N & 1) == 0 && (ptr_or & 3u) == 0u) {
            constexpr uint32_t kWG = 128;
            const auto* ip = static_cast<const uint32_t*>(in);
            auto* op = static_cast<uint32_t*>(out);
            const int M2 = M >> 1;
            const int N2 = N >> 1;
            const char* key = "transpose2d_b2_vec";
            ze_kernel_handle_t zk =
                ctx.kernel_registry().get_or_load<BatchedTranspose2DB2VecKernel>(ctx, key, 5).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ip), &ip), "tr2d_b2v arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "tr2d_b2v arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(batch), &batch), "tr2d_b2v arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(M2), &M2), "tr2d_b2v arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N2), &N2), "tr2d_b2v arg4");
            ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "setGroupSize(tr2d_b2v)");
            const uint32_t tiles = static_cast<uint32_t>(
                static_cast<size_t>(batch) *
                static_cast<size_t>((M2 + 31) >> 5) *
                static_cast<size_t>((N2 + 31) >> 5));
            ze_group_count_t d{tiles, 1, 1};
            ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                     "append(tr2d_b2v)");
            return key;
        }
        return append_batched_transpose_l0<uint16_t, 32, 34>(
            ctx, cmd_list, in, out, batch, M, N, "transpose2d_b2");
    }
    if (elem_bytes == 1) {
        return append_batched_transpose_l0<uint8_t, 64, 65>(
            ctx, cmd_list, in, out, batch, M, N, "transpose2d_b1");
    }
    throw AurexException("transpose_l0: unsupported element byte width");
}

// Copy linear dispatchers (by 16B/4B/2B/1B)
template <typename CopyT>
void launch_copy_linear_eager(Context& ctx, const void* in, void* out, int64_t count) {
    constexpr int kWG = 128;
    const size_t wgs = static_cast<size_t>((count + kWG - 1) / kWG);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * kWG), sycl::range<1>(kWG)),
        CopyLinearKernel<CopyT>{static_cast<const CopyT*>(in), static_cast<CopyT*>(out), count});
}

template <typename CopyT>
std::string append_copy_linear_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const void* in, void* out, int64_t count, const char* key) {
    constexpr uint32_t kWG = 128;
    const auto* ip = static_cast<const CopyT*>(in);
    auto* op = static_cast<CopyT*>(out);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<CopyLinearKernel<CopyT>>(ctx, key, 3).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ip), &ip), "copy arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "copy arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(count), &count), "copy arg2");
    ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "setGroupSize(copy)");
    ze_group_count_t d{static_cast<uint32_t>((count + kWG - 1) / kWG), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(copy)");
    return key;
}

void dispatch_copy_bytes_eager(Context& ctx, const void* in, void* out, size_t nbytes) {
    if ((nbytes & 15u) == 0u) {
        launch_copy_linear_eager<Vec16B>(ctx, in, out, static_cast<int64_t>(nbytes >> 4));
    } else if ((nbytes & 3u) == 0u) {
        launch_copy_linear_eager<uint32_t>(ctx, in, out, static_cast<int64_t>(nbytes >> 2));
    } else if ((nbytes & 1u) == 0u) {
        launch_copy_linear_eager<uint16_t>(ctx, in, out, static_cast<int64_t>(nbytes >> 1));
    } else {
        launch_copy_linear_eager<uint8_t>(ctx, in, out, static_cast<int64_t>(nbytes));
    }
}

std::string dispatch_copy_bytes_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const void* in, void* out, size_t nbytes) {
    if ((nbytes & 15u) == 0u) {
        return append_copy_linear_l0<Vec16B>(
            ctx, cmd_list, in, out, static_cast<int64_t>(nbytes >> 4), "copy_v16");
    }
    if ((nbytes & 3u) == 0u) {
        return append_copy_linear_l0<uint32_t>(
            ctx, cmd_list, in, out, static_cast<int64_t>(nbytes >> 2), "copy_b4");
    }
    if ((nbytes & 1u) == 0u) {
        return append_copy_linear_l0<uint16_t>(
            ctx, cmd_list, in, out, static_cast<int64_t>(nbytes >> 1), "copy_b2");
    }
    return append_copy_linear_l0<uint8_t>(
        ctx, cmd_list, in, out, static_cast<int64_t>(nbytes), "copy_b1");
}

// SwapMiddle4D dispatchers
template <typename CopyT>
void launch_swap_middle_eager(Context& ctx, const void* in, void* out,
                              int B, int D1, int D2, int inner) {
    constexpr int kWG = 128;
    const size_t total = static_cast<size_t>(B) * D1 * D2 * inner;
    const size_t wgs = (total + kWG - 1) / kWG;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * kWG), sycl::range<1>(kWG)),
        SwapMiddle4DKernel<CopyT>{
            static_cast<const CopyT*>(in), static_cast<CopyT*>(out), B, D1, D2, inner});
}

template <typename CopyT>
std::string append_swap_middle_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const void* in, void* out,
                                  int B, int D1, int D2, int inner, const char* key) {
    constexpr uint32_t kWG = 128;
    const auto* ip = static_cast<const CopyT*>(in);
    auto* op = static_cast<CopyT*>(out);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<SwapMiddle4DKernel<CopyT>>(ctx, key, 6).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ip), &ip), "swapm arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "swapm arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(B), &B), "swapm arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(D1), &D1), "swapm arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(D2), &D2), "swapm arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(inner), &inner), "swapm arg5");
    ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "setGroupSize(swapm)");
    const size_t total = static_cast<size_t>(B) * D1 * D2 * inner;
    ze_group_count_t d{static_cast<uint32_t>((total + kWG - 1) / kWG), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(swapm)");
    return key;
}

// General 4D Permute dispatchers
template <typename ElemT>
void launch_permute4d_eager(Context& ctx, const void* in, void* out,
                            int out_d1, int out_d2, int out_d3,
                            int64_t in_s0, int64_t in_s1, int64_t in_s2, int64_t in_s3,
                            int64_t total) {
    constexpr int kWG = 128;
    const size_t wgs = static_cast<size_t>((total + kWG - 1) / kWG);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * kWG), sycl::range<1>(kWG)),
        Permute4DKernel<ElemT>{static_cast<const ElemT*>(in), static_cast<ElemT*>(out),
                               out_d1, out_d2, out_d3, in_s0, in_s1, in_s2, in_s3, total});
}

template <typename ElemT>
std::string append_permute4d_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const void* in, void* out,
                                int out_d1, int out_d2, int out_d3,
                                int64_t in_s0, int64_t in_s1, int64_t in_s2, int64_t in_s3,
                                int64_t total, const char* key) {
    constexpr uint32_t kWG = 128;
    const auto* ip = static_cast<const ElemT*>(in);
    auto* op = static_cast<ElemT*>(out);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<Permute4DKernel<ElemT>>(ctx, key, 10).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ip), &ip), "perm4d arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "perm4d arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(out_d1), &out_d1), "perm4d arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(out_d2), &out_d2), "perm4d arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(out_d3), &out_d3), "perm4d arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(in_s0), &in_s0), "perm4d arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(in_s1), &in_s1), "perm4d arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(in_s2), &in_s2), "perm4d arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(in_s3), &in_s3), "perm4d arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(total), &total), "perm4d arg9");
    ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "setGroupSize(perm4d)");
    ze_group_count_t d{static_cast<uint32_t>((total + kWG - 1) / kWG), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(perm4d)");
    return key;
}

struct PermutePlan {
    enum class Kind { Identity, Batched2D, SwapMiddle4D, General4D } kind = Kind::General4D;
    int batch = 1;
    int d1 = 1;
    int d2 = 1;
    int d3 = 1;
    std::array<int64_t, 4> in_s{0, 0, 0, 0};
    int64_t total = 0;
};

PermutePlan analyze_permute(const TensorView& in, const TensorView& out,
                            const std::vector<int>& perm) {
    if (!in.valid() || !out.valid() || !is_supported_tensor_dtype(in.dtype) ||
        in.dtype != out.dtype || in.ndim < 2 || in.ndim > 4 || out.ndim != in.ndim ||
        static_cast<int>(perm.size()) != in.ndim) {
        throw AurexException("permute: invalid tensors, dtype, or perm size");
    }
    bool seen[4] = {false, false, false, false};
    bool is_identity = true;
    for (int i = 0; i < in.ndim; ++i) {
        const int p = perm[i];
        if (p < 0 || p >= in.ndim || seen[p]) {
            throw AurexException("permute: invalid permutation");
        }
        seen[p] = true;
        if (out.shape[i] != in.shape[p]) {
            throw AurexException("permute: output shape does not match permuted input shape");
        }
        if (p != i) is_identity = false;
    }

    PermutePlan plan;
    plan.total = in.numel();
    if (is_identity) {
        plan.kind = PermutePlan::Kind::Identity;
        return plan;
    }

    // 2D transpose [1, 0]
    if (in.ndim == 2 && perm[0] == 1 && perm[1] == 0) {
        plan.kind = PermutePlan::Kind::Batched2D;
        plan.batch = 1;
        plan.d1 = static_cast<int>(in.shape[0]);
        plan.d2 = static_cast<int>(in.shape[1]);
        return plan;
    }
    // 3D fast paths:
    if (in.ndim == 3) {
        if (perm[0] == 0 && perm[1] == 2 && perm[2] == 1) {
            plan.kind = PermutePlan::Kind::Batched2D;
            plan.batch = static_cast<int>(in.shape[0]);
            plan.d1 = static_cast<int>(in.shape[1]);
            plan.d2 = static_cast<int>(in.shape[2]);
            return plan;
        }
        if (perm[0] == 1 && perm[1] == 2 && perm[2] == 0) {
            plan.kind = PermutePlan::Kind::Batched2D;
            plan.batch = 1;
            plan.d1 = static_cast<int>(in.shape[0]);
            plan.d2 = static_cast<int>(in.shape[1] * in.shape[2]);
            return plan;
        }
        if (perm[0] == 2 && perm[1] == 0 && perm[2] == 1) {
            plan.kind = PermutePlan::Kind::Batched2D;
            plan.batch = 1;
            plan.d1 = static_cast<int>(in.shape[0] * in.shape[1]);
            plan.d2 = static_cast<int>(in.shape[2]);
            return plan;
        }
        if (perm[0] == 1 && perm[1] == 0 && perm[2] == 2) {
            plan.kind = PermutePlan::Kind::SwapMiddle4D;
            plan.batch = 1;
            plan.d1 = static_cast<int>(in.shape[0]);
            plan.d2 = static_cast<int>(in.shape[1]);
            plan.d3 = static_cast<int>(in.shape[2]);
            return plan;
        }
    }
    // 4D fast paths:
    if (in.ndim == 4) {
        // NCHW -> NHWC: [0, 2, 3, 1] -> batched [N, C, H*W] -> [N, H*W, C]
        if (perm[0] == 0 && perm[1] == 2 && perm[2] == 3 && perm[3] == 1) {
            plan.kind = PermutePlan::Kind::Batched2D;
            plan.batch = static_cast<int>(in.shape[0]);
            plan.d1 = static_cast<int>(in.shape[1]);
            plan.d2 = static_cast<int>(in.shape[2] * in.shape[3]);
            return plan;
        }
        // NHWC -> NCHW: [0, 3, 1, 2] -> batched [N, H*W, C] -> [N, C, H*W]
        if (perm[0] == 0 && perm[1] == 3 && perm[2] == 1 && perm[3] == 2) {
            plan.kind = PermutePlan::Kind::Batched2D;
            plan.batch = static_cast<int>(in.shape[0]);
            plan.d1 = static_cast<int>(in.shape[1] * in.shape[2]);
            plan.d2 = static_cast<int>(in.shape[3]);
            return plan;
        }
        // [0, 1, 3, 2]: batched [N*C, H, W] -> [N*C, W, H]
        if (perm[0] == 0 && perm[1] == 1 && perm[2] == 3 && perm[3] == 2) {
            plan.kind = PermutePlan::Kind::Batched2D;
            plan.batch = static_cast<int>(in.shape[0] * in.shape[1]);
            plan.d1 = static_cast<int>(in.shape[2]);
            plan.d2 = static_cast<int>(in.shape[3]);
            return plan;
        }
        // BSHD <-> BHSD: [0, 2, 1, 3]
        if (perm[0] == 0 && perm[1] == 2 && perm[2] == 1 && perm[3] == 3) {
            plan.kind = PermutePlan::Kind::SwapMiddle4D;
            plan.batch = static_cast<int>(in.shape[0]);
            plan.d1 = static_cast<int>(in.shape[1]);
            plan.d2 = static_cast<int>(in.shape[2]);
            plan.d3 = static_cast<int>(in.shape[3]);
            return plan;
        }
        // [1, 0, 2, 3]
        if (perm[0] == 1 && perm[1] == 0 && perm[2] == 2 && perm[3] == 3) {
            plan.kind = PermutePlan::Kind::SwapMiddle4D;
            plan.batch = 1;
            plan.d1 = static_cast<int>(in.shape[0]);
            plan.d2 = static_cast<int>(in.shape[1]);
            plan.d3 = static_cast<int>(in.shape[2] * in.shape[3]);
            return plan;
        }
    }

    // General 4D canonicalization (pad leading 1s to 4D)
    plan.kind = PermutePlan::Kind::General4D;
    const int pad = 4 - in.ndim;
    std::array<int64_t, 4> in_shape{1, 1, 1, 1};
    std::array<int64_t, 4> out_shape{1, 1, 1, 1};
    std::array<int, 4> p4{0, 1, 2, 3};
    for (int i = 0; i < in.ndim; ++i) {
        in_shape[pad + i] = in.shape[i];
        out_shape[pad + i] = out.shape[i];
        p4[pad + i] = pad + perm[i];
    }
    std::array<int64_t, 4> raw_in_strides;
    raw_in_strides[3] = 1;
    raw_in_strides[2] = in_shape[3];
    raw_in_strides[1] = raw_in_strides[2] * in_shape[2];
    raw_in_strides[0] = raw_in_strides[1] * in_shape[1];
    for (int i = 0; i < 4; ++i) {
        plan.in_s[i] = raw_in_strides[p4[i]];
    }
    plan.d1 = static_cast<int>(out_shape[1]);
    plan.d2 = static_cast<int>(out_shape[2]);
    plan.d3 = static_cast<int>(out_shape[3]);
    return plan;
}

// Cast pair dispatchers
template <typename SrcT, typename DstT>
void launch_cast_pair_eager(Context& ctx, const void* in, void* out, int64_t total) {
    constexpr int kWG = 128;
    const int64_t nvec = total >> 3;
    const size_t wgs = std::max<size_t>(1, static_cast<size_t>((nvec + kWG - 1) / kWG));
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * kWG), sycl::range<1>(kWG)),
        CastVec8Kernel<SrcT, DstT>{
            static_cast<const SrcT*>(in), static_cast<DstT*>(out), total});
}

template <typename SrcT, typename DstT>
std::string append_cast_pair_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const void* in, void* out, int64_t total,
                                const char* key) {
    constexpr uint32_t kWG = 128;
    const auto* ip = static_cast<const SrcT*>(in);
    auto* op = static_cast<DstT*>(out);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<CastVec8Kernel<SrcT, DstT>>(ctx, key, 3).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ip), &ip), "cast arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "cast arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(total), &total), "cast arg2");
    ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "setGroupSize(cast)");
    const int64_t nvec = total >> 3;
    const uint32_t wgs = std::max<uint32_t>(1u, static_cast<uint32_t>((nvec + kWG - 1) / kWG));
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(cast)");
    return key;
}

template <typename SrcT>
void dispatch_cast_src_eager(Context& ctx, const void* in, void* out,
                             DType dst_dt, int64_t total) {
    switch (dst_dt) {
        case DType::F32:  launch_cast_pair_eager<SrcT, float>(ctx, in, out, total); return;
        case DType::BF16: launch_cast_pair_eager<SrcT, bf16>(ctx, in, out, total); return;
        case DType::F16:  launch_cast_pair_eager<SrcT, f16>(ctx, in, out, total); return;
        case DType::I8:   launch_cast_pair_eager<SrcT, int8_t>(ctx, in, out, total); return;
        case DType::U8:   launch_cast_pair_eager<SrcT, uint8_t>(ctx, in, out, total); return;
        default: throw AurexException("cast_tensor: unsupported dst dtype");
    }
}

template <typename SrcT>
std::string dispatch_cast_src_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const void* in, void* out, DType dst_dt,
                                 int64_t total, const char* src_name) {
    switch (dst_dt) {
        case DType::F32: {
            const std::string k = std::string("cast_") + src_name + "_f32";
            return append_cast_pair_l0<SrcT, float>(ctx, cmd_list, in, out, total, k.c_str());
        }
        case DType::BF16: {
            const std::string k = std::string("cast_") + src_name + "_bf16";
            return append_cast_pair_l0<SrcT, bf16>(ctx, cmd_list, in, out, total, k.c_str());
        }
        case DType::F16: {
            const std::string k = std::string("cast_") + src_name + "_f16";
            return append_cast_pair_l0<SrcT, f16>(ctx, cmd_list, in, out, total, k.c_str());
        }
        case DType::I8: {
            const std::string k = std::string("cast_") + src_name + "_i8";
            return append_cast_pair_l0<SrcT, int8_t>(ctx, cmd_list, in, out, total, k.c_str());
        }
        case DType::U8: {
            const std::string k = std::string("cast_") + src_name + "_u8";
            return append_cast_pair_l0<SrcT, uint8_t>(ctx, cmd_list, in, out, total, k.c_str());
        }
        default: throw AurexException("append_cast_tensor_l0: unsupported dst dtype");
    }
}

// Concat helpers
struct ConcatMeta {
    int64_t outer = 1;
    int64_t out_row_bytes = 0;
    std::vector<int64_t> row_bytes;
    size_t gran = 1; // 16, 4, 2, or 1
};

ConcatMeta validate_concat(const std::vector<TensorView>& inputs,
                           const TensorView& out, int axis) {
    if (inputs.empty() || !out.valid() || !is_supported_tensor_dtype(out.dtype) ||
        out.ndim < 1 || out.ndim > 4) {
        throw AurexException("concat: invalid inputs or out tensor");
    }
    const int ax = normalize_axis(axis, out.ndim, "concat");
    const size_t elem_bytes = dtype_size(out.dtype);
    int64_t outer = 1;
    int64_t inner = 1;
    for (int i = 0; i < ax; ++i) outer *= out.shape[i];
    for (int i = ax + 1; i < out.ndim; ++i) inner *= out.shape[i];
    const int64_t inner_bytes = inner * static_cast<int64_t>(elem_bytes);

    ConcatMeta meta;
    meta.outer = outer;
    meta.row_bytes.reserve(inputs.size());
    int64_t sum_ax = 0;
    uint64_t align_or = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(out.data));
    for (const auto& t : inputs) {
        if (!t.valid() || t.dtype != out.dtype || t.ndim != out.ndim) {
            throw AurexException("concat: input tensor invalid or dtype/ndim mismatch");
        }
        for (int i = 0; i < out.ndim; ++i) {
            if (i != ax && t.shape[i] != out.shape[i]) {
                throw AurexException("concat: non-axis dimension mismatch");
            }
        }
        sum_ax += t.shape[ax];
        const int64_t rb = t.shape[ax] * inner_bytes;
        meta.row_bytes.push_back(rb);
        align_or |= static_cast<uint64_t>(rb);
        align_or |= static_cast<uint64_t>(reinterpret_cast<uintptr_t>(t.data));
    }
    if (sum_ax != out.shape[ax]) {
        throw AurexException("concat: sum of input axis dims != out axis dim");
    }
    meta.out_row_bytes = sum_ax * inner_bytes;
    align_or |= static_cast<uint64_t>(meta.out_row_bytes);
    if ((align_or & 15u) == 0u) meta.gran = 16;
    else if ((align_or & 3u) == 0u) meta.gran = 4;
    else if ((align_or & 1u) == 0u) meta.gran = 2;
    else meta.gran = 1;
    return meta;
}

template <typename CopyT>
void launch_concat_typed_eager(Context& ctx, const std::vector<TensorView>& inputs,
                               const TensorView& out, const ConcatMeta& meta) {
    constexpr int kWG = 128;
    const int64_t g = static_cast<int64_t>(sizeof(CopyT));
    const int64_t outer = meta.outer;
    const int64_t out_row = meta.out_row_bytes / g;
    auto* op = static_cast<CopyT*>(out.data);

    if (inputs.size() == 2) {
        const int64_t l0 = meta.row_bytes[0] / g;
        const int64_t l1 = meta.row_bytes[1] / g;
        const size_t total = static_cast<size_t>(outer * out_row);
        const size_t wgs = (total + kWG - 1) / kWG;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(wgs * kWG), sycl::range<1>(kWG)),
            Concat2Kernel<CopyT>{static_cast<const CopyT*>(inputs[0].data),
                                 static_cast<const CopyT*>(inputs[1].data),
                                 op, outer, l0, l1});
        return;
    }
    if (inputs.size() == 3) {
        const int64_t l0 = meta.row_bytes[0] / g;
        const int64_t l1 = meta.row_bytes[1] / g;
        const int64_t l2 = meta.row_bytes[2] / g;
        const size_t total = static_cast<size_t>(outer * out_row);
        const size_t wgs = (total + kWG - 1) / kWG;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(wgs * kWG), sycl::range<1>(kWG)),
            Concat3Kernel<CopyT>{static_cast<const CopyT*>(inputs[0].data),
                                 static_cast<const CopyT*>(inputs[1].data),
                                 static_cast<const CopyT*>(inputs[2].data),
                                 op, outer, l0, l1, l2});
        return;
    }
    if (inputs.size() == 4) {
        const int64_t l0 = meta.row_bytes[0] / g;
        const int64_t l1 = meta.row_bytes[1] / g;
        const int64_t l2 = meta.row_bytes[2] / g;
        const int64_t l3 = meta.row_bytes[3] / g;
        const size_t total = static_cast<size_t>(outer * out_row);
        const size_t wgs = (total + kWG - 1) / kWG;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(wgs * kWG), sycl::range<1>(kWG)),
            Concat4Kernel<CopyT>{static_cast<const CopyT*>(inputs[0].data),
                                 static_cast<const CopyT*>(inputs[1].data),
                                 static_cast<const CopyT*>(inputs[2].data),
                                 static_cast<const CopyT*>(inputs[3].data),
                                 op, outer, l0, l1, l2, l3});
        return;
    }
    int64_t col_off = 0;
    for (size_t k = 0; k < inputs.size(); ++k) {
        const int64_t sl = meta.row_bytes[k] / g;
        const size_t total = static_cast<size_t>(outer * sl);
        const size_t wgs = (total + kWG - 1) / kWG;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(wgs * kWG), sycl::range<1>(kWG)),
            ConcatSliceKernel<CopyT>{static_cast<const CopyT*>(inputs[k].data),
                                     op, outer, sl, out_row, col_off});
        col_off += sl;
    }
}

template <typename CopyT>
std::string append_concat_typed_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const std::vector<TensorView>& inputs,
                                   const TensorView& out, const ConcatMeta& meta,
                                   const char* gran_tag) {
    constexpr uint32_t kWG = 128;
    const int64_t g = static_cast<int64_t>(sizeof(CopyT));
    const int64_t outer = meta.outer;
    const int64_t out_row = meta.out_row_bytes / g;
    auto* op = static_cast<CopyT*>(out.data);

    if (inputs.size() == 2) {
        const std::string key = std::string("concat2_") + gran_tag;
        const auto* i0 = static_cast<const CopyT*>(inputs[0].data);
        const auto* i1 = static_cast<const CopyT*>(inputs[1].data);
        const int64_t l0 = meta.row_bytes[0] / g;
        const int64_t l1 = meta.row_bytes[1] / g;
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<Concat2Kernel<CopyT>>(ctx, key, 6).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(i0), &i0), "cat2 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(i1), &i1), "cat2 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "cat2 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(outer), &outer), "cat2 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(l0), &l0), "cat2 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(l1), &l1), "cat2 arg5");
        ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "setGroupSize(cat2)");
        const size_t total = static_cast<size_t>(outer * out_row);
        ze_group_count_t d{static_cast<uint32_t>((total + kWG - 1) / kWG), 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(cat2)");
        return key;
    }
    if (inputs.size() == 3) {
        const std::string key = std::string("concat3_") + gran_tag;
        const auto* i0 = static_cast<const CopyT*>(inputs[0].data);
        const auto* i1 = static_cast<const CopyT*>(inputs[1].data);
        const auto* i2 = static_cast<const CopyT*>(inputs[2].data);
        const int64_t l0 = meta.row_bytes[0] / g;
        const int64_t l1 = meta.row_bytes[1] / g;
        const int64_t l2 = meta.row_bytes[2] / g;
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<Concat3Kernel<CopyT>>(ctx, key, 8).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(i0), &i0), "cat3 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(i1), &i1), "cat3 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(i2), &i2), "cat3 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "cat3 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(outer), &outer), "cat3 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(l0), &l0), "cat3 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(l1), &l1), "cat3 arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(l2), &l2), "cat3 arg7");
        ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "setGroupSize(cat3)");
        const size_t total = static_cast<size_t>(outer * out_row);
        ze_group_count_t d{static_cast<uint32_t>((total + kWG - 1) / kWG), 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(cat3)");
        return key;
    }
    if (inputs.size() == 4) {
        const std::string key = std::string("concat4_") + gran_tag;
        const auto* i0 = static_cast<const CopyT*>(inputs[0].data);
        const auto* i1 = static_cast<const CopyT*>(inputs[1].data);
        const auto* i2 = static_cast<const CopyT*>(inputs[2].data);
        const auto* i3 = static_cast<const CopyT*>(inputs[3].data);
        const int64_t l0 = meta.row_bytes[0] / g;
        const int64_t l1 = meta.row_bytes[1] / g;
        const int64_t l2 = meta.row_bytes[2] / g;
        const int64_t l3 = meta.row_bytes[3] / g;
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<Concat4Kernel<CopyT>>(ctx, key, 10).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(i0), &i0), "cat4 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(i1), &i1), "cat4 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(i2), &i2), "cat4 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(i3), &i3), "cat4 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(op), &op), "cat4 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(outer), &outer), "cat4 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(l0), &l0), "cat4 arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(l1), &l1), "cat4 arg7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(l2), &l2), "cat4 arg8");
        ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(l3), &l3), "cat4 arg9");
        ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "setGroupSize(cat4)");
        const size_t total = static_cast<size_t>(outer * out_row);
        ze_group_count_t d{static_cast<uint32_t>((total + kWG - 1) / kWG), 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(cat4)");
        return key;
    }

    const std::string key = std::string("concat_slice_") + gran_tag;
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<ConcatSliceKernel<CopyT>>(ctx, key, 6).ze_kernel;
    ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "setGroupSize(cat_slice)");
    int64_t col_off = 0;
    for (size_t k = 0; k < inputs.size(); ++k) {
        const auto* ik = static_cast<const CopyT*>(inputs[k].data);
        const int64_t sl = meta.row_bytes[k] / g;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ik), &ik), "catsl arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "catsl arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(outer), &outer), "catsl arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(sl), &sl), "catsl arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(out_row), &out_row), "catsl arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(col_off), &col_off), "catsl arg5");
        const size_t total = static_cast<size_t>(outer * sl);
        ze_group_count_t d{static_cast<uint32_t>((total + kWG - 1) / kWG), 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(catsl)");
        col_off += sl;
    }
    return key;
}

} // namespace

// =========================================================================
// Eager Public API Implementations
// =========================================================================

void layernorm_bf16(Context& ctx, const TensorView& x,
                    const TensorView* weight, const TensorView* bias,
                    const TensorView& out, float eps) {
    int rows = 0, cols = 0;
    uint32_t flags = 0;
    validate_layernorm(x, weight, bias, out, DType::BF16, "layernorm_bf16", rows, cols, flags);
    const bf16* wp = (flags & 1u) ? weight->ptr<bf16>() : nullptr;
    const bf16* bp = (flags & 2u) ? bias->ptr<bf16>() : nullptr;
    if (cols <= 1024) {
        constexpr int kWG = 64;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWG), sycl::range<1>(kWG)),
            LayerNormBf16Kernel<64>{x.ptr<bf16>(), wp, bp, out.ptr<bf16>(), cols, eps, flags});
    } else {
        constexpr int kWG = 128;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWG), sycl::range<1>(kWG)),
            LayerNormBf16Kernel<128>{x.ptr<bf16>(), wp, bp, out.ptr<bf16>(), cols, eps, flags});
    }
}

void layernorm_f32(Context& ctx, const TensorView& x,
                   const TensorView* weight, const TensorView* bias,
                   const TensorView& out, float eps) {
    int rows = 0, cols = 0;
    uint32_t flags = 0;
    validate_layernorm(x, weight, bias, out, DType::F32, "layernorm_f32", rows, cols, flags);
    const float* wp = (flags & 1u) ? weight->ptr<float>() : nullptr;
    const float* bp = (flags & 2u) ? bias->ptr<float>() : nullptr;
    if (cols <= 512) {
        constexpr int kWG = 64;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWG), sycl::range<1>(kWG)),
            LayerNormF32Kernel<64>{x.ptr<float>(), wp, bp, out.ptr<float>(), cols, eps, flags});
    } else {
        constexpr int kWG = 128;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWG), sycl::range<1>(kWG)),
            LayerNormF32Kernel<128>{x.ptr<float>(), wp, bp, out.ptr<float>(), cols, eps, flags});
    }
}

void groupnorm_bf16(Context& ctx, const TensorView& x, int num_groups,
                    const TensorView* weight, const TensorView* bias,
                    const TensorView& out, float eps) {
    int N = 0, C = 0, spatial = 0;
    uint32_t flags = 0;
    validate_groupnorm(x, num_groups, weight, bias, out, DType::BF16, "groupnorm_bf16",
                       N, C, spatial, flags);
    const bf16* wp = (flags & 1u) ? weight->ptr<bf16>() : nullptr;
    const bf16* bp = (flags & 2u) ? bias->ptr<bf16>() : nullptr;
    constexpr int kWG = 128;
    const size_t wgs = static_cast<size_t>(N) * num_groups;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * kWG), sycl::range<1>(kWG)),
        GroupNormBf16Kernel{x.ptr<bf16>(), wp, bp, out.ptr<bf16>(),
                            num_groups, C / num_groups, spatial, eps, flags});
}

void groupnorm_f32(Context& ctx, const TensorView& x, int num_groups,
                   const TensorView* weight, const TensorView* bias,
                   const TensorView& out, float eps) {
    int N = 0, C = 0, spatial = 0;
    uint32_t flags = 0;
    validate_groupnorm(x, num_groups, weight, bias, out, DType::F32, "groupnorm_f32",
                       N, C, spatial, flags);
    const float* wp = (flags & 1u) ? weight->ptr<float>() : nullptr;
    const float* bp = (flags & 2u) ? bias->ptr<float>() : nullptr;
    constexpr int kWG = 128;
    const size_t wgs = static_cast<size_t>(N) * num_groups;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * kWG), sycl::range<1>(kWG)),
        GroupNormF32Kernel{x.ptr<float>(), wp, bp, out.ptr<float>(),
                           num_groups, C / num_groups, spatial, eps, flags});
}

void softmax_bf16(Context& ctx, const TensorView& x, const TensorView& out) {
    if (!x.valid() || !out.valid() || x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw AurexException("softmax_bf16: invalid BF16 tensors");
    }
    check_same_shape(x, out, "softmax_bf16");
    const int cols = static_cast<int>(x.shape[x.ndim - 1]);
    const int rows = static_cast<int>(x.numel() / cols);
    constexpr int kWG = 128;

    if (cols <= 128) {
        const size_t wgs = static_cast<size_t>((rows + 7) / 8);
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(wgs * kWG), sycl::range<1>(kWG)),
            SoftmaxBf16SmallKernel{x.ptr<bf16>(), out.ptr<bf16>(), rows, cols});
    } else if (cols <= 1024 && (cols & 7) == 0) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWG), sycl::range<1>(kWG)),
            SoftmaxBf16Reg1024Kernel{x.ptr<bf16>(), out.ptr<bf16>(), cols});
    } else {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWG), sycl::range<1>(kWG)),
            SoftmaxBf16OnlineKernel{x.ptr<bf16>(), out.ptr<bf16>(), cols});
    }
}

void reduce_bf16(Context& ctx, const TensorView& in, const TensorView& out,
                 int axis, ReduceOp op) {
    int outer = 0, reduce_len = 0, inner = 0;
    validate_reduce(in, out, axis, DType::BF16, "reduce_bf16", outer, reduce_len, inner);
    switch (op) {
        case ReduceOp::Sum:  launch_reduce_eager<bf16, 0>(ctx, in.ptr<bf16>(), out.ptr<bf16>(), outer, reduce_len, inner); return;
        case ReduceOp::Mean: launch_reduce_eager<bf16, 1>(ctx, in.ptr<bf16>(), out.ptr<bf16>(), outer, reduce_len, inner); return;
        case ReduceOp::Max:  launch_reduce_eager<bf16, 2>(ctx, in.ptr<bf16>(), out.ptr<bf16>(), outer, reduce_len, inner); return;
        case ReduceOp::Min:  launch_reduce_eager<bf16, 3>(ctx, in.ptr<bf16>(), out.ptr<bf16>(), outer, reduce_len, inner); return;
    }
    throw AurexException("reduce_bf16: unknown ReduceOp");
}

void reduce_f32(Context& ctx, const TensorView& in, const TensorView& out,
                int axis, ReduceOp op) {
    int outer = 0, reduce_len = 0, inner = 0;
    validate_reduce(in, out, axis, DType::F32, "reduce_f32", outer, reduce_len, inner);
    switch (op) {
        case ReduceOp::Sum:  launch_reduce_eager<float, 0>(ctx, in.ptr<float>(), out.ptr<float>(), outer, reduce_len, inner); return;
        case ReduceOp::Mean: launch_reduce_eager<float, 1>(ctx, in.ptr<float>(), out.ptr<float>(), outer, reduce_len, inner); return;
        case ReduceOp::Max:  launch_reduce_eager<float, 2>(ctx, in.ptr<float>(), out.ptr<float>(), outer, reduce_len, inner); return;
        case ReduceOp::Min:  launch_reduce_eager<float, 3>(ctx, in.ptr<float>(), out.ptr<float>(), outer, reduce_len, inner); return;
    }
    throw AurexException("reduce_f32: unknown ReduceOp");
}

void transpose_2d(Context& ctx, const TensorView& in, const TensorView& out) {
    if (!in.valid() || !out.valid() || in.ndim != 2 || out.ndim != 2 ||
        !is_supported_tensor_dtype(in.dtype) || in.dtype != out.dtype ||
        out.shape[0] != in.shape[1] || out.shape[1] != in.shape[0]) {
        throw AurexException("transpose_2d: requires valid 2D tensors [M,N] -> [N,M]");
    }
    dispatch_batched_transpose_eager(
        ctx, in.data, out.data, dtype_size(in.dtype), 1,
        static_cast<int>(in.shape[0]), static_cast<int>(in.shape[1]));
}

void permute(Context& ctx, const TensorView& in, const TensorView& out,
             const std::vector<int>& perm) {
    const PermutePlan plan = analyze_permute(in, out, perm);
    const size_t eb = dtype_size(in.dtype);
    switch (plan.kind) {
        case PermutePlan::Kind::Identity:
            dispatch_copy_bytes_eager(ctx, in.data, out.data, in.nbytes());
            return;
        case PermutePlan::Kind::Batched2D:
            dispatch_batched_transpose_eager(ctx, in.data, out.data, eb, plan.batch, plan.d1, plan.d2);
            return;
        case PermutePlan::Kind::SwapMiddle4D: {
            const size_t inner_bytes = static_cast<size_t>(plan.d3) * eb;
            if ((inner_bytes & 15u) == 0u) {
                launch_swap_middle_eager<Vec16B>(
                    ctx, in.data, out.data, plan.batch, plan.d1, plan.d2,
                    static_cast<int>(inner_bytes >> 4));
            } else if (eb == 4) {
                launch_swap_middle_eager<uint32_t>(
                    ctx, in.data, out.data, plan.batch, plan.d1, plan.d2, plan.d3);
            } else if (eb == 2) {
                launch_swap_middle_eager<uint16_t>(
                    ctx, in.data, out.data, plan.batch, plan.d1, plan.d2, plan.d3);
            } else {
                launch_swap_middle_eager<uint8_t>(
                    ctx, in.data, out.data, plan.batch, plan.d1, plan.d2, plan.d3);
            }
            return;
        }
        case PermutePlan::Kind::General4D:
            if (eb == 4) {
                launch_permute4d_eager<uint32_t>(
                    ctx, in.data, out.data, plan.d1, plan.d2, plan.d3,
                    plan.in_s[0], plan.in_s[1], plan.in_s[2], plan.in_s[3], plan.total);
            } else if (eb == 2) {
                launch_permute4d_eager<uint16_t>(
                    ctx, in.data, out.data, plan.d1, plan.d2, plan.d3,
                    plan.in_s[0], plan.in_s[1], plan.in_s[2], plan.in_s[3], plan.total);
            } else {
                launch_permute4d_eager<uint8_t>(
                    ctx, in.data, out.data, plan.d1, plan.d2, plan.d3,
                    plan.in_s[0], plan.in_s[1], plan.in_s[2], plan.in_s[3], plan.total);
            }
            return;
    }
}

void cast_tensor(Context& ctx, const TensorView& in, const TensorView& out) {
    if (!in.valid() || !out.valid() ||
        !is_supported_tensor_dtype(in.dtype) || !is_supported_tensor_dtype(out.dtype) ||
        in.numel() != out.numel()) {
        throw AurexException("cast_tensor: invalid tensors, dtype, or numel mismatch");
    }
    if (in.dtype == out.dtype) {
        dispatch_copy_bytes_eager(ctx, in.data, out.data, in.nbytes());
        return;
    }
    const int64_t total = in.numel();
    switch (in.dtype) {
        case DType::F32:  dispatch_cast_src_eager<float>(ctx, in.data, out.data, out.dtype, total); return;
        case DType::BF16: dispatch_cast_src_eager<bf16>(ctx, in.data, out.data, out.dtype, total); return;
        case DType::F16:  dispatch_cast_src_eager<f16>(ctx, in.data, out.data, out.dtype, total); return;
        case DType::I8:   dispatch_cast_src_eager<int8_t>(ctx, in.data, out.data, out.dtype, total); return;
        case DType::U8:   dispatch_cast_src_eager<uint8_t>(ctx, in.data, out.data, out.dtype, total); return;
        default: throw AurexException("cast_tensor: unsupported src dtype");
    }
}

void concat(Context& ctx, const std::vector<TensorView>& inputs,
            const TensorView& out, int axis) {
    const ConcatMeta meta = validate_concat(inputs, out, axis);
    if (meta.gran == 16) {
        launch_concat_typed_eager<Vec16B>(ctx, inputs, out, meta);
    } else if (meta.gran == 4) {
        launch_concat_typed_eager<uint32_t>(ctx, inputs, out, meta);
    } else if (meta.gran == 2) {
        launch_concat_typed_eager<uint16_t>(ctx, inputs, out, meta);
    } else {
        launch_concat_typed_eager<uint8_t>(ctx, inputs, out, meta);
    }
}

// =========================================================================
// Native Level Zero Regular Command List Emitters
// =========================================================================

namespace detail {

std::string append_layernorm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& x,
                                     const TensorView* weight, const TensorView* bias,
                                     const TensorView& out, float eps) {
    int rows = 0, cols = 0;
    uint32_t flags = 0;
    validate_layernorm(x, weight, bias, out, DType::BF16, "append_layernorm_bf16_l0",
                       rows, cols, flags);
    const bf16* xp = x.ptr<bf16>();
    const bf16* wp = (flags & 1u) ? weight->ptr<bf16>() : nullptr;
    const bf16* bp = (flags & 2u) ? bias->ptr<bf16>() : nullptr;
    bf16* op = out.ptr<bf16>();

    const bool use64 = (cols <= 1024);
    const char* key = use64 ? "layernorm_bf16_wg64" : "layernorm_bf16_wg128";
    ze_kernel_handle_t zk =
        use64 ? ctx.kernel_registry().get_or_load<LayerNormBf16Kernel<64>>(ctx, key, 7).ze_kernel
              : ctx.kernel_registry().get_or_load<LayerNormBf16Kernel<128>>(ctx, key, 7).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "ln_bf16 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "ln_bf16 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(bp), &bp), "ln_bf16 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "ln_bf16 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cols), &cols), "ln_bf16 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(eps), &eps), "ln_bf16 arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(flags), &flags), "ln_bf16 arg6");
    ze_check(zeKernelSetGroupSize(zk, use64 ? 64u : 128u, 1, 1), "setGroupSize(ln_bf16)");
    ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(ln_bf16)");
    return key;
}

std::string append_layernorm_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& x,
                                    const TensorView* weight, const TensorView* bias,
                                    const TensorView& out, float eps) {
    int rows = 0, cols = 0;
    uint32_t flags = 0;
    validate_layernorm(x, weight, bias, out, DType::F32, "append_layernorm_f32_l0",
                       rows, cols, flags);
    const float* xp = x.ptr<float>();
    const float* wp = (flags & 1u) ? weight->ptr<float>() : nullptr;
    const float* bp = (flags & 2u) ? bias->ptr<float>() : nullptr;
    float* op = out.ptr<float>();

    const bool use64 = (cols <= 512);
    const char* key = use64 ? "layernorm_f32_wg64" : "layernorm_f32_wg128";
    ze_kernel_handle_t zk =
        use64 ? ctx.kernel_registry().get_or_load<LayerNormF32Kernel<64>>(ctx, key, 7).ze_kernel
              : ctx.kernel_registry().get_or_load<LayerNormF32Kernel<128>>(ctx, key, 7).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "ln_f32 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "ln_f32 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(bp), &bp), "ln_f32 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "ln_f32 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cols), &cols), "ln_f32 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(eps), &eps), "ln_f32 arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(flags), &flags), "ln_f32 arg6");
    ze_check(zeKernelSetGroupSize(zk, use64 ? 64u : 128u, 1, 1), "setGroupSize(ln_f32)");
    ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(ln_f32)");
    return key;
}

std::string append_groupnorm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& x, int num_groups,
                                     const TensorView* weight, const TensorView* bias,
                                     const TensorView& out, float eps) {
    int N = 0, C = 0, spatial = 0;
    uint32_t flags = 0;
    validate_groupnorm(x, num_groups, weight, bias, out, DType::BF16,
                       "append_groupnorm_bf16_l0", N, C, spatial, flags);
    const bf16* xp = x.ptr<bf16>();
    const bf16* wp = (flags & 1u) ? weight->ptr<bf16>() : nullptr;
    const bf16* bp = (flags & 2u) ? bias->ptr<bf16>() : nullptr;
    bf16* op = out.ptr<bf16>();
    const int c_per_g = C / num_groups;

    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<GroupNormBf16Kernel>(ctx, "groupnorm_bf16", 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "gn_bf16 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "gn_bf16 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(bp), &bp), "gn_bf16 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "gn_bf16 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_groups), &num_groups), "gn_bf16 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(c_per_g), &c_per_g), "gn_bf16 arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(spatial), &spatial), "gn_bf16 arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(eps), &eps), "gn_bf16 arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(flags), &flags), "gn_bf16 arg8");
    ze_check(zeKernelSetGroupSize(zk, 128, 1, 1), "setGroupSize(gn_bf16)");
    ze_group_count_t d{static_cast<uint32_t>(N * num_groups), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(gn_bf16)");
    return "groupnorm_bf16";
}

std::string append_groupnorm_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& x, int num_groups,
                                    const TensorView* weight, const TensorView* bias,
                                    const TensorView& out, float eps) {
    int N = 0, C = 0, spatial = 0;
    uint32_t flags = 0;
    validate_groupnorm(x, num_groups, weight, bias, out, DType::F32,
                       "append_groupnorm_f32_l0", N, C, spatial, flags);
    const float* xp = x.ptr<float>();
    const float* wp = (flags & 1u) ? weight->ptr<float>() : nullptr;
    const float* bp = (flags & 2u) ? bias->ptr<float>() : nullptr;
    float* op = out.ptr<float>();
    const int c_per_g = C / num_groups;

    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<GroupNormF32Kernel>(ctx, "groupnorm_f32", 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "gn_f32 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "gn_f32 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(bp), &bp), "gn_f32 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "gn_f32 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_groups), &num_groups), "gn_f32 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(c_per_g), &c_per_g), "gn_f32 arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(spatial), &spatial), "gn_f32 arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(eps), &eps), "gn_f32 arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(flags), &flags), "gn_f32 arg8");
    ze_check(zeKernelSetGroupSize(zk, 128, 1, 1), "setGroupSize(gn_f32)");
    ze_group_count_t d{static_cast<uint32_t>(N * num_groups), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(gn_f32)");
    return "groupnorm_f32";
}

std::string append_softmax_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const TensorView& x, const TensorView& out) {
    if (!x.valid() || !out.valid() || x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw AurexException("append_softmax_bf16_l0: invalid BF16 tensors");
    }
    check_same_shape(x, out, "append_softmax_bf16_l0");
    const bf16* xp = x.ptr<bf16>();
    bf16* op = out.ptr<bf16>();
    const int cols = static_cast<int>(x.shape[x.ndim - 1]);
    const int rows = static_cast<int>(x.numel() / cols);
    constexpr uint32_t kWG = 128;

    if (cols <= 128) {
        ze_kernel_handle_t zk =
            ctx.kernel_registry()
                .get_or_load<SoftmaxBf16SmallKernel>(ctx, "softmax_bf16_sm", 4)
                .ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "sm_bf16_sm arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "sm_bf16_sm arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(rows), &rows), "sm_bf16_sm arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(cols), &cols), "sm_bf16_sm arg3");
        ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "setGroupSize(sm_bf16_sm)");
        ze_group_count_t d{static_cast<uint32_t>((rows + 7) / 8), 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(sm_bf16_sm)");
        return "softmax_bf16_sm";
    }
    if (cols <= 1024 && (cols & 7) == 0) {
        ze_kernel_handle_t zk =
            ctx.kernel_registry()
                .get_or_load<SoftmaxBf16Reg1024Kernel>(ctx, "softmax_bf16_reg1024", 3)
                .ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "sm_bf16_r arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "sm_bf16_r arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(cols), &cols), "sm_bf16_r arg2");
        ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "setGroupSize(sm_bf16_r)");
        ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(sm_bf16_r)");
        return "softmax_bf16_reg1024";
    }
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<SoftmaxBf16OnlineKernel>(ctx, "softmax_bf16_online", 3)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "sm_bf16_on arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "sm_bf16_on arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(cols), &cols), "sm_bf16_on arg2");
    ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "setGroupSize(sm_bf16_on)");
    ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(sm_bf16_on)");
    return "softmax_bf16_online";
}

size_t reduce_bf16_scratch_bytes(const TensorView& in, const TensorView& out,
                                 int axis, ReduceOp /*op*/) {
    if (in.ndim <= 0 || in.ndim > 4 || in.dtype != DType::BF16 || out.dtype != DType::BF16) {
        return 0;
    }
    const int ax = (axis < 0) ? (in.ndim + axis) : axis;
    if (ax < 0 || ax >= in.ndim) return 0;
    int64_t outer = 1, inner = 1;
    for (int i = 0; i < ax; ++i) outer *= in.shape[i];
    const int64_t reduce_len = in.shape[ax];
    for (int i = ax + 1; i < in.ndim; ++i) inner *= in.shape[i];
    if (inner <= 1) return 0;
    const int64_t total_out = outer * inner;
    // Matches can_row_atomic in append_reduce_l0_impl<bf16> (kAtVecW == 2, total_out <= 1048576).
    if (reduce_len >= 64 && inner >= 64 && ((inner & 1) == 0) && total_out > 0 && total_out <= 1048576) {
        return static_cast<size_t>(total_out) * sizeof(float);
    }
    return 0;
}

std::string append_reduce_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& in, const TensorView& out,
                                  int axis, ReduceOp op,
                                  void* scratch) {
    int outer = 0, reduce_len = 0, inner = 0;
    validate_reduce(in, out, axis, DType::BF16, "append_reduce_bf16_l0", outer, reduce_len, inner);
    switch (op) {
        case ReduceOp::Sum:  return append_reduce_l0_impl<bf16, 0>(ctx, cmd_list, in.ptr<bf16>(), out.ptr<bf16>(), outer, reduce_len, inner, "bf16", "sum", scratch);
        case ReduceOp::Mean: return append_reduce_l0_impl<bf16, 1>(ctx, cmd_list, in.ptr<bf16>(), out.ptr<bf16>(), outer, reduce_len, inner, "bf16", "mean", scratch);
        case ReduceOp::Max:  return append_reduce_l0_impl<bf16, 2>(ctx, cmd_list, in.ptr<bf16>(), out.ptr<bf16>(), outer, reduce_len, inner, "bf16", "max", scratch);
        case ReduceOp::Min:  return append_reduce_l0_impl<bf16, 3>(ctx, cmd_list, in.ptr<bf16>(), out.ptr<bf16>(), outer, reduce_len, inner, "bf16", "min", scratch);
    }
    throw AurexException("append_reduce_bf16_l0: unknown ReduceOp");
}

std::string append_reduce_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& in, const TensorView& out,
                                 int axis, ReduceOp op) {
    int outer = 0, reduce_len = 0, inner = 0;
    validate_reduce(in, out, axis, DType::F32, "append_reduce_f32_l0", outer, reduce_len, inner);
    switch (op) {
        case ReduceOp::Sum:  return append_reduce_l0_impl<float, 0>(ctx, cmd_list, in.ptr<float>(), out.ptr<float>(), outer, reduce_len, inner, "f32", "sum");
        case ReduceOp::Mean: return append_reduce_l0_impl<float, 1>(ctx, cmd_list, in.ptr<float>(), out.ptr<float>(), outer, reduce_len, inner, "f32", "mean");
        case ReduceOp::Max:  return append_reduce_l0_impl<float, 2>(ctx, cmd_list, in.ptr<float>(), out.ptr<float>(), outer, reduce_len, inner, "f32", "max");
        case ReduceOp::Min:  return append_reduce_l0_impl<float, 3>(ctx, cmd_list, in.ptr<float>(), out.ptr<float>(), outer, reduce_len, inner, "f32", "min");
    }
    throw AurexException("append_reduce_f32_l0: unknown ReduceOp");
}

std::string append_transpose_2d_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const TensorView& in, const TensorView& out) {
    if (!in.valid() || !out.valid() || in.ndim != 2 || out.ndim != 2 ||
        !is_supported_tensor_dtype(in.dtype) || in.dtype != out.dtype ||
        out.shape[0] != in.shape[1] || out.shape[1] != in.shape[0]) {
        throw AurexException("append_transpose_2d_l0: invalid 2D tensors");
    }
    return dispatch_batched_transpose_l0(
        ctx, cmd_list, in.data, out.data, dtype_size(in.dtype), 1,
        static_cast<int>(in.shape[0]), static_cast<int>(in.shape[1]));
}

std::string append_permute_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& in, const TensorView& out,
                              const std::vector<int>& perm) {
    const PermutePlan plan = analyze_permute(in, out, perm);
    const size_t eb = dtype_size(in.dtype);
    switch (plan.kind) {
        case PermutePlan::Kind::Identity:
            return dispatch_copy_bytes_l0(ctx, cmd_list, in.data, out.data, in.nbytes());
        case PermutePlan::Kind::Batched2D:
            return dispatch_batched_transpose_l0(
                ctx, cmd_list, in.data, out.data, eb, plan.batch, plan.d1, plan.d2);
        case PermutePlan::Kind::SwapMiddle4D: {
            const size_t inner_bytes = static_cast<size_t>(plan.d3) * eb;
            if ((inner_bytes & 15u) == 0u) {
                return append_swap_middle_l0<Vec16B>(
                    ctx, cmd_list, in.data, out.data, plan.batch, plan.d1, plan.d2,
                    static_cast<int>(inner_bytes >> 4), "permute_swapm_v16");
            }
            if (eb == 4) {
                return append_swap_middle_l0<uint32_t>(
                    ctx, cmd_list, in.data, out.data, plan.batch, plan.d1, plan.d2, plan.d3,
                    "permute_swapm_b4");
            }
            if (eb == 2) {
                return append_swap_middle_l0<uint16_t>(
                    ctx, cmd_list, in.data, out.data, plan.batch, plan.d1, plan.d2, plan.d3,
                    "permute_swapm_b2");
            }
            return append_swap_middle_l0<uint8_t>(
                ctx, cmd_list, in.data, out.data, plan.batch, plan.d1, plan.d2, plan.d3,
                "permute_swapm_b1");
        }
        case PermutePlan::Kind::General4D:
            if (eb == 4) {
                return append_permute4d_l0<uint32_t>(
                    ctx, cmd_list, in.data, out.data, plan.d1, plan.d2, plan.d3,
                    plan.in_s[0], plan.in_s[1], plan.in_s[2], plan.in_s[3], plan.total,
                    "permute4d_b4");
            }
            if (eb == 2) {
                return append_permute4d_l0<uint16_t>(
                    ctx, cmd_list, in.data, out.data, plan.d1, plan.d2, plan.d3,
                    plan.in_s[0], plan.in_s[1], plan.in_s[2], plan.in_s[3], plan.total,
                    "permute4d_b2");
            }
            return append_permute4d_l0<uint8_t>(
                ctx, cmd_list, in.data, out.data, plan.d1, plan.d2, plan.d3,
                plan.in_s[0], plan.in_s[1], plan.in_s[2], plan.in_s[3], plan.total,
                "permute4d_b1");
    }
    throw AurexException("append_permute_l0: unreachable");
}

std::string append_cast_tensor_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& in, const TensorView& out) {
    if (!in.valid() || !out.valid() ||
        !is_supported_tensor_dtype(in.dtype) || !is_supported_tensor_dtype(out.dtype) ||
        in.numel() != out.numel()) {
        throw AurexException("append_cast_tensor_l0: invalid tensors, dtype, or numel mismatch");
    }
    if (in.dtype == out.dtype) {
        return dispatch_copy_bytes_l0(ctx, cmd_list, in.data, out.data, in.nbytes());
    }
    const int64_t total = in.numel();
    switch (in.dtype) {
        case DType::F32:  return dispatch_cast_src_l0<float>(ctx, cmd_list, in.data, out.data, out.dtype, total, "f32");
        case DType::BF16: return dispatch_cast_src_l0<bf16>(ctx, cmd_list, in.data, out.data, out.dtype, total, "bf16");
        case DType::F16:  return dispatch_cast_src_l0<f16>(ctx, cmd_list, in.data, out.data, out.dtype, total, "f16");
        case DType::I8:   return dispatch_cast_src_l0<int8_t>(ctx, cmd_list, in.data, out.data, out.dtype, total, "i8");
        case DType::U8:   return dispatch_cast_src_l0<uint8_t>(ctx, cmd_list, in.data, out.data, out.dtype, total, "u8");
        default: throw AurexException("append_cast_tensor_l0: unsupported src dtype");
    }
}

std::string append_concat_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                             const std::vector<TensorView>& inputs,
                             const TensorView& out, int axis) {
    const ConcatMeta meta = validate_concat(inputs, out, axis);
    if (meta.gran == 16) {
        return append_concat_typed_l0<Vec16B>(ctx, cmd_list, inputs, out, meta, "v16");
    }
    if (meta.gran == 4) {
        return append_concat_typed_l0<uint32_t>(ctx, cmd_list, inputs, out, meta, "b4");
    }
    if (meta.gran == 2) {
        return append_concat_typed_l0<uint16_t>(ctx, cmd_list, inputs, out, meta, "b2");
    }
    return append_concat_typed_l0<uint8_t>(ctx, cmd_list, inputs, out, meta, "b1");
}

} // namespace detail

// =========================================================================
// 7. Unit-Offset RMSNorm & Fused 3-in-1 Post-Norm + Add + Pre-Norm (BF16)
// =========================================================================

namespace {

struct RmsNormUnitOffsetBf16Kernel {
    const bf16* x;
    const bf16* weight;
    bf16* out;
    int cols;
    float eps;
    uint32_t flags; // bit0: has_w, bit1: unit_offset

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kWG = 128;
        constexpr int kNumSG = kWG / 16;
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(grp);

        const int row = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const bf16* x_row = x + static_cast<size_t>(row) * static_cast<size_t>(cols);
        bf16* o_row = out + static_cast<size_t>(row) * static_cast<size_t>(cols);

        const bool vec_ok = ((cols & 7) == 0) &&
                            ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0) &&
                            ((reinterpret_cast<uintptr_t>(o_row) & 15u) == 0) &&
                            (!weight || ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0));

        float sum_sq = 0.0f;
        if (vec_ok) {
            const int nvec = cols >> 3;
            const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(x_row);
            for (int v = lid; v < nvec; v += kWG) {
                const sycl::vec<float, 8> xf = xv[v].template convert<float>();
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sum_sq = sycl::fma(xf[i], xf[i], sum_sq);
                }
            }
        } else {
            for (int c = lid; c < cols; c += kWG) {
                const float v = static_cast<float>(x_row[c]);
                sum_sq = sycl::fma(v, v, sum_sq);
            }
        }

        const float sg_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>{});
        if (lane == 0) (*smem)[sg_id] = sg_sq;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            const float v = (lane < kNumSG) ? (*smem)[lane] : 0.0f;
            const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>{});
            if (lane == 0) (*smem)[0] = sycl::rsqrt(tot / static_cast<float>(cols) + eps);
        }
        sycl::group_barrier(grp);

        const float inv = (*smem)[0];
        const bool has_w = (flags & 1u) != 0u;
        const bool unit_off = (flags & 2u) != 0u;
        if (vec_ok) {
            const int nvec = cols >> 3;
            const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(x_row);
            const auto* wv = reinterpret_cast<const sycl::vec<bf16, 8>*>(weight);
            auto* ov = reinterpret_cast<sycl::vec<bf16, 8>*>(o_row);
            for (int v = lid; v < nvec; v += kWG) {
                sycl::vec<float, 8> y = xv[v].template convert<float>() * inv;
                if (has_w) {
                    sycl::vec<float, 8> wf = wv[v].template convert<float>();
                    if (unit_off) wf += 1.0f;
                    y *= wf;
                }
                ov[v] = y.template convert<bf16>();
            }
        } else {
            for (int c = lid; c < cols; c += kWG) {
                float y = static_cast<float>(x_row[c]) * inv;
                if (has_w) {
                    const float w = static_cast<float>(weight[c]);
                    y *= unit_off ? (1.0f + w) : w;
                }
                o_row[c] = bf16(y);
            }
        }
    }
};

struct PostNormAddPreNormBf16Kernel {
    const bf16* proj_out;
    const bf16* post_w;
    bf16* hidden;
    const bf16* next_w;
    bf16* normed_out;
    int cols;
    float post_eps;
    float next_eps;
    uint32_t flags; // bit0: post_has_w, bit1: post_unit, bit2: next_has_w, bit3: next_unit, bit4: write_next

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kWG = 128;
        constexpr int kNumSG = kWG / 16;
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(grp);

        const int row = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(cols);
        const bf16* p_row = proj_out + row_off;
        bf16* h_row = hidden + row_off;
        bf16* n_row = normed_out ? (normed_out + row_off) : nullptr;

        const bool post_has_w = (flags & 1u) != 0u;
        const bool post_unit = (flags & 2u) != 0u;
        const bool next_has_w = (flags & 4u) != 0u;
        const bool next_unit = (flags & 8u) != 0u;
        const bool write_next = (flags & 16u) != 0u && n_row != nullptr;

        const bool vec_ok = ((cols & 7) == 0) &&
                            ((reinterpret_cast<uintptr_t>(p_row) & 15u) == 0) &&
                            ((reinterpret_cast<uintptr_t>(h_row) & 15u) == 0) &&
                            (!post_w || ((reinterpret_cast<uintptr_t>(post_w) & 15u) == 0)) &&
                            (!next_w || ((reinterpret_cast<uintptr_t>(next_w) & 15u) == 0)) &&
                            (!n_row || ((reinterpret_cast<uintptr_t>(n_row) & 15u) == 0));

        // Pass 1: sum(proj_out^2)
        float sum_p = 0.0f;
        if (vec_ok) {
            const int nvec = cols >> 3;
            const auto* pv = reinterpret_cast<const sycl::vec<bf16, 8>*>(p_row);
            for (int v = lid; v < nvec; v += kWG) {
                const sycl::vec<float, 8> pf = pv[v].template convert<float>();
#pragma unroll
                for (int i = 0; i < 8; ++i) sum_p = sycl::fma(pf[i], pf[i], sum_p);
            }
        } else {
            for (int c = lid; c < cols; c += kWG) {
                const float v = static_cast<float>(p_row[c]);
                sum_p = sycl::fma(v, v, sum_p);
            }
        }
        const float sg_p = sycl::reduce_over_group(sg, sum_p, sycl::plus<float>{});
        if (lane == 0) (*smem)[sg_id] = sg_p;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            const float v = (lane < kNumSG) ? (*smem)[lane] : 0.0f;
            const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>{});
            if (lane == 0) (*smem)[0] = sycl::rsqrt(tot / static_cast<float>(cols) + post_eps);
        }
        sycl::group_barrier(grp);
        const float inv_p = (*smem)[0];
        sycl::group_barrier(grp);

        // Pass 2: hidden = bf16(hidden + bf16(post_norm(proj_out))) and accumulate sum(hidden^2)
        float sum_h = 0.0f;
        if (vec_ok) {
            const int nvec = cols >> 3;
            const auto* pv = reinterpret_cast<const sycl::vec<bf16, 8>*>(p_row);
            const auto* pwv = reinterpret_cast<const sycl::vec<bf16, 8>*>(post_w);
            auto* hv = reinterpret_cast<sycl::vec<bf16, 8>*>(h_row);
            for (int v = lid; v < nvec; v += kWG) {
                sycl::vec<float, 8> pn = pv[v].template convert<float>() * inv_p;
                if (post_has_w) {
                    sycl::vec<float, 8> wf = pwv[v].template convert<float>();
                    if (post_unit) wf += 1.0f;
                    pn *= wf;
                }
                const sycl::vec<bf16, 8> pn_b = pn.template convert<bf16>();
                const sycl::vec<float, 8> hf = hv[v].template convert<float>() + pn_b.template convert<float>();
                const sycl::vec<bf16, 8> h_b = hf.template convert<bf16>();
                hv[v] = h_b;
                if (write_next) {
                    const sycl::vec<float, 8> h_r = h_b.template convert<float>();
#pragma unroll
                    for (int i = 0; i < 8; ++i) sum_h = sycl::fma(h_r[i], h_r[i], sum_h);
                }
            }
        } else {
            for (int c = lid; c < cols; c += kWG) {
                float pn = static_cast<float>(p_row[c]) * inv_p;
                if (post_has_w) {
                    const float w = static_cast<float>(post_w[c]);
                    pn *= post_unit ? (1.0f + w) : w;
                }
                const bf16 h_b = bf16(static_cast<float>(h_row[c]) + static_cast<float>(bf16(pn)));
                h_row[c] = h_b;
                if (write_next) {
                    const float hr = static_cast<float>(h_b);
                    sum_h = sycl::fma(hr, hr, sum_h);
                }
            }
        }

        if (!write_next) return;

        // Pass 3: reduce sum_h and write normed_out = rms_norm(hidden, next_w, next_eps, next_unit)
        const float sg_h = sycl::reduce_over_group(sg, sum_h, sycl::plus<float>{});
        if (lane == 0) (*smem)[sg_id] = sg_h;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            const float v = (lane < kNumSG) ? (*smem)[lane] : 0.0f;
            const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>{});
            if (lane == 0) (*smem)[0] = sycl::rsqrt(tot / static_cast<float>(cols) + next_eps);
        }
        sycl::group_barrier(grp);
        const float inv_h = (*smem)[0];

        if (vec_ok) {
            const int nvec = cols >> 3;
            const auto* hv = reinterpret_cast<const sycl::vec<bf16, 8>*>(h_row);
            const auto* nwv = reinterpret_cast<const sycl::vec<bf16, 8>*>(next_w);
            auto* nv = reinterpret_cast<sycl::vec<bf16, 8>*>(n_row);
            for (int v = lid; v < nvec; v += kWG) {
                sycl::vec<float, 8> y = hv[v].template convert<float>() * inv_h;
                if (next_has_w) {
                    sycl::vec<float, 8> wf = nwv[v].template convert<float>();
                    if (next_unit) wf += 1.0f;
                    y *= wf;
                }
                nv[v] = y.template convert<bf16>();
            }
        } else {
            for (int c = lid; c < cols; c += kWG) {
                float y = static_cast<float>(h_row[c]) * inv_h;
                if (next_has_w) {
                    const float w = static_cast<float>(next_w[c]);
                    y *= next_unit ? (1.0f + w) : w;
                }
                n_row[c] = bf16(y);
            }
        }
    }
};

inline void validate_rms_unit(const TensorView& x, const TensorView* weight,
                              const TensorView& out, const char* op_name,
                              int& rows, int& cols, uint32_t& flags) {
    if (!x.valid() || !out.valid() || x.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        x.ndim != 2 || out.ndim != 2 || x.shape[0] != out.shape[0] || x.shape[1] != out.shape[1]) {
        throw AurexException(std::string(op_name) + ": x and out must be matching 2D BF16 tensors");
    }
    rows = static_cast<int>(x.shape[0]);
    cols = static_cast<int>(x.shape[1]);
    if (rows <= 0 || cols <= 0) {
        throw AurexException(std::string(op_name) + ": invalid shape");
    }
    flags = 0u;
    if (weight && weight->valid()) {
        if (weight->dtype != DType::BF16 || weight->numel() != cols) {
            throw AurexException(std::string(op_name) + ": weight must be BF16 [cols]");
        }
        flags |= 1u;
    }
}

} // namespace

void rms_norm_unit_offset_bf16(Context& ctx, const TensorView& x,
                               const TensorView* weight, const TensorView& out,
                               float eps, bool unit_offset) {
    int rows = 0, cols = 0;
    uint32_t flags = 0;
    validate_rms_unit(x, weight, out, "rms_norm_unit_offset_bf16", rows, cols, flags);
    if (unit_offset) flags |= 2u;
    const bf16* xp = x.ptr<bf16>();
    const bf16* wp = (flags & 1u) ? weight->ptr<bf16>() : nullptr;
    bf16* op = out.ptr<bf16>();
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(rows) * 128u, 128u),
        RmsNormUnitOffsetBf16Kernel{xp, wp, op, cols, eps, flags});
}

void post_norm_add_pre_norm_unit_offset_bf16(
    Context& ctx,
    const TensorView& proj_out,
    const TensorView* post_w,
    const TensorView& hidden_inout,
    const TensorView* next_w,
    const TensorView* normed_out,
    float post_eps,
    float next_eps,
    bool post_unit_offset,
    bool next_unit_offset) {
    int rows = 0, cols = 0;
    uint32_t p_flags = 0;
    validate_rms_unit(proj_out, post_w, hidden_inout,
                      "post_norm_add_pre_norm_unit_offset_bf16", rows, cols, p_flags);
    uint32_t flags = p_flags | (post_unit_offset ? 2u : 0u);
    const bf16* nw = nullptr;
    bf16* no = nullptr;
    if (normed_out && normed_out->valid()) {
        if (normed_out->dtype != DType::BF16 || normed_out->ndim != 2 ||
            normed_out->shape[0] != rows || normed_out->shape[1] != cols) {
            throw AurexException("post_norm_add_pre_norm_unit_offset_bf16: normed_out shape/dtype mismatch");
        }
        no = normed_out->ptr<bf16>();
        flags |= 16u;
        if (next_w && next_w->valid()) {
            if (next_w->dtype != DType::BF16 || next_w->numel() != cols) {
                throw AurexException("post_norm_add_pre_norm_unit_offset_bf16: next_w shape/dtype mismatch");
            }
            nw = next_w->ptr<bf16>();
            flags |= 4u;
        }
        if (next_unit_offset) flags |= 8u;
    }
    const bf16* pp = proj_out.ptr<bf16>();
    const bf16* pw = (flags & 1u) ? post_w->ptr<bf16>() : nullptr;
    bf16* hp = hidden_inout.ptr<bf16>();
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(rows) * 128u, 128u),
        PostNormAddPreNormBf16Kernel{pp, pw, hp, nw, no, cols, post_eps, next_eps, flags});
}

namespace detail {

std::string append_rms_norm_unit_offset_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& x, const TensorView* weight, const TensorView& out,
    float eps, bool unit_offset) {
    int rows = 0, cols = 0;
    uint32_t flags = 0;
    validate_rms_unit(x, weight, out, "append_rms_norm_unit_offset_bf16_l0", rows, cols, flags);
    if (unit_offset) flags |= 2u;
    const bf16* xp = x.ptr<bf16>();
    const bf16* wp = (flags & 1u) ? weight->ptr<bf16>() : nullptr;
    bf16* op = out.ptr<bf16>();
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<RmsNormUnitOffsetBf16Kernel>(ctx, "rms_norm_unit_bf16", 6).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "rms_u arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "rms_u arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "rms_u arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(cols), &cols), "rms_u arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(eps), &eps), "rms_u arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(flags), &flags), "rms_u arg5");
    ze_check(zeKernelSetGroupSize(zk, 128u, 1, 1), "setGroupSize(rms_u)");
    ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(rms_u)");
    return "rms_norm_unit_bf16";
}

std::string append_post_norm_add_pre_norm_unit_offset_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& proj_out, const TensorView* post_w,
    const TensorView& hidden_inout,
    const TensorView* next_w, const TensorView* normed_out,
    float post_eps, float next_eps,
    bool post_unit_offset, bool next_unit_offset) {
    int rows = 0, cols = 0;
    uint32_t p_flags = 0;
    validate_rms_unit(proj_out, post_w, hidden_inout,
                      "append_post_norm_add_pre_norm_unit_offset_bf16_l0", rows, cols, p_flags);
    uint32_t flags = p_flags | (post_unit_offset ? 2u : 0u);
    const bf16* nw = nullptr;
    bf16* no = nullptr;
    if (normed_out && normed_out->valid()) {
        if (normed_out->dtype != DType::BF16 || normed_out->ndim != 2 ||
            normed_out->shape[0] != rows || normed_out->shape[1] != cols) {
            throw AurexException("append_post_norm_add_pre_norm_unit_offset_bf16_l0: normed_out mismatch");
        }
        no = normed_out->ptr<bf16>();
        flags |= 16u;
        if (next_w && next_w->valid()) {
            if (next_w->dtype != DType::BF16 || next_w->numel() != cols) {
                throw AurexException("append_post_norm_add_pre_norm_unit_offset_bf16_l0: next_w mismatch");
            }
            nw = next_w->ptr<bf16>();
            flags |= 4u;
        }
        if (next_unit_offset) flags |= 8u;
    }
    const bf16* pp = proj_out.ptr<bf16>();
    const bf16* pw = (flags & 1u) ? post_w->ptr<bf16>() : nullptr;
    bf16* hp = hidden_inout.ptr<bf16>();
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<PostNormAddPreNormBf16Kernel>(
            ctx, "post_add_pre_rms_bf16", 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(pp), &pp), "p3n arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(pw), &pw), "p3n arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(hp), &hp), "p3n arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(nw), &nw), "p3n arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(no), &no), "p3n arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(cols), &cols), "p3n arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(post_eps), &post_eps), "p3n arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(next_eps), &next_eps), "p3n arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(flags), &flags), "p3n arg8");
    ze_check(zeKernelSetGroupSize(zk, 128u, 1, 1), "setGroupSize(p3n)");
    ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(p3n)");
    return "post_add_pre_rms_bf16";
}

} // namespace detail

} // namespace aurex
