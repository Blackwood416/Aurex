#include "aurex/ops_fp16.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

namespace {

// Part 2: FP16 GEMV (SG=16, WG=128 <= 128, vec<f16, 8>, rows=1..4 reuse)
// =========================================================================
template <int StaticRows>
struct GemvF16Kernel {
    const f16* W;
    const f16* X;
    f16* Y;
    int N;
    int K;
    int rows;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        // WG=128, SG=16 -> 8 sub-groups = 8 output rows per WG
        const int n = static_cast<int>(it.get_group(0)) * 8 + sg_id;
        if (n >= N) return;

        const f16* w_row = W + static_cast<size_t>(n) * K;

        if constexpr (StaticRows > 0) {
            const int active_rows = (rows > 0) ? StaticRows : 0;
            float acc[StaticRows];
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

            if ((K & 7) == 0) {
                const int nvec = K / 8;
                const auto* wv = reinterpret_cast<const sycl::vec<f16, 8>*>(w_row);
                for (int v = lane; v < nvec; v += 16) {
                    const sycl::vec<float, 8> wf = wv[v].template convert<float>();
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        const auto* xv =
                            reinterpret_cast<const sycl::vec<f16, 8>*>(X + static_cast<size_t>(r) * K);
                        const sycl::vec<float, 8> xf = xv[v].template convert<float>();
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[r] = sycl::fma(wf[i], xf[i], acc[r]);
                    }
                }
            } else {
                for (int k = lane; k < K; k += 16) {
                    const float wf = static_cast<float>(w_row[k]);
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        acc[r] = sycl::fma(wf, static_cast<float>(X[static_cast<size_t>(r) * K + k]),
                                           acc[r]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                const float sum = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>{});
                if (lane == 0 && r < active_rows) {
                    Y[static_cast<size_t>(r) * N + n] = static_cast<f16>(sum);
                }
            }
        } else {
            for (int r = 0; r < rows; ++r) {
                const f16* x_row = X + static_cast<size_t>(r) * K;
                float acc = 0.0f;
                if ((K & 7) == 0) {
                    const int nvec = K / 8;
                    const auto* wv = reinterpret_cast<const sycl::vec<f16, 8>*>(w_row);
                    const auto* xv = reinterpret_cast<const sycl::vec<f16, 8>*>(x_row);
                    for (int v = lane; v < nvec; v += 16) {
                        const sycl::vec<float, 8> wf = wv[v].template convert<float>();
                        const sycl::vec<float, 8> xf = xv[v].template convert<float>();
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc = sycl::fma(wf[i], xf[i], acc);
                    }
                } else {
                    for (int k = lane; k < K; k += 16) {
                        acc = sycl::fma(static_cast<float>(w_row[k]), static_cast<float>(x_row[k]), acc);
                    }
                }
                const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>{});
                if (lane == 0) Y[static_cast<size_t>(r) * N + n] = static_cast<f16>(sum);
            }
        }
    }
};

// =========================================================================
// Part 3: FP16 RMSNorm, FusedAddRMSNorm, LayerNorm, Softmax, RoPE, SDPA, Eltwise
// =========================================================================
// All kernels strictly obey WG <= 128, group_local_memory_for_overwrite (zero local_accessor).

struct RmsNormF16Kernel {
    const f16* x;
    const f16* weight;
    f16* out;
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

        const f16* x_row = x + static_cast<size_t>(row) * cols;
        f16* o_row = out + static_cast<size_t>(row) * cols;

        float sum_sq = 0.0f;
        if ((cols & 7) == 0) {
            const int nvec = cols / 8;
            const auto* xv = reinterpret_cast<const sycl::vec<f16, 8>*>(x_row);
            for (int v = lid; v < nvec; v += 64) {
                sycl::vec<float, 8> d = xv[v].template convert<float>();
#pragma unroll
                for (int i = 0; i < 8; ++i) sum_sq = sycl::fma(d[i], d[i], sum_sq);
            }
        } else {
            for (int c = lid; c < cols; c += 64) {
                const float v = static_cast<float>(x_row[c]);
                sum_sq = sycl::fma(v, v, sum_sq);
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

        if ((cols & 7) == 0) {
            const int nvec = cols / 8;
            const auto* xv = reinterpret_cast<const sycl::vec<f16, 8>*>(x_row);
            const auto* wv = reinterpret_cast<const sycl::vec<f16, 8>*>(weight);
            auto* ov = reinterpret_cast<sycl::vec<f16, 8>*>(o_row);
            for (int v = lid; v < nvec; v += 64) {
                sycl::vec<float, 8> d = xv[v].template convert<float>();
                sycl::vec<float, 8> w = wv[v].template convert<float>();
                ov[v] = (d * inv_rms * w).template convert<f16>();
            }
        } else {
            for (int c = lid; c < cols; c += 64) {
                const float v = static_cast<float>(x_row[c]);
                const float w = static_cast<float>(weight[c]);
                o_row[c] = static_cast<f16>(v * inv_rms * w);
            }
        }
    }
};

struct FusedAddRmsNormF16Kernel {
    const f16* x;
    const f16* residual;
    const f16* weight;
    f16* y_sum_out;
    f16* norm_out;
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
        const f16* x_row = x + base;
        const f16* r_row = residual + base;
        f16* y_row = y_sum_out + base;
        f16* n_row = norm_out + base;

        float sum_sq = 0.0f;
        if ((cols & 7) == 0) {
            const int nvec = cols / 8;
            const auto* xv = reinterpret_cast<const sycl::vec<f16, 8>*>(x_row);
            const auto* rv = reinterpret_cast<const sycl::vec<f16, 8>*>(r_row);
            auto* yv = reinterpret_cast<sycl::vec<f16, 8>*>(y_row);
            for (int v = lid; v < nvec; v += 64) {
                sycl::vec<float, 8> s =
                    xv[v].template convert<float>() + rv[v].template convert<float>();
                yv[v] = s.template convert<f16>();
#pragma unroll
                for (int i = 0; i < 8; ++i) sum_sq = sycl::fma(s[i], s[i], sum_sq);
            }
        } else {
            for (int c = lid; c < cols; c += 64) {
                const float s = static_cast<float>(x_row[c]) + static_cast<float>(r_row[c]);
                y_row[c] = static_cast<f16>(s);
                sum_sq = sycl::fma(s, s, sum_sq);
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

        if ((cols & 7) == 0) {
            const int nvec = cols / 8;
            const auto* yv = reinterpret_cast<const sycl::vec<f16, 8>*>(y_row);
            const auto* wv = reinterpret_cast<const sycl::vec<f16, 8>*>(weight);
            auto* nv = reinterpret_cast<sycl::vec<f16, 8>*>(n_row);
            for (int v = lid; v < nvec; v += 64) {
                sycl::vec<float, 8> y = yv[v].template convert<float>();
                sycl::vec<float, 8> w = wv[v].template convert<float>();
                nv[v] = (y * inv_rms * w).template convert<f16>();
            }
        } else {
            for (int c = lid; c < cols; c += 64) {
                const float y = static_cast<float>(y_row[c]);
                const float w = static_cast<float>(weight[c]);
                n_row[c] = static_cast<f16>(y * inv_rms * w);
            }
        }
    }
};

// LayerNorm F16 body (WG=128, SG=16 -> 8 sub-groups, F32 mean & variance, F16 IO)
template <bool HasWeight, bool HasBias>
inline void layernorm_f16_body(sycl::nd_item<1> it, const f16* x,
                               const f16* weight, const f16* bias,
                               f16* out, int cols, float eps) {
    auto grp = it.get_group();
    auto sg = it.get_sub_group();
    auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);
    const int row = static_cast<int>(it.get_group(0));
    const int lid = static_cast<int>(it.get_local_id(0));
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());

    const f16* x_row = x + static_cast<size_t>(row) * cols;
    f16* o_row = out + static_cast<size_t>(row) * cols;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    if ((cols & 7) == 0) {
        const int nvec = cols / 8;
        const auto* xv = reinterpret_cast<const sycl::vec<f16, 8>*>(x_row);
        for (int v = lid; v < nvec; v += 128) {
            sycl::vec<float, 8> d = xv[v].template convert<float>();
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sum += d[i];
                sum_sq = sycl::fma(d[i], d[i], sum_sq);
            }
        }
    } else {
        for (int c = lid; c < cols; c += 128) {
            const float v = static_cast<float>(x_row[c]);
            sum += v;
            sum_sq = sycl::fma(v, v, sum_sq);
        }
    }

    const float sg_sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>{});
    const float sg_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>{});
    if (lane == 0) {
        (*smem)[sg_id] = sg_sum;
        (*smem)[8 + sg_id] = sg_sq;
    }
    sycl::group_barrier(grp);

    if (sg_id == 0) {
        const float v_sum = (lane < 8) ? (*smem)[lane] : 0.0f;
        const float v_sq = (lane < 8) ? (*smem)[8 + lane] : 0.0f;
        const float tot_sum = sycl::reduce_over_group(sg, v_sum, sycl::plus<float>{});
        const float tot_sq = sycl::reduce_over_group(sg, v_sq, sycl::plus<float>{});
        if (lane == 0) {
            const float inv_n = 1.0f / static_cast<float>(cols);
            const float mean = tot_sum * inv_n;
            const float var = sycl::fmax(0.0f, tot_sq * inv_n - mean * mean);
            (*smem)[0] = mean;
            (*smem)[1] = sycl::rsqrt(var + eps);
        }
    }
    sycl::group_barrier(grp);
    const float mean = (*smem)[0];
    const float inv_std = (*smem)[1];

    if ((cols & 7) == 0) {
        const int nvec = cols / 8;
        const auto* xv = reinterpret_cast<const sycl::vec<f16, 8>*>(x_row);
        auto* ov = reinterpret_cast<sycl::vec<f16, 8>*>(o_row);
        for (int v = lid; v < nvec; v += 128) {
            sycl::vec<float, 8> y = (xv[v].template convert<float>() - mean) * inv_std;
            if constexpr (HasWeight) {
                const auto* wv = reinterpret_cast<const sycl::vec<f16, 8>*>(weight);
                y *= wv[v].template convert<float>();
            }
            if constexpr (HasBias) {
                const auto* bv = reinterpret_cast<const sycl::vec<f16, 8>*>(bias);
                y += bv[v].template convert<float>();
            }
            ov[v] = y.template convert<f16>();
        }
    } else {
        for (int c = lid; c < cols; c += 128) {
            float y = (static_cast<float>(x_row[c]) - mean) * inv_std;
            if constexpr (HasWeight) y *= static_cast<float>(weight[c]);
            if constexpr (HasBias) y += static_cast<float>(bias[c]);
            o_row[c] = static_cast<f16>(y);
        }
    }
}

struct LayerNormF16NoWB {
    const f16* x; f16* out; int cols; float eps;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        layernorm_f16_body<false, false>(it, x, nullptr, nullptr, out, cols, eps);
    }
};

struct LayerNormF16WOnly {
    const f16* x; const f16* weight; f16* out; int cols; float eps;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        layernorm_f16_body<true, false>(it, x, weight, nullptr, out, cols, eps);
    }
};

struct LayerNormF16BOnly {
    const f16* x; const f16* bias; f16* out; int cols; float eps;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        layernorm_f16_body<false, true>(it, x, nullptr, bias, out, cols, eps);
    }
};

struct LayerNormF16WB {
    const f16* x; const f16* weight; const f16* bias; f16* out; int cols; float eps;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        layernorm_f16_body<true, true>(it, x, weight, bias, out, cols, eps);
    }
};

// Online 2-pass Softmax F16 (WG=128, SG=16 -> 8 sub-groups, F32 reduction, F16 IO)
struct SoftmaxF16Kernel {
    const f16* x;
    f16* out;
    int cols;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(grp);
        const int row = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const f16* x_row = x + static_cast<size_t>(row) * cols;
        f16* o_row = out + static_cast<size_t>(row) * cols;

        float lmax = -INFINITY;
        float lsum = 0.0f;

        if ((cols & 7) == 0) {
            const int nvec = cols / 8;
            const auto* xv = reinterpret_cast<const sycl::vec<f16, 8>*>(x_row);
            for (int v = lid; v < nvec; v += 128) {
                sycl::vec<float, 8> d = xv[v].template convert<float>();
                float vmax = d[0];
#pragma unroll
                for (int i = 1; i < 8; ++i) vmax = sycl::fmax(vmax, d[i]);
                const float m_new = sycl::fmax(lmax, vmax);
                if (m_new > -INFINITY) {
                    if (lmax > -INFINITY) lsum *= sycl::exp(lmax - m_new);
#pragma unroll
                    for (int i = 0; i < 8; ++i) lsum += sycl::exp(d[i] - m_new);
                    lmax = m_new;
                }
            }
        } else {
            for (int c = lid; c < cols; c += 128) {
                const float v = static_cast<float>(x_row[c]);
                if (v > lmax) {
                    if (lmax > -INFINITY) lsum *= sycl::exp(lmax - v);
                    lsum += 1.0f;
                    lmax = v;
                } else if (lmax > -INFINITY) {
                    lsum += sycl::exp(v - lmax);
                }
            }
        }

        const float sg_max = sycl::reduce_over_group(sg, lmax, sycl::maximum<float>{});
        if (lane == 0) (*smem)[sg_id] = sg_max;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            const float val = (lane < 8) ? (*smem)[lane] : -INFINITY;
            const float rmax = sycl::reduce_over_group(sg, val, sycl::maximum<float>{});
            if (lane == 0) (*smem)[0] = rmax;
        }
        sycl::group_barrier(grp);
        const float row_max = (*smem)[0];
        sycl::group_barrier(grp);

        const float rescaled_sum = (lmax > -INFINITY && row_max > -INFINITY) ? (lsum * sycl::exp(lmax - row_max)) : 0.0f;
        const float sg_sum = sycl::reduce_over_group(sg, rescaled_sum, sycl::plus<float>{});
        if (lane == 0) (*smem)[sg_id] = sg_sum;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            const float val = (lane < 8) ? (*smem)[lane] : 0.0f;
            const float rsum = sycl::reduce_over_group(sg, val, sycl::plus<float>{});
            if (lane == 0) (*smem)[0] = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
        }
        sycl::group_barrier(grp);
        const float inv_sum = (*smem)[0];

        if ((cols & 7) == 0) {
            const int nvec = cols / 8;
            const auto* xv = reinterpret_cast<const sycl::vec<f16, 8>*>(x_row);
            auto* ov = reinterpret_cast<sycl::vec<f16, 8>*>(o_row);
            for (int v = lid; v < nvec; v += 128) {
                sycl::vec<float, 8> d = xv[v].template convert<float>();
                sycl::vec<float, 8> r;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    r[i] = (row_max > -INFINITY) ? (sycl::exp(d[i] - row_max) * inv_sum) : 0.0f;
                }
                ov[v] = r.template convert<f16>();
            }
        } else {
            for (int c = lid; c < cols; c += 128) {
                const float v = static_cast<float>(x_row[c]);
                o_row[c] = static_cast<f16>((row_max > -INFINITY) ? (sycl::exp(v - row_max) * inv_sum) : 0.0f);
            }
        }
    }
};

// RoPE F16 in-place (half-rotation, WG=128)
struct RopeF16QKKernel {
    f16* q;
    f16* k;
    int seq_len;
    int num_heads_q;
    int num_heads_kv;
    int head_dim;
    int rotary_dim;
    int start_pos;
    float theta;

    void operator()(sycl::nd_item<1> it) const {
        const int half_rot = rotary_dim / 2;
        const int total_heads = num_heads_q + num_heads_kv;
        const int total_pairs = seq_len * total_heads * half_rot;
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= total_pairs) return;

        const int d = idx % half_rot;
        const int tmp = idx / half_rot;
        const int h_all = tmp % total_heads;
        const int s = tmp / total_heads;

        const float pos = static_cast<float>(start_pos + s);
        const float exp_arg = (2.0f * static_cast<float>(d)) / static_cast<float>(rotary_dim);
        const float angle = pos / sycl::pow(theta, exp_arg);
        const float c = sycl::cos(angle);
        const float sn = sycl::sin(angle);

        f16* ptr = nullptr;
        if (h_all < num_heads_q) {
            ptr = q + (static_cast<size_t>(s) * num_heads_q + h_all) * head_dim;
        } else {
            const int hk = h_all - num_heads_q;
            ptr = k + (static_cast<size_t>(s) * num_heads_kv + hk) * head_dim;
        }
        const float x0 = static_cast<float>(ptr[d]);
        const float x1 = static_cast<float>(ptr[d + half_rot]);
        ptr[d] = static_cast<f16>(x0 * c - x1 * sn);
        ptr[d + half_rot] = static_cast<f16>(x1 * c + x0 * sn);
    }
};

struct RopeF16QOnlyKernel {
    f16* q;
    int seq_len;
    int num_heads_q;
    int head_dim;
    int rotary_dim;
    int start_pos;
    float theta;

    void operator()(sycl::nd_item<1> it) const {
        const int half_rot = rotary_dim / 2;
        const int total_pairs = seq_len * num_heads_q * half_rot;
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= total_pairs) return;

        const int d = idx % half_rot;
        const int tmp = idx / half_rot;
        const int h = tmp % num_heads_q;
        const int s = tmp / num_heads_q;

        const float pos = static_cast<float>(start_pos + s);
        const float exp_arg = (2.0f * static_cast<float>(d)) / static_cast<float>(rotary_dim);
        const float angle = pos / sycl::pow(theta, exp_arg);
        const float c = sycl::cos(angle);
        const float sn = sycl::sin(angle);

        f16* ptr = q + (static_cast<size_t>(s) * num_heads_q + h) * head_dim;
        const float x0 = static_cast<float>(ptr[d]);
        const float x1 = static_cast<float>(ptr[d + half_rot]);
        ptr[d] = static_cast<f16>(x0 * c - x1 * sn);
        ptr[d + half_rot] = static_cast<f16>(x1 * c + x0 * sn);
    }
};

// SDPA Decode F16 (GQA + round-robin K/V scan, F32 online softmax, WG=128 <= 128!)
template <int HeadDim, int Split, int Unroll, bool AlignedSeq>
struct SdpaDecodeF16Order1Kernel {
    static constexpr int kLanes = 32;
    static constexpr int kPerLane = HeadDim / kLanes;
    static constexpr int kWG = kLanes * Split; // 32 * 4 = 128 <= 128!
    static constexpr int kShareFloats = 2 * Unroll * kLanes * Split;
    static constexpr int kPartStride = 2 + kPerLane;
    static constexpr int kPartFloats = Split * kLanes * kPartStride;

    const f16* Q;
    const f16* K;
    const f16* V;
    f16* O;
    int num_heads;
    int num_kv_heads;
    int seq_len;
    int kv_stride;
    float scale;

    void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto shares_ptr =
            sycl::ext::oneapi::group_local_memory_for_overwrite<float[kShareFloats]>(grp);
        auto parts_ptr =
            sycl::ext::oneapi::group_local_memory_for_overwrite<float[kPartFloats]>(grp);
        float* shares = &((*shares_ptr)[0]);
        float* parts = &((*parts_ptr)[0]);

        const int lid = static_cast<int>(it.get_local_linear_id());
        const int bh = static_cast<int>(it.get_group(0));
        const int slice = lid / kLanes;
        const int lane = lid % kLanes;
        const int d0 = lane * kPerLane;

        const int b = bh / num_heads;
        const int h = bh % num_heads;
        const int heads_per_kv = num_heads / num_kv_heads;
        const int kv_bh = b * num_kv_heads + (h / heads_per_kv);

        using kv_vec = sycl::vec<f16, kPerLane>;
        using acc_vec = sycl::vec<float, kPerLane>;
        using dot4 = sycl::vec<float, 4>;

        const f16* qp = Q + static_cast<size_t>(bh) * HeadDim;
        const f16* kp = K + static_cast<size_t>(kv_bh) * kv_stride * HeadDim;
        const f16* vp = V + static_cast<size_t>(kv_bh) * kv_stride * HeadDim;

        const acc_vec qv =
            (*reinterpret_cast<const kv_vec*>(qp + d0)).template convert<float>();

        acc_vec acc(0.0f);
        float m = -INFINITY;
        float l = 0.0f;

        const int nblk = AlignedSeq
                             ? (seq_len / (Split * Unroll))
                             : ((seq_len + Split * Unroll - 1) / (Split * Unroll));

        acc_vec kA[Unroll];
        acc_vec vA[Unroll];

        for (int blk = 0; blk < nblk; ++blk) {
            const size_t base_key = static_cast<size_t>(slice + blk * Split) * Unroll;
            if constexpr (AlignedSeq) {
#pragma unroll
                for (int u = 0; u < Unroll; ++u) {
                    const size_t key = base_key + u;
                    kA[u] = (*reinterpret_cast<const kv_vec*>(kp + key * HeadDim + d0))
                                .template convert<float>();
                }
#pragma unroll
                for (int u = 0; u < Unroll; ++u) {
                    const size_t key = base_key + u;
                    vA[u] = (*reinterpret_cast<const kv_vec*>(vp + key * HeadDim + d0))
                                .template convert<float>();
                }
            } else {
#pragma unroll
                for (int u = 0; u < Unroll; ++u) {
                    const size_t key = base_key + u;
                    if (key < static_cast<size_t>(seq_len)) {
                        kA[u] = (*reinterpret_cast<const kv_vec*>(kp + key * HeadDim + d0))
                                    .template convert<float>();
                        vA[u] = (*reinterpret_cast<const kv_vec*>(vp + key * HeadDim + d0))
                                    .template convert<float>();
                    } else {
                        kA[u] = acc_vec(0.0f);
                        vA[u] = acc_vec(0.0f);
                    }
                }
            }

            float dots[Unroll];
#pragma unroll
            for (int u = 0; u < Unroll; ++u) {
                if constexpr (kPerLane == 2) {
                    dots[u] = kA[u][0] * qv[0] + kA[u][1] * qv[1];
                } else if constexpr (kPerLane == 4) {
                    dots[u] = sycl::dot(kA[u], qv);
                } else {
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < kPerLane; ++j) s += kA[u][j] * qv[j];
                    dots[u] = s;
                }
            }

            const int sbase = (slice * 2 + (blk & 1)) * Unroll * kLanes;
#pragma unroll
            for (int u = 0; u < Unroll; ++u) {
                shares[sbase + u * kLanes + lane] = dots[u] * scale;
            }
            sycl::group_barrier(grp);

#pragma unroll
            for (int u = 0; u < Unroll; ++u) {
                const float* row = &shares[sbase + u * kLanes];
                dot4 s4(0.0f);
#pragma unroll
                for (int j = 0; j < kLanes / 4; ++j) {
                    s4 += (*reinterpret_cast<const dot4*>(row + 4 * j));
                }
                float dval = (s4.x() + s4.y()) + (s4.z() + s4.w());
                if constexpr (!AlignedSeq) {
                    if (base_key + u >= static_cast<size_t>(seq_len)) {
                        dval = -INFINITY;
                    }
                }
                dots[u] = dval;
            }

            float block_max = dots[0];
#pragma unroll
            for (int u = 1; u < Unroll; ++u) block_max = sycl::fmax(block_max, dots[u]);

            if constexpr (AlignedSeq) {
                const float m_new = sycl::fmax(m, block_max);
                const float alpha = sycl::exp(m - m_new);
                l *= alpha;
                acc *= alpha;
#pragma unroll
                for (int u = 0; u < Unroll; ++u) {
                    const float p = sycl::exp(dots[u] - m_new);
                    l += p;
                    acc += vA[u] * p;
                }
                m = m_new;
            } else {
                if (block_max > -INFINITY) {
                    const float m_new = sycl::fmax(m, block_max);
                    const float alpha = (m > -INFINITY) ? sycl::exp(m - m_new) : 0.0f;
                    l *= alpha;
                    acc *= alpha;
#pragma unroll
                    for (int u = 0; u < Unroll; ++u) {
                        const float p = (dots[u] > -INFINITY) ? sycl::exp(dots[u] - m_new) : 0.0f;
                        l += p;
                        acc += vA[u] * p;
                    }
                    m = m_new;
                }
            }
        }

        {
            const int slot = (slice * kLanes + lane) * kPartStride;
            parts[slot + 0] = m;
            parts[slot + 1] = l;
#pragma unroll
            for (int j = 0; j < kPerLane; ++j) parts[slot + 2 + j] = acc[j];
        }
        sycl::group_barrier(grp);

        if (slice == 0) {
            float M_all = -INFINITY;
            for (int s = 0; s < Split; ++s) {
                M_all = sycl::fmax(M_all, parts[(s * kLanes + lane) * kPartStride]);
            }
            acc_vec acc_all(0.0f);
            float l_all = 0.0f;
            for (int s = 0; s < Split; ++s) {
                const float* p = &parts[(s * kLanes + lane) * kPartStride];
                if (p[1] > 0.0f && p[0] > -INFINITY) {
                    const float w = sycl::exp(p[0] - M_all);
                    l_all += p[1] * w;
#pragma unroll
                    for (int j = 0; j < kPerLane; ++j) acc_all[j] += p[2 + j] * w;
                }
            }
            const acc_vec out = (l_all > 0.0f) ? (acc_all / l_all) : acc_vec(0.0f);
            *reinterpret_cast<kv_vec*>(O + static_cast<size_t>(bh) * HeadDim + d0) =
                out.template convert<f16>();
        }
    }
};

struct SdpaDecodeF16GenericKernel {
    const f16* Q;
    const f16* K;
    const f16* V;
    f16* O;
    int num_heads;
    int num_kv_heads;
    int head_dim;
    int seq_len;
    int kv_stride;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(grp);
        const int bh = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        constexpr int kWG = 128;

        const int b = bh / num_heads;
        const int h = bh % num_heads;
        const int kv_bh = b * num_kv_heads + (h / (num_heads / num_kv_heads));
        const f16* qp = Q + static_cast<size_t>(bh) * head_dim;
        const f16* kp = K + static_cast<size_t>(kv_bh) * kv_stride * head_dim;
        const f16* vp = V + static_cast<size_t>(kv_bh) * kv_stride * head_dim;
        f16* op = O + static_cast<size_t>(bh) * head_dim;

        float lmax = -INFINITY;
        for (int t = lid; t < seq_len; t += kWG) {
            const f16* kt = kp + static_cast<size_t>(t) * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot += static_cast<float>(qp[d]) * static_cast<float>(kt[d]);
            }
            lmax = sycl::fmax(lmax, dot * scale);
        }
        float sg_max = sycl::reduce_over_group(sg, lmax, sycl::maximum<float>{});
        if (lane == 0) (*smem)[sg_id] = sg_max;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            const float val = (lane < 8) ? (*smem)[lane] : -INFINITY;
            float gmax = sycl::reduce_over_group(sg, val, sycl::maximum<float>{});
            if (lane == 0) (*smem)[0] = gmax;
        }
        sycl::group_barrier(grp);
        const float max_logit = (*smem)[0];
        sycl::group_barrier(grp);

        float lsum = 0.0f;
        if (max_logit > -INFINITY) {
            for (int t = lid; t < seq_len; t += kWG) {
                const f16* kt = kp + static_cast<size_t>(t) * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<float>(qp[d]) * static_cast<float>(kt[d]);
                }
                lsum += sycl::exp(dot * scale - max_logit);
            }
        }
        float sg_sum = sycl::reduce_over_group(sg, lsum, sycl::plus<float>{});
        if (lane == 0) (*smem)[sg_id] = sg_sum;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            const float val = (lane < 8) ? (*smem)[lane] : 0.0f;
            float gsum = sycl::reduce_over_group(sg, val, sycl::plus<float>{});
            if (lane == 0) (*smem)[0] = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        }
        sycl::group_barrier(grp);
        const float inv_sum = (*smem)[0];

        for (int d = lid; d < head_dim; d += kWG) {
            float acc = 0.0f;
            if (max_logit > -INFINITY && inv_sum > 0.0f) {
                for (int t = 0; t < seq_len; ++t) {
                    const f16* kt = kp + static_cast<size_t>(t) * head_dim;
                    float dot = 0.0f;
                    for (int k = 0; k < head_dim; ++k) {
                        dot += static_cast<float>(qp[k]) * static_cast<float>(kt[k]);
                    }
                    const float p = sycl::exp(dot * scale - max_logit) * inv_sum;
                    acc += p * static_cast<float>(vp[static_cast<size_t>(t) * head_dim + d]);
                }
            }
            op[d] = static_cast<f16>(acc);
        }
    }
};

// FP16 Elementwise kernels (WG=128 <= 128)
struct ResidualAddF16Kernel {
    const f16* x;
    const f16* res;
    f16* out;
    int total;
    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= total) return;
        out[idx] = static_cast<f16>(static_cast<float>(x[idx]) + static_cast<float>(res[idx]));
    }
};

struct MulF16Kernel {
    const f16* a;
    const f16* b;
    f16* out;
    int total;
    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= total) return;
        out[idx] = static_cast<f16>(static_cast<float>(a[idx]) * static_cast<float>(b[idx]));
    }
};

struct BiasAddF16Kernel {
    const f16* x;
    const f16* bias;
    f16* out;
    int total;
    int cols;
    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= total) return;
        out[idx] = static_cast<f16>(static_cast<float>(x[idx]) + static_cast<float>(bias[idx % cols]));
    }
};

struct SiLUF16Kernel {
    const f16* x;
    f16* out;
    int total;
    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= total) return;
        const float v = static_cast<float>(x[idx]);
        out[idx] = static_cast<f16>(v / (1.0f + sycl::exp(-v)));
    }
};

struct GELUF16Kernel {
    const f16* x;
    f16* out;
    int total;
    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= total) return;
        const float v = static_cast<float>(x[idx]);
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        const float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
        out[idx] = static_cast<f16>(0.5f * v * (1.0f + sycl::tanh(inner)));
    }
};

// =========================================================================
template <int StaticRows>
std::string append_gemv_f16_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& W_nk, const TensorView& x,
                                 const TensorView& y, int rows) {
    const f16* wp = W_nk.ptr<f16>();
    const f16* xp = x.ptr<f16>();
    f16* yp = y.ptr<f16>();
    const int N = static_cast<int>(W_nk.shape[0]);
    const int K = static_cast<int>(W_nk.shape[1]);
    const std::string key = "gemv_f16_r" + std::to_string(StaticRows);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<GemvF16Kernel<StaticRows>>(ctx, key, 6).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(wp), &wp), "gemv_f16 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(xp), &xp), "gemv_f16 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(yp), &yp), "gemv_f16 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(N), &N), "gemv_f16 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(K), &K), "gemv_f16 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(rows), &rows), "gemv_f16 arg5");
    const uint32_t wgs = static_cast<uint32_t>((N + 7) / 8);
    ze_check(zeKernelSetGroupSize(zk, 128, 1, 1), "setGroupSize(gemv_f16)");
    ze_group_count_t disp{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &disp, nullptr, 0, nullptr),
             "append(gemv_f16)");
    return key;
}

struct DecodeF16Meta {
    int B = 1;
    int head_dim = 0;
    int kv_stride = 0;
    float scale = 0.0f;
};

DecodeF16Meta validate_sdpa_decode_f16(const TensorView& Q, const TensorView& K,
                                       const TensorView& V, const TensorView& Out,
                                       int num_heads, int num_kv_heads,
                                       int seq_len, int max_seq_len, float scale) {
    if (!Q.valid() || !K.valid() || !V.valid() || !Out.valid() ||
        Q.dtype != DType::F16 || K.dtype != DType::F16 ||
        V.dtype != DType::F16 || Out.dtype != DType::F16) {
        throw AurexException("sdpa_decode_f16 requires valid F16 Q, K, V, Out");
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0 || seq_len <= 0) {
        throw AurexException("sdpa_decode_f16 invalid head/seq configuration");
    }
    DecodeF16Meta meta;
    if (Q.ndim == 3) {
        meta.B = static_cast<int>(Q.shape[0]);
        meta.head_dim = static_cast<int>(Q.shape[2]);
    } else if (Q.ndim == 2) {
        meta.B = static_cast<int>(Q.shape[0]);
        meta.head_dim = static_cast<int>(Q.shape[1] / num_heads);
    } else {
        throw AurexException("sdpa_decode_f16 Q must be 2D [B, H*D] or 3D [B, H, D]");
    }
    if (meta.head_dim <= 0) {
        throw AurexException("sdpa_decode_f16 invalid head_dim");
    }
    if (max_seq_len > 0) {
        meta.kv_stride = max_seq_len;
    } else if (K.ndim == 4) {
        meta.kv_stride = static_cast<int>(K.shape[2]);
    } else if (K.ndim == 3) {
        meta.kv_stride = static_cast<int>(K.shape[1]);
    } else {
        meta.kv_stride = seq_len;
    }
    if (meta.kv_stride < seq_len) {
        throw AurexException("sdpa_decode_f16 kv_stride < seq_len");
    }
    meta.scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(meta.head_dim)));
    return meta;
}

template <int HeadDim, int Split, int Unroll, bool AlignedSeq>
void launch_decode_f16_order1_eager(Context& ctx, const TensorView& Q,
                                    const TensorView& K, const TensorView& V,
                                    const TensorView& Out, int bh_total,
                                    int num_heads, int num_kv_heads,
                                    int seq_len, int kv_stride, float scale) {
    using KT = SdpaDecodeF16Order1Kernel<HeadDim, Split, Unroll, AlignedSeq>;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(bh_total) * KT::kWG),
                          sycl::range<1>(KT::kWG)),
        KT{Q.ptr<f16>(), K.ptr<f16>(), V.ptr<f16>(), Out.ptr<f16>(),
           num_heads, num_kv_heads, seq_len, kv_stride, scale});
}

template <int HeadDim, int Split, int Unroll, bool AlignedSeq>
std::string append_decode_f16_order1_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& Q, const TensorView& K,
                                        const TensorView& V, const TensorView& Out,
                                        int bh_total, int num_heads, int num_kv_heads,
                                        int seq_len, int kv_stride, float scale) {
    using KT = SdpaDecodeF16Order1Kernel<HeadDim, Split, Unroll, AlignedSeq>;
    const std::string key = "sdpa_decode_f16_o1_d" + std::to_string(HeadDim) + "_s" +
                            std::to_string(Split) + (AlignedSeq ? "_aligned" : "_tail");
    const f16* qp = Q.ptr<f16>();
    const f16* kp = K.ptr<f16>();
    const f16* vp = V.ptr<f16>();
    f16* op = Out.ptr<f16>();
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(qp), &qp), "sdpa_f16 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(kp), &kp), "sdpa_f16 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(vp), &vp), "sdpa_f16 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "sdpa_f16 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_heads), &num_heads), "sdpa_f16 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_kv_heads), &num_kv_heads), "sdpa_f16 arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(seq_len), &seq_len), "sdpa_f16 arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(kv_stride), &kv_stride), "sdpa_f16 arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(scale), &scale), "sdpa_f16 arg8");
    ze_check(zeKernelSetGroupSize(zk, KT::kWG, 1, 1), "setGroupSize(sdpa_decode_f16)");
    ze_group_count_t disp{static_cast<uint32_t>(bh_total), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &disp, nullptr, 0, nullptr),
             "append(sdpa_decode_f16)");
    return key;
}

} // namespace

// =========================================================================
// Public Eager APIs (namespace aurex)
// =========================================================================

void gemv_f16(Context& ctx, const TensorView& W_nk, const TensorView& x,
              const TensorView& y) {
    if (!W_nk.valid() || !x.valid() || !y.valid() || W_nk.ndim != 2 ||
        W_nk.dtype != DType::F16 || x.dtype != DType::F16 || y.dtype != DType::F16) {
        throw AurexException("gemv_f16 requires valid F16 W[N,K], x, y");
    }
    const int N = static_cast<int>(W_nk.shape[0]);
    const int K = static_cast<int>(W_nk.shape[1]);
    const int rows = (x.ndim == 1) ? 1 : static_cast<int>(x.shape[0]);
    constexpr int wg = 128;
    const int wgs = (N + 7) / 8;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg));
    if (rows == 1) {
        ctx.sycl_queue().parallel_for(ndr, GemvF16Kernel<1>{W_nk.ptr<f16>(), x.ptr<f16>(), y.ptr<f16>(), N, K, 1});
    } else if (rows == 2) {
        ctx.sycl_queue().parallel_for(ndr, GemvF16Kernel<2>{W_nk.ptr<f16>(), x.ptr<f16>(), y.ptr<f16>(), N, K, 2});
    } else if (rows == 3) {
        ctx.sycl_queue().parallel_for(ndr, GemvF16Kernel<3>{W_nk.ptr<f16>(), x.ptr<f16>(), y.ptr<f16>(), N, K, 3});
    } else if (rows == 4) {
        ctx.sycl_queue().parallel_for(ndr, GemvF16Kernel<4>{W_nk.ptr<f16>(), x.ptr<f16>(), y.ptr<f16>(), N, K, 4});
    } else {
        ctx.sycl_queue().parallel_for(ndr, GemvF16Kernel<0>{W_nk.ptr<f16>(), x.ptr<f16>(), y.ptr<f16>(), N, K, rows});
    }
}

void rmsnorm_f16(Context& ctx, const TensorView& x, const TensorView& weight,
                 const TensorView& out, float eps) {
    if (!x.valid() || !weight.valid() || !out.valid() || x.ndim != 2 || out.ndim != 2 ||
        x.dtype != DType::F16 || weight.dtype != DType::F16 || out.dtype != DType::F16) {
        throw AurexException("rmsnorm_f16 requires valid 2D F16 x, out and 1D F16 weight");
    }
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    constexpr int wg = 64;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * wg), sycl::range<1>(wg)),
        RmsNormF16Kernel{x.ptr<f16>(), weight.ptr<f16>(), out.ptr<f16>(), cols, eps});
}

void fused_add_rmsnorm_f16(Context& ctx, const TensorView& x,
                           const TensorView& residual, const TensorView& weight,
                           const TensorView& y_sum_out, const TensorView& norm_out,
                           float eps) {
    if (!x.valid() || !residual.valid() || !weight.valid() ||
        !y_sum_out.valid() || !norm_out.valid() || x.dtype != DType::F16 ||
        residual.dtype != DType::F16 || weight.dtype != DType::F16 ||
        y_sum_out.dtype != DType::F16 || norm_out.dtype != DType::F16) {
        throw AurexException("fused_add_rmsnorm_f16 invalid tensor arguments");
    }
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    constexpr int wg = 64;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * wg), sycl::range<1>(wg)),
        FusedAddRmsNormF16Kernel{x.ptr<f16>(), residual.ptr<f16>(), weight.ptr<f16>(),
                                 y_sum_out.ptr<f16>(), norm_out.ptr<f16>(), cols, eps});
}

void layernorm_f16(Context& ctx, const TensorView& x,
                   const TensorView* weight, const TensorView* bias,
                   const TensorView& out, float eps) {
    if (!x.valid() || !out.valid() || x.ndim != 2 || out.ndim != 2 ||
        x.dtype != DType::F16 || out.dtype != DType::F16 ||
        x.shape[0] != out.shape[0] || x.shape[1] != out.shape[1]) {
        throw AurexException("layernorm_f16 requires valid 2D F16 x and out");
    }
    const bool has_w = (weight && weight->valid());
    const bool has_b = (bias && bias->valid());
    if (has_w && (weight->dtype != DType::F16 || weight->numel() < x.shape[1])) {
        throw AurexException("layernorm_f16 invalid F16 weight");
    }
    if (has_b && (bias->dtype != DType::F16 || bias->numel() < x.shape[1])) {
        throw AurexException("layernorm_f16 invalid F16 bias");
    }
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    constexpr int wg = 128;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * wg), sycl::range<1>(wg));
    if (has_w && has_b) {
        ctx.sycl_queue().parallel_for(ndr, LayerNormF16WB{x.ptr<f16>(), weight->ptr<f16>(), bias->ptr<f16>(), out.ptr<f16>(), cols, eps});
    } else if (has_w) {
        ctx.sycl_queue().parallel_for(ndr, LayerNormF16WOnly{x.ptr<f16>(), weight->ptr<f16>(), out.ptr<f16>(), cols, eps});
    } else if (has_b) {
        ctx.sycl_queue().parallel_for(ndr, LayerNormF16BOnly{x.ptr<f16>(), bias->ptr<f16>(), out.ptr<f16>(), cols, eps});
    } else {
        ctx.sycl_queue().parallel_for(ndr, LayerNormF16NoWB{x.ptr<f16>(), out.ptr<f16>(), cols, eps});
    }
}

void softmax_f16(Context& ctx, const TensorView& x, const TensorView& out) {
    if (!x.valid() || !out.valid() || x.ndim != 2 || out.ndim != 2 ||
        x.dtype != DType::F16 || out.dtype != DType::F16 ||
        x.shape[0] != out.shape[0] || x.shape[1] != out.shape[1]) {
        throw AurexException("softmax_f16 requires valid 2D F16 x and out");
    }
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    constexpr int wg = 128;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * wg), sycl::range<1>(wg)),
        SoftmaxF16Kernel{x.ptr<f16>(), out.ptr<f16>(), cols});
}

void rope_f16(Context& ctx, const TensorView& q, const TensorView* k,
              int num_heads_q, int num_heads_kv,
              int head_dim, int rotary_dim, int start_pos, float theta) {
    if (!q.valid() || q.dtype != DType::F16 || num_heads_q <= 0 ||
        head_dim <= 0 || rotary_dim <= 0 || (rotary_dim & 1) != 0 || rotary_dim > head_dim) {
        throw AurexException("rope_f16 invalid arguments");
    }
    const int seq_len = static_cast<int>(q.shape[0]);
    const int half_rot = rotary_dim / 2;
    constexpr int wg = 128;
    if (k && k->valid() && num_heads_kv > 0) {
        if (k->dtype != DType::F16) throw AurexException("rope_f16 k must be F16");
        const int total = seq_len * (num_heads_q + num_heads_kv) * half_rot;
        const int wgs = (total + wg - 1) / wg;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
            RopeF16QKKernel{q.ptr<f16>(), k->ptr<f16>(), seq_len, num_heads_q,
                            num_heads_kv, head_dim, rotary_dim, start_pos, theta});
    } else {
        const int total = seq_len * num_heads_q * half_rot;
        const int wgs = (total + wg - 1) / wg;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
            RopeF16QOnlyKernel{q.ptr<f16>(), seq_len, num_heads_q, head_dim,
                               rotary_dim, start_pos, theta});
    }
}

void sdpa_decode_f16(Context& ctx, const TensorView& Q,
                     const TensorView& K_cache, const TensorView& V_cache,
                     const TensorView& Out,
                     int num_heads, int num_kv_heads,
                     int seq_len, int max_seq_len, float scale) {
    const auto meta = validate_sdpa_decode_f16(Q, K_cache, V_cache, Out, num_heads,
                                               num_kv_heads, seq_len, max_seq_len, scale);
    const int bh_total = meta.B * num_heads;

    if (meta.head_dim == 128) {
        if ((seq_len % 32) == 0) {
            launch_decode_f16_order1_eager<128, 4, 8, true>(
                ctx, Q, K_cache, V_cache, Out, bh_total, num_heads, num_kv_heads,
                seq_len, meta.kv_stride, meta.scale);
        } else {
            launch_decode_f16_order1_eager<128, 4, 8, false>(
                ctx, Q, K_cache, V_cache, Out, bh_total, num_heads, num_kv_heads,
                seq_len, meta.kv_stride, meta.scale);
        }
        return;
    }
    if (meta.head_dim == 64) {
        if ((seq_len % 32) == 0) {
            launch_decode_f16_order1_eager<64, 4, 8, true>(
                ctx, Q, K_cache, V_cache, Out, bh_total, num_heads, num_kv_heads,
                seq_len, meta.kv_stride, meta.scale);
        } else {
            launch_decode_f16_order1_eager<64, 4, 8, false>(
                ctx, Q, K_cache, V_cache, Out, bh_total, num_heads, num_kv_heads,
                seq_len, meta.kv_stride, meta.scale);
        }
        return;
    }
    if (meta.head_dim == 256) {
        if ((seq_len % 16) == 0) {
            launch_decode_f16_order1_eager<256, 4, 4, true>(
                ctx, Q, K_cache, V_cache, Out, bh_total, num_heads, num_kv_heads,
                seq_len, meta.kv_stride, meta.scale);
        } else {
            launch_decode_f16_order1_eager<256, 4, 4, false>(
                ctx, Q, K_cache, V_cache, Out, bh_total, num_heads, num_kv_heads,
                seq_len, meta.kv_stride, meta.scale);
        }
        return;
    }

    constexpr int wg = 128;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(bh_total) * wg), sycl::range<1>(wg)),
        SdpaDecodeF16GenericKernel{Q.ptr<f16>(), K_cache.ptr<f16>(), V_cache.ptr<f16>(),
                                   Out.ptr<f16>(), num_heads, num_kv_heads,
                                   meta.head_dim, seq_len, meta.kv_stride, meta.scale});
}

void residual_add_f16(Context& ctx, const TensorView& x,
                      const TensorView& residual, const TensorView& out) {
    if (!x.valid() || !residual.valid() || !out.valid() ||
        x.dtype != DType::F16 || residual.dtype != DType::F16 || out.dtype != DType::F16) {
        throw AurexException("residual_add_f16 requires valid F16 tensors");
    }
    const int total = static_cast<int>(x.numel());
    constexpr int wg = 128;
    const int wgs = (total + wg - 1) / wg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        ResidualAddF16Kernel{x.ptr<f16>(), residual.ptr<f16>(), out.ptr<f16>(), total});
}

void mul_f16(Context& ctx, const TensorView& a, const TensorView& b,
             const TensorView& out) {
    if (!a.valid() || !b.valid() || !out.valid() ||
        a.dtype != DType::F16 || b.dtype != DType::F16 || out.dtype != DType::F16) {
        throw AurexException("mul_f16 requires valid F16 tensors");
    }
    const int total = static_cast<int>(a.numel());
    constexpr int wg = 128;
    const int wgs = (total + wg - 1) / wg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        MulF16Kernel{a.ptr<f16>(), b.ptr<f16>(), out.ptr<f16>(), total});
}

void bias_add_f16(Context& ctx, const TensorView& x, const TensorView& bias,
                  const TensorView& out) {
    if (!x.valid() || !bias.valid() || !out.valid() ||
        x.dtype != DType::F16 || bias.dtype != DType::F16 || out.dtype != DType::F16) {
        throw AurexException("bias_add_f16 requires valid F16 tensors");
    }
    const int total = static_cast<int>(x.numel());
    const int cols = (x.ndim >= 2) ? static_cast<int>(x.shape[x.ndim - 1]) : static_cast<int>(bias.numel());
    constexpr int wg = 128;
    const int wgs = (total + wg - 1) / wg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        BiasAddF16Kernel{x.ptr<f16>(), bias.ptr<f16>(), out.ptr<f16>(), total, cols});
}

void silu_f16(Context& ctx, const TensorView& x, const TensorView& out) {
    if (!x.valid() || !out.valid() || x.dtype != DType::F16 || out.dtype != DType::F16) {
        throw AurexException("silu_f16 requires valid F16 tensors");
    }
    const int total = static_cast<int>(x.numel());
    constexpr int wg = 128;
    const int wgs = (total + wg - 1) / wg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        SiLUF16Kernel{x.ptr<f16>(), out.ptr<f16>(), total});
}

void gelu_f16(Context& ctx, const TensorView& x, const TensorView& out) {
    if (!x.valid() || !out.valid() || x.dtype != DType::F16 || out.dtype != DType::F16) {
        throw AurexException("gelu_f16 requires valid F16 tensors");
    }
    const int total = static_cast<int>(x.numel());
    constexpr int wg = 128;
    const int wgs = (total + wg - 1) / wg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        GELUF16Kernel{x.ptr<f16>(), out.ptr<f16>(), total});
}

// =========================================================================
// Native Level Zero Command List Emitters (namespace aurex::detail)
// =========================================================================
namespace l0 {

std::string append_gemv_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& W_nk, const TensorView& x,
                               const TensorView& y) {
    if (!cmd_list) throw AurexException("append_gemv_f16_l0: null cmd_list");
    if (!W_nk.valid() || !x.valid() || !y.valid() || W_nk.ndim != 2 ||
        W_nk.dtype != DType::F16 || x.dtype != DType::F16 || y.dtype != DType::F16) {
        throw AurexException("append_gemv_f16_l0 requires valid F16 W[N,K], x, y");
    }
    const int rows = (x.ndim == 1) ? 1 : static_cast<int>(x.shape[0]);
    if (rows == 1) return append_gemv_f16_impl<1>(ctx, cmd_list, W_nk, x, y, 1);
    if (rows == 2) return append_gemv_f16_impl<2>(ctx, cmd_list, W_nk, x, y, 2);
    if (rows == 3) return append_gemv_f16_impl<3>(ctx, cmd_list, W_nk, x, y, 3);
    if (rows == 4) return append_gemv_f16_impl<4>(ctx, cmd_list, W_nk, x, y, 4);
    return append_gemv_f16_impl<0>(ctx, cmd_list, W_nk, x, y, rows);
}

std::string append_rmsnorm_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& x, const TensorView& weight,
                                  const TensorView& out, float eps) {
    if (!cmd_list || !x.valid() || !weight.valid() || !out.valid() ||
        x.ndim != 2 || out.ndim != 2 ||
        x.dtype != DType::F16 || weight.dtype != DType::F16 || out.dtype != DType::F16 ||
        x.shape[0] <= 0 || x.shape[1] <= 0 ||
        out.shape[0] != x.shape[0] || out.shape[1] != x.shape[1] ||
        weight.numel() < x.shape[1]) {
        throw AurexException("append_rmsnorm_f16_l0: invalid arguments");
    }
    const f16* xp = x.ptr<f16>();
    const f16* wp = weight.ptr<f16>();
    f16* op = out.ptr<f16>();
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<RmsNormF16Kernel>(ctx, "rmsnorm_f16", 5).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "rms_f16 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "rms_f16 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "rms_f16 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(cols), &cols), "rms_f16 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(eps), &eps), "rms_f16 arg4");
    ze_check(zeKernelSetGroupSize(zk, 64, 1, 1), "setGroupSize(rmsnorm_f16)");
    ze_group_count_t disp{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &disp, nullptr, 0, nullptr),
             "append(rmsnorm_f16)");
    return "rmsnorm_f16";
}

std::string append_fused_add_rmsnorm_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                            const TensorView& x,
                                            const TensorView& residual,
                                            const TensorView& weight,
                                            const TensorView& y_sum_out,
                                            const TensorView& norm_out,
                                            float eps) {
    if (!cmd_list || !x.valid() || !residual.valid() || !weight.valid() ||
        !y_sum_out.valid() || !norm_out.valid() ||
        x.ndim != 2 || residual.ndim != 2 || y_sum_out.ndim != 2 || norm_out.ndim != 2 ||
        x.dtype != DType::F16 || residual.dtype != DType::F16 || weight.dtype != DType::F16 ||
        y_sum_out.dtype != DType::F16 || norm_out.dtype != DType::F16 ||
        x.shape[0] <= 0 || x.shape[1] <= 0 ||
        residual.shape[0] != x.shape[0] || residual.shape[1] != x.shape[1] ||
        y_sum_out.shape[0] != x.shape[0] || y_sum_out.shape[1] != x.shape[1] ||
        norm_out.shape[0] != x.shape[0] || norm_out.shape[1] != x.shape[1] ||
        weight.numel() < x.shape[1]) {
        throw AurexException("append_fused_add_rmsnorm_f16_l0: invalid arguments");
    }
    const f16* xp = x.ptr<f16>();
    const f16* rp = residual.ptr<f16>();
    const f16* wp = weight.ptr<f16>();
    f16* yp = y_sum_out.ptr<f16>();
    f16* np = norm_out.ptr<f16>();
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<FusedAddRmsNormF16Kernel>(ctx, "fused_add_rmsnorm_f16", 7)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "frms_f16 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(rp), &rp), "frms_f16 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(wp), &wp), "frms_f16 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(yp), &yp), "frms_f16 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(np), &np), "frms_f16 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(cols), &cols), "frms_f16 arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(eps), &eps), "frms_f16 arg6");
    ze_check(zeKernelSetGroupSize(zk, 64, 1, 1), "setGroupSize(fused_add_rmsnorm_f16)");
    ze_group_count_t disp{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &disp, nullptr, 0, nullptr),
             "append(fused_add_rmsnorm_f16)");
    return "fused_add_rmsnorm_f16";
}

std::string append_layernorm_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& x,
                                    const TensorView* weight,
                                    const TensorView* bias,
                                    const TensorView& out, float eps) {
    if (!cmd_list || !x.valid() || !out.valid() || x.ndim != 2 || out.ndim != 2 ||
        x.dtype != DType::F16 || out.dtype != DType::F16 ||
        x.shape[0] <= 0 || x.shape[1] <= 0 ||
        x.shape[0] != out.shape[0] || x.shape[1] != out.shape[1]) {
        throw AurexException("append_layernorm_f16_l0: requires valid 2D F16 x and out");
    }
    if (weight && weight->valid() && (weight->dtype != DType::F16 || weight->numel() < x.shape[1])) {
        throw AurexException("append_layernorm_f16_l0: invalid F16 weight");
    }
    if (bias && bias->valid() && (bias->dtype != DType::F16 || bias->numel() < x.shape[1])) {
        throw AurexException("append_layernorm_f16_l0: invalid F16 bias");
    }
    const f16* xp = x.ptr<f16>();
    f16* op = out.ptr<f16>();
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    const bool has_w = (weight && weight->valid());
    const bool has_b = (bias && bias->valid());
    ze_kernel_handle_t zk = nullptr;
    std::string key;
    if (has_w && has_b) {
        const f16* wp = weight->ptr<f16>();
        const f16* bp = bias->ptr<f16>();
        key = "layernorm_f16_wb";
        zk = ctx.kernel_registry().get_or_load<LayerNormF16WB>(ctx, key, 6).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "ln_f16 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "ln_f16 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(bp), &bp), "ln_f16 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "ln_f16 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cols), &cols), "ln_f16 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(eps), &eps), "ln_f16 arg5");
    } else if (has_w) {
        const f16* wp = weight->ptr<f16>();
        key = "layernorm_f16_w";
        zk = ctx.kernel_registry().get_or_load<LayerNormF16WOnly>(ctx, key, 5).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "ln_f16w arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "ln_f16w arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "ln_f16w arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(cols), &cols), "ln_f16w arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(eps), &eps), "ln_f16w arg4");
    } else if (has_b) {
        const f16* bp = bias->ptr<f16>();
        key = "layernorm_f16_b";
        zk = ctx.kernel_registry().get_or_load<LayerNormF16BOnly>(ctx, key, 5).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "ln_f16b arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "ln_f16b arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "ln_f16b arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(cols), &cols), "ln_f16b arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(eps), &eps), "ln_f16b arg4");
    } else {
        key = "layernorm_f16_plain";
        zk = ctx.kernel_registry().get_or_load<LayerNormF16NoWB>(ctx, key, 4).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "ln_f16p arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "ln_f16p arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(cols), &cols), "ln_f16p arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(eps), &eps), "ln_f16p arg3");
    }
    ze_check(zeKernelSetGroupSize(zk, 128, 1, 1), "setGroupSize(layernorm_f16)");
    ze_group_count_t disp{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &disp, nullptr, 0, nullptr),
             "append(layernorm_f16)");
    return key;
}

std::string append_softmax_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& x, const TensorView& out) {
    if (!cmd_list || !x.valid() || !out.valid() || x.ndim != 2 || out.ndim != 2 ||
        x.dtype != DType::F16 || out.dtype != DType::F16 ||
        x.shape[0] <= 0 || x.shape[1] <= 0 ||
        x.shape[0] != out.shape[0] || x.shape[1] != out.shape[1]) {
        throw AurexException("append_softmax_f16_l0: requires valid 2D F16 x and out");
    }
    const f16* xp = x.ptr<f16>();
    f16* op = out.ptr<f16>();
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<SoftmaxF16Kernel>(ctx, "softmax_f16", 3).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "sm_f16 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "sm_f16 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(cols), &cols), "sm_f16 arg2");
    ze_check(zeKernelSetGroupSize(zk, 128, 1, 1), "setGroupSize(softmax_f16)");
    ze_group_count_t disp{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &disp, nullptr, 0, nullptr),
             "append(softmax_f16)");
    return "softmax_f16";
}

std::string append_rope_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& q, const TensorView* k,
                               int num_heads_q, int num_heads_kv,
                               int head_dim, int rotary_dim,
                               int start_pos, float theta) {
    if (!cmd_list || !q.valid() || q.dtype != DType::F16 || q.shape[0] <= 0 ||
        num_heads_q <= 0 || head_dim <= 0 || rotary_dim <= 0 ||
        (rotary_dim & 1) != 0 || rotary_dim > head_dim) {
        throw AurexException("append_rope_f16_l0: invalid arguments");
    }
    if (k && k->valid() && num_heads_kv > 0 && k->dtype != DType::F16) {
        throw AurexException("append_rope_f16_l0: k must be F16");
    }
    f16* qp = q.ptr<f16>();
    const int seq_len = static_cast<int>(q.shape[0]);
    const int half_rot = rotary_dim / 2;
    constexpr uint32_t wg = 128;
    if (k && k->valid() && num_heads_kv > 0) {
        f16* kp = k->ptr<f16>();
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<RopeF16QKKernel>(ctx, "rope_f16_qk", 9).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(qp), &qp), "rope_f16 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(kp), &kp), "rope_f16 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(seq_len), &seq_len), "rope_f16 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(num_heads_q), &num_heads_q), "rope_f16 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_heads_kv), &num_heads_kv), "rope_f16 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(head_dim), &head_dim), "rope_f16 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(rotary_dim), &rotary_dim), "rope_f16 arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(start_pos), &start_pos), "rope_f16 arg7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(theta), &theta), "rope_f16 arg8");
        const uint32_t total = static_cast<uint32_t>(seq_len * (num_heads_q + num_heads_kv) * half_rot);
        const uint32_t wgs = (total + wg - 1) / wg;
        ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(rope_f16_qk)");
        ze_group_count_t disp{wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &disp, nullptr, 0, nullptr),
                 "append(rope_f16_qk)");
        return "rope_f16_qk";
    }
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<RopeF16QOnlyKernel>(ctx, "rope_f16_q", 7).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(qp), &qp), "rope_f16q arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(seq_len), &seq_len), "rope_f16q arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(num_heads_q), &num_heads_q), "rope_f16q arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(head_dim), &head_dim), "rope_f16q arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(rotary_dim), &rotary_dim), "rope_f16q arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(start_pos), &start_pos), "rope_f16q arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(theta), &theta), "rope_f16q arg6");
    const uint32_t total = static_cast<uint32_t>(seq_len * num_heads_q * half_rot);
    const uint32_t wgs = (total + wg - 1) / wg;
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(rope_f16_q)");
    ze_group_count_t disp{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &disp, nullptr, 0, nullptr),
             "append(rope_f16_q)");
    return "rope_f16_q";
}

std::string append_sdpa_decode_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                      const TensorView& Q,
                                      const TensorView& K_cache,
                                      const TensorView& V_cache,
                                      const TensorView& Out,
                                      int num_heads, int num_kv_heads,
                                      int seq_len, int max_seq_len, float scale) {
    const auto meta = validate_sdpa_decode_f16(Q, K_cache, V_cache, Out, num_heads,
                                               num_kv_heads, seq_len, max_seq_len, scale);
    const int bh_total = meta.B * num_heads;

    if (meta.head_dim == 128) {
        if ((seq_len % 32) == 0) {
            return append_decode_f16_order1_l0<128, 4, 8, true>(
                ctx, cmd_list, Q, K_cache, V_cache, Out, bh_total, num_heads,
                num_kv_heads, seq_len, meta.kv_stride, meta.scale);
        }
        return append_decode_f16_order1_l0<128, 4, 8, false>(
            ctx, cmd_list, Q, K_cache, V_cache, Out, bh_total, num_heads,
            num_kv_heads, seq_len, meta.kv_stride, meta.scale);
    }
    if (meta.head_dim == 64) {
        if ((seq_len % 32) == 0) {
            return append_decode_f16_order1_l0<64, 4, 8, true>(
                ctx, cmd_list, Q, K_cache, V_cache, Out, bh_total, num_heads,
                num_kv_heads, seq_len, meta.kv_stride, meta.scale);
        }
        return append_decode_f16_order1_l0<64, 4, 8, false>(
            ctx, cmd_list, Q, K_cache, V_cache, Out, bh_total, num_heads,
            num_kv_heads, seq_len, meta.kv_stride, meta.scale);
    }
    if (meta.head_dim == 256) {
        if ((seq_len % 16) == 0) {
            return append_decode_f16_order1_l0<256, 4, 4, true>(
                ctx, cmd_list, Q, K_cache, V_cache, Out, bh_total, num_heads,
                num_kv_heads, seq_len, meta.kv_stride, meta.scale);
        }
        return append_decode_f16_order1_l0<256, 4, 4, false>(
            ctx, cmd_list, Q, K_cache, V_cache, Out, bh_total, num_heads,
            num_kv_heads, seq_len, meta.kv_stride, meta.scale);
    }

    const f16* qp = Q.ptr<f16>();
    const f16* kp = K_cache.ptr<f16>();
    const f16* vp = V_cache.ptr<f16>();
    f16* op = Out.ptr<f16>();
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<SdpaDecodeF16GenericKernel>(ctx, "sdpa_decode_f16_generic", 10)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(qp), &qp), "sdpa_f16g arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(kp), &kp), "sdpa_f16g arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(vp), &vp), "sdpa_f16g arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "sdpa_f16g arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_heads), &num_heads), "sdpa_f16g arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_kv_heads), &num_kv_heads), "sdpa_f16g arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(meta.head_dim), &meta.head_dim), "sdpa_f16g arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(seq_len), &seq_len), "sdpa_f16g arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(meta.kv_stride), &meta.kv_stride), "sdpa_f16g arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(meta.scale), &meta.scale), "sdpa_f16g arg9");
    ze_check(zeKernelSetGroupSize(zk, 128, 1, 1), "setGroupSize(sdpa_decode_f16_generic)");
    ze_group_count_t disp{static_cast<uint32_t>(bh_total), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &disp, nullptr, 0, nullptr),
             "append(sdpa_decode_f16_generic)");
    return "sdpa_decode_f16_generic";
}

std::string append_residual_add_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& x, const TensorView& residual,
                                       const TensorView& out) {
    if (!cmd_list || !x.valid() || !residual.valid() || !out.valid() ||
        x.dtype != DType::F16 || residual.dtype != DType::F16 || out.dtype != DType::F16 ||
        x.numel() <= 0 || residual.numel() != x.numel() || out.numel() != x.numel()) {
        throw AurexException("append_residual_add_f16_l0: requires valid matching F16 tensors");
    }
    const f16* xp = x.ptr<f16>();
    const f16* rp = residual.ptr<f16>();
    f16* op = out.ptr<f16>();
    const int total = static_cast<int>(x.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<ResidualAddF16Kernel>(ctx, "residual_add_f16", 4).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "res_f16 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(rp), &rp), "res_f16 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "res_f16 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(total), &total), "res_f16 arg3");
    constexpr uint32_t wg = 128;
    const uint32_t wgs = static_cast<uint32_t>((total + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(residual_add_f16)");
    ze_group_count_t disp{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &disp, nullptr, 0, nullptr),
             "append(residual_add_f16)");
    return "residual_add_f16";
}

std::string append_mul_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& a, const TensorView& b,
                              const TensorView& out) {
    if (!cmd_list || !a.valid() || !b.valid() || !out.valid() ||
        a.dtype != DType::F16 || b.dtype != DType::F16 || out.dtype != DType::F16 ||
        a.numel() <= 0 || b.numel() != a.numel() || out.numel() != a.numel()) {
        throw AurexException("append_mul_f16_l0: requires valid matching F16 tensors");
    }
    const f16* ap = a.ptr<f16>();
    const f16* bp = b.ptr<f16>();
    f16* op = out.ptr<f16>();
    const int total = static_cast<int>(a.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<MulF16Kernel>(ctx, "mul_f16", 4).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "mul_f16 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "mul_f16 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "mul_f16 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(total), &total), "mul_f16 arg3");
    constexpr uint32_t wg = 128;
    const uint32_t wgs = static_cast<uint32_t>((total + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(mul_f16)");
    ze_group_count_t disp{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &disp, nullptr, 0, nullptr),
             "append(mul_f16)");
    return "mul_f16";
}

std::string append_bias_add_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const TensorView& x, const TensorView& bias,
                                   const TensorView& out) {
    if (!cmd_list || !x.valid() || !bias.valid() || !out.valid() ||
        x.dtype != DType::F16 || bias.dtype != DType::F16 || out.dtype != DType::F16 ||
        x.numel() <= 0 || out.numel() != x.numel()) {
        throw AurexException("append_bias_add_f16_l0: requires valid F16 tensors");
    }
    const int total = static_cast<int>(x.numel());
    const int cols = (x.ndim >= 2) ? static_cast<int>(x.shape[x.ndim - 1]) : static_cast<int>(bias.numel());
    if (cols <= 0 || bias.numel() < cols) {
        throw AurexException("append_bias_add_f16_l0: invalid cols or bias size");
    }
    const f16* xp = x.ptr<f16>();
    const f16* bp = bias.ptr<f16>();
    f16* op = out.ptr<f16>();
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<BiasAddF16Kernel>(ctx, "bias_add_f16", 5).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "bias_f16 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "bias_f16 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "bias_f16 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(total), &total), "bias_f16 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cols), &cols), "bias_f16 arg4");
    constexpr uint32_t wg = 128;
    const uint32_t wgs = static_cast<uint32_t>((total + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(bias_add_f16)");
    ze_group_count_t disp{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &disp, nullptr, 0, nullptr),
             "append(bias_add_f16)");
    return "bias_add_f16";
}

std::string append_silu_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out) {
    if (!cmd_list || !x.valid() || !out.valid() ||
        x.dtype != DType::F16 || out.dtype != DType::F16 ||
        x.numel() <= 0 || out.numel() != x.numel()) {
        throw AurexException("append_silu_f16_l0: requires valid matching F16 tensors");
    }
    const f16* xp = x.ptr<f16>();
    f16* op = out.ptr<f16>();
    const int total = static_cast<int>(x.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<SiLUF16Kernel>(ctx, "silu_f16", 3).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "silu_f16 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "silu_f16 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(total), &total), "silu_f16 arg2");
    constexpr uint32_t wg = 128;
    const uint32_t wgs = static_cast<uint32_t>((total + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(silu_f16)");
    ze_group_count_t disp{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &disp, nullptr, 0, nullptr),
             "append(silu_f16)");
    return "silu_f16";
}

std::string append_gelu_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out) {
    if (!cmd_list || !x.valid() || !out.valid() ||
        x.dtype != DType::F16 || out.dtype != DType::F16 ||
        x.numel() <= 0 || out.numel() != x.numel()) {
        throw AurexException("append_gelu_f16_l0: requires valid matching F16 tensors");
    }
    const f16* xp = x.ptr<f16>();
    f16* op = out.ptr<f16>();
    const int total = static_cast<int>(x.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<GELUF16Kernel>(ctx, "gelu_f16", 3).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "gelu_f16 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "gelu_f16 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(total), &total), "gelu_f16 arg2");
    constexpr uint32_t wg = 128;
    const uint32_t wgs = static_cast<uint32_t>((total + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(gelu_f16)");
    ze_group_count_t disp{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &disp, nullptr, 0, nullptr),
             "append(gelu_f16)");
    return "gelu_f16";
}

} // namespace l0
} // namespace aurex
