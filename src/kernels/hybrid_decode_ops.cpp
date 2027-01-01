#include "aurex/ops.hpp"
#include "aurex/ops_hc_moe.hpp"
#include "aurex/ops_llm_ext.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/group_local_memory.hpp>
#include <level_zero/ze_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

namespace {

struct SigmoidMulBf16Kernel {
    const bf16* x;
    const bf16* gate;
    bf16* out;
    int total;

    void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_linear_id());
        if (i >= total) return;
        const float xv = static_cast<float>(x[i]);
        const float gv = static_cast<float>(gate[i]);
        const float s = 1.0f / (1.0f + sycl::native::exp(-gv));
        out[i] = bf16(xv * s);
    }
};

template <int ReuseRows>
struct GemvBf16GateUpSwiGLUKernel {
    const bf16* W_nk; // [2 * ff_dim, K] row-major (ColMajorNT)
    const bf16* X;    // [rows, K]
    bf16* Y;          // [rows, ff_dim]
    int ff_dim;
    int K;
    int rows;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        using vec8 = sycl::vec<bf16, 8>;
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int row = static_cast<int>(it.get_group(0)) * 16 + sg_id;
        const int k8 = K >> 3;
        const int tail_start = k8 << 3;

        if constexpr (ReuseRows > 0) {
            float gate_acc[ReuseRows] = {};
            float up_acc[ReuseRows] = {};
            if (row < ff_dim) {
                const bf16* g_base = W_nk + static_cast<size_t>(row) * static_cast<size_t>(K);
                const bf16* u_base = W_nk + static_cast<size_t>(ff_dim + row) * static_cast<size_t>(K);
                if ((K & 7) == 0) {
                    const vec8* g_vec = reinterpret_cast<const vec8*>(g_base);
                    const vec8* u_vec = reinterpret_cast<const vec8*>(u_base);
                    for (int c = lane; c < k8; c += 16) {
                        const vec8 gv = g_vec[c];
                        const vec8 uv = u_vec[c];
                        float gf[8], uf[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            gf[i] = static_cast<float>(gv[i]);
                            uf[i] = static_cast<float>(uv[i]);
                        }
#pragma unroll
                        for (int r = 0; r < ReuseRows; ++r) {
                            const vec8 xv = reinterpret_cast<const vec8*>(
                                X + static_cast<size_t>(r) * static_cast<size_t>(K))[c];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const float xf = static_cast<float>(xv[i]);
                                gate_acc[r] = sycl::fma(xf, gf[i], gate_acc[r]);
                                up_acc[r] = sycl::fma(xf, uf[i], up_acc[r]);
                            }
                        }
                    }
                } else {
                    for (int k = lane; k < K; k += 16) {
                        const float gw = static_cast<float>(g_base[k]);
                        const float uw = static_cast<float>(u_base[k]);
#pragma unroll
                        for (int r = 0; r < ReuseRows; ++r) {
                            const float xf = static_cast<float>(X[static_cast<size_t>(r) * static_cast<size_t>(K) + k]);
                            gate_acc[r] = sycl::fma(xf, gw, gate_acc[r]);
                            up_acc[r] = sycl::fma(xf, uw, up_acc[r]);
                        }
                    }
                }
            }
            float g_sum[ReuseRows];
            float u_sum[ReuseRows];
#pragma unroll
            for (int r = 0; r < ReuseRows; ++r) {
                g_sum[r] = sycl::reduce_over_group(sg, gate_acc[r], sycl::plus<float>());
                u_sum[r] = sycl::reduce_over_group(sg, up_acc[r], sycl::plus<float>());
            }
            if (lane == 0 && row < ff_dim) {
#pragma unroll
                for (int r = 0; r < ReuseRows; ++r) {
                    const float silu_g = g_sum[r] / (1.0f + sycl::native::exp(-g_sum[r]));
                    Y[static_cast<size_t>(r) * static_cast<size_t>(ff_dim) + static_cast<size_t>(row)] =
                        bf16(silu_g * u_sum[r]);
                }
            }
        } else {
            for (int r = 0; r < rows; ++r) {
                float ga = 0.0f;
                float ua = 0.0f;
                if (row < ff_dim) {
                    const bf16* g_base = W_nk + static_cast<size_t>(row) * static_cast<size_t>(K);
                    const bf16* u_base = W_nk + static_cast<size_t>(ff_dim + row) * static_cast<size_t>(K);
                    const bf16* x_row = X + static_cast<size_t>(r) * static_cast<size_t>(K);
                    for (int k = lane; k < K; k += 16) {
                        const float xf = static_cast<float>(x_row[k]);
                        ga = sycl::fma(xf, static_cast<float>(g_base[k]), ga);
                        ua = sycl::fma(xf, static_cast<float>(u_base[k]), ua);
                    }
                }
                const float gs = sycl::reduce_over_group(sg, ga, sycl::plus<float>());
                const float us = sycl::reduce_over_group(sg, ua, sycl::plus<float>());
                if (lane == 0 && row < ff_dim) {
                    const float silu_g = gs / (1.0f + sycl::native::exp(-gs));
                    Y[static_cast<size_t>(r) * static_cast<size_t>(ff_dim) + static_cast<size_t>(row)] =
                        bf16(silu_g * us);
                }
            }
        }
    }
};

struct DecodePrepareQgkvPartialBf16Kernel {
    const bf16* full_qkv;
    const bf16* q_norm;
    const bf16* k_norm;
    bf16* q_out;
    bf16* gate_out;
    bf16* k_cache;
    bf16* v_cache;
    int start_pos;
    int num_heads_q;
    int num_heads_kv;
    int head_dim;
    int rotary_dim;
    int max_seq_len;
    float theta;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int head = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int half_rot = rotary_dim >> 1;
        const float pos_f = static_cast<float>(start_pos);
        const float neg_log2_theta_inv_rot = -sycl::native::log2(theta) / static_cast<float>(rotary_dim);
        auto sg = it.get_sub_group();

        if (head < num_heads_q) {
            const bf16* packed_in = full_qkv + static_cast<size_t>(head) * static_cast<size_t>(head_dim * 2);
            bf16* q_dst = q_out + static_cast<size_t>(head) * static_cast<size_t>(head_dim);
            bf16* gate_dst = gate_out + static_cast<size_t>(head) * static_cast<size_t>(head_dim);

            float sum_sq = 0.0f;
            for (int d = lid; d < head_dim; d += 16) {
                const float qv = static_cast<float>(packed_in[d]);
                gate_dst[d] = packed_in[head_dim + d];
                sum_sq += qv * qv;
            }
            const float q_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            const float q_inv_rms = sycl::rsqrt(q_sum / static_cast<float>(head_dim) + eps);

            for (int d = lid; d < half_rot; d += 16) {
                const float v0 = static_cast<float>(bf16(
                    static_cast<float>(packed_in[d]) * q_inv_rms * static_cast<float>(q_norm[d])));
                const float v1 = static_cast<float>(bf16(
                    static_cast<float>(packed_in[d + half_rot]) * q_inv_rms * static_cast<float>(q_norm[d + half_rot])));
                const float freq = sycl::native::exp2(static_cast<float>(2 * d) * neg_log2_theta_inv_rot);
                const float angle = pos_f * freq;
                const float c = sycl::native::cos(angle);
                const float s = sycl::native::sin(angle);
                q_dst[d] = bf16(v0 * c - v1 * s);
                q_dst[d + half_rot] = bf16(v1 * c + v0 * s);
            }
            for (int d = rotary_dim + lid; d < head_dim; d += 16) {
                q_dst[d] = bf16(static_cast<float>(packed_in[d]) * q_inv_rms * static_cast<float>(q_norm[d]));
            }
            return;
        }

        const int kv_h = head - num_heads_q;
        if (kv_h >= num_heads_kv) return;

        const size_t q_packed_dim = static_cast<size_t>(num_heads_q) * static_cast<size_t>(head_dim) * 2u;
        const size_t kv_dim = static_cast<size_t>(num_heads_kv) * static_cast<size_t>(head_dim);
        const bf16* k_in = full_qkv + q_packed_dim + static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim);
        const bf16* v_in = full_qkv + q_packed_dim + kv_dim + static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim);
        const size_t cache_base = (static_cast<size_t>(kv_h) * static_cast<size_t>(max_seq_len) +
                                   static_cast<size_t>(start_pos)) * static_cast<size_t>(head_dim);
        bf16* k_dst = k_cache + cache_base;
        bf16* v_dst = v_cache + cache_base;

        float sum_sq = 0.0f;
        for (int d = lid; d < head_dim; d += 16) {
            const float kv = static_cast<float>(k_in[d]);
            v_dst[d] = v_in[d];
            sum_sq += kv * kv;
        }
        const float k_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
        const float k_inv_rms = sycl::rsqrt(k_sum / static_cast<float>(head_dim) + eps);

        for (int d = lid; d < half_rot; d += 16) {
            const float v0 = static_cast<float>(bf16(
                static_cast<float>(k_in[d]) * k_inv_rms * static_cast<float>(k_norm[d])));
            const float v1 = static_cast<float>(bf16(
                static_cast<float>(k_in[d + half_rot]) * k_inv_rms * static_cast<float>(k_norm[d + half_rot])));
            const float freq = sycl::native::exp2(static_cast<float>(2 * d) * neg_log2_theta_inv_rot);
            const float angle = pos_f * freq;
            const float c = sycl::native::cos(angle);
            const float s = sycl::native::sin(angle);
            k_dst[d] = bf16(v0 * c - v1 * s);
            k_dst[d + half_rot] = bf16(v1 * c + v0 * s);
        }
        for (int d = rotary_dim + lid; d < head_dim; d += 16) {
            k_dst[d] = bf16(static_cast<float>(k_in[d]) * k_inv_rms * static_cast<float>(k_norm[d]));
        }
    }
};

struct DecodePrepareQgkvPartialBf16CtrlKernel {
    const bf16* full_qkv;
    const bf16* q_norm;
    const bf16* k_norm;
    bf16* q_out;
    bf16* gate_out;
    bf16* k_cache;
    bf16* v_cache;
    const GraphControl* ctrl;
    int num_heads_q;
    int num_heads_kv;
    int head_dim;
    int rotary_dim;
    int max_seq_len;
    float theta;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        DecodePrepareQgkvPartialBf16Kernel{
            full_qkv, q_norm, k_norm, q_out, gate_out, k_cache, v_cache,
            ctrl->step, num_heads_q, num_heads_kv, head_dim, rotary_dim,
            max_seq_len, theta, eps}(it);
    }
};

struct GdnDecodeSlm {
    float q_local[128];
    float k_local[128];
    float out_local[128];
    float head_params[2];
};

struct GdnDecodeBf16Kernel {
    const bf16* linear_all; // [qkv(2*q_dim + v_dim) | z(v_dim) | a(v_heads) | b(v_heads)]
    const bf16* conv_w;     // [qkv_dim, 4]
    const float* norm_w;    // [128]
    const float* a_log;     // [v_heads]
    const bf16* dt_bias;    // [v_heads]
    float* state;           // [v_heads, 128, 128]
    float* conv_state;      // [3, qkv_dim]
    bf16* out;              // [v_heads * 128]
    int conv_head;
    int q_heads;
    int v_heads;
    float eps;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        constexpr int head_dim = 128;
        constexpr int kernel = 4;
        constexpr int conv_rows = 3;

        auto slm_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<GdnDecodeSlm>(item.get_group());
        GdnDecodeSlm& slm = *slm_ptr;

        auto softplus_dev = [](float x) {
            if (x > 20.0f) return x;
            if (x < -20.0f) return sycl::native::exp(x);
            return sycl::log1p(sycl::native::exp(x));
        };
        auto silu_dev = [](float x) {
            return x / (1.0f + sycl::native::exp(-x));
        };

        const int q_dim = q_heads * head_dim;
        const int kv_dim = v_heads * head_dim;
        const int qkv_dim = 2 * q_dim + kv_dim;
        const int z_dim = kv_dim;
        const bf16* qkv_ptr = linear_all;
        const bf16* z_ptr = linear_all + qkv_dim;
        const bf16* a_ptr = linear_all + qkv_dim + z_dim;
        const bf16* b_ptr = linear_all + qkv_dim + z_dim + v_heads;

        const bool grouped_heads = v_heads > q_heads;
        const int group_size = v_heads / q_heads;
        const int hv = static_cast<int>(item.get_group(0));
        const int hk = hv / group_size;
        const bool write_shared_qk = (hv % group_size) == 0;
        const int lid = static_cast<int>(item.get_local_id(0));

        const int local_conv_head = ((conv_head % conv_rows) + conv_rows) % conv_rows;
        const int row0 = local_conv_head;
        const int row1 = (local_conv_head + 1) % conv_rows;
        const int row2 = (local_conv_head + 2) % conv_rows;

        const int q_base = hk * head_dim;
        const int k_base = q_dim + hk * head_dim;
        const int v_base = 2 * q_dim + hv * head_dim;
        const int z_base = hv * head_dim;
        float* S = state + static_cast<size_t>(hv) * head_dim * head_dim;

        auto conv_channel = [&](int channel) {
            const size_t s0 = static_cast<size_t>(row0) * static_cast<size_t>(qkv_dim) + channel;
            const size_t s1 = static_cast<size_t>(row1) * static_cast<size_t>(qkv_dim) + channel;
            const size_t s2 = static_cast<size_t>(row2) * static_cast<size_t>(qkv_dim) + channel;
            const bf16* w = conv_w + static_cast<size_t>(channel) * kernel;
            const float v = conv_state[s0] * static_cast<float>(w[0]) +
                            conv_state[s1] * static_cast<float>(w[1]) +
                            conv_state[s2] * static_cast<float>(w[2]) +
                            static_cast<float>(qkv_ptr[channel]) * static_cast<float>(w[3]);
            return silu_dev(v);
        };

        slm.q_local[lid] = conv_channel(q_base + lid);
        slm.k_local[lid] = conv_channel(k_base + lid);
        const float v_reg = conv_channel(v_base + lid);
        const float z_reg = static_cast<float>(z_ptr[z_base + lid]);
        sycl::group_barrier(item.get_group());

        if (!grouped_heads) {
            const size_t dst = static_cast<size_t>(local_conv_head) * static_cast<size_t>(qkv_dim);
            if (write_shared_qk) {
                conv_state[dst + q_base + lid] = static_cast<float>(qkv_ptr[q_base + lid]);
                conv_state[dst + k_base + lid] = static_cast<float>(qkv_ptr[k_base + lid]);
            }
            conv_state[dst + v_base + lid] = static_cast<float>(qkv_ptr[v_base + lid]);
        }

        float q_sq = slm.q_local[lid] * slm.q_local[lid];
        float k_sq = slm.k_local[lid] * slm.k_local[lid];
        q_sq = sycl::reduce_over_group(item.get_group(), q_sq, sycl::plus<float>());
        k_sq = sycl::reduce_over_group(item.get_group(), k_sq, sycl::plus<float>());
        const float q_scale = 1.0f / sycl::sqrt(q_sq + eps);
        const float k_scale = 1.0f / sycl::sqrt(k_sq + eps);

        slm.q_local[lid] *= q_scale;
        slm.k_local[lid] *= k_scale;
        sycl::group_barrier(item.get_group());

        if (lid == 0) {
            const float beta = 1.0f / (1.0f + sycl::native::exp(-static_cast<float>(b_ptr[hv])));
            const float alpha = static_cast<float>(a_ptr[hv]);
            const float g_pre = softplus_dev(alpha + static_cast<float>(dt_bias[hv])) *
                                (-sycl::native::exp(a_log[hv]));
            slm.head_params[0] = beta;
            slm.head_params[1] = sycl::native::exp(g_pre);
        }
        sycl::group_barrier(item.get_group());

        const float beta = slm.head_params[0];
        const float decay = slm.head_params[1];

        const int dv = lid;
        float s_col[head_dim];
        float acc = 0.0f;
        for (int j = 0; j < head_dim; j += 8) {
            const size_t b = static_cast<size_t>(j) * head_dim + dv;
            s_col[j + 0] = S[b + 0 * head_dim];
            s_col[j + 1] = S[b + 1 * head_dim];
            s_col[j + 2] = S[b + 2 * head_dim];
            s_col[j + 3] = S[b + 3 * head_dim];
            s_col[j + 4] = S[b + 4 * head_dim];
            s_col[j + 5] = S[b + 5 * head_dim];
            s_col[j + 6] = S[b + 6 * head_dim];
            s_col[j + 7] = S[b + 7 * head_dim];
            acc += s_col[j + 0] * decay * slm.k_local[j + 0] +
                   s_col[j + 1] * decay * slm.k_local[j + 1] +
                   s_col[j + 2] * decay * slm.k_local[j + 2] +
                   s_col[j + 3] * decay * slm.k_local[j + 3] +
                   s_col[j + 4] * decay * slm.k_local[j + 4] +
                   s_col[j + 5] * decay * slm.k_local[j + 5] +
                   s_col[j + 6] * decay * slm.k_local[j + 6] +
                   s_col[j + 7] * decay * slm.k_local[j + 7];
        }

        const float dval = (v_reg - acc) * beta;
        float out_v = 0.0f;
        for (int j = 0; j < head_dim; j += 8) {
            const size_t b = static_cast<size_t>(j) * head_dim + dv;
            const float sv0 = s_col[j + 0] * decay + slm.k_local[j + 0] * dval;
            const float sv1 = s_col[j + 1] * decay + slm.k_local[j + 1] * dval;
            const float sv2 = s_col[j + 2] * decay + slm.k_local[j + 2] * dval;
            const float sv3 = s_col[j + 3] * decay + slm.k_local[j + 3] * dval;
            const float sv4 = s_col[j + 4] * decay + slm.k_local[j + 4] * dval;
            const float sv5 = s_col[j + 5] * decay + slm.k_local[j + 5] * dval;
            const float sv6 = s_col[j + 6] * decay + slm.k_local[j + 6] * dval;
            const float sv7 = s_col[j + 7] * decay + slm.k_local[j + 7] * dval;
            S[b + 0 * head_dim] = sv0;
            S[b + 1 * head_dim] = sv1;
            S[b + 2 * head_dim] = sv2;
            S[b + 3 * head_dim] = sv3;
            S[b + 4 * head_dim] = sv4;
            S[b + 5 * head_dim] = sv5;
            S[b + 6 * head_dim] = sv6;
            S[b + 7 * head_dim] = sv7;
            out_v += sv0 * slm.q_local[j + 0] + sv1 * slm.q_local[j + 1] +
                     sv2 * slm.q_local[j + 2] + sv3 * slm.q_local[j + 3] +
                     sv4 * slm.q_local[j + 4] + sv5 * slm.q_local[j + 5] +
                     sv6 * slm.q_local[j + 6] + sv7 * slm.q_local[j + 7];
        }
        slm.out_local[dv] = out_v * scale;
        sycl::group_barrier(item.get_group());

        float out_sq = slm.out_local[lid] * slm.out_local[lid];
        out_sq = sycl::reduce_over_group(item.get_group(), out_sq, sycl::plus<float>());
        const float out_scale = 1.0f / sycl::sqrt(out_sq / static_cast<float>(head_dim) + eps);

        const float n = slm.out_local[lid] * out_scale * norm_w[lid];
        out[hv * head_dim + lid] = bf16(n * silu_dev(z_reg));
    }
};

struct GdnDecodeBf16CtrlKernel {
    const bf16* linear_all;
    const bf16* conv_w;
    const float* norm_w;
    const float* a_log;
    const bf16* dt_bias;
    float* state;
    float* conv_state;
    bf16* out;
    const GraphControl* ctrl;
    int q_heads;
    int v_heads;
    float eps;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        GdnDecodeBf16Kernel{
            linear_all, conv_w, norm_w, a_log, dt_bias, state, conv_state, out,
            ctrl->slots[0], q_heads, v_heads, eps, scale}(item);
    }
};

struct GdnCommitConvHistoryBf16Kernel {
    const bf16* linear_all;
    float* conv_state;
    int conv_head;
    int qkv_dim;

    void operator()(sycl::nd_item<1> it) const {
        const int c = static_cast<int>(it.get_global_linear_id());
        if (c >= qkv_dim) return;
        const int row = ((conv_head % 3) + 3) % 3;
        conv_state[static_cast<size_t>(row) * static_cast<size_t>(qkv_dim) + static_cast<size_t>(c)] =
            static_cast<float>(linear_all[c]);
    }
};

struct GdnCommitConvHistoryBf16CtrlKernel {
    const bf16* linear_all;
    float* conv_state;
    const GraphControl* ctrl;
    int qkv_dim;

    void operator()(sycl::nd_item<1> it) const {
        GdnCommitConvHistoryBf16Kernel{linear_all, conv_state, ctrl->slots[0], qkv_dim}(it);
    }
};

template <int ReuseRows>
std::string append_gemv_bf16_gate_up_swiglu_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                                 const TensorView& W_nk, const TensorView& x,
                                                 const TensorView& y, int rows) {
    const bf16* wp = W_nk.ptr<bf16>();
    const bf16* xp = x.ptr<bf16>();
    bf16* yp = y.ptr<bf16>();
    const int ff_dim = static_cast<int>(W_nk.shape[0] / 2);
    const int K = static_cast<int>(W_nk.shape[1]);
    const std::string key = "gemv_bf16_gate_up_swiglu_r" + std::to_string(ReuseRows);
    const uint32_t expected_args = (ReuseRows > 0) ? 5u : 6u;
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<GemvBf16GateUpSwiGLUKernel<ReuseRows>>(ctx, key, expected_args).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(wp), &wp), "gemv_gu arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(xp), &xp), "gemv_gu arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(yp), &yp), "gemv_gu arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(ff_dim), &ff_dim), "gemv_gu arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(K), &K), "gemv_gu arg4");
    if constexpr (ReuseRows == 0) {
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(rows), &rows), "gemv_gu arg5");
    }
    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((ff_dim + 15) / 16);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(gemv_gu)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(gemv_gu)");
    return key;
}

// --- Register-Resident 8-Wide ESIMD Gated DeltaNet Chunk Scan (D=128, T=16, P=386) ---
struct EsimdGdnChunkScanKernel {
    static constexpr int kD = 128;
    static constexpr int kT = 16;
    static constexpr int kP = 3 * kD + 2; // 386
    static constexpr int kWg = 16;
    static constexpr int kVCols = kD / kWg; // 8

    const float* p;
    float* state;
    float* raw;
    int heads;
    int count;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kQtOff = 0;      // 16 * 128 * 4 = 8192 B
        constexpr int kKtOff = 8192;   // 16 * 128 * 4 = 8192 B
        constexpr int kLOff  = 16384;  // 16 * 16 * 4  = 1024 B
        constexpr int kQkOff = 17408;  // 16 * 16 * 4  = 1024 B
        constexpr int kAOff  = 18432;  // 16 * 4       = 64 B
        constexpr int kBOff  = 18496;  // 16 * 4       = 64 B
        constexpr int kSlmBytes = 18560;
        esimd::slm_init<kSlmBytes>();

        const int h = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int v0 = tid * kVCols;

        float* col_base = state + static_cast<size_t>(h) * kD * kD + v0;

        esimd_simd<float, kVCols> s0[32], s1[32], s2[32], s3[32];
        for (int u = 0; u < 32; ++u) {
            s0[u] = esimd::block_load<float, kVCols>(col_base + static_cast<size_t>(0 + u) * kD);
            s1[u] = esimd::block_load<float, kVCols>(col_base + static_cast<size_t>(32 + u) * kD);
            s2[u] = esimd::block_load<float, kVCols>(col_base + static_cast<size_t>(64 + u) * kD);
            s3[u] = esimd::block_load<float, kVCols>(col_base + static_cast<size_t>(96 + u) * kD);
        }

        const size_t row_stride = static_cast<size_t>(heads) * kP;
        const size_t out_row_stride = static_cast<size_t>(heads) * kD;

        for (int start = 0; start < count; start += kT) {
            const int n = (count - start) < kT ? (count - start) : kT;
            const float* base = p + static_cast<size_t>(start) * row_stride + static_cast<size_t>(h) * kP;

            if (tid < n) {
                const float* r = base + static_cast<size_t>(tid) * row_stride;
#pragma unroll
                for (int c = 0; c < kD; c += 16) {
                    esimd::slm_block_store<float, 16>(kQtOff + (tid * kD + c) * 4, esimd::block_load<float, 16>(r + c));
                    esimd::slm_block_store<float, 16>(kKtOff + (tid * kD + c) * 4, esimd::block_load<float, 16>(r + kD + c));
                }
                esimd::slm_scalar_store<float>(kAOff + tid * 4, r[3 * kD + 1]);
                esimd::slm_scalar_store<float>(kBOff + tid * 4, r[3 * kD]);
            } else {
                esimd_simd<float, 16> z(0.0f);
#pragma unroll
                for (int c = 0; c < kD; c += 16) {
                    esimd::slm_block_store<float, 16>(kQtOff + (tid * kD + c) * 4, z);
                    esimd::slm_block_store<float, 16>(kKtOff + (tid * kD + c) * 4, z);
                }
                esimd::slm_scalar_store<float>(kAOff + tid * 4, 1.0f);
                esimd::slm_scalar_store<float>(kBOff + tid * 4, 0.0f);
            }
            esimd::barrier();

            esimd_simd<float, 16> av = esimd::slm_block_load<float, 16>(kAOff);
            esimd_simd<float, 16> bv = esimd::slm_block_load<float, 16>(kBOff);

            esimd_simd<float, 16> pref;
            float prod = 1.0f;
#pragma unroll
            for (int t = 0; t < kT; ++t) {
                prod *= float(av[t]);
                pref[t] = prod;
            }
            const float dec = prod;

            esimd_simd<float, 16> tail_rat(1.0f);
            {
                float r = 1.0f;
                for (int t = n - 1; t >= 0; --t) {
                    tail_rat[t] = r;
                    r *= float(av[t]);
                }
            }

            {
                // Balanced O(T) decay + triangular Gram matrix:
                // Every thread computes 2 complementary rows or 1 row using O(1) backward decay ratio
                // (eliminating the O(T^2) inner ratio multiply loop).
                // Pairing (tid, 15 - tid) balances 17 dot products per thread across 8 pairs, or even better:
                // thread tid computes rows (tid) for j <= tid if tid < 8? No, pair row rA = tid (if < 8) + row rB = 15 - tid:
                // Each of the 16 threads owns 1 row, wait: for 16 threads, splitting row tid across 2 threads?
                // Simplest zero-overhead balance: map 136 lower-tri entries (0<=j<=i<16) in 2 halves:
                // Actually, let's check: thread tid owns row i = tid, running j from tid down to 0 with running `ratio *= av[j]`!
                esimd_simd<float, 16> l_row(0.0f);
                esimd_simd<float, 16> qk_row(0.0f);
                if (tid < n) {
                    esimd_simd<float, 32> qi0 = esimd::slm_block_load<float, 32>(kQtOff + (tid * kD + 0) * 4);
                    esimd_simd<float, 32> qi1 = esimd::slm_block_load<float, 32>(kQtOff + (tid * kD + 32) * 4);
                    esimd_simd<float, 32> qi2 = esimd::slm_block_load<float, 32>(kQtOff + (tid * kD + 64) * 4);
                    esimd_simd<float, 32> qi3 = esimd::slm_block_load<float, 32>(kQtOff + (tid * kD + 96) * 4);
                    esimd_simd<float, 32> ki0 = esimd::slm_block_load<float, 32>(kKtOff + (tid * kD + 0) * 4);
                    esimd_simd<float, 32> ki1 = esimd::slm_block_load<float, 32>(kKtOff + (tid * kD + 32) * 4);
                    esimd_simd<float, 32> ki2 = esimd::slm_block_load<float, 32>(kKtOff + (tid * kD + 64) * 4);
                    esimd_simd<float, 32> ki3 = esimd::slm_block_load<float, 32>(kKtOff + (tid * kD + 96) * 4);
                    const float bi = float(bv[tid]);
                    float ratio = 1.0f;
                    for (int j = tid; j >= 0; --j) {
                        esimd_simd<float, 32> kj0 = esimd::slm_block_load<float, 32>(kKtOff + (j * kD + 0) * 4);
                        esimd_simd<float, 32> kj1 = esimd::slm_block_load<float, 32>(kKtOff + (j * kD + 32) * 4);
                        esimd_simd<float, 32> kj2 = esimd::slm_block_load<float, 32>(kKtOff + (j * kD + 64) * 4);
                        esimd_simd<float, 32> kj3 = esimd::slm_block_load<float, 32>(kKtOff + (j * kD + 96) * 4);
                        esimd_simd<float, 32> kks = ki0 * kj0 + ki1 * kj1 + ki2 * kj2 + ki3 * kj3;
                        esimd_simd<float, 32> qks = qi0 * kj0 + qi1 * kj1 + qi2 * kj2 + qi3 * kj3;
                        const float kk = esimd::reduce<float>(kks, std::plus<>{});
                        const float qk = esimd::reduce<float>(qks, std::plus<>{});
                        if (j < tid) l_row[j] = bi * ratio * kk;
                        qk_row[j] = ratio * qk;
                        ratio *= float(av[j]);
                    }
                }
                esimd::slm_block_store<float, 16>(kLOff + tid * 64, l_row);
                esimd::slm_block_store<float, 16>(kQkOff + tid * 64, qk_row);
            }
            esimd::barrier();

            esimd_simd<float, kVCols> d_reg[kT];
            esimd_simd<float, kVCols> qs_reg[kT];
#pragma unroll
            for (int t = 0; t < kT; ++t) {
                d_reg[t] = 0.0f;
                qs_reg[t] = 0.0f;
            }

            auto project_quarter = [&](esimd_simd<float, kVCols>* sb, int j_base) SYCL_ESIMD_FUNCTION {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int j0 = j_base + sub * 16;
                    const int s_off = sub * 16;
#pragma unroll
                    for (int t = 0; t < kT; ++t) {
                        esimd_simd<float, 16> kv = esimd::slm_block_load<float, 16>(kKtOff + (t * kD + j0) * 4);
                        esimd_simd<float, 16> qv = esimd::slm_block_load<float, 16>(kQtOff + (t * kD + j0) * 4);
                        esimd_simd<float, kVCols> dt = d_reg[t];
                        esimd_simd<float, kVCols> qt_acc = qs_reg[t];
#pragma unroll
                        for (int u = 0; u < 16; ++u) {
                            dt += float(kv[u]) * sb[s_off + u];
                            qt_acc += float(qv[u]) * sb[s_off + u];
                        }
                        d_reg[t] = dt;
                        qs_reg[t] = qt_acc;
                    }
                }
            };
            project_quarter(s0, 0);
            project_quarter(s1, 32);
            project_quarter(s2, 64);
            project_quarter(s3, 96);

#pragma unroll
            for (int t = 0; t < kT; ++t) {
                esimd_simd<float, kVCols> val(0.0f);
                if (t < n) {
                    val = esimd::block_load<float, kVCols>(
                        base + static_cast<size_t>(t) * row_stride + 2 * kD + v0);
                }
                esimd_simd<float, kVCols> dv = float(bv[t]) * (val - float(pref[t]) * d_reg[t]);
                if (t > 0) {
                    esimd_simd<float, 16> lrow = esimd::slm_block_load<float, 16>(kLOff + t * 64);
#pragma unroll
                    for (int j = 0; j < t; ++j) {
                        dv -= float(lrow[j]) * d_reg[j];
                    }
                }
                d_reg[t] = dv;
            }

#pragma unroll
            for (int m = 0; m < kT; ++m) {
                if (m < n) {
                    esimd_simd<float, 16> qkrow = esimd::slm_block_load<float, 16>(kQkOff + m * 64);
                    esimd_simd<float, kVCols> sum(0.0f);
#pragma unroll
                    for (int t = 0; t <= m; ++t) {
                        sum += float(qkrow[t]) * d_reg[t];
                    }
                    esimd::block_store<float, kVCols>(
                        raw + static_cast<size_t>(start + m) * out_row_stride + static_cast<size_t>(h) * kD + v0,
                        sum + float(pref[m]) * qs_reg[m]);
                }
            }

#pragma unroll
            for (int t = 0; t < kT; ++t) {
                d_reg[t] *= float(tail_rat[t]);
            }
            auto update_quarter = [&](esimd_simd<float, kVCols>* sb, int j_base) SYCL_ESIMD_FUNCTION {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int j0 = j_base + sub * 16;
                    const int s_off = sub * 16;
#pragma unroll
                    for (int u = 0; u < 16; ++u) sb[s_off + u] *= dec;
#pragma unroll
                    for (int t = 0; t < kT; ++t) {
                        esimd_simd<float, 16> kv = esimd::slm_block_load<float, 16>(kKtOff + (t * kD + j0) * 4);
                        esimd_simd<float, kVCols> dt = d_reg[t];
#pragma unroll
                        for (int u = 0; u < 16; ++u) {
                            sb[s_off + u] += float(kv[u]) * dt;
                        }
                    }
                }
            };
            update_quarter(s0, 0);
            update_quarter(s1, 32);
            update_quarter(s2, 64);
            update_quarter(s3, 96);
            esimd::barrier();
        }

        for (int u = 0; u < 32; ++u) {
            esimd::block_store<float, kVCols>(col_base + static_cast<size_t>(0 + u) * kD, s0[u]);
            esimd::block_store<float, kVCols>(col_base + static_cast<size_t>(32 + u) * kD, s1[u]);
            esimd::block_store<float, kVCols>(col_base + static_cast<size_t>(64 + u) * kD, s2[u]);
            esimd::block_store<float, kVCols>(col_base + static_cast<size_t>(96 + u) * kD, s3[u]);
        }
    }
};

// --- 2-Pass Order-Preserving Integer-Key ESIMD BF16 Argmax ---
constexpr int kArgmaxGroups = 64;
constexpr int kArgmaxThreadsPerWg = 16;
constexpr int32_t kArgmaxNanKey = std::numeric_limits<int32_t>::min();
constexpr int32_t kArgmaxInitKey = std::numeric_limits<int32_t>::min() + 1;

SYCL_ESIMD_FUNCTION inline int32_t bf16_raw_to_ord_key_scalar(uint16_t raw) {
    const uint16_t mag = static_cast<uint16_t>(raw & 0x7FFFu);
    if (mag > 0x7F80u) return kArgmaxNanKey;
    if (mag == 0u) return 0;
    return (raw & 0x8000u) ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
}

SYCL_ESIMD_FUNCTION inline esimd_simd<int32_t, 32> bf16_raw_to_ord_key_32(esimd_simd<uint16_t, 32> raw) {
    esimd_simd<uint16_t, 32> mag = raw & uint16_t(0x7FFFu);
    esimd_simd<int32_t, 32> mag_i = esimd::convert<int32_t>(mag);
    auto is_neg = (raw & uint16_t(0x8000u)) != uint16_t(0);
    auto is_nan = mag > uint16_t(0x7F80u);
    esimd_simd<int32_t, 32> key = esimd::merge(-mag_i, mag_i, is_neg);
    return esimd::merge(esimd_simd<int32_t, 32>(kArgmaxNanKey), key, is_nan);
}

SYCL_ESIMD_FUNCTION inline void reduce_argmax_16(
    esimd_simd<int32_t, 16> v16, esimd_simd<int32_t, 16> i16,
    int32_t& out_v, int32_t& out_i) {
    auto v16_lo = v16.select<8, 1>(0);
    auto v16_hi = v16.select<8, 1>(8);
    auto i16_lo = i16.select<8, 1>(0);
    auto i16_hi = i16.select<8, 1>(8);
    auto m8 = (v16_hi > v16_lo) | ((v16_hi == v16_lo) & (i16_hi < i16_lo));
    esimd_simd<int32_t, 8> v8 = esimd::merge(v16_hi, v16_lo, m8);
    esimd_simd<int32_t, 8> i8 = esimd::merge(i16_hi, i16_lo, m8);

    auto v8_lo = v8.select<4, 1>(0);
    auto v8_hi = v8.select<4, 1>(4);
    auto i8_lo = i8.select<4, 1>(0);
    auto i8_hi = i8.select<4, 1>(4);
    auto m4 = (v8_hi > v8_lo) | ((v8_hi == v8_lo) & (i8_hi < i8_lo));
    esimd_simd<int32_t, 4> v4 = esimd::merge(v8_hi, v8_lo, m4);
    esimd_simd<int32_t, 4> i4 = esimd::merge(i8_hi, i8_lo, m4);

    auto v4_lo = v4.select<2, 1>(0);
    auto v4_hi = v4.select<2, 1>(2);
    auto i4_lo = i4.select<2, 1>(0);
    auto i4_hi = i4.select<2, 1>(2);
    auto m2 = (v4_hi > v4_lo) | ((v4_hi == v4_lo) & (i4_hi < i4_lo));
    esimd_simd<int32_t, 2> v2 = esimd::merge(v4_hi, v4_lo, m2);
    esimd_simd<int32_t, 2> i2 = esimd::merge(i4_hi, i4_lo, m2);

    const int32_t a_v = v2[0];
    const int32_t b_v = v2[1];
    const int32_t a_i = i2[0];
    const int32_t b_i = i2[1];
    if (b_v > a_v || (b_v == a_v && b_i < a_i)) {
        out_v = b_v;
        out_i = b_i;
    } else {
        out_v = a_v;
        out_i = a_i;
    }
}

SYCL_ESIMD_FUNCTION inline void reduce_argmax_32(
    esimd_simd<int32_t, 32> v32, esimd_simd<int32_t, 32> i32,
    int32_t& out_v, int32_t& out_i) {
    auto v_lo = v32.select<16, 1>(0);
    auto v_hi = v32.select<16, 1>(16);
    auto i_lo = i32.select<16, 1>(0);
    auto i_hi = i32.select<16, 1>(16);
    auto m16 = (v_hi > v_lo) | ((v_hi == v_lo) & (i_hi < i_lo));
    esimd_simd<int32_t, 16> v16 = esimd::merge(v_hi, v_lo, m16);
    esimd_simd<int32_t, 16> i16 = esimd::merge(i_hi, i_lo, m16);
    reduce_argmax_16(v16, i16, out_v, out_i);
}

struct EsimdArgmaxPass1Kernel {
    const uint16_t* logits_raw;
    int32_t* partial_keys;
    int32_t* partial_ids;
    int vocab_size;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kArgmaxThreadsPerWg * 8>();
        const int wg = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int tid = wg * kArgmaxThreadsPerWg + lid;
        constexpr int kTotalThreads = kArgmaxGroups * kArgmaxThreadsPerWg;
        constexpr int kStride = kTotalThreads * 32;
        constexpr int32_t kIntMax = std::numeric_limits<int32_t>::max();

        esimd_simd<int32_t, 32> best_v(kArgmaxInitKey);
        esimd_simd<int32_t, 32> best_i(kIntMax);
        int32_t tail_v = kArgmaxInitKey;
        int32_t tail_i = kIntMax;

        for (int base = tid * 32; base < vocab_size; base += kStride) {
            if (base + 32 <= vocab_size) {
                esimd_simd<uint16_t, 32> raw = esimd::block_load<uint16_t, 32>(logits_raw + base);
                esimd_simd<int32_t, 32> kv = bf16_raw_to_ord_key_32(raw);
                esimd_simd<int32_t, 32> idx(base, 1);
                auto better = (kv > best_v) | ((kv == best_v) & (idx < best_i));
                best_v = esimd::merge(kv, best_v, better);
                best_i = esimd::merge(idx, best_i, better);
            } else {
                for (int i = base; i < vocab_size; ++i) {
                    const int32_t kv = bf16_raw_to_ord_key_scalar(logits_raw[i]);
                    if (kv > tail_v || (kv == tail_v && i < tail_i)) {
                        tail_v = kv;
                        tail_i = i;
                    }
                }
            }
        }

        int32_t thr_v = kArgmaxInitKey;
        int32_t thr_i = kIntMax;
        reduce_argmax_32(best_v, best_i, thr_v, thr_i);
        if (tail_v > thr_v || (tail_v == thr_v && tail_i < thr_i)) {
            thr_v = tail_v;
            thr_i = tail_i;
        }

        esimd::slm_scalar_store<int32_t>(static_cast<uint32_t>(lid) * 4u, thr_v);
        esimd::slm_scalar_store<int32_t>(
            static_cast<uint32_t>(kArgmaxThreadsPerWg * 4 + lid * 4), thr_i);
        esimd::barrier();

        if (lid == 0) {
            esimd_simd<int32_t, 16> gv = esimd::slm_block_load<int32_t, 16>(0u);
            esimd_simd<int32_t, 16> gi =
                esimd::slm_block_load<int32_t, 16>(static_cast<uint32_t>(kArgmaxThreadsPerWg * 4));
            int32_t wg_v = kArgmaxInitKey;
            int32_t wg_i = kIntMax;
            reduce_argmax_16(gv, gi, wg_v, wg_i);
            partial_keys[wg] = wg_v;
            partial_ids[wg] = wg_i;
        }
    }
};

struct EsimdArgmaxPass2Kernel {
    const int32_t* partial_keys;
    const int32_t* partial_ids;
    int32_t* out_idx;

    void operator()(sycl::nd_item<1>) const SYCL_ESIMD_KERNEL {
        esimd_simd<int32_t, 32> v0 = esimd::block_load<int32_t, 32>(partial_keys);
        esimd_simd<int32_t, 32> v1 = esimd::block_load<int32_t, 32>(partial_keys + 32);
        esimd_simd<int32_t, 32> i0 = esimd::block_load<int32_t, 32>(partial_ids);
        esimd_simd<int32_t, 32> i1 = esimd::block_load<int32_t, 32>(partial_ids + 32);
        auto m = (v1 > v0) | ((v1 == v0) & (i1 < i0));
        esimd_simd<int32_t, 32> v32 = esimd::merge(v1, v0, m);
        esimd_simd<int32_t, 32> i32 = esimd::merge(i1, i0, m);
        int32_t best_v = kArgmaxInitKey;
        int32_t best_i = std::numeric_limits<int32_t>::max();
        reduce_argmax_32(v32, i32, best_v, best_i);
        *out_idx = (best_i == std::numeric_limits<int32_t>::max()) ? 0 : best_i;
    }
};

SYCL_ESIMD_FUNCTION inline float ord_key_to_f32(int32_t key) {
    if (key <= -32641) return -std::numeric_limits<float>::infinity();
    const uint16_t raw = (key < 0)
        ? static_cast<uint16_t>(0x8000u | static_cast<uint16_t>(-key))
        : static_cast<uint16_t>(key);
    return static_cast<float>(sycl::bit_cast<bf16>(raw));
}

struct EsimdArgmaxMarginRowsPass1Kernel {
    const uint16_t* logits_raw;
    int32_t* scratch_i32; // [rows, 5 * kArgmaxGroups]: k1, i1, k2, i2, nf
    int vocab_size;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kArgmaxThreadsPerWg * 20>();
        const int wg_linear = static_cast<int>(it.get_group(0));
        const int row = wg_linear >> 6;
        const int wg = wg_linear & 63;
        const int lid = static_cast<int>(it.get_local_id(0));
        const int tid = wg * kArgmaxThreadsPerWg + lid;
        constexpr int kTotalThreads = kArgmaxGroups * kArgmaxThreadsPerWg;
        constexpr int kStride = kTotalThreads * 32;
        constexpr int32_t kIntMax = std::numeric_limits<int32_t>::max();

        const uint16_t* row_logits = logits_raw + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);

        esimd_simd<int32_t, 32> b1_v(kArgmaxInitKey);
        esimd_simd<int32_t, 32> b1_i(kIntMax);
        esimd_simd<int32_t, 32> b2_v(kArgmaxInitKey);
        esimd_simd<int32_t, 32> b2_i(kIntMax);
        int32_t nf_flag = 0;

        const bool row_aligned4 = ((static_cast<size_t>(row) * static_cast<size_t>(vocab_size)) & 1u) == 0u;
        for (int base = tid * 32; base + 32 <= vocab_size; base += kStride) {
            esimd_simd<uint16_t, 32> raw;
            if (row_aligned4) {
                raw = esimd::block_load<uint16_t, 32>(row_logits + base);
            } else {
                esimd_simd<uint16_t, 32> rp = esimd::block_load<uint16_t, 32>(row_logits + base - 1);
                raw.template select<16, 1>(0) = rp.template select<16, 1>(1);
                raw.template select<8, 1>(16) = rp.template select<8, 1>(17);
                raw.template select<4, 1>(24) = rp.template select<4, 1>(25);
                raw.template select<2, 1>(28) = rp.template select<2, 1>(29);
                raw[30] = rp[31];
                raw[31] = row_logits[base + 31];
            }
            auto is_nf = (raw & uint16_t(0x7FFFu)) >= uint16_t(0x7F80u);
            if (is_nf.any()) nf_flag = 1;
            esimd_simd<int32_t, 32> kv = bf16_raw_to_ord_key_32(raw);
            esimd_simd<int32_t, 32> idx(base, 1);
            auto beat1 = (kv > b1_v) | ((kv == b1_v) & (idx < b1_i));
            auto beat2 = (!beat1) & ((kv > b2_v) | ((kv == b2_v) & (idx < b2_i)));
            b2_v = esimd::merge(b1_v, esimd::merge(kv, b2_v, beat2), beat1);
            b2_i = esimd::merge(b1_i, esimd::merge(idx, b2_i, beat2), beat1);
            b1_v = esimd::merge(kv, b1_v, beat1);
            b1_i = esimd::merge(idx, b1_i, beat1);
        }

        int32_t thr_v1 = kArgmaxInitKey, thr_i1 = kIntMax;
        reduce_argmax_32(b1_v, b1_i, thr_v1, thr_i1);
        auto is_win32 = (b1_i == thr_i1);
        esimd_simd<int32_t, 32> cand32_v = esimd::merge(b2_v, b1_v, is_win32);
        esimd_simd<int32_t, 32> cand32_i = esimd::merge(b2_i, b1_i, is_win32);
        int32_t thr_v2 = kArgmaxInitKey, thr_i2 = kIntMax;
        reduce_argmax_32(cand32_v, cand32_i, thr_v2, thr_i2);

        const int full_chunks = vocab_size >> 5;
        const int tail_start = full_chunks << 5;
        if (tail_start < vocab_size && tid == (full_chunks & (kTotalThreads - 1))) {
            for (int i = tail_start; i < vocab_size; ++i) {
                const uint16_t rv = row_logits[i];
                if ((rv & 0x7FFFu) >= 0x7F80u) nf_flag = 1;
                const int32_t kv = bf16_raw_to_ord_key_scalar(rv);
                if (kv > thr_v1 || (kv == thr_v1 && i < thr_i1)) {
                    thr_v2 = thr_v1;
                    thr_i2 = thr_i1;
                    thr_v1 = kv;
                    thr_i1 = i;
                } else if (kv > thr_v2 || (kv == thr_v2 && i < thr_i2)) {
                    thr_v2 = kv;
                    thr_i2 = i;
                }
            }
        }

        esimd::slm_scalar_store<int32_t>(static_cast<uint32_t>(0 * kArgmaxThreadsPerWg + lid) * 4u, thr_v1);
        esimd::slm_scalar_store<int32_t>(static_cast<uint32_t>(1 * kArgmaxThreadsPerWg + lid) * 4u, thr_i1);
        esimd::slm_scalar_store<int32_t>(static_cast<uint32_t>(2 * kArgmaxThreadsPerWg + lid) * 4u, thr_v2);
        esimd::slm_scalar_store<int32_t>(static_cast<uint32_t>(3 * kArgmaxThreadsPerWg + lid) * 4u, thr_i2);
        esimd::slm_scalar_store<int32_t>(static_cast<uint32_t>(4 * kArgmaxThreadsPerWg + lid) * 4u, nf_flag);
        esimd::barrier();

        if (lid == 0) {
            esimd_simd<int32_t, 16> gv1 = esimd::slm_block_load<int32_t, 16>(0u);
            esimd_simd<int32_t, 16> gi1 = esimd::slm_block_load<int32_t, 16>(64u);
            esimd_simd<int32_t, 16> gv2 = esimd::slm_block_load<int32_t, 16>(128u);
            esimd_simd<int32_t, 16> gi2 = esimd::slm_block_load<int32_t, 16>(192u);
            esimd_simd<int32_t, 16> gnf = esimd::slm_block_load<int32_t, 16>(256u);

            int32_t wg_v1 = kArgmaxInitKey, wg_i1 = kIntMax;
            reduce_argmax_16(gv1, gi1, wg_v1, wg_i1);
            auto is_win16 = (gi1 == wg_i1);
            esimd_simd<int32_t, 16> cand16_v = esimd::merge(gv2, gv1, is_win16);
            esimd_simd<int32_t, 16> cand16_i = esimd::merge(gi2, gi1, is_win16);
            int32_t wg_v2 = kArgmaxInitKey, wg_i2 = kIntMax;
            reduce_argmax_16(cand16_v, cand16_i, wg_v2, wg_i2);
            const int32_t wg_nf = (gnf != 0).any() ? 1 : 0;

            int32_t* row_scratch = scratch_i32 + static_cast<size_t>(row) * (kArgmaxGroups * 5);
            row_scratch[0 * kArgmaxGroups + wg] = wg_v1;
            row_scratch[1 * kArgmaxGroups + wg] = wg_i1;
            row_scratch[2 * kArgmaxGroups + wg] = wg_v2;
            row_scratch[3 * kArgmaxGroups + wg] = wg_i2;
            row_scratch[4 * kArgmaxGroups + wg] = wg_nf;
        }
    }
};

struct EsimdArgmaxMarginRowsPass2Kernel {
    const int32_t* scratch_i32;
    ArgmaxMarginResult* out_res;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int32_t kIntMax = std::numeric_limits<int32_t>::max();
        const int row = static_cast<int>(it.get_group(0));
        const int32_t* rs = scratch_i32 + static_cast<size_t>(row) * (kArgmaxGroups * 5);

        esimd_simd<int32_t, 32> v1_0 = esimd::block_load<int32_t, 32>(rs + 0 * kArgmaxGroups);
        esimd_simd<int32_t, 32> v1_1 = esimd::block_load<int32_t, 32>(rs + 0 * kArgmaxGroups + 32);
        esimd_simd<int32_t, 32> i1_0 = esimd::block_load<int32_t, 32>(rs + 1 * kArgmaxGroups);
        esimd_simd<int32_t, 32> i1_1 = esimd::block_load<int32_t, 32>(rs + 1 * kArgmaxGroups + 32);
        esimd_simd<int32_t, 32> v2_0 = esimd::block_load<int32_t, 32>(rs + 2 * kArgmaxGroups);
        esimd_simd<int32_t, 32> v2_1 = esimd::block_load<int32_t, 32>(rs + 2 * kArgmaxGroups + 32);
        esimd_simd<int32_t, 32> i2_0 = esimd::block_load<int32_t, 32>(rs + 3 * kArgmaxGroups);
        esimd_simd<int32_t, 32> i2_1 = esimd::block_load<int32_t, 32>(rs + 3 * kArgmaxGroups + 32);
        esimd_simd<int32_t, 32> nf_0 = esimd::block_load<int32_t, 32>(rs + 4 * kArgmaxGroups);
        esimd_simd<int32_t, 32> nf_1 = esimd::block_load<int32_t, 32>(rs + 4 * kArgmaxGroups + 32);

        auto m1 = (v1_1 > v1_0) | ((v1_1 == v1_0) & (i1_1 < i1_0));
        esimd_simd<int32_t, 32> v1_32 = esimd::merge(v1_1, v1_0, m1);
        esimd_simd<int32_t, 32> i1_32 = esimd::merge(i1_1, i1_0, m1);
        int32_t best_v1 = kArgmaxInitKey, best_i1 = kIntMax;
        reduce_argmax_32(v1_32, i1_32, best_v1, best_i1);

        auto w0 = (i1_0 == best_i1);
        auto w1 = (i1_1 == best_i1);
        esimd_simd<int32_t, 32> c0_v = esimd::merge(v2_0, v1_0, w0);
        esimd_simd<int32_t, 32> c0_i = esimd::merge(i2_0, i1_0, w0);
        esimd_simd<int32_t, 32> c1_v = esimd::merge(v2_1, v1_1, w1);
        esimd_simd<int32_t, 32> c1_i = esimd::merge(i2_1, i1_1, w1);
        auto m2 = (c1_v > c0_v) | ((c1_v == c0_v) & (c1_i < c0_i));
        esimd_simd<int32_t, 32> c32_v = esimd::merge(c1_v, c0_v, m2);
        esimd_simd<int32_t, 32> c32_i = esimd::merge(c1_i, c0_i, m2);
        int32_t best_v2 = kArgmaxInitKey, best_i2 = kIntMax;
        reduce_argmax_32(c32_v, c32_i, best_v2, best_i2);

        const int32_t any_nf = ((nf_0 | nf_1) != 0).any() ? 1 : 0;
        ArgmaxMarginResult res{};
        res.index = (best_i1 == kIntMax) ? 0 : best_i1;
        res.top1 = (best_i1 == kIntMax) ? -std::numeric_limits<float>::infinity() : ord_key_to_f32(best_v1);
        res.top2 = (best_i2 == kIntMax) ? -std::numeric_limits<float>::infinity() : ord_key_to_f32(best_v2);
        res.nonfinite = any_nf;
        out_res[row] = res;
    }
};

} // namespace

// --- Public Eager APIs ---

void sigmoid_mul_bf16(Context& ctx, const TensorView& x, const TensorView& gate,
                      const TensorView& out) {
    if (!x.valid() || !gate.valid() || !out.valid() ||
        x.dtype != DType::BF16 || gate.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        x.numel() != gate.numel() || x.numel() != out.numel()) {
        throw AurexException("sigmoid_mul_bf16 requires matching valid BF16 tensors");
    }
    const int total = static_cast<int>(x.numel());
    constexpr int wg = 256;
    const int wgs = (total + wg - 1) / wg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        SigmoidMulBf16Kernel{x.ptr<bf16>(), gate.ptr<bf16>(), out.ptr<bf16>(), total});
}

void gemv_bf16_gate_up_swiglu(Context& ctx, const TensorView& W_nk, const TensorView& x,
                              const TensorView& y) {
    if (!W_nk.valid() || !x.valid() || !y.valid() || W_nk.ndim != 2 ||
        W_nk.dtype != DType::BF16 || x.dtype != DType::BF16 || y.dtype != DType::BF16 ||
        (W_nk.shape[0] % 2) != 0 || (x.ndim != 1 && x.ndim != 2) ||
        (y.ndim != 1 && y.ndim != 2)) {
        throw AurexException("gemv_bf16_gate_up_swiglu requires valid BF16 W[2*ff_dim,K], x, y");
    }
    const int ff_dim = static_cast<int>(W_nk.shape[0] / 2);
    const int K = static_cast<int>(W_nk.shape[1]);
    const int rows = (x.ndim == 1) ? 1 : static_cast<int>(x.shape[0]);
    const int x_k = static_cast<int>(x.shape[x.ndim - 1]);
    const int y_rows = (y.ndim == 1) ? 1 : static_cast<int>(y.shape[0]);
    const int y_n = static_cast<int>(y.shape[y.ndim - 1]);
    if (x_k != K || y_rows != rows || y_n != ff_dim) {
        throw AurexException("gemv_bf16_gate_up_swiglu shape mismatch");
    }
    constexpr int wg = 256;
    const int wgs = (ff_dim + 15) / 16;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg));
    if (rows == 1) {
        ctx.sycl_queue().parallel_for(
            ndr, GemvBf16GateUpSwiGLUKernel<1>{W_nk.ptr<bf16>(), x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K, 1});
    } else if (rows == 2) {
        ctx.sycl_queue().parallel_for(
            ndr, GemvBf16GateUpSwiGLUKernel<2>{W_nk.ptr<bf16>(), x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K, 2});
    } else if (rows == 3) {
        ctx.sycl_queue().parallel_for(
            ndr, GemvBf16GateUpSwiGLUKernel<3>{W_nk.ptr<bf16>(), x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K, 3});
    } else if (rows == 4) {
        ctx.sycl_queue().parallel_for(
            ndr, GemvBf16GateUpSwiGLUKernel<4>{W_nk.ptr<bf16>(), x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K, 4});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, GemvBf16GateUpSwiGLUKernel<0>{W_nk.ptr<bf16>(), x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K, rows});
    }
}

void decode_prepare_qgkv_partial_bf16(Context& ctx, const TensorView& full_qkv,
                                      const TensorView& q_norm, const TensorView& k_norm,
                                      const TensorView& k_cache, const TensorView& v_cache,
                                      const TensorView& q_out, const TensorView& gate_out,
                                      int start_pos, int num_heads_q, int num_heads_kv,
                                      int head_dim, int rotary_dim, float theta, float eps) {
    if (!full_qkv.valid() || !q_norm.valid() || !k_norm.valid() ||
        !k_cache.valid() || !v_cache.valid() || !q_out.valid() || !gate_out.valid() ||
        full_qkv.dtype != DType::BF16 || q_norm.dtype != DType::BF16 || k_norm.dtype != DType::BF16 ||
        k_cache.dtype != DType::BF16 || v_cache.dtype != DType::BF16 ||
        q_out.dtype != DType::BF16 || gate_out.dtype != DType::BF16 ||
        k_cache.ndim < 2 || v_cache.ndim < 2 ||
        num_heads_q <= 0 || num_heads_kv <= 0 || head_dim <= 0 ||
        rotary_dim <= 0 || (rotary_dim & 1) != 0 || rotary_dim > head_dim) {
        throw AurexException("decode_prepare_qgkv_partial_bf16 invalid arguments");
    }
    const int max_seq_len = static_cast<int>(k_cache.shape[k_cache.ndim - 2]);
    if (start_pos < 0 || start_pos >= max_seq_len) {
        throw AurexException("decode_prepare_qgkv_partial_bf16 start_pos out of range");
    }
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_heads_q + num_heads_kv) * 16), sycl::range<1>(16)),
        DecodePrepareQgkvPartialBf16Kernel{
            full_qkv.ptr<bf16>(), q_norm.ptr<bf16>(), k_norm.ptr<bf16>(),
            q_out.ptr<bf16>(), gate_out.ptr<bf16>(),
            k_cache.ptr<bf16>(), v_cache.ptr<bf16>(),
            start_pos, num_heads_q, num_heads_kv, head_dim, rotary_dim,
            max_seq_len, theta, eps});
}

void gdn_decode_bf16(Context& ctx, const TensorView& linear_all,
                     const TensorView& conv_w, const TensorView& norm_w,
                     const TensorView& a_log, const TensorView& dt_bias,
                     const TensorView& state, const TensorView& conv_state,
                     const TensorView& out,
                     int conv_head, int q_heads, int v_heads,
                     float eps, float scale) {
    if (!linear_all.valid() || !conv_w.valid() || !norm_w.valid() ||
        !a_log.valid() || !dt_bias.valid() || !state.valid() ||
        !conv_state.valid() || !out.valid() ||
        linear_all.dtype != DType::BF16 || conv_w.dtype != DType::BF16 ||
        norm_w.dtype != DType::F32 || a_log.dtype != DType::F32 ||
        dt_bias.dtype != DType::BF16 || state.dtype != DType::F32 ||
        conv_state.dtype != DType::F32 || out.dtype != DType::BF16 ||
        conv_head < 0 || conv_head >= 3 ||
        q_heads <= 0 || v_heads <= 0 || (v_heads % q_heads) != 0) {
        throw AurexException("gdn_decode_bf16 invalid arguments");
    }
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(128.0f));
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(v_heads) * 128), sycl::range<1>(128)),
        GdnDecodeBf16Kernel{
            linear_all.ptr<bf16>(), conv_w.ptr<bf16>(), norm_w.ptr<float>(),
            a_log.ptr<float>(), dt_bias.ptr<bf16>(),
            state.ptr<float>(), conv_state.ptr<float>(), out.ptr<bf16>(),
            conv_head, q_heads, v_heads, eps, eff_scale});
    if (v_heads > q_heads) {
        const int qkv_dim = (2 * q_heads + v_heads) * 128;
        constexpr int wg = 256;
        const int wgs = (qkv_dim + wg - 1) / wg;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
            GdnCommitConvHistoryBf16Kernel{
                linear_all.ptr<bf16>(), conv_state.ptr<float>(), conv_head, qkv_dim});
    }
}

void gdn_chunk_scan_f32(Context& ctx, const TensorView& prepared,
                        const TensorView& state, const TensorView& raw_out,
                        int heads, int count) {
    if (!prepared.valid() || !state.valid() || !raw_out.valid() ||
        prepared.dtype != DType::F32 || state.dtype != DType::F32 || raw_out.dtype != DType::F32 ||
        heads <= 0 || count <= 0) {
        throw AurexException("gdn_chunk_scan_f32 requires valid F32 prepared/state/raw_out and heads/count > 0");
    }
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(
            sycl::range<1>(static_cast<size_t>(heads) * EsimdGdnChunkScanKernel::kWg),
            sycl::range<1>(EsimdGdnChunkScanKernel::kWg)),
        EsimdGdnChunkScanKernel{
            prepared.ptr<float>(), state.ptr<float>(), raw_out.ptr<float>(), heads, count});
}

void argmax_bf16(Context& ctx, const TensorView& logits, const TensorView& out_idx) {
    if (!logits.valid() || !out_idx.valid() ||
        logits.dtype != DType::BF16 || out_idx.dtype != DType::I32 ||
        out_idx.numel() < 1 || logits.numel() <= 0 ||
        (logits.ndim == 2 && logits.shape[0] != 1) || logits.ndim > 2) {
        throw AurexException("argmax_bf16 requires 1D or [1, V] BF16 logits and I32 out_idx");
    }
    const int vocab_size = static_cast<int>(logits.numel());
    auto* scratch = static_cast<int32_t*>(ctx.scratch_buffer(static_cast<size_t>(kArgmaxGroups * 2) * sizeof(int32_t)));
    int32_t* pk = scratch;
    int32_t* pi = scratch + kArgmaxGroups;
    const uint16_t* raw = reinterpret_cast<const uint16_t*>(logits.data);
    int32_t* out = out_idx.ptr<int32_t>();
    auto& q = ctx.sycl_queue();
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(kArgmaxGroups * kArgmaxThreadsPerWg)),
                          sycl::range<1>(static_cast<size_t>(kArgmaxThreadsPerWg))),
        EsimdArgmaxPass1Kernel{raw, pk, pi, vocab_size});
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
        EsimdArgmaxPass2Kernel{pk, pi, out});
}

namespace detail {
std::string append_gemv_bf16_gate_up_swiglu_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                               const TensorView& W_nk, const TensorView& x,
                                               const TensorView& y) {
    const int rows = (x.ndim == 1) ? 1 : static_cast<int>(x.shape[0]);
    if (rows == 1) return append_gemv_bf16_gate_up_swiglu_impl<1>(ctx, cmd_list, W_nk, x, y, 1);
    if (rows == 2) return append_gemv_bf16_gate_up_swiglu_impl<2>(ctx, cmd_list, W_nk, x, y, 2);
    if (rows == 3) return append_gemv_bf16_gate_up_swiglu_impl<3>(ctx, cmd_list, W_nk, x, y, 3);
    if (rows == 4) return append_gemv_bf16_gate_up_swiglu_impl<4>(ctx, cmd_list, W_nk, x, y, 4);
    return append_gemv_bf16_gate_up_swiglu_impl<0>(ctx, cmd_list, W_nk, x, y, rows);
}

std::string append_gdn_decode_bf16_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& linear_all, const TensorView& conv_w,
    const TensorView& norm_w, const TensorView& a_log, const TensorView& dt_bias,
    const TensorView& state, const TensorView& conv_state, const TensorView& out,
    const GraphControl* d_ctrl, int q_heads, int v_heads, float eps, float scale) {
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            GdnDecodeBf16CtrlKernel{
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, 0, 0, 0.0f, 0.0f});
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            GdnCommitConvHistoryBf16CtrlKernel{nullptr, nullptr, nullptr, 0});
    }
    const bf16* lap = linear_all.ptr<bf16>();
    const bf16* cwp = conv_w.ptr<bf16>();
    const float* nwp = norm_w.ptr<float>();
    const float* alp = a_log.ptr<float>();
    const bf16* dtp = dt_bias.ptr<bf16>();
    float* stp = state.ptr<float>();
    float* csp = conv_state.ptr<float>();
    bf16* op = out.ptr<bf16>();
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(128.0f));

    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<GdnDecodeBf16CtrlKernel>(ctx, "gdn_decode_bf16_ctrl", 13).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(lap), &lap), "gdn arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(cwp), &cwp), "gdn arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(nwp), &nwp), "gdn arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(alp), &alp), "gdn arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(dtp), &dtp), "gdn arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(stp), &stp), "gdn arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(csp), &csp), "gdn arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(op), &op), "gdn arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(d_ctrl), &d_ctrl), "gdn arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(q_heads), &q_heads), "gdn arg9");
    ze_check(zeKernelSetArgumentValue(zk, 10, sizeof(v_heads), &v_heads), "gdn arg10");
    ze_check(zeKernelSetArgumentValue(zk, 11, sizeof(eps), &eps), "gdn arg11");
    ze_check(zeKernelSetArgumentValue(zk, 12, sizeof(eff_scale), &eff_scale), "gdn arg12");
    ze_check(zeKernelSetGroupSize(zk, 128, 1, 1), "setGroupSize(gdn_decode_bf16_ctrl)");
    ze_group_count_t d{static_cast<uint32_t>(v_heads), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(gdn_decode_bf16_ctrl)");

    if (v_heads > q_heads) {
        ze_check(zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr),
                 "barrier(gdn_commit_conv)");
        const int qkv_dim = (2 * q_heads + v_heads) * 128;
        ze_kernel_handle_t zk2 =
            ctx.kernel_registry()
                .get_or_load<GdnCommitConvHistoryBf16CtrlKernel>(ctx, "gdn_commit_conv_history_bf16_ctrl", 4)
                .ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk2, 0, sizeof(lap), &lap), "gdn_conv arg0");
        ze_check(zeKernelSetArgumentValue(zk2, 1, sizeof(csp), &csp), "gdn_conv arg1");
        ze_check(zeKernelSetArgumentValue(zk2, 2, sizeof(d_ctrl), &d_ctrl), "gdn_conv arg2");
        ze_check(zeKernelSetArgumentValue(zk2, 3, sizeof(qkv_dim), &qkv_dim), "gdn_conv arg3");
        constexpr uint32_t wg = 256;
        const uint32_t wgs = static_cast<uint32_t>((qkv_dim + wg - 1) / wg);
        ze_check(zeKernelSetGroupSize(zk2, wg, 1, 1), "setGroupSize(gdn_commit_conv)");
        ze_group_count_t d2{wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk2, &d2, nullptr, 0, nullptr),
                 "append(gdn_commit_conv)");
        return "gdn_decode_bf16_ctrl+commit_conv";
    }
    return "gdn_decode_bf16_ctrl";
}

// =========================================================================
// Long-Context 262K QGKV Ext (BF16/INT8 + Direct/Streamed) & KV Stream Resolve
// =========================================================================

namespace {

inline int8_t quant_i8_kv(float val, float scale) {
    if (!(sycl::fabs(val) < 3.402823466e38f) || !(scale > 0.0f)) return int8_t(0);
    return static_cast<int8_t>(sycl::rint(sycl::clamp(val / scale, -127.0f, 127.0f)));
}

template <bool IsInt8, bool Streamed>
inline void run_decode_prepare_qgkv_ext(
    sycl::nd_item<1> it,
    const bf16* full_qkv, const bf16* q_norm, const bf16* k_norm,
    bf16* q_out, bf16* gate_out,
    void* k_cache, void* v_cache,
    float* k_scale, float* v_scale,
    const KvStreamWriteDesc* stream_desc,
    const GraphControl* ctrl,
    int num_heads_q, int num_heads_kv, int head_dim,
    int rotary_dim, int max_seq_len, float theta, float eps) {
    const int heads_total = num_heads_q + num_heads_kv;
    const int gid = static_cast<int>(it.get_group(0));
    const int row = gid / heads_total;
    const int head = gid - row * heads_total;
    const int lid = static_cast<int>(it.get_local_id(0));
    const int half_rot = rotary_dim >> 1;
    const int active_pos = ctrl[row].step;
    // Only rotary coordinates shift after a vision prefix. KV slots use physical steps.
    const float pos_f = static_cast<float>(active_pos + ctrl[row].reserved0);
    const float neg_log2_theta_inv_rot = -sycl::native::log2(theta) / static_cast<float>(rotary_dim);
    auto sg = it.get_sub_group();

    const size_t q_packed_dim = static_cast<size_t>(num_heads_q) * static_cast<size_t>(head_dim) * 2u;
    const size_t kv_dim = static_cast<size_t>(num_heads_kv) * static_cast<size_t>(head_dim);
    const size_t full_qkv_stride = q_packed_dim + 2u * kv_dim;
    const size_t q_row_stride = static_cast<size_t>(num_heads_q) * static_cast<size_t>(head_dim);
    const bf16* row_qkv = full_qkv + static_cast<size_t>(row) * full_qkv_stride;

    if (head < num_heads_q) {
        const bf16* packed_in = row_qkv + static_cast<size_t>(head) * static_cast<size_t>(head_dim * 2);
        bf16* q_dst = q_out + static_cast<size_t>(row) * q_row_stride + static_cast<size_t>(head) * head_dim;
        bf16* gate_dst = gate_out + static_cast<size_t>(row) * q_row_stride + static_cast<size_t>(head) * head_dim;

        float sum_sq = 0.0f;
        for (int d = lid; d < head_dim; d += 16) {
            const float qv = static_cast<float>(packed_in[d]);
            gate_dst[d] = packed_in[head_dim + d];
            sum_sq += qv * qv;
        }
        const float q_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
        const float q_inv_rms = sycl::rsqrt(q_sum / static_cast<float>(head_dim) + eps);

        for (int d = lid; d < half_rot; d += 16) {
            const float v0 = static_cast<float>(bf16(
                static_cast<float>(packed_in[d]) * q_inv_rms * static_cast<float>(q_norm[d])));
            const float v1 = static_cast<float>(bf16(
                static_cast<float>(packed_in[d + half_rot]) * q_inv_rms * static_cast<float>(q_norm[d + half_rot])));
            const float freq = sycl::native::exp2(static_cast<float>(2 * d) * neg_log2_theta_inv_rot);
            const float angle = pos_f * freq;
            const float c = sycl::native::cos(angle);
            const float s = sycl::native::sin(angle);
            q_dst[d] = bf16(v0 * c - v1 * s);
            q_dst[d + half_rot] = bf16(v1 * c + v0 * s);
        }
        for (int d = rotary_dim + lid; d < head_dim; d += 16) {
            q_dst[d] = bf16(static_cast<float>(packed_in[d]) * q_inv_rms * static_cast<float>(q_norm[d]));
        }
        return;
    }

    const int kv_h = head - num_heads_q;
    if (kv_h >= num_heads_kv) return;

    const bf16* k_in = row_qkv + q_packed_dim + static_cast<size_t>(kv_h) * head_dim;
    const bf16* v_in = row_qkv + q_packed_dim + kv_dim + static_cast<size_t>(kv_h) * head_dim;

    float sum_sq = 0.0f;
    for (int d = lid; d < head_dim; d += 16) {
        const float kv = static_cast<float>(k_in[d]);
        sum_sq += kv * kv;
    }
    const float k_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
    const float k_inv_rms = sycl::rsqrt(k_sum / static_cast<float>(head_dim) + eps);

    int phys_slot = -1;
    int phys_pos = active_pos;
    if constexpr (Streamed) {
        phys_slot = stream_desc->page_table[active_pos >> 2];
        phys_pos = (phys_slot << 2) | (active_pos & 3);
    }
    const bool write_slot = (!Streamed) || (phys_slot >= 0);
    const size_t cache_base =
        (static_cast<size_t>(kv_h) * static_cast<size_t>(max_seq_len) +
         static_cast<size_t>(phys_pos)) * static_cast<size_t>(head_dim);

    int host_seg = 0;
    int host_local_pos = active_pos;
    int host_seg_stride = max_seq_len;
    void* host_k_ptr = nullptr;
    void* host_v_ptr = nullptr;
    float* host_ks_ptr = nullptr;
    float* host_vs_ptr = nullptr;
    size_t host_base = 0u;
    if constexpr (Streamed) {
        host_seg = active_pos / stream_desc->segment_tokens;
        host_local_pos = active_pos - host_seg * stream_desc->segment_tokens;
        host_seg_stride = (host_seg + 1 < stream_desc->num_segments)
            ? stream_desc->segment_tokens : stream_desc->last_segment_tokens;
        host_k_ptr = stream_desc->host_k[host_seg];
        host_v_ptr = stream_desc->host_v[host_seg];
        host_ks_ptr = stream_desc->host_k_scale[host_seg];
        host_vs_ptr = stream_desc->host_v_scale[host_seg];
        host_base = (static_cast<size_t>(kv_h) * static_cast<size_t>(host_seg_stride) +
                     static_cast<size_t>(host_local_pos)) * static_cast<size_t>(head_dim);
    }

    if constexpr (!IsInt8) {
        bf16* k_dst = static_cast<bf16*>(k_cache) + cache_base;
        bf16* v_dst = static_cast<bf16*>(v_cache) + cache_base;
        bf16* hk_dst = Streamed ? (static_cast<bf16*>(host_k_ptr) + host_base) : nullptr;
        bf16* hv_dst = Streamed ? (static_cast<bf16*>(host_v_ptr) + host_base) : nullptr;

        for (int d = lid; d < head_dim; d += 16) {
            const bf16 vv = v_in[d];
            if constexpr (Streamed) hv_dst[d] = vv;
            if (write_slot) v_dst[d] = vv;
        }
        for (int d = lid; d < half_rot; d += 16) {
            const float v0 = static_cast<float>(bf16(
                static_cast<float>(k_in[d]) * k_inv_rms * static_cast<float>(k_norm[d])));
            const float v1 = static_cast<float>(bf16(
                static_cast<float>(k_in[d + half_rot]) * k_inv_rms * static_cast<float>(k_norm[d + half_rot])));
            const float freq = sycl::native::exp2(static_cast<float>(2 * d) * neg_log2_theta_inv_rot);
            const float angle = pos_f * freq;
            const float c = sycl::native::cos(angle);
            const float s = sycl::native::sin(angle);
            const bf16 r0 = bf16(v0 * c - v1 * s);
            const bf16 r1 = bf16(v1 * c + v0 * s);
            if constexpr (Streamed) {
                hk_dst[d] = r0;
                hk_dst[d + half_rot] = r1;
            }
            if (write_slot) {
                k_dst[d] = r0;
                k_dst[d + half_rot] = r1;
            }
        }
        for (int d = rotary_dim + lid; d < head_dim; d += 16) {
            const bf16 rv = bf16(static_cast<float>(k_in[d]) * k_inv_rms * static_cast<float>(k_norm[d]));
            if constexpr (Streamed) hk_dst[d] = rv;
            if (write_slot) k_dst[d] = rv;
        }
    } else {
        struct QgkvI8Slm { float k_rot[256]; };
        auto slm_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<QgkvI8Slm>(it.get_group());
        float* k_rot = slm_ptr->k_rot;

        float kamax = 0.0f;
        for (int d = lid; d < half_rot; d += 16) {
            const float v0 = static_cast<float>(bf16(
                static_cast<float>(k_in[d]) * k_inv_rms * static_cast<float>(k_norm[d])));
            const float v1 = static_cast<float>(bf16(
                static_cast<float>(k_in[d + half_rot]) * k_inv_rms * static_cast<float>(k_norm[d + half_rot])));
            const float freq = sycl::native::exp2(static_cast<float>(2 * d) * neg_log2_theta_inv_rot);
            const float angle = pos_f * freq;
            const float c = sycl::native::cos(angle);
            const float s = sycl::native::sin(angle);
            const float r0 = static_cast<float>(bf16(v0 * c - v1 * s));
            const float r1 = static_cast<float>(bf16(v1 * c + v0 * s));
            k_rot[d] = r0;
            k_rot[d + half_rot] = r1;
            kamax = sycl::fmax(kamax, sycl::fmax(sycl::fabs(r0), sycl::fabs(r1)));
        }
        for (int d = rotary_dim + lid; d < head_dim; d += 16) {
            const float rv = static_cast<float>(bf16(
                static_cast<float>(k_in[d]) * k_inv_rms * static_cast<float>(k_norm[d])));
            k_rot[d] = rv;
            kamax = sycl::fmax(kamax, sycl::fabs(rv));
        }
        float vamax = 0.0f;
        for (int d = lid; d < head_dim; d += 16) {
            vamax = sycl::fmax(vamax, sycl::fabs(static_cast<float>(v_in[d])));
        }
        const float ks = sycl::reduce_over_group(sg, kamax, sycl::maximum<float>()) / 127.0f;
        const float vs = sycl::reduce_over_group(sg, vamax, sycl::maximum<float>()) / 127.0f;

        if (lid == 0) {
            if constexpr (Streamed) {
                const size_t hs_off = static_cast<size_t>(kv_h) * host_seg_stride + host_local_pos;
                host_ks_ptr[hs_off] = ks;
                host_vs_ptr[hs_off] = vs;
            }
            if (write_slot) {
                const size_t cs_off = static_cast<size_t>(kv_h) * max_seq_len + phys_pos;
                k_scale[cs_off] = ks;
                v_scale[cs_off] = vs;
            }
        }
        int8_t* k_dst = static_cast<int8_t*>(k_cache) + cache_base;
        int8_t* v_dst = static_cast<int8_t*>(v_cache) + cache_base;
        int8_t* hk_dst = Streamed ? (static_cast<int8_t*>(host_k_ptr) + host_base) : nullptr;
        int8_t* hv_dst = Streamed ? (static_cast<int8_t*>(host_v_ptr) + host_base) : nullptr;
        for (int d = lid; d < head_dim; d += 16) {
            const int8_t kq = quant_i8_kv(k_rot[d], ks);
            const int8_t vq = quant_i8_kv(static_cast<float>(v_in[d]), vs);
            if constexpr (Streamed) {
                hk_dst[d] = kq;
                hv_dst[d] = vq;
            }
            if (write_slot) {
                k_dst[d] = kq;
                v_dst[d] = vq;
            }
        }
    }
}

struct DecodePrepareQgkvExtBf16DirectKernel {
    const bf16* full_qkv; const bf16* q_norm; const bf16* k_norm;
    bf16* q_out; bf16* gate_out; void* k_cache; void* v_cache;
    const GraphControl* ctrl;
    int num_heads_q; int num_heads_kv; int head_dim; int rotary_dim; int max_seq_len;
    float theta; float eps;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        run_decode_prepare_qgkv_ext<false, false>(
            it, full_qkv, q_norm, k_norm, q_out, gate_out, k_cache, v_cache,
            nullptr, nullptr, nullptr, ctrl,
            num_heads_q, num_heads_kv, head_dim, rotary_dim, max_seq_len, theta, eps);
    }
};

struct DecodePrepareQgkvExtBf16StreamKernel {
    const bf16* full_qkv; const bf16* q_norm; const bf16* k_norm;
    bf16* q_out; bf16* gate_out; void* k_cache; void* v_cache;
    const KvStreamWriteDesc* stream_desc;
    const GraphControl* ctrl;
    int num_heads_q; int num_heads_kv; int head_dim; int rotary_dim; int max_seq_len;
    float theta; float eps;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        run_decode_prepare_qgkv_ext<false, true>(
            it, full_qkv, q_norm, k_norm, q_out, gate_out, k_cache, v_cache,
            nullptr, nullptr, stream_desc, ctrl,
            num_heads_q, num_heads_kv, head_dim, rotary_dim, max_seq_len, theta, eps);
    }
};

struct DecodePrepareQgkvExtI8DirectKernel {
    const bf16* full_qkv; const bf16* q_norm; const bf16* k_norm;
    bf16* q_out; bf16* gate_out; void* k_cache; void* v_cache;
    float* k_scale; float* v_scale;
    const GraphControl* ctrl;
    int num_heads_q; int num_heads_kv; int head_dim; int rotary_dim; int max_seq_len;
    float theta; float eps;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        run_decode_prepare_qgkv_ext<true, false>(
            it, full_qkv, q_norm, k_norm, q_out, gate_out, k_cache, v_cache,
            k_scale, v_scale, nullptr, ctrl,
            num_heads_q, num_heads_kv, head_dim, rotary_dim, max_seq_len, theta, eps);
    }
};

struct DecodePrepareQgkvExtI8StreamKernel {
    const bf16* full_qkv; const bf16* q_norm; const bf16* k_norm;
    bf16* q_out; bf16* gate_out; void* k_cache; void* v_cache;
    float* k_scale; float* v_scale;
    const KvStreamWriteDesc* stream_desc;
    const GraphControl* ctrl;
    int num_heads_q; int num_heads_kv; int head_dim; int rotary_dim; int max_seq_len;
    float theta; float eps;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        run_decode_prepare_qgkv_ext<true, true>(
            it, full_qkv, q_norm, k_norm, q_out, gate_out, k_cache, v_cache,
            k_scale, v_scale, stream_desc, ctrl,
            num_heads_q, num_heads_kv, head_dim, rotary_dim, max_seq_len, theta, eps);
    }
};

struct QsaKvStreamClockSlm {
    int sh[4];
    int warp_sums[16];
};

// Native L0 CLOCK page-table lookup + victim eviction for streamed QSA KV (1 WG x 256 threads, SG16).
struct QsaKvStreamLookupClockCtrlKernel {
    static constexpr int kWg = 256;
    static constexpr int kSg = 16;
    static constexpr int kNw = kWg / kSg; // 16

    const QsaKvStreamMapDesc* map_desc;
    const int32_t* logical_blocks;
    int32_t* resolved_blocks_out;
    const GraphControl* ctrl;
    int rows;
    int block_topk;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        using g_atomic = sycl::atomic_ref<
            int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
            sycl::access::address_space::global_space>;
        using l_atomic = sycl::atomic_ref<
            int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
            sycl::access::address_space::local_space>;

        auto slm_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<QsaKvStreamClockSlm>(it.get_group());
        int* sh = slm_ptr->sh;
        int* warp_sums = slm_ptr->warp_sums;
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int tid = static_cast<int>(it.get_local_id(0));
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int w = static_cast<int>(sg.get_group_linear_id());

        const QsaKvStreamMapDesc mm = *map_desc;
        const int start_pos = ctrl[0].step;
        const int stride = block_topk + 4;
        const int epoch = mm.ctl[0] + 1;

        if (tid == 0) {
            sh[0] = 0;
            sh[1] = 0;
        }
        sycl::group_barrier(grp);

        l_atomic s_nmiss(sh[0]);
        l_atomic s_lookups(sh[1]);
        int lookups = 0;
        for (int r = 0; r < rows; ++r) {
            const int visible_len = start_pos + r + 1;
            const int num_comp = visible_len >> 2;
            const int tail_len = visible_len & 3;
            const int n_act = (num_comp > block_topk) ? block_topk : num_comp;
            const int32_t* row_logical =
                logical_blocks ? (logical_blocks + static_cast<size_t>(r) * stride) : nullptr;
            for (int i = tid; i < n_act; i += kWg) {
                const int b = row_logical ? row_logical[i] : i;
                ++lookups;
                const int sl = mm.page_table[b];
                if (sl >= 0) {
                    mm.slot_stamp[sl] = epoch;
                    mm.slot_ref[sl] = 1;
                } else if (sl == -1) {
                    int expected = -1;
                    if (g_atomic(mm.page_table[b]).compare_exchange_strong(expected, -2)) {
                        mm.miss_block[s_nmiss.fetch_add(1)] = b;
                    }
                }
            }
            if (tail_len > 0 && tid == 0) {
                const int b_tail = num_comp;
                ++lookups;
                const int sl = mm.page_table[b_tail];
                if (sl >= 0) {
                    mm.slot_stamp[sl] = epoch;
                    mm.slot_ref[sl] = 1;
                } else if (sl == -1) {
                    int expected = -1;
                    if (g_atomic(mm.page_table[b_tail]).compare_exchange_strong(expected, -2)) {
                        mm.miss_block[s_nmiss.fetch_add(1)] = b_tail;
                    }
                }
            }
        }
        s_lookups.fetch_add(lookups);
        sycl::group_barrier(grp);

        const int need = sh[0];
        const int n = mm.n_slots;
        int hand = mm.ctl[1];
        int got = 0;
        for (int scanned = 0; got < need && scanned < 3 * n; scanned += kWg) {
            const int j = static_cast<int>((static_cast<long long>(hand) + tid) % n);
            const bool mine = (mm.slot_stamp[j] == epoch);
            const bool cand = !mine && (mm.slot_block[j] < 0 || mm.slot_ref[j] == 0);
            const int v = cand ? 1 : 0;
            const int x = sycl::inclusive_scan_over_group(sg, v, sycl::plus<int>());
            if (lane == kSg - 1) warp_sums[w] = x;
            sycl::group_barrier(grp);
            if (w == 0) {
                const int y = sycl::inclusive_scan_over_group(sg, warp_sums[lane], sycl::plus<int>());
                warp_sums[lane] = y;
            }
            sycl::group_barrier(grp);
            const int total = warp_sums[kNw - 1];
            const int rank = x - v + (w > 0 ? warp_sums[w - 1] : 0);
            const int want = need - got;
            if (tid == 0) sh[2] = kWg;
            sycl::group_barrier(grp);
            if (cand && rank == want - 1) sh[2] = tid + 1;
            sycl::group_barrier(grp);
            const int cut = sh[2];
            if (cand && rank < want) {
                mm.miss_slot[got + rank] = j;
                mm.slot_stamp[j] = epoch;
            } else if (tid < cut && !mine) {
                mm.slot_ref[j] = 0;
            }
            got += (total < want) ? total : want;
            hand = static_cast<int>((static_cast<long long>(hand) + cut) % n);
            sycl::group_barrier(grp);
        }

        const int placed = (got < need) ? got : need;
        for (int k = tid; k < need; k += kWg) {
            const int b = mm.miss_block[k];
            if (k >= placed) {
                mm.page_table[b] = -1;
                continue;
            }
            const int sl = mm.miss_slot[k];
            const int old = mm.slot_block[sl];
            if (old >= 0) mm.page_table[old] = -1;
            mm.slot_block[sl] = b;
            mm.slot_stamp[sl] = epoch;
            mm.slot_ref[sl] = 1;
            mm.page_table[b] = sl;
        }
        sycl::group_barrier(grp);

        for (int r = 0; r < rows; ++r) {
            const int visible_len = start_pos + r + 1;
            const int num_comp = visible_len >> 2;
            const int tail_len = visible_len & 3;
            const int n_act = (num_comp > block_topk) ? block_topk : num_comp;
            const int32_t* row_logical =
                logical_blocks ? (logical_blocks + static_cast<size_t>(r) * stride) : nullptr;
            int32_t* row_out = resolved_blocks_out + static_cast<size_t>(r) * stride;
            for (int i = tid; i < n_act; i += kWg) {
                const int b = row_logical ? row_logical[i] : i;
                row_out[i] = mm.page_table[b];
            }
            if (tail_len > 0 && tid < tail_len) {
                const int tail_sl = mm.page_table[num_comp];
                row_out[n_act + tid] = (tail_sl << 2) + tid;
            }
        }

        if (tid == 0) {
            mm.ctl[0] = epoch;
            mm.ctl[1] = hand;
            mm.ctl[2] = placed;
            if (placed < need) mm.ctl[3] = 1;
            auto* counters = reinterpret_cast<unsigned long long*>(mm.ctl + 4);
            counters[0] += static_cast<unsigned long long>(placed);
            counters[1] += static_cast<unsigned long long>(sh[1]);
            counters[2] += 1ull;
        }
    }
};

template <bool IsInt8>
SYCL_ESIMD_FUNCTION inline void run_qsa_kv_stream_copy_misses(
    sycl::nd_item<1> it,
    const QsaKvStreamMapDesc* map_desc,
    const KvStreamWriteDesc* stream_desc,
    void* slots_k, void* slots_v,
    float* slots_k_scale, float* slots_v_scale,
    int kv_heads, int slot_tokens, int head_dim) {
    const int need = map_desc->ctl[2];
    if (need <= 0) return;
    const int wg = static_cast<int>(it.get_group(0));
    const int lid = static_cast<int>(it.get_local_linear_id());
    constexpr int kCopyGroups = 32;
    constexpr int kCopyWg = 16;

    const int host_capacity = stream_desc->host_capacity;
    const int seg_tokens = stream_desc->segment_tokens;
    const int last_seg_tokens = stream_desc->last_segment_tokens;
    const int num_segments = stream_desc->num_segments;
    const size_t elem_bytes = IsInt8 ? 1u : 2u;
    const size_t token_bytes = static_cast<size_t>(head_dim) * elem_bytes;
    const int chunks64_per_tok = static_cast<int>(token_bytes >> 6); // head_dim*elem_bytes / 64 (4 for I8 D=256, 8 for BF16 D=256)
    const size_t slot_head_bytes = static_cast<size_t>(slot_tokens) * token_bytes;
    uint8_t* sk_ptr = static_cast<uint8_t*>(slots_k);
    uint8_t* sv_ptr = static_cast<uint8_t*>(slots_v);

    for (int k = wg; k < need; k += kCopyGroups) {
        const int b = map_desc->miss_block[k];
        const int sl = map_desc->miss_slot[k];
        const int tok0 = b << 2;
        int valid_tokens = host_capacity - tok0;
        if (valid_tokens > 4) valid_tokens = 4;
        if (valid_tokens <= 0) continue;

        const int seg = tok0 / seg_tokens;
        const int local_tok0 = tok0 - seg * seg_tokens;
        const int seg_stride = (seg + 1 < num_segments) ? seg_tokens : last_seg_tokens;
        const uint8_t* hk_ptr = static_cast<const uint8_t*>(stream_desc->host_k[seg]);
        const uint8_t* hv_ptr = static_cast<const uint8_t*>(stream_desc->host_v[seg]);
        const size_t host_head_bytes = static_cast<size_t>(seg_stride) * token_bytes;
        const size_t src_tok_off = static_cast<size_t>(local_tok0) * token_bytes;
        const size_t dst_tok_off = static_cast<size_t>(sl << 2) * token_bytes;
        const int total_chunks64 = valid_tokens * chunks64_per_tok;

        for (int h = 0; h < kv_heads; ++h) {
            const uint8_t* src_k = hk_ptr + static_cast<size_t>(h) * host_head_bytes + src_tok_off;
            const uint8_t* src_v = hv_ptr + static_cast<size_t>(h) * host_head_bytes + src_tok_off;
            uint8_t* dst_k = sk_ptr + static_cast<size_t>(h) * slot_head_bytes + dst_tok_off;
            uint8_t* dst_v = sv_ptr + static_cast<size_t>(h) * slot_head_bytes + dst_tok_off;
            for (int c = lid; c < total_chunks64; c += kCopyWg) {
                const size_t off = static_cast<size_t>(c) << 6;
                esimd_simd<uint32_t, 16> kv = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(src_k + off));
                esimd_simd<uint32_t, 16> vv = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(src_v + off));
                esimd::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(dst_k + off), kv);
                esimd::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(dst_v + off), vv);
            }
            if constexpr (IsInt8) {
                if (lid < valid_tokens) {
                    const float* hks = stream_desc->host_k_scale[seg];
                    const float* hvs = stream_desc->host_v_scale[seg];
                    const size_t h_off = static_cast<size_t>(h) * seg_stride + local_tok0 + lid;
                    const size_t s_off = static_cast<size_t>(h) * slot_tokens + (sl << 2) + lid;
                    slots_k_scale[s_off] = hks[h_off];
                    slots_v_scale[s_off] = hvs[h_off];
                }
            }
        }
    }
}

struct EsimdQsaKvStreamCopyMissesBf16Kernel {
    static constexpr int kWg = 16;
    const QsaKvStreamMapDesc* map_desc;
    const KvStreamWriteDesc* stream_desc;
    void* slots_k; void* slots_v;
    int kv_heads; int slot_tokens; int head_dim;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        run_qsa_kv_stream_copy_misses<false>(
            it, map_desc, stream_desc, slots_k, slots_v, nullptr, nullptr, kv_heads, slot_tokens, head_dim);
    }
};

struct EsimdQsaKvStreamCopyMissesI8Kernel {
    static constexpr int kWg = 16;
    const QsaKvStreamMapDesc* map_desc;
    const KvStreamWriteDesc* stream_desc;
    void* slots_k; void* slots_v;
    float* slots_k_scale; float* slots_v_scale;
    int kv_heads; int slot_tokens; int head_dim;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        run_qsa_kv_stream_copy_misses<true>(
            it, map_desc, stream_desc, slots_k, slots_v, slots_k_scale, slots_v_scale, kv_heads, slot_tokens, head_dim);
    }
};

} // namespace

} // namespace detail

namespace l0 {
using detail::DecodePrepareQgkvExtBf16DirectKernel;
using detail::DecodePrepareQgkvExtBf16StreamKernel;
using detail::DecodePrepareQgkvExtI8DirectKernel;
using detail::DecodePrepareQgkvExtI8StreamKernel;
using detail::QsaKvStreamLookupClockCtrlKernel;
using detail::EsimdQsaKvStreamCopyMissesBf16Kernel;
using detail::EsimdQsaKvStreamCopyMissesI8Kernel;


std::string append_sigmoid_mul_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& x, const TensorView& gate,
                                       const TensorView& out) {
    const bf16* xp = x.ptr<bf16>();
    const bf16* gp = gate.ptr<bf16>();
    bf16* op = out.ptr<bf16>();
    const int total = static_cast<int>(x.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<SigmoidMulBf16Kernel>(ctx, "sigmoid_mul_bf16", 4).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "sigmul arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(gp), &gp), "sigmul arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "sigmul arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(total), &total), "sigmul arg3");
    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((total + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(sigmoid_mul_bf16)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(sigmoid_mul_bf16)");
    return "sigmoid_mul_bf16";
}

std::string append_decode_prepare_qgkv_partial_bf16_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& full_qkv, const TensorView& q_norm, const TensorView& k_norm,
    const TensorView& k_cache, const TensorView& v_cache,
    const TensorView& q_out, const TensorView& gate_out,
    const GraphControl* d_ctrl,
    int num_heads_q, int num_heads_kv, int head_dim, int rotary_dim,
    float theta, float eps) {
    if (!cmd_list || !d_ctrl ||
        !full_qkv.valid() || !q_norm.valid() || !k_norm.valid() ||
        !k_cache.valid() || !v_cache.valid() || !q_out.valid() || !gate_out.valid() ||
        full_qkv.dtype != DType::BF16 || q_norm.dtype != DType::BF16 ||
        k_norm.dtype != DType::BF16 || k_cache.dtype != DType::BF16 ||
        v_cache.dtype != DType::BF16 || q_out.dtype != DType::BF16 ||
        gate_out.dtype != DType::BF16 ||
        k_cache.ndim < 2 || v_cache.ndim < 2 ||
        num_heads_q <= 0 || num_heads_kv <= 0 || head_dim <= 0 ||
        rotary_dim <= 0 || (rotary_dim & 1) != 0 || rotary_dim > head_dim ||
        !std::isfinite(theta) || !(theta > 0.0f) || !std::isfinite(eps) || !(eps >= 0.0f)) {
        throw AurexException("append_decode_prepare_qgkv_partial_bf16_ctrl_l0: invalid args");
    }
    const int max_seq_len_chk = static_cast<int>(k_cache.shape[k_cache.ndim - 2]);
    if (max_seq_len_chk <= 0 || static_cast<int>(v_cache.shape[v_cache.ndim - 2]) != max_seq_len_chk) {
        throw AurexException("append_decode_prepare_qgkv_partial_bf16_ctrl_l0: invalid kv cache max_seq_len");
    }
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            DecodePrepareQgkvPartialBf16CtrlKernel{
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, 0, 0, 0, 0, 0, 0.0f, 0.0f});
    }
    const bf16* qkvp = full_qkv.ptr<bf16>();
    const bf16* qnp = q_norm.ptr<bf16>();
    const bf16* knp = k_norm.ptr<bf16>();
    bf16* qop = q_out.ptr<bf16>();
    bf16* gop = gate_out.ptr<bf16>();
    bf16* kcp = k_cache.ptr<bf16>();
    bf16* vcp = v_cache.ptr<bf16>();
    const int max_seq_len = static_cast<int>(k_cache.shape[k_cache.ndim - 2]);
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<DecodePrepareQgkvPartialBf16CtrlKernel>(ctx, "decode_prepare_qgkv_partial_bf16_ctrl", 15)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(qkvp), &qkvp), "prep_qgkv arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(qnp), &qnp), "prep_qgkv arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(knp), &knp), "prep_qgkv arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(qop), &qop), "prep_qgkv arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(gop), &gop), "prep_qgkv arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(kcp), &kcp), "prep_qgkv arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(vcp), &vcp), "prep_qgkv arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(d_ctrl), &d_ctrl), "prep_qgkv arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(num_heads_q), &num_heads_q), "prep_qgkv arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(num_heads_kv), &num_heads_kv), "prep_qgkv arg9");
    ze_check(zeKernelSetArgumentValue(zk, 10, sizeof(head_dim), &head_dim), "prep_qgkv arg10");
    ze_check(zeKernelSetArgumentValue(zk, 11, sizeof(rotary_dim), &rotary_dim), "prep_qgkv arg11");
    ze_check(zeKernelSetArgumentValue(zk, 12, sizeof(max_seq_len), &max_seq_len), "prep_qgkv arg12");
    ze_check(zeKernelSetArgumentValue(zk, 13, sizeof(theta), &theta), "prep_qgkv arg13");
    ze_check(zeKernelSetArgumentValue(zk, 14, sizeof(eps), &eps), "prep_qgkv arg14");
    ze_check(zeKernelSetGroupSize(zk, 16, 1, 1), "setGroupSize(prep_qgkv)");
    ze_group_count_t d{static_cast<uint32_t>(num_heads_q + num_heads_kv), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(prep_qgkv)");
    return "decode_prepare_qgkv_partial_bf16_ctrl";
}

std::string append_argmax_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& logits, const TensorView& part_keys,
    const TensorView& part_ids, const TensorView& out_idx,
    int32_t* host_out) {
    if (!logits.valid() || !part_keys.valid() || !part_ids.valid() || !out_idx.valid() ||
        logits.dtype != DType::BF16 || part_keys.dtype != DType::I32 ||
        part_ids.dtype != DType::I32 || out_idx.dtype != DType::I32 ||
        logits.numel() <= 0 || part_keys.numel() < kArgmaxGroups ||
        part_ids.numel() < kArgmaxGroups || out_idx.numel() < 1) {
        throw AurexException("append_argmax_bf16_l0 invalid tensor arguments");
    }
    const uint16_t* raw = reinterpret_cast<const uint16_t*>(logits.data);
    int32_t* pk = part_keys.ptr<int32_t>();
    int32_t* pi = part_ids.ptr<int32_t>();
    int32_t* out = out_idx.ptr<int32_t>();
    const int vocab_size = static_cast<int>(logits.numel());

    ze_kernel_handle_t zk1 =
        ctx.kernel_registry().get_or_load<EsimdArgmaxPass1Kernel>(ctx, "argmax_bf16_p1", 4).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk1, 0, sizeof(raw), &raw), "argmax_p1 arg0");
    ze_check(zeKernelSetArgumentValue(zk1, 1, sizeof(pk), &pk), "argmax_p1 arg1");
    ze_check(zeKernelSetArgumentValue(zk1, 2, sizeof(pi), &pi), "argmax_p1 arg2");
    ze_check(zeKernelSetArgumentValue(zk1, 3, sizeof(vocab_size), &vocab_size), "argmax_p1 arg3");
    ze_check(zeKernelSetGroupSize(zk1, static_cast<uint32_t>(kArgmaxThreadsPerWg), 1, 1),
             "setGroupSize(argmax_p1)");
    ze_group_count_t gc1{static_cast<uint32_t>(kArgmaxGroups), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk1, &gc1, nullptr, 0, nullptr),
             "append(argmax_p1)");
    ze_check(zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr), "barrier(argmax_p1)");

    ze_kernel_handle_t zk2 =
        ctx.kernel_registry().get_or_load<EsimdArgmaxPass2Kernel>(ctx, "argmax_bf16_p2", 3).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk2, 0, sizeof(pk), &pk), "argmax_p2 arg0");
    ze_check(zeKernelSetArgumentValue(zk2, 1, sizeof(pi), &pi), "argmax_p2 arg1");
    ze_check(zeKernelSetArgumentValue(zk2, 2, sizeof(out), &out), "argmax_p2 arg2");
    ze_check(zeKernelSetGroupSize(zk2, 1, 1, 1), "setGroupSize(argmax_p2)");
    ze_group_count_t gc2{1, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk2, &gc2, nullptr, 0, nullptr),
             "append(argmax_p2)");

    if (host_out != nullptr) {
        ze_check(zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr), "barrier(argmax_d2h)");
        ze_check(zeCommandListAppendMemoryCopy(
                     cmd_list, host_out, out, sizeof(int32_t), nullptr, 0, nullptr),
                 "copy(argmax_d2h)");
        return "argmax_bf16+d2h";
    }
    return "argmax_bf16";
}

std::string append_argmax_margin_rows_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* logits, int32_t* scratch_i32,
    ArgmaxMarginResult* dev_out, ArgmaxMarginResult* host_out,
    int rows, int vocab_size) {
    if (!logits || !scratch_i32 || !dev_out || rows < 1 || rows > 4 || vocab_size <= 0) {
        throw AurexException("append_argmax_margin_rows_bf16_l0 invalid arguments");
    }
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(kArgmaxThreadsPerWg), sycl::range<1>(kArgmaxThreadsPerWg)),
            EsimdArgmaxMarginRowsPass1Kernel{nullptr, nullptr, 0});
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
            EsimdArgmaxMarginRowsPass2Kernel{nullptr, nullptr});
    }
    const uint16_t* raw = reinterpret_cast<const uint16_t*>(logits);

    ze_kernel_handle_t zk1 =
        ctx.kernel_registry().get_or_load<EsimdArgmaxMarginRowsPass1Kernel>(
            ctx, "argmax_margin_rows_bf16_p1", 3).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk1, 0, sizeof(raw), &raw), "argmax_mr_p1 arg0");
    ze_check(zeKernelSetArgumentValue(zk1, 1, sizeof(scratch_i32), &scratch_i32), "argmax_mr_p1 arg1");
    ze_check(zeKernelSetArgumentValue(zk1, 2, sizeof(vocab_size), &vocab_size), "argmax_mr_p1 arg2");
    ze_check(zeKernelSetGroupSize(zk1, static_cast<uint32_t>(kArgmaxThreadsPerWg), 1, 1),
             "setGroupSize(argmax_mr_p1)");
    ze_group_count_t gc1{static_cast<uint32_t>(rows * kArgmaxGroups), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk1, &gc1, nullptr, 0, nullptr),
             "append(argmax_mr_p1)");
    ze_check(zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr), "barrier(argmax_mr_p1)");

    ze_kernel_handle_t zk2 =
        ctx.kernel_registry().get_or_load<EsimdArgmaxMarginRowsPass2Kernel>(
            ctx, "argmax_margin_rows_bf16_p2", 2).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk2, 0, sizeof(scratch_i32), &scratch_i32), "argmax_mr_p2 arg0");
    ze_check(zeKernelSetArgumentValue(zk2, 1, sizeof(dev_out), &dev_out), "argmax_mr_p2 arg1");
    ze_check(zeKernelSetGroupSize(zk2, 1, 1, 1), "setGroupSize(argmax_mr_p2)");
    ze_group_count_t gc2{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk2, &gc2, nullptr, 0, nullptr),
             "append(argmax_mr_p2)");

    if (host_out != nullptr) {
        ze_check(zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr), "barrier(argmax_mr_d2h)");
        ze_check(zeCommandListAppendMemoryCopy(
                     cmd_list, host_out, dev_out,
                     static_cast<size_t>(rows) * sizeof(ArgmaxMarginResult),
                     nullptr, 0, nullptr),
                 "copy(argmax_mr_d2h)");
        return "argmax_margin_rows_bf16+d2h";
    }
    return "argmax_margin_rows_bf16";
}

std::string append_decode_prepare_qgkv_partial_ext_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* full_qkv, const bf16* q_norm, const bf16* k_norm,
    bf16* q_out, bf16* gate_out,
    void* k_cache, void* v_cache, DType kv_dtype,
    float* k_scale, float* v_scale,
    const KvStreamWriteDesc* stream_desc,
    const GraphControl* d_ctrl,
    int rows, int num_heads_q, int num_heads_kv, int head_dim,
    int rotary_dim, int max_seq_len, float theta, float eps) {
    if (!cmd_list || !full_qkv || !q_norm || !k_norm || !q_out || !gate_out ||
        !k_cache || !v_cache || !d_ctrl ||
        rows < 1 || rows > 4 || num_heads_q <= 0 || num_heads_kv <= 0 ||
        head_dim <= 0 || head_dim > 256 || (head_dim & 15) != 0 ||
        rotary_dim <= 0 || (rotary_dim & 1) != 0 || rotary_dim > head_dim ||
        max_seq_len <= 0 || !std::isfinite(theta) || !(theta > 0.0f) ||
        !std::isfinite(eps) || !(eps >= 0.0f) ||
        (kv_dtype != DType::BF16 && kv_dtype != DType::I8)) {
        throw AurexException("append_decode_prepare_qgkv_partial_ext_ctrl_l0: invalid args");
    }
    const bool is_i8 = (kv_dtype == DType::I8);
    const bool streamed = (stream_desc != nullptr);
    if (is_i8 && (!k_scale || !v_scale)) {
        throw AurexException("append_decode_prepare_qgkv_partial_ext_ctrl_l0: I8 requires scales");
    }
    ze_kernel_handle_t zk = nullptr;
    std::string key;
    if (!is_i8 && !streamed) {
        using K = DecodePrepareQgkvExtBf16DirectKernel;
        if (false) ctx.sycl_queue().parallel_for(sycl::nd_range<1>(16, 16), K{nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,0,0,0,0,0,0.0f,0.0f});
        key = "decode_qgkv_ext_bf16_direct";
        zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 15).ze_kernel;
    } else if (!is_i8 && streamed) {
        using K = DecodePrepareQgkvExtBf16StreamKernel;
        if (false) ctx.sycl_queue().parallel_for(sycl::nd_range<1>(16, 16), K{nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,0,0,0,0,0,0.0f,0.0f});
        key = "decode_qgkv_ext_bf16_stream";
        zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 16).ze_kernel;
    } else if (is_i8 && !streamed) {
        using K = DecodePrepareQgkvExtI8DirectKernel;
        if (false) ctx.sycl_queue().parallel_for(sycl::nd_range<1>(16, 16), K{nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,0,0,0,0,0,0.0f,0.0f});
        key = "decode_qgkv_ext_i8_direct";
        zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 17).ze_kernel;
    } else {
        using K = DecodePrepareQgkvExtI8StreamKernel;
        if (false) ctx.sycl_queue().parallel_for(sycl::nd_range<1>(16, 16), K{nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,0,0,0,0,0,0.0f,0.0f});
        key = "decode_qgkv_ext_i8_stream";
        zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 18).ze_kernel;
    }

    uint32_t a = 0;
    ze_check(zeKernelSetArgumentValue(zk, a++, sizeof(full_qkv), &full_qkv), "qgkv_ext a0");
    ze_check(zeKernelSetArgumentValue(zk, a++, sizeof(q_norm), &q_norm), "qgkv_ext a1");
    ze_check(zeKernelSetArgumentValue(zk, a++, sizeof(k_norm), &k_norm), "qgkv_ext a2");
    ze_check(zeKernelSetArgumentValue(zk, a++, sizeof(q_out), &q_out), "qgkv_ext a3");
    ze_check(zeKernelSetArgumentValue(zk, a++, sizeof(gate_out), &gate_out), "qgkv_ext a4");
    ze_check(zeKernelSetArgumentValue(zk, a++, sizeof(k_cache), &k_cache), "qgkv_ext a5");
    ze_check(zeKernelSetArgumentValue(zk, a++, sizeof(v_cache), &v_cache), "qgkv_ext a6");
    if (is_i8) {
        ze_check(zeKernelSetArgumentValue(zk, a++, sizeof(k_scale), &k_scale), "qgkv_ext ks");
        ze_check(zeKernelSetArgumentValue(zk, a++, sizeof(v_scale), &v_scale), "qgkv_ext vs");
    }
    if (streamed) {
        ze_check(zeKernelSetArgumentValue(zk, a++, sizeof(stream_desc), &stream_desc), "qgkv_ext sd");
    }
    ze_check(zeKernelSetArgumentValue(zk, a++, sizeof(d_ctrl), &d_ctrl), "qgkv_ext ctrl");
    ze_check(zeKernelSetArgumentValue(zk, a++, sizeof(num_heads_q), &num_heads_q), "qgkv_ext nhq");
    ze_check(zeKernelSetArgumentValue(zk, a++, sizeof(num_heads_kv), &num_heads_kv), "qgkv_ext nhkv");
    ze_check(zeKernelSetArgumentValue(zk, a++, sizeof(head_dim), &head_dim), "qgkv_ext hd");
    ze_check(zeKernelSetArgumentValue(zk, a++, sizeof(rotary_dim), &rotary_dim), "qgkv_ext rd");
    ze_check(zeKernelSetArgumentValue(zk, a++, sizeof(max_seq_len), &max_seq_len), "qgkv_ext msl");
    ze_check(zeKernelSetArgumentValue(zk, a++, sizeof(theta), &theta), "qgkv_ext theta");
    ze_check(zeKernelSetArgumentValue(zk, a++, sizeof(eps), &eps), "qgkv_ext eps");
    ze_check(zeKernelSetGroupSize(zk, 16, 1, 1), "setGroupSize(qgkv_ext)");
    ze_group_count_t gc{static_cast<uint32_t>(rows * (num_heads_q + num_heads_kv)), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &gc, nullptr, 0, nullptr), "append(qgkv_ext)");
    return key;
}

std::string append_qsa_kv_stream_resolve_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const QsaKvStreamMapDesc* map_desc,
    const KvStreamWriteDesc* stream_desc,
    void* slots_k, void* slots_v, DType kv_dtype,
    float* slots_k_scale, float* slots_v_scale,
    const int32_t* logical_blocks,
    int32_t* resolved_blocks_out,
    const GraphControl* d_ctrl,
    int rows, int kv_heads, int slot_tokens, int head_dim, int block_topk) {
    if (!map_desc || !stream_desc || !slots_k || !slots_v || !resolved_blocks_out || !d_ctrl ||
        rows < 1 || rows > 4 || kv_heads <= 0 || slot_tokens <= 0 || head_dim <= 0 ||
        (head_dim % 64) != 0 || (kv_dtype != DType::BF16 && kv_dtype != DType::I8)) {
        throw AurexException("append_qsa_kv_stream_resolve_ctrl_l0: invalid args");
    }
    const bool is_i8 = (kv_dtype == DType::I8);
    if (is_i8 && (!slots_k_scale || !slots_v_scale)) {
        throw AurexException("append_qsa_kv_stream_resolve_ctrl_l0: I8 requires scale pointers");
    }

    using K1 = QsaKvStreamLookupClockCtrlKernel;
    if (false) ctx.sycl_queue().parallel_for(sycl::nd_range<1>(K1::kWg, K1::kWg), K1{nullptr,nullptr,nullptr,nullptr,0,0});
    ze_kernel_handle_t zk1 = ctx.kernel_registry().get_or_load<K1>(ctx, "qsa_kv_stream_clock_ctrl", 6).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk1, 0, sizeof(map_desc), &map_desc), "kv_clk a0");
    ze_check(zeKernelSetArgumentValue(zk1, 1, sizeof(logical_blocks), &logical_blocks), "kv_clk a1");
    ze_check(zeKernelSetArgumentValue(zk1, 2, sizeof(resolved_blocks_out), &resolved_blocks_out), "kv_clk a2");
    ze_check(zeKernelSetArgumentValue(zk1, 3, sizeof(d_ctrl), &d_ctrl), "kv_clk a3");
    ze_check(zeKernelSetArgumentValue(zk1, 4, sizeof(rows), &rows), "kv_clk a4");
    ze_check(zeKernelSetArgumentValue(zk1, 5, sizeof(block_topk), &block_topk), "kv_clk a5");
    ze_check(zeKernelSetGroupSize(zk1, K1::kWg, 1, 1), "setGroupSize(kv_clk)");
    ze_group_count_t gc1{1, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk1, &gc1, nullptr, 0, nullptr), "append(kv_clk)");
    ze_check(zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr), "barrier(kv_clk)");

    ze_kernel_handle_t zk2 = nullptr;
    uint32_t a = 0;
    if (!is_i8) {
        using K2 = EsimdQsaKvStreamCopyMissesBf16Kernel;
        if (false) ctx.sycl_queue().parallel_for(sycl::nd_range<1>(K2::kWg, K2::kWg), K2{nullptr,nullptr,nullptr,nullptr,0,0,0});
        zk2 = ctx.kernel_registry().get_or_load<K2>(ctx, "esimd_qsa_kv_stream_copy_bf16", 7).ze_kernel;
    } else {
        using K2 = EsimdQsaKvStreamCopyMissesI8Kernel;
        if (false) ctx.sycl_queue().parallel_for(sycl::nd_range<1>(K2::kWg, K2::kWg), K2{nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,0,0,0});
        zk2 = ctx.kernel_registry().get_or_load<K2>(ctx, "esimd_qsa_kv_stream_copy_i8", 9).ze_kernel;
    }
    ze_check(zeKernelSetArgumentValue(zk2, a++, sizeof(map_desc), &map_desc), "kv_cp a0");
    ze_check(zeKernelSetArgumentValue(zk2, a++, sizeof(stream_desc), &stream_desc), "kv_cp a1");
    ze_check(zeKernelSetArgumentValue(zk2, a++, sizeof(slots_k), &slots_k), "kv_cp a2");
    ze_check(zeKernelSetArgumentValue(zk2, a++, sizeof(slots_v), &slots_v), "kv_cp a3");
    if (is_i8) {
        ze_check(zeKernelSetArgumentValue(zk2, a++, sizeof(slots_k_scale), &slots_k_scale), "kv_cp ks");
        ze_check(zeKernelSetArgumentValue(zk2, a++, sizeof(slots_v_scale), &slots_v_scale), "kv_cp vs");
    }
    ze_check(zeKernelSetArgumentValue(zk2, a++, sizeof(kv_heads), &kv_heads), "kv_cp kh");
    ze_check(zeKernelSetArgumentValue(zk2, a++, sizeof(slot_tokens), &slot_tokens), "kv_cp st");
    ze_check(zeKernelSetArgumentValue(zk2, a++, sizeof(head_dim), &head_dim), "kv_cp hd");
    ze_check(zeKernelSetGroupSize(zk2, 16, 1, 1), "setGroupSize(kv_cp)");
    ze_group_count_t gc2{32, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk2, &gc2, nullptr, 0, nullptr), "append(kv_cp)");
    return is_i8 ? "qsa_kv_stream_resolve_i8" : "qsa_kv_stream_resolve_bf16";
}

} // namespace l0

namespace {

SYCL_ESIMD_FUNCTION inline float gdp_esimd_exp_scalar(float x) {
    esimd_simd<float, 1> v(x);
    return esimd::exp(v)[0];
}

SYCL_ESIMD_FUNCTION inline float gdp_esimd_log_scalar(float x) {
    esimd_simd<float, 1> v(x);
    return esimd::log(v)[0];
}

SYCL_ESIMD_FUNCTION inline float gdp_esimd_rsqrt_scalar(float x) {
    esimd_simd<float, 1> v(x);
    return esimd::rsqrt(v)[0];
}

SYCL_ESIMD_FUNCTION inline float gdp_esimd_sigmoid_scalar(float x) {
    return 1.0f / (1.0f + gdp_esimd_exp_scalar(-x));
}

SYCL_ESIMD_FUNCTION inline float gdp_esimd_silu_scalar(float x) {
    return x / (1.0f + gdp_esimd_exp_scalar(-x));
}

SYCL_ESIMD_FUNCTION inline float gdp_esimd_softplus_scalar(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return gdp_esimd_exp_scalar(x);
    return gdp_esimd_log_scalar(1.0f + gdp_esimd_exp_scalar(x));
}

template <int N>
SYCL_ESIMD_FUNCTION inline esimd_simd<float, N> gdp_bf16_u16_to_f32(esimd_simd<uint16_t, N> u16) {
    esimd_simd<uint32_t, N> u32 = esimd::convert<uint32_t>(u16) << uint32_t(16u);
    return u32.template bit_cast_view<float>().read();
}

SYCL_ESIMD_FUNCTION inline float gdp_bf16_u16_scalar_to_f32(uint16_t u16) {
    esimd_simd<uint32_t, 1> u32(static_cast<uint32_t>(u16) << 16u);
    return u32.template bit_cast_view<float>().read()[0];
}

SYCL_ESIMD_FUNCTION inline float gdp_reduce_f32_32(esimd_simd<float, 32> v) {
    esimd_simd<float, 16> a = v.template select<16, 1>(0) + v.template select<16, 1>(16);
    esimd_simd<float, 8>  b = a.template select<8, 1>(0)  + a.template select<8, 1>(8);
    esimd_simd<float, 4>  c = b.template select<4, 1>(0)  + b.template select<4, 1>(4);
    return (c[0] + c[1]) + (c[2] + c[3]);
}

// Zero-Spill ESIMD Batched-SLM GDP Householder Scan + Fused Gated RMSNorm
// Specialized for kd=128, vd=64, NH in {1, 2, 3, 4} (NemoChonk Nano: NH=3).
// WG=32, GRF=256 (32 HW threads/Xe-core), 1 WG per head, 2 v-rows/thread -> 2x SLM reuse!
// BT=8 tokens per cooperative SLM batch -> 8x fewer barriers than per-token scan!
template <int NH>
struct EsimdGdpHouseholderScanGatedNorm128x64Kernel {
    static_assert(NH >= 1 && NH <= 4);
    static constexpr int kWg = 32;
    static constexpr int kBT = 8;
    static constexpr int kKD = 128;
    static constexpr int kVD = 64;
    static constexpr int kNH = NH;

    static constexpr uint32_t kOffK    = 0u;                                        // 8 * NH * 128 * 4
    static constexpr uint32_t kOffQ    = kOffK + kBT * kNH * kKD * 4u;             // 8 * 128 * 4 = 4096 B
    static constexpr uint32_t kOffV    = kOffQ + kBT * kKD * 4u;                   // 8 * NH * 64 * 4
    static constexpr uint32_t kOffXf   = kOffV + kBT * kNH * kVD * 4u;             // 8 * 64 * 4 = 2048 B
    static constexpr uint32_t kOffExpG = kOffXf + kBT * kVD * 4u;                  // 8 * 4 = 32 B
    static constexpr uint32_t kOffBeta = kOffExpG + kBT * 4u;                      // 8 * NH * 4
    static constexpr uint32_t kSlmBytes = ((kOffBeta + kBT * kNH * 4u) + 1023u) & ~1023u;

    const bf16* q_c;
    const bf16* k_c;
    const bf16* v_c;
    const float* decay_beta_f32;
    const bf16* a_log;
    const bf16* dt_bias;
    const bf16* gate_src_bf16;
    int gate_row_stride;
    int gate_col_offset;
    const bf16* o_norm_w;
    float* ssm_state_f32;
    bf16* out_norm_bf16;
    int tokens;
    int H;
    int has_decay_lb;
    float decay_lb;
    float eps;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int h = static_cast<int>(it.get_group(0));
        if (h >= H) return;
        const int tid = static_cast<int>(it.get_local_linear_id()); // 0..31

        const size_t q_stride = static_cast<size_t>(H) * kKD;
        const size_t k_stride = static_cast<size_t>(H) * kNH * kKD;
        const size_t v_stride = static_cast<size_t>(H) * kNH * kVD;
        const size_t o_stride = static_cast<size_t>(H) * kVD;
        const size_t db_stride = static_cast<size_t>(H) * (1 + kNH);
        const size_t base_v = static_cast<size_t>(h) * kVD;
        constexpr float kQScale = 0.08838834764831845f; // 1.0f / sqrt(128.0f)

        const uint16_t* qp_u16 = reinterpret_cast<const uint16_t*>(q_c);
        const uint16_t* kp_u16 = reinterpret_cast<const uint16_t*>(k_c);
        const uint16_t* vp_u16 = reinterpret_cast<const uint16_t*>(v_c);
        const uint16_t* gp_u16 = reinterpret_cast<const uint16_t*>(gate_src_bf16);
        const uint16_t* onw_u16 = reinterpret_cast<const uint16_t*>(o_norm_w) + base_v;
        const uint16_t* ap_u16 = reinterpret_cast<const uint16_t*>(a_log);
        const uint16_t* dtp_u16 = reinterpret_cast<const uint16_t*>(dt_bias);

        // Load 2 rows of SSM state S[h, tid, 0..127] and S[h, tid+32, 0..127] into pure GRF!
        float* s0_ptr = ssm_state_f32 + (static_cast<size_t>(h) * kVD + tid) * kKD;
        float* s1_ptr = s0_ptr + static_cast<size_t>(32) * kKD;
        esimd_simd<float, 32> s0_0 = esimd::block_load<float, 32>(s0_ptr + 0);
        esimd_simd<float, 32> s0_1 = esimd::block_load<float, 32>(s0_ptr + 32);
        esimd_simd<float, 32> s0_2 = esimd::block_load<float, 32>(s0_ptr + 64);
        esimd_simd<float, 32> s0_3 = esimd::block_load<float, 32>(s0_ptr + 96);
        esimd_simd<float, 32> s1_0 = esimd::block_load<float, 32>(s1_ptr + 0);
        esimd_simd<float, 32> s1_1 = esimd::block_load<float, 32>(s1_ptr + 32);
        esimd_simd<float, 32> s1_2 = esimd::block_load<float, 32>(s1_ptr + 64);
        esimd_simd<float, 32> s1_3 = esimd::block_load<float, 32>(s1_ptr + 96);

        const float neg_exp_a = -gdp_esimd_exp_scalar(gdp_bf16_u16_scalar_to_f32(ap_u16[h]));
        const float dtb = gdp_bf16_u16_scalar_to_f32(dtp_u16[h]);

        // Pre-load o_norm_w[h, 0..63] for the 8 epilogue threads.
        esimd_simd<float, 32> onw0(0.0f), onw1(0.0f);
        if (tid < kBT) {
            onw0 = gdp_bf16_u16_to_f32<32>(esimd::block_load<uint16_t, 32>(onw_u16 + 0));
            onw1 = gdp_bf16_u16_to_f32<32>(esimd::block_load<uint16_t, 32>(onw_u16 + 32));
        }

        const int my_tb = tid / kNH;
        const int my_u  = tid - my_tb * kNH;

        for (int t0 = 0; t0 < tokens; t0 += kBT) {
            const int cnt = ((tokens - t0) < kBT) ? (tokens - t0) : kBT;

            // 1. Cooperative batched load + L2-normalize k, q, v, exp_g, beta into SLM (1 barrier / 8 tokens!)
            if (my_tb < cnt) {
                const int t = t0 + my_tb;
                const uint16_t* ku_p = kp_u16 + static_cast<size_t>(t) * k_stride +
                                       (static_cast<size_t>(h) * kNH + my_u) * kKD;
                esimd_simd<float, 32> k0 = gdp_bf16_u16_to_f32<32>(esimd::block_load<uint16_t, 32>(ku_p + 0));
                esimd_simd<float, 32> k1 = gdp_bf16_u16_to_f32<32>(esimd::block_load<uint16_t, 32>(ku_p + 32));
                esimd_simd<float, 32> k2 = gdp_bf16_u16_to_f32<32>(esimd::block_load<uint16_t, 32>(ku_p + 64));
                esimd_simd<float, 32> k3 = gdp_bf16_u16_to_f32<32>(esimd::block_load<uint16_t, 32>(ku_p + 96));
                const float k_sq = gdp_reduce_f32_32(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
                const float k_inv = gdp_esimd_rsqrt_scalar(k_sq + 1e-12f);
                const uint32_t k_slm = kOffK + static_cast<uint32_t>(tid) * 512u;
                esimd::slm_block_store<float, 32>(k_slm + 0u,   k0 * k_inv);
                esimd::slm_block_store<float, 32>(k_slm + 128u, k1 * k_inv);
                esimd::slm_block_store<float, 32>(k_slm + 256u, k2 * k_inv);
                esimd::slm_block_store<float, 32>(k_slm + 384u, k3 * k_inv);

                const uint16_t* vu_p = vp_u16 + static_cast<size_t>(t) * v_stride +
                                       (static_cast<size_t>(h) * kNH + my_u) * kVD;
                esimd_simd<float, 32> v0 = gdp_bf16_u16_to_f32<32>(esimd::block_load<uint16_t, 32>(vu_p + 0));
                esimd_simd<float, 32> v1 = gdp_bf16_u16_to_f32<32>(esimd::block_load<uint16_t, 32>(vu_p + 32));
                const uint32_t v_slm = kOffV + static_cast<uint32_t>(tid) * 256u;
                esimd::slm_block_store<float, 32>(v_slm + 0u,   v0);
                esimd::slm_block_store<float, 32>(v_slm + 128u, v1);

                const float* db_row = decay_beta_f32 + static_cast<size_t>(t) * db_stride;
                const float beta_sig = gdp_esimd_sigmoid_scalar(db_row[H + static_cast<size_t>(h) * kNH + my_u]);
                esimd::slm_scalar_store<float>(kOffBeta + static_cast<uint32_t>(tid) * 4u, beta_sig);
            }
            if (tid < cnt) {
                const int t = t0 + tid;
                const uint16_t* q_p = qp_u16 + static_cast<size_t>(t) * q_stride + static_cast<size_t>(h) * kKD;
                esimd_simd<float, 32> q0 = gdp_bf16_u16_to_f32<32>(esimd::block_load<uint16_t, 32>(q_p + 0));
                esimd_simd<float, 32> q1 = gdp_bf16_u16_to_f32<32>(esimd::block_load<uint16_t, 32>(q_p + 32));
                esimd_simd<float, 32> q2 = gdp_bf16_u16_to_f32<32>(esimd::block_load<uint16_t, 32>(q_p + 64));
                esimd_simd<float, 32> q3 = gdp_bf16_u16_to_f32<32>(esimd::block_load<uint16_t, 32>(q_p + 96));
                const float q_sq = gdp_reduce_f32_32(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
                const float q_inv_s = gdp_esimd_rsqrt_scalar(q_sq + 1e-12f) * kQScale;
                const uint32_t q_slm = kOffQ + static_cast<uint32_t>(tid) * 512u;
                esimd::slm_block_store<float, 32>(q_slm + 0u,   q0 * q_inv_s);
                esimd::slm_block_store<float, 32>(q_slm + 128u, q1 * q_inv_s);
                esimd::slm_block_store<float, 32>(q_slm + 256u, q2 * q_inv_s);
                esimd::slm_block_store<float, 32>(q_slm + 384u, q3 * q_inv_s);

                const float dec_raw = decay_beta_f32[static_cast<size_t>(t) * db_stride + h];
                float g = neg_exp_a * gdp_esimd_softplus_scalar(dec_raw + dtb);
                if (has_decay_lb && g < decay_lb) g = decay_lb;
                esimd::slm_scalar_store<float>(kOffExpG + static_cast<uint32_t>(tid) * 4u, gdp_esimd_exp_scalar(g));
            }
            esimd::barrier();

            // 2. Zero-barrier inner scan over cnt tokens (pure GRF state + SLM k/q/v, 2 v-rows/thread!)
            for (int tb = 0; tb < cnt; ++tb) {
                const float exp_g = esimd::slm_scalar_load<float>(kOffExpG + static_cast<uint32_t>(tb) * 4u);
                s0_0 *= exp_g; s0_1 *= exp_g; s0_2 *= exp_g; s0_3 *= exp_g;
                s1_0 *= exp_g; s1_1 *= exp_g; s1_2 *= exp_g; s1_3 *= exp_g;

#pragma unroll
                for (int u = 0; u < kNH; ++u) {
                    const uint32_t idx_tu = static_cast<uint32_t>(tb * kNH + u);
                    const uint32_t k_slm = kOffK + idx_tu * 512u;
                    esimd_simd<float, 32> k0 = esimd::slm_block_load<float, 32>(k_slm + 0u);
                    esimd_simd<float, 32> k1 = esimd::slm_block_load<float, 32>(k_slm + 128u);
                    esimd_simd<float, 32> k2 = esimd::slm_block_load<float, 32>(k_slm + 256u);
                    esimd_simd<float, 32> k3 = esimd::slm_block_load<float, 32>(k_slm + 384u);

                    const float pred0 = gdp_reduce_f32_32(s0_0 * k0 + s0_1 * k1 + s0_2 * k2 + s0_3 * k3);
                    const float pred1 = gdp_reduce_f32_32(s1_0 * k0 + s1_1 * k1 + s1_2 * k2 + s1_3 * k3);
                    const float beta = esimd::slm_scalar_load<float>(kOffBeta + idx_tu * 4u);
                    const uint32_t v_slm = kOffV + idx_tu * 256u;
                    const float vv0 = esimd::slm_scalar_load<float>(v_slm + static_cast<uint32_t>(tid) * 4u);
                    const float vv1 = esimd::slm_scalar_load<float>(v_slm + static_cast<uint32_t>(tid + 32) * 4u);

                    const float d0 = (vv0 - pred0) * beta;
                    const float d1 = (vv1 - pred1) * beta;
                    s0_0 += d0 * k0; s0_1 += d0 * k1; s0_2 += d0 * k2; s0_3 += d0 * k3;
                    s1_0 += d1 * k0; s1_1 += d1 * k1; s1_2 += d1 * k2; s1_3 += d1 * k3;
                }

                const uint32_t q_slm = kOffQ + static_cast<uint32_t>(tb) * 512u;
                esimd_simd<float, 32> q0 = esimd::slm_block_load<float, 32>(q_slm + 0u);
                esimd_simd<float, 32> q1 = esimd::slm_block_load<float, 32>(q_slm + 128u);
                esimd_simd<float, 32> q2 = esimd::slm_block_load<float, 32>(q_slm + 256u);
                esimd_simd<float, 32> q3 = esimd::slm_block_load<float, 32>(q_slm + 384u);
                const float o0 = gdp_reduce_f32_32(s0_0 * q0 + s0_1 * q1 + s0_2 * q2 + s0_3 * q3);
                const float o1 = gdp_reduce_f32_32(s1_0 * q0 + s1_1 * q1 + s1_2 * q2 + s1_3 * q3);

                esimd_simd<float, 2> ov;
                ov[0] = o0; ov[1] = o1;
                esimd_simd<bf16, 2> ob = esimd::convert<bf16>(ov);
                esimd_simd<float, 2> of = gdp_bf16_u16_to_f32<2>(ob.template bit_cast_view<uint16_t>().read());

                const uint16_t* g_row = gp_u16 + static_cast<size_t>(t0 + tb) * gate_row_stride +
                                        gate_col_offset + base_v;
                const float g0 = gdp_bf16_u16_scalar_to_f32(g_row[tid]);
                const float g1 = gdp_bf16_u16_scalar_to_f32(g_row[tid + 32]);
                const uint32_t xf_base = kOffXf + static_cast<uint32_t>(tb) * 256u;
                esimd::slm_scalar_store<float>(xf_base + static_cast<uint32_t>(tid) * 4u,
                                               of[0] * gdp_esimd_silu_scalar(g0));
                esimd::slm_scalar_store<float>(xf_base + static_cast<uint32_t>(tid + 32) * 4u,
                                               of[1] * gdp_esimd_silu_scalar(g1));
            }
            esimd::barrier();

            // 3. Parallel Gated RMSNorm for all cnt <= 8 tokens in this batch!
            if (tid < cnt) {
                const uint32_t xf_base = kOffXf + static_cast<uint32_t>(tid) * 256u;
                esimd_simd<float, 32> xf0 = esimd::slm_block_load<float, 32>(xf_base + 0u);
                esimd_simd<float, 32> xf1 = esimd::slm_block_load<float, 32>(xf_base + 128u);
                const float sum_sq = gdp_reduce_f32_32(xf0 * xf0 + xf1 * xf1);
                const float inv = gdp_esimd_rsqrt_scalar(sum_sq * (1.0f / 64.0f) + eps);
                bf16* o_dst = out_norm_bf16 + static_cast<size_t>(t0 + tid) * o_stride + base_v;
                esimd::block_store<bf16, 32>(o_dst + 0,  esimd::convert<bf16>(xf0 * inv * onw0));
                esimd::block_store<bf16, 32>(o_dst + 32, esimd::convert<bf16>(xf1 * inv * onw1));
            }
            if (t0 + kBT < tokens) {
                esimd::barrier();
            }
        }

        // Write updated SSM state back once at end of chunk!
        esimd::block_store<float, 32>(s0_ptr + 0,  s0_0);
        esimd::block_store<float, 32>(s0_ptr + 32, s0_1);
        esimd::block_store<float, 32>(s0_ptr + 64, s0_2);
        esimd::block_store<float, 32>(s0_ptr + 96, s0_3);
        esimd::block_store<float, 32>(s1_ptr + 0,  s1_0);
        esimd::block_store<float, 32>(s1_ptr + 32, s1_1);
        esimd::block_store<float, 32>(s1_ptr + 64, s1_2);
        esimd::block_store<float, 32>(s1_ptr + 96, s1_3);
    }
};

} // namespace

bool gdp_householder_scan_gated_norm_bf16(Context& ctx,
                                          const bf16* q_c,
                                          const bf16* k_c,
                                          const bf16* v_c,
                                          const float* decay_beta_f32,
                                          const bf16* a_log,
                                          const bf16* dt_bias,
                                          const bf16* gate_src_bf16,
                                          int gate_row_stride,
                                          int gate_col_offset,
                                          const bf16* o_norm_w,
                                          float* ssm_state_f32,
                                          bf16* out_norm_bf16,
                                          int tokens,
                                          int H,
                                          int nh,
                                          int kd,
                                          int vd,
                                          bool has_decay_lb,
                                          float decay_lb,
                                          float eps) {
    if (!q_c || !k_c || !v_c || !decay_beta_f32 || !a_log || !dt_bias ||
        !gate_src_bf16 || !o_norm_w || !ssm_state_f32 || !out_norm_bf16 ||
        tokens <= 0 || H <= 0 || kd != 128 || vd != 64 || nh < 1 || nh > 4) {
        return false;
    }
    auto launch = [&]<int NH>() {
        using KTy = EsimdGdpHouseholderScanGatedNorm128x64Kernel<NH>;
        static bool s_diag_reg = false;
        if (!s_diag_reg) {
            try {
                (void)ctx.kernel_registry().get_or_load<KTy>(
                    ctx, "esimd_gdp_scan_gn_128x64x" + std::to_string(NH), 17);
            } catch (...) {
            }
            s_diag_reg = true;
        }
        auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(H) * KTy::kWg), sycl::range<1>(KTy::kWg));
        ctx.sycl_queue().parallel_for(ndr, KTy{
            q_c, k_c, v_c, decay_beta_f32, a_log, dt_bias, gate_src_bf16,
            gate_row_stride, gate_col_offset, o_norm_w, ssm_state_f32, out_norm_bf16,
            tokens, H, has_decay_lb ? 1 : 0, decay_lb, eps});
    };
    switch (nh) {
        case 1: launch.template operator()<1>(); return true;
        case 2: launch.template operator()<2>(); return true;
        case 3: launch.template operator()<3>(); return true;
        case 4: launch.template operator()<4>(); return true;
        default: return false;
    }
}

} // namespace aurex
