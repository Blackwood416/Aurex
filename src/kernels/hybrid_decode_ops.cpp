#include "aurex/ops.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/group_local_memory.hpp>
#include <level_zero/ze_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace aurex {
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
        auto sg = it.get_sub_group();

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
            const float freq = 1.0f / sycl::pow(theta, (2.0f * static_cast<float>(d)) / static_cast<float>(rotary_dim));
            const float angle = pos_f * freq;
            const float c = sycl::native::cos(angle);
            const float s = sycl::native::sin(angle);
            q_dst[d] = bf16(v0 * c - v1 * s);
            q_dst[d + half_rot] = bf16(v1 * c + v0 * s);
        }
        for (int d = rotary_dim + lid; d < head_dim; d += 16) {
            q_dst[d] = bf16(static_cast<float>(packed_in[d]) * q_inv_rms * static_cast<float>(q_norm[d]));
        }

        if (head >= num_heads_kv) return;

        const size_t q_packed_dim = static_cast<size_t>(num_heads_q) * static_cast<size_t>(head_dim) * 2u;
        const size_t kv_dim = static_cast<size_t>(num_heads_kv) * static_cast<size_t>(head_dim);
        const bf16* k_in = full_qkv + q_packed_dim + static_cast<size_t>(head) * static_cast<size_t>(head_dim);
        const bf16* v_in = full_qkv + q_packed_dim + kv_dim + static_cast<size_t>(head) * static_cast<size_t>(head_dim);
        const size_t cache_base = (static_cast<size_t>(head) * static_cast<size_t>(max_seq_len) +
                                   static_cast<size_t>(start_pos)) * static_cast<size_t>(head_dim);
        bf16* k_dst = k_cache + cache_base;
        bf16* v_dst = v_cache + cache_base;

        sum_sq = 0.0f;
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
            const float freq = 1.0f / sycl::pow(theta, (2.0f * static_cast<float>(d)) / static_cast<float>(rotary_dim));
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
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_heads_q) * 16), sycl::range<1>(16)),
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

namespace detail {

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

std::string append_decode_prepare_qgkv_partial_bf16_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& full_qkv, const TensorView& q_norm, const TensorView& k_norm,
    const TensorView& k_cache, const TensorView& v_cache,
    const TensorView& q_out, const TensorView& gate_out,
    const GraphControl* d_ctrl,
    int num_heads_q, int num_heads_kv, int head_dim, int rotary_dim,
    float theta, float eps) {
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
    ze_group_count_t d{static_cast<uint32_t>(num_heads_q), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(prep_qgkv)");
    return "decode_prepare_qgkv_partial_bf16_ctrl";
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

} // namespace detail
} // namespace aurex
