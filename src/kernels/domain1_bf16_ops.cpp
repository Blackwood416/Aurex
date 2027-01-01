#include "aurex/ops.hpp"
#include "internal/kernel_registry_core.hpp"
#include "internal/l0_dispatch.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/group_local_memory.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

namespace {

// --- bf16 RMSNorm (WG=64, SG=16 -> 4 sub-groups, vec<bf16, 8> coalesced path + odd fallback) ---
struct RmsNormBf16Kernel {
    const bf16* x;
    const bf16* weight;
    bf16* out;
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

        const bf16* x_row = x + static_cast<size_t>(row) * cols;
        bf16* o_row = out + static_cast<size_t>(row) * cols;

        float sum_sq = 0.0f;
        if ((cols & 7) == 0) {
            const int nvec = cols / 8;
            const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(x_row);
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
            const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(x_row);
            const auto* wv = reinterpret_cast<const sycl::vec<bf16, 8>*>(weight);
            auto* ov = reinterpret_cast<sycl::vec<bf16, 8>*>(o_row);
            for (int v = lid; v < nvec; v += 64) {
                sycl::vec<float, 8> d = xv[v].template convert<float>();
                sycl::vec<float, 8> w = wv[v].template convert<float>();
                ov[v] = (d * inv_rms * w).template convert<bf16>();
            }
        } else {
            for (int c = lid; c < cols; c += 64) {
                const float v = static_cast<float>(x_row[c]);
                const float w = static_cast<float>(weight[c]);
                o_row[c] = bf16(v * inv_rms * w);
            }
        }
    }
};

// --- bf16 Fused ResidualAdd + RMSNorm (supports y_sum_out == x in-place Aila semantics) ---
struct FusedAddRmsNormBf16Kernel {
    const bf16* x;
    const bf16* residual;
    const bf16* weight;
    bf16* y_sum_out;
    bf16* norm_out;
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
        const bf16* x_row = x + base;
        const bf16* r_row = residual + base;
        bf16* y_row = y_sum_out + base;
        bf16* n_row = norm_out + base;

        float sum_sq = 0.0f;
        if ((cols & 7) == 0) {
            const int nvec = cols / 8;
            const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(x_row);
            const auto* rv = reinterpret_cast<const sycl::vec<bf16, 8>*>(r_row);
            auto* yv = reinterpret_cast<sycl::vec<bf16, 8>*>(y_row);
            for (int v = lid; v < nvec; v += 64) {
                sycl::vec<float, 8> s =
                    xv[v].template convert<float>() + rv[v].template convert<float>();
                yv[v] = s.template convert<bf16>();
                // Aila semantics: sum_sq uses f32 sum before rounding (or matching y_row).
#pragma unroll
                for (int i = 0; i < 8; ++i) sum_sq = sycl::fma(s[i], s[i], sum_sq);
            }
        } else {
            for (int c = lid; c < cols; c += 64) {
                const float s = static_cast<float>(x_row[c]) + static_cast<float>(r_row[c]);
                y_row[c] = bf16(s);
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
            const auto* yv = reinterpret_cast<const sycl::vec<bf16, 8>*>(y_row);
            const auto* wv = reinterpret_cast<const sycl::vec<bf16, 8>*>(weight);
            auto* nv = reinterpret_cast<sycl::vec<bf16, 8>*>(n_row);
            for (int v = lid; v < nvec; v += 64) {
                sycl::vec<float, 8> y = yv[v].template convert<float>();
                sycl::vec<float, 8> w = wv[v].template convert<float>();
                nv[v] = (y * inv_rms * w).template convert<bf16>();
            }
        } else {
            for (int c = lid; c < cols; c += 64) {
                const float y = static_cast<float>(y_row[c]);
                const float w = static_cast<float>(weight[c]);
                n_row[c] = bf16(y * inv_rms * w);
            }
        }
    }
};

// --- bf16 RoPE in-place (Aila half-rotation: i0 = d, i1 = d + rotary_dim/2) ---
struct RopeBf16QKKernel {
    bf16* q;
    bf16* k;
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
        const float freq = 1.0f / sycl::pow(theta, exp_arg);
        const float angle = pos * freq;
        const float c = sycl::cos(angle);
        const float sn = sycl::sin(angle);

        bf16* ptr = nullptr;
        if (h_all < num_heads_q) {
            ptr = q + (static_cast<size_t>(s) * num_heads_q + h_all) * head_dim;
        } else {
            const int hk = h_all - num_heads_q;
            ptr = k + (static_cast<size_t>(s) * num_heads_kv + hk) * head_dim;
        }
        const float x0 = static_cast<float>(ptr[d]);
        const float x1 = static_cast<float>(ptr[d + half_rot]);
        ptr[d] = bf16(x0 * c - x1 * sn);
        ptr[d + half_rot] = bf16(x1 * c + x0 * sn);
    }
};

struct RopeBf16QOnlyKernel {
    bf16* q;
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

        bf16* ptr = q + (static_cast<size_t>(s) * num_heads_q + h) * head_dim;
        const float x0 = static_cast<float>(ptr[d]);
        const float x1 = static_cast<float>(ptr[d + half_rot]);
        ptr[d] = bf16(x0 * c - x1 * sn);
        ptr[d + half_rot] = bf16(x1 * c + x0 * sn);
    }
};

// --- bf16 GEMV (Y[rows, M] = X[rows, K] @ W[M, K]^T, SG=16, WG=256 -> 16 rows/WG) ---
// Templated over Rows (1..4) for weight reuse in decode & MTP speculative verification.
template <int StaticRows>
struct GemvBf16Kernel {
    const bf16* W;
    const bf16* X;
    bf16* Y;
    int M;
    int K;
    int rows;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int m = static_cast<int>(it.get_group(0)) * 16 + sg_id;
        if (m >= M) return;

        const bf16* w_row = W + static_cast<size_t>(m) * K;

        if constexpr (StaticRows > 0) {
            // Keep `rows` live in ABI (equals StaticRows) via harmless check.
            const int active_rows = (rows > 0) ? StaticRows : 0;
            float acc[StaticRows];
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

            if ((K & 7) == 0) {
                const int nvec = K / 8;
                const auto* wv = reinterpret_cast<const sycl::vec<bf16, 8>*>(w_row);
                for (int v = lane; v < nvec; v += 16) {
                    const sycl::vec<float, 8> wf = wv[v].template convert<float>();
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        const auto* xv =
                            reinterpret_cast<const sycl::vec<bf16, 8>*>(X + static_cast<size_t>(r) * K);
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
                    Y[static_cast<size_t>(r) * M + m] = bf16(sum);
                }
            }
        } else {
            for (int r = 0; r < rows; ++r) {
                const bf16* x_row = X + static_cast<size_t>(r) * K;
                float acc = 0.0f;
                if ((K & 7) == 0) {
                    const int nvec = K / 8;
                    const auto* wv = reinterpret_cast<const sycl::vec<bf16, 8>*>(w_row);
                    const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(x_row);
                    for (int v = lane; v < nvec; v += 16) {
                        const sycl::vec<float, 8> wf = wv[v].template convert<float>();
                        const sycl::vec<float, 8> xf = xv[v].template convert<float>();
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc = sycl::fma(wf[i], xf[i], acc);
                    }
                } else {
                    for (int k = lane; k < K; k += 16) {
                        acc = sycl::fma(static_cast<float>(w_row[k]), static_cast<float>(x_row[k]),
                                        acc);
                    }
                }
                const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>{});
                if (lane == 0) Y[static_cast<size_t>(r) * M + m] = bf16(sum);
            }
        }
    }
};

// --- Additional Elementwise Ops (for Graph / Tier-3 Fusion Baselines) ---
struct MulBf16Kernel {
    const bf16* a;
    const bf16* b;
    bf16* out;
    int total;
    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= total) return;
        out[idx] = bf16(static_cast<float>(a[idx]) * static_cast<float>(b[idx]));
    }
};

struct MulF32Kernel {
    const float* a;
    const float* b;
    float* out;
    int total;
    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= total) return;
        out[idx] = a[idx] * b[idx];
    }
};

struct BiasAddF32Kernel {
    const float* x;
    const float* bias;
    float* out;
    int total;
    int cols;
    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= total) return;
        out[idx] = x[idx] + bias[idx % cols];
    }
};

struct SiLUF32Kernel {
    const float* x;
    float* out;
    int total;
    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= total) return;
        const float v = x[idx];
        out[idx] = v / (1.0f + sycl::exp(-v));
    }
};

struct GELUF32Kernel {
    const float* x;
    float* out;
    int total;
    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= total) return;
        const float v = x[idx];
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        const float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
        out[idx] = 0.5f * v * (1.0f + sycl::tanh(inner));
    }
};

struct ScaleF32Kernel {
    const float* x;
    float* out;
    int total;
    float alpha;
    float beta;
    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= total) return;
        out[idx] = x[idx] * alpha + beta;
    }
};

// ESIMD high-bandwidth BF16 GEMV. Mirrors the MLX/NF4 ESIMD GEMV structure:
// 32-wide vector loads, L1-streaming/L2-uncached weights, cached activations,
// RowsPerWG x KSplit work-item tiling and SLM cross-item reduction.
SYCL_ESIMD_FUNCTION inline float bf16_reduce_simd32(esimd_simd<float, 32> v) {
    esimd_simd<float, 16> s16 = v.template select<16, 1>(0) + v.template select<16, 1>(16);
    esimd_simd<float, 8> s8 = s16.template select<8, 1>(0) + s16.template select<8, 1>(8);
    esimd_simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
    return (s4[0] + s4[1]) + (s4[2] + s4[3]);
}

template <int RowsPerWG, int KSplit, int StaticRows>
SYCL_ESIMD_FUNCTION inline void esimd_bf16_gemv_body(
    sycl::nd_item<1> it, const bf16* W, const bf16* X, bf16* Y, int N, int K) {
    constexpr int kWgThreads = RowsPerWG * KSplit;
    if constexpr (KSplit > 1) {
        esimd::slm_init<kWgThreads * StaticRows * 4>();
    }
    const int lid = static_cast<int>(it.get_local_linear_id());
    const int local_row = lid / KSplit;
    const int k_tid = lid % KSplit;
    const int n = static_cast<int>(it.get_group(0)) * RowsPerWG + local_row;
    const bool valid_row = (n < N);
    if constexpr (KSplit == 1) {
        if (!valid_row) return;
    }
    constexpr esimd::properties props_w{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

    const bf16* w_row = W + static_cast<size_t>(n) * static_cast<size_t>(K);
    if constexpr (StaticRows == 1) {
        // Rows=1 decode path: 128-element (256 B) weight loads with double
        // buffering to keep HBM requests in flight, matching the MLX/NF4
        // streaming GEMV shape.
        auto load_w = [&](int k) SYCL_ESIMD_FUNCTION -> esimd_simd<bf16, 128> {
            auto u = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(w_row + k), props_w);
            return u.template bit_cast_view<bf16>().read();
        };
        auto process_w = [&](esimd_simd<bf16, 128> wb, int k) SYCL_ESIMD_FUNCTION {
            esimd_simd<bf16, 128> xb = esimd::block_load<bf16, 128>(X + k, props_x);
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                esimd_simd<float, 32> wf = esimd::convert<float>(
                    wb.template select<32, 1>(sub * 32).read());
                esimd_simd<float, 32> xf = esimd::convert<float>(
                    xb.template select<32, 1>(sub * 32).read());
                acc[0] += wf * xf;
            }
        };
        const int total_blks = K >> 7; // 128 elements (256 B) per iteration
        const int b_per_t = (total_blks + KSplit - 1) / KSplit;
        const int b_start = k_tid * b_per_t;
        const int b_end = std::min(total_blks, b_start + b_per_t);
        if (valid_row && b_start < b_end) {
            auto w_cur = load_w(b_start << 7);
            for (int b = b_start; b + 1 < b_end; ++b) {
                const int k = b << 7;
                auto w_nxt = load_w(k + 128);
                process_w(w_cur, k);
                w_cur = w_nxt;
            }
            process_w(w_cur, (b_end - 1) << 7);
        }
    } else {
        const int total_blks = K >> 6; // 64 elements (128 B) per iteration
        const int b_per_t = (total_blks + KSplit - 1) / KSplit;
        const int b_start = k_tid * b_per_t;
        const int b_end = std::min(total_blks, b_start + b_per_t);
        if (valid_row && b_start < b_end) {
            int k = b_start << 6;
            for (int b = b_start; b < b_end; ++b, k += 64) {
                esimd_simd<bf16, 32> wb0 = esimd::block_load<bf16, 32>(w_row + k, props_w);
                esimd_simd<bf16, 32> wb1 = esimd::block_load<bf16, 32>(w_row + k + 32, props_w);
                esimd_simd<float, 32> wf0 = esimd::convert<float>(wb0);
                esimd_simd<float, 32> wf1 = esimd::convert<float>(wb1);
#pragma unroll
                for (int r = 0; r < StaticRows; ++r) {
                    const bf16* x_row = X + static_cast<size_t>(r) * static_cast<size_t>(K);
                    esimd_simd<bf16, 32> xb0 = esimd::block_load<bf16, 32>(x_row + k, props_x);
                    esimd_simd<bf16, 32> xb1 = esimd::block_load<bf16, 32>(x_row + k + 32, props_x);
                    acc[r] += wf0 * esimd::convert<float>(xb0) + wf1 * esimd::convert<float>(xb1);
                }
            }
        }
    }

    float sums[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) sums[r] = bf16_reduce_simd32(acc[r]);
    if constexpr (KSplit == 1) {
        if (valid_row) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                Y[static_cast<size_t>(r) * static_cast<size_t>(N) + static_cast<size_t>(n)] = bf16(sums[r]);
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            esimd::slm_scalar_store<float>((lid * StaticRows + r) * 4, sums[r]);
        }
        esimd::barrier();
        if (valid_row && k_tid == 0) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                float total = sums[r];
#pragma unroll
                for (int t = 1; t < KSplit; ++t) {
                    total += esimd::slm_scalar_load<float>(
                        ((local_row * KSplit + t) * StaticRows + r) * 4);
                }
                Y[static_cast<size_t>(r) * static_cast<size_t>(N) + static_cast<size_t>(n)] = bf16(total);
            }
        }
    }
}

template <int RowsPerWG, int KSplit, int StaticRows>
struct EsimdBf16GemvKernel {
    const bf16* W;
    const bf16* X;
    bf16* Y;
    int N;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_bf16_gemv_body<RowsPerWG, KSplit, StaticRows>(it, W, X, Y, N, K);
    }
};

inline bool esimd_bf16_gemv_eligible(const TensorView& W_nk, const TensorView& x,
                                     const TensorView& y, int rows) {
    if (rows < 1 || rows > 4) return false;
    if (W_nk.ndim != 2 || W_nk.dtype != DType::BF16 ||
        x.dtype != DType::BF16 || y.dtype != DType::BF16) return false;
    const int64_t N = W_nk.shape[0];
    const int64_t K = W_nk.shape[1];
    const int64_t req = (rows == 1) ? 128 : 64;
    if (N <= 0 || K <= 0 || (K & (req - 1)) != 0) return false;
    if (x.numel() < static_cast<int64_t>(rows) * K ||
        y.numel() < static_cast<int64_t>(rows) * N) return false;
    if ((reinterpret_cast<uintptr_t>(W_nk.data) & 63u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(x.data) & 63u) != 0) return false;
    return true;
}

template <int RowsPerWG, int KSplit, int StaticRows>
std::string launch_esimd_bf16_gemv_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                      const bf16* wp, const bf16* xp, bf16* yp,
                                      int N, int K) {
    const std::string key = "esimd_bf16_gemv_" + std::to_string(RowsPerWG) + "k" +
                            std::to_string(KSplit) + "_r" + std::to_string(StaticRows);
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<EsimdBf16GemvKernel<RowsPerWG, KSplit, StaticRows>>(ctx, key, 5)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(wp), &wp), "esimd_bf16_gemv arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(xp), &xp), "esimd_bf16_gemv arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(yp), &yp), "esimd_bf16_gemv arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(N), &N), "esimd_bf16_gemv arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(K), &K), "esimd_bf16_gemv arg4");
    constexpr uint32_t wg_threads = static_cast<uint32_t>(RowsPerWG * KSplit);
    const uint32_t wgs = static_cast<uint32_t>((N + RowsPerWG - 1) / RowsPerWG);
    ze_check(zeKernelSetGroupSize(zk, wg_threads, 1, 1), "setGroupSize(esimd_bf16_gemv)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(esimd_bf16_gemv)");
    return key;
}

template <int StaticRows>
std::string dispatch_esimd_bf16_gemv_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const bf16* wp, const bf16* xp, bf16* yp,
                                        int N, int K) {
    if constexpr (StaticRows == 1) {
        if (K >= 4096) {
            if (N >= 12288) return launch_esimd_bf16_gemv_l0<16, 4, 1>(ctx, cmd_list, wp, xp, yp, N, K);
            if (N <= 8192) return launch_esimd_bf16_gemv_l0<8, 4, 1>(ctx, cmd_list, wp, xp, yp, N, K);
            return launch_esimd_bf16_gemv_l0<32, 2, 1>(ctx, cmd_list, wp, xp, yp, N, K);
        }
        if (K >= 2048 && N >= 4096) {
            return launch_esimd_bf16_gemv_l0<16, 4, 1>(ctx, cmd_list, wp, xp, yp, N, K);
        }
        if (K == 512 && N <= 4096) {
            return launch_esimd_bf16_gemv_l0<32, 2, 1>(ctx, cmd_list, wp, xp, yp, N, K);
        }
        return launch_esimd_bf16_gemv_l0<64, 1, 1>(ctx, cmd_list, wp, xp, yp, N, K);
    } else if constexpr (StaticRows == 2) {
        if (K >= 4096) return launch_esimd_bf16_gemv_l0<32, 2, 2>(ctx, cmd_list, wp, xp, yp, N, K);
        return launch_esimd_bf16_gemv_l0<64, 1, 2>(ctx, cmd_list, wp, xp, yp, N, K);
    } else if constexpr (StaticRows == 3) {
        if (K >= 4096) return launch_esimd_bf16_gemv_l0<32, 2, 3>(ctx, cmd_list, wp, xp, yp, N, K);
        return launch_esimd_bf16_gemv_l0<64, 1, 3>(ctx, cmd_list, wp, xp, yp, N, K);
    } else {
        if (K >= 4096) return launch_esimd_bf16_gemv_l0<32, 2, 4>(ctx, cmd_list, wp, xp, yp, N, K);
        return launch_esimd_bf16_gemv_l0<64, 1, 4>(ctx, cmd_list, wp, xp, yp, N, K);
    }
}

template <int RowsPerWG, int KSplit, int StaticRows>
void launch_esimd_bf16_gemv_eager(sycl::queue& q, const bf16* wp, const bf16* xp,
                                  bf16* yp, int N, int K) {
    constexpr int kWg = RowsPerWG * KSplit;
    const size_t wgs = static_cast<size_t>((N + RowsPerWG - 1) / RowsPerWG);
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg)),
        EsimdBf16GemvKernel<RowsPerWG, KSplit, StaticRows>{wp, xp, yp, N, K});
}

template <int StaticRows>
void dispatch_esimd_bf16_gemv_eager(sycl::queue& q, const bf16* wp, const bf16* xp,
                                    bf16* yp, int N, int K) {
    if constexpr (StaticRows == 1) {
        if (K >= 4096) {
            if (N >= 12288) { launch_esimd_bf16_gemv_eager<16, 4, 1>(q, wp, xp, yp, N, K); return; }
            if (N <= 8192) { launch_esimd_bf16_gemv_eager<8, 4, 1>(q, wp, xp, yp, N, K); return; }
            launch_esimd_bf16_gemv_eager<32, 2, 1>(q, wp, xp, yp, N, K);
            return;
        }
        if (K >= 2048 && N >= 4096) {
            launch_esimd_bf16_gemv_eager<16, 4, 1>(q, wp, xp, yp, N, K);
            return;
        }
        if (K == 512 && N <= 4096) {
            launch_esimd_bf16_gemv_eager<32, 2, 1>(q, wp, xp, yp, N, K);
            return;
        }
        launch_esimd_bf16_gemv_eager<64, 1, 1>(q, wp, xp, yp, N, K);
    } else if constexpr (StaticRows == 2) {
        if (K >= 4096) launch_esimd_bf16_gemv_eager<32, 2, 2>(q, wp, xp, yp, N, K);
        else launch_esimd_bf16_gemv_eager<64, 1, 2>(q, wp, xp, yp, N, K);
    } else if constexpr (StaticRows == 3) {
        if (K >= 4096) launch_esimd_bf16_gemv_eager<32, 2, 3>(q, wp, xp, yp, N, K);
        else launch_esimd_bf16_gemv_eager<64, 1, 3>(q, wp, xp, yp, N, K);
    } else {
        if (K >= 4096) launch_esimd_bf16_gemv_eager<32, 2, 4>(q, wp, xp, yp, N, K);
        else launch_esimd_bf16_gemv_eager<64, 1, 4>(q, wp, xp, yp, N, K);
    }
}

template <int StaticRows>
std::string append_gemv_bf16_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& W_nk, const TensorView& x,
                                  const TensorView& y, int rows) {
    const bf16* wp = W_nk.ptr<bf16>();
    const bf16* xp = x.ptr<bf16>();
    bf16* yp = y.ptr<bf16>();
    const int M = static_cast<int>(W_nk.shape[0]);
    const int K = static_cast<int>(W_nk.shape[1]);
    if constexpr (StaticRows >= 1 && StaticRows <= 4) {
        if (esimd_bf16_gemv_eligible(W_nk, x, y, rows)) {
            return dispatch_esimd_bf16_gemv_l0<StaticRows>(ctx, cmd_list, wp, xp, yp, M, K);
        }
    }
    const std::string key = "gemv_bf16_r" + std::to_string(StaticRows);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<GemvBf16Kernel<StaticRows>>(ctx, key, 6).ze_kernel;
    aurex::internal::set_ze_args(zk, "gemv_bf16 arg0", wp, xp, yp, M, K, rows);
    const uint32_t wgs = static_cast<uint32_t>((M + 15) / 16);
    ze_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(gemv_bf16)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(gemv_bf16)");
    return key;
}

} // namespace

void rmsnorm_bf16(Context& ctx, const TensorView& x, const TensorView& weight,
                  const TensorView& out, float eps) {
    if (!x.valid() || !weight.valid() || !out.valid() || x.ndim != 2 || out.ndim != 2 ||
        x.dtype != DType::BF16 || weight.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw AurexException("rmsnorm_bf16 requires valid 2D BF16 x, out and 1D BF16 weight");
    }
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    constexpr int wg = 64;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * wg), sycl::range<1>(wg)),
        RmsNormBf16Kernel{x.ptr<bf16>(), weight.ptr<bf16>(), out.ptr<bf16>(), cols, eps});
}

void fused_add_rmsnorm_bf16(Context& ctx, const TensorView& x,
                            const TensorView& residual, const TensorView& weight,
                            const TensorView& y_sum_out, const TensorView& norm_out,
                            float eps) {
    if (!x.valid() || !residual.valid() || !weight.valid() ||
        !y_sum_out.valid() || !norm_out.valid() || x.dtype != DType::BF16) {
        throw AurexException("fused_add_rmsnorm_bf16 invalid tensor arguments");
    }
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    constexpr int wg = 64;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * wg), sycl::range<1>(wg)),
        FusedAddRmsNormBf16Kernel{x.ptr<bf16>(), residual.ptr<bf16>(), weight.ptr<bf16>(),
                                  y_sum_out.ptr<bf16>(), norm_out.ptr<bf16>(), cols, eps});
}

void rope_bf16(Context& ctx, const TensorView& q, const TensorView* k,
               int num_heads_q, int num_heads_kv,
               int head_dim, int rotary_dim, int start_pos, float theta) {
    if (!q.valid() || q.dtype != DType::BF16 || num_heads_q <= 0 ||
        head_dim <= 0 || rotary_dim <= 0 || (rotary_dim & 1) != 0 || rotary_dim > head_dim) {
        throw AurexException("rope_bf16 invalid arguments");
    }
    const int seq_len = static_cast<int>(q.shape[0]);
    const int half_rot = rotary_dim / 2;
    constexpr int wg = 256;
    if (k && k->valid() && num_heads_kv > 0) {
        const int total = seq_len * (num_heads_q + num_heads_kv) * half_rot;
        const int wgs = (total + wg - 1) / wg;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
            RopeBf16QKKernel{q.ptr<bf16>(), k->ptr<bf16>(), seq_len, num_heads_q,
                             num_heads_kv, head_dim, rotary_dim, start_pos, theta});
    } else {
        const int total = seq_len * num_heads_q * half_rot;
        const int wgs = (total + wg - 1) / wg;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
            RopeBf16QOnlyKernel{q.ptr<bf16>(), seq_len, num_heads_q, head_dim,
                                rotary_dim, start_pos, theta});
    }
}

void gemv_bf16(Context& ctx, const TensorView& W_nk, const TensorView& x,
               const TensorView& y) {
    if (!W_nk.valid() || !x.valid() || !y.valid() || W_nk.ndim != 2 ||
        W_nk.dtype != DType::BF16 || x.dtype != DType::BF16 || y.dtype != DType::BF16) {
        throw AurexException("gemv_bf16 requires valid BF16 W[M,K], x, y");
    }
    const int M = static_cast<int>(W_nk.shape[0]);
    const int K = static_cast<int>(W_nk.shape[1]);
    const int rows = (x.ndim == 1) ? 1 : static_cast<int>(x.shape[0]);
    if (esimd_bf16_gemv_eligible(W_nk, x, y, rows)) {
        const bf16* wp = W_nk.ptr<bf16>();
        const bf16* xp = x.ptr<bf16>();
        bf16* yp = y.ptr<bf16>();
        if (rows == 1) { dispatch_esimd_bf16_gemv_eager<1>(ctx.sycl_queue(), wp, xp, yp, M, K); return; }
        if (rows == 2) { dispatch_esimd_bf16_gemv_eager<2>(ctx.sycl_queue(), wp, xp, yp, M, K); return; }
        if (rows == 3) { dispatch_esimd_bf16_gemv_eager<3>(ctx.sycl_queue(), wp, xp, yp, M, K); return; }
        if (rows == 4) { dispatch_esimd_bf16_gemv_eager<4>(ctx.sycl_queue(), wp, xp, yp, M, K); return; }
    }
    constexpr int wg = 256;
    const int wgs = (M + 15) / 16;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg));
    if (rows == 1) {
        ctx.sycl_queue().parallel_for(
            ndr, GemvBf16Kernel<1>{W_nk.ptr<bf16>(), x.ptr<bf16>(), y.ptr<bf16>(), M, K, 1});
    } else if (rows == 2) {
        ctx.sycl_queue().parallel_for(
            ndr, GemvBf16Kernel<2>{W_nk.ptr<bf16>(), x.ptr<bf16>(), y.ptr<bf16>(), M, K, 2});
    } else if (rows == 3) {
        ctx.sycl_queue().parallel_for(
            ndr, GemvBf16Kernel<3>{W_nk.ptr<bf16>(), x.ptr<bf16>(), y.ptr<bf16>(), M, K, 3});
    } else if (rows == 4) {
        ctx.sycl_queue().parallel_for(
            ndr, GemvBf16Kernel<4>{W_nk.ptr<bf16>(), x.ptr<bf16>(), y.ptr<bf16>(), M, K, 4});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, GemvBf16Kernel<0>{W_nk.ptr<bf16>(), x.ptr<bf16>(), y.ptr<bf16>(), M, K, rows});
    }
}

void mul_bf16(Context& ctx, const TensorView& a, const TensorView& b, const TensorView& out) {
    if (!a.valid() || !b.valid() || !out.valid() ||
        a.dtype != DType::BF16 || b.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        a.numel() <= 0 || b.numel() != a.numel() || out.numel() != a.numel()) {
        throw AurexException("mul_bf16: invalid tensor arguments");
    }
    const int total = static_cast<int>(a.numel());
    constexpr int wg = 256;
    const int wgs = (total + wg - 1) / wg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        MulBf16Kernel{a.ptr<bf16>(), b.ptr<bf16>(), out.ptr<bf16>(), total});
}

void mul_f32(Context& ctx, const TensorView& a, const TensorView& b, const TensorView& out) {
    if (!a.valid() || !b.valid() || !out.valid() ||
        a.dtype != DType::F32 || b.dtype != DType::F32 || out.dtype != DType::F32 ||
        a.numel() <= 0 || b.numel() != a.numel() || out.numel() != a.numel()) {
        throw AurexException("mul_f32: invalid tensor arguments");
    }
    const int total = static_cast<int>(a.numel());
    constexpr int wg = 256;
    const int wgs = (total + wg - 1) / wg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        MulF32Kernel{a.ptr<float>(), b.ptr<float>(), out.ptr<float>(), total});
}

void bias_add_f32(Context& ctx, const TensorView& x, const TensorView& bias, const TensorView& out) {
    if (!x.valid() || !bias.valid() || !out.valid() ||
        x.dtype != DType::F32 || bias.dtype != DType::F32 || out.dtype != DType::F32 ||
        x.ndim < 2 || x.numel() <= 0 || out.numel() != x.numel()) {
        throw AurexException("bias_add_f32: invalid tensor arguments");
    }
    const int cols = static_cast<int>(x.shape[x.ndim - 1]);
    if (cols <= 0 || bias.numel() < cols) {
        throw AurexException("bias_add_f32: invalid cols or bias size");
    }
    const int total = static_cast<int>(x.numel());
    constexpr int wg = 256;
    const int wgs = (total + wg - 1) / wg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        BiasAddF32Kernel{x.ptr<float>(), bias.ptr<float>(), out.ptr<float>(), total, cols});
}

void silu_f32(Context& ctx, const TensorView& x, const TensorView& out) {
    if (!x.valid() || !out.valid() || x.dtype != DType::F32 || out.dtype != DType::F32 ||
        x.numel() <= 0 || out.numel() != x.numel()) {
        throw AurexException("silu_f32: invalid tensor arguments");
    }
    const int total = static_cast<int>(x.numel());
    constexpr int wg = 256;
    const int wgs = (total + wg - 1) / wg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        SiLUF32Kernel{x.ptr<float>(), out.ptr<float>(), total});
}

void gelu_f32(Context& ctx, const TensorView& x, const TensorView& out) {
    if (!x.valid() || !out.valid() || x.dtype != DType::F32 || out.dtype != DType::F32 ||
        x.numel() <= 0 || out.numel() != x.numel()) {
        throw AurexException("gelu_f32: invalid tensor arguments");
    }
    const int total = static_cast<int>(x.numel());
    constexpr int wg = 256;
    const int wgs = (total + wg - 1) / wg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        GELUF32Kernel{x.ptr<float>(), out.ptr<float>(), total});
}

void scale_f32(Context& ctx, const TensorView& x, float alpha, float beta, const TensorView& out) {
    if (!x.valid() || !out.valid() || x.dtype != DType::F32 || out.dtype != DType::F32 ||
        x.numel() <= 0 || out.numel() != x.numel()) {
        throw AurexException("scale_f32: invalid tensor arguments");
    }
    const int total = static_cast<int>(x.numel());
    constexpr int wg = 256;
    const int wgs = (total + wg - 1) / wg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        ScaleF32Kernel{x.ptr<float>(), out.ptr<float>(), total, alpha, beta});
}

namespace detail {

std::string append_rmsnorm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const TensorView& x, const TensorView& weight,
                                   const TensorView& out, float eps) {
    const bf16* xp = x.ptr<bf16>();
    const bf16* wp = weight.ptr<bf16>();
    bf16* op = out.ptr<bf16>();
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<RmsNormBf16Kernel>(ctx, "rmsnorm_bf16", 5).ze_kernel;
    aurex::internal::set_ze_args(zk, "rms_bf16 arg0", xp, wp, op, cols, eps);
    ze_check(zeKernelSetGroupSize(zk, 64, 1, 1), "setGroupSize(rmsnorm_bf16)");
    ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(rmsnorm_bf16)");
    return "rmsnorm_bf16";
}

std::string append_fused_add_rmsnorm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                             const TensorView& x,
                                             const TensorView& residual,
                                             const TensorView& weight,
                                             const TensorView& y_sum_out,
                                             const TensorView& norm_out,
                                             float eps) {
    const bf16* xp = x.ptr<bf16>();
    const bf16* rp = residual.ptr<bf16>();
    const bf16* wp = weight.ptr<bf16>();
    bf16* yp = y_sum_out.ptr<bf16>();
    bf16* np = norm_out.ptr<bf16>();
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<FusedAddRmsNormBf16Kernel>(ctx, "fused_add_rmsnorm_bf16", 7)
            .ze_kernel;
    aurex::internal::set_ze_args(zk, "frms_bf16 arg0", xp, rp, wp, yp, np, cols, eps);
    ze_check(zeKernelSetGroupSize(zk, 64, 1, 1), "setGroupSize(fused_add_rmsnorm_bf16)");
    ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(fused_add_rmsnorm_bf16)");
    return "fused_add_rmsnorm_bf16";
}

std::string append_rope_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& q, const TensorView* k,
                                int num_heads_q, int num_heads_kv,
                                int head_dim, int rotary_dim,
                                int start_pos, float theta) {
    bf16* qp = q.ptr<bf16>();
    const int seq_len = static_cast<int>(q.shape[0]);
    const int half_rot = rotary_dim / 2;
    constexpr uint32_t wg = 256;
    if (k && k->valid() && num_heads_kv > 0) {
        bf16* kp = k->ptr<bf16>();
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<RopeBf16QKKernel>(ctx, "rope_bf16_qk", 9).ze_kernel;
        aurex::internal::set_ze_args(zk, "rope arg0", qp, kp, seq_len, num_heads_q, num_heads_kv, head_dim, rotary_dim, start_pos, theta);
        const uint32_t total = static_cast<uint32_t>(seq_len * (num_heads_q + num_heads_kv) * half_rot);
        const uint32_t wgs = (total + wg - 1) / wg;
        ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(rope_qk)");
        ze_group_count_t d{wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(rope_qk)");
        return "rope_bf16_qk";
    }
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<RopeBf16QOnlyKernel>(ctx, "rope_bf16_q", 7).ze_kernel;
    aurex::internal::set_ze_args(zk, "rope_q arg0", qp, seq_len, num_heads_q, head_dim, rotary_dim, start_pos, theta);
    const uint32_t total = static_cast<uint32_t>(seq_len * num_heads_q * half_rot);
    const uint32_t wgs = (total + wg - 1) / wg;
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(rope_q)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(rope_q)");
    return "rope_bf16_q";
}

std::string append_mul_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& a, const TensorView& b,
                               const TensorView& out) {
    const bf16* ap = a.ptr<bf16>();
    const bf16* bp = b.ptr<bf16>();
    bf16* op = out.ptr<bf16>();
    const int total = static_cast<int>(a.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<MulBf16Kernel>(ctx, "mul_bf16", 4).ze_kernel;
    aurex::internal::set_ze_args(zk, "mul_bf16 arg0", ap, bp, op, total);
    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((total + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(mul_bf16)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(mul_bf16)");
    return "mul_bf16";
}

std::string append_mul_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& a, const TensorView& b,
                              const TensorView& out) {
    const float* ap = a.ptr<float>();
    const float* bp = b.ptr<float>();
    float* op = out.ptr<float>();
    const int total = static_cast<int>(a.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<MulF32Kernel>(ctx, "mul_f32", 4).ze_kernel;
    aurex::internal::set_ze_args(zk, "mul_f32 arg0", ap, bp, op, total);
    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((total + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(mul_f32)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(mul_f32)");
    return "mul_f32";
}

std::string append_bias_add_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const TensorView& x, const TensorView& bias,
                                   const TensorView& out) {
    const float* xp = x.ptr<float>();
    const float* bp = bias.ptr<float>();
    float* op = out.ptr<float>();
    const int total = static_cast<int>(x.numel());
    const int cols = static_cast<int>(x.shape[1]);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<BiasAddF32Kernel>(ctx, "bias_add_f32", 5).ze_kernel;
    aurex::internal::set_ze_args(zk, "bias_f32 arg0", xp, bp, op, total, cols);
    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((total + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(bias_f32)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(bias_f32)");
    return "bias_add_f32";
}

std::string append_silu_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out) {
    const float* xp = x.ptr<float>();
    float* op = out.ptr<float>();
    const int total = static_cast<int>(x.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<SiLUF32Kernel>(ctx, "silu_f32", 3).ze_kernel;
    aurex::internal::set_ze_args(zk, "silu_f32 arg0", xp, op, total);
    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((total + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(silu_f32)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(silu_f32)");
    return "silu_f32";
}

std::string append_gelu_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out) {
    const float* xp = x.ptr<float>();
    float* op = out.ptr<float>();
    const int total = static_cast<int>(x.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<GELUF32Kernel>(ctx, "gelu_f32", 3).ze_kernel;
    aurex::internal::set_ze_args(zk, "gelu_f32 arg0", xp, op, total);
    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((total + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(gelu_f32)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(gelu_f32)");
    return "gelu_f32";
}

std::string append_scale_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, float alpha, float beta,
                                const TensorView& out) {
    const float* xp = x.ptr<float>();
    float* op = out.ptr<float>();
    const int total = static_cast<int>(x.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<ScaleF32Kernel>(ctx, "scale_f32", 5).ze_kernel;
    aurex::internal::set_ze_args(zk, "scale_f32 arg0", xp, op, total, alpha, beta);
    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((total + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(scale_f32)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(scale_f32)");
    return "scale_f32";
}

namespace {

struct EmbeddingLookupBf16Kernel {
    const bf16* table;
    const int32_t* token_id;
    bf16* out;
    int hidden;

    void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_linear_id());
        if (i >= hidden) return;
        const int tid = token_id[0];
        out[i] = table[static_cast<size_t>(tid) * static_cast<size_t>(hidden) + static_cast<size_t>(i)];
    }
};

struct DecodePrepareQkvBf16Kernel {
    const bf16* qkv;
    const bf16* q_norm;
    const bf16* k_norm;
    const float* rope_freq;
    bf16* q_out;
    bf16* k_cache;
    bf16* v_cache;
    int start_pos;
    int num_heads_q;
    int num_heads_kv;
    int head_dim;
    int max_seq_len;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int head = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int half_dim = head_dim >> 1;
        const float pos_f = static_cast<float>(start_pos);
        auto sg = it.get_sub_group();

        const bf16* q_in = qkv + static_cast<size_t>(head) * head_dim;
        bf16* q_dst = q_out + static_cast<size_t>(head) * head_dim;

        float sum_sq = 0.0f;
        for (int d = lid; d < half_dim; d += 16) {
            const float x0 = static_cast<float>(q_in[d]);
            const float x1 = static_cast<float>(q_in[d + half_dim]);
            sum_sq += x0 * x0 + x1 * x1;
        }
        const float q_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
        const float q_inv_rms = sycl::rsqrt(q_sum / static_cast<float>(head_dim) + eps);

        for (int d = lid; d < half_dim; d += 16) {
            const float v0 = static_cast<float>(bf16(static_cast<float>(q_in[d]) * q_inv_rms * static_cast<float>(q_norm[d])));
            const float v1 = static_cast<float>(bf16(static_cast<float>(q_in[d + half_dim]) * q_inv_rms * static_cast<float>(q_norm[d + half_dim])));
            const float angle = pos_f * rope_freq[d];
            const float c = sycl::native::cos(angle);
            const float s = sycl::native::sin(angle);
            q_dst[d] = bf16(v0 * c - v1 * s);
            q_dst[d + half_dim] = bf16(v1 * c + v0 * s);
        }

        if (head >= num_heads_kv) return;

        const size_t q_dim = static_cast<size_t>(num_heads_q) * head_dim;
        const size_t kv_dim = static_cast<size_t>(num_heads_kv) * head_dim;
        const bf16* k_in = qkv + q_dim + static_cast<size_t>(head) * head_dim;
        const bf16* v_in = qkv + q_dim + kv_dim + static_cast<size_t>(head) * head_dim;
        const size_t cache_base = (static_cast<size_t>(head) * static_cast<size_t>(max_seq_len) +
                                   static_cast<size_t>(start_pos)) * static_cast<size_t>(head_dim);
        bf16* k_dst = k_cache + cache_base;
        bf16* v_dst = v_cache + cache_base;

        sum_sq = 0.0f;
        for (int d = lid; d < half_dim; d += 16) {
            const float x0 = static_cast<float>(k_in[d]);
            const float x1 = static_cast<float>(k_in[d + half_dim]);
            sum_sq += x0 * x0 + x1 * x1;
        }
        const float k_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
        const float k_inv_rms = sycl::rsqrt(k_sum / static_cast<float>(head_dim) + eps);

        for (int d = lid; d < half_dim; d += 16) {
            const float v0 = static_cast<float>(bf16(static_cast<float>(k_in[d]) * k_inv_rms * static_cast<float>(k_norm[d])));
            const float v1 = static_cast<float>(bf16(static_cast<float>(k_in[d + half_dim]) * k_inv_rms * static_cast<float>(k_norm[d + half_dim])));
            const float angle = pos_f * rope_freq[d];
            const float c = sycl::native::cos(angle);
            const float s = sycl::native::sin(angle);
            k_dst[d] = bf16(v0 * c - v1 * s);
            k_dst[d + half_dim] = bf16(v1 * c + v0 * s);
            v_dst[d] = v_in[d];
            v_dst[d + half_dim] = v_in[d + half_dim];
        }
    }
};

struct DecodePrepareQkvBf16CtrlKernel {
    const bf16* qkv;
    const bf16* q_norm;
    const bf16* k_norm;
    const float* rope_freq;
    bf16* q_out;
    bf16* k_cache;
    bf16* v_cache;
    const GraphControl* ctrl;
    int num_heads_q;
    int num_heads_kv;
    int head_dim;
    int max_seq_len;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        DecodePrepareQkvBf16Kernel{
            qkv, q_norm, k_norm, rope_freq, q_out, k_cache, v_cache,
            ctrl->step, num_heads_q, num_heads_kv, head_dim, max_seq_len, eps}(it);
    }
};

struct FusedGateUpSwiGLUBf16Kernel {
    const bf16* gate_up;
    bf16* out;
    int ff_dim;

    void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_linear_id());
        if (i >= ff_dim) return;
        const float g = static_cast<float>(gate_up[i]);
        const float u = static_cast<float>(gate_up[ff_dim + i]);
        const float silu_g = g / (1.0f + sycl::native::exp(-g));
        out[i] = bf16(silu_g * u);
    }
};

} // namespace

std::string append_embedding_lookup_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                            const TensorView& table,
                                            const TensorView& token_id,
                                            const TensorView& out) {
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            EmbeddingLookupBf16Kernel{nullptr, nullptr, nullptr, 0});
    }
    const bf16* tp = table.ptr<bf16>();
    const int32_t* tidp = token_id.ptr<int32_t>();
    bf16* op = out.ptr<bf16>();
    const int hidden = static_cast<int>(table.shape[1]);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<EmbeddingLookupBf16Kernel>(ctx, "embedding_lookup_bf16", 4).ze_kernel;
    aurex::internal::set_ze_args(zk, "embed arg0", tp, tidp, op, hidden);
    constexpr uint32_t wg = 128;
    const uint32_t wgs = static_cast<uint32_t>((hidden + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(embed)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(embed)");
    return "embedding_lookup_bf16";
}

std::string append_decode_prepare_qkv_bf16_ctrl_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                                   const TensorView& qkv,
                                                   const TensorView& q_norm,
                                                   const TensorView& k_norm,
                                                   const TensorView& rope_freq,
                                                   const TensorView& k_cache,
                                                   const TensorView& v_cache,
                                                   const TensorView& q_out,
                                                   const GraphControl* d_ctrl,
                                                   int num_heads_q, int num_heads_kv,
                                                   int head_dim, float eps) {
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            DecodePrepareQkvBf16CtrlKernel{nullptr, nullptr, nullptr, nullptr,
                                           nullptr, nullptr, nullptr, nullptr,
                                           0, 0, 0, 0, 0.0f});
    }
    const bf16* qkvp = qkv.ptr<bf16>();
    const bf16* qnp = q_norm.ptr<bf16>();
    const bf16* knp = k_norm.ptr<bf16>();
    const float* rfp = rope_freq.ptr<float>();
    bf16* qop = q_out.ptr<bf16>();
    bf16* kcp = k_cache.ptr<bf16>();
    bf16* vcp = v_cache.ptr<bf16>();
    const int max_seq_len = static_cast<int>(k_cache.shape[k_cache.ndim - 2]);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<DecodePrepareQkvBf16CtrlKernel>(ctx, "decode_prepare_qkv_bf16_ctrl", 13).ze_kernel;
    aurex::internal::set_ze_args(zk, "prep_qkv arg0", qkvp, qnp, knp, rfp, qop, kcp, vcp, d_ctrl, num_heads_q, num_heads_kv, head_dim, max_seq_len, eps);
    ze_check(zeKernelSetGroupSize(zk, 16, 1, 1), "setGroupSize(prep_qkv)");
    ze_group_count_t d{static_cast<uint32_t>(num_heads_q), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(prep_qkv)");
    return "decode_prepare_qkv_bf16_ctrl";
}

std::string append_fused_gate_up_swiglu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                                const TensorView& gate_up,
                                                const TensorView& out) {
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            FusedGateUpSwiGLUBf16Kernel{nullptr, nullptr, 0});
    }
    const bf16* gup = gate_up.ptr<bf16>();
    bf16* op = out.ptr<bf16>();
    const int ff_dim = static_cast<int>(out.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<FusedGateUpSwiGLUBf16Kernel>(ctx, "fused_gate_up_swiglu_bf16", 3).ze_kernel;
    aurex::internal::set_ze_args(zk, "gate_up_swiglu arg0", gup, op, ff_dim);
    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((ff_dim + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(gate_up_swiglu)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(gate_up_swiglu)");
    return "fused_gate_up_swiglu_bf16";
}

void run_decode_prepare_qkv_bf16_eager(Context& ctx, const TensorView& qkv,
                                       const TensorView& q_norm, const TensorView& k_norm,
                                       const TensorView& rope_freq,
                                       const TensorView& k_cache, const TensorView& v_cache,
                                       const TensorView& q_out,
                                       int start_pos, int num_heads_q, int num_heads_kv,
                                       int head_dim, float eps) {
    const int max_seq_len = static_cast<int>(k_cache.shape[k_cache.ndim - 2]);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_heads_q) * 16), sycl::range<1>(16)),
        DecodePrepareQkvBf16Kernel{
            qkv.ptr<bf16>(), q_norm.ptr<bf16>(), k_norm.ptr<bf16>(),
            rope_freq.ptr<float>(), q_out.ptr<bf16>(),
            k_cache.ptr<bf16>(), v_cache.ptr<bf16>(),
            start_pos, num_heads_q, num_heads_kv, head_dim, max_seq_len, eps});
}

} // namespace detail

namespace l0 {

std::string append_gemv_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& W_nk, const TensorView& x,
                                const TensorView& y) {
    const int rows = (x.ndim == 1) ? 1 : static_cast<int>(x.shape[0]);
    if (rows == 1) return append_gemv_bf16_impl<1>(ctx, cmd_list, W_nk, x, y, 1);
    if (rows == 2) return append_gemv_bf16_impl<2>(ctx, cmd_list, W_nk, x, y, 2);
    if (rows == 3) return append_gemv_bf16_impl<3>(ctx, cmd_list, W_nk, x, y, 3);
    if (rows == 4) return append_gemv_bf16_impl<4>(ctx, cmd_list, W_nk, x, y, 4);
    return append_gemv_bf16_impl<0>(ctx, cmd_list, W_nk, x, y, rows);
}

} // namespace l0

void decode_prepare_qkv_bf16(Context& ctx, const TensorView& qkv,
                             const TensorView& q_norm, const TensorView& k_norm,
                             const TensorView& rope_freq,
                             const TensorView& k_cache, const TensorView& v_cache,
                             const TensorView& q_out,
                             int start_pos, int num_heads_q, int num_heads_kv,
                             int head_dim, float eps) {
    detail::run_decode_prepare_qkv_bf16_eager(
        ctx, qkv, q_norm, k_norm, rope_freq, k_cache, v_cache, q_out,
        start_pos, num_heads_q, num_heads_kv, head_dim, eps);
}

} // namespace aurex
