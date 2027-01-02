#include "aurex/ops_llm_ext.hpp"
#include "aurex/ops.hpp"
#include "internal/kernel_registry_core.hpp"

#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

namespace {

inline constexpr float kNf4StandardLut[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
    0.0f,
    0.07958029955625534f,
    0.16093020141124725f,
    0.24611230194568634f,
    0.33791524171829224f,
    0.44070982933044434f,
    0.5626170039176941f,
    0.7229568362236023f,
    1.0f,
};

template <int VL>
SYCL_ESIMD_FUNCTION inline esimd_simd<float, VL> esimd_tanh_exact(esimd_simd<float, VL> x) {
    // Overflow-free tanh(x) = sign(x) * (1 - exp(-2|x|)) / (1 + exp(-2|x|))
    esimd_simd<float, VL> ax = esimd::abs(x);
    esimd_simd<float, VL> e = esimd::exp(-2.0f * ax);
    esimd_simd<float, VL> mag = (1.0f - e) / (1.0f + e);
    mag.merge(-mag, x < 0.0f);
    return mag;
}

template <int VL>
SYCL_ESIMD_FUNCTION inline esimd_simd<float, VL> esimd_gelu_tanh(esimd_simd<float, VL> g) {
    constexpr float kAlpha = 0.7978845608028654f;
    esimd_simd<float, VL> v = kAlpha * (g + 0.044715f * g * g * g);
    return 0.5f * g * (1.0f + esimd_tanh_exact<VL>(v));
}

template <int VL>
SYCL_ESIMD_FUNCTION inline esimd_simd<float, VL> esimd_silu(esimd_simd<float, VL> g) {
    return g / (1.0f + esimd::exp(-g));
}

// Safe BF16 load/store helpers supporting arbitrary tail bounds and odd-stride alignment.
template <int VL>
SYCL_ESIMD_FUNCTION inline esimd_simd<bf16, VL> load_bf16_tail(const bf16* ptr, int remain) {
    if (remain >= VL && ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0)) {
        return esimd::block_load<bf16, VL>(ptr);
    }
    esimd_simd<bf16, VL> v(bf16(0.0f));
    const int cnt = (remain < VL) ? remain : VL;
    for (int i = 0; i < cnt; ++i) {
        v[i] = ptr[i];
    }
    return v;
}

template <int VL>
SYCL_ESIMD_FUNCTION inline void store_bf16_tail(bf16* ptr, esimd_simd<bf16, VL> v, int remain) {
    if (remain >= VL && ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0)) {
        esimd::block_store<bf16, VL>(ptr, v);
        return;
    }
    const int cnt = (remain < VL) ? remain : VL;
    for (int i = 0; i < cnt; ++i) {
        ptr[i] = v[i];
    }
}

// =========================================================================
// 1. Batched BF16 Embedding Lookup
// =========================================================================
struct EsimdEmbeddingLookupBf16Kernel {
    const bf16* table;
    const int32_t* token_ids;
    bf16* out;
    int seq_len;
    int hidden_size;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int kVL = 32;
        const int s = static_cast<int>(it.get_global_id(0));
        const int c0 = static_cast<int>(it.get_global_id(1)) * kVL;
        if (s >= seq_len || c0 >= hidden_size) return;
        const int tok = token_ids[s];
        const int rem = hidden_size - c0;
        const bf16* src = table + static_cast<size_t>(tok) * hidden_size + c0;
        bf16* dst = out + static_cast<size_t>(s) * hidden_size + c0;
        store_bf16_tail<kVL>(dst, load_bf16_tail<kVL>(src, rem), rem);
    }
};

// =========================================================================
// 2. Gated Activations: SwiGLU & GeLU-tanh Gate Mul (Separate & Fused)
// =========================================================================
template <bool IsGelu>
struct EsimdGatedMulBf16Kernel {
    const bf16* gate;
    const bf16* up;
    bf16* out;
    int64_t n;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kVL = 32;
        const int64_t i0 = static_cast<int64_t>(it.get_global_id(0)) * kVL;
        if (i0 >= n) return;
        const int64_t diff = n - i0;
        const int rem = static_cast<int>(diff < kVL ? diff : kVL);
        esimd_simd<float, kVL> g = load_bf16_tail<kVL>(gate + i0, rem);
        esimd_simd<float, kVL> u = load_bf16_tail<kVL>(up + i0, rem);
        esimd_simd<float, kVL> act = IsGelu ? esimd_gelu_tanh<kVL>(g) : esimd_silu<kVL>(g);
        store_bf16_tail<kVL>(out + i0, esimd_simd<bf16, kVL>(act * u), rem);
    }
};

template <bool IsGelu>
struct EsimdFusedGateUpMulBf16Kernel {
    const bf16* gate_up;
    bf16* out;
    int rows;
    int inter_dim;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int kVL = 32;
        const int r = static_cast<int>(it.get_global_id(0));
        const int c0 = static_cast<int>(it.get_global_id(1)) * kVL;
        if (r >= rows || c0 >= inter_dim) return;
        const int rem = inter_dim - c0;
        const bf16* row_in = gate_up + static_cast<size_t>(r) * (2 * inter_dim);
        bf16* row_out = out + static_cast<size_t>(r) * inter_dim + c0;
        esimd_simd<float, kVL> g = load_bf16_tail<kVL>(row_in + c0, rem);
        esimd_simd<float, kVL> u = load_bf16_tail<kVL>(row_in + inter_dim + c0, rem);
        esimd_simd<float, kVL> act = IsGelu ? esimd_gelu_tanh<kVL>(g) : esimd_silu<kVL>(g);
        store_bf16_tail<kVL>(row_out, esimd_simd<bf16, kVL>(act * u), rem);
    }
};

// =========================================================================
// 3. Per-Head RMSNorm (BF16/F32 weight) & Unweighted RMSNorm
// =========================================================================
template <bool F32Weight>
struct EsimdHeadRmsNormBf16Kernel {
    bf16* x;
    const void* weight;
    float eps;
    int total_heads;
    int head_dim;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kVL = 32;
        const int h = static_cast<int>(it.get_global_id(0));
        if (h >= total_heads) return;
        bf16* row = x + static_cast<size_t>(h) * head_dim;

        float sum_sq = 0.0f;
        for (int d = 0; d < head_dim; d += kVL) {
            const int rem = head_dim - d;
            esimd_simd<float, kVL> v = load_bf16_tail<kVL>(row + d, rem);
            if (rem < kVL) {
                esimd_simd<int, kVL> idx(0, 1);
                v.merge(0.0f, idx >= rem);
            }
            sum_sq += esimd::reduce<float>(v * v, std::plus<>{});
        }
        const float inv_rms = 1.0f / esimd::sqrt(sum_sq / static_cast<float>(head_dim) + eps);

        for (int d = 0; d < head_dim; d += kVL) {
            const int rem = head_dim - d;
            esimd_simd<float, kVL> v = load_bf16_tail<kVL>(row + d, rem);
            esimd_simd<float, kVL> w(1.0f);
            if constexpr (F32Weight) {
                const float* wp = static_cast<const float*>(weight) + d;
                if (rem >= kVL) {
                    w = esimd::block_load<float, kVL>(wp);
                } else {
                    for (int i = 0; i < rem; ++i) w[i] = wp[i];
                }
            } else {
                const bf16* wp = static_cast<const bf16*>(weight) + d;
                w = load_bf16_tail<kVL>(wp, rem);
            }
            store_bf16_tail<kVL>(row + d, esimd_simd<bf16, kVL>(v * inv_rms * w), rem);
        }
    }
};

struct EsimdRmsNormUnweightedBf16Kernel {
    static constexpr int kWG = 16;
    const bf16* x;
    bf16* out;
    float eps;
    int rows;
    int cols;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kVL = 32;
        esimd::slm_init<kWG * sizeof(float)>();
        const int row = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        if (row >= rows) return;
        const bf16* src = x + static_cast<size_t>(row) * cols;
        bf16* dst = out + static_cast<size_t>(row) * cols;

        float local_sq = 0.0f;
        for (int c = lid * kVL; c < cols; c += kWG * kVL) {
            const int rem = cols - c;
            esimd_simd<float, kVL> v = load_bf16_tail<kVL>(src + c, rem);
            if (rem < kVL) {
                esimd_simd<int, kVL> idx(0, 1);
                v.merge(0.0f, idx >= rem);
            }
            local_sq += esimd::reduce<float>(v * v, std::plus<>{});
        }
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid * sizeof(float)), local_sq);
        esimd::barrier();
        esimd_simd<float, kWG> partials = esimd::slm_block_load<float, kWG>(0);
        const float total_sq = esimd::reduce<float>(partials, std::plus<>{});
        const float inv_rms = 1.0f / esimd::sqrt(total_sq / static_cast<float>(cols) + eps);

        for (int c = lid * kVL; c < cols; c += kWG * kVL) {
            const int rem = cols - c;
            esimd_simd<float, kVL> v = load_bf16_tail<kVL>(src + c, rem);
            store_bf16_tail<kVL>(dst + c, esimd_simd<bf16, kVL>(v * inv_rms), rem);
        }
    }
};

// =========================================================================
// 4. QKV / GateUp / QGate / QGKV Splits
// =========================================================================
// BiasMode: 0 = none, 1 = BF16 bias, 2 = F32 bias
template <int BiasMode>
struct EsimdSplitQkvBf16Kernel {
    const bf16* qkv;
    const void* bias;
    bf16* q;
    bf16* k;
    bf16* v;
    int seq_len;
    int q_dim;
    int kv_dim;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int kVL = 32;
        const int s = static_cast<int>(it.get_global_id(0));
        const int tid = static_cast<int>(it.get_global_id(1));
        if (s >= seq_len) return;
        const int q_chunks = (q_dim + kVL - 1) / kVL;
        const int kv_chunks = (kv_dim + kVL - 1) / kVL;
        const int total = q_dim + 2 * kv_dim;
        const bf16* row = qkv + static_cast<size_t>(s) * total;

        int src_off = 0;
        bf16* dst = nullptr;
        int rem = 0;
        if (tid < q_chunks) {
            const int c = tid * kVL;
            src_off = c;
            dst = q + static_cast<size_t>(s) * q_dim + c;
            rem = q_dim - c;
        } else if (tid < q_chunks + kv_chunks) {
            const int c = (tid - q_chunks) * kVL;
            src_off = q_dim + c;
            dst = k + static_cast<size_t>(s) * kv_dim + c;
            rem = kv_dim - c;
        } else if (tid < q_chunks + 2 * kv_chunks) {
            const int c = (tid - q_chunks - kv_chunks) * kVL;
            src_off = q_dim + kv_dim + c;
            dst = v + static_cast<size_t>(s) * kv_dim + c;
            rem = kv_dim - c;
        } else {
            return;
        }

        if constexpr (BiasMode == 0) {
            store_bf16_tail<kVL>(dst, load_bf16_tail<kVL>(row + src_off, rem), rem);
        } else {
            esimd_simd<float, kVL> val = load_bf16_tail<kVL>(row + src_off, rem);
            esimd_simd<float, kVL> bv(0.0f);
            if constexpr (BiasMode == 1) {
                bv = load_bf16_tail<kVL>(static_cast<const bf16*>(bias) + src_off, rem);
            } else {
                const float* bp = static_cast<const float*>(bias) + src_off;
                if (rem >= kVL) {
                    bv = esimd::block_load<float, kVL>(bp);
                } else {
                    for (int i = 0; i < rem; ++i) bv[i] = bp[i];
                }
            }
            store_bf16_tail<kVL>(dst, esimd_simd<bf16, kVL>(val + bv), rem);
        }
    }
};

struct EsimdSplitGateUpBf16Kernel {
    const bf16* gate_up;
    bf16* gate;
    bf16* up;
    int seq_len;
    int ff_dim;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int kVL = 32;
        const int s = static_cast<int>(it.get_global_id(0));
        const int c = static_cast<int>(it.get_global_id(1)) * kVL;
        if (s >= seq_len || c >= ff_dim) return;
        const int rem = ff_dim - c;
        const bf16* row = gate_up + static_cast<size_t>(s) * (2 * ff_dim);
        store_bf16_tail<kVL>(gate + static_cast<size_t>(s) * ff_dim + c,
                             load_bf16_tail<kVL>(row + c, rem), rem);
        store_bf16_tail<kVL>(up + static_cast<size_t>(s) * ff_dim + c,
                             load_bf16_tail<kVL>(row + ff_dim + c, rem), rem);
    }
};

struct EsimdSplitQGateBf16Kernel {
    const bf16* q_gate;
    bf16* q;
    bf16* gate;
    int seq_len;
    int num_heads;
    int head_dim;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int kVL = 32;
        const int sh = static_cast<int>(it.get_global_id(0));
        const int d = static_cast<int>(it.get_global_id(1)) * kVL;
        if (sh >= seq_len * num_heads || d >= head_dim) return;
        const int rem = head_dim - d;
        const bf16* src = q_gate + static_cast<size_t>(sh) * (2 * head_dim);
        bf16* dq = q + static_cast<size_t>(sh) * head_dim + d;
        bf16* dg = gate + static_cast<size_t>(sh) * head_dim + d;
        store_bf16_tail<kVL>(dq, load_bf16_tail<kVL>(src + d, rem), rem);
        store_bf16_tail<kVL>(dg, load_bf16_tail<kVL>(src + head_dim + d, rem), rem);
    }
};

struct EsimdSplitQgkvBf16Kernel {
    const bf16* src;
    bf16* q;
    bf16* gate;
    bf16* k;
    bf16* v;
    int seq_len;
    int num_heads;
    int num_kv_heads;
    int head_dim;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int kVL = 32;
        const int s = static_cast<int>(it.get_global_id(0));
        const int tid = static_cast<int>(it.get_global_id(1));
        if (s >= seq_len) return;
        const int chunks_per_head = (head_dim + kVL - 1) / kVL;
        const int q_total_chunks = num_heads * chunks_per_head;
        const int kv_total_chunks = num_kv_heads * chunks_per_head;
        const size_t q_dim = static_cast<size_t>(num_heads) * head_dim;
        const size_t kv_dim = static_cast<size_t>(num_kv_heads) * head_dim;
        const size_t q_proj_dim = q_dim * 2;
        const size_t total_row = q_proj_dim + 2 * kv_dim;
        const bf16* row = src + static_cast<size_t>(s) * total_row;

        if (tid < q_total_chunks) {
            const int h = tid / chunks_per_head;
            const int d = (tid % chunks_per_head) * kVL;
            const int rem = head_dim - d;
            const bf16* sq = row + static_cast<size_t>(h) * (2 * head_dim) + d;
            const size_t dst_off = static_cast<size_t>(s) * q_dim + static_cast<size_t>(h) * head_dim + d;
            store_bf16_tail<kVL>(q + dst_off, load_bf16_tail<kVL>(sq, rem), rem);
            store_bf16_tail<kVL>(gate + dst_off, load_bf16_tail<kVL>(sq + head_dim, rem), rem);
        } else if (tid < q_total_chunks + kv_total_chunks) {
            const int kt = tid - q_total_chunks;
            const int h = kt / chunks_per_head;
            const int d = (kt % chunks_per_head) * kVL;
            const int rem = head_dim - d;
            const size_t kv_off = static_cast<size_t>(h) * head_dim + d;
            const size_t dst_off = static_cast<size_t>(s) * kv_dim + kv_off;
            store_bf16_tail<kVL>(k + dst_off, load_bf16_tail<kVL>(row + q_proj_dim + kv_off, rem), rem);
            store_bf16_tail<kVL>(v + dst_off, load_bf16_tail<kVL>(row + q_proj_dim + kv_dim + kv_off, rem), rem);
        }
    }
};

// =========================================================================
// 5. KV Cache Write (BF16 & Symmetric INT8)
// =========================================================================
struct EsimdCopyToKvCacheBf16Kernel {
    const bf16* src;
    bf16* cache;
    int seq_len;
    int start_pos;
    int num_heads;
    int head_dim;
    int max_seq_len;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int kVL = 32;
        const int sh = static_cast<int>(it.get_global_id(0));
        const int d = static_cast<int>(it.get_global_id(1)) * kVL;
        if (sh >= seq_len * num_heads || d >= head_dim) return;
        const int s = sh / num_heads;
        const int h = sh % num_heads;
        const int rem = head_dim - d;
        const bf16* sp = src + static_cast<size_t>(sh) * head_dim + d;
        bf16* dp = cache + (static_cast<size_t>(h) * max_seq_len + (start_pos + s)) * head_dim + d;
        store_bf16_tail<kVL>(dp, load_bf16_tail<kVL>(sp, rem), rem);
    }
};

struct EsimdCopyToKvCacheInt8Kernel {
    const bf16* src;
    int8_t* cache_i8;
    float* scale_f32;
    int seq_len;
    int start_pos;
    int num_heads;
    int head_dim;
    int max_seq_len;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kVL = 32;
        const int sh = static_cast<int>(it.get_global_id(0));
        if (sh >= seq_len * num_heads) return;
        const int s = sh / num_heads;
        const int h = sh % num_heads;
        const bf16* sp = src + static_cast<size_t>(sh) * head_dim;

        float amax = 0.0f;
        for (int d = 0; d < head_dim; d += kVL) {
            const int rem = head_dim - d;
            esimd_simd<float, kVL> v = load_bf16_tail<kVL>(sp + d, rem);
            esimd_simd<float, kVL> av = esimd::abs(v);
            if (rem < kVL) {
                esimd_simd<int, kVL> idx(0, 1);
                av.merge(0.0f, idx >= rem);
            }
            const float m = esimd::hmax<float>(av);
            if (m > amax) amax = m;
        }
        const float row_scale = amax / 127.0f;
        const int pos = start_pos + s;
        scale_f32[static_cast<size_t>(h) * max_seq_len + pos] = row_scale;

        int8_t* dp = cache_i8 + (static_cast<size_t>(h) * max_seq_len + pos) * head_dim;
        const bool positive_scale = (row_scale > 0.0f);

        for (int d = 0; d < head_dim; d += kVL) {
            const int rem = head_dim - d;
            esimd_simd<int8_t, kVL> qv(int8_t(0));
            if (positive_scale) {
                esimd_simd<float, kVL> v = load_bf16_tail<kVL>(sp + d, rem);
                // Exact division (v / row_scale) matches float_to_int8_kv bitwise.
                esimd_simd<float, kVL> scaled = v / row_scale;
                // Clamp to [-127, 127] and zero non-finite elements (matches float_to_int8_kv).
                esimd_simd<float, kVL> clamped = esimd::min<float>(esimd::max<float>(scaled, -127.0f), 127.0f);
                esimd_simd<float, kVL> rounded = esimd::rnde<float>(clamped);
                rounded.merge(0.0f, !(esimd::abs(v) < 3.402823466e38f));
                qv = esimd_simd<int8_t, kVL>(rounded);
            }
            if (rem >= kVL && ((reinterpret_cast<uintptr_t>(dp + d) & 3u) == 0)) {
                esimd::block_store<int8_t, kVL>(dp + d, qv);
            } else {
                const int cnt = (rem < kVL) ? rem : kVL;
                for (int i = 0; i < cnt; ++i) dp[d + i] = qv[i];
            }
        }
    }
};

// =========================================================================
// 6. Multi-Row Argmax & Greedy Stats (2-Pass ESIMD, Zero-Spill)
// =========================================================================
struct EsimdArgmaxRowsPass1Kernel {
    static constexpr int kGroups = 64;
    const bf16* logits;
    float* partial_vals;
    int32_t* partial_ids;
    int rows;
    int vocab_size;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kVL = 32;
        const int gid = static_cast<int>(it.get_global_id(0));
        const int row = gid / kGroups;
        const int grp = gid % kGroups;
        if (row >= rows) return;

        const bf16* row_ptr = logits + static_cast<size_t>(row) * vocab_size;
        esimd_simd<float, kVL> best_v(-std::numeric_limits<float>::infinity());
        esimd_simd<int32_t, kVL> best_i(std::numeric_limits<int32_t>::max());
        const esimd_simd<int32_t, kVL> lane_offsets(0, 1);

        for (int base = grp * kVL; base < vocab_size; base += kGroups * kVL) {
            const int rem = vocab_size - base;
            esimd_simd<bf16, kVL> raw = load_bf16_tail<kVL>(row_ptr + base, rem);
            esimd_simd<uint16_t, kVL> bits = raw.template bit_cast_view<uint16_t>();
            esimd_simd<float, kVL> vals = raw;
            esimd_simd<int32_t, kVL> ids = lane_offsets + base;
            // Ignore NaNs ((bits & 0x7fff) > 0x7f80) and out-of-bounds tail lanes.
            auto valid = ((bits & uint16_t(0x7fffu)) <= uint16_t(0x7f80u)) & (lane_offsets < rem);
            auto better = valid & ((vals > best_v) | ((vals == best_v) & (ids < best_i)));
            best_v.merge(vals, better);
            best_i.merge(ids, better);
        }

        float b_val = -std::numeric_limits<float>::infinity();
        int32_t b_id = std::numeric_limits<int32_t>::max();
        for (int i = 0; i < kVL; ++i) {
            const float v = best_v[i];
            const int32_t id = best_i[i];
            if (id != std::numeric_limits<int32_t>::max() &&
                (v > b_val || (v == b_val && id < b_id))) {
                b_val = v;
                b_id = id;
            }
        }
        partial_vals[gid] = b_val;
        partial_ids[gid] = b_id;
    }
};

struct EsimdArgmaxRowsPass2Kernel {
    static constexpr int kGroups = 64;
    const float* partial_vals;
    const int32_t* partial_ids;
    int32_t* out_ids;
    int rows;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int row = static_cast<int>(it.get_global_id(0));
        if (row >= rows) return;
        const int off = row * kGroups;
        float b_val = -std::numeric_limits<float>::infinity();
        int32_t b_id = std::numeric_limits<int32_t>::max();
        for (int g = 0; g < kGroups; ++g) {
            const float v = partial_vals[off + g];
            const int32_t id = partial_ids[off + g];
            if (id != std::numeric_limits<int32_t>::max() &&
                (v > b_val || (v == b_val && id < b_id))) {
                b_val = v;
                b_id = id;
            }
        }
        out_ids[row] = (b_id == std::numeric_limits<int32_t>::max()) ? 0 : b_id;
    }
};

struct EsimdGreedyStatsPass1Kernel {
    static constexpr int kGroups = kGreedyStatsGroups;
    const bf16* logits;
    GreedyStatsResult* partials;
    int rows;
    int vocab_size;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kVL = 32;
        const int gid = static_cast<int>(it.get_global_id(0));
        const int row = gid / kGroups;
        const int grp = gid % kGroups;
        if (row >= rows) return;

        const bf16* row_ptr = logits + static_cast<size_t>(row) * vocab_size;
        constexpr float kNegMax = -3.402823466e38f;
        esimd_simd<float, kVL> best_v(kNegMax);
        esimd_simd<float, kVL> sec_v(kNegMax);
        esimd_simd<int32_t, kVL> best_i(std::numeric_limits<int32_t>::max());
        esimd_simd<uint32_t, kVL> bad_mask(0u);
        const esimd_simd<int32_t, kVL> lane_offsets(0, 1);

        for (int base = grp * kVL; base < vocab_size; base += kGroups * kVL) {
            const int rem = vocab_size - base;
            esimd_simd<bf16, kVL> raw = load_bf16_tail<kVL>(row_ptr + base, rem);
            esimd_simd<uint16_t, kVL> bits = raw.template bit_cast_view<uint16_t>();
            esimd_simd<float, kVL> vals = raw;
            esimd_simd<int32_t, kVL> ids = lane_offsets + base;

            auto in_bounds = (lane_offsets < rem);
            auto invalid = in_bounds & ((bits & uint16_t(0x7f80u)) == uint16_t(0x7f80u));
            bad_mask.merge(uint32_t(1u), invalid);
            auto valid = in_bounds & ((bits & uint16_t(0x7f80u)) != uint16_t(0x7f80u));

            auto is_new_best = valid & ((vals > best_v) | ((vals == best_v) & (ids < best_i)));
            auto is_new_sec = valid & (!is_new_best) & (vals > sec_v);
            sec_v.merge(best_v, is_new_best);
            best_v.merge(vals, is_new_best);
            best_i.merge(ids, is_new_best);
            sec_v.merge(vals, is_new_sec);
        }

        float b_val = kNegMax;
        float s_val = kNegMax;
        int32_t b_id = std::numeric_limits<int32_t>::max();
        uint32_t any_bad = (esimd::hmax<uint32_t>(bad_mask) != 0u) ? 1u : 0u;
        for (int i = 0; i < kVL; ++i) {
            const float ov = best_v[i];
            const float os = sec_v[i];
            const int32_t oi = best_i[i];
            if (oi != std::numeric_limits<int32_t>::max()) {
                if (ov > b_val || (ov == b_val && oi < b_id)) {
                    s_val = (b_val > os) ? b_val : os;
                    b_val = ov;
                    b_id = oi;
                } else if (ov > s_val) {
                    s_val = ov;
                }
            }
        }
        partials[gid] = GreedyStatsResult{
            b_val, b_id, any_bad, sycl::bit_cast<uint32_t>(s_val)};
    }
};

struct EsimdGreedyStatsPass2Kernel {
    static constexpr int kGroups = kGreedyStatsGroups;
    const GreedyStatsResult* partials;
    GreedyStatsResult* result;
    int rows;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int row = static_cast<int>(it.get_global_id(0));
        if (row >= rows) return;
        const int off = row * kGroups;
        constexpr float kNegMax = -3.402823466e38f;
        float b_val = kNegMax;
        float s_val = kNegMax;
        int32_t b_id = std::numeric_limits<int32_t>::max();
        uint32_t bad = 0u;
        for (int g = 0; g < kGroups; ++g) {
            const GreedyStatsResult p = partials[off + g];
            bad |= p.nonfinite;
            const float ov = p.value;
            const float os = sycl::bit_cast<float>(p.margin_bits);
            const int32_t oi = p.index;
            if (oi != std::numeric_limits<int32_t>::max()) {
                if (ov > b_val || (ov == b_val && oi < b_id)) {
                    s_val = (b_val > os) ? b_val : os;
                    b_val = ov;
                    b_id = oi;
                } else if (ov > s_val) {
                    s_val = ov;
                }
            }
        }
        const float margin = (s_val > -1.0e30f) ? (b_val - s_val) : 100.0f;
        result[row] = GreedyStatsResult{
            b_val, b_id, bad, sycl::bit_cast<uint32_t>(margin)};
    }
};

// =========================================================================
// 7. Vectorized NF4 -> BF16 Dequantization (Row-Slice, Optional Transpose)
// =========================================================================
template <bool Bf16Absmax, bool TransposeOut, bool CustomQmap>
struct EsimdDequantNf4Bf16Kernel {
    const uint8_t* packed_w;
    const void* absmax;
    const float* quant_map;
    bf16* out_bf16;
    int row_offset;
    int num_rows;
    int in_features;
    int blocksize;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        // Each thread decodes 16 packed bytes (= 32 weights) for 1 output row.
        constexpr int kBytes = 16;
        constexpr int kElems = kBytes * 2; // 32
        const int r = static_cast<int>(it.get_global_id(0));
        const int b0 = static_cast<int>(it.get_global_id(1)) * kBytes;
        const int half_k = in_features / 2;
        if (r >= num_rows || b0 >= half_k) return;

        const int global_row = row_offset + r;
        const uint8_t* w_row = packed_w + static_cast<size_t>(global_row) * half_k + b0;
        const int rem_bytes = (half_k - b0) < kBytes ? (half_k - b0) : kBytes;

        esimd_simd<float, 16> lut;
        if constexpr (CustomQmap) {
            lut = esimd::block_load<float, 16>(quant_map);
        } else {
            for (int i = 0; i < 16; ++i) lut[i] = kNf4StandardLut[i];
        }

        esimd_simd<uint8_t, kBytes> raw(0);
        if (rem_bytes == kBytes && ((reinterpret_cast<uintptr_t>(w_row) & 3u) == 0)) {
            raw = esimd::block_load<uint8_t, kBytes>(w_row);
        } else {
            for (int i = 0; i < rem_bytes; ++i) raw[i] = w_row[i];
        }

        esimd_simd<uint32_t, kBytes> hi_idx = esimd_simd<uint32_t, kBytes>(raw >> uint8_t(4));
        esimd_simd<uint32_t, kBytes> lo_idx = esimd_simd<uint32_t, kBytes>(raw & uint8_t(0x0Fu));

        // Load scales using flat bitsandbytes indexing (flat / blocksize), which also handles
        // non-divisible shapes such as K=4304, blocksize=64.
        const int k0 = b0 * 2;
        const int64_t flat0 = static_cast<int64_t>(global_row) * in_features + k0;
        esimd_simd<float, kBytes> sc_hi(0.0f);
        esimd_simd<float, kBytes> sc_lo(0.0f);
        if (blocksize >= kElems && (flat0 % blocksize) == 0) {
            float sc = 0.0f;
            const size_t s_off = static_cast<size_t>(flat0 / blocksize);
            if constexpr (Bf16Absmax) {
                sc = static_cast<float>(static_cast<const bf16*>(absmax)[s_off]);
            } else {
                sc = static_cast<const float*>(absmax)[s_off];
            }
            sc_hi = sc;
            sc_lo = sc;
        } else {
            for (int i = 0; i < rem_bytes; ++i) {
                const int64_t f_e = flat0 + 2 * i;
                const size_t blk_e = static_cast<size_t>(f_e / blocksize);
                const size_t blk_o = static_cast<size_t>((f_e + 1) / blocksize);
                if constexpr (Bf16Absmax) {
                    const auto* sp = static_cast<const bf16*>(absmax);
                    sc_hi[i] = static_cast<float>(sp[blk_e]);
                    sc_lo[i] = static_cast<float>(sp[blk_o]);
                } else {
                    const auto* sp = static_cast<const float*>(absmax);
                    sc_hi[i] = sp[blk_e];
                    sc_lo[i] = sp[blk_o];
                }
            }
        }

        esimd_simd<float, kBytes> v_hi;
        esimd_simd<float, kBytes> v_lo;
        for (int i = 0; i < kBytes; ++i) {
            v_hi[i] = lut[hi_idx[i]] * sc_hi[i];
            v_lo[i] = lut[lo_idx[i]] * sc_lo[i];
        }

        if constexpr (!TransposeOut) {
            esimd_simd<bf16, kElems> out_v;
            out_v.template select<kBytes, 2>(0) = esimd_simd<bf16, kBytes>(v_hi);
            out_v.template select<kBytes, 2>(1) = esimd_simd<bf16, kBytes>(v_lo);
            bf16* dst = out_bf16 + static_cast<size_t>(r) * in_features + k0;
            store_bf16_tail<kElems>(dst, out_v, rem_bytes * 2);
        } else {
            // Transpose write: out[k * num_rows + r]
            esimd_simd<bf16, kBytes> bhi(v_hi);
            esimd_simd<bf16, kBytes> blo(v_lo);
            for (int i = 0; i < rem_bytes; ++i) {
                out_bf16[static_cast<size_t>(k0 + 2 * i) * num_rows + r] = bhi[i];
                out_bf16[static_cast<size_t>(k0 + 2 * i + 1) * num_rows + r] = blo[i];
            }
        }
    }
};

// Coalesced 8x8 tile-transposing NF4->BF16 dequant kernel for TransposeOut=true
// when num_rows % 8 == 0, in_features % 8 == 0, and blocksize >= 8 (8x8 register transpose -> coalesced block_store<bf16, 8>).
template <bool Bf16Absmax, bool CustomQmap>
struct EsimdDequantNf4Bf16Transpose8x8Kernel {
    const uint8_t* packed_w;
    const void* absmax;
    const float* quant_map;
    bf16* out_bf16;
    int row_offset;
    int num_rows;
    int in_features;
    int blocksize;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int r0 = static_cast<int>(it.get_global_id(0)) * 8;
        const int k0 = static_cast<int>(it.get_global_id(1)) * 8;
        if (r0 + 8 > num_rows || k0 + 8 > in_features) return;

        const int half_k = in_features / 2;
        const int b0 = k0 / 2;
        const int num_blocks = in_features / blocksize;
        const int blk = k0 / blocksize;

        esimd_simd<float, 16> lut;
        if constexpr (CustomQmap) {
            lut = esimd::block_load<float, 16>(quant_map);
        } else {
            for (int i = 0; i < 16; ++i) lut[i] = kNf4StandardLut[i];
        }

        // 8 output rows (k = k0..k0+7), each holds 8 values across r = r0..r0+7
        esimd_simd<bf16, 8> out_k0, out_k1, out_k2, out_k3, out_k4, out_k5, out_k6, out_k7;

        for (int dr = 0; dr < 8; ++dr) {
            const int gr = row_offset + r0 + dr;
            const uint8_t* wp = packed_w + static_cast<size_t>(gr) * half_k + b0;
            const uint8_t b_0 = wp[0];
            const uint8_t b_1 = wp[1];
            const uint8_t b_2 = wp[2];
            const uint8_t b_3 = wp[3];
            float sc = 0.0f;
            const size_t s_off = static_cast<size_t>(gr) * num_blocks + blk;
            if constexpr (Bf16Absmax) {
                sc = static_cast<float>(static_cast<const bf16*>(absmax)[s_off]);
            } else {
                sc = static_cast<const float*>(absmax)[s_off];
            }
            out_k0[dr] = bf16(lut[b_0 >> 4] * sc);
            out_k1[dr] = bf16(lut[b_0 & 0x0Fu] * sc);
            out_k2[dr] = bf16(lut[b_1 >> 4] * sc);
            out_k3[dr] = bf16(lut[b_1 & 0x0Fu] * sc);
            out_k4[dr] = bf16(lut[b_2 >> 4] * sc);
            out_k5[dr] = bf16(lut[b_2 & 0x0Fu] * sc);
            out_k6[dr] = bf16(lut[b_3 >> 4] * sc);
            out_k7[dr] = bf16(lut[b_3 & 0x0Fu] * sc);
        }

        const size_t nr = static_cast<size_t>(num_rows);
        esimd::block_store<bf16, 8>(out_bf16 + static_cast<size_t>(k0 + 0) * nr + r0, out_k0);
        esimd::block_store<bf16, 8>(out_bf16 + static_cast<size_t>(k0 + 1) * nr + r0, out_k1);
        esimd::block_store<bf16, 8>(out_bf16 + static_cast<size_t>(k0 + 2) * nr + r0, out_k2);
        esimd::block_store<bf16, 8>(out_bf16 + static_cast<size_t>(k0 + 3) * nr + r0, out_k3);
        esimd::block_store<bf16, 8>(out_bf16 + static_cast<size_t>(k0 + 4) * nr + r0, out_k4);
        esimd::block_store<bf16, 8>(out_bf16 + static_cast<size_t>(k0 + 5) * nr + r0, out_k5);
        esimd::block_store<bf16, 8>(out_bf16 + static_cast<size_t>(k0 + 6) * nr + r0, out_k6);
        esimd::block_store<bf16, 8>(out_bf16 + static_cast<size_t>(k0 + 7) * nr + r0, out_k7);
    }
};

// =========================================================================
// 8. Block-64 Symmetric BF16 -> INT8 + F32 Scale Quantization (exact RTE)
// =========================================================================
struct EsimdQuantizeQ8_64Bf16Kernel {
    const uint16_t* input_bits;
    int8_t* q8_out;
    float* scales_out;
    size_t num_blocks;
    const int* selected;
    int blocks_per_rank;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t block = it.get_global_linear_id();
        if (block >= num_blocks) return;
        if (selected != nullptr && blocks_per_rank > 0) {
            const int rank = static_cast<int>(block / static_cast<size_t>(blocks_per_rank));
            if (selected[rank] < 0) return;
        }
        const size_t base = block * 64u;
        esimd_simd<uint16_t, 32> b0 = esimd::block_load<uint16_t, 32>(input_bits + base);
        esimd_simd<uint16_t, 32> b1 = esimd::block_load<uint16_t, 32>(input_bits + base + 32u);
        b0.merge(uint16_t(0), (b0 & uint16_t(0x7f80u)) == uint16_t(0x7f80u));
        b1.merge(uint16_t(0), (b1 & uint16_t(0x7f80u)) == uint16_t(0x7f80u));

        esimd_simd<float, 32> v0 = esimd::convert<float>(b0.template bit_cast_view<bf16>().read());
        esimd_simd<float, 32> v1 = esimd::convert<float>(b1.template bit_cast_view<bf16>().read());
        esimd_simd<float, 32> amax = esimd::max<float>(esimd::abs(v0), esimd::abs(v1));
        const float maximum = esimd::hmax<float>(amax);
        scales_out[block] = maximum / 127.0f;

        esimd_simd<int8_t, 32> q0(int8_t(0));
        esimd_simd<int8_t, 32> q1(int8_t(0));
        if (maximum > 0.0f) {
            auto quant32 = [&](esimd_simd<float, 32> v) SYCL_ESIMD_FUNCTION {
                esimd_simd<float, 32> ratio;
                if (maximum > 0x1p120f) {
                    ratio = esimd::div_ieee(v * (127.0f / 256.0f),
                                            esimd_simd<float, 32>(maximum / 256.0f));
                } else {
                    ratio = esimd::div_ieee(v * 127.0f, esimd_simd<float, 32>(maximum));
                }
                ratio = esimd::max<float>(esimd::min<float>(ratio, 127.0f), -127.0f);
                esimd_simd<float, 32> rnd = esimd::rnde<float>(ratio);
                return esimd::convert<int8_t>(esimd::convert<int32_t>(rnd));
            };
            q0 = quant32(v0);
            q1 = quant32(v1);
        }
        esimd::block_store<int8_t, 32>(q8_out + base, q0);
        esimd::block_store<int8_t, 32>(q8_out + base + 32u, q1);
    }
};

// =========================================================================
// 9. F32 Gate+Up -> BF16 or F16 SwiGLU
// =========================================================================
template <typename OutT>
struct EsimdFusedGateUpSwigluF32To16Kernel {
    const float* gate_up_f32;
    OutT* out;
    int rows;
    int intermediate;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(it.get_global_id(0));
        const int c0 = static_cast<int>(it.get_global_id(1)) * 32;
        if (r >= rows || c0 >= intermediate) return;
        const int rem = (intermediate - c0) < 32 ? (intermediate - c0) : 32;
        const size_t src_base = static_cast<size_t>(r) * (2 * static_cast<size_t>(intermediate));
        const float* gp = gate_up_f32 + src_base + c0;
        const float* up = gate_up_f32 + src_base + intermediate + c0;
        OutT* dst = out + static_cast<size_t>(r) * intermediate + c0;
        if (rem == 32 && ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0)) {
            esimd_simd<float, 32> g = esimd::block_load<float, 32>(gp);
            esimd_simd<float, 32> u = esimd::block_load<float, 32>(up);
            esimd_simd<float, 32> silu = g / (1.0f + esimd::exp(-g));
            esimd::block_store<OutT, 32>(dst, esimd::convert<OutT>(silu * u));
        } else {
            for (int i = 0; i < rem; ++i) {
                const float g = gp[i];
                const float silu = g / (1.0f + esimd::exp(-g));
                dst[i] = OutT(silu * up[i]);
            }
        }
    }
};

// =========================================================================
// 10. 2-Pass Zero-Atomic GRF-Resident 4-bit Radix Top-K / Top-P Sampling
// =========================================================================
constexpr int kSampleTopKGroups = 128;
constexpr int kSampleTopKMaxK = 64;
constexpr size_t kSampleWgCntOff   = 0;                       // 128 * 4 = 512 B
constexpr size_t kSampleWgIdsOff   = 512;                     // 128 * 64 * 4 = 32768 B
constexpr size_t kSampleWgKeysOff  = 33280;                   // 128 * 64 * 4 = 32768 B
constexpr size_t kSampleRowScratch = 66048;                   // 256B-aligned per row

SYCL_ESIMD_FUNCTION inline uint16_t bf16_raw_to_ord16_scalar(uint16_t raw, bool& valid) {
    valid = (raw & 0x7FFFu) < 0x7F80u;
    uint16_t bits = (raw == 0x8000u) ? 0x0000u : raw;
    return (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits ^ 0x8000u);
}

SYCL_ESIMD_FUNCTION inline void bf16_raw_to_ord16_v32(
    esimd_simd<uint16_t, 32> raw,
    esimd_simd<uint16_t, 32>& ord_out,
    esimd::simd_mask<32>& valid_out) {
    valid_out = (raw & uint16_t(0x7FFFu)) < uint16_t(0x7F80u);
    raw.merge(uint16_t(0u), raw == uint16_t(0x8000u));
    ord_out = esimd::merge(
        esimd_simd<uint16_t, 32>(~raw),
        esimd_simd<uint16_t, 32>(raw ^ uint16_t(0x8000u)),
        (raw & uint16_t(0x8000u)) != uint16_t(0u));
}

// Pass 1: 128 WGs x 32 threads = 4096 threads/row.
// For vocab_size <= 262144 (covers Qwen/Llama/Gemma), each thread loads its <=64 BF16
// logits ONCE into 2 GRFs and runs 4-round 4-bit zero-atomic cbit(pack_mask) radix selection.
struct EsimdSampleTopKLocalKernel {
    static constexpr int kWg = 32;
    static constexpr int kBinSlmOff = 0;     // 32 * 16 * 4 = 2048 B
    static constexpr int kMetaOff   = 2048;  // 16 * 4      = 64 B
    static constexpr int kCntGtOff  = 2112;  // 32 * 4      = 128 B
    static constexpr int kOffGtOff  = 2240;  // 32 * 4      = 128 B
    static constexpr int kCntEqOff  = 2368;  // 32 * 4      = 128 B
    static constexpr int kOffEqOff  = 2496;  // 32 * 4      = 128 B
    static constexpr int kSlmBytes  = 2624;

    const uint16_t* logits_u16;
    uint8_t* scratch;
    int vocab_size;
    int top_k;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int g = static_cast<int>(it.get_group(0));
        const int row = g / kSampleTopKGroups;
        const int wg = g % kSampleTopKGroups;
        const int tid = static_cast<int>(it.get_local_linear_id());

        uint8_t* rbuf = scratch + static_cast<size_t>(row) * kSampleRowScratch;
        uint32_t* g_wg_cnt = reinterpret_cast<uint32_t*>(rbuf + kSampleWgCntOff);
        int32_t* g_wg_ids = reinterpret_cast<int32_t*>(rbuf + kSampleWgIdsOff) + wg * kSampleTopKMaxK;
        uint32_t* g_wg_keys = reinterpret_cast<uint32_t*>(rbuf + kSampleWgKeysOff) + wg * kSampleTopKMaxK;

        // 64B-aligned chunking: every thread starts on a 32-element (64B) boundary.
        const int wg_chunk = (((vocab_size + kSampleTopKGroups - 1) / kSampleTopKGroups) + 31) & ~31;
        const int g_start = wg * wg_chunk;
        const int g_end = std::min(vocab_size, g_start + wg_chunk);
        if (g_start >= g_end) {
            if (tid == 0) g_wg_cnt[wg] = 0u;
            return;
        }

        const int wg_len = g_end - g_start;
        const int t_chunk = (((wg_len + kWg - 1) / kWg) + 31) & ~31;
        const int t_start = g_start + tid * t_chunk;
        const int t_end = std::min(g_end, t_start + t_chunk);
        const uint16_t* row_u16 = logits_u16 + static_cast<size_t>(row) * vocab_size;
        const bool row_aligned4 = ((reinterpret_cast<uintptr_t>(row_u16) & 3u) == 0);

        const bool grf_fast = (t_chunk <= 64);

        // Fast GRF-resident path (vocab_size <= 262144): single global read per element.
        esimd_simd<uint16_t, 32> ord0(0u), ord1(0u);
        uint32_t val_m0 = 0u, val_m1 = 0u;
        if (grf_fast) {
            auto load_half = [&](int base, esimd_simd<uint16_t, 32>& ord_o, uint32_t& vm_o) SYCL_ESIMD_FUNCTION {
                if (base >= t_end) {
                    vm_o = 0u;
                    return;
                }
                esimd_simd<uint16_t, 32> raw(uint16_t(0x7FC0u)); // NaN padding
                if (base + 32 <= t_end && row_aligned4) {
                    raw = esimd::block_load<uint16_t, 32>(row_u16 + base);
                } else {
                    const int rem = std::min(32, t_end - base);
                    for (int i = 0; i < rem; ++i) raw[i] = row_u16[base + i];
                }
                esimd::simd_mask<32> vm;
                bf16_raw_to_ord16_v32(raw, ord_o, vm);
                vm_o = esimd::pack_mask(vm);
            };
            load_half(t_start, ord0, val_m0);
            load_half(t_start + 32, ord1, val_m1);
        }

        uint32_t prefix = 0u;
        uint32_t pmask = 0u;
        uint32_t rem_k = static_cast<uint32_t>(top_k);
        bool all_valid_mode = false;

        uint32_t act_m0 = val_m0;
        uint32_t act_m1 = val_m1;

        for (int round = 0; round < 4; ++round) {
            const uint16_t shift = static_cast<uint16_t>(12 - round * 4);
            esimd_simd<uint32_t, 16> my_bins(0u);

            if (grf_fast) {
                if (act_m0 != 0u) {
                    esimd_simd<uint16_t, 32> nib0 = (ord0 >> shift) & uint16_t(0xFu);
                    esimd_simd<uint32_t, 16> bmasks0;
#pragma unroll
                    for (int b = 0; b < 16; ++b) {
                        bmasks0[b] = esimd::pack_mask(nib0 == uint16_t(b)) & act_m0;
                    }
                    my_bins += esimd::cbit(bmasks0);
                }
                if (act_m1 != 0u) {
                    esimd_simd<uint16_t, 32> nib1 = (ord1 >> shift) & uint16_t(0xFu);
                    esimd_simd<uint32_t, 16> bmasks1;
#pragma unroll
                    for (int b = 0; b < 16; ++b) {
                        bmasks1[b] = esimd::pack_mask(nib1 == uint16_t(b)) & act_m1;
                    }
                    my_bins += esimd::cbit(bmasks1);
                }
            } else {
                const uint16_t p16 = static_cast<uint16_t>(prefix);
                const uint16_t m16 = static_cast<uint16_t>(pmask);
                for (int idx = t_start; idx < t_end; idx += 32) {
                    esimd_simd<uint16_t, 32> raw(uint16_t(0x7FC0u));
                    if (idx + 32 <= t_end && row_aligned4) {
                        raw = esimd::block_load<uint16_t, 32>(row_u16 + idx);
                    } else {
                        const int rem = std::min(32, t_end - idx);
                        for (int i = 0; i < rem; ++i) raw[i] = row_u16[idx + i];
                    }
                    esimd_simd<uint16_t, 32> o32;
                    esimd::simd_mask<32> vm;
                    bf16_raw_to_ord16_v32(raw, o32, vm);
                    uint32_t am = esimd::pack_mask(vm & ((o32 & m16) == p16));
                    if (am != 0u) {
                        esimd_simd<uint16_t, 32> nib = (o32 >> shift) & uint16_t(0xFu);
                        esimd_simd<uint32_t, 16> bmasks;
#pragma unroll
                        for (int b = 0; b < 16; ++b) {
                            bmasks[b] = esimd::pack_mask(nib == uint16_t(b)) & am;
                        }
                        my_bins += esimd::cbit(bmasks);
                    }
                }
            }

            esimd::slm_block_store<uint32_t, 16>(static_cast<uint32_t>(kBinSlmOff + tid * 64), my_bins);
            esimd::barrier();

            // Threads 0..15 each reduce 1 of the 16 bins across all 32 threads (zero atomics).
            if (tid < 16) {
                uint32_t sum = 0u;
                for (int t = 0; t < kWg; ++t) {
                    sum += esimd::slm_scalar_load<uint32_t>(static_cast<uint32_t>(kBinSlmOff + (t * 16 + tid) * 4));
                }
                esimd::slm_scalar_store<uint32_t>(static_cast<uint32_t>(kMetaOff + tid * 4), sum);
            }
            esimd::barrier();

            esimd_simd<uint32_t, 16> wg_bins = esimd::slm_block_load<uint32_t, 16>(kMetaOff);
            uint32_t acc = 0u;
            uint32_t chosen = 0u;
            bool found = false;
            for (int b = 15; b >= 0; --b) {
                const uint32_t c = wg_bins[b];
                if (!found && acc + c >= rem_k) {
                    chosen = static_cast<uint32_t>(b);
                    rem_k -= acc;
                    found = true;
                }
                acc += c;
            }
            if (round == 0) {
                if (acc == 0u) {
                    if (tid == 0) g_wg_cnt[wg] = 0u;
                    return;
                }
                if (!found) {
                    all_valid_mode = true;
                    break;
                }
            }
            prefix |= (chosen << shift);
            pmask |= (0xFu << shift);
            if (grf_fast) {
                if (act_m0 != 0u) {
                    act_m0 &= esimd::pack_mask(((ord0 >> shift) & uint16_t(0xFu)) == static_cast<uint16_t>(chosen));
                }
                if (act_m1 != 0u) {
                    act_m1 &= esimd::pack_mask(((ord1 >> shift) & uint16_t(0xFu)) == static_cast<uint16_t>(chosen));
                }
            }
            esimd::barrier();
        }

        const uint16_t th16 = static_cast<uint16_t>(prefix);
        uint32_t my_gt = 0u, my_eq = 0u;
        uint32_t gt_m0 = 0u, gt_m1 = 0u, eq_m0 = 0u, eq_m1 = 0u;

        if (grf_fast) {
            if (all_valid_mode) {
                gt_m0 = val_m0;
                gt_m1 = val_m1;
                eq_m0 = 0u;
                eq_m1 = 0u;
            } else {
                gt_m0 = val_m0 & esimd::pack_mask(ord0 > th16);
                gt_m1 = val_m1 & esimd::pack_mask(ord1 > th16);
                eq_m0 = act_m0;
                eq_m1 = act_m1;
            }
            my_gt = esimd::cbit(gt_m0) + esimd::cbit(gt_m1);
            my_eq = esimd::cbit(eq_m0) + esimd::cbit(eq_m1);
        } else {
            for (int idx = t_start; idx < t_end; ++idx) {
                bool ok = false;
                const uint16_t o = bf16_raw_to_ord16_scalar(row_u16[idx], ok);
                if (!ok) continue;
                if (all_valid_mode || o > th16) ++my_gt;
                else if (o == th16) ++my_eq;
            }
        }

        esimd::slm_scalar_store<uint32_t>(static_cast<uint32_t>(kCntGtOff + tid * 4), my_gt);
        esimd::slm_scalar_store<uint32_t>(static_cast<uint32_t>(kCntEqOff + tid * 4), my_eq);
        esimd::barrier();

        if (tid == 0) {
            uint32_t p_gt = 0u, p_eq = 0u;
            for (int t = 0; t < kWg; ++t) {
                const uint32_t cg = esimd::slm_scalar_load<uint32_t>(static_cast<uint32_t>(kCntGtOff + t * 4));
                const uint32_t ce = esimd::slm_scalar_load<uint32_t>(static_cast<uint32_t>(kCntEqOff + t * 4));
                esimd::slm_scalar_store<uint32_t>(static_cast<uint32_t>(kOffGtOff + t * 4), p_gt);
                esimd::slm_scalar_store<uint32_t>(static_cast<uint32_t>(kOffEqOff + t * 4), p_eq);
                p_gt += cg;
                p_eq += ce;
            }
            const uint32_t tot_gt = std::min(p_gt, static_cast<uint32_t>(top_k));
            const uint32_t take_eq = all_valid_mode ? 0u : std::min(p_eq, rem_k);
            esimd::slm_scalar_store<uint32_t>(kMetaOff + 0u, tot_gt);
            g_wg_cnt[wg] = std::min(tot_gt + take_eq, static_cast<uint32_t>(top_k));
        }
        esimd::barrier();

        const uint32_t tot_gt = esimd::slm_scalar_load<uint32_t>(kMetaOff + 0u);
        const uint32_t my_gt_off = esimd::slm_scalar_load<uint32_t>(static_cast<uint32_t>(kOffGtOff + tid * 4));
        const uint32_t my_eq_off = esimd::slm_scalar_load<uint32_t>(static_cast<uint32_t>(kOffEqOff + tid * 4));

        if (grf_fast) {
            uint32_t w_gt = my_gt_off;
            if (gt_m0 != 0u) {
                for (int l = 0; l < 32; ++l) {
                    if ((gt_m0 & (1u << l)) != 0u && w_gt < static_cast<uint32_t>(top_k)) {
                        g_wg_ids[w_gt] = t_start + l;
                        g_wg_keys[w_gt] = static_cast<uint32_t>(ord0[l]);
                        ++w_gt;
                    }
                }
            }
            if (gt_m1 != 0u) {
                for (int l = 0; l < 32; ++l) {
                    if ((gt_m1 & (1u << l)) != 0u && w_gt < static_cast<uint32_t>(top_k)) {
                        g_wg_ids[w_gt] = t_start + 32 + l;
                        g_wg_keys[w_gt] = static_cast<uint32_t>(ord1[l]);
                        ++w_gt;
                    }
                }
            }
            if (!all_valid_mode && my_eq > 0u && my_eq_off < rem_k) {
                uint32_t w_eq = my_eq_off;
                if (eq_m0 != 0u) {
                    for (int l = 0; l < 32 && w_eq < rem_k; ++l) {
                        if ((eq_m0 & (1u << l)) != 0u) {
                            const uint32_t dst_i = tot_gt + w_eq;
                            if (dst_i < static_cast<uint32_t>(top_k)) {
                                g_wg_ids[dst_i] = t_start + l;
                                g_wg_keys[dst_i] = static_cast<uint32_t>(th16);
                            }
                            ++w_eq;
                        }
                    }
                }
                if (eq_m1 != 0u) {
                    for (int l = 0; l < 32 && w_eq < rem_k; ++l) {
                        if ((eq_m1 & (1u << l)) != 0u) {
                            const uint32_t dst_i = tot_gt + w_eq;
                            if (dst_i < static_cast<uint32_t>(top_k)) {
                                g_wg_ids[dst_i] = t_start + 32 + l;
                                g_wg_keys[dst_i] = static_cast<uint32_t>(th16);
                            }
                            ++w_eq;
                        }
                    }
                }
            }
        } else {
            uint32_t w_gt = my_gt_off;
            uint32_t w_eq = my_eq_off;
            for (int idx = t_start; idx < t_end; ++idx) {
                bool ok = false;
                const uint16_t o = bf16_raw_to_ord16_scalar(row_u16[idx], ok);
                if (!ok) continue;
                if (all_valid_mode || o > th16) {
                    if (w_gt < static_cast<uint32_t>(top_k)) {
                        g_wg_ids[w_gt] = idx;
                        g_wg_keys[w_gt] = static_cast<uint32_t>(o);
                        ++w_gt;
                    }
                } else if (o == th16 && w_eq < rem_k) {
                    const uint32_t dst_i = tot_gt + w_eq;
                    if (dst_i < static_cast<uint32_t>(top_k)) {
                        g_wg_ids[dst_i] = idx;
                        g_wg_keys[dst_i] = static_cast<uint32_t>(th16);
                    }
                    ++w_eq;
                }
            }
        }
    }
};

struct SampleRandomU4 {
    float u[4];
};

// Pass 2: 1 WG (64 threads) per row merges candidates from 128 WGs via zero-atomic 4-bit SLM radix,
// sorts exact top_k, runs Softmax + Top-P + sampling and writes optional top-k probabilities.
struct EsimdSampleTopKMergeKernel {
    static constexpr int kWg = 64;
    static constexpr int kBinSlmOff = 0;     // 64 * 16 * 4 = 4096 B
    static constexpr int kMetaOff   = 4096;  // 16 * 4      = 64 B
    static constexpr int kCntGtOff  = 4160;  // 64 * 4      = 256 B
    static constexpr int kOffGtOff  = 4416;  // 64 * 4      = 256 B
    static constexpr int kCntEqOff  = 4672;  // 64 * 4      = 256 B
    static constexpr int kOffEqOff  = 4928;  // 64 * 4      = 256 B
    static constexpr int kCandIdsOff = 5184; // 64 * 4      = 256 B
    static constexpr int kLogitsOff = 5440;  // 64 * 4      = 256 B
    static constexpr int kIdsOff    = 5696;  // 64 * 4      = 256 B
    static constexpr int kProbsOff  = 5952;  // 64 * 4      = 256 B
    static constexpr int kSlmBytes  = 6208;

    const bf16* logits;
    uint8_t* scratch;
    int32_t* d_result;
    int32_t* out_topk_ids;
    float* out_topk_probs;
    int vocab_size;
    float inv_temperature;
    int top_k;
    float top_p;
    SampleRandomU4 rand_u;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int row = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());

        const bf16* row_logits = logits + static_cast<size_t>(row) * vocab_size;
        const uint8_t* rbuf = scratch + static_cast<size_t>(row) * kSampleRowScratch;
        const uint32_t* g_wg_cnt = reinterpret_cast<const uint32_t*>(rbuf + kSampleWgCntOff);
        const int32_t* g_wg_ids = reinterpret_cast<const int32_t*>(rbuf + kSampleWgIdsOff);
        const uint32_t* g_wg_keys = reinterpret_cast<const uint32_t*>(rbuf + kSampleWgKeysOff);

        // Each thread owns 2 contiguous source WGs (strictly ascending token IDs across tid and within each WG's gt/eq).
        const int wg0 = tid * 2;
        const int wg1 = wg0 + 1;
        const uint32_t cnt0 = std::min(g_wg_cnt[wg0], static_cast<uint32_t>(kSampleTopKMaxK));
        const uint32_t cnt1 = std::min(g_wg_cnt[wg1], static_cast<uint32_t>(kSampleTopKMaxK));
        const int32_t* ids0 = g_wg_ids + wg0 * kSampleTopKMaxK;
        const uint32_t* keys0 = g_wg_keys + wg0 * kSampleTopKMaxK;
        const int32_t* ids1 = g_wg_ids + wg1 * kSampleTopKMaxK;
        const uint32_t* keys1 = g_wg_keys + wg1 * kSampleTopKMaxK;

        uint32_t prefix = 0u;
        uint32_t pmask = 0u;
        uint32_t rem_k = static_cast<uint32_t>(top_k);
        bool all_valid_mode = false;

        for (int round = 0; round < 4; ++round) {
            const uint32_t shift = static_cast<uint32_t>(12 - round * 4);
            esimd_simd<uint32_t, 16> my_bins(0u);
            for (uint32_t i = 0u; i < cnt0; ++i) {
                const uint32_t k = keys0[i];
                if ((k & pmask) == prefix) {
                    const uint32_t b = (k >> shift) & 0xFu;
                    my_bins[b] = my_bins[b] + 1u;
                }
            }
            for (uint32_t i = 0u; i < cnt1; ++i) {
                const uint32_t k = keys1[i];
                if ((k & pmask) == prefix) {
                    const uint32_t b = (k >> shift) & 0xFu;
                    my_bins[b] = my_bins[b] + 1u;
                }
            }
            esimd::slm_block_store<uint32_t, 16>(static_cast<uint32_t>(kBinSlmOff + tid * 64), my_bins);
            esimd::barrier();

            if (tid < 16) {
                uint32_t sum = 0u;
                for (int t = 0; t < kWg; ++t) {
                    sum += esimd::slm_scalar_load<uint32_t>(static_cast<uint32_t>(kBinSlmOff + (t * 16 + tid) * 4));
                }
                esimd::slm_scalar_store<uint32_t>(static_cast<uint32_t>(kMetaOff + tid * 4), sum);
            }
            esimd::barrier();

            esimd_simd<uint32_t, 16> wg_bins = esimd::slm_block_load<uint32_t, 16>(kMetaOff);
            uint32_t acc = 0u;
            uint32_t chosen = 0u;
            bool found = false;
            for (int b = 15; b >= 0; --b) {
                const uint32_t c = wg_bins[b];
                if (!found && acc + c >= rem_k) {
                    chosen = static_cast<uint32_t>(b);
                    rem_k -= acc;
                    found = true;
                }
                acc += c;
            }
            if (round == 0) {
                if (acc == 0u) {
                    if (tid == 0) {
                        // Signal invalid/all-nonfinite logits with -1 instead of token 0.
                        if (d_result) d_result[row] = -1;
                        if (out_topk_ids && out_topk_probs) {
                            int32_t* o_ids = out_topk_ids + static_cast<size_t>(row) * top_k;
                            float* o_probs = out_topk_probs + static_cast<size_t>(row) * top_k;
                            for (int i = 0; i < top_k; ++i) {
                                o_ids[i] = -1;
                                o_probs[i] = 0.0f;
                            }
                        }
                    }
                    return;
                }
                if (!found) {
                    all_valid_mode = true;
                    break;
                }
            }
            prefix |= (chosen << shift);
            pmask |= (0xFu << shift);
            esimd::barrier();
        }

        const uint32_t th16 = prefix;
        uint32_t my_gt = 0u, my_eq = 0u;
        for (uint32_t i = 0u; i < cnt0; ++i) {
            const uint32_t k = keys0[i];
            if (all_valid_mode || k > th16) ++my_gt;
            else if (k == th16) ++my_eq;
        }
        for (uint32_t i = 0u; i < cnt1; ++i) {
            const uint32_t k = keys1[i];
            if (all_valid_mode || k > th16) ++my_gt;
            else if (k == th16) ++my_eq;
        }

        esimd::slm_scalar_store<uint32_t>(static_cast<uint32_t>(kCntGtOff + tid * 4), my_gt);
        esimd::slm_scalar_store<uint32_t>(static_cast<uint32_t>(kCntEqOff + tid * 4), my_eq);
        esimd::barrier();

        if (tid == 0) {
            uint32_t p_gt = 0u, p_eq = 0u;
            for (int t = 0; t < kWg; ++t) {
                const uint32_t cg = esimd::slm_scalar_load<uint32_t>(static_cast<uint32_t>(kCntGtOff + t * 4));
                const uint32_t ce = esimd::slm_scalar_load<uint32_t>(static_cast<uint32_t>(kCntEqOff + t * 4));
                esimd::slm_scalar_store<uint32_t>(static_cast<uint32_t>(kOffGtOff + t * 4), p_gt);
                esimd::slm_scalar_store<uint32_t>(static_cast<uint32_t>(kOffEqOff + t * 4), p_eq);
                p_gt += cg;
                p_eq += ce;
            }
            const uint32_t tot_gt = std::min(p_gt, static_cast<uint32_t>(top_k));
            const uint32_t take_eq = all_valid_mode ? 0u : std::min(p_eq, rem_k);
            esimd::slm_scalar_store<uint32_t>(kMetaOff + 0u, tot_gt);
            esimd::slm_scalar_store<uint32_t>(kMetaOff + 4u, std::min(tot_gt + take_eq, static_cast<uint32_t>(top_k)));
        }
        esimd::barrier();

        const uint32_t tot_gt = esimd::slm_scalar_load<uint32_t>(kMetaOff + 0u);
        uint32_t w_gt = esimd::slm_scalar_load<uint32_t>(static_cast<uint32_t>(kOffGtOff + tid * 4));
        uint32_t w_eq = esimd::slm_scalar_load<uint32_t>(static_cast<uint32_t>(kOffEqOff + tid * 4));

        auto emit_src = [&](uint32_t cnt, const int32_t* ids, const uint32_t* keys) SYCL_ESIMD_FUNCTION {
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t k = keys[i];
                if (all_valid_mode || k > th16) {
                    if (w_gt < static_cast<uint32_t>(top_k)) {
                        esimd::slm_scalar_store<int32_t>(static_cast<uint32_t>(kCandIdsOff + w_gt * 4), ids[i]);
                        ++w_gt;
                    }
                } else if (k == th16 && w_eq < rem_k) {
                    const uint32_t dst_i = tot_gt + w_eq;
                    if (dst_i < static_cast<uint32_t>(top_k)) {
                        esimd::slm_scalar_store<int32_t>(static_cast<uint32_t>(kCandIdsOff + dst_i * 4), ids[i]);
                    }
                    ++w_eq;
                }
            }
        };
        emit_src(cnt0, ids0, keys0);
        emit_src(cnt1, ids1, keys1);
        esimd::barrier();

        if (tid != 0) return;

        const uint32_t total_cands = esimd::slm_scalar_load<uint32_t>(kMetaOff + 4u);
        int count = 0;
        auto insert_sorted = [&](float val, int32_t id) SYCL_ESIMD_FUNCTION {
            int pos = count;
            if (pos < top_k) ++count;
            else --pos;
            while (pos > 0) {
                const float pv = esimd::slm_scalar_load<float>(static_cast<uint32_t>(kLogitsOff + (pos - 1) * 4));
                const int32_t pi = esimd::slm_scalar_load<int32_t>(static_cast<uint32_t>(kIdsOff + (pos - 1) * 4));
                if (val > pv || (val == pv && id < pi)) {
                    esimd::slm_scalar_store<float>(static_cast<uint32_t>(kLogitsOff + pos * 4), pv);
                    esimd::slm_scalar_store<int32_t>(static_cast<uint32_t>(kIdsOff + pos * 4), pi);
                    --pos;
                } else {
                    break;
                }
            }
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(kLogitsOff + pos * 4), val);
            esimd::slm_scalar_store<int32_t>(static_cast<uint32_t>(kIdsOff + pos * 4), id);
        };

        for (uint32_t i = 0u; i < total_cands; ++i) {
            const int32_t id = esimd::slm_scalar_load<int32_t>(static_cast<uint32_t>(kCandIdsOff + i * 4));
            const float v = static_cast<float>(row_logits[id]) * inv_temperature;
            insert_sorted(v, id);
        }

        int32_t result = (count > 0) ? esimd::slm_scalar_load<int32_t>(kIdsOff) : -1;
        if (count > 0) {
            const float max_val = esimd::slm_scalar_load<float>(kLogitsOff);
            float sum = 0.0f;
            for (int i = 0; i < count; ++i) {
                const float v = esimd::slm_scalar_load<float>(static_cast<uint32_t>(kLogitsOff + i * 4));
                const float p = esimd::exp(v - max_val);
                esimd::slm_scalar_store<float>(static_cast<uint32_t>(kProbsOff + i * 4), p);
                sum += p;
            }
            int keep = count;
            if (sum > 0.0f && (sum == sum) && sum < 3.4e38f) {
                const float inv_sum = 1.0f / sum;
                for (int i = 0; i < keep; ++i) {
                    const float p = esimd::slm_scalar_load<float>(static_cast<uint32_t>(kProbsOff + i * 4)) * inv_sum;
                    esimd::slm_scalar_store<float>(static_cast<uint32_t>(kProbsOff + i * 4), p);
                }
                if (top_p < 0.999999f) {
                    float cdf = 0.0f;
                    int clipped = 0;
                    for (int i = 0; i < keep; ++i) {
                        cdf += esimd::slm_scalar_load<float>(static_cast<uint32_t>(kProbsOff + i * 4));
                        clipped = i + 1;
                        if (cdf >= top_p) break;
                    }
                    keep = (clipped > 1) ? clipped : 1;
                    float kept_sum = 0.0f;
                    for (int i = 0; i < keep; ++i) {
                        kept_sum += esimd::slm_scalar_load<float>(static_cast<uint32_t>(kProbsOff + i * 4));
                    }
                    if (kept_sum > 0.0f) {
                        const float inv_ks = 1.0f / kept_sum;
                        for (int i = 0; i < keep; ++i) {
                            const float p = esimd::slm_scalar_load<float>(static_cast<uint32_t>(kProbsOff + i * 4)) * inv_ks;
                            esimd::slm_scalar_store<float>(static_cast<uint32_t>(kProbsOff + i * 4), p);
                        }
                    }
                }
                const float ru = rand_u.u[row];
                float cumsum = 0.0f;
                result = esimd::slm_scalar_load<int32_t>(static_cast<uint32_t>(kIdsOff + (keep - 1) * 4));
                for (int i = 0; i < keep; ++i) {
                    cumsum += esimd::slm_scalar_load<float>(static_cast<uint32_t>(kProbsOff + i * 4));
                    if (ru <= cumsum) {
                        result = esimd::slm_scalar_load<int32_t>(static_cast<uint32_t>(kIdsOff + i * 4));
                        break;
                    }
                }
                if (out_topk_ids && out_topk_probs) {
                    int32_t* o_ids = out_topk_ids + static_cast<size_t>(row) * top_k;
                    float* o_probs = out_topk_probs + static_cast<size_t>(row) * top_k;
                    for (int i = 0; i < top_k; ++i) {
                        if (i < keep) {
                            o_ids[i] = esimd::slm_scalar_load<int32_t>(static_cast<uint32_t>(kIdsOff + i * 4));
                            o_probs[i] = esimd::slm_scalar_load<float>(static_cast<uint32_t>(kProbsOff + i * 4));
                        } else {
                            o_ids[i] = -1;
                            o_probs[i] = 0.0f;
                        }
                    }
                }
            } else if (out_topk_ids && out_topk_probs) {
                int32_t* o_ids = out_topk_ids + static_cast<size_t>(row) * top_k;
                float* o_probs = out_topk_probs + static_cast<size_t>(row) * top_k;
                for (int i = 0; i < top_k; ++i) {
                    o_ids[i] = (i == 0) ? result : -1;
                    o_probs[i] = (i == 0) ? 1.0f : 0.0f;
                }
            }
        } else if (out_topk_ids && out_topk_probs) {
            int32_t* o_ids = out_topk_ids + static_cast<size_t>(row) * top_k;
            float* o_probs = out_topk_probs + static_cast<size_t>(row) * top_k;
            for (int i = 0; i < top_k; ++i) {
                o_ids[i] = -1;
                o_probs[i] = 0.0f;
            }
        }

        if (d_result) {
            d_result[row] = result;
        }
    }
};

} // namespace

// =========================================================================
// Public API Implementations
// =========================================================================

void embedding_lookup_bf16(Context& ctx, const TensorView& table,
                           const int32_t* token_ids, const TensorView& out,
                           int seq_len, int hidden_size) {
    if (seq_len <= 0 || hidden_size <= 0) return;
    if (!table.valid() || !out.valid() || !token_ids ||
        table.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw AurexException("embedding_lookup_bf16: invalid BF16 table/out or null token_ids");
    }
    const size_t chunks = static_cast<size_t>((hidden_size + 31) / 32);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(seq_len), chunks),
                          sycl::range<2>(1, 1)),
        EsimdEmbeddingLookupBf16Kernel{
            table.ptr<bf16>(), token_ids, out.ptr<bf16>(), seq_len, hidden_size});
}

void swiglu_bf16(Context& ctx, const TensorView& gate, const TensorView& up,
                 const TensorView& out) {
    const int64_t n = out.numel();
    if (n <= 0) return;
    if (!gate.valid() || !up.valid() || !out.valid() ||
        gate.dtype != DType::BF16 || up.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw AurexException("swiglu_bf16: requires valid BF16 tensors");
    }
    const size_t threads = static_cast<size_t>((n + 31) / 32);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(threads), sycl::range<1>(1)),
        EsimdGatedMulBf16Kernel<false>{gate.ptr<bf16>(), up.ptr<bf16>(), out.ptr<bf16>(), n});
}

void fused_gate_up_swiglu_bf16(Context& ctx, const TensorView& gate_up,
                               const TensorView& out) {
    if (!gate_up.valid() || !out.valid() ||
        gate_up.dtype != DType::BF16 || out.dtype != DType::BF16 || out.ndim < 2) {
        throw AurexException("fused_gate_up_swiglu_bf16: requires valid 2D BF16 tensors");
    }
    const int rows = static_cast<int>(out.shape[0]);
    const int ff_dim = static_cast<int>(out.shape[1]);
    if (rows <= 0 || ff_dim <= 0) return;
    const size_t chunks = static_cast<size_t>((ff_dim + 31) / 32);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(rows), chunks),
                          sycl::range<2>(1, 1)),
        EsimdFusedGateUpMulBf16Kernel<false>{gate_up.ptr<bf16>(), out.ptr<bf16>(), rows, ff_dim});
}

void gelu_tanh_gate_mul_bf16(Context& ctx, const TensorView& gate,
                             const TensorView& up, const TensorView& out) {
    const int64_t n = out.numel();
    if (n <= 0) return;
    if (!gate.valid() || !up.valid() || !out.valid() ||
        gate.dtype != DType::BF16 || up.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw AurexException("gelu_tanh_gate_mul_bf16: requires valid BF16 tensors");
    }
    const size_t threads = static_cast<size_t>((n + 31) / 32);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(threads), sycl::range<1>(1)),
        EsimdGatedMulBf16Kernel<true>{gate.ptr<bf16>(), up.ptr<bf16>(), out.ptr<bf16>(), n});
}

void gelu_tanh_gate_up_mul_bf16(Context& ctx, const TensorView& gate_up,
                                const TensorView& out) {
    if (!gate_up.valid() || !out.valid() ||
        gate_up.dtype != DType::BF16 || out.dtype != DType::BF16 || out.ndim < 2) {
        throw AurexException("gelu_tanh_gate_up_mul_bf16: requires valid 2D BF16 tensors");
    }
    const int rows = static_cast<int>(out.shape[0]);
    const int inter_dim = static_cast<int>(out.shape[1]);
    if (rows <= 0 || inter_dim <= 0) return;
    const size_t chunks = static_cast<size_t>((inter_dim + 31) / 32);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(rows), chunks),
                          sycl::range<2>(1, 1)),
        EsimdFusedGateUpMulBf16Kernel<true>{gate_up.ptr<bf16>(), out.ptr<bf16>(), rows, inter_dim});
}

void head_rms_norm_bf16(Context& ctx, const TensorView& x,
                        const TensorView& weight, float eps,
                        int total_heads, int head_dim) {
    if (total_heads <= 0 || head_dim <= 0) return;
    if (!x.valid() || !weight.valid() || x.dtype != DType::BF16 ||
        (weight.dtype != DType::BF16 && weight.dtype != DType::F32)) {
        throw AurexException("head_rms_norm_bf16: invalid x or weight dtype");
    }
    const sycl::nd_range<1> ndr(sycl::range<1>(static_cast<size_t>(total_heads)),
                                sycl::range<1>(1));
    if (weight.dtype == DType::F32) {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdHeadRmsNormBf16Kernel<true>{
                     x.ptr<bf16>(), weight.data, eps, total_heads, head_dim});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdHeadRmsNormBf16Kernel<false>{
                     x.ptr<bf16>(), weight.data, eps, total_heads, head_dim});
    }
}

void rms_norm_unweighted_bf16(Context& ctx, const TensorView& x,
                              const TensorView& out, float eps) {
    if (!x.valid() || !out.valid() || x.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        x.ndim < 2) {
        throw AurexException("rms_norm_unweighted_bf16: requires valid 2D BF16 x/out");
    }
    const int rows = static_cast<int>(x.shape[0]);
    const int cols = static_cast<int>(x.shape[1]);
    if (rows <= 0 || cols <= 0) return;
    constexpr int kWG = EsimdRmsNormUnweightedBf16Kernel::kWG;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWG),
                          sycl::range<1>(kWG)),
        EsimdRmsNormUnweightedBf16Kernel{x.ptr<bf16>(), out.ptr<bf16>(), eps, rows, cols});
}

void split_qkv_bf16(Context& ctx, const TensorView& qkv,
                    const TensorView& q, const TensorView& k, const TensorView& v,
                    int seq_len, int q_dim, int kv_dim,
                    const TensorView* bias) {
    if (seq_len <= 0 || q_dim <= 0 || kv_dim <= 0) return;
    const size_t total_chunks = static_cast<size_t>((q_dim + 31) / 32 + 2 * ((kv_dim + 31) / 32));
    const sycl::nd_range<2> ndr(
        sycl::range<2>(static_cast<size_t>(seq_len), total_chunks),
        sycl::range<2>(1, 1));
    if (!bias || !bias->valid()) {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdSplitQkvBf16Kernel<0>{
                     qkv.ptr<bf16>(), nullptr, q.ptr<bf16>(), k.ptr<bf16>(), v.ptr<bf16>(),
                     seq_len, q_dim, kv_dim});
    } else if (bias->dtype == DType::F32) {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdSplitQkvBf16Kernel<2>{
                     qkv.ptr<bf16>(), bias->data, q.ptr<bf16>(), k.ptr<bf16>(), v.ptr<bf16>(),
                     seq_len, q_dim, kv_dim});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdSplitQkvBf16Kernel<1>{
                     qkv.ptr<bf16>(), bias->data, q.ptr<bf16>(), k.ptr<bf16>(), v.ptr<bf16>(),
                     seq_len, q_dim, kv_dim});
    }
}

void split_gate_up_bf16(Context& ctx, const TensorView& gate_up,
                        const TensorView& gate, const TensorView& up,
                        int seq_len, int ff_dim) {
    if (seq_len <= 0 || ff_dim <= 0) return;
    const size_t chunks = static_cast<size_t>((ff_dim + 31) / 32);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(seq_len), chunks),
                          sycl::range<2>(1, 1)),
        EsimdSplitGateUpBf16Kernel{
            gate_up.ptr<bf16>(), gate.ptr<bf16>(), up.ptr<bf16>(), seq_len, ff_dim});
}

void split_q_gate_bf16(Context& ctx, const TensorView& q_gate,
                       const TensorView& q, const TensorView& gate,
                       int seq_len, int num_heads, int head_dim) {
    if (seq_len <= 0 || num_heads <= 0 || head_dim <= 0) return;
    const size_t chunks = static_cast<size_t>((head_dim + 31) / 32);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<2>(
            sycl::range<2>(static_cast<size_t>(seq_len) * num_heads, chunks),
            sycl::range<2>(1, 1)),
        EsimdSplitQGateBf16Kernel{
            q_gate.ptr<bf16>(), q.ptr<bf16>(), gate.ptr<bf16>(),
            seq_len, num_heads, head_dim});
}

void split_qgkv_bf16(Context& ctx, const TensorView& src,
                     const TensorView& q, const TensorView& gate,
                     const TensorView& k, const TensorView& v,
                     int seq_len, int num_heads, int num_kv_heads, int head_dim) {
    if (seq_len <= 0 || num_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0) return;
    const size_t chunks_per_head = static_cast<size_t>((head_dim + 31) / 32);
    const size_t total_chunks = static_cast<size_t>(num_heads + num_kv_heads) * chunks_per_head;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(seq_len), total_chunks),
                          sycl::range<2>(1, 1)),
        EsimdSplitQgkvBf16Kernel{
            src.ptr<bf16>(), q.ptr<bf16>(), gate.ptr<bf16>(),
            k.ptr<bf16>(), v.ptr<bf16>(), seq_len, num_heads, num_kv_heads, head_dim});
}

void copy_to_kv_cache_bf16(Context& ctx, const TensorView& src,
                           const TensorView& cache, int seq_len, int start_pos,
                           int num_heads, int head_dim, int max_seq_len) {
    if (seq_len <= 0 || num_heads <= 0 || head_dim <= 0) return;
    if (!src.valid() || !cache.valid() ||
        src.dtype != DType::BF16 || cache.dtype != DType::BF16 ||
        start_pos < 0 || max_seq_len <= 0 || start_pos + seq_len > max_seq_len) {
        throw AurexException("copy_to_kv_cache_bf16: invalid tensors or sequence bounds");
    }
    const size_t chunks = static_cast<size_t>((head_dim + 31) / 32);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<2>(
            sycl::range<2>(static_cast<size_t>(seq_len) * num_heads, chunks),
            sycl::range<2>(1, 1)),
        EsimdCopyToKvCacheBf16Kernel{
            src.ptr<bf16>(), cache.ptr<bf16>(), seq_len, start_pos,
            num_heads, head_dim, max_seq_len});
}

void copy_to_kv_cache_int8(Context& ctx, const TensorView& src,
                           const TensorView& cache_i8, float* scale_f32,
                           int seq_len, int start_pos, int num_heads,
                           int head_dim, int max_seq_len) {
    if (seq_len <= 0 || num_heads <= 0 || head_dim <= 0) return;
    if (!src.valid() || !cache_i8.valid() ||
        src.dtype != DType::BF16 || cache_i8.dtype != DType::I8 ||
        !scale_f32 || start_pos < 0 || max_seq_len <= 0 || start_pos + seq_len > max_seq_len) {
        throw AurexException("copy_to_kv_cache_int8: invalid tensors, scale_f32, or sequence bounds");
    }
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(seq_len) * num_heads),
                          sycl::range<1>(1)),
        EsimdCopyToKvCacheInt8Kernel{
            src.ptr<bf16>(), cache_i8.ptr<int8_t>(), scale_f32,
            seq_len, start_pos, num_heads, head_dim, max_seq_len});
}

void argmax_rows_bf16(Context& ctx, const TensorView& logits,
                      int32_t* out_ids, int rows, int vocab_size) {
    if (rows <= 0 || vocab_size <= 0 || !out_ids) return;
    if (rows == 1) {
        const auto lv = TensorView::make_1d(logits.data, vocab_size, DType::BF16);
        const auto ov = TensorView::make_1d(out_ids, 1, DType::I32);
        argmax_bf16(ctx, lv, ov);
        return;
    }
    constexpr int kGroups = EsimdArgmaxRowsPass1Kernel::kGroups;
    const size_t count = static_cast<size_t>(rows) * kGroups;
    const size_t vals_bytes = ((count * sizeof(float) + 63u) / 64u) * 64u;
    const size_t ids_bytes = count * sizeof(int32_t);
    uint8_t* scratch = static_cast<uint8_t*>(ctx.scratch_buffer(vals_bytes + ids_bytes));
    float* p_vals = reinterpret_cast<float*>(scratch);
    int32_t* p_ids = reinterpret_cast<int32_t*>(scratch + vals_bytes);

    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(count), sycl::range<1>(1)),
        EsimdArgmaxRowsPass1Kernel{
            logits.ptr<bf16>(), p_vals, p_ids, rows, vocab_size});
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows)), sycl::range<1>(1)),
        EsimdArgmaxRowsPass2Kernel{p_vals, p_ids, out_ids, rows});
}

sycl::event greedy_stats_bf16(Context& ctx, const bf16* logits, int vocab_size,
                              GreedyStatsResult* partials, GreedyStatsResult* result,
                              int rows) {
    if (vocab_size <= 0 || rows < 1 || !logits || !partials || !result) {
        throw AurexException("greedy_stats_bf16: invalid args");
    }
    constexpr int kGroups = kGreedyStatsGroups;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kGroups),
                          sycl::range<1>(1)),
        EsimdGreedyStatsPass1Kernel{logits, partials, rows, vocab_size});
    return ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows)), sycl::range<1>(1)),
        EsimdGreedyStatsPass2Kernel{partials, result, rows});
}

void dequant_nf4_bf16(Context& ctx, const uint8_t* packed_w,
                      const void* absmax, DType absmax_dtype,
                      bf16* out_bf16, int row_offset, int num_rows,
                      int in_features, int blocksize, bool transpose_out,
                      const float* quant_map) {
    if (num_rows <= 0 || in_features <= 0) return;
    if (!packed_w || !absmax || !out_bf16 || (in_features & 1) != 0 ||
        blocksize <= 0 ||
        (absmax_dtype != DType::F32 && absmax_dtype != DType::BF16)) {
        throw AurexException("dequant_nf4_bf16: invalid shape or dtype");
    }
    const bool bf16_s = (absmax_dtype == DType::BF16);
    const bool custom_q = (quant_map != nullptr);

    if (transpose_out && (num_rows % 8) == 0 && (in_features % 8) == 0 &&
        blocksize >= 8 && (blocksize % 8) == 0 && (in_features % blocksize) == 0) {
        const sycl::nd_range<2> ndr(
            sycl::range<2>(static_cast<size_t>(num_rows / 8),
                           static_cast<size_t>(in_features / 8)),
            sycl::range<2>(1, 1));
        if (bf16_s) {
            if (custom_q) {
                ctx.sycl_queue().parallel_for(
                    ndr, EsimdDequantNf4Bf16Transpose8x8Kernel<true, true>{
                             packed_w, absmax, quant_map, out_bf16,
                             row_offset, num_rows, in_features, blocksize});
            } else {
                ctx.sycl_queue().parallel_for(
                    ndr, EsimdDequantNf4Bf16Transpose8x8Kernel<true, false>{
                             packed_w, absmax, nullptr, out_bf16,
                             row_offset, num_rows, in_features, blocksize});
            }
        } else {
            if (custom_q) {
                ctx.sycl_queue().parallel_for(
                    ndr, EsimdDequantNf4Bf16Transpose8x8Kernel<false, true>{
                             packed_w, absmax, quant_map, out_bf16,
                             row_offset, num_rows, in_features, blocksize});
            } else {
                ctx.sycl_queue().parallel_for(
                    ndr, EsimdDequantNf4Bf16Transpose8x8Kernel<false, false>{
                             packed_w, absmax, nullptr, out_bf16,
                             row_offset, num_rows, in_features, blocksize});
            }
        }
        return;
    }

    const size_t half_k = static_cast<size_t>(in_features / 2);
    const size_t byte_chunks = (half_k + 15u) / 16u;
    const sycl::nd_range<2> ndr(
        sycl::range<2>(static_cast<size_t>(num_rows), byte_chunks),
        sycl::range<2>(1, 1));
    auto launch = [&](auto b_tag, auto t_tag, auto c_tag) {
        constexpr bool B = decltype(b_tag)::value;
        constexpr bool T = decltype(t_tag)::value;
        constexpr bool C = decltype(c_tag)::value;
        ctx.sycl_queue().parallel_for(
            ndr, EsimdDequantNf4Bf16Kernel<B, T, C>{
                     packed_w, absmax, quant_map, out_bf16,
                     row_offset, num_rows, in_features, blocksize});
    };
    if (bf16_s) {
        if (transpose_out) {
            if (custom_q) launch(std::true_type{}, std::true_type{}, std::true_type{});
            else          launch(std::true_type{}, std::true_type{}, std::false_type{});
        } else {
            if (custom_q) launch(std::true_type{}, std::false_type{}, std::true_type{});
            else          launch(std::true_type{}, std::false_type{}, std::false_type{});
        }
    } else {
        if (transpose_out) {
            if (custom_q) launch(std::false_type{}, std::true_type{}, std::true_type{});
            else          launch(std::false_type{}, std::true_type{}, std::false_type{});
        } else {
            if (custom_q) launch(std::false_type{}, std::false_type{}, std::true_type{});
            else          launch(std::false_type{}, std::false_type{}, std::false_type{});
        }
    }
}

sycl::event quantize_q8_64_bf16(Context& ctx, const bf16* input,
                                int8_t* q8_out, float* scales_out,
                                size_t num_blocks,
                                const int* selected,
                                int blocks_per_rank) {
    if (num_blocks == 0) return {};
    if (!input || !q8_out || !scales_out) {
        throw AurexException("quantize_q8_64_bf16: null pointer");
    }
    return ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks), sycl::range<1>(1)),
        EsimdQuantizeQ8_64Bf16Kernel{
            reinterpret_cast<const uint16_t*>(input), q8_out, scales_out,
            num_blocks, selected, blocks_per_rank});
}

sycl::event fused_gate_up_swiglu_f32_to_16(Context& ctx, const float* gate_up_f32,
                                          void* out, DType out_dtype,
                                          int rows, int intermediate) {
    if (rows <= 0 || intermediate <= 0) return {};
    if (!gate_up_f32 || !out || (out_dtype != DType::BF16 && out_dtype != DType::F16)) {
        throw AurexException("fused_gate_up_swiglu_f32_to_16: invalid args or out_dtype");
    }
    const size_t chunks = static_cast<size_t>((intermediate + 31) / 32);
    const sycl::nd_range<2> ndr(
        sycl::range<2>(static_cast<size_t>(rows), chunks), sycl::range<2>(1, 1));
    if (out_dtype == DType::F16) {
        return ctx.sycl_queue().parallel_for(
            ndr, EsimdFusedGateUpSwigluF32To16Kernel<f16>{
                     gate_up_f32, static_cast<f16*>(out), rows, intermediate});
    }
    return ctx.sycl_queue().parallel_for(
        ndr, EsimdFusedGateUpSwigluF32To16Kernel<bf16>{
                 gate_up_f32, static_cast<bf16*>(out), rows, intermediate});
}

// =========================================================================
// 10b. O(1)-Scratch Zero-Atomic Wide BF16 Top-K / Top-P Sampling
//      Supports top_k == 0 (full vocab) or top_k > 64 when out_topk_* == nullptr.
//      Exact descending-logit / lowest-id tie-breaking using 16-bit BF16 ord16
//      2-level (256 x 256) histograms and Neumaier float32 compensated sums (no FP64).
// =========================================================================
constexpr int kWideWgs     = 64;
constexpr int kWideThreads = 32;
constexpr int kWideBins    = 256;

constexpr size_t kWideCoarseCntOff  = 0;        // 64 * 256 * 4 = 65536 B
constexpr size_t kWideFineCntOff    = 65536;    // 64 * 256 * 4 = 65536 B
constexpr size_t kWideCoarseMassOff = 131072;   // 64 * 256 * 4 = 65536 B
constexpr size_t kWideWgMaxOff      = 196608;   // 64 * 4       = 256 B
constexpr size_t kWideMetaOff       = 196864;   // 24 * 4       = 96 B (pad to 128 B)
constexpr size_t kWideWgHitOff      = 196992;   // 64 * 4       = 256 B
constexpr size_t kWideTotFineOff    = 197248;   // 256 * 4      = 1024 B
constexpr size_t kWideTotMassOff    = 198272;   // 256 * 4      = 1024 B
constexpr size_t kWideRowScratch    = 199424;   // 256B-aligned (~195 KB/row)

// Meta indices (uint32_t array at rbuf + kWideMetaOff):
constexpr int kWmMaxOrd       = 0;
constexpr int kWmTotalValid   = 1;
constexpr int kWmEffK         = 2;
constexpr int kWmHiK          = 3;
constexpr int kWmLoK          = 4;
constexpr int kWmThK          = 5;
constexpr int kWmRemK         = 6;
constexpr int kWmPHi          = 7;
constexpr int kWmThP          = 8;
constexpr int kWmTakeEqP      = 9;
constexpr int kWmDrawHi       = 10;
constexpr int kWmDrawOrd      = 11;
constexpr int kWmDrawRank     = 12;
constexpr int kWmRawTotBits   = 13;
constexpr int kWmEffMassBits  = 14;
constexpr int kWmDrawMassBits = 15;
constexpr int kWmMassAbovePHi = 16;
constexpr int kWmMassAboveDHi = 17;
constexpr int kWmFlags        = 18; // b0=has_valid, b1=need_p_fine, b2=need_draw_fine, b3=draw_done
constexpr int kWmGtHiK        = 19;

constexpr uint32_t kWfHasValid     = 1u << 0;
constexpr uint32_t kWfNeedPFine    = 1u << 1;
constexpr uint32_t kWfNeedDrawFine = 1u << 2;
constexpr uint32_t kWfDrawDone     = 1u << 3;

SYCL_ESIMD_FUNCTION __forceinline uint32_t wide_f32_to_u32(float x) {
    esimd_simd<float, 1> v(x);
    return v.bit_cast_view<uint32_t>()[0];
}

SYCL_ESIMD_FUNCTION __forceinline float wide_u32_to_f32(uint32_t x) {
    esimd_simd<uint32_t, 1> v(x);
    return v.bit_cast_view<float>()[0];
}

SYCL_ESIMD_FUNCTION __forceinline float wide_clamp_f32(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

SYCL_ESIMD_FUNCTION __forceinline uint32_t wide_clamp_u32(uint32_t x, uint32_t lo, uint32_t hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

SYCL_ESIMD_FUNCTION __forceinline uint32_t wide_ceil_ratio_u32(float num, float den) {
    if (!(den > 0.0f) || !(num > 0.0f)) return 1u;
    const float q = num / den;
    uint32_t k = static_cast<uint32_t>(q);
    if (static_cast<float>(k) < q) ++k;
    return (k > 0u) ? k : 1u;
}

SYCL_ESIMD_FUNCTION __forceinline float wide_ord16_to_f32(uint32_t ord) {
    const uint16_t o = static_cast<uint16_t>(ord);
    const uint16_t raw = (o & 0x8000u) ? static_cast<uint16_t>(o ^ 0x8000u)
                                       : static_cast<uint16_t>(~o);
    return wide_u32_to_f32(static_cast<uint32_t>(raw) << 16);
}

SYCL_ESIMD_FUNCTION __forceinline float wide_prob_from_ord(uint32_t ord, float max_val, float inv_temp) {
    const float x = wide_ord16_to_f32(ord);
    float diff = (x - max_val) * inv_temp;
    if (diff > 0.0f) diff = 0.0f;
    if (diff < -100.0f) return 0.0f;
    return esimd::exp2(diff * 1.4426950408889634f);
}

SYCL_ESIMD_FUNCTION __forceinline void wide_neumaier_add(float& sum, float& comp, float val) {
    const float t = sum + val;
    const float abs_sum = (sum >= 0.0f) ? sum : -sum;
    const float abs_val = (val >= 0.0f) ? val : -val;
    if (abs_sum >= abs_val) comp += (sum - t) + val;
    else comp += (val - t) + sum;
    sum = t;
}

SYCL_ESIMD_FUNCTION __forceinline void wide_chunk_bounds(int vocab_size, int wg, int tid,
                                                         int& g_start, int& g_end,
                                                         int& t_start, int& t_end) {
    const int wg_chunk = (((vocab_size + kWideWgs - 1) / kWideWgs) + 31) & ~31;
    g_start = wg * wg_chunk;
    g_end = (vocab_size < g_start + wg_chunk) ? vocab_size : (g_start + wg_chunk);
    if (g_start >= g_end) {
        t_start = g_start;
        t_end = g_start;
        return;
    }
    const int wg_len = g_end - g_start;
    const int t_chunk = (((wg_len + kWideThreads - 1) / kWideThreads) + 31) & ~31;
    t_start = g_start + tid * t_chunk;
    t_end = (g_end < t_start + t_chunk) ? g_end : (t_start + t_chunk);
}

struct WideDrawRes {
    uint32_t draw_hi;
    uint32_t draw_ord;
    uint32_t draw_rank;
    float mass_above_dhi;
    bool draw_done;
};

// K1: Build wg_coarse_cnt[64][256] and wg_max_ord[64] in 32 KB SLM (zero atomics).
struct EsimdSampleWideCoarseKernel {
    static constexpr int kSlmBytes = kWideBins * kWideThreads * 4; // 32768 B
    const uint16_t* logits_u16;
    uint8_t* scratch;
    int vocab_size;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int g = static_cast<int>(it.get_group(0));
        const int row = g / kWideWgs;
        const int wg = g % kWideWgs;
        const int tid = static_cast<int>(it.get_local_linear_id());

        uint8_t* rbuf = scratch + static_cast<size_t>(row) * kWideRowScratch;
        uint32_t* wg_coarse = reinterpret_cast<uint32_t*>(rbuf + kWideCoarseCntOff) + wg * kWideBins;
        uint32_t* wg_max = reinterpret_cast<uint32_t*>(rbuf + kWideWgMaxOff);

        int g_start, g_end, t_start, t_end;
        wide_chunk_bounds(vocab_size, wg, tid, g_start, g_end, t_start, t_end);
        if (g_start >= g_end) {
            for (int b = tid; b < kWideBins; b += kWideThreads) wg_coarse[b] = 0u;
            if (tid == 0) wg_max[wg] = 0u;
            return;
        }

        // Zero SLM histogram (strided bank-conflict-free: bin * 32 + tid).
        for (int b = 0; b < kWideBins; ++b) {
            esimd::slm_scalar_store<uint32_t>(static_cast<uint32_t>((b * kWideThreads + tid) * 4), 0u);
        }
        const uint16_t* row_u16 = logits_u16 + static_cast<size_t>(row) * vocab_size;
        const bool aligned4 = ((reinterpret_cast<uintptr_t>(row_u16) & 3u) == 0);
        uint32_t my_max = 0u;
        bool my_any = false;

        int idx = t_start;
        for (; idx + 32 <= t_end; idx += 32) {
            esimd_simd<uint16_t, 32> raw(uint16_t(0x7FC0u));
            if (aligned4) {
                raw = esimd::block_load<uint16_t, 32>(row_u16 + idx);
            } else {
                for (int i = 0; i < 32; ++i) raw[i] = row_u16[idx + i];
            }
            esimd_simd<uint16_t, 32> ord;
            esimd::simd_mask<32> valid;
            bf16_raw_to_ord16_v32(raw, ord, valid);
            uint32_t vm = esimd::pack_mask(valid);
            if (vm == 0u) continue;
            for (int l = 0; l < 32; ++l) {
                if ((vm & (1u << l)) == 0u) continue;
                const uint32_t o = static_cast<uint32_t>(ord[l]);
                if (!my_any || o > my_max) { my_max = o; my_any = true; }
                const uint32_t off = (((o >> 8) * kWideThreads) + static_cast<uint32_t>(tid)) * 4u;
                const uint32_t c = esimd::slm_scalar_load<uint32_t>(off);
                esimd::slm_scalar_store<uint32_t>(off, c + 1u);
            }
        }
        for (; idx < t_end; ++idx) {
            bool ok = false;
            const uint32_t o = static_cast<uint32_t>(bf16_raw_to_ord16_scalar(row_u16[idx], ok));
            if (!ok) continue;
            if (!my_any || o > my_max) { my_max = o; my_any = true; }
            const uint32_t off = (((o >> 8) * kWideThreads) + static_cast<uint32_t>(tid)) * 4u;
            const uint32_t c = esimd::slm_scalar_load<uint32_t>(off);
            esimd::slm_scalar_store<uint32_t>(off, c + 1u);
        }

        // Store per-thread max in first 32 slots? Reuse barrier + meta area via SLM?
        // Actually reuse bin 0..255 after reading? Just use a second barrier with SLM[tid*4].
        esimd::barrier();
        for (int b = tid; b < kWideBins; b += kWideThreads) {
            uint32_t sum = 0u;
            const uint32_t base = static_cast<uint32_t>(b * kWideThreads * 4);
            for (int t = 0; t < kWideThreads; ++t) {
                sum += esimd::slm_scalar_load<uint32_t>(base + static_cast<uint32_t>(t * 4));
            }
            wg_coarse[b] = sum;
        }
        esimd::barrier();
        esimd::slm_scalar_store<uint32_t>(static_cast<uint32_t>(tid * 4), my_any ? (my_max | 0x10000u) : 0u);
        esimd::barrier();
        if (tid == 0) {
            uint32_t gm = 0u;
            for (int t = 0; t < kWideThreads; ++t) {
                const uint32_t v = esimd::slm_scalar_load<uint32_t>(static_cast<uint32_t>(t * 4));
                if (v > gm) gm = v;
            }
            wg_max[wg] = gm;
        }
    }
};

// Host+SYCL scalar helpers (for 1-thread-per-row wide control kernels K2, K4, K6, K8, K10).
inline float wide_sycl_ord16_to_f32(uint32_t ord) {
    const uint16_t o = static_cast<uint16_t>(ord);
    const uint16_t raw = (o & 0x8000u) ? static_cast<uint16_t>(o ^ 0x8000u)
                                       : static_cast<uint16_t>(~o);
    return sycl::bit_cast<float>(static_cast<uint32_t>(raw) << 16);
}

inline float wide_sycl_prob_from_ord(uint32_t ord, float max_val, float inv_temp) {
    const float x = wide_sycl_ord16_to_f32(ord);
    float diff = (x - max_val) * inv_temp;
    if (diff > 0.0f) diff = 0.0f;
    if (diff < -100.0f) return 0.0f;
    return sycl::exp(diff);
}

inline void wide_sycl_neumaier_add(float& sum, float& comp, float val) {
    const float t = sum + val;
    const float abs_sum = (sum >= 0.0f) ? sum : -sum;
    const float abs_val = (val >= 0.0f) ? val : -val;
    if (abs_sum >= abs_val) comp += (sum - t) + val;
    else comp += (val - t) + sum;
    sum = t;
}

inline WideDrawRes wide_sycl_resolve_draw(
    const uint32_t* tot_fine,
    const float* tot_coarse_mass,
    uint32_t bucket,
    uint32_t min_lo,
    uint32_t max_avail_at_min_lo,
    float mass_above_bucket,
    float max_val,
    float inv_temp,
    float draw_mass,
    uint32_t th_p_fallback,
    uint32_t take_eq_p_fallback) {
    WideDrawRes res{bucket, th_p_fallback, 0u, 0.0f, false};
    if (draw_mass < mass_above_bucket) {
        float cum = 0.0f, comp = 0.0f;
        for (int b = 255; b > static_cast<int>(bucket); --b) {
            const float mb = tot_coarse_mass[b];
            const float prev = cum + comp;
            if (mb > 0.0f && prev + mb > draw_mass) {
                res.draw_hi = static_cast<uint32_t>(b);
                res.mass_above_dhi = prev;
                res.draw_done = false;
                return res;
            }
            wide_sycl_neumaier_add(cum, comp, mb);
        }
    }
    float cum = mass_above_bucket, comp = 0.0f;
    for (int lo = 255; lo >= static_cast<int>(min_lo); --lo) {
        const uint32_t cnt = (lo == static_cast<int>(min_lo)) ? max_avail_at_min_lo : tot_fine[lo];
        if (cnt == 0u) continue;
        const uint32_t ord = (bucket << 8) | static_cast<uint32_t>(lo);
        const float p_one = wide_sycl_prob_from_ord(ord, max_val, inv_temp);
        const float m_lo = static_cast<float>(cnt) * p_one;
        const float prev = cum + comp;
        if (m_lo > 0.0f && prev + m_lo >= draw_mass) {
            const float rem = (draw_mass > prev) ? (draw_mass - prev) : 0.0f;
            uint32_t r = (p_one > 0.0f) ? static_cast<uint32_t>(rem / p_one) : 0u;
            if (r >= cnt) r = cnt - 1u;
            res.draw_hi = bucket;
            res.draw_ord = ord;
            res.draw_rank = r;
            res.draw_done = true;
            return res;
        }
        wide_sycl_neumaier_add(cum, comp, m_lo);
    }
    res.draw_hi = th_p_fallback >> 8;
    res.draw_ord = th_p_fallback;
    res.draw_rank = (take_eq_p_fallback > 0u) ? (take_eq_p_fallback - 1u) : 0u;
    res.draw_done = true;
    return res;
}

inline uint32_t wide_sycl_ceil_ratio_u32(float num, float den) {
    if (!(den > 0.0f) || !(num > 0.0f)) return 1u;
    const float q = num / den;
    uint32_t k = static_cast<uint32_t>(q);
    if (static_cast<float>(k) < q) ++k;
    return (k > 0u) ? k : 1u;
}

inline uint32_t wide_sycl_bf16_ord(uint16_t raw, bool& valid) {
    valid = (raw & 0x7FFFu) < 0x7F80u;
    uint16_t bits = (raw == 0x8000u) ? 0x0000u : raw;
    return static_cast<uint32_t>((bits & 0x8000u) ? static_cast<uint16_t>(~bits)
                                                  : static_cast<uint16_t>(bits ^ 0x8000u));
}

// K2 (SYCL): Reduce wg_max_ord[64] and wg_coarse_cnt[64][256] -> meta[0..3], flags, gt_hi_k.
struct SampleWideCoarseReduceKernel {
    uint8_t* scratch;
    int top_k;

    void operator()(sycl::id<1> id) const {
        const int row = static_cast<int>(id[0]);
        uint8_t* rbuf = scratch + static_cast<size_t>(row) * kWideRowScratch;
        const uint32_t* wg_coarse = reinterpret_cast<const uint32_t*>(rbuf + kWideCoarseCntOff);
        const uint32_t* wg_max = reinterpret_cast<const uint32_t*>(rbuf + kWideWgMaxOff);
        uint32_t* meta = reinterpret_cast<uint32_t*>(rbuf + kWideMetaOff);
        uint32_t* tot_c = reinterpret_cast<uint32_t*>(rbuf + kWideTotFineOff);

        uint32_t max_tagged = 0u;
        for (int w = 0; w < kWideWgs; ++w) {
            if (wg_max[w] > max_tagged) max_tagged = wg_max[w];
        }
        uint32_t total_valid = 0u;
        for (int b = 0; b < kWideBins; ++b) {
            uint32_t s = 0u;
            for (int w = 0; w < kWideWgs; ++w) s += wg_coarse[w * kWideBins + b];
            tot_c[b] = s;
            total_valid += s;
        }
        if (total_valid == 0u || max_tagged == 0u) {
            meta[kWmFlags] = 0u;
            return;
        }
        const uint32_t max_ord = max_tagged & 0xFFFFu;
        const uint32_t eff_k = (top_k <= 0 || static_cast<uint32_t>(top_k) > total_valid)
                                   ? total_valid
                                   : static_cast<uint32_t>(top_k);
        uint32_t gt_hi = 0u;
        uint32_t hi_k = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint32_t cb = tot_c[b];
            if (gt_hi + cb >= eff_k) {
                hi_k = static_cast<uint32_t>(b);
                break;
            }
            gt_hi += cb;
        }
        meta[kWmMaxOrd] = max_ord;
        meta[kWmTotalValid] = total_valid;
        meta[kWmEffK] = eff_k;
        meta[kWmHiK] = hi_k;
        meta[kWmGtHiK] = gt_hi;
        meta[kWmFlags] = kWfHasValid;
    }
};

// K3: Build wg_fine_cnt[64][256] for (ord >> 8) == hi_k AND wg_coarse_mass[64][256] for b > hi_k.
struct EsimdSampleWideFineAndMassKernel {
    static constexpr int kSlmBytes = kWideBins * kWideThreads * 4; // 32768 B
    const uint16_t* logits_u16;
    uint8_t* scratch;
    int vocab_size;
    float inv_temp;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int g = static_cast<int>(it.get_group(0));
        const int row = g / kWideWgs;
        const int wg = g % kWideWgs;
        const int tid = static_cast<int>(it.get_local_linear_id());

        uint8_t* rbuf = scratch + static_cast<size_t>(row) * kWideRowScratch;
        const uint32_t* meta = reinterpret_cast<const uint32_t*>(rbuf + kWideMetaOff);
        if ((meta[kWmFlags] & kWfHasValid) == 0u) return;

        const uint32_t hi_k = meta[kWmHiK];
        const float max_val = wide_ord16_to_f32(meta[kWmMaxOrd]);
        uint32_t* wg_fine = reinterpret_cast<uint32_t*>(rbuf + kWideFineCntOff) + wg * kWideBins;
        float* wg_mass = reinterpret_cast<float*>(rbuf + kWideCoarseMassOff) + wg * kWideBins;

        int g_start, g_end, t_start, t_end;
        wide_chunk_bounds(vocab_size, wg, tid, g_start, g_end, t_start, t_end);
        if (g_start >= g_end) {
            for (int b = tid; b < kWideBins; b += kWideThreads) {
                wg_fine[b] = 0u;
                wg_mass[b] = 0.0f;
            }
            return;
        }

        const uint16_t* row_u16 = logits_u16 + static_cast<size_t>(row) * vocab_size;
        const bool aligned4 = ((reinterpret_cast<uintptr_t>(row_u16) & 3u) == 0);

        // Pass A: fine histogram for bucket hi_k.
        for (int b = 0; b < kWideBins; ++b) {
            esimd::slm_scalar_store<uint32_t>(static_cast<uint32_t>((b * kWideThreads + tid) * 4), 0u);
        }
        int idx = t_start;
        for (; idx + 32 <= t_end; idx += 32) {
            esimd_simd<uint16_t, 32> raw(uint16_t(0x7FC0u));
            if (aligned4) {
                raw = esimd::block_load<uint16_t, 32>(row_u16 + idx);
            } else {
                for (int i = 0; i < 32; ++i) raw[i] = row_u16[idx + i];
            }
            esimd_simd<uint16_t, 32> ord;
            esimd::simd_mask<32> valid;
            bf16_raw_to_ord16_v32(raw, ord, valid);
            uint32_t hm = esimd::pack_mask(valid & ((ord >> uint16_t(8)) == static_cast<uint16_t>(hi_k)));
            if (hm == 0u) continue;
            for (int l = 0; l < 32; ++l) {
                if ((hm & (1u << l)) == 0u) continue;
                const uint32_t off = (((static_cast<uint32_t>(ord[l]) & 0xFFu) * kWideThreads) +
                                      static_cast<uint32_t>(tid)) * 4u;
                const uint32_t c = esimd::slm_scalar_load<uint32_t>(off);
                esimd::slm_scalar_store<uint32_t>(off, c + 1u);
            }
        }
        for (; idx < t_end; ++idx) {
            bool ok = false;
            const uint32_t o = static_cast<uint32_t>(bf16_raw_to_ord16_scalar(row_u16[idx], ok));
            if (!ok || (o >> 8) != hi_k) continue;
            const uint32_t off = (((o & 0xFFu) * kWideThreads) + static_cast<uint32_t>(tid)) * 4u;
            const uint32_t c = esimd::slm_scalar_load<uint32_t>(off);
            esimd::slm_scalar_store<uint32_t>(off, c + 1u);
        }
        esimd::barrier();
        for (int b = tid; b < kWideBins; b += kWideThreads) {
            uint32_t sum = 0u;
            const uint32_t base = static_cast<uint32_t>(b * kWideThreads * 4);
            for (int t = 0; t < kWideThreads; ++t) {
                sum += esimd::slm_scalar_load<uint32_t>(base + static_cast<uint32_t>(t * 4));
            }
            wg_fine[b] = sum;
        }
        esimd::barrier();

        // Pass B: coarse probability mass for all buckets b > hi_k (reuse 32 KB SLM).
        for (int b = 0; b < kWideBins; ++b) {
            esimd::slm_scalar_store<float>(static_cast<uint32_t>((b * kWideThreads + tid) * 4), 0.0f);
        }
        idx = t_start;
        for (; idx + 32 <= t_end; idx += 32) {
            esimd_simd<uint16_t, 32> raw(uint16_t(0x7FC0u));
            if (aligned4) {
                raw = esimd::block_load<uint16_t, 32>(row_u16 + idx);
            } else {
                for (int i = 0; i < 32; ++i) raw[i] = row_u16[idx + i];
            }
            esimd_simd<uint16_t, 32> ord;
            esimd::simd_mask<32> valid;
            bf16_raw_to_ord16_v32(raw, ord, valid);
            uint32_t gm = esimd::pack_mask(valid & ((ord >> uint16_t(8)) > static_cast<uint16_t>(hi_k)));
            if (gm == 0u) continue;
            for (int l = 0; l < 32; ++l) {
                if ((gm & (1u << l)) == 0u) continue;
                const uint32_t o = static_cast<uint32_t>(ord[l]);
                const float p = wide_prob_from_ord(o, max_val, inv_temp);
                const uint32_t off = (((o >> 8) * kWideThreads) + static_cast<uint32_t>(tid)) * 4u;
                const float s = esimd::slm_scalar_load<float>(off);
                esimd::slm_scalar_store<float>(off, s + p);
            }
        }
        for (; idx < t_end; ++idx) {
            bool ok = false;
            const uint32_t o = static_cast<uint32_t>(bf16_raw_to_ord16_scalar(row_u16[idx], ok));
            if (!ok || (o >> 8) <= hi_k) continue;
            const float p = wide_prob_from_ord(o, max_val, inv_temp);
            const uint32_t off = (((o >> 8) * kWideThreads) + static_cast<uint32_t>(tid)) * 4u;
            const float s = esimd::slm_scalar_load<float>(off);
            esimd::slm_scalar_store<float>(off, s + p);
        }
        esimd::barrier();
        for (int b = tid; b < kWideBins; b += kWideThreads) {
            if (static_cast<uint32_t>(b) <= hi_k) {
                wg_mass[b] = 0.0f;
                continue;
            }
            float sum = 0.0f, comp = 0.0f;
            const uint32_t base = static_cast<uint32_t>(b * kWideThreads * 4);
            for (int t = 0; t < kWideThreads; ++t) {
                wide_neumaier_add(sum, comp, esimd::slm_scalar_load<float>(base + static_cast<uint32_t>(t * 4)));
            }
            wg_mass[b] = sum + comp;
        }
    }
};

// K4 (SYCL): Reduce fine_cnt (hi_k) + coarse_mass, resolve top_k cutoff & top_p bucket.
struct SampleWideSelectKernel {
    uint8_t* scratch;
    int32_t* d_result;
    float inv_temp;
    float top_p;
    SampleRandomU4 rand_u;

    void operator()(sycl::id<1> id) const {
        const int row = static_cast<int>(id[0]);
        uint8_t* rbuf = scratch + static_cast<size_t>(row) * kWideRowScratch;
        uint32_t* meta = reinterpret_cast<uint32_t*>(rbuf + kWideMetaOff);
        uint32_t flags = meta[kWmFlags];
        if ((flags & kWfHasValid) == 0u) {
            d_result[row] = -1;
            return;
        }

        const uint32_t* wg_fine = reinterpret_cast<const uint32_t*>(rbuf + kWideFineCntOff);
        const float* wg_mass = reinterpret_cast<const float*>(rbuf + kWideCoarseMassOff);
        uint32_t* tot_fine = reinterpret_cast<uint32_t*>(rbuf + kWideTotFineOff);
        float* tot_mass = reinterpret_cast<float*>(rbuf + kWideTotMassOff);

        const uint32_t hi_k = meta[kWmHiK];
        const uint32_t eff_k = meta[kWmEffK];
        const uint32_t gt_hi = meta[kWmGtHiK];
        const float max_val = wide_sycl_ord16_to_f32(meta[kWmMaxOrd]);

        for (int lo = 0; lo < kWideBins; ++lo) {
            uint32_t s = 0u;
            for (int w = 0; w < kWideWgs; ++w) s += wg_fine[w * kWideBins + lo];
            tot_fine[lo] = s;
        }
        uint32_t cum_k = gt_hi;
        uint32_t lo_k = 0u;
        uint32_t rem_k = 0u;
        for (int lo = 255; lo >= 0; --lo) {
            if (cum_k + tot_fine[lo] >= eff_k) {
                lo_k = static_cast<uint32_t>(lo);
                rem_k = eff_k - cum_k;
                break;
            }
            cum_k += tot_fine[lo];
        }
        const uint32_t th_k = (hi_k << 8) | lo_k;

        float mass_hi_k = 0.0f, comp_hi = 0.0f;
        for (int lo = 255; lo >= static_cast<int>(lo_k); --lo) {
            const uint32_t cnt = (lo == static_cast<int>(lo_k)) ? rem_k : tot_fine[lo];
            if (cnt == 0u) continue;
            const float p = wide_sycl_prob_from_ord((hi_k << 8) | static_cast<uint32_t>(lo), max_val, inv_temp);
            wide_sycl_neumaier_add(mass_hi_k, comp_hi, static_cast<float>(cnt) * p);
        }
        mass_hi_k += comp_hi;

        float mass_above_hi = 0.0f, comp_above = 0.0f;
        for (int b = 255; b > static_cast<int>(hi_k); --b) {
            float mb = 0.0f, cb = 0.0f;
            for (int w = 0; w < kWideWgs; ++w) wide_sycl_neumaier_add(mb, cb, wg_mass[w * kWideBins + b]);
            mb += cb;
            tot_mass[b] = mb;
            wide_sycl_neumaier_add(mass_above_hi, comp_above, mb);
        }
        mass_above_hi += comp_above;
        tot_mass[hi_k] = mass_hi_k;
        float raw_tot = mass_above_hi, comp_tot = 0.0f;
        wide_sycl_neumaier_add(raw_tot, comp_tot, mass_hi_k);
        raw_tot += comp_tot;

        meta[kWmLoK] = lo_k;
        meta[kWmThK] = th_k;
        meta[kWmRemK] = rem_k;
        meta[kWmRawTotBits] = sycl::bit_cast<uint32_t>(raw_tot);

        if (raw_tot <= 0.0f || !(raw_tot == raw_tot) || raw_tot >= 3.4e38f) {
            meta[kWmDrawOrd] = meta[kWmMaxOrd];
            meta[kWmDrawRank] = 0u;
            meta[kWmFlags] = flags | kWfDrawDone;
            return;
        }

        if (top_p >= 0.999999f) {
            const float draw_mass = std::clamp(rand_u.u[row], 0.0f, 1.0f) * raw_tot;
            const WideDrawRes dr = wide_sycl_resolve_draw(
                tot_fine, tot_mass, hi_k, lo_k, rem_k, mass_above_hi,
                max_val, inv_temp, draw_mass, th_k, rem_k);
            meta[kWmPHi] = hi_k;
            meta[kWmThP] = th_k;
            meta[kWmTakeEqP] = rem_k;
            meta[kWmEffMassBits] = sycl::bit_cast<uint32_t>(raw_tot);
            meta[kWmDrawMassBits] = sycl::bit_cast<uint32_t>(draw_mass);
            meta[kWmDrawHi] = dr.draw_hi;
            meta[kWmDrawOrd] = dr.draw_ord;
            meta[kWmDrawRank] = dr.draw_rank;
            meta[kWmMassAboveDHi] = sycl::bit_cast<uint32_t>(dr.mass_above_dhi);
            meta[kWmFlags] = flags | (dr.draw_done ? kWfDrawDone : kWfNeedDrawFine);
            return;
        }

        const float p_cutoff = top_p * raw_tot;
        float cum = 0.0f, comp = 0.0f;
        uint32_t p_hi = hi_k;
        float mass_above_p_hi = 0.0f;
        for (int b = 255; b >= static_cast<int>(hi_k); --b) {
            const float mb = tot_mass[b];
            const float prev = cum + comp;
            if (prev + mb >= p_cutoff || b == static_cast<int>(hi_k)) {
                p_hi = static_cast<uint32_t>(b);
                mass_above_p_hi = prev;
                break;
            }
            wide_sycl_neumaier_add(cum, comp, mb);
        }

        if (p_hi == hi_k) {
            float c2 = mass_above_p_hi, cmp2 = 0.0f;
            uint32_t lo_p = lo_k;
            uint32_t take_eq_p = rem_k;
            for (int lo = 255; lo >= static_cast<int>(lo_k); --lo) {
                const uint32_t avail = (lo == static_cast<int>(lo_k)) ? rem_k : tot_fine[lo];
                if (avail == 0u) continue;
                const float p_one = wide_sycl_prob_from_ord((hi_k << 8) | static_cast<uint32_t>(lo), max_val, inv_temp);
                const float m_lo = static_cast<float>(avail) * p_one;
                const float prev = c2 + cmp2;
                if (prev + m_lo >= p_cutoff || lo == static_cast<int>(lo_k)) {
                    lo_p = static_cast<uint32_t>(lo);
                    const float need = std::max(0.0f, p_cutoff - prev);
                    uint32_t take = wide_sycl_ceil_ratio_u32(need, p_one);
                    take = std::clamp(take, 1u, avail);
                    take_eq_p = take;
                    wide_sycl_neumaier_add(c2, cmp2, static_cast<float>(take) * p_one);
                    break;
                }
                wide_sycl_neumaier_add(c2, cmp2, m_lo);
            }
            const float eff_mass = c2 + cmp2;
            const uint32_t th_p = (hi_k << 8) | lo_p;
            const float draw_mass = std::clamp(rand_u.u[row], 0.0f, 1.0f) * eff_mass;
            const WideDrawRes dr = wide_sycl_resolve_draw(
                tot_fine, tot_mass, hi_k, lo_p, take_eq_p, mass_above_p_hi,
                max_val, inv_temp, draw_mass, th_p, take_eq_p);
            meta[kWmPHi] = hi_k;
            meta[kWmThP] = th_p;
            meta[kWmTakeEqP] = take_eq_p;
            meta[kWmEffMassBits] = sycl::bit_cast<uint32_t>(eff_mass);
            meta[kWmDrawMassBits] = sycl::bit_cast<uint32_t>(draw_mass);
            meta[kWmDrawHi] = dr.draw_hi;
            meta[kWmDrawOrd] = dr.draw_ord;
            meta[kWmDrawRank] = dr.draw_rank;
            meta[kWmMassAboveDHi] = sycl::bit_cast<uint32_t>(dr.mass_above_dhi);
            meta[kWmFlags] = flags | (dr.draw_done ? kWfDrawDone : kWfNeedDrawFine);
        } else {
            meta[kWmPHi] = p_hi;
            meta[kWmMassAbovePHi] = sycl::bit_cast<uint32_t>(mass_above_p_hi);
            meta[kWmFlags] = flags | kWfNeedPFine;
        }
    }
};

// Reusable fine bucket scanner: Mode=0 scans p_hi, Mode=1 scans draw_hi.
template <int Mode>
struct EsimdSampleWideScanBucketKernel {
    static constexpr int kSlmBytes = kWideBins * kWideThreads * 4; // 32768 B
    const uint16_t* logits_u16;
    uint8_t* scratch;
    int vocab_size;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int g = static_cast<int>(it.get_group(0));
        const int row = g / kWideWgs;
        const int wg = g % kWideWgs;
        const int tid = static_cast<int>(it.get_local_linear_id());

        uint8_t* rbuf = scratch + static_cast<size_t>(row) * kWideRowScratch;
        const uint32_t* meta = reinterpret_cast<const uint32_t*>(rbuf + kWideMetaOff);
        const uint32_t flags = meta[kWmFlags];
        constexpr uint32_t kNeedBit = (Mode == 0) ? kWfNeedPFine : kWfNeedDrawFine;
        if ((flags & kWfHasValid) == 0u || (flags & kNeedBit) == 0u) return;

        const uint32_t target_hi = (Mode == 0) ? meta[kWmPHi] : meta[kWmDrawHi];
        uint32_t* wg_fine = reinterpret_cast<uint32_t*>(rbuf + kWideFineCntOff) + wg * kWideBins;

        int g_start, g_end, t_start, t_end;
        wide_chunk_bounds(vocab_size, wg, tid, g_start, g_end, t_start, t_end);
        if (g_start >= g_end) {
            for (int b = tid; b < kWideBins; b += kWideThreads) wg_fine[b] = 0u;
            return;
        }
        for (int b = 0; b < kWideBins; ++b) {
            esimd::slm_scalar_store<uint32_t>(static_cast<uint32_t>((b * kWideThreads + tid) * 4), 0u);
        }
        const uint16_t* row_u16 = logits_u16 + static_cast<size_t>(row) * vocab_size;
        const bool aligned4 = ((reinterpret_cast<uintptr_t>(row_u16) & 3u) == 0);
        int idx = t_start;
        for (; idx + 32 <= t_end; idx += 32) {
            esimd_simd<uint16_t, 32> raw(uint16_t(0x7FC0u));
            if (aligned4) {
                raw = esimd::block_load<uint16_t, 32>(row_u16 + idx);
            } else {
                for (int i = 0; i < 32; ++i) raw[i] = row_u16[idx + i];
            }
            esimd_simd<uint16_t, 32> ord;
            esimd::simd_mask<32> valid;
            bf16_raw_to_ord16_v32(raw, ord, valid);
            uint32_t hm = esimd::pack_mask(valid & ((ord >> uint16_t(8)) == static_cast<uint16_t>(target_hi)));
            if (hm == 0u) continue;
            for (int l = 0; l < 32; ++l) {
                if ((hm & (1u << l)) == 0u) continue;
                const uint32_t off = (((static_cast<uint32_t>(ord[l]) & 0xFFu) * kWideThreads) +
                                      static_cast<uint32_t>(tid)) * 4u;
                const uint32_t c = esimd::slm_scalar_load<uint32_t>(off);
                esimd::slm_scalar_store<uint32_t>(off, c + 1u);
            }
        }
        for (; idx < t_end; ++idx) {
            bool ok = false;
            const uint32_t o = static_cast<uint32_t>(bf16_raw_to_ord16_scalar(row_u16[idx], ok));
            if (!ok || (o >> 8) != target_hi) continue;
            const uint32_t off = (((o & 0xFFu) * kWideThreads) + static_cast<uint32_t>(tid)) * 4u;
            const uint32_t c = esimd::slm_scalar_load<uint32_t>(off);
            esimd::slm_scalar_store<uint32_t>(off, c + 1u);
        }
        esimd::barrier();
        for (int b = tid; b < kWideBins; b += kWideThreads) {
            uint32_t sum = 0u;
            const uint32_t base = static_cast<uint32_t>(b * kWideThreads * 4);
            for (int t = 0; t < kWideThreads; ++t) {
                sum += esimd::slm_scalar_load<uint32_t>(base + static_cast<uint32_t>(t * 4));
            }
            wg_fine[b] = sum;
        }
    }
};

// K6 (SYCL): Reduce p_hi fine histogram, resolve exact th_p, eff_mass, draw_mass, and draw_hi/draw_ord.
struct SampleWideResolvePKernel {
    uint8_t* scratch;
    float inv_temp;
    float top_p;
    SampleRandomU4 rand_u;

    void operator()(sycl::id<1> id) const {
        const int row = static_cast<int>(id[0]);
        uint8_t* rbuf = scratch + static_cast<size_t>(row) * kWideRowScratch;
        uint32_t* meta = reinterpret_cast<uint32_t*>(rbuf + kWideMetaOff);
        uint32_t flags = meta[kWmFlags];
        if ((flags & kWfHasValid) == 0u || (flags & kWfNeedPFine) == 0u) return;

        const uint32_t* wg_fine = reinterpret_cast<const uint32_t*>(rbuf + kWideFineCntOff);
        const float* tot_mass = reinterpret_cast<const float*>(rbuf + kWideTotMassOff);
        uint32_t* tot_fine = reinterpret_cast<uint32_t*>(rbuf + kWideTotFineOff);
        for (int lo = 0; lo < kWideBins; ++lo) {
            uint32_t s = 0u;
            for (int w = 0; w < kWideWgs; ++w) s += wg_fine[w * kWideBins + lo];
            tot_fine[lo] = s;
        }

        const uint32_t p_hi = meta[kWmPHi];
        const float max_val = wide_sycl_ord16_to_f32(meta[kWmMaxOrd]);
        const float raw_tot = sycl::bit_cast<float>(meta[kWmRawTotBits]);
        const float mass_above_p_hi = sycl::bit_cast<float>(meta[kWmMassAbovePHi]);
        const float p_cutoff = top_p * raw_tot;

        float cum = mass_above_p_hi, comp = 0.0f;
        uint32_t lo_p = 0u;
        uint32_t take_eq_p = 1u;
        for (int lo = 255; lo >= 0; --lo) {
            const uint32_t avail = tot_fine[lo];
            if (avail == 0u) continue;
            const float p_one = wide_sycl_prob_from_ord((p_hi << 8) | static_cast<uint32_t>(lo), max_val, inv_temp);
            const float m_lo = static_cast<float>(avail) * p_one;
            const float prev = cum + comp;
            if (prev + m_lo >= p_cutoff) {
                lo_p = static_cast<uint32_t>(lo);
                const float need = std::max(0.0f, p_cutoff - prev);
                uint32_t take = wide_sycl_ceil_ratio_u32(need, p_one);
                take = std::clamp(take, 1u, avail);
                take_eq_p = take;
                wide_sycl_neumaier_add(cum, comp, static_cast<float>(take) * p_one);
                break;
            }
            lo_p = static_cast<uint32_t>(lo);
            take_eq_p = avail;
            wide_sycl_neumaier_add(cum, comp, m_lo);
        }
        const float eff_mass = cum + comp;
        const uint32_t th_p = (p_hi << 8) | lo_p;
        const float draw_mass = std::clamp(rand_u.u[row], 0.0f, 1.0f) * eff_mass;

        const WideDrawRes dr = wide_sycl_resolve_draw(
            tot_fine, tot_mass, p_hi, lo_p, take_eq_p, mass_above_p_hi,
            max_val, inv_temp, draw_mass, th_p, take_eq_p);

        meta[kWmThP] = th_p;
        meta[kWmTakeEqP] = take_eq_p;
        meta[kWmEffMassBits] = sycl::bit_cast<uint32_t>(eff_mass);
        meta[kWmDrawMassBits] = sycl::bit_cast<uint32_t>(draw_mass);
        meta[kWmDrawHi] = dr.draw_hi;
        meta[kWmDrawOrd] = dr.draw_ord;
        meta[kWmDrawRank] = dr.draw_rank;
        meta[kWmMassAboveDHi] = sycl::bit_cast<uint32_t>(dr.mass_above_dhi);
        meta[kWmFlags] = (flags & ~kWfNeedPFine) | (dr.draw_done ? kWfDrawDone : kWfNeedDrawFine);
    }
};

// K8 (SYCL): Reduce draw_hi fine histogram to exact (draw_ord, draw_rank).
struct SampleWidePickOrdKernel {
    uint8_t* scratch;
    float inv_temp;

    void operator()(sycl::id<1> id) const {
        const int row = static_cast<int>(id[0]);
        uint8_t* rbuf = scratch + static_cast<size_t>(row) * kWideRowScratch;
        uint32_t* meta = reinterpret_cast<uint32_t*>(rbuf + kWideMetaOff);
        uint32_t flags = meta[kWmFlags];
        if ((flags & kWfHasValid) == 0u || (flags & kWfNeedDrawFine) == 0u) return;

        const uint32_t* wg_fine = reinterpret_cast<const uint32_t*>(rbuf + kWideFineCntOff);
        const float* tot_mass = reinterpret_cast<const float*>(rbuf + kWideTotMassOff);
        uint32_t* tot_fine = reinterpret_cast<uint32_t*>(rbuf + kWideTotFineOff);
        for (int lo = 0; lo < kWideBins; ++lo) {
            uint32_t s = 0u;
            for (int w = 0; w < kWideWgs; ++w) s += wg_fine[w * kWideBins + lo];
            tot_fine[lo] = s;
        }
        const uint32_t draw_hi_in = meta[kWmDrawHi];
        const float max_val = wide_sycl_ord16_to_f32(meta[kWmMaxOrd]);
        const float draw_mass = sycl::bit_cast<float>(meta[kWmDrawMassBits]);
        const float mass_above_dhi = sycl::bit_cast<float>(meta[kWmMassAboveDHi]);
        const WideDrawRes dr = wide_sycl_resolve_draw(
            tot_fine, tot_mass, draw_hi_in, 0u, tot_fine[0], mass_above_dhi,
            max_val, inv_temp, draw_mass,
            meta[kWmThP], meta[kWmTakeEqP]);
        meta[kWmDrawOrd] = dr.draw_ord;
        meta[kWmDrawRank] = dr.draw_rank;
        meta[kWmFlags] = (flags & ~kWfNeedDrawFine) | kWfDrawDone;
    }
};

// K9: Count matches of draw_ord per WG.
struct EsimdSampleWideCountHitKernel {
    static constexpr int kSlmBytes = kWideThreads * 4;
    const uint16_t* logits_u16;
    uint8_t* scratch;
    int vocab_size;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int g = static_cast<int>(it.get_group(0));
        const int row = g / kWideWgs;
        const int wg = g % kWideWgs;
        const int tid = static_cast<int>(it.get_local_linear_id());

        uint8_t* rbuf = scratch + static_cast<size_t>(row) * kWideRowScratch;
        const uint32_t* meta = reinterpret_cast<const uint32_t*>(rbuf + kWideMetaOff);
        if ((meta[kWmFlags] & kWfHasValid) == 0u) return;

        const uint32_t draw_ord = meta[kWmDrawOrd];
        uint32_t* wg_hit = reinterpret_cast<uint32_t*>(rbuf + kWideWgHitOff);
        int g_start, g_end, t_start, t_end;
        wide_chunk_bounds(vocab_size, wg, tid, g_start, g_end, t_start, t_end);
        uint32_t my_cnt = 0u;
        if (g_start < g_end) {
            const uint16_t* row_u16 = logits_u16 + static_cast<size_t>(row) * vocab_size;
            const bool aligned4 = ((reinterpret_cast<uintptr_t>(row_u16) & 3u) == 0);
            int idx = t_start;
            for (; idx + 32 <= t_end; idx += 32) {
                esimd_simd<uint16_t, 32> raw(uint16_t(0x7FC0u));
                if (aligned4) {
                    raw = esimd::block_load<uint16_t, 32>(row_u16 + idx);
                } else {
                    for (int i = 0; i < 32; ++i) raw[i] = row_u16[idx + i];
                }
                esimd_simd<uint16_t, 32> ord;
                esimd::simd_mask<32> valid;
                bf16_raw_to_ord16_v32(raw, ord, valid);
                const uint32_t m = esimd::pack_mask(valid & (ord == static_cast<uint16_t>(draw_ord)));
                my_cnt += static_cast<uint32_t>(esimd::cbit(m));
            }
            for (; idx < t_end; ++idx) {
                bool ok = false;
                const uint32_t o = static_cast<uint32_t>(bf16_raw_to_ord16_scalar(row_u16[idx], ok));
                if (ok && o == draw_ord) ++my_cnt;
            }
        }
        esimd::slm_scalar_store<uint32_t>(static_cast<uint32_t>(tid * 4), my_cnt);
        esimd::barrier();
        if (tid == 0) {
            uint32_t sum = 0u;
            for (int t = 0; t < kWideThreads; ++t) {
                sum += esimd::slm_scalar_load<uint32_t>(static_cast<uint32_t>(t * 4));
            }
            wg_hit[wg] = sum;
        }
    }
};

// K10 (SYCL): Return the exact token ID at (draw_ord, draw_rank) in ascending ID order.
struct SampleWideSelectTokenKernel {
    const uint16_t* logits_u16;
    uint8_t* scratch;
    int32_t* d_result;
    int vocab_size;

    void operator()(sycl::id<1> id) const {
        const int row = static_cast<int>(id[0]);
        uint8_t* rbuf = scratch + static_cast<size_t>(row) * kWideRowScratch;
        const uint32_t* meta = reinterpret_cast<const uint32_t*>(rbuf + kWideMetaOff);
        if ((meta[kWmFlags] & kWfHasValid) == 0u) {
            d_result[row] = -1;
            return;
        }
        const uint32_t draw_ord = meta[kWmDrawOrd];
        uint32_t rank = meta[kWmDrawRank];
        const uint32_t* wg_hit = reinterpret_cast<const uint32_t*>(rbuf + kWideWgHitOff);
        int target_wg = -1;
        int last_nonempty_wg = -1;
        for (int w = 0; w < kWideWgs; ++w) {
            const uint32_t c = wg_hit[w];
            if (c > 0u) last_nonempty_wg = w;
            if (rank < c) {
                target_wg = w;
                break;
            }
            rank -= c;
        }
        if (target_wg < 0) {
            target_wg = last_nonempty_wg;
            rank = (target_wg >= 0 && wg_hit[target_wg] > 0u) ? (wg_hit[target_wg] - 1u) : 0u;
        }
        if (target_wg < 0) {
            d_result[row] = -1;
            return;
        }
        const int wg_chunk = (((vocab_size + kWideWgs - 1) / kWideWgs) + 31) & ~31;
        const int g_start = target_wg * wg_chunk;
        const int g_end = (vocab_size < g_start + wg_chunk) ? vocab_size : (g_start + wg_chunk);
        const uint16_t* row_u16 = logits_u16 + static_cast<size_t>(row) * vocab_size;
        int32_t last_id = -1;
        uint32_t seen = 0u;
        for (int idx = g_start; idx < g_end; ++idx) {
            bool ok = false;
            const uint32_t o = wide_sycl_bf16_ord(row_u16[idx], ok);
            if (ok && o == draw_ord) {
                last_id = idx;
                if (seen == rank) {
                    d_result[row] = idx;
                    return;
                }
                ++seen;
            }
        }
        d_result[row] = last_id;
    }
};

sycl::event sample_topk_topp_rows_bf16(Context& ctx,
                                       const bf16* logits,
                                       int rows,
                                       int vocab_size,
                                       float inv_temperature,
                                       int top_k,
                                       float top_p,
                                       const float* random_u_host,
                                       int32_t* d_result,
                                       int32_t* out_topk_ids,
                                       float* out_topk_probs) {
    if (!logits || !d_result || rows < 1 || rows > 4 || vocab_size <= 0 || top_k < 0) {
        throw AurexException("sample_topk_topp_rows_bf16: invalid args");
    }
    const bool wide_mode = (top_k == 0 || top_k > kSampleTopKMaxK);
    if (wide_mode && (out_topk_ids != nullptr || out_topk_probs != nullptr)) {
        throw AurexException("sample_topk_topp_rows_bf16: out_topk_* only supported for top_k in 1..64");
    }
    const float eff_top_p = std::clamp(top_p, 1e-6f, 1.0f);
    SampleRandomU4 ru{};
    for (int r = 0; r < rows; ++r) {
        ru.u[r] = random_u_host ? random_u_host[r] : 0.5f;
    }

    auto& q = ctx.sycl_queue();
    const uint16_t* logits_u16 = reinterpret_cast<const uint16_t*>(logits);

    if (wide_mode) {
        const size_t scratch_bytes = static_cast<size_t>(rows) * kWideRowScratch;
        uint8_t* scratch = static_cast<uint8_t*>(ctx.scratch_buffer(scratch_bytes));
        const sycl::nd_range<1> wide_nd(
            sycl::range<1>(static_cast<size_t>(rows) * kWideWgs * kWideThreads),
            sycl::range<1>(kWideThreads));
        const sycl::range<1> row_r(static_cast<size_t>(rows));
        const int eff_k_arg = (top_k == 0 || top_k > vocab_size) ? vocab_size : top_k;
        q.parallel_for(wide_nd, EsimdSampleWideCoarseKernel{logits_u16, scratch, vocab_size});
        q.parallel_for(row_r, SampleWideCoarseReduceKernel{scratch, eff_k_arg});
        q.parallel_for(wide_nd, EsimdSampleWideFineAndMassKernel{logits_u16, scratch, vocab_size, inv_temperature});
        q.parallel_for(row_r, SampleWideSelectKernel{scratch, d_result, inv_temperature, eff_top_p, ru});
        q.parallel_for(wide_nd, EsimdSampleWideScanBucketKernel<0>{logits_u16, scratch, vocab_size});
        q.parallel_for(row_r, SampleWideResolvePKernel{scratch, inv_temperature, eff_top_p, ru});
        q.parallel_for(wide_nd, EsimdSampleWideScanBucketKernel<1>{logits_u16, scratch, vocab_size});
        q.parallel_for(row_r, SampleWidePickOrdKernel{scratch, inv_temperature});
        q.parallel_for(wide_nd, EsimdSampleWideCountHitKernel{logits_u16, scratch, vocab_size});
        return q.parallel_for(row_r, SampleWideSelectTokenKernel{logits_u16, scratch, d_result, vocab_size});
    }

    const int eff_k = std::min(top_k, vocab_size);
    const size_t scratch_bytes = static_cast<size_t>(rows) * kSampleRowScratch;
    uint8_t* scratch = static_cast<uint8_t*>(ctx.scratch_buffer(scratch_bytes));
    const size_t total_wgs = static_cast<size_t>(rows) * kSampleTopKGroups;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(total_wgs * EsimdSampleTopKLocalKernel::kWg),
                          sycl::range<1>(EsimdSampleTopKLocalKernel::kWg)),
        EsimdSampleTopKLocalKernel{logits_u16, scratch, vocab_size, eff_k});
    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * EsimdSampleTopKMergeKernel::kWg),
                          sycl::range<1>(EsimdSampleTopKMergeKernel::kWg)),
        EsimdSampleTopKMergeKernel{
            logits, scratch, d_result, out_topk_ids, out_topk_probs,
            vocab_size, inv_temperature, eff_k, eff_top_p, ru});
}

sycl::event sample_topk_topp_bf16(Context& ctx,
                                  const bf16* logits,
                                  int vocab_size,
                                  float inv_temperature,
                                  int top_k,
                                  float top_p,
                                  float random_u,
                                  int32_t* d_result,
                                  int32_t* out_topk_ids,
                                  float* out_topk_probs) {
    return sample_topk_topp_rows_bf16(
        ctx, logits, 1, vocab_size, inv_temperature, top_k, top_p,
        &random_u, d_result, out_topk_ids, out_topk_probs);
}

} // namespace aurex
