#include "aurex/ops_conv_pool.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/group_local_memory.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;
using f16 = sycl::half;

namespace {

// =========================================================================
// Activation Helpers (SYCL scalar & ESIMD SIMD16)
// =========================================================================

inline float sycl_apply_act(float x, int act_kind) noexcept {
    switch (act_kind) {
        case 1: // ReLU
            return x > 0.0f ? x : 0.0f;
        case 2: // SiLU
            return x / (1.0f + sycl::exp(-x));
        case 3: { // GELU (tanh approximation)
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            const float u = kSqrt2OverPi * (x + 0.044715f * x * x * x);
            return 0.5f * x * (1.0f + sycl::tanh(u));
        }
        case 4: { // GELUErf (exact)
            constexpr float kInvSqrt2 = 0.7071067811865475f;
            return 0.5f * x * (1.0f + sycl::erf(x * kInvSqrt2));
        }
        case 5: // Sigmoid
            return 1.0f / (1.0f + sycl::exp(-x));
        case 6: // Tanh
            return sycl::tanh(x);
        default: // None
            return x;
    }
}

template <int N>
SYCL_ESIMD_FUNCTION inline esimd_simd<float, N> esimd_safe_tanh(esimd_simd<float, N> u) {
    esimd_simd<float, N> a = esimd::abs(u);
    esimd_simd<float, N> e = esimd::exp(-2.0f * a);
    esimd_simd<float, N> t = (1.0f - e) / (1.0f + e);
    return esimd::merge(-t, t, u < 0.0f);
}

template <int N>
SYCL_ESIMD_FUNCTION inline esimd_simd<float, N> esimd_safe_sigmoid(esimd_simd<float, N> x) {
    // Stable sigmoid: for x >= 0: inv(1 + exp(-x)); for x < 0: exp(x) * inv(1 + exp(x))
    esimd_simd<float, N> ax = esimd::abs(x);
    esimd_simd<float, N> e = esimd::exp(-ax);
    esimd_simd<float, N> pos = esimd::inv(1.0f + e);
    esimd_simd<float, N> neg = e * pos;
    return esimd::merge(neg, pos, x < 0.0f);
}

SYCL_ESIMD_FUNCTION inline void conv_slm_fence_group() {
    esimd::fence<esimd::memory_kind::local, esimd::fence_flush_op::none, esimd::fence_scope::group>();
}

SYCL_ESIMD_FUNCTION inline void conv_sbar_signal() {
    sycl::ext::intel::experimental::esimd::split_barrier<
        sycl::ext::intel::experimental::esimd::split_barrier_action::signal>();
}

SYCL_ESIMD_FUNCTION inline void conv_sbar_wait() {
    sycl::ext::intel::experimental::esimd::split_barrier<
        sycl::ext::intel::experimental::esimd::split_barrier_action::wait>();
}

template <int N>
SYCL_ESIMD_FUNCTION inline void esimd_apply_act(esimd_simd<float, N>& v, int act_kind) {
    if (act_kind == 0) return;
    if (act_kind == 1) { // ReLU
        v = esimd::max<float>(v, 0.0f);
    } else if (act_kind == 2) { // SiLU
        v = v * esimd_safe_sigmoid<N>(v);
    } else if (act_kind == 3) { // GELU (tanh)
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        esimd_simd<float, N> u = kSqrt2OverPi * (v + 0.044715f * v * v * v);
        v = 0.5f * v * (1.0f + esimd_safe_tanh<N>(u));
    } else if (act_kind == 4) { // GELUErf (Abramowitz & Stegun 7.1.26, max err < 1.5e-7)
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        esimd_simd<float, N> a = esimd::abs(v) * kInvSqrt2;
        esimd_simd<float, N> t = 1.0f / (1.0f + 0.3275911f * a);
        esimd_simd<float, N> poly =
            t * (0.254829592f +
                 t * (-0.284496736f +
                      t * (1.421413741f +
                           t * (-1.453152027f + t * 1.061405429f))));
        esimd_simd<float, N> erf_abs = 1.0f - poly * esimd::exp(-(a * a));
        esimd_simd<float, N> erf_v = esimd::merge(-erf_abs, erf_abs, v < 0.0f);
        v = 0.5f * v * (1.0f + erf_v);
    } else if (act_kind == 5) { // Sigmoid
        v = esimd_safe_sigmoid<N>(v);
    } else if (act_kind == 6) { // Tanh
        v = esimd_safe_tanh<N>(v);
    }
}

inline int pack_act_flags(ActKind act, const TensorView* bias) noexcept {
    const bool has_bias = (bias != nullptr && bias->valid());
    return static_cast<int>(act) | (has_bias ? 16 : 0);
}

// =========================================================================
// ESIMD LSC Memory Helpers (Guaranteed send.ugm, send.dc0 == 0!)
// =========================================================================

constexpr esimd::properties kLscCachedProps{
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>};

constexpr esimd::properties kLscBlockProps{
    esimd::alignment<4>,
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>};

constexpr esimd::properties kLscStoreProps{
    esimd::cache_hint_L1<esimd::cache_hint::write_back>,
    esimd::cache_hint_L2<esimd::cache_hint::write_back>};

constexpr esimd::properties kLscBlockStoreProps{
    esimd::alignment<4>,
    esimd::cache_hint_L1<esimd::cache_hint::write_back>,
    esimd::cache_hint_L2<esimd::cache_hint::write_back>};

SYCL_ESIMD_FUNCTION inline esimd_simd<uint16_t, 32> esimd_lsc_gather_u16_32(
    const uint16_t* base,
    esimd_simd<int32_t, 32> elem_off,
    esimd::simd_mask<32> mask) {
    esimd_simd<int32_t, 32> safe_off = esimd::merge(elem_off, esimd_simd<int32_t, 32>(0), mask);
    esimd_simd<uint32_t, 32> byte_off = esimd::convert<uint32_t>(safe_off) * 2u;
    esimd_simd<uint16_t, 32> out;
    esimd_simd<uint16_t, 16> zero16(0);
    out.template select<16, 1>(0) = esimd::gather<uint16_t, 16>(
        base, byte_off.template select<16, 1>(0).read(),
        mask.template select<16, 1>(0), zero16, kLscCachedProps);
    out.template select<16, 1>(16) = esimd::gather<uint16_t, 16>(
        base, byte_off.template select<16, 1>(16).read(),
        mask.template select<16, 1>(16), zero16, kLscCachedProps);
    return out;
}

SYCL_ESIMD_FUNCTION inline esimd_simd<uint16_t, 32> esimd_lsc_load_row_u16_32(
    const uint16_t* base,
    int64_t row_off,
    int valid_elems) {
    if (valid_elems >= 32 && ((reinterpret_cast<uintptr_t>(base + row_off) & 3u) == 0)) {
        return esimd::block_load<uint16_t, 32>(base + row_off, kLscBlockProps);
    }
    if (valid_elems <= 0) {
        return esimd_simd<uint16_t, 32>(0);
    }
    esimd_simd<int32_t, 32> idx(0, 1);
    esimd::simd_mask<32> m = (idx < valid_elems);
    return esimd_lsc_gather_u16_32(base + row_off, idx, m);
}

SYCL_ESIMD_FUNCTION inline uint16_t esimd_lsc_load_scalar_u16(const uint16_t* ptr) {
    esimd_simd<uint32_t, 1> off(0u);
    esimd::simd_mask<1> m(1);
    esimd_simd<uint16_t, 1> z(0);
    return esimd::gather<uint16_t, 1>(ptr, off, m, z, kLscCachedProps)[0];
}

// =========================================================================
// PATH A1: BF16 1x1s1p0 Conv2D ESIMD Implicit-GEMM XMX dpasw<8,8>
//   Out[N, C_out, HW] = W[C_out, C_in] @ In[N, C_in, HW] + bias[C_out]
//   Geometries:
//     <128, 128, 8, 8>: WG=64, TM=16, TN=16, SLM=32,768 B
//     < 64, 128, 4, 8>: WG=32, TM=16, TN=16, SLM=24,576 B
//     < 64,  64, 8, 4>: WG=32, TM= 8, TN=16, SLM=16,384 B
// =========================================================================

template <typename T, int BM, int BN, int ThreadsM, int ThreadsN>
struct Conv2dBf16ImGemm1x1Kernel {
    const T* input;
    const T* weight;
    const T* bias;
    T* output;
    int N;
    int C_in;
    int C_out;
    int HW;
    int act_flags;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kBK = 32;
        constexpr int kDpasM = 8;
        constexpr int kDpasN = 8;
        constexpr int kDpasK = 16;
        constexpr int kWG = ThreadsM * ThreadsN;
        constexpr int kTM = BM / ThreadsM;       // 8 or 16
        constexpr int kTN = BN / ThreadsN;       // 16
        constexpr int kTmHalves = kTM / kDpasM;  // 1 or 2
        constexpr int kNacc = kTN / kDpasN;      // 2
        constexpr int kAKsteps = kBK / kDpasK;   // 2
        constexpr int kBNtiles = BN / kDpasN;    // 8 or 16
        constexpr int kBOpBytes = kDpasK * kDpasN * 2; // 256
        constexpr int kAStepBytes = BM * kDpasK * 2;
        constexpr int kABufBytes = kAKsteps * kAStepBytes;
        constexpr int kBBufBytes = kAKsteps * kBNtiles * kBOpBytes;
        constexpr int kStageBytes = kABufBytes + kBBufBytes;
        constexpr int kSlmBytes = 2 * kStageBytes;
        constexpr int kBChunks = BN / 32;        // 2 or 4
        constexpr int kBTasks = (16 * kBChunks) / kWG; // 1 or 2
        static_assert(BM / kWG == 2, "ARowsPerThread must be 2");
        static_assert(kBTasks == 1 || kBTasks == 2, "BTasks must be 1 or 2");
        static_assert(kSlmBytes <= 49152, "SLM must stay <= 49,152 B");

        esimd::slm_init<kSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int N_out = N * HW;
        const int grid_m = (C_out + BM - 1) / BM;
        const int grid_n = (N_out + BN - 1) / BN;
        const int swz = ((grid_m >= 8) && (grid_m % 8 == 0) && grid_n >= 16)
                            ? 8
                            : (((grid_m >= 4) && (grid_m % 4 == 0) && grid_n >= 8) ? 4 : 1);
        const int swz_band = swz * grid_n;
        const int bm = (swz == 1) ? (gid / grid_n) : ((gid / swz_band) * swz + (gid % swz_band) % swz);
        const int bn = (swz == 1) ? (gid % grid_n) : ((gid % swz_band) / swz);

        const int tid_m = tid / ThreadsN;
        const int tid_n = tid % ThreadsN;
        const int m_base = bm * BM;
        const int n_base = bn * BN;
        const int nk = (C_in + kBK - 1) / kBK;

        const uint16_t* w_u16 = reinterpret_cast<const uint16_t*>(weight);
        const uint16_t* in_u16 = reinterpret_cast<const uint16_t*>(input);
        uint16_t* out_u16 = reinterpret_cast<uint16_t*>(output);

        // Precompute B column coordinates ONCE before K-loop
        const int b_chunk = tid & (kBChunks - 1);
        const int b_i0 = tid / kBChunks;
        const int c_start = n_base + b_chunk * 32;
        const bool full_c = (c_start + 32 <= N_out);
        const bool same_batch = full_c && ((c_start / HW) == ((c_start + 31) / HW));
        const int batch0 = same_batch ? (c_start / HW) : 0;
        const int rem0 = same_batch ? (c_start - batch0 * HW) : 0;
        const int64_t batch0_base = static_cast<int64_t>(batch0) * C_in * HW + rem0;

        esimd_simd<int32_t, 32> col_idx(c_start, 1);
        esimd::simd_mask<32> col_mask = (col_idx < N_out);
        esimd_simd<int32_t, 32> c_safe = esimd::merge(col_idx, esimd_simd<int32_t, 32>(0), col_mask);
        esimd_simd<int32_t, 32> v_n = c_safe / HW;
        esimd_simd<int32_t, 32> v_rem = c_safe - v_n * HW;
        esimd_simd<int32_t, 32> v_n_base = v_n * (C_in * HW) + v_rem;

        const int r0 = m_base + tid * 2;
        const int r1 = r0 + 1;

        esimd_simd<uint16_t, 32> a_r0, a_r1;
        esimd_simd<uint16_t, 32> b_lo[kBTasks], b_hi[kBTasks];

        auto load_b_ic = [&](int ic) SYCL_ESIMD_FUNCTION -> esimd_simd<uint16_t, 32> {
            if (ic >= C_in) return esimd_simd<uint16_t, 32>(0);
            if (same_batch) {
                const int64_t off = batch0_base + static_cast<int64_t>(ic) * HW;
                if ((off & 1) == 0) {
                    return esimd::block_load<uint16_t, 32>(in_u16 + off, kLscBlockProps);
                }
            }
            esimd_simd<int32_t, 32> elem_off = v_n_base + ic * HW;
            return esimd_lsc_gather_u16_32(in_u16, elem_off, col_mask);
        };

        auto stage_load = [&](int kt) SYCL_ESIMD_FUNCTION {
            const int k0 = kt * kBK;
            const int valid_k = (k0 + kBK <= C_in) ? kBK : (C_in - k0);
            a_r0 = (r0 < C_out) ? esimd_lsc_load_row_u16_32(w_u16, static_cast<int64_t>(r0) * C_in + k0, valid_k)
                                : esimd_simd<uint16_t, 32>(0);
            a_r1 = (r1 < C_out) ? esimd_lsc_load_row_u16_32(w_u16, static_cast<int64_t>(r1) * C_in + k0, valid_k)
                                : esimd_simd<uint16_t, 32>(0);
#pragma unroll
            for (int t = 0; t < kBTasks; ++t) {
                const int b_i = b_i0 + t * (16 / kBTasks);
                const int bk0 = k0 + 2 * b_i;
                b_lo[t] = load_b_ic(bk0);
                b_hi[t] = load_b_ic(bk0 + 1);
            }
        };

        auto stage_store = [&](int buf) SYCL_ESIMD_FUNCTION {
            const int a_base = buf * kStageBytes;
            const int b_base = a_base + kABufBytes;
            esimd_simd<uint16_t, 32> ak0, ak1;
            ak0.template select<16, 1>(0) = a_r0.template select<16, 1>(0);
            ak0.template select<16, 1>(16) = a_r1.template select<16, 1>(0);
            ak1.template select<16, 1>(0) = a_r0.template select<16, 1>(16);
            ak1.template select<16, 1>(16) = a_r1.template select<16, 1>(16);
            esimd::slm_block_store<uint16_t, 32>(a_base + tid * 64, ak0);
            esimd::slm_block_store<uint16_t, 32>(a_base + kAStepBytes + tid * 64, ak1);

#pragma unroll
            for (int t = 0; t < kBTasks; ++t) {
                const int b_i = b_i0 + t * (16 / kBTasks);
                const int b_kstep = b_i >> 3;
                const int b_i_in = b_i & 7;
                const int b_tile_base =
                    (b_kstep * kBNtiles + b_chunk * 4) * kBOpBytes + b_i_in * 32;
                esimd_simd<uint16_t, 64> b_pack;
                b_pack.template select<32, 2>(0) = b_lo[t];
                b_pack.template select<32, 2>(1) = b_hi[t];
                esimd_simd<uint32_t, 32> b32 = b_pack.template bit_cast_view<uint32_t>();
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    esimd::slm_block_store<uint32_t, 8>(
                        b_base + b_tile_base + q * kBOpBytes,
                        b32.template select<8, 1>(q * 8).read());
                }
            }
        };

        esimd_simd<float, 64> acc[kTmHalves][kNacc];
#pragma unroll
        for (int h = 0; h < kTmHalves; ++h)
#pragma unroll
            for (int i = 0; i < kNacc; ++i) acc[h][i] = 0.0f;

        const int a_tid_off = (tid_m * kTM) * 32 + (tid & 1) * 128;

        auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
            const int a_base = cur * kStageBytes;
            const int b_base = a_base + kABufBytes;
#pragma unroll
            for (int kstep = 0; kstep < kAKsteps; ++kstep) {
                const int t0 = (kstep * kBNtiles + tid_n * 2 + 0) * kBOpBytes;
                const int t1 = (kstep * kBNtiles + tid_n * 2 + 1) * kBOpBytes;
                esimd_simd<T, 128> b0 = esimd::slm_block_load<T, 128>(b_base + t0);
                esimd_simd<T, 128> b1 = esimd::slm_block_load<T, 128>(b_base + t1);
#pragma unroll
                for (int h = 0; h < kTmHalves; ++h) {
                    esimd_simd<T, 64> a_half = esimd::slm_block_load<T, 64>(
                        a_base + kstep * kAStepBytes + a_tid_off + h * 256);
                    acc[h][0] = esimd::xmx::dpasw<8, 8, float>(acc[h][0], b0, a_half);
                    acc[h][1] = esimd::xmx::dpasw<8, 8, float>(acc[h][1], b1, a_half);
                }
            }
        };

        stage_load(0);
        stage_store(0);
        esimd::barrier();
        for (int kt = 0; kt < nk - 1; ++kt) {
            const int cur = kt & 1;
            stage_load(kt + 1);
            compute_stage(cur);
            stage_store(cur ^ 1);
            esimd::barrier();
        }
        compute_stage((nk - 1) & 1);

        // Epilogue: bias[oc] + act + coalesced NCHW store
        const int row0 = m_base + tid_m * kTM;
        const int col0 = n_base + tid_n * 16;
        const bool has_bias = (act_flags & 16) != 0;
        const int act_kind = act_flags & 15;

        const bool full_c16 = (col0 + 16 <= N_out);
        const bool same_n16 = full_c16 && ((col0 / HW) == ((col0 + 15) / HW));
        const int out_n0 = same_n16 ? (col0 / HW) : 0;
        const int out_rem0 = same_n16 ? (col0 - out_n0 * HW) : 0;

        esimd_simd<int32_t, 16> oc_idx(col0, 1);
        esimd::simd_mask<16> out_mask = (oc_idx < N_out);
        esimd_simd<int32_t, 16> oc_safe = esimd::merge(oc_idx, esimd_simd<int32_t, 16>(0), out_mask);
        esimd_simd<int32_t, 16> out_vn = oc_safe / HW;
        esimd_simd<int32_t, 16> out_vrem = oc_safe - out_vn * HW;
        esimd_simd<int32_t, 16> out_vbase = out_vn * (C_out * HW) + out_vrem;

        const uint16_t* bias_u16 = reinterpret_cast<const uint16_t*>(bias);

#pragma unroll
        for (int h = 0; h < kTmHalves; ++h) {
#pragma unroll
            for (int m = 0; m < kDpasM; ++m) {
                const int r = row0 + h * kDpasM + m;
                if (r < C_out) {
                    esimd_simd<float, 16> row16;
                    row16.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
                    row16.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
                    if (has_bias) {
                        const uint16_t b_raw = esimd_lsc_load_scalar_u16(bias_u16 + r);
                        row16 += static_cast<float>(sycl::bit_cast<T>(b_raw));
                    }
                    esimd_apply_act<16>(row16, act_kind);
                    esimd_simd<T, 16> out16 = esimd::convert<T>(row16);
                    if (same_n16) {
                        const int64_t off = (static_cast<int64_t>(out_n0) * C_out + r) * HW + out_rem0;
                        if ((off & 1) == 0) {
                            esimd::block_store<T, 16>(output + off, out16, kLscBlockStoreProps);
                            continue;
                        }
                    }
                    esimd_simd<uint32_t, 16> byte_off =
                        esimd::convert<uint32_t>(out_vbase + r * HW) * 2u;
                    esimd_simd<uint16_t, 16> out16_u16 = out16.template bit_cast_view<uint16_t>();
                    esimd::scatter<uint16_t, 16>(out_u16, byte_off, out16_u16, out_mask, kLscStoreProps);
                }
            }
        }
    }
};

// =========================================================================
// PATH A1.5: Specialized 3x3s1p1 BF16 Conv2D ESIMD XMX dpasw<8,8> (W % 16 == 0)
//   Zero gathers (100% 32B UGM block_load), paired kw=(0,1)/(1,2) single-load reuse,
//   TM=16, TN=24 (12 dpasw / K=32), SLM <= 40,960 B <= 49,152 B.
// =========================================================================

template <typename T, int BM, int BN, int ThreadsM, int ThreadsN>
struct Conv2dBf16Xmx3x3S1P1Kernel {
    const T* input;
    const T* weight;
    const T* bias;
    T* output;
    int N;
    int C_in;
    int H;
    int W;
    int C_out;
    int act_flags;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kBK = 32;
        constexpr int kDpasM = 8;
        constexpr int kDpasN = 8;
        constexpr int kDpasK = 16;
        constexpr int kWG = ThreadsM * ThreadsN;      // 32 or 64
        constexpr int kTM = BM / ThreadsM;            // 16
        constexpr int kTN = BN / ThreadsN;            // 24
        constexpr int kTmHalves = kTM / kDpasM;       // 2
        constexpr int kNacc = kTN / kDpasN;           // 3
        constexpr int kAKsteps = kBK / kDpasK;        // 2
        constexpr int kBNtiles = BN / kDpasN;         // 24
        constexpr int kBOpBytes = kDpasK * kDpasN * 2; // 256
        constexpr int kAStepBytes = BM * kDpasK * 2;
        constexpr int kABufBytes = kAKsteps * kAStepBytes;
        constexpr int kBBufBytes = kAKsteps * kBNtiles * kBOpBytes; // 12288
        constexpr int kStageBytes = kABufBytes + kBBufBytes;
        constexpr int kSlmBytes = 2 * kStageBytes;
        constexpr int kBTasks = 64 / kWG;             // 1 (WG=64) or 2 (WG=32)
        static_assert(BM / kWG == 2, "ARowsPerThread must be 2");
        static_assert(BN == 192 && kNacc == 3, "BN must be 192, TN=24");
        static_assert(kBTasks == 1 || kBTasks == 2, "BTasks must be 1 or 2");
        static_assert(kSlmBytes <= 49152, "SLM must stay <= 49,152 B");

        esimd::slm_init<kSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int HW = H * W;
        const int N_out = N * HW;
        const int K_gemm = C_in * 9;

        const int grid_m = (C_out + BM - 1) / BM;
        const int grid_n = (N_out + BN - 1) / BN;
        const int swz = ((grid_m >= 4) && (grid_m % 4 == 0) && grid_n >= 8)
                            ? 4
                            : (((grid_m >= 2) && (grid_m % 2 == 0) && grid_n >= 8) ? 2 : 1);
        const int swz_band = swz * grid_n;
        const int bm = (swz == 1) ? (gid / grid_n) : ((gid / swz_band) * swz + (gid % swz_band) % swz);
        const int bn = (swz == 1) ? (gid % grid_n) : ((gid % swz_band) / swz);

        const int tid_m = tid / ThreadsN;
        const int tid_n = tid % ThreadsN;
        const int m_base = bm * BM;
        const int n_base = bn * BN;
        const int nk = (K_gemm + kBK - 1) / kBK;

        const uint16_t* w_u16 = reinterpret_cast<const uint16_t*>(weight);
        const uint16_t* in_u16 = reinterpret_cast<const uint16_t*>(input);
        uint16_t* out_u16 = reinterpret_cast<uint16_t*>(output);

        // 4 column-groups x 3 16-col chunks = 12 chunks = 192 cols (100% same-row because W%16==0!)
        const int b_grp = tid & 3;
        const int b_i0 = tid >> 2; // 0..15 (WG=64) or 0..7 (WG=32)

        int ch_oh[3], ch_ow[3];
        const uint16_t* in_q_base[3];
        bool ch_valid[3];
#pragma unroll
        for (int q = 0; q < 3; ++q) {
            const int c0 = n_base + b_grp * 48 + q * 16;
            ch_valid[q] = (c0 < N_out);
            const int cs = ch_valid[q] ? c0 : 0;
            const int ch_n = cs / HW;
            const int rem = cs - ch_n * HW;
            ch_oh[q] = rem / W;
            ch_ow[q] = rem - ch_oh[q] * W;
            in_q_base[q] = in_u16 + (static_cast<int64_t>(ch_n) * C_in * H + (ch_oh[q] - 1)) * W + ch_ow[q];
        }

        // Track (ic, kh, kw) for 3x3 (KHW=9, step +32 = 3*9 + 5 -> step_ic=3, step_kh=1, step_kw=2)
        int t_ic[kBTasks], t_kh[kBTasks], t_kw[kBTasks];
#pragma unroll
        for (int t = 0; t < kBTasks; ++t) {
            const int bk_init = 2 * (b_i0 + t * (16 / kBTasks));
            t_ic[t] = bk_init / 9;
            const int rem = bk_init - t_ic[t] * 9;
            t_kh[t] = rem / 3;
            t_kw[t] = rem - t_kh[t] * 3;
        }

        const int r0 = m_base + tid * 2;
        const int r1 = r0 + 1;
        const uint16_t* a_ptr0 = w_u16 + static_cast<int64_t>(r0) * K_gemm;
        const uint16_t* a_ptr1 = w_u16 + static_cast<int64_t>(r1) * K_gemm;
        const bool a_even = ((K_gemm & 1) == 0) && ((reinterpret_cast<uintptr_t>(w_u16) & 3u) == 0);

        esimd_simd<uint16_t, 32> a_r0, a_r1;
        esimd_simd<uint16_t, 16> b_lo[kBTasks][3], b_hi[kBTasks][3];

        auto load_single_16 = [&](int q, int ic, int kh, int kw) SYCL_ESIMD_FUNCTION -> esimd_simd<uint16_t, 16> {
            const int ih = ch_oh[q] - 1 + kh;
            if (!ch_valid[q] || ic >= C_in || ih < 0 || ih >= H) {
                return esimd_simd<uint16_t, 16>(0);
            }
            const int ow0 = ch_ow[q];
            const uint16_t* rp = in_q_base[q] + static_cast<int64_t>(ic * H + kh) * W;
            esimd_simd<uint16_t, 16> v = esimd::block_load<uint16_t, 16>(rp, kLscBlockProps);
            if (kw == 1) return v;
            esimd_simd<uint16_t, 16> out;
            if (kw == 0) {
                out.template select<15, 1>(1) = v.template select<15, 1>(0);
                if (ow0 > 0) {
                    const uint32_t w32 = esimd::block_load<uint32_t, 1>(
                        reinterpret_cast<const uint32_t*>(rp - 2), kLscBlockProps)[0];
                    out[0] = static_cast<uint16_t>(w32 >> 16);
                } else {
                    out[0] = 0;
                }
            } else {
                out.template select<15, 1>(0) = v.template select<15, 1>(1);
                if (ow0 + 16 < W) {
                    const uint32_t w32 = esimd::block_load<uint32_t, 1>(
                        reinterpret_cast<const uint32_t*>(rp + 16), kLscBlockProps)[0];
                    out[15] = static_cast<uint16_t>(w32 & 0xFFFFu);
                } else {
                    out[15] = 0;
                }
            }
            return out;
        };

        auto stage_load = [&](int kt) SYCL_ESIMD_FUNCTION {
            const int k0 = kt * kBK;
            if (k0 + kBK <= K_gemm && a_even) {
                a_r0 = (r0 < C_out) ? esimd::block_load<uint16_t, 32>(a_ptr0 + k0, kLscBlockProps)
                                    : esimd_simd<uint16_t, 32>(0);
                a_r1 = (r1 < C_out) ? esimd::block_load<uint16_t, 32>(a_ptr1 + k0, kLscBlockProps)
                                    : esimd_simd<uint16_t, 32>(0);
            } else {
                const int valid_k = K_gemm - k0;
                a_r0 = (r0 < C_out) ? esimd_lsc_load_row_u16_32(a_ptr0, k0, valid_k)
                                    : esimd_simd<uint16_t, 32>(0);
                a_r1 = (r1 < C_out) ? esimd_lsc_load_row_u16_32(a_ptr1, k0, valid_k)
                                    : esimd_simd<uint16_t, 32>(0);
            }

#pragma unroll
            for (int t = 0; t < kBTasks; ++t) {
                const int ic0 = t_ic[t], kh0 = t_kh[t], kw0 = t_kw[t];
                if (kw0 == 0) {
                    esimd_simd<uint16_t, 16> v[3];
                    uint32_t edge[3];
                    bool ok[3];
                    const int64_t row_step = static_cast<int64_t>(ic0 * H + kh0) * W;
#pragma unroll
                    for (int q = 0; q < 3; ++q) {
                        const int ih = ch_oh[q] - 1 + kh0;
                        ok[q] = ch_valid[q] && ic0 < C_in && ih >= 0 && ih < H;
                        if (ok[q]) {
                            const uint16_t* rp = in_q_base[q] + row_step;
                            v[q] = esimd::block_load<uint16_t, 16>(rp, kLscBlockProps);
                            edge[q] = (ch_ow[q] > 0)
                                          ? esimd::block_load<uint32_t, 1>(
                                                reinterpret_cast<const uint32_t*>(rp - 2), kLscBlockProps)[0]
                                          : 0u;
                        } else {
                            v[q] = 0;
                            edge[q] = 0u;
                        }
                    }
#pragma unroll
                    for (int q = 0; q < 3; ++q) {
                        b_hi[t][q] = v[q];
                        esimd_simd<uint16_t, 16> lo;
                        lo.template select<15, 1>(1) = v[q].template select<15, 1>(0);
                        lo[0] = (ok[q] && ch_ow[q] > 0) ? static_cast<uint16_t>(edge[q] >> 16) : 0;
                        b_lo[t][q] = lo;
                    }
                } else if (kw0 == 1) {
                    esimd_simd<uint16_t, 16> v[3];
                    uint32_t edge[3];
                    bool ok[3];
                    const int64_t row_step = static_cast<int64_t>(ic0 * H + kh0) * W;
#pragma unroll
                    for (int q = 0; q < 3; ++q) {
                        const int ih = ch_oh[q] - 1 + kh0;
                        ok[q] = ch_valid[q] && ic0 < C_in && ih >= 0 && ih < H;
                        if (ok[q]) {
                            const uint16_t* rp = in_q_base[q] + row_step;
                            v[q] = esimd::block_load<uint16_t, 16>(rp, kLscBlockProps);
                            edge[q] = (ch_ow[q] + 16 < W)
                                          ? esimd::block_load<uint32_t, 1>(
                                                reinterpret_cast<const uint32_t*>(rp + 16), kLscBlockProps)[0]
                                          : 0u;
                        } else {
                            v[q] = 0;
                            edge[q] = 0u;
                        }
                    }
#pragma unroll
                    for (int q = 0; q < 3; ++q) {
                        b_lo[t][q] = v[q];
                        esimd_simd<uint16_t, 16> hi;
                        hi.template select<15, 1>(0) = v[q].template select<15, 1>(1);
                        hi[15] = (ok[q] && ch_ow[q] + 16 < W) ? static_cast<uint16_t>(edge[q] & 0xFFFFu) : 0;
                        b_hi[t][q] = hi;
                    }
                } else {
                    int kh1 = kh0 + 1, ic1 = ic0;
                    if (kh1 >= 3) { kh1 = 0; ic1 += 1; }
#pragma unroll
                    for (int q = 0; q < 3; ++q) {
                        b_lo[t][q] = load_single_16(q, ic0, kh0, 2);
                        b_hi[t][q] = load_single_16(q, ic1, kh1, 0);
                    }
                }

                // Advance (ic, kh, kw) by +32 = 3*9 + 5 (step_ic=3, step_kh=1, step_kw=2)
                int nkw = kw0 + 2;
                int nkh = kh0 + 1;
                int nic = ic0 + 3;
                if (nkw >= 3) { nkw -= 3; nkh += 1; }
                if (nkh >= 3) { nkh -= 3; nic += 1; }
                t_ic[t] = nic;
                t_kh[t] = nkh;
                t_kw[t] = nkw;
            }
        };

        auto stage_store = [&](int buf) SYCL_ESIMD_FUNCTION {
            const int a_base = buf * kStageBytes;
            const int b_base = a_base + kABufBytes;
            esimd_simd<uint16_t, 32> ak0, ak1;
            ak0.template select<16, 1>(16) = a_r1.template select<16, 1>(0);
            ak0.template select<16, 1>(0)  = a_r0.template select<16, 1>(0);
            ak1.template select<16, 1>(16) = a_r1.template select<16, 1>(16);
            ak1.template select<16, 1>(0)  = a_r0.template select<16, 1>(16);
            esimd::slm_block_store<uint16_t, 32>(a_base + tid * 64, ak0);
            esimd::slm_block_store<uint16_t, 32>(a_base + kAStepBytes + tid * 64, ak1);

#pragma unroll
            for (int t = 0; t < kBTasks; ++t) {
                const int b_i = b_i0 + t * (16 / kBTasks);
                const int b_kstep = b_i >> 3;
                const int b_i_in = b_i & 7;
                const int b_tile_base =
                    (b_kstep * kBNtiles + b_grp * 6) * kBOpBytes + b_i_in * 32;
#pragma unroll
                for (int q = 0; q < 3; ++q) {
                    esimd_simd<uint16_t, 32> bp;
                    bp.template select<16, 2>(1) = b_hi[t][q];
                    bp.template select<16, 2>(0) = b_lo[t][q];
                    esimd_simd<uint32_t, 16> b32 = bp.template bit_cast_view<uint32_t>();
                    esimd::slm_block_store<uint32_t, 8>(
                        b_base + b_tile_base + (q * 2 + 0) * kBOpBytes,
                        b32.template select<8, 1>(0).read());
                    esimd::slm_block_store<uint32_t, 8>(
                        b_base + b_tile_base + (q * 2 + 1) * kBOpBytes,
                        b32.template select<8, 1>(8).read());
                }
            }
        };

        esimd_simd<float, 64> acc[kTmHalves][kNacc];
#pragma unroll
        for (int h = 0; h < kTmHalves; ++h)
#pragma unroll
            for (int i = 0; i < kNacc; ++i) acc[h][i] = 0.0f;

        const int a_tid_off = (tid_m * kTM) * 32 + (tid & 1) * 128;

        auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
            const int a_base = cur * kStageBytes;
            const int b_base = a_base + kABufBytes;
#pragma unroll
            for (int kstep = 0; kstep < kAKsteps; ++kstep) {
                const int tb0 = (kstep * kBNtiles + tid_n * 3) * kBOpBytes;
                esimd_simd<T, 128> b0 = esimd::slm_block_load<T, 128>(b_base + tb0 + 0 * kBOpBytes);
                esimd_simd<T, 128> b1 = esimd::slm_block_load<T, 128>(b_base + tb0 + 1 * kBOpBytes);
                esimd_simd<T, 128> b2 = esimd::slm_block_load<T, 128>(b_base + tb0 + 2 * kBOpBytes);
                esimd_simd<T, 64> a0 = esimd::slm_block_load<T, 64>(
                    a_base + kstep * kAStepBytes + a_tid_off);
                esimd_simd<T, 64> a1 = esimd::slm_block_load<T, 64>(
                    a_base + kstep * kAStepBytes + a_tid_off + 256);
                acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
                acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
                acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], b2, a0);
                acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
                acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], b2, a1);
                acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
            }
        };

        stage_load(0);
        stage_store(0);
        esimd::barrier();
        for (int kt = 0; kt < nk - 1; ++kt) {
            const int cur = kt & 1;
            stage_load(kt + 1);
            compute_stage(cur);
            stage_store(cur ^ 1);
            esimd::barrier();
        }
        compute_stage((nk - 1) & 1);

        // Epilogue: bias[oc] + act + fast 16+8 coalesced NCHW writeback
        const int row0 = m_base + tid_m * kTM;
        const int col0 = n_base + tid_n * 24;
        const bool has_bias = (act_flags & 16) != 0;
        const int act_kind = act_flags & 15;

        const bool full_c24 = (col0 + 24 <= N_out);
        const bool same_n24 = full_c24 && ((col0 / HW) == ((col0 + 23) / HW));
        const int out_n0 = same_n24 ? (col0 / HW) : 0;
        const int out_rem0 = same_n24 ? (col0 - out_n0 * HW) : 0;

        esimd_simd<int32_t, 16> oc_idx0(col0, 1);
        esimd::simd_mask<16> out_m0 = (oc_idx0 < N_out);
        esimd_simd<int32_t, 16> oc_s0 = esimd::merge(oc_idx0, esimd_simd<int32_t, 16>(0), out_m0);
        esimd_simd<int32_t, 16> out_vn0 = oc_s0 / HW;
        esimd_simd<int32_t, 16> out_vb0 = out_vn0 * (C_out * HW) + (oc_s0 - out_vn0 * HW);

        esimd_simd<int32_t, 8> oc_idx1(col0 + 16, 1);
        esimd::simd_mask<8> out_m1 = (oc_idx1 < N_out);
        esimd_simd<int32_t, 8> oc_s1 = esimd::merge(oc_idx1, esimd_simd<int32_t, 8>(0), out_m1);
        esimd_simd<int32_t, 8> out_vn1 = oc_s1 / HW;
        esimd_simd<int32_t, 8> out_vb1 = out_vn1 * (C_out * HW) + (oc_s1 - out_vn1 * HW);

        const uint16_t* bias_u16 = reinterpret_cast<const uint16_t*>(bias);

#pragma unroll
        for (int h = 0; h < kTmHalves; ++h) {
#pragma unroll
            for (int m = 0; m < kDpasM; ++m) {
                const int r = row0 + h * kDpasM + m;
                if (r < C_out) {
                    esimd_simd<float, 16> row16;
                    row16.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
                    row16.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
                    esimd_simd<float, 8> row8 = acc[h][2].template select<8, 1>(m * 8);
                    if (has_bias) {
                        const float bv = static_cast<float>(sycl::bit_cast<T>(esimd_lsc_load_scalar_u16(bias_u16 + r)));
                        row16 += bv;
                        row8 += bv;
                    }
                    esimd_apply_act<16>(row16, act_kind);
                    esimd_apply_act<8>(row8, act_kind);
                    esimd_simd<T, 16> out16 = esimd::convert<T>(row16);
                    esimd_simd<T, 8> out8 = esimd::convert<T>(row8);
                    if (same_n24) {
                        const int64_t off = (static_cast<int64_t>(out_n0) * C_out + r) * HW + out_rem0;
                        esimd::block_store<T, 16>(output + off, out16, kLscBlockStoreProps);
                        esimd::block_store<T, 8>(output + off + 16, out8, kLscBlockStoreProps);
                    } else {
                        esimd_simd<uint32_t, 16> bo0 = esimd::convert<uint32_t>(out_vb0 + r * HW) * 2u;
                        esimd::scatter<uint16_t, 16>(out_u16, bo0, out16.template bit_cast_view<uint16_t>(), out_m0, kLscStoreProps);
                        esimd_simd<uint32_t, 8> bo1 = esimd::convert<uint32_t>(out_vb1 + r * HW) * 2u;
                        esimd::scatter<uint16_t, 8>(out_u16, bo1, out8.template bit_cast_view<uint16_t>(), out_m1, kLscStoreProps);
                    }
                }
            }
        }
    }
};

// =========================================================================
// PATH A1-G256: High-Occupancy GRF=256 BF16 3x3s1p1 Conv2D ESIMD XMX dpasw<8,8>
//   WG=32 (4x8), BK=32, BN=128, BM=128 (SLM=32KB) or BM=64 (SLM=24KB) -> 2 WG/DSS!
//   Coalesced 32-elem (64B) input loads when same_row32, paired (kw=0,1)/(kw=1,2),
//   split_barrier double-buffered prefetch, 0-dummy dpasw schedule, zero scatter!
// =========================================================================

template <int BM>
struct Conv2dBf16Xmx3x3S1P1Grf256Kernel {
    const bf16* input;
    const bf16* weight;
    const bf16* bias;
    bf16* output;
    int N;
    int C_in;
    int H;
    int W;
    int C_out;
    int act_flags;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kBN = 128;
        constexpr int kBK = 32;
        constexpr int kDpasM = 8;
        constexpr int kDpasN = 8;
        constexpr int kDpasK = 16;
        constexpr int kThreadsM = 4;
        constexpr int kThreadsN = 8;
        constexpr int kWG = kThreadsM * kThreadsN;    // 32
        constexpr int kTM = BM / kThreadsM;           // 32 (BM=128) or 16 (BM=64)
        constexpr int kTN = kBN / kThreadsN;          // 16
        constexpr int kTmHalves = kTM / kDpasM;       // 4 or 2
        constexpr int kNacc = kTN / kDpasN;           // 2
        constexpr int kARows = BM / kWG;              // 4 or 2
        constexpr int kAKsteps = kBK / kDpasK;        // 2
        constexpr int kBNtiles = kBN / kDpasN;        // 16
        constexpr int kBOpBytes = kDpasK * kDpasN * 2; // 256
        constexpr int kAStepBytes = BM * kDpasK * 2;   // 4096 (BM=128) or 2048 (BM=64)
        constexpr int kABufBytes = kAKsteps * kAStepBytes;
        constexpr int kBBufBytes = kAKsteps * kBNtiles * kBOpBytes; // 8192
        constexpr int kStageBytes = kABufBytes + kBBufBytes;        // 16384 or 12288
        constexpr int kSlmBytes = 2 * kStageBytes;                  // 32768 or 24576
        static_assert(BM == 128 || BM == 64, "BM must be 128 or 64");
        static_assert(kSlmBytes <= 32768, "SLM must stay <= 32KB for 2 WG/DSS");

        esimd::slm_init<kSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int HW = H * W;
        const int N_out = N * HW;
        const int K_gemm = C_in * 9;

        const int grid_m = (C_out + BM - 1) / BM;
        const int grid_n = (N_out + kBN - 1) / kBN;
        const int swz = ((grid_m >= 4) && (grid_m % 4 == 0) && grid_n >= 8)
                            ? 4
                            : (((grid_m >= 2) && (grid_m % 2 == 0) && grid_n >= 8) ? 2 : 1);
        const int swz_band = swz * grid_n;
        const int bm = (swz == 1) ? (gid / grid_n) : ((gid / swz_band) * swz + (gid % swz_band) % swz);
        const int bn = (swz == 1) ? (gid % grid_n) : ((gid % swz_band) / swz);

        const int tid_m = tid >> 3; // 0..3
        const int tid_n = tid & 7;  // 0..7
        const int m_base = bm * BM;
        const int n_base = bn * kBN;
        const int nk = (K_gemm + kBK - 1) / kBK;

        const uint16_t* w_u16 = reinterpret_cast<const uint16_t*>(weight);
        const uint16_t* in_u16 = reinterpret_cast<const uint16_t*>(input);

        // 4 32-col chunks x 16 k-pairs = 64 tasks across 32 threads -> 2 tasks/thread (kstep=0 & kstep=1)
        const int b_chunk32 = tid & 3;
        const int b_i0 = tid >> 2; // 0..7
        const int c0 = n_base + b_chunk32 * 32;
        const int c1 = c0 + 16;
        const bool v0 = (c0 < N_out);
        const bool v1 = (c1 < N_out);
        const int c0s = v0 ? c0 : 0;
        const int c1s = v1 ? c1 : 0;
        const int n0_ = c0s / HW;
        const int r0_ = c0s - n0_ * HW;
        const int oh0 = r0_ / W;
        const int ow0 = r0_ - oh0 * W;
        const int n1_ = c1s / HW;
        const int r1_ = c1s - n1_ * HW;
        const int oh1 = r1_ / W;
        const int ow1 = r1_ - oh1 * W;
        const bool fast32 = v0 && v1 && (ow0 + 32 <= W);
        const uint16_t* in_p0 = in_u16 + (static_cast<int64_t>(n0_) * C_in * H + (oh0 - 1)) * W + ow0;
        const uint16_t* in_p1 = in_u16 + (static_cast<int64_t>(n1_) * C_in * H + (oh1 - 1)) * W + ow1;

        int t_ic[2], t_kh[2], t_kw[2];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int bk = 2 * (b_i0 + t * 8);
            const int ic = bk / 9;
            const int rem = bk - ic * 9;
            t_ic[t] = ic;
            t_kh[t] = rem / 3;
            t_kw[t] = rem - t_kh[t] * 3;
        }

        const int a_row0 = m_base + tid * kARows;
        const uint16_t* a_ptr[kARows];
        bool a_ok[kARows];
#pragma unroll
        for (int ar = 0; ar < kARows; ++ar) {
            a_ok[ar] = (a_row0 + ar < C_out);
            a_ptr[ar] = w_u16 + static_cast<int64_t>(a_row0 + ar) * K_gemm;
        }
        const bool a_even_stride = ((K_gemm & 1) == 0);

        constexpr esimd::properties props_a64{
            esimd::alignment<4>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_b32{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        auto load_half16 = [&](bool valid, int oh, int ow, const uint16_t* base_p,
                               int ic, int kh, int kw) SYCL_ESIMD_FUNCTION -> esimd_simd<uint16_t, 16> {
            const int ih = oh - 1 + kh;
            if (!valid || ic >= C_in || ih < 0 || ih >= H) return esimd_simd<uint16_t, 16>(0);
            const uint16_t* rp = base_p + static_cast<int64_t>(ic * H + kh) * W;
            esimd_simd<uint16_t, 16> v = esimd::block_load<uint16_t, 16>(rp, props_b32);
            if (kw == 1) return v;
            esimd_simd<uint16_t, 16> out;
            if (kw == 0) {
                out.template select<15, 1>(1) = v.template select<15, 1>(0);
                out[0] = (ow > 0) ? static_cast<uint16_t>(
                                        esimd::block_load<uint32_t, 1>(
                                            reinterpret_cast<const uint32_t*>(rp - 2), kLscBlockProps)[0] >> 16)
                                  : 0;
            } else {
                out.template select<15, 1>(0) = v.template select<15, 1>(1);
                out[15] = (ow + 16 < W) ? static_cast<uint16_t>(
                                              esimd::block_load<uint32_t, 1>(
                                                  reinterpret_cast<const uint32_t*>(rp + 16), kLscBlockProps)[0] & 0xFFFFu)
                                        : 0;
            }
            return out;
        };

        auto load_single32 = [&](int ic, int kh, int kw) SYCL_ESIMD_FUNCTION -> esimd_simd<uint16_t, 32> {
            if (fast32) {
                const int ih = oh0 - 1 + kh;
                if (ic >= C_in || ih < 0 || ih >= H) return esimd_simd<uint16_t, 32>(0);
                const uint16_t* rp = in_p0 + static_cast<int64_t>(ic * H + kh) * W;
                esimd_simd<uint16_t, 32> v = esimd::block_load<uint16_t, 32>(rp, props_b32);
                if (kw == 1) return v;
                esimd_simd<uint16_t, 32> out;
                if (kw == 0) {
                    out.template select<31, 1>(1) = v.template select<31, 1>(0);
                    out[0] = (ow0 > 0) ? static_cast<uint16_t>(
                                             esimd::block_load<uint32_t, 1>(
                                                 reinterpret_cast<const uint32_t*>(rp - 2), kLscBlockProps)[0] >> 16)
                                       : 0;
                } else {
                    out.template select<31, 1>(0) = v.template select<31, 1>(1);
                    out[31] = (ow0 + 32 < W) ? static_cast<uint16_t>(
                                                   esimd::block_load<uint32_t, 1>(
                                                       reinterpret_cast<const uint32_t*>(rp + 32), kLscBlockProps)[0] & 0xFFFFu)
                                             : 0;
                }
                return out;
            }
            esimd_simd<uint16_t, 32> out;
            out.template select<16, 1>(0)  = load_half16(v0, oh0, ow0, in_p0, ic, kh, kw);
            out.template select<16, 1>(16) = load_half16(v1, oh1, ow1, in_p1, ic, kh, kw);
            return out;
        };

        auto stage_load = [&](int kt,
                              esimd_simd<uint16_t, 32> (&ar)[kARows],
                              esimd_simd<uint16_t, 32> (&blo)[2],
                              esimd_simd<uint16_t, 32> (&bhi)[2]) SYCL_ESIMD_FUNCTION {
            const int k0 = kt * kBK;
            const bool full_k = (k0 + kBK <= K_gemm);
            if (full_k && a_even_stride) {
#pragma unroll
                for (int r = 0; r < kARows; ++r) {
                    if (a_ok[r]) ar[r] = esimd::block_load<uint16_t, 32>(a_ptr[r] + k0, props_a64);
                    else ar[r] = 0;
                }
            } else {
                const int valid_k = K_gemm - k0;
#pragma unroll
                for (int r = 0; r < kARows; ++r) {
                    if (a_ok[r]) ar[r] = esimd_lsc_load_row_u16_32(a_ptr[r], k0, valid_k);
                    else ar[r] = 0;
                }
            }

#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int ic0 = t_ic[t], kh0 = t_kh[t], kw0 = t_kw[t];
                if (kw0 == 0) {
                    if (fast32) {
                        const int ih = oh0 - 1 + kh0;
                        if (ic0 < C_in && ih >= 0 && ih < H) {
                            const uint16_t* rp = in_p0 + static_cast<int64_t>(ic0 * H + kh0) * W;
                            esimd_simd<uint16_t, 32> v = esimd::block_load<uint16_t, 32>(rp, props_b32);
                            const uint32_t edge = (ow0 > 0)
                                ? esimd::block_load<uint32_t, 1>(
                                      reinterpret_cast<const uint32_t*>(rp - 2), kLscBlockProps)[0]
                                : 0u;
                            bhi[t] = v;
                            esimd_simd<uint16_t, 32> lo;
                            lo.template select<31, 1>(1) = v.template select<31, 1>(0);
                            lo[0] = (ow0 > 0) ? static_cast<uint16_t>(edge >> 16) : 0;
                            blo[t] = lo;
                        } else {
                            blo[t] = 0;
                            bhi[t] = 0;
                        }
                    } else {
                        const int ih0 = oh0 - 1 + kh0;
                        const int ih1 = oh1 - 1 + kh0;
                        const bool ok0 = v0 && ic0 < C_in && ih0 >= 0 && ih0 < H;
                        const bool ok1 = v1 && ic0 < C_in && ih1 >= 0 && ih1 < H;
                        const int64_t rstep = static_cast<int64_t>(ic0 * H + kh0) * W;
                        esimd_simd<uint16_t, 16> h0(0), h1(0);
                        uint32_t e0 = 0u, e1 = 0u;
                        if (ok0) {
                            const uint16_t* rp = in_p0 + rstep;
                            h0 = esimd::block_load<uint16_t, 16>(rp, props_b32);
                            if (ow0 > 0) e0 = esimd::block_load<uint32_t, 1>(reinterpret_cast<const uint32_t*>(rp - 2), kLscBlockProps)[0];
                        }
                        if (ok1) {
                            const uint16_t* rp = in_p1 + rstep;
                            h1 = esimd::block_load<uint16_t, 16>(rp, props_b32);
                            if (ow1 > 0) e1 = esimd::block_load<uint32_t, 1>(reinterpret_cast<const uint32_t*>(rp - 2), kLscBlockProps)[0];
                        }
                        bhi[t].template select<16, 1>(0)  = h0;
                        bhi[t].template select<16, 1>(16) = h1;
                        esimd_simd<uint16_t, 16> l0, l1;
                        l0.template select<15, 1>(1) = h0.template select<15, 1>(0);
                        l0[0] = (ok0 && ow0 > 0) ? static_cast<uint16_t>(e0 >> 16) : 0;
                        l1.template select<15, 1>(1) = h1.template select<15, 1>(0);
                        l1[0] = (ok1 && ow1 > 0) ? static_cast<uint16_t>(e1 >> 16) : 0;
                        blo[t].template select<16, 1>(0)  = l0;
                        blo[t].template select<16, 1>(16) = l1;
                    }
                } else if (kw0 == 1) {
                    if (fast32) {
                        const int ih = oh0 - 1 + kh0;
                        if (ic0 < C_in && ih >= 0 && ih < H) {
                            const uint16_t* rp = in_p0 + static_cast<int64_t>(ic0 * H + kh0) * W;
                            esimd_simd<uint16_t, 32> v = esimd::block_load<uint16_t, 32>(rp, props_b32);
                            const uint32_t edge = (ow0 + 32 < W)
                                ? esimd::block_load<uint32_t, 1>(
                                      reinterpret_cast<const uint32_t*>(rp + 32), kLscBlockProps)[0]
                                : 0u;
                            blo[t] = v;
                            esimd_simd<uint16_t, 32> hi;
                            hi.template select<31, 1>(0) = v.template select<31, 1>(1);
                            hi[31] = (ow0 + 32 < W) ? static_cast<uint16_t>(edge & 0xFFFFu) : 0;
                            bhi[t] = hi;
                        } else {
                            blo[t] = 0;
                            bhi[t] = 0;
                        }
                    } else {
                        const int ih0 = oh0 - 1 + kh0;
                        const int ih1 = oh1 - 1 + kh0;
                        const bool ok0 = v0 && ic0 < C_in && ih0 >= 0 && ih0 < H;
                        const bool ok1 = v1 && ic0 < C_in && ih1 >= 0 && ih1 < H;
                        const int64_t rstep = static_cast<int64_t>(ic0 * H + kh0) * W;
                        esimd_simd<uint16_t, 16> h0(0), h1(0);
                        uint32_t e0 = 0u, e1 = 0u;
                        if (ok0) {
                            const uint16_t* rp = in_p0 + rstep;
                            h0 = esimd::block_load<uint16_t, 16>(rp, props_b32);
                            if (ow0 + 16 < W) e0 = esimd::block_load<uint32_t, 1>(reinterpret_cast<const uint32_t*>(rp + 16), kLscBlockProps)[0];
                        }
                        if (ok1) {
                            const uint16_t* rp = in_p1 + rstep;
                            h1 = esimd::block_load<uint16_t, 16>(rp, props_b32);
                            if (ow1 + 16 < W) e1 = esimd::block_load<uint32_t, 1>(reinterpret_cast<const uint32_t*>(rp + 16), kLscBlockProps)[0];
                        }
                        blo[t].template select<16, 1>(0)  = h0;
                        blo[t].template select<16, 1>(16) = h1;
                        esimd_simd<uint16_t, 16> r0v, r1v;
                        r0v.template select<15, 1>(0) = h0.template select<15, 1>(1);
                        r0v[15] = (ok0 && ow0 + 16 < W) ? static_cast<uint16_t>(e0 & 0xFFFFu) : 0;
                        r1v.template select<15, 1>(0) = h1.template select<15, 1>(1);
                        r1v[15] = (ok1 && ow1 + 16 < W) ? static_cast<uint16_t>(e1 & 0xFFFFu) : 0;
                        bhi[t].template select<16, 1>(0)  = r0v;
                        bhi[t].template select<16, 1>(16) = r1v;
                    }
                } else {
                    int kh1 = kh0 + 1, ic1 = ic0;
                    if (kh1 >= 3) { kh1 = 0; ic1 += 1; }
                    blo[t] = load_single32(ic0, kh0, 2);
                    bhi[t] = load_single32(ic1, kh1, 0);
                }

                // Advance (ic, kh, kw) by +32 = 3*9 + 5
                int nkw = kw0 + 2;
                int nkh = kh0 + 1;
                int nic = ic0 + 3;
                if (nkw >= 3) { nkw -= 3; nkh += 1; }
                if (nkh >= 3) { nkh -= 3; nic += 1; }
                t_ic[t] = nic;
                t_kh[t] = nkh;
                t_kw[t] = nkw;
            }
        };

        auto stage_store = [&](int buf,
                               esimd_simd<uint16_t, 32> (&ar)[kARows],
                               esimd_simd<uint16_t, 32> (&blo)[2],
                               esimd_simd<uint16_t, 32> (&bhi)[2]) SYCL_ESIMD_FUNCTION {
            const int a_base = buf * kStageBytes;
            const int b_base = a_base + kABufBytes;
#pragma unroll
            for (int p = 0; p < kARows / 2; ++p) {
                esimd_simd<uint16_t, 32> ak0, ak1;
                ak0.template select<16, 1>(16) = ar[p * 2 + 1].template select<16, 1>(0);
                ak0.template select<16, 1>(0)  = ar[p * 2 + 0].template select<16, 1>(0);
                ak1.template select<16, 1>(16) = ar[p * 2 + 1].template select<16, 1>(16);
                ak1.template select<16, 1>(0)  = ar[p * 2 + 0].template select<16, 1>(16);
                const int a_off = (tid * kARows + p * 2) * 32;
                esimd::slm_block_store<uint16_t, 32>(a_base + a_off, ak0);
                esimd::slm_block_store<uint16_t, 32>(a_base + kAStepBytes + a_off, ak1);
            }
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int b_tile_base = (t * kBNtiles + b_chunk32 * 4) * kBOpBytes + b_i0 * 32;
                esimd_simd<uint16_t, 64> bp;
                bp.template select<32, 2>(1) = bhi[t];
                bp.template select<32, 2>(0) = blo[t];
                esimd_simd<uint32_t, 32> b32 = bp.template bit_cast_view<uint32_t>();
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    esimd::slm_block_store<uint32_t, 8>(
                        b_base + b_tile_base + q * kBOpBytes,
                        b32.template select<8, 1>(q * 8).read());
                }
            }
        };

        esimd_simd<float, 64> acc[kTmHalves][kNacc];
#pragma unroll
        for (int h = 0; h < kTmHalves; ++h) {
            acc[h][0] = 0.0f;
            acc[h][1] = 0.0f;
        }
        const int a_tid_off = (tid_m * kTM) * 32 + (tid & 1) * 128;

        auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
            const int a_base = cur * kStageBytes;
            const int b_base = a_base + kABufBytes;
#pragma unroll
            for (int kstep = 0; kstep < kAKsteps; ++kstep) {
                const int tb0 = (kstep * kBNtiles + tid_n * 2) * kBOpBytes;
                esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(b_base + tb0);
                esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(b_base + tb0 + kBOpBytes);
                const int a_ks = a_base + kstep * kAStepBytes + a_tid_off;
                if constexpr (kTmHalves == 4) {
                    esimd_simd<bf16, 64> a0 = esimd::slm_block_load<bf16, 64>(a_ks + 0);
                    esimd_simd<bf16, 64> a1 = esimd::slm_block_load<bf16, 64>(a_ks + 256);
                    esimd_simd<bf16, 64> a2 = esimd::slm_block_load<bf16, 64>(a_ks + 512);
                    esimd_simd<bf16, 64> a3 = esimd::slm_block_load<bf16, 64>(a_ks + 768);
                    // 0-dummy dpasw schedule
                    acc[3][0] = esimd::xmx::dpasw<8, 8, float>(acc[3][0], b0, a3);
                    acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
                    acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
                    acc[2][1] = esimd::xmx::dpasw<8, 8, float>(acc[2][1], b1, a2);
                    acc[3][1] = esimd::xmx::dpasw<8, 8, float>(acc[3][1], b1, a3);
                    acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
                    acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
                    acc[2][0] = esimd::xmx::dpasw<8, 8, float>(acc[2][0], b0, a2);
                } else {
                    esimd_simd<bf16, 64> a0 = esimd::slm_block_load<bf16, 64>(a_ks + 0);
                    esimd_simd<bf16, 64> a1 = esimd::slm_block_load<bf16, 64>(a_ks + 256);
                    acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
                    acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
                    acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
                    acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
                }
            }
        };

        esimd_simd<uint16_t, 32> a0_r[kARows], a1_r[kARows];
        esimd_simd<uint16_t, 32> b0_lo[2], b0_hi[2], b1_lo[2], b1_hi[2];

        stage_load(0, a0_r, b0_lo, b0_hi);
        stage_store(0, a0_r, b0_lo, b0_hi);
        conv_slm_fence_group();
        conv_sbar_signal();
        if (nk > 1) stage_load(1, a1_r, b1_lo, b1_hi);
        if (nk > 2) stage_load(2, a0_r, b0_lo, b0_hi);
        conv_sbar_wait();

        if (nk == 1) {
            compute_stage(0);
        } else {
            int kt = 0;
            for (; kt + 1 < nk - 2; kt += 2) {
                stage_store(1, a1_r, b1_lo, b1_hi);
                compute_stage(0);
                conv_slm_fence_group();
                conv_sbar_signal();
                if (kt + 3 < nk) stage_load(kt + 3, a1_r, b1_lo, b1_hi);
                conv_sbar_wait();

                stage_store(0, a0_r, b0_lo, b0_hi);
                compute_stage(1);
                conv_slm_fence_group();
                conv_sbar_signal();
                if (kt + 4 < nk) stage_load(kt + 4, a0_r, b0_lo, b0_hi);
                conv_sbar_wait();
            }
            if (kt < nk - 2) {
                stage_store(1, a1_r, b1_lo, b1_hi);
                compute_stage(0);
                conv_slm_fence_group();
                conv_sbar_signal();
                conv_sbar_wait();

                stage_store(0, a0_r, b0_lo, b0_hi);
                compute_stage(1);
                conv_slm_fence_group();
                conv_sbar_signal();
                conv_sbar_wait();
                compute_stage(0);
            } else {
                stage_store(1, a1_r, b1_lo, b1_hi);
                compute_stage(0);
                conv_slm_fence_group();
                conv_sbar_signal();
                conv_sbar_wait();
                compute_stage(1);
            }
        }

        // Epilogue: 100% coalesced 32B block_store (W%16==0 => HW%16==0 => every 16-col chunk is contiguous!)
        const int row0 = m_base + tid_m * kTM;
        const int col0 = n_base + tid_n * 16;
        if (col0 >= N_out) return;

        const bool has_bias = (act_flags & 16) != 0;
        const int act_kind = act_flags & 15;
        const int out_n0 = col0 / HW;
        const int out_rem0 = col0 - out_n0 * HW;

        esimd_simd<float, kTM> bias_vec(0.0f);
        if (has_bias) {
            if (row0 + kTM <= C_out) {
                bias_vec = esimd::convert<float>(esimd::block_load<bf16, kTM>(bias + row0, kLscBlockProps));
            } else {
                const uint16_t* bu = reinterpret_cast<const uint16_t*>(bias);
#pragma unroll
                for (int i = 0; i < kTM; ++i) {
                    if (row0 + i < C_out) {
                        bias_vec[i] = static_cast<float>(sycl::bit_cast<bf16>(esimd_lsc_load_scalar_u16(bu + row0 + i)));
                    }
                }
            }
        }

        constexpr esimd::properties props_st32{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::write_back>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};

        const int64_t out_base_n = static_cast<int64_t>(out_n0) * C_out * HW + out_rem0;
#pragma unroll
        for (int h = 0; h < kTmHalves; ++h) {
#pragma unroll
            for (int m = 0; m < kDpasM; ++m) {
                const int r = row0 + h * kDpasM + m;
                if (r < C_out) {
                    esimd_simd<float, 16> row16;
                    row16.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
                    row16.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
                    if (has_bias) row16 += static_cast<float>(bias_vec[h * kDpasM + m]);
                    esimd_apply_act<16>(row16, act_kind);
                    esimd_simd<bf16, 16> out16 = esimd::convert<bf16>(row16);
                    esimd::block_store<bf16, 16>(
                        output + out_base_n + static_cast<int64_t>(r) * HW, out16, props_st32);
                }
            }
        }
    }
};

// =========================================================================
// PATH A1c: Specialized BF16 Conv1D stride=1 dilation=1 ESIMD XMX dpasw<8,8>
//   BM=64, BN=64, BK=32, WG=32 (8x4), GRF=256, SLM=16KB, split_barrier,
//   zero lsc_gather (always 4B-aligned block_load<32> + shift), zero scatter!
// =========================================================================

struct Conv1dBf16XmxS1Kernel {
    const bf16* input;
    const bf16* weight; // [C_out, C_in, KW]
    const bf16* bias;
    bf16* output;
    int N;
    int C_in;
    int L;
    int C_out;
    int KW;
    int OL;
    int pad_left;
    int act_flags;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kBM = 64;
        constexpr int kBN = 64;
        constexpr int kBK = 32;
        constexpr int kDpasK = 16;
        constexpr int kBNtiles = 8;
        constexpr int kBOpBytes = 256;
        constexpr int kAStepBytes = kBM * kDpasK * 2;        // 2048
        constexpr int kABufBytes = 2 * kAStepBytes;          // 4096
        constexpr int kBBufBytes = 2 * kBNtiles * kBOpBytes; // 4096
        constexpr int kStageBytes = kABufBytes + kBBufBytes; // 8192
        constexpr int kSlmBytes = 2 * kStageBytes;           // 16384

        esimd::slm_init<kSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int N_out = N * OL;
        const int K_gemm = C_in * KW;

        const int grid_m = (C_out + kBM - 1) / kBM;
        const int grid_n = (N_out + kBN - 1) / kBN;
        const int swz = ((grid_m >= 4) && (grid_m % 4 == 0) && grid_n >= 8) ? 4 : 1;
        const int swz_band = swz * grid_n;
        const int bm = (swz == 1) ? (gid / grid_n) : ((gid / swz_band) * swz + (gid % swz_band) % swz);
        const int bn = (swz == 1) ? (gid % grid_n) : ((gid % swz_band) / swz);

        const int tid_m = tid >> 2; // 0..7
        const int tid_n = tid & 3;  // 0..3
        const int m_base = bm * kBM;
        const int n_base = bn * kBN;
        const int nk = (K_gemm + kBK - 1) / kBK;

        const uint16_t* w_u16 = reinterpret_cast<const uint16_t*>(weight);
        const uint16_t* in_u16 = reinterpret_cast<const uint16_t*>(input);

        const int b_chunk = tid & 1; // 0..1 (each 32 cols; OL % 32 == 0 => same batch n!)
        const int b_i = tid >> 1;    // 0..15
        const int b_kstep = b_i >> 3;
        const int b_i_in = b_i & 7;
        const int b_tile_base = (b_kstep * kBNtiles + b_chunk * 4) * kBOpBytes + b_i_in * 32;

        const int c_start = n_base + b_chunk * 32;
        const bool c_valid = (c_start < N_out);
        const int c_safe = c_valid ? c_start : 0;
        const int bn_idx = c_safe / OL;
        const int ol0 = c_safe - bn_idx * OL;
        const int64_t in_n_base = static_cast<int64_t>(bn_idx) * C_in * L;

        const int r0 = m_base + tid * 2;
        const int r1 = r0 + 1;
        const uint16_t* a_ptr0 = w_u16 + static_cast<int64_t>(r0) * K_gemm;
        const uint16_t* a_ptr1 = w_u16 + static_cast<int64_t>(r1) * K_gemm;
        const bool a_even = ((K_gemm & 1) == 0);

        auto load_1d_32 = [&](int ic, int kw) SYCL_ESIMD_FUNCTION -> esimd_simd<uint16_t, 32> {
            if (!c_valid || ic >= C_in) return esimd_simd<uint16_t, 32>(0);
            const int il0 = ol0 - pad_left + kw;
            const int64_t ch_base = in_n_base + static_cast<int64_t>(ic) * L;
            if (il0 >= 0 && il0 + 32 <= L) {
                const int64_t off = ch_base + il0;
                if ((reinterpret_cast<uintptr_t>(in_u16 + off) & 3u) == 0) {
                    return esimd::block_load<uint16_t, 32>(in_u16 + off, kLscBlockProps);
                }
                if (off > 0 && ((reinterpret_cast<uintptr_t>(in_u16 + off - 1) & 3u) == 0)) {
                    esimd_simd<uint16_t, 32> v = esimd::block_load<uint16_t, 32>(in_u16 + off - 1, kLscBlockProps);
                    esimd_simd<uint16_t, 32> out;
                    out.template select<31, 1>(0) = v.template select<31, 1>(1);
                    out[31] = (il0 + 32 < L)
                        ? static_cast<uint16_t>(
                              esimd::block_load<uint32_t, 1>(
                                  reinterpret_cast<const uint32_t*>(in_u16 + off + 31), kLscBlockProps)[0] & 0xFFFFu)
                        : esimd_lsc_load_scalar_u16(in_u16 + off + 31);
                    return out;
                }
            }
            esimd_simd<int32_t, 32> il(il0, 1);
            esimd::simd_mask<32> m = (il >= 0) & (il < L);
            return esimd_lsc_gather_u16_32(in_u16 + ch_base, il, m);
        };

        auto stage_load = [&](int kt,
                              esimd_simd<uint16_t, 32>& ar0, esimd_simd<uint16_t, 32>& ar1,
                              esimd_simd<uint16_t, 32>& blo, esimd_simd<uint16_t, 32>& bhi) SYCL_ESIMD_FUNCTION {
            const int k0 = kt * kBK;
            const bool full_k = (k0 + kBK <= K_gemm);
            if (full_k && a_even) {
                if (r0 < C_out) ar0 = esimd::block_load<uint16_t, 32>(a_ptr0 + k0, kLscBlockProps);
                else ar0 = 0;
                if (r1 < C_out) ar1 = esimd::block_load<uint16_t, 32>(a_ptr1 + k0, kLscBlockProps);
                else ar1 = 0;
            } else {
                const int vk = K_gemm - k0;
                if (r0 < C_out) ar0 = esimd_lsc_load_row_u16_32(a_ptr0, k0, vk);
                else ar0 = 0;
                if (r1 < C_out) ar1 = esimd_lsc_load_row_u16_32(a_ptr1, k0, vk);
                else ar1 = 0;
            }

            const int bk0 = k0 + 2 * b_i;
            const int bk1 = bk0 + 1;
            const int ic0 = bk0 / KW;
            const int kw0 = bk0 - ic0 * KW;
            if (bk1 < K_gemm && kw0 + 1 < KW) {
                // Consecutive (kw0, kw0+1) in same channel: single load + 1-element shift!
                const int il0 = ol0 - pad_left + kw0;
                const int64_t ch_base = in_n_base + static_cast<int64_t>(ic0) * L;
                if (c_valid && ic0 < C_in && il0 >= 0 && il0 + 33 <= L &&
                    ((reinterpret_cast<uintptr_t>(in_u16) & 3u) == 0)) {
                    const int64_t off = ch_base + il0;
                    if ((off & 1) == 0) {
                        esimd_simd<uint16_t, 32> v = esimd::block_load<uint16_t, 32>(in_u16 + off, kLscBlockProps);
                        const uint16_t e16 = (il0 + 33 < L)
                            ? static_cast<uint16_t>(
                                  esimd::block_load<uint32_t, 1>(
                                      reinterpret_cast<const uint32_t*>(in_u16 + off + 32), kLscBlockProps)[0] & 0xFFFFu)
                            : esimd_lsc_load_scalar_u16(in_u16 + off + 32);
                        blo = v;
                        bhi.template select<31, 1>(0) = v.template select<31, 1>(1);
                        bhi[31] = e16;
                    } else {
                        esimd_simd<uint16_t, 32> v = esimd::block_load<uint16_t, 32>(in_u16 + off + 1, kLscBlockProps);
                        const uint16_t e16 = (off > 0)
                            ? static_cast<uint16_t>(
                                  esimd::block_load<uint32_t, 1>(
                                      reinterpret_cast<const uint32_t*>(in_u16 + off - 1), kLscBlockProps)[0] >> 16)
                            : esimd_lsc_load_scalar_u16(in_u16 + off);
                        bhi = v;
                        blo.template select<31, 1>(1) = v.template select<31, 1>(0);
                        blo[0] = e16;
                    }
                } else {
                    blo = load_1d_32(ic0, kw0);
                    bhi = load_1d_32(ic0, kw0 + 1);
                }
            } else {
                blo = (bk0 < K_gemm) ? load_1d_32(ic0, kw0) : esimd_simd<uint16_t, 32>(0);
                if (bk1 < K_gemm) {
                    const int ic1 = bk1 / KW;
                    const int kw1 = bk1 - ic1 * KW;
                    bhi = load_1d_32(ic1, kw1);
                } else {
                    bhi = 0;
                }
            }
        };

        auto stage_store = [&](int buf,
                               esimd_simd<uint16_t, 32>& ar0, esimd_simd<uint16_t, 32>& ar1,
                               esimd_simd<uint16_t, 32>& blo, esimd_simd<uint16_t, 32>& bhi) SYCL_ESIMD_FUNCTION {
            const int a_base = buf * kStageBytes;
            const int b_base = a_base + kABufBytes;
            esimd_simd<uint16_t, 32> ak0, ak1;
            ak0.template select<16, 1>(16) = ar1.template select<16, 1>(0);
            ak0.template select<16, 1>(0)  = ar0.template select<16, 1>(0);
            ak1.template select<16, 1>(16) = ar1.template select<16, 1>(16);
            ak1.template select<16, 1>(0)  = ar0.template select<16, 1>(16);
            esimd::slm_block_store<uint16_t, 32>(a_base + tid * 64, ak0);
            esimd::slm_block_store<uint16_t, 32>(a_base + kAStepBytes + tid * 64, ak1);

            esimd_simd<uint16_t, 64> b_pack;
            b_pack.template select<32, 2>(1) = bhi;
            b_pack.template select<32, 2>(0) = blo;
            esimd_simd<uint32_t, 32> b32 = b_pack.template bit_cast_view<uint32_t>();
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                esimd::slm_block_store<uint32_t, 8>(
                    b_base + b_tile_base + q * kBOpBytes,
                    b32.template select<8, 1>(q * 8).read());
            }
        };

        esimd_simd<float, 64> acc0(0.0f), acc1(0.0f);
        const int a_tid_off = (tid_m * 8) * 32 + (tid & 1) * 128;

        auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
            const int a_base = cur * kStageBytes;
            const int b_base = a_base + kABufBytes;
            const int b_off0 = (0 * kBNtiles + tid_n * 2) * kBOpBytes;
            const int b_off1 = (1 * kBNtiles + tid_n * 2) * kBOpBytes;
            esimd_simd<bf16, 128> b00 = esimd::slm_block_load<bf16, 128>(b_base + b_off0);
            esimd_simd<bf16, 128> b01 = esimd::slm_block_load<bf16, 128>(b_base + b_off0 + kBOpBytes);
            esimd_simd<bf16, 64> a0 = esimd::slm_block_load<bf16, 64>(a_base + a_tid_off);
            esimd_simd<bf16, 128> b10 = esimd::slm_block_load<bf16, 128>(b_base + b_off1);
            esimd_simd<bf16, 128> b11 = esimd::slm_block_load<bf16, 128>(b_base + b_off1 + kBOpBytes);
            esimd_simd<bf16, 64> a1 = esimd::slm_block_load<bf16, 64>(a_base + kAStepBytes + a_tid_off);
            acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b00, a0);
            acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b01, a0);
            acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b10, a1);
            acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b11, a1);
        };

        esimd_simd<uint16_t, 32> a0_r0, a0_r1, b0_lo, b0_hi;
        esimd_simd<uint16_t, 32> a1_r0, a1_r1, b1_lo, b1_hi;

        stage_load(0, a0_r0, a0_r1, b0_lo, b0_hi);
        stage_store(0, a0_r0, a0_r1, b0_lo, b0_hi);
        conv_slm_fence_group();
        conv_sbar_signal();
        if (nk > 1) stage_load(1, a1_r0, a1_r1, b1_lo, b1_hi);
        if (nk > 2) stage_load(2, a0_r0, a0_r1, b0_lo, b0_hi);
        conv_sbar_wait();

        if (nk == 1) {
            compute_stage(0);
        } else {
            int kt = 0;
            for (; kt + 1 < nk - 2; kt += 2) {
                stage_store(1, a1_r0, a1_r1, b1_lo, b1_hi);
                compute_stage(0);
                conv_slm_fence_group();
                conv_sbar_signal();
                if (kt + 3 < nk) stage_load(kt + 3, a1_r0, a1_r1, b1_lo, b1_hi);
                conv_sbar_wait();

                stage_store(0, a0_r0, a0_r1, b0_lo, b0_hi);
                compute_stage(1);
                conv_slm_fence_group();
                conv_sbar_signal();
                if (kt + 4 < nk) stage_load(kt + 4, a0_r0, a0_r1, b0_lo, b0_hi);
                conv_sbar_wait();
            }
            if (kt < nk - 2) {
                stage_store(1, a1_r0, a1_r1, b1_lo, b1_hi);
                compute_stage(0);
                conv_slm_fence_group();
                conv_sbar_signal();
                conv_sbar_wait();
                stage_store(0, a0_r0, a0_r1, b0_lo, b0_hi);
                compute_stage(1);
                conv_slm_fence_group();
                conv_sbar_signal();
                conv_sbar_wait();
                compute_stage(0);
            } else {
                stage_store(1, a1_r0, a1_r1, b1_lo, b1_hi);
                compute_stage(0);
                conv_slm_fence_group();
                conv_sbar_signal();
                conv_sbar_wait();
                compute_stage(1);
            }
        }

        const int row0 = m_base + tid_m * 8;
        const int col0 = n_base + tid_n * 16;
        if (col0 >= N_out) return;
        const int out_n0 = col0 / OL;
        const int out_rem0 = col0 - out_n0 * OL;
        const bool has_bias = (act_flags & 16) != 0;
        const int act_kind = act_flags & 15;
        esimd_simd<float, 8> bias_v(0.0f);
        if (has_bias) {
            if (row0 + 8 <= C_out) {
                bias_v = esimd::convert<float>(esimd::block_load<bf16, 8>(bias + row0, kLscBlockProps));
            } else {
                const uint16_t* bu = reinterpret_cast<const uint16_t*>(bias);
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (row0 + m < C_out) bias_v[m] = static_cast<float>(sycl::bit_cast<bf16>(esimd_lsc_load_scalar_u16(bu + row0 + m)));
                }
            }
        }
        constexpr esimd::properties props_st32{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::write_back>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};
        const int64_t out_base_n = static_cast<int64_t>(out_n0) * C_out * OL + out_rem0;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = row0 + m;
            if (r < C_out) {
                esimd_simd<float, 16> row16;
                row16.template select<8, 1>(0) = acc0.template select<8, 1>(m * 8);
                row16.template select<8, 1>(8) = acc1.template select<8, 1>(m * 8);
                if (has_bias) row16 += static_cast<float>(bias_v[m]);
                esimd_apply_act<16>(row16, act_kind);
                esimd_simd<bf16, 16> out16 = esimd::convert<bf16>(row16);
                esimd::block_store<bf16, 16>(
                    output + out_base_n + static_cast<int64_t>(r) * OL, out16, props_st32);
            }
        }
    }
};

// =========================================================================
// PATH A1b: Specialized BF16 3x3s2p1 Conv2D ESIMD XMX dpasw<8,8>
//   Requires (W & 1) == 0, OW >= 32, W >= 64, and (N == 1 || HW_out % 32 == 0)
//   so every 32-col chunk stays within a single image and spans <= 2 rows.
//   Zero lsc_gather, paired (kw=0,1)/(kw=1,2) single-load reuse, 0-dummy order.
// =========================================================================

template <typename T, int BM, int BN, int ThreadsM, int ThreadsN>
struct Conv2dBf16Xmx3x3S2P1Kernel {
    const T* input;
    const T* weight;
    const T* bias;
    T* output;
    int N;
    int C_in;
    int H;
    int W;
    int C_out;
    int OH;
    int OW;
    int act_flags;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kBK = 32;
        constexpr int kDpasM = 8;
        constexpr int kDpasN = 8;
        constexpr int kDpasK = 16;
        constexpr int kWG = ThreadsM * ThreadsN;      // 32
        constexpr int kTM = BM / ThreadsM;            // 8
        constexpr int kTN = BN / ThreadsN;            // 16
        constexpr int kTmHalves = kTM / kDpasM;       // 1
        constexpr int kNacc = kTN / kDpasN;           // 2
        constexpr int kAKsteps = kBK / kDpasK;        // 2
        constexpr int kBNtiles = BN / kDpasN;         // 8
        constexpr int kBOpBytes = kDpasK * kDpasN * 2; // 256
        constexpr int kAStepBytes = BM * kDpasK * 2;
        constexpr int kABufBytes = kAKsteps * kAStepBytes;
        constexpr int kBBufBytes = kAKsteps * kBNtiles * kBOpBytes;
        constexpr int kStageBytes = kABufBytes + kBBufBytes;
        constexpr int kSlmBytes = 2 * kStageBytes;
        constexpr int kBChunks = BN / 32;             // 2
        constexpr int kBTasks = (16 * kBChunks) / kWG; // 1
        static_assert(BM / kWG == 2, "ARowsPerThread must be 2");
        static_assert(kBTasks == 1, "BTasks must be 1");
        static_assert(kTmHalves == 1 && kNacc == 2, "64x64 8x4 geometry required");
        static_assert(kSlmBytes <= 49152, "SLM must stay <= 49,152 B");

        esimd::slm_init<kSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int HW_out = OH * OW;
        const int N_out = N * HW_out;
        const int K_gemm = C_in * 9;

        const int grid_m = (C_out + BM - 1) / BM;
        const int grid_n = (N_out + BN - 1) / BN;
        const int swz = ((grid_m >= 8) && (grid_m % 8 == 0) && grid_n >= 16)
                            ? 8
                            : (((grid_m >= 4) && (grid_m % 4 == 0) && grid_n >= 8) ? 4 : 1);
        const int swz_band = swz * grid_n;
        const int bm = (swz == 1) ? (gid / grid_n) : ((gid / swz_band) * swz + (gid % swz_band) % swz);
        const int bn = (swz == 1) ? (gid % grid_n) : ((gid % swz_band) / swz);

        const int tid_m = tid / ThreadsN;
        const int tid_n = tid % ThreadsN;
        const int m_base = bm * BM;
        const int n_base = bn * BN;
        const int nk = (K_gemm + kBK - 1) / kBK;

        const uint16_t* w_u16 = reinterpret_cast<const uint16_t*>(weight);
        const uint16_t* in_u16 = reinterpret_cast<const uint16_t*>(input);
        uint16_t* out_u16 = reinterpret_cast<uint16_t*>(output);

        const int b_chunk = tid & (kBChunks - 1);
        const int b_i0 = tid / kBChunks;
        const int c_start = n_base + b_chunk * 32;
        const bool chunk_valid = (c_start < N_out);
        const int c_safe_s = chunk_valid ? c_start : 0;
        const int sr_n0 = c_safe_s / HW_out;
        const int sr_rem = c_safe_s - sr_n0 * HW_out;
        const int sr_oh0 = sr_rem / OW;
        const int sr_ow0 = sr_rem - sr_oh0 * OW;
        const int len0 = OW - sr_ow0;
        const bool same_row = (len0 >= 32);
        const int sr_base_ih0 = sr_oh0 * 2 - 1;
        const int sr_base_ih1 = (sr_oh0 + 1) * 2 - 1;
        const int iw0_base = sr_ow0 * 2;

        const uint16_t* r0_ptr =
            in_u16 + (static_cast<int64_t>(sr_n0) * C_in * H + sr_base_ih0) * W + iw0_base;
        const uint16_t* r1_ptr =
            in_u16 + (static_cast<int64_t>(sr_n0) * C_in * H + sr_base_ih1) * W - 2 * len0;

        esimd_simd<int32_t, 32> idx32(0, 1);
        esimd::simd_mask<32> mask_r0 = (idx32 < len0);
        esimd::simd_mask<32> mask_r1_ow0 = (idx32 != len0);
        esimd::simd_mask<32> tail_col_mask = (idx32 < (N_out - c_start));

        const int bk_init = 2 * b_i0;
        int t_ic = bk_init / 9;
        const int bk_rem = bk_init - t_ic * 9;
        int t_kh = bk_rem / 3;
        int t_kw = bk_rem - t_kh * 3;

        const int r0 = m_base + tid * 2;
        const int r1 = r0 + 1;
        const uint16_t* a_ptr0 = w_u16 + static_cast<int64_t>(r0) * K_gemm;
        const uint16_t* a_ptr1 = w_u16 + static_cast<int64_t>(r1) * K_gemm;
        const bool a_even = ((K_gemm & 1) == 0) && ((reinterpret_cast<uintptr_t>(w_u16) & 3u) == 0);

        esimd_simd<uint16_t, 32> a_r0, a_r1;
        esimd_simd<uint16_t, 32> b_lo, b_hi;
        const esimd_simd<uint16_t, 32> zero32(0);

        // Extract (even=kw1, odd=kw2) 32-elem vectors for (ic, kh), plus optional left edge for kw0
        auto load_even_odd = [&](int ic, int kh, bool need_edge,
                                 esimd_simd<uint16_t, 32>& v_even,
                                 esimd_simd<uint16_t, 32>& v_odd,
                                 esimd_simd<uint16_t, 32>& v_kw0) SYCL_ESIMD_FUNCTION {
            if (!chunk_valid || ic >= C_in) {
                v_even = 0;
                v_odd = 0;
                if (need_edge) v_kw0 = 0;
                return;
            }
            const int ih0 = sr_base_ih0 + kh;
            const int64_t step = static_cast<int64_t>(ic * H + kh) * W;
            if (same_row) {
                if (ih0 < 0 || ih0 >= H) {
                    v_even = 0;
                    v_odd = 0;
                    if (need_edge) v_kw0 = 0;
                    return;
                }
                const uint16_t* rp = r0_ptr + step;
                esimd_simd<uint16_t, 64> v = esimd::block_load<uint16_t, 64>(rp, kLscBlockProps);
                v_even = v.template select<32, 2>(0);
                v_odd = v.template select<32, 2>(1);
                if (need_edge) {
                    const uint32_t edge = (sr_ow0 > 0)
                                              ? esimd::block_load<uint32_t, 1>(
                                                    reinterpret_cast<const uint32_t*>(rp - 2),
                                                    kLscBlockProps)[0]
                                              : 0u;
                    v_kw0.template select<31, 1>(1) = v_odd.template select<31, 1>(0);
                    v_kw0[0] = (sr_ow0 > 0) ? static_cast<uint16_t>(edge >> 16) : 0;
                }
            } else {
                const int ih1 = ih0 + 2;
                const bool ok0 = (ih0 >= 0 && ih0 < H);
                const bool ok1 = (ih1 >= 0 && ih1 < H);
                esimd_simd<uint16_t, 64> v0(0);
                if (ok0) {
                    const int rem0 = W - iw0_base;
                    if (rem0 >= 64) {
                        v0 = esimd::block_load<uint16_t, 64>(r0_ptr + step, kLscBlockProps);
                    } else if (rem0 > 0) {
                        v0.template select<32, 1>(0) = esimd_lsc_load_row_u16_32(r0_ptr + step, 0, rem0);
                        if (rem0 > 32) {
                            v0.template select<32, 1>(32) = esimd_lsc_load_row_u16_32(r0_ptr + step, 32, rem0 - 32);
                        }
                    }
                }
                esimd_simd<uint16_t, 64> v1 = ok1 ? esimd::block_load<uint16_t, 64>(r1_ptr + step, kLscBlockProps)
                                                  : esimd_simd<uint16_t, 64>(0);
                const uint32_t edge0 =
                    (need_edge && ok0)
                        ? esimd::block_load<uint32_t, 1>(
                              reinterpret_cast<const uint32_t*>(r0_ptr + step - 2), kLscBlockProps)[0]
                        : 0u;
                esimd_simd<uint16_t, 32> v0o = v0.template select<32, 2>(1);
                esimd_simd<uint16_t, 32> v1o = v1.template select<32, 2>(1);
                v_even = esimd::merge(v0.template select<32, 2>(0).read(),
                                      v1.template select<32, 2>(0).read(), mask_r0);
                v_odd = esimd::merge(v0o, v1o, mask_r0);
                if (need_edge) {
                    esimd_simd<uint16_t, 32> r0_kw0;
                    r0_kw0.template select<31, 1>(1) = v0o.template select<31, 1>(0);
                    r0_kw0[0] = static_cast<uint16_t>(edge0 >> 16);
                    esimd_simd<uint16_t, 32> r1_kw0;
                    r1_kw0.template select<31, 1>(1) = v1o.template select<31, 1>(0);
                    r1_kw0[0] = 0;
                    r1_kw0 = esimd::merge(r1_kw0, zero32, mask_r1_ow0);
                    v_kw0 = esimd::merge(r0_kw0, r1_kw0, mask_r0);
                }
            }
            if (c_start + 32 > N_out) {
                v_even = esimd::merge(v_even, zero32, tail_col_mask);
                v_odd = esimd::merge(v_odd, zero32, tail_col_mask);
                if (need_edge) v_kw0 = esimd::merge(v_kw0, zero32, tail_col_mask);
            }
        };

        auto stage_load = [&](int kt) SYCL_ESIMD_FUNCTION {
            const int k0 = kt * kBK;
            if (k0 + kBK <= K_gemm && a_even) {
                a_r0 = (r0 < C_out) ? esimd::block_load<uint16_t, 32>(a_ptr0 + k0, kLscBlockProps)
                                    : esimd_simd<uint16_t, 32>(0);
                a_r1 = (r1 < C_out) ? esimd::block_load<uint16_t, 32>(a_ptr1 + k0, kLscBlockProps)
                                    : esimd_simd<uint16_t, 32>(0);
            } else {
                const int valid_k = K_gemm - k0;
                a_r0 = (r0 < C_out) ? esimd_lsc_load_row_u16_32(a_ptr0, k0, valid_k)
                                    : esimd_simd<uint16_t, 32>(0);
                a_r1 = (r1 < C_out) ? esimd_lsc_load_row_u16_32(a_ptr1, k0, valid_k)
                                    : esimd_simd<uint16_t, 32>(0);
            }

            const int ic0 = t_ic, kh0 = t_kh, kw0 = t_kw;
            if (kw0 == 0) {
                esimd_simd<uint16_t, 32> v_even, v_odd, v_kw0;
                load_even_odd(ic0, kh0, true, v_even, v_odd, v_kw0);
                b_lo = v_kw0;
                b_hi = v_even;
            } else if (kw0 == 1) {
                esimd_simd<uint16_t, 32> v_even, v_odd, dummy_kw0;
                load_even_odd(ic0, kh0, false, v_even, v_odd, dummy_kw0);
                b_lo = v_even;
                b_hi = v_odd;
            } else {
                esimd_simd<uint16_t, 32> v_even0, v_odd0, dummy_kw0;
                load_even_odd(ic0, kh0, false, v_even0, v_odd0, dummy_kw0);
                b_lo = v_odd0;
                int kh1 = kh0 + 1, ic1 = ic0;
                if (kh1 >= 3) { kh1 = 0; ic1 += 1; }
                esimd_simd<uint16_t, 32> v_even1, v_odd1, v_kw0;
                load_even_odd(ic1, kh1, true, v_even1, v_odd1, v_kw0);
                b_hi = v_kw0;
            }

            // Advance (ic, kh, kw) by +32 = 3*9 + 5 (step_ic=3, step_kh=1, step_kw=2)
            int nkw = kw0 + 2;
            int nkh = kh0 + 1;
            int nic = ic0 + 3;
            if (nkw >= 3) { nkw -= 3; nkh += 1; }
            if (nkh >= 3) { nkh -= 3; nic += 1; }
            t_ic = nic;
            t_kh = nkh;
            t_kw = nkw;
        };

        auto stage_store = [&](int buf) SYCL_ESIMD_FUNCTION {
            const int a_base = buf * kStageBytes;
            const int b_base = a_base + kABufBytes;
            esimd_simd<uint16_t, 32> ak0, ak1;
            ak0.template select<16, 1>(16) = a_r1.template select<16, 1>(0);
            ak0.template select<16, 1>(0)  = a_r0.template select<16, 1>(0);
            ak1.template select<16, 1>(16) = a_r1.template select<16, 1>(16);
            ak1.template select<16, 1>(0)  = a_r0.template select<16, 1>(16);
            esimd::slm_block_store<uint16_t, 32>(a_base + tid * 64, ak0);
            esimd::slm_block_store<uint16_t, 32>(a_base + kAStepBytes + tid * 64, ak1);

            const int b_kstep = b_i0 >> 3;
            const int b_i_in = b_i0 & 7;
            const int b_tile_base = (b_kstep * kBNtiles + b_chunk * 4) * kBOpBytes + b_i_in * 32;
            esimd_simd<uint16_t, 64> b_pack;
            b_pack.template select<32, 2>(1) = b_hi;
            b_pack.template select<32, 2>(0) = b_lo;
            esimd_simd<uint32_t, 32> b32 = b_pack.template bit_cast_view<uint32_t>();
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                esimd::slm_block_store<uint32_t, 8>(
                    b_base + b_tile_base + q * kBOpBytes,
                    b32.template select<8, 1>(q * 8).read());
            }
        };

        esimd_simd<float, 64> acc0(0.0f), acc1(0.0f);
        const int a_tid_off = (tid_m * kTM) * 32 + (tid & 1) * 128;

        auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
            const int a_base = cur * kStageBytes;
            const int b_base = a_base + kABufBytes;
            const int b_off0 = (0 * kBNtiles + tid_n * 2) * kBOpBytes;
            const int b_off1 = (1 * kBNtiles + tid_n * 2) * kBOpBytes;
            esimd_simd<T, 128> b00 = esimd::slm_block_load<T, 128>(b_base + b_off0);
            esimd_simd<T, 128> b01 = esimd::slm_block_load<T, 128>(b_base + b_off0 + kBOpBytes);
            esimd_simd<T, 64> a0 = esimd::slm_block_load<T, 64>(a_base + a_tid_off);
            esimd_simd<T, 128> b10 = esimd::slm_block_load<T, 128>(b_base + b_off1);
            esimd_simd<T, 128> b11 = esimd::slm_block_load<T, 128>(b_base + b_off1 + kBOpBytes);
            esimd_simd<T, 64> a1 = esimd::slm_block_load<T, 64>(a_base + kAStepBytes + a_tid_off);
            acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b00, a0);
            acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b01, a0);
            acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b10, a1);
            acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b11, a1);
        };

        stage_load(0);
        stage_store(0);
        esimd::barrier();
        for (int kt = 0; kt < nk - 1; ++kt) {
            const int cur = kt & 1;
            stage_load(kt + 1);
            compute_stage(cur);
            stage_store(cur ^ 1);
            esimd::barrier();
        }
        compute_stage((nk - 1) & 1);

        // Epilogue: bias[oc] + act + coalesced NCHW writeback
        const int row0 = m_base + tid_m * kTM;
        const int col0 = n_base + tid_n * 16;
        const bool has_bias = (act_flags & 16) != 0;
        const int act_kind = act_flags & 15;

        const bool full_c16 = (col0 + 16 <= N_out);
        const bool same_n16 = full_c16 && ((col0 / HW_out) == ((col0 + 15) / HW_out));
        const int out_n0 = same_n16 ? (col0 / HW_out) : 0;
        const int out_rem0 = same_n16 ? (col0 - out_n0 * HW_out) : 0;

        esimd_simd<int32_t, 16> oc_idx(col0, 1);
        esimd::simd_mask<16> out_mask = (oc_idx < N_out);
        esimd_simd<int32_t, 16> oc_safe = esimd::merge(oc_idx, esimd_simd<int32_t, 16>(0), out_mask);
        esimd_simd<int32_t, 16> out_vn = oc_safe / HW_out;
        esimd_simd<int32_t, 16> out_vrem = oc_safe - out_vn * HW_out;
        esimd_simd<int32_t, 16> out_vbase = out_vn * (C_out * HW_out) + out_vrem;

        const uint16_t* bias_u16 = reinterpret_cast<const uint16_t*>(bias);

#pragma unroll
        for (int m = 0; m < kDpasM; ++m) {
            const int r = row0 + m;
            if (r < C_out) {
                esimd_simd<float, 16> row16;
                row16.template select<8, 1>(0) = acc0.template select<8, 1>(m * 8);
                row16.template select<8, 1>(8) = acc1.template select<8, 1>(m * 8);
                if (has_bias) {
                    const uint16_t b_raw = esimd_lsc_load_scalar_u16(bias_u16 + r);
                    row16 += static_cast<float>(sycl::bit_cast<T>(b_raw));
                }
                esimd_apply_act<16>(row16, act_kind);
                esimd_simd<T, 16> out16 = esimd::convert<T>(row16);
                if (same_n16) {
                    const int64_t off = (static_cast<int64_t>(out_n0) * C_out + r) * HW_out + out_rem0;
                    if ((off & 1) == 0) {
                        esimd::block_store<T, 16>(output + off, out16, kLscBlockStoreProps);
                        continue;
                    }
                }
                esimd_simd<uint32_t, 16> byte_off =
                    esimd::convert<uint32_t>(out_vbase + r * HW_out) * 2u;
                esimd_simd<uint16_t, 16> out16_u16 = out16.template bit_cast_view<uint16_t>();
                esimd::scatter<uint16_t, 16>(out_u16, byte_off, out16_u16, out_mask, kLscStoreProps);
            }
        }
    }
};

// =========================================================================
// PATH A2: General BF16 Conv2D (and Conv1D) ESIMD Implicit-GEMM XMX dpasw<8,8>
//   Zero im2col VRAM buffer, zero division inside K-loop, fast block_load for
//   stride_w==1 and stride_w==2 interior rows, LSC gather/scatter fallback.
// =========================================================================

template <typename T, int BM, int BN, int ThreadsM, int ThreadsN>
struct Conv2dBf16ImGemmGenKernel {
    const T* input;
    const T* weight;
    const T* bias;
    T* output;
    int N;
    int C_in;
    int H;
    int W;
    int C_out;
    int KH;
    int KW;
    int OH;
    int OW;
    int stride_h;
    int stride_w;
    int pad_h;
    int pad_w;
    int dilation_h;
    int dilation_w;
    int act_flags;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kBK = 32;
        constexpr int kDpasM = 8;
        constexpr int kDpasN = 8;
        constexpr int kDpasK = 16;
        constexpr int kWG = ThreadsM * ThreadsN;
        constexpr int kTM = BM / ThreadsM;
        constexpr int kTN = BN / ThreadsN;
        constexpr int kTmHalves = kTM / kDpasM;
        constexpr int kNacc = kTN / kDpasN;
        constexpr int kAKsteps = kBK / kDpasK;
        constexpr int kBNtiles = BN / kDpasN;
        constexpr int kBOpBytes = kDpasK * kDpasN * 2;
        constexpr int kAStepBytes = BM * kDpasK * 2;
        constexpr int kABufBytes = kAKsteps * kAStepBytes;
        constexpr int kBBufBytes = kAKsteps * kBNtiles * kBOpBytes;
        constexpr int kStageBytes = kABufBytes + kBBufBytes;
        constexpr int kSlmBytes = 2 * kStageBytes;
        constexpr int kBChunks = BN / 32;
        constexpr int kBTasks = (16 * kBChunks) / kWG;
        static_assert(BM / kWG == 2, "ARowsPerThread must be 2");
        static_assert(kBTasks == 1 || kBTasks == 2, "BTasks must be 1 or 2");
        static_assert(kSlmBytes <= 49152, "SLM must stay <= 49,152 B");

        esimd::slm_init<kSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int HW_in = H * W;
        const int CHW_in = C_in * HW_in;
        const int HW_out = OH * OW;
        const int N_out = N * HW_out;
        const int KHW = KH * KW;
        const int K_gemm = C_in * KHW;

        const int grid_m = (C_out + BM - 1) / BM;
        const int grid_n = (N_out + BN - 1) / BN;
        const int swz = ((grid_m >= 8) && (grid_m % 8 == 0) && grid_n >= 16)
                            ? 8
                            : (((grid_m >= 4) && (grid_m % 4 == 0) && grid_n >= 8) ? 4 : 1);
        const int swz_band = swz * grid_n;
        const int bm = (swz == 1) ? (gid / grid_n) : ((gid / swz_band) * swz + (gid % swz_band) % swz);
        const int bn = (swz == 1) ? (gid % grid_n) : ((gid % swz_band) / swz);

        const int tid_m = tid / ThreadsN;
        const int tid_n = tid % ThreadsN;
        const int m_base = bm * BM;
        const int n_base = bn * BN;
        const int nk = (K_gemm + kBK - 1) / kBK;

        const uint16_t* w_u16 = reinterpret_cast<const uint16_t*>(weight);
        const uint16_t* in_u16 = reinterpret_cast<const uint16_t*>(input);
        uint16_t* out_u16 = reinterpret_cast<uint16_t*>(output);

        // Hoist all (n, oh, ow) coordinate decoding OUTSIDE the K-loop!
        const int b_chunk = tid & (kBChunks - 1);
        const int b_i0 = tid / kBChunks;
        const int c_start = n_base + b_chunk * 32;
        const bool full_c = (c_start + 32 <= N_out);
        const bool same_row = full_c && ((c_start / OW) == ((c_start + 31) / OW));
        const int sr_n0 = same_row ? (c_start / HW_out) : 0;
        const int sr_rem = same_row ? (c_start - sr_n0 * HW_out) : 0;
        const int sr_oh0 = same_row ? (sr_rem / OW) : 0;
        const int sr_ow0 = same_row ? (sr_rem - sr_oh0 * OW) : 0;
        const int sr_base_ih = sr_oh0 * stride_h - pad_h;
        const int sr_base_iw = sr_ow0 * stride_w - pad_w;

        esimd_simd<int32_t, 32> col_idx(c_start, 1);
        esimd::simd_mask<32> col_mask = (col_idx < N_out);
        esimd_simd<int32_t, 32> c_safe = esimd::merge(col_idx, esimd_simd<int32_t, 32>(0), col_mask);
        esimd_simd<int32_t, 32> v_n = c_safe / HW_out;
        esimd_simd<int32_t, 32> v_rem = c_safe - v_n * HW_out;
        esimd_simd<int32_t, 32> v_oh = v_rem / OW;
        esimd_simd<int32_t, 32> v_ow = v_rem - v_oh * OW;
        esimd_simd<int32_t, 32> v_base_ih = v_oh * stride_h - pad_h;
        esimd_simd<int32_t, 32> v_base_iw = v_ow * stride_w - pad_w;
        esimd_simd<int32_t, 32> v_n_off = v_n * CHW_in;

        // Precompute incremental (ic, kh, kw) step for +32 along K (zero div/mod inside K-loop!)
        const int step_ic = kBK / KHW;
        const int step_rem = kBK - step_ic * KHW;
        const int step_kh = step_rem / KW;
        const int step_kw = step_rem - step_kh * KW;

        int t_ic[kBTasks], t_kh[kBTasks], t_kw[kBTasks];
#pragma unroll
        for (int t = 0; t < kBTasks; ++t) {
            const int bk_init = 2 * (b_i0 + t * (16 / kBTasks));
            t_ic[t] = bk_init / KHW;
            const int rem = bk_init - t_ic[t] * KHW;
            t_kh[t] = rem / KW;
            t_kw[t] = rem - t_kh[t] * KW;
        }

        const int r0 = m_base + tid * 2;
        const int r1 = r0 + 1;

        esimd_simd<uint16_t, 32> a_r0, a_r1;
        esimd_simd<uint16_t, 32> b_lo[kBTasks], b_hi[kBTasks];

        auto load_b_k = [&](int ic, int kh, int kw) SYCL_ESIMD_FUNCTION -> esimd_simd<uint16_t, 32> {
            if (ic >= C_in) return esimd_simd<uint16_t, 32>(0);
            if (same_row) {
                const int ih = sr_base_ih + kh * dilation_h;
                if (ih < 0 || ih >= H) return esimd_simd<uint16_t, 32>(0);
                const int iw0 = sr_base_iw + kw * dilation_w;
                const int64_t row_base =
                    static_cast<int64_t>(sr_n0 * C_in + ic) * HW_in + static_cast<int64_t>(ih) * W;
                if (stride_w == 1) {
                    if (iw0 >= 0 && iw0 + 32 <= W) {
                        const int64_t off = row_base + iw0;
                        if ((off & 1) == 0) {
                            return esimd::block_load<uint16_t, 32>(in_u16 + off, kLscBlockProps);
                        } else if (iw0 + 33 <= W && off >= 1) {
                            esimd_simd<uint16_t, 32> tmp =
                                esimd::block_load<uint16_t, 32>(in_u16 + off - 1, kLscBlockProps);
                            esimd_simd<uint16_t, 32> out;
                            out.template select<31, 1>(0) = tmp.template select<31, 1>(1);
                            esimd_simd<uint32_t, 1> tail = esimd::block_load<uint32_t, 1>(
                                reinterpret_cast<const uint32_t*>(in_u16 + off + 31), kLscBlockProps);
                            out[31] = static_cast<uint16_t>(tail[0] & 0xFFFFu);
                            return out;
                        }
                    }
                } else if (stride_w == 2) {
                    if (iw0 >= 0 && iw0 + 64 <= W && ((row_base + iw0) & 1) == 0) {
                        esimd_simd<uint16_t, 64> tmp =
                            esimd::block_load<uint16_t, 64>(in_u16 + row_base + iw0, kLscBlockProps);
                        return tmp.template select<32, 2>(0).read();
                    } else if (iw0 >= 1 && iw0 + 63 <= W && ((row_base + iw0) & 1) == 1) {
                        esimd_simd<uint16_t, 64> tmp = esimd::block_load<uint16_t, 64>(
                            in_u16 + row_base + iw0 - 1, kLscBlockProps);
                        return tmp.template select<32, 2>(1).read();
                    } else if (iw0 == -1 && 64 <= W && (row_base & 1) == 0) {
                        // Left border for 3x3s2p1 (kw=0, ow0=0): iw = -1, 1, 3, ..., 61!
                        esimd_simd<uint16_t, 64> tmp =
                            esimd::block_load<uint16_t, 64>(in_u16 + row_base, kLscBlockProps);
                        esimd_simd<uint16_t, 32> out;
                        out[0] = 0;
                        out.template select<31, 1>(1) = tmp.template select<31, 2>(1);
                        return out;
                    }
                }
            }
            esimd_simd<int32_t, 32> ih = v_base_ih + kh * dilation_h;
            esimd_simd<int32_t, 32> iw = v_base_iw + kw * dilation_w;
            esimd::simd_mask<32> valid = col_mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W);
            esimd_simd<int32_t, 32> elem_off = v_n_off + ic * HW_in + ih * W + iw;
            return esimd_lsc_gather_u16_32(in_u16, elem_off, valid);
        };

        auto stage_load = [&](int kt) SYCL_ESIMD_FUNCTION {
            const int k0 = kt * kBK;
            const int valid_k = (k0 + kBK <= K_gemm) ? kBK : (K_gemm - k0);
            a_r0 = (r0 < C_out) ? esimd_lsc_load_row_u16_32(w_u16, static_cast<int64_t>(r0) * K_gemm + k0, valid_k)
                                : esimd_simd<uint16_t, 32>(0);
            a_r1 = (r1 < C_out) ? esimd_lsc_load_row_u16_32(w_u16, static_cast<int64_t>(r1) * K_gemm + k0, valid_k)
                                : esimd_simd<uint16_t, 32>(0);

#pragma unroll
            for (int t = 0; t < kBTasks; ++t) {
                const int ic0 = t_ic[t], kh0 = t_kh[t], kw0 = t_kw[t];
                b_lo[t] = load_b_k(ic0, kh0, kw0);

                int kw1 = kw0 + 1, kh1 = kh0, ic1 = ic0;
                if (kw1 >= KW) {
                    kw1 = 0;
                    kh1 += 1;
                    if (kh1 >= KH) {
                        kh1 = 0;
                        ic1 += 1;
                    }
                }
                b_hi[t] = load_b_k(ic1, kh1, kw1);

                // Advance (ic, kh, kw) by +32 for next kt
                int nkw = kw0 + step_kw;
                int nkh = kh0 + step_kh;
                int nic = ic0 + step_ic;
                if (nkw >= KW) {
                    nkw -= KW;
                    nkh += 1;
                }
                if (nkh >= KH) {
                    nkh -= KH;
                    nic += 1;
                }
                t_ic[t] = nic;
                t_kh[t] = nkh;
                t_kw[t] = nkw;
            }
        };

        auto stage_store = [&](int buf) SYCL_ESIMD_FUNCTION {
            const int a_base = buf * kStageBytes;
            const int b_base = a_base + kABufBytes;
            esimd_simd<uint16_t, 32> ak0, ak1;
            ak0.template select<16, 1>(0) = a_r0.template select<16, 1>(0);
            ak0.template select<16, 1>(16) = a_r1.template select<16, 1>(0);
            ak1.template select<16, 1>(0) = a_r0.template select<16, 1>(16);
            ak1.template select<16, 1>(16) = a_r1.template select<16, 1>(16);
            esimd::slm_block_store<uint16_t, 32>(a_base + tid * 64, ak0);
            esimd::slm_block_store<uint16_t, 32>(a_base + kAStepBytes + tid * 64, ak1);

#pragma unroll
            for (int t = 0; t < kBTasks; ++t) {
                const int b_i = b_i0 + t * (16 / kBTasks);
                const int b_kstep = b_i >> 3;
                const int b_i_in = b_i & 7;
                const int b_tile_base =
                    (b_kstep * kBNtiles + b_chunk * 4) * kBOpBytes + b_i_in * 32;
                esimd_simd<uint16_t, 64> b_pack;
                b_pack.template select<32, 2>(0) = b_lo[t];
                b_pack.template select<32, 2>(1) = b_hi[t];
                esimd_simd<uint32_t, 32> b32 = b_pack.template bit_cast_view<uint32_t>();
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    esimd::slm_block_store<uint32_t, 8>(
                        b_base + b_tile_base + q * kBOpBytes,
                        b32.template select<8, 1>(q * 8).read());
                }
            }
        };

        esimd_simd<float, 64> acc[kTmHalves][kNacc];
#pragma unroll
        for (int h = 0; h < kTmHalves; ++h)
#pragma unroll
            for (int i = 0; i < kNacc; ++i) acc[h][i] = 0.0f;

        const int a_tid_off = (tid_m * kTM) * 32 + (tid & 1) * 128;

        auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
            const int a_base = cur * kStageBytes;
            const int b_base = a_base + kABufBytes;
#pragma unroll
            for (int kstep = 0; kstep < kAKsteps; ++kstep) {
                const int t0 = (kstep * kBNtiles + tid_n * 2 + 0) * kBOpBytes;
                const int t1 = (kstep * kBNtiles + tid_n * 2 + 1) * kBOpBytes;
                esimd_simd<T, 128> b0 = esimd::slm_block_load<T, 128>(b_base + t0);
                esimd_simd<T, 128> b1 = esimd::slm_block_load<T, 128>(b_base + t1);
#pragma unroll
                for (int h = 0; h < kTmHalves; ++h) {
                    esimd_simd<T, 64> a_half = esimd::slm_block_load<T, 64>(
                        a_base + kstep * kAStepBytes + a_tid_off + h * 256);
                    acc[h][0] = esimd::xmx::dpasw<8, 8, float>(acc[h][0], b0, a_half);
                    acc[h][1] = esimd::xmx::dpasw<8, 8, float>(acc[h][1], b1, a_half);
                }
            }
        };

        stage_load(0);
        stage_store(0);
        esimd::barrier();
        for (int kt = 0; kt < nk - 1; ++kt) {
            const int cur = kt & 1;
            stage_load(kt + 1);
            compute_stage(cur);
            stage_store(cur ^ 1);
            esimd::barrier();
        }
        compute_stage((nk - 1) & 1);

        // Epilogue: bias[oc] + act + coalesced NCHW writeback
        const int row0 = m_base + tid_m * kTM;
        const int col0 = n_base + tid_n * 16;
        const bool has_bias = (act_flags & 16) != 0;
        const int act_kind = act_flags & 15;

        const bool full_c16 = (col0 + 16 <= N_out);
        const bool same_n16 = full_c16 && ((col0 / HW_out) == ((col0 + 15) / HW_out));
        const int out_n0 = same_n16 ? (col0 / HW_out) : 0;
        const int out_rem0 = same_n16 ? (col0 - out_n0 * HW_out) : 0;

        esimd_simd<int32_t, 16> oc_idx(col0, 1);
        esimd::simd_mask<16> out_mask = (oc_idx < N_out);
        esimd_simd<int32_t, 16> oc_safe = esimd::merge(oc_idx, esimd_simd<int32_t, 16>(0), out_mask);
        esimd_simd<int32_t, 16> out_vn = oc_safe / HW_out;
        esimd_simd<int32_t, 16> out_vrem = oc_safe - out_vn * HW_out;
        esimd_simd<int32_t, 16> out_vbase = out_vn * (C_out * HW_out) + out_vrem;

        const uint16_t* bias_u16 = reinterpret_cast<const uint16_t*>(bias);

#pragma unroll
        for (int h = 0; h < kTmHalves; ++h) {
#pragma unroll
            for (int m = 0; m < kDpasM; ++m) {
                const int r = row0 + h * kDpasM + m;
                if (r < C_out) {
                    esimd_simd<float, 16> row16;
                    row16.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
                    row16.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
                    if (has_bias) {
                        const uint16_t b_raw = esimd_lsc_load_scalar_u16(bias_u16 + r);
                        row16 += static_cast<float>(sycl::bit_cast<T>(b_raw));
                    }
                    esimd_apply_act<16>(row16, act_kind);
                    esimd_simd<T, 16> out16 = esimd::convert<T>(row16);
                    if (same_n16) {
                        const int64_t off = (static_cast<int64_t>(out_n0) * C_out + r) * HW_out + out_rem0;
                        if ((off & 1) == 0) {
                            esimd::block_store<T, 16>(output + off, out16, kLscBlockStoreProps);
                            continue;
                        }
                    }
                    esimd_simd<uint32_t, 16> byte_off =
                        esimd::convert<uint32_t>(out_vbase + r * HW_out) * 2u;
                    esimd_simd<uint16_t, 16> out16_u16 = out16.template bit_cast_view<uint16_t>();
                    esimd::scatter<uint16_t, 16>(out_u16, byte_off, out16_u16, out_mask, kLscStoreProps);
                }
            }
        }
    }
};

// =========================================================================
// PATH A3: BF16 ConvTranspose2D ESIMD Phase-Decomposed XMX dpasw<8,8>
//   For groups==1, dilation==1, C_out>=16, C_in>=16.
//   BM=64, BN=64 (16KB) or BN=128 (24KB, 2x fewer A weight gathers!),
//   BK=32, WG=32 (8x4), GRF=256, split_barrier double-buffered prefetch.
// =========================================================================

template <int kBN>
struct ConvTranspose2dBf16XmxKernel {
    const bf16* input;
    const bf16* weight; // [C_in, C_out, KH, KW]
    const bf16* bias;
    bf16* output;
    int N;
    int C_in;
    int H;
    int W;
    int C_out;
    int KH;
    int KW;
    int OH;
    int OW;
    int stride_h;
    int stride_w;
    int pad_h;
    int pad_w;
    int act_flags;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kBM = 64;
        constexpr int kBK = 32;
        constexpr int kDpasK = 16;
        constexpr int kDpasN = 8;
        constexpr int kBOpBytes = 256;
        constexpr int kBNtiles = kBN / kDpasN;               // 8 or 16
        constexpr int kAStepBytes = kBM * kDpasK * 2;        // 2048
        constexpr int kABufBytes = 2 * kAStepBytes;          // 4096
        constexpr int kBBufBytes = 2 * kBNtiles * kBOpBytes; // 4096 or 8192
        constexpr int kStageBytes = kABufBytes + kBBufBytes; // 8192 or 12288
        constexpr int kSlmBytes = 2 * kStageBytes;           // 16384 or 24576
        constexpr int kBChunks = kBN / 32;                   // 2 or 4
        constexpr int kBTasks = kBN / 64;                    // 1 or 2
        constexpr int kTN = kBN / 4;                         // 16 or 32
        constexpr int kNacc = kTN / 8;                       // 2 or 4
        static_assert(kBN == 64 || kBN == 128, "kBN must be 64 or 128");

        esimd::slm_init<kSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id()); // 0..31

        const int grid_m = (C_out + kBM - 1) / kBM;
        const int max_oh_cnt = (OH + stride_h - 1) / stride_h;
        const int max_ow_cnt = (OW + stride_w - 1) / stride_w;
        const int max_grid_n = (N * max_oh_cnt * max_ow_cnt + kBN - 1) / kBN;
        const int wgs_per_phase = grid_m * max_grid_n;

        const int phase = gid / wgs_per_phase;
        const int rem_g = gid - phase * wgs_per_phase;
        const int bm = rem_g / max_grid_n;
        const int bn = rem_g - bm * max_grid_n;

        const int ph = phase / stride_w;
        const int pw = phase - ph * stride_w;
        if (ph >= OH || pw >= OW) return;

        const int oh_cnt = (OH - ph + stride_h - 1) / stride_h;
        const int ow_cnt = (OW - pw + stride_w - 1) / stride_w;
        const int hw_phase = oh_cnt * ow_cnt;
        const int n_phase = N * hw_phase;
        const int n_base = bn * kBN;
        if (n_base >= n_phase) return;

        const int m_base = bm * kBM;
        const int tid_m = tid >> 2;
        const int tid_n = tid & 3;

        const int kh_start = (ph + pad_h) % stride_h;
        const int kw_start = (pw + pad_w) % stride_w;
        const int kh_cnt = (kh_start < KH) ? ((KH - 1 - kh_start) / stride_h + 1) : 0;
        const int kw_cnt = (kw_start < KW) ? ((KW - 1 - kw_start) / stride_w + 1) : 0;
        const int khw_eff = kh_cnt * kw_cnt;
        const int K_eff = C_in * khw_eff;

        const int ih_bias = (ph + pad_h - kh_start) / stride_h;
        const int iw_bias = (pw + pad_w - kw_start) / stride_w;

        const uint16_t* w_u16 = reinterpret_cast<const uint16_t*>(weight);
        const uint16_t* in_u16 = reinterpret_cast<const uint16_t*>(input);
        uint16_t* out_u16 = reinterpret_cast<uint16_t*>(output);

        esimd_simd<float, 64> acc[kNacc];
#pragma unroll
        for (int i = 0; i < kNacc; ++i) acc[i] = 0.0f;

        if (K_eff > 0) {
            const int nk = (K_eff + kBK - 1) / kBK;
            const int HW_in = H * W;
            const int CHW_in = C_in * HW_in;
            const int KHW_w = KH * KW;

            const int b_chunk = tid & (kBChunks - 1); // 0..1 or 0..3
            const int b_i0 = tid / kBChunks;          // 0..15 or 0..7

            const int c_start = n_base + b_chunk * 32;
            const bool full_c = (c_start + 32 <= n_phase);
            const bool same_row = full_c && ((c_start / ow_cnt) == ((c_start + 31) / ow_cnt));
            const int sr_n0 = same_row ? (c_start / hw_phase) : 0;
            const int sr_rem = same_row ? (c_start - sr_n0 * hw_phase) : 0;
            const int sr_ohi = same_row ? (sr_rem / ow_cnt) : 0;
            const int sr_owi = same_row ? (sr_rem - sr_ohi * ow_cnt) : 0;

            esimd_simd<int32_t, 32> col_idx(c_start, 1);
            esimd::simd_mask<32> col_mask = (col_idx < n_phase);
            esimd_simd<int32_t, 32> c_safe = esimd::merge(col_idx, esimd_simd<int32_t, 32>(0), col_mask);
            esimd_simd<int32_t, 32> v_n = c_safe / hw_phase;
            esimd_simd<int32_t, 32> v_rem = c_safe - v_n * hw_phase;
            esimd_simd<int32_t, 32> v_ohi = v_rem / ow_cnt;
            esimd_simd<int32_t, 32> v_owi = v_rem - v_ohi * ow_cnt;
            esimd_simd<int32_t, 32> v_n_off = v_n * CHW_in;

            const int r0 = m_base + tid * 2;
            const int r1 = r0 + 1;
            const int a_load_off = tid_m * 256 + (tid & 1) * 128;

            const bool div32_fast = ((kBK % khw_eff) == 0);
            const int ic_step32 = div32_fast ? (kBK / khw_eff) : 0;
            const int w_off_step32 = ic_step32 * C_out * KHW_w;

            esimd_simd<int32_t, 32> w_off_base(0);
            if (div32_fast) {
                esimd_simd<int32_t, 32> kk0(0, 1);
                esimd_simd<int32_t, 32> v_ic0 = kk0 / khw_eff;
                esimd_simd<int32_t, 32> v_kr0 = kk0 - v_ic0 * khw_eff;
                esimd_simd<int32_t, 32> v_khi0 = v_kr0 / kw_cnt;
                esimd_simd<int32_t, 32> v_kwi0 = v_kr0 - v_khi0 * kw_cnt;
                esimd_simd<int32_t, 32> v_kh0 = kh_start + v_khi0 * stride_h;
                esimd_simd<int32_t, 32> v_kw0 = kw_start + v_kwi0 * stride_w;
                w_off_base = v_ic0 * (C_out * KHW_w) + v_kh0 * KW + v_kw0;
            }

            int b_ic0_init[kBTasks], b_khi0[kBTasks], b_kwi0[kBTasks];
            int b_ic1_init[kBTasks], b_khi1[kBTasks], b_kwi1[kBTasks];
#pragma unroll
            for (int t = 0; t < kBTasks; ++t) {
                const int b_i = b_i0 + t * (16 / kBTasks);
                b_ic0_init[t] = (2 * b_i) / khw_eff;
                const int b_kr0 = (2 * b_i) - b_ic0_init[t] * khw_eff;
                b_khi0[t] = b_kr0 / kw_cnt;
                b_kwi0[t] = b_kr0 - b_khi0[t] * kw_cnt;
                b_ic1_init[t] = (2 * b_i + 1) / khw_eff;
                const int b_kr1 = (2 * b_i + 1) - b_ic1_init[t] * khw_eff;
                b_khi1[t] = b_kr1 / kw_cnt;
                b_kwi1[t] = b_kr1 - b_khi1[t] * kw_cnt;
            }

            auto load_a_row = [&](int oc, int kt, int k0) SYCL_ESIMD_FUNCTION -> esimd_simd<uint16_t, 32> {
                if (oc >= C_out) return esimd_simd<uint16_t, 32>(0);
                esimd_simd<int32_t, 32> kk(k0, 1);
                esimd::simd_mask<32> km = (kk < K_eff);
                if (div32_fast) {
                    esimd_simd<int32_t, 32> w_off = w_off_base + (kt * w_off_step32 + oc * KHW_w);
                    return esimd_lsc_gather_u16_32(w_u16, w_off, km);
                }
                esimd_simd<int32_t, 32> ks = esimd::merge(kk, esimd_simd<int32_t, 32>(0), km);
                esimd_simd<int32_t, 32> v_ic = ks / khw_eff;
                esimd_simd<int32_t, 32> v_kr = ks - v_ic * khw_eff;
                esimd_simd<int32_t, 32> v_khi = v_kr / kw_cnt;
                esimd_simd<int32_t, 32> v_kwi = v_kr - v_khi * kw_cnt;
                esimd_simd<int32_t, 32> v_kh = kh_start + v_khi * stride_h;
                esimd_simd<int32_t, 32> v_kw = kw_start + v_kwi * stride_w;
                esimd_simd<int32_t, 32> w_off = (v_ic * C_out + oc) * KHW_w + v_kh * KW + v_kw;
                return esimd_lsc_gather_u16_32(w_u16, w_off, km);
            };

            auto load_b_ic_kw = [&](int ic, int khi, int kwi) SYCL_ESIMD_FUNCTION -> esimd_simd<uint16_t, 32> {
                if (ic >= C_in) return esimd_simd<uint16_t, 32>(0);
                if (same_row) {
                    const int ih = sr_ohi + ih_bias - khi;
                    if (ih < 0 || ih >= H) return esimd_simd<uint16_t, 32>(0);
                    const int iw0 = sr_owi + iw_bias - kwi;
                    const int64_t row_base =
                        static_cast<int64_t>(sr_n0 * C_in + ic) * HW_in + static_cast<int64_t>(ih) * W;
                    if (iw0 >= 0 && iw0 + 32 <= W) {
                        if (((row_base + iw0) & 1) == 0) {
                            return esimd::block_load<uint16_t, 32>(in_u16 + row_base + iw0, kLscBlockProps);
                        }
                        esimd_simd<uint16_t, 32> tmp =
                            esimd::block_load<uint16_t, 32>(in_u16 + row_base + iw0 - 1, kLscBlockProps);
                        esimd_simd<uint16_t, 32> out;
                        out.template select<31, 1>(0) = tmp.template select<31, 1>(1);
                        out[31] = static_cast<uint16_t>(
                            esimd::block_load<uint32_t, 1>(
                                reinterpret_cast<const uint32_t*>(in_u16 + row_base + iw0 + 31), kLscBlockProps)[0] & 0xFFFFu);
                        return out;
                    } else if (iw0 == -1 && 32 <= W && (row_base & 1) == 0) {
                        esimd_simd<uint16_t, 32> tmp =
                            esimd::block_load<uint16_t, 32>(in_u16 + row_base, kLscBlockProps);
                        esimd_simd<uint16_t, 32> out;
                        out[0] = 0;
                        out.template select<31, 1>(1) = tmp.template select<31, 1>(0);
                        return out;
                    }
                }
                esimd_simd<int32_t, 32> ih = v_ohi + (ih_bias - khi);
                esimd_simd<int32_t, 32> iw = v_owi + (iw_bias - kwi);
                esimd::simd_mask<32> valid = col_mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W);
                esimd_simd<int32_t, 32> off = v_n_off + ic * HW_in + ih * W + iw;
                return esimd_lsc_gather_u16_32(in_u16, off, valid);
            };

            auto stage_load = [&](int kt,
                                  esimd_simd<uint16_t, 32>& ar0, esimd_simd<uint16_t, 32>& ar1,
                                  esimd_simd<uint16_t, 32> (&blo)[kBTasks],
                                  esimd_simd<uint16_t, 32> (&bhi)[kBTasks]) SYCL_ESIMD_FUNCTION {
                const int k0 = kt * kBK;
                ar0 = load_a_row(r0, kt, k0);
                ar1 = load_a_row(r1, kt, k0);
#pragma unroll
                for (int t = 0; t < kBTasks; ++t) {
                    if (div32_fast) {
                        blo[t] = load_b_ic_kw(b_ic0_init[t] + kt * ic_step32, b_khi0[t], b_kwi0[t]);
                        bhi[t] = load_b_ic_kw(b_ic1_init[t] + kt * ic_step32, b_khi1[t], b_kwi1[t]);
                    } else {
                        const int b_i = b_i0 + t * (16 / kBTasks);
                        const int bk0 = k0 + 2 * b_i;
                        const int bk1 = bk0 + 1;
                        if (bk0 < K_eff) {
                            const int ic = bk0 / khw_eff, kr = bk0 - ic * khw_eff;
                            blo[t] = load_b_ic_kw(ic, kr / kw_cnt, kr % kw_cnt);
                        } else {
                            blo[t] = 0;
                        }
                        if (bk1 < K_eff) {
                            const int ic = bk1 / khw_eff, kr = bk1 - ic * khw_eff;
                            bhi[t] = load_b_ic_kw(ic, kr / kw_cnt, kr % kw_cnt);
                        } else {
                            bhi[t] = 0;
                        }
                    }
                }
            };

            auto stage_store = [&](int buf,
                                   esimd_simd<uint16_t, 32>& ar0, esimd_simd<uint16_t, 32>& ar1,
                                   esimd_simd<uint16_t, 32> (&blo)[kBTasks],
                                   esimd_simd<uint16_t, 32> (&bhi)[kBTasks]) SYCL_ESIMD_FUNCTION {
                const int a_base = buf * kStageBytes;
                const int b_base = a_base + kABufBytes;
                esimd_simd<uint16_t, 32> ak0, ak1;
                ak0.template select<16, 1>(16) = ar1.template select<16, 1>(0);
                ak0.template select<16, 1>(0)  = ar0.template select<16, 1>(0);
                ak1.template select<16, 1>(16) = ar1.template select<16, 1>(16);
                ak1.template select<16, 1>(0)  = ar0.template select<16, 1>(16);
                esimd::slm_block_store<uint16_t, 32>(a_base + tid * 64, ak0);
                esimd::slm_block_store<uint16_t, 32>(a_base + kAStepBytes + tid * 64, ak1);

#pragma unroll
                for (int t = 0; t < kBTasks; ++t) {
                    const int b_i = b_i0 + t * (16 / kBTasks);
                    const int b_kstep = b_i >> 3;
                    const int b_i_in = b_i & 7;
                    const int b_tile_base = (b_kstep * kBNtiles + b_chunk * 4) * kBOpBytes + b_i_in * 32;
                    esimd_simd<uint16_t, 64> b_pack;
                    b_pack.template select<32, 2>(1) = bhi[t];
                    b_pack.template select<32, 2>(0) = blo[t];
                    esimd_simd<uint32_t, 32> b32 = b_pack.template bit_cast_view<uint32_t>();
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        esimd::slm_block_store<uint32_t, 8>(
                            b_base + b_tile_base + q * kBOpBytes,
                            b32.template select<8, 1>(q * 8).read());
                    }
                }
            };

            auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
                const int a_base = cur * kStageBytes;
                const int b_base = a_base + kABufBytes;
#pragma unroll
                for (int kstep = 0; kstep < 2; ++kstep) {
                    esimd_simd<bf16, 64> a_half =
                        esimd::slm_block_load<bf16, 64>(a_base + kstep * kAStepBytes + a_load_off);
                    const int t0 = (kstep * kBNtiles + tid_n * kNacc) * kBOpBytes;
#pragma unroll
                    for (int i = 0; i < kNacc; ++i) {
                        esimd_simd<bf16, 128> bv = esimd::slm_block_load<bf16, 128>(b_base + t0 + i * kBOpBytes);
                        acc[i] = esimd::xmx::dpasw<8, 8, float>(acc[i], bv, a_half);
                    }
                }
            };

            esimd_simd<uint16_t, 32> a0_r0, a0_r1, a1_r0, a1_r1;
            esimd_simd<uint16_t, 32> b0_lo[kBTasks], b0_hi[kBTasks], b1_lo[kBTasks], b1_hi[kBTasks];

            stage_load(0, a0_r0, a0_r1, b0_lo, b0_hi);
            stage_store(0, a0_r0, a0_r1, b0_lo, b0_hi);
            conv_slm_fence_group();
            conv_sbar_signal();
            if (nk > 1) stage_load(1, a1_r0, a1_r1, b1_lo, b1_hi);
            if (nk > 2) stage_load(2, a0_r0, a0_r1, b0_lo, b0_hi);
            conv_sbar_wait();

            if (nk == 1) {
                compute_stage(0);
            } else {
                int kt = 0;
                for (; kt + 1 < nk - 2; kt += 2) {
                    stage_store(1, a1_r0, a1_r1, b1_lo, b1_hi);
                    compute_stage(0);
                    conv_slm_fence_group();
                    conv_sbar_signal();
                    if (kt + 3 < nk) stage_load(kt + 3, a1_r0, a1_r1, b1_lo, b1_hi);
                    conv_sbar_wait();

                    stage_store(0, a0_r0, a0_r1, b0_lo, b0_hi);
                    compute_stage(1);
                    conv_slm_fence_group();
                    conv_sbar_signal();
                    if (kt + 4 < nk) stage_load(kt + 4, a0_r0, a0_r1, b0_lo, b0_hi);
                    conv_sbar_wait();
                }
                if (kt < nk - 2) {
                    stage_store(1, a1_r0, a1_r1, b1_lo, b1_hi);
                    compute_stage(0);
                    conv_slm_fence_group();
                    conv_sbar_signal();
                    conv_sbar_wait();
                    stage_store(0, a0_r0, a0_r1, b0_lo, b0_hi);
                    compute_stage(1);
                    conv_slm_fence_group();
                    conv_sbar_signal();
                    conv_sbar_wait();
                    compute_stage(0);
                } else {
                    stage_store(1, a1_r0, a1_r1, b1_lo, b1_hi);
                    compute_stage(0);
                    conv_slm_fence_group();
                    conv_sbar_signal();
                    conv_sbar_wait();
                    compute_stage(1);
                }
            }
        }

        // Writeback to output[n, oc, ph + ohi*stride_h, pw + owi*stride_w]
        const int row0 = m_base + tid_m * 8;
        const int col0 = n_base + tid_n * kTN;
        const bool has_bias = (act_flags & 16) != 0;
        const int act_kind = act_flags & 15;
        const int HW_out = OH * OW;

        esimd_simd<float, 8> bias_v(0.0f);
        if (has_bias) {
            if (row0 + 8 <= C_out) {
                bias_v = esimd::convert<float>(esimd::block_load<bf16, 8>(bias + row0, kLscBlockProps));
            } else {
                const uint16_t* bu = reinterpret_cast<const uint16_t*>(bias);
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (row0 + m < C_out) bias_v[m] = static_cast<float>(sycl::bit_cast<bf16>(esimd_lsc_load_scalar_u16(bu + row0 + m)));
                }
            }
        }

#pragma unroll
        for (int g = 0; g < kNacc / 2; ++g) {
            const int c_g = col0 + g * 16;
            esimd_simd<int32_t, 16> oc_idx(c_g, 1);
            esimd::simd_mask<16> out_mask = (oc_idx < n_phase);
            esimd_simd<int32_t, 16> oc_safe = esimd::merge(oc_idx, esimd_simd<int32_t, 16>(0), out_mask);
            esimd_simd<int32_t, 16> o_vn = oc_safe / hw_phase;
            esimd_simd<int32_t, 16> o_vrem = oc_safe - o_vn * hw_phase;
            esimd_simd<int32_t, 16> o_voh = ph + (o_vrem / ow_cnt) * stride_h;
            esimd_simd<int32_t, 16> o_vow = pw + (o_vrem - (o_vrem / ow_cnt) * ow_cnt) * stride_w;
            esimd_simd<int32_t, 16> o_vbase = o_vn * (C_out * HW_out) + o_voh * OW + o_vow;

#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int r = row0 + m;
                if (r < C_out) {
                    esimd_simd<float, 16> row16;
                    row16.template select<8, 1>(0) = acc[g * 2 + 0].template select<8, 1>(m * 8);
                    row16.template select<8, 1>(8) = acc[g * 2 + 1].template select<8, 1>(m * 8);
                    if (has_bias) row16 += static_cast<float>(bias_v[m]);
                    esimd_apply_act<16>(row16, act_kind);
                    esimd_simd<bf16, 16> out16 = esimd::convert<bf16>(row16);
                    esimd_simd<uint32_t, 16> byte_off =
                        esimd::convert<uint32_t>(o_vbase + r * HW_out) * 2u;
                    esimd_simd<uint16_t, 16> out16_u16 = out16.template bit_cast_view<uint16_t>();
                    esimd::scatter<uint16_t, 16>(out_u16, byte_off, out16_u16, out_mask, kLscStoreProps);
                }
            }
        }
    }
};

// =========================================================================
// PATH B: Depthwise Conv2D (Zero-SLM ESIMD Sliding-Window + SLM Fallback)
// =========================================================================

template <typename T, int N>
SYCL_ESIMD_FUNCTION inline esimd_simd<float, N> esimd_load_f32(const T* ptr) {
    if constexpr (std::is_same_v<T, bf16>) {
        esimd_simd<bf16, N> v = esimd::block_load<bf16, N>(ptr, kLscBlockProps);
        return esimd::convert<float>(v);
    } else if constexpr (std::is_same_v<T, f16>) {
        esimd_simd<f16, N> v = esimd::block_load<f16, N>(ptr, kLscBlockProps);
        return esimd::convert<float>(v);
    } else {
        return esimd::block_load<float, N>(ptr, kLscBlockProps);
    }
}

template <typename T, int N>
SYCL_ESIMD_FUNCTION inline void esimd_store_from_f32(T* ptr, esimd_simd<float, N> v) {
    if constexpr (std::is_same_v<T, bf16>) {
        esimd_simd<bf16, N> out = esimd::convert<bf16>(v);
        esimd::block_store<bf16, N>(ptr, out, kLscBlockStoreProps);
    } else if constexpr (std::is_same_v<T, f16>) {
        esimd_simd<f16, N> out = esimd::convert<f16>(v);
        esimd::block_store<f16, N>(ptr, out, kLscBlockStoreProps);
    } else {
        esimd::block_store<float, N>(ptr, v, kLscBlockStoreProps);
    }
}

template <typename T>
SYCL_ESIMD_FUNCTION inline float esimd_load_scalar_f32(const T* ptr) {
    if constexpr (std::is_same_v<T, bf16>) {
        return static_cast<float>(sycl::bit_cast<bf16>(
            esimd_lsc_load_scalar_u16(reinterpret_cast<const uint16_t*>(ptr))));
    } else if constexpr (std::is_same_v<T, f16>) {
        return static_cast<float>(sycl::bit_cast<f16>(
            esimd_lsc_load_scalar_u16(reinterpret_cast<const uint16_t*>(ptr))));
    } else {
        esimd_simd<uint32_t, 1> off(0u);
        esimd::simd_mask<1> m(1);
        esimd_simd<float, 1> z(0.0f);
        return esimd::gather<float, 1>(ptr, off, m, z, kLscCachedProps)[0];
    }
}

template <typename T>
struct DepthwiseConv2d3x3S1EsimdKernel {
    const T* input;
    const T* weight; // [C, 1, 3, 3]
    const T* bias;
    T* output;
    int N;
    int C;
    int H;
    int W;
    int act_flags;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        // Zero SLM, zero barrier! Each thread computes a 16-row x 16-col strip using a 3-row sliding window.
        // Requires pad_h == 1, pad_w == 1, stride == 1, dilation == 1, W % 16 == 0.
        const int g_idx = static_cast<int>(it.get_global_linear_id());
        const int strips_w = W >> 4;
        const int tiles_h = (H + 15) >> 4;
        const int tiles_hw = tiles_h * strips_w;
        const int total = N * C * tiles_hw;
        if (g_idx >= total) return;

        const int nc = g_idx / tiles_hw;
        const int rem = g_idx - nc * tiles_hw;
        const int ty = rem / strips_w;
        const int tx = rem - ty * strips_w;
        const int c = nc % C;

        const int oh0 = ty * 16;
        const int oh_end = (oh0 + 16 < H) ? (oh0 + 16) : H;
        const int ow0 = tx * 16;

        const T* in_nc = input + static_cast<size_t>(nc) * H * W;
        T* out_nc = output + static_cast<size_t>(nc) * H * W;
        const T* w_c = weight + static_cast<size_t>(c) * 9;

        const float w00 = esimd_load_scalar_f32(w_c + 0);
        const float w01 = esimd_load_scalar_f32(w_c + 1);
        const float w02 = esimd_load_scalar_f32(w_c + 2);
        const float w10 = esimd_load_scalar_f32(w_c + 3);
        const float w11 = esimd_load_scalar_f32(w_c + 4);
        const float w12 = esimd_load_scalar_f32(w_c + 5);
        const float w20 = esimd_load_scalar_f32(w_c + 6);
        const float w21 = esimd_load_scalar_f32(w_c + 7);
        const float w22 = esimd_load_scalar_f32(w_c + 8);

        const bool has_bias = (act_flags & 16) != 0;
        const int act_kind = act_flags & 15;
        const float bval = has_bias ? esimd_load_scalar_f32(bias + c) : 0.0f;

        const bool has_left = (ow0 > 0);
        const bool has_right = (ow0 + 16 < W);

        auto load_row = [&](int ih, esimd_simd<float, 16>& mid,
                            esimd_simd<float, 16>& left_v,
                            esimd_simd<float, 16>& right_v) SYCL_ESIMD_FUNCTION {
            if (ih < 0 || ih >= H) {
                mid = 0.0f;
                left_v = 0.0f;
                right_v = 0.0f;
                return;
            }
            const T* rp = in_nc + static_cast<size_t>(ih) * W + ow0;
            mid = esimd_load_f32<T, 16>(rp);
            left_v.template select<15, 1>(1) = mid.template select<15, 1>(0);
            left_v[0] = has_left ? esimd_load_scalar_f32(rp - 1) : 0.0f;
            right_v.template select<15, 1>(0) = mid.template select<15, 1>(1);
            right_v[15] = has_right ? esimd_load_scalar_f32(rp + 16) : 0.0f;
        };

        esimd_simd<float, 16> m0, l0, r0;
        esimd_simd<float, 16> m1, l1, r1;
        esimd_simd<float, 16> m2, l2, r2;
        load_row(oh0 - 1, m0, l0, r0);
        load_row(oh0,     m1, l1, r1);

        for (int oh = oh0; oh < oh_end; ++oh) {
            load_row(oh + 1, m2, l2, r2);
            esimd_simd<float, 16> acc(bval);
            acc += l0 * w00 + m0 * w01 + r0 * w02;
            acc += l1 * w10 + m1 * w11 + r1 * w12;
            acc += l2 * w20 + m2 * w21 + r2 * w22;
            esimd_apply_act<16>(acc, act_kind);
            esimd_store_from_f32<T, 16>(out_nc + static_cast<size_t>(oh) * W + ow0, acc);
            m0 = m1; l0 = l1; r0 = r1;
            m1 = m2; l1 = l2; r1 = r2;
        }
    }
};

template <typename T>
struct DepthwiseConv2d3x3S1Kernel {
    const T* input;
    const T* weight; // [C, 1, 3, 3]
    const T* bias;
    T* output;
    int N;
    int C;
    int H;
    int W;
    int OH;
    int OW;
    int pad_h;
    int pad_w;
    int act_flags;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        // WG=128 (8 rows x 16 cols), each thread computes 2 pixels along W -> tile 8x32
        // Input halo tile: (8+2) x (32+2) = 10 x 34 floats (stride 36 -> 1,440 B SLM)
        auto grp = it.get_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[10 * 36]>(grp);
        float* tile = *smem;

        const int lid = static_cast<int>(it.get_local_id(0));
        const int ly = lid >> 4;  // 0..7
        const int lx = lid & 15;  // 0..15

        const int tiles_w = (OW + 31) / 32;
        const int tiles_h = (OH + 7) / 8;
        const int tiles_hw = tiles_h * tiles_w;
        const int gid = static_cast<int>(it.get_group(0));
        const int nc = gid / tiles_hw;
        const int rem = gid - nc * tiles_hw;
        const int ty = rem / tiles_w;
        const int tx = rem - ty * tiles_w;

        const int n = nc / C;
        const int c = nc - n * C;
        if (n >= N) return;

        const int oh_base = ty * 8;
        const int ow_base = tx * 32;
        const int ih_base = oh_base - pad_h;
        const int iw_base = ow_base - pad_w;

        const T* in_nc = input + static_cast<size_t>(nc) * H * W;
        const T* w_c = weight + static_cast<size_t>(c) * 9;

        // Load 9 kernel weights into registers once
        float w00 = static_cast<float>(w_c[0]), w01 = static_cast<float>(w_c[1]), w02 = static_cast<float>(w_c[2]);
        float w10 = static_cast<float>(w_c[3]), w11 = static_cast<float>(w_c[4]), w12 = static_cast<float>(w_c[5]);
        float w20 = static_cast<float>(w_c[6]), w21 = static_cast<float>(w_c[7]), w22 = static_cast<float>(w_c[8]);

        // Cooperatively load 10 x 34 = 340 halo pixels into SLM (coalesced along W!)
        for (int idx = lid; idx < 10 * 34; idx += 128) {
            const int sy = idx / 34;
            const int sx = idx - sy * 34;
            const int ih = ih_base + sy;
            const int iw = iw_base + sx;
            float val = 0.0f;
            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                val = static_cast<float>(in_nc[static_cast<size_t>(ih) * W + iw]);
            }
            tile[sy * 36 + sx] = val;
        }
        sycl::group_barrier(grp);

        const int oh = oh_base + ly;
        if (oh >= OH) return;

        const bool has_bias = (act_flags & 16) != 0;
        const int act_kind = act_flags & 15;
        const float bval = has_bias ? static_cast<float>(bias[c]) : 0.0f;
        T* out_row = output + (static_cast<size_t>(nc) * OH + oh) * OW;

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int sx = lx + p * 16;
            const int ow = ow_base + sx;
            if (ow < OW) {
                const float* r0 = tile + ly * 36 + sx;
                const float* r1 = tile + (ly + 1) * 36 + sx;
                const float* r2 = tile + (ly + 2) * 36 + sx;
                float acc = bval;
                acc = sycl::fma(r0[0], w00, acc);
                acc = sycl::fma(r0[1], w01, acc);
                acc = sycl::fma(r0[2], w02, acc);
                acc = sycl::fma(r1[0], w10, acc);
                acc = sycl::fma(r1[1], w11, acc);
                acc = sycl::fma(r1[2], w12, acc);
                acc = sycl::fma(r2[0], w20, acc);
                acc = sycl::fma(r2[1], w21, acc);
                acc = sycl::fma(r2[2], w22, acc);
                out_row[ow] = static_cast<T>(sycl_apply_act(acc, act_kind));
            }
        }
    }
};

template <typename T>
struct DepthwiseConv2dGenKernel {
    const T* input;
    const T* weight;
    const T* bias;
    T* output;
    int N;
    int C;
    int H;
    int W;
    int KH;
    int KW;
    int OH;
    int OW;
    int stride_h;
    int stride_w;
    int pad_h;
    int pad_w;
    int dilation_h;
    int dilation_w;
    int act_flags;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        const int HW_out = OH * OW;
        const int total = N * C * HW_out;
        if (idx >= total) return;

        const int ow = idx % OW;
        const int t0 = idx / OW;
        const int oh = t0 % OH;
        const int nc = t0 / OH;
        const int c = nc % C;

        const T* in_nc = input + static_cast<size_t>(nc) * H * W;
        const T* w_c = weight + static_cast<size_t>(c) * KH * KW;

        const bool has_bias = (act_flags & 16) != 0;
        const int act_kind = act_flags & 15;
        float acc = has_bias ? static_cast<float>(bias[c]) : 0.0f;

        const int ih_base = oh * stride_h - pad_h;
        const int iw_base = ow * stride_w - pad_w;
        for (int kh = 0; kh < KH; ++kh) {
            const int ih = ih_base + kh * dilation_h;
            if (ih >= 0 && ih < H) {
                const T* in_row = in_nc + static_cast<size_t>(ih) * W;
                const T* w_row = w_c + kh * KW;
                for (int kw = 0; kw < KW; ++kw) {
                    const int iw = iw_base + kw * dilation_w;
                    if (iw >= 0 && iw < W) {
                        acc = sycl::fma(static_cast<float>(in_row[iw]),
                                        static_cast<float>(w_row[kw]), acc);
                    }
                }
            }
        }
        output[idx] = static_cast<T>(sycl_apply_act(acc, act_kind));
    }
};

// =========================================================================
// PATH C: General Direct Conv2D (F32 / Grouped / Small Channels)
//   4x output-channel register blocking + coalesced subgroup along OW!
// =========================================================================

template <typename T>
struct Conv2dDirectKernel {
    const T* input;
    const T* weight;
    const T* bias;
    T* output;
    int N;
    int C_in;
    int H;
    int W;
    int C_out;
    int KH;
    int KW;
    int OH;
    int OW;
    int stride_h;
    int stride_w;
    int pad_h;
    int pad_w;
    int dilation_h;
    int dilation_w;
    int groups;
    int act_flags;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int oc_per_g = C_out / groups;
        const int ic_per_g = C_in / groups;
        const int oc_blocks_per_g = (oc_per_g + 3) / 4;
        const int total_oc_blocks = groups * oc_blocks_per_g;
        const int HW_out = OH * OW;
        const int idx = static_cast<int>(it.get_global_linear_id());
        const int total = N * total_oc_blocks * HW_out;
        if (idx >= total) return;

        const int ow = idx % OW;
        const int t0 = idx / OW;
        const int oh = t0 % OH;
        const int t1 = t0 / OH;
        const int ocb_all = t1 % total_oc_blocks;
        const int n = t1 / total_oc_blocks;

        const int g = ocb_all / oc_blocks_per_g;
        const int ocb_in_g = ocb_all - g * oc_blocks_per_g;
        const int oc_in_g0 = ocb_in_g * 4;
        const int oc0 = g * oc_per_g + oc_in_g0;
        const int n_oc = (oc_in_g0 + 4 <= oc_per_g) ? 4 : (oc_per_g - oc_in_g0);

        const int ic_start = g * ic_per_g;
        const size_t K_size = static_cast<size_t>(ic_per_g) * KH * KW;
        const T* in_n = input + static_cast<size_t>(n) * C_in * H * W;
        const T* w_base = weight + static_cast<size_t>(oc0) * K_size;

        const bool has_bias = (act_flags & 16) != 0;
        const int act_kind = act_flags & 15;
        float acc0 = has_bias ? static_cast<float>(bias[oc0]) : 0.0f;
        float acc1 = (has_bias && n_oc > 1) ? static_cast<float>(bias[oc0 + 1]) : 0.0f;
        float acc2 = (has_bias && n_oc > 2) ? static_cast<float>(bias[oc0 + 2]) : 0.0f;
        float acc3 = (has_bias && n_oc > 3) ? static_cast<float>(bias[oc0 + 3]) : 0.0f;

        const int ih_base = oh * stride_h - pad_h;
        const int iw_base = ow * stride_w - pad_w;

        if (n_oc == 4) {
            const T* w0 = w_base;
            const T* w1 = w_base + K_size;
            const T* w2 = w_base + 2 * K_size;
            const T* w3 = w_base + 3 * K_size;
            for (int ic_l = 0; ic_l < ic_per_g; ++ic_l) {
                const T* in_c = in_n + static_cast<size_t>(ic_start + ic_l) * H * W;
                const size_t w_ic = static_cast<size_t>(ic_l) * KH * KW;
                for (int kh = 0; kh < KH; ++kh) {
                    const int ih = ih_base + kh * dilation_h;
                    if (ih >= 0 && ih < H) {
                        const T* in_row = in_c + static_cast<size_t>(ih) * W;
                        const size_t w_kh = w_ic + static_cast<size_t>(kh) * KW;
                        for (int kw = 0; kw < KW; ++kw) {
                            const int iw = iw_base + kw * dilation_w;
                            if (iw >= 0 && iw < W) {
                                const float x = static_cast<float>(in_row[iw]);
                                const size_t wo = w_kh + kw;
                                acc0 = sycl::fma(x, static_cast<float>(w0[wo]), acc0);
                                acc1 = sycl::fma(x, static_cast<float>(w1[wo]), acc1);
                                acc2 = sycl::fma(x, static_cast<float>(w2[wo]), acc2);
                                acc3 = sycl::fma(x, static_cast<float>(w3[wo]), acc3);
                            }
                        }
                    }
                }
            }
            const size_t out_pix = static_cast<size_t>(oh) * OW + ow;
            const size_t out_base = (static_cast<size_t>(n) * C_out + oc0) * HW_out + out_pix;
            output[out_base] = static_cast<T>(sycl_apply_act(acc0, act_kind));
            output[out_base + HW_out] = static_cast<T>(sycl_apply_act(acc1, act_kind));
            output[out_base + 2 * static_cast<size_t>(HW_out)] = static_cast<T>(sycl_apply_act(acc2, act_kind));
            output[out_base + 3 * static_cast<size_t>(HW_out)] = static_cast<T>(sycl_apply_act(acc3, act_kind));
        } else {
            for (int ic_l = 0; ic_l < ic_per_g; ++ic_l) {
                const T* in_c = in_n + static_cast<size_t>(ic_start + ic_l) * H * W;
                const size_t w_ic = static_cast<size_t>(ic_l) * KH * KW;
                for (int kh = 0; kh < KH; ++kh) {
                    const int ih = ih_base + kh * dilation_h;
                    if (ih >= 0 && ih < H) {
                        const T* in_row = in_c + static_cast<size_t>(ih) * W;
                        const size_t w_kh = w_ic + static_cast<size_t>(kh) * KW;
                        for (int kw = 0; kw < KW; ++kw) {
                            const int iw = iw_base + kw * dilation_w;
                            if (iw >= 0 && iw < W) {
                                const float x = static_cast<float>(in_row[iw]);
                                const size_t wo = w_kh + kw;
                                acc0 = sycl::fma(x, static_cast<float>(w_base[wo]), acc0);
                                if (n_oc > 1) acc1 = sycl::fma(x, static_cast<float>(w_base[K_size + wo]), acc1);
                                if (n_oc > 2) acc2 = sycl::fma(x, static_cast<float>(w_base[2 * K_size + wo]), acc2);
                            }
                        }
                    }
                }
            }
            const size_t out_pix = static_cast<size_t>(oh) * OW + ow;
            const size_t out_base = (static_cast<size_t>(n) * C_out + oc0) * HW_out + out_pix;
            output[out_base] = static_cast<T>(sycl_apply_act(acc0, act_kind));
            if (n_oc > 1) output[out_base + HW_out] = static_cast<T>(sycl_apply_act(acc1, act_kind));
            if (n_oc > 2) output[out_base + 2 * static_cast<size_t>(HW_out)] = static_cast<T>(sycl_apply_act(acc2, act_kind));
        }
    }
};

// =========================================================================
// Conv1D Kernels (Zero-SLM ESIMD Depthwise 1D Fast Path + SLM Fallback + Direct)
// =========================================================================

template <typename T>
struct DepthwiseConv1dS1EsimdKernel {
    const T* input;
    const T* weight; // [C, 1, K]
    const T* bias;
    T* output;
    int N;
    int C;
    int L;
    int K;
    int OL;
    int pad_left;
    int act_flags;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        // Zero SLM, zero barrier! Each thread computes 32 contiguous outputs (WG=32 -> 1024/WG).
        // Requires stride == 1, dilation == 1, K <= 16, OL % 32 == 0, L >= 32.
        const int g_idx = static_cast<int>(it.get_global_linear_id());
        const int tiles_l = OL >> 5;
        const int total = N * C * tiles_l;
        if (g_idx >= total) return;

        const int nc = g_idx / tiles_l;
        const int tl = g_idx - nc * tiles_l;
        const int c = nc % C;
        const int ol0 = tl * 32;
        const int il0 = ol0 - pad_left;

        const T* in_nc = input + static_cast<size_t>(nc) * L;
        const T* w_c = weight + static_cast<size_t>(c) * K;
        T* out_nc = output + static_cast<size_t>(nc) * OL;

        const bool has_bias = (act_flags & 16) != 0;
        const int act_kind = act_flags & 15;
        const float bval = has_bias ? esimd_load_scalar_f32(bias + c) : 0.0f;

        esimd_simd<float, 48> xbuf(0.0f);
        const int need = 32 + K - 1;
        const bool aligned_il0 = std::is_same_v<T, float> || ((((static_cast<size_t>(nc) * L) + il0) & 1) == 0);
        if (il0 >= 0 && il0 + 48 <= L && aligned_il0) {
            xbuf.template select<32, 1>(0)  = esimd_load_f32<T, 32>(in_nc + il0);
            xbuf.template select<16, 1>(32) = esimd_load_f32<T, 16>(in_nc + il0 + 32);
        } else if (il0 >= 1 && il0 + 48 <= L && !aligned_il0) {
            // BF16 odd offset: 4B-aligned load at il0 - 1 + 1 scalar tail
            esimd_simd<float, 32> v0 = esimd_load_f32<T, 32>(in_nc + il0 - 1);
            esimd_simd<float, 16> v1 = esimd_load_f32<T, 16>(in_nc + il0 + 31);
            xbuf.template select<31, 1>(0)  = v0.template select<31, 1>(1);
            xbuf.template select<16, 1>(31) = v1;
            xbuf[47] = esimd_load_scalar_f32(in_nc + il0 + 47);
        } else {
            for (int i = 0; i < need; ++i) {
                const int il = il0 + i;
                if (il >= 0 && il < L) xbuf[i] = esimd_load_scalar_f32(in_nc + il);
            }
        }

        esimd_simd<float, 32> acc(bval);
        for (int k = 0; k < K; ++k) {
            const float wk = esimd_load_scalar_f32(w_c + k);
            acc += wk * xbuf.template select<32, 1>(k);
        }
        esimd_apply_act<32>(acc, act_kind);
        esimd_store_from_f32<T, 32>(out_nc + ol0, acc);
    }
};

template <typename T>
struct DepthwiseConv1dS1FastKernel {
    const T* input;
    const T* weight; // [C, 1, K]
    const T* bias;
    T* output;
    int N;
    int C;
    int L;
    int K;
    int OL;
    int pad_left;
    int act_flags;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        // WG=128, handles K <= 64, stride=1, dilation=1 via SLM (128+64 + 64 = 256 floats = 1 KB!)
        auto grp = it.get_group();
        auto smem_x = sycl::ext::oneapi::group_local_memory_for_overwrite<float[192]>(grp);
        auto smem_w = sycl::ext::oneapi::group_local_memory_for_overwrite<float[64]>(grp);
        float* sx = *smem_x;
        float* sw = *smem_w;

        const int lid = static_cast<int>(it.get_local_id(0));
        const int tiles_l = (OL + 127) / 128;
        const int gid = static_cast<int>(it.get_group(0));
        const int nc = gid / tiles_l;
        const int tl = gid - nc * tiles_l;
        const int n = nc / C;
        const int c = nc - n * C;
        if (n >= N) return;

        const int ol_base = tl * 128;
        const int il_base = ol_base - pad_left;
        const T* in_nc = input + static_cast<size_t>(nc) * L;
        const T* w_c = weight + static_cast<size_t>(c) * K;

        if (lid < K) sw[lid] = static_cast<float>(w_c[lid]);
        const int load_len = 128 + K - 1;
        for (int i = lid; i < load_len; i += 128) {
            const int il = il_base + i;
            sx[i] = (il >= 0 && il < L) ? static_cast<float>(in_nc[il]) : 0.0f;
        }
        sycl::group_barrier(grp);

        const int ol = ol_base + lid;
        if (ol >= OL) return;

        const bool has_bias = (act_flags & 16) != 0;
        const int act_kind = act_flags & 15;
        float acc = has_bias ? static_cast<float>(bias[c]) : 0.0f;
        for (int k = 0; k < K; ++k) {
            acc = sycl::fma(sx[lid + k], sw[k], acc);
        }
        output[static_cast<size_t>(nc) * OL + ol] = static_cast<T>(sycl_apply_act(acc, act_kind));
    }
};

template <typename T>
struct DepthwiseConv1dGenKernel {
    const T* input;
    const T* weight;
    const T* bias;
    T* output;
    int N;
    int C;
    int L;
    int K;
    int OL;
    int stride;
    int pad_left;
    int dilation;
    int act_flags;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        const int total = N * C * OL;
        if (idx >= total) return;

        const int ol = idx % OL;
        const int nc = idx / OL;
        const int c = nc % C;
        const T* in_nc = input + static_cast<size_t>(nc) * L;
        const T* w_c = weight + static_cast<size_t>(c) * K;

        const bool has_bias = (act_flags & 16) != 0;
        const int act_kind = act_flags & 15;
        float acc = has_bias ? static_cast<float>(bias[c]) : 0.0f;
        const int il_base = ol * stride - pad_left;
        for (int k = 0; k < K; ++k) {
            const int il = il_base + k * dilation;
            if (il >= 0 && il < L) {
                acc = sycl::fma(static_cast<float>(in_nc[il]), static_cast<float>(w_c[k]), acc);
            }
        }
        output[idx] = static_cast<T>(sycl_apply_act(acc, act_kind));
    }
};

template <typename T>
struct Conv1dDirectKernel {
    const T* input;
    const T* weight;
    const T* bias;
    T* output;
    int N;
    int C_in;
    int L;
    int C_out;
    int K;
    int OL;
    int stride;
    int pad_left;
    int dilation;
    int groups;
    int act_flags;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int oc_per_g = C_out / groups;
        const int ic_per_g = C_in / groups;
        const int oc_blocks_per_g = (oc_per_g + 3) / 4;
        const int total_oc_blocks = groups * oc_blocks_per_g;
        const int idx = static_cast<int>(it.get_global_linear_id());
        const int total = N * total_oc_blocks * OL;
        if (idx >= total) return;

        const int ol = idx % OL;
        const int t0 = idx / OL;
        const int ocb_all = t0 % total_oc_blocks;
        const int n = t0 / total_oc_blocks;

        const int g = ocb_all / oc_blocks_per_g;
        const int ocb_in_g = ocb_all - g * oc_blocks_per_g;
        const int oc_in_g0 = ocb_in_g * 4;
        const int oc0 = g * oc_per_g + oc_in_g0;
        const int n_oc = (oc_in_g0 + 4 <= oc_per_g) ? 4 : (oc_per_g - oc_in_g0);

        const int ic_start = g * ic_per_g;
        const size_t K_size = static_cast<size_t>(ic_per_g) * K;
        const T* in_n = input + static_cast<size_t>(n) * C_in * L;
        const T* w_base = weight + static_cast<size_t>(oc0) * K_size;

        const bool has_bias = (act_flags & 16) != 0;
        const int act_kind = act_flags & 15;
        float acc0 = has_bias ? static_cast<float>(bias[oc0]) : 0.0f;
        float acc1 = (has_bias && n_oc > 1) ? static_cast<float>(bias[oc0 + 1]) : 0.0f;
        float acc2 = (has_bias && n_oc > 2) ? static_cast<float>(bias[oc0 + 2]) : 0.0f;
        float acc3 = (has_bias && n_oc > 3) ? static_cast<float>(bias[oc0 + 3]) : 0.0f;

        const int il_base = ol * stride - pad_left;
        for (int ic_l = 0; ic_l < ic_per_g; ++ic_l) {
            const T* in_c = in_n + static_cast<size_t>(ic_start + ic_l) * L;
            const size_t w_ic = static_cast<size_t>(ic_l) * K;
            for (int k = 0; k < K; ++k) {
                const int il = il_base + k * dilation;
                if (il >= 0 && il < L) {
                    const float x = static_cast<float>(in_c[il]);
                    const size_t wo = w_ic + k;
                    acc0 = sycl::fma(x, static_cast<float>(w_base[wo]), acc0);
                    if (n_oc > 1) acc1 = sycl::fma(x, static_cast<float>(w_base[K_size + wo]), acc1);
                    if (n_oc > 2) acc2 = sycl::fma(x, static_cast<float>(w_base[2 * K_size + wo]), acc2);
                    if (n_oc > 3) acc3 = sycl::fma(x, static_cast<float>(w_base[3 * K_size + wo]), acc3);
                }
            }
        }
        const size_t out_base = (static_cast<size_t>(n) * C_out + oc0) * OL + ol;
        output[out_base] = static_cast<T>(sycl_apply_act(acc0, act_kind));
        if (n_oc > 1) output[out_base + OL] = static_cast<T>(sycl_apply_act(acc1, act_kind));
        if (n_oc > 2) output[out_base + 2 * static_cast<size_t>(OL)] = static_cast<T>(sycl_apply_act(acc2, act_kind));
        if (n_oc > 3) output[out_base + 3 * static_cast<size_t>(OL)] = static_cast<T>(sycl_apply_act(acc3, act_kind));
    }
};

// =========================================================================
// ConvTranspose1D / ConvTranspose2D Direct Kernels (F32 / Grouped / Dilated)
// =========================================================================

template <typename T>
struct ConvTranspose1dKernel {
    const T* input;
    const T* weight; // [C_in, C_out/groups, K]
    const T* bias;
    T* output;
    int N;
    int C_in;
    int L;
    int C_out;
    int K;
    int OL;
    int stride;
    int pad;
    int dilation;
    int groups;
    int act_flags;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int oc_per_g = C_out / groups;
        const int ic_per_g = C_in / groups;
        const int oc_blocks_per_g = (oc_per_g + 3) / 4;
        const int total_oc_blocks = groups * oc_blocks_per_g;
        const int idx = static_cast<int>(it.get_global_linear_id());
        const int total = N * total_oc_blocks * OL;
        if (idx >= total) return;

        const int ol = idx % OL;
        const int t0 = idx / OL;
        const int ocb_all = t0 % total_oc_blocks;
        const int n = t0 / total_oc_blocks;

        const int g = ocb_all / oc_blocks_per_g;
        const int oc_in_g0 = (ocb_all - g * oc_blocks_per_g) * 4;
        const int oc0 = g * oc_per_g + oc_in_g0;
        const int n_oc = (oc_in_g0 + 4 <= oc_per_g) ? 4 : (oc_per_g - oc_in_g0);
        const int ic_start = g * ic_per_g;

        const bool has_bias = (act_flags & 16) != 0;
        const int act_kind = act_flags & 15;
        float acc0 = has_bias ? static_cast<float>(bias[oc0]) : 0.0f;
        float acc1 = (has_bias && n_oc > 1) ? static_cast<float>(bias[oc0 + 1]) : 0.0f;
        float acc2 = (has_bias && n_oc > 2) ? static_cast<float>(bias[oc0 + 2]) : 0.0f;
        float acc3 = (has_bias && n_oc > 3) ? static_cast<float>(bias[oc0 + 3]) : 0.0f;

        const T* in_n = input + static_cast<size_t>(n) * C_in * L;
        const int k_start = (dilation == 1) ? ((ol + pad) % stride) : 0;
        const int k_step = (dilation == 1) ? stride : 1;

        for (int k = k_start; k < K; k += k_step) {
            const int num = ol + pad - k * dilation;
            if (num >= 0 && (num % stride == 0)) {
                const int il = num / stride;
                if (il < L) {
                    for (int ic_l = 0; ic_l < ic_per_g; ++ic_l) {
                        const int ic = ic_start + ic_l;
                        const float x = static_cast<float>(in_n[static_cast<size_t>(ic) * L + il]);
                        const size_t w_base = (static_cast<size_t>(ic) * oc_per_g + oc_in_g0) * K + k;
                        acc0 = sycl::fma(x, static_cast<float>(weight[w_base]), acc0);
                        if (n_oc > 1) acc1 = sycl::fma(x, static_cast<float>(weight[w_base + K]), acc1);
                        if (n_oc > 2) acc2 = sycl::fma(x, static_cast<float>(weight[w_base + 2 * K]), acc2);
                        if (n_oc > 3) acc3 = sycl::fma(x, static_cast<float>(weight[w_base + 3 * K]), acc3);
                    }
                }
            }
        }
        const size_t out_base = (static_cast<size_t>(n) * C_out + oc0) * OL + ol;
        output[out_base] = static_cast<T>(sycl_apply_act(acc0, act_kind));
        if (n_oc > 1) output[out_base + OL] = static_cast<T>(sycl_apply_act(acc1, act_kind));
        if (n_oc > 2) output[out_base + 2 * static_cast<size_t>(OL)] = static_cast<T>(sycl_apply_act(acc2, act_kind));
        if (n_oc > 3) output[out_base + 3 * static_cast<size_t>(OL)] = static_cast<T>(sycl_apply_act(acc3, act_kind));
    }
};

template <typename T>
struct ConvTranspose2dKernel {
    const T* input;
    const T* weight; // [C_in, C_out/groups, KH, KW]
    const T* bias;
    T* output;
    int N;
    int C_in;
    int H;
    int W;
    int C_out;
    int KH;
    int KW;
    int OH;
    int OW;
    int stride_h;
    int stride_w;
    int pad_h;
    int pad_w;
    int dilation_h;
    int dilation_w;
    int groups;
    int act_flags;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int oc_per_g = C_out / groups;
        const int ic_per_g = C_in / groups;
        const int oc_blocks_per_g = (oc_per_g + 3) / 4;
        const int total_oc_blocks = groups * oc_blocks_per_g;
        const int HW_out = OH * OW;
        const int idx = static_cast<int>(it.get_global_linear_id());
        const int total = N * total_oc_blocks * HW_out;
        if (idx >= total) return;

        const int ow = idx % OW;
        const int t0 = idx / OW;
        const int oh = t0 % OH;
        const int t1 = t0 / OH;
        const int ocb_all = t1 % total_oc_blocks;
        const int n = t1 / total_oc_blocks;

        const int g = ocb_all / oc_blocks_per_g;
        const int oc_in_g0 = (ocb_all - g * oc_blocks_per_g) * 4;
        const int oc0 = g * oc_per_g + oc_in_g0;
        const int n_oc = (oc_in_g0 + 4 <= oc_per_g) ? 4 : (oc_per_g - oc_in_g0);
        const int ic_start = g * ic_per_g;

        const bool has_bias = (act_flags & 16) != 0;
        const int act_kind = act_flags & 15;
        float acc0 = has_bias ? static_cast<float>(bias[oc0]) : 0.0f;
        float acc1 = (has_bias && n_oc > 1) ? static_cast<float>(bias[oc0 + 1]) : 0.0f;
        float acc2 = (has_bias && n_oc > 2) ? static_cast<float>(bias[oc0 + 2]) : 0.0f;
        float acc3 = (has_bias && n_oc > 3) ? static_cast<float>(bias[oc0 + 3]) : 0.0f;

        const T* in_n = input + static_cast<size_t>(n) * C_in * H * W;
        const size_t KHW = static_cast<size_t>(KH) * KW;
        const int kh_start = (dilation_h == 1) ? ((oh + pad_h) % stride_h) : 0;
        const int kh_step = (dilation_h == 1) ? stride_h : 1;
        const int kw_start = (dilation_w == 1) ? ((ow + pad_w) % stride_w) : 0;
        const int kw_step = (dilation_w == 1) ? stride_w : 1;

        for (int kh = kh_start; kh < KH; kh += kh_step) {
            const int num_h = oh + pad_h - kh * dilation_h;
            if (num_h < 0 || (num_h % stride_h != 0)) continue;
            const int ih = num_h / stride_h;
            if (ih >= H) continue;
            for (int kw = kw_start; kw < KW; kw += kw_step) {
                const int num_w = ow + pad_w - kw * dilation_w;
                if (num_w < 0 || (num_w % stride_w != 0)) continue;
                const int iw = num_w / stride_w;
                if (iw >= W) continue;
                const size_t in_pix = static_cast<size_t>(ih) * W + iw;
                const size_t k_off = static_cast<size_t>(kh) * KW + kw;
                for (int ic_l = 0; ic_l < ic_per_g; ++ic_l) {
                    const int ic = ic_start + ic_l;
                    const float x = static_cast<float>(in_n[static_cast<size_t>(ic) * H * W + in_pix]);
                    const size_t w_base = (static_cast<size_t>(ic) * oc_per_g + oc_in_g0) * KHW + k_off;
                    acc0 = sycl::fma(x, static_cast<float>(weight[w_base]), acc0);
                    if (n_oc > 1) acc1 = sycl::fma(x, static_cast<float>(weight[w_base + KHW]), acc1);
                    if (n_oc > 2) acc2 = sycl::fma(x, static_cast<float>(weight[w_base + 2 * KHW]), acc2);
                    if (n_oc > 3) acc3 = sycl::fma(x, static_cast<float>(weight[w_base + 3 * KHW]), acc3);
                }
            }
        }
        const size_t out_pix = static_cast<size_t>(oh) * OW + ow;
        const size_t out_base = (static_cast<size_t>(n) * C_out + oc0) * HW_out + out_pix;
        output[out_base] = static_cast<T>(sycl_apply_act(acc0, act_kind));
        if (n_oc > 1) output[out_base + HW_out] = static_cast<T>(sycl_apply_act(acc1, act_kind));
        if (n_oc > 2) output[out_base + 2 * static_cast<size_t>(HW_out)] = static_cast<T>(sycl_apply_act(acc2, act_kind));
        if (n_oc > 3) output[out_base + 3 * static_cast<size_t>(HW_out)] = static_cast<T>(sycl_apply_act(acc3, act_kind));
    }
};

// =========================================================================
// Pooling 2D Kernels (2x2s2p0 Fast + ESIMD Separable 5x5s1p2 Max + General)
// =========================================================================

template <typename T>
struct Pool2dMax5x5S1P2SyclKernel {
    const T* input;
    T* output;
    int NC;
    int H;
    int W;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        // WG=128 (8 rows x 16 cols), each thread computes 2 pixels along W -> tile 8x32.
        // SLM tile: (8+4) x (32+4) = 12 x 36 floats (stride 40 -> 1,920 B SLM), works for ANY W!
        auto grp = it.get_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[12 * 40]>(grp);
        float* tile = *smem;

        const int lid = static_cast<int>(it.get_local_id(0));
        const int ly = lid >> 4;
        const int lx = lid & 15;

        const int tiles_w = (W + 31) / 32;
        const int tiles_h = (H + 7) / 8;
        const int tiles_hw = tiles_h * tiles_w;
        const int gid = static_cast<int>(it.get_group(0));
        const int nc = gid / tiles_hw;
        const int rem = gid - nc * tiles_hw;
        const int ty = rem / tiles_w;
        const int tx = rem - ty * tiles_w;
        if (nc >= NC) return;

        const int oh_base = ty * 8;
        const int ow_base = tx * 32;
        const int ih_base = oh_base - 2;
        const int iw_base = ow_base - 2;
        const T* in_nc = input + static_cast<size_t>(nc) * H * W;
        const float kNegInf = -std::numeric_limits<float>::infinity();

        for (int idx = lid; idx < 12 * 36; idx += 128) {
            const int sy = idx / 36;
            const int sx = idx - sy * 36;
            const int ih = ih_base + sy;
            const int iw = iw_base + sx;
            float val = kNegInf;
            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                val = static_cast<float>(in_nc[static_cast<size_t>(ih) * W + iw]);
            }
            tile[sy * 40 + sx] = val;
        }
        sycl::group_barrier(grp);

        const int oh = oh_base + ly;
        if (oh >= H) return;
        T* out_row = output + (static_cast<size_t>(nc) * H + oh) * W;

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int sx = lx + p * 16;
            const int ow = ow_base + sx;
            if (ow < W) {
                float acc = kNegInf;
#pragma unroll
                for (int dy = 0; dy < 5; ++dy) {
                    const float* r = tile + (ly + dy) * 40 + sx;
                    float m = sycl::fmax(sycl::fmax(r[0], r[1]), sycl::fmax(r[2], r[3]));
                    m = sycl::fmax(m, r[4]);
                    acc = sycl::fmax(acc, m);
                }
                out_row[ow] = static_cast<T>(acc);
            }
        }
    }
};

template <typename T>
struct Pool2dMax5x5S1P2EsimdKernel {
    const T* input;
    T* output;
    int NC;
    int H;
    int W;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        // Zero SLM, zero barrier! Separable 5-tap horizontal max + 5-row vertical sliding window.
        // Handles arbitrary W >= 16 (tail strip covers W % 16 != 0 safely; 16-row x 16-col per thread).
        const int g_idx = static_cast<int>(it.get_global_linear_id());
        const int strips_w = (W + 15) >> 4;
        const int tiles_h = (H + 15) >> 4;
        const int tiles_hw = tiles_h * strips_w;
        const int total = NC * tiles_hw;
        if (g_idx >= total) return;

        const int nc = g_idx / tiles_hw;
        const int rem = g_idx - nc * tiles_hw;
        const int ty = rem / strips_w;
        const int tx = rem - ty * strips_w;

        const int oh0 = ty * 16;
        const int oh_end = (oh0 + 16 < H) ? (oh0 + 16) : H;
        const int ow0 = tx * 16;
        const bool full_w = (ow0 + 16 <= W);
        const int vw = full_w ? 16 : (W - ow0);
        const float kNegInf = -std::numeric_limits<float>::infinity();

        const T* in_nc = input + static_cast<size_t>(nc) * H * W;
        T* out_nc = output + static_cast<size_t>(nc) * H * W;

        auto load_hmax = [&](int ih) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 16> {
            if (ih < 0 || ih >= H) return esimd_simd<float, 16>(kNegInf);
            const T* row = in_nc + static_cast<size_t>(ih) * W;
            esimd_simd<float, 20> pad(kNegInf);
            if (full_w && (std::is_same_v<T, float> || ((((static_cast<size_t>(nc) * H + ih) * W + ow0) & 1) == 0))) {
                pad.template select<16, 1>(2) = esimd_load_f32<T, 16>(row + ow0);
                if (ow0 >= 2) pad[0] = esimd_load_scalar_f32(row + ow0 - 2);
                if (ow0 >= 1) pad[1] = esimd_load_scalar_f32(row + ow0 - 1);
                if (ow0 + 16 < W) pad[18] = esimd_load_scalar_f32(row + ow0 + 16);
                if (ow0 + 17 < W) pad[19] = esimd_load_scalar_f32(row + ow0 + 17);
            } else {
                for (int i = 0; i < 20; ++i) {
                    const int iw = ow0 - 2 + i;
                    if (iw >= 0 && iw < W) pad[i] = esimd_load_scalar_f32(row + iw);
                }
            }
            esimd_simd<float, 16> m = esimd::max<float>(
                pad.template select<16, 1>(0).read(), pad.template select<16, 1>(1).read());
            m = esimd::max<float>(m, pad.template select<16, 1>(2).read());
            m = esimd::max<float>(m, pad.template select<16, 1>(3).read());
            m = esimd::max<float>(m, pad.template select<16, 1>(4).read());
            return m;
        };

        esimd_simd<float, 16> r0 = load_hmax(oh0 - 2);
        esimd_simd<float, 16> r1 = load_hmax(oh0 - 1);
        esimd_simd<float, 16> r2 = load_hmax(oh0 + 0);
        esimd_simd<float, 16> r3 = load_hmax(oh0 + 1);

        for (int oh = oh0; oh < oh_end; ++oh) {
            esimd_simd<float, 16> r4 = load_hmax(oh + 2);
            esimd_simd<float, 16> m = esimd::max<float>(esimd::max<float>(r0, r1), esimd::max<float>(r2, r3));
            m = esimd::max<float>(m, r4);
            T* out_row = out_nc + static_cast<size_t>(oh) * W + ow0;
            if (full_w && (std::is_same_v<T, float> || ((((static_cast<size_t>(nc) * H + oh) * W + ow0) & 1) == 0))) {
                esimd_store_from_f32<T, 16>(out_row, m);
            } else {
                for (int i = 0; i < vw; ++i) out_row[i] = static_cast<T>(m[i]);
            }
            r0 = r1; r1 = r2; r2 = r3; r3 = r4;
        }
    }
};

template <typename T>
struct Pool2d2x2S2Kernel {
    const T* input;
    T* output;
    int NC;
    int H;
    int W;
    int OH;
    int OW;
    int kind; // 0=Max, 1/2=Avg (identical when pad==0)

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        const int total = NC * OH * OW;
        if (idx >= total) return;

        const int ow = idx % OW;
        const int t0 = idx / OW;
        const int oh = t0 % OH;
        const int nc = t0 / OH;

        const T* r0 = input + (static_cast<size_t>(nc) * H + oh * 2) * W + ow * 2;
        const T* r1 = r0 + W;
        const float v00 = static_cast<float>(r0[0]);
        const float v01 = static_cast<float>(r0[1]);
        const float v10 = static_cast<float>(r1[0]);
        const float v11 = static_cast<float>(r1[1]);

        float res;
        if (kind == 0) {
            res = sycl::fmax(sycl::fmax(v00, v01), sycl::fmax(v10, v11));
        } else {
            res = 0.25f * ((v00 + v01) + (v10 + v11));
        }
        output[idx] = static_cast<T>(res);
    }
};

template <typename T>
struct Pool2dGenKernel {
    const T* input;
    T* output;
    int NC;
    int H;
    int W;
    int OH;
    int OW;
    int kh;
    int kw;
    int stride_h;
    int stride_w;
    int pad_h;
    int pad_w;
    int kind; // 0=Max, 1=AvgIncludePad, 2=AvgExcludePad

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        const int total = NC * OH * OW;
        if (idx >= total) return;

        const int ow = idx % OW;
        const int t0 = idx / OW;
        const int oh = t0 % OH;
        const int nc = t0 / OH;

        const int ih0 = oh * stride_h - pad_h;
        const int iw0 = ow * stride_w - pad_w;
        const int ih_start = ih0 > 0 ? ih0 : 0;
        const int iw_start = iw0 > 0 ? iw0 : 0;
        const int ih_end = (ih0 + kh < H) ? (ih0 + kh) : H;
        const int iw_end = (iw0 + kw < W) ? (iw0 + kw) : W;

        const T* in_nc = input + static_cast<size_t>(nc) * H * W;

        if (kind == 0) {
            float acc = -std::numeric_limits<float>::infinity();
            for (int ih = ih_start; ih < ih_end; ++ih) {
                const T* row = in_nc + static_cast<size_t>(ih) * W;
                for (int iw = iw_start; iw < iw_end; ++iw) {
                    const float v = static_cast<float>(row[iw]);
                    if (v > acc) acc = v;
                }
            }
            output[idx] = static_cast<T>(acc);
        } else {
            float sum = 0.0f;
            for (int ih = ih_start; ih < ih_end; ++ih) {
                const T* row = in_nc + static_cast<size_t>(ih) * W;
                for (int iw = iw_start; iw < iw_end; ++iw) {
                    sum += static_cast<float>(row[iw]);
                }
            }
            const int denom = (kind == 1)
                                  ? (kh * kw)
                                  : ((ih_end > ih_start && iw_end > iw_start)
                                         ? ((ih_end - ih_start) * (iw_end - iw_start))
                                         : 1);
            output[idx] = static_cast<T>(sum / static_cast<float>(denom));
        }
    }
};

// =========================================================================
// Resample / Interpolate 2D Kernels (2x Nearest + ESIMD 2x Bilinear + General)
// =========================================================================

template <typename T>
struct Resample2dBilinear2xEsimdKernel {
    const T* input;
    T* output;
    int NC;
    int H;
    int W;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        // Zero SLM, zero barrier! Exact 2x bilinear (align_corners=false, W%16==0, H>=2, W>=2).
        // Each thread reads 16 input pixels (with up/down & left/right neighbors) and writes 2x32 outputs!
        const int g_idx = static_cast<int>(it.get_global_linear_id());
        const int strips_w = W >> 4;
        const int tiles_h = (H + 7) >> 3;
        const int tiles_hw = tiles_h * strips_w;
        const int total = NC * tiles_hw;
        if (g_idx >= total) return;

        const int nc = g_idx / tiles_hw;
        const int rem = g_idx - nc * tiles_hw;
        const int ty = rem / strips_w;
        const int tx = rem - ty * strips_w;

        const int ih0 = ty * 8;
        const int ih_end = (ih0 + 8 < H) ? (ih0 + 8) : H;
        const int iw0 = tx * 16;
        const int OH = H * 2;
        const int OW = W * 2;

        const T* in_nc = input + static_cast<size_t>(nc) * H * W;
        T* out_nc = output + static_cast<size_t>(nc) * OH * OW;
        const bool has_left = (iw0 > 0);
        const bool has_right = (iw0 + 16 < W);

        auto load_h_pair = [&](int ih, esimd_simd<float, 16>& even_x,
                               esimd_simd<float, 16>& odd_x) SYCL_ESIMD_FUNCTION {
            const int ih_c = ih < 0 ? 0 : (ih >= H ? H - 1 : ih);
            const T* rp = in_nc + static_cast<size_t>(ih_c) * W + iw0;
            esimd_simd<float, 16> cur = esimd_load_f32<T, 16>(rp);
            esimd_simd<float, 16> left_v, right_v;
            left_v.template select<15, 1>(1) = cur.template select<15, 1>(0);
            left_v[0] = has_left ? esimd_load_scalar_f32(rp - 1) : static_cast<float>(cur[0]);
            right_v.template select<15, 1>(0) = cur.template select<15, 1>(1);
            right_v[15] = has_right ? esimd_load_scalar_f32(rp + 16) : static_cast<float>(cur[15]);
            even_x = 0.25f * left_v + 0.75f * cur;
            odd_x  = 0.75f * cur + 0.25f * right_v;
        };

        esimd_simd<float, 16> e_up, o_up, e_cur, o_cur, e_dn, o_dn;
        load_h_pair(ih0 - 1, e_up, o_up);
        load_h_pair(ih0,     e_cur, o_cur);

        for (int ih = ih0; ih < ih_end; ++ih) {
            load_h_pair(ih + 1, e_dn, o_dn);
            esimd_simd<float, 32> row_top, row_bot;
            row_top.template select<16, 2>(0) = 0.25f * e_up + 0.75f * e_cur;
            row_top.template select<16, 2>(1) = 0.25f * o_up + 0.75f * o_cur;
            row_bot.template select<16, 2>(0) = 0.75f * e_cur + 0.25f * e_dn;
            row_bot.template select<16, 2>(1) = 0.75f * o_cur + 0.25f * o_dn;

            T* out_r0 = out_nc + static_cast<size_t>(ih * 2) * OW + iw0 * 2;
            esimd_store_from_f32<T, 32>(out_r0, row_top);
            esimd_store_from_f32<T, 32>(out_r0 + OW, row_bot);

            e_up = e_cur; o_up = o_cur;
            e_cur = e_dn; o_cur = o_dn;
        }
    }
};

template <typename T>
struct Resample2dNearest2xKernel {
    const T* input;
    T* output;
    int NC;
    int H;
    int W;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        const int total = NC * H * W;
        if (idx >= total) return;

        const int iw = idx % W;
        const int t0 = idx / W;
        const int ih = t0 % H;
        const int nc = t0 / H;

        const T v = input[idx];
        const int OW = W * 2;
        const int OH = H * 2;
        T* row0 = output + (static_cast<size_t>(nc) * OH + ih * 2) * OW + iw * 2;
        T* row1 = row0 + OW;
        sycl::vec<T, 2> pair(v, v);
        *reinterpret_cast<sycl::vec<T, 2>*>(row0) = pair;
        *reinterpret_cast<sycl::vec<T, 2>*>(row1) = pair;
    }
};

template <typename T>
struct Resample2dNearestKernel {
    const T* input;
    T* output;
    int NC;
    int H;
    int W;
    int OH;
    int OW;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        const int total = NC * OH * OW;
        if (idx >= total) return;

        const int ow = idx % OW;
        const int t0 = idx / OW;
        const int oh = t0 % OH;
        const int nc = t0 / OH;

        int ih = static_cast<int>(sycl::floor((static_cast<float>(oh) + 0.5f) *
                                              static_cast<float>(H) / static_cast<float>(OH)));
        int iw = static_cast<int>(sycl::floor((static_cast<float>(ow) + 0.5f) *
                                              static_cast<float>(W) / static_cast<float>(OW)));
        ih = ih < 0 ? 0 : (ih >= H ? H - 1 : ih);
        iw = iw < 0 ? 0 : (iw >= W ? W - 1 : iw);

        output[idx] = input[(static_cast<size_t>(nc) * H + ih) * W + iw];
    }
};

template <typename T>
struct Resample2dBilinearKernel {
    const T* input;
    T* output;
    int NC;
    int H;
    int W;
    int OH;
    int OW;
    int align_corners;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        const int total = NC * OH * OW;
        if (idx >= total) return;

        const int ow = idx % OW;
        const int t0 = idx / OW;
        const int oh = t0 % OH;
        const int nc = t0 / OH;

        float fy, fx;
        if (align_corners != 0) {
            fy = (OH > 1) ? (static_cast<float>(oh) * static_cast<float>(H - 1) / static_cast<float>(OH - 1)) : 0.0f;
            fx = (OW > 1) ? (static_cast<float>(ow) * static_cast<float>(W - 1) / static_cast<float>(OW - 1)) : 0.0f;
        } else {
            fy = (static_cast<float>(oh) + 0.5f) * static_cast<float>(H) / static_cast<float>(OH) - 0.5f;
            fx = (static_cast<float>(ow) + 0.5f) * static_cast<float>(W) / static_cast<float>(OW) - 0.5f;
        }
        const float max_y = static_cast<float>(H - 1);
        const float max_x = static_cast<float>(W - 1);
        fy = fy < 0.0f ? 0.0f : (fy > max_y ? max_y : fy);
        fx = fx < 0.0f ? 0.0f : (fx > max_x ? max_x : fx);

        const int y0 = static_cast<int>(sycl::floor(fy));
        const int x0 = static_cast<int>(sycl::floor(fx));
        const int y1 = (y0 + 1 < H) ? (y0 + 1) : (H - 1);
        const int x1 = (x0 + 1 < W) ? (x0 + 1) : (W - 1);
        const float wy = fy - static_cast<float>(y0);
        const float wx = fx - static_cast<float>(x0);

        const T* in_nc = input + static_cast<size_t>(nc) * H * W;
        const T* r0 = in_nc + static_cast<size_t>(y0) * W;
        const T* r1 = in_nc + static_cast<size_t>(y1) * W;

        const float v00 = static_cast<float>(r0[x0]);
        const float v01 = static_cast<float>(r0[x1]);
        const float v10 = static_cast<float>(r1[x0]);
        const float v11 = static_cast<float>(r1[x1]);

        const float top = sycl::fma(wx, v01 - v00, v00);
        const float bot = sycl::fma(wx, v11 - v10, v10);
        const float val = sycl::fma(wy, bot - top, top);
        output[idx] = static_cast<T>(val);
    }
};

// =========================================================================
// Validation & L0 Launch Helpers
// =========================================================================

template <typename KernelT, typename... Args>
std::string launch_l0_1d(Context& ctx, ze_command_list_handle_t cmd_list,
                         const std::string& key, uint32_t wg, uint32_t num_groups,
                         Args... args) {
    constexpr uint32_t expected_args = static_cast<uint32_t>(sizeof...(Args));
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<KernelT>(ctx, key, expected_args).ze_kernel;
    uint32_t arg_idx = 0;
    auto set_one = [&](const auto& v) {
        ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(v), &v), key.c_str());
    };
    (set_one(args), ...);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), key.c_str());
    ze_group_count_t gc{num_groups, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &gc, nullptr, 0, nullptr), key.c_str());
    return key;
}

void validate_conv2d(const TensorView& input, const TensorView& weight,
                     const TensorView* bias, const TensorView& output,
                     const Conv2dParams& p, DType dt) {
    if (!input.valid() || !weight.valid() || !output.valid() ||
        input.ndim != 4 || weight.ndim != 4 || output.ndim != 4 ||
        input.dtype != dt || weight.dtype != dt || output.dtype != dt) {
        throw AurexException("conv2d: invalid 4D tensor arguments or dtype mismatch");
    }
    if (p.stride_h <= 0 || p.stride_w <= 0 || p.dilation_h <= 0 || p.dilation_w <= 0 ||
        p.pad_h < 0 || p.pad_w < 0 || p.groups <= 0) {
        throw AurexException("conv2d: invalid convolution parameters");
    }
    const int64_t N = input.shape[0], C_in = input.shape[1], H = input.shape[2], W = input.shape[3];
    const int64_t C_out = weight.shape[0], ic_g = weight.shape[1], KH = weight.shape[2], KW = weight.shape[3];
    if (C_in % p.groups != 0 || C_out % p.groups != 0 || ic_g != C_in / p.groups) {
        throw AurexException("conv2d: channel / groups shape mismatch");
    }
    const int exp_oh = conv_out_dim(static_cast<int>(H), static_cast<int>(KH), p.stride_h, p.pad_h, p.pad_h, p.dilation_h);
    const int exp_ow = conv_out_dim(static_cast<int>(W), static_cast<int>(KW), p.stride_w, p.pad_w, p.pad_w, p.dilation_w);
    if (output.shape[0] != N || output.shape[1] != C_out ||
        output.shape[2] != exp_oh || output.shape[3] != exp_ow) {
        throw AurexException("conv2d: output shape mismatch");
    }
    if (bias && bias->valid()) {
        if (bias->dtype != dt || bias->numel() != C_out) {
            throw AurexException("conv2d: bias shape/dtype mismatch");
        }
    }
}

void validate_conv1d(const TensorView& input, const TensorView& weight,
                     const TensorView* bias, const TensorView& output,
                     const Conv1dParams& p, DType dt) {
    if (!input.valid() || !weight.valid() || !output.valid() ||
        input.ndim != 3 || weight.ndim != 3 || output.ndim != 3 ||
        input.dtype != dt || weight.dtype != dt || output.dtype != dt) {
        throw AurexException("conv1d: invalid 3D tensor arguments or dtype mismatch");
    }
    if (p.stride <= 0 || p.dilation <= 0 || p.pad_left < 0 || p.pad_right < 0 || p.groups <= 0) {
        throw AurexException("conv1d: invalid parameters");
    }
    const int64_t N = input.shape[0], C_in = input.shape[1], L = input.shape[2];
    const int64_t C_out = weight.shape[0], ic_g = weight.shape[1], K = weight.shape[2];
    if (C_in % p.groups != 0 || C_out % p.groups != 0 || ic_g != C_in / p.groups) {
        throw AurexException("conv1d: channel / groups shape mismatch");
    }
    const int exp_ol = conv_out_dim(static_cast<int>(L), static_cast<int>(K), p.stride, p.pad_left, p.pad_right, p.dilation);
    if (output.shape[0] != N || output.shape[1] != C_out || output.shape[2] != exp_ol) {
        throw AurexException("conv1d: output shape mismatch");
    }
    if (bias && bias->valid() && (bias->dtype != dt || bias->numel() != C_out)) {
        throw AurexException("conv1d: bias shape/dtype mismatch");
    }
}

void validate_conv_transpose1d(const TensorView& input, const TensorView& weight,
                               const TensorView* bias, const TensorView& output,
                               const ConvTranspose1dParams& p, DType dt) {
    if (!input.valid() || !weight.valid() || !output.valid() ||
        input.ndim != 3 || weight.ndim != 3 || output.ndim != 3 ||
        input.dtype != dt || weight.dtype != dt || output.dtype != dt) {
        throw AurexException("conv_transpose1d: invalid 3D tensor arguments");
    }
    if (p.stride <= 0 || p.dilation <= 0 || p.pad < 0 || p.output_pad < 0 || p.groups <= 0) {
        throw AurexException("conv_transpose1d: invalid parameters");
    }
    const int64_t N = input.shape[0], C_in = input.shape[1], L = input.shape[2];
    const int64_t w_ic = weight.shape[0], oc_g = weight.shape[1], K = weight.shape[2];
    const int64_t C_out = oc_g * p.groups;
    if (w_ic != C_in || C_in % p.groups != 0) {
        throw AurexException("conv_transpose1d: channel / groups mismatch");
    }
    const int exp_ol = conv_transpose_out_dim(static_cast<int>(L), static_cast<int>(K), p.stride, p.pad, p.output_pad, p.dilation);
    if (output.shape[0] != N || output.shape[1] != C_out || output.shape[2] != exp_ol) {
        throw AurexException("conv_transpose1d: output shape mismatch");
    }
    if (bias && bias->valid() && (bias->dtype != dt || bias->numel() != C_out)) {
        throw AurexException("conv_transpose1d: bias mismatch");
    }
}

void validate_conv_transpose2d(const TensorView& input, const TensorView& weight,
                               const TensorView* bias, const TensorView& output,
                               const ConvTranspose2dParams& p, DType dt) {
    if (!input.valid() || !weight.valid() || !output.valid() ||
        input.ndim != 4 || weight.ndim != 4 || output.ndim != 4 ||
        input.dtype != dt || weight.dtype != dt || output.dtype != dt) {
        throw AurexException("conv_transpose2d: invalid 4D tensor arguments");
    }
    if (p.stride_h <= 0 || p.stride_w <= 0 || p.dilation_h <= 0 || p.dilation_w <= 0 ||
        p.pad_h < 0 || p.pad_w < 0 || p.output_pad_h < 0 || p.output_pad_w < 0 || p.groups <= 0) {
        throw AurexException("conv_transpose2d: invalid parameters");
    }
    const int64_t N = input.shape[0], C_in = input.shape[1], H = input.shape[2], W = input.shape[3];
    const int64_t w_ic = weight.shape[0], oc_g = weight.shape[1], KH = weight.shape[2], KW = weight.shape[3];
    const int64_t C_out = oc_g * p.groups;
    if (w_ic != C_in || C_in % p.groups != 0) {
        throw AurexException("conv_transpose2d: channel / groups mismatch");
    }
    const int exp_oh = conv_transpose_out_dim(static_cast<int>(H), static_cast<int>(KH), p.stride_h, p.pad_h, p.output_pad_h, p.dilation_h);
    const int exp_ow = conv_transpose_out_dim(static_cast<int>(W), static_cast<int>(KW), p.stride_w, p.pad_w, p.output_pad_w, p.dilation_w);
    if (output.shape[0] != N || output.shape[1] != C_out ||
        output.shape[2] != exp_oh || output.shape[3] != exp_ow) {
        throw AurexException("conv_transpose2d: output shape mismatch");
    }
    if (bias && bias->valid() && (bias->dtype != dt || bias->numel() != C_out)) {
        throw AurexException("conv_transpose2d: bias mismatch");
    }
}

void validate_pool2d(const TensorView& input, const TensorView& output,
                     int kh, int kw, int sh, int sw, int ph, int pw, DType dt) {
    if (!input.valid() || !output.valid() || input.ndim != 4 || output.ndim != 4 ||
        input.dtype != dt || output.dtype != dt) {
        throw AurexException("pool2d: invalid 4D tensor arguments");
    }
    if (kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 || ph < 0 || pw < 0) {
        throw AurexException("pool2d: invalid parameters");
    }
    const int exp_oh = pool_out_dim(static_cast<int>(input.shape[2]), kh, sh, ph);
    const int exp_ow = pool_out_dim(static_cast<int>(input.shape[3]), kw, sw, pw);
    if (output.shape[0] != input.shape[0] || output.shape[1] != input.shape[1] ||
        output.shape[2] != exp_oh || output.shape[3] != exp_ow) {
        throw AurexException("pool2d: output shape mismatch");
    }
}

void validate_resample2d(const TensorView& input, const TensorView& output, DType dt) {
    if (!input.valid() || !output.valid() || input.ndim != 4 || output.ndim != 4 ||
        input.dtype != dt || output.dtype != dt) {
        throw AurexException("resample2d: invalid 4D tensor arguments");
    }
    if (output.shape[0] != input.shape[0] || output.shape[1] != input.shape[1] ||
        output.shape[2] <= 0 || output.shape[3] <= 0) {
        throw AurexException("resample2d: output shape mismatch");
    }
}

// Tile selector for ESIMD Implicit-GEMM Conv2D: ensures >= 64 WGs on Arc A770 (32 Xe-cores)
inline int select_im_gemm_tile(int M_out, int N_out) noexcept {
    if (M_out >= 128 && N_out >= 128) {
        const int wgs128 = ((M_out + 127) / 128) * ((N_out + 127) / 128);
        if (wgs128 >= 64) return 2; // 128x128 WG=64
    }
    if (N_out >= 128) {
        const int wgs64x128 = ((M_out + 63) / 64) * ((N_out + 127) / 128);
        if (wgs64x128 >= 64) return 1; // 64x128 WG=32
    }
    return 0; // 64x64 WG=32
}

// Helper to dispatch 16-bit (BF16 / F16) Conv2D (used by both Eager and L0 paths, and Conv1D XMX path)
template <typename T>
std::string dispatch_conv2d_16bit(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const T* in_p, const T* w_p, const T* b_p, T* out_p,
                                  int N, int C_in, int H, int W, int C_out,
                                  int KH, int KW, int OH, int OW,
                                  const Conv2dParams& p, int act_flags) {
    const int K_gemm = (C_in / p.groups) * KH * KW;
    const int N_out = N * OH * OW;
    const char* dt_sfx = std::is_same_v<T, bf16> ? "bf16" : "f16";

    // Path B: Depthwise Conv2D specialized path
    if (p.groups == C_in && C_out == C_in && C_in > 1) {
        if (KH == 3 && KW == 3 && p.stride_h == 1 && p.stride_w == 1 &&
            p.dilation_h == 1 && p.dilation_w == 1) {
            if (p.pad_h == 1 && p.pad_w == 1 && (W % 16 == 0) && H == OH && W == OW) {
                const uint32_t strips_w = static_cast<uint32_t>(W >> 4);
                const uint32_t tiles_h = static_cast<uint32_t>((H + 15) >> 4);
                const uint32_t total_t = static_cast<uint32_t>(N * C_in) * tiles_h * strips_w;
                const uint32_t wgs = (total_t + 15u) / 16u;
                const std::string key = std::string("dw_conv2d_3x3s1_esimd_") + dt_sfx;
                if (cmd_list) {
                    return launch_l0_1d<DepthwiseConv2d3x3S1EsimdKernel<T>>(
                        ctx, cmd_list, key, 16, wgs,
                        in_p, w_p, b_p, out_p, N, C_in, H, W, act_flags);
                }
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 16), sycl::range<1>(16)),
                    DepthwiseConv2d3x3S1EsimdKernel<T>{in_p, w_p, b_p, out_p, N, C_in, H, W, act_flags});
                return key;
            }
            const uint32_t tiles_w = static_cast<uint32_t>((OW + 31) / 32);
            const uint32_t tiles_h = static_cast<uint32_t>((OH + 7) / 8);
            const uint32_t wgs = static_cast<uint32_t>(N * C_in) * tiles_h * tiles_w;
            const std::string key = std::string("dw_conv2d_3x3s1_") + dt_sfx;
            if (cmd_list) {
                return launch_l0_1d<DepthwiseConv2d3x3S1Kernel<T>>(
                    ctx, cmd_list, key, 128, wgs,
                    in_p, w_p, b_p, out_p, N, C_in, H, W, OH, OW, p.pad_h, p.pad_w, act_flags);
            }
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
                DepthwiseConv2d3x3S1Kernel<T>{in_p, w_p, b_p, out_p, N, C_in, H, W, OH, OW,
                                             p.pad_h, p.pad_w, act_flags});
            return key;
        }
        const uint32_t total = static_cast<uint32_t>(N * C_in * OH * OW);
        const uint32_t wgs = (total + 127u) / 128u;
        const std::string key = std::string("dw_conv2d_gen_") + dt_sfx;
        if (cmd_list) {
            return launch_l0_1d<DepthwiseConv2dGenKernel<T>>(
                ctx, cmd_list, key, 128, wgs,
                in_p, w_p, b_p, out_p, N, C_in, H, W, KH, KW, OH, OW,
                p.stride_h, p.stride_w, p.pad_h, p.pad_w, p.dilation_h, p.dilation_w, act_flags);
        }
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
            DepthwiseConv2dGenKernel<T>{in_p, w_p, b_p, out_p, N, C_in, H, W, KH, KW, OH, OW,
                                       p.stride_h, p.stride_w, p.pad_h, p.pad_w,
                                       p.dilation_h, p.dilation_w, act_flags});
        return key;
    }

    // Path A: 16-bit Implicit-GEMM XMX dpasw<8,8> ESIMD
    if (p.groups == 1 && C_out >= 16 && K_gemm >= 16) {
        const bool is_3x3s1p1 = (KH == 3 && KW == 3 && p.stride_h == 1 && p.stride_w == 1 &&
                                 p.pad_h == 1 && p.pad_w == 1 && p.dilation_h == 1 && p.dilation_w == 1 &&
                                 (W % 16 == 0));
        if (is_3x3s1p1) {
            const int wgs128x192 = ((C_out + 127) / 128) * ((N_out + 191) / 192);
            const int wgs64x192 = ((C_out + 63) / 64) * ((N_out + 191) / 192);
            if (C_out >= 128 && wgs128x192 >= 64) {
                using K = Conv2dBf16Xmx3x3S1P1Kernel<T, 128, 192, 8, 8>;
                const std::string key = std::string("conv2d_") + dt_sfx + "_xmx_3x3s1_128x192";
                if (cmd_list) {
                    return launch_l0_1d<K>(ctx, cmd_list, key, 64,
                                           static_cast<uint32_t>(wgs128x192),
                                           in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, act_flags);
                }
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs128x192) * 64), sycl::range<1>(64)),
                    K{in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, act_flags});
                return key;
            } else if (wgs64x192 >= 64) {
                using K = Conv2dBf16Xmx3x3S1P1Kernel<T, 64, 192, 4, 8>;
                const std::string key = std::string("conv2d_") + dt_sfx + "_xmx_3x3s1_64x192";
                if (cmd_list) {
                    return launch_l0_1d<K>(ctx, cmd_list, key, 32,
                                           static_cast<uint32_t>(wgs64x192),
                                           in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, act_flags);
                }
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs64x192) * 32), sycl::range<1>(32)),
                    K{in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, act_flags});
                return key;
            }
        }
        const bool is_3x3s2p1 = (KH == 3 && KW == 3 && p.stride_h == 2 && p.stride_w == 2 &&
                                 p.pad_h == 1 && p.pad_w == 1 && p.dilation_h == 1 && p.dilation_w == 1 &&
                                 (W & 1) == 0 && OW >= 32 && W >= 64 &&
                                 (N == 1 || ((OH * OW) % 32 == 0)));
        if (is_3x3s2p1) {
            const uint32_t wgs = static_cast<uint32_t>(((C_out + 63) / 64) * ((N_out + 63) / 64));
            using K = Conv2dBf16Xmx3x3S2P1Kernel<T, 64, 64, 8, 4>;
            const std::string key = std::string("conv2d_") + dt_sfx + "_xmx_3x3s2_64x64";
            if (cmd_list) {
                return launch_l0_1d<K>(
                    ctx, cmd_list, key, 32, wgs,
                    in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, OH, OW, act_flags);
            }
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 32), sycl::range<1>(32)),
                K{in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, OH, OW, act_flags});
            return key;
        }
        const int tile_sel = select_im_gemm_tile(C_out, N_out);
        const bool is_1x1 = (KH == 1 && KW == 1 && p.stride_h == 1 && p.stride_w == 1 &&
                             p.pad_h == 0 && p.pad_w == 0 && OH == H && OW == W);
        if (is_1x1) {
            const int HW = H * W;
            if (tile_sel == 2) {
                const uint32_t wgs = static_cast<uint32_t>(((C_out + 127) / 128) * ((N_out + 127) / 128));
                using K = Conv2dBf16ImGemm1x1Kernel<T, 128, 128, 8, 8>;
                const std::string key = std::string("conv2d_") + dt_sfx + "_xmx_1x1_128x128";
                if (cmd_list) {
                    return launch_l0_1d<K>(ctx, cmd_list, key, 64, wgs,
                                           in_p, w_p, b_p, out_p, N, C_in, C_out, HW, act_flags);
                }
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 64), sycl::range<1>(64)),
                    K{in_p, w_p, b_p, out_p, N, C_in, C_out, HW, act_flags});
                return key;
            } else if (tile_sel == 1) {
                const uint32_t wgs = static_cast<uint32_t>(((C_out + 63) / 64) * ((N_out + 127) / 128));
                using K = Conv2dBf16ImGemm1x1Kernel<T, 64, 128, 4, 8>;
                const std::string key = std::string("conv2d_") + dt_sfx + "_xmx_1x1_64x128";
                if (cmd_list) {
                    return launch_l0_1d<K>(ctx, cmd_list, key, 32, wgs,
                                           in_p, w_p, b_p, out_p, N, C_in, C_out, HW, act_flags);
                }
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 32), sycl::range<1>(32)),
                    K{in_p, w_p, b_p, out_p, N, C_in, C_out, HW, act_flags});
                return key;
            } else {
                const uint32_t wgs = static_cast<uint32_t>(((C_out + 63) / 64) * ((N_out + 63) / 64));
                using K = Conv2dBf16ImGemm1x1Kernel<T, 64, 64, 8, 4>;
                const std::string key = std::string("conv2d_") + dt_sfx + "_xmx_1x1_64x64";
                if (cmd_list) {
                    return launch_l0_1d<K>(ctx, cmd_list, key, 32, wgs,
                                           in_p, w_p, b_p, out_p, N, C_in, C_out, HW, act_flags);
                }
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 32), sycl::range<1>(32)),
                    K{in_p, w_p, b_p, out_p, N, C_in, C_out, HW, act_flags});
                return key;
            }
        } else {
            if (tile_sel == 2) {
                const uint32_t wgs = static_cast<uint32_t>(((C_out + 127) / 128) * ((N_out + 127) / 128));
                using K = Conv2dBf16ImGemmGenKernel<T, 128, 128, 8, 8>;
                const std::string key = std::string("conv2d_") + dt_sfx + "_xmx_gen_128x128";
                if (cmd_list) {
                    return launch_l0_1d<K>(
                        ctx, cmd_list, key, 64, wgs,
                        in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, KH, KW, OH, OW,
                        p.stride_h, p.stride_w, p.pad_h, p.pad_w, p.dilation_h, p.dilation_w, act_flags);
                }
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 64), sycl::range<1>(64)),
                    K{in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, KH, KW, OH, OW,
                      p.stride_h, p.stride_w, p.pad_h, p.pad_w, p.dilation_h, p.dilation_w, act_flags});
                return key;
            } else if (tile_sel == 1) {
                const uint32_t wgs = static_cast<uint32_t>(((C_out + 63) / 64) * ((N_out + 127) / 128));
                using K = Conv2dBf16ImGemmGenKernel<T, 64, 128, 4, 8>;
                const std::string key = std::string("conv2d_") + dt_sfx + "_xmx_gen_64x128";
                if (cmd_list) {
                    return launch_l0_1d<K>(
                        ctx, cmd_list, key, 32, wgs,
                        in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, KH, KW, OH, OW,
                        p.stride_h, p.stride_w, p.pad_h, p.pad_w, p.dilation_h, p.dilation_w, act_flags);
                }
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 32), sycl::range<1>(32)),
                    K{in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, KH, KW, OH, OW,
                      p.stride_h, p.stride_w, p.pad_h, p.pad_w, p.dilation_h, p.dilation_w, act_flags});
                return key;
            } else {
                const uint32_t wgs = static_cast<uint32_t>(((C_out + 63) / 64) * ((N_out + 63) / 64));
                using K = Conv2dBf16ImGemmGenKernel<T, 64, 64, 8, 4>;
                const std::string key = std::string("conv2d_") + dt_sfx + "_xmx_gen_64x64";
                if (cmd_list) {
                    return launch_l0_1d<K>(
                        ctx, cmd_list, key, 32, wgs,
                        in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, KH, KW, OH, OW,
                        p.stride_h, p.stride_w, p.pad_h, p.pad_w, p.dilation_h, p.dilation_w, act_flags);
                }
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 32), sycl::range<1>(32)),
                    K{in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, KH, KW, OH, OW,
                      p.stride_h, p.stride_w, p.pad_h, p.pad_w, p.dilation_h, p.dilation_w, act_flags});
                return key;
            }
        }
    }

    // Path C: General Direct Conv2D (grouped / small channel / small K_gemm)
    const int oc_per_g = C_out / p.groups;
    const int total_oc_blocks = p.groups * ((oc_per_g + 3) / 4);
    const uint32_t total = static_cast<uint32_t>(N * total_oc_blocks * OH * OW);
    const uint32_t wgs = (total + 127u) / 128u;
    const std::string key = std::string("conv2d_direct_") + dt_sfx;
    if (cmd_list) {
        return launch_l0_1d<Conv2dDirectKernel<T>>(
            ctx, cmd_list, key, 128, wgs,
            in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, KH, KW, OH, OW,
            p.stride_h, p.stride_w, p.pad_h, p.pad_w, p.dilation_h, p.dilation_w, p.groups, act_flags);
    }
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
        Conv2dDirectKernel<T>{in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, KH, KW, OH, OW,
                              p.stride_h, p.stride_w, p.pad_h, p.pad_w,
                              p.dilation_h, p.dilation_w, p.groups, act_flags});
    return key;
}

inline std::string dispatch_conv2d_bf16(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const bf16* in_p, const bf16* w_p, const bf16* b_p, bf16* out_p,
                                        int N, int C_in, int H, int W, int C_out,
                                        int KH, int KW, int OH, int OW,
                                        const Conv2dParams& p, int act_flags) {
    return dispatch_conv2d_16bit<bf16>(
        ctx, cmd_list, in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, KH, KW, OH, OW, p, act_flags);
}

std::string dispatch_conv2d_f32(Context& ctx, ze_command_list_handle_t cmd_list,
                                const float* in_p, const float* w_p, const float* b_p, float* out_p,
                                int N, int C_in, int H, int W, int C_out,
                                int KH, int KW, int OH, int OW,
                                const Conv2dParams& p, int act_flags) {
    if (p.groups == C_in && C_out == C_in && C_in > 1) {
        if (KH == 3 && KW == 3 && p.stride_h == 1 && p.stride_w == 1 &&
            p.dilation_h == 1 && p.dilation_w == 1) {
            if (p.pad_h == 1 && p.pad_w == 1 && (W % 16 == 0) && H == OH && W == OW) {
                const uint32_t strips_w = static_cast<uint32_t>(W >> 4);
                const uint32_t tiles_h = static_cast<uint32_t>((H + 15) >> 4);
                const uint32_t total_t = static_cast<uint32_t>(N * C_in) * tiles_h * strips_w;
                const uint32_t wgs = (total_t + 15u) / 16u;
                if (cmd_list) {
                    return launch_l0_1d<DepthwiseConv2d3x3S1EsimdKernel<float>>(
                        ctx, cmd_list, "dw_conv2d_3x3s1_esimd_f32", 16, wgs,
                        in_p, w_p, b_p, out_p, N, C_in, H, W, act_flags);
                }
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 16), sycl::range<1>(16)),
                    DepthwiseConv2d3x3S1EsimdKernel<float>{in_p, w_p, b_p, out_p, N, C_in, H, W, act_flags});
                return "dw_conv2d_3x3s1_esimd_f32";
            }
            const uint32_t tiles_w = static_cast<uint32_t>((OW + 31) / 32);
            const uint32_t tiles_h = static_cast<uint32_t>((OH + 7) / 8);
            const uint32_t wgs = static_cast<uint32_t>(N * C_in) * tiles_h * tiles_w;
            if (cmd_list) {
                return launch_l0_1d<DepthwiseConv2d3x3S1Kernel<float>>(
                    ctx, cmd_list, "dw_conv2d_3x3s1_f32", 128, wgs,
                    in_p, w_p, b_p, out_p, N, C_in, H, W, OH, OW, p.pad_h, p.pad_w, act_flags);
            }
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
                DepthwiseConv2d3x3S1Kernel<float>{in_p, w_p, b_p, out_p, N, C_in, H, W, OH, OW,
                                                  p.pad_h, p.pad_w, act_flags});
            return "dw_conv2d_3x3s1_f32";
        }
        const uint32_t total = static_cast<uint32_t>(N * C_in * OH * OW);
        const uint32_t wgs = (total + 127u) / 128u;
        if (cmd_list) {
            return launch_l0_1d<DepthwiseConv2dGenKernel<float>>(
                ctx, cmd_list, "dw_conv2d_gen_f32", 128, wgs,
                in_p, w_p, b_p, out_p, N, C_in, H, W, KH, KW, OH, OW,
                p.stride_h, p.stride_w, p.pad_h, p.pad_w, p.dilation_h, p.dilation_w, act_flags);
        }
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
            DepthwiseConv2dGenKernel<float>{in_p, w_p, b_p, out_p, N, C_in, H, W, KH, KW, OH, OW,
                                            p.stride_h, p.stride_w, p.pad_h, p.pad_w,
                                            p.dilation_h, p.dilation_w, act_flags});
        return "dw_conv2d_gen_f32";
    }

    const int oc_per_g = C_out / p.groups;
    const int total_oc_blocks = p.groups * ((oc_per_g + 3) / 4);
    const uint32_t total = static_cast<uint32_t>(N * total_oc_blocks * OH * OW);
    const uint32_t wgs = (total + 127u) / 128u;
    if (cmd_list) {
        return launch_l0_1d<Conv2dDirectKernel<float>>(
            ctx, cmd_list, "conv2d_direct_f32", 128, wgs,
            in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, KH, KW, OH, OW,
            p.stride_h, p.stride_w, p.pad_h, p.pad_w, p.dilation_h, p.dilation_w, p.groups, act_flags);
    }
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
        Conv2dDirectKernel<float>{in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, KH, KW, OH, OW,
                                  p.stride_h, p.stride_w, p.pad_h, p.pad_w,
                                  p.dilation_h, p.dilation_w, p.groups, act_flags});
    return "conv2d_direct_f32";
}

template <typename T>
std::string dispatch_conv1d_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const T* in_p, const T* w_p, const T* b_p, T* out_p,
                                 int N, int C_in, int L, int C_out, int K, int OL,
                                 const Conv1dParams& p, int act_flags) {
    const char* dt_sfx = std::is_same_v<T, bf16> ? "bf16" : "f32";

    // Specialized Depthwise 1D path (Causal & Symmetric)
    if (p.groups == C_in && C_out == C_in && C_in > 1) {
        if (p.stride == 1 && p.dilation == 1 && K <= 64) {
            const uint32_t tiles_l = static_cast<uint32_t>((OL + 127) / 128);
            const uint32_t wgs = static_cast<uint32_t>(N * C_in) * tiles_l;
            const std::string key = std::string("dw_conv1d_s1_") + dt_sfx;
            if (cmd_list) {
                return launch_l0_1d<DepthwiseConv1dS1FastKernel<T>>(
                    ctx, cmd_list, key, 128, wgs,
                    in_p, w_p, b_p, out_p, N, C_in, L, K, OL, p.pad_left, act_flags);
            }
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
                DepthwiseConv1dS1FastKernel<T>{in_p, w_p, b_p, out_p, N, C_in, L, K, OL, p.pad_left, act_flags});
            return key;
        }
        const uint32_t total = static_cast<uint32_t>(N * C_in * OL);
        const uint32_t wgs = (total + 127u) / 128u;
        const std::string key = std::string("dw_conv1d_gen_") + dt_sfx;
        if (cmd_list) {
            return launch_l0_1d<DepthwiseConv1dGenKernel<T>>(
                ctx, cmd_list, key, 128, wgs,
                in_p, w_p, b_p, out_p, N, C_in, L, K, OL, p.stride, p.pad_left, p.dilation, act_flags);
        }
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
            DepthwiseConv1dGenKernel<T>{in_p, w_p, b_p, out_p, N, C_in, L, K, OL,
                                        p.stride, p.pad_left, p.dilation, act_flags});
        return key;
    }

    // BF16 Large-channel Conv1D: specialized zero-gather GRF=256 XMX S1 path, else reuse Conv2D XMX!
    if constexpr (std::is_same_v<T, bf16>) {
        if (p.groups == 1 && p.stride == 1 && p.dilation == 1 &&
            C_out >= 64 && C_in * K >= 16 && OL >= 64 && (OL % 32 == 0)) {
            const uint32_t wgs = static_cast<uint32_t>(((C_out + 63) / 64) * ((N * OL + 63) / 64));
            if (cmd_list) {
                return launch_l0_1d<Conv1dBf16XmxS1Kernel>(
                    ctx, cmd_list, "conv1d_bf16_xmx_s1_64x64", 32, wgs,
                    in_p, w_p, b_p, out_p, N, C_in, L, C_out, K, OL, p.pad_left, act_flags);
            }
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 32), sycl::range<1>(32)),
                Conv1dBf16XmxS1Kernel{in_p, w_p, b_p, out_p, N, C_in, L, C_out, K, OL, p.pad_left, act_flags});
            return "conv1d_bf16_xmx_s1_64x64";
        }
        if (p.groups == 1 && C_out >= 16 && C_in * K >= 16) {
            Conv2dParams p2d;
            p2d.stride_h = 1;
            p2d.stride_w = p.stride;
            p2d.pad_h = 0;
            p2d.pad_w = p.pad_left;
            p2d.dilation_h = 1;
            p2d.dilation_w = p.dilation;
            p2d.groups = 1;
            p2d.act = p.act;
            return dispatch_conv2d_bf16(ctx, cmd_list, in_p, w_p, b_p, out_p,
                                        N, C_in, 1, L, C_out, 1, K, 1, OL, p2d, act_flags);
        }
    }

    const int oc_per_g = C_out / p.groups;
    const int total_oc_blocks = p.groups * ((oc_per_g + 3) / 4);
    const uint32_t total = static_cast<uint32_t>(N * total_oc_blocks * OL);
    const uint32_t wgs = (total + 127u) / 128u;
    const std::string key = std::string("conv1d_direct_") + dt_sfx;
    if (cmd_list) {
        return launch_l0_1d<Conv1dDirectKernel<T>>(
            ctx, cmd_list, key, 128, wgs,
            in_p, w_p, b_p, out_p, N, C_in, L, C_out, K, OL,
            p.stride, p.pad_left, p.dilation, p.groups, act_flags);
    }
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
        Conv1dDirectKernel<T>{in_p, w_p, b_p, out_p, N, C_in, L, C_out, K, OL,
                              p.stride, p.pad_left, p.dilation, p.groups, act_flags});
    return key;
}

template <typename T>
std::string dispatch_conv_transpose1d_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                           const T* in_p, const T* w_p, const T* b_p, T* out_p,
                                           int N, int C_in, int L, int C_out, int K, int OL,
                                           const ConvTranspose1dParams& p, int act_flags) {
    const int oc_per_g = C_out / p.groups;
    const int total_oc_blocks = p.groups * ((oc_per_g + 3) / 4);
    const uint32_t total = static_cast<uint32_t>(N * total_oc_blocks * OL);
    const uint32_t wgs = (total + 127u) / 128u;
    const std::string key = std::string("conv_transpose1d_") + (std::is_same_v<T, bf16> ? "bf16" : "f32");
    if (cmd_list) {
        return launch_l0_1d<ConvTranspose1dKernel<T>>(
            ctx, cmd_list, key, 128, wgs,
            in_p, w_p, b_p, out_p, N, C_in, L, C_out, K, OL,
            p.stride, p.pad, p.dilation, p.groups, act_flags);
    }
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
        ConvTranspose1dKernel<T>{in_p, w_p, b_p, out_p, N, C_in, L, C_out, K, OL,
                                 p.stride, p.pad, p.dilation, p.groups, act_flags});
    return key;
}

template <typename T>
std::string dispatch_conv_transpose2d_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                           const T* in_p, const T* w_p, const T* b_p, T* out_p,
                                           int N, int C_in, int H, int W, int C_out,
                                           int KH, int KW, int OH, int OW,
                                           const ConvTranspose2dParams& p, int act_flags) {
    if constexpr (std::is_same_v<T, bf16>) {
        if (p.groups == 1 && p.dilation_h == 1 && p.dilation_w == 1 &&
            C_out >= 16 && C_in >= 16) {
            const int grid_m = (C_out + 63) / 64;
            const int max_oh_cnt = (OH + p.stride_h - 1) / p.stride_h;
            const int max_ow_cnt = (OW + p.stride_w - 1) / p.stride_w;
            const int max_n_phase = N * max_oh_cnt * max_ow_cnt;
            const int max_grid_n = (max_n_phase + 63) / 64;
            const uint32_t wgs = static_cast<uint32_t>(grid_m * max_grid_n * p.stride_h * p.stride_w);
            using K = ConvTranspose2dBf16XmxKernel<64>;
            if (cmd_list) {
                return launch_l0_1d<K>(
                    ctx, cmd_list, "deconv2d_bf16_xmx_64x64", 32, wgs,
                    in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, KH, KW, OH, OW,
                    p.stride_h, p.stride_w, p.pad_h, p.pad_w, act_flags);
            }
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 32), sycl::range<1>(32)),
                K{in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, KH, KW,
                  OH, OW, p.stride_h, p.stride_w, p.pad_h, p.pad_w, act_flags});
            return "deconv2d_bf16_xmx_64x64";
        }
    }

    const int oc_per_g = C_out / p.groups;
    const int total_oc_blocks = p.groups * ((oc_per_g + 3) / 4);
    const uint32_t total = static_cast<uint32_t>(N * total_oc_blocks * OH * OW);
    const uint32_t wgs = (total + 127u) / 128u;
    const std::string key = std::string("conv_transpose2d_") + (std::is_same_v<T, bf16> ? "bf16" : "f32");
    if (cmd_list) {
        return launch_l0_1d<ConvTranspose2dKernel<T>>(
            ctx, cmd_list, key, 128, wgs,
            in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, KH, KW, OH, OW,
            p.stride_h, p.stride_w, p.pad_h, p.pad_w, p.dilation_h, p.dilation_w, p.groups, act_flags);
    }
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
        ConvTranspose2dKernel<T>{in_p, w_p, b_p, out_p, N, C_in, H, W, C_out, KH, KW, OH, OW,
                                 p.stride_h, p.stride_w, p.pad_h, p.pad_w,
                                 p.dilation_h, p.dilation_w, p.groups, act_flags});
    return key;
}

template <typename T>
std::string dispatch_pool2d_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const T* in_p, T* out_p, int NC, int H, int W, int OH, int OW,
                                 PoolKind kind, int kh, int kw, int sh, int sw, int ph, int pw) {
    const int k_int = static_cast<int>(kind);
    const char* dt_sfx = std::is_same_v<T, bf16> ? "bf16" : (std::is_same_v<T, f16> ? "f16" : "f32");
    const uint32_t total = static_cast<uint32_t>(NC * OH * OW);
    const uint32_t wgs = (total + 127u) / 128u;

    if (kind == PoolKind::Max && kh == 5 && kw == 5 && sh == 1 && sw == 1 &&
        ph == 2 && pw == 2 && H == OH && W == OW) {
        const uint32_t tiles_w = static_cast<uint32_t>((W + 31) / 32);
        const uint32_t tiles_h = static_cast<uint32_t>((H + 7) / 8);
        const uint32_t wgs5 = static_cast<uint32_t>(NC) * tiles_h * tiles_w;
        const std::string key = std::string("pool2d_max5x5s1p2_slm_") + dt_sfx;
        if (cmd_list) {
            return launch_l0_1d<Pool2dMax5x5S1P2SyclKernel<T>>(
                ctx, cmd_list, key, 128, wgs5, in_p, out_p, NC, H, W);
        }
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs5) * 128), sycl::range<1>(128)),
            Pool2dMax5x5S1P2SyclKernel<T>{in_p, out_p, NC, H, W});
        return key;
    }

    if (kh == 2 && kw == 2 && sh == 2 && sw == 2 && ph == 0 && pw == 0) {
        const std::string key = std::string("pool2d_2x2s2_") + dt_sfx;
        if (cmd_list) {
            return launch_l0_1d<Pool2d2x2S2Kernel<T>>(
                ctx, cmd_list, key, 128, wgs, in_p, out_p, NC, H, W, OH, OW, k_int);
        }
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
            Pool2d2x2S2Kernel<T>{in_p, out_p, NC, H, W, OH, OW, k_int});
        return key;
    }

    const std::string key = std::string("pool2d_gen_") + dt_sfx;
    if (cmd_list) {
        return launch_l0_1d<Pool2dGenKernel<T>>(
            ctx, cmd_list, key, 128, wgs,
            in_p, out_p, NC, H, W, OH, OW, kh, kw, sh, sw, ph, pw, k_int);
    }
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
        Pool2dGenKernel<T>{in_p, out_p, NC, H, W, OH, OW, kh, kw, sh, sw, ph, pw, k_int});
    return key;
}

template <typename T>
std::string dispatch_resample2d_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const T* in_p, T* out_p, int NC, int H, int W, int OH, int OW,
                                     ResampleMode mode, bool align_corners) {
    const char* dt_sfx = std::is_same_v<T, bf16> ? "bf16"
                       : (std::is_same_v<T, f16> ? "f16" : "f32");
    if (mode == ResampleMode::Nearest) {
        if (OH == 2 * H && OW == 2 * W) {
            const uint32_t total = static_cast<uint32_t>(NC * H * W);
            const uint32_t wgs = (total + 127u) / 128u;
            const std::string key = std::string("resample2d_near2x_") + dt_sfx;
            if (cmd_list) {
                return launch_l0_1d<Resample2dNearest2xKernel<T>>(
                    ctx, cmd_list, key, 128, wgs, in_p, out_p, NC, H, W);
            }
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
                Resample2dNearest2xKernel<T>{in_p, out_p, NC, H, W});
            return key;
        }
        const uint32_t total = static_cast<uint32_t>(NC * OH * OW);
        const uint32_t wgs = (total + 127u) / 128u;
        const std::string key = std::string("resample2d_near_") + dt_sfx;
        if (cmd_list) {
            return launch_l0_1d<Resample2dNearestKernel<T>>(
                ctx, cmd_list, key, 128, wgs, in_p, out_p, NC, H, W, OH, OW);
        }
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
            Resample2dNearestKernel<T>{in_p, out_p, NC, H, W, OH, OW});
        return key;
    }

    if (!align_corners && OH == 2 * H && OW == 2 * W && H >= 2 && W >= 16 && (W % 16 == 0)) {
        const uint32_t strips_w = static_cast<uint32_t>(W >> 4);
        const uint32_t tiles_h = static_cast<uint32_t>((H + 7) >> 3);
        const uint32_t total_t = static_cast<uint32_t>(NC) * tiles_h * strips_w;
        const uint32_t wgs2 = (total_t + 15u) / 16u;
        const std::string key = std::string("resample2d_bilinear2x_esimd_") + dt_sfx;
        if (cmd_list) {
            return launch_l0_1d<Resample2dBilinear2xEsimdKernel<T>>(
                ctx, cmd_list, key, 16, wgs2, in_p, out_p, NC, H, W);
        }
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs2) * 16), sycl::range<1>(16)),
            Resample2dBilinear2xEsimdKernel<T>{in_p, out_p, NC, H, W});
        return key;
    }

    const uint32_t total = static_cast<uint32_t>(NC * OH * OW);
    const uint32_t wgs = (total + 127u) / 128u;
    const int ac = align_corners ? 1 : 0;
    const std::string key = std::string("resample2d_bilinear_") + dt_sfx;
    if (cmd_list) {
        return launch_l0_1d<Resample2dBilinearKernel<T>>(
            ctx, cmd_list, key, 128, wgs, in_p, out_p, NC, H, W, OH, OW, ac);
    }
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
        Resample2dBilinearKernel<T>{in_p, out_p, NC, H, W, OH, OW, ac});
    return key;
}

} // namespace

// =========================================================================
// Public Eager APIs (namespace aurex)
// =========================================================================

void conv2d_bf16(Context& ctx, const TensorView& input, const TensorView& weight,
                 const TensorView* bias, const TensorView& output,
                 const Conv2dParams& params) {
    validate_conv2d(input, weight, bias, output, params, DType::BF16);
    const bf16* b_p = (bias && bias->valid()) ? bias->ptr<bf16>() : weight.ptr<bf16>();
    (void)dispatch_conv2d_16bit<bf16>(
        ctx, nullptr, input.ptr<bf16>(), weight.ptr<bf16>(), b_p, output.ptr<bf16>(),
        static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(weight.shape[0]), static_cast<int>(weight.shape[2]),
        static_cast<int>(weight.shape[3]), static_cast<int>(output.shape[2]),
        static_cast<int>(output.shape[3]), params, pack_act_flags(params.act, bias));
}

void conv2d_f16(Context& ctx, const TensorView& input, const TensorView& weight,
                const TensorView* bias, const TensorView& output,
                const Conv2dParams& params) {
    validate_conv2d(input, weight, bias, output, params, DType::F16);
    const f16* b_p = (bias && bias->valid()) ? bias->ptr<f16>() : weight.ptr<f16>();
    (void)dispatch_conv2d_16bit<f16>(
        ctx, nullptr, input.ptr<f16>(), weight.ptr<f16>(), b_p, output.ptr<f16>(),
        static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(weight.shape[0]), static_cast<int>(weight.shape[2]),
        static_cast<int>(weight.shape[3]), static_cast<int>(output.shape[2]),
        static_cast<int>(output.shape[3]), params, pack_act_flags(params.act, bias));
}

void conv2d_f32(Context& ctx, const TensorView& input, const TensorView& weight,
                const TensorView* bias, const TensorView& output,
                const Conv2dParams& params) {
    validate_conv2d(input, weight, bias, output, params, DType::F32);
    const float* b_p = (bias && bias->valid()) ? bias->ptr<float>() : weight.ptr<float>();
    (void)dispatch_conv2d_f32(
        ctx, nullptr, input.ptr<float>(), weight.ptr<float>(), b_p, output.ptr<float>(),
        static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(weight.shape[0]), static_cast<int>(weight.shape[2]),
        static_cast<int>(weight.shape[3]), static_cast<int>(output.shape[2]),
        static_cast<int>(output.shape[3]), params, pack_act_flags(params.act, bias));
}

void conv1d_bf16(Context& ctx, const TensorView& input, const TensorView& weight,
                 const TensorView* bias, const TensorView& output,
                 const Conv1dParams& params) {
    validate_conv1d(input, weight, bias, output, params, DType::BF16);
    const bf16* b_p = (bias && bias->valid()) ? bias->ptr<bf16>() : weight.ptr<bf16>();
    (void)dispatch_conv1d_impl<bf16>(
        ctx, nullptr, input.ptr<bf16>(), weight.ptr<bf16>(), b_p, output.ptr<bf16>(),
        static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(weight.shape[0]),
        static_cast<int>(weight.shape[2]), static_cast<int>(output.shape[2]),
        params, pack_act_flags(params.act, bias));
}

void conv1d_f32(Context& ctx, const TensorView& input, const TensorView& weight,
                const TensorView* bias, const TensorView& output,
                const Conv1dParams& params) {
    validate_conv1d(input, weight, bias, output, params, DType::F32);
    const float* b_p = (bias && bias->valid()) ? bias->ptr<float>() : weight.ptr<float>();
    (void)dispatch_conv1d_impl<float>(
        ctx, nullptr, input.ptr<float>(), weight.ptr<float>(), b_p, output.ptr<float>(),
        static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(weight.shape[0]),
        static_cast<int>(weight.shape[2]), static_cast<int>(output.shape[2]),
        params, pack_act_flags(params.act, bias));
}

void conv_transpose1d_bf16(Context& ctx, const TensorView& input, const TensorView& weight,
                           const TensorView* bias, const TensorView& output,
                           const ConvTranspose1dParams& params) {
    validate_conv_transpose1d(input, weight, bias, output, params, DType::BF16);
    const bf16* b_p = (bias && bias->valid()) ? bias->ptr<bf16>() : weight.ptr<bf16>();
    (void)dispatch_conv_transpose1d_impl<bf16>(
        ctx, nullptr, input.ptr<bf16>(), weight.ptr<bf16>(), b_p, output.ptr<bf16>(),
        static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(output.shape[1]),
        static_cast<int>(weight.shape[2]), static_cast<int>(output.shape[2]),
        params, pack_act_flags(params.act, bias));
}

void conv_transpose1d_f32(Context& ctx, const TensorView& input, const TensorView& weight,
                          const TensorView* bias, const TensorView& output,
                          const ConvTranspose1dParams& params) {
    validate_conv_transpose1d(input, weight, bias, output, params, DType::F32);
    const float* b_p = (bias && bias->valid()) ? bias->ptr<float>() : weight.ptr<float>();
    (void)dispatch_conv_transpose1d_impl<float>(
        ctx, nullptr, input.ptr<float>(), weight.ptr<float>(), b_p, output.ptr<float>(),
        static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(output.shape[1]),
        static_cast<int>(weight.shape[2]), static_cast<int>(output.shape[2]),
        params, pack_act_flags(params.act, bias));
}

void conv_transpose2d_bf16(Context& ctx, const TensorView& input, const TensorView& weight,
                           const TensorView* bias, const TensorView& output,
                           const ConvTranspose2dParams& params) {
    validate_conv_transpose2d(input, weight, bias, output, params, DType::BF16);
    const bf16* b_p = (bias && bias->valid()) ? bias->ptr<bf16>() : weight.ptr<bf16>();
    (void)dispatch_conv_transpose2d_impl<bf16>(
        ctx, nullptr, input.ptr<bf16>(), weight.ptr<bf16>(), b_p, output.ptr<bf16>(),
        static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[1]), static_cast<int>(weight.shape[2]),
        static_cast<int>(weight.shape[3]), static_cast<int>(output.shape[2]),
        static_cast<int>(output.shape[3]), params, pack_act_flags(params.act, bias));
}

void conv_transpose2d_f32(Context& ctx, const TensorView& input, const TensorView& weight,
                          const TensorView* bias, const TensorView& output,
                          const ConvTranspose2dParams& params) {
    validate_conv_transpose2d(input, weight, bias, output, params, DType::F32);
    const float* b_p = (bias && bias->valid()) ? bias->ptr<float>() : weight.ptr<float>();
    (void)dispatch_conv_transpose2d_impl<float>(
        ctx, nullptr, input.ptr<float>(), weight.ptr<float>(), b_p, output.ptr<float>(),
        static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[1]), static_cast<int>(weight.shape[2]),
        static_cast<int>(weight.shape[3]), static_cast<int>(output.shape[2]),
        static_cast<int>(output.shape[3]), params, pack_act_flags(params.act, bias));
}

void pool2d_bf16(Context& ctx, const TensorView& input, const TensorView& output,
                 PoolKind kind, int kh, int kw, int stride_h, int stride_w,
                 int pad_h, int pad_w) {
    validate_pool2d(input, output, kh, kw, stride_h, stride_w, pad_h, pad_w, DType::BF16);
    (void)dispatch_pool2d_impl<bf16>(
        ctx, nullptr, input.ptr<bf16>(), output.ptr<bf16>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        kind, kh, kw, stride_h, stride_w, pad_h, pad_w);
}

void pool2d_f16(Context& ctx, const TensorView& input, const TensorView& output,
                PoolKind kind, int kh, int kw, int stride_h, int stride_w,
                int pad_h, int pad_w) {
    validate_pool2d(input, output, kh, kw, stride_h, stride_w, pad_h, pad_w, DType::F16);
    (void)dispatch_pool2d_impl<f16>(
        ctx, nullptr, input.ptr<f16>(), output.ptr<f16>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        kind, kh, kw, stride_h, stride_w, pad_h, pad_w);
}

void pool2d_f32(Context& ctx, const TensorView& input, const TensorView& output,
                PoolKind kind, int kh, int kw, int stride_h, int stride_w,
                int pad_h, int pad_w) {
    validate_pool2d(input, output, kh, kw, stride_h, stride_w, pad_h, pad_w, DType::F32);
    (void)dispatch_pool2d_impl<float>(
        ctx, nullptr, input.ptr<float>(), output.ptr<float>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        kind, kh, kw, stride_h, stride_w, pad_h, pad_w);
}

void resample2d_bf16(Context& ctx, const TensorView& input, const TensorView& output,
                     ResampleMode mode, bool align_corners) {
    validate_resample2d(input, output, DType::BF16);
    (void)dispatch_resample2d_impl<bf16>(
        ctx, nullptr, input.ptr<bf16>(), output.ptr<bf16>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        mode, align_corners);
}

void resample2d_f16(Context& ctx, const TensorView& input, const TensorView& output,
                    ResampleMode mode, bool align_corners) {
    validate_resample2d(input, output, DType::F16);
    (void)dispatch_resample2d_impl<f16>(
        ctx, nullptr, input.ptr<f16>(), output.ptr<f16>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        mode, align_corners);
}

void resample2d_f32(Context& ctx, const TensorView& input, const TensorView& output,
                    ResampleMode mode, bool align_corners) {
    validate_resample2d(input, output, DType::F32);
    (void)dispatch_resample2d_impl<float>(
        ctx, nullptr, input.ptr<float>(), output.ptr<float>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        mode, align_corners);
}

// =========================================================================
// Native Level Zero Recording APIs (namespace aurex::detail)
// =========================================================================

namespace detail {

std::string append_conv2d_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& input, const TensorView& weight,
                                  const TensorView* bias, const TensorView& output,
                                  const Conv2dParams& params) {
    validate_conv2d(input, weight, bias, output, params, DType::BF16);
    const bf16* b_p = (bias && bias->valid()) ? bias->ptr<bf16>() : weight.ptr<bf16>();
    return dispatch_conv2d_16bit<bf16>(
        ctx, cmd_list, input.ptr<bf16>(), weight.ptr<bf16>(), b_p, output.ptr<bf16>(),
        static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(weight.shape[0]), static_cast<int>(weight.shape[2]),
        static_cast<int>(weight.shape[3]), static_cast<int>(output.shape[2]),
        static_cast<int>(output.shape[3]), params, pack_act_flags(params.act, bias));
}

std::string append_conv2d_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& input, const TensorView& weight,
                                 const TensorView* bias, const TensorView& output,
                                 const Conv2dParams& params) {
    validate_conv2d(input, weight, bias, output, params, DType::F16);
    const f16* b_p = (bias && bias->valid()) ? bias->ptr<f16>() : weight.ptr<f16>();
    return dispatch_conv2d_16bit<f16>(
        ctx, cmd_list, input.ptr<f16>(), weight.ptr<f16>(), b_p, output.ptr<f16>(),
        static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(weight.shape[0]), static_cast<int>(weight.shape[2]),
        static_cast<int>(weight.shape[3]), static_cast<int>(output.shape[2]),
        static_cast<int>(output.shape[3]), params, pack_act_flags(params.act, bias));
}

std::string append_conv2d_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& input, const TensorView& weight,
                                 const TensorView* bias, const TensorView& output,
                                 const Conv2dParams& params) {
    validate_conv2d(input, weight, bias, output, params, DType::F32);
    const float* b_p = (bias && bias->valid()) ? bias->ptr<float>() : weight.ptr<float>();
    return dispatch_conv2d_f32(
        ctx, cmd_list, input.ptr<float>(), weight.ptr<float>(), b_p, output.ptr<float>(),
        static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(weight.shape[0]), static_cast<int>(weight.shape[2]),
        static_cast<int>(weight.shape[3]), static_cast<int>(output.shape[2]),
        static_cast<int>(output.shape[3]), params, pack_act_flags(params.act, bias));
}

std::string append_conv1d_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& input, const TensorView& weight,
                                  const TensorView* bias, const TensorView& output,
                                  const Conv1dParams& params) {
    validate_conv1d(input, weight, bias, output, params, DType::BF16);
    const bf16* b_p = (bias && bias->valid()) ? bias->ptr<bf16>() : weight.ptr<bf16>();
    return dispatch_conv1d_impl<bf16>(
        ctx, cmd_list, input.ptr<bf16>(), weight.ptr<bf16>(), b_p, output.ptr<bf16>(),
        static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(weight.shape[0]),
        static_cast<int>(weight.shape[2]), static_cast<int>(output.shape[2]),
        params, pack_act_flags(params.act, bias));
}

std::string append_conv1d_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& input, const TensorView& weight,
                                 const TensorView* bias, const TensorView& output,
                                 const Conv1dParams& params) {
    validate_conv1d(input, weight, bias, output, params, DType::F32);
    const float* b_p = (bias && bias->valid()) ? bias->ptr<float>() : weight.ptr<float>();
    return dispatch_conv1d_impl<float>(
        ctx, cmd_list, input.ptr<float>(), weight.ptr<float>(), b_p, output.ptr<float>(),
        static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(weight.shape[0]),
        static_cast<int>(weight.shape[2]), static_cast<int>(output.shape[2]),
        params, pack_act_flags(params.act, bias));
}

std::string append_conv_transpose1d_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                            const TensorView& input, const TensorView& weight,
                                            const TensorView* bias, const TensorView& output,
                                            const ConvTranspose1dParams& params) {
    validate_conv_transpose1d(input, weight, bias, output, params, DType::BF16);
    const bf16* b_p = (bias && bias->valid()) ? bias->ptr<bf16>() : weight.ptr<bf16>();
    return dispatch_conv_transpose1d_impl<bf16>(
        ctx, cmd_list, input.ptr<bf16>(), weight.ptr<bf16>(), b_p, output.ptr<bf16>(),
        static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(output.shape[1]),
        static_cast<int>(weight.shape[2]), static_cast<int>(output.shape[2]),
        params, pack_act_flags(params.act, bias));
}

std::string append_conv_transpose1d_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                           const TensorView& input, const TensorView& weight,
                                           const TensorView* bias, const TensorView& output,
                                           const ConvTranspose1dParams& params) {
    validate_conv_transpose1d(input, weight, bias, output, params, DType::F32);
    const float* b_p = (bias && bias->valid()) ? bias->ptr<float>() : weight.ptr<float>();
    return dispatch_conv_transpose1d_impl<float>(
        ctx, cmd_list, input.ptr<float>(), weight.ptr<float>(), b_p, output.ptr<float>(),
        static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(output.shape[1]),
        static_cast<int>(weight.shape[2]), static_cast<int>(output.shape[2]),
        params, pack_act_flags(params.act, bias));
}

std::string append_conv_transpose2d_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                            const TensorView& input, const TensorView& weight,
                                            const TensorView* bias, const TensorView& output,
                                            const ConvTranspose2dParams& params) {
    validate_conv_transpose2d(input, weight, bias, output, params, DType::BF16);
    const bf16* b_p = (bias && bias->valid()) ? bias->ptr<bf16>() : weight.ptr<bf16>();
    return dispatch_conv_transpose2d_impl<bf16>(
        ctx, cmd_list, input.ptr<bf16>(), weight.ptr<bf16>(), b_p, output.ptr<bf16>(),
        static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[1]), static_cast<int>(weight.shape[2]),
        static_cast<int>(weight.shape[3]), static_cast<int>(output.shape[2]),
        static_cast<int>(output.shape[3]), params, pack_act_flags(params.act, bias));
}

std::string append_conv_transpose2d_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                           const TensorView& input, const TensorView& weight,
                                           const TensorView* bias, const TensorView& output,
                                           const ConvTranspose2dParams& params) {
    validate_conv_transpose2d(input, weight, bias, output, params, DType::F32);
    const float* b_p = (bias && bias->valid()) ? bias->ptr<float>() : weight.ptr<float>();
    return dispatch_conv_transpose2d_impl<float>(
        ctx, cmd_list, input.ptr<float>(), weight.ptr<float>(), b_p, output.ptr<float>(),
        static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[1]), static_cast<int>(weight.shape[2]),
        static_cast<int>(weight.shape[3]), static_cast<int>(output.shape[2]),
        static_cast<int>(output.shape[3]), params, pack_act_flags(params.act, bias));
}

std::string append_pool2d_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& input, const TensorView& output,
                                  PoolKind kind, int kh, int kw, int stride_h, int stride_w,
                                  int pad_h, int pad_w) {
    validate_pool2d(input, output, kh, kw, stride_h, stride_w, pad_h, pad_w, DType::BF16);
    return dispatch_pool2d_impl<bf16>(
        ctx, cmd_list, input.ptr<bf16>(), output.ptr<bf16>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        kind, kh, kw, stride_h, stride_w, pad_h, pad_w);
}

std::string append_pool2d_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& input, const TensorView& output,
                                 PoolKind kind, int kh, int kw, int stride_h, int stride_w,
                                 int pad_h, int pad_w) {
    validate_pool2d(input, output, kh, kw, stride_h, stride_w, pad_h, pad_w, DType::F16);
    return dispatch_pool2d_impl<f16>(
        ctx, cmd_list, input.ptr<f16>(), output.ptr<f16>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        kind, kh, kw, stride_h, stride_w, pad_h, pad_w);
}

std::string append_pool2d_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& input, const TensorView& output,
                                 PoolKind kind, int kh, int kw, int stride_h, int stride_w,
                                 int pad_h, int pad_w) {
    validate_pool2d(input, output, kh, kw, stride_h, stride_w, pad_h, pad_w, DType::F32);
    return dispatch_pool2d_impl<float>(
        ctx, cmd_list, input.ptr<float>(), output.ptr<float>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        kind, kh, kw, stride_h, stride_w, pad_h, pad_w);
}

std::string append_resample2d_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                      const TensorView& input, const TensorView& output,
                                      ResampleMode mode, bool align_corners) {
    validate_resample2d(input, output, DType::BF16);
    return dispatch_resample2d_impl<bf16>(
        ctx, cmd_list, input.ptr<bf16>(), output.ptr<bf16>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        mode, align_corners);
}

std::string append_resample2d_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& input, const TensorView& output,
                                     ResampleMode mode, bool align_corners) {
    validate_resample2d(input, output, DType::F16);
    return dispatch_resample2d_impl<f16>(
        ctx, cmd_list, input.ptr<f16>(), output.ptr<f16>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        mode, align_corners);
}

std::string append_resample2d_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& input, const TensorView& output,
                                     ResampleMode mode, bool align_corners) {
    validate_resample2d(input, output, DType::F32);
    return dispatch_resample2d_impl<float>(
        ctx, cmd_list, input.ptr<float>(), output.ptr<float>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        mode, align_corners);
}

} // namespace detail
} // namespace aurex
