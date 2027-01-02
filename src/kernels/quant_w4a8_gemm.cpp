// Native W4A8 (s8 x s4) ESIMD XMX Prefill GEMM family + per-row BF16->INT8 quantization.
//
// Kernels:
//   1. quantize_bf16_to_s8_per_row (+ append_quantize_bf16_to_s8_per_row_l0):
//      Single-pass GRF-cached dynamic per-row BF16 -> symmetric INT8 quantization
//      (exact uint16 magnitude comparison, scale = row_max > 0 ? row_max / 127.0f : 1.0f,
//      round-to-nearest-even clamped to [-127, 127]; fast GRF-cached path for K % 64 == 0 && K <= 32768,
//      generic 2-pass fallback for arbitrary K % 8 == 0).
//   2. gemm_w4a8_int4_bf16 (+ append_gemm_w4a8_int4_bf16_l0):
//      C[M, N] = (A_s8[M, K] @ W_int4[N, K/2]^T) * W_scales[N, K/64] * A_row_scales[M]
//      Uses native DG2 mixed-precision esimd::xmx::dpasw<8, 8, int32_t, ..., s4, s8> (K=32 per DPAS,
//      2 dpasw per BK=group_size=64 group, zero FP16 weight unpack/mul):
//      - Large/medium-M (M > 80): GRF=256 128x128 BK=64 WG=32 (25.6 KB SLM -> 2 WGs/Xe-core + 64 KB L1),
//        fused 256B b01 SLM loads, alternating b0/b1 dpasw scheduling, split_barrier pipelining,
//        4-group coalesced scale prefetch, 0 spill.
//      - Low-M / DFlash-2 conv_p (M <= 80, K % 128 == 0): GRF=128 16x32 in-WG K-Split=2 BK=64 WG=16
//        (9.2 KB SLM, 2x WG count + 2x K-parallelism with zero scratch buffer), 0 spill.
//      - Low-M odd-nk fallback (M <= 80, K % 128 != 0): GRF=128 16x64 BK=64 WG=16 (6.6 KB SLM), 0 spill.
//   3. gemm_w4a8_int4_gate_up_swiglu_bf16 (+ append_gemm_w4a8_int4_gate_up_swiglu_bf16_l0):
//      Fused Gate+Up+SwiGLU sharing A in SLM and interleaving gate/up B+S tiles in SLM for identical
//      256B b01 / 64B ws16 SLM loads and GRF epilogue SiLU(gate)*up with zero intermediate buffer.

#include "aurex/ops.hpp"
#include "aurex/context.hpp"
#include "internal/esimd_sync.hpp"
#include "internal/kernel_registry_core.hpp"
#include "internal/l0_dispatch.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
template <typename T, int N>
using esimd_simd = esimd::simd<T, N>;

namespace {

// =========================================================================
// Shared ESIMD helpers (0 spill, 0 scratch)
// =========================================================================

SYCL_ESIMD_FUNCTION inline esimd_simd<int32_t, 64> dpasw_s4s8_init(
    const esimd_simd<uint32_t, 32>& b, const esimd_simd<int8_t, 128>& a) {
    return esimd::xmx::dpasw<8, 8, int32_t, uint32_t, int8_t,
                             esimd::xmx::dpas_argument_type::s4,
                             esimd::xmx::dpas_argument_type::s8>(b, a);
}

SYCL_ESIMD_FUNCTION inline esimd_simd<int32_t, 64> dpasw_s4s8_acc(
    const esimd_simd<int32_t, 64>& c,
    const esimd_simd<uint32_t, 32>& b,
    const esimd_simd<int8_t, 128>& a) {
    return esimd::xmx::dpasw<8, 8, int32_t, uint32_t, int8_t,
                             esimd::xmx::dpas_argument_type::s4,
                             esimd::xmx::dpas_argument_type::s8>(c, b, a);
}

template <int N>
SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, N> sym_to_s4ba_u32(esimd_simd<uint32_t, N> v) {
    return (((v >> 4u) & 0x0F0F0F0Fu) | ((v & 0x0F0F0F0Fu) << 4u)) ^ 0x88888888u;
}

SYCL_ESIMD_FUNCTION inline void store_transposed_4x4_u32_to_slm(
    int slm_dst,
    const esimd_simd<uint32_t, 4>& r0,
    const esimd_simd<uint32_t, 4>& r1,
    const esimd_simd<uint32_t, 4>& r2,
    const esimd_simd<uint32_t, 4>& r3) {
    esimd_simd<uint32_t, 8> t0, t1;
    t0.select<4, 2>(0) = r0;
    t0.select<4, 2>(1) = r1;
    t1.select<4, 2>(0) = r2;
    t1.select<4, 2>(1) = r3;
    esimd_simd<uint64_t, 8> u;
    u.select<4, 2>(0) = t0.bit_cast_view<uint64_t>();
    u.select<4, 2>(1) = t1.bit_cast_view<uint64_t>();
    auto u32 = u.bit_cast_view<uint32_t>();
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        esimd::slm_block_store<uint32_t, 4>(slm_dst + p * 32, u32.select<4, 1>(p * 4).read());
    }
}

SYCL_ESIMD_FUNCTION inline void scale_accum_f32(
    esimd_simd<float, 64>& dst,
    esimd_simd<int32_t, 64>& g,
    const esimd_simd<float, 16>& s16) {
    dst.select<16, 1>(0)  += esimd::convert<float>(g.select<16, 1>(0).read())  * s16;
    dst.select<16, 1>(16) += esimd::convert<float>(g.select<16, 1>(16).read()) * s16;
    dst.select<16, 1>(32) += esimd::convert<float>(g.select<16, 1>(32).read()) * s16;
    dst.select<16, 1>(48) += esimd::convert<float>(g.select<16, 1>(48).read()) * s16;
}

template <bool ScaleBf16>
SYCL_ESIMD_FUNCTION inline float load_scale_scalar_w4a8(const void* scales, size_t idx) {
    if constexpr (ScaleBf16) {
        const uint16_t raw = reinterpret_cast<const uint16_t*>(scales)[idx];
        esimd_simd<uint32_t, 1> u32(static_cast<uint32_t>(raw) << 16u);
        return u32.bit_cast_view<float>()[0];
    } else {
        return reinterpret_cast<const float*>(scales)[idx];
    }
}

template <bool ScaleBf16>
SYCL_ESIMD_FUNCTION inline esimd_simd<float, 4> load_scale_vec4_safe(
    const void* scales, size_t row_off, int kt_base, int nk) {
    if (kt_base + 4 <= nk) {
        if constexpr (ScaleBf16) {
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(scales) + row_off + kt_base;
            if ((reinterpret_cast<uintptr_t>(sp) & 3u) == 0u) {
                auto u = esimd::block_load<uint16_t, 4>(sp);
                esimd_simd<uint32_t, 4> u32 = esimd::convert<uint32_t>(u) << 16u;
                return u32.bit_cast_view<float>().read();
            }
        } else {
            const float* sp = reinterpret_cast<const float*>(scales) + row_off + kt_base;
            if ((reinterpret_cast<uintptr_t>(sp) & 3u) == 0u) {
                return esimd::block_load<float, 4>(sp);
            }
        }
    }
    esimd_simd<float, 4> out(0.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int g = kt_base + j;
        if (g < nk) {
            out[j] = load_scale_scalar_w4a8<ScaleBf16>(scales, row_off + static_cast<size_t>(g));
        }
    }
    return out;
}

SYCL_ESIMD_FUNCTION inline uint16_t reduce_max_u16_64(esimd_simd<uint16_t, 64> v) {
    esimd_simd<uint16_t, 32> v32 = esimd::max<uint16_t>(v.select<32, 1>(0).read(), v.select<32, 1>(32).read());
    esimd_simd<uint16_t, 16> v16 = esimd::max<uint16_t>(v32.select<16, 1>(0).read(), v32.select<16, 1>(16).read());
    esimd_simd<uint16_t, 8>  v8  = esimd::max<uint16_t>(v16.select<8, 1>(0).read(), v16.select<8, 1>(8).read());
    esimd_simd<uint16_t, 4>  v4  = esimd::max<uint16_t>(v8.select<4, 1>(0).read(), v8.select<4, 1>(4).read());
    esimd_simd<uint16_t, 2>  v2  = esimd::max<uint16_t>(v4.select<2, 1>(0).read(), v4.select<2, 1>(2).read());
    return (v2[0] > v2[1]) ? v2[0] : v2[1];
}

template <int WG>
SYCL_ESIMD_FUNCTION inline uint32_t reduce_max_u32_wg(esimd_simd<uint32_t, WG> v) {
    if constexpr (WG == 64) {
        esimd_simd<uint32_t, 32> v32 = esimd::max<uint32_t>(v.template select<32, 1>(0).read(), v.template select<32, 1>(32).read());
        esimd_simd<uint32_t, 16> v16 = esimd::max<uint32_t>(v32.select<16, 1>(0).read(), v32.select<16, 1>(16).read());
        esimd_simd<uint32_t, 8>  v8  = esimd::max<uint32_t>(v16.select<8, 1>(0).read(), v16.select<8, 1>(8).read());
        esimd_simd<uint32_t, 4>  v4  = esimd::max<uint32_t>(v8.select<4, 1>(0).read(), v8.select<4, 1>(4).read());
        esimd_simd<uint32_t, 2>  v2  = esimd::max<uint32_t>(v4.select<2, 1>(0).read(), v4.select<2, 1>(2).read());
        return (v2[0] > v2[1]) ? v2[0] : v2[1];
    } else if constexpr (WG == 32) {
        esimd_simd<uint32_t, 16> v16 = esimd::max<uint32_t>(v.template select<16, 1>(0).read(), v.template select<16, 1>(16).read());
        esimd_simd<uint32_t, 8>  v8  = esimd::max<uint32_t>(v16.select<8, 1>(0).read(), v16.select<8, 1>(8).read());
        esimd_simd<uint32_t, 4>  v4  = esimd::max<uint32_t>(v8.select<4, 1>(0).read(), v8.select<4, 1>(4).read());
        esimd_simd<uint32_t, 2>  v2  = esimd::max<uint32_t>(v4.select<2, 1>(0).read(), v4.select<2, 1>(2).read());
        return (v2[0] > v2[1]) ? v2[0] : v2[1];
    } else {
        esimd_simd<uint32_t, 8> v8 = esimd::max<uint32_t>(v.template select<8, 1>(0).read(), v.template select<8, 1>(8).read());
        esimd_simd<uint32_t, 4> v4 = esimd::max<uint32_t>(v8.select<4, 1>(0).read(), v8.select<4, 1>(4).read());
        esimd_simd<uint32_t, 2> v2 = esimd::max<uint32_t>(v4.select<2, 1>(0).read(), v4.select<2, 1>(2).read());
        return (v2[0] > v2[1]) ? v2[0] : v2[1];
    }
}

template <int N>
SYCL_ESIMD_FUNCTION inline esimd_simd<int8_t, N> quantize_f32_to_s8_rnde(
    esimd_simd<float, N> x, float inv_scale) {
    esimd_simd<float, N> q = esimd::rnde<float>(x * inv_scale);
    q = esimd::max<float>(q, -127.0f);
    q = esimd::min<float>(q, 127.0f);
    return esimd::convert<int8_t>(esimd::convert<int32_t>(q));
}

// =========================================================================
// 1. Single-Pass GRF-Cached Per-Row BF16 -> Symmetric INT8 Quantization
// =========================================================================
template <int WG, int MaxC>
struct QuantBf16ToS8GrfCachedKernel {
    const uint16_t* src;
    int8_t* dst;
    float* row_scales;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<WG * 4>();
        const int row = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(K);
        const uint16_t* srow = src + row_off;
        int8_t* drow = dst + row_off;

        constexpr esimd::properties props_rd{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_st{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::write_back>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};

        esimd_simd<uint16_t, 64> raw[MaxC];
        esimd_simd<uint16_t, 64> vmax(0);

#pragma unroll
        for (int c = 0; c < MaxC; ++c) {
            const int col = (c * WG + tid) * 64;
            if (col < K) {
                raw[c] = esimd::block_load<uint16_t, 64>(srow + col, props_rd);
                esimd_simd<uint16_t, 64> mag = raw[c] & uint16_t(0x7FFFu);
                vmax = esimd::max<uint16_t>(vmax, mag);
            }
        }

        const uint32_t tmax = static_cast<uint32_t>(reduce_max_u16_64(vmax));
        esimd::slm_scalar_store<uint32_t>(static_cast<uint32_t>(tid) * 4u, tmax);
        esimd::barrier();

        auto all_max = esimd::slm_block_load<uint32_t, WG>(0);
        const uint32_t row_max_u16 = reduce_max_u32_wg<WG>(all_max);
        esimd_simd<uint32_t, 1> fbits(row_max_u16 << 16u);
        const float row_max = fbits.bit_cast_view<float>()[0];
        const float scale = (row_max > 0.0f) ? (row_max / 127.0f) : 1.0f;
        const float inv_scale = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
        if (tid == 0) {
            row_scales[row] = scale;
        }

#pragma unroll
        for (int c = 0; c < MaxC; ++c) {
            const int col = (c * WG + tid) * 64;
            if (col < K) {
                esimd_simd<uint32_t, 32> u0 = esimd::convert<uint32_t>(raw[c].template select<32, 1>(0).read()) << 16u;
                esimd_simd<uint32_t, 32> u1 = esimd::convert<uint32_t>(raw[c].template select<32, 1>(32).read()) << 16u;
                esimd_simd<float, 32> f0 = u0.bit_cast_view<float>().read();
                esimd_simd<float, 32> f1 = u1.bit_cast_view<float>().read();
                esimd_simd<int8_t, 64> out64;
                out64.select<32, 1>(0)  = quantize_f32_to_s8_rnde<32>(f0, inv_scale);
                out64.select<32, 1>(32) = quantize_f32_to_s8_rnde<32>(f1, inv_scale);
                esimd::block_store<int8_t, 64>(drow + col, out64, props_st);
            }
        }
    }
};

struct QuantBf16ToS8GenericKernel {
    const uint16_t* src;
    int8_t* dst;
    float* row_scales;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kWG = 16;
        esimd::slm_init<kWG * 4>();
        const int row = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(K);
        const uint16_t* srow = src + row_off;
        int8_t* drow = dst + row_off;

        esimd_simd<uint16_t, 8> vmax(0);
        for (int col = tid * 8; col < K; col += kWG * 8) {
            auto v = esimd::block_load<uint16_t, 8>(srow + col);
            esimd_simd<uint16_t, 8> mag = v & uint16_t(0x7FFFu);
            vmax = esimd::max<uint16_t>(vmax, mag);
        }
        esimd_simd<uint16_t, 4> v4 = esimd::max<uint16_t>(vmax.select<4, 1>(0).read(), vmax.select<4, 1>(4).read());
        esimd_simd<uint16_t, 2> v2 = esimd::max<uint16_t>(v4.select<2, 1>(0).read(), v4.select<2, 1>(2).read());
        const uint32_t tmax = static_cast<uint32_t>((v2[0] > v2[1]) ? v2[0] : v2[1]);
        esimd::slm_scalar_store<uint32_t>(static_cast<uint32_t>(tid) * 4u, tmax);
        esimd::barrier();

        auto all_max = esimd::slm_block_load<uint32_t, kWG>(0);
        const uint32_t row_max_u16 = reduce_max_u32_wg<kWG>(all_max);
        esimd_simd<uint32_t, 1> fbits(row_max_u16 << 16u);
        const float row_max = fbits.bit_cast_view<float>()[0];
        const float scale = (row_max > 0.0f) ? (row_max / 127.0f) : 1.0f;
        const float inv_scale = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
        if (tid == 0) {
            row_scales[row] = scale;
        }

        for (int col = tid * 8; col < K; col += kWG * 8) {
            auto v = esimd::block_load<uint16_t, 8>(srow + col);
            esimd_simd<uint32_t, 8> u = esimd::convert<uint32_t>(v) << 16u;
            esimd_simd<float, 8> f = u.bit_cast_view<float>().read();
            esimd_simd<int8_t, 8> out8 = quantize_f32_to_s8_rnde<8>(f, inv_scale);
            esimd::block_store<int8_t, 8>(drow + col, out8);
        }
    }
};

// =========================================================================
// 2. Peak-Compute GRF=256 W4A8 128x128 (GEMM) / 128x64_out (Fused SwiGLU)
//    - 25.6 KB SLM (<= 32 KB -> 2 WGs/Xe-core + 64 KB L1 cache!)
//    - Lean base pointers for Guarded=false (zero per-row pointer bloat)
//    - Interleaved gate/up SLM layout for FusedSwiglu -> single 256B b01 + 64B ws16 SLM load!
//    - Alternating b0/b1 dpasw scheduling -> minimal dummy_dpasw, 127+ TOPS peak, 0 spill!
// =========================================================================
template <bool S4Ba, bool ScaleBf16, bool FusedSwiglu, bool Guarded>
struct W4A8Gemm128x128Kernel {
    const int8_t* A;
    const float* A_scales;
    const uint8_t* W;
    const void* W_scales;
    bf16* C;
    int M;
    int N;
    int K;
    int grid_n;
    int swizzle;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kBM = 128;
        constexpr int kBNTotal = 128;
        constexpr int kBNOut = FusedSwiglu ? 64 : 128;
        constexpr int kBK = 64;
        constexpr int kABuf = kBM * kBK;               // 8192 B (2 ksteps x 4096 B)
        constexpr int kBBuf = kBNTotal * (kBK / 2);    // 4096 B (2 ksteps x 16 tiles x 128 B)
        constexpr int kSBuf = kBNTotal * 4;            // 512 B  (128 floats)
        constexpr int kStage = kABuf + kBBuf + kSBuf;  // 12800 B
        constexpr int kSlm = 2 * kStage;               // 25600 B (<= 32 KB -> 2 WGs/Xe-core + 64KB L1!)
        esimd::slm_init<kSlm>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        int bm, bn;
        if (swizzle == 1) {
            bm = gid / grid_n;
            bn = gid % grid_n;
        } else {
            const int swz_band = swizzle * grid_n;
            const int band = gid / swz_band;
            const int rem = gid % swz_band;
            bm = band * swizzle + rem % swizzle;
            const int bn_raw = rem / swizzle;
            bn = (band & 1) ? (grid_n - 1 - bn_raw) : bn_raw;
        }

        const int tid_m = tid >> 3;    // 0..3 (32 rows each)
        const int tid_n = tid & 7;     // 0..7 (16 cols GEMM, or 8 gate + 8 up SwiGLU)
        const int lane_half = tid & 1; // 0..1

        const int a_slm_store_off = (tid_m * 2 + lane_half) * 512 + ((tid & 7) >> 1) * 128;
        const int a_read_off = (tid_m * 2 + lane_half) * 512;

        // For FusedSwiglu: interleave gate (even tiles 2*t) and up (odd tiles 2*t+1) in SLM
        // so both b01 (256B) and ws16 (64B) are contiguous single SLM loads!
        const int b_tile = FusedSwiglu
            ? (((tid & 15) >> 1) * 2 + (tid >> 4)) // 0..15 interleaved: [g0, u0, g1, u1, ...]
            : (tid >> 1);
        const int b_half = tid & 1;
        const int b_slm_base = kABuf + b_tile * 128 + b_half * 16;
        const int b_read_off_base = kABuf + (tid_n * 2) * 128;
        const int s_slm_store_off = kABuf + kBBuf + b_tile * 32 + b_half * 16;
        const int s_read_off = kABuf + kBBuf + tid_n * 64;

        const size_t k_stride = static_cast<size_t>(K);
        const size_t half_k = static_cast<size_t>(K >> 1);
        const size_t num_groups = static_cast<size_t>(K >> 6);
        const int nk = K >> 6;

        constexpr int kAAlign = Guarded ? 4 : 64;
        constexpr int kWAlign = Guarded ? 4 : 32;
        constexpr esimd::properties props_a{
            esimd::alignment<kAAlign>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w{
            esimd::alignment<kWAlign>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<int8_t, 64> a_reg[4];
        esimd_simd<uint32_t, 8> w_reg[4];
        using ScaleCacheT = std::conditional_t<ScaleBf16, uint16_t, float>;
        esimd_simd<ScaleCacheT, 4> s_cache[4];

        // Lean base pointers in fast unguarded path (2 pointers vs 12 -> +15-17% throughput!)
        const int a_row_base = bm * kBM + tid * 4;
        const int w_row_base = FusedSwiglu
            ? ((tid >> 4) * N + bn * kBNOut + (tid & 15) * 4)
            : (bn * kBNOut + tid * 4);
        const int8_t* a_base_ptr = A + static_cast<size_t>(a_row_base) * k_stride;
        const uint8_t* w_base_ptr = W + static_cast<size_t>(w_row_base) * half_k;
        const size_t s_base_off = static_cast<size_t>(w_row_base) * num_groups;

        auto clamp_m = [&](int r) SYCL_ESIMD_FUNCTION { return (r < M) ? r : (M - 1); };
        auto clamp_n = [&](int c) SYCL_ESIMD_FUNCTION { return (c < N) ? c : (N - 1); };

        auto load_stage = [&](int kt) SYCL_ESIMD_FUNCTION {
            const size_t k_off = static_cast<size_t>(kt) << 6;
            const size_t w_off = static_cast<size_t>(kt) << 5;
            if constexpr (!Guarded) {
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    a_reg[r] = esimd::block_load<int8_t, 64>(a_base_ptr + static_cast<size_t>(r) * k_stride + k_off, props_a);
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    w_reg[c] = esimd::block_load<uint32_t, 8>(
                        reinterpret_cast<const uint32_t*>(w_base_ptr + static_cast<size_t>(c) * half_k + w_off), props_w);
                if ((kt & 3) == 0) {
                    if constexpr (ScaleBf16) {
                        const uint16_t* sp = reinterpret_cast<const uint16_t*>(W_scales) + s_base_off + kt;
#pragma unroll
                        for (int c = 0; c < 4; ++c)
                            s_cache[c] = esimd::block_load<uint16_t, 4>(sp + static_cast<size_t>(c) * num_groups);
                    } else {
                        const float* sp = reinterpret_cast<const float*>(W_scales) + s_base_off + kt;
#pragma unroll
                        for (int c = 0; c < 4; ++c)
                            s_cache[c] = esimd::block_load<float, 4>(sp + static_cast<size_t>(c) * num_groups);
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int gr = clamp_m(a_row_base + r);
                    a_reg[r] = esimd::block_load<int8_t, 64>(A + static_cast<size_t>(gr) * k_stride + k_off, props_a);
                }
                const int is_up = FusedSwiglu ? (tid >> 4) : 0;
                const int lc = FusedSwiglu ? ((tid & 15) * 4) : (tid * 4);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int wn = is_up * N + clamp_n(bn * kBNOut + lc + c);
                    w_reg[c] = esimd::block_load<uint32_t, 8>(
                        reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(wn) * half_k + w_off), props_w);
                }
                if ((kt & 3) == 0) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int wn = is_up * N + clamp_n(bn * kBNOut + lc + c);
                        auto vf = load_scale_vec4_safe<ScaleBf16>(W_scales, static_cast<size_t>(wn) * num_groups, kt, nk);
                        if constexpr (ScaleBf16) {
                            auto vu = vf.template bit_cast_view<uint32_t>().read() >> 16u;
                            s_cache[c] = esimd::convert<uint16_t>(vu);
                        } else {
                            s_cache[c] = vf;
                        }
                    }
                }
            }
        };

        auto store_stage = [&](int buf, int kt) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStage;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                esimd_simd<int8_t, 128> blk;
                const int off = ks * 32;
                blk.select<32, 1>(0)  = a_reg[0].select<32, 1>(off);
                blk.select<32, 1>(32) = a_reg[1].select<32, 1>(off);
                blk.select<32, 1>(64) = a_reg[2].select<32, 1>(off);
                blk.select<32, 1>(96) = a_reg[3].select<32, 1>(off);
                esimd::slm_block_store<int8_t, 128>(base + ks * 4096 + a_slm_store_off, blk);
            }
            if constexpr (!S4Ba) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    w_reg[c] = sym_to_s4ba_u32<8>(w_reg[c]);
                }
            }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int u32_off = ks * 4;
                store_transposed_4x4_u32_to_slm(
                    base + ks * 2048 + b_slm_base,
                    w_reg[0].select<4, 1>(u32_off).read(),
                    w_reg[1].select<4, 1>(u32_off).read(),
                    w_reg[2].select<4, 1>(u32_off).read(),
                    w_reg[3].select<4, 1>(u32_off).read());
            }
            const int sl = kt & 3;
            if constexpr (ScaleBf16) {
                esimd_simd<uint32_t, 4> su;
                su[0] = static_cast<uint32_t>(s_cache[0][sl]) << 16u;
                su[1] = static_cast<uint32_t>(s_cache[1][sl]) << 16u;
                su[2] = static_cast<uint32_t>(s_cache[2][sl]) << 16u;
                su[3] = static_cast<uint32_t>(s_cache[3][sl]) << 16u;
                esimd::slm_block_store<float, 4>(base + s_slm_store_off, su.bit_cast_view<float>().read());
            } else {
                esimd_simd<float, 4> sv;
                sv[0] = s_cache[0][sl];
                sv[1] = s_cache[1][sl];
                sv[2] = s_cache[2][sl];
                sv[3] = s_cache[3][sl];
                esimd::slm_block_store<float, 4>(base + s_slm_store_off, sv);
            }
        };

        esimd_simd<float, 64> acc[4][2];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            acc[h][0] = 0.0f;
            acc[h][1] = 0.0f;
        }

        auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
            const int base = cur * kStage;
            auto ws16 = esimd::slm_block_load<float, 16>(base + s_read_off);

            auto a01 = esimd::slm_block_load<int8_t, 256>(base + a_read_off);
            auto a23 = esimd::slm_block_load<int8_t, 256>(base + a_read_off + 256);
            auto b01 = esimd::slm_block_load<uint32_t, 64>(base + b_read_off_base);
            auto a0 = a01.select<128, 1>(0).read();
            auto a1 = a01.select<128, 1>(128).read();
            auto a2 = a23.select<128, 1>(0).read();
            auto a3 = a23.select<128, 1>(128).read();
            auto b0 = b01.select<32, 1>(0).read();
            auto b1 = b01.select<32, 1>(32).read();

            esimd_simd<int32_t, 64> gacc[4][2];
            // Alternating b0/b1 pairs prevent same-src1 dummy_dpasw insertion!
            gacc[0][0] = dpasw_s4s8_init(b0, a0);
            gacc[0][1] = dpasw_s4s8_init(b1, a0);
            gacc[1][0] = dpasw_s4s8_init(b0, a1);
            gacc[1][1] = dpasw_s4s8_init(b1, a1);
            gacc[2][0] = dpasw_s4s8_init(b0, a2);
            gacc[2][1] = dpasw_s4s8_init(b1, a2);
            gacc[3][0] = dpasw_s4s8_init(b0, a3);
            gacc[3][1] = dpasw_s4s8_init(b1, a3);

            a01 = esimd::slm_block_load<int8_t, 256>(base + 4096 + a_read_off);
            a23 = esimd::slm_block_load<int8_t, 256>(base + 4096 + a_read_off + 256);
            b01 = esimd::slm_block_load<uint32_t, 64>(base + 2048 + b_read_off_base);
            a0 = a01.select<128, 1>(0).read();
            a1 = a01.select<128, 1>(128).read();
            a2 = a23.select<128, 1>(0).read();
            a3 = a23.select<128, 1>(128).read();
            b0 = b01.select<32, 1>(0).read();
            b1 = b01.select<32, 1>(32).read();

            gacc[0][0] = dpasw_s4s8_acc(gacc[0][0], b0, a0);
            gacc[0][1] = dpasw_s4s8_acc(gacc[0][1], b1, a0);
            gacc[1][0] = dpasw_s4s8_acc(gacc[1][0], b0, a1);
            gacc[1][1] = dpasw_s4s8_acc(gacc[1][1], b1, a1);
            gacc[2][0] = dpasw_s4s8_acc(gacc[2][0], b0, a2);
            gacc[2][1] = dpasw_s4s8_acc(gacc[2][1], b1, a2);
            gacc[3][0] = dpasw_s4s8_acc(gacc[3][0], b0, a3);
            gacc[3][1] = dpasw_s4s8_acc(gacc[3][1], b1, a3);

            esimd_simd<float, 16> s0, s1;
            s0.select<8, 1>(0) = ws16.select<8, 1>(0);
            s0.select<8, 1>(8) = ws16.select<8, 1>(0);
            s1.select<8, 1>(0) = ws16.select<8, 1>(8);
            s1.select<8, 1>(8) = ws16.select<8, 1>(8);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                scale_accum_f32(acc[h][0], gacc[h][0], s0);
                scale_accum_f32(acc[h][1], gacc[h][1], s1);
            }
        };

        load_stage(0);
        store_stage(0, 0);
        internal::esimd_split_barrier_signal();
        if (nk > 1) load_stage(1);
        internal::esimd_split_barrier_wait();

        for (int kt = 0; kt < nk - 1; ++kt) {
            const int cur = kt & 1;
            compute_stage(cur);
            store_stage(cur ^ 1, kt + 1);
            internal::esimd_split_barrier_signal();
            if (kt + 2 < nk) load_stage(kt + 2);
            internal::esimd_split_barrier_wait();
        }
        compute_stage((nk - 1) & 1);

        const int my_row0 = bm * kBM + tid_m * 32;
        const int my_col0 = bn * kBNOut + tid_n * (FusedSwiglu ? 8 : 16);

        esimd_simd<float, 32> rscales(0.0f);
        if constexpr (!Guarded) {
            rscales = esimd::block_load<float, 32>(A_scales + my_row0, esimd::properties{esimd::alignment<4>});
        } else {
            if (my_row0 + 32 <= M) {
                rscales = esimd::block_load<float, 32>(A_scales + my_row0, esimd::properties{esimd::alignment<4>});
            } else {
#pragma unroll
                for (int r = 0; r < 32; ++r) {
                    const int gr = my_row0 + r;
                    rscales[r] = (gr < M) ? A_scales[gr] : 0.0f;
                }
            }
        }

        if constexpr (FusedSwiglu) {
            constexpr esimd::properties props_st16{
                esimd::alignment<16>,
                esimd::cache_hint_L1<esimd::cache_hint::write_back>,
                esimd::cache_hint_L2<esimd::cache_hint::write_back>};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int row = my_row0 + h * 8 + m;
                    if constexpr (Guarded) {
                        if (row >= M) continue;
                    }
                    const float rs = rscales[h * 8 + m];
                    esimd_simd<float, 8> g = acc[h][0].select<8, 1>(m * 8).read() * rs;
                    esimd_simd<float, 8> u = acc[h][1].select<8, 1>(m * 8).read() * rs;
                    esimd_simd<float, 8> out_f = (g / (1.0f + esimd::exp(-g))) * u;
                    esimd_simd<bf16, 8> out_bf = esimd::convert<bf16>(out_f);
                    bf16* dst_p = C + static_cast<size_t>(row) * static_cast<size_t>(N) + my_col0;
                    if constexpr (!Guarded) {
                        esimd::block_store<bf16, 8>(dst_p, out_bf, props_st16);
                    } else if (my_col0 + 8 <= N && (reinterpret_cast<uintptr_t>(dst_p) & 3u) == 0u) {
                        esimd::block_store<bf16, 8>(dst_p, out_bf);
                    } else {
                        for (int c = 0; c < 8; ++c) {
                            if (my_col0 + c < N) dst_p[c] = out_bf[c];
                        }
                    }
                }
            }
        } else {
            constexpr esimd::properties props_st32{
                esimd::alignment<32>,
                esimd::cache_hint_L1<esimd::cache_hint::write_back>,
                esimd::cache_hint_L2<esimd::cache_hint::write_back>};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int row = my_row0 + h * 8 + m;
                    if constexpr (Guarded) {
                        if (row >= M) continue;
                    }
                    const float rs = rscales[h * 8 + m];
                    esimd_simd<float, 16> row_f;
                    row_f.select<8, 1>(0) = acc[h][0].select<8, 1>(m * 8).read() * rs;
                    row_f.select<8, 1>(8) = acc[h][1].select<8, 1>(m * 8).read() * rs;
                    esimd_simd<bf16, 16> out_bf = esimd::convert<bf16>(row_f);
                    bf16* dst_p = C + static_cast<size_t>(row) * static_cast<size_t>(N) + my_col0;
                    if constexpr (!Guarded) {
                        esimd::block_store<bf16, 16>(dst_p, out_bf, props_st32);
                    } else if (my_col0 + 16 <= N && (reinterpret_cast<uintptr_t>(dst_p) & 3u) == 0u) {
                        esimd::block_store<bf16, 16>(dst_p, out_bf);
                    } else {
                        for (int c = 0; c < 16; ++c) {
                            if (my_col0 + c < N) dst_p[c] = out_bf[c];
                        }
                    }
                }
            }
        }
    }
};

// =========================================================================
// 2b. Medium-M GRF=128 W4A8 64x128 (GEMM) / 64x64_out (Fused SwiGLU)
//     - 17.4 KB SLM (<= 32 KB -> high occupancy + >=64 KB L1), WG=32, 0 spill!
//     - Cuts A/SLM/dpasw work 2x vs 128x128 for M=17..64 while streaming W once
//       (lm_head M=48: 3.71 -> 2.58 ms = 1.44x, M=64: 3.72 -> 2.62 ms = 1.42x, gate_up M=48: 0.75 -> 0.55 ms = 1.36x).
// =========================================================================
template <bool S4Ba, bool ScaleBf16, bool FusedSwiglu, bool Guarded>
struct W4A8Gemm64x128Kernel {
    const int8_t* A;
    const float* A_scales;
    const uint8_t* W;
    const void* W_scales;
    bf16* C;
    int M;
    int N;
    int K;
    int grid_n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kBM = 64;
        constexpr int kBNTotal = 128;
        constexpr int kBNOut = FusedSwiglu ? 64 : 128;
        constexpr int kBK = 64;
        constexpr int kABuf = kBM * kBK;               // 4096 B (2 ksteps x 2048 B)
        constexpr int kBBuf = kBNTotal * (kBK / 2);    // 4096 B (2 ksteps x 16 tiles x 128 B)
        constexpr int kSBuf = kBNTotal * 4;            // 512 B  (128 floats)
        constexpr int kStage = kABuf + kBBuf + kSBuf;  // 8704 B
        constexpr int kSlm = 2 * kStage;               // 17408 B
        esimd::slm_init<kSlm>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int bm = gid / grid_n;
        const int bn = gid % grid_n;

        const int tid_m = tid >> 3;    // 0..3 (16 rows each = 2 dpasw M-tiles)
        const int tid_n = tid & 7;     // 0..7 (16 cols GEMM, or 8 gate + 8 up SwiGLU)
        const int lane_half = tid & 1; // 0..1

        const int row_local = tid * 2;
        const int a_blk = row_local >> 3;              // 0..7 (8-row M-tile)
        const int a_in_blk = row_local & 7;            // 0,2,4,6
        const int a_half = a_in_blk >> 2;              // 0 or 1 (4-row half)
        const int a_off_in_half = (a_in_blk & 3) * 32; // 0 or 64 B
        const int a_slm_store_off = a_blk * 256 + a_half * 128 + a_off_in_half;
        const int a_read_off0 = (tid_m * 2 + 0) * 256 + lane_half * 128;
        const int a_read_off1 = (tid_m * 2 + 1) * 256 + lane_half * 128;

        const int b_tile = FusedSwiglu
            ? (((tid & 15) >> 1) * 2 + (tid >> 4))
            : (tid >> 1);
        const int b_half = tid & 1;
        const int b_slm_base = kABuf + b_tile * 128 + b_half * 16;
        const int b_read_off_base = kABuf + (tid_n * 2) * 128;
        const int s_slm_store_off = kABuf + kBBuf + b_tile * 32 + b_half * 16;
        const int s_read_off = kABuf + kBBuf + tid_n * 64;

        const size_t k_stride = static_cast<size_t>(K);
        const size_t half_k = static_cast<size_t>(K >> 1);
        const size_t num_groups = static_cast<size_t>(K >> 6);
        const int nk = K >> 6;

        constexpr int kAAlign = Guarded ? 4 : 64;
        constexpr int kWAlign = Guarded ? 4 : 32;
        constexpr esimd::properties props_a{
            esimd::alignment<kAAlign>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w{
            esimd::alignment<kWAlign>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<int8_t, 64> a_reg[2];
        esimd_simd<uint32_t, 8> w_reg[4];
        using ScaleCacheT = std::conditional_t<ScaleBf16, uint16_t, float>;
        esimd_simd<ScaleCacheT, 4> s_cache[4];

        const int a_row_base = bm * kBM + row_local;
        const int w_row_base = FusedSwiglu
            ? ((tid >> 4) * N + bn * kBNOut + (tid & 15) * 4)
            : (bn * kBNOut + tid * 4);
        const int8_t* a_base_ptr = A + static_cast<size_t>(a_row_base) * k_stride;
        const uint8_t* w_base_ptr = W + static_cast<size_t>(w_row_base) * half_k;
        const size_t s_base_off = static_cast<size_t>(w_row_base) * num_groups;

        auto clamp_m = [&](int r) SYCL_ESIMD_FUNCTION { return (r < M) ? r : (M - 1); };
        auto clamp_n = [&](int c) SYCL_ESIMD_FUNCTION { return (c < N) ? c : (N - 1); };

        auto load_stage = [&](int kt) SYCL_ESIMD_FUNCTION {
            const size_t k_off = static_cast<size_t>(kt) << 6;
            const size_t w_off = static_cast<size_t>(kt) << 5;
            if constexpr (!Guarded) {
                a_reg[0] = esimd::block_load<int8_t, 64>(a_base_ptr + k_off, props_a);
                a_reg[1] = esimd::block_load<int8_t, 64>(a_base_ptr + k_stride + k_off, props_a);
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    w_reg[c] = esimd::block_load<uint32_t, 8>(
                        reinterpret_cast<const uint32_t*>(w_base_ptr + static_cast<size_t>(c) * half_k + w_off), props_w);
                if ((kt & 3) == 0) {
                    if constexpr (ScaleBf16) {
                        const uint16_t* sp = reinterpret_cast<const uint16_t*>(W_scales) + s_base_off + kt;
#pragma unroll
                        for (int c = 0; c < 4; ++c)
                            s_cache[c] = esimd::block_load<uint16_t, 4>(sp + static_cast<size_t>(c) * num_groups);
                    } else {
                        const float* sp = reinterpret_cast<const float*>(W_scales) + s_base_off + kt;
#pragma unroll
                        for (int c = 0; c < 4; ++c)
                            s_cache[c] = esimd::block_load<float, 4>(sp + static_cast<size_t>(c) * num_groups);
                    }
                }
            } else {
                a_reg[0] = esimd::block_load<int8_t, 64>(A + static_cast<size_t>(clamp_m(a_row_base + 0)) * k_stride + k_off, props_a);
                a_reg[1] = esimd::block_load<int8_t, 64>(A + static_cast<size_t>(clamp_m(a_row_base + 1)) * k_stride + k_off, props_a);
                const int is_up = FusedSwiglu ? (tid >> 4) : 0;
                const int lc = FusedSwiglu ? ((tid & 15) * 4) : (tid * 4);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int wn = is_up * N + clamp_n(bn * kBNOut + lc + c);
                    w_reg[c] = esimd::block_load<uint32_t, 8>(
                        reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(wn) * half_k + w_off), props_w);
                }
                if ((kt & 3) == 0) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int wn = is_up * N + clamp_n(bn * kBNOut + lc + c);
                        auto vf = load_scale_vec4_safe<ScaleBf16>(W_scales, static_cast<size_t>(wn) * num_groups, kt, nk);
                        if constexpr (ScaleBf16) {
                            auto vu = vf.template bit_cast_view<uint32_t>().read() >> 16u;
                            s_cache[c] = esimd::convert<uint16_t>(vu);
                        } else {
                            s_cache[c] = vf;
                        }
                    }
                }
            }
        };

        auto store_stage = [&](int buf, int kt) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStage;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                esimd_simd<int8_t, 64> blk;
                const int off = ks * 32;
                blk.select<32, 1>(0)  = a_reg[0].select<32, 1>(off);
                blk.select<32, 1>(32) = a_reg[1].select<32, 1>(off);
                esimd::slm_block_store<int8_t, 64>(base + ks * 2048 + a_slm_store_off, blk);
            }
            if constexpr (!S4Ba) {
#pragma unroll
                for (int c = 0; c < 4; ++c) w_reg[c] = sym_to_s4ba_u32<8>(w_reg[c]);
            }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int u32_off = ks * 4;
                store_transposed_4x4_u32_to_slm(
                    base + ks * 2048 + b_slm_base,
                    w_reg[0].select<4, 1>(u32_off).read(),
                    w_reg[1].select<4, 1>(u32_off).read(),
                    w_reg[2].select<4, 1>(u32_off).read(),
                    w_reg[3].select<4, 1>(u32_off).read());
            }
            const int sl = kt & 3;
            if constexpr (ScaleBf16) {
                esimd_simd<uint32_t, 4> su;
                su[0] = static_cast<uint32_t>(s_cache[0][sl]) << 16u;
                su[1] = static_cast<uint32_t>(s_cache[1][sl]) << 16u;
                su[2] = static_cast<uint32_t>(s_cache[2][sl]) << 16u;
                su[3] = static_cast<uint32_t>(s_cache[3][sl]) << 16u;
                esimd::slm_block_store<float, 4>(base + s_slm_store_off, su.bit_cast_view<float>().read());
            } else {
                esimd_simd<float, 4> sv;
                sv[0] = s_cache[0][sl];
                sv[1] = s_cache[1][sl];
                sv[2] = s_cache[2][sl];
                sv[3] = s_cache[3][sl];
                esimd::slm_block_store<float, 4>(base + s_slm_store_off, sv);
            }
        };

        esimd_simd<float, 64> acc[2][2];
        acc[0][0] = 0.0f;
        acc[0][1] = 0.0f;
        acc[1][0] = 0.0f;
        acc[1][1] = 0.0f;

        auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
            const int base = cur * kStage;
            auto ws16 = esimd::slm_block_load<float, 16>(base + s_read_off);
            auto a0 = esimd::slm_block_load<int8_t, 128>(base + a_read_off0);
            auto a1 = esimd::slm_block_load<int8_t, 128>(base + a_read_off1);
            auto b01 = esimd::slm_block_load<uint32_t, 64>(base + b_read_off_base);
            auto b0 = b01.select<32, 1>(0).read();
            auto b1 = b01.select<32, 1>(32).read();

            esimd_simd<int32_t, 64> g00 = dpasw_s4s8_init(b0, a0);
            esimd_simd<int32_t, 64> g01 = dpasw_s4s8_init(b1, a0);
            esimd_simd<int32_t, 64> g10 = dpasw_s4s8_init(b0, a1);
            esimd_simd<int32_t, 64> g11 = dpasw_s4s8_init(b1, a1);

            a0 = esimd::slm_block_load<int8_t, 128>(base + 2048 + a_read_off0);
            a1 = esimd::slm_block_load<int8_t, 128>(base + 2048 + a_read_off1);
            b01 = esimd::slm_block_load<uint32_t, 64>(base + 2048 + b_read_off_base);
            b0 = b01.select<32, 1>(0).read();
            b1 = b01.select<32, 1>(32).read();

            g00 = dpasw_s4s8_acc(g00, b0, a0);
            g01 = dpasw_s4s8_acc(g01, b1, a0);
            g10 = dpasw_s4s8_acc(g10, b0, a1);
            g11 = dpasw_s4s8_acc(g11, b1, a1);

            esimd_simd<float, 16> s0, s1;
            s0.select<8, 1>(0) = ws16.select<8, 1>(0);
            s0.select<8, 1>(8) = ws16.select<8, 1>(0);
            s1.select<8, 1>(0) = ws16.select<8, 1>(8);
            s1.select<8, 1>(8) = ws16.select<8, 1>(8);
            scale_accum_f32(acc[0][0], g00, s0);
            scale_accum_f32(acc[0][1], g01, s1);
            scale_accum_f32(acc[1][0], g10, s0);
            scale_accum_f32(acc[1][1], g11, s1);
        };

        load_stage(0);
        store_stage(0, 0);
        // Hardware barrier integrates the SLM fence and beats fenced split_barrier on
        // single-pass DRAM-bound 64x128 (lm_head 2.416 -> 2.380 ms, 0/319488 diffs).
        esimd::barrier();
        if (nk > 1) load_stage(1);

        for (int kt = 0; kt < nk - 1; ++kt) {
            const int cur = kt & 1;
            compute_stage(cur);
            store_stage(cur ^ 1, kt + 1);
            esimd::barrier();
            if (kt + 2 < nk) load_stage(kt + 2);
        }
        compute_stage((nk - 1) & 1);

        const int my_row0 = bm * kBM + tid_m * 16;
        const int my_col0 = bn * kBNOut + tid_n * (FusedSwiglu ? 8 : 16);

        esimd_simd<float, 16> rscales(0.0f);
        if constexpr (!Guarded) {
            rscales = esimd::block_load<float, 16>(A_scales + my_row0, esimd::properties{esimd::alignment<4>});
        } else {
            if (my_row0 + 16 <= M) {
                rscales = esimd::block_load<float, 16>(A_scales + my_row0, esimd::properties{esimd::alignment<4>});
            } else {
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const int gr = my_row0 + r;
                    rscales[r] = (gr < M) ? A_scales[gr] : 0.0f;
                }
            }
        }

        if constexpr (FusedSwiglu) {
            constexpr esimd::properties props_st16{
                esimd::alignment<16>,
                esimd::cache_hint_L1<esimd::cache_hint::write_back>,
                esimd::cache_hint_L2<esimd::cache_hint::write_back>};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int row = my_row0 + h * 8 + m;
                    if constexpr (Guarded) {
                        if (row >= M) continue;
                    }
                    const float rs = rscales[h * 8 + m];
                    esimd_simd<float, 8> g = acc[h][0].select<8, 1>(m * 8).read() * rs;
                    esimd_simd<float, 8> u = acc[h][1].select<8, 1>(m * 8).read() * rs;
                    esimd_simd<float, 8> out_f = (g / (1.0f + esimd::exp(-g))) * u;
                    esimd_simd<bf16, 8> out_bf = esimd::convert<bf16>(out_f);
                    bf16* dst_p = C + static_cast<size_t>(row) * static_cast<size_t>(N) + my_col0;
                    if constexpr (!Guarded) {
                        esimd::block_store<bf16, 8>(dst_p, out_bf, props_st16);
                    } else if (my_col0 + 8 <= N && (reinterpret_cast<uintptr_t>(dst_p) & 3u) == 0u) {
                        esimd::block_store<bf16, 8>(dst_p, out_bf);
                    } else {
                        for (int c = 0; c < 8; ++c) {
                            if (my_col0 + c < N) dst_p[c] = out_bf[c];
                        }
                    }
                }
            }
        } else {
            constexpr esimd::properties props_st32{
                esimd::alignment<32>,
                esimd::cache_hint_L1<esimd::cache_hint::write_back>,
                esimd::cache_hint_L2<esimd::cache_hint::write_back>};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int row = my_row0 + h * 8 + m;
                    if constexpr (Guarded) {
                        if (row >= M) continue;
                    }
                    const float rs = rscales[h * 8 + m];
                    esimd_simd<float, 16> row_f;
                    row_f.select<8, 1>(0) = acc[h][0].select<8, 1>(m * 8).read() * rs;
                    row_f.select<8, 1>(8) = acc[h][1].select<8, 1>(m * 8).read() * rs;
                    esimd_simd<bf16, 16> out_bf = esimd::convert<bf16>(row_f);
                    bf16* dst_p = C + static_cast<size_t>(row) * static_cast<size_t>(N) + my_col0;
                    if constexpr (!Guarded) {
                        esimd::block_store<bf16, 16>(dst_p, out_bf, props_st32);
                    } else if (my_col0 + 16 <= N && (reinterpret_cast<uintptr_t>(dst_p) & 3u) == 0u) {
                        esimd::block_store<bf16, 16>(dst_p, out_bf);
                    } else {
                        for (int c = 0; c < 16; ++c) {
                            if (my_col0 + c < N) dst_p[c] = out_bf[c];
                        }
                    }
                }
            }
        }
    }
};

// =========================================================================
// 2b. Narrow-N (N <= 8192, K >= 6144) M=17..64 W4A8 64x128 Split-K Kernel
//     (GRF=128, WG=32, 0 spill) + WG=32 Coalesced FP16/FP32->BF16 Reduce.
//     Fills all 32 Xe-cores when N/128 <= 64 (e.g. down_proj gn=52 -> 208 WGs,
//     qkv gn=48 -> 96 WGs): FP16 partials with exact 1/64 prescale (range +/-4.19M)
//     halve L3/DRAM partial traffic (cos=0.9999996 vs FP32, -4.1%..-5.6%).
// =========================================================================
template <bool S4Ba, bool ScaleBf16, int SplitK, bool Fp16Part = false>
struct W4A8Gemm64x128SplitKKernel {
    using PartT = std::conditional_t<Fp16Part, sycl::half, float>;
    const int8_t* A;
    const uint8_t* W;
    const void* W_scales;
    PartT* Part; // [SplitK, M, N], 64B-aligned
    int M;
    int N;
    int K;
    int grid_n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kBN = 128;
        constexpr int kABuf = 4096;
        constexpr int kBBuf = 4096;
        constexpr int kSBuf = 512;
        constexpr int kStage = kABuf + kBBuf + kSBuf; // 8704 B
        esimd::slm_init<2 * kStage>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int sk = gid / grid_n;
        const int bn = gid % grid_n;

        const int tid_m = tid >> 3;
        const int tid_n = tid & 7;
        const int lane_half = tid & 1;

        const int row_local = tid * 2;
        const int a_slm_store_off = (row_local >> 3) * 256 + ((row_local & 7) >> 2) * 128 + (row_local & 3) * 32;
        const int a_read_off0 = (tid_m * 2 + 0) * 256 + lane_half * 128;
        const int a_read_off1 = (tid_m * 2 + 1) * 256 + lane_half * 128;

        const int b_tile = tid >> 1;
        const int b_half = tid & 1;
        const int b_slm_base = kABuf + b_tile * 128 + b_half * 16;
        const int b_read_off_base = kABuf + (tid_n * 2) * 128;
        const int s_slm_store_off = kABuf + kBBuf + b_tile * 32 + b_half * 16;
        const int s_read_off = kABuf + kBBuf + tid_n * 64;

        const size_t k_stride = static_cast<size_t>(K);
        const size_t half_k = static_cast<size_t>(K >> 1);
        const size_t num_groups = static_cast<size_t>(K >> 6);
        const int nk = K >> 6;
        // Round slice width to multiple of 4 so scale vector loads stay 4-aligned.
        const int nk_per = ((nk + SplitK - 1) / SplitK + 3) & ~3;
        const int kt0 = sk * nk_per;
        const int kt1 = (kt0 + nk_per < nk) ? (kt0 + nk_per) : nk;
        const int nsteps = kt1 - kt0;
        // Dispatch enforces K>=12288 (SK=4) / K>=6144 (SK=2) so every slice has nsteps > 0.
        if (nsteps <= 0) return;

        constexpr esimd::properties props_a{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        auto clamp_m = [&](int r) SYCL_ESIMD_FUNCTION { return (r < M) ? r : (M - 1); };
        const int w_row_base = bn * kBN + tid * 4;
        const uint8_t* w_base_ptr = W + static_cast<size_t>(w_row_base) * half_k;
        const size_t s_base_off = static_cast<size_t>(w_row_base) * num_groups;

        esimd_simd<int8_t, 64> a_reg[2];
        esimd_simd<uint32_t, 8> w_reg[4];
        using ScaleCacheT = std::conditional_t<ScaleBf16, uint16_t, float>;
        esimd_simd<ScaleCacheT, 4> s_cache[4];

        auto load_stage = [&](int step) SYCL_ESIMD_FUNCTION {
            const int kt = kt0 + step;
            const size_t k_off = static_cast<size_t>(kt) << 6;
            const size_t w_off = static_cast<size_t>(kt) << 5;
            a_reg[0] = esimd::block_load<int8_t, 64>(A + static_cast<size_t>(clamp_m(row_local + 0)) * k_stride + k_off, props_a);
            a_reg[1] = esimd::block_load<int8_t, 64>(A + static_cast<size_t>(clamp_m(row_local + 1)) * k_stride + k_off, props_a);
#pragma unroll
            for (int c = 0; c < 4; ++c)
                w_reg[c] = esimd::block_load<uint32_t, 8>(
                    reinterpret_cast<const uint32_t*>(w_base_ptr + static_cast<size_t>(c) * half_k + w_off), props_w);
            if ((step & 3) == 0) {
                if constexpr (ScaleBf16) {
                    const uint16_t* sp = reinterpret_cast<const uint16_t*>(W_scales) + s_base_off + kt;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (kt + 4 <= nk) {
                            s_cache[c] = esimd::block_load<uint16_t, 4>(sp + static_cast<size_t>(c) * num_groups);
                        } else {
                            auto vf = load_scale_vec4_safe<true>(W_scales, s_base_off + static_cast<size_t>(c) * num_groups, kt, nk);
                            s_cache[c] = esimd::convert<uint16_t>(vf.template bit_cast_view<uint32_t>().read() >> 16u);
                        }
                    }
                } else {
                    const float* sp = reinterpret_cast<const float*>(W_scales) + s_base_off + kt;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (kt + 4 <= nk) {
                            s_cache[c] = esimd::block_load<float, 4>(sp + static_cast<size_t>(c) * num_groups);
                        } else {
                            s_cache[c] = load_scale_vec4_safe<false>(W_scales, s_base_off + static_cast<size_t>(c) * num_groups, kt, nk);
                        }
                    }
                }
            }
        };

        auto store_stage = [&](int buf, int step) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStage;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                esimd_simd<int8_t, 64> blk;
                const int off = ks * 32;
                blk.select<32, 1>(0)  = a_reg[0].select<32, 1>(off);
                blk.select<32, 1>(32) = a_reg[1].select<32, 1>(off);
                esimd::slm_block_store<int8_t, 64>(base + ks * 2048 + a_slm_store_off, blk);
            }
            if constexpr (!S4Ba) {
#pragma unroll
                for (int c = 0; c < 4; ++c) w_reg[c] = sym_to_s4ba_u32<8>(w_reg[c]);
            }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int u32_off = ks * 4;
                store_transposed_4x4_u32_to_slm(
                    base + ks * 2048 + b_slm_base,
                    w_reg[0].select<4, 1>(u32_off).read(),
                    w_reg[1].select<4, 1>(u32_off).read(),
                    w_reg[2].select<4, 1>(u32_off).read(),
                    w_reg[3].select<4, 1>(u32_off).read());
            }
            const int sl = step & 3;
            if constexpr (ScaleBf16) {
                esimd_simd<uint32_t, 4> su;
                su[0] = static_cast<uint32_t>(s_cache[0][sl]) << 16u;
                su[1] = static_cast<uint32_t>(s_cache[1][sl]) << 16u;
                su[2] = static_cast<uint32_t>(s_cache[2][sl]) << 16u;
                su[3] = static_cast<uint32_t>(s_cache[3][sl]) << 16u;
                esimd::slm_block_store<float, 4>(base + s_slm_store_off, su.bit_cast_view<float>().read());
            } else {
                esimd_simd<float, 4> sv;
                sv[0] = s_cache[0][sl];
                sv[1] = s_cache[1][sl];
                sv[2] = s_cache[2][sl];
                sv[3] = s_cache[3][sl];
                esimd::slm_block_store<float, 4>(base + s_slm_store_off, sv);
            }
        };

        esimd_simd<float, 64> acc[2][2];
        acc[0][0] = 0.0f; acc[0][1] = 0.0f;
        acc[1][0] = 0.0f; acc[1][1] = 0.0f;

        auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
            const int base = cur * kStage;
            auto ws16 = esimd::slm_block_load<float, 16>(base + s_read_off);
            auto a0 = esimd::slm_block_load<int8_t, 128>(base + a_read_off0);
            auto a1 = esimd::slm_block_load<int8_t, 128>(base + a_read_off1);
            auto b01 = esimd::slm_block_load<uint32_t, 64>(base + b_read_off_base);
            auto b0 = b01.select<32, 1>(0).read();
            auto b1 = b01.select<32, 1>(32).read();
            esimd_simd<int32_t, 64> g00 = dpasw_s4s8_init(b0, a0);
            esimd_simd<int32_t, 64> g01 = dpasw_s4s8_init(b1, a0);
            esimd_simd<int32_t, 64> g10 = dpasw_s4s8_init(b0, a1);
            esimd_simd<int32_t, 64> g11 = dpasw_s4s8_init(b1, a1);

            a0 = esimd::slm_block_load<int8_t, 128>(base + 2048 + a_read_off0);
            a1 = esimd::slm_block_load<int8_t, 128>(base + 2048 + a_read_off1);
            b01 = esimd::slm_block_load<uint32_t, 64>(base + 2048 + b_read_off_base);
            b0 = b01.select<32, 1>(0).read();
            b1 = b01.select<32, 1>(32).read();
            g00 = dpasw_s4s8_acc(g00, b0, a0);
            g01 = dpasw_s4s8_acc(g01, b1, a0);
            g10 = dpasw_s4s8_acc(g10, b0, a1);
            g11 = dpasw_s4s8_acc(g11, b1, a1);

            esimd_simd<float, 16> s0, s1;
            s0.select<8, 1>(0) = ws16.select<8, 1>(0);
            s0.select<8, 1>(8) = ws16.select<8, 1>(0);
            s1.select<8, 1>(0) = ws16.select<8, 1>(8);
            s1.select<8, 1>(8) = ws16.select<8, 1>(8);
            scale_accum_f32(acc[0][0], g00, s0);
            scale_accum_f32(acc[0][1], g01, s1);
            scale_accum_f32(acc[1][0], g10, s0);
            scale_accum_f32(acc[1][1], g11, s1);
        };

        load_stage(0);
        store_stage(0, 0);
        internal::esimd_split_barrier_signal();
        if (nsteps > 1) load_stage(1);
        internal::esimd_split_barrier_wait();
        for (int s = 0; s < nsteps - 1; ++s) {
            const int cur = s & 1;
            compute_stage(cur);
            store_stage(cur ^ 1, s + 1);
            internal::esimd_split_barrier_signal();
            if (s + 2 < nsteps) load_stage(s + 2);
            internal::esimd_split_barrier_wait();
        }
        compute_stage((nsteps - 1) & 1);

        const int my_row0 = tid_m * 16;
        const int my_col0 = bn * kBN + tid_n * 16;
        PartT* pbase = Part + static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N);
        constexpr esimd::properties props_st{
            esimd::alignment<Fp16Part ? 32 : 64>,
            esimd::cache_hint_L1<esimd::cache_hint::write_back>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int row = my_row0 + h * 8 + m;
                if (row >= M) continue;
                esimd_simd<float, 16> rf;
                rf.select<8, 1>(0) = acc[h][0].select<8, 1>(m * 8).read();
                rf.select<8, 1>(8) = acc[h][1].select<8, 1>(m * 8).read();
                if constexpr (Fp16Part) {
                    // Exact power-of-2 prescale (1/64) raises FP16 finite range to +/-4.19M.
                    esimd::block_store<sycl::half, 16>(
                        pbase + static_cast<size_t>(row) * static_cast<size_t>(N) + my_col0,
                        esimd::convert<sycl::half>(rf * 0.015625f), props_st);
                } else {
                    esimd::block_store<float, 16>(
                        pbase + static_cast<size_t>(row) * static_cast<size_t>(N) + my_col0,
                        rf, props_st);
                }
            }
        }
    }
};

template <int SplitK, bool Fp16Part = false>
struct W4A8SplitKReduceKernel {
    using PartT = std::conditional_t<Fp16Part, sycl::half, float>;
    const PartT* Part;
    const float* A_scales;
    bf16* C;
    int M;
    int N;
    int n_vec;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int idx = static_cast<int>(it.get_global_id(0));
        if (idx >= M * n_vec) return;
        const int row = idx / n_vec;
        const int v = idx % n_vec;
        const size_t off = static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(v) * 32;
        const size_t stride = static_cast<size_t>(M) * static_cast<size_t>(N);
        esimd_simd<float, 32> sum;
        if constexpr (Fp16Part) {
            sum = esimd::convert<float>(esimd::block_load<sycl::half, 32>(Part + off));
#pragma unroll
            for (int s = 1; s < SplitK; ++s) {
                sum += esimd::convert<float>(esimd::block_load<sycl::half, 32>(Part + static_cast<size_t>(s) * stride + off));
            }
            sum *= (A_scales[row] * 64.0f);
        } else {
            sum = esimd::block_load<float, 32>(Part + off);
#pragma unroll
            for (int s = 1; s < SplitK; ++s) {
                sum += esimd::block_load<float, 32>(Part + static_cast<size_t>(s) * stride + off);
            }
            sum *= A_scales[row];
        }
        esimd::block_store<bf16, 32>(C + off, esimd::convert<bf16>(sum));
    }
};
//    - Doubles WG count (104 WGs on M=32,N=1664; 208 WGs on M=64,N=1664) + 2x K-parallelism
//      with ZERO extra scratch buffer and single-launch L0 graph compatibility!
//    - Requires K >= 128 && (K % 128 == 0); boundary-guarded for arbitrary M >= 1 and N >= 1.
// =========================================================================
template <bool S4Ba, bool ScaleBf16, bool Guarded>
struct W4A8Gemm16x32KSplit2Kernel {
    const int8_t* A;
    const float* A_scales;
    const uint8_t* W;
    const void* W_scales;
    bf16* C;
    int M;
    int N;
    int K;
    int grid_n;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kHalfStage = 2176;          // A(1024) + B(1024) + S(128)
        constexpr int kStage = 2 * kHalfStage;    // 4352 B
        constexpr int kSlm = 2 * kStage;          // 8704 B (reused for 2048B K-half reduction)
        esimd::slm_init<kSlm>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id()); // 0..15
        const int bm = gid / grid_n;
        const int bn = gid % grid_n;

        const int kh = tid >> 3;        // 0 or 1 (K-half)
        const int lt = tid & 7;         // 0..7 within K-half
        const int tid_m = lt >> 2;      // 0..1 (8 rows each)
        const int tid_n = lt & 3;       // 0..3 (8 cols each)
        const int lane_half = lt & 1;   // 0..1

        const int half_off = kh * kHalfStage;
        const int a_slm_store0 = half_off + (lt * 2) * 32;
        const int a_read_off = half_off + tid_m * 256 + lane_half * 128;
        const int b_tile = lt >> 1;     // 0..3
        const int b_half = lt & 1;      // 0..1
        const int b_slm_base = half_off + 1024 + b_tile * 128 + b_half * 16;
        const int b_read_off = half_off + 1024 + tid_n * 128;
        const int s_slm_store = half_off + 2048 + lt * 16;
        const int s_read_off = half_off + 2048 + tid_n * 32;

        const size_t k_stride = static_cast<size_t>(K);
        const size_t half_k = static_cast<size_t>(K >> 1);
        const size_t num_groups = static_cast<size_t>(K >> 6);
        const int nk = K >> 6;
        const int half_nk = nk >> 1;
        const int kt_start = kh * half_nk;

        auto clamp_m = [&](int r) SYCL_ESIMD_FUNCTION { return (r < M) ? r : (M - 1); };
        auto clamp_n = [&](int c) SYCL_ESIMD_FUNCTION { return (c < N) ? c : (N - 1); };

        const int a_row_base = bm * 16 + lt * 2;
        const int w_col_base = bn * 32 + lt * 4;
        const int8_t* a_base_ptr = A + static_cast<size_t>(a_row_base) * k_stride;
        const uint8_t* w_base_ptr = W + static_cast<size_t>(w_col_base) * half_k;
        const size_t s_base_off = static_cast<size_t>(w_col_base) * num_groups;

        constexpr int kAAlign = Guarded ? 4 : 64;
        constexpr int kWAlign = Guarded ? 4 : 32;
        constexpr esimd::properties props_a{
            esimd::alignment<kAAlign>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w{
            esimd::alignment<kWAlign>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<int8_t, 64> a_r0, a_r1;
        esimd_simd<uint32_t, 8> w_reg[4];
        using ScaleCacheT = std::conditional_t<ScaleBf16, uint16_t, float>;
        esimd_simd<ScaleCacheT, 4> s_cache[4];

        auto load_stage = [&](int step) SYCL_ESIMD_FUNCTION {
            const int kt = kt_start + step;
            const size_t k_off = static_cast<size_t>(kt) << 6;
            const size_t w_off = static_cast<size_t>(kt) << 5;
            if constexpr (!Guarded) {
                a_r0 = esimd::block_load<int8_t, 64>(a_base_ptr + k_off, props_a);
                a_r1 = esimd::block_load<int8_t, 64>(a_base_ptr + k_stride + k_off, props_a);
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    w_reg[c] = esimd::block_load<uint32_t, 8>(
                        reinterpret_cast<const uint32_t*>(w_base_ptr + static_cast<size_t>(c) * half_k + w_off), props_w);
                if ((step & 3) == 0) {
                    if constexpr (ScaleBf16) {
                        const uint16_t* sp = reinterpret_cast<const uint16_t*>(W_scales) + s_base_off + kt;
#pragma unroll
                        for (int c = 0; c < 4; ++c)
                            s_cache[c] = esimd::block_load<uint16_t, 4>(sp + static_cast<size_t>(c) * num_groups);
                    } else {
                        const float* sp = reinterpret_cast<const float*>(W_scales) + s_base_off + kt;
#pragma unroll
                        for (int c = 0; c < 4; ++c)
                            s_cache[c] = esimd::block_load<float, 4>(sp + static_cast<size_t>(c) * num_groups);
                    }
                }
            } else {
                a_r0 = esimd::block_load<int8_t, 64>(A + static_cast<size_t>(clamp_m(a_row_base + 0)) * k_stride + k_off, props_a);
                a_r1 = esimd::block_load<int8_t, 64>(A + static_cast<size_t>(clamp_m(a_row_base + 1)) * k_stride + k_off, props_a);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int wn = clamp_n(w_col_base + c);
                    w_reg[c] = esimd::block_load<uint32_t, 8>(
                        reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(wn) * half_k + w_off), props_w);
                }
                if ((step & 3) == 0) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int wn = clamp_n(w_col_base + c);
                        auto vf = load_scale_vec4_safe<ScaleBf16>(W_scales, static_cast<size_t>(wn) * num_groups, kt, nk);
                        if constexpr (ScaleBf16) {
                            auto vu = vf.template bit_cast_view<uint32_t>().read() >> 16u;
                            s_cache[c] = esimd::convert<uint16_t>(vu);
                        } else {
                            s_cache[c] = vf;
                        }
                    }
                }
            }
        };

        auto store_stage = [&](int buf, int step) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStage;
            esimd_simd<int8_t, 64> k0, k1;
            k0.select<32, 1>(0)  = a_r0.select<32, 1>(0);
            k0.select<32, 1>(32) = a_r1.select<32, 1>(0);
            k1.select<32, 1>(0)  = a_r0.select<32, 1>(32);
            k1.select<32, 1>(32) = a_r1.select<32, 1>(32);
            esimd::slm_block_store<int8_t, 64>(base + a_slm_store0, k0);
            esimd::slm_block_store<int8_t, 64>(base + 512 + a_slm_store0, k1);

            if constexpr (!S4Ba) {
#pragma unroll
                for (int c = 0; c < 4; ++c) w_reg[c] = sym_to_s4ba_u32<8>(w_reg[c]);
            }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int u32_off = ks * 4;
                store_transposed_4x4_u32_to_slm(
                    base + ks * 512 + b_slm_base,
                    w_reg[0].select<4, 1>(u32_off).read(),
                    w_reg[1].select<4, 1>(u32_off).read(),
                    w_reg[2].select<4, 1>(u32_off).read(),
                    w_reg[3].select<4, 1>(u32_off).read());
            }
            const int sl = step & 3;
            if constexpr (ScaleBf16) {
                esimd_simd<uint32_t, 4> su;
                su[0] = static_cast<uint32_t>(s_cache[0][sl]) << 16u;
                su[1] = static_cast<uint32_t>(s_cache[1][sl]) << 16u;
                su[2] = static_cast<uint32_t>(s_cache[2][sl]) << 16u;
                su[3] = static_cast<uint32_t>(s_cache[3][sl]) << 16u;
                esimd::slm_block_store<float, 4>(base + s_slm_store, su.bit_cast_view<float>().read());
            } else {
                esimd_simd<float, 4> sv;
                sv[0] = s_cache[0][sl];
                sv[1] = s_cache[1][sl];
                sv[2] = s_cache[2][sl];
                sv[3] = s_cache[3][sl];
                esimd::slm_block_store<float, 4>(base + s_slm_store, sv);
            }
        };

        esimd_simd<float, 64> acc(0.0f);

        auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
            const int base = cur * kStage;
            auto a0 = esimd::slm_block_load<int8_t, 128>(base + a_read_off);
            auto a1 = esimd::slm_block_load<int8_t, 128>(base + 512 + a_read_off);
            auto b0 = esimd::slm_block_load<uint32_t, 32>(base + b_read_off);
            auto b1 = esimd::slm_block_load<uint32_t, 32>(base + 512 + b_read_off);
            auto wv = esimd::slm_block_load<float, 8>(base + s_read_off);
            auto g = dpasw_s4s8_init(b0, a0);
            g = dpasw_s4s8_acc(g, b1, a1);
            esimd_simd<float, 16> s16;
            s16.select<8, 1>(0) = wv;
            s16.select<8, 1>(8) = wv;
            scale_accum_f32(acc, g, s16);
        };

        load_stage(0);
        store_stage(0, 0);
        internal::esimd_split_barrier_signal();
        if (half_nk > 1) load_stage(1);
        internal::esimd_split_barrier_wait();

        for (int s = 0; s < half_nk - 1; ++s) {
            const int cur = s & 1;
            compute_stage(cur);
            store_stage(cur ^ 1, s + 1);
            internal::esimd_split_barrier_signal();
            if (s + 2 < half_nk) load_stage(s + 2);
            internal::esimd_split_barrier_wait();
        }
        compute_stage((half_nk - 1) & 1);

        esimd::barrier();
        if (kh == 1) {
            esimd::slm_block_store<float, 64>(lt * 256, acc);
        }
        esimd::barrier();
        if (kh == 0) {
            acc += esimd::slm_block_load<float, 64>(lt * 256);
            const int my_row0 = bm * 16 + tid_m * 8;
            const int my_col0 = bn * 32 + tid_n * 8;
            esimd_simd<float, 8> rscales(0.0f);
            if constexpr (!Guarded) {
                rscales = esimd::block_load<float, 8>(A_scales + my_row0, esimd::properties{esimd::alignment<4>});
            } else {
                if (my_row0 + 8 <= M) {
                    rscales = esimd::block_load<float, 8>(A_scales + my_row0, esimd::properties{esimd::alignment<4>});
                } else {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int gr = my_row0 + r;
                        rscales[r] = (gr < M) ? A_scales[gr] : 0.0f;
                    }
                }
            }
            constexpr esimd::properties props_st16{
                esimd::alignment<16>,
                esimd::cache_hint_L1<esimd::cache_hint::write_back>,
                esimd::cache_hint_L2<esimd::cache_hint::write_back>};
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int row = my_row0 + m;
                if constexpr (Guarded) {
                    if (row >= M) continue;
                }
                const float rs = rscales[m];
                esimd_simd<float, 8> out_f = acc.select<8, 1>(m * 8).read() * rs;
                esimd_simd<bf16, 8> out_bf = esimd::convert<bf16>(out_f);
                bf16* dst_p = C + static_cast<size_t>(row) * static_cast<size_t>(N) + my_col0;
                if constexpr (!Guarded) {
                    esimd::block_store<bf16, 8>(dst_p, out_bf, props_st16);
                } else if (my_col0 + 8 <= N && (reinterpret_cast<uintptr_t>(dst_p) & 15u) == 0u) {
                    esimd::block_store<bf16, 8>(dst_p, out_bf, props_st16);
                } else if (my_col0 + 8 <= N && (reinterpret_cast<uintptr_t>(dst_p) & 3u) == 0u) {
                    esimd::block_store<bf16, 8>(dst_p, out_bf);
                } else {
                    for (int c = 0; c < 8; ++c) {
                        if (my_col0 + c < N) dst_p[c] = out_bf[c];
                    }
                }
            }
        }
    }
};

// =========================================================================
// 4. Low-M W4A8 16x64 Kernel (GRF=128, WG=16, 0 spill)
//    - Handles Low-M SwiGLU (M <= 80) and Low-M GEMM when nk is odd (K % 128 != 0).
// =========================================================================
template <bool S4Ba, bool ScaleBf16, bool FusedSwiglu>
struct W4A8Gemm16x64Kernel {
    const int8_t* A;
    const float* A_scales;
    const uint8_t* W;
    const void* W_scales;
    bf16* C;
    int M;
    int N;
    int K;
    int grid_n;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kBM = 16;
        constexpr int kBN = 64;
        constexpr int kBK = 64;
        constexpr int kABuf = kBM * kBK;
        constexpr int kBBufOne = kBN * (kBK / 2);
        constexpr int kBBuf = FusedSwiglu ? (2 * kBBufOne) : kBBufOne;
        constexpr int kSBufOne = kBN * 4;
        constexpr int kSBuf = FusedSwiglu ? (2 * kSBufOne) : kSBufOne;
        constexpr int kStage = kABuf + kBBuf + kSBuf;
        constexpr int kSlm = 2 * kStage;
        esimd::slm_init<kSlm>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int bm = gid / grid_n;
        const int bn = gid % grid_n;

        const int tid_m = tid >> 3;
        const int tid_n = tid & 7;
        const int lane_half = tid & 1;

        const int a_slm_store_off = tid * 32;
        const int a_read_off = tid_m * 256 + lane_half * 128;

        const int b_tile = tid >> 1;
        const int b_half = tid & 1;
        const int b_slm_base = kABuf + b_tile * 128 + b_half * 16;
        const int b_read_off = kABuf + tid_n * 128;
        const int s_slm_store_off = kABuf + kBBuf + tid * 16;
        const int s_read_off = kABuf + kBBuf + tid_n * 32;

        const size_t k_stride = static_cast<size_t>(K);
        const size_t half_k = static_cast<size_t>(K >> 1);
        const size_t num_groups = static_cast<size_t>(K >> 6);
        const int nk = K >> 6;

        auto clamp_m = [&](int r) SYCL_ESIMD_FUNCTION { return (r < M) ? r : (M - 1); };
        auto clamp_n = [&](int c) SYCL_ESIMD_FUNCTION { return (c < N) ? c : (N - 1); };

        const int8_t* a_ptr = A + static_cast<size_t>(clamp_m(bm * kBM + tid)) * k_stride;

        const int w_col_base = bn * kBN + tid * 4;
        const int wn0 = clamp_n(w_col_base + 0);
        const int wn1 = clamp_n(w_col_base + 1);
        const int wn2 = clamp_n(w_col_base + 2);
        const int wn3 = clamp_n(w_col_base + 3);

        const uint8_t* w0_ptr0 = W + static_cast<size_t>(wn0) * half_k;
        const uint8_t* w0_ptr1 = W + static_cast<size_t>(wn1) * half_k;
        const uint8_t* w0_ptr2 = W + static_cast<size_t>(wn2) * half_k;
        const uint8_t* w0_ptr3 = W + static_cast<size_t>(wn3) * half_k;

        const size_t s0_row0 = static_cast<size_t>(wn0) * num_groups;
        const size_t s0_row1 = static_cast<size_t>(wn1) * num_groups;
        const size_t s0_row2 = static_cast<size_t>(wn2) * num_groups;
        const size_t s0_row3 = static_cast<size_t>(wn3) * num_groups;

        const size_t up_w_stride = static_cast<size_t>(N) * half_k;
        const size_t up_s_stride = static_cast<size_t>(N) * num_groups;

        constexpr esimd::properties props_a{
            esimd::alignment<4>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w{
            esimd::alignment<4>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<int8_t, 64> a_reg;
        esimd_simd<uint32_t, 8> w_reg[4];
        esimd_simd<float, 4> s_cache[4];
        esimd_simd<uint32_t, 8> wu_reg[4];
        esimd_simd<float, 4> su_cache[4];

        auto load_stage = [&](int kt) SYCL_ESIMD_FUNCTION {
            const size_t k_off = static_cast<size_t>(kt) << 6;
            const size_t w_off = static_cast<size_t>(kt) << 5;
            a_reg = esimd::block_load<int8_t, 64>(a_ptr + k_off, props_a);
            w_reg[0] = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w0_ptr0 + w_off), props_w);
            w_reg[1] = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w0_ptr1 + w_off), props_w);
            w_reg[2] = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w0_ptr2 + w_off), props_w);
            w_reg[3] = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w0_ptr3 + w_off), props_w);
            if constexpr (FusedSwiglu) {
                wu_reg[0] = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w0_ptr0 + up_w_stride + w_off), props_w);
                wu_reg[1] = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w0_ptr1 + up_w_stride + w_off), props_w);
                wu_reg[2] = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w0_ptr2 + up_w_stride + w_off), props_w);
                wu_reg[3] = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w0_ptr3 + up_w_stride + w_off), props_w);
            }
            if ((kt & 3) == 0) {
                s_cache[0] = load_scale_vec4_safe<ScaleBf16>(W_scales, s0_row0, kt, nk);
                s_cache[1] = load_scale_vec4_safe<ScaleBf16>(W_scales, s0_row1, kt, nk);
                s_cache[2] = load_scale_vec4_safe<ScaleBf16>(W_scales, s0_row2, kt, nk);
                s_cache[3] = load_scale_vec4_safe<ScaleBf16>(W_scales, s0_row3, kt, nk);
                if constexpr (FusedSwiglu) {
                    su_cache[0] = load_scale_vec4_safe<ScaleBf16>(W_scales, s0_row0 + up_s_stride, kt, nk);
                    su_cache[1] = load_scale_vec4_safe<ScaleBf16>(W_scales, s0_row1 + up_s_stride, kt, nk);
                    su_cache[2] = load_scale_vec4_safe<ScaleBf16>(W_scales, s0_row2 + up_s_stride, kt, nk);
                    su_cache[3] = load_scale_vec4_safe<ScaleBf16>(W_scales, s0_row3 + up_s_stride, kt, nk);
                }
            }
        };

        auto store_stage = [&](int buf, int kt) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStage;
            esimd::slm_block_store<int8_t, 32>(base + a_slm_store_off, a_reg.select<32, 1>(0).read());
            esimd::slm_block_store<int8_t, 32>(base + 512 + a_slm_store_off, a_reg.select<32, 1>(32).read());

            if constexpr (!S4Ba) {
#pragma unroll
                for (int c = 0; c < 4; ++c) w_reg[c] = sym_to_s4ba_u32<8>(w_reg[c]);
            }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int u32_off = ks * 4;
                store_transposed_4x4_u32_to_slm(
                    base + ks * 1024 + b_slm_base,
                    w_reg[0].select<4, 1>(u32_off).read(),
                    w_reg[1].select<4, 1>(u32_off).read(),
                    w_reg[2].select<4, 1>(u32_off).read(),
                    w_reg[3].select<4, 1>(u32_off).read());
            }
            const int s_lane = kt & 3;
            esimd_simd<float, 4> sv;
            sv[0] = s_cache[0][s_lane];
            sv[1] = s_cache[1][s_lane];
            sv[2] = s_cache[2][s_lane];
            sv[3] = s_cache[3][s_lane];
            esimd::slm_block_store<float, 4>(base + s_slm_store_off, sv);

            if constexpr (FusedSwiglu) {
                if constexpr (!S4Ba) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) wu_reg[c] = sym_to_s4ba_u32<8>(wu_reg[c]);
                }
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int u32_off = ks * 4;
                    store_transposed_4x4_u32_to_slm(
                        base + kBBufOne + ks * 1024 + b_slm_base,
                        wu_reg[0].select<4, 1>(u32_off).read(),
                        wu_reg[1].select<4, 1>(u32_off).read(),
                        wu_reg[2].select<4, 1>(u32_off).read(),
                        wu_reg[3].select<4, 1>(u32_off).read());
                }
                esimd_simd<float, 4> svu;
                svu[0] = su_cache[0][s_lane];
                svu[1] = su_cache[1][s_lane];
                svu[2] = su_cache[2][s_lane];
                svu[3] = su_cache[3][s_lane];
                esimd::slm_block_store<float, 4>(base + s_slm_store_off + kSBufOne, svu);
            }
        };

        esimd_simd<float, 64> acc0(0.0f);
        esimd_simd<float, 64> acc1(0.0f);

        auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
            const int base = cur * kStage;
            auto a0 = esimd::slm_block_load<int8_t, 128>(base + a_read_off);
            auto a1 = esimd::slm_block_load<int8_t, 128>(base + 512 + a_read_off);
            auto b0_0 = esimd::slm_block_load<uint32_t, 32>(base + b_read_off);
            auto b0_1 = esimd::slm_block_load<uint32_t, 32>(base + 1024 + b_read_off);
            auto wv0 = esimd::slm_block_load<float, 8>(base + s_read_off);

            auto g0 = dpasw_s4s8_init(b0_0, a0);
            g0 = dpasw_s4s8_acc(g0, b0_1, a1);
            esimd_simd<float, 16> s0;
            s0.select<8, 1>(0) = wv0;
            s0.select<8, 1>(8) = wv0;
            scale_accum_f32(acc0, g0, s0);

            if constexpr (FusedSwiglu) {
                auto b1_0 = esimd::slm_block_load<uint32_t, 32>(base + kBBufOne + b_read_off);
                auto b1_1 = esimd::slm_block_load<uint32_t, 32>(base + kBBufOne + 1024 + b_read_off);
                auto wv1 = esimd::slm_block_load<float, 8>(base + s_read_off + kSBufOne);
                auto g1 = dpasw_s4s8_init(b1_0, a0);
                g1 = dpasw_s4s8_acc(g1, b1_1, a1);
                esimd_simd<float, 16> s1;
                s1.select<8, 1>(0) = wv1;
                s1.select<8, 1>(8) = wv1;
                scale_accum_f32(acc1, g1, s1);
            }
        };

        load_stage(0);
        store_stage(0, 0);
        internal::esimd_split_barrier_signal();
        if (nk > 1) load_stage(1);
        internal::esimd_split_barrier_wait();

        for (int kt = 0; kt < nk - 1; ++kt) {
            const int cur = kt & 1;
            compute_stage(cur);
            store_stage(cur ^ 1, kt + 1);
            internal::esimd_split_barrier_signal();
            if (kt + 2 < nk) load_stage(kt + 2);
            internal::esimd_split_barrier_wait();
        }
        compute_stage((nk - 1) & 1);

        const int my_row0 = bm * kBM + tid_m * 8;
        const int my_col0 = bn * kBN + tid_n * 8;
        esimd_simd<float, 8> rscales(0.0f);
        if (my_row0 + 8 <= M) {
            rscales = esimd::block_load<float, 8>(A_scales + my_row0, esimd::properties{esimd::alignment<4>});
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gr = my_row0 + r;
                rscales[r] = (gr < M) ? A_scales[gr] : 0.0f;
            }
        }

        constexpr esimd::properties props_st16{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::write_back>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};

#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int row = my_row0 + m;
            if (row >= M) continue;
            const float rs = rscales[m];
            esimd_simd<float, 8> out_f;
            if constexpr (FusedSwiglu) {
                esimd_simd<float, 8> g = acc0.select<8, 1>(m * 8).read() * rs;
                esimd_simd<float, 8> u = acc1.select<8, 1>(m * 8).read() * rs;
                out_f = (g / (1.0f + esimd::exp(-g))) * u;
            } else {
                out_f = acc0.select<8, 1>(m * 8).read() * rs;
            }
            esimd_simd<bf16, 8> out_bf = esimd::convert<bf16>(out_f);
            bf16* dst_p = C + static_cast<size_t>(row) * static_cast<size_t>(N) + my_col0;
            if (my_col0 + 8 <= N && (reinterpret_cast<uintptr_t>(dst_p) & 15u) == 0u) {
                esimd::block_store<bf16, 8>(dst_p, out_bf, props_st16);
            } else if (my_col0 + 8 <= N && (reinterpret_cast<uintptr_t>(dst_p) & 3u) == 0u) {
                esimd::block_store<bf16, 8>(dst_p, out_bf);
            } else {
                for (int c = 0; c < 8; ++c) {
                    if (my_col0 + c < N) dst_p[c] = out_bf[c];
                }
            }
        }
    }
};

// =========================================================================
// Unified Validation & Dispatch Helpers (Eager SYCL + L0 Command List)
// =========================================================================

inline int choose_w4a8_swizzle(int grid_m, int grid_n) noexcept {
    if (grid_m * grid_n <= 64) return 1;
    if ((grid_m % 4 == 0) && grid_n >= 4) return 4;
    if ((grid_m % 2 == 0) && grid_n >= 4) return 2;
    return 1;
}

std::string dispatch_quantize_bf16_to_s8(
    Context& ctx,
    ze_command_list_handle_t cmd_list,
    const TensorView& src_bf16,
    const TensorView& dst_s8,
    const TensorView& row_scales_f32) {
    if (src_bf16.dtype != DType::BF16 || dst_s8.dtype != DType::I8 ||
        row_scales_f32.dtype != DType::F32) {
        throw AurexException(
            "quantize_bf16_to_s8_per_row: requires src=BF16, dst=I8, row_scales=F32");
    }
    if (src_bf16.ndim < 1 || src_bf16.ndim > 4 || dst_s8.ndim < 1 || dst_s8.ndim > 4 ||
        row_scales_f32.ndim < 1 || row_scales_f32.ndim > 4) {
        throw AurexException("quantize_bf16_to_s8_per_row: rank must be in [1, 4]");
    }
    const int64_t K64 = src_bf16.shape[src_bf16.ndim - 1];
    if (K64 <= 0 || (K64 % 8) != 0) {
        throw AurexException("quantize_bf16_to_s8_per_row: K must be > 0 and a multiple of 8");
    }
    const int64_t total = src_bf16.numel();
    if (total == 0) return "noop";
    if (!src_bf16.valid() || !dst_s8.valid() || !row_scales_f32.valid()) {
        throw AurexException("quantize_bf16_to_s8_per_row: invalid tensor view or null pointer");
    }
    if (dst_s8.numel() != total || dst_s8.shape[dst_s8.ndim - 1] != K64) {
        throw AurexException("quantize_bf16_to_s8_per_row: dst shape mismatch with src");
    }
    const int64_t M64 = total / K64;
    if (row_scales_f32.numel() != M64) {
        throw AurexException("quantize_bf16_to_s8_per_row: row_scales numel must equal M");
    }

    const int M = static_cast<int>(M64);
    const int K = static_cast<int>(K64);
    const auto* src_ptr = static_cast<const uint16_t*>(src_bf16.data);
    auto* dst_ptr = static_cast<int8_t*>(dst_s8.data);
    auto* scale_ptr = static_cast<float*>(row_scales_f32.data);

    const bool aligned64 =
        ((reinterpret_cast<uintptr_t>(src_ptr) & 63u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_ptr) & 63u) == 0u);
    const bool fast_k = aligned64 && ((K & 63) == 0) && (K <= 32768);

    if (fast_k) {
        if (K <= 4096) {
            using KT = QuantBf16ToS8GrfCachedKernel<16, 4>;
            if (!cmd_list) {
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(M) * 16), sycl::range<1>(16)),
                    KT{src_ptr, dst_ptr, scale_ptr, K});
                return "quant_bf16_to_s8_wg16_c4";
            }
            return internal::launch_l0_1d<KT>(
                ctx, cmd_list, "quant_bf16_to_s8_wg16_c4", 16, static_cast<uint32_t>(M),
                src_ptr, dst_ptr, scale_ptr, K);
        }
        if (K <= 8192) {
            using KT = QuantBf16ToS8GrfCachedKernel<16, 8>;
            if (!cmd_list) {
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(M) * 16), sycl::range<1>(16)),
                    KT{src_ptr, dst_ptr, scale_ptr, K});
                return "quant_bf16_to_s8_wg16_c8";
            }
            return internal::launch_l0_1d<KT>(
                ctx, cmd_list, "quant_bf16_to_s8_wg16_c8", 16, static_cast<uint32_t>(M),
                src_ptr, dst_ptr, scale_ptr, K);
        }
        if (K <= 16384) {
            using KT = QuantBf16ToS8GrfCachedKernel<32, 8>;
            if (!cmd_list) {
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(M) * 32), sycl::range<1>(32)),
                    KT{src_ptr, dst_ptr, scale_ptr, K});
                return "quant_bf16_to_s8_wg32_c8";
            }
            return internal::launch_l0_1d<KT>(
                ctx, cmd_list, "quant_bf16_to_s8_wg32_c8", 32, static_cast<uint32_t>(M),
                src_ptr, dst_ptr, scale_ptr, K);
        }
        {
            // WG=64, MaxC=8 halves per-thread GRF pressure vs WG=32/MaxC=16
            // (M=48, K=19968: 0.0370 -> 0.0244 ms = 1.52x, M=1024: 399 GB/s).
            using KT = QuantBf16ToS8GrfCachedKernel<64, 8>;
            if (!cmd_list) {
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(M) * 64), sycl::range<1>(64)),
                    KT{src_ptr, dst_ptr, scale_ptr, K});
                return "quant_bf16_to_s8_wg64_c8";
            }
            return internal::launch_l0_1d<KT>(
                ctx, cmd_list, "quant_bf16_to_s8_wg64_c8", 64, static_cast<uint32_t>(M),
                src_ptr, dst_ptr, scale_ptr, K);
        }
    }
    {
        using KT = QuantBf16ToS8GenericKernel;
        if (!cmd_list) {
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(M) * 16), sycl::range<1>(16)),
                KT{src_ptr, dst_ptr, scale_ptr, K});
            return "quant_bf16_to_s8_generic";
        }
        return internal::launch_l0_1d<KT>(
            ctx, cmd_list, "quant_bf16_to_s8_generic", 16, static_cast<uint32_t>(M),
            src_ptr, dst_ptr, scale_ptr, K);
    }
}

template <bool S4Ba, bool ScaleBf16, bool Guarded>
std::string launch_w4a8_16x32_ks2(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const int8_t* a_ptr, const float* as_ptr,
    const uint8_t* w_ptr, const void* ws_ptr, bf16* c_ptr,
    int M, int N, int K) {
    using KernelT = W4A8Gemm16x32KSplit2Kernel<S4Ba, ScaleBf16, Guarded>;
    const int grid_m = (M + 15) / 16;
    const int grid_n = (N + 31) / 32;
    const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
    std::string key = "w4a8_gemm_16x32_ks2_";
    key += S4Ba ? "s4ba_" : "sym_";
    key += ScaleBf16 ? "bf16" : "f32";
    if constexpr (Guarded) key += "_g";
    if (cmd_list == nullptr) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 16), sycl::range<1>(16)),
            KernelT{a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K, grid_n});
        return key;
    }
    return internal::launch_l0_1d<KernelT>(
        ctx, cmd_list, key, 16, wgs,
        a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K, grid_n);
}

template <bool S4Ba, bool ScaleBf16, bool FusedSwiglu>
std::string launch_w4a8_16x64(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const int8_t* a_ptr, const float* as_ptr,
    const uint8_t* w_ptr, const void* ws_ptr, bf16* c_ptr,
    int M, int N, int K) {
    using KernelT = W4A8Gemm16x64Kernel<S4Ba, ScaleBf16, FusedSwiglu>;
    const int grid_m = (M + 15) / 16;
    const int grid_n = (N + 63) / 64;
    const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
    std::string key = FusedSwiglu ? "w4a8_swiglu_16x64_" : "w4a8_gemm_16x64_";
    key += S4Ba ? "s4ba_" : "sym_";
    key += ScaleBf16 ? "bf16" : "f32";
    if (cmd_list == nullptr) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 16), sycl::range<1>(16)),
            KernelT{a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K, grid_n});
        return key;
    }
    return internal::launch_l0_1d<KernelT>(
        ctx, cmd_list, key, 16, wgs,
        a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K, grid_n);
}

template <bool S4Ba, bool ScaleBf16, int SplitK, bool Fp16Part>
std::string launch_w4a8_64x128_splitk_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const int8_t* a_ptr, const float* as_ptr,
    const uint8_t* w_ptr, const void* ws_ptr, bf16* c_ptr,
    int M, int N, int K) {
    using GemmT = W4A8Gemm64x128SplitKKernel<S4Ba, ScaleBf16, SplitK, Fp16Part>;
    using RedT = W4A8SplitKReduceKernel<SplitK, Fp16Part>;
    using PartT = std::conditional_t<Fp16Part, sycl::half, float>;
    const size_t part_bytes = static_cast<size_t>(SplitK) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(PartT);
    PartT* part_ptr = static_cast<PartT*>(ctx.scratch_buffer(part_bytes));
    if ((reinterpret_cast<uintptr_t>(part_ptr) & 63u) != 0u) {
        throw AurexException("launch_w4a8_64x128_splitk: scratch_buffer must be 64-byte aligned");
    }
    const int grid_n = N / 128;
    const uint32_t gemm_wgs = static_cast<uint32_t>(grid_n * SplitK);
    const int n_vec = N / 32;
    const uint32_t red_wgs = static_cast<uint32_t>((static_cast<size_t>(M) * static_cast<size_t>(n_vec) + 31u) / 32u);
    std::string key = "w4a8_gemm_64x128_sk" + std::to_string(SplitK) + (Fp16Part ? "_fp16_" : "_");
    key += S4Ba ? "s4ba_" : "sym_";
    key += ScaleBf16 ? "bf16" : "f32";
    const std::string red_key = std::string("w4a8_sk") + std::to_string(SplitK) + (Fp16Part ? "_fp16_reduce" : "_reduce");
    if (cmd_list == nullptr) {
        auto& q = ctx.sycl_queue();
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(gemm_wgs) * 32), sycl::range<1>(32)),
            GemmT{a_ptr, w_ptr, ws_ptr, part_ptr, M, N, K, grid_n});
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(red_wgs) * 32), sycl::range<1>(32)),
            RedT{part_ptr, as_ptr, c_ptr, M, N, n_vec});
        return key;
    }
    (void)internal::launch_l0_1d<GemmT>(
        ctx, cmd_list, key, 32, gemm_wgs,
        a_ptr, w_ptr, ws_ptr, part_ptr, M, N, K, grid_n);
    if (zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
        throw AurexException("launch_w4a8_64x128_splitk: zeCommandListAppendBarrier failed");
    }
    return internal::launch_l0_1d<RedT>(
        ctx, cmd_list, red_key, 32, red_wgs,
        part_ptr, as_ptr, c_ptr, M, N, n_vec);
}

template <bool S4Ba, bool ScaleBf16, int SplitK>
std::string launch_w4a8_64x128_splitk(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const int8_t* a_ptr, const float* as_ptr,
    const uint8_t* w_ptr, const void* ws_ptr, bf16* c_ptr,
    int M, int N, int K) {
    static const bool s_fp16_part = []() -> bool {
        const char* v = std::getenv("AUREX_W4A8_SPLITK_FP16");
        if (!v || !*v) return true;
        return (*v != '0' && *v != 'f' && *v != 'F' && *v != 'n' && *v != 'N');
    }();
    return s_fp16_part
        ? launch_w4a8_64x128_splitk_impl<S4Ba, ScaleBf16, SplitK, true>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
        : launch_w4a8_64x128_splitk_impl<S4Ba, ScaleBf16, SplitK, false>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
}

template <bool S4Ba, bool ScaleBf16, bool FusedSwiglu, bool Guarded>
std::string launch_w4a8_64x128(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const int8_t* a_ptr, const float* as_ptr,
    const uint8_t* w_ptr, const void* ws_ptr, bf16* c_ptr,
    int M, int N, int K) {
    using KernelT = W4A8Gemm64x128Kernel<S4Ba, ScaleBf16, FusedSwiglu, Guarded>;
    constexpr int kBNOut = FusedSwiglu ? 64 : 128;
    const int grid_m = (M + 63) / 64;
    const int grid_n = (N + kBNOut - 1) / kBNOut;
    const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
    std::string key = FusedSwiglu ? "w4a8_swiglu_64x64_" : "w4a8_gemm_64x128_";
    key += S4Ba ? "s4ba_" : "sym_";
    key += ScaleBf16 ? "bf16" : "f32";
    if constexpr (Guarded) key += "_g";
    if (cmd_list == nullptr) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 32), sycl::range<1>(32)),
            KernelT{a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K, grid_n});
        return key;
    }
    return internal::launch_l0_1d<KernelT>(
        ctx, cmd_list, key, 32, wgs,
        a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K, grid_n);
}

template <bool S4Ba, bool ScaleBf16, bool FusedSwiglu, bool Guarded>
std::string launch_w4a8_128x128(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const int8_t* a_ptr, const float* as_ptr,
    const uint8_t* w_ptr, const void* ws_ptr, bf16* c_ptr,
    int M, int N, int K) {
    using KernelT = W4A8Gemm128x128Kernel<S4Ba, ScaleBf16, FusedSwiglu, Guarded>;
    constexpr int kBNOut = FusedSwiglu ? 64 : 128;
    const int grid_m = (M + 127) / 128;
    const int grid_n = (N + kBNOut - 1) / kBNOut;
    const int swz = choose_w4a8_swizzle(grid_m, grid_n);
    const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
    std::string key = FusedSwiglu ? "w4a8_swiglu_128x64_" : "w4a8_gemm_128x128_";
    key += S4Ba ? "s4ba_" : "sym_";
    key += ScaleBf16 ? "bf16" : "f32";
    if constexpr (Guarded) key += "_g";
    if (cmd_list == nullptr) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 32), sycl::range<1>(32)),
            KernelT{a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K, grid_n, swz});
        return key;
    }
    return internal::launch_l0_1d<KernelT>(
        ctx, cmd_list, key, 32, wgs,
        a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K, grid_n, swz);
}

template <bool FusedSwiglu>
std::string dispatch_gemm_w4a8(
    Context& ctx,
    ze_command_list_handle_t cmd_list,
    const TensorView& A_s8,
    const TensorView& A_row_scales_f32,
    const TensorView& W_packed_u8,
    const TensorView& W_scales,
    const TensorView& C_bf16,
    int group_size,
    bool s4_ba) {
    const char* op_name = FusedSwiglu ? "gemm_w4a8_int4_gate_up_swiglu_bf16" : "gemm_w4a8_int4_bf16";
    if (group_size != 64) {
        throw AurexException(std::string(op_name) + ": only group_size == 64 is supported");
    }
    if (A_s8.dtype != DType::I8 || A_row_scales_f32.dtype != DType::F32 ||
        W_packed_u8.dtype != DType::U8 || C_bf16.dtype != DType::BF16 ||
        (W_scales.dtype != DType::BF16 && W_scales.dtype != DType::F32)) {
        throw AurexException(std::string(op_name) +
                             ": requires A=I8, A_row_scales=F32, W=U8, W_scales=BF16|F32, Out=BF16");
    }
    if (A_s8.ndim < 2 || A_s8.ndim > 4 || W_packed_u8.ndim != 2 ||
        W_scales.ndim != 2 || C_bf16.ndim < 2 || C_bf16.ndim > 4 ||
        A_row_scales_f32.ndim < 1 || A_row_scales_f32.ndim > 4) {
        throw AurexException(std::string(op_name) + ": invalid tensor ranks");
    }
    const int64_t K64 = A_s8.shape[A_s8.ndim - 1];
    const int64_t N64 = C_bf16.shape[C_bf16.ndim - 1];
    if (K64 <= 0 || (K64 % 64) != 0) {
        throw AurexException(std::string(op_name) + ": K must be > 0 and a multiple of 64");
    }
    const int64_t a_total = A_s8.numel();
    if (a_total == 0 || N64 == 0) return "noop";
    if (!A_s8.valid() || !A_row_scales_f32.valid() || !W_packed_u8.valid() ||
        !W_scales.valid() || !C_bf16.valid()) {
        throw AurexException(std::string(op_name) + ": invalid tensor view or null pointer");
    }
    const int64_t M64 = a_total / K64;
    const int64_t Nw64 = FusedSwiglu ? (2 * N64) : N64;
    if (C_bf16.numel() != M64 * N64) {
        throw AurexException(std::string(op_name) + ": output shape mismatch with A[M, K]");
    }
    if (A_row_scales_f32.numel() != M64) {
        throw AurexException(std::string(op_name) + ": A_row_scales numel must equal M");
    }
    if (W_packed_u8.shape[0] != Nw64 || W_packed_u8.shape[1] != K64 / 2) {
        throw AurexException(std::string(op_name) + ": W_packed shape must be [N_w, K/2]");
    }
    if (W_scales.shape[0] != Nw64 || W_scales.shape[1] != K64 / 64) {
        throw AurexException(std::string(op_name) + ": W_scales shape must be [N_w, K/64]");
    }

    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);
    const auto* a_ptr = static_cast<const int8_t*>(A_s8.data);
    const auto* as_ptr = static_cast<const float*>(A_row_scales_f32.data);
    const auto* w_ptr = static_cast<const uint8_t*>(W_packed_u8.data);
    const void* ws_ptr = W_scales.data;
    auto* c_ptr = static_cast<bf16*>(C_bf16.data);

    const bool scale_bf16 = (W_scales.dtype == DType::BF16);

    // For wide matrices (N >= 4096), 16x32 re-reads the entire W matrix ceil(M/16) times
    // (2x..5x DRAM traffic at M=17..80). The GRF=256 128x128 / GRF=128 64x128 tiles stream
    // W exactly once, beating 16x32 by 1.15x-2.8x across M=22..80 while staying exact W4A8.
    static const bool s_allow_splitk = []() -> bool {
        const char* v = std::getenv("AUREX_W4A8_SPLITK");
        if (!v || !*v) return true;
        return (*v != '0' && *v != 'f' && *v != 'F' && *v != 'n' && *v != 'N');
    }();
    const bool aligned_sk =
        ((reinterpret_cast<uintptr_t>(a_ptr) & 63u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_ptr) & 31u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(ws_ptr) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(c_ptr) & 31u) == 0u) &&
        ((N % 128) == 0);
    const int nk_sk = K >> 6;
    const bool can_sk4 = !FusedSwiglu && s_allow_splitk && aligned_sk &&
                         M >= 17 && M <= 64 && N >= 2048 && N <= 8192 &&
                         K >= 12288 && nk_sk >= 16;
    const bool can_sk2 = !FusedSwiglu && !can_sk4 && s_allow_splitk && aligned_sk &&
                         M >= 17 && M <= 64 && N >= 2048 && N <= 8192 &&
                         K >= 6144 && nk_sk >= 8;
    if (can_sk4) {
        if (s4_ba) {
            return scale_bf16
                ? launch_w4a8_64x128_splitk<true, true, 4>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
                : launch_w4a8_64x128_splitk<true, false, 4>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
        }
        return scale_bf16
            ? launch_w4a8_64x128_splitk<false, true, 4>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
            : launch_w4a8_64x128_splitk<false, false, 4>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
    }
    if (can_sk2) {
        if (s4_ba) {
            return scale_bf16
                ? launch_w4a8_64x128_splitk<true, true, 2>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
                : launch_w4a8_64x128_splitk<true, false, 2>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
        }
        return scale_bf16
            ? launch_w4a8_64x128_splitk<false, true, 2>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
            : launch_w4a8_64x128_splitk<false, false, 2>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
    }

    const bool use_low_m = FusedSwiglu
        ? (M <= 16 || (M <= 80 && N < 2048))
        : (M <= 16 || (M <= 32 && N < 8192) || (M <= 80 && N < 4096));
    if (use_low_m) {
        if constexpr (!FusedSwiglu) {
            if (K >= 128 && (K % 128) == 0) {
                const int half_nk = K >> 7;
                const bool fast_ks2 =
                    ((reinterpret_cast<uintptr_t>(a_ptr) & 63u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(w_ptr) & 31u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(ws_ptr) & 3u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(c_ptr) & 15u) == 0u) &&
                    ((M % 16) == 0) && ((N % 32) == 0) && ((half_nk & 3) == 0);
                if (fast_ks2) {
                    if (s4_ba) {
                        return scale_bf16
                            ? launch_w4a8_16x32_ks2<true, true, false>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
                            : launch_w4a8_16x32_ks2<true, false, false>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
                    }
                    return scale_bf16
                        ? launch_w4a8_16x32_ks2<false, true, false>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
                        : launch_w4a8_16x32_ks2<false, false, false>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
                }
                if (s4_ba) {
                    return scale_bf16
                        ? launch_w4a8_16x32_ks2<true, true, true>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
                        : launch_w4a8_16x32_ks2<true, false, true>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
                }
                return scale_bf16
                    ? launch_w4a8_16x32_ks2<false, true, true>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
                    : launch_w4a8_16x32_ks2<false, false, true>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
            }
        }
        if (s4_ba) {
            return scale_bf16
                ? launch_w4a8_16x64<true, true, FusedSwiglu>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
                : launch_w4a8_16x64<true, false, FusedSwiglu>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
        }
        return scale_bf16
            ? launch_w4a8_16x64<false, true, FusedSwiglu>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
            : launch_w4a8_16x64<false, false, FusedSwiglu>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
    }

    // For wide matrices at M=17..64, GRF=128 64x128 halves A/SLM/dpasw overhead
    // vs 128x128 while streaming W once (1.33x-1.48x faster on lm_head and gate_up).
    const bool use_64x128 = FusedSwiglu
        ? (M >= 17 && M <= 64 && N >= 2048)
        : (M >= 17 && M <= 64 && (N >= 8192 || (M >= 33 && N >= 4096)));
    if (use_64x128) {
        constexpr int kBNOut = FusedSwiglu ? 64 : 128;
        const int nk = K >> 6;
        const bool aligned_ptrs =
            ((reinterpret_cast<uintptr_t>(a_ptr) & 63u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_ptr) & 31u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(ws_ptr) & 3u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(c_ptr) & 31u) == 0u);
        const bool fast_aligned = aligned_ptrs && ((M % 64) == 0) && ((N % kBNOut) == 0) && ((nk & 3) == 0);
        if (fast_aligned) {
            if (s4_ba) {
                return scale_bf16
                    ? launch_w4a8_64x128<true, true, FusedSwiglu, false>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
                    : launch_w4a8_64x128<true, false, FusedSwiglu, false>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
            }
            return scale_bf16
                ? launch_w4a8_64x128<false, true, FusedSwiglu, false>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
                : launch_w4a8_64x128<false, false, FusedSwiglu, false>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
        }
        if (s4_ba) {
            return scale_bf16
                ? launch_w4a8_64x128<true, true, FusedSwiglu, true>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
                : launch_w4a8_64x128<true, false, FusedSwiglu, true>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
        }
        return scale_bf16
            ? launch_w4a8_64x128<false, true, FusedSwiglu, true>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
            : launch_w4a8_64x128<false, false, FusedSwiglu, true>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
    }

    constexpr int kBNOut = FusedSwiglu ? 64 : 128;
    const int nk = K >> 6;
    const bool aligned_ptrs =
        ((reinterpret_cast<uintptr_t>(a_ptr) & 63u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_ptr) & 31u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(ws_ptr) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(c_ptr) & 31u) == 0u);
    const bool fast_aligned = aligned_ptrs && ((M % 128) == 0) && ((N % kBNOut) == 0) && ((nk & 3) == 0);

    if (fast_aligned) {
        if (s4_ba) {
            return scale_bf16
                ? launch_w4a8_128x128<true, true, FusedSwiglu, false>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
                : launch_w4a8_128x128<true, false, FusedSwiglu, false>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
        }
        return scale_bf16
            ? launch_w4a8_128x128<false, true, FusedSwiglu, false>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
            : launch_w4a8_128x128<false, false, FusedSwiglu, false>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
    }
    if (s4_ba) {
        return scale_bf16
            ? launch_w4a8_128x128<true, true, FusedSwiglu, true>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
            : launch_w4a8_128x128<true, false, FusedSwiglu, true>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
    }
    return scale_bf16
        ? launch_w4a8_128x128<false, true, FusedSwiglu, true>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K)
        : launch_w4a8_128x128<false, false, FusedSwiglu, true>(ctx, cmd_list, a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K);
}

} // namespace

// =========================================================================
// Public Eager APIs
// =========================================================================

void quantize_bf16_to_s8_per_row(Context& ctx, const TensorView& src_bf16,
                                 const TensorView& dst_s8,
                                 const TensorView& row_scales_f32) {
    (void)dispatch_quantize_bf16_to_s8(ctx, nullptr, src_bf16, dst_s8, row_scales_f32);
}

void gemm_w4a8_int4_bf16(Context& ctx, const TensorView& A_s8,
                         const TensorView& A_row_scales_f32,
                         const TensorView& W_packed_u8,
                         const TensorView& W_scales,
                         const TensorView& C_bf16,
                         int group_size, bool s4_ba) {
    (void)dispatch_gemm_w4a8<false>(
        ctx, nullptr, A_s8, A_row_scales_f32, W_packed_u8, W_scales, C_bf16, group_size, s4_ba);
}

void gemm_w4a8_int4_gate_up_swiglu_bf16(Context& ctx, const TensorView& A_s8,
                                        const TensorView& A_row_scales_f32,
                                        const TensorView& W_gate_up_packed_u8,
                                        const TensorView& S_gate_up,
                                        const TensorView& Out_bf16,
                                        int group_size, bool s4_ba) {
    (void)dispatch_gemm_w4a8<true>(
        ctx, nullptr, A_s8, A_row_scales_f32, W_gate_up_packed_u8, S_gate_up, Out_bf16, group_size, s4_ba);
}

// =========================================================================
// Public Level Zero Appenders (aurex::l0)
// =========================================================================
namespace l0 {

std::string append_quantize_bf16_to_s8_per_row_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& src_bf16, const TensorView& dst_s8,
    const TensorView& row_scales_f32) {
    return dispatch_quantize_bf16_to_s8(ctx, cmd_list, src_bf16, dst_s8, row_scales_f32);
}

std::string append_gemm_w4a8_int4_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& A_s8, const TensorView& A_row_scales_f32,
    const TensorView& W_packed_u8, const TensorView& W_scales,
    const TensorView& C_bf16, int group_size, bool s4_ba) {
    return dispatch_gemm_w4a8<false>(
        ctx, cmd_list, A_s8, A_row_scales_f32, W_packed_u8, W_scales, C_bf16, group_size, s4_ba);
}

std::string append_gemm_w4a8_int4_gate_up_swiglu_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& A_s8, const TensorView& A_row_scales_f32,
    const TensorView& W_gate_up_packed_u8, const TensorView& S_gate_up,
    const TensorView& Out_bf16, int group_size, bool s4_ba) {
    return dispatch_gemm_w4a8<true>(
        ctx, cmd_list, A_s8, A_row_scales_f32, W_gate_up_packed_u8, S_gate_up, Out_bf16, group_size, s4_ba);
}

} // namespace l0

} // namespace aurex
