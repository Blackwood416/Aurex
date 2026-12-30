#include "aurex/ops_mxfp4.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
namespace exp_esimd = sycl::ext::intel::experimental::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

namespace {

SYCL_ESIMD_FUNCTION inline void mx_slm_fence_group() {
    esimd::fence<esimd::memory_kind::local, esimd::fence_flush_op::none,
                 esimd::fence_scope::group>();
}

SYCL_ESIMD_FUNCTION inline void mx_sbar_signal() {
    exp_esimd::split_barrier<exp_esimd::split_barrier_action::signal>();
}

SYCL_ESIMD_FUNCTION inline void mx_sbar_wait() {
    exp_esimd::split_barrier<exp_esimd::split_barrier_action::wait>();
}

inline int mx_choose_swizzle(int grid_m, int grid_n) noexcept {
    if (grid_m * grid_n >= 32 && grid_n >= 8) {
        if ((grid_m & 3) == 0) return 4;
        if ((grid_m & 1) == 0) return 2;
    }
    return 1;
}

// Exact OCP FP4 E2M1 table (16 entries).
constexpr float kFp4E2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Exact OCP E8M0 decode (host): 0xFF fails closed; 0 -> 2^-127 (0x00400000); 1..254 -> e<<23.
inline float decode_e8m0_host(uint8_t e) {
    if (e == 0xFFu) {
        throw AurexException("MXFP4 E8M0 scale byte 0xFF (NaN) is not allowed");
    }
    const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    return std::bit_cast<float>(bits);
}

// Device scalar E8M0 decode (callers validate no 0xFF on host).
inline float decode_e8m0_dev(uint8_t e) {
    const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    return std::bit_cast<float>(bits);
}

inline float decode_fp4_e2m1_scalar(uint32_t code) {
    const uint32_t c = code & 0xFu;
    const uint32_t sign = (c & 8u) << 28;
    const uint32_t mag = c & 7u;
    uint32_t fbits = (mag + 252u) << 22;
    if (mag == 1u) fbits = 0x3F000000u;
    if (mag == 0u) fbits = 0u;
    return std::bit_cast<float>(sign | fbits);
}

// Branchless bit-exact FP4 E2M1 -> FP32 vector decode in ESIMD ALU (zero SLM LUT).
template <int N>
SYCL_ESIMD_FUNCTION inline esimd_simd<float, N> decode_fp4_e2m1_vec(
    esimd_simd<uint8_t, N> codes) {
    esimd_simd<uint32_t, N> c = esimd::convert<uint32_t>(codes & uint8_t(0xFu));
    esimd_simd<uint32_t, N> sign = (c & uint32_t(8u)) << uint32_t(28u);
    esimd_simd<uint32_t, N> mag = c & uint32_t(7u);
    esimd_simd<uint32_t, N> fbits = (mag + uint32_t(252u)) << uint32_t(22u);
    fbits.merge(esimd_simd<uint32_t, N>(0x3F000000u), mag == uint32_t(1u));
    fbits.merge(esimd_simd<uint32_t, N>(0u), mag == uint32_t(0u));
    esimd_simd<uint32_t, N> out_bits = sign | fbits;
    return out_bits.template bit_cast_view<float>().read();
}

// Fast exact FP4 E2M1 * 2^(e-127) -> BF16 uint16 bits for normal range e in [2, 252].
// base_u16 must be uint16_t((e - 1) << 7).
// Zero float converts, zero float multiplies, pure 16-bit integer ALU!
template <int N>
SYCL_ESIMD_FUNCTION inline esimd_simd<uint16_t, N> decode_e2m1_bf16_u16_fast(
    esimd_simd<uint8_t, N> codes,
    esimd_simd<uint16_t, N> base_u16) {
    esimd_simd<uint16_t, N> c = esimd::convert<uint16_t>(codes & uint8_t(0xFu));
    esimd_simd<uint16_t, N> sign = (c & uint16_t(8u)) << uint16_t(12u);
    esimd_simd<uint16_t, N> mag = c & uint16_t(7u);
    esimd_simd<uint16_t, N> madj = mag << uint16_t(6u);
    madj.merge(esimd_simd<uint16_t, N>(0u), mag == uint16_t(1u));
    esimd_simd<uint16_t, N> out = base_u16 + madj;
    out.merge(esimd_simd<uint16_t, N>(0u), mag == uint16_t(0u));
    return sign | out;
}

// Branchless exact E8M0[8] -> FP32[8] vector decode (0 -> 2^-127, 1..254 -> e<<23).
SYCL_ESIMD_FUNCTION inline esimd_simd<float, 8> decode_e8m0_vec8(esimd_simd<uint8_t, 8> sb) {
    esimd_simd<uint32_t, 8> se = esimd::convert<uint32_t>(sb);
    esimd_simd<uint32_t, 8> sbits = se << uint32_t(23u);
    sbits.merge(esimd_simd<uint32_t, 8>(0x00400000u), se == uint32_t(0u));
    return sbits.template bit_cast_view<float>().read();
}

// Ultra-fast branchless OCP FP4 E2M1 -> FP32 scaled by 2^-14 using FP16 hardware denorm->normal conversion!
// Caller MUST multiply final accumulated dot product by 16384.0f (2^14) ONCE at the end.
// 100% bit-exact for ALL 16 E2M1 codes (zero merges, zero compares, zero uint32 shifts!):
//   c=0 -> +0.0, c=1 -> 2^-15 (normal in f32!), c=2..7 -> {1,1.5,2,3,4,6}*2^-14, c=8..15 -> exact negatives.
template <int N>
SYCL_ESIMD_FUNCTION inline esimd_simd<float, N> decode_fp4_e2m1_scaled_m14(
    esimd_simd<uint8_t, N> codes) {
    esimd_simd<uint16_t, N> c = esimd::convert<uint16_t>(codes);
    esimd_simd<uint16_t, N> hbits =
        ((c & uint16_t(8u)) << uint16_t(12u)) | ((c & uint16_t(7u)) << uint16_t(9u));
    return esimd::convert<float>(hbits.template bit_cast_view<f16>().read());
}

// Accumulate 64 K-elements (32 packed bytes = 2 E8M0 groups) scaled by 2^-14.
SYCL_ESIMD_FUNCTION inline void mac_mxfp4_32bytes_bf16_x(
    esimd_simd<float, 32>& acc,
    esimd_simd<uint8_t, 32> raw,
    const esimd_simd<float, 32>& xe,
    const esimd_simd<float, 32>& xo,
    float sc0, float sc1) {
    esimd_simd<float, 32> we = decode_fp4_e2m1_scaled_m14<32>(raw & uint8_t(0xFu));
    esimd_simd<float, 32> wo = decode_fp4_e2m1_scaled_m14<32>(raw >> uint8_t(4));
    esimd_simd<float, 32> prod = we * xe + wo * xo;
    acc.template select<16, 1>(0)  += prod.template select<16, 1>(0) * sc0;
    acc.template select<16, 1>(16) += prod.template select<16, 1>(16) * sc1;
}

// Fast exact 32-byte (4 cols x 8 bytes) MXFP4 -> 32 packed BF16 pairs (even | odd<<16)
// for XMX dpasw VNNI SLM staging.
SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 32> dequant_mxfp4_32bytes_to_bf16_pairs_e(
    esimd_simd<uint8_t, 32> raw32,
    uint32_t e0, uint32_t e1, uint32_t e2, uint32_t e3) {
    if ((((e0 - 2u) | (e1 - 2u) | (e2 - 2u) | (e3 - 2u)) < 251u)) {
        esimd_simd<uint16_t, 32> base;
        base.template select<8, 1>(0)  = static_cast<uint16_t>((e0 - 1u) << 7u);
        base.template select<8, 1>(8)  = static_cast<uint16_t>((e1 - 1u) << 7u);
        base.template select<8, 1>(16) = static_cast<uint16_t>((e2 - 1u) << 7u);
        base.template select<8, 1>(24) = static_cast<uint16_t>((e3 - 1u) << 7u);
        esimd_simd<uint16_t, 32> ue = decode_e2m1_bf16_u16_fast<32>(raw32 & uint8_t(0xFu), base);
        esimd_simd<uint16_t, 32> uo = decode_e2m1_bf16_u16_fast<32>(raw32 >> uint8_t(4), base);
        esimd_simd<uint32_t, 32> res;
        res.template bit_cast_view<uint16_t>().template select<32, 2>(0) = ue;
        res.template bit_cast_view<uint16_t>().template select<32, 2>(1) = uo;
        return res;
    }
    esimd_simd<float, 32> sc;
    sc.template select<8, 1>(0)  = decode_e8m0_dev(static_cast<uint8_t>(e0));
    sc.template select<8, 1>(8)  = decode_e8m0_dev(static_cast<uint8_t>(e1));
    sc.template select<8, 1>(16) = decode_e8m0_dev(static_cast<uint8_t>(e2));
    sc.template select<8, 1>(24) = decode_e8m0_dev(static_cast<uint8_t>(e3));
    esimd_simd<bf16, 32> be = esimd::convert<bf16>(decode_fp4_e2m1_vec<32>(raw32 & uint8_t(0xFu)) * sc);
    esimd_simd<bf16, 32> bo = esimd::convert<bf16>(decode_fp4_e2m1_vec<32>(raw32 >> uint8_t(4)) * sc);
    esimd_simd<uint32_t, 32> res;
    res.template bit_cast_view<uint16_t>().template select<32, 2>(0) =
        be.template bit_cast_view<uint16_t>().read();
    res.template bit_cast_view<uint16_t>().template select<32, 2>(1) =
        bo.template bit_cast_view<uint16_t>().read();
    return res;
}

// Fast exact 16-byte (2 cols x 8 bytes) MXFP4 -> 16 packed BF16 pairs for 64x64 XMX staging.
SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 16> dequant_mxfp4_16bytes_to_bf16_pairs_e(
    esimd_simd<uint8_t, 16> raw16,
    uint32_t e0, uint32_t e1) {
    if (((e0 - 2u) | (e1 - 2u)) < 251u) {
        esimd_simd<uint16_t, 16> base;
        base.template select<8, 1>(0) = static_cast<uint16_t>((e0 - 1u) << 7u);
        base.template select<8, 1>(8) = static_cast<uint16_t>((e1 - 1u) << 7u);
        esimd_simd<uint16_t, 16> ue = decode_e2m1_bf16_u16_fast<16>(raw16 & uint8_t(0xFu), base);
        esimd_simd<uint16_t, 16> uo = decode_e2m1_bf16_u16_fast<16>(raw16 >> uint8_t(4), base);
        esimd_simd<uint32_t, 16> res;
        res.template bit_cast_view<uint16_t>().template select<16, 2>(0) = ue;
        res.template bit_cast_view<uint16_t>().template select<16, 2>(1) = uo;
        return res;
    }
    esimd_simd<float, 16> sc;
    sc.template select<8, 1>(0) = decode_e8m0_dev(static_cast<uint8_t>(e0));
    sc.template select<8, 1>(8) = decode_e8m0_dev(static_cast<uint8_t>(e1));
    esimd_simd<bf16, 16> be = esimd::convert<bf16>(decode_fp4_e2m1_vec<16>(raw16 & uint8_t(0xFu)) * sc);
    esimd_simd<bf16, 16> bo = esimd::convert<bf16>(decode_fp4_e2m1_vec<16>(raw16 >> uint8_t(4)) * sc);
    esimd_simd<uint32_t, 16> res;
    res.template bit_cast_view<uint16_t>().template select<16, 2>(0) =
        be.template bit_cast_view<uint16_t>().read();
    res.template bit_cast_view<uint16_t>().template select<16, 2>(1) =
        bo.template bit_cast_view<uint16_t>().read();
    return res;
}

SYCL_ESIMD_FUNCTION inline float reduce_simd32(esimd_simd<float, 32> v) {
    esimd_simd<float, 16> s16 = v.template select<16, 1>(0) + v.template select<16, 1>(16);
    esimd_simd<float, 8>  s8  = s16.template select<8, 1>(0) + s16.template select<8, 1>(8);
    esimd_simd<float, 4>  s4  = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
    return (s4[0] + s4[1]) + (s4[2] + s4[3]);
}

// Exact clamped_relu2 matching mlx_mistral_large5.py:
//   clamped = bf16(clamp_scale * tanh(x / clamp_scale))
//   r = max(clamped, 0)
//   out = bf16(r * r)
SYCL_ESIMD_FUNCTION inline bf16 clamped_relu2_scalar(float x, float clamp_scale) {
    if (!(x > 0.0f)) return bf16(0.0f);
    const float z = x * (1.0f / clamp_scale);
    const float e = esimd::exp2(-2.8853900817779268f * z);
    const float t = (1.0f - e) / (1.0f + e);
    const bf16 c = bf16(clamp_scale * t);
    const float r = static_cast<float>(c);
    return (r > 0.0f) ? bf16(r * r) : bf16(0.0f);
}

template <int N>
SYCL_ESIMD_FUNCTION inline esimd_simd<bf16, N> clamped_relu2_vec(
    esimd_simd<float, N> x, float clamp_scale) {
    const float inv_s = 1.0f / clamp_scale;
    esimd_simd<float, N> pos = esimd::max(x, esimd_simd<float, N>(0.0f));
    esimd_simd<float, N> z = pos * inv_s;
    esimd_simd<float, N> e = esimd::exp(z * (-2.0f));
    esimd_simd<float, N> t = (esimd_simd<float, N>(1.0f) - e) / (esimd_simd<float, N>(1.0f) + e);
    esimd_simd<bf16, N> c = esimd::convert<bf16>(t * clamp_scale);
    esimd_simd<float, N> r = esimd::max(esimd::convert<float>(c), esimd_simd<float, N>(0.0f));
    return esimd::convert<bf16>(r * r);
}

inline void validate_mxfp4_params(const TensorView& W_packed,
                                  const TensorView& scales,
                                  int& N_out, int& K_out) {
    if (!W_packed.valid() || !scales.valid()) {
        throw AurexException("MXFP4 ops require valid W_packed and scales");
    }
    if (W_packed.ndim != 2 || W_packed.shape[0] <= 0 || W_packed.shape[1] <= 0) {
        throw AurexException("MXFP4 W_packed must be a valid 2D tensor");
    }
    int64_t K = 0;
    if (W_packed.dtype == DType::U32) {
        K = W_packed.shape[1] * 8;
    } else if (W_packed.dtype == DType::U8) {
        K = W_packed.shape[1] * 2;
    } else {
        throw AurexException("MXFP4 W_packed must have dtype U32 or U8");
    }
    const int64_t N = W_packed.shape[0];
    if ((K % 32) != 0) {
        throw AurexException("MXFP4 K must be divisible by group_size=32");
    }
    const int64_t num_groups = K / 32;
    if (scales.ndim != 2 || scales.dtype != DType::U8 ||
        scales.shape[0] != N || scales.shape[1] != num_groups) {
        throw AurexException("MXFP4 scales must be U8 [N, K/32]");
    }
    N_out = static_cast<int>(N);
    K_out = static_cast<int>(K);
}

template <typename KernelT>
inline void register_diag_once(Context& ctx, const std::string& key, uint32_t args) {
    (void)ctx.kernel_registry().get_or_load<KernelT>(ctx, key, args);
}

inline void load_scale_pair(const uint8_t* s_row, int kt, uint32_t& e_lo, uint32_t& e_hi) {
    const int gi = kt << 1;
    e_lo = s_row[gi];
    e_hi = s_row[gi + 1];
}

// ============================================================
// 1. Dequantize MXFP4 -> BF16 or F32 (optional transpose)
// ============================================================

template <bool OutF32, bool TransposeOut>
struct DequantMxfp4Kernel {
    const uint8_t* W_packed;
    const uint8_t* scales;
    void* out;
    int N;
    int K;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
        const size_t idx = static_cast<size_t>(it.get_global_linear_id());
        if (idx >= total) return;

        const int n = static_cast<int>(idx / static_cast<size_t>(K));
        const int k = static_cast<int>(idx - static_cast<size_t>(n) * static_cast<size_t>(K));
        const int num_groups = K >> 5;
        const uint8_t e = scales[static_cast<size_t>(n) * num_groups + static_cast<size_t>(k >> 5)];
        const float sc = decode_e8m0_dev(e);

        const uint8_t b = W_packed[static_cast<size_t>(n) * (K >> 1) + static_cast<size_t>(k >> 1)];
        const uint32_t code = ((k & 1) == 0) ? (b & 0xFu) : ((b >> 4) & 0xFu);
        const float val = decode_fp4_e2m1_scalar(code) * sc;

        const size_t out_idx = TransposeOut ? (static_cast<size_t>(k) * N + n) : idx;
        if constexpr (OutF32) {
            static_cast<float*>(out)[out_idx] = val;
        } else {
            static_cast<bf16*>(out)[out_idx] = bf16(val);
        }
    }
};

// ============================================================
// 2. ESIMD High-Bandwidth Pipelined MXFP4 GEMV (rows 1..4, K % 256 == 0)
//    - 128 B (K % 256 == 0) software-pipelined loads with L1 streaming / L2 uncached.
//    - Pure integer E2M1 * E8M0 -> FP32 decode in the normal range e in [2, 252].
//    - Adaptive (RowsPerWG, KSplit) for full A770 occupancy even at small N (e.g. W2 N=768).
// ============================================================

template <int RowsPerWG, int KSplit, int StaticRows, bool OutF32>
struct EsimdMxfp4GemvKernel {
    static constexpr int kWg = RowsPerWG * KSplit;
    static constexpr int kSlmBytes = (KSplit > 1) ? (kWg * StaticRows * 4) : 0;

    const uint8_t* W_packed;
    const uint8_t* scales;
    const bf16* X;
    void* Y;
    int N;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (KSplit > 1) {
            esimd::slm_init<kSlmBytes>();
        }

        const int lid = static_cast<int>(it.get_local_linear_id());
        const int local_row = lid / KSplit;
        const int k_tid = lid % KSplit;
        const int n = static_cast<int>(it.get_group(0)) * RowsPerWG + local_row;
        const bool valid_row = (n < N);
        if constexpr (KSplit == 1) {
            if (!valid_row) return;
        }

        const int half_k = K >> 1;
        const int num_groups = K >> 5;
        const uint8_t* w_row = W_packed + static_cast<size_t>(n) * half_k;
        const uint8_t* s_row = scales + static_cast<size_t>(n) * num_groups;

        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_x64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_s8{
            esimd::alignment<8>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

        const int total_blks = K >> 8; // 256 K-elems = 128 B packed = 8 E8M0 scales
        const int b_per_t = (total_blks + KSplit - 1) / KSplit;
        const int b_start = k_tid * b_per_t;
        const int b_end = std::min(total_blks, b_start + b_per_t);

        if (valid_row && b_start < b_end) {
            for (int b = b_start; b < b_end; ++b) {
                const int k_blk = b << 8;
                auto wu = esimd::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(w_row + (b << 7)), props_w64);
                esimd_simd<uint8_t, 128> wb = wu.template bit_cast_view<uint8_t>().read();
                esimd_simd<uint8_t, 8> sb = esimd::block_load<uint8_t, 8>(s_row + (b << 3), props_s8);
                esimd_simd<float, 8> scv = decode_e8m0_vec8(sb);
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int k = k_blk + (sub << 6);
                    esimd_simd<uint8_t, 32> raw = wb.template select<32, 1>(sub * 32).read();
                    const float sc0 = static_cast<float>(scv[sub * 2 + 0]);
                    const float sc1 = static_cast<float>(scv[sub * 2 + 1]);
                    esimd_simd<float, 32> we = decode_fp4_e2m1_scaled_m14<32>(raw & uint8_t(0xFu));
                    esimd_simd<float, 32> wo = decode_fp4_e2m1_scaled_m14<32>(raw >> uint8_t(4));
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        esimd_simd<bf16, 64> x64 =
                            esimd::block_load<bf16, 64>(X + static_cast<size_t>(r) * K + k, props_x64);
                        esimd_simd<float, 32> xe =
                            esimd::convert<float>(x64.template select<32, 2>(0).read());
                        esimd_simd<float, 32> xo =
                            esimd::convert<float>(x64.template select<32, 2>(1).read());
                        esimd_simd<float, 32> p = we * xe + wo * xo;
                        acc[r].template select<16, 1>(0)  += p.template select<16, 1>(0) * sc0;
                        acc[r].template select<16, 1>(16) += p.template select<16, 1>(16) * sc1;
                    }
                }
            }
        }

        float sums[StaticRows];
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) sums[r] = reduce_simd32(acc[r]) * 16384.0f;

        if constexpr (KSplit == 1) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                const size_t oi = static_cast<size_t>(r) * N + n;
                if constexpr (OutF32) static_cast<float*>(Y)[oi] = sums[r];
                else static_cast<bf16*>(Y)[oi] = bf16(sums[r]);
            }
        } else {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                esimd::slm_scalar_store<float>(static_cast<uint32_t>((lid * StaticRows + r) * 4), sums[r]);
            }
            esimd::barrier();
            if (valid_row && k_tid == 0) {
#pragma unroll
                for (int r = 0; r < StaticRows; ++r) {
                    float total = sums[r];
#pragma unroll
                    for (int t = 1; t < KSplit; ++t) {
                        total += esimd::slm_scalar_load<float>(
                            static_cast<uint32_t>(((local_row * KSplit + t) * StaticRows + r) * 4));
                    }
                    const size_t oi = static_cast<size_t>(r) * N + n;
                    if constexpr (OutF32) static_cast<float*>(Y)[oi] = total;
                    else static_cast<bf16*>(Y)[oi] = bf16(total);
                }
            }
        }
    }
};

// Generic SYCL SG16 fallback for arbitrary rows and K % 32 == 0 (or unaligned pointers).
template <bool OutF32>
struct GemvMxfp4FallbackKernel {
    const uint8_t* W_packed;
    const uint8_t* scales;
    const bf16* X;
    void* Y;
    int N;
    int K;
    int rows;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int n = static_cast<int>(it.get_group(0)) * 16 + sg_id;
        if (n >= N) return;

        const int half_k = K >> 1;
        const int num_groups = K >> 5;
        const uint8_t* w_row = W_packed + static_cast<size_t>(n) * half_k;
        const uint8_t* s_row = scales + static_cast<size_t>(n) * num_groups;

        for (int r = 0; r < rows; ++r) {
            const bf16* x_row = X + static_cast<size_t>(r) * K;
            float acc = 0.0f;
            for (int k = lane * 2; k < K; k += 32) {
                const float sc = decode_e8m0_dev(s_row[k >> 5]);
                const uint8_t b = w_row[k >> 1];
                const float w0 = decode_fp4_e2m1_scalar(b & 0xFu) * sc;
                const float w1 = decode_fp4_e2m1_scalar((b >> 4) & 0xFu) * sc;
                acc += w0 * static_cast<float>(x_row[k]) + w1 * static_cast<float>(x_row[k + 1]);
            }
            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) {
                const size_t oi = static_cast<size_t>(r) * N + n;
                if constexpr (OutF32) static_cast<float*>(Y)[oi] = sum;
                else static_cast<bf16*>(Y)[oi] = bf16(sum);
            }
        }
    }
};

// ============================================================
// 3. Pipelined Split-Barrier ESIMD XMX dpasw<8,8> MXFP4 GEMM
//    - 128x128 BK=64 WG=32 GRF=256 (16 KB double-buffered SLM, 2x4 dpasw)
//    - 64x128  BK=64 WG=32 GRF=256 (12 KB double-buffered SLM, 2x2 dpasw)
//    - 64x64   BK=64 WG=32 GRF=256 ( 8 KB double-buffered SLM, 1x2 dpasw)
//    All use split_barrier kstep=16 pipelining + pure 16-bit integer MXFP4 dequant!
// ============================================================

template <int EpilogueMode>
SYCL_ESIMD_FUNCTION inline void store_mxfp4_row_epi(
    void* C, int r, int col0, int N,
    const esimd_simd<float, 16>& row16,
    bool vec_ok, float clamp_scale) {
    if constexpr (EpilogueMode == 1) {
        float* Cf = static_cast<float*>(C);
        if (vec_ok) {
            constexpr esimd::properties props_st{
                esimd::alignment<64>,
                esimd::cache_hint_L1<esimd::cache_hint::write_back>,
                esimd::cache_hint_L2<esimd::cache_hint::write_back>};
            esimd::block_store<float, 16>(Cf + static_cast<size_t>(r) * N + col0, row16, props_st);
        } else {
            for (int c = 0; c < 16 && col0 + c < N; ++c) {
                Cf[static_cast<size_t>(r) * N + col0 + c] = row16[c];
            }
        }
    } else {
        bf16* Cb = static_cast<bf16*>(C);
        esimd_simd<bf16, 16> out16 = (EpilogueMode == 2)
            ? clamped_relu2_vec<16>(row16, clamp_scale)
            : esimd::convert<bf16>(row16);
        if (vec_ok) {
            constexpr esimd::properties props_st{
                esimd::alignment<32>,
                esimd::cache_hint_L1<esimd::cache_hint::write_back>,
                esimd::cache_hint_L2<esimd::cache_hint::write_back>};
            esimd::block_store<bf16, 16>(Cb + static_cast<size_t>(r) * N + col0, out16, props_st);
        } else {
            for (int c = 0; c < 16 && col0 + c < N; ++c) {
                Cb[static_cast<size_t>(r) * N + col0 + c] = out16[c];
            }
        }
    }
}

// 128x128 BK=64 WG=32 GRF=256 (16 KB SLM, 2x4 dpasw<8,8>)
template <int EpilogueMode>
SYCL_ESIMD_FUNCTION inline void esimd_mxfp4_xmx_128x128_tile(
    int tid,
    const bf16* A,
    const uint8_t* W_packed,
    const uint8_t* scales,
    void* C,
    int m_base, int m_end,
    int n_base, int N, int K,
    float clamp_scale) {
    constexpr int kBM = 128;
    constexpr int kBN = 128;
    constexpr int kDpasK = 16;
    constexpr int kBNtiles = kBN / 8;                    // 16
    constexpr int kBOpBytes = 256;                       // 16 * 8 * 2
    constexpr int kABufBytes = kBM * kDpasK * 2;         // 4096
    constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 4096
    constexpr int kStageBytes = kABufBytes + kBBufBytes; // 8192

    const int tid_m = tid >> 2;    // 0..7
    const int tid_n = tid & 3;     // 0..3
    const int lane_half = tid & 1; // 0..1

    const int a_read_off0 = tid_m * 512 + lane_half * 128;
    const int a_read_off1 = a_read_off0 + 256;
    const int b_read_off_base = kABufBytes + (tid_n * 4) * kBOpBytes;
    const int a_slm_store_off = tid * 128;

    const int b_ntile = tid >> 1;  // 0..15
    const int b_half = tid & 1;    // 0..1
    const int b_col0 = n_base + b_ntile * 8 + b_half * 4;
    const int b_slm_tile_base = kABufBytes + b_ntile * kBOpBytes + b_half * 16;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t half_k = static_cast<size_t>(K >> 1);
    const size_t num_groups = static_cast<size_t>(K >> 5);
    const int nk = K >> 6;

    auto clamp_n = [&](int c) SYCL_ESIMD_FUNCTION { return (c < N) ? c : (N - 1); };
    const int r0 = m_base + tid * 4;
    const int r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;
    const bool ok0 = (r0 < m_end), ok1 = (r1 < m_end), ok2 = (r2 < m_end), ok3 = (r3 < m_end);
    const uint16_t* a_u16 = reinterpret_cast<const uint16_t*>(A);
    const uint16_t* a_ptr0 = a_u16 + static_cast<size_t>(ok0 ? r0 : (m_end - 1)) * k_stride;
    const uint16_t* a_ptr1 = a_u16 + static_cast<size_t>(ok1 ? r1 : (m_end - 1)) * k_stride;
    const uint16_t* a_ptr2 = a_u16 + static_cast<size_t>(ok2 ? r2 : (m_end - 1)) * k_stride;
    const uint16_t* a_ptr3 = a_u16 + static_cast<size_t>(ok3 ? r3 : (m_end - 1)) * k_stride;

    const int gn0 = clamp_n(b_col0 + 0), gn1 = clamp_n(b_col0 + 1);
    const int gn2 = clamp_n(b_col0 + 2), gn3 = clamp_n(b_col0 + 3);
    const uint8_t* w_ptr0 = W_packed + static_cast<size_t>(gn0) * half_k;
    const uint8_t* w_ptr1 = W_packed + static_cast<size_t>(gn1) * half_k;
    const uint8_t* w_ptr2 = W_packed + static_cast<size_t>(gn2) * half_k;
    const uint8_t* w_ptr3 = W_packed + static_cast<size_t>(gn3) * half_k;
    const uint8_t* s_ptr0 = scales + static_cast<size_t>(gn0) * num_groups;
    const uint8_t* s_ptr1 = scales + static_cast<size_t>(gn1) * num_groups;
    const uint8_t* s_ptr2 = scales + static_cast<size_t>(gn2) * num_groups;
    const uint8_t* s_ptr3 = scales + static_cast<size_t>(gn3) * num_groups;

    constexpr esimd::properties props_a{
        esimd::alignment<16>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<uint16_t, 64> a0, a1, a2, a3, na0, na1, na2, na3;
    esimd_simd<uint8_t, 32> w0, w1, w2, w3, nw0, nw1, nw2, nw3;
    uint32_t e0l = 0, e1l = 0, e2l = 0, e3l = 0, e0h = 0, e1h = 0, e2h = 0, e3h = 0;
    uint32_t ne0l = 0, ne1l = 0, ne2l = 0, ne3l = 0, ne0h = 0, ne1h = 0, ne2h = 0, ne3h = 0;

    auto load_a = [&](int kt, esimd_simd<uint16_t, 64>& d0, esimd_simd<uint16_t, 64>& d1,
                      esimd_simd<uint16_t, 64>& d2, esimd_simd<uint16_t, 64>& d3) SYCL_ESIMD_FUNCTION {
        const size_t k_off = static_cast<size_t>(kt) << 6;
        d0 = ok0 ? esimd::block_load<uint16_t, 64>(a_ptr0 + k_off, props_a) : esimd_simd<uint16_t, 64>(0);
        d1 = ok1 ? esimd::block_load<uint16_t, 64>(a_ptr1 + k_off, props_a) : esimd_simd<uint16_t, 64>(0);
        d2 = ok2 ? esimd::block_load<uint16_t, 64>(a_ptr2 + k_off, props_a) : esimd_simd<uint16_t, 64>(0);
        d3 = ok3 ? esimd::block_load<uint16_t, 64>(a_ptr3 + k_off, props_a) : esimd_simd<uint16_t, 64>(0);
    };
    auto load_w = [&](int kt, esimd_simd<uint8_t, 32>& d0, esimd_simd<uint8_t, 32>& d1,
                      esimd_simd<uint8_t, 32>& d2, esimd_simd<uint8_t, 32>& d3,
                      uint32_t& c0l, uint32_t& c1l, uint32_t& c2l, uint32_t& c3l,
                      uint32_t& c0h, uint32_t& c1h, uint32_t& c2h, uint32_t& c3h) SYCL_ESIMD_FUNCTION {
        const size_t b_off = static_cast<size_t>(kt) << 5;
        auto u0 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr0 + b_off), props_w);
        auto u1 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr1 + b_off), props_w);
        auto u2 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr2 + b_off), props_w);
        auto u3 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr3 + b_off), props_w);
        d0 = u0.template bit_cast_view<uint8_t>().read();
        d1 = u1.template bit_cast_view<uint8_t>().read();
        d2 = u2.template bit_cast_view<uint8_t>().read();
        d3 = u3.template bit_cast_view<uint8_t>().read();
        load_scale_pair(s_ptr0, kt, c0l, c0h);
        load_scale_pair(s_ptr1, kt, c1l, c1h);
        load_scale_pair(s_ptr2, kt, c2l, c2h);
        load_scale_pair(s_ptr3, kt, c3l, c3h);
    };

    auto store_k16 = [&](int buf, int ks) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
        const int ak_off = ks * 16;
        esimd_simd<uint16_t, 64> ak;
        ak.template select<16, 1>(0)  = a0.template select<16, 1>(ak_off);
        ak.template select<16, 1>(16) = a1.template select<16, 1>(ak_off);
        ak.template select<16, 1>(32) = a2.template select<16, 1>(ak_off);
        ak.template select<16, 1>(48) = a3.template select<16, 1>(ak_off);
        esimd::slm_block_store<uint16_t, 64>(base + a_slm_store_off, ak);

        const int wb_off = ks * 8;
        esimd_simd<uint8_t, 32> raw32;
        raw32.template select<8, 1>(0)  = w0.template select<8, 1>(wb_off);
        raw32.template select<8, 1>(8)  = w1.template select<8, 1>(wb_off);
        raw32.template select<8, 1>(16) = w2.template select<8, 1>(wb_off);
        raw32.template select<8, 1>(24) = w3.template select<8, 1>(wb_off);
        const bool hi = (ks >= 2);
        esimd_simd<uint32_t, 32> p32 = dequant_mxfp4_32bytes_to_bf16_pairs_e(
            raw32, hi ? e0h : e0l, hi ? e1h : e1l, hi ? e2h : e2l, hi ? e3h : e3l);
        const int b_slm = base + b_slm_tile_base;
#pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
            esimd_simd<uint32_t, 4> four = p32.template select<4, 8>(kp).read();
            esimd::slm_block_store<uint32_t, 4>(b_slm + kp * 32, four);
        }
    };

    esimd_simd<float, 64> acc00(0.0f), acc01(0.0f), acc02(0.0f), acc03(0.0f);
    esimd_simd<float, 64> acc10(0.0f), acc11(0.0f), acc12(0.0f), acc13(0.0f);
    esimd_simd<bf16, 64> sa0, sa1;
    esimd_simd<bf16, 128> sb0, sb1, sb2, sb3;

    auto load_slm_ops = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
        sa0 = esimd::slm_block_load<bf16, 64>(base + a_read_off0);
        sa1 = esimd::slm_block_load<bf16, 64>(base + a_read_off1);
        sb0 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 0 * kBOpBytes);
        sb1 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 1 * kBOpBytes);
        sb2 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 2 * kBOpBytes);
        sb3 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 3 * kBOpBytes);
    };

    auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
        acc00 = esimd::xmx::dpasw<8, 8, float>(acc00, sb0, sa0);
        acc10 = esimd::xmx::dpasw<8, 8, float>(acc10, sb0, sa1);
        acc01 = esimd::xmx::dpasw<8, 8, float>(acc01, sb1, sa0);
        acc11 = esimd::xmx::dpasw<8, 8, float>(acc11, sb1, sa1);
        acc02 = esimd::xmx::dpasw<8, 8, float>(acc02, sb2, sa0);
        acc12 = esimd::xmx::dpasw<8, 8, float>(acc12, sb2, sa1);
        acc03 = esimd::xmx::dpasw<8, 8, float>(acc03, sb3, sa0);
        acc13 = esimd::xmx::dpasw<8, 8, float>(acc13, sb3, sa1);
    };

    load_a(0, a0, a1, a2, a3);
    load_w(0, w0, w1, w2, w3, e0l, e1l, e2l, e3l, e0h, e1h, e2h, e3h);
    store_k16(0, 0);
    mx_slm_fence_group();
    esimd::barrier();
    load_slm_ops(0);
    store_k16(1, 1);
    mx_slm_fence_group();
    mx_sbar_signal();

    for (int kt = 0; kt < nk; ++kt) {
        compute_ops();
        if (kt + 1 < nk) load_a(kt + 1, na0, na1, na2, na3);
        mx_sbar_wait();
        load_slm_ops(1);
        store_k16(0, 2);
        mx_slm_fence_group();
        mx_sbar_signal();

        compute_ops();
        if (kt + 1 < nk) load_w(kt + 1, nw0, nw1, nw2, nw3, ne0l, ne1l, ne2l, ne3l, ne0h, ne1h, ne2h, ne3h);
        mx_sbar_wait();
        load_slm_ops(0);
        store_k16(1, 3);
        mx_slm_fence_group();
        mx_sbar_signal();

        compute_ops();
        if (kt + 1 < nk) {
            a0 = na0; a1 = na1; a2 = na2; a3 = na3;
            w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
            e0l = ne0l; e1l = ne1l; e2l = ne2l; e3l = ne3l;
            e0h = ne0h; e1h = ne1h; e2h = ne2h; e3h = ne3h;
        }
        mx_sbar_wait();
        load_slm_ops(1);
        if (kt + 1 < nk) {
            store_k16(0, 0);
            mx_slm_fence_group();
            mx_sbar_signal();
            compute_ops();
            mx_sbar_wait();
            load_slm_ops(0);
            store_k16(1, 1);
            mx_slm_fence_group();
            mx_sbar_signal();
        } else {
            compute_ops();
        }
    }

    const int row0 = m_base + tid_m * 16;
    const int col0 = n_base + tid_n * 32;
    if (col0 >= N) return;
    const bool c_aligned64 = ((reinterpret_cast<uintptr_t>(C) & 63u) == 0);
    const bool c_aligned_epi = (EpilogueMode == 1)
        ? c_aligned64
        : ((reinterpret_cast<uintptr_t>(C) & 31u) == 0);
    const bool vec_ok_bf16_32 = ((N & 31) == 0) && (col0 + 32 <= N) && c_aligned64;

    auto store_block8 = [&](int r_base,
                            esimd_simd<float, 64>& c0, esimd_simd<float, 64>& c1,
                            esimd_simd<float, 64>& c2, esimd_simd<float, 64>& c3) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = r_base + m;
            if (r >= m_end) continue;
            if constexpr (EpilogueMode == 0) {
                esimd_simd<bf16, 32> out32;
                out32.template select<8, 1>(0)  = esimd::convert<bf16>(c0.template select<8, 1>(m * 8).read());
                out32.template select<8, 1>(8)  = esimd::convert<bf16>(c1.template select<8, 1>(m * 8).read());
                out32.template select<8, 1>(16) = esimd::convert<bf16>(c2.template select<8, 1>(m * 8).read());
                out32.template select<8, 1>(24) = esimd::convert<bf16>(c3.template select<8, 1>(m * 8).read());
                bf16* Cb = static_cast<bf16*>(C);
                if (vec_ok_bf16_32) {
                    constexpr esimd::properties props_st64{
                        esimd::alignment<64>,
                        esimd::cache_hint_L1<esimd::cache_hint::write_back>,
                        esimd::cache_hint_L2<esimd::cache_hint::write_back>};
                    esimd::block_store<bf16, 32>(Cb + static_cast<size_t>(r) * N + col0, out32, props_st64);
                } else {
                    for (int j = 0; j < 32 && col0 + j < N; ++j) {
                        Cb[static_cast<size_t>(r) * N + col0 + j] = out32[j];
                    }
                }
            } else {
                esimd_simd<float, 16> lo, hi;
                lo.template select<8, 1>(0) = c0.template select<8, 1>(m * 8);
                lo.template select<8, 1>(8) = c1.template select<8, 1>(m * 8);
                hi.template select<8, 1>(0) = c2.template select<8, 1>(m * 8);
                hi.template select<8, 1>(8) = c3.template select<8, 1>(m * 8);
                store_mxfp4_row_epi<EpilogueMode>(C, r, col0,      N, lo, ((N & 15) == 0) && (col0 + 16 <= N) && c_aligned_epi, clamp_scale);
                store_mxfp4_row_epi<EpilogueMode>(C, r, col0 + 16, N, hi, ((N & 15) == 0) && (col0 + 32 <= N) && c_aligned_epi, clamp_scale);
            }
        }
    };
    store_block8(row0,     acc00, acc01, acc02, acc03);
    store_block8(row0 + 8, acc10, acc11, acc12, acc13);
}

// 64x128 BK=64 WG=32 GRF=256 (12 KB SLM, 2x2 dpasw<8,8>)
template <int EpilogueMode>
SYCL_ESIMD_FUNCTION inline void esimd_mxfp4_xmx_64x128_tile(
    int tid,
    const bf16* A,
    const uint8_t* W_packed,
    const uint8_t* scales,
    void* C,
    int m_base, int m_end,
    int n_base, int N, int K,
    float clamp_scale) {
    constexpr int kBM = 64;
    constexpr int kBN = 128;
    constexpr int kDpasK = 16;
    constexpr int kBNtiles = kBN / 8;                    // 16
    constexpr int kBOpBytes = 256;                       // 16 * 8 * 2
    constexpr int kABufBytes = kBM * kDpasK * 2;         // 2048
    constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 4096
    constexpr int kStageBytes = kABufBytes + kBBufBytes; // 6144

    const int tid_m = tid >> 3;    // 0..3
    const int tid_n = tid & 7;     // 0..7
    const int lane_half = tid & 1; // 0..1

    const int a_read_off0 = tid_m * 512 + lane_half * 128;
    const int a_read_off1 = a_read_off0 + 256;
    const int b_ntile = tid >> 1;  // 0..15
    const int b_half = tid & 1;    // 0..1
    const int b_col0 = n_base + b_ntile * 8 + b_half * 4;
    const int b_slm_tile_base = kABufBytes + b_ntile * kBOpBytes + b_half * 16;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t half_k = static_cast<size_t>(K >> 1);
    const size_t num_groups = static_cast<size_t>(K >> 5);
    const int nk = K >> 6;

    auto clamp_n = [&](int c) SYCL_ESIMD_FUNCTION { return (c < N) ? c : (N - 1); };
    const int r0 = m_base + tid * 2;
    const int r1 = r0 + 1;
    const bool r0_ok = (r0 < m_end);
    const bool r1_ok = (r1 < m_end);
    const uint16_t* a_u16 = reinterpret_cast<const uint16_t*>(A);
    const uint16_t* a_ptr0 = a_u16 + static_cast<size_t>(r0_ok ? r0 : (m_end - 1)) * k_stride;
    const uint16_t* a_ptr1 = a_u16 + static_cast<size_t>(r1_ok ? r1 : (m_end - 1)) * k_stride;

    const int gn0 = clamp_n(b_col0 + 0), gn1 = clamp_n(b_col0 + 1);
    const int gn2 = clamp_n(b_col0 + 2), gn3 = clamp_n(b_col0 + 3);
    const uint8_t* w_ptr0 = W_packed + static_cast<size_t>(gn0) * half_k;
    const uint8_t* w_ptr1 = W_packed + static_cast<size_t>(gn1) * half_k;
    const uint8_t* w_ptr2 = W_packed + static_cast<size_t>(gn2) * half_k;
    const uint8_t* w_ptr3 = W_packed + static_cast<size_t>(gn3) * half_k;
    const uint8_t* s_ptr0 = scales + static_cast<size_t>(gn0) * num_groups;
    const uint8_t* s_ptr1 = scales + static_cast<size_t>(gn1) * num_groups;
    const uint8_t* s_ptr2 = scales + static_cast<size_t>(gn2) * num_groups;
    const uint8_t* s_ptr3 = scales + static_cast<size_t>(gn3) * num_groups;

    constexpr esimd::properties props_a{
        esimd::alignment<16>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<uint16_t, 64> a0, a1, na0, na1;
    esimd_simd<uint8_t, 32> w0, w1, w2, w3, nw0, nw1, nw2, nw3;
    uint32_t e0l = 0, e1l = 0, e2l = 0, e3l = 0, e0h = 0, e1h = 0, e2h = 0, e3h = 0;
    uint32_t ne0l = 0, ne1l = 0, ne2l = 0, ne3l = 0, ne0h = 0, ne1h = 0, ne2h = 0, ne3h = 0;

    auto load_a = [&](int kt, esimd_simd<uint16_t, 64>& d0, esimd_simd<uint16_t, 64>& d1) SYCL_ESIMD_FUNCTION {
        const size_t k_off = static_cast<size_t>(kt) << 6;
        d0 = r0_ok ? esimd::block_load<uint16_t, 64>(a_ptr0 + k_off, props_a) : esimd_simd<uint16_t, 64>(0);
        d1 = r1_ok ? esimd::block_load<uint16_t, 64>(a_ptr1 + k_off, props_a) : esimd_simd<uint16_t, 64>(0);
    };
    auto load_w = [&](int kt, esimd_simd<uint8_t, 32>& d0, esimd_simd<uint8_t, 32>& d1,
                      esimd_simd<uint8_t, 32>& d2, esimd_simd<uint8_t, 32>& d3,
                      uint32_t& c0l, uint32_t& c1l, uint32_t& c2l, uint32_t& c3l,
                      uint32_t& c0h, uint32_t& c1h, uint32_t& c2h, uint32_t& c3h) SYCL_ESIMD_FUNCTION {
        const size_t b_off = static_cast<size_t>(kt) << 5;
        auto u0 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr0 + b_off), props_w);
        auto u1 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr1 + b_off), props_w);
        auto u2 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr2 + b_off), props_w);
        auto u3 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr3 + b_off), props_w);
        d0 = u0.template bit_cast_view<uint8_t>().read();
        d1 = u1.template bit_cast_view<uint8_t>().read();
        d2 = u2.template bit_cast_view<uint8_t>().read();
        d3 = u3.template bit_cast_view<uint8_t>().read();
        load_scale_pair(s_ptr0, kt, c0l, c0h);
        load_scale_pair(s_ptr1, kt, c1l, c1h);
        load_scale_pair(s_ptr2, kt, c2l, c2h);
        load_scale_pair(s_ptr3, kt, c3l, c3h);
    };

    auto store_k16 = [&](int buf, int ks) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
        const int ak_off = ks * 16;
        esimd_simd<uint16_t, 32> ak;
        ak.template select<16, 1>(0)  = a0.template select<16, 1>(ak_off);
        ak.template select<16, 1>(16) = a1.template select<16, 1>(ak_off);
        esimd::slm_block_store<uint16_t, 32>(base + tid * 64, ak);

        const int wb_off = ks * 8;
        esimd_simd<uint8_t, 32> raw32;
        raw32.template select<8, 1>(0)  = w0.template select<8, 1>(wb_off);
        raw32.template select<8, 1>(8)  = w1.template select<8, 1>(wb_off);
        raw32.template select<8, 1>(16) = w2.template select<8, 1>(wb_off);
        raw32.template select<8, 1>(24) = w3.template select<8, 1>(wb_off);
        const bool hi = (ks >= 2);
        esimd_simd<uint32_t, 32> p32 = dequant_mxfp4_32bytes_to_bf16_pairs_e(
            raw32, hi ? e0h : e0l, hi ? e1h : e1l, hi ? e2h : e2l, hi ? e3h : e3l);
        const int b_slm = base + b_slm_tile_base;
#pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
            esimd_simd<uint32_t, 4> four = p32.template select<4, 8>(kp).read();
            esimd::slm_block_store<uint32_t, 4>(b_slm + kp * 32, four);
        }
    };

    esimd_simd<float, 64> acc00(0.0f), acc10(0.0f), acc01(0.0f), acc11(0.0f);
    esimd_simd<bf16, 64> sa0, sa1;
    esimd_simd<bf16, 128> sb0, sb1;
    const int sb0_off = kABufBytes + (tid_n * 2 + 0) * kBOpBytes;
    const int sb1_off = kABufBytes + (tid_n * 2 + 1) * kBOpBytes;

    auto load_slm_ops = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
        sa0 = esimd::slm_block_load<bf16, 64>(base + a_read_off0);
        sa1 = esimd::slm_block_load<bf16, 64>(base + a_read_off1);
        sb0 = esimd::slm_block_load<bf16, 128>(base + sb0_off);
        sb1 = esimd::slm_block_load<bf16, 128>(base + sb1_off);
    };
    auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
        acc00 = esimd::xmx::dpasw<8, 8, float>(acc00, sb0, sa0);
        acc10 = esimd::xmx::dpasw<8, 8, float>(acc10, sb0, sa1);
        acc01 = esimd::xmx::dpasw<8, 8, float>(acc01, sb1, sa0);
        acc11 = esimd::xmx::dpasw<8, 8, float>(acc11, sb1, sa1);
    };

    load_a(0, a0, a1);
    load_w(0, w0, w1, w2, w3, e0l, e1l, e2l, e3l, e0h, e1h, e2h, e3h);
    store_k16(0, 0);
    mx_slm_fence_group();
    esimd::barrier();
    load_slm_ops(0);
    store_k16(1, 1);
    mx_slm_fence_group();
    mx_sbar_signal();

    for (int kt = 0; kt < nk; ++kt) {
        compute_ops();
        if (kt + 1 < nk) load_a(kt + 1, na0, na1);
        mx_sbar_wait();
        load_slm_ops(1);
        store_k16(0, 2);
        mx_slm_fence_group();
        mx_sbar_signal();

        compute_ops();
        if (kt + 1 < nk) load_w(kt + 1, nw0, nw1, nw2, nw3, ne0l, ne1l, ne2l, ne3l, ne0h, ne1h, ne2h, ne3h);
        mx_sbar_wait();
        load_slm_ops(0);
        store_k16(1, 3);
        mx_slm_fence_group();
        mx_sbar_signal();

        compute_ops();
        if (kt + 1 < nk) {
            a0 = na0; a1 = na1;
            w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
            e0l = ne0l; e1l = ne1l; e2l = ne2l; e3l = ne3l;
            e0h = ne0h; e1h = ne1h; e2h = ne2h; e3h = ne3h;
        }
        mx_sbar_wait();
        load_slm_ops(1);
        if (kt + 1 < nk) {
            store_k16(0, 0);
            mx_slm_fence_group();
            mx_sbar_signal();
            compute_ops();
            mx_sbar_wait();
            load_slm_ops(0);
            store_k16(1, 1);
            mx_slm_fence_group();
            mx_sbar_signal();
        } else {
            compute_ops();
        }
    }

    const int out_row0 = m_base + tid_m * 16;
    const int out_col0 = n_base + tid_n * 16;
    if (out_col0 >= N) return;
    const bool c_aligned = (EpilogueMode == 1)
        ? ((reinterpret_cast<uintptr_t>(C) & 63u) == 0)
        : ((reinterpret_cast<uintptr_t>(C) & 31u) == 0);
    const bool vec_ok = ((N & 15) == 0) && (out_col0 + 16 <= N) && c_aligned;

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int r_a = out_row0 + m;
        if (r_a < m_end) {
            esimd_simd<float, 16> row16;
            row16.template select<8, 1>(0) = acc00.template select<8, 1>(m * 8);
            row16.template select<8, 1>(8) = acc01.template select<8, 1>(m * 8);
            store_mxfp4_row_epi<EpilogueMode>(C, r_a, out_col0, N, row16, vec_ok, clamp_scale);
        }
        const int r_b = out_row0 + 8 + m;
        if (r_b < m_end) {
            esimd_simd<float, 16> row16;
            row16.template select<8, 1>(0) = acc10.template select<8, 1>(m * 8);
            row16.template select<8, 1>(8) = acc11.template select<8, 1>(m * 8);
            store_mxfp4_row_epi<EpilogueMode>(C, r_b, out_col0, N, row16, vec_ok, clamp_scale);
        }
    }
}

// 64x64 BK=64 WG=32 GRF=256 (8 KB SLM, 1x2 dpasw<8,8>) - ideal for narrow N (e.g. W2 N=768)
template <int EpilogueMode>
SYCL_ESIMD_FUNCTION inline void esimd_mxfp4_xmx_64x64_tile(
    int tid,
    const bf16* A,
    const uint8_t* W_packed,
    const uint8_t* scales,
    void* C,
    int m_base, int m_end,
    int n_base, int N, int K,
    float clamp_scale) {
    constexpr int kBM = 64;
    constexpr int kBN = 64;
    constexpr int kDpasK = 16;
    constexpr int kBNtiles = kBN / 8;                    // 8
    constexpr int kBOpBytes = 256;                       // 16 * 8 * 2
    constexpr int kABufBytes = kBM * kDpasK * 2;         // 2048
    constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 2048
    constexpr int kStageBytes = kABufBytes + kBBufBytes; // 4096

    const int tid_m = tid >> 2;    // 0..7
    const int tid_n = tid & 3;     // 0..3
    const int lane_half = tid & 1; // 0..1

    const int a_read_off = tid_m * 256 + lane_half * 128;
    const int b_ntile = tid >> 2;     // 0..7
    const int b_q = tid & 3;          // 0..3 (2 cols each -> 8 cols/ntile)
    const int b_col0 = n_base + b_ntile * 8 + b_q * 2;
    const int b_slm_tile_base = kABufBytes + b_ntile * kBOpBytes + b_q * 8;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t half_k = static_cast<size_t>(K >> 1);
    const size_t num_groups = static_cast<size_t>(K >> 5);
    const int nk = K >> 6;

    auto clamp_n = [&](int c) SYCL_ESIMD_FUNCTION { return (c < N) ? c : (N - 1); };
    const int r0 = m_base + tid * 2;
    const int r1 = r0 + 1;
    const bool r0_ok = (r0 < m_end);
    const bool r1_ok = (r1 < m_end);
    const uint16_t* a_u16 = reinterpret_cast<const uint16_t*>(A);
    const uint16_t* a_ptr0 = a_u16 + static_cast<size_t>(r0_ok ? r0 : (m_end - 1)) * k_stride;
    const uint16_t* a_ptr1 = a_u16 + static_cast<size_t>(r1_ok ? r1 : (m_end - 1)) * k_stride;

    const int gn0 = clamp_n(b_col0 + 0), gn1 = clamp_n(b_col0 + 1);
    const uint8_t* w_ptr0 = W_packed + static_cast<size_t>(gn0) * half_k;
    const uint8_t* w_ptr1 = W_packed + static_cast<size_t>(gn1) * half_k;
    const uint8_t* s_ptr0 = scales + static_cast<size_t>(gn0) * num_groups;
    const uint8_t* s_ptr1 = scales + static_cast<size_t>(gn1) * num_groups;

    constexpr esimd::properties props_a{
        esimd::alignment<16>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<uint16_t, 64> a0, a1, na0, na1;
    esimd_simd<uint8_t, 32> w0, w1, nw0, nw1;
    uint32_t e0l = 0, e1l = 0, e0h = 0, e1h = 0;
    uint32_t ne0l = 0, ne1l = 0, ne0h = 0, ne1h = 0;

    auto load_a = [&](int kt, esimd_simd<uint16_t, 64>& d0, esimd_simd<uint16_t, 64>& d1) SYCL_ESIMD_FUNCTION {
        const size_t k_off = static_cast<size_t>(kt) << 6;
        d0 = r0_ok ? esimd::block_load<uint16_t, 64>(a_ptr0 + k_off, props_a) : esimd_simd<uint16_t, 64>(0);
        d1 = r1_ok ? esimd::block_load<uint16_t, 64>(a_ptr1 + k_off, props_a) : esimd_simd<uint16_t, 64>(0);
    };
    auto load_w = [&](int kt, esimd_simd<uint8_t, 32>& d0, esimd_simd<uint8_t, 32>& d1,
                      uint32_t& c0l, uint32_t& c1l, uint32_t& c0h, uint32_t& c1h) SYCL_ESIMD_FUNCTION {
        const size_t b_off = static_cast<size_t>(kt) << 5;
        auto u0 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr0 + b_off), props_w);
        auto u1 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr1 + b_off), props_w);
        d0 = u0.template bit_cast_view<uint8_t>().read();
        d1 = u1.template bit_cast_view<uint8_t>().read();
        load_scale_pair(s_ptr0, kt, c0l, c0h);
        load_scale_pair(s_ptr1, kt, c1l, c1h);
    };

    auto store_k16 = [&](int buf, int ks) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
        const int ak_off = ks * 16;
        esimd_simd<uint16_t, 32> ak;
        ak.template select<16, 1>(0)  = a0.template select<16, 1>(ak_off);
        ak.template select<16, 1>(16) = a1.template select<16, 1>(ak_off);
        esimd::slm_block_store<uint16_t, 32>(base + tid * 64, ak);

        const int wb_off = ks * 8;
        esimd_simd<uint8_t, 16> raw16;
        raw16.template select<8, 1>(0) = w0.template select<8, 1>(wb_off);
        raw16.template select<8, 1>(8) = w1.template select<8, 1>(wb_off);
        const bool hi = (ks >= 2);
        esimd_simd<uint32_t, 16> p16 =
            dequant_mxfp4_16bytes_to_bf16_pairs_e(raw16, hi ? e0h : e0l, hi ? e1h : e1l);
        const int b_slm = base + b_slm_tile_base;
#pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
            esimd_simd<uint32_t, 2> two;
            two[0] = p16[kp];
            two[1] = p16[8 + kp];
            esimd::slm_block_store<uint32_t, 2>(b_slm + kp * 32, two);
        }
    };

    esimd_simd<float, 64> acc0(0.0f), acc1(0.0f);
    esimd_simd<bf16, 64> sa;
    esimd_simd<bf16, 128> sb0, sb1;
    const int sb0_off = kABufBytes + (tid_n * 2 + 0) * kBOpBytes;
    const int sb1_off = kABufBytes + (tid_n * 2 + 1) * kBOpBytes;

    auto load_slm_ops = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
        sa  = esimd::slm_block_load<bf16, 64>(base + a_read_off);
        sb0 = esimd::slm_block_load<bf16, 128>(base + sb0_off);
        sb1 = esimd::slm_block_load<bf16, 128>(base + sb1_off);
    };
    auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
        acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, sb0, sa);
        acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, sb1, sa);
    };

    load_a(0, a0, a1);
    load_w(0, w0, w1, e0l, e1l, e0h, e1h);
    store_k16(0, 0);
    mx_slm_fence_group();
    esimd::barrier();
    load_slm_ops(0);
    store_k16(1, 1);
    mx_slm_fence_group();
    mx_sbar_signal();

    for (int kt = 0; kt < nk; ++kt) {
        compute_ops();
        if (kt + 1 < nk) load_a(kt + 1, na0, na1);
        mx_sbar_wait();
        load_slm_ops(1);
        store_k16(0, 2);
        mx_slm_fence_group();
        mx_sbar_signal();

        compute_ops();
        if (kt + 1 < nk) load_w(kt + 1, nw0, nw1, ne0l, ne1l, ne0h, ne1h);
        mx_sbar_wait();
        load_slm_ops(0);
        store_k16(1, 3);
        mx_slm_fence_group();
        mx_sbar_signal();

        compute_ops();
        if (kt + 1 < nk) {
            a0 = na0; a1 = na1;
            w0 = nw0; w1 = nw1;
            e0l = ne0l; e1l = ne1l; e0h = ne0h; e1h = ne1h;
        }
        mx_sbar_wait();
        load_slm_ops(1);
        if (kt + 1 < nk) {
            store_k16(0, 0);
            mx_slm_fence_group();
            mx_sbar_signal();
            compute_ops();
            mx_sbar_wait();
            load_slm_ops(0);
            store_k16(1, 1);
            mx_slm_fence_group();
            mx_sbar_signal();
        } else {
            compute_ops();
        }
    }

    const int out_row0 = m_base + tid_m * 8;
    const int out_col0 = n_base + tid_n * 16;
    if (out_col0 >= N) return;
    const bool c_aligned = (EpilogueMode == 1)
        ? ((reinterpret_cast<uintptr_t>(C) & 63u) == 0)
        : ((reinterpret_cast<uintptr_t>(C) & 31u) == 0);
    const bool vec_ok = ((N & 15) == 0) && (out_col0 + 16 <= N) && c_aligned;

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int r = out_row0 + m;
        if (r < m_end) {
            esimd_simd<float, 16> row16;
            row16.template select<8, 1>(0) = acc0.template select<8, 1>(m * 8);
            row16.template select<8, 1>(8) = acc1.template select<8, 1>(m * 8);
            store_mxfp4_row_epi<EpilogueMode>(C, r, out_col0, N, row16, vec_ok, clamp_scale);
        }
    }
}

template <int BM, int BN, bool OutF32>
struct EsimdMxfp4GemmDpaswKernel {
    static constexpr int kWg = 32;
    static constexpr int kSlmBytes =
        (BM == 128 && BN == 128) ? 16384 :
        ((BM == 64 && BN == 128) ? 12288 : 8192);

    const bf16* A;
    const uint8_t* W_packed;
    const uint8_t* scales;
    void* C;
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
        esimd::slm_init<kSlmBytes>();
        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int swz_band = swizzle * grid_n;
        const int bm = (swizzle == 1)
                           ? (gid / grid_n)
                           : ((gid / swz_band) * swizzle + (gid % swz_band) % swizzle);
        const int bn = (swizzle == 1)
                           ? (gid % grid_n)
                           : ((gid % swz_band) / swizzle);
        constexpr int kEpi = OutF32 ? 1 : 0;
        if constexpr (BM == 128 && BN == 128) {
            esimd_mxfp4_xmx_128x128_tile<kEpi>(
                tid, A, W_packed, scales, C, bm * BM, M, bn * BN, N, K, 16.0f);
        } else if constexpr (BM == 64 && BN == 128) {
            esimd_mxfp4_xmx_64x128_tile<kEpi>(
                tid, A, W_packed, scales, C, bm * BM, M, bn * BN, N, K, 16.0f);
        } else {
            esimd_mxfp4_xmx_64x64_tile<kEpi>(
                tid, A, W_packed, scales, C, bm * BM, M, bn * BN, N, K, 16.0f);
        }
    }
};

// Generic SYCL SG16 fallback for GEMM when K % 64 != 0 (K % 32 == 0) or unaligned ptrs.
template <bool OutF32>
struct GemmMxfp4FallbackKernel {
    const bf16* A;
    const uint8_t* W_packed;
    const uint8_t* scales;
    void* C;
    int M;
    int N;
    int K;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t row_col = static_cast<size_t>(it.get_group(0)) * 16u + static_cast<size_t>(sg_id);
        const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
        if (row_col >= total) return;
        const int m = static_cast<int>(row_col / static_cast<size_t>(N));
        const int n = static_cast<int>(row_col - static_cast<size_t>(m) * static_cast<size_t>(N));

        const bf16* a_row = A + static_cast<size_t>(m) * K;
        const uint8_t* w_row = W_packed + static_cast<size_t>(n) * (K >> 1);
        const uint8_t* s_row = scales + static_cast<size_t>(n) * (K >> 5);
        float acc = 0.0f;
        for (int k = lane * 2; k < K; k += 32) {
            const float sc = decode_e8m0_dev(s_row[k >> 5]);
            const uint8_t b = w_row[k >> 1];
            const float w0 = decode_fp4_e2m1_scalar(b & 0xFu) * sc;
            const float w1 = decode_fp4_e2m1_scalar((b >> 4) & 0xFu) * sc;
            acc += w0 * static_cast<float>(a_row[k]) + w1 * static_cast<float>(a_row[k + 1]);
        }
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) {
            const size_t oi = static_cast<size_t>(m) * N + n;
            if constexpr (OutF32) static_cast<float*>(C)[oi] = sum;
            else static_cast<bf16*>(C)[oi] = bf16(sum);
        }
    }
};

// ============================================================
// 4. Dispatched & Device-Routed MoE MXFP4 W1 (+ clamped_relu2) & W2 (-> F32)
//    - 128 B (K % 256 == 0) software-pipelined loads with batched 8B scale loads!
//    - Pure integer E2M1 * E8M0 -> FP32 decode in normal range.
//    - Optional KSplit for high occupancy on small dispatches (e.g. W2 d=1..10).
// ============================================================

SYCL_ESIMD_FUNCTION inline float mxfp4_dot_row_fast256(
    const uint8_t* w_row, const uint8_t* s_row, const bf16* x_row,
    int b_start, int b_end) {
    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_s8{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<float, 32> acc(0.0f);
    for (int b = b_start; b < b_end; ++b) {
        const int k_blk = b << 8;
        auto wu = esimd::block_load<uint32_t, 32>(
            reinterpret_cast<const uint32_t*>(w_row + (b << 7)), props_w64);
        esimd_simd<uint8_t, 128> wb = wu.template bit_cast_view<uint8_t>().read();
        esimd_simd<uint8_t, 8> sb = esimd::block_load<uint8_t, 8>(s_row + (b << 3), props_s8);
        esimd_simd<float, 8> scv = decode_e8m0_vec8(sb);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k = k_blk + (sub << 6);
            esimd_simd<uint8_t, 32> raw = wb.template select<32, 1>(sub * 32).read();
            esimd_simd<bf16, 64> x64 = esimd::block_load<bf16, 64>(x_row + k, props_x64);
            esimd_simd<float, 32> xe = esimd::convert<float>(x64.template select<32, 2>(0).read());
            esimd_simd<float, 32> xo = esimd::convert<float>(x64.template select<32, 2>(1).read());
            mac_mxfp4_32bytes_bf16_x(acc, raw, xe, xo,
                                     static_cast<float>(scv[sub * 2 + 0]),
                                     static_cast<float>(scv[sub * 2 + 1]));
        }
    }
    return reduce_simd32(acc) * 16384.0f;
}

SYCL_ESIMD_FUNCTION inline float mxfp4_dot_row_generic64(
    const uint8_t* w_row, const uint8_t* s_row, const bf16* x_row, int K) {
    constexpr esimd::properties props_w32{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x32{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<float, 32> acc(0.0f);
    for (int k = 0; k < K; k += 64) {
        auto wu = esimd::block_load<uint32_t, 8>(
            reinterpret_cast<const uint32_t*>(w_row + (k >> 1)), props_w32);
        esimd_simd<uint8_t, 32> raw = wu.template bit_cast_view<uint8_t>().read();
        const int gi = k >> 5;
        const float sc0 = decode_e8m0_dev(s_row[gi]);
        const float sc1 = decode_e8m0_dev(s_row[gi + 1]);
        esimd_simd<bf16, 64> x64 = esimd::block_load<bf16, 64>(x_row + k, props_x32);
        esimd_simd<float, 32> xe = esimd::convert<float>(x64.template select<32, 2>(0).read());
        esimd_simd<float, 32> xo = esimd::convert<float>(x64.template select<32, 2>(1).read());
        mac_mxfp4_32bytes_bf16_x(acc, raw, xe, xo, sc0, sc1);
    }
    return reduce_simd32(acc) * 16384.0f;
}

template <int KSplit, bool Routed>
SYCL_ESIMD_FUNCTION inline void run_moe_w1_body(
    sycl::nd_item<1> it,
    const MoeMxfp4SlotDesc* slots,
    const int* idx_a, const int* idx_b,
    const bf16* x, bf16* h,
    int num_items, int aux_k, int L, int Eh, float clamp_scale) {
    constexpr int kRowsPerWg = (KSplit == 1) ? 32 : (32 / KSplit);
    constexpr int kWg = 32;
    constexpr int kSlmBytes = (KSplit > 1) ? (kWg * 4) : 0;
    if constexpr (KSplit > 1) esimd::slm_init<kSlmBytes>();
    const int lid = static_cast<int>(it.get_local_linear_id());
    const int num_disp = Routed ? (num_items * aux_k) : num_items;

    const int local_row = lid / KSplit;
    const int k_tid = lid % KSplit;
    const size_t row_gid = static_cast<size_t>(it.get_group(0)) * kRowsPerWg + local_row;
    const size_t total = static_cast<size_t>(num_disp) * static_cast<size_t>(Eh);
    bool valid = (row_gid < total);

    int d = 0, e_row = 0, slot_idx = -1, tok = 0;
    if (valid) {
        d = static_cast<int>(row_gid / static_cast<size_t>(Eh));
        e_row = static_cast<int>(row_gid - static_cast<size_t>(d) * static_cast<size_t>(Eh));
        if constexpr (Routed) {
            const int exp_id = idx_b[d];
            slot_idx = (exp_id >= 0) ? idx_a[exp_id] : -1;
            if (slot_idx < 0) valid = false;
            tok = d / aux_k;
        } else {
            slot_idx = idx_a[d];
            tok = idx_b[d];
            if (slot_idx < 0) valid = false;
        }
    }
    if constexpr (KSplit == 1) {
        if (!valid) return;
    }

    float part = 0.0f;
    if (valid) {
        const MoeMxfp4SlotDesc slot = slots[slot_idx];
        const uint8_t* w_row =
            reinterpret_cast<const uint8_t*>(slot.w1_weight) + static_cast<size_t>(e_row) * (L >> 1);
        const uint8_t* s_row = slot.w1_scales + static_cast<size_t>(e_row) * (L >> 5);
        const bf16* x_row = x + static_cast<size_t>(tok) * L;
        if ((L & 255) == 0) {
            const int total_blks = L >> 8;
            const int b_per_t = (total_blks + KSplit - 1) / KSplit;
            const int b_start = k_tid * b_per_t;
            const int b_end = std::min(total_blks, b_start + b_per_t);
            part = mxfp4_dot_row_fast256(w_row, s_row, x_row, b_start, b_end);
        } else if (k_tid == 0) {
            part = mxfp4_dot_row_generic64(w_row, s_row, x_row, L);
        }
    }

    if constexpr (KSplit == 1) {
        h[row_gid] = clamped_relu2_scalar(part, clamp_scale);
    } else {
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid * 4), part);
        esimd::barrier();
        if (valid && k_tid == 0) {
            float sum = part;
#pragma unroll
            for (int t = 1; t < KSplit; ++t) {
                sum += esimd::slm_scalar_load<float>(
                    static_cast<uint32_t>((local_row * KSplit + t) * 4));
            }
            h[row_gid] = clamped_relu2_scalar(sum, clamp_scale);
        }
    }
}

// Specialized zero-branch kernel for NemoChonk W1 (L == 768 = 3 x 256 K-elems).
// 1 thread computes 4 consecutive output rows (e_row0..e_row0+3) sharing every x64 load!
// Writes a single coalesced 8-byte bf16x4 store (4x fewer threads, reduces, exp2s, and stores).
// Uses integer (u16<<16) bf16->f32 to avoid IGC 2026.2 hf->f + mul:bf acc1 clobber bug.
template <bool Routed>
SYCL_ESIMD_FUNCTION inline void run_moe_w1_768_body(
    sycl::nd_item<1> it,
    const MoeMxfp4SlotDesc* slots,
    const int* idx_a, const int* idx_b,
    const bf16* x, bf16* h,
    int num_items, int aux_k, int Eh, float clamp_scale) {
    const int num_disp = Routed ? (num_items * aux_k) : num_items;
    const size_t q_eh = static_cast<size_t>(Eh >> 2);
    const size_t quad_gid = static_cast<size_t>(it.get_global_linear_id());
    if (quad_gid >= static_cast<size_t>(num_disp) * q_eh) return;

    const int d = static_cast<int>(quad_gid / q_eh);
    const int e_quad = static_cast<int>(quad_gid - static_cast<size_t>(d) * q_eh);
    const int e_row0 = e_quad << 2;
    int slot_idx = -1;
    int tok = 0;
    if constexpr (Routed) {
        const int exp_id = idx_b[d];
        slot_idx = (exp_id >= 0) ? idx_a[exp_id] : -1;
        if (slot_idx < 0) return;
        tok = d / aux_k;
    } else {
        slot_idx = idx_a[d];
        tok = idx_b[d];
        if (slot_idx < 0) return;
    }

    const MoeMxfp4SlotDesc slot = slots[slot_idx];
    const uint8_t* w_base =
        reinterpret_cast<const uint8_t*>(slot.w1_weight) + static_cast<size_t>(e_row0) * 384u;
    const uint8_t* s_base = slot.w1_scales + static_cast<size_t>(e_row0) * 24u;
    const bf16* x_row = x + static_cast<size_t>(tok) * 768u;

    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_s8{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<float, 32> acc[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[r] = 0.0f;

    for (int b = 0; b < 3; ++b) {
        const int k_blk = b << 8;
        const int w_off = b << 7;
        const int s_off = b << 3;
        esimd_simd<float, 32> xe[4];
        esimd_simd<float, 32> xo[4];
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            esimd_simd<bf16, 64> x64 = esimd::block_load<bf16, 64>(x_row + k_blk + (sub << 6), props_x64);
            esimd_simd<uint16_t, 64> x16 = x64.template bit_cast_view<uint16_t>().read();
            esimd_simd<uint32_t, 32> xue = esimd::convert<uint32_t>(x16.template select<32, 2>(0).read()) << uint32_t(16u);
            esimd_simd<uint32_t, 32> xuo = esimd::convert<uint32_t>(x16.template select<32, 2>(1).read()) << uint32_t(16u);
            xe[sub] = xue.template bit_cast_view<float>().read();
            xo[sub] = xuo.template bit_cast_view<float>().read();
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            esimd_simd<uint32_t, 32> wu = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(w_base + r * 384u + w_off), props_w64);
            esimd_simd<uint8_t, 128> wb = wu.template bit_cast_view<uint8_t>().read();
            esimd_simd<uint8_t, 8> sb = esimd::block_load<uint8_t, 8>(s_base + r * 24u + s_off, props_s8);
            esimd_simd<float, 8> scv = decode_e8m0_vec8(sb);
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                esimd_simd<uint8_t, 32> raw = wb.template select<32, 1>(sub * 32).read();
                esimd_simd<float, 32> p = decode_fp4_e2m1_scaled_m14<32>(raw & uint8_t(0xFu)) * xe[sub] +
                                          decode_fp4_e2m1_scaled_m14<32>(raw >> uint8_t(4)) * xo[sub];
                const float sc0 = static_cast<float>(scv[sub * 2 + 0]);
                const float sc1 = static_cast<float>(scv[sub * 2 + 1]);
                acc[r].template select<16, 1>(0)  += p.template select<16, 1>(0) * sc0;
                acc[r].template select<16, 1>(16) += p.template select<16, 1>(16) * sc1;
            }
        }
    }
    esimd_simd<bf16, 4> out4;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        out4[r] = clamped_relu2_scalar(reduce_simd32(acc[r]) * 16384.0f, clamp_scale);
    }
    esimd::block_store<bf16, 4>(h + (quad_gid << 2), out4);
}

template <int KSplit>
struct EsimdMoeMxfp4W1ExplicitKernel {
    static constexpr int kRowsPerWg = (KSplit == 1) ? 32 : (32 / KSplit);
    static constexpr int kWg = 32;
    const MoeMxfp4SlotDesc* slots;
    const int* selected_slots;
    const int* token_ids;
    const bf16* x;
    bf16* h;
    int num_dispatches;
    int L;
    int Eh;
    float clamp_scale;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (KSplit == 1) {
            if (L == 768 && (Eh & 3) == 0) {
                run_moe_w1_768_body<false>(it, slots, selected_slots, token_ids, x, h,
                                           num_dispatches, 0, Eh, clamp_scale);
                return;
            }
        }
        run_moe_w1_body<KSplit, false>(it, slots, selected_slots, token_ids, x, h,
                                       num_dispatches, 0, L, Eh, clamp_scale);
    }
};

template <int KSplit>
struct EsimdMoeMxfp4W1RoutedKernel {
    static constexpr int kRowsPerWg = (KSplit == 1) ? 32 : (32 / KSplit);
    static constexpr int kWg = 32;
    const MoeMxfp4SlotDesc* resident_slots;
    const int* layer_slot_map;
    const int* router_ids;
    const bf16* x;
    bf16* h;
    int num_tokens;
    int top_k;
    int L;
    int Eh;
    float clamp_scale;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (KSplit == 1) {
            if (L == 768 && (Eh & 3) == 0) {
                run_moe_w1_768_body<true>(it, resident_slots, layer_slot_map, router_ids, x, h,
                                          num_tokens, top_k, Eh, clamp_scale);
                return;
            }
        }
        run_moe_w1_body<KSplit, true>(it, resident_slots, layer_slot_map, router_ids, x, h,
                                      num_tokens, top_k, L, Eh, clamp_scale);
    }
};

template <int KSplit, bool Routed>
SYCL_ESIMD_FUNCTION inline void run_moe_w2_body(
    sycl::nd_item<1> it,
    const MoeMxfp4SlotDesc* slots,
    const int* idx_a, const int* idx_b, const int* idx_c,
    const bf16* h, float* out_acc,
    int num_items, int top_k, int Eh, int L) {
    constexpr int kRowsPerWg = (KSplit == 1) ? 32 : (32 / KSplit);
    constexpr int kWg = 32;
    constexpr int kSlmBytes = (KSplit > 1) ? (kWg * 4) : 0;
    if constexpr (KSplit > 1) esimd::slm_init<kSlmBytes>();
    const int lid = static_cast<int>(it.get_local_linear_id());
    const int local_row = lid / KSplit;
    const int k_tid = lid % KSplit;
    const size_t row_gid = static_cast<size_t>(it.get_group(0)) * kRowsPerWg + local_row;
    const int num_disp = Routed ? (num_items * top_k) : num_items;
    const size_t total = static_cast<size_t>(num_disp) * static_cast<size_t>(L);
    bool valid = (row_gid < total);

    int d = 0, l_row = 0, slot_idx = -1, r = 0, tok = 0;
    if (valid) {
        d = static_cast<int>(row_gid / static_cast<size_t>(L));
        l_row = static_cast<int>(row_gid - static_cast<size_t>(d) * static_cast<size_t>(L));
        if constexpr (Routed) {
            const int exp_id = idx_b[d];
            slot_idx = (exp_id >= 0) ? idx_a[exp_id] : -1;
            if (slot_idx < 0) valid = false;
            tok = d / top_k;
            r = d - tok * top_k;
        } else {
            slot_idx = idx_a[d];
            r = idx_b[d];
            tok = idx_c[d];
            if (slot_idx < 0) valid = false;
        }
    }
    if constexpr (KSplit == 1) {
        if (!valid) return;
    }

    float part = 0.0f;
    if (valid) {
        const MoeMxfp4SlotDesc slot = slots[slot_idx];
        const uint8_t* w_row =
            reinterpret_cast<const uint8_t*>(slot.w2_weight) + static_cast<size_t>(l_row) * (Eh >> 1);
        const uint8_t* s_row = slot.w2_scales + static_cast<size_t>(l_row) * (Eh >> 5);
        const bf16* h_row = h + static_cast<size_t>(d) * Eh;
        if ((Eh & 255) == 0) {
            const int total_blks = Eh >> 8;
            const int b_per_t = (total_blks + KSplit - 1) / KSplit;
            const int b_start = k_tid * b_per_t;
            const int b_end = std::min(total_blks, b_start + b_per_t);
            part = mxfp4_dot_row_fast256(w_row, s_row, h_row, b_start, b_end);
        } else if (k_tid == 0) {
            part = mxfp4_dot_row_generic64(w_row, s_row, h_row, Eh);
        }
    }

    if constexpr (KSplit == 1) {
        const size_t oi = (static_cast<size_t>(tok) * top_k + r) * L + l_row;
        out_acc[oi] = part;
    } else {
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid * 4), part);
        esimd::barrier();
        if (valid && k_tid == 0) {
            float sum = part;
#pragma unroll
            for (int t = 1; t < KSplit; ++t) {
                sum += esimd::slm_scalar_load<float>(
                    static_cast<uint32_t>((local_row * KSplit + t) * 4));
            }
            const size_t oi = (static_cast<size_t>(tok) * top_k + r) * L + l_row;
            out_acc[oi] = sum;
        }
    }
}

template <int KSplit>
struct EsimdMoeMxfp4W2ExplicitKernel {
    static constexpr int kRowsPerWg = (KSplit == 1) ? 32 : (32 / KSplit);
    static constexpr int kWg = 32;
    const MoeMxfp4SlotDesc* slots;
    const int* selected_slots;
    const int* ranks;
    const int* token_ids;
    const bf16* h;
    float* out_acc;
    int num_dispatches;
    int top_k;
    int Eh;
    int L;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        run_moe_w2_body<KSplit, false>(it, slots, selected_slots, ranks, token_ids, h, out_acc,
                                       num_dispatches, top_k, Eh, L);
    }
};

template <int KSplit>
struct EsimdMoeMxfp4W2RoutedKernel {
    static constexpr int kRowsPerWg = (KSplit == 1) ? 32 : (32 / KSplit);
    static constexpr int kWg = 32;
    const MoeMxfp4SlotDesc* resident_slots;
    const int* layer_slot_map;
    const int* router_ids;
    const bf16* h;
    float* out_acc;
    int num_tokens;
    int top_k;
    int Eh;
    int L;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        run_moe_w2_body<KSplit, true>(it, resident_slots, layer_slot_map, router_ids, nullptr, h, out_acc,
                                      num_tokens, top_k, Eh, L);
    }
};

// ============================================================
// 5. Pipelined Split-Barrier Grouped MoE MXFP4 XMX W1 & W2
//    Uses 64x128 (12 KB SLM) when OutDim % 128 == 0, else 64x64 (8 KB SLM).
// ============================================================

template <int BN, int EpilogueMode>
SYCL_ESIMD_FUNCTION inline void run_grouped_mxfp4_xmx_body(
    sycl::nd_item<1> it,
    const bf16* A,
    const MoeMxfp4SlotDesc* slots,
    const int32_t* offsets,
    void* Out,
    int num_experts,
    int total_rows,
    int OutDim,
    int K,
    float clamp_scale) {
    constexpr int kBM = 64;
    constexpr int kSlmBytes = (BN == 128) ? 12288 : 8192;
    esimd::slm_init<kSlmBytes>();
    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int grid_n = OutDim / BN;
    const int max_m_tiles = (total_rows / kBM) + num_experts;
    const int m_tile_idx = gid / grid_n;
    const int bn = gid - m_tile_idx * grid_n;
    if (m_tile_idx >= max_m_tiles) return;

    int expert_id = -1;
    int e_start = 0;
    int e_end = 0;
    int local_bm = 0;
    int tile_acc = 0;
    for (int e = 0; e < num_experts; ++e) {
        const int s = offsets[e];
        const int t = offsets[e + 1];
        const int cnt = t - s;
        if (cnt <= 0) continue;
        const int tiles = (cnt + kBM - 1) / kBM;
        if (m_tile_idx < tile_acc + tiles) {
            expert_id = e;
            local_bm = m_tile_idx - tile_acc;
            e_start = s;
            e_end = t;
            break;
        }
        tile_acc += tiles;
    }
    if (expert_id < 0) return;

    const MoeMxfp4SlotDesc slot = slots[expert_id];
    const uint8_t* w_ptr = reinterpret_cast<const uint8_t*>(
        (EpilogueMode == 1) ? slot.w2_weight : slot.w1_weight);
    const uint8_t* s_ptr = (EpilogueMode == 1) ? slot.w2_scales : slot.w1_scales;

    if constexpr (BN == 128) {
        esimd_mxfp4_xmx_64x128_tile<EpilogueMode>(
            tid, A, w_ptr, s_ptr, Out,
            e_start + local_bm * kBM, e_end, bn * BN, OutDim, K, clamp_scale);
    } else {
        esimd_mxfp4_xmx_64x64_tile<EpilogueMode>(
            tid, A, w_ptr, s_ptr, Out,
            e_start + local_bm * kBM, e_end, bn * BN, OutDim, K, clamp_scale);
    }
}

template <int BN>
struct EsimdGroupedMxfp4W1Kernel {
    static constexpr int kBM = 64;
    static constexpr int kWg = 32;
    const bf16* A;
    const MoeMxfp4SlotDesc* slots;
    const int32_t* offsets;
    bf16* Out;
    int num_experts;
    int total_rows;
    int OutDim;
    int K;
    float clamp_scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        run_grouped_mxfp4_xmx_body<BN, 2>(it, A, slots, offsets, Out, num_experts, total_rows, OutDim, K, clamp_scale);
    }
};

template <int BN>
struct EsimdGroupedMxfp4W2Kernel {
    static constexpr int kBM = 64;
    static constexpr int kWg = 32;
    const bf16* A;
    const MoeMxfp4SlotDesc* slots;
    const int32_t* offsets;
    float* Out;
    int num_experts;
    int total_rows;
    int OutDim;
    int K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        run_grouped_mxfp4_xmx_body<BN, 1>(it, A, slots, offsets, Out, num_experts, total_rows, OutDim, K, 16.0f);
    }
};

// ============================================================
// 5b. Zero-Transpose Column-Major W2_col Grouped MXFP4 XMX
//     w2_weight: [K=Eh, N/2=L/2] bytes (LSB-first: low nibble=col 2j, high nibble=col 2j+1)
//     w2_scales: [K/32=Eh/32, N=L] bytes (OCP E8M0 per column)
// ============================================================

template <int N>
SYCL_ESIMD_FUNCTION inline esimd_simd<uint16_t, N> dequant_mxfp4_col_to_bf16_u16(
    esimd_simd<uint8_t, N / 2> raw,
    esimd_simd<uint8_t, N> sc) {
    static_assert(N == 16 || N == 32);
    esimd_simd<uint16_t, N> sc16 = esimd::convert<uint16_t>(sc);
    esimd_simd<uint16_t, N> diff = sc16 - uint16_t(2);
    esimd_simd<uint16_t, N / 2> dmax = esimd::max(
        diff.template select<N / 2, 1>(0).read(),
        diff.template select<N / 2, 1>(N / 2).read());
    esimd_simd<uint16_t, N / 4> dmax2 = esimd::max(
        dmax.template select<N / 4, 1>(0).read(),
        dmax.template select<N / 4, 1>(N / 4).read());
    esimd_simd<uint16_t, N / 8> dmax4 = esimd::max(
        dmax2.template select<N / 8, 1>(0).read(),
        dmax2.template select<N / 8, 1>(N / 8).read());
    uint16_t bad = 0;
    if constexpr (N == 32) {
        bad = std::max(std::max<uint16_t>(dmax4[0], dmax4[1]),
                       std::max<uint16_t>(dmax4[2], dmax4[3]));
    } else {
        bad = std::max<uint16_t>(dmax4[0], dmax4[1]);
    }
    esimd_simd<uint16_t, N> res;
    if (bad < uint16_t(251)) {
        esimd_simd<uint16_t, N> base = (sc16 - uint16_t(1)) << uint16_t(7);
        esimd_simd<uint16_t, N / 2> be = base.template select<N / 2, 2>(0).read();
        esimd_simd<uint16_t, N / 2> bo = base.template select<N / 2, 2>(1).read();
        res.template select<N / 2, 2>(0) = decode_e2m1_bf16_u16_fast<N / 2>(raw & uint8_t(0xFu), be);
        res.template select<N / 2, 2>(1) = decode_e2m1_bf16_u16_fast<N / 2>(raw >> uint8_t(4), bo);
        return res;
    }
    esimd_simd<uint32_t, N> se = esimd::convert<uint32_t>(sc);
    esimd_simd<uint32_t, N> sbits = se << uint32_t(23u);
    sbits.merge(esimd_simd<uint32_t, N>(0x00400000u), se == uint32_t(0u));
    esimd_simd<float, N> scf = sbits.template bit_cast_view<float>().read();
    esimd_simd<bf16, N / 2> fe = esimd::convert<bf16>(
        decode_fp4_e2m1_vec<N / 2>(raw & uint8_t(0xFu)) * scf.template select<N / 2, 2>(0).read());
    esimd_simd<bf16, N / 2> fo = esimd::convert<bf16>(
        decode_fp4_e2m1_vec<N / 2>(raw >> uint8_t(4)) * scf.template select<N / 2, 2>(1).read());
    res.template select<N / 2, 2>(0) = fe.template bit_cast_view<uint16_t>().read();
    res.template select<N / 2, 2>(1) = fo.template bit_cast_view<uint16_t>().read();
    return res;
}

template <int BN>
SYCL_ESIMD_FUNCTION inline void esimd_mxfp4_w2_col_xmx_tile(
    int tid,
    const bf16* A,
    const uint8_t* W_col,
    const uint8_t* S_col,
    float* C,
    int m_base, int m_end,
    int n_base, int N, int K) {
    static_assert(BN == 64 || BN == 128);
    constexpr int kBM = 64;
    constexpr int kDpasK = 16;
    constexpr int kBNtiles = BN / 8;                     // 16 (BN=128) or 8 (BN=64)
    constexpr int kBOpBytes = 256;                       // 16 * 8 * 2 B
    constexpr int kABufBytes = kBM * kDpasK * 2;         // 2048 B
    constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 4096 B or 2048 B
    constexpr int kStageBytes = kABufBytes + kBBufBytes; // 6144 B or 4096 B

    constexpr int kNPerChunk = BN / 4;          // 32 (BN=128) or 16 (BN=64)
    constexpr int kChunkBytes = kNPerChunk / 2; // 16 B or 8 B
    constexpr int kChunkU32 = kChunkBytes / 4;  // 4 or 2
    constexpr int kNTilesPerChunk = kNPerChunk / 8; // 4 or 2

    const int kp = tid >> 2;      // 0..7 (k-pair inside kstep=16)
    const int n_chunk = tid & 3;  // 0..3
    const int col0 = n_base + n_chunk * kNPerChunk;
    const int n_byte_off = col0 >> 1;

    const int tid_m = (BN == 128) ? (tid >> 3) : (tid >> 2);
    const int tid_n = (BN == 128) ? (tid & 7)  : (tid & 3);
    const int lane_half = tid & 1;
    const int a_read_off0 = (BN == 128)
        ? (tid_m * 512 + lane_half * 128)
        : (tid_m * 256 + lane_half * 128);
    const int a_read_off1 = a_read_off0 + 256;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t half_n = static_cast<size_t>(N >> 1);
    const size_t n_stride = static_cast<size_t>(N);
    const int nk = K >> 6;

    const int r0 = m_base + tid * 2;
    const int r1 = r0 + 1;
    const bool r0_ok = (r0 < m_end);
    const bool r1_ok = (r1 < m_end);
    const uint16_t* a_u16 = reinterpret_cast<const uint16_t*>(A);
    const uint16_t* a_ptr0 = a_u16 + static_cast<size_t>(r0_ok ? r0 : (m_end - 1)) * k_stride;
    const uint16_t* a_ptr1 = a_u16 + static_cast<size_t>(r1_ok ? r1 : (m_end - 1)) * k_stride;

    constexpr esimd::properties props_a{
        esimd::alignment<16>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w{
        esimd::alignment<(BN == 128) ? 16 : 8>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_s{
        esimd::alignment<16>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<uint16_t, 64> a0, a1, na0, na1;
    esimd_simd<uint8_t, kChunkBytes> we[4], wo[4], nwe[4], nwo[4];
    esimd_simd<uint8_t, kNPerChunk> slo, shi, nslo, nshi;

    auto load_a = [&](int kt, esimd_simd<uint16_t, 64>& d0, esimd_simd<uint16_t, 64>& d1) SYCL_ESIMD_FUNCTION {
        const size_t k_off = static_cast<size_t>(kt) << 6;
        d0 = r0_ok ? esimd::block_load<uint16_t, 64>(a_ptr0 + k_off, props_a) : esimd_simd<uint16_t, 64>(0);
        d1 = r1_ok ? esimd::block_load<uint16_t, 64>(a_ptr1 + k_off, props_a) : esimd_simd<uint16_t, 64>(0);
    };
    auto load_w = [&](int kt,
                      esimd_simd<uint8_t, kChunkBytes> (&de)[4],
                      esimd_simd<uint8_t, kChunkBytes> (&do_)[4],
                      esimd_simd<uint8_t, kNPerChunk>& ds_lo,
                      esimd_simd<uint8_t, kNPerChunk>& ds_hi) SYCL_ESIMD_FUNCTION {
        const size_t k_base = static_cast<size_t>(kt) * 64u + static_cast<size_t>(kp) * 2u;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const size_t ke = k_base + static_cast<size_t>(ks) * 16u;
            auto ue = esimd::block_load<uint32_t, kChunkU32>(
                reinterpret_cast<const uint32_t*>(W_col + ke * half_n + n_byte_off), props_w);
            auto uo = esimd::block_load<uint32_t, kChunkU32>(
                reinterpret_cast<const uint32_t*>(W_col + (ke + 1u) * half_n + n_byte_off), props_w);
            de[ks] = ue.template bit_cast_view<uint8_t>().read();
            do_[ks] = uo.template bit_cast_view<uint8_t>().read();
        }
        const size_t g_lo = static_cast<size_t>(kt) * 2u;
        ds_lo = esimd::block_load<uint8_t, kNPerChunk>(S_col + g_lo * n_stride + col0, props_s);
        ds_hi = esimd::block_load<uint8_t, kNPerChunk>(S_col + (g_lo + 1u) * n_stride + col0, props_s);
    };

    auto store_k16 = [&](int buf, int ks) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
        const int ak_off = ks * 16;
        esimd_simd<uint16_t, 32> ak;
        ak.template select<16, 1>(0)  = a0.template select<16, 1>(ak_off);
        ak.template select<16, 1>(16) = a1.template select<16, 1>(ak_off);
        esimd::slm_block_store<uint16_t, 32>(base + tid * 64, ak);

        const auto& sc = (ks >= 2) ? shi : slo;
        esimd_simd<uint16_t, kNPerChunk> u16_e = dequant_mxfp4_col_to_bf16_u16<kNPerChunk>(we[ks], sc);
        esimd_simd<uint16_t, kNPerChunk> u16_o = dequant_mxfp4_col_to_bf16_u16<kNPerChunk>(wo[ks], sc);
        esimd_simd<uint32_t, kNPerChunk> vnni;
        vnni.template bit_cast_view<uint16_t>().template select<kNPerChunk, 2>(0) = u16_e;
        vnni.template bit_cast_view<uint16_t>().template select<kNPerChunk, 2>(1) = u16_o;
#pragma unroll
        for (int q = 0; q < kNTilesPerChunk; ++q) {
            const int ntile = n_chunk * kNTilesPerChunk + q;
            const int b_slm = base + kABufBytes + ntile * kBOpBytes + kp * 32;
            esimd::slm_block_store<uint32_t, 8>(b_slm, vnni.template select<8, 1>(q * 8).read());
        }
    };

    esimd_simd<float, 64> acc00(0.0f), acc01(0.0f);
    esimd_simd<float, 64> acc10(0.0f), acc11(0.0f);
    esimd_simd<bf16, 64> sa0, sa1;
    esimd_simd<bf16, 128> sb0, sb1;
    const int sb0_off = kABufBytes + (tid_n * 2 + 0) * kBOpBytes;
    const int sb1_off = kABufBytes + (tid_n * 2 + 1) * kBOpBytes;

    auto load_slm_ops = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
        sa0 = esimd::slm_block_load<bf16, 64>(base + a_read_off0);
        if constexpr (BN == 128) {
            sa1 = esimd::slm_block_load<bf16, 64>(base + a_read_off1);
        }
        sb0 = esimd::slm_block_load<bf16, 128>(base + sb0_off);
        sb1 = esimd::slm_block_load<bf16, 128>(base + sb1_off);
    };
    auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
        acc00 = esimd::xmx::dpasw<8, 8, float>(acc00, sb0, sa0);
        if constexpr (BN == 128) {
            acc10 = esimd::xmx::dpasw<8, 8, float>(acc10, sb0, sa1);
        }
        acc01 = esimd::xmx::dpasw<8, 8, float>(acc01, sb1, sa0);
        if constexpr (BN == 128) {
            acc11 = esimd::xmx::dpasw<8, 8, float>(acc11, sb1, sa1);
        }
    };

    load_a(0, a0, a1);
    load_w(0, we, wo, slo, shi);
    store_k16(0, 0);
    mx_slm_fence_group();
    esimd::barrier();
    load_slm_ops(0);
    store_k16(1, 1);
    mx_slm_fence_group();
    mx_sbar_signal();

    for (int kt = 0; kt < nk; ++kt) {
        compute_ops();
        if (kt + 1 < nk) load_a(kt + 1, na0, na1);
        mx_sbar_wait();
        load_slm_ops(1);
        store_k16(0, 2);
        mx_slm_fence_group();
        mx_sbar_signal();

        compute_ops();
        if (kt + 1 < nk) load_w(kt + 1, nwe, nwo, nslo, nshi);
        mx_sbar_wait();
        load_slm_ops(0);
        store_k16(1, 3);
        mx_slm_fence_group();
        mx_sbar_signal();

        compute_ops();
        if (kt + 1 < nk) {
            a0 = na0; a1 = na1;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) { we[ks] = nwe[ks]; wo[ks] = nwo[ks]; }
            slo = nslo; shi = nshi;
        }
        mx_sbar_wait();
        load_slm_ops(1);
        if (kt + 1 < nk) {
            store_k16(0, 0);
            mx_slm_fence_group();
            mx_sbar_signal();
            compute_ops();
            mx_sbar_wait();
            load_slm_ops(0);
            store_k16(1, 1);
            mx_slm_fence_group();
            mx_sbar_signal();
        } else {
            compute_ops();
        }
    }

    const int out_row0 = (BN == 128) ? (m_base + tid_m * 16) : (m_base + tid_m * 8);
    const int out_col0 = n_base + tid_n * 16;
    if (out_col0 >= N) return;
    const bool c_aligned = ((reinterpret_cast<uintptr_t>(C) & 63u) == 0);
    const bool vec_ok = ((N & 15) == 0) && (out_col0 + 16 <= N) && c_aligned;

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int r_a = out_row0 + m;
        if (r_a < m_end) {
            esimd_simd<float, 16> row16;
            row16.template select<8, 1>(0) = acc00.template select<8, 1>(m * 8);
            row16.template select<8, 1>(8) = acc01.template select<8, 1>(m * 8);
            store_mxfp4_row_epi<1>(C, r_a, out_col0, N, row16, vec_ok, 16.0f);
        }
        if constexpr (BN == 128) {
            const int r_b = out_row0 + 8 + m;
            if (r_b < m_end) {
                esimd_simd<float, 16> row16;
                row16.template select<8, 1>(0) = acc10.template select<8, 1>(m * 8);
                row16.template select<8, 1>(8) = acc11.template select<8, 1>(m * 8);
                store_mxfp4_row_epi<1>(C, r_b, out_col0, N, row16, vec_ok, 16.0f);
            }
        }
    }
}

template <int BN>
struct EsimdGroupedMxfp4W2ColKernel {
    static constexpr int kBM = 64;
    static constexpr int kWg = 32;
    static constexpr int kSlmBytes = (BN == 128) ? 12288 : 8192;
    const bf16* A;
    const MoeMxfp4SlotDesc* slots;
    const int32_t* offsets;
    float* Out;
    int num_experts;
    int total_rows;
    int OutDim;
    int K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int grid_n = OutDim / BN;
        const int max_m_tiles = (total_rows / kBM) + num_experts;
        const int m_tile_idx = gid / grid_n;
        const int bn = gid - m_tile_idx * grid_n;
        if (m_tile_idx >= max_m_tiles) return;

        int expert_id = -1;
        int e_start = 0;
        int e_end = 0;
        int local_bm = 0;
        int tile_acc = 0;
        for (int e = 0; e < num_experts; ++e) {
            const int s = offsets[e];
            const int t = offsets[e + 1];
            const int cnt = t - s;
            if (cnt <= 0) continue;
            const int tiles = (cnt + kBM - 1) / kBM;
            if (m_tile_idx < tile_acc + tiles) {
                expert_id = e;
                local_bm = m_tile_idx - tile_acc;
                e_start = s;
                e_end = t;
                break;
            }
            tile_acc += tiles;
        }
        if (expert_id < 0) return;

        const MoeMxfp4SlotDesc slot = slots[expert_id];
        esimd_mxfp4_w2_col_xmx_tile<BN>(
            tid, A, reinterpret_cast<const uint8_t*>(slot.w2_weight), slot.w2_scales, Out,
            e_start + local_bm * kBM, e_end, bn * BN, OutDim, K);
    }
};

// ============================================================
// Dispatch helpers (shared between SYCL APIs and L0 appenders)
// ============================================================

struct GemvDispatchCfg {
    int rows_per_wg = 8;
    int ksplit = 1;
};

inline GemvDispatchCfg pick_gemv_cfg(int N, int K) noexcept {
    if (N <= 1024 && K >= 2048) return {2, 8}; // e.g. W2 768x4096 -> 6144 threads!
    if (N <= 1024 && K >= 1024) return {4, 4};
    if (N <= 2048 && K >= 2048) return {4, 4};
    if (N <= 4096 && K >= 2048) return {4, 2}; // e.g. 4096x2048, 4096x4096 -> 8192 threads!
    return {8, 1};                             // e.g. W1 4096x768 -> 4096 threads!
}

inline int pick_moe_w1_ksplit(int num_disp, int L, int Eh) noexcept {
    if (L == 768 && (Eh & 3) == 0) return 1;
    if ((L & 255) != 0) return 1;
    const size_t rows = static_cast<size_t>(num_disp) * static_cast<size_t>(Eh);
    if (rows < 4096 && L >= 1024) return 4;
    if (rows < 8192 && L >= 512)  return 2;
    return 1;
}

inline int pick_moe_w2_ksplit(int num_disp, int Eh, int L) noexcept {
    if ((Eh & 255) != 0) return 1;
    const size_t rows = static_cast<size_t>(num_disp) * static_cast<size_t>(L);
    if (rows <= 1536 && Eh >= 2048) return 4; // d=1,2 -> 3072..6144 threads!
    if (rows <= 8192 && Eh >= 1024) return 2; // d=4,10 -> 6144..15360 threads!
    return 1;                                 // d>=20 -> >=15360 threads!
}

template <int RowsPerWG, int KSplit, int StaticRows, bool OutF32>
void launch_gemv_fast_sycl(Context& ctx, const uint8_t* wp, const uint8_t* sp,
                           const bf16* xp, void* yp, int N, int K) {
    using KTy = EsimdMxfp4GemvKernel<RowsPerWG, KSplit, StaticRows, OutF32>;
    const std::string key = "esimd_mxfp4_gemv_rw" + std::to_string(RowsPerWG) +
        "_ks" + std::to_string(KSplit) + "_r" + std::to_string(StaticRows) +
        (OutF32 ? "_f32" : "_bf16");
    register_diag_once<KTy>(ctx, key, 6);
    const size_t wgs = static_cast<size_t>((N + RowsPerWG - 1) / RowsPerWG);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * KTy::kWg), sycl::range<1>(KTy::kWg)),
        KTy{wp, sp, xp, yp, N, K});
}

template <int RowsPerWG, int KSplit, int StaticRows, bool OutF32>
std::string append_gemv_fast_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const uint8_t* wp, const uint8_t* sp,
                                const bf16* xp, void* yp, int N, int K) {
    using KTy = EsimdMxfp4GemvKernel<RowsPerWG, KSplit, StaticRows, OutF32>;
    const std::string key = "esimd_mxfp4_gemv_rw" + std::to_string(RowsPerWG) +
        "_ks" + std::to_string(KSplit) + "_r" + std::to_string(StaticRows) +
        (OutF32 ? "_f32" : "_bf16");
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KTy>(ctx, key, 6).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(wp), &wp), "mxfp4_gemv arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(sp), &sp), "mxfp4_gemv arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(xp), &xp), "mxfp4_gemv arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(yp), &yp), "mxfp4_gemv arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "mxfp4_gemv arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "mxfp4_gemv arg5");
    ze_check(zeKernelSetGroupSize(zk, KTy::kWg, 1, 1), "setGroupSize(mxfp4_gemv)");
    ze_group_count_t d{static_cast<uint32_t>((N + RowsPerWG - 1) / RowsPerWG), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(mxfp4_gemv)");
    return key;
}

template <int StaticRows, bool OutF32, typename Fn>
void dispatch_gemv_cfg(const GemvDispatchCfg& cfg, Fn&& fn) {
    if (cfg.ksplit == 8) {
        fn.template operator()<2, 8, StaticRows, OutF32>();
    } else if (cfg.ksplit == 4) {
        fn.template operator()<4, 4, StaticRows, OutF32>();
    } else if (cfg.ksplit == 2) {
        fn.template operator()<4, 2, StaticRows, OutF32>();
    } else {
        fn.template operator()<8, 1, StaticRows, OutF32>();
    }
}

template <int BM, int BN, bool OutF32>
void launch_gemm_xmx_sycl(Context& ctx, const bf16* ap, const uint8_t* wp,
                          const uint8_t* sp, void* cp, int M, int N, int K) {
    using KTy = EsimdMxfp4GemmDpaswKernel<BM, BN, OutF32>;
    const std::string key = "esimd_mxfp4_gemm_" + std::to_string(BM) + "x" +
        std::to_string(BN) + (OutF32 ? "_f32" : "_bf16");
    register_diag_once<KTy>(ctx, key, 9);
    const int grid_m = (M + BM - 1) / BM;
    const int grid_n = (N + BN - 1) / BN;
    const int swizzle = mx_choose_swizzle(grid_m, grid_n);
    auto ndr = sycl::nd_range<1>(
        sycl::range<1>(static_cast<size_t>(grid_m) * grid_n * KTy::kWg),
        sycl::range<1>(KTy::kWg));
    ctx.sycl_queue().parallel_for(ndr, KTy{ap, wp, sp, cp, M, N, K, grid_n, swizzle});
}

template <int BM, int BN, bool OutF32>
std::string append_gemm_xmx_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const bf16* ap, const uint8_t* wp,
                               const uint8_t* sp, void* cp, int M, int N, int K) {
    using KTy = EsimdMxfp4GemmDpaswKernel<BM, BN, OutF32>;
    const std::string key = "esimd_mxfp4_gemm_" + std::to_string(BM) + "x" +
        std::to_string(BN) + (OutF32 ? "_f32" : "_bf16");
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KTy>(ctx, key, 9).ze_kernel;
    const int grid_m = (M + BM - 1) / BM;
    const int grid_n = (N + BN - 1) / BN;
    const int swizzle = mx_choose_swizzle(grid_m, grid_n);
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "mxfp4_gemm arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "mxfp4_gemm arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "mxfp4_gemm arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(cp), &cp), "mxfp4_gemm arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(M), &M), "mxfp4_gemm arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "mxfp4_gemm arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "mxfp4_gemm arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "mxfp4_gemm arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swizzle), &swizzle), "mxfp4_gemm arg8");
    ze_check(zeKernelSetGroupSize(zk, KTy::kWg, 1, 1), "setGroupSize(mxfp4_gemm)");
    ze_group_count_t d{static_cast<uint32_t>(grid_m * grid_n), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(mxfp4_gemm)");
    return key;
}

template <int KSplit, bool Routed>
sycl::event launch_moe_w1_sycl(Context& ctx, const MoeMxfp4SlotDesc* slots,
                               const int* idx_a, const int* idx_b,
                               const bf16* x, bf16* h,
                               int num_items, int aux_k, int L, int Eh,
                               float clamp_scale, const sycl::event* dep_event) {
    if constexpr (!Routed) {
        using KTy = EsimdMoeMxfp4W1ExplicitKernel<KSplit>;
        const std::string key = "esimd_moe_mxfp4_w1_ks" + std::to_string(KSplit);
        register_diag_once<KTy>(ctx, key, 9);
        const size_t pair_div = (KSplit == 1 && L == 768 && (Eh & 3) == 0) ? 4u : 1u;
        const size_t total = static_cast<size_t>(num_items) * static_cast<size_t>(Eh / static_cast<int>(pair_div));
        const size_t wgs = (total + KTy::kRowsPerWg - 1) / KTy::kRowsPerWg;
        auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * KTy::kWg), sycl::range<1>(KTy::kWg));
        return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
            if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
            cgh.parallel_for(ndr, KTy{slots, idx_a, idx_b, x, h, num_items, L, Eh, clamp_scale});
        });
    } else {
        using KTy = EsimdMoeMxfp4W1RoutedKernel<KSplit>;
        const std::string key = "esimd_moe_mxfp4_w1_routed_ks" + std::to_string(KSplit);
        register_diag_once<KTy>(ctx, key, 10);
        const size_t pair_div = (KSplit == 1 && L == 768 && (Eh & 3) == 0) ? 4u : 1u;
        const size_t total = static_cast<size_t>(num_items * aux_k) * static_cast<size_t>(Eh / static_cast<int>(pair_div));
        const size_t wgs = (total + KTy::kRowsPerWg - 1) / KTy::kRowsPerWg;
        auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * KTy::kWg), sycl::range<1>(KTy::kWg));
        return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
            if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
            cgh.parallel_for(ndr, KTy{slots, idx_a, idx_b, x, h, num_items, aux_k, L, Eh, clamp_scale});
        });
    }
}

template <int KSplit, bool Routed>
std::string append_moe_w1_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                             const MoeMxfp4SlotDesc* slots, const int* idx_a, const int* idx_b,
                             const bf16* x, bf16* h,
                             int num_items, int aux_k, int L, int Eh, float clamp_scale) {
    if constexpr (!Routed) {
        using KTy = EsimdMoeMxfp4W1ExplicitKernel<KSplit>;
        const std::string key = "esimd_moe_mxfp4_w1_ks" + std::to_string(KSplit);
        ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KTy>(ctx, key, 9).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(slots), &slots), "moe_mxfp4_w1 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(idx_a), &idx_a), "moe_mxfp4_w1 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(idx_b), &idx_b), "moe_mxfp4_w1 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(x), &x), "moe_mxfp4_w1 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(h), &h), "moe_mxfp4_w1 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_items), &num_items), "moe_mxfp4_w1 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(L), &L), "moe_mxfp4_w1 arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(Eh), &Eh), "moe_mxfp4_w1 arg7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(clamp_scale), &clamp_scale), "moe_mxfp4_w1 arg8");
        ze_check(zeKernelSetGroupSize(zk, KTy::kWg, 1, 1), "setGroupSize(moe_mxfp4_w1)");
        const size_t pair_div = (KSplit == 1 && L == 768 && (Eh & 3) == 0) ? 4u : 1u;
        const uint32_t wgs = static_cast<uint32_t>(
            (static_cast<size_t>(num_items) * static_cast<size_t>(Eh / static_cast<int>(pair_div)) + KTy::kRowsPerWg - 1) / KTy::kRowsPerWg);
        ze_group_count_t d{wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(moe_mxfp4_w1)");
        return key;
    } else {
        using KTy = EsimdMoeMxfp4W1RoutedKernel<KSplit>;
        const std::string key = "esimd_moe_mxfp4_w1_routed_ks" + std::to_string(KSplit);
        ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KTy>(ctx, key, 10).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(slots), &slots), "moe_mxfp4_w1r arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(idx_a), &idx_a), "moe_mxfp4_w1r arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(idx_b), &idx_b), "moe_mxfp4_w1r arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(x), &x), "moe_mxfp4_w1r arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(h), &h), "moe_mxfp4_w1r arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_items), &num_items), "moe_mxfp4_w1r arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(aux_k), &aux_k), "moe_mxfp4_w1r arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(L), &L), "moe_mxfp4_w1r arg7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(Eh), &Eh), "moe_mxfp4_w1r arg8");
        ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(clamp_scale), &clamp_scale), "moe_mxfp4_w1r arg9");
        ze_check(zeKernelSetGroupSize(zk, KTy::kWg, 1, 1), "setGroupSize(moe_mxfp4_w1r)");
        const size_t pair_div = (KSplit == 1 && L == 768 && (Eh & 3) == 0) ? 4u : 1u;
        const uint32_t wgs = static_cast<uint32_t>(
            (static_cast<size_t>(num_items * aux_k) * static_cast<size_t>(Eh / static_cast<int>(pair_div)) + KTy::kRowsPerWg - 1) / KTy::kRowsPerWg);
        ze_group_count_t d{wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(moe_mxfp4_w1r)");
        return key;
    }
}

template <int KSplit, bool Routed>
sycl::event launch_moe_w2_sycl(Context& ctx, const MoeMxfp4SlotDesc* slots,
                               const int* idx_a, const int* idx_b, const int* idx_c,
                               const bf16* h, float* out_acc,
                               int num_items, int top_k, int Eh, int L,
                               const sycl::event* dep_event) {
    if constexpr (!Routed) {
        using KTy = EsimdMoeMxfp4W2ExplicitKernel<KSplit>;
        const std::string key = "esimd_moe_mxfp4_w2_ks" + std::to_string(KSplit);
        register_diag_once<KTy>(ctx, key, 10);
        const size_t total = static_cast<size_t>(num_items) * static_cast<size_t>(L);
        const size_t wgs = (total + KTy::kRowsPerWg - 1) / KTy::kRowsPerWg;
        auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * KTy::kWg), sycl::range<1>(KTy::kWg));
        return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
            if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
            cgh.parallel_for(ndr, KTy{slots, idx_a, idx_b, idx_c, h, out_acc, num_items, top_k, Eh, L});
        });
    } else {
        using KTy = EsimdMoeMxfp4W2RoutedKernel<KSplit>;
        const std::string key = "esimd_moe_mxfp4_w2_routed_ks" + std::to_string(KSplit);
        register_diag_once<KTy>(ctx, key, 9);
        const size_t total = static_cast<size_t>(num_items * top_k) * static_cast<size_t>(L);
        const size_t wgs = (total + KTy::kRowsPerWg - 1) / KTy::kRowsPerWg;
        auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * KTy::kWg), sycl::range<1>(KTy::kWg));
        return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
            if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
            cgh.parallel_for(ndr, KTy{slots, idx_a, idx_b, h, out_acc, num_items, top_k, Eh, L});
        });
    }
}

template <int KSplit, bool Routed>
std::string append_moe_w2_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                             const MoeMxfp4SlotDesc* slots,
                             const int* idx_a, const int* idx_b, const int* idx_c,
                             const bf16* h, float* out_acc,
                             int num_items, int top_k, int Eh, int L) {
    if constexpr (!Routed) {
        using KTy = EsimdMoeMxfp4W2ExplicitKernel<KSplit>;
        const std::string key = "esimd_moe_mxfp4_w2_ks" + std::to_string(KSplit);
        ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KTy>(ctx, key, 10).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(slots), &slots), "moe_mxfp4_w2 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(idx_a), &idx_a), "moe_mxfp4_w2 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(idx_b), &idx_b), "moe_mxfp4_w2 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(idx_c), &idx_c), "moe_mxfp4_w2 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(h), &h), "moe_mxfp4_w2 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(out_acc), &out_acc), "moe_mxfp4_w2 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(num_items), &num_items), "moe_mxfp4_w2 arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(top_k), &top_k), "moe_mxfp4_w2 arg7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(Eh), &Eh), "moe_mxfp4_w2 arg8");
        ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(L), &L), "moe_mxfp4_w2 arg9");
        ze_check(zeKernelSetGroupSize(zk, KTy::kWg, 1, 1), "setGroupSize(moe_mxfp4_w2)");
        const uint32_t wgs = static_cast<uint32_t>(
            (static_cast<size_t>(num_items) * static_cast<size_t>(L) + KTy::kRowsPerWg - 1) / KTy::kRowsPerWg);
        ze_group_count_t d{wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(moe_mxfp4_w2)");
        return key;
    } else {
        using KTy = EsimdMoeMxfp4W2RoutedKernel<KSplit>;
        const std::string key = "esimd_moe_mxfp4_w2_routed_ks" + std::to_string(KSplit);
        ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KTy>(ctx, key, 9).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(slots), &slots), "moe_mxfp4_w2r arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(idx_a), &idx_a), "moe_mxfp4_w2r arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(idx_b), &idx_b), "moe_mxfp4_w2r arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(h), &h), "moe_mxfp4_w2r arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(out_acc), &out_acc), "moe_mxfp4_w2r arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_items), &num_items), "moe_mxfp4_w2r arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(top_k), &top_k), "moe_mxfp4_w2r arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(Eh), &Eh), "moe_mxfp4_w2r arg7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(L), &L), "moe_mxfp4_w2r arg8");
        ze_check(zeKernelSetGroupSize(zk, KTy::kWg, 1, 1), "setGroupSize(moe_mxfp4_w2r)");
        const uint32_t wgs = static_cast<uint32_t>(
            (static_cast<size_t>(num_items * top_k) * static_cast<size_t>(L) + KTy::kRowsPerWg - 1) / KTy::kRowsPerWg);
        ze_group_count_t d{wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(moe_mxfp4_w2r)");
        return key;
    }
}

} // namespace

// ============================================================
// Public API implementations
// ============================================================

void quantize_mxfp4_host(const float* w_nk, int N, int K,
                         std::vector<uint32_t>& packed_out,
                         std::vector<uint8_t>& scales_out) {
    if (!w_nk || N <= 0 || K <= 0 || (K % 32) != 0) {
        throw AurexException("quantize_mxfp4_host: invalid args (K must be multiple of 32)");
    }
    const int num_groups = K / 32;
    const int packed_cols = K / 8;
    packed_out.assign(static_cast<size_t>(N) * packed_cols, 0u);
    scales_out.assign(static_cast<size_t>(N) * num_groups, 0u);

    auto nearest_fp4_code = [](float v) -> uint8_t {
        uint8_t best = 0;
        float best_err = std::abs(v - kFp4E2M1Lut[0]);
        for (int c = 1; c < 16; ++c) {
            const float err = std::abs(v - kFp4E2M1Lut[c]);
            if (err < best_err) {
                best_err = err;
                best = static_cast<uint8_t>(c);
            }
        }
        return best;
    };

    for (int n = 0; n < N; ++n) {
        const float* row = w_nk + static_cast<size_t>(n) * K;
        uint32_t* p_row = packed_out.data() + static_cast<size_t>(n) * packed_cols;
        uint8_t* s_row = scales_out.data() + static_cast<size_t>(n) * num_groups;
        for (int g = 0; g < num_groups; ++g) {
            const float* grp = row + g * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                if (!std::isfinite(grp[i])) {
                    throw AurexException("quantize_mxfp4_host: non-finite input weight");
                }
                const float a = std::abs(grp[i]);
                if (a > amax) amax = a;
            }
            uint8_t e8m0 = 0;
            if (amax > 0.0f) {
                const float target = amax / 6.0f;
                int exp_unbiased = static_cast<int>(std::ceil(std::log2(target)));
                int biased = std::clamp(exp_unbiased + 127, 0, 254);
                e8m0 = static_cast<uint8_t>(biased);
            }
            s_row[g] = e8m0;
            const float sc = decode_e8m0_host(e8m0);
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            for (int w = 0; w < 4; ++w) {
                uint32_t word = 0u;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t code = nearest_fp4_code(grp[w * 8 + j] * inv);
                    word |= (static_cast<uint32_t>(code) << (j * 4));
                }
                p_row[g * 4 + w] = word;
            }
        }
    }
}

void dequant_mxfp4_bf16(Context& ctx,
                        const TensorView& W_packed,
                        const TensorView& scales,
                        const TensorView& out,
                        bool transpose_out) {
    int N = 0, K = 0;
    validate_mxfp4_params(W_packed, scales, N, K);
    if (!out.valid() || out.ndim != 2 || (out.dtype != DType::BF16 && out.dtype != DType::F32)) {
        throw AurexException("dequant_mxfp4_bf16: out must be 2D BF16 or F32");
    }
    const int64_t exp0 = transpose_out ? K : N;
    const int64_t exp1 = transpose_out ? N : K;
    if (out.shape[0] != exp0 || out.shape[1] != exp1) {
        throw AurexException("dequant_mxfp4_bf16: out shape mismatch");
    }
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    const size_t wg = 256;
    const size_t global = ((total + wg - 1) / wg) * wg;
    const auto* wp = static_cast<const uint8_t*>(W_packed.data);
    const auto* sp = static_cast<const uint8_t*>(scales.data);
    const bool out_f32 = (out.dtype == DType::F32);

    auto launch = [&]<bool OutF32, bool Trans>() {
        using KTy = DequantMxfp4Kernel<OutF32, Trans>;
        const std::string key = std::string("dequant_mxfp4_") +
            (OutF32 ? "f32" : "bf16") + (Trans ? "_t" : "");
        register_diag_once<KTy>(ctx, key, 5);
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
            KTy{wp, sp, out.data, N, K});
    };
    if (out_f32) {
        if (transpose_out) launch.template operator()<true, true>();
        else launch.template operator()<true, false>();
    } else {
        if (transpose_out) launch.template operator()<false, true>();
        else launch.template operator()<false, false>();
    }
}

void gemv_mxfp4_bf16(Context& ctx,
                     const TensorView& W_packed,
                     const TensorView& scales,
                     const TensorView& x,
                     const TensorView& y) {
    int N = 0, K = 0;
    validate_mxfp4_params(W_packed, scales, N, K);
    if (!x.valid() || !y.valid() || x.dtype != DType::BF16 ||
        (y.dtype != DType::BF16 && y.dtype != DType::F32)) {
        throw AurexException("gemv_mxfp4_bf16: x must be BF16 and y must be BF16 or F32");
    }
    int rows = 1;
    if (x.ndim == 1) {
        if (x.shape[0] != K || y.ndim != 1 || y.shape[0] != N) {
            throw AurexException("gemv_mxfp4_bf16: 1D shape mismatch");
        }
    } else if (x.ndim == 2) {
        rows = static_cast<int>(x.shape[0]);
        if (rows <= 0 || x.shape[1] != K || y.ndim != 2 || y.shape[0] != rows || y.shape[1] != N) {
            throw AurexException("gemv_mxfp4_bf16: 2D shape mismatch");
        }
    } else {
        throw AurexException("gemv_mxfp4_bf16: x must be 1D or 2D");
    }

    const auto* wp = static_cast<const uint8_t*>(W_packed.data);
    const auto* sp = static_cast<const uint8_t*>(scales.data);
    const auto* xp = static_cast<const bf16*>(x.data);
    const bool out_f32 = (y.dtype == DType::F32);
    const bool ptr_aligned =
        ((reinterpret_cast<uintptr_t>(wp) & 63u) == 0) &&
        ((reinterpret_cast<uintptr_t>(xp) & 63u) == 0) &&
        ((reinterpret_cast<uintptr_t>(sp) & 7u) == 0);
    const bool fast_ok = (rows >= 1 && rows <= 4) && ((K & 255) == 0) && ptr_aligned;

    if (fast_ok) {
        const GemvDispatchCfg cfg = pick_gemv_cfg(N, K);
        auto fn = [&]<int RW, int KS, int SR, bool OF>() {
            launch_gemv_fast_sycl<RW, KS, SR, OF>(ctx, wp, sp, xp, y.data, N, K);
        };
        auto dispatch_rows = [&]<bool OF>() {
            switch (rows) {
                case 1: dispatch_gemv_cfg<1, OF>(cfg, fn); break;
                case 2: dispatch_gemv_cfg<2, OF>(cfg, fn); break;
                case 3: dispatch_gemv_cfg<3, OF>(cfg, fn); break;
                case 4: dispatch_gemv_cfg<4, OF>(cfg, fn); break;
            }
        };
        if (out_f32) dispatch_rows.template operator()<true>();
        else dispatch_rows.template operator()<false>();
        return;
    }

    auto launch_fb = [&]<bool OF>() {
        using KTy = GemvMxfp4FallbackKernel<OF>;
        const std::string key = std::string("gemv_mxfp4_fb_") + (OF ? "f32" : "bf16");
        register_diag_once<KTy>(ctx, key, 7);
        const size_t wgs = static_cast<size_t>((N + 15) / 16);
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(wgs * 256), sycl::range<1>(256)),
            KTy{wp, sp, xp, y.data, N, K, rows});
    };
    if (out_f32) launch_fb.template operator()<true>();
    else launch_fb.template operator()<false>();
}

void gemm_mxfp4_bf16(Context& ctx,
                     const TensorView& A,
                     const TensorView& W_packed,
                     const TensorView& scales,
                     const TensorView& C) {
    int N = 0, K = 0;
    validate_mxfp4_params(W_packed, scales, N, K);
    if (!A.valid() || !C.valid() || A.ndim != 2 || C.ndim != 2 ||
        A.dtype != DType::BF16 || (C.dtype != DType::BF16 && C.dtype != DType::F32)) {
        throw AurexException("gemm_mxfp4_bf16: A must be 2D BF16 and C must be 2D BF16 or F32");
    }
    const int M = static_cast<int>(A.shape[0]);
    if (M <= 0 || A.shape[1] != K || C.shape[0] != M || C.shape[1] != N) {
        throw AurexException("gemm_mxfp4_bf16: shape mismatch");
    }
    if (M <= 4) {
        gemv_mxfp4_bf16(ctx, W_packed, scales, A, C);
        return;
    }
    const auto* ap = static_cast<const bf16*>(A.data);
    const auto* wp = static_cast<const uint8_t*>(W_packed.data);
    const auto* sp = static_cast<const uint8_t*>(scales.data);
    const bool out_f32 = (C.dtype == DType::F32);
    const bool ptr_aligned =
        ((reinterpret_cast<uintptr_t>(ap) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(wp) & 31u) == 0);

    if ((K & 63) == 0 && ptr_aligned) {
        const int g128 = ((M + 127) / 128) * ((N + 127) / 128);
        const int g64_128 = ((M + 63) / 64) * ((N + 127) / 128);
        auto launch = [&]<bool OF>() {
        if (M >= 192 && N >= 128 && g128 >= 64) {
            launch_gemm_xmx_sycl<128, 128, OF>(ctx, ap, wp, sp, C.data, M, N, K);
        } else if (N >= 1024 && g64_128 >= 64) {
            launch_gemm_xmx_sycl<64, 128, OF>(ctx, ap, wp, sp, C.data, M, N, K);
        } else {
            launch_gemm_xmx_sycl<64, 64, OF>(ctx, ap, wp, sp, C.data, M, N, K);
        }
        };
        if (out_f32) launch.template operator()<true>();
        else launch.template operator()<false>();
        return;
    }

    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    const size_t wgs = (total + 15) / 16;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 256), sycl::range<1>(256));
    if (out_f32) {
        using KTy = GemmMxfp4FallbackKernel<true>;
        register_diag_once<KTy>(ctx, "gemm_mxfp4_fb_f32", 7);
        ctx.sycl_queue().parallel_for(ndr, KTy{ap, wp, sp, C.data, M, N, K});
    } else {
        using KTy = GemmMxfp4FallbackKernel<false>;
        register_diag_once<KTy>(ctx, "gemm_mxfp4_fb_bf16", 7);
        ctx.sycl_queue().parallel_for(ndr, KTy{ap, wp, sp, C.data, M, N, K});
    }
}

sycl::event moe_mxfp4_w1_clamped_relu2_bf16(
    Context& ctx,
    const MoeMxfp4SlotDesc* slots,
    const int* selected_slots,
    const int* token_ids,
    const bf16* x,
    bf16* h,
    int num_dispatches,
    int L,
    int Eh,
    float clamp_scale,
    const sycl::event* dep_event) {
    const uintptr_t x_align_mask = ((L & 255) == 0) ? 63u : 31u;
    if (!slots || !selected_slots || !token_ids || !x || !h ||
        num_dispatches <= 0 || L <= 0 || (L & 63) != 0 || Eh <= 0 || (Eh & 63) != 0 ||
        !std::isfinite(clamp_scale) || !(clamp_scale > 0.0f) ||
        (reinterpret_cast<uintptr_t>(x) & x_align_mask) != 0) {
        throw AurexException("moe_mxfp4_w1_clamped_relu2_bf16: invalid args or alignment");
    }
    const int ks = pick_moe_w1_ksplit(num_dispatches, L, Eh);
    if (ks == 4) return launch_moe_w1_sycl<4, false>(ctx, slots, selected_slots, token_ids, x, h, num_dispatches, 0, L, Eh, clamp_scale, dep_event);
    if (ks == 2) return launch_moe_w1_sycl<2, false>(ctx, slots, selected_slots, token_ids, x, h, num_dispatches, 0, L, Eh, clamp_scale, dep_event);
    return launch_moe_w1_sycl<1, false>(ctx, slots, selected_slots, token_ids, x, h, num_dispatches, 0, L, Eh, clamp_scale, dep_event);
}

sycl::event moe_mxfp4_w2_to_rank_f32(
    Context& ctx,
    const MoeMxfp4SlotDesc* slots,
    const int* selected_slots,
    const int* ranks,
    const int* token_ids,
    const bf16* h,
    float* out_acc,
    int num_dispatches,
    int top_k,
    int Eh,
    int L,
    const sycl::event* dep_event) {
    const uintptr_t h_align_mask = ((Eh & 255) == 0) ? 63u : 31u;
    if (!slots || !selected_slots || !ranks || !token_ids || !h || !out_acc ||
        num_dispatches <= 0 || top_k <= 0 || Eh <= 0 || (Eh & 63) != 0 || L <= 0 || (L & 63) != 0 ||
        (reinterpret_cast<uintptr_t>(h) & h_align_mask) != 0 ||
        (reinterpret_cast<uintptr_t>(out_acc) & 3u) != 0) {
        throw AurexException("moe_mxfp4_w2_to_rank_f32: invalid args or alignment");
    }
    const int ks = pick_moe_w2_ksplit(num_dispatches, Eh, L);
    if (ks == 4) return launch_moe_w2_sycl<4, false>(ctx, slots, selected_slots, ranks, token_ids, h, out_acc, num_dispatches, top_k, Eh, L, dep_event);
    if (ks == 2) return launch_moe_w2_sycl<2, false>(ctx, slots, selected_slots, ranks, token_ids, h, out_acc, num_dispatches, top_k, Eh, L, dep_event);
    return launch_moe_w2_sycl<1, false>(ctx, slots, selected_slots, ranks, token_ids, h, out_acc, num_dispatches, top_k, Eh, L, dep_event);
}

sycl::event moe_mxfp4_w1_clamped_relu2_routed_bf16(
    Context& ctx,
    const MoeMxfp4SlotDesc* resident_slots,
    const int* layer_slot_map,
    const int* router_ids,
    const bf16* x,
    bf16* h,
    int num_tokens,
    int top_k,
    int L,
    int Eh,
    float clamp_scale,
    const sycl::event* dep_event) {
    const uintptr_t x_align_mask = ((L & 255) == 0) ? 63u : 31u;
    if (!resident_slots || !layer_slot_map || !router_ids || !x || !h ||
        num_tokens <= 0 || top_k <= 0 || L <= 0 || (L & 63) != 0 || Eh <= 0 || (Eh & 63) != 0 ||
        !std::isfinite(clamp_scale) || !(clamp_scale > 0.0f) ||
        (reinterpret_cast<uintptr_t>(x) & x_align_mask) != 0) {
        throw AurexException("moe_mxfp4_w1_clamped_relu2_routed_bf16: invalid args or alignment");
    }
    const int ks = pick_moe_w1_ksplit(num_tokens * top_k, L, Eh);
    if (ks == 4) return launch_moe_w1_sycl<4, true>(ctx, resident_slots, layer_slot_map, router_ids, x, h, num_tokens, top_k, L, Eh, clamp_scale, dep_event);
    if (ks == 2) return launch_moe_w1_sycl<2, true>(ctx, resident_slots, layer_slot_map, router_ids, x, h, num_tokens, top_k, L, Eh, clamp_scale, dep_event);
    return launch_moe_w1_sycl<1, true>(ctx, resident_slots, layer_slot_map, router_ids, x, h, num_tokens, top_k, L, Eh, clamp_scale, dep_event);
}

sycl::event moe_mxfp4_w2_to_rank_routed_f32(
    Context& ctx,
    const MoeMxfp4SlotDesc* resident_slots,
    const int* layer_slot_map,
    const int* router_ids,
    const bf16* h,
    float* out_acc,
    int num_tokens,
    int top_k,
    int Eh,
    int L,
    const sycl::event* dep_event) {
    const uintptr_t h_align_mask = ((Eh & 255) == 0) ? 63u : 31u;
    if (!resident_slots || !layer_slot_map || !router_ids || !h || !out_acc ||
        num_tokens <= 0 || top_k <= 0 || Eh <= 0 || (Eh & 63) != 0 || L <= 0 || (L & 63) != 0 ||
        (reinterpret_cast<uintptr_t>(h) & h_align_mask) != 0 ||
        (reinterpret_cast<uintptr_t>(out_acc) & 3u) != 0) {
        throw AurexException("moe_mxfp4_w2_to_rank_routed_f32: invalid args or alignment");
    }
    const int ks = pick_moe_w2_ksplit(num_tokens * top_k, Eh, L);
    if (ks == 4) return launch_moe_w2_sycl<4, true>(ctx, resident_slots, layer_slot_map, router_ids, nullptr, h, out_acc, num_tokens, top_k, Eh, L, dep_event);
    if (ks == 2) return launch_moe_w2_sycl<2, true>(ctx, resident_slots, layer_slot_map, router_ids, nullptr, h, out_acc, num_tokens, top_k, Eh, L, dep_event);
    return launch_moe_w2_sycl<1, true>(ctx, resident_slots, layer_slot_map, router_ids, nullptr, h, out_acc, num_tokens, top_k, Eh, L, dep_event);
}

sycl::event grouped_mxfp4_w1_clamped_relu2_bf16(
    Context& ctx,
    const bf16* A,
    const MoeMxfp4SlotDesc* slots,
    const int32_t* offsets,
    bf16* Out,
    int num_experts,
    int total_rows,
    int Eh,
    int L,
    float clamp_scale,
    const sycl::event* dep_event) {
    if (!A || !slots || !offsets || !Out || num_experts <= 0 || total_rows <= 0 ||
        Eh <= 0 || (Eh & 63) != 0 || L <= 0 || (L & 63) != 0 ||
        !std::isfinite(clamp_scale) || !(clamp_scale > 0.0f) ||
        (reinterpret_cast<uintptr_t>(A) & 15u) != 0) {
        throw AurexException("grouped_mxfp4_w1_clamped_relu2_bf16: invalid args or alignment");
    }
    auto launch = [&]<int BN>() {
        using KTy = EsimdGroupedMxfp4W1Kernel<BN>;
        const std::string key = "esimd_grouped_mxfp4_w1_" + std::to_string(BN) + "_crelu2";
        register_diag_once<KTy>(ctx, key, 9);
        const size_t grid_n = static_cast<size_t>(Eh / BN);
        const size_t max_m_tiles = static_cast<size_t>(total_rows / KTy::kBM) + static_cast<size_t>(num_experts);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(max_m_tiles * grid_n * KTy::kWg), sycl::range<1>(KTy::kWg));
        return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
            if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
            cgh.parallel_for(ndr, KTy{A, slots, offsets, Out, num_experts, total_rows, Eh, L, clamp_scale});
        });
    };
    if ((Eh & 127) == 0) return launch.template operator()<128>();
    return launch.template operator()<64>();
}

sycl::event grouped_mxfp4_w2_f32(
    Context& ctx,
    const bf16* A,
    const MoeMxfp4SlotDesc* slots,
    const int32_t* offsets,
    float* Out,
    int num_experts,
    int total_rows,
    int L,
    int Eh,
    const sycl::event* dep_event) {
    if (!A || !slots || !offsets || !Out || num_experts <= 0 || total_rows <= 0 ||
        L <= 0 || (L & 63) != 0 || Eh <= 0 || (Eh & 63) != 0 ||
        (reinterpret_cast<uintptr_t>(A) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(Out) & 3u) != 0) {
        throw AurexException("grouped_mxfp4_w2_f32: invalid args or alignment");
    }
    auto launch = [&]<int BN>() {
        using KTy = EsimdGroupedMxfp4W2Kernel<BN>;
        const std::string key = "esimd_grouped_mxfp4_w2_" + std::to_string(BN) + "_f32";
        register_diag_once<KTy>(ctx, key, 8);
        const size_t grid_n = static_cast<size_t>(L / BN);
        const size_t max_m_tiles = static_cast<size_t>(total_rows / KTy::kBM) + static_cast<size_t>(num_experts);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(max_m_tiles * grid_n * KTy::kWg), sycl::range<1>(KTy::kWg));
        return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
            if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
            cgh.parallel_for(ndr, KTy{A, slots, offsets, Out, num_experts, total_rows, L, Eh});
        });
    };
    if ((L & 127) == 0) return launch.template operator()<128>();
    return launch.template operator()<64>();
}

sycl::event grouped_mxfp4_w2_col_f32(
    Context& ctx,
    const bf16* A,
    const MoeMxfp4SlotDesc* slots,
    const int32_t* offsets,
    float* Out,
    int num_experts,
    int total_rows,
    int L,
    int Eh,
    const sycl::event* dep_event) {
    if (!A || !slots || !offsets || !Out || num_experts <= 0 || total_rows <= 0 ||
        L <= 0 || (L & 63) != 0 || Eh <= 0 || (Eh & 63) != 0 ||
        (reinterpret_cast<uintptr_t>(A) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(Out) & 3u) != 0) {
        throw AurexException("grouped_mxfp4_w2_col_f32: invalid args or alignment");
    }
    auto launch = [&]<int BN>() {
        using KTy = EsimdGroupedMxfp4W2ColKernel<BN>;
        const std::string key = "esimd_grouped_mxfp4_w2_col_" + std::to_string(BN) + "_f32";
        register_diag_once<KTy>(ctx, key, 8);
        const size_t grid_n = static_cast<size_t>(L / BN);
        const size_t max_m_tiles = static_cast<size_t>(total_rows / KTy::kBM) + static_cast<size_t>(num_experts);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(max_m_tiles * grid_n * KTy::kWg), sycl::range<1>(KTy::kWg));
        return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
            if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
            cgh.parallel_for(ndr, KTy{A, slots, offsets, Out, num_experts, total_rows, L, Eh});
        });
    };
    if ((L & 127) == 0) return launch.template operator()<128>();
    return launch.template operator()<64>();
}

namespace detail {

std::string append_gemv_mxfp4_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales,
    const TensorView& x, const TensorView& y) {
    int N = 0, K = 0;
    validate_mxfp4_params(W_packed, scales, N, K);
    if (!cmd_list) {
        throw AurexException("append_gemv_mxfp4_bf16_l0: null cmd_list");
    }
    if (!x.valid() || !y.valid() || x.dtype != DType::BF16 ||
        (y.dtype != DType::BF16 && y.dtype != DType::F32)) {
        throw AurexException("append_gemv_mxfp4_bf16_l0: invalid dtypes");
    }
    int rows = 1;
    if (x.ndim == 1) {
        if (x.shape[0] != K || y.ndim != 1 || y.shape[0] != N) {
            throw AurexException("append_gemv_mxfp4_bf16_l0: 1D shape mismatch");
        }
    } else if (x.ndim == 2) {
        rows = static_cast<int>(x.shape[0]);
        if (rows <= 0 || x.shape[1] != K || y.ndim != 2 || y.shape[0] != rows || y.shape[1] != N) {
            throw AurexException("append_gemv_mxfp4_bf16_l0: 2D shape mismatch");
        }
    } else {
        throw AurexException("append_gemv_mxfp4_bf16_l0: x must be 1D or 2D");
    }
    const auto* wp = static_cast<const uint8_t*>(W_packed.data);
    const auto* sp = static_cast<const uint8_t*>(scales.data);
    const auto* xp = static_cast<const bf16*>(x.data);
    const bool out_f32 = (y.dtype == DType::F32);
    const bool ptr_aligned =
        ((reinterpret_cast<uintptr_t>(wp) & 63u) == 0) &&
        ((reinterpret_cast<uintptr_t>(xp) & 63u) == 0) &&
        ((reinterpret_cast<uintptr_t>(sp) & 7u) == 0);
    if (rows >= 1 && rows <= 4 && (K & 255) == 0 && ptr_aligned) {
        const GemvDispatchCfg cfg = pick_gemv_cfg(N, K);
        std::string key;
        auto fn = [&]<int RW, int KS, int SR, bool OF>() {
            key = append_gemv_fast_l0<RW, KS, SR, OF>(ctx, cmd_list, wp, sp, xp, y.data, N, K);
        };
        auto dispatch_rows = [&]<bool OF>() {
            switch (rows) {
                case 1: dispatch_gemv_cfg<1, OF>(cfg, fn); break;
                case 2: dispatch_gemv_cfg<2, OF>(cfg, fn); break;
                case 3: dispatch_gemv_cfg<3, OF>(cfg, fn); break;
                case 4: dispatch_gemv_cfg<4, OF>(cfg, fn); break;
            }
        };
        if (out_f32) dispatch_rows.template operator()<true>();
        else dispatch_rows.template operator()<false>();
        return key;
    }
    auto append_fb = [&]<bool OF>() -> std::string {
        using KTy = GemvMxfp4FallbackKernel<OF>;
        const std::string key = std::string("gemv_mxfp4_fb_") + (OF ? "f32" : "bf16");
        ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KTy>(ctx, key, 7).ze_kernel;
        void* yp = y.data;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(wp), &wp), "mxfp4_gemv_fb arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(sp), &sp), "mxfp4_gemv_fb arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(xp), &xp), "mxfp4_gemv_fb arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(yp), &yp), "mxfp4_gemv_fb arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "mxfp4_gemv_fb arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "mxfp4_gemv_fb arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(rows), &rows), "mxfp4_gemv_fb arg6");
        ze_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(mxfp4_gemv_fb)");
        ze_group_count_t d{static_cast<uint32_t>((N + 15) / 16), 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(mxfp4_gemv_fb)");
        return key;
    };
    return out_f32 ? append_fb.template operator()<true>() : append_fb.template operator()<false>();
}

std::string append_gemm_mxfp4_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& A, const TensorView& W_packed,
    const TensorView& scales, const TensorView& C) {
    if (!cmd_list) {
        throw AurexException("append_gemm_mxfp4_bf16_l0: null cmd_list");
    }
    int N = 0, K = 0;
    validate_mxfp4_params(W_packed, scales, N, K);
    if (!A.valid() || !C.valid() || A.ndim != 2 || C.ndim != 2 ||
        A.dtype != DType::BF16 || (C.dtype != DType::BF16 && C.dtype != DType::F32)) {
        throw AurexException("append_gemm_mxfp4_bf16_l0: invalid dtypes");
    }
    const int M = static_cast<int>(A.shape[0]);
    if (M <= 0 || A.shape[1] != K || C.shape[0] != M || C.shape[1] != N) {
        throw AurexException("append_gemm_mxfp4_bf16_l0: shape mismatch");
    }
    if (M <= 4) {
        return append_gemv_mxfp4_bf16_l0(ctx, cmd_list, W_packed, scales, A, C);
    }
    const auto* ap = static_cast<const bf16*>(A.data);
    const auto* wp = static_cast<const uint8_t*>(W_packed.data);
    const auto* sp = static_cast<const uint8_t*>(scales.data);
    const bool out_f32 = (C.dtype == DType::F32);
    const bool ptr_aligned =
        ((reinterpret_cast<uintptr_t>(ap) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(wp) & 31u) == 0);
    if ((K & 63) == 0 && ptr_aligned) {
        const int g128 = ((M + 127) / 128) * ((N + 127) / 128);
        const int g64_128 = ((M + 63) / 64) * ((N + 127) / 128);
        auto go = [&]<bool OF>() -> std::string {
        if (M >= 192 && N >= 128 && g128 >= 64) {
            return append_gemm_xmx_l0<128, 128, OF>(ctx, cmd_list, ap, wp, sp, C.data, M, N, K);
        } else if (N >= 1024 && g64_128 >= 64) {
            return append_gemm_xmx_l0<64, 128, OF>(ctx, cmd_list, ap, wp, sp, C.data, M, N, K);
        }
        return append_gemm_xmx_l0<64, 64, OF>(ctx, cmd_list, ap, wp, sp, C.data, M, N, K);
        };
        return out_f32 ? go.template operator()<true>() : go.template operator()<false>();
    }
    auto append_fb = [&]<bool OF>() -> std::string {
        using KTy = GemmMxfp4FallbackKernel<OF>;
        const std::string key = std::string("gemm_mxfp4_fb_") + (OF ? "f32" : "bf16");
        ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KTy>(ctx, key, 7).ze_kernel;
        void* cp = C.data;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "mxfp4_gemm_fb arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "mxfp4_gemm_fb arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "mxfp4_gemm_fb arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(cp), &cp), "mxfp4_gemm_fb arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(M), &M), "mxfp4_gemm_fb arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "mxfp4_gemm_fb arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "mxfp4_gemm_fb arg6");
        ze_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(mxfp4_gemm_fb)");
        const uint32_t wgs = static_cast<uint32_t>((static_cast<size_t>(M) * N + 15) / 16);
        ze_group_count_t d{wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(mxfp4_gemm_fb)");
        return key;
    };
    return out_f32 ? append_fb.template operator()<true>() : append_fb.template operator()<false>();
}

std::string append_moe_mxfp4_w1_clamped_relu2_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeMxfp4SlotDesc* slots, const int* selected_slots, const int* token_ids,
    const bf16* x, bf16* h,
    int num_dispatches, int L, int Eh, float clamp_scale) {
    const uintptr_t x_align_mask = ((L & 255) == 0) ? 63u : 31u;
    if (!cmd_list || !slots || !selected_slots || !token_ids || !x || !h ||
        num_dispatches <= 0 || L <= 0 || (L & 63) != 0 || Eh <= 0 || (Eh & 63) != 0 ||
        !std::isfinite(clamp_scale) || !(clamp_scale > 0.0f) ||
        (reinterpret_cast<uintptr_t>(x) & x_align_mask) != 0) {
        throw AurexException("append_moe_mxfp4_w1_clamped_relu2_bf16_l0: invalid args or alignment");
    }
    const int ks = pick_moe_w1_ksplit(num_dispatches, L, Eh);
    if (ks == 4) return append_moe_w1_l0<4, false>(ctx, cmd_list, slots, selected_slots, token_ids, x, h, num_dispatches, 0, L, Eh, clamp_scale);
    if (ks == 2) return append_moe_w1_l0<2, false>(ctx, cmd_list, slots, selected_slots, token_ids, x, h, num_dispatches, 0, L, Eh, clamp_scale);
    return append_moe_w1_l0<1, false>(ctx, cmd_list, slots, selected_slots, token_ids, x, h, num_dispatches, 0, L, Eh, clamp_scale);
}

std::string append_moe_mxfp4_w2_to_rank_f32_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeMxfp4SlotDesc* slots, const int* selected_slots,
    const int* ranks, const int* token_ids,
    const bf16* h, float* out_acc,
    int num_dispatches, int top_k, int Eh, int L) {
    const uintptr_t h_align_mask = ((Eh & 255) == 0) ? 63u : 31u;
    if (!cmd_list || !slots || !selected_slots || !ranks || !token_ids || !h || !out_acc ||
        num_dispatches <= 0 || top_k <= 0 || Eh <= 0 || (Eh & 63) != 0 || L <= 0 || (L & 63) != 0 ||
        (reinterpret_cast<uintptr_t>(h) & h_align_mask) != 0 ||
        (reinterpret_cast<uintptr_t>(out_acc) & 3u) != 0) {
        throw AurexException("append_moe_mxfp4_w2_to_rank_f32_l0: invalid args or alignment");
    }
    const int ks = pick_moe_w2_ksplit(num_dispatches, Eh, L);
    if (ks == 4) return append_moe_w2_l0<4, false>(ctx, cmd_list, slots, selected_slots, ranks, token_ids, h, out_acc, num_dispatches, top_k, Eh, L);
    if (ks == 2) return append_moe_w2_l0<2, false>(ctx, cmd_list, slots, selected_slots, ranks, token_ids, h, out_acc, num_dispatches, top_k, Eh, L);
    return append_moe_w2_l0<1, false>(ctx, cmd_list, slots, selected_slots, ranks, token_ids, h, out_acc, num_dispatches, top_k, Eh, L);
}

std::string append_moe_mxfp4_w1_clamped_relu2_routed_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeMxfp4SlotDesc* resident_slots, const int* layer_slot_map,
    const int* router_ids, const bf16* x, bf16* h,
    int num_tokens, int top_k, int L, int Eh, float clamp_scale) {
    const uintptr_t x_align_mask = ((L & 255) == 0) ? 63u : 31u;
    if (!cmd_list || !resident_slots || !layer_slot_map || !router_ids || !x || !h ||
        num_tokens <= 0 || top_k <= 0 || L <= 0 || (L & 63) != 0 || Eh <= 0 || (Eh & 63) != 0 ||
        !std::isfinite(clamp_scale) || !(clamp_scale > 0.0f) ||
        (reinterpret_cast<uintptr_t>(x) & x_align_mask) != 0) {
        throw AurexException("append_moe_mxfp4_w1_clamped_relu2_routed_bf16_l0: invalid args or alignment");
    }
    const int ks = pick_moe_w1_ksplit(num_tokens * top_k, L, Eh);
    if (ks == 4) return append_moe_w1_l0<4, true>(ctx, cmd_list, resident_slots, layer_slot_map, router_ids, x, h, num_tokens, top_k, L, Eh, clamp_scale);
    if (ks == 2) return append_moe_w1_l0<2, true>(ctx, cmd_list, resident_slots, layer_slot_map, router_ids, x, h, num_tokens, top_k, L, Eh, clamp_scale);
    return append_moe_w1_l0<1, true>(ctx, cmd_list, resident_slots, layer_slot_map, router_ids, x, h, num_tokens, top_k, L, Eh, clamp_scale);
}

std::string append_moe_mxfp4_w2_to_rank_routed_f32_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeMxfp4SlotDesc* resident_slots, const int* layer_slot_map,
    const int* router_ids, const bf16* h, float* out_acc,
    int num_tokens, int top_k, int Eh, int L) {
    const uintptr_t h_align_mask = ((Eh & 255) == 0) ? 63u : 31u;
    if (!cmd_list || !resident_slots || !layer_slot_map || !router_ids || !h || !out_acc ||
        num_tokens <= 0 || top_k <= 0 || Eh <= 0 || (Eh & 63) != 0 || L <= 0 || (L & 63) != 0 ||
        (reinterpret_cast<uintptr_t>(h) & h_align_mask) != 0 ||
        (reinterpret_cast<uintptr_t>(out_acc) & 3u) != 0) {
        throw AurexException("append_moe_mxfp4_w2_to_rank_routed_f32_l0: invalid args or alignment");
    }
    const int ks = pick_moe_w2_ksplit(num_tokens * top_k, Eh, L);
    if (ks == 4) return append_moe_w2_l0<4, true>(ctx, cmd_list, resident_slots, layer_slot_map, router_ids, nullptr, h, out_acc, num_tokens, top_k, Eh, L);
    if (ks == 2) return append_moe_w2_l0<2, true>(ctx, cmd_list, resident_slots, layer_slot_map, router_ids, nullptr, h, out_acc, num_tokens, top_k, Eh, L);
    return append_moe_w2_l0<1, true>(ctx, cmd_list, resident_slots, layer_slot_map, router_ids, nullptr, h, out_acc, num_tokens, top_k, Eh, L);
}

} // namespace detail

} // namespace aurex
