#include "aurex/ops_mxfp4.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

namespace {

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

SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 32> dequant_mxfp4_32bytes_to_bf16_pairs(
    esimd_simd<uint8_t, 32> raw32,
    float sc0, float sc1, float sc2, float sc3) {
    esimd_simd<float, 32> sc;
    sc.template select<8, 1>(0)  = sc0;
    sc.template select<8, 1>(8)  = sc1;
    sc.template select<8, 1>(16) = sc2;
    sc.template select<8, 1>(24) = sc3;

    esimd_simd<float, 32> fe = decode_fp4_e2m1_vec<32>(raw32 & uint8_t(0xFu)) * sc;
    esimd_simd<float, 32> fo = decode_fp4_e2m1_vec<32>(raw32 >> uint8_t(4)) * sc;
    esimd_simd<bf16, 32> be = esimd::convert<bf16>(fe);
    esimd_simd<bf16, 32> bo = esimd::convert<bf16>(fo);
    esimd_simd<uint16_t, 32> ue = be.template bit_cast_view<uint16_t>();
    esimd_simd<uint16_t, 32> uo = bo.template bit_cast_view<uint16_t>();
    return esimd::convert<uint32_t>(ue) | (esimd::convert<uint32_t>(uo) << 16);
}

SYCL_ESIMD_FUNCTION inline float reduce_simd32(esimd_simd<float, 32> v) {
    esimd_simd<float, 16> s16 = v.template select<16, 1>(0) + v.template select<16, 1>(16);
    esimd_simd<float, 8> s8 = s16.template select<8, 1>(0) + s16.template select<8, 1>(8);
    esimd_simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
    return (s4[0] + s4[1]) + (s4[2] + s4[3]);
}

// Exact clamped_relu2 matching mlx_mistral_large5.py:
//   clamped = bf16(clamp_scale * tanh(x / clamp_scale))
//   r = max(clamped, 0)
//   out = bf16(r * r)
inline bf16 clamped_relu2_scalar(float x, float clamp_scale) {
    if (!(x > 0.0f)) return bf16(0.0f);
    const float z = x / clamp_scale;
    const float e = sycl::exp(-2.0f * z);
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

template <typename OutT>
inline void write_out_elem(OutT* ptr, size_t idx, float val) {
    if constexpr (std::is_same_v<OutT, bf16>) {
        ptr[idx] = bf16(val);
    } else {
        ptr[idx] = val;
    }
}

template <typename KernelT>
inline void register_diag_once(Context& ctx, const std::string& key, uint32_t args) {
    (void)ctx.kernel_registry().get_or_load<KernelT>(ctx, key, args);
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
// 2. ESIMD High-Bandwidth MXFP4 GEMV (rows 1..4, K % 256 == 0)
// ============================================================

template <int RowsPerWG, int KSplit, int StaticRows, bool OutF32>
struct EsimdMxfp4GemvKernel {
    const uint8_t* W_packed;
    const uint8_t* scales;
    const bf16* X;
    void* Y;
    int N;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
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

        const int half_k = K >> 1;
        const int num_groups = K >> 5; // group_size == 32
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

        // Each block covers 256 K-elements = 128 bytes of packed FP4 = 8 E8M0 scale bytes.
        const int total_blks = K >> 8;
        const int b_per_t = (total_blks + KSplit - 1) / KSplit;
        const int b_start = k_tid * b_per_t;
        const int b_end = std::min(total_blks, b_start + b_per_t);

        if (valid_row && b_start < b_end) {
            for (int b = b_start; b < b_end; ++b) {
                const int k_blk = b << 8;
                auto wu = esimd::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(w_row + (k_blk >> 1)), props_w64);
                esimd_simd<uint8_t, 128> wb = wu.template bit_cast_view<uint8_t>().read();
                esimd_simd<uint8_t, 8> sb = esimd::block_load<uint8_t, 8>(s_row + (b << 3), props_s8);

                // Decode 8 E8M0 bytes -> 8 FP32 scales.
                esimd_simd<uint32_t, 8> se = esimd::convert<uint32_t>(sb);
                esimd_simd<uint32_t, 8> sbits = se << uint32_t(23u);
                sbits.merge(esimd_simd<uint32_t, 8>(0x00400000u), se == uint32_t(0u));
                esimd_simd<float, 8> scv = sbits.template bit_cast_view<float>().read();

                // 4 sub-steps of 64 K-elements = 32 bytes packed = 2 groups of 32.
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int k = k_blk + (sub << 6);
                    esimd_simd<uint8_t, 32> raw = wb.template select<32, 1>(sub * 32).read();
                    esimd_simd<float, 32> sc32;
                    sc32.template select<16, 1>(0)  = static_cast<float>(scv[sub * 2 + 0]);
                    sc32.template select<16, 1>(16) = static_cast<float>(scv[sub * 2 + 1]);
                    esimd_simd<float, 32> w_even =
                        decode_fp4_e2m1_vec<32>(raw & uint8_t(0xFu)) * sc32;
                    esimd_simd<float, 32> w_odd =
                        decode_fp4_e2m1_vec<32>(raw >> uint8_t(4)) * sc32;
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        esimd_simd<bf16, 64> x64 =
                            esimd::block_load<bf16, 64>(X + static_cast<size_t>(r) * K + k, props_x64);
                        esimd_simd<float, 32> x_even =
                            esimd::convert<float>(x64.template select<32, 2>(0).read());
                        esimd_simd<float, 32> x_odd =
                            esimd::convert<float>(x64.template select<32, 2>(1).read());
                        acc[r] += w_even * x_even + w_odd * x_odd;
                    }
                }
            }
        }

        float sums[StaticRows];
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) sums[r] = reduce_simd32(acc[r]);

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
// 3. ESIMD XMX dpasw<8,8> On-The-Fly Dequant MXFP4 GEMM (64x64x64)
//    Double-buffered SLM = 2 * (8192 A + 8192 B) = 32768 B <= 48 KB.
//    Each BK=64 tile covers exactly 2 OCP E8M0 groups of 32.
// ============================================================

constexpr int kMxBM = 64;
constexpr int kMxBN = 64;
constexpr int kMxBK = 64;
constexpr int kMxWG = 32;
constexpr int kMxDpasK = 16;
constexpr int kMxDpasN = 8;
constexpr int kMxAKsteps = kMxBK / kMxDpasK;          // 4
constexpr int kMxBNtiles = kMxBN / kMxDpasN;          // 8
constexpr int kMxBOpBytes = kMxDpasK * kMxDpasN * 2;  // 256
constexpr int kMxAStepBytes = kMxBM * kMxDpasK * 2;   // 2048
constexpr int kMxABufBytes = kMxAKsteps * kMxAStepBytes;            // 8192
constexpr int kMxBBufBytes = kMxAKsteps * kMxBNtiles * kMxBOpBytes; // 8192
constexpr int kMxStageBytes = kMxABufBytes + kMxBBufBytes;          // 16384
constexpr int kMxSlmBytes = 2 * kMxStageBytes;                      // 32768

// Shared XMX 64x64x64 core for dense GEMM (OutF32 or BF16) and grouped MoE W1/W2.
// EpilogueMode: 0 = BF16 linear, 1 = F32 linear, 2 = BF16 clamped_relu2.
template <int EpilogueMode>
SYCL_ESIMD_FUNCTION inline void esimd_mxfp4_xmx_64x64_tile(
    int tid,
    const bf16* A,
    const uint8_t* W_packed,
    const uint8_t* scales,
    void* C,
    int m_base,
    int m_end,
    int n_base,
    int N,
    int K,
    float clamp_scale) {
    const int tid_m = tid >> 2; // 0..7
    const int tid_n = tid & 3;  // 0..3

    const int num_groups = K >> 5; // group_size == 32
    const int nk = K >> 6;         // BK == 64 (2 groups/tile)
    const size_t w_stride = static_cast<size_t>(K >> 1);

    const bool a_aligned16 = ((reinterpret_cast<uintptr_t>(A) & 15u) == 0);
    const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(W_packed) & 15u) == 0);
    const bool c_aligned16 = ((reinterpret_cast<uintptr_t>(C) & 15u) == 0);

    esimd_simd<float, 64> acc0(0.0f);
    esimd_simd<float, 64> acc1(0.0f);

    const int a_load_off = tid_m * 256 + (tid & 1) * 128;
    const int b_khalf = tid >> 4;     // 0 (ksteps 0,1 -> group kt*2+0) or 1 (ksteps 2,3 -> group kt*2+1)
    const int col_grp = tid & 15;     // 0..15 (4 cols each -> 64 cols)
    const int b_ntile = col_grp >> 1; // 0..7
    const int b_half_n = col_grp & 1; // 0 or 1

    const int r0 = m_base + tid * 2;
    const int r1 = r0 + 1;
    const int n_col0 = n_base + col_grp * 4;

    auto stage_tile = [&](int kt, int buf) SYCL_ESIMD_FUNCTION {
        const int a_base = buf * kMxStageBytes;
        const int b_base = a_base + kMxABufBytes;
        const int k0 = kt << 6;

        // --- Stage A[64, 64] -> 4 ksteps of [64, 16] bf16 ---
        esimd_simd<uint16_t, 32> a0_lo(0), a0_hi(0), a1_lo(0), a1_hi(0);
        if (r0 < m_end) {
            const uint16_t* p0 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(r0) * K + k0;
            if (a_aligned16) {
                a0_lo = esimd::block_load<uint16_t, 32>(p0);
                a0_hi = esimd::block_load<uint16_t, 32>(p0 + 32);
            } else {
                for (int i = 0; i < 32; ++i) { a0_lo[i] = p0[i]; a0_hi[i] = p0[i + 32]; }
            }
        }
        if (r1 < m_end) {
            const uint16_t* p1 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(r1) * K + k0;
            if (a_aligned16) {
                a1_lo = esimd::block_load<uint16_t, 32>(p1);
                a1_hi = esimd::block_load<uint16_t, 32>(p1 + 32);
            } else {
                for (int i = 0; i < 32; ++i) { a1_lo[i] = p1[i]; a1_hi[i] = p1[i + 32]; }
            }
        }
        esimd_simd<uint16_t, 32> ak;
        ak.template select<16, 1>(0)  = a0_lo.template select<16, 1>(0);
        ak.template select<16, 1>(16) = a1_lo.template select<16, 1>(0);
        esimd::slm_block_store<uint16_t, 32>(a_base + 0 * kMxAStepBytes + tid * 64, ak);
        ak.template select<16, 1>(0)  = a0_lo.template select<16, 1>(16);
        ak.template select<16, 1>(16) = a1_lo.template select<16, 1>(16);
        esimd::slm_block_store<uint16_t, 32>(a_base + 1 * kMxAStepBytes + tid * 64, ak);
        ak.template select<16, 1>(0)  = a0_hi.template select<16, 1>(0);
        ak.template select<16, 1>(16) = a1_hi.template select<16, 1>(0);
        esimd::slm_block_store<uint16_t, 32>(a_base + 2 * kMxAStepBytes + tid * 64, ak);
        ak.template select<16, 1>(0)  = a0_hi.template select<16, 1>(16);
        ak.template select<16, 1>(16) = a1_hi.template select<16, 1>(16);
        esimd::slm_block_store<uint16_t, 32>(a_base + 3 * kMxAStepBytes + tid * 64, ak);

        // --- Stage & Dequantize 4 cols x 32 K elements (1 E8M0 group) -> B VNNI SLM ---
        const int grp_idx = kt * 2 + b_khalf;
        const int byte_off = (k0 >> 1) + (b_khalf << 4);
        auto dequant_col32 = [&](int n_global) SYCL_ESIMD_FUNCTION -> esimd_simd<uint32_t, 16> {
            if (n_global >= N) return esimd_simd<uint32_t, 16>(0u);
            const float sc = decode_e8m0_dev(scales[static_cast<size_t>(n_global) * num_groups + grp_idx]);
            const uint8_t* wptr = W_packed + static_cast<size_t>(n_global) * w_stride + byte_off;
            esimd_simd<uint8_t, 16> raw;
            if (w_aligned16) {
                raw = esimd::block_load<uint8_t, 16>(wptr);
            } else {
                for (int i = 0; i < 16; ++i) raw[i] = wptr[i];
            }
            esimd_simd<float, 16> fe = decode_fp4_e2m1_vec<16>(raw & uint8_t(0xFu)) * sc;
            esimd_simd<float, 16> fo = decode_fp4_e2m1_vec<16>(raw >> uint8_t(4)) * sc;
            esimd_simd<bf16, 16> be = esimd::convert<bf16>(fe);
            esimd_simd<bf16, 16> bo = esimd::convert<bf16>(fo);
            esimd_simd<uint16_t, 16> ue = be.template bit_cast_view<uint16_t>();
            esimd_simd<uint16_t, 16> uo = bo.template bit_cast_view<uint16_t>();
            return esimd::convert<uint32_t>(ue) | (esimd::convert<uint32_t>(uo) << 16);
        };

        esimd_simd<uint32_t, 16> p0 = dequant_col32(n_col0 + 0);
        esimd_simd<uint32_t, 16> p1 = dequant_col32(n_col0 + 1);
        esimd_simd<uint32_t, 16> p2 = dequant_col32(n_col0 + 2);
        esimd_simd<uint32_t, 16> p3 = dequant_col32(n_col0 + 3);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kstep = b_khalf * 2 + ks;
            const int tile_slm = b_base + (kstep * kMxBNtiles + b_ntile) * kMxBOpBytes + b_half_n * 16;
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                esimd_simd<uint32_t, 4> four;
                four[0] = p0[ks * 8 + kp];
                four[1] = p1[ks * 8 + kp];
                four[2] = p2[ks * 8 + kp];
                four[3] = p3[ks * 8 + kp];
                esimd::slm_block_store<uint32_t, 4>(tile_slm + kp * 32, four);
            }
        }
    };

    for (int kt = 0; kt < nk; ++kt) {
        const int cur = kt & 1;
        stage_tile(kt, cur);
        esimd::barrier();

        const int a_base = cur * kMxStageBytes;
        const int b_base = a_base + kMxABufBytes;
#pragma unroll
        for (int kstep = 0; kstep < kMxAKsteps; ++kstep) {
            esimd_simd<bf16, 64> a_half =
                esimd::slm_block_load<bf16, 64>(a_base + kstep * kMxAStepBytes + a_load_off);
            esimd_simd<bf16, 128> b0 =
                esimd::slm_block_load<bf16, 128>(
                    b_base + (kstep * kMxBNtiles + tid_n * 2 + 0) * kMxBOpBytes);
            esimd_simd<bf16, 128> b1 =
                esimd::slm_block_load<bf16, 128>(
                    b_base + (kstep * kMxBNtiles + tid_n * 2 + 1) * kMxBOpBytes);
            acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b0, a_half);
            acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b1, a_half);
        }
    }

    const int row0 = m_base + tid_m * 8;
    const int col0 = n_base + tid_n * 16;
    const bool full_n = (col0 + 16 <= N) && c_aligned16 && ((N & 7) == 0);

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int r = row0 + m;
        if (r < m_end) {
            esimd_simd<float, 16> row16;
            row16.template select<8, 1>(0) = acc0.template select<8, 1>(m * 8);
            row16.template select<8, 1>(8) = acc1.template select<8, 1>(m * 8);
            if constexpr (EpilogueMode == 1) {
                float* Cf = static_cast<float*>(C);
                if (full_n) {
                    esimd::block_store<float, 16>(Cf + static_cast<size_t>(r) * N + col0, row16);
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
                if (full_n) {
                    esimd::block_store<bf16, 16>(Cb + static_cast<size_t>(r) * N + col0, out16);
                } else {
                    for (int c = 0; c < 16 && col0 + c < N; ++c) {
                        Cb[static_cast<size_t>(r) * N + col0 + c] = out16[c];
                    }
                }
            }
        }
    }
}

template <bool OutF32>
struct EsimdMxfp4GemmDpaswKernel {
    const bf16* A;
    const uint8_t* W_packed;
    const uint8_t* scales;
    void* C;
    int M;
    int N;
    int K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kMxSlmBytes>();
        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int grid_n = (N + kMxBN - 1) / kMxBN;
        const int bm = gid / grid_n;
        const int bn = gid % grid_n;
        esimd_mxfp4_xmx_64x64_tile<OutF32 ? 1 : 0>(
            tid, A, W_packed, scales, C, bm * kMxBM, M, bn * kMxBN, N, K, 16.0f);
    }
};

// Generic SYCL SG16 fallback for GEMM when K % 64 != 0 (K % 32 == 0).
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
        const int row_col = static_cast<int>(it.get_group(0)) * 16 + sg_id;
        const int total = M * N;
        if (row_col >= total) return;
        const int m = row_col / N;
        const int n = row_col - m * N;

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
// 4. Dispatched MoE MXFP4 W1 (+ clamped_relu2) & W2 (-> F32 rank acc)
//    ESIMD 1-thread-per-output-row GEMV, zero SLM LUT, zero spill.
// ============================================================

struct EsimdMoeMxfp4W1ClampedRelu2Kernel {
    const MoeMxfp4SlotDesc* slots;
    const int* selected_slots;
    const int* token_ids;
    const bf16* x;
    bf16* h;
    int num_dispatches;
    int L;
    int Eh;
    float clamp_scale;

    static constexpr int kWg = 32;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t gid = static_cast<size_t>(it.get_global_linear_id());
        const size_t total = static_cast<size_t>(num_dispatches) * static_cast<size_t>(Eh);
        if (gid >= total) return;

        const int d = static_cast<int>(gid / static_cast<size_t>(Eh));
        const int e_row = static_cast<int>(gid - static_cast<size_t>(d) * static_cast<size_t>(Eh));
        const int slot_idx = selected_slots[d];
        const int tok = token_ids[d];
        const MoeMxfp4SlotDesc slot = slots[slot_idx];

        const uint8_t* w_row =
            reinterpret_cast<const uint8_t*>(slot.w1_weight) + static_cast<size_t>(e_row) * (L >> 1);
        const uint8_t* s_row = slot.w1_scales + static_cast<size_t>(e_row) * (L >> 5);
        const bf16* x_row = x + static_cast<size_t>(tok) * L;

        constexpr esimd::properties props_w32{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_x32{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<float, 32> acc(0.0f);
        for (int k = 0; k < L; k += 64) {
            auto wu = esimd::block_load<uint32_t, 8>(
                reinterpret_cast<const uint32_t*>(w_row + (k >> 1)), props_w32);
            esimd_simd<uint8_t, 32> raw = wu.template bit_cast_view<uint8_t>().read();
            const int gi = k >> 5;
            const float sc0 = decode_e8m0_dev(s_row[gi]);
            const float sc1 = decode_e8m0_dev(s_row[gi + 1]);
            esimd_simd<float, 32> sc32;
            sc32.template select<16, 1>(0)  = sc0;
            sc32.template select<16, 1>(16) = sc1;
            esimd_simd<float, 32> w_even = decode_fp4_e2m1_vec<32>(raw & uint8_t(0xFu)) * sc32;
            esimd_simd<float, 32> w_odd  = decode_fp4_e2m1_vec<32>(raw >> uint8_t(4)) * sc32;

            esimd_simd<bf16, 64> x64 = esimd::block_load<bf16, 64>(x_row + k, props_x32);
            esimd_simd<float, 32> xe = esimd::convert<float>(x64.template select<32, 2>(0).read());
            esimd_simd<float, 32> xo = esimd::convert<float>(x64.template select<32, 2>(1).read());
            acc += w_even * xe + w_odd * xo;
        }
        const float sum = reduce_simd32(acc);
        h[gid] = clamped_relu2_scalar(sum, clamp_scale);
    }
};

struct EsimdMoeMxfp4W2ToRankF32Kernel {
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

    static constexpr int kWg = 32;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t gid = static_cast<size_t>(it.get_global_linear_id());
        const size_t total = static_cast<size_t>(num_dispatches) * static_cast<size_t>(L);
        if (gid >= total) return;

        const int d = static_cast<int>(gid / static_cast<size_t>(L));
        const int l_row = static_cast<int>(gid - static_cast<size_t>(d) * static_cast<size_t>(L));
        const int slot_idx = selected_slots[d];
        const int r = ranks[d];
        const int tok = token_ids[d];
        const MoeMxfp4SlotDesc slot = slots[slot_idx];

        const uint8_t* w_row =
            reinterpret_cast<const uint8_t*>(slot.w2_weight) + static_cast<size_t>(l_row) * (Eh >> 1);
        const uint8_t* s_row = slot.w2_scales + static_cast<size_t>(l_row) * (Eh >> 5);
        const bf16* h_row = h + static_cast<size_t>(d) * Eh;

        constexpr esimd::properties props_w32{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_x32{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<float, 32> acc(0.0f);
        for (int k = 0; k < Eh; k += 64) {
            auto wu = esimd::block_load<uint32_t, 8>(
                reinterpret_cast<const uint32_t*>(w_row + (k >> 1)), props_w32);
            esimd_simd<uint8_t, 32> raw = wu.template bit_cast_view<uint8_t>().read();
            const int gi = k >> 5;
            const float sc0 = decode_e8m0_dev(s_row[gi]);
            const float sc1 = decode_e8m0_dev(s_row[gi + 1]);
            esimd_simd<float, 32> sc32;
            sc32.template select<16, 1>(0)  = sc0;
            sc32.template select<16, 1>(16) = sc1;
            esimd_simd<float, 32> w_even = decode_fp4_e2m1_vec<32>(raw & uint8_t(0xFu)) * sc32;
            esimd_simd<float, 32> w_odd  = decode_fp4_e2m1_vec<32>(raw >> uint8_t(4)) * sc32;

            esimd_simd<bf16, 64> x64 = esimd::block_load<bf16, 64>(h_row + k, props_x32);
            esimd_simd<float, 32> xe = esimd::convert<float>(x64.template select<32, 2>(0).read());
            esimd_simd<float, 32> xo = esimd::convert<float>(x64.template select<32, 2>(1).read());
            acc += w_even * xe + w_odd * xo;
        }
        const size_t oi = (static_cast<size_t>(tok) * top_k + r) * L + l_row;
        out_acc[oi] = reduce_simd32(acc);
    }
};

// ============================================================
// 5. Grouped MoE MXFP4 XMX W1 (+ clamped_relu2) & W2 (-> F32)
// ============================================================

template <int EpilogueMode>
struct EsimdGroupedMxfp4XmxKernel {
    const bf16* A;
    const MoeMxfp4SlotDesc* slots;
    const int32_t* offsets;
    void* Out;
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
        esimd::slm_init<kMxSlmBytes>();
        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int grid_n = OutDim / kMxBN;
        const int m_tile_idx = gid / grid_n;
        const int bn = gid % grid_n;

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
            const int tiles = (cnt + kMxBM - 1) / kMxBM;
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

        esimd_mxfp4_xmx_64x64_tile<EpilogueMode>(
            tid, A, w_ptr, s_ptr, Out,
            e_start + local_bm * kMxBM, e_end, bn * kMxBN, OutDim, K, clamp_scale);
    }
};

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
        auto launch_fast = [&]<int StaticRows, bool OutF32>() {
            using KTy = EsimdMxfp4GemvKernel<8, 1, StaticRows, OutF32>;
            const std::string key = "esimd_mxfp4_gemv_r" + std::to_string(StaticRows) +
                (OutF32 ? "_f32" : "_bf16");
            register_diag_once<KTy>(ctx, key, 6);
            const size_t wgs = static_cast<size_t>((N + 7) / 8);
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs * 8), sycl::range<1>(8)),
                KTy{wp, sp, xp, y.data, N, K});
        };
        auto dispatch_rows = [&]<bool OutF32>() {
            switch (rows) {
                case 1: launch_fast.template operator()<1, OutF32>(); break;
                case 2: launch_fast.template operator()<2, OutF32>(); break;
                case 3: launch_fast.template operator()<3, OutF32>(); break;
                case 4: launch_fast.template operator()<4, OutF32>(); break;
            }
        };
        if (out_f32) dispatch_rows.template operator()<true>();
        else dispatch_rows.template operator()<false>();
        return;
    }

    auto launch_fb = [&]<bool OutF32>() {
        using KTy = GemvMxfp4FallbackKernel<OutF32>;
        const std::string key = std::string("gemv_mxfp4_fb_") + (OutF32 ? "f32" : "bf16");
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

    if ((K & 63) == 0) {
        const size_t grid_m = static_cast<size_t>((M + kMxBM - 1) / kMxBM);
        const size_t grid_n = static_cast<size_t>((N + kMxBN - 1) / kMxBN);
        auto ndr = sycl::nd_range<1>(
            sycl::range<1>(grid_m * grid_n * kMxWG), sycl::range<1>(kMxWG));
        if (out_f32) {
            using KTy = EsimdMxfp4GemmDpaswKernel<true>;
            register_diag_once<KTy>(ctx, "esimd_mxfp4_gemm64_f32", 7);
            ctx.sycl_queue().parallel_for(ndr, KTy{ap, wp, sp, C.data, M, N, K});
        } else {
            using KTy = EsimdMxfp4GemmDpaswKernel<false>;
            register_diag_once<KTy>(ctx, "esimd_mxfp4_gemm64_bf16", 7);
            ctx.sycl_queue().parallel_for(ndr, KTy{ap, wp, sp, C.data, M, N, K});
        }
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
    if (!slots || !selected_slots || !token_ids || !x || !h ||
        num_dispatches <= 0 || L <= 0 || (L & 63) != 0 || Eh <= 0 || (Eh & 63) != 0 ||
        !(clamp_scale > 0.0f)) {
        throw AurexException("moe_mxfp4_w1_clamped_relu2_bf16: invalid args");
    }
    using KTy = EsimdMoeMxfp4W1ClampedRelu2Kernel;
    register_diag_once<KTy>(ctx, "esimd_moe_mxfp4_w1_crelu2", 9);
    const size_t total = static_cast<size_t>(num_dispatches) * static_cast<size_t>(Eh);
    const size_t wgs = (total + KTy::kWg - 1) / KTy::kWg;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * KTy::kWg), sycl::range<1>(KTy::kWg));
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(ndr, KTy{slots, selected_slots, token_ids, x, h,
                                  num_dispatches, L, Eh, clamp_scale});
    });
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
    if (!slots || !selected_slots || !ranks || !token_ids || !h || !out_acc ||
        num_dispatches <= 0 || top_k <= 0 || Eh <= 0 || (Eh & 63) != 0 || L <= 0 || (L & 63) != 0) {
        throw AurexException("moe_mxfp4_w2_to_rank_f32: invalid args");
    }
    using KTy = EsimdMoeMxfp4W2ToRankF32Kernel;
    register_diag_once<KTy>(ctx, "esimd_moe_mxfp4_w2_rank_f32", 10);
    const size_t total = static_cast<size_t>(num_dispatches) * static_cast<size_t>(L);
    const size_t wgs = (total + KTy::kWg - 1) / KTy::kWg;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * KTy::kWg), sycl::range<1>(KTy::kWg));
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(ndr, KTy{slots, selected_slots, ranks, token_ids, h, out_acc,
                                  num_dispatches, top_k, Eh, L});
    });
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
        Eh <= 0 || (Eh & 63) != 0 || L <= 0 || (L & 63) != 0 || !(clamp_scale > 0.0f)) {
        throw AurexException("grouped_mxfp4_w1_clamped_relu2_bf16: invalid args");
    }
    const int total_rows_unused = total_rows; (void)total_rows_unused;
    using KTy = EsimdGroupedMxfp4XmxKernel<2>;
    register_diag_once<KTy>(ctx, "esimd_grouped_mxfp4_w1_crelu2", 8);
    const size_t grid_n = static_cast<size_t>(Eh / kMxBN);
    const size_t max_m_tiles = static_cast<size_t>(total_rows / kMxBM) + static_cast<size_t>(num_experts);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(max_m_tiles * grid_n * kMxWG), sycl::range<1>(kMxWG));
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(ndr, KTy{A, slots, offsets, Out, num_experts, total_rows, Eh, L, clamp_scale});
    });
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
        L <= 0 || (L & 63) != 0 || Eh <= 0 || (Eh & 63) != 0) {
        throw AurexException("grouped_mxfp4_w2_f32: invalid args");
    }
    const int total_rows_unused = total_rows; (void)total_rows_unused;
    using KTy = EsimdGroupedMxfp4XmxKernel<1>;
    register_diag_once<KTy>(ctx, "esimd_grouped_mxfp4_w2_f32", 7);
    const size_t grid_n = static_cast<size_t>(L / kMxBN);
    const size_t max_m_tiles = static_cast<size_t>(total_rows / kMxBM) + static_cast<size_t>(num_experts);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(max_m_tiles * grid_n * kMxWG), sycl::range<1>(kMxWG));
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(ndr, KTy{A, slots, offsets, Out, num_experts, total_rows, L, Eh, 16.0f});
    });
}

} // namespace aurex
