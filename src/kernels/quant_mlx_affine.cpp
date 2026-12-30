#include "aurex/ops_mlx_quant.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
namespace exp_esimd = sycl::ext::intel::experimental::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

namespace {

SYCL_ESIMD_FUNCTION inline void mlx_slm_fence_group() {
    esimd::fence<esimd::memory_kind::local, esimd::fence_flush_op::none,
                 esimd::fence_scope::group>();
}

SYCL_ESIMD_FUNCTION inline void mlx_sbar_signal() {
    exp_esimd::split_barrier<exp_esimd::split_barrier_action::signal>();
}

SYCL_ESIMD_FUNCTION inline void mlx_sbar_wait() {
    exp_esimd::split_barrier<exp_esimd::split_barrier_action::wait>();
}

inline int mlx_choose_swizzle(int grid_m, int grid_n) noexcept {
    if (grid_m * grid_n >= 32 && grid_n >= 8) {
        if (grid_m % 4 == 0) return 4;
        if (grid_m % 2 == 0) return 2;
    }
    return 1;
}

inline bool is_valid_mlx_bits(int bits) noexcept {
    return bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8;
}

inline size_t mlx_row_bytes(int K, int bits) noexcept {
    return (static_cast<size_t>(K) * static_cast<size_t>(bits)) >> 3;
}

inline int resolve_mlx_k(const TensorView& W_packed, int bits) {
    if (!is_valid_mlx_bits(bits)) {
        throw AurexException("MLX affine ops only support bits in {2, 3, 4, 5, 6, 8}");
    }
    if (W_packed.ndim != 2 || W_packed.shape[0] <= 0 || W_packed.shape[1] <= 0) {
        throw AurexException("MLX affine W_packed must be a valid 2D tensor");
    }
    if (W_packed.dtype == DType::U32) {
        const int64_t total_bits = W_packed.shape[1] * 32;
        if ((total_bits % bits) != 0) {
            throw AurexException("MLX affine U32 W_packed bit width not divisible by bits");
        }
        return static_cast<int>(total_bits / bits);
    }
    if (W_packed.dtype == DType::U8) {
        const int64_t total_bits = W_packed.shape[1] * 8;
        if ((total_bits % bits) != 0) {
            throw AurexException("MLX affine U8 W_packed bit width not divisible by bits");
        }
        return static_cast<int>(total_bits / bits);
    }
    throw AurexException("MLX affine W_packed must have dtype U32 or U8");
}

template <typename Fn>
decltype(auto) dispatch_mlx_bits(int bits, Fn&& fn) {
    switch (bits) {
        case 2: return fn(std::integral_constant<int, 2>{});
        case 3: return fn(std::integral_constant<int, 3>{});
        case 4: return fn(std::integral_constant<int, 4>{});
        case 5: return fn(std::integral_constant<int, 5>{});
        case 6: return fn(std::integral_constant<int, 6>{});
        case 8: return fn(std::integral_constant<int, 8>{});
        default: throw AurexException("MLX affine ops only support bits in {2, 3, 4, 5, 6, 8}");
    }
}

template <int Bits>
inline uint32_t read_mlx_code_scalar(const uint8_t* w_row, int k) {
    if constexpr (Bits == 8) {
        return w_row[k];
    } else if constexpr (Bits == 4) {
        const uint8_t b = w_row[k >> 1];
        return ((k & 1) == 0) ? (b & 0xFu) : ((b >> 4) & 0xFu);
    } else if constexpr (Bits == 2) {
        const uint8_t b = w_row[k >> 2];
        return (b >> ((k & 3) * 2)) & 0x3u;
    } else {
        // Contiguous little-endian LSB-first bitstream for 3, 5, 6 bits.
        // Max span is (7 + 6 = 13 <= 16 bits), so at most 2 adjacent bytes.
        const size_t bit_pos = static_cast<size_t>(k) * static_cast<size_t>(Bits);
        const size_t byte_idx = bit_pos >> 3;
        const uint32_t shift = static_cast<uint32_t>(bit_pos & 7u);
        uint32_t raw = static_cast<uint32_t>(w_row[byte_idx]);
        if (shift + Bits > 8) {
            raw |= (static_cast<uint32_t>(w_row[byte_idx + 1]) << 8);
        }
        return (raw >> shift) & ((1u << Bits) - 1u);
    }
}

inline const char* mlx_param_suffix(int param_fmt) noexcept {
    return (param_fmt == 2) ? "_f16" : (param_fmt == 1 ? "_bf16" : "_f32");
}

inline void validate_mlx_params_fmt(const TensorView& W_packed,
                                    const TensorView& scales,
                                    const TensorView& biases,
                                    int bits, int group_size,
                                    int& N_out, int& K_out, int& param_fmt_out,
                                    bool allow_f16) {
    if (!W_packed.valid() || !scales.valid() || !biases.valid()) {
        throw AurexException("MLX affine ops require valid W_packed, scales, biases");
    }
    if (group_size <= 0 || (group_size & (group_size - 1)) != 0) {
        throw AurexException("MLX affine group_size must be a positive power of two");
    }
    const int K = resolve_mlx_k(W_packed, bits);
    const int N = static_cast<int>(W_packed.shape[0]);
    if (N <= 0 || K <= 0) {
        throw AurexException("MLX affine requires positive N and K");
    }
    if ((K % group_size) != 0) {
        throw AurexException("MLX affine K must be divisible by group_size");
    }
    const int num_groups = K / group_size;
    if (scales.ndim != 2 || biases.ndim != 2 ||
        scales.shape[0] != N || scales.shape[1] != num_groups ||
        biases.shape[0] != N || biases.shape[1] != num_groups) {
        throw AurexException("MLX affine scales/biases shape mismatch with W_packed");
    }
    if (scales.dtype != biases.dtype) {
        throw AurexException("MLX affine scales and biases must share dtype");
    }
    if (scales.dtype == DType::F32) {
        param_fmt_out = 0;
    } else if (scales.dtype == DType::BF16) {
        param_fmt_out = 1;
    } else if (scales.dtype == DType::F16 && allow_f16 && bits == 8) {
        param_fmt_out = 2;
    } else {
        throw AurexException(
            "MLX affine scales and biases must share dtype BF16, F32, or (bits==8 dequant/gemv/gemm) F16");
    }
    N_out = N;
    K_out = K;
}

inline void validate_mlx_params(const TensorView& W_packed,
                                const TensorView& scales,
                                const TensorView& biases,
                                int bits, int group_size,
                                int& N_out, int& K_out, bool& param_bf16_out) {
    int param_fmt = 0;
    validate_mlx_params_fmt(W_packed, scales, biases, bits, group_size, N_out, K_out, param_fmt, false);
    param_bf16_out = (param_fmt == 1);
}

SYCL_ESIMD_FUNCTION inline float reduce_simd32(esimd_simd<float, 32> v) {
    esimd_simd<float, 16> s16 = v.template select<16, 1>(0) + v.template select<16, 1>(16);
    esimd_simd<float, 8> s8 = s16.template select<8, 1>(0) + s16.template select<8, 1>(8);
    esimd_simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
    return (s4[0] + s4[1]) + (s4[2] + s4[3]);
}

template <int ParamFmt>
inline float load_param_scalar(const void* ptr, size_t idx) {
    if constexpr (ParamFmt == 1) {
        return static_cast<float>(static_cast<const bf16*>(ptr)[idx]);
    } else if constexpr (ParamFmt == 2) {
        return static_cast<float>(static_cast<const f16*>(ptr)[idx]);
    } else {
        return static_cast<const float*>(ptr)[idx];
    }
}

// ============================================================
// 1. Dequantize MLX Affine -> BF16 (optional transpose)
// ============================================================

template <int Bits, int ParamFmt, bool TransposeOut>
struct DequantMlxAffineKernel {
    const uint8_t* W_packed;
    const void* scales;
    const void* biases;
    bf16* out;
    int N;
    int K;
    int group_size;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
        const size_t idx = static_cast<size_t>(it.get_global_linear_id());
        if (idx >= total) return;

        const int n = static_cast<int>(idx / static_cast<size_t>(K));
        const int k = static_cast<int>(idx - static_cast<size_t>(n) * static_cast<size_t>(K));
        const int num_groups = K / group_size;
        const size_t g_idx = static_cast<size_t>(n) * num_groups + static_cast<size_t>(k / group_size);
        const float sc = load_param_scalar<ParamFmt>(scales, g_idx);
        const float bs = load_param_scalar<ParamFmt>(biases, g_idx);

        const size_t w_stride = (static_cast<size_t>(K) * static_cast<size_t>(Bits)) >> 3;
        const uint32_t q = read_mlx_code_scalar<Bits>(W_packed + static_cast<size_t>(n) * w_stride, k);
        const bf16 val = bf16(sycl::fma(static_cast<float>(q), sc, bs));
        if constexpr (TransposeOut) {
            out[static_cast<size_t>(k) * N + n] = val;
        } else {
            out[idx] = val;
        }
    }
};

// ============================================================
// 2. Quantized Embedding Lookup MLX Affine -> BF16
// ============================================================

template <int Bits, bool ParamBf16>
struct EmbeddingLookupMlxAffineKernel {
    const uint8_t* W_packed;
    const void* scales;
    const void* biases;
    const int32_t* token_ids;
    bf16* out;
    int vocab;
    int K;
    int group_size;
    int count;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int row = static_cast<int>(it.get_group(0));
        if (row >= count) return;
        const int tid = token_ids[row];
        const int clamped = (tid >= 0 && tid < vocab) ? tid : 0;

        const int num_groups = K / group_size;
        const size_t p_base = static_cast<size_t>(clamped) * num_groups;
        const size_t w_stride = (static_cast<size_t>(K) * static_cast<size_t>(Bits)) >> 3;
        const uint8_t* w_row = W_packed + static_cast<size_t>(clamped) * w_stride;
        bf16* dst = out + static_cast<size_t>(row) * K;

        const int lid = static_cast<int>(it.get_local_id(0));
        const int lsize = static_cast<int>(it.get_local_range(0));
        for (int k = lid; k < K; k += lsize) {
            const size_t g_idx = p_base + static_cast<size_t>(k / group_size);
            const float sc = load_param_scalar<ParamBf16>(scales, g_idx);
            const float bs = load_param_scalar<ParamBf16>(biases, g_idx);
            const uint32_t q = read_mlx_code_scalar<Bits>(w_row, k);
            dst[k] = bf16(sycl::fma(static_cast<float>(q), sc, bs));
        }
    }
};

// ============================================================
// 3. ESIMD High-Bandwidth MLX 4-bit & 8-bit GEMV (Zero SLM LUT!)
// ============================================================

template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ParamBf16, int GroupSize = 64>
SYCL_ESIMD_FUNCTION inline void esimd_mlx4_gemv_body(
    sycl::nd_item<1> it,
    const uint8_t* W_packed,
    const void* scales,
    const void* biases,
    const bf16* X,
    bf16* Y,
    int N,
    int K) {
    static_assert(GroupSize == 64 || GroupSize == 256);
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
    constexpr int kGrpShift = (GroupSize == 256) ? 8 : 6;
    const int num_groups = K >> kGrpShift;
    const uint8_t* w_row = W_packed + static_cast<size_t>(n) * half_k;
    const size_t p_off = static_cast<size_t>(n) * num_groups;

    constexpr int kSubs = BlockBytes / 32; // 4 (128B/256el) or 8 (256B/512el)
    constexpr int kKShift = (BlockBytes == 256) ? 9 : 8;
    constexpr int kGShift = (GroupSize == 256) ? ((BlockBytes == 256) ? 1 : 0)
                                               : ((BlockBytes == 256) ? 3 : 2);

    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_p{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    auto load_w = [&](int k) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, BlockBytes> {
        auto u = esimd::block_load<uint32_t, BlockBytes / 4>(
            reinterpret_cast<const uint32_t*>(w_row + (k >> 1)), props_w64);
        return u.template bit_cast_view<uint8_t>().read();
    };
    auto load_p = [&](const void* ptr, int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, kSubs> {
        if constexpr (GroupSize == 256) {
            esimd_simd<float, kSubs> v;
            const float v0 = load_param_scalar<ParamBf16>(ptr, p_off + g);
            v.template select<4, 1>(0) = v0;
            if constexpr (kSubs == 8) {
                const float v1 = load_param_scalar<ParamBf16>(ptr, p_off + g + 1);
                v.template select<4, 1>(4) = v1;
            }
            return v;
        } else if constexpr (ParamBf16) {
            return esimd::convert<float>(esimd::block_load<bf16, kSubs>(
                static_cast<const bf16*>(ptr) + p_off + g, props_p));
        } else {
            return esimd::block_load<float, kSubs>(
                static_cast<const float*>(ptr) + p_off + g, props_p);
        }
    };

    esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

    auto process_blk = [&](esimd_simd<uint8_t, BlockBytes>& wb, int k_base,
                           esimd_simd<float, kSubs>& scv,
                           esimd_simd<float, kSubs>& bsv) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int sub = 0; sub < kSubs; ++sub) {
            const int k = k_base + (sub << 6);
            const float sc = scv[sub];
            const float bs = bsv[sub];
            esimd_simd<uint8_t, 32> raw = wb.template select<32, 1>(sub * 32).read();
            // MLX LSB-first: low nibble = even index (2*i), high nibble = odd index (2*i+1)
            esimd_simd<float, 32> w_even = esimd::convert<float>(raw & uint8_t(0xFu)) * sc + bs;
            esimd_simd<float, 32> w_odd  = esimd::convert<float>(raw >> uint8_t(4)) * sc + bs;
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                esimd_simd<bf16, 64> x64 =
                    esimd::block_load<bf16, 64>(X + static_cast<size_t>(r) * K + k, props_x64);
                esimd_simd<float, 32> x_even = esimd::convert<float>(x64.template select<32, 2>(0).read());
                esimd_simd<float, 32> x_odd  = esimd::convert<float>(x64.template select<32, 2>(1).read());
                acc[r] += w_even * x_even + w_odd * x_odd;
            }
        }
    };

    const int total_blks = K >> kKShift;
    const int b_per_t = (total_blks + KSplit - 1) / KSplit;
    const int b_start = k_tid * b_per_t;
    const int b_end = std::min(total_blks, b_start + b_per_t);

    if (valid_row && b_start < b_end) {
        if constexpr (KSplit == 1 && BlockBytes == 256 && ParamBf16 && GroupSize == 64) {
            if (K == 2048) {
                esimd_simd<bf16, 32> s_all = esimd::block_load<bf16, 32>(
                    static_cast<const bf16*>(scales) + p_off, props_p);
                esimd_simd<bf16, 32> b_all = esimd::block_load<bf16, 32>(
                    static_cast<const bf16*>(biases) + p_off, props_p);
                auto w_cur = load_w(0);
#pragma unroll
                for (int b = 0; b < 3; ++b) {
                    auto w_nxt = load_w((b + 1) << 9);
                    esimd_simd<float, 8> scv = esimd::convert<float>(s_all.template select<8, 1>(b * 8).read());
                    esimd_simd<float, 8> bsv = esimd::convert<float>(b_all.template select<8, 1>(b * 8).read());
                    process_blk(w_cur, b << 9, scv, bsv);
                    w_cur = w_nxt;
                }
                esimd_simd<float, 8> scv = esimd::convert<float>(s_all.template select<8, 1>(24).read());
                esimd_simd<float, 8> bsv = esimd::convert<float>(b_all.template select<8, 1>(24).read());
                process_blk(w_cur, 3 << 9, scv, bsv);
            } else {
                auto w_cur = load_w(b_start << kKShift);
                auto s_cur = load_p(scales, b_start << kGShift);
                auto b_cur = load_p(biases, b_start << kGShift);
                for (int b = b_start; b < b_end - 1; ++b) {
                    auto w_nxt = load_w((b + 1) << kKShift);
                    auto s_nxt = load_p(scales, (b + 1) << kGShift);
                    auto b_nxt = load_p(biases, (b + 1) << kGShift);
                    process_blk(w_cur, b << kKShift, s_cur, b_cur);
                    w_cur = w_nxt;
                    s_cur = s_nxt;
                    b_cur = b_nxt;
                }
                process_blk(w_cur, (b_end - 1) << kKShift, s_cur, b_cur);
            }
        } else {
            auto w_cur = load_w(b_start << kKShift);
            auto s_cur = load_p(scales, b_start << kGShift);
            auto b_cur = load_p(biases, b_start << kGShift);
            for (int b = b_start; b < b_end - 1; ++b) {
                auto w_nxt = load_w((b + 1) << kKShift);
                auto s_nxt = load_p(scales, (b + 1) << kGShift);
                auto b_nxt = load_p(biases, (b + 1) << kGShift);
                process_blk(w_cur, b << kKShift, s_cur, b_cur);
                w_cur = w_nxt;
                s_cur = s_nxt;
                b_cur = b_nxt;
            }
            process_blk(w_cur, (b_end - 1) << kKShift, s_cur, b_cur);
        }
    }

    float sums[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        sums[r] = reduce_simd32(acc[r]);
    }

    if constexpr (KSplit == 1) {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            Y[static_cast<size_t>(r) * N + n] = bf16(sums[r]);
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
                    total += esimd::slm_scalar_load<float>(((local_row * KSplit + t) * StaticRows + r) * 4);
                }
                Y[static_cast<size_t>(r) * N + n] = bf16(total);
            }
        }
    }
}

template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ParamBf16, int GroupSize = 64>
struct EsimdMlx4GemvKernel {
    const uint8_t* W_packed;
    const void* scales;
    const void* biases;
    const bf16* X;
    bf16* Y;
    int N;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_mlx4_gemv_body<RowsPerWG, KSplit, BlockBytes, StaticRows, ParamBf16, GroupSize>(
            it, W_packed, scales, biases, X, Y, N, K);
    }
};

template <int RowsPerWG, int KSplit, int StaticRows, int ParamFmt>
SYCL_ESIMD_FUNCTION inline void esimd_mlx8_gemv_body(
    sycl::nd_item<1> it,
    const uint8_t* W_packed,
    const void* scales,
    const void* biases,
    const bf16* X,
    bf16* Y,
    int N,
    int K) {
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

    const int num_groups = K >> 6; // group_size == 64
    const uint8_t* w_row = W_packed + static_cast<size_t>(n) * K;
    const size_t p_off = static_cast<size_t>(n) * num_groups;

    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_p{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    // 256 bytes = 256 uint8 elements = 4 groups of 64
    auto load_w256 = [&](int k) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 256> {
        auto u = esimd::block_load<uint32_t, 64>(
            reinterpret_cast<const uint32_t*>(w_row + k), props_w64);
        return u.template bit_cast_view<uint8_t>().read();
    };
    auto load_p4 = [&](const void* ptr, int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
        if constexpr (ParamFmt == 1) {
            return esimd::convert<float>(esimd::block_load<bf16, 4>(
                static_cast<const bf16*>(ptr) + p_off + g, props_p));
        } else if constexpr (ParamFmt == 2) {
            return esimd::convert<float>(esimd::block_load<f16, 4>(
                static_cast<const f16*>(ptr) + p_off + g, props_p));
        } else {
            return esimd::block_load<float, 4>(
                static_cast<const float*>(ptr) + p_off + g, props_p);
        }
    };

    esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

    auto process_blk = [&](esimd_simd<uint8_t, 256>& wb, int k_base,
                           esimd_simd<float, 4>& scv,
                           esimd_simd<float, 4>& bsv) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k = k_base + (sub << 6);
            const float sc = scv[sub];
            const float bs = bsv[sub];
            esimd_simd<float, 32> w0 =
                esimd::convert<float>(wb.template select<32, 1>(sub * 64 + 0).read()) * sc + bs;
            esimd_simd<float, 32> w1 =
                esimd::convert<float>(wb.template select<32, 1>(sub * 64 + 32).read()) * sc + bs;
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                esimd_simd<bf16, 64> x64 =
                    esimd::block_load<bf16, 64>(X + static_cast<size_t>(r) * K + k, props_x64);
                esimd_simd<float, 32> x0 = esimd::convert<float>(x64.template select<32, 1>(0).read());
                esimd_simd<float, 32> x1 = esimd::convert<float>(x64.template select<32, 1>(32).read());
                acc[r] += w0 * x0 + w1 * x1;
            }
        }
    };

    const int total_blks = K >> 8;
    const int b_per_t = (total_blks + KSplit - 1) / KSplit;
    const int b_start = k_tid * b_per_t;
    const int b_end = std::min(total_blks, b_start + b_per_t);

    if (valid_row && b_start < b_end) {
        auto w_cur = load_w256(b_start << 8);
        auto s_cur = load_p4(scales, b_start << 2);
        auto b_cur = load_p4(biases, b_start << 2);
        for (int b = b_start; b < b_end - 1; ++b) {
            auto w_nxt = load_w256((b + 1) << 8);
            auto s_nxt = load_p4(scales, (b + 1) << 2);
            auto b_nxt = load_p4(biases, (b + 1) << 2);
            process_blk(w_cur, b << 8, s_cur, b_cur);
            w_cur = w_nxt;
            s_cur = s_nxt;
            b_cur = b_nxt;
        }
        process_blk(w_cur, (b_end - 1) << 8, s_cur, b_cur);
    }

    float sums[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        sums[r] = reduce_simd32(acc[r]);
    }

    if constexpr (KSplit == 1) {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            Y[static_cast<size_t>(r) * N + n] = bf16(sums[r]);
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
                    total += esimd::slm_scalar_load<float>(((local_row * KSplit + t) * StaticRows + r) * 4);
                }
                Y[static_cast<size_t>(r) * N + n] = bf16(total);
            }
        }
    }
}

template <int RowsPerWG, int KSplit, int StaticRows, int ParamFmt>
struct EsimdMlx8GemvKernel {
    const uint8_t* W_packed;
    const void* scales;
    const void* biases;
    const bf16* X;
    bf16* Y;
    int N;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_mlx8_gemv_body<RowsPerWG, KSplit, StaticRows, ParamFmt>(
            it, W_packed, scales, biases, X, Y, N, K);
    }
};

// ============================================================
// 4. ESIMD Fused Gate+Up+SwiGLU GEMV (4-bit & 8-bit)
// ============================================================

template <int RowsPerWG, int KSplit, int StaticRows, bool ParamBf16, int GroupSize = 64>
SYCL_ESIMD_FUNCTION inline void esimd_mlx4_gate_up_swiglu_body(
    sycl::nd_item<1> it,
    const uint8_t* W_packed,
    const void* scales,
    const void* biases,
    const bf16* X,
    bf16* Y,
    int ff_dim,
    int K) {
    static_assert(GroupSize == 64 || GroupSize == 256);
    constexpr int kWgThreads = RowsPerWG * KSplit;
    if constexpr (KSplit > 1) {
        esimd::slm_init<kWgThreads * StaticRows * 8>();
    }

    const int lid = static_cast<int>(it.get_local_linear_id());
    const int local_row = lid / KSplit;
    const int k_tid = lid % KSplit;
    const int row = static_cast<int>(it.get_group(0)) * RowsPerWG + local_row;
    const bool valid_row = (row < ff_dim);
    if constexpr (KSplit == 1) {
        if (!valid_row) return;
    }

    const int half_k = K >> 1;
    constexpr int kGrpShift = (GroupSize == 256) ? 8 : 6;
    const int num_groups = K >> kGrpShift;
    const uint8_t* gw_row = W_packed + static_cast<size_t>(row) * half_k;
    const uint8_t* uw_row = W_packed + static_cast<size_t>(ff_dim + row) * half_k;
    const size_t gp_off = static_cast<size_t>(row) * num_groups;
    const size_t up_off = static_cast<size_t>(ff_dim + row) * num_groups;

    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_p{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    auto load_w128 = [&](const uint8_t* w_base, int k) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 128> {
        auto u = esimd::block_load<uint32_t, 32>(
            reinterpret_cast<const uint32_t*>(w_base + (k >> 1)), props_w64);
        return u.template bit_cast_view<uint8_t>().read();
    };
    auto load_p4 = [&](const void* ptr, size_t base_off, int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
        if constexpr (GroupSize == 256) {
            return esimd_simd<float, 4>(load_param_scalar<ParamBf16>(ptr, base_off + g));
        } else if constexpr (ParamBf16) {
            return esimd::convert<float>(esimd::block_load<bf16, 4>(
                static_cast<const bf16*>(ptr) + base_off + g, props_p));
        } else {
            return esimd::block_load<float, 4>(
                static_cast<const float*>(ptr) + base_off + g, props_p);
        }
    };

    esimd_simd<float, 32> g_acc[StaticRows];
    esimd_simd<float, 32> u_acc[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        g_acc[r] = 0.0f;
        u_acc[r] = 0.0f;
    }

    auto process_256 = [&](esimd_simd<uint8_t, 128>& gwb,
                           esimd_simd<uint8_t, 128>& uwb,
                           int k_base,
                           esimd_simd<float, 4>& gs, esimd_simd<float, 4>& gb,
                           esimd_simd<float, 4>& us, esimd_simd<float, 4>& ub) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k = k_base + (sub << 6);
            const float gsc = gs[sub];
            const float gbs = gb[sub];
            const float usc = us[sub];
            const float ubs = ub[sub];
            esimd_simd<uint8_t, 32> graw = gwb.template select<32, 1>(sub * 32).read();
            esimd_simd<float, 32> gwe = esimd::convert<float>(graw & uint8_t(0xFu)) * gsc + gbs;
            esimd_simd<float, 32> gwo = esimd::convert<float>(graw >> uint8_t(4)) * gsc + gbs;
            esimd_simd<uint8_t, 32> uraw = uwb.template select<32, 1>(sub * 32).read();
            esimd_simd<float, 32> uwe = esimd::convert<float>(uraw & uint8_t(0xFu)) * usc + ubs;
            esimd_simd<float, 32> uwo = esimd::convert<float>(uraw >> uint8_t(4)) * usc + ubs;
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                esimd_simd<bf16, 64> x64 =
                    esimd::block_load<bf16, 64>(X + static_cast<size_t>(r) * K + k, props_x64);
                esimd_simd<float, 32> xe = esimd::convert<float>(x64.template select<32, 2>(0).read());
                esimd_simd<float, 32> xo = esimd::convert<float>(x64.template select<32, 2>(1).read());
                g_acc[r] += gwe * xe + gwo * xo;
                u_acc[r] += uwe * xe + uwo * xo;
            }
        }
    };

    const bool use_256 = (StaticRows == 1) && ((K & 511) == 0) && ((K >> 9) >= KSplit);
    if (use_256) {
        auto load_w256 = [&](const uint8_t* w_base, int k) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 256> {
            auto u = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(w_base + (k >> 1)), props_w64);
            return u.template bit_cast_view<uint8_t>().read();
        };
        auto load_p8 = [&](const void* ptr, size_t base_off, int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 8> {
            if constexpr (GroupSize == 256) {
                esimd_simd<float, 8> v;
                v.template select<4, 1>(0) = load_param_scalar<ParamBf16>(ptr, base_off + g);
                v.template select<4, 1>(4) = load_param_scalar<ParamBf16>(ptr, base_off + g + 1);
                return v;
            } else if constexpr (ParamBf16) {
                return esimd::convert<float>(esimd::block_load<bf16, 8>(
                    static_cast<const bf16*>(ptr) + base_off + g, props_p));
            } else {
                return esimd::block_load<float, 8>(
                    static_cast<const float*>(ptr) + base_off + g, props_p);
            }
        };
        constexpr int kGShift512 = (GroupSize == 256) ? 1 : 3;
        const int total_blks = K >> 9;
        const int b_per_t = (total_blks + KSplit - 1) / KSplit;
        const int b_start = k_tid * b_per_t;
        const int b_end = std::min(total_blks, b_start + b_per_t);
        if (valid_row && b_start < b_end) {
            auto gw_cur = load_w256(gw_row, b_start << 9);
            auto uw_cur = load_w256(uw_row, b_start << 9);
            auto gs_cur = load_p8(scales, gp_off, b_start << kGShift512);
            auto gb_cur = load_p8(biases, gp_off, b_start << kGShift512);
            auto us_cur = load_p8(scales, up_off, b_start << kGShift512);
            auto ub_cur = load_p8(biases, up_off, b_start << kGShift512);
            for (int b = b_start; b < b_end - 1; ++b) {
                auto gw_nxt = load_w256(gw_row, (b + 1) << 9);
                auto uw_nxt = load_w256(uw_row, (b + 1) << 9);
                auto gs_nxt = load_p8(scales, gp_off, (b + 1) << kGShift512);
                auto gb_nxt = load_p8(biases, gp_off, (b + 1) << kGShift512);
                auto us_nxt = load_p8(scales, up_off, (b + 1) << kGShift512);
                auto ub_nxt = load_p8(biases, up_off, (b + 1) << kGShift512);
                esimd_simd<uint8_t, 128> g0 = gw_cur.template select<128, 1>(0).read();
                esimd_simd<uint8_t, 128> u0 = uw_cur.template select<128, 1>(0).read();
                esimd_simd<float, 4> gs0 = gs_cur.template select<4, 1>(0).read();
                esimd_simd<float, 4> gb0 = gb_cur.template select<4, 1>(0).read();
                esimd_simd<float, 4> us0 = us_cur.template select<4, 1>(0).read();
                esimd_simd<float, 4> ub0 = ub_cur.template select<4, 1>(0).read();
                process_256(g0, u0, b << 9, gs0, gb0, us0, ub0);
                esimd_simd<uint8_t, 128> g1 = gw_cur.template select<128, 1>(128).read();
                esimd_simd<uint8_t, 128> u1 = uw_cur.template select<128, 1>(128).read();
                esimd_simd<float, 4> gs1 = gs_cur.template select<4, 1>(4).read();
                esimd_simd<float, 4> gb1 = gb_cur.template select<4, 1>(4).read();
                esimd_simd<float, 4> us1 = us_cur.template select<4, 1>(4).read();
                esimd_simd<float, 4> ub1 = ub_cur.template select<4, 1>(4).read();
                process_256(g1, u1, (b << 9) + 256, gs1, gb1, us1, ub1);
                gw_cur = gw_nxt; uw_cur = uw_nxt;
                gs_cur = gs_nxt; gb_cur = gb_nxt;
                us_cur = us_nxt; ub_cur = ub_nxt;
            }
            const int lb = b_end - 1;
            esimd_simd<uint8_t, 128> g0 = gw_cur.template select<128, 1>(0).read();
            esimd_simd<uint8_t, 128> u0 = uw_cur.template select<128, 1>(0).read();
            esimd_simd<float, 4> gs0 = gs_cur.template select<4, 1>(0).read();
            esimd_simd<float, 4> gb0 = gb_cur.template select<4, 1>(0).read();
            esimd_simd<float, 4> us0 = us_cur.template select<4, 1>(0).read();
            esimd_simd<float, 4> ub0 = ub_cur.template select<4, 1>(0).read();
            process_256(g0, u0, lb << 9, gs0, gb0, us0, ub0);
            esimd_simd<uint8_t, 128> g1 = gw_cur.template select<128, 1>(128).read();
            esimd_simd<uint8_t, 128> u1 = uw_cur.template select<128, 1>(128).read();
            esimd_simd<float, 4> gs1 = gs_cur.template select<4, 1>(4).read();
            esimd_simd<float, 4> gb1 = gb_cur.template select<4, 1>(4).read();
            esimd_simd<float, 4> us1 = us_cur.template select<4, 1>(4).read();
            esimd_simd<float, 4> ub1 = ub_cur.template select<4, 1>(4).read();
            process_256(g1, u1, (lb << 9) + 256, gs1, gb1, us1, ub1);
        }
    } else {
        const int total_blks = K >> 8;
        const int b_per_t = (total_blks + KSplit - 1) / KSplit;
        const int b_start = k_tid * b_per_t;
        const int b_end = std::min(total_blks, b_start + b_per_t);

        constexpr int kGShift256 = (GroupSize == 256) ? 0 : 2;
        if (valid_row && b_start < b_end) {
            auto gw_cur = load_w128(gw_row, b_start << 8);
            auto uw_cur = load_w128(uw_row, b_start << 8);
            auto gs_cur = load_p4(scales, gp_off, b_start << kGShift256);
            auto gb_cur = load_p4(biases, gp_off, b_start << kGShift256);
            auto us_cur = load_p4(scales, up_off, b_start << kGShift256);
            auto ub_cur = load_p4(biases, up_off, b_start << kGShift256);
            for (int b = b_start; b < b_end - 1; ++b) {
                auto gw_nxt = load_w128(gw_row, (b + 1) << 8);
                auto uw_nxt = load_w128(uw_row, (b + 1) << 8);
                auto gs_nxt = load_p4(scales, gp_off, (b + 1) << kGShift256);
                auto gb_nxt = load_p4(biases, gp_off, (b + 1) << kGShift256);
                auto us_nxt = load_p4(scales, up_off, (b + 1) << kGShift256);
                auto ub_nxt = load_p4(biases, up_off, (b + 1) << kGShift256);
                process_256(gw_cur, uw_cur, b << 8, gs_cur, gb_cur, us_cur, ub_cur);
                gw_cur = gw_nxt; uw_cur = uw_nxt;
                gs_cur = gs_nxt; gb_cur = gb_nxt;
                us_cur = us_nxt; ub_cur = ub_nxt;
            }
            process_256(gw_cur, uw_cur, (b_end - 1) << 8, gs_cur, gb_cur, us_cur, ub_cur);
        }
    }

    float gsums[StaticRows], usums[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        gsums[r] = reduce_simd32(g_acc[r]);
        usums[r] = reduce_simd32(u_acc[r]);
    }

    if constexpr (KSplit == 1) {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            const float sig = 1.0f / (1.0f + sycl::exp(-gsums[r]));
            Y[static_cast<size_t>(r) * ff_dim + row] = bf16((gsums[r] * sig) * usums[r]);
        }
    } else {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            esimd::slm_scalar_store<float>((lid * StaticRows + r) * 8 + 0, gsums[r]);
            esimd::slm_scalar_store<float>((lid * StaticRows + r) * 8 + 4, usums[r]);
        }
        esimd::barrier();
        if (valid_row && k_tid == 0) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                float gt = gsums[r], ut = usums[r];
#pragma unroll
                for (int t = 1; t < KSplit; ++t) {
                    gt += esimd::slm_scalar_load<float>(((local_row * KSplit + t) * StaticRows + r) * 8 + 0);
                    ut += esimd::slm_scalar_load<float>(((local_row * KSplit + t) * StaticRows + r) * 8 + 4);
                }
                const float sig = 1.0f / (1.0f + sycl::exp(-gt));
                Y[static_cast<size_t>(r) * ff_dim + row] = bf16((gt * sig) * ut);
            }
        }
    }
}

struct MlxEmptyGrfBase {};
struct MlxGrf256Base {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }
};

template <int RowsPerWG, int KSplit, int StaticRows, bool ParamBf16, int GroupSize = 64>
struct EsimdMlx4GateUpSwigluKernel
    : std::conditional_t<(StaticRows >= 7), MlxGrf256Base, MlxEmptyGrfBase> {
    const uint8_t* W_packed;
    const void* scales;
    const void* biases;
    const bf16* X;
    bf16* Y;
    int ff_dim;
    int K;

    EsimdMlx4GateUpSwigluKernel(const uint8_t* wp, const void* sp, const void* bp,
                                const bf16* xp, bf16* yp, int ff, int k)
        : W_packed(wp), scales(sp), biases(bp), X(xp), Y(yp), ff_dim(ff), K(k) {}

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_mlx4_gate_up_swiglu_body<RowsPerWG, KSplit, StaticRows, ParamBf16, GroupSize>(
            it, W_packed, scales, biases, X, Y, ff_dim, K);
    }
};

template <int RowsPerWG, int KSplit, int StaticRows, bool ParamBf16>
SYCL_ESIMD_FUNCTION inline void esimd_mlx8_gate_up_swiglu_body(
    sycl::nd_item<1> it,
    const uint8_t* W_packed,
    const void* scales,
    const void* biases,
    const bf16* X,
    bf16* Y,
    int ff_dim,
    int K) {
    constexpr int kWgThreads = RowsPerWG * KSplit;
    if constexpr (KSplit > 1) {
        esimd::slm_init<kWgThreads * StaticRows * 8>();
    }

    const int lid = static_cast<int>(it.get_local_linear_id());
    const int local_row = lid / KSplit;
    const int k_tid = lid % KSplit;
    const int row = static_cast<int>(it.get_group(0)) * RowsPerWG + local_row;
    const bool valid_row = (row < ff_dim);
    if constexpr (KSplit == 1) {
        if (!valid_row) return;
    }

    const int num_groups = K >> 6;
    const uint8_t* gw_row = W_packed + static_cast<size_t>(row) * K;
    const uint8_t* uw_row = W_packed + static_cast<size_t>(ff_dim + row) * K;
    const size_t gp_off = static_cast<size_t>(row) * num_groups;
    const size_t up_off = static_cast<size_t>(ff_dim + row) * num_groups;

    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_p{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    // Process 128 elements (2 groups of 64) per step to keep GRF pressure low with zero spill
    auto load_w128 = [&](const uint8_t* w_base, int k) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 128> {
        auto u = esimd::block_load<uint32_t, 32>(
            reinterpret_cast<const uint32_t*>(w_base + k), props_w64);
        return u.template bit_cast_view<uint8_t>().read();
    };
    auto load_p4 = [&](const void* ptr, size_t base_off, int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
        if constexpr (ParamBf16) {
            return esimd::convert<float>(esimd::block_load<bf16, 4>(
                static_cast<const bf16*>(ptr) + base_off + g, props_p));
        } else {
            return esimd::block_load<float, 4>(
                static_cast<const float*>(ptr) + base_off + g, props_p);
        }
    };

    esimd_simd<float, 32> g_acc[StaticRows];
    esimd_simd<float, 32> u_acc[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        g_acc[r] = 0.0f;
        u_acc[r] = 0.0f;
    }

    const int total_blks = K >> 8; // 256 elements = 4 groups
    const int b_per_t = (total_blks + KSplit - 1) / KSplit;
    const int b_start = k_tid * b_per_t;
    const int b_end = std::min(total_blks, b_start + b_per_t);

    if (valid_row && b_start < b_end) {
        for (int b = b_start; b < b_end; ++b) {
            const int k_blk = b << 8;
            const int g_blk = b << 2;
            const auto gs = load_p4(scales, gp_off, g_blk);
            const auto gb = load_p4(biases, gp_off, g_blk);
            const auto us = load_p4(scales, up_off, g_blk);
            const auto ub = load_p4(biases, up_off, g_blk);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int k_h = k_blk + (half << 7);
                auto gwb = load_w128(gw_row, k_h);
                auto uwb = load_w128(uw_row, k_h);
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int gidx = half * 2 + sub;
                    const int k = k_h + (sub << 6);
                    const float gsc = gs[gidx];
                    const float gbs = gb[gidx];
                    const float usc = us[gidx];
                    const float ubs = ub[gidx];
                    esimd_simd<float, 32> gw0 =
                        esimd::convert<float>(gwb.template select<32, 1>(sub * 64 + 0).read()) * gsc + gbs;
                    esimd_simd<float, 32> gw1 =
                        esimd::convert<float>(gwb.template select<32, 1>(sub * 64 + 32).read()) * gsc + gbs;
                    esimd_simd<float, 32> uw0 =
                        esimd::convert<float>(uwb.template select<32, 1>(sub * 64 + 0).read()) * usc + ubs;
                    esimd_simd<float, 32> uw1 =
                        esimd::convert<float>(uwb.template select<32, 1>(sub * 64 + 32).read()) * usc + ubs;
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        esimd_simd<bf16, 64> x64 =
                            esimd::block_load<bf16, 64>(X + static_cast<size_t>(r) * K + k, props_x64);
                        esimd_simd<float, 32> x0 = esimd::convert<float>(x64.template select<32, 1>(0).read());
                        esimd_simd<float, 32> x1 = esimd::convert<float>(x64.template select<32, 1>(32).read());
                        g_acc[r] += gw0 * x0 + gw1 * x1;
                        u_acc[r] += uw0 * x0 + uw1 * x1;
                    }
                }
            }
        }
    }

    float gsums[StaticRows], usums[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        gsums[r] = reduce_simd32(g_acc[r]);
        usums[r] = reduce_simd32(u_acc[r]);
    }

    if constexpr (KSplit == 1) {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            const float sig = 1.0f / (1.0f + sycl::exp(-gsums[r]));
            Y[static_cast<size_t>(r) * ff_dim + row] = bf16((gsums[r] * sig) * usums[r]);
        }
    } else {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            esimd::slm_scalar_store<float>((lid * StaticRows + r) * 8 + 0, gsums[r]);
            esimd::slm_scalar_store<float>((lid * StaticRows + r) * 8 + 4, usums[r]);
        }
        esimd::barrier();
        if (valid_row && k_tid == 0) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                float gt = gsums[r], ut = usums[r];
#pragma unroll
                for (int t = 1; t < KSplit; ++t) {
                    gt += esimd::slm_scalar_load<float>(((local_row * KSplit + t) * StaticRows + r) * 8 + 0);
                    ut += esimd::slm_scalar_load<float>(((local_row * KSplit + t) * StaticRows + r) * 8 + 4);
                }
                const float sig = 1.0f / (1.0f + sycl::exp(-gt));
                Y[static_cast<size_t>(r) * ff_dim + row] = bf16((gt * sig) * ut);
            }
        }
    }
}

template <int RowsPerWG, int KSplit, int StaticRows, bool ParamBf16>
struct EsimdMlx8GateUpSwigluKernel
    : std::conditional_t<(StaticRows >= 7), MlxGrf256Base, MlxEmptyGrfBase> {
    const uint8_t* W_packed;
    const void* scales;
    const void* biases;
    const bf16* X;
    bf16* Y;
    int ff_dim;
    int K;

    EsimdMlx8GateUpSwigluKernel(const uint8_t* wp, const void* sp, const void* bp,
                                const bf16* xp, bf16* yp, int ff, int k)
        : W_packed(wp), scales(sp), biases(bp), X(xp), Y(yp), ff_dim(ff), K(k) {}

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_mlx8_gate_up_swiglu_body<RowsPerWG, KSplit, StaticRows, ParamBf16>(
            it, W_packed, scales, biases, X, Y, ff_dim, K);
    }
};

// ============================================================
// 4b. ESIMD Bitstream Unpackers & GEMV / SwiGLU Kernels for 2/3/5/6-bit
//     Pure 32-bit vector ALU, contiguous linear output order, zero SLM LUT.
// ============================================================

SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 32> unpack_mlx2_32(uint32_t w0, uint32_t w1) {
    esimd_simd<uint32_t, 32> v;
    v.template select<8, 1>(0)  = w0;
    v.template select<8, 1>(8)  = w0 >> 16;
    v.template select<8, 1>(16) = w1;
    v.template select<8, 1>(24) = w1 >> 16;
    esimd_simd<uint32_t, 32> s;
    const esimd_simd<uint32_t, 8> s8(0u, 2u);
    s.template select<8, 1>(0)  = s8;
    s.template select<8, 1>(8)  = s8;
    s.template select<8, 1>(16) = s8;
    s.template select<8, 1>(24) = s8;
    return (v >> s) & 0x3u;
}

// Note: mask the high word before left-shifting so LLVM InstCombine does not
// fold `(lo >> R) | (hi << (32-R))` into `llvm.fshl.i32`, which emits a
// non-VC SPIR-V helper (`spirv.llvm_fshl_i32`) that breaks IGC VLD under DG2 AOT.
SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 32> unpack_mlx3_32(uint32_t w0, uint32_t w1, uint32_t w2) {
    esimd_simd<uint32_t, 32> v;
    v.template select<8, 1>(0)  = w0;
    v.template select<8, 1>(8)  = (w0 >> 24) | ((w1 & 0xFFFFu) << 8);
    v.template select<8, 1>(16) = (w1 >> 16) | ((w2 & 0xFFu) << 16);
    v.template select<8, 1>(24) = w2 >> 8;
    esimd_simd<uint32_t, 32> s;
    const esimd_simd<uint32_t, 8> s8(0u, 3u);
    s.template select<8, 1>(0)  = s8;
    s.template select<8, 1>(8)  = s8;
    s.template select<8, 1>(16) = s8;
    s.template select<8, 1>(24) = s8;
    return (v >> s) & 0x7u;
}

SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 32> unpack_mlx5_32(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4) {
    esimd_simd<uint32_t, 32> v;
    v.template select<4, 1>(0)  = w0;
    v.template select<4, 1>(4)  = (w0 >> 20) | ((w1 & 0xFFu) << 12);
    v.template select<4, 1>(8)  = w1 >> 8;
    v.template select<4, 1>(12) = (w1 >> 28) | ((w2 & 0xFFFFu) << 4);
    v.template select<4, 1>(16) = (w2 >> 16) | ((w3 & 0xFu) << 16);
    v.template select<4, 1>(20) = w3 >> 4;
    v.template select<4, 1>(24) = (w3 >> 24) | ((w4 & 0xFFFu) << 8);
    v.template select<4, 1>(28) = w4 >> 12;
    esimd_simd<uint32_t, 32> s;
    const esimd_simd<uint32_t, 4> s4(0u, 5u);
    s.template select<4, 1>(0)  = s4;
    s.template select<4, 1>(4)  = s4;
    s.template select<4, 1>(8)  = s4;
    s.template select<4, 1>(12) = s4;
    s.template select<4, 1>(16) = s4;
    s.template select<4, 1>(20) = s4;
    s.template select<4, 1>(24) = s4;
    s.template select<4, 1>(28) = s4;
    return (v >> s) & 0x1Fu;
}

SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 32> unpack_mlx6_32(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5) {
    esimd_simd<uint32_t, 32> v;
    v.template select<4, 1>(0)  = w0;
    v.template select<4, 1>(4)  = (w0 >> 24) | ((w1 & 0xFFFFu) << 8);
    v.template select<4, 1>(8)  = (w1 >> 16) | ((w2 & 0xFFu) << 16);
    v.template select<4, 1>(12) = w2 >> 8;
    v.template select<4, 1>(16) = w3;
    v.template select<4, 1>(20) = (w3 >> 24) | ((w4 & 0xFFFFu) << 8);
    v.template select<4, 1>(24) = (w4 >> 16) | ((w5 & 0xFFu) << 16);
    v.template select<4, 1>(28) = w5 >> 8;
    esimd_simd<uint32_t, 32> s;
    const esimd_simd<uint32_t, 4> s4(0u, 6u);
    s.template select<4, 1>(0)  = s4;
    s.template select<4, 1>(4)  = s4;
    s.template select<4, 1>(8)  = s4;
    s.template select<4, 1>(12) = s4;
    s.template select<4, 1>(16) = s4;
    s.template select<4, 1>(20) = s4;
    s.template select<4, 1>(24) = s4;
    s.template select<4, 1>(28) = s4;
    return (v >> s) & 0x3Fu;
}

template <int Bits, int VecN>
SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 32> unpack_mlx_bits_32_from_vec(
    const esimd_simd<uint32_t, VecN>& w, int off) {
    if constexpr (Bits == 2) {
        return unpack_mlx2_32(w[off + 0], w[off + 1]);
    } else if constexpr (Bits == 3) {
        return unpack_mlx3_32(w[off + 0], w[off + 1], w[off + 2]);
    } else if constexpr (Bits == 5) {
        return unpack_mlx5_32(w[off + 0], w[off + 1], w[off + 2], w[off + 3], w[off + 4]);
    } else {
        static_assert(Bits == 6);
        return unpack_mlx6_32(w[off + 0], w[off + 1], w[off + 2],
                              w[off + 3], w[off + 4], w[off + 5]);
    }
}

template <int Bits, int KS, int VecN>
SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 16> unpack_mlx_bits_16_from_vec(
    const esimd_simd<uint32_t, VecN>& w) {
    if constexpr (Bits == 2) {
        const uint32_t u = w[KS];
        esimd_simd<uint32_t, 16> v;
        v.template select<8, 1>(0) = u;
        v.template select<8, 1>(8) = u >> 16;
        esimd_simd<uint32_t, 16> s;
        const esimd_simd<uint32_t, 8> s8(0u, 2u);
        s.template select<8, 1>(0) = s8;
        s.template select<8, 1>(8) = s8;
        return (v >> s) & 0x3u;
    } else if constexpr (Bits == 3) {
        constexpr int base = (KS >> 1) * 3;
        uint32_t t0 = 0, t1 = 0;
        if constexpr ((KS & 1) == 0) {
            t0 = w[base + 0];
            t1 = (w[base + 0] >> 24) | ((w[base + 1] & 0xFFFFu) << 8);
        } else {
            t0 = (w[base + 1] >> 16) | ((w[base + 2] & 0xFFu) << 16);
            t1 = w[base + 2] >> 8;
        }
        esimd_simd<uint32_t, 16> v;
        v.template select<8, 1>(0) = t0;
        v.template select<8, 1>(8) = t1;
        esimd_simd<uint32_t, 16> s;
        const esimd_simd<uint32_t, 8> s8(0u, 3u);
        s.template select<8, 1>(0) = s8;
        s.template select<8, 1>(8) = s8;
        return (v >> s) & 0x7u;
    } else if constexpr (Bits == 5) {
        constexpr int base = (KS >> 1) * 5;
        uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        if constexpr ((KS & 1) == 0) {
            p0 = w[base + 0];
            p1 = (w[base + 0] >> 20) | ((w[base + 1] & 0xFFu) << 12);
            p2 = w[base + 1] >> 8;
            p3 = (w[base + 1] >> 28) | ((w[base + 2] & 0xFFFFu) << 4);
        } else {
            p0 = (w[base + 2] >> 16) | ((w[base + 3] & 0xFu) << 16);
            p1 = w[base + 3] >> 4;
            p2 = (w[base + 3] >> 24) | ((w[base + 4] & 0xFFFu) << 8);
            p3 = w[base + 4] >> 12;
        }
        esimd_simd<uint32_t, 16> v;
        v.template select<4, 1>(0)  = p0;
        v.template select<4, 1>(4)  = p1;
        v.template select<4, 1>(8)  = p2;
        v.template select<4, 1>(12) = p3;
        esimd_simd<uint32_t, 16> s;
        const esimd_simd<uint32_t, 4> s4(0u, 5u);
        s.template select<4, 1>(0)  = s4;
        s.template select<4, 1>(4)  = s4;
        s.template select<4, 1>(8)  = s4;
        s.template select<4, 1>(12) = s4;
        return (v >> s) & 0x1Fu;
    } else {
        static_assert(Bits == 6);
        constexpr int base = KS * 3;
        const uint32_t u0 = w[base + 0];
        const uint32_t u1 = w[base + 1];
        const uint32_t u2 = w[base + 2];
        esimd_simd<uint32_t, 16> v;
        v.template select<4, 1>(0)  = u0;
        v.template select<4, 1>(4)  = (u0 >> 24) | ((u1 & 0xFFFFu) << 8);
        v.template select<4, 1>(8)  = (u1 >> 16) | ((u2 & 0xFFu) << 16);
        v.template select<4, 1>(12) = u2 >> 8;
        esimd_simd<uint32_t, 16> s;
        const esimd_simd<uint32_t, 4> s4(0u, 6u);
        s.template select<4, 1>(0)  = s4;
        s.template select<4, 1>(4)  = s4;
        s.template select<4, 1>(8)  = s4;
        s.template select<4, 1>(12) = s4;
        return (v >> s) & 0x3Fu;
    }
}

template <int Bits, int RowsPerWG, int KSplit, int StaticRows, bool ParamBf16>
SYCL_ESIMD_FUNCTION inline void esimd_mlx_bit_gemv_body(
    sycl::nd_item<1> it,
    const uint8_t* W_packed,
    const void* scales,
    const void* biases,
    const bf16* X,
    bf16* Y,
    int N,
    int K) {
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

    constexpr int kWordsPer256 = 8 * Bits; // 16 (2b), 24 (3b), 40 (5b), 48 (6b)
    constexpr int kWordsPer64 = 2 * Bits;
    constexpr int kWReg = (Bits == 2) ? 16 : (Bits == 3) ? 32 : 64;

    const int num_groups = K >> 6; // group_size == 64
    const size_t row_words = (static_cast<size_t>(K) * Bits) >> 5;
    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(W_packed) + static_cast<size_t>(n) * row_words;
    const size_t p_off = static_cast<size_t>(n) * num_groups;

    constexpr esimd::properties props_w32{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_p{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    auto load_w256 = [&](int b_idx) SYCL_ESIMD_FUNCTION -> esimd_simd<uint32_t, kWReg> {
        const uint32_t* wp = w_row + static_cast<size_t>(b_idx) * kWordsPer256;
        esimd_simd<uint32_t, kWReg> w;
        if constexpr (Bits == 2) {
            w = esimd::block_load<uint32_t, 16>(wp, props_w32);
        } else if constexpr (Bits == 3) {
            w.template select<16, 1>(0) = esimd::block_load<uint32_t, 16>(wp, props_w32);
            w.template select<8, 1>(16) = esimd::block_load<uint32_t, 8>(wp + 16, props_w32);
        } else if constexpr (Bits == 5) {
            w.template select<32, 1>(0) = esimd::block_load<uint32_t, 32>(wp, props_w32);
            w.template select<8, 1>(32) = esimd::block_load<uint32_t, 8>(wp + 32, props_w32);
        } else {
            static_assert(Bits == 6);
            w.template select<32, 1>(0)  = esimd::block_load<uint32_t, 32>(wp, props_w32);
            w.template select<16, 1>(32) = esimd::block_load<uint32_t, 16>(wp + 32, props_w32);
        }
        return w;
    };
    auto load_p4 = [&](const void* ptr, int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
        if constexpr (ParamBf16) {
            return esimd::convert<float>(esimd::block_load<bf16, 4>(
                static_cast<const bf16*>(ptr) + p_off + g, props_p));
        } else {
            return esimd::block_load<float, 4>(
                static_cast<const float*>(ptr) + p_off + g, props_p);
        }
    };

    esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

    auto process_blk = [&](const esimd_simd<uint32_t, kWReg>& wb, int k_base,
                           const esimd_simd<float, 4>& scv,
                           const esimd_simd<float, 4>& bsv) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k = k_base + (sub << 6);
            const float sc = scv[sub];
            const float bs = bsv[sub];
            const int woff = sub * kWordsPer64;
            esimd_simd<float, 32> w0 =
                esimd::convert<float>(unpack_mlx_bits_32_from_vec<Bits>(wb, woff)) * sc + bs;
            esimd_simd<float, 32> w1 =
                esimd::convert<float>(unpack_mlx_bits_32_from_vec<Bits>(wb, woff + Bits)) * sc + bs;
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                esimd_simd<bf16, 64> x64 =
                    esimd::block_load<bf16, 64>(X + static_cast<size_t>(r) * K + k, props_x64);
                esimd_simd<float, 32> x0 = esimd::convert<float>(x64.template select<32, 1>(0).read());
                esimd_simd<float, 32> x1 = esimd::convert<float>(x64.template select<32, 1>(32).read());
                acc[r] += w0 * x0 + w1 * x1;
            }
        }
    };

    const int total_blks = K >> 8;
    const int b_per_t = (total_blks + KSplit - 1) / KSplit;
    const int b_start = k_tid * b_per_t;
    const int b_end = std::min(total_blks, b_start + b_per_t);

    if (valid_row && b_start < b_end) {
        auto w_cur = load_w256(b_start);
        auto s_cur = load_p4(scales, b_start << 2);
        auto b_cur = load_p4(biases, b_start << 2);
        for (int b = b_start; b < b_end - 1; ++b) {
            auto w_nxt = load_w256(b + 1);
            auto s_nxt = load_p4(scales, (b + 1) << 2);
            auto b_nxt = load_p4(biases, (b + 1) << 2);
            process_blk(w_cur, b << 8, s_cur, b_cur);
            w_cur = w_nxt;
            s_cur = s_nxt;
            b_cur = b_nxt;
        }
        process_blk(w_cur, (b_end - 1) << 8, s_cur, b_cur);
    }

    float sums[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        sums[r] = reduce_simd32(acc[r]);
    }

    if constexpr (KSplit == 1) {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            Y[static_cast<size_t>(r) * N + n] = bf16(sums[r]);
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
                    total += esimd::slm_scalar_load<float>(((local_row * KSplit + t) * StaticRows + r) * 4);
                }
                Y[static_cast<size_t>(r) * N + n] = bf16(total);
            }
        }
    }
}

template <int Bits, int RowsPerWG, int KSplit, int StaticRows, bool ParamBf16>
struct EsimdMlxBitGemvKernel {
    const uint8_t* W_packed;
    const void* scales;
    const void* biases;
    const bf16* X;
    bf16* Y;
    int N;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_mlx_bit_gemv_body<Bits, RowsPerWG, KSplit, StaticRows, ParamBf16>(
            it, W_packed, scales, biases, X, Y, N, K);
    }
};

template <int Bits, int RowsPerWG, int KSplit, int StaticRows, bool ParamBf16>
SYCL_ESIMD_FUNCTION inline void esimd_mlx_bit_gate_up_swiglu_body(
    sycl::nd_item<1> it,
    const uint8_t* W_packed,
    const void* scales,
    const void* biases,
    const bf16* X,
    bf16* Y,
    int ff_dim,
    int K) {
    constexpr int kWgThreads = RowsPerWG * KSplit;
    if constexpr (KSplit > 1) {
        esimd::slm_init<kWgThreads * StaticRows * 8>();
    }

    const int lid = static_cast<int>(it.get_local_linear_id());
    const int local_row = lid / KSplit;
    const int k_tid = lid % KSplit;
    const int row = static_cast<int>(it.get_group(0)) * RowsPerWG + local_row;
    const bool valid_row = (row < ff_dim);
    if constexpr (KSplit == 1) {
        if (!valid_row) return;
    }

    constexpr int kWordsPer128 = 4 * Bits; // 8 (2b), 12 (3b), 20 (5b), 24 (6b)
    constexpr int kWordsPer64 = 2 * Bits;
    constexpr int kWReg = (Bits == 2) ? 8 : (Bits == 3) ? 16 : 32;

    const int num_groups = K >> 6;
    const size_t row_words = (static_cast<size_t>(K) * Bits) >> 5;
    const uint32_t* w_all = reinterpret_cast<const uint32_t*>(W_packed);
    const uint32_t* gw_row = w_all + static_cast<size_t>(row) * row_words;
    const uint32_t* uw_row = w_all + static_cast<size_t>(ff_dim + row) * row_words;
    const size_t gp_off = static_cast<size_t>(row) * num_groups;
    const size_t up_off = static_cast<size_t>(ff_dim + row) * num_groups;

    constexpr esimd::properties props_w16{
        esimd::alignment<16>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_p{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    auto load_w128 = [&](const uint32_t* w_base, int h_idx) SYCL_ESIMD_FUNCTION -> esimd_simd<uint32_t, kWReg> {
        const uint32_t* wp = w_base + static_cast<size_t>(h_idx) * kWordsPer128;
        esimd_simd<uint32_t, kWReg> w;
        if constexpr (Bits == 2) {
            w = esimd::block_load<uint32_t, 8>(wp, props_w16);
        } else if constexpr (Bits == 3) {
            w.template select<8, 1>(0) = esimd::block_load<uint32_t, 8>(wp, props_w16);
            w.template select<4, 1>(8) = esimd::block_load<uint32_t, 4>(wp + 8, props_w16);
        } else if constexpr (Bits == 5) {
            w.template select<16, 1>(0) = esimd::block_load<uint32_t, 16>(wp, props_w16);
            w.template select<4, 1>(16) = esimd::block_load<uint32_t, 4>(wp + 16, props_w16);
        } else {
            static_assert(Bits == 6);
            w.template select<16, 1>(0) = esimd::block_load<uint32_t, 16>(wp, props_w16);
            w.template select<8, 1>(16) = esimd::block_load<uint32_t, 8>(wp + 16, props_w16);
        }
        return w;
    };
    auto load_p4 = [&](const void* ptr, size_t base_off, int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
        if constexpr (ParamBf16) {
            return esimd::convert<float>(esimd::block_load<bf16, 4>(
                static_cast<const bf16*>(ptr) + base_off + g, props_p));
        } else {
            return esimd::block_load<float, 4>(
                static_cast<const float*>(ptr) + base_off + g, props_p);
        }
    };

    esimd_simd<float, 32> g_acc[StaticRows];
    esimd_simd<float, 32> u_acc[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        g_acc[r] = 0.0f;
        u_acc[r] = 0.0f;
    }

    const int total_blks = K >> 8;
    const int b_per_t = (total_blks + KSplit - 1) / KSplit;
    const int b_start = k_tid * b_per_t;
    const int b_end = std::min(total_blks, b_start + b_per_t);

    if (valid_row && b_start < b_end) {
        for (int b = b_start; b < b_end; ++b) {
            const int k_blk = b << 8;
            const int g_blk = b << 2;
            const auto gs = load_p4(scales, gp_off, g_blk);
            const auto gb = load_p4(biases, gp_off, g_blk);
            const auto us = load_p4(scales, up_off, g_blk);
            const auto ub = load_p4(biases, up_off, g_blk);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int h_idx = (b << 1) + half;
                const int k_h = k_blk + (half << 7);
                auto gwb = load_w128(gw_row, h_idx);
                auto uwb = load_w128(uw_row, h_idx);
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int gidx = half * 2 + sub;
                    const int k = k_h + (sub << 6);
                    const int woff = sub * kWordsPer64;
                    const float gsc = gs[gidx], gbs = gb[gidx];
                    const float usc = us[gidx], ubs = ub[gidx];
                    esimd_simd<float, 32> gw0 =
                        esimd::convert<float>(unpack_mlx_bits_32_from_vec<Bits>(gwb, woff)) * gsc + gbs;
                    esimd_simd<float, 32> gw1 =
                        esimd::convert<float>(unpack_mlx_bits_32_from_vec<Bits>(gwb, woff + Bits)) * gsc + gbs;
                    esimd_simd<float, 32> uw0 =
                        esimd::convert<float>(unpack_mlx_bits_32_from_vec<Bits>(uwb, woff)) * usc + ubs;
                    esimd_simd<float, 32> uw1 =
                        esimd::convert<float>(unpack_mlx_bits_32_from_vec<Bits>(uwb, woff + Bits)) * usc + ubs;
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        esimd_simd<bf16, 64> x64 =
                            esimd::block_load<bf16, 64>(X + static_cast<size_t>(r) * K + k, props_x64);
                        esimd_simd<float, 32> x0 = esimd::convert<float>(x64.template select<32, 1>(0).read());
                        esimd_simd<float, 32> x1 = esimd::convert<float>(x64.template select<32, 1>(32).read());
                        g_acc[r] += gw0 * x0 + gw1 * x1;
                        u_acc[r] += uw0 * x0 + uw1 * x1;
                    }
                }
            }
        }
    }

    float gsums[StaticRows], usums[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        gsums[r] = reduce_simd32(g_acc[r]);
        usums[r] = reduce_simd32(u_acc[r]);
    }

    if constexpr (KSplit == 1) {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            const float sig = 1.0f / (1.0f + sycl::exp(-gsums[r]));
            Y[static_cast<size_t>(r) * ff_dim + row] = bf16((gsums[r] * sig) * usums[r]);
        }
    } else {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            esimd::slm_scalar_store<float>((lid * StaticRows + r) * 8 + 0, gsums[r]);
            esimd::slm_scalar_store<float>((lid * StaticRows + r) * 8 + 4, usums[r]);
        }
        esimd::barrier();
        if (valid_row && k_tid == 0) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                float gt = gsums[r], ut = usums[r];
#pragma unroll
                for (int t = 1; t < KSplit; ++t) {
                    gt += esimd::slm_scalar_load<float>(((local_row * KSplit + t) * StaticRows + r) * 8 + 0);
                    ut += esimd::slm_scalar_load<float>(((local_row * KSplit + t) * StaticRows + r) * 8 + 4);
                }
                const float sig = 1.0f / (1.0f + sycl::exp(-gt));
                Y[static_cast<size_t>(r) * ff_dim + row] = bf16((gt * sig) * ut);
            }
        }
    }
}

template <int Bits, int RowsPerWG, int KSplit, int StaticRows, bool ParamBf16>
struct EsimdMlxBitGateUpSwigluKernel
    : std::conditional_t<(StaticRows >= 7), MlxGrf256Base, MlxEmptyGrfBase> {
    const uint8_t* W_packed;
    const void* scales;
    const void* biases;
    const bf16* X;
    bf16* Y;
    int ff_dim;
    int K;

    EsimdMlxBitGateUpSwigluKernel(const uint8_t* wp, const void* sp, const void* bp,
                                  const bf16* xp, bf16* yp, int ff, int k)
        : W_packed(wp), scales(sp), biases(bp), X(xp), Y(yp), ff_dim(ff), K(k) {}

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_mlx_bit_gate_up_swiglu_body<Bits, RowsPerWG, KSplit, StaticRows, ParamBf16>(
            it, W_packed, scales, biases, X, Y, ff_dim, K);
    }
};

// ============================================================
// 5b. 128x128 BK=64 WG=32 GRF256 Pipelined Split-Barrier MLX GEMM (16 KB SLM)
//     - 2 WGs/Xe-Core (64 HW threads) + 96 KB L1 cache.
//     - Overlaps next-K-tile A/W loads with XMX dpasw<8,8> compute (2x4 tiles/thread).
//     - MLX affine dequant is a single FMA per element (vs 15-merge LUT for NF4).
// ============================================================

SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 32> dequant_mlx4_32bytes_to_bf16_pairs(
    esimd_simd<uint8_t, 32> raw32,
    float s0, float s1, float s2, float s3,
    float b0, float b1, float b2, float b3) {
    esimd_simd<float, 32> sv, bv;
    sv.template select<8, 1>(0)  = s0;
    sv.template select<8, 1>(8)  = s1;
    sv.template select<8, 1>(16) = s2;
    sv.template select<8, 1>(24) = s3;
    bv.template select<8, 1>(0)  = b0;
    bv.template select<8, 1>(8)  = b1;
    bv.template select<8, 1>(16) = b2;
    bv.template select<8, 1>(24) = b3;
    // MLX LSB-first: low nibble = even K index, high nibble = odd K index
    esimd_simd<bf16, 32> be =
        esimd::convert<bf16>(esimd::convert<float>(raw32 & uint8_t(0xFu)) * sv + bv);
    esimd_simd<bf16, 32> bo =
        esimd::convert<bf16>(esimd::convert<float>(raw32 >> uint8_t(4)) * sv + bv);
    esimd_simd<uint16_t, 32> ue = be.template bit_cast_view<uint16_t>();
    esimd_simd<uint16_t, 32> uo = bo.template bit_cast_view<uint16_t>();
    return esimd::convert<uint32_t>(ue) | (esimd::convert<uint32_t>(uo) << 16);
}

SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 32> dequant_mlx8_64bytes_to_bf16_pairs(
    esimd_simd<uint8_t, 32> raw_e,
    esimd_simd<uint8_t, 32> raw_o,
    float s0, float s1, float s2, float s3,
    float b0, float b1, float b2, float b3) {
    esimd_simd<float, 32> sv, bv;
    sv.template select<8, 1>(0)  = s0;
    sv.template select<8, 1>(8)  = s1;
    sv.template select<8, 1>(16) = s2;
    sv.template select<8, 1>(24) = s3;
    bv.template select<8, 1>(0)  = b0;
    bv.template select<8, 1>(8)  = b1;
    bv.template select<8, 1>(16) = b2;
    bv.template select<8, 1>(24) = b3;
    esimd_simd<bf16, 32> be =
        esimd::convert<bf16>(esimd::convert<float>(raw_e) * sv + bv);
    esimd_simd<bf16, 32> bo =
        esimd::convert<bf16>(esimd::convert<float>(raw_o) * sv + bv);
    esimd_simd<uint16_t, 32> ue = be.template bit_cast_view<uint16_t>();
    esimd_simd<uint16_t, 32> uo = bo.template bit_cast_view<uint16_t>();
    return esimd::convert<uint32_t>(ue) | (esimd::convert<uint32_t>(uo) << 16);
}

SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 32> dequant_mlx_u32_to_bf16_pairs(
    esimd_simd<uint32_t, 32> qe,
    esimd_simd<uint32_t, 32> qo,
    float s0, float s1, float s2, float s3,
    float b0, float b1, float b2, float b3) {
    esimd_simd<float, 32> sv, bv;
    sv.template select<8, 1>(0)  = s0;
    sv.template select<8, 1>(8)  = s1;
    sv.template select<8, 1>(16) = s2;
    sv.template select<8, 1>(24) = s3;
    bv.template select<8, 1>(0)  = b0;
    bv.template select<8, 1>(8)  = b1;
    bv.template select<8, 1>(16) = b2;
    bv.template select<8, 1>(24) = b3;
    esimd_simd<bf16, 32> be = esimd::convert<bf16>(esimd::convert<float>(qe) * sv + bv);
    esimd_simd<bf16, 32> bo = esimd::convert<bf16>(esimd::convert<float>(qo) * sv + bv);
    esimd_simd<uint16_t, 32> ue = be.template bit_cast_view<uint16_t>();
    esimd_simd<uint16_t, 32> uo = bo.template bit_cast_view<uint16_t>();
    return esimd::convert<uint32_t>(ue) | (esimd::convert<uint32_t>(uo) << 16);
}

template <int Bits, int ParamFmt, bool Guarded, int GroupSize = 64>
SYCL_ESIMD_FUNCTION inline void esimd_mlx_gemm_128x128_body(
    sycl::nd_item<1> it,
    const bf16* A,
    const uint8_t* W,
    const void* S,
    const void* B,
    bf16* C,
    int M,
    int N,
    int K,
    int grid_n,
    int swizzle) {
    constexpr int kBM = 128;
    constexpr int kBN = 128;
    constexpr int kDpasK = 16;
    constexpr int kBNtiles = kBN / 8;                    // 16
    constexpr int kBOpBytes = 256;                       // 16 * 8 * 2
    constexpr int kABufBytes = kBM * kDpasK * 2;         // 4096
    constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 4096
    constexpr int kStageBytes = kABufBytes + kBBufBytes; // 8192
    constexpr int kSlmBytes = 2 * kStageBytes;           // 16384 (16 KB)
    constexpr int kWRegU32 = (Bits == 2) ? 4 : (Bits == 3 || Bits == 4) ? 8 : 16;
    constexpr int kWWordsPer64 = 2 * Bits;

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

    const int tid_m = tid >> 2;    // 0..7
    const int tid_n = tid & 3;     // 0..3
    const int lane_half = tid & 1; // 0..1

    const int a_read_off0 = tid_m * 512 + lane_half * 128;
    const int a_read_off1 = tid_m * 512 + 256 + lane_half * 128;
    const int b_read_off_base = kABufBytes + (tid_n * 4) * kBOpBytes;

    const int a_row_base = bm * kBM + tid * 4;
    const int a_slm_store_off = tid * 128;

    const int b_ntile = tid >> 1;  // 0..15
    const int b_half = tid & 1;    // 0..1
    const int b_col0 = bn * kBN + b_ntile * 8 + b_half * 4;
    const int b_slm_tile_base = kABufBytes + b_ntile * kBOpBytes + b_half * 16;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t w_word_stride = (static_cast<size_t>(K) * Bits) >> 5;
    constexpr int kGrpShift = (GroupSize == 256) ? 8 : 6;
    const size_t num_groups = static_cast<size_t>(K >> kGrpShift);
    const int nk = K >> 6;

    auto clamp_m = [&](int r) SYCL_ESIMD_FUNCTION {
        if constexpr (Guarded) return (r < M) ? r : (M - 1);
        else return r;
    };
    auto clamp_n = [&](int c) SYCL_ESIMD_FUNCTION {
        if constexpr (Guarded) return (c < N) ? c : (N - 1);
        else return c;
    };

    const uint16_t* a_ptr0 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 0)) * k_stride;
    const uint16_t* a_ptr1 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 1)) * k_stride;
    const uint16_t* a_ptr2 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 2)) * k_stride;
    const uint16_t* a_ptr3 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 3)) * k_stride;

    const int gn0 = clamp_n(b_col0 + 0);
    const int gn1 = clamp_n(b_col0 + 1);
    const int gn2 = clamp_n(b_col0 + 2);
    const int gn3 = clamp_n(b_col0 + 3);

    const uint32_t* w_all = reinterpret_cast<const uint32_t*>(W);
    const uint32_t* w_ptr0 = w_all + static_cast<size_t>(gn0) * w_word_stride;
    const uint32_t* w_ptr1 = w_all + static_cast<size_t>(gn1) * w_word_stride;
    const uint32_t* w_ptr2 = w_all + static_cast<size_t>(gn2) * w_word_stride;
    const uint32_t* w_ptr3 = w_all + static_cast<size_t>(gn3) * w_word_stride;

    const size_t p_row0 = static_cast<size_t>(gn0) * num_groups;
    const size_t p_row1 = static_cast<size_t>(gn1) * num_groups;
    const size_t p_row2 = static_cast<size_t>(gn2) * num_groups;
    const size_t p_row3 = static_cast<size_t>(gn3) * num_groups;

    constexpr esimd::properties props_a{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w8{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w16{
        esimd::alignment<16>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w32{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<uint16_t, 64> a0, a1, a2, a3;
    esimd_simd<uint32_t, kWRegU32> w0, w1, w2, w3;
    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
    float bi0 = 0.0f, bi1 = 0.0f, bi2 = 0.0f, bi3 = 0.0f;

    esimd_simd<uint16_t, 64> na0, na1, na2, na3;
    esimd_simd<uint32_t, kWRegU32> nw0, nw1, nw2, nw3;
    float nsc0 = 0.0f, nsc1 = 0.0f, nsc2 = 0.0f, nsc3 = 0.0f;
    float nbi0 = 0.0f, nbi1 = 0.0f, nbi2 = 0.0f, nbi3 = 0.0f;

    auto load_a = [&](int kt, esimd_simd<uint16_t, 64>& d0, esimd_simd<uint16_t, 64>& d1,
                      esimd_simd<uint16_t, 64>& d2, esimd_simd<uint16_t, 64>& d3) SYCL_ESIMD_FUNCTION {
        const size_t k_off = static_cast<size_t>(kt) << 6;
        d0 = esimd::block_load<uint16_t, 64>(a_ptr0 + k_off, props_a);
        d1 = esimd::block_load<uint16_t, 64>(a_ptr1 + k_off, props_a);
        d2 = esimd::block_load<uint16_t, 64>(a_ptr2 + k_off, props_a);
        d3 = esimd::block_load<uint16_t, 64>(a_ptr3 + k_off, props_a);
    };
    auto load_w_one = [&](const uint32_t* wp, size_t w_off) SYCL_ESIMD_FUNCTION -> esimd_simd<uint32_t, kWRegU32> {
        const uint32_t* p = wp + w_off;
        esimd_simd<uint32_t, kWRegU32> d;
        if constexpr (Bits == 2) {
            d = esimd::block_load<uint32_t, 4>(p, props_w16);
        } else if constexpr (Bits == 3) {
            d.template select<4, 1>(0) = esimd::block_load<uint32_t, 4>(p, props_w8);
            d.template select<2, 1>(4) = esimd::block_load<uint32_t, 2>(p + 4, props_w8);
        } else if constexpr (Bits == 4) {
            d = esimd::block_load<uint32_t, 8>(p, props_w32);
        } else if constexpr (Bits == 5) {
            d.template select<8, 1>(0) = esimd::block_load<uint32_t, 8>(p, props_w8);
            d.template select<2, 1>(8) = esimd::block_load<uint32_t, 2>(p + 8, props_w8);
        } else if constexpr (Bits == 6) {
            d.template select<8, 1>(0) = esimd::block_load<uint32_t, 8>(p, props_w16);
            d.template select<4, 1>(8) = esimd::block_load<uint32_t, 4>(p + 8, props_w16);
        } else {
            static_assert(Bits == 8);
            d = esimd::block_load<uint32_t, 16>(p, props_w64);
        }
        return d;
    };
    auto load_w = [&](int kt,
                      esimd_simd<uint32_t, kWRegU32>& d0, esimd_simd<uint32_t, kWRegU32>& d1,
                      esimd_simd<uint32_t, kWRegU32>& d2, esimd_simd<uint32_t, kWRegU32>& d3,
                      float& c0, float& c1, float& c2, float& c3,
                      float& z0, float& z1, float& z2, float& z3) SYCL_ESIMD_FUNCTION {
        const size_t w_off = static_cast<size_t>(kt) * kWWordsPer64;
        d0 = load_w_one(w_ptr0, w_off);
        d1 = load_w_one(w_ptr1, w_off);
        d2 = load_w_one(w_ptr2, w_off);
        d3 = load_w_one(w_ptr3, w_off);
        const int g_idx = (GroupSize == 256) ? (kt >> 2) : kt;
        c0 = load_param_scalar<ParamFmt>(S, p_row0 + g_idx);
        c1 = load_param_scalar<ParamFmt>(S, p_row1 + g_idx);
        c2 = load_param_scalar<ParamFmt>(S, p_row2 + g_idx);
        c3 = load_param_scalar<ParamFmt>(S, p_row3 + g_idx);
        z0 = load_param_scalar<ParamFmt>(B, p_row0 + g_idx);
        z1 = load_param_scalar<ParamFmt>(B, p_row1 + g_idx);
        z2 = load_param_scalar<ParamFmt>(B, p_row2 + g_idx);
        z3 = load_param_scalar<ParamFmt>(B, p_row3 + g_idx);
    };

    auto store_k16 = [&](int buf, auto ks_c) SYCL_ESIMD_FUNCTION {
        constexpr int ks = ks_c.value;
        const int base = buf * kStageBytes;
        const int ak_off = ks * 16;
        esimd_simd<uint16_t, 64> ak;
        ak.template select<16, 1>(0)  = a0.template select<16, 1>(ak_off);
        ak.template select<16, 1>(16) = a1.template select<16, 1>(ak_off);
        ak.template select<16, 1>(32) = a2.template select<16, 1>(ak_off);
        ak.template select<16, 1>(48) = a3.template select<16, 1>(ak_off);
        esimd::slm_block_store<uint16_t, 64>(base + a_slm_store_off, ak);

        esimd_simd<uint32_t, 32> p32;
        if constexpr (Bits == 4) {
            constexpr int wb_off = ks * 8;
            auto b0 = w0.template bit_cast_view<uint8_t>();
            auto b1 = w1.template bit_cast_view<uint8_t>();
            auto b2 = w2.template bit_cast_view<uint8_t>();
            auto b3 = w3.template bit_cast_view<uint8_t>();
            esimd_simd<uint8_t, 32> raw32;
            raw32.template select<8, 1>(0)  = b0.template select<8, 1>(wb_off);
            raw32.template select<8, 1>(8)  = b1.template select<8, 1>(wb_off);
            raw32.template select<8, 1>(16) = b2.template select<8, 1>(wb_off);
            raw32.template select<8, 1>(24) = b3.template select<8, 1>(wb_off);
            p32 = dequant_mlx4_32bytes_to_bf16_pairs(raw32, sc0, sc1, sc2, sc3, bi0, bi1, bi2, bi3);
        } else if constexpr (Bits == 8) {
            constexpr int wb_off = ks * 16;
            auto b0 = w0.template bit_cast_view<uint8_t>();
            auto b1 = w1.template bit_cast_view<uint8_t>();
            auto b2 = w2.template bit_cast_view<uint8_t>();
            auto b3 = w3.template bit_cast_view<uint8_t>();
            esimd_simd<uint8_t, 32> raw_e, raw_o;
            raw_e.template select<8, 1>(0)  = b0.template select<8, 2>(wb_off + 0);
            raw_e.template select<8, 1>(8)  = b1.template select<8, 2>(wb_off + 0);
            raw_e.template select<8, 1>(16) = b2.template select<8, 2>(wb_off + 0);
            raw_e.template select<8, 1>(24) = b3.template select<8, 2>(wb_off + 0);
            raw_o.template select<8, 1>(0)  = b0.template select<8, 2>(wb_off + 1);
            raw_o.template select<8, 1>(8)  = b1.template select<8, 2>(wb_off + 1);
            raw_o.template select<8, 1>(16) = b2.template select<8, 2>(wb_off + 1);
            raw_o.template select<8, 1>(24) = b3.template select<8, 2>(wb_off + 1);
            p32 = dequant_mlx8_64bytes_to_bf16_pairs(raw_e, raw_o, sc0, sc1, sc2, sc3, bi0, bi1, bi2, bi3);
        } else {
            esimd_simd<uint32_t, 32> qe, qo;
            {
                auto q = unpack_mlx_bits_16_from_vec<Bits, ks>(w0);
                qe.template select<8, 1>(0) = q.template select<8, 2>(0);
                qo.template select<8, 1>(0) = q.template select<8, 2>(1);
            }
            {
                auto q = unpack_mlx_bits_16_from_vec<Bits, ks>(w1);
                qe.template select<8, 1>(8) = q.template select<8, 2>(0);
                qo.template select<8, 1>(8) = q.template select<8, 2>(1);
            }
            {
                auto q = unpack_mlx_bits_16_from_vec<Bits, ks>(w2);
                qe.template select<8, 1>(16) = q.template select<8, 2>(0);
                qo.template select<8, 1>(16) = q.template select<8, 2>(1);
            }
            {
                auto q = unpack_mlx_bits_16_from_vec<Bits, ks>(w3);
                qe.template select<8, 1>(24) = q.template select<8, 2>(0);
                qo.template select<8, 1>(24) = q.template select<8, 2>(1);
            }
            p32 = dequant_mlx_u32_to_bf16_pairs(qe, qo, sc0, sc1, sc2, sc3, bi0, bi1, bi2, bi3);
        }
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
    load_w(0, w0, w1, w2, w3, sc0, sc1, sc2, sc3, bi0, bi1, bi2, bi3);
    store_k16(0, std::integral_constant<int, 0>{});
    mlx_slm_fence_group();
    esimd::barrier();
    load_slm_ops(0);
    store_k16(1, std::integral_constant<int, 1>{});
    mlx_slm_fence_group();
    mlx_sbar_signal();

    for (int kt = 0; kt < nk; ++kt) {
        compute_ops();
        if (kt + 1 < nk) load_a(kt + 1, na0, na1, na2, na3);
        mlx_sbar_wait();
        load_slm_ops(1);
        store_k16(0, std::integral_constant<int, 2>{});
        mlx_slm_fence_group();
        mlx_sbar_signal();

        compute_ops();
        if (kt + 1 < nk) load_w(kt + 1, nw0, nw1, nw2, nw3, nsc0, nsc1, nsc2, nsc3, nbi0, nbi1, nbi2, nbi3);
        mlx_sbar_wait();
        load_slm_ops(0);
        store_k16(1, std::integral_constant<int, 3>{});
        mlx_slm_fence_group();
        mlx_sbar_signal();

        compute_ops();
        if (kt + 1 < nk) {
            a0 = na0; a1 = na1; a2 = na2; a3 = na3;
            w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
            sc0 = nsc0; sc1 = nsc1; sc2 = nsc2; sc3 = nsc3;
            bi0 = nbi0; bi1 = nbi1; bi2 = nbi2; bi3 = nbi3;
        }
        mlx_sbar_wait();
        load_slm_ops(1);
        if (kt + 1 < nk) {
            store_k16(0, std::integral_constant<int, 0>{});
            mlx_slm_fence_group();
            mlx_sbar_signal();
            compute_ops();
            mlx_sbar_wait();
            load_slm_ops(0);
            store_k16(1, std::integral_constant<int, 1>{});
            mlx_slm_fence_group();
            mlx_sbar_signal();
        } else {
            compute_ops();
        }
    }

    const int row0 = bm * kBM + tid_m * 16;
    const int col0 = bn * kBN + tid_n * 32;
    if constexpr (Guarded) {
        if (col0 >= N) return;
    }

    constexpr esimd::properties props_st64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::write_back>,
        esimd::cache_hint_L2<esimd::cache_hint::write_back>};

    const bool c_aligned16 = ((reinterpret_cast<uintptr_t>(C) & 15u) == 0);
    auto store_block8 = [&](int r_base,
                            esimd_simd<float, 64>& c0, esimd_simd<float, 64>& c1,
                            esimd_simd<float, 64>& c2, esimd_simd<float, 64>& c3) SYCL_ESIMD_FUNCTION {
        const bool aligned_vec_store = c_aligned16 && ((N & 7) == 0) && (col0 + 32 <= N);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = r_base + m;
            if constexpr (Guarded) {
                if (r >= M) continue;
            }
            esimd_simd<bf16, 32> out32;
            out32.template select<8, 1>(0)  = esimd::convert<bf16>(c0.template select<8, 1>(m * 8).read());
            out32.template select<8, 1>(8)  = esimd::convert<bf16>(c1.template select<8, 1>(m * 8).read());
            out32.template select<8, 1>(16) = esimd::convert<bf16>(c2.template select<8, 1>(m * 8).read());
            out32.template select<8, 1>(24) = esimd::convert<bf16>(c3.template select<8, 1>(m * 8).read());
            if constexpr (Guarded) {
                if (aligned_vec_store) {
                    esimd::block_store<bf16, 32>(C + static_cast<size_t>(r) * N + col0, out32);
                } else {
                    for (int j = 0; j < 32 && col0 + j < N; ++j) {
                        C[static_cast<size_t>(r) * N + col0 + j] = out32[j];
                    }
                }
            } else {
                esimd::block_store<bf16, 32>(C + static_cast<size_t>(r) * N + col0, out32, props_st64);
            }
        }
    };
    store_block8(row0,     acc00, acc01, acc02, acc03);
    store_block8(row0 + 8, acc10, acc11, acc12, acc13);
}

template <int Bits, int ParamFmt, int GroupSize = 64>
struct EsimdMlxGemm128x128GuardedKernel {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    const void* B;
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
        esimd_mlx_gemm_128x128_body<Bits, ParamFmt, true, GroupSize>(
            it, A, W, S, B, C, M, N, K, grid_n, swizzle);
    }
};

template <int Bits, int ParamFmt, int GroupSize = 64>
struct EsimdMlxGemm128x128UnguardedKernel {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    const void* B;
    bf16* C;
    int N;
    int K;
    int grid_n;
    int swizzle;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_mlx_gemm_128x128_body<Bits, ParamFmt, false, GroupSize>(
            it, A, W, S, B, C, 0, N, K, grid_n, swizzle);
    }
};

// ============================================================
// 5c. Small-M (M <= 16) Direct-Register XMX dpas<8,8> MLX GEMM & Fused SwiGLU
//     - Zero SLM for B, zero wasted 64-row padding, BK == group_size == 64.
//     - Cooperative WG=32 SLM staging of A[16, 64] (4 KB double-buffered, pre-swizzled
//       into four [16, 16] kstep slabs -> single slm_block_load<bf16, 128> per operand).
//     - Optional KSplit in {4, 16} for small-N shapes (e.g. selector N=256, kv N=1024).
//     - Supports all bit-widths {2, 3, 4, 5, 6, 8} and BF16 / F32 scales & biases.
// ============================================================

template <int Bits, int ParamFmt, int NBlocks, int KS>
SYCL_ESIMD_FUNCTION inline esimd_simd<bf16, 128> build_mlx_vnni_b_8x16(
    esimd_simd<uint32_t, 2 * Bits> (&w)[8],
    esimd_simd<float, 8>& sc,
    esimd_simd<float, 8>& bi) {
    esimd_simd<uint32_t, 64> b_vnni;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float sr = sc[r];
        const float br = bi[r];
        esimd_simd<bf16, 8> be, bo;
        if constexpr (Bits == 4) {
            auto bw = w[r].template bit_cast_view<uint8_t>();
            esimd_simd<uint8_t, 8> raw8 = bw.template select<8, 1>(KS * 8).read();
            be = esimd::convert<bf16>(esimd::convert<float>(raw8 & uint8_t(0xFu)) * sr + br);
            bo = esimd::convert<bf16>(esimd::convert<float>(raw8 >> uint8_t(4)) * sr + br);
        } else if constexpr (Bits == 8) {
            auto bw = w[r].template bit_cast_view<uint8_t>();
            esimd_simd<uint8_t, 16> raw16 = bw.template select<16, 1>(KS * 16).read();
            be = esimd::convert<bf16>(esimd::convert<float>(raw16.template select<8, 2>(0).read()) * sr + br);
            bo = esimd::convert<bf16>(esimd::convert<float>(raw16.template select<8, 2>(1).read()) * sr + br);
        } else {
            esimd_simd<uint32_t, 16> q16 = unpack_mlx_bits_16_from_vec<Bits, KS>(w[r]);
            be = esimd::convert<bf16>(esimd::convert<float>(q16.template select<8, 2>(0).read()) * sr + br);
            bo = esimd::convert<bf16>(esimd::convert<float>(q16.template select<8, 2>(1).read()) * sr + br);
        }
        esimd_simd<uint16_t, 8> ue = be.template bit_cast_view<uint16_t>();
        esimd_simd<uint16_t, 8> uo = bo.template bit_cast_view<uint16_t>();
        esimd_simd<uint32_t, 8> pairs = esimd::convert<uint32_t>(ue) | (esimd::convert<uint32_t>(uo) << 16);
        b_vnni.template select<8, 8>(r) = pairs;
    }
    return b_vnni.template bit_cast_view<bf16>().read();
}

template <int Bits>
SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 2 * Bits> smallm_load_w_one(
    const uint32_t* p) {
    constexpr esimd::properties props_w8{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_w16{
        esimd::alignment<16>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_w32{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    esimd_simd<uint32_t, 2 * Bits> d;
    if constexpr (Bits == 2) {
        d = esimd::block_load<uint32_t, 4>(p, props_w16);
    } else if constexpr (Bits == 3) {
        d.template select<4, 1>(0) = esimd::block_load<uint32_t, 4>(p, props_w8);
        d.template select<2, 1>(4) = esimd::block_load<uint32_t, 2>(p + 4, props_w8);
    } else if constexpr (Bits == 4) {
        d = esimd::block_load<uint32_t, 8>(p, props_w32);
    } else if constexpr (Bits == 5) {
        d.template select<8, 1>(0) = esimd::block_load<uint32_t, 8>(p, props_w8);
        d.template select<2, 1>(8) = esimd::block_load<uint32_t, 2>(p + 8, props_w8);
    } else if constexpr (Bits == 6) {
        d.template select<8, 1>(0) = esimd::block_load<uint32_t, 8>(p, props_w16);
        d.template select<4, 1>(8) = esimd::block_load<uint32_t, 4>(p + 8, props_w16);
    } else {
        static_assert(Bits == 8);
        d = esimd::block_load<uint32_t, 16>(p, props_w64);
    }
    return d;
}

// Clean compile-time kstep helper for Small-M dpas<8,8>
template <int Bits, int ParamFmt, int NBlocks, int KS>
SYCL_ESIMD_FUNCTION inline void smallm16_compute_kstep(
    int a_base,
    esimd_simd<uint32_t, 2 * Bits> (&w_cur)[NBlocks][8],
    esimd_simd<float, 8> (&sc_cur)[NBlocks],
    esimd_simd<float, 8> (&bi_cur)[NBlocks],
    esimd_simd<float, 64> (&acc0)[NBlocks],
    esimd_simd<float, 64> (&acc1)[NBlocks]) {
    esimd_simd<bf16, 128> a_top = esimd::slm_block_load<bf16, 128>(a_base + KS * 512 + 0);
    esimd_simd<bf16, 128> a_bot = esimd::slm_block_load<bf16, 128>(a_base + KS * 512 + 256);
    if constexpr (NBlocks == 1) {
        esimd_simd<bf16, 128> b0 = build_mlx_vnni_b_8x16<Bits, ParamFmt, 1, KS>(w_cur[0], sc_cur[0], bi_cur[0]);
        acc0[0] = esimd::xmx::dpas<8, 8, float>(acc0[0], b0, a_top);
        acc1[0] = esimd::xmx::dpas<8, 8, float>(acc1[0], b0, a_bot);
    } else {
        static_assert(NBlocks == 2);
        esimd_simd<bf16, 128> b0 = build_mlx_vnni_b_8x16<Bits, ParamFmt, 1, KS>(w_cur[0], sc_cur[0], bi_cur[0]);
        esimd_simd<bf16, 128> b1 = build_mlx_vnni_b_8x16<Bits, ParamFmt, 1, KS>(w_cur[1], sc_cur[1], bi_cur[1]);
        // Alternate src1 (b0, b1, b0, b1) to avoid consecutive same-src1 dummy inserts.
        acc0[0] = esimd::xmx::dpas<8, 8, float>(acc0[0], b0, a_top);
        acc0[1] = esimd::xmx::dpas<8, 8, float>(acc0[1], b1, a_top);
        acc1[0] = esimd::xmx::dpas<8, 8, float>(acc1[0], b0, a_bot);
        acc1[1] = esimd::xmx::dpas<8, 8, float>(acc1[1], b1, a_bot);
    }
}

template <int Bits, int ParamFmt>
struct EsimdMlxSmallM16DpasKernel : MlxEmptyGrfBase {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    const void* B;
    bf16* C;
    int M;
    int N;
    int K;

    EsimdMlxSmallM16DpasKernel(const bf16* a, const uint8_t* w, const void* s, const void* b,
                               bf16* c, int m, int n, int k)
        : A(a), W(w), S(s), B(b), C(c), M(m), N(n), K(k) {}

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kWG = 32;
        constexpr int kABufBytes = 16 * 64 * 2; // 2048 B
        constexpr int kSlmBytes = 2 * kABufBytes; // 4096 B
        constexpr int kWWordsPer64 = 2 * Bits;

        esimd::slm_init<kSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int n_col_base = (gid * kWG + tid) * 8;

        const int nk = K >> 6; // BK == group_size == 64
        const size_t w_word_stride = (static_cast<size_t>(K) * Bits) >> 5;
        const size_t num_groups = static_cast<size_t>(nk);

        const int a_row = tid >> 1;
        const int a_half = tid & 1;
        const int a_row_clamped = (a_row < M) ? a_row : (M - 1);
        const uint16_t* a_src_base = reinterpret_cast<const uint16_t*>(A) +
                                     static_cast<size_t>(a_row_clamped) * K + a_half * 32;

        constexpr esimd::properties props_a64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        auto stage_a = [&](int kt, int buf) SYCL_ESIMD_FUNCTION {
            const int base = buf * kABufBytes;
            esimd_simd<uint16_t, 32> a32 =
                esimd::block_load<uint16_t, 32>(a_src_base + (static_cast<size_t>(kt) << 6), props_a64);
            const int ks0 = a_half * 2;
            esimd::slm_block_store<uint16_t, 16>(base + (ks0 + 0) * 512 + a_row * 32, a32.template select<16, 1>(0));
            esimd::slm_block_store<uint16_t, 16>(base + (ks0 + 1) * 512 + a_row * 32, a32.template select<16, 1>(16));
        };

        const uint32_t* w_all = reinterpret_cast<const uint32_t*>(W);
        const uint32_t* w_ptrs[1][8];
        size_t p_rows[1][8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int gn_raw = n_col_base + r;
            const int gn = (gn_raw < N) ? gn_raw : (N - 1);
            w_ptrs[0][r] = w_all + static_cast<size_t>(gn) * w_word_stride;
            p_rows[0][r] = static_cast<size_t>(gn) * num_groups;
        }

        auto load_w_tile = [&](int kt,
                               esimd_simd<uint32_t, kWWordsPer64> (&w_dst)[1][8],
                               esimd_simd<float, 8> (&sc_dst)[1],
                               esimd_simd<float, 8> (&bi_dst)[1]) SYCL_ESIMD_FUNCTION {
            const size_t w_off = static_cast<size_t>(kt) * kWWordsPer64;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                w_dst[0][r] = smallm_load_w_one<Bits>(w_ptrs[0][r] + w_off);
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                sc_dst[0][r] = load_param_scalar<ParamFmt>(S, p_rows[0][r] + kt);
                bi_dst[0][r] = load_param_scalar<ParamFmt>(B, p_rows[0][r] + kt);
            }
        };

        esimd_simd<float, 64> acc0[1]{0.0f};
        esimd_simd<float, 64> acc1[1]{0.0f};
        esimd_simd<uint32_t, kWWordsPer64> w_cur[1][8];
        esimd_simd<float, 8> sc_cur[1], bi_cur[1];
        stage_a(0, 0);
        load_w_tile(0, w_cur, sc_cur, bi_cur);
        mlx_slm_fence_group();
        esimd::barrier();

        for (int kt = 0; kt < nk; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            const int a_base = cur * kABufBytes;
            esimd_simd<uint32_t, kWWordsPer64> w_nxt[1][8];
            esimd_simd<float, 8> sc_nxt[1], bi_nxt[1];
            if (kt + 1 < nk) {
                stage_a(kt + 1, nxt);
                load_w_tile(kt + 1, w_nxt, sc_nxt, bi_nxt);
            }
            smallm16_compute_kstep<Bits, ParamFmt, 1, 0>(a_base, w_cur, sc_cur, bi_cur, acc0, acc1);
            smallm16_compute_kstep<Bits, ParamFmt, 1, 1>(a_base, w_cur, sc_cur, bi_cur, acc0, acc1);
            smallm16_compute_kstep<Bits, ParamFmt, 1, 2>(a_base, w_cur, sc_cur, bi_cur, acc0, acc1);
            smallm16_compute_kstep<Bits, ParamFmt, 1, 3>(a_base, w_cur, sc_cur, bi_cur, acc0, acc1);
            if (kt + 1 < nk) {
                mlx_slm_fence_group();
                esimd::barrier();
#pragma unroll
                for (int r = 0; r < 8; ++r) w_cur[0][r] = w_nxt[0][r];
                sc_cur[0] = sc_nxt[0];
                bi_cur[0] = bi_nxt[0];
            }
        }

        const bool c_aligned16 = ((reinterpret_cast<uintptr_t>(C) & 15u) == 0);
        auto store_tile8 = [&](int row_base, int col0, esimd_simd<float, 64>& tile) SYCL_ESIMD_FUNCTION {
            if (col0 >= N) return;
            const bool full_n = c_aligned16 && ((N & 7) == 0) && (col0 + 8 <= N);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int r = row_base + m;
                if (r >= M) continue;
                esimd_simd<bf16, 8> out8 = esimd::convert<bf16>(tile.template select<8, 1>(m * 8).read());
                if (full_n) {
                    esimd::block_store<bf16, 8>(C + static_cast<size_t>(r) * N + col0, out8);
                } else {
                    for (int c = 0; c < 8 && col0 + c < N; ++c) {
                        C[static_cast<size_t>(r) * N + col0 + c] = out8[c];
                    }
                }
            }
        };

        store_tile8(0, n_col_base, acc0[0]);
        store_tile8(8, n_col_base, acc1[0]);
    }
};

// Fused Small-M (M <= 16) Gate+Up+SwiGLU using direct-register XMX dpas<8,8>
template <int Bits, bool ParamBf16>
struct EsimdMlxSmallM16GateUpSwigluKernel : MlxGrf256Base {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    const void* B;
    bf16* C;
    int M;
    int ff_dim;
    int K;

    EsimdMlxSmallM16GateUpSwigluKernel(const bf16* a, const uint8_t* w, const void* s, const void* b,
                                       bf16* c, int m, int ff, int k)
        : A(a), W(w), S(s), B(b), C(c), M(m), ff_dim(ff), K(k) {}

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kABufBytes = 16 * 64 * 2; // 2048 B
        constexpr int kSlmBytes = 2 * kABufBytes; // 4096 B
        constexpr int kWWordsPer64 = 2 * Bits;

        esimd::slm_init<kSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int col0 = (gid * 32 + tid) * 8;

        const int nk = K >> 6;
        const size_t w_word_stride = (static_cast<size_t>(K) * Bits) >> 5;
        const size_t num_groups = static_cast<size_t>(nk);

        const int a_row = tid >> 1;
        const int a_half = tid & 1;
        const int a_row_clamped = (a_row < M) ? a_row : (M - 1);
        const uint16_t* a_src_base = reinterpret_cast<const uint16_t*>(A) +
                                     static_cast<size_t>(a_row_clamped) * K + a_half * 32;

        constexpr esimd::properties props_a64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        auto stage_a = [&](int kt, int buf) SYCL_ESIMD_FUNCTION {
            const int base = buf * kABufBytes;
            esimd_simd<uint16_t, 32> a32 =
                esimd::block_load<uint16_t, 32>(a_src_base + (static_cast<size_t>(kt) << 6), props_a64);
            const int ks0 = a_half * 2;
            esimd::slm_block_store<uint16_t, 16>(base + (ks0 + 0) * 512 + a_row * 32, a32.template select<16, 1>(0));
            esimd::slm_block_store<uint16_t, 16>(base + (ks0 + 1) * 512 + a_row * 32, a32.template select<16, 1>(16));
        };

        const uint32_t* w_all = reinterpret_cast<const uint32_t*>(W);
        const uint32_t* gw_ptrs[8];
        const uint32_t* uw_ptrs[8];
        size_t gp_rows[8], up_rows[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int gn_raw = col0 + r;
            const int gn = (gn_raw < ff_dim) ? gn_raw : (ff_dim - 1);
            gw_ptrs[r] = w_all + static_cast<size_t>(gn) * w_word_stride;
            uw_ptrs[r] = w_all + static_cast<size_t>(ff_dim + gn) * w_word_stride;
            gp_rows[r] = static_cast<size_t>(gn) * num_groups;
            up_rows[r] = static_cast<size_t>(ff_dim + gn) * num_groups;
        }

        auto load_gu = [&](int kt,
                           esimd_simd<uint32_t, kWWordsPer64> (&gw)[8],
                           esimd_simd<uint32_t, kWWordsPer64> (&uw)[8],
                           esimd_simd<float, 8>& gsc, esimd_simd<float, 8>& gbi,
                           esimd_simd<float, 8>& usc, esimd_simd<float, 8>& ubi) SYCL_ESIMD_FUNCTION {
            const size_t w_off = static_cast<size_t>(kt) * kWWordsPer64;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                gw[r] = smallm_load_w_one<Bits>(gw_ptrs[r] + w_off);
                uw[r] = smallm_load_w_one<Bits>(uw_ptrs[r] + w_off);
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                gsc[r] = load_param_scalar<ParamBf16>(S, gp_rows[r] + kt);
                gbi[r] = load_param_scalar<ParamBf16>(B, gp_rows[r] + kt);
                usc[r] = load_param_scalar<ParamBf16>(S, up_rows[r] + kt);
                ubi[r] = load_param_scalar<ParamBf16>(B, up_rows[r] + kt);
            }
        };

        esimd_simd<float, 64> g0(0.0f), g1(0.0f), u0(0.0f), u1(0.0f);
        esimd_simd<uint32_t, kWWordsPer64> gw_cur[8], uw_cur[8];
        esimd_simd<float, 8> gsc_cur, gbi_cur, usc_cur, ubi_cur;
        stage_a(0, 0);
        load_gu(0, gw_cur, uw_cur, gsc_cur, gbi_cur, usc_cur, ubi_cur);
        mlx_slm_fence_group();
        esimd::barrier();

        for (int kt = 0; kt < nk; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            const int a_base = cur * kABufBytes;
            esimd_simd<uint32_t, kWWordsPer64> gw_nxt[8], uw_nxt[8];
            esimd_simd<float, 8> gsc_nxt, gbi_nxt, usc_nxt, ubi_nxt;
            if (kt + 1 < nk) {
                stage_a(kt + 1, nxt);
                load_gu(kt + 1, gw_nxt, uw_nxt, gsc_nxt, gbi_nxt, usc_nxt, ubi_nxt);
            }
            auto run_ks = [&](auto ks_c) SYCL_ESIMD_FUNCTION {
                constexpr int ks = ks_c.value;
                esimd_simd<bf16, 128> a_top = esimd::slm_block_load<bf16, 128>(a_base + ks * 512 + 0);
                esimd_simd<bf16, 128> a_bot = esimd::slm_block_load<bf16, 128>(a_base + ks * 512 + 256);
                esimd_simd<bf16, 128> gb = build_mlx_vnni_b_8x16<Bits, ParamBf16, 1, ks>(gw_cur, gsc_cur, gbi_cur);
                esimd_simd<bf16, 128> ub = build_mlx_vnni_b_8x16<Bits, ParamBf16, 1, ks>(uw_cur, usc_cur, ubi_cur);
                // Alternate gb, ub, gb, ub -> zero consecutive same-src1 dummy inserts!
                g0 = esimd::xmx::dpas<8, 8, float>(g0, gb, a_top);
                u0 = esimd::xmx::dpas<8, 8, float>(u0, ub, a_top);
                g1 = esimd::xmx::dpas<8, 8, float>(g1, gb, a_bot);
                u1 = esimd::xmx::dpas<8, 8, float>(u1, ub, a_bot);
            };
            run_ks(std::integral_constant<int, 0>{});
            run_ks(std::integral_constant<int, 1>{});
            run_ks(std::integral_constant<int, 2>{});
            run_ks(std::integral_constant<int, 3>{});
            if (kt + 1 < nk) {
                mlx_slm_fence_group();
                esimd::barrier();
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    gw_cur[r] = gw_nxt[r];
                    uw_cur[r] = uw_nxt[r];
                }
                gsc_cur = gsc_nxt; gbi_cur = gbi_nxt;
                usc_cur = usc_nxt; ubi_cur = ubi_nxt;
            }
        }

        if (col0 >= ff_dim) return;
        const bool c_aligned16 = ((reinterpret_cast<uintptr_t>(C) & 15u) == 0);
        const bool full_n = c_aligned16 && ((ff_dim & 7) == 0) && (col0 + 8 <= ff_dim);
        auto store_sw = [&](int row_base, esimd_simd<float, 64>& gt,
                            esimd_simd<float, 64>& ut) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int r = row_base + m;
                if (r >= M) continue;
                esimd_simd<float, 8> gv = gt.template select<8, 1>(m * 8).read();
                esimd_simd<float, 8> uv = ut.template select<8, 1>(m * 8).read();
                esimd_simd<float, 8> sig = 1.0f / (1.0f + esimd::exp(-gv));
                esimd_simd<bf16, 8> out8 = esimd::convert<bf16>((gv * sig) * uv);
                if (full_n) {
                    esimd::block_store<bf16, 8>(C + static_cast<size_t>(r) * ff_dim + col0, out8);
                } else {
                    for (int c = 0; c < 8 && col0 + c < ff_dim; ++c) {
                        C[static_cast<size_t>(r) * ff_dim + col0 + c] = out8[c];
                    }
                }
            }
        };
        store_sw(0, g0, u0);
        store_sw(8, g1, u1);
    }
};

// ============================================================
// 5d. 16x128 BK=64 WG=16 GRF256 Split-Barrier DPASW MLX GEMM & Fused SwiGLU
//     - Exact M <= 16 geometry (zero 64-row/128-row padding waste).
//     - Uses proven dequant_mlx4_32bytes_to_bf16_pairs + 16B-aligned slm_block_store<u32,4>.
//     - 8-group BF16 scale/bias prefetch cuts S/B send instructions by 8x.
//     - 2-buffer SLM = 9,216 B (4 WGs/Xe-core at GRF=256 = 64/64 HW threads!).
//     - For fused Gate+Up+SwiGLU: 2-buffer SLM = 17,408 B (2 WGs/Xe-core at GRF=256).
// ============================================================

template <int Bits, int ParamFmt>
SYCL_ESIMD_FUNCTION inline void esimd_mlx_pack_b_4rows_to_slm(
    int b_slm_half_base,
    esimd_simd<uint32_t, 2 * Bits>& w0,
    esimd_simd<uint32_t, 2 * Bits>& w1,
    esimd_simd<uint32_t, 2 * Bits>& w2,
    esimd_simd<uint32_t, 2 * Bits>& w3,
    float sc0, float sc1, float sc2, float sc3,
    float bi0, float bi1, float bi2, float bi3,
    auto ks_c) {
    constexpr int ks = ks_c.value;
    esimd_simd<uint32_t, 32> p32;
    if constexpr (Bits == 4) {
        constexpr int wb_off = ks * 8;
        auto b0 = w0.template bit_cast_view<uint8_t>();
        auto b1 = w1.template bit_cast_view<uint8_t>();
        auto b2 = w2.template bit_cast_view<uint8_t>();
        auto b3 = w3.template bit_cast_view<uint8_t>();
        esimd_simd<uint8_t, 32> raw32;
        raw32.template select<8, 1>(0)  = b0.template select<8, 1>(wb_off);
        raw32.template select<8, 1>(8)  = b1.template select<8, 1>(wb_off);
        raw32.template select<8, 1>(16) = b2.template select<8, 1>(wb_off);
        raw32.template select<8, 1>(24) = b3.template select<8, 1>(wb_off);
        p32 = dequant_mlx4_32bytes_to_bf16_pairs(raw32, sc0, sc1, sc2, sc3, bi0, bi1, bi2, bi3);
    } else if constexpr (Bits == 8) {
        constexpr int wb_off = ks * 16;
        auto b0 = w0.template bit_cast_view<uint8_t>();
        auto b1 = w1.template bit_cast_view<uint8_t>();
        auto b2 = w2.template bit_cast_view<uint8_t>();
        auto b3 = w3.template bit_cast_view<uint8_t>();
        esimd_simd<uint8_t, 32> raw_e, raw_o;
        raw_e.template select<8, 1>(0)  = b0.template select<8, 2>(wb_off + 0);
        raw_e.template select<8, 1>(8)  = b1.template select<8, 2>(wb_off + 0);
        raw_e.template select<8, 1>(16) = b2.template select<8, 2>(wb_off + 0);
        raw_e.template select<8, 1>(24) = b3.template select<8, 2>(wb_off + 0);
        raw_o.template select<8, 1>(0)  = b0.template select<8, 2>(wb_off + 1);
        raw_o.template select<8, 1>(8)  = b1.template select<8, 2>(wb_off + 1);
        raw_o.template select<8, 1>(16) = b2.template select<8, 2>(wb_off + 1);
        raw_o.template select<8, 1>(24) = b3.template select<8, 2>(wb_off + 1);
        p32 = dequant_mlx8_64bytes_to_bf16_pairs(raw_e, raw_o, sc0, sc1, sc2, sc3, bi0, bi1, bi2, bi3);
    } else {
        esimd_simd<uint32_t, 32> qe, qo;
        {
            auto q = unpack_mlx_bits_16_from_vec<Bits, ks>(w0);
            qe.template select<8, 1>(0) = q.template select<8, 2>(0);
            qo.template select<8, 1>(0) = q.template select<8, 2>(1);
        }
        {
            auto q = unpack_mlx_bits_16_from_vec<Bits, ks>(w1);
            qe.template select<8, 1>(8) = q.template select<8, 2>(0);
            qo.template select<8, 1>(8) = q.template select<8, 2>(1);
        }
        {
            auto q = unpack_mlx_bits_16_from_vec<Bits, ks>(w2);
            qe.template select<8, 1>(16) = q.template select<8, 2>(0);
            qo.template select<8, 1>(16) = q.template select<8, 2>(1);
        }
        {
            auto q = unpack_mlx_bits_16_from_vec<Bits, ks>(w3);
            qe.template select<8, 1>(24) = q.template select<8, 2>(0);
            qo.template select<8, 1>(24) = q.template select<8, 2>(1);
        }
        p32 = dequant_mlx_u32_to_bf16_pairs(qe, qo, sc0, sc1, sc2, sc3, bi0, bi1, bi2, bi3);
    }
#pragma unroll
    for (int kp = 0; kp < 8; ++kp) {
        esimd_simd<uint32_t, 4> four = p32.template select<4, 8>(kp).read();
        esimd::slm_block_store<uint32_t, 4>(b_slm_half_base + kp * 32, four);
    }
}

template <int Bits>
SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 2 * Bits> mlx16x128_load_w_one(const uint32_t* p) {
    constexpr esimd::properties props_w8{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_w16{
        esimd::alignment<16>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_w32{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    esimd_simd<uint32_t, 2 * Bits> d;
    if constexpr (Bits == 2) {
        d = esimd::block_load<uint32_t, 4>(p, props_w16);
    } else if constexpr (Bits == 3) {
        d.template select<4, 1>(0) = esimd::block_load<uint32_t, 4>(p, props_w8);
        d.template select<2, 1>(4) = esimd::block_load<uint32_t, 2>(p + 4, props_w8);
    } else if constexpr (Bits == 4) {
        d = esimd::block_load<uint32_t, 8>(p, props_w32);
    } else if constexpr (Bits == 5) {
        d.template select<8, 1>(0) = esimd::block_load<uint32_t, 8>(p, props_w8);
        d.template select<2, 1>(8) = esimd::block_load<uint32_t, 2>(p + 8, props_w8);
    } else if constexpr (Bits == 6) {
        d.template select<8, 1>(0) = esimd::block_load<uint32_t, 8>(p, props_w16);
        d.template select<4, 1>(8) = esimd::block_load<uint32_t, 4>(p + 8, props_w16);
    } else {
        static_assert(Bits == 8);
        d = esimd::block_load<uint32_t, 16>(p, props_w64);
    }
    return d;
}

template <int Bits, int ParamFmt>
struct EsimdMlxGemm16x128DpaswKernel : MlxEmptyGrfBase {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    const void* B;
    bf16* C;
    int M;
    int N;
    int K;

    EsimdMlxGemm16x128DpaswKernel(const bf16* a, const uint8_t* w, const void* s, const void* b,
                                  bf16* c, int m, int n, int k)
        : A(a), W(w), S(s), B(b), C(c), M(m), N(n), K(k) {}

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        // WG=32 (128-GRF -> 4 WGs/Xe-core = 128/128 HW threads!):
        //   - Staging: 32 threads load 4 N-rows each (128 cols) + 32 bf16 of A each (16x64).
        //   - Compute: tid_m = tid>>4 (rows 0..7 or 8..15), tid_n = tid&15 (16 N-tiles = 128 cols).
        //     Adjacent even/odd threads share tid_m -> exact fused-EU dpasw<8,8> pairing!
        constexpr int kABufBytes = 16 * 16 * 2;              // 512 B
        constexpr int kBBufBytes = 16 * 256;                 // 4096 B
        constexpr int kStageBytes = kABufBytes + kBBufBytes; // 4608 B
        constexpr int kSlmBytes = 2 * kStageBytes;           // 9216 B
        constexpr int kWWordsPer64 = 2 * Bits;

        esimd::slm_init<kSlmBytes>();

        const int bn = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id()); // 0..31
        const int tid_m = tid >> 4;     // 0..1
        const int tid_n = tid & 15;     // 0..15
        const int lane_half = tid & 1;  // 0..1

        const int nk = K >> 6;
        const size_t w_word_stride = (static_cast<size_t>(K) * Bits) >> 5;
        const size_t num_groups = static_cast<size_t>(nk);

        // Cooperative A[16, 64] load: 32 threads, 32 bf16 (64 B cacheline) each.
        const int a_row = tid >> 1;     // 0..15
        const int a_half = tid & 1;     // 0..1 (cols 0..31 or 32..63)
        const int a_row_clamped = (a_row < M) ? a_row : (M - 1);
        const uint16_t* a_ptr = reinterpret_cast<const uint16_t*>(A) +
                                static_cast<size_t>(a_row_clamped) * K + a_half * 32;
        const int a_read_off = tid_m * 256 + lane_half * 128;

        // Cooperative B staging: b_ntile = tid>>1 (0..15), b_half = tid&1 (cols 0..3 or 4..7).
        const int b_ntile = tid >> 1;
        const int b_half = tid & 1;
        const int b_col0 = bn * 128 + b_ntile * 8 + b_half * 4;
        const int b_slm_stage = kABufBytes + b_ntile * 256 + b_half * 16;
        const int b_read_off = kABufBytes + tid_n * 256;

        const uint32_t* w_all = reinterpret_cast<const uint32_t*>(W);
        int gn0 = (b_col0 + 0 < N) ? (b_col0 + 0) : (N - 1);
        int gn1 = (b_col0 + 1 < N) ? (b_col0 + 1) : (N - 1);
        int gn2 = (b_col0 + 2 < N) ? (b_col0 + 2) : (N - 1);
        int gn3 = (b_col0 + 3 < N) ? (b_col0 + 3) : (N - 1);
        const uint32_t* w_p0 = w_all + static_cast<size_t>(gn0) * w_word_stride;
        const uint32_t* w_p1 = w_all + static_cast<size_t>(gn1) * w_word_stride;
        const uint32_t* w_p2 = w_all + static_cast<size_t>(gn2) * w_word_stride;
        const uint32_t* w_p3 = w_all + static_cast<size_t>(gn3) * w_word_stride;
        const size_t pr0 = static_cast<size_t>(gn0) * num_groups;
        const size_t pr1 = static_cast<size_t>(gn1) * num_groups;
        const size_t pr2 = static_cast<size_t>(gn2) * num_groups;
        const size_t pr3 = static_cast<size_t>(gn3) * num_groups;

        constexpr esimd::properties props_a64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_p{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        // 8-group BF16 scale/bias prefetch cache (only 4 GRFs total for all 4 rows!)
        const bool sb_vec_ok = (ParamFmt == 1) && ((nk & 7) == 0) &&
                               ((reinterpret_cast<uintptr_t>(S) & 15u) == 0) &&
                               ((reinterpret_cast<uintptr_t>(B) & 15u) == 0);
        esimd_simd<bf16, 8> sb_cache_s[4];
        esimd_simd<bf16, 8> sb_cache_b[4];
        int sb_cache_base = -1;

        auto ensure_sb = [&](int kt, float (&sc)[4], float (&bi)[4]) SYCL_ESIMD_FUNCTION {
            if constexpr (ParamFmt == 1) {
                const int grp = kt & ~7;
                if (sb_vec_ok) {
                    if (grp != sb_cache_base) {
                        sb_cache_s[0] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr0 + grp, props_p);
                        sb_cache_s[1] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr1 + grp, props_p);
                        sb_cache_s[2] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr2 + grp, props_p);
                        sb_cache_s[3] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr3 + grp, props_p);
                        sb_cache_b[0] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr0 + grp, props_p);
                        sb_cache_b[1] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr1 + grp, props_p);
                        sb_cache_b[2] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr2 + grp, props_p);
                        sb_cache_b[3] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr3 + grp, props_p);
                        sb_cache_base = grp;
                    }
                    const int off = kt & 7;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const bf16 sv = sb_cache_s[r][off];
                        const bf16 bv = sb_cache_b[r][off];
                        sc[r] = static_cast<float>(sv);
                        bi[r] = static_cast<float>(bv);
                    }
                    return;
                }
            }
            sc[0] = load_param_scalar<ParamFmt>(S, pr0 + kt);
            sc[1] = load_param_scalar<ParamFmt>(S, pr1 + kt);
            sc[2] = load_param_scalar<ParamFmt>(S, pr2 + kt);
            sc[3] = load_param_scalar<ParamFmt>(S, pr3 + kt);
            bi[0] = load_param_scalar<ParamFmt>(B, pr0 + kt);
            bi[1] = load_param_scalar<ParamFmt>(B, pr1 + kt);
            bi[2] = load_param_scalar<ParamFmt>(B, pr2 + kt);
            bi[3] = load_param_scalar<ParamFmt>(B, pr3 + kt);
        };

        esimd_simd<uint16_t, 32> a_cur, a_nxt;
        esimd_simd<uint32_t, kWWordsPer64> w0, w1, w2, w3;
        esimd_simd<uint32_t, kWWordsPer64> nw0, nw1, nw2, nw3;
        float sc[4]{}, bi[4]{}, nsc[4]{}, nbi[4]{};

        auto load_w = [&](int kt,
                          esimd_simd<uint32_t, kWWordsPer64>& d0, esimd_simd<uint32_t, kWWordsPer64>& d1,
                          esimd_simd<uint32_t, kWWordsPer64>& d2, esimd_simd<uint32_t, kWWordsPer64>& d3,
                          float (&cs)[4], float (&cb)[4]) SYCL_ESIMD_FUNCTION {
            const size_t wo = static_cast<size_t>(kt) * kWWordsPer64;
            d0 = mlx16x128_load_w_one<Bits>(w_p0 + wo);
            d1 = mlx16x128_load_w_one<Bits>(w_p1 + wo);
            d2 = mlx16x128_load_w_one<Bits>(w_p2 + wo);
            d3 = mlx16x128_load_w_one<Bits>(w_p3 + wo);
            ensure_sb(kt, cs, cb);
        };

        auto store_k16 = [&](int buf, auto ks_c) SYCL_ESIMD_FUNCTION {
            constexpr int ks = ks_c.value;
            const int base = buf * kStageBytes;
            // Only the thread owning k-half == (ks >> 1) writes its 16 bf16 slice for a_row!
            if (a_half == (ks >> 1)) {
                esimd::slm_block_store<uint16_t, 16>(
                    base + a_row * 32, a_cur.template select<16, 1>((ks & 1) * 16).read());
            }
            esimd_mlx_pack_b_4rows_to_slm<Bits, ParamFmt>(
                base + b_slm_stage, w0, w1, w2, w3, sc[0], sc[1], sc[2], sc[3], bi[0], bi[1], bi[2], bi[3], ks_c);
        };

        esimd_simd<float, 64> acc(0.0f);
        esimd_simd<bf16, 64> sa;
        esimd_simd<bf16, 128> sb;

        auto load_slm_ops = [&](int buf) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStageBytes;
            sa = esimd::slm_block_load<bf16, 64>(base + a_read_off);
            sb = esimd::slm_block_load<bf16, 128>(base + b_read_off);
        };

        auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
            acc = esimd::xmx::dpasw<8, 8, float>(acc, sb, sa);
        };

        a_cur = esimd::block_load<uint16_t, 32>(a_ptr, props_a64);
        load_w(0, w0, w1, w2, w3, sc, bi);
        store_k16(0, std::integral_constant<int, 0>{});
        mlx_slm_fence_group();
        esimd::barrier();
        load_slm_ops(0);
        store_k16(1, std::integral_constant<int, 1>{});
        mlx_slm_fence_group();
        mlx_sbar_signal();

        for (int kt = 0; kt < nk; ++kt) {
            compute_ops();
            if (kt + 1 < nk) a_nxt = esimd::block_load<uint16_t, 32>(a_ptr + (static_cast<size_t>(kt + 1) << 6), props_a64);
            mlx_sbar_wait();
            load_slm_ops(1);
            store_k16(0, std::integral_constant<int, 2>{});
            mlx_slm_fence_group();
            mlx_sbar_signal();

            compute_ops();
            if (kt + 1 < nk) load_w(kt + 1, nw0, nw1, nw2, nw3, nsc, nbi);
            mlx_sbar_wait();
            load_slm_ops(0);
            store_k16(1, std::integral_constant<int, 3>{});
            mlx_slm_fence_group();
            mlx_sbar_signal();

            compute_ops();
            if (kt + 1 < nk) {
                a_cur = a_nxt;
                w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
#pragma unroll
                for (int r = 0; r < 4; ++r) { sc[r] = nsc[r]; bi[r] = nbi[r]; }
            }
            mlx_sbar_wait();
            load_slm_ops(1);
            if (kt + 1 < nk) {
                store_k16(0, std::integral_constant<int, 0>{});
                mlx_slm_fence_group();
                mlx_sbar_signal();
                compute_ops();
                mlx_sbar_wait();
                load_slm_ops(0);
                store_k16(1, std::integral_constant<int, 1>{});
                mlx_slm_fence_group();
                mlx_sbar_signal();
            } else {
                compute_ops();
            }
        }

        const int col0 = bn * 128 + tid_n * 8;
        if (col0 >= N) return;
        const int row_base = tid_m * 8;
        const bool c_aligned16 = ((reinterpret_cast<uintptr_t>(C) & 15u) == 0);
        const bool full_n = c_aligned16 && ((N & 7) == 0) && (col0 + 8 <= N);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = row_base + m;
            if (r >= M) continue;
            esimd_simd<bf16, 8> out8 = esimd::convert<bf16>(acc.template select<8, 1>(m * 8).read());
            if (full_n) {
                esimd::block_store<bf16, 8>(C + static_cast<size_t>(r) * N + col0, out8);
            } else {
                for (int c = 0; c < 8 && col0 + c < N; ++c) {
                    C[static_cast<size_t>(r) * N + col0 + c] = out8[c];
                }
            }
        }
    }
};

// Fused 16x128 Gate+Up+SwiGLU with WG=32, 128-GRF, DPASW, split_barrier & 8-group S/B prefetch
// (2-buf SLM = 17,408 B; each thread stages 4 gate + 4 up rows = 8 rows total, computes g & u for 8x8!)
template <int Bits, bool ParamBf16>
struct EsimdMlxGemm16x128GateUpSwigluDpaswKernel : MlxGrf256Base {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    const void* B;
    bf16* C;
    int M;
    int ff_dim;
    int K;

    EsimdMlxGemm16x128GateUpSwigluDpaswKernel(const bf16* a, const uint8_t* w, const void* s, const void* b,
                                              bf16* c, int m, int ff, int k)
        : A(a), W(w), S(s), B(b), C(c), M(m), ff_dim(ff), K(k) {}

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kABufBytes = 16 * 16 * 2;                  // 512 B
        constexpr int kBBufBytes = 16 * 256;                     // 4096 B (gate) + 4096 B (up)
        constexpr int kStageBytes = kABufBytes + 2 * kBBufBytes; // 8704 B
        constexpr int kSlmBytes = 2 * kStageBytes;               // 17408 B
        constexpr int kWWordsPer64 = 2 * Bits;

        esimd::slm_init<kSlmBytes>();

        const int bn = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id()); // 0..31
        const int tid_m = tid >> 4;     // 0..1
        const int tid_n = tid & 15;     // 0..15
        const int lane_half = tid & 1;

        const int nk = K >> 6;
        const size_t w_word_stride = (static_cast<size_t>(K) * Bits) >> 5;
        const size_t num_groups = static_cast<size_t>(nk);

        const int a_row = tid >> 1;
        const int a_half = tid & 1;
        const int a_row_clamped = (a_row < M) ? a_row : (M - 1);
        const uint16_t* a_ptr = reinterpret_cast<const uint16_t*>(A) +
                                static_cast<size_t>(a_row_clamped) * K + a_half * 32;
        const int a_read_off = tid_m * 256 + lane_half * 128;

        // Cooperative B staging: each thread stages 4 gate + 4 up rows!
        const int b_ntile = tid >> 1;
        const int b_half = tid & 1;
        const int b_col0 = bn * 128 + b_ntile * 8 + b_half * 4;
        const int bg_slm_stage = kABufBytes + b_ntile * 256 + b_half * 16;
        const int bu_slm_stage = kABufBytes + kBBufBytes + b_ntile * 256 + b_half * 16;
        const int bg_read_off = kABufBytes + tid_n * 256;
        const int bu_read_off = kABufBytes + kBBufBytes + tid_n * 256;

        const uint32_t* w_all = reinterpret_cast<const uint32_t*>(W);
        int gn[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int g = b_col0 + r;
            gn[r] = (g < ff_dim) ? g : (ff_dim - 1);
        }
        const uint32_t* gw_p0 = w_all + static_cast<size_t>(gn[0]) * w_word_stride;
        const uint32_t* gw_p1 = w_all + static_cast<size_t>(gn[1]) * w_word_stride;
        const uint32_t* gw_p2 = w_all + static_cast<size_t>(gn[2]) * w_word_stride;
        const uint32_t* gw_p3 = w_all + static_cast<size_t>(gn[3]) * w_word_stride;
        const uint32_t* uw_p0 = w_all + static_cast<size_t>(ff_dim + gn[0]) * w_word_stride;
        const uint32_t* uw_p1 = w_all + static_cast<size_t>(ff_dim + gn[1]) * w_word_stride;
        const uint32_t* uw_p2 = w_all + static_cast<size_t>(ff_dim + gn[2]) * w_word_stride;
        const uint32_t* uw_p3 = w_all + static_cast<size_t>(ff_dim + gn[3]) * w_word_stride;
        const size_t gp0 = static_cast<size_t>(gn[0]) * num_groups;
        const size_t gp1 = static_cast<size_t>(gn[1]) * num_groups;
        const size_t gp2 = static_cast<size_t>(gn[2]) * num_groups;
        const size_t gp3 = static_cast<size_t>(gn[3]) * num_groups;
        const size_t up0 = static_cast<size_t>(ff_dim + gn[0]) * num_groups;
        const size_t up1 = static_cast<size_t>(ff_dim + gn[1]) * num_groups;
        const size_t up2 = static_cast<size_t>(ff_dim + gn[2]) * num_groups;
        const size_t up3 = static_cast<size_t>(ff_dim + gn[3]) * num_groups;

        constexpr esimd::properties props_a64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_p{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        const bool sb_vec_ok = ParamBf16 && ((nk & 7) == 0) &&
                               ((reinterpret_cast<uintptr_t>(S) & 15u) == 0) &&
                               ((reinterpret_cast<uintptr_t>(B) & 15u) == 0);
        esimd_simd<bf16, 8> gs_c[4], gb_c[4], us_c[4], ub_c[4];
        int sb_base = -1;

        auto ensure_sb = [&](int kt, float (&gs)[4], float (&gb)[4],
                             float (&us)[4], float (&ub)[4]) SYCL_ESIMD_FUNCTION {
            if constexpr (ParamBf16) {
                const int grp = kt & ~7;
                if (sb_vec_ok) {
                    if (grp != sb_base) {
                        gs_c[0] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + gp0 + grp, props_p);
                        gs_c[1] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + gp1 + grp, props_p);
                        gs_c[2] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + gp2 + grp, props_p);
                        gs_c[3] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + gp3 + grp, props_p);
                        gb_c[0] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + gp0 + grp, props_p);
                        gb_c[1] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + gp1 + grp, props_p);
                        gb_c[2] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + gp2 + grp, props_p);
                        gb_c[3] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + gp3 + grp, props_p);
                        us_c[0] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + up0 + grp, props_p);
                        us_c[1] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + up1 + grp, props_p);
                        us_c[2] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + up2 + grp, props_p);
                        us_c[3] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + up3 + grp, props_p);
                        ub_c[0] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + up0 + grp, props_p);
                        ub_c[1] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + up1 + grp, props_p);
                        ub_c[2] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + up2 + grp, props_p);
                        ub_c[3] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + up3 + grp, props_p);
                        sb_base = grp;
                    }
                    const int off = kt & 7;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const bf16 gsv = gs_c[r][off], gbv = gb_c[r][off];
                        const bf16 usv = us_c[r][off], ubv = ub_c[r][off];
                        gs[r] = static_cast<float>(gsv); gb[r] = static_cast<float>(gbv);
                        us[r] = static_cast<float>(usv); ub[r] = static_cast<float>(ubv);
                    }
                    return;
                }
            }
            gs[0] = load_param_scalar<ParamBf16>(S, gp0 + kt); gs[1] = load_param_scalar<ParamBf16>(S, gp1 + kt);
            gs[2] = load_param_scalar<ParamBf16>(S, gp2 + kt); gs[3] = load_param_scalar<ParamBf16>(S, gp3 + kt);
            gb[0] = load_param_scalar<ParamBf16>(B, gp0 + kt); gb[1] = load_param_scalar<ParamBf16>(B, gp1 + kt);
            gb[2] = load_param_scalar<ParamBf16>(B, gp2 + kt); gb[3] = load_param_scalar<ParamBf16>(B, gp3 + kt);
            us[0] = load_param_scalar<ParamBf16>(S, up0 + kt); us[1] = load_param_scalar<ParamBf16>(S, up1 + kt);
            us[2] = load_param_scalar<ParamBf16>(S, up2 + kt); us[3] = load_param_scalar<ParamBf16>(S, up3 + kt);
            ub[0] = load_param_scalar<ParamBf16>(B, up0 + kt); ub[1] = load_param_scalar<ParamBf16>(B, up1 + kt);
            ub[2] = load_param_scalar<ParamBf16>(B, up2 + kt); ub[3] = load_param_scalar<ParamBf16>(B, up3 + kt);
        };

        esimd_simd<uint16_t, 32> a_cur, a_nxt;
        esimd_simd<uint32_t, kWWordsPer64> gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
        esimd_simd<uint32_t, kWWordsPer64> ngw0, ngw1, ngw2, ngw3, nuw0, nuw1, nuw2, nuw3;
        float gsc[4]{}, gbi[4]{}, usc[4]{}, ubi[4]{};
        float ngsc[4]{}, ngbi[4]{}, nusc[4]{}, nubi[4]{};

        auto load_gu = [&](int kt,
                           esimd_simd<uint32_t, kWWordsPer64>& g0, esimd_simd<uint32_t, kWWordsPer64>& g1,
                           esimd_simd<uint32_t, kWWordsPer64>& g2, esimd_simd<uint32_t, kWWordsPer64>& g3,
                           esimd_simd<uint32_t, kWWordsPer64>& u0, esimd_simd<uint32_t, kWWordsPer64>& u1,
                           esimd_simd<uint32_t, kWWordsPer64>& u2, esimd_simd<uint32_t, kWWordsPer64>& u3,
                           float (&gs)[4], float (&gb)[4], float (&us)[4], float (&ub)[4]) SYCL_ESIMD_FUNCTION {
            const size_t wo = static_cast<size_t>(kt) * kWWordsPer64;
            g0 = mlx16x128_load_w_one<Bits>(gw_p0 + wo);
            g1 = mlx16x128_load_w_one<Bits>(gw_p1 + wo);
            g2 = mlx16x128_load_w_one<Bits>(gw_p2 + wo);
            g3 = mlx16x128_load_w_one<Bits>(gw_p3 + wo);
            u0 = mlx16x128_load_w_one<Bits>(uw_p0 + wo);
            u1 = mlx16x128_load_w_one<Bits>(uw_p1 + wo);
            u2 = mlx16x128_load_w_one<Bits>(uw_p2 + wo);
            u3 = mlx16x128_load_w_one<Bits>(uw_p3 + wo);
            ensure_sb(kt, gs, gb, us, ub);
        };

        auto store_k16 = [&](int buf, auto ks_c) SYCL_ESIMD_FUNCTION {
            constexpr int ks = ks_c.value;
            const int base = buf * kStageBytes;
            if (a_half == (ks >> 1)) {
                esimd::slm_block_store<uint16_t, 16>(
                    base + a_row * 32, a_cur.template select<16, 1>((ks & 1) * 16).read());
            }
            esimd_mlx_pack_b_4rows_to_slm<Bits, ParamBf16>(
                base + bg_slm_stage, gw0, gw1, gw2, gw3, gsc[0], gsc[1], gsc[2], gsc[3], gbi[0], gbi[1], gbi[2], gbi[3], ks_c);
            esimd_mlx_pack_b_4rows_to_slm<Bits, ParamBf16>(
                base + bu_slm_stage, uw0, uw1, uw2, uw3, usc[0], usc[1], usc[2], usc[3], ubi[0], ubi[1], ubi[2], ubi[3], ks_c);
        };

        esimd_simd<float, 64> g_acc(0.0f), u_acc(0.0f);
        esimd_simd<bf16, 64> sa;
        esimd_simd<bf16, 128> bg, bu;

        auto load_slm_ops = [&](int buf) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStageBytes;
            sa = esimd::slm_block_load<bf16, 64>(base + a_read_off);
            bg = esimd::slm_block_load<bf16, 128>(base + bg_read_off);
            bu = esimd::slm_block_load<bf16, 128>(base + bu_read_off);
        };

        auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
            g_acc = esimd::xmx::dpasw<8, 8, float>(g_acc, bg, sa);
            u_acc = esimd::xmx::dpasw<8, 8, float>(u_acc, bu, sa);
        };

        a_cur = esimd::block_load<uint16_t, 32>(a_ptr, props_a64);
        load_gu(0, gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3, gsc, gbi, usc, ubi);
        store_k16(0, std::integral_constant<int, 0>{});
        mlx_slm_fence_group();
        esimd::barrier();
        load_slm_ops(0);
        store_k16(1, std::integral_constant<int, 1>{});
        mlx_slm_fence_group();
        mlx_sbar_signal();

        for (int kt = 0; kt < nk; ++kt) {
            compute_ops();
            if (kt + 1 < nk) a_nxt = esimd::block_load<uint16_t, 32>(a_ptr + (static_cast<size_t>(kt + 1) << 6), props_a64);
            mlx_sbar_wait();
            load_slm_ops(1);
            store_k16(0, std::integral_constant<int, 2>{});
            mlx_slm_fence_group();
            mlx_sbar_signal();

            compute_ops();
            if (kt + 1 < nk) load_gu(kt + 1, ngw0, ngw1, ngw2, ngw3, nuw0, nuw1, nuw2, nuw3, ngsc, ngbi, nusc, nubi);
            mlx_sbar_wait();
            load_slm_ops(0);
            store_k16(1, std::integral_constant<int, 3>{});
            mlx_slm_fence_group();
            mlx_sbar_signal();

            compute_ops();
            if (kt + 1 < nk) {
                a_cur = a_nxt;
                gw0 = ngw0; gw1 = ngw1; gw2 = ngw2; gw3 = ngw3;
                uw0 = nuw0; uw1 = nuw1; uw2 = nuw2; uw3 = nuw3;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    gsc[r] = ngsc[r]; gbi[r] = ngbi[r];
                    usc[r] = nusc[r]; ubi[r] = nubi[r];
                }
            }
            mlx_sbar_wait();
            load_slm_ops(1);
            if (kt + 1 < nk) {
                store_k16(0, std::integral_constant<int, 0>{});
                mlx_slm_fence_group();
                mlx_sbar_signal();
                compute_ops();
                mlx_sbar_wait();
                load_slm_ops(0);
                store_k16(1, std::integral_constant<int, 1>{});
                mlx_slm_fence_group();
                mlx_sbar_signal();
            } else {
                compute_ops();
            }
        }

        const int col0 = bn * 128 + tid_n * 8;
        if (col0 >= ff_dim) return;
        const int row_base = tid_m * 8;
        const bool c_aligned16 = ((reinterpret_cast<uintptr_t>(C) & 15u) == 0);
        const bool full_n = c_aligned16 && ((ff_dim & 7) == 0) && (col0 + 8 <= ff_dim);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = row_base + m;
            if (r >= M) continue;
            esimd_simd<float, 8> gv = g_acc.template select<8, 1>(m * 8).read();
            esimd_simd<float, 8> uv = u_acc.template select<8, 1>(m * 8).read();
            esimd_simd<float, 8> sig = 1.0f / (1.0f + esimd::exp(-gv));
            esimd_simd<bf16, 8> out8 = esimd::convert<bf16>((gv * sig) * uv);
            if (full_n) {
                esimd::block_store<bf16, 8>(C + static_cast<size_t>(r) * ff_dim + col0, out8);
            } else {
                for (int c = 0; c < 8 && col0 + c < ff_dim; ++c) {
                    C[static_cast<size_t>(r) * ff_dim + col0 + c] = out8[c];
                }
            }
        }
    }
};

// ============================================================
// 5e. 16x64 BK=64 KSplit DPASW Kernel (replaces small-N KSplit dpas; 100% deterministic!)
//     - Each k-slice is 16 threads (8 N-tiles = 64 cols, 2 M-tiles = 16 rows).
//     - KSplit in {2, 4, 8} -> WG in {32, 64, 128}, SLM = KSplit * 5120 B (<= 40 KB).
//     - Zero SLM reuse race, supports all bit-widths {2,3,4,5,6,8} & BF16/F32 params.
// ============================================================

template <int Bits, int ParamFmt, int KSplit>
struct EsimdMlxGemm16x64KSplitDpaswKernel : MlxEmptyGrfBase {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    const void* B;
    bf16* C;
    int M;
    int N;
    int K;

    EsimdMlxGemm16x64KSplitDpaswKernel(const bf16* a, const uint8_t* w, const void* s, const void* b,
                                       bf16* c, int m, int n, int k)
        : A(a), W(w), S(s), B(b), C(c), M(m), N(n), K(k) {}

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        static_assert(KSplit == 2 || KSplit == 4 || KSplit == 8);
        constexpr int kABufBytes = 16 * 16 * 2;              // 512 B
        constexpr int kBBufBytes = 8 * 256;                  // 2048 B
        constexpr int kStageBytes = kABufBytes + kBBufBytes; // 2560 B
        constexpr int kSliceSlm = 2 * kStageBytes;           // 5120 B per k-slice
        constexpr int kSlmBytes = KSplit * kSliceSlm;        // 10KB / 20KB / 40KB
        constexpr int kWWordsPer64 = 2 * Bits;

        esimd::slm_init<kSlmBytes>();

        const int bn = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int ks_id = tid >> 4;     // 0..KSplit-1
        const int ltid = tid & 15;      // 0..15
        const int tid_m = ltid >> 3;    // 0..1
        const int tid_n = ltid & 7;     // 0..7
        const int lane_half = ltid & 1; // 0..1
        const int slice_base = ks_id * kSliceSlm;

        const int nk = K >> 6;
        const size_t w_word_stride = (static_cast<size_t>(K) * Bits) >> 5;
        const size_t num_groups = static_cast<size_t>(nk);

        const int a_row_clamped = (ltid < M) ? ltid : (M - 1);
        const uint16_t* a_ptr = reinterpret_cast<const uint16_t*>(A) +
                                static_cast<size_t>(a_row_clamped) * K;
        const int a_read_off = tid_m * 256 + lane_half * 128;

        const int b_ntile = ltid >> 1;  // 0..7
        const int b_half = ltid & 1;    // 0..1
        const int b_col0 = bn * 64 + b_ntile * 8 + b_half * 4;
        const int b_slm_stage = kABufBytes + b_ntile * 256 + b_half * 16;
        const int b_read_off = kABufBytes + tid_n * 256;

        const uint32_t* w_all = reinterpret_cast<const uint32_t*>(W);
        const int gn0 = (b_col0 + 0 < N) ? (b_col0 + 0) : (N - 1);
        const int gn1 = (b_col0 + 1 < N) ? (b_col0 + 1) : (N - 1);
        const int gn2 = (b_col0 + 2 < N) ? (b_col0 + 2) : (N - 1);
        const int gn3 = (b_col0 + 3 < N) ? (b_col0 + 3) : (N - 1);
        const uint32_t* w_p0 = w_all + static_cast<size_t>(gn0) * w_word_stride;
        const uint32_t* w_p1 = w_all + static_cast<size_t>(gn1) * w_word_stride;
        const uint32_t* w_p2 = w_all + static_cast<size_t>(gn2) * w_word_stride;
        const uint32_t* w_p3 = w_all + static_cast<size_t>(gn3) * w_word_stride;
        const size_t pr0 = static_cast<size_t>(gn0) * num_groups;
        const size_t pr1 = static_cast<size_t>(gn1) * num_groups;
        const size_t pr2 = static_cast<size_t>(gn2) * num_groups;
        const size_t pr3 = static_cast<size_t>(gn3) * num_groups;

        constexpr esimd::properties props_a64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        const int kt_per_t = (nk + KSplit - 1) / KSplit;
        const int kt_start = ks_id * kt_per_t;
        const int kt_end = std::min(nk, kt_start + kt_per_t);

        esimd_simd<float, 64> acc(0.0f);
        esimd_simd<uint16_t, 64> a_cur;
        esimd_simd<uint32_t, kWWordsPer64> w0, w1, w2, w3;
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        float bi0 = 0.0f, bi1 = 0.0f, bi2 = 0.0f, bi3 = 0.0f;

        auto run_kstep = [&](int buf, auto ks_c) SYCL_ESIMD_FUNCTION {
            constexpr int ks = ks_c.value;
            const int s_base = slice_base + buf * kStageBytes;
            esimd::slm_block_store<uint16_t, 16>(
                s_base + ltid * 32, a_cur.template select<16, 1>(ks * 16).read());
            esimd_mlx_pack_b_4rows_to_slm<Bits, ParamFmt>(
                s_base + b_slm_stage, w0, w1, w2, w3, sc0, sc1, sc2, sc3, bi0, bi1, bi2, bi3, ks_c);
        };

        auto do_dpas = [&](int buf) SYCL_ESIMD_FUNCTION {
            const int s_base = slice_base + buf * kStageBytes;
            esimd_simd<bf16, 64> sa = esimd::slm_block_load<bf16, 64>(s_base + a_read_off);
            esimd_simd<bf16, 128> sb = esimd::slm_block_load<bf16, 128>(s_base + b_read_off);
            acc = esimd::xmx::dpasw<8, 8, float>(acc, sb, sa);
        };

        // Uniform loop count so every work-item reaches every barrier unconditionally.
        for (int i = 0; i < kt_per_t; ++i) {
            const int kt = kt_start + i;
            const bool active = (kt < kt_end);
            if (active) {
                a_cur = esimd::block_load<uint16_t, 64>(a_ptr + (static_cast<size_t>(kt) << 6), props_a64);
                const size_t wo = static_cast<size_t>(kt) * kWWordsPer64;
                w0 = mlx16x128_load_w_one<Bits>(w_p0 + wo);
                w1 = mlx16x128_load_w_one<Bits>(w_p1 + wo);
                w2 = mlx16x128_load_w_one<Bits>(w_p2 + wo);
                w3 = mlx16x128_load_w_one<Bits>(w_p3 + wo);
                sc0 = load_param_scalar<ParamFmt>(S, pr0 + kt);
                sc1 = load_param_scalar<ParamFmt>(S, pr1 + kt);
                sc2 = load_param_scalar<ParamFmt>(S, pr2 + kt);
                sc3 = load_param_scalar<ParamFmt>(S, pr3 + kt);
                bi0 = load_param_scalar<ParamFmt>(B, pr0 + kt);
                bi1 = load_param_scalar<ParamFmt>(B, pr1 + kt);
                bi2 = load_param_scalar<ParamFmt>(B, pr2 + kt);
                bi3 = load_param_scalar<ParamFmt>(B, pr3 + kt);
                run_kstep(0, std::integral_constant<int, 0>{});
                run_kstep(1, std::integral_constant<int, 1>{});
            }
            mlx_slm_fence_group();
            esimd::barrier();
            if (active) {
                do_dpas(0);
                do_dpas(1);
            }
            esimd::barrier();
            if (active) {
                run_kstep(0, std::integral_constant<int, 2>{});
                run_kstep(1, std::integral_constant<int, 3>{});
            }
            mlx_slm_fence_group();
            esimd::barrier();
            if (active) {
                do_dpas(0);
                do_dpas(1);
            }
            esimd::barrier();
        }

        // Reuse KSplit * 5120 B SLM for reduction: KSplit * 16 * 256 B = KSplit * 4096 B!
        esimd_simd<float, 32> a_lo = acc.template select<32, 1>(0).read();
        esimd_simd<float, 32> a_hi = acc.template select<32, 1>(32).read();
        esimd::slm_block_store<float, 32>(tid * 256 + 0, a_lo);
        esimd::slm_block_store<float, 32>(tid * 256 + 128, a_hi);
        mlx_slm_fence_group();
        esimd::barrier();

        if (ks_id == 0) {
            esimd_simd<float, 32> s_lo = a_lo;
            esimd_simd<float, 32> s_hi = a_hi;
#pragma unroll
            for (int t = 1; t < KSplit; ++t) {
                const int s_off = (t * 16 + ltid) * 256;
                esimd_simd<float, 32> p_lo = esimd::slm_block_load<float, 32>(s_off + 0);
                esimd_simd<float, 32> p_hi = esimd::slm_block_load<float, 32>(s_off + 128);
                s_lo += p_lo;
                s_hi += p_hi;
            }
            const int col0 = bn * 64 + tid_n * 8;
            if (col0 >= N) return;
            const int row_base = tid_m * 8;
            const bool c_aligned16 = ((reinterpret_cast<uintptr_t>(C) & 15u) == 0);
            const bool full_n = c_aligned16 && ((N & 7) == 0) && (col0 + 8 <= N);
            esimd_simd<float, 64> sum;
            sum.template select<32, 1>(0) = s_lo;
            sum.template select<32, 1>(32) = s_hi;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int r = row_base + m;
                if (r >= M) continue;
                esimd_simd<bf16, 8> out8 = esimd::convert<bf16>(sum.template select<8, 1>(m * 8).read());
                if (full_n) {
                    esimd::block_store<bf16, 8>(C + static_cast<size_t>(r) * N + col0, out8);
                } else {
                    for (int c = 0; c < 8 && col0 + c < N; ++c) {
                        C[static_cast<size_t>(r) * N + col0 + c] = out8[c];
                    }
                }
            }
        }
    }
};

// 4-bit MLX 16x128 GRF=256 with DIRECT-REGISTER B (zero B in SLM, zero split barriers!),
// FULL 64 B cacheline W loads (uint32_t, 16), software-pipelined w_nxt prefetch,
// vectorized BF16 & F32 S/B prefetch, double-buffered A in SLM (1 barrier per k=128),
// and KSplit in {1, 2, 4}!
template <bool ParamBf16, int KSplit, int GroupSize = 64>
struct EsimdMlx4Gemm16x128BurstKernel : MlxGrf256Base {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    const void* B;
    bf16* C;
    int M;
    int N;
    int K;

    EsimdMlx4Gemm16x128BurstKernel(const bf16* a, const uint8_t* w, const void* s, const void* b,
                                   bf16* c, int m, int n, int k)
        : A(a), W(w), S(s), B(b), C(c), M(m), N(n), K(k) {}

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        static_assert(KSplit == 1 || KSplit == 2 || KSplit == 4);
        static_assert(GroupSize == 64 || GroupSize == 256);
        // Precondition: K % 128 == 0, and (KSplit == 1 || (K / 128) % KSplit == 0)
        // so every k-slice executes the exact same barrier count.
        // Only A is staged in SLM: [8 k_step][16 rows][16 k] bf16 = 4096 B, double-buffered = 8192 B.
        // B stays 100% thread-private in registers and feeds dpasw directly!
        constexpr int kABufBytes = 8 * 16 * 16 * 2;  // 4096 B per k=128 tile
        constexpr int kSliceSlm  = 2 * kABufBytes;   // 8192 B per k-slice (also fits 16 * 512 B reduction)
        constexpr int kSlmBytes  = KSplit * kSliceSlm;

        esimd::slm_init<kSlmBytes>();

        const int bn = static_cast<int>(it.get_group(0));
        const int gtid = static_cast<int>(it.get_local_linear_id());
        const int ks_id = (KSplit == 1) ? 0 : (gtid >> 4);
        const int tid = (KSplit == 1) ? gtid : (gtid & 15); // 0..15
        const int lane_half = tid & 1;
        const int slice_base = ks_id * kSliceSlm;

        const int nk = K >> 6;
        const int nk2 = nk >> 1;
        const int kp_per_t = nk2 / KSplit;
        const int kp_start = ks_id * kp_per_t;
        const int kp_end = kp_start + kp_per_t;
        const size_t w_word_stride = static_cast<size_t>(K) >> 3; // 4-bit: K/8 uint32
        constexpr int kGrpShift = (GroupSize == 256) ? 8 : 6;
        const size_t num_groups = static_cast<size_t>(K >> kGrpShift);

        const int a_row_clamped = (tid < M) ? tid : (M - 1);
        const uint16_t* a_ptr = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(a_row_clamped) * K;
        const int a_read_off0 = lane_half * 128;
        const int a_read_off1 = 256 + lane_half * 128;

        const int n_col0 = bn * 128 + tid * 8;
        const uint32_t* w_all = reinterpret_cast<const uint32_t*>(W);
        int gn[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int g = n_col0 + r;
            gn[r] = (g < N) ? g : (N - 1);
        }
        const uint32_t* w_p0 = w_all + static_cast<size_t>(gn[0]) * w_word_stride;
        const uint32_t* w_p1 = w_all + static_cast<size_t>(gn[1]) * w_word_stride;
        const uint32_t* w_p2 = w_all + static_cast<size_t>(gn[2]) * w_word_stride;
        const uint32_t* w_p3 = w_all + static_cast<size_t>(gn[3]) * w_word_stride;
        const uint32_t* w_p4 = w_all + static_cast<size_t>(gn[4]) * w_word_stride;
        const uint32_t* w_p5 = w_all + static_cast<size_t>(gn[5]) * w_word_stride;
        const uint32_t* w_p6 = w_all + static_cast<size_t>(gn[6]) * w_word_stride;
        const uint32_t* w_p7 = w_all + static_cast<size_t>(gn[7]) * w_word_stride;
        const size_t pr0 = static_cast<size_t>(gn[0]) * num_groups;
        const size_t pr1 = static_cast<size_t>(gn[1]) * num_groups;
        const size_t pr2 = static_cast<size_t>(gn[2]) * num_groups;
        const size_t pr3 = static_cast<size_t>(gn[3]) * num_groups;
        const size_t pr4 = static_cast<size_t>(gn[4]) * num_groups;
        const size_t pr5 = static_cast<size_t>(gn[5]) * num_groups;
        const size_t pr6 = static_cast<size_t>(gn[6]) * num_groups;
        const size_t pr7 = static_cast<size_t>(gn[7]) * num_groups;

        constexpr esimd::properties props_a64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_p{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        const bool sb_vec_ok = ParamBf16
            ? (((nk & 7) == 0) &&
               ((reinterpret_cast<uintptr_t>(S) & 15u) == 0) &&
               ((reinterpret_cast<uintptr_t>(B) & 15u) == 0))
            : (((nk & 3) == 0) &&
               ((reinterpret_cast<uintptr_t>(S) & 15u) == 0) &&
               ((reinterpret_cast<uintptr_t>(B) & 15u) == 0));
        using sb_vec_t = std::conditional_t<ParamBf16, esimd_simd<bf16, 8>, esimd_simd<float, 4>>;
        sb_vec_t sb_s[8], sb_b[8];
        int sb_base = -1;

        auto load_sb_pair = [&](int kp, float (&s_lo)[8], float (&b_lo)[8],
                                float (&s_hi)[8], float (&b_hi)[8]) SYCL_ESIMD_FUNCTION {
            if constexpr (GroupSize == 256) {
                const int g = kp >> 1;
                const size_t prs[8] = {pr0, pr1, pr2, pr3, pr4, pr5, pr6, pr7};
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float sv = load_param_scalar<ParamBf16>(S, prs[r] + g);
                    const float bv = load_param_scalar<ParamBf16>(B, prs[r] + g);
                    s_lo[r] = sv; b_lo[r] = bv;
                    s_hi[r] = sv; b_hi[r] = bv;
                }
                return;
            }
            const int kt0 = kp * 2;
            if constexpr (ParamBf16) {
                if (sb_vec_ok) {
                    const int grp = kt0 & ~7;
                    if (grp != sb_base) {
                        sb_s[0] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr0 + grp, props_p);
                        sb_s[1] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr1 + grp, props_p);
                        sb_s[2] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr2 + grp, props_p);
                        sb_s[3] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr3 + grp, props_p);
                        sb_s[4] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr4 + grp, props_p);
                        sb_s[5] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr5 + grp, props_p);
                        sb_s[6] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr6 + grp, props_p);
                        sb_s[7] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr7 + grp, props_p);
                        sb_b[0] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr0 + grp, props_p);
                        sb_b[1] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr1 + grp, props_p);
                        sb_b[2] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr2 + grp, props_p);
                        sb_b[3] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr3 + grp, props_p);
                        sb_b[4] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr4 + grp, props_p);
                        sb_b[5] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr5 + grp, props_p);
                        sb_b[6] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr6 + grp, props_p);
                        sb_b[7] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr7 + grp, props_p);
                        sb_base = grp;
                    }
                    const int off = kt0 & 7;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const bf16 s0 = sb_s[r][off + 0], b0 = sb_b[r][off + 0];
                        const bf16 s1 = sb_s[r][off + 1], b1 = sb_b[r][off + 1];
                        s_lo[r] = static_cast<float>(s0); b_lo[r] = static_cast<float>(b0);
                        s_hi[r] = static_cast<float>(s1); b_hi[r] = static_cast<float>(b1);
                    }
                    return;
                }
            } else {
                if (sb_vec_ok) {
                    const int grp = kt0 & ~3;
                    if (grp != sb_base) {
                        sb_s[0] = esimd::block_load<float, 4>(static_cast<const float*>(S) + pr0 + grp, props_p);
                        sb_s[1] = esimd::block_load<float, 4>(static_cast<const float*>(S) + pr1 + grp, props_p);
                        sb_s[2] = esimd::block_load<float, 4>(static_cast<const float*>(S) + pr2 + grp, props_p);
                        sb_s[3] = esimd::block_load<float, 4>(static_cast<const float*>(S) + pr3 + grp, props_p);
                        sb_s[4] = esimd::block_load<float, 4>(static_cast<const float*>(S) + pr4 + grp, props_p);
                        sb_s[5] = esimd::block_load<float, 4>(static_cast<const float*>(S) + pr5 + grp, props_p);
                        sb_s[6] = esimd::block_load<float, 4>(static_cast<const float*>(S) + pr6 + grp, props_p);
                        sb_s[7] = esimd::block_load<float, 4>(static_cast<const float*>(S) + pr7 + grp, props_p);
                        sb_b[0] = esimd::block_load<float, 4>(static_cast<const float*>(B) + pr0 + grp, props_p);
                        sb_b[1] = esimd::block_load<float, 4>(static_cast<const float*>(B) + pr1 + grp, props_p);
                        sb_b[2] = esimd::block_load<float, 4>(static_cast<const float*>(B) + pr2 + grp, props_p);
                        sb_b[3] = esimd::block_load<float, 4>(static_cast<const float*>(B) + pr3 + grp, props_p);
                        sb_b[4] = esimd::block_load<float, 4>(static_cast<const float*>(B) + pr4 + grp, props_p);
                        sb_b[5] = esimd::block_load<float, 4>(static_cast<const float*>(B) + pr5 + grp, props_p);
                        sb_b[6] = esimd::block_load<float, 4>(static_cast<const float*>(B) + pr6 + grp, props_p);
                        sb_b[7] = esimd::block_load<float, 4>(static_cast<const float*>(B) + pr7 + grp, props_p);
                        sb_base = grp;
                    }
                    const int off = kt0 & 3;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        s_lo[r] = sb_s[r][off + 0]; b_lo[r] = sb_b[r][off + 0];
                        s_hi[r] = sb_s[r][off + 1]; b_hi[r] = sb_b[r][off + 1];
                    }
                    return;
                }
            }
            const size_t prs[8] = {pr0, pr1, pr2, pr3, pr4, pr5, pr6, pr7};
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_lo[r] = load_param_scalar<ParamBf16>(S, prs[r] + kt0);
                b_lo[r] = load_param_scalar<ParamBf16>(B, prs[r] + kt0);
                s_hi[r] = load_param_scalar<ParamBf16>(S, prs[r] + kt0 + 1);
                b_hi[r] = load_param_scalar<ParamBf16>(B, prs[r] + kt0 + 1);
            }
        };

        esimd_simd<uint32_t, 16> w_cur[8], w_nxt[8];
        esimd_simd<uint16_t, 64> a_lo, a_hi;
        float sc_lo[8]{}, bi_lo[8]{}, sc_hi[8]{}, bi_hi[8]{};
        float nsc_lo[8]{}, nbi_lo[8]{}, nsc_hi[8]{}, nbi_hi[8]{};

        auto load_w128 = [&](int kp, esimd_simd<uint32_t, 16> (&wd)[8],
                             float (&slo)[8], float (&blo)[8],
                             float (&shi)[8], float (&bhi)[8]) SYCL_ESIMD_FUNCTION {
            const size_t wo = static_cast<size_t>(kp) * 16;
            wd[0] = esimd::block_load<uint32_t, 16>(w_p0 + wo, props_w64);
            wd[1] = esimd::block_load<uint32_t, 16>(w_p1 + wo, props_w64);
            wd[2] = esimd::block_load<uint32_t, 16>(w_p2 + wo, props_w64);
            wd[3] = esimd::block_load<uint32_t, 16>(w_p3 + wo, props_w64);
            wd[4] = esimd::block_load<uint32_t, 16>(w_p4 + wo, props_w64);
            wd[5] = esimd::block_load<uint32_t, 16>(w_p5 + wo, props_w64);
            wd[6] = esimd::block_load<uint32_t, 16>(w_p6 + wo, props_w64);
            wd[7] = esimd::block_load<uint32_t, 16>(w_p7 + wo, props_w64);
            load_sb_pair(kp, slo, blo, shi, bhi);
        };

        auto store_a128 = [&](int buf, esimd_simd<uint16_t, 64>& alo,
                              esimd_simd<uint16_t, 64>& ahi) SYCL_ESIMD_FUNCTION {
            const int base = slice_base + buf * kABufBytes + tid * 32;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                esimd::slm_block_store<uint16_t, 16>(base + ks * 512, alo.template select<16, 1>(ks * 16).read());
                esimd::slm_block_store<uint16_t, 16>(base + (ks + 4) * 512, ahi.template select<16, 1>(ks * 16).read());
            }
        };

        esimd_simd<float, 64> acc0(0.0f), acc1(0.0f);

        auto dpas_k16 = [&](int buf, int ks, int byte_off,
                            const float (&sc)[8], const float (&bi)[8]) SYCL_ESIMD_FUNCTION {
            const int abase = slice_base + buf * kABufBytes + ks * 512;
            esimd_simd<bf16, 64> sa0 = esimd::slm_block_load<bf16, 64>(abase + a_read_off0);
            esimd_simd<bf16, 64> sa1 = esimd::slm_block_load<bf16, 64>(abase + a_read_off1);

            esimd_simd<uint8_t, 32> raw_lo, raw_hi;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                auto bw0 = w_cur[r].template bit_cast_view<uint8_t>();
                auto bw1 = w_cur[r + 4].template bit_cast_view<uint8_t>();
                raw_lo.template select<8, 1>(r * 8) = bw0.template select<8, 1>(byte_off);
                raw_hi.template select<8, 1>(r * 8) = bw1.template select<8, 1>(byte_off);
            }
            esimd_simd<uint32_t, 32> p_lo = dequant_mlx4_32bytes_to_bf16_pairs(
                raw_lo, sc[0], sc[1], sc[2], sc[3], bi[0], bi[1], bi[2], bi[3]);
            esimd_simd<uint32_t, 32> p_hi = dequant_mlx4_32bytes_to_bf16_pairs(
                raw_hi, sc[4], sc[5], sc[6], sc[7], bi[4], bi[5], bi[6], bi[7]);

            esimd_simd<uint32_t, 64> sb_u32;
#pragma unroll
            for (int ksub = 0; ksub < 8; ++ksub) {
                sb_u32.template select<4, 1>(ksub * 8 + 0) = p_lo.template select<4, 8>(ksub).read();
                sb_u32.template select<4, 1>(ksub * 8 + 4) = p_hi.template select<4, 8>(ksub).read();
            }
            esimd_simd<bf16, 128> sb0 = sb_u32.template bit_cast_view<bf16>().read();
            acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, sb0, sa0);
            acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, sb0, sa1);
        };

        // Prologue: load first k=128 tile
        load_w128(kp_start, w_cur, sc_lo, bi_lo, sc_hi, bi_hi);
        a_lo = esimd::block_load<uint16_t, 64>(a_ptr + (static_cast<size_t>(kp_start) << 7), props_a64);
        a_hi = esimd::block_load<uint16_t, 64>(a_ptr + (static_cast<size_t>(kp_start) << 7) + 64, props_a64);
        store_a128(0, a_lo, a_hi);
        mlx_slm_fence_group();
        esimd::barrier();

        int buf = 0;
        for (int kp = kp_start; kp < kp_end; ++kp) {
            const bool has_next = (kp + 1 < kp_end);
            const int nbuf = buf ^ 1;

            dpas_k16(buf, 0, 0, sc_lo, bi_lo);
            if (has_next) {
                load_w128(kp + 1, w_nxt, nsc_lo, nbi_lo, nsc_hi, nbi_hi);
            }
            dpas_k16(buf, 1, 8, sc_lo, bi_lo);
            if (has_next) {
                a_lo = esimd::block_load<uint16_t, 64>(a_ptr + (static_cast<size_t>(kp + 1) << 7), props_a64);
            }
            dpas_k16(buf, 2, 16, sc_lo, bi_lo);
            if (has_next) {
                a_hi = esimd::block_load<uint16_t, 64>(a_ptr + (static_cast<size_t>(kp + 1) << 7) + 64, props_a64);
            }
            dpas_k16(buf, 3, 24, sc_lo, bi_lo);
            if (has_next) {
                store_a128(nbuf, a_lo, a_hi);
                mlx_slm_fence_group();
            }
            dpas_k16(buf, 4, 32, sc_hi, bi_hi);
            dpas_k16(buf, 5, 40, sc_hi, bi_hi);
            dpas_k16(buf, 6, 48, sc_hi, bi_hi);
            dpas_k16(buf, 7, 56, sc_hi, bi_hi);

            if (has_next) {
                esimd::barrier();
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    w_cur[r] = w_nxt[r];
                    sc_lo[r] = nsc_lo[r]; bi_lo[r] = nbi_lo[r];
                    sc_hi[r] = nsc_hi[r]; bi_hi[r] = nbi_hi[r];
                }
                buf = nbuf;
            }
        }

        const bool c_aligned16 = ((reinterpret_cast<uintptr_t>(C) & 15u) == 0);
        const bool full_n = c_aligned16 && ((N & 7) == 0) && (n_col0 + 8 <= N);
        auto store8 = [&](int row_base, esimd_simd<float, 64>& tile) SYCL_ESIMD_FUNCTION {
            if (n_col0 >= N) return;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int r = row_base + m;
                if (r >= M) continue;
                esimd_simd<bf16, 8> out8 = esimd::convert<bf16>(tile.template select<8, 1>(m * 8).read());
                if (full_n) {
                    esimd::block_store<bf16, 8>(C + static_cast<size_t>(r) * N + n_col0, out8);
                } else {
                    for (int c = 0; c < 8 && n_col0 + c < N; ++c) {
                        C[static_cast<size_t>(r) * N + n_col0 + c] = out8[c];
                    }
                }
            }
        };

        if constexpr (KSplit == 1) {
            store8(0, acc0);
            store8(8, acc1);
        } else {
            // Reuse kSlmBytes = KSplit * 8192 B (EXACT fit for KSplit * 16 * 512 B = acc0 + acc1!).
            esimd::barrier();
            esimd_simd<float, 32> a0_lo = acc0.template select<32, 1>(0).read();
            esimd_simd<float, 32> a0_hi = acc0.template select<32, 1>(32).read();
            esimd_simd<float, 32> a1_lo = acc1.template select<32, 1>(0).read();
            esimd_simd<float, 32> a1_hi = acc1.template select<32, 1>(32).read();
            const int my_off = gtid * 512;
            esimd::slm_block_store<float, 32>(my_off + 0, a0_lo);
            esimd::slm_block_store<float, 32>(my_off + 128, a0_hi);
            esimd::slm_block_store<float, 32>(my_off + 256, a1_lo);
            esimd::slm_block_store<float, 32>(my_off + 384, a1_hi);
            mlx_slm_fence_group();
            esimd::barrier();
            if (ks_id == 0) {
                esimd_simd<float, 32> s0_lo = a0_lo, s0_hi = a0_hi;
                esimd_simd<float, 32> s1_lo = a1_lo, s1_hi = a1_hi;
#pragma unroll
                for (int t = 1; t < KSplit; ++t) {
                    const int s_off = (t * 16 + tid) * 512;
                    esimd_simd<float, 32> p0_lo = esimd::slm_block_load<float, 32>(s_off + 0);
                    esimd_simd<float, 32> p0_hi = esimd::slm_block_load<float, 32>(s_off + 128);
                    esimd_simd<float, 32> p1_lo = esimd::slm_block_load<float, 32>(s_off + 256);
                    esimd_simd<float, 32> p1_hi = esimd::slm_block_load<float, 32>(s_off + 384);
                    s0_lo += p0_lo; s0_hi += p0_hi;
                    s1_lo += p1_lo; s1_hi += p1_hi;
                }
                esimd_simd<float, 64> sum0, sum1;
                sum0.template select<32, 1>(0) = s0_lo; sum0.template select<32, 1>(32) = s0_hi;
                sum1.template select<32, 1>(0) = s1_lo; sum1.template select<32, 1>(32) = s1_hi;
                store8(0, sum0);
                store8(8, sum1);
            }
        }
    }
};

// Fused 4-bit MLX 16x64 Gate+Up+SwiGLU (WG=16: tid 0..7 = gate, tid 8..15 = up).
// Identical direct-register inner loop, grid, and 8 KB SLM footprint as BurstKernel<1>!
// Exchanges gate accumulators via SLM once at the epilogue for exact FP32 SiLU*Up -> BF16.
template <bool ParamBf16, int GroupSize = 64>
struct EsimdMlx4Gemm16x128BurstGuKernel : MlxGrf256Base {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    const void* B;
    bf16* C;
    int M;
    int ff_dim;
    int K;

    EsimdMlx4Gemm16x128BurstGuKernel(const bf16* a, const uint8_t* w, const void* s, const void* b,
                                     bf16* c, int m, int ff, int k)
        : A(a), W(w), S(s), B(b), C(c), M(m), ff_dim(ff), K(k) {}

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        static_assert(GroupSize == 64 || GroupSize == 256);
        constexpr int kABufBytes = 8 * 16 * 16 * 2; // 4096 B
        constexpr int kSlmBytes  = 2 * kABufBytes;  // 8192 B (also fits 8 * 512 B gate epilogue)

        esimd::slm_init<kSlmBytes>();

        const int bn = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id()); // 0..15
        const int is_up = tid >> 3;      // 0 = gate (tid 0..7), 1 = up (tid 8..15)
        const int col_slot = tid & 7;    // 0..7 -> 64 output cols per WG
        const int lane_half = tid & 1;

        const int nk = K >> 6;
        const int nk2 = nk >> 1;
        const size_t w_word_stride = static_cast<size_t>(K) >> 3;
        constexpr int kGrpShift = (GroupSize == 256) ? 8 : 6;
        const size_t num_groups = static_cast<size_t>(K >> kGrpShift);

        const int a_row_clamped = (tid < M) ? tid : (M - 1);
        const uint16_t* a_ptr = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(a_row_clamped) * K;
        const int a_read_off0 = lane_half * 128;
        const int a_read_off1 = 256 + lane_half * 128;

        const int n_col0 = bn * 64 + col_slot * 8;
        const int w_row_base = is_up ? ff_dim : 0;
        const uint32_t* w_all = reinterpret_cast<const uint32_t*>(W);
        int gn[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int g = n_col0 + r;
            gn[r] = w_row_base + ((g < ff_dim) ? g : (ff_dim - 1));
        }
        const uint32_t* w_p0 = w_all + static_cast<size_t>(gn[0]) * w_word_stride;
        const uint32_t* w_p1 = w_all + static_cast<size_t>(gn[1]) * w_word_stride;
        const uint32_t* w_p2 = w_all + static_cast<size_t>(gn[2]) * w_word_stride;
        const uint32_t* w_p3 = w_all + static_cast<size_t>(gn[3]) * w_word_stride;
        const uint32_t* w_p4 = w_all + static_cast<size_t>(gn[4]) * w_word_stride;
        const uint32_t* w_p5 = w_all + static_cast<size_t>(gn[5]) * w_word_stride;
        const uint32_t* w_p6 = w_all + static_cast<size_t>(gn[6]) * w_word_stride;
        const uint32_t* w_p7 = w_all + static_cast<size_t>(gn[7]) * w_word_stride;
        const size_t pr0 = static_cast<size_t>(gn[0]) * num_groups;
        const size_t pr1 = static_cast<size_t>(gn[1]) * num_groups;
        const size_t pr2 = static_cast<size_t>(gn[2]) * num_groups;
        const size_t pr3 = static_cast<size_t>(gn[3]) * num_groups;
        const size_t pr4 = static_cast<size_t>(gn[4]) * num_groups;
        const size_t pr5 = static_cast<size_t>(gn[5]) * num_groups;
        const size_t pr6 = static_cast<size_t>(gn[6]) * num_groups;
        const size_t pr7 = static_cast<size_t>(gn[7]) * num_groups;

        constexpr esimd::properties props_a64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_p{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        const bool sb_vec_ok = ParamBf16
            ? (((nk & 7) == 0) &&
               ((reinterpret_cast<uintptr_t>(S) & 15u) == 0) &&
               ((reinterpret_cast<uintptr_t>(B) & 15u) == 0))
            : (((nk & 3) == 0) &&
               ((reinterpret_cast<uintptr_t>(S) & 15u) == 0) &&
               ((reinterpret_cast<uintptr_t>(B) & 15u) == 0));
        using sb_vec_t = std::conditional_t<ParamBf16, esimd_simd<bf16, 8>, esimd_simd<float, 4>>;
        sb_vec_t sb_s[8], sb_b[8];
        int sb_base = -1;

        auto load_sb_pair = [&](int kp, float (&s_lo)[8], float (&b_lo)[8],
                                float (&s_hi)[8], float (&b_hi)[8]) SYCL_ESIMD_FUNCTION {
            if constexpr (GroupSize == 256) {
                const int g = kp >> 1;
                const size_t prs[8] = {pr0, pr1, pr2, pr3, pr4, pr5, pr6, pr7};
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float sv = load_param_scalar<ParamBf16>(S, prs[r] + g);
                    const float bv = load_param_scalar<ParamBf16>(B, prs[r] + g);
                    s_lo[r] = sv; b_lo[r] = bv;
                    s_hi[r] = sv; b_hi[r] = bv;
                }
                return;
            }
            const int kt0 = kp * 2;
            if constexpr (ParamBf16) {
                if (sb_vec_ok) {
                    const int grp = kt0 & ~7;
                    if (grp != sb_base) {
                        sb_s[0] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr0 + grp, props_p);
                        sb_s[1] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr1 + grp, props_p);
                        sb_s[2] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr2 + grp, props_p);
                        sb_s[3] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr3 + grp, props_p);
                        sb_s[4] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr4 + grp, props_p);
                        sb_s[5] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr5 + grp, props_p);
                        sb_s[6] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr6 + grp, props_p);
                        sb_s[7] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(S) + pr7 + grp, props_p);
                        sb_b[0] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr0 + grp, props_p);
                        sb_b[1] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr1 + grp, props_p);
                        sb_b[2] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr2 + grp, props_p);
                        sb_b[3] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr3 + grp, props_p);
                        sb_b[4] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr4 + grp, props_p);
                        sb_b[5] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr5 + grp, props_p);
                        sb_b[6] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr6 + grp, props_p);
                        sb_b[7] = esimd::block_load<bf16, 8>(static_cast<const bf16*>(B) + pr7 + grp, props_p);
                        sb_base = grp;
                    }
                    const int off = kt0 & 7;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const bf16 s0 = sb_s[r][off + 0], b0 = sb_b[r][off + 0];
                        const bf16 s1 = sb_s[r][off + 1], b1 = sb_b[r][off + 1];
                        s_lo[r] = static_cast<float>(s0); b_lo[r] = static_cast<float>(b0);
                        s_hi[r] = static_cast<float>(s1); b_hi[r] = static_cast<float>(b1);
                    }
                    return;
                }
            } else {
                if (sb_vec_ok) {
                    const int grp = kt0 & ~3;
                    if (grp != sb_base) {
                        sb_s[0] = esimd::block_load<float, 4>(static_cast<const float*>(S) + pr0 + grp, props_p);
                        sb_s[1] = esimd::block_load<float, 4>(static_cast<const float*>(S) + pr1 + grp, props_p);
                        sb_s[2] = esimd::block_load<float, 4>(static_cast<const float*>(S) + pr2 + grp, props_p);
                        sb_s[3] = esimd::block_load<float, 4>(static_cast<const float*>(S) + pr3 + grp, props_p);
                        sb_s[4] = esimd::block_load<float, 4>(static_cast<const float*>(S) + pr4 + grp, props_p);
                        sb_s[5] = esimd::block_load<float, 4>(static_cast<const float*>(S) + pr5 + grp, props_p);
                        sb_s[6] = esimd::block_load<float, 4>(static_cast<const float*>(S) + pr6 + grp, props_p);
                        sb_s[7] = esimd::block_load<float, 4>(static_cast<const float*>(S) + pr7 + grp, props_p);
                        sb_b[0] = esimd::block_load<float, 4>(static_cast<const float*>(B) + pr0 + grp, props_p);
                        sb_b[1] = esimd::block_load<float, 4>(static_cast<const float*>(B) + pr1 + grp, props_p);
                        sb_b[2] = esimd::block_load<float, 4>(static_cast<const float*>(B) + pr2 + grp, props_p);
                        sb_b[3] = esimd::block_load<float, 4>(static_cast<const float*>(B) + pr3 + grp, props_p);
                        sb_b[4] = esimd::block_load<float, 4>(static_cast<const float*>(B) + pr4 + grp, props_p);
                        sb_b[5] = esimd::block_load<float, 4>(static_cast<const float*>(B) + pr5 + grp, props_p);
                        sb_b[6] = esimd::block_load<float, 4>(static_cast<const float*>(B) + pr6 + grp, props_p);
                        sb_b[7] = esimd::block_load<float, 4>(static_cast<const float*>(B) + pr7 + grp, props_p);
                        sb_base = grp;
                    }
                    const int off = kt0 & 3;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        s_lo[r] = sb_s[r][off + 0]; b_lo[r] = sb_b[r][off + 0];
                        s_hi[r] = sb_s[r][off + 1]; b_hi[r] = sb_b[r][off + 1];
                    }
                    return;
                }
            }
            const size_t prs[8] = {pr0, pr1, pr2, pr3, pr4, pr5, pr6, pr7};
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_lo[r] = load_param_scalar<ParamBf16>(S, prs[r] + kt0);
                b_lo[r] = load_param_scalar<ParamBf16>(B, prs[r] + kt0);
                s_hi[r] = load_param_scalar<ParamBf16>(S, prs[r] + kt0 + 1);
                b_hi[r] = load_param_scalar<ParamBf16>(B, prs[r] + kt0 + 1);
            }
        };

        esimd_simd<uint32_t, 16> w_cur[8], w_nxt[8];
        esimd_simd<uint16_t, 64> a_lo, a_hi;
        float sc_lo[8]{}, bi_lo[8]{}, sc_hi[8]{}, bi_hi[8]{};
        float nsc_lo[8]{}, nbi_lo[8]{}, nsc_hi[8]{}, nbi_hi[8]{};

        auto load_w128 = [&](int kp, esimd_simd<uint32_t, 16> (&wd)[8],
                             float (&slo)[8], float (&blo)[8],
                             float (&shi)[8], float (&bhi)[8]) SYCL_ESIMD_FUNCTION {
            const size_t wo = static_cast<size_t>(kp) * 16;
            wd[0] = esimd::block_load<uint32_t, 16>(w_p0 + wo, props_w64);
            wd[1] = esimd::block_load<uint32_t, 16>(w_p1 + wo, props_w64);
            wd[2] = esimd::block_load<uint32_t, 16>(w_p2 + wo, props_w64);
            wd[3] = esimd::block_load<uint32_t, 16>(w_p3 + wo, props_w64);
            wd[4] = esimd::block_load<uint32_t, 16>(w_p4 + wo, props_w64);
            wd[5] = esimd::block_load<uint32_t, 16>(w_p5 + wo, props_w64);
            wd[6] = esimd::block_load<uint32_t, 16>(w_p6 + wo, props_w64);
            wd[7] = esimd::block_load<uint32_t, 16>(w_p7 + wo, props_w64);
            load_sb_pair(kp, slo, blo, shi, bhi);
        };

        auto store_a128 = [&](int buf, esimd_simd<uint16_t, 64>& alo,
                              esimd_simd<uint16_t, 64>& ahi) SYCL_ESIMD_FUNCTION {
            const int base = buf * kABufBytes + tid * 32;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                esimd::slm_block_store<uint16_t, 16>(base + ks * 512, alo.template select<16, 1>(ks * 16).read());
                esimd::slm_block_store<uint16_t, 16>(base + (ks + 4) * 512, ahi.template select<16, 1>(ks * 16).read());
            }
        };

        esimd_simd<float, 64> acc0(0.0f), acc1(0.0f);

        auto dpas_k16 = [&](int buf, int ks, int byte_off,
                            const float (&sc)[8], const float (&bi)[8]) SYCL_ESIMD_FUNCTION {
            const int abase = buf * kABufBytes + ks * 512;
            esimd_simd<bf16, 64> sa0 = esimd::slm_block_load<bf16, 64>(abase + a_read_off0);
            esimd_simd<bf16, 64> sa1 = esimd::slm_block_load<bf16, 64>(abase + a_read_off1);

            esimd_simd<uint8_t, 32> raw_lo, raw_hi;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                auto bw0 = w_cur[r].template bit_cast_view<uint8_t>();
                auto bw1 = w_cur[r + 4].template bit_cast_view<uint8_t>();
                raw_lo.template select<8, 1>(r * 8) = bw0.template select<8, 1>(byte_off);
                raw_hi.template select<8, 1>(r * 8) = bw1.template select<8, 1>(byte_off);
            }
            esimd_simd<uint32_t, 32> p_lo = dequant_mlx4_32bytes_to_bf16_pairs(
                raw_lo, sc[0], sc[1], sc[2], sc[3], bi[0], bi[1], bi[2], bi[3]);
            esimd_simd<uint32_t, 32> p_hi = dequant_mlx4_32bytes_to_bf16_pairs(
                raw_hi, sc[4], sc[5], sc[6], sc[7], bi[4], bi[5], bi[6], bi[7]);

            esimd_simd<uint32_t, 64> sb_u32;
#pragma unroll
            for (int ksub = 0; ksub < 8; ++ksub) {
                sb_u32.template select<4, 1>(ksub * 8 + 0) = p_lo.template select<4, 8>(ksub).read();
                sb_u32.template select<4, 1>(ksub * 8 + 4) = p_hi.template select<4, 8>(ksub).read();
            }
            esimd_simd<bf16, 128> sb0 = sb_u32.template bit_cast_view<bf16>().read();
            acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, sb0, sa0);
            acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, sb0, sa1);
        };

        load_w128(0, w_cur, sc_lo, bi_lo, sc_hi, bi_hi);
        a_lo = esimd::block_load<uint16_t, 64>(a_ptr, props_a64);
        a_hi = esimd::block_load<uint16_t, 64>(a_ptr + 64, props_a64);
        store_a128(0, a_lo, a_hi);
        mlx_slm_fence_group();
        esimd::barrier();

        int buf = 0;
        for (int kp = 0; kp < nk2; ++kp) {
            const bool has_next = (kp + 1 < nk2);
            const int nbuf = buf ^ 1;

            dpas_k16(buf, 0, 0, sc_lo, bi_lo);
            if (has_next) {
                load_w128(kp + 1, w_nxt, nsc_lo, nbi_lo, nsc_hi, nbi_hi);
            }
            dpas_k16(buf, 1, 8, sc_lo, bi_lo);
            if (has_next) {
                a_lo = esimd::block_load<uint16_t, 64>(a_ptr + (static_cast<size_t>(kp + 1) << 7), props_a64);
            }
            dpas_k16(buf, 2, 16, sc_lo, bi_lo);
            if (has_next) {
                a_hi = esimd::block_load<uint16_t, 64>(a_ptr + (static_cast<size_t>(kp + 1) << 7) + 64, props_a64);
            }
            dpas_k16(buf, 3, 24, sc_lo, bi_lo);
            if (has_next) {
                store_a128(nbuf, a_lo, a_hi);
                mlx_slm_fence_group();
            }
            dpas_k16(buf, 4, 32, sc_hi, bi_hi);
            dpas_k16(buf, 5, 40, sc_hi, bi_hi);
            dpas_k16(buf, 6, 48, sc_hi, bi_hi);
            dpas_k16(buf, 7, 56, sc_hi, bi_hi);

            if (has_next) {
                esimd::barrier();
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    w_cur[r] = w_nxt[r];
                    sc_lo[r] = nsc_lo[r]; bi_lo[r] = nbi_lo[r];
                    sc_hi[r] = nsc_hi[r]; bi_hi[r] = nbi_hi[r];
                }
                buf = nbuf;
            }
        }

        // Epilogue: reuse SLM (4096 B <= 8192 B) to send gate acc0/acc1 from tid 0..7 to tid 8..15.
        esimd::barrier();
        if (!is_up) {
            const int g_off = col_slot * 512;
            esimd::slm_block_store<float, 32>(g_off + 0, acc0.template select<32, 1>(0).read());
            esimd::slm_block_store<float, 32>(g_off + 128, acc0.template select<32, 1>(32).read());
            esimd::slm_block_store<float, 32>(g_off + 256, acc1.template select<32, 1>(0).read());
            esimd::slm_block_store<float, 32>(g_off + 384, acc1.template select<32, 1>(32).read());
        }
        mlx_slm_fence_group();
        esimd::barrier();

        if (is_up && n_col0 < ff_dim) {
            const int g_off = col_slot * 512;
            esimd_simd<float, 64> g0, g1;
            g0.template select<32, 1>(0) = esimd::slm_block_load<float, 32>(g_off + 0);
            g0.template select<32, 1>(32) = esimd::slm_block_load<float, 32>(g_off + 128);
            g1.template select<32, 1>(0) = esimd::slm_block_load<float, 32>(g_off + 256);
            g1.template select<32, 1>(32) = esimd::slm_block_load<float, 32>(g_off + 384);

            const bool c_aligned16 = ((reinterpret_cast<uintptr_t>(C) & 15u) == 0);
            const bool full_n = c_aligned16 && ((ff_dim & 7) == 0) && (n_col0 + 8 <= ff_dim);
            auto store_sw8 = [&](int row_base, esimd_simd<float, 64>& gv_all,
                                 esimd_simd<float, 64>& uv_all) SYCL_ESIMD_FUNCTION {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int r = row_base + m;
                    if (r >= M) continue;
                    esimd_simd<float, 8> gv = gv_all.template select<8, 1>(m * 8).read();
                    esimd_simd<float, 8> uv = uv_all.template select<8, 1>(m * 8).read();
                    esimd_simd<float, 8> sig = 1.0f / (1.0f + esimd::exp(-gv));
                    esimd_simd<bf16, 8> out8 = esimd::convert<bf16>((gv * sig) * uv);
                    if (full_n) {
                        esimd::block_store<bf16, 8>(C + static_cast<size_t>(r) * ff_dim + n_col0, out8);
                    } else {
                        for (int c = 0; c < 8 && n_col0 + c < ff_dim; ++c) {
                            C[static_cast<size_t>(r) * ff_dim + n_col0 + c] = out8[c];
                        }
                    }
                }
            };
            store_sw8(0, g0, acc0);
            store_sw8(8, g1, acc1);
        }
    }
};

// ============================================================
// 5. ESIMD XMX dpasw<8,8> On-The-Fly Dequant MLX GEMM (64x64 fallback for small M/N)
//    Geometry: BM=64, BN=64, BK=64 (matches group_size=64), WG=32 (8x4).
//    Double-buffered SLM = 2 * (8192 A + 8192 B) = 32768 B <= 48 KB.
//    Boundary-guarded on M and N for arbitrary prefill lengths!
// ============================================================

constexpr int kMlxBM = 64;
constexpr int kMlxBN = 64;
constexpr int kMlxBK = 64;
constexpr int kMlxWG = 32;
constexpr int kMlxDpasK = 16;
constexpr int kMlxDpasN = 8;
constexpr int kMlxAKsteps = kMlxBK / kMlxDpasK;          // 4
constexpr int kMlxBNtiles = kMlxBN / kMlxDpasN;          // 8
constexpr int kMlxBOpBytes = kMlxDpasK * kMlxDpasN * 2;  // 256
constexpr int kMlxAStepBytes = kMlxBM * kMlxDpasK * 2;   // 2048
constexpr int kMlxABufBytes = kMlxAKsteps * kMlxAStepBytes;           // 8192
constexpr int kMlxBBufBytes = kMlxAKsteps * kMlxBNtiles * kMlxBOpBytes; // 8192
constexpr int kMlxStageBytes = kMlxABufBytes + kMlxBBufBytes;         // 16384
constexpr int kMlxSlmBytes = 2 * kMlxStageBytes;                      // 32768

template <int Bits, int ParamFmt>
struct EsimdMlxGemmDpaswKernel {
    const bf16* A;
    const uint8_t* W_packed;
    const void* scales;
    const void* biases;
    bf16* C;
    int M;
    int N;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kMlxSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int grid_n = (N + kMlxBN - 1) / kMlxBN;
        const int bm = gid / grid_n;
        const int bn = gid % grid_n;
        const int tid_m = tid >> 2; // 0..7
        const int tid_n = tid & 3;  // 0..3

        const int m_base = bm * kMlxBM;
        const int n_base = bn * kMlxBN;
        const int num_groups = K >> 6; // group_size == 64
        const int nk = K >> 6;         // BK == 64
        const size_t w_stride = (static_cast<size_t>(K) * static_cast<size_t>(Bits)) >> 3;

        const bool a_aligned16 = ((reinterpret_cast<uintptr_t>(A) & 15u) == 0);
        const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(W_packed) & 15u) == 0);
        const bool c_aligned16 = ((reinterpret_cast<uintptr_t>(C) & 15u) == 0);

        esimd_simd<float, 64> acc0(0.0f);
        esimd_simd<float, 64> acc1(0.0f);

        const int a_load_off = tid_m * 256 + (tid & 1) * 128;
        const int b_khalf = tid >> 4;     // 0 (ksteps 0,1) or 1 (ksteps 2,3)
        const int col_grp = tid & 15;     // 0..15 (4 cols each -> 64 cols)
        const int b_ntile = col_grp >> 1; // 0..7
        const int b_half_n = col_grp & 1; // 0 or 1

        const int r0 = m_base + tid * 2;
        const int r1 = r0 + 1;
        const int n_col0 = n_base + col_grp * 4;

        auto stage_tile = [&](int kt, int buf) SYCL_ESIMD_FUNCTION {
            const int a_base = buf * kMlxStageBytes;
            const int b_base = a_base + kMlxABufBytes;
            const int k0 = kt << 6;

            // --- Stage A[64, 64] -> 4 ksteps of [64, 16] bf16 ---
            esimd_simd<uint16_t, 32> a0_lo(0), a0_hi(0), a1_lo(0), a1_hi(0);
            if (r0 < M) {
                const uint16_t* p0 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(r0) * K + k0;
                if (a_aligned16) {
                    a0_lo = esimd::block_load<uint16_t, 32>(p0);
                    a0_hi = esimd::block_load<uint16_t, 32>(p0 + 32);
                } else {
                    for (int i = 0; i < 32; ++i) { a0_lo[i] = p0[i]; a0_hi[i] = p0[i + 32]; }
                }
            }
            if (r1 < M) {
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
            esimd::slm_block_store<uint16_t, 32>(a_base + 0 * kMlxAStepBytes + tid * 64, ak);
            ak.template select<16, 1>(0)  = a0_lo.template select<16, 1>(16);
            ak.template select<16, 1>(16) = a1_lo.template select<16, 1>(16);
            esimd::slm_block_store<uint16_t, 32>(a_base + 1 * kMlxAStepBytes + tid * 64, ak);
            ak.template select<16, 1>(0)  = a0_hi.template select<16, 1>(0);
            ak.template select<16, 1>(16) = a1_hi.template select<16, 1>(0);
            esimd::slm_block_store<uint16_t, 32>(a_base + 2 * kMlxAStepBytes + tid * 64, ak);
            ak.template select<16, 1>(0)  = a0_hi.template select<16, 1>(16);
            ak.template select<16, 1>(16) = a1_hi.template select<16, 1>(16);
            esimd::slm_block_store<uint16_t, 32>(a_base + 3 * kMlxAStepBytes + tid * 64, ak);

            // --- Stage & Dequantize 4 cols x 32 K elements (2 ksteps) -> B VNNI SLM ---
            auto dequant_col32 = [&](int n_global) SYCL_ESIMD_FUNCTION -> esimd_simd<uint32_t, 16> {
                if (n_global >= N) return esimd_simd<uint32_t, 16>(0u);
                const size_t p_idx = static_cast<size_t>(n_global) * num_groups + kt;
                const float sc = load_param_scalar<ParamFmt>(scales, p_idx);
                const float bs = load_param_scalar<ParamFmt>(biases, p_idx);

                esimd_simd<float, 16> fe, fo;
                if constexpr (Bits == 4) {
                    const int byte_off = (k0 >> 1) + (b_khalf << 4);
                    const uint8_t* wptr = W_packed + static_cast<size_t>(n_global) * w_stride + byte_off;
                    esimd_simd<uint8_t, 16> raw;
                    if (w_aligned16) {
                        raw = esimd::block_load<uint8_t, 16>(wptr);
                    } else {
                        for (int i = 0; i < 16; ++i) raw[i] = wptr[i];
                    }
                    // MLX LSB-first: low nibble = even, high nibble = odd
                    fe = esimd::convert<float>(raw & uint8_t(0xFu)) * sc + bs;
                    fo = esimd::convert<float>(raw >> uint8_t(4)) * sc + bs;
                } else if constexpr (Bits == 8) {
                    const int byte_off = k0 + (b_khalf << 5);
                    const uint8_t* wptr = W_packed + static_cast<size_t>(n_global) * w_stride + byte_off;
                    esimd_simd<uint8_t, 32> raw;
                    if (w_aligned16) {
                        raw = esimd::block_load<uint8_t, 32>(wptr);
                    } else {
                        for (int i = 0; i < 32; ++i) raw[i] = wptr[i];
                    }
                    fe = esimd::convert<float>(raw.template select<16, 2>(0).read()) * sc + bs;
                    fo = esimd::convert<float>(raw.template select<16, 2>(1).read()) * sc + bs;
                } else {
                    const size_t w_word_stride = (static_cast<size_t>(K) * Bits) >> 5;
                    const uint32_t* wptr =
                        reinterpret_cast<const uint32_t*>(W_packed) +
                        static_cast<size_t>(n_global) * w_word_stride +
                        static_cast<size_t>(kt * 2 + b_khalf) * Bits;
                    esimd_simd<uint32_t, 32> q;
                    if constexpr (Bits == 2) {
                        q = unpack_mlx2_32(wptr[0], wptr[1]);
                    } else if constexpr (Bits == 3) {
                        q = unpack_mlx3_32(wptr[0], wptr[1], wptr[2]);
                    } else if constexpr (Bits == 5) {
                        q = unpack_mlx5_32(wptr[0], wptr[1], wptr[2], wptr[3], wptr[4]);
                    } else {
                        static_assert(Bits == 6);
                        q = unpack_mlx6_32(wptr[0], wptr[1], wptr[2], wptr[3], wptr[4], wptr[5]);
                    }
                    fe = esimd::convert<float>(q.template select<16, 2>(0).read()) * sc + bs;
                    fo = esimd::convert<float>(q.template select<16, 2>(1).read()) * sc + bs;
                }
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
                const int tile_slm = b_base + (kstep * kMlxBNtiles + b_ntile) * kMlxBOpBytes + b_half_n * 16;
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

            const int a_base = cur * kMlxStageBytes;
            const int b_base = a_base + kMlxABufBytes;
#pragma unroll
            for (int kstep = 0; kstep < kMlxAKsteps; ++kstep) {
                esimd_simd<bf16, 64> a_half =
                    esimd::slm_block_load<bf16, 64>(a_base + kstep * kMlxAStepBytes + a_load_off);
                esimd_simd<bf16, 128> b0 =
                    esimd::slm_block_load<bf16, 128>(
                        b_base + (kstep * kMlxBNtiles + tid_n * 2 + 0) * kMlxBOpBytes);
                esimd_simd<bf16, 128> b1 =
                    esimd::slm_block_load<bf16, 128>(
                        b_base + (kstep * kMlxBNtiles + tid_n * 2 + 1) * kMlxBOpBytes);
                acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b0, a_half);
                acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b1, a_half);
            }
        }

        // --- Boundary-guarded Epilogue writeback ---
        const int row0 = m_base + tid_m * 8;
        const int col0 = n_base + tid_n * 16;
        const bool full_n = (col0 + 16 <= N) && c_aligned16 && ((N & 7) == 0);

#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = row0 + m;
            if (r < M) {
                esimd_simd<float, 16> row16;
                row16.template select<8, 1>(0) = acc0.template select<8, 1>(m * 8);
                row16.template select<8, 1>(8) = acc1.template select<8, 1>(m * 8);
                esimd_simd<bf16, 16> out16 = esimd::convert<bf16>(row16);
                if (full_n) {
                    esimd::block_store<bf16, 16>(C + static_cast<size_t>(r) * N + col0, out16);
                } else {
                    for (int c = 0; c < 16; ++c) {
                        if (col0 + c < N) {
                            C[static_cast<size_t>(r) * N + col0 + c] = out16[c];
                        }
                    }
                }
            }
        }
    }
};

// ============================================================
// 6. Generic SYCL SG16 Fallbacks (Arbitrary group_size, K, rows)
// ============================================================

template <int Bits, int ParamFmt>
struct GemvMlxAffineFallbackKernel {
    const uint8_t* W_packed;
    const void* scales;
    const void* biases;
    const bf16* X;
    bf16* Y;
    int N;
    int K;
    int group_size;
    int rows;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int n = static_cast<int>(it.get_group(0)) * 16 + sg_id;
        if (n >= N) return;

        const int num_groups = K / group_size;
        const size_t p_base = static_cast<size_t>(n) * num_groups;
        const size_t w_stride = (static_cast<size_t>(K) * static_cast<size_t>(Bits)) >> 3;
        const uint8_t* w_row = W_packed + static_cast<size_t>(n) * w_stride;

        for (int r = 0; r < rows; ++r) {
            const bf16* xr = X + static_cast<size_t>(r) * K;
            float acc = 0.0f;
            if constexpr (Bits == 4) {
                const int half_k = K >> 1;
                for (int byte_idx = lane; byte_idx < half_k; byte_idx += 16) {
                    const uint8_t b = w_row[byte_idx];
                    const int k0 = byte_idx << 1;
                    const size_t g0 = p_base + static_cast<size_t>(k0 / group_size);
                    const float s0 = load_param_scalar<ParamFmt>(scales, g0);
                    const float b0 = load_param_scalar<ParamFmt>(biases, g0);
                    const float w0 = sycl::fma(static_cast<float>(b & 0xFu), s0, b0);
                    const float w1 = sycl::fma(static_cast<float>((b >> 4) & 0xFu), s0, b0);
                    acc = sycl::fma(static_cast<float>(xr[k0]), w0, acc);
                    acc = sycl::fma(static_cast<float>(xr[k0 + 1]), w1, acc);
                }
            } else {
                for (int k = lane; k < K; k += 16) {
                    const size_t g0 = p_base + static_cast<size_t>(k / group_size);
                    const float s0 = load_param_scalar<ParamFmt>(scales, g0);
                    const float b0 = load_param_scalar<ParamFmt>(biases, g0);
                    const float w0 = sycl::fma(static_cast<float>(read_mlx_code_scalar<Bits>(w_row, k)), s0, b0);
                    acc = sycl::fma(static_cast<float>(xr[k]), w0, acc);
                }
            }
            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>{});
            if (lane == 0) Y[static_cast<size_t>(r) * N + n] = bf16(sum);
        }
    }
};

template <int Bits, bool ParamBf16>
struct GemvMlxAffineGateUpFallbackKernel {
    const uint8_t* W_packed;
    const void* scales;
    const void* biases;
    const bf16* X;
    bf16* Y;
    int ff_dim;
    int K;
    int group_size;
    int rows;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int row = static_cast<int>(it.get_group(0)) * 16 + sg_id;
        if (row >= ff_dim) return;

        const int num_groups = K / group_size;
        const size_t gp_base = static_cast<size_t>(row) * num_groups;
        const size_t up_base = static_cast<size_t>(ff_dim + row) * num_groups;
        const size_t w_stride = (static_cast<size_t>(K) * static_cast<size_t>(Bits)) >> 3;
        const uint8_t* gw_row = W_packed + static_cast<size_t>(row) * w_stride;
        const uint8_t* uw_row = W_packed + static_cast<size_t>(ff_dim + row) * w_stride;

        for (int r = 0; r < rows; ++r) {
            const bf16* xr = X + static_cast<size_t>(r) * K;
            float g_acc = 0.0f;
            float u_acc = 0.0f;
            if constexpr (Bits == 4) {
                const int half_k = K >> 1;
                for (int byte_idx = lane; byte_idx < half_k; byte_idx += 16) {
                    const uint8_t gb = gw_row[byte_idx];
                    const uint8_t ub = uw_row[byte_idx];
                    const int k0 = byte_idx << 1;
                    const size_t g_off = static_cast<size_t>(k0 / group_size);
                    const float gs = load_param_scalar<ParamBf16>(scales, gp_base + g_off);
                    const float gbi = load_param_scalar<ParamBf16>(biases, gp_base + g_off);
                    const float us = load_param_scalar<ParamBf16>(scales, up_base + g_off);
                    const float ubi = load_param_scalar<ParamBf16>(biases, up_base + g_off);
                    const float x0 = static_cast<float>(xr[k0]);
                    const float x1 = static_cast<float>(xr[k0 + 1]);
                    g_acc = sycl::fma(x0, sycl::fma(static_cast<float>(gb & 0xFu), gs, gbi), g_acc);
                    g_acc = sycl::fma(x1, sycl::fma(static_cast<float>((gb >> 4) & 0xFu), gs, gbi), g_acc);
                    u_acc = sycl::fma(x0, sycl::fma(static_cast<float>(ub & 0xFu), us, ubi), u_acc);
                    u_acc = sycl::fma(x1, sycl::fma(static_cast<float>((ub >> 4) & 0xFu), us, ubi), u_acc);
                }
            } else {
                for (int k = lane; k < K; k += 16) {
                    const size_t g_off = static_cast<size_t>(k / group_size);
                    const float gs = load_param_scalar<ParamBf16>(scales, gp_base + g_off);
                    const float gbi = load_param_scalar<ParamBf16>(biases, gp_base + g_off);
                    const float us = load_param_scalar<ParamBf16>(scales, up_base + g_off);
                    const float ubi = load_param_scalar<ParamBf16>(biases, up_base + g_off);
                    const float x0 = static_cast<float>(xr[k]);
                    g_acc = sycl::fma(x0, sycl::fma(static_cast<float>(read_mlx_code_scalar<Bits>(gw_row, k)), gs, gbi), g_acc);
                    u_acc = sycl::fma(x0, sycl::fma(static_cast<float>(read_mlx_code_scalar<Bits>(uw_row, k)), us, ubi), u_acc);
                }
            }
            const float gsum = sycl::reduce_over_group(sg, g_acc, sycl::plus<float>{});
            const float usum = sycl::reduce_over_group(sg, u_acc, sycl::plus<float>{});
            if (lane == 0) {
                const float sig = 1.0f / (1.0f + sycl::exp(-gsum));
                Y[static_cast<size_t>(r) * ff_dim + row] = bf16((gsum * sig) * usum);
            }
        }
    }
};

// ============================================================
// 7. Dispatch & Eligibility Helpers (Eager + Native L0)
// ============================================================

inline bool esimd_mlx_gemv_eligible(const TensorView& W_packed,
                                    const TensorView& scales,
                                    const TensorView& biases,
                                    const TensorView& x,
                                    int bits, int group_size, int N, int K, int rows) {
    const bool row_ok = (rows >= 1 && rows <= 4) || rows == 7 || rows == 8;
    const bool gs_ok = (group_size == 64) || (bits == 4 && group_size == 256);
    if (!gs_ok || N <= 0 || K <= 0 || (K & 255) != 0 || !row_ok) {
        return false;
    }
    const size_t row_bytes = mlx_row_bytes(K, bits);
    const size_t row_align_mask = (bits == 3 || bits == 5) ? 31u : 63u;
    if ((row_bytes & row_align_mask) != 0) return false;
    const uintptr_t p_mask = (group_size == 256)
        ? ((scales.dtype == DType::BF16) ? 1u : 3u)
        : 7u;
    return ((reinterpret_cast<uintptr_t>(W_packed.data) & 63u) == 0) &&
           ((reinterpret_cast<uintptr_t>(x.data) & 63u) == 0) &&
           ((reinterpret_cast<uintptr_t>(scales.data) & p_mask) == 0) &&
           ((reinterpret_cast<uintptr_t>(biases.data) & p_mask) == 0);
}

inline bool esimd_mlx_gemm_eligible(int group_size, int M, int N, int K) {
    return group_size == 64 && M > 0 && N > 0 && K > 0 && (K & 63) == 0;
}

inline bool esimd_mlx_smallm16_eligible(const TensorView& A, const TensorView& W_packed,
                                        int bits, int group_size, int M, int N, int K) {
    if (M < 5 || M > 16 || N <= 0 || K <= 0) {
        return false;
    }
    const uintptr_t a_addr = reinterpret_cast<uintptr_t>(A.data);
    const uintptr_t w_addr = reinterpret_cast<uintptr_t>(W_packed.data);
    if (group_size == 256) {
        return bits == 4 && (K & 255) == 0 && ((a_addr & 63u) == 0) && ((w_addr & 63u) == 0);
    }
    if (group_size != 64 || (K & 63) != 0) {
        return false;
    }
    const uintptr_t w_align_mask =
        (bits == 8) ? 63u : (bits == 4) ? 31u : (bits == 2 || bits == 6) ? 15u : 7u;
    return ((a_addr & 63u) == 0) && ((w_addr & w_align_mask) == 0);
}

template <int Bits, int ParamFmt>
void launch_esimd_mlx_smallm16_eager(sycl::queue& q, const bf16* ap, const uint8_t* wp,
                                     const void* sp, const void* bp, bf16* cp,
                                     int M, int N, int K) {
    constexpr int kColsPerWG = 32 * 8;
    const size_t wgs = static_cast<size_t>((N + kColsPerWG - 1) / kColsPerWG);
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
        EsimdMlxSmallM16DpasKernel<Bits, ParamFmt>{ap, wp, sp, bp, cp, M, N, K});
}

template <int Bits, int ParamFmt, int KSplit>
void launch_esimd_mlx_16x64_ks_eager(sycl::queue& q, const bf16* ap, const uint8_t* wp,
                                     const void* sp, const void* bp, bf16* cp,
                                     int M, int N, int K) {
    const size_t wgs = static_cast<size_t>((N + 63) / 64);
    constexpr int wg = 16 * KSplit;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * wg), sycl::range<1>(wg)),
        EsimdMlxGemm16x64KSplitDpaswKernel<Bits, ParamFmt, KSplit>{ap, wp, sp, bp, cp, M, N, K});
}

template <int Bits, int ParamFmt, int KSplit>
std::string launch_esimd_mlx_16x64_ks_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                         const bf16* ap, const uint8_t* wp,
                                         const void* sp, const void* bp, bf16* cp,
                                         int M, int N, int K) {
    const std::string key = "esimd_mlx" + std::to_string(Bits) + "_gemm16x64_k" +
                            std::to_string(KSplit) + mlx_param_suffix(ParamFmt);
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<EsimdMlxGemm16x64KSplitDpaswKernel<Bits, ParamFmt, KSplit>>(ctx, key, 8)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "mlx_16x64 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "mlx_16x64 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "mlx_16x64 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "mlx_16x64 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "mlx_16x64 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(M), &M), "mlx_16x64 arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(N), &N), "mlx_16x64 arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "mlx_16x64 arg7");
    const uint32_t wgs = static_cast<uint32_t>((N + 63) / 64);
    ze_check(zeKernelSetGroupSize(zk, static_cast<uint32_t>(16 * KSplit), 1, 1), "setGroupSize(mlx_16x64)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(mlx_16x64)");
    return key;
}

template <bool ParamBf16, int KSplit, int GroupSize = 64>
void launch_esimd_mlx4_16x128_burst_eager(sycl::queue& q, const bf16* ap, const uint8_t* wp,
                                          const void* sp, const void* bp, bf16* cp,
                                          int M, int N, int K) {
    const size_t wgs = static_cast<size_t>((N + 127) / 128);
    constexpr int wg = 16 * KSplit;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * wg), sycl::range<1>(wg)),
        EsimdMlx4Gemm16x128BurstKernel<ParamBf16, KSplit, GroupSize>{ap, wp, sp, bp, cp, M, N, K});
}

template <bool ParamBf16, int KSplit, int GroupSize = 64>
std::string launch_esimd_mlx4_16x128_burst_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                              const bf16* ap, const uint8_t* wp,
                                              const void* sp, const void* bp, bf16* cp,
                                              int M, int N, int K) {
    const std::string key = "esimd_mlx4_gemm16x128_b_k" + std::to_string(KSplit) +
                            (GroupSize == 256 ? "_g256" : "") +
                            (ParamBf16 ? "_bf16" : "_f32");
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<EsimdMlx4Gemm16x128BurstKernel<ParamBf16, KSplit, GroupSize>>(ctx, key, 8)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "mlx_16x128b arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "mlx_16x128b arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "mlx_16x128b arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "mlx_16x128b arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "mlx_16x128b arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(M), &M), "mlx_16x128b arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(N), &N), "mlx_16x128b arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "mlx_16x128b arg7");
    const uint32_t wgs = static_cast<uint32_t>((N + 127) / 128);
    ze_check(zeKernelSetGroupSize(zk, static_cast<uint32_t>(16 * KSplit), 1, 1), "setGroupSize(mlx_16x128b)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(mlx_16x128b)");
    return key;
}

template <bool ParamBf16>
void dispatch_esimd_mlx4_g256_smallm16_eager(sycl::queue& q, const bf16* ap, const uint8_t* wp,
                                             const void* sp, const void* bp, bf16* cp,
                                             int M, int N, int K) {
    const int nk2 = K >> 7;
    if (N >= 16384 && nk2 >= 1) {
        launch_esimd_mlx4_16x128_burst_eager<ParamBf16, 1, 256>(q, ap, wp, sp, bp, cp, M, N, K);
    } else if (N >= 1024 && N <= 4096 && nk2 >= 4 && (nk2 % 4) == 0) {
        launch_esimd_mlx4_16x128_burst_eager<ParamBf16, 4, 256>(q, ap, wp, sp, bp, cp, M, N, K);
    } else if (N >= 4096 && nk2 >= 2 && (nk2 % 2) == 0) {
        launch_esimd_mlx4_16x128_burst_eager<ParamBf16, 2, 256>(q, ap, wp, sp, bp, cp, M, N, K);
    } else if (nk2 >= 2 && (nk2 % 2) == 0) {
        launch_esimd_mlx4_16x128_burst_eager<ParamBf16, 2, 256>(q, ap, wp, sp, bp, cp, M, N, K);
    } else {
        launch_esimd_mlx4_16x128_burst_eager<ParamBf16, 1, 256>(q, ap, wp, sp, bp, cp, M, N, K);
    }
}

template <bool ParamBf16>
std::string dispatch_esimd_mlx4_g256_smallm16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                                 const bf16* ap, const uint8_t* wp,
                                                 const void* sp, const void* bp, bf16* cp,
                                                 int M, int N, int K) {
    const int nk2 = K >> 7;
    if (N >= 16384 && nk2 >= 1) {
        return launch_esimd_mlx4_16x128_burst_l0<ParamBf16, 1, 256>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
    }
    if (N >= 1024 && N <= 4096 && nk2 >= 4 && (nk2 % 4) == 0) {
        return launch_esimd_mlx4_16x128_burst_l0<ParamBf16, 4, 256>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
    }
    if (N >= 4096 && nk2 >= 2 && (nk2 % 2) == 0) {
        return launch_esimd_mlx4_16x128_burst_l0<ParamBf16, 2, 256>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
    }
    if (nk2 >= 2 && (nk2 % 2) == 0) {
        return launch_esimd_mlx4_16x128_burst_l0<ParamBf16, 2, 256>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
    }
    return launch_esimd_mlx4_16x128_burst_l0<ParamBf16, 1, 256>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
}

template <int Bits, int ParamFmt>
void dispatch_esimd_mlx_smallm16_eager(sycl::queue& q, const bf16* ap, const uint8_t* wp,
                                       const void* sp, const void* bp, bf16* cp,
                                       int M, int N, int K) {
    const int nk = K >> 6;
    if constexpr (Bits == 4 && ParamFmt != 2) {
        const int nk2 = nk >> 1;
        if ((nk & 1) == 0 && (reinterpret_cast<uintptr_t>(wp) & 63u) == 0 &&
            (reinterpret_cast<uintptr_t>(ap) & 63u) == 0) {
            if (N >= 16384 && nk2 >= 1) {
                launch_esimd_mlx4_16x128_burst_eager<ParamFmt == 1, 1>(q, ap, wp, sp, bp, cp, M, N, K);
                return;
            }
            if (N >= 1024 && N <= 4096 && nk2 >= 4 && (nk2 % 4) == 0) {
                launch_esimd_mlx4_16x128_burst_eager<ParamFmt == 1, 4>(q, ap, wp, sp, bp, cp, M, N, K);
                return;
            }
            if (N >= 4096 && nk2 >= 2 && (nk2 % 2) == 0) {
                launch_esimd_mlx4_16x128_burst_eager<ParamFmt == 1, 2>(q, ap, wp, sp, bp, cp, M, N, K);
                return;
            }
        }
    }
    if (N <= 512 && nk >= 8) {
        launch_esimd_mlx_16x64_ks_eager<Bits, ParamFmt, 8>(q, ap, wp, sp, bp, cp, M, N, K);
    } else if (N <= 2048 && nk >= 4) {
        launch_esimd_mlx_16x64_ks_eager<Bits, ParamFmt, 4>(q, ap, wp, sp, bp, cp, M, N, K);
    } else if (N <= 8704 && nk >= 2) {
        launch_esimd_mlx_16x64_ks_eager<Bits, ParamFmt, 2>(q, ap, wp, sp, bp, cp, M, N, K);
    } else if (N >= 4096) {
        const size_t wgs = static_cast<size_t>((N + 127) / 128);
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
            EsimdMlxGemm16x128DpaswKernel<Bits, ParamFmt>{ap, wp, sp, bp, cp, M, N, K});
    } else {
        launch_esimd_mlx_smallm16_eager<Bits, ParamFmt>(q, ap, wp, sp, bp, cp, M, N, K);
    }
}

template <int Bits, int ParamFmt>
std::string launch_esimd_mlx_smallm16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                         const bf16* ap, const uint8_t* wp,
                                         const void* sp, const void* bp, bf16* cp,
                                         int M, int N, int K) {
    const std::string key = "esimd_mlx" + std::to_string(Bits) + "_sm16_n8k1" +
                            mlx_param_suffix(ParamFmt);
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<EsimdMlxSmallM16DpasKernel<Bits, ParamFmt>>(ctx, key, 8)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "mlx_sm16 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "mlx_sm16 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "mlx_sm16 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "mlx_sm16 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "mlx_sm16 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(M), &M), "mlx_sm16 arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(N), &N), "mlx_sm16 arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "mlx_sm16 arg7");
    constexpr int kColsPerWG = 32 * 8;
    const uint32_t wgs = static_cast<uint32_t>((N + kColsPerWG - 1) / kColsPerWG);
    ze_check(zeKernelSetGroupSize(zk, 32, 1, 1), "setGroupSize(mlx_sm16)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(mlx_sm16)");
    return key;
}

template <int Bits, int ParamFmt>
std::string dispatch_esimd_mlx_smallm16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                           const bf16* ap, const uint8_t* wp,
                                           const void* sp, const void* bp, bf16* cp,
                                           int M, int N, int K) {
    const int nk = K >> 6;
    if constexpr (Bits == 4 && ParamFmt != 2) {
        const int nk2 = nk >> 1;
        if ((nk & 1) == 0 && (reinterpret_cast<uintptr_t>(wp) & 63u) == 0 &&
            (reinterpret_cast<uintptr_t>(ap) & 63u) == 0) {
            if (N >= 16384 && nk2 >= 1) {
                return launch_esimd_mlx4_16x128_burst_l0<ParamFmt == 1, 1>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
            }
            if (N >= 1024 && N <= 4096 && nk2 >= 4 && (nk2 % 4) == 0) {
                return launch_esimd_mlx4_16x128_burst_l0<ParamFmt == 1, 4>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
            }
            if (N >= 4096 && nk2 >= 2 && (nk2 % 2) == 0) {
                return launch_esimd_mlx4_16x128_burst_l0<ParamFmt == 1, 2>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
            }
        }
    }
    if (N <= 512 && nk >= 8) {
        return launch_esimd_mlx_16x64_ks_l0<Bits, ParamFmt, 8>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
    }
    if (N <= 2048 && nk >= 4) {
        return launch_esimd_mlx_16x64_ks_l0<Bits, ParamFmt, 4>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
    }
    if (N <= 8704 && nk >= 2) {
        return launch_esimd_mlx_16x64_ks_l0<Bits, ParamFmt, 2>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
    }
    if (N >= 4096) {
        const std::string key = "esimd_mlx" + std::to_string(Bits) + "_gemm16x128" +
                                mlx_param_suffix(ParamFmt);
        ze_kernel_handle_t zk =
            ctx.kernel_registry()
                .get_or_load<EsimdMlxGemm16x128DpaswKernel<Bits, ParamFmt>>(ctx, key, 8)
                .ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "mlx_16x128 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "mlx_16x128 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "mlx_16x128 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "mlx_16x128 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "mlx_16x128 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(M), &M), "mlx_16x128 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(N), &N), "mlx_16x128 arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "mlx_16x128 arg7");
        const uint32_t wgs = static_cast<uint32_t>((N + 127) / 128);
        ze_check(zeKernelSetGroupSize(zk, 32, 1, 1), "setGroupSize(mlx_16x128)");
        ze_group_count_t d{wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(mlx_16x128)");
        return key;
    }
    return launch_esimd_mlx_smallm16_l0<Bits, ParamFmt>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
}

template <int Bits, bool ParamBf16>
void launch_esimd_mlx_smallm16_gu_eager(sycl::queue& q, const bf16* ap, const uint8_t* wp,
                                        const void* sp, const void* bp, bf16* cp,
                                        int M, int ff_dim, int K) {
    if constexpr (Bits == 4) {
        if (ff_dim >= 4096 && ((K & 127) == 0) &&
            (reinterpret_cast<uintptr_t>(wp) & 63u) == 0 &&
            (reinterpret_cast<uintptr_t>(ap) & 63u) == 0) {
            const size_t wgs = static_cast<size_t>((ff_dim + 63) / 64);
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs * 16), sycl::range<1>(16)),
                EsimdMlx4Gemm16x128BurstGuKernel<ParamBf16>{ap, wp, sp, bp, cp, M, ff_dim, K});
            return;
        }
    }
    if (ff_dim >= 4096) {
        const size_t wgs = static_cast<size_t>((ff_dim + 127) / 128);
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
            EsimdMlxGemm16x128GateUpSwigluDpaswKernel<Bits, ParamBf16>{ap, wp, sp, bp, cp, M, ff_dim, K});
        return;
    }
    const size_t wgs = static_cast<size_t>((ff_dim + 255) / 256);
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
        EsimdMlxSmallM16GateUpSwigluKernel<Bits, ParamBf16>{ap, wp, sp, bp, cp, M, ff_dim, K});
}

template <int Bits, bool ParamBf16>
std::string launch_esimd_mlx_smallm16_gu_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                            const bf16* ap, const uint8_t* wp,
                                            const void* sp, const void* bp, bf16* cp,
                                            int M, int ff_dim, int K) {
    if constexpr (Bits == 4) {
        if (ff_dim >= 4096 && ((K & 127) == 0) &&
            (reinterpret_cast<uintptr_t>(wp) & 63u) == 0 &&
            (reinterpret_cast<uintptr_t>(ap) & 63u) == 0) {
            const std::string key = std::string("esimd_mlx4_gemm16x128_b_gu") +
                                    (ParamBf16 ? "_bf16" : "_f32");
            ze_kernel_handle_t zk =
                ctx.kernel_registry()
                    .get_or_load<EsimdMlx4Gemm16x128BurstGuKernel<ParamBf16>>(ctx, key, 8)
                    .ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "mlx_16x128b_gu arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "mlx_16x128b_gu arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "mlx_16x128b_gu arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "mlx_16x128b_gu arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "mlx_16x128b_gu arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(M), &M), "mlx_16x128b_gu arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(ff_dim), &ff_dim), "mlx_16x128b_gu arg6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "mlx_16x128b_gu arg7");
            const uint32_t wgs = static_cast<uint32_t>((ff_dim + 63) / 64);
            ze_check(zeKernelSetGroupSize(zk, 16, 1, 1), "setGroupSize(mlx_16x128b_gu)");
            ze_group_count_t d{wgs, 1, 1};
            ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                     "append(mlx_16x128b_gu)");
            return key;
        }
    }
    if (ff_dim >= 4096) {
        const std::string key = "esimd_mlx" + std::to_string(Bits) + "_gemm16x128_gu" +
                                (ParamBf16 ? "_bf16" : "_f32");
        ze_kernel_handle_t zk =
            ctx.kernel_registry()
                .get_or_load<EsimdMlxGemm16x128GateUpSwigluDpaswKernel<Bits, ParamBf16>>(ctx, key, 8)
                .ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "mlx_16x128_gu arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "mlx_16x128_gu arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "mlx_16x128_gu arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "mlx_16x128_gu arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "mlx_16x128_gu arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(M), &M), "mlx_16x128_gu arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(ff_dim), &ff_dim), "mlx_16x128_gu arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "mlx_16x128_gu arg7");
        const uint32_t wgs = static_cast<uint32_t>((ff_dim + 127) / 128);
        ze_check(zeKernelSetGroupSize(zk, 32, 1, 1), "setGroupSize(mlx_16x128_gu)");
        ze_group_count_t d{wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(mlx_16x128_gu)");
        return key;
    }
    const std::string key = "esimd_mlx" + std::to_string(Bits) + "_sm16_gu" +
                            (ParamBf16 ? "_bf16" : "_f32");
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<EsimdMlxSmallM16GateUpSwigluKernel<Bits, ParamBf16>>(ctx, key, 8)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "mlx_sm16_gu arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "mlx_sm16_gu arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "mlx_sm16_gu arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "mlx_sm16_gu arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "mlx_sm16_gu arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(M), &M), "mlx_sm16_gu arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(ff_dim), &ff_dim), "mlx_sm16_gu arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "mlx_sm16_gu arg7");
    const uint32_t wgs = static_cast<uint32_t>((ff_dim + 255) / 256);
    ze_check(zeKernelSetGroupSize(zk, 32, 1, 1), "setGroupSize(mlx_sm16_gu)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(mlx_sm16_gu)");
    return key;
}

template <bool ParamBf16>
void launch_esimd_mlx4_g256_smallm16_gu_eager(sycl::queue& q, const bf16* ap, const uint8_t* wp,
                                              const void* sp, const void* bp, bf16* cp,
                                              int M, int ff_dim, int K) {
    const size_t wgs = static_cast<size_t>((ff_dim + 63) / 64);
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * 16), sycl::range<1>(16)),
        EsimdMlx4Gemm16x128BurstGuKernel<ParamBf16, 256>{ap, wp, sp, bp, cp, M, ff_dim, K});
}

template <bool ParamBf16>
std::string launch_esimd_mlx4_g256_smallm16_gu_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                                  const bf16* ap, const uint8_t* wp,
                                                  const void* sp, const void* bp, bf16* cp,
                                                  int M, int ff_dim, int K) {
    const std::string key = std::string("esimd_mlx4_gemm16x128_b_gu_g256") +
                            (ParamBf16 ? "_bf16" : "_f32");
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<EsimdMlx4Gemm16x128BurstGuKernel<ParamBf16, 256>>(ctx, key, 8)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "mlx_16x128b_gu256 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "mlx_16x128b_gu256 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "mlx_16x128b_gu256 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "mlx_16x128b_gu256 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "mlx_16x128b_gu256 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(M), &M), "mlx_16x128b_gu256 arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(ff_dim), &ff_dim), "mlx_16x128b_gu256 arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "mlx_16x128b_gu256 arg7");
    const uint32_t wgs = static_cast<uint32_t>((ff_dim + 63) / 64);
    ze_check(zeKernelSetGroupSize(zk, 16, 1, 1), "setGroupSize(mlx_16x128b_gu256)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(mlx_16x128b_gu256)");
    return key;
}

inline bool esimd_mlx_gemm_128x128_eligible(const TensorView& A, const TensorView& W_packed,
                                            int bits, int group_size, int M, int N, int K) {
    const bool gs_ok = (group_size == 64 && (K & 63) == 0) ||
                       (bits == 4 && group_size == 256 && (K & 255) == 0);
    if (!gs_ok || M < 64 || N < 64 || K <= 0) {
        return false;
    }
    // Avoid severe under-occupancy (< 16 WGs, e.g. M=512, N=256 -> 8 WGs) when 64x64 fills the GPU.
    const int grid_m = (M + 127) / 128;
    const int grid_n = (N + 127) / 128;
    if (grid_m * grid_n < 16) {
        return false;
    }
    const uintptr_t a_addr = reinterpret_cast<uintptr_t>(A.data);
    const uintptr_t w_addr = reinterpret_cast<uintptr_t>(W_packed.data);
    const uintptr_t w_align_mask =
        (bits == 8) ? 63u : (bits == 4) ? 31u : (bits == 2 || bits == 6) ? 15u : 7u;
    return ((a_addr & 63u) == 0) && ((w_addr & w_align_mask) == 0);
}

template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ParamBf16, int GroupSize = 64>
void launch_esimd_mlx4_gemv_eager(sycl::queue& q, const uint8_t* wp, const void* sp,
                                  const void* bp, const bf16* xp, bf16* yp, int N, int K) {
    constexpr int kWg = RowsPerWG * KSplit;
    const size_t wgs = static_cast<size_t>((N + RowsPerWG - 1) / RowsPerWG);
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg)),
        EsimdMlx4GemvKernel<RowsPerWG, KSplit, BlockBytes, StaticRows, ParamBf16, GroupSize>{
            wp, sp, bp, xp, yp, N, K});
}

template <int StaticRows, bool ParamBf16, int GroupSize = 64>
void dispatch_esimd_mlx4_gemv_eager(sycl::queue& q, const uint8_t* wp, const void* sp,
                                    const void* bp, const bf16* xp, bf16* yp, int N, int K) {
    if constexpr (StaticRows == 1) {
        if ((K & 511) == 0) {
            const int total_blks = K >> 9;
            if (N >= 12288 && K >= 4096 && total_blks >= 4) {
                launch_esimd_mlx4_gemv_eager<16, 4, 256, 1, ParamBf16, GroupSize>(q, wp, sp, bp, xp, yp, N, K);
            } else if (N <= 8192 && K >= 4096 && total_blks >= 4) {
                launch_esimd_mlx4_gemv_eager<8, 4, 256, 1, ParamBf16, GroupSize>(q, wp, sp, bp, xp, yp, N, K);
            } else if (K >= 4096 && total_blks >= 2) {
                launch_esimd_mlx4_gemv_eager<32, 2, 256, 1, ParamBf16, GroupSize>(q, wp, sp, bp, xp, yp, N, K);
            } else if (N <= 4096 && K == 512) {
                launch_esimd_mlx4_gemv_eager<32, 2, 128, 1, ParamBf16, GroupSize>(q, wp, sp, bp, xp, yp, N, K);
            } else {
                launch_esimd_mlx4_gemv_eager<64, 1, 256, 1, ParamBf16, GroupSize>(q, wp, sp, bp, xp, yp, N, K);
            }
        } else {
            const int total_blks = K >> 8;
            if (K >= 4096 && total_blks >= 2) {
                launch_esimd_mlx4_gemv_eager<32, 2, 128, 1, ParamBf16, GroupSize>(q, wp, sp, bp, xp, yp, N, K);
            } else {
                launch_esimd_mlx4_gemv_eager<64, 1, 128, 1, ParamBf16, GroupSize>(q, wp, sp, bp, xp, yp, N, K);
            }
        }
    } else if constexpr (StaticRows == 2) {
        if ((K & 511) == 0) {
            const int total_blks = K >> 9;
            if (K >= 4096 && total_blks >= 2) {
                launch_esimd_mlx4_gemv_eager<32, 2, 256, 2, ParamBf16, GroupSize>(q, wp, sp, bp, xp, yp, N, K);
            } else {
                launch_esimd_mlx4_gemv_eager<64, 1, 256, 2, ParamBf16, GroupSize>(q, wp, sp, bp, xp, yp, N, K);
            }
        } else {
            launch_esimd_mlx4_gemv_eager<64, 1, 128, 2, ParamBf16, GroupSize>(q, wp, sp, bp, xp, yp, N, K);
        }
    } else if constexpr (StaticRows >= 7) {
        if (N <= 2048 && K >= 4096 && (K >> 8) >= 2) {
            launch_esimd_mlx4_gemv_eager<32, 2, 128, StaticRows, ParamBf16, GroupSize>(q, wp, sp, bp, xp, yp, N, K);
        } else {
            launch_esimd_mlx4_gemv_eager<64, 1, 128, StaticRows, ParamBf16, GroupSize>(q, wp, sp, bp, xp, yp, N, K);
        }
    } else {
        launch_esimd_mlx4_gemv_eager<64, 1, 128, StaticRows, ParamBf16, GroupSize>(q, wp, sp, bp, xp, yp, N, K);
    }
}

template <int RowsPerWG, int KSplit, int StaticRows, int ParamFmt>
void launch_esimd_mlx8_gemv_eager(sycl::queue& q, const uint8_t* wp, const void* sp,
                                  const void* bp, const bf16* xp, bf16* yp, int N, int K) {
    constexpr int kWg = RowsPerWG * KSplit;
    const size_t wgs = static_cast<size_t>((N + RowsPerWG - 1) / RowsPerWG);
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg)),
        EsimdMlx8GemvKernel<RowsPerWG, KSplit, StaticRows, ParamFmt>{
            wp, sp, bp, xp, yp, N, K});
}

template <int StaticRows, int ParamFmt>
void dispatch_esimd_mlx8_gemv_eager(sycl::queue& q, const uint8_t* wp, const void* sp,
                                    const void* bp, const bf16* xp, bf16* yp, int N, int K) {
    const int total_blks = K >> 8;
    if constexpr (StaticRows == 1) {
        if (N <= 4096 && total_blks >= 4) {
            launch_esimd_mlx8_gemv_eager<16, 4, 1, ParamFmt>(q, wp, sp, bp, xp, yp, N, K);
        } else if (K >= 2048 && total_blks >= 2) {
            launch_esimd_mlx8_gemv_eager<32, 2, 1, ParamFmt>(q, wp, sp, bp, xp, yp, N, K);
        } else {
            launch_esimd_mlx8_gemv_eager<64, 1, 1, ParamFmt>(q, wp, sp, bp, xp, yp, N, K);
        }
    } else if constexpr (StaticRows >= 7) {
        if (N <= 2048 && K >= 4096 && total_blks >= 2) {
            launch_esimd_mlx8_gemv_eager<32, 2, StaticRows, ParamFmt>(q, wp, sp, bp, xp, yp, N, K);
        } else {
            launch_esimd_mlx8_gemv_eager<64, 1, StaticRows, ParamFmt>(q, wp, sp, bp, xp, yp, N, K);
        }
    } else {
        if (K >= 4096 && total_blks >= 2) {
            launch_esimd_mlx8_gemv_eager<32, 2, StaticRows, ParamFmt>(q, wp, sp, bp, xp, yp, N, K);
        } else {
            launch_esimd_mlx8_gemv_eager<64, 1, StaticRows, ParamFmt>(q, wp, sp, bp, xp, yp, N, K);
        }
    }
}

template <int StaticRows, bool ParamBf16, int GroupSize = 64>
void dispatch_esimd_mlx4_gate_up_eager(sycl::queue& q, const uint8_t* wp, const void* sp,
                                       const void* bp, const bf16* xp, bf16* yp, int ff_dim, int K) {
    if constexpr (StaticRows >= 7) {
        const size_t wgs = static_cast<size_t>((ff_dim + 63) / 64);
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(wgs * 64), sycl::range<1>(64)),
            EsimdMlx4GateUpSwigluKernel<64, 1, StaticRows, ParamBf16, GroupSize>{wp, sp, bp, xp, yp, ff_dim, K});
    } else {
        const int total_blks = K >> 8;
        if (ff_dim <= 1024 && total_blks >= 4) {
            const size_t wgs = static_cast<size_t>((ff_dim + 7) / 8);
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
                EsimdMlx4GateUpSwigluKernel<8, 4, StaticRows, ParamBf16, GroupSize>{wp, sp, bp, xp, yp, ff_dim, K});
        } else {
            const size_t wgs = static_cast<size_t>((ff_dim + 63) / 64);
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs * 64), sycl::range<1>(64)),
                EsimdMlx4GateUpSwigluKernel<64, 1, StaticRows, ParamBf16, GroupSize>{wp, sp, bp, xp, yp, ff_dim, K});
        }
    }
}

template <int StaticRows, bool ParamBf16>
void dispatch_esimd_mlx8_gate_up_eager(sycl::queue& q, const uint8_t* wp, const void* sp,
                                       const void* bp, const bf16* xp, bf16* yp, int ff_dim, int K) {
    if constexpr (StaticRows >= 7) {
        const size_t wgs = static_cast<size_t>((ff_dim + 63) / 64);
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(wgs * 64), sycl::range<1>(64)),
            EsimdMlx8GateUpSwigluKernel<64, 1, StaticRows, ParamBf16>{wp, sp, bp, xp, yp, ff_dim, K});
    } else {
        const int total_blks = K >> 8;
        if (ff_dim <= 1024 && total_blks >= 4) {
            const size_t wgs = static_cast<size_t>((ff_dim + 7) / 8);
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
                EsimdMlx8GateUpSwigluKernel<8, 4, StaticRows, ParamBf16>{wp, sp, bp, xp, yp, ff_dim, K});
        } else if (K >= 2048 && total_blks >= 2 && StaticRows == 1) {
            const size_t wgs = static_cast<size_t>((ff_dim + 31) / 32);
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs * 64), sycl::range<1>(64)),
                EsimdMlx8GateUpSwigluKernel<32, 2, StaticRows, ParamBf16>{wp, sp, bp, xp, yp, ff_dim, K});
        } else {
            const size_t wgs = static_cast<size_t>((ff_dim + 63) / 64);
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs * 64), sycl::range<1>(64)),
                EsimdMlx8GateUpSwigluKernel<64, 1, StaticRows, ParamBf16>{wp, sp, bp, xp, yp, ff_dim, K});
        }
    }
}

template <int Bits, int RowsPerWG, int KSplit, int StaticRows, bool ParamBf16>
void launch_esimd_mlx_bit_gemv_eager(sycl::queue& q, const uint8_t* wp, const void* sp,
                                     const void* bp, const bf16* xp, bf16* yp, int N, int K) {
    constexpr int kWg = RowsPerWG * KSplit;
    const size_t wgs = static_cast<size_t>((N + RowsPerWG - 1) / RowsPerWG);
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg)),
        EsimdMlxBitGemvKernel<Bits, RowsPerWG, KSplit, StaticRows, ParamBf16>{
            wp, sp, bp, xp, yp, N, K});
}

template <int Bits, int StaticRows, bool ParamBf16>
void dispatch_esimd_mlx_bit_gemv_eager(sycl::queue& q, const uint8_t* wp, const void* sp,
                                       const void* bp, const bf16* xp, bf16* yp, int N, int K) {
    const int total_blks = K >> 8;
    if constexpr (StaticRows == 1) {
        if (N <= 4096 && total_blks >= 4) {
            launch_esimd_mlx_bit_gemv_eager<Bits, 16, 4, 1, ParamBf16>(q, wp, sp, bp, xp, yp, N, K);
        } else if (K >= 2048 && total_blks >= 2) {
            launch_esimd_mlx_bit_gemv_eager<Bits, 32, 2, 1, ParamBf16>(q, wp, sp, bp, xp, yp, N, K);
        } else {
            launch_esimd_mlx_bit_gemv_eager<Bits, 64, 1, 1, ParamBf16>(q, wp, sp, bp, xp, yp, N, K);
        }
    } else if constexpr (StaticRows >= 7) {
        if (N <= 2048 && K >= 4096 && total_blks >= 2) {
            launch_esimd_mlx_bit_gemv_eager<Bits, 32, 2, StaticRows, ParamBf16>(q, wp, sp, bp, xp, yp, N, K);
        } else {
            launch_esimd_mlx_bit_gemv_eager<Bits, 64, 1, StaticRows, ParamBf16>(q, wp, sp, bp, xp, yp, N, K);
        }
    } else {
        if (K >= 4096 && total_blks >= 2) {
            launch_esimd_mlx_bit_gemv_eager<Bits, 32, 2, StaticRows, ParamBf16>(q, wp, sp, bp, xp, yp, N, K);
        } else {
            launch_esimd_mlx_bit_gemv_eager<Bits, 64, 1, StaticRows, ParamBf16>(q, wp, sp, bp, xp, yp, N, K);
        }
    }
}

template <int Bits, int StaticRows, bool ParamBf16>
void dispatch_esimd_mlx_bit_gate_up_eager(sycl::queue& q, const uint8_t* wp, const void* sp,
                                          const void* bp, const bf16* xp, bf16* yp, int ff_dim, int K) {
    if constexpr (StaticRows >= 7) {
        const size_t wgs = static_cast<size_t>((ff_dim + 63) / 64);
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(wgs * 64), sycl::range<1>(64)),
            EsimdMlxBitGateUpSwigluKernel<Bits, 64, 1, StaticRows, ParamBf16>{wp, sp, bp, xp, yp, ff_dim, K});
    } else {
        const int total_blks = K >> 8;
        if (ff_dim <= 1024 && total_blks >= 4) {
            const size_t wgs = static_cast<size_t>((ff_dim + 7) / 8);
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
                EsimdMlxBitGateUpSwigluKernel<Bits, 8, 4, StaticRows, ParamBf16>{wp, sp, bp, xp, yp, ff_dim, K});
        } else if (K >= 2048 && total_blks >= 2 && StaticRows == 1) {
            const size_t wgs = static_cast<size_t>((ff_dim + 31) / 32);
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs * 64), sycl::range<1>(64)),
                EsimdMlxBitGateUpSwigluKernel<Bits, 32, 2, StaticRows, ParamBf16>{wp, sp, bp, xp, yp, ff_dim, K});
        } else {
            const size_t wgs = static_cast<size_t>((ff_dim + 63) / 64);
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs * 64), sycl::range<1>(64)),
                EsimdMlxBitGateUpSwigluKernel<Bits, 64, 1, StaticRows, ParamBf16>{wp, sp, bp, xp, yp, ff_dim, K});
        }
    }
}

// --- Native L0 Appenders ---

template <typename KernelT, int RowsPerWG, int KSplit>
std::string append_esimd_mlx_7arg_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const std::string& key,
                                     const uint8_t* wp, const void* sp, const void* bp,
                                     const bf16* xp, bf16* yp, int N, int K) {
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<KernelT>(ctx, key, 7).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(wp), &wp), "esimd_mlx arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(sp), &sp), "esimd_mlx arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(bp), &bp), "esimd_mlx arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(xp), &xp), "esimd_mlx arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(yp), &yp), "esimd_mlx arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "esimd_mlx arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "esimd_mlx arg6");
    constexpr uint32_t wg_threads = static_cast<uint32_t>(RowsPerWG * KSplit);
    const uint32_t wgs = static_cast<uint32_t>((N + RowsPerWG - 1) / RowsPerWG);
    ze_check(zeKernelSetGroupSize(zk, wg_threads, 1, 1), "setGroupSize(esimd_mlx)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(esimd_mlx)");
    return key;
}

template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ParamBf16, int GroupSize = 64>
std::string launch_esimd_mlx4_gemv_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                      const uint8_t* wp, const void* sp, const void* bp,
                                      const bf16* xp, bf16* yp, int N, int K) {
    const std::string key = "esimd_mlx4_gemv_" + std::to_string(BlockBytes) + "_" +
                            std::to_string(RowsPerWG) + "k" + std::to_string(KSplit) +
                            "_r" + std::to_string(StaticRows) +
                            (GroupSize == 256 ? "_g256" : "") +
                            (ParamBf16 ? "_bf16" : "_f32");
    return append_esimd_mlx_7arg_l0<
        EsimdMlx4GemvKernel<RowsPerWG, KSplit, BlockBytes, StaticRows, ParamBf16, GroupSize>,
        RowsPerWG, KSplit>(ctx, cmd_list, key, wp, sp, bp, xp, yp, N, K);
}

template <int StaticRows, bool ParamBf16, int GroupSize = 64>
std::string dispatch_esimd_mlx4_gemv_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const uint8_t* wp, const void* sp, const void* bp,
                                        const bf16* xp, bf16* yp, int N, int K) {
    if constexpr (StaticRows == 1) {
        if ((K & 511) == 0) {
            const int total_blks = K >> 9;
            if (N >= 12288 && K >= 4096 && total_blks >= 4) {
                return launch_esimd_mlx4_gemv_l0<16, 4, 256, 1, ParamBf16, GroupSize>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
            }
            if (N <= 8192 && K >= 4096 && total_blks >= 4) {
                return launch_esimd_mlx4_gemv_l0<8, 4, 256, 1, ParamBf16, GroupSize>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
            }
            if (K >= 4096 && total_blks >= 2) {
                return launch_esimd_mlx4_gemv_l0<32, 2, 256, 1, ParamBf16, GroupSize>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
            }
            if (N <= 4096 && K == 512) {
                return launch_esimd_mlx4_gemv_l0<32, 2, 128, 1, ParamBf16, GroupSize>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
            }
            return launch_esimd_mlx4_gemv_l0<64, 1, 256, 1, ParamBf16, GroupSize>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
        }
        const int total_blks = K >> 8;
        if (K >= 4096 && total_blks >= 2) {
            return launch_esimd_mlx4_gemv_l0<32, 2, 128, 1, ParamBf16, GroupSize>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
        }
        return launch_esimd_mlx4_gemv_l0<64, 1, 128, 1, ParamBf16, GroupSize>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
    } else if constexpr (StaticRows == 2) {
        if ((K & 511) == 0) {
            const int total_blks = K >> 9;
            if (K >= 4096 && total_blks >= 2) {
                return launch_esimd_mlx4_gemv_l0<32, 2, 256, 2, ParamBf16, GroupSize>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
            }
            return launch_esimd_mlx4_gemv_l0<64, 1, 256, 2, ParamBf16, GroupSize>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
        }
        return launch_esimd_mlx4_gemv_l0<64, 1, 128, 2, ParamBf16, GroupSize>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
    } else if constexpr (StaticRows >= 7) {
        if (N <= 2048 && K >= 4096 && (K >> 8) >= 2) {
            return launch_esimd_mlx4_gemv_l0<32, 2, 128, StaticRows, ParamBf16, GroupSize>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
        }
        return launch_esimd_mlx4_gemv_l0<64, 1, 128, StaticRows, ParamBf16, GroupSize>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
    } else {
        return launch_esimd_mlx4_gemv_l0<64, 1, 128, StaticRows, ParamBf16, GroupSize>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
    }
}

template <int RowsPerWG, int KSplit, int StaticRows, int ParamFmt>
std::string launch_esimd_mlx8_gemv_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                      const uint8_t* wp, const void* sp, const void* bp,
                                      const bf16* xp, bf16* yp, int N, int K) {
    const std::string key = "esimd_mlx8_gemv_" + std::to_string(RowsPerWG) + "k" +
                            std::to_string(KSplit) + "_r" + std::to_string(StaticRows) +
                            mlx_param_suffix(ParamFmt);
    return append_esimd_mlx_7arg_l0<
        EsimdMlx8GemvKernel<RowsPerWG, KSplit, StaticRows, ParamFmt>,
        RowsPerWG, KSplit>(ctx, cmd_list, key, wp, sp, bp, xp, yp, N, K);
}

template <int StaticRows, int ParamFmt>
std::string dispatch_esimd_mlx8_gemv_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const uint8_t* wp, const void* sp, const void* bp,
                                        const bf16* xp, bf16* yp, int N, int K) {
    const int total_blks = K >> 8;
    if constexpr (StaticRows == 1) {
        if (N <= 4096 && total_blks >= 4) {
            return launch_esimd_mlx8_gemv_l0<16, 4, 1, ParamFmt>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
        }
        if (K >= 2048 && total_blks >= 2) {
            return launch_esimd_mlx8_gemv_l0<32, 2, 1, ParamFmt>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
        }
        return launch_esimd_mlx8_gemv_l0<64, 1, 1, ParamFmt>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
    } else if constexpr (StaticRows >= 7) {
        if (N <= 2048 && K >= 4096 && total_blks >= 2) {
            return launch_esimd_mlx8_gemv_l0<32, 2, StaticRows, ParamFmt>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
        }
        return launch_esimd_mlx8_gemv_l0<64, 1, StaticRows, ParamFmt>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
    } else {
        if (K >= 4096 && total_blks >= 2) {
            return launch_esimd_mlx8_gemv_l0<32, 2, StaticRows, ParamFmt>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
        }
        return launch_esimd_mlx8_gemv_l0<64, 1, StaticRows, ParamFmt>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
    }
}

template <int StaticRows, bool ParamBf16, int GroupSize = 64>
std::string dispatch_esimd_mlx4_gate_up_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                           const uint8_t* wp, const void* sp, const void* bp,
                                           const bf16* xp, bf16* yp, int ff_dim, int K) {
    const std::string suf = "_r" + std::to_string(StaticRows) +
                            (GroupSize == 256 ? "_g256" : "") +
                            (ParamBf16 ? "_bf16" : "_f32");
    if constexpr (StaticRows >= 7) {
        return append_esimd_mlx_7arg_l0<
            EsimdMlx4GateUpSwigluKernel<64, 1, StaticRows, ParamBf16, GroupSize>, 64, 1>(
            ctx, cmd_list, "esimd_mlx4_gu_64k1" + suf, wp, sp, bp, xp, yp, ff_dim, K);
    } else {
        if (ff_dim <= 1024 && (K >> 8) >= 4) {
            return append_esimd_mlx_7arg_l0<
                EsimdMlx4GateUpSwigluKernel<8, 4, StaticRows, ParamBf16, GroupSize>, 8, 4>(
                ctx, cmd_list, "esimd_mlx4_gu_8k4" + suf, wp, sp, bp, xp, yp, ff_dim, K);
        }
        return append_esimd_mlx_7arg_l0<
            EsimdMlx4GateUpSwigluKernel<64, 1, StaticRows, ParamBf16, GroupSize>, 64, 1>(
            ctx, cmd_list, "esimd_mlx4_gu_64k1" + suf, wp, sp, bp, xp, yp, ff_dim, K);
    }
}

template <int StaticRows, bool ParamBf16>
std::string dispatch_esimd_mlx8_gate_up_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                           const uint8_t* wp, const void* sp, const void* bp,
                                           const bf16* xp, bf16* yp, int ff_dim, int K) {
    const std::string suf = "_r" + std::to_string(StaticRows) + (ParamBf16 ? "_bf16" : "_f32");
    if constexpr (StaticRows >= 7) {
        return append_esimd_mlx_7arg_l0<
            EsimdMlx8GateUpSwigluKernel<64, 1, StaticRows, ParamBf16>, 64, 1>(
            ctx, cmd_list, "esimd_mlx8_gu_64k1" + suf, wp, sp, bp, xp, yp, ff_dim, K);
    } else {
        if (ff_dim <= 1024 && (K >> 8) >= 4) {
            return append_esimd_mlx_7arg_l0<
                EsimdMlx8GateUpSwigluKernel<8, 4, StaticRows, ParamBf16>, 8, 4>(
                ctx, cmd_list, "esimd_mlx8_gu_8k4" + suf, wp, sp, bp, xp, yp, ff_dim, K);
        }
        if (K >= 2048 && (K >> 8) >= 2 && StaticRows == 1) {
            return append_esimd_mlx_7arg_l0<
                EsimdMlx8GateUpSwigluKernel<32, 2, StaticRows, ParamBf16>, 32, 2>(
                ctx, cmd_list, "esimd_mlx8_gu_32k2" + suf, wp, sp, bp, xp, yp, ff_dim, K);
        }
        return append_esimd_mlx_7arg_l0<
            EsimdMlx8GateUpSwigluKernel<64, 1, StaticRows, ParamBf16>, 64, 1>(
            ctx, cmd_list, "esimd_mlx8_gu_64k1" + suf, wp, sp, bp, xp, yp, ff_dim, K);
    }
}

template <int Bits, int RowsPerWG, int KSplit, int StaticRows, bool ParamBf16>
std::string launch_esimd_mlx_bit_gemv_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                         const uint8_t* wp, const void* sp, const void* bp,
                                         const bf16* xp, bf16* yp, int N, int K) {
    const std::string key = "esimd_mlx" + std::to_string(Bits) + "_gemv_" +
                            std::to_string(RowsPerWG) + "k" + std::to_string(KSplit) +
                            "_r" + std::to_string(StaticRows) + (ParamBf16 ? "_bf16" : "_f32");
    return append_esimd_mlx_7arg_l0<
        EsimdMlxBitGemvKernel<Bits, RowsPerWG, KSplit, StaticRows, ParamBf16>,
        RowsPerWG, KSplit>(ctx, cmd_list, key, wp, sp, bp, xp, yp, N, K);
}

template <int Bits, int StaticRows, bool ParamBf16>
std::string dispatch_esimd_mlx_bit_gemv_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                           const uint8_t* wp, const void* sp, const void* bp,
                                           const bf16* xp, bf16* yp, int N, int K) {
    const int total_blks = K >> 8;
    if constexpr (StaticRows == 1) {
        if (N <= 4096 && total_blks >= 4) {
            return launch_esimd_mlx_bit_gemv_l0<Bits, 16, 4, 1, ParamBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
        }
        if (K >= 2048 && total_blks >= 2) {
            return launch_esimd_mlx_bit_gemv_l0<Bits, 32, 2, 1, ParamBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
        }
        return launch_esimd_mlx_bit_gemv_l0<Bits, 64, 1, 1, ParamBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
    } else if constexpr (StaticRows >= 7) {
        if (N <= 2048 && K >= 4096 && total_blks >= 2) {
            return launch_esimd_mlx_bit_gemv_l0<Bits, 32, 2, StaticRows, ParamBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
        }
        return launch_esimd_mlx_bit_gemv_l0<Bits, 64, 1, StaticRows, ParamBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
    } else {
        if (K >= 4096 && total_blks >= 2) {
            return launch_esimd_mlx_bit_gemv_l0<Bits, 32, 2, StaticRows, ParamBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
        }
        return launch_esimd_mlx_bit_gemv_l0<Bits, 64, 1, StaticRows, ParamBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
    }
}

template <int Bits, int StaticRows, bool ParamBf16>
std::string dispatch_esimd_mlx_bit_gate_up_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                              const uint8_t* wp, const void* sp, const void* bp,
                                              const bf16* xp, bf16* yp, int ff_dim, int K) {
    const std::string pre = "esimd_mlx" + std::to_string(Bits) + "_gu_";
    const std::string suf = "_r" + std::to_string(StaticRows) + (ParamBf16 ? "_bf16" : "_f32");
    if constexpr (StaticRows >= 7) {
        return append_esimd_mlx_7arg_l0<
            EsimdMlxBitGateUpSwigluKernel<Bits, 64, 1, StaticRows, ParamBf16>, 64, 1>(
            ctx, cmd_list, pre + "64k1" + suf, wp, sp, bp, xp, yp, ff_dim, K);
    } else {
        if (ff_dim <= 1024 && (K >> 8) >= 4) {
            return append_esimd_mlx_7arg_l0<
                EsimdMlxBitGateUpSwigluKernel<Bits, 8, 4, StaticRows, ParamBf16>, 8, 4>(
                ctx, cmd_list, pre + "8k4" + suf, wp, sp, bp, xp, yp, ff_dim, K);
        }
        if (K >= 2048 && (K >> 8) >= 2 && StaticRows == 1) {
            return append_esimd_mlx_7arg_l0<
                EsimdMlxBitGateUpSwigluKernel<Bits, 32, 2, StaticRows, ParamBf16>, 32, 2>(
                ctx, cmd_list, pre + "32k2" + suf, wp, sp, bp, xp, yp, ff_dim, K);
        }
        return append_esimd_mlx_7arg_l0<
            EsimdMlxBitGateUpSwigluKernel<Bits, 64, 1, StaticRows, ParamBf16>, 64, 1>(
            ctx, cmd_list, pre + "64k1" + suf, wp, sp, bp, xp, yp, ff_dim, K);
    }
}

template <int Bits, int ParamFmt>
std::string append_gemv_mlx_fallback_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const uint8_t* wp, const void* sp, const void* bp,
                                        const bf16* xp, bf16* yp,
                                        int N, int K, int group_size, int rows) {
    const std::string key = "gemv_mlx" + std::to_string(Bits) + "_fb" + mlx_param_suffix(ParamFmt);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<GemvMlxAffineFallbackKernel<Bits, ParamFmt>>(ctx, key, 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(wp), &wp), "mlx_fb arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(sp), &sp), "mlx_fb arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(bp), &bp), "mlx_fb arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(xp), &xp), "mlx_fb arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(yp), &yp), "mlx_fb arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "mlx_fb arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "mlx_fb arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(group_size), &group_size), "mlx_fb arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(rows), &rows), "mlx_fb arg8");
    const uint32_t wgs = static_cast<uint32_t>((N + 15) / 16);
    ze_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(mlx_fb)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(mlx_fb)");
    return key;
}

template <int Bits, bool ParamBf16>
std::string append_gate_up_mlx_fallback_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                           const uint8_t* wp, const void* sp, const void* bp,
                                           const bf16* xp, bf16* yp,
                                           int ff_dim, int K, int group_size, int rows) {
    const std::string key = "gemv_mlx" + std::to_string(Bits) + "_gu_fb" + (ParamBf16 ? "_bf16" : "_f32");
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<GemvMlxAffineGateUpFallbackKernel<Bits, ParamBf16>>(ctx, key, 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(wp), &wp), "mlx_gufb arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(sp), &sp), "mlx_gufb arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(bp), &bp), "mlx_gufb arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(xp), &xp), "mlx_gufb arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(yp), &yp), "mlx_gufb arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(ff_dim), &ff_dim), "mlx_gufb arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "mlx_gufb arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(group_size), &group_size), "mlx_gufb arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(rows), &rows), "mlx_gufb arg8");
    const uint32_t wgs = static_cast<uint32_t>((ff_dim + 15) / 16);
    ze_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(mlx_gufb)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(mlx_gufb)");
    return key;
}

template <int Bits, int ParamFmt, bool Guarded, int GroupSize = 64>
std::string append_esimd_mlx_gemm_128x128_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                             const bf16* ap, const uint8_t* wp,
                                             const void* sp, const void* bp, bf16* cp,
                                             int M, int N, int K) {
    const std::string key = "esimd_mlx" + std::to_string(Bits) + "_gemm128_" +
                            (Guarded ? "g" : "u") +
                            (GroupSize == 256 ? "_g256" : "") +
                            mlx_param_suffix(ParamFmt);
    const int grid_m = (M + 127) / 128;
    const int grid_n = (N + 127) / 128;
    const int swizzle = mlx_choose_swizzle(grid_m, grid_n);
    ze_kernel_handle_t zk = nullptr;
    if constexpr (Guarded) {
        zk = ctx.kernel_registry()
                 .get_or_load<EsimdMlxGemm128x128GuardedKernel<Bits, ParamFmt, GroupSize>>(ctx, key, 10)
                 .ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "mlx_gemm128g arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "mlx_gemm128g arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "mlx_gemm128g arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "mlx_gemm128g arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "mlx_gemm128g arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(M), &M), "mlx_gemm128g arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(N), &N), "mlx_gemm128g arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "mlx_gemm128g arg7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(grid_n), &grid_n), "mlx_gemm128g arg8");
        ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(swizzle), &swizzle), "mlx_gemm128g arg9");
    } else {
        zk = ctx.kernel_registry()
                 .get_or_load<EsimdMlxGemm128x128UnguardedKernel<Bits, ParamFmt, GroupSize>>(ctx, key, 9)
                 .ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "mlx_gemm128u arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "mlx_gemm128u arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "mlx_gemm128u arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "mlx_gemm128u arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "mlx_gemm128u arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "mlx_gemm128u arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "mlx_gemm128u arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "mlx_gemm128u arg7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swizzle), &swizzle), "mlx_gemm128u arg8");
    }
    ze_check(zeKernelSetGroupSize(zk, 32, 1, 1), "setGroupSize(mlx_gemm128)");
    ze_group_count_t d{static_cast<uint32_t>(grid_m * grid_n), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(mlx_gemm128)");
    return key;
}

template <int Bits, int ParamFmt>
std::string append_esimd_mlx_gemm_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const bf16* ap, const uint8_t* wp,
                                     const void* sp, const void* bp, bf16* cp,
                                     int M, int N, int K) {
    const std::string key = "esimd_mlx" + std::to_string(Bits) + "_gemm_dpasw" +
                            mlx_param_suffix(ParamFmt);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<EsimdMlxGemmDpaswKernel<Bits, ParamFmt>>(ctx, key, 8).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "mlx_gemm arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "mlx_gemm arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "mlx_gemm arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "mlx_gemm arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "mlx_gemm arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(M), &M), "mlx_gemm arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(N), &N), "mlx_gemm arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "mlx_gemm arg7");
    const uint32_t grid_m = static_cast<uint32_t>((M + kMlxBM - 1) / kMlxBM);
    const uint32_t grid_n = static_cast<uint32_t>((N + kMlxBN - 1) / kMlxBN);
    ze_check(zeKernelSetGroupSize(zk, kMlxWG, 1, 1), "setGroupSize(mlx_gemm)");
    ze_group_count_t d{grid_m * grid_n, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(mlx_gemm)");
    return key;
}

} // namespace

// ============================================================
// Host Reference Quantizer
// ============================================================

void quantize_mlx_affine_host(const float* w_nk, int N, int K,
                              int bits, int group_size,
                              std::vector<uint32_t>& packed_out,
                              std::vector<float>& scales_out,
                              std::vector<float>& biases_out) {
    if (!w_nk || N <= 0 || K <= 0 || !is_valid_mlx_bits(bits) ||
        group_size <= 0 || (K % group_size) != 0) {
        throw AurexException("quantize_mlx_affine_host invalid arguments");
    }
    const int64_t total_bits = static_cast<int64_t>(K) * bits;
    if ((total_bits % 32) != 0) {
        throw AurexException("quantize_mlx_affine_host requires K*bits divisible by 32");
    }
    const int packed_cols = static_cast<int>(total_bits / 32);
    const int num_groups = K / group_size;
    const float qmax = static_cast<float>((1u << bits) - 1u);

    packed_out.assign(static_cast<size_t>(N) * packed_cols, 0u);
    scales_out.assign(static_cast<size_t>(N) * num_groups, 0.0f);
    biases_out.assign(static_cast<size_t>(N) * num_groups, 0.0f);

    for (int n = 0; n < N; ++n) {
        const float* row = w_nk + static_cast<size_t>(n) * K;
        uint32_t* p_row = packed_out.data() + static_cast<size_t>(n) * packed_cols;
        for (int g = 0; g < num_groups; ++g) {
            const int k0 = g * group_size;
            float wmin = row[k0];
            float wmax = row[k0];
            for (int k = k0 + 1; k < k0 + group_size; ++k) {
                wmin = std::min(wmin, row[k]);
                wmax = std::max(wmax, row[k]);
            }
            const float span = wmax - wmin;
            const float scale = (span > 0.0f) ? (span / qmax) : 1.0f;
            const float bias = wmin;
            scales_out[static_cast<size_t>(n) * num_groups + g] = scale;
            biases_out[static_cast<size_t>(n) * num_groups + g] = bias;

            for (int k = k0; k < k0 + group_size; ++k) {
                int q = static_cast<int>(std::lround((row[k] - bias) / scale));
                q = std::max(0, std::min(static_cast<int>(qmax), q));
                const uint32_t uq = static_cast<uint32_t>(q);
                const size_t bit_pos = static_cast<size_t>(k) * static_cast<size_t>(bits);
                const size_t w_idx = bit_pos >> 5;
                const uint32_t b_off = static_cast<uint32_t>(bit_pos & 31u);
                p_row[w_idx] |= (uq << b_off);
                if (b_off + static_cast<uint32_t>(bits) > 32u) {
                    p_row[w_idx + 1] |= (uq >> (32u - b_off));
                }
            }
        }
    }
}

// ============================================================
// Eager Public APIs
// ============================================================

void dequant_mlx_affine_bf16(Context& ctx,
                             const TensorView& W_packed,
                             const TensorView& scales,
                             const TensorView& biases,
                             const TensorView& out,
                             int bits, int group_size,
                             bool transpose_out) {
    int N = 0, K = 0;
    int param_fmt = 0;
    validate_mlx_params_fmt(W_packed, scales, biases, bits, group_size, N, K, param_fmt, true);
    if (!out.valid() || out.dtype != DType::BF16 || out.ndim != 2 ||
        (transpose_out ? (out.shape[0] != K || out.shape[1] != N)
                       : (out.shape[0] != N || out.shape[1] != K))) {
        throw AurexException("dequant_mlx_affine_bf16 output tensor shape/dtype mismatch");
    }
    const auto* wp = static_cast<const uint8_t*>(W_packed.data);
    const void* sp = scales.data;
    const void* bp = biases.data;
    auto* op = out.ptr<bf16>();
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    const size_t wg = 256;
    const size_t global = ((total + wg - 1) / wg) * wg;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg));
    auto& q = ctx.sycl_queue();

    if (param_fmt == 2) {
        if (transpose_out) q.parallel_for(ndr, DequantMlxAffineKernel<8, 2, true>{wp, sp, bp, op, N, K, group_size});
        else               q.parallel_for(ndr, DequantMlxAffineKernel<8, 2, false>{wp, sp, bp, op, N, K, group_size});
        return;
    }
    dispatch_mlx_bits(bits, [&](auto bits_c) {
        auto launch = [&](auto bf16_c, auto trans_c) {
            q.parallel_for(
                ndr,
                DequantMlxAffineKernel<bits_c.value, bf16_c.value ? 1 : 0, trans_c.value>{
                    wp, sp, bp, op, N, K, group_size});
        };
        if (param_fmt == 1) {
            if (transpose_out) launch(std::true_type{}, std::true_type{});
            else               launch(std::true_type{}, std::false_type{});
        } else {
            if (transpose_out) launch(std::false_type{}, std::true_type{});
            else               launch(std::false_type{}, std::false_type{});
        }
    });
}

void embedding_lookup_mlx_affine_bf16(Context& ctx,
                                      const TensorView& W_packed,
                                      const TensorView& scales,
                                      const TensorView& biases,
                                      const TensorView& token_ids,
                                      const TensorView& out,
                                      int bits, int group_size) {
    int vocab = 0, K = 0;
    bool param_bf16 = false;
    validate_mlx_params(W_packed, scales, biases, bits, group_size, vocab, K, param_bf16);
    if (!token_ids.valid() || token_ids.dtype != DType::I32 ||
        !out.valid() || out.dtype != DType::BF16) {
        throw AurexException("embedding_lookup_mlx_affine_bf16 requires I32 token_ids and BF16 out");
    }
    const int count = static_cast<int>(token_ids.numel());
    if (out.numel() != static_cast<int64_t>(count) * K) {
        throw AurexException("embedding_lookup_mlx_affine_bf16 output size mismatch");
    }
    const auto* wp = static_cast<const uint8_t*>(W_packed.data);
    const void* sp = scales.data;
    const void* bp = biases.data;
    const auto* ids = token_ids.ptr<int32_t>();
    auto* op = out.ptr<bf16>();
    const size_t wg = 256;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(count) * wg), sycl::range<1>(wg));
    auto& q = ctx.sycl_queue();

    dispatch_mlx_bits(bits, [&](auto bits_c) {
        if (param_bf16) {
            q.parallel_for(ndr, EmbeddingLookupMlxAffineKernel<bits_c.value, true>{wp, sp, bp, ids, op, vocab, K, group_size, count});
        } else {
            q.parallel_for(ndr, EmbeddingLookupMlxAffineKernel<bits_c.value, false>{wp, sp, bp, ids, op, vocab, K, group_size, count});
        }
    });
}

void gemv_mlx_affine_bf16(Context& ctx,
                          const TensorView& W_packed,
                          const TensorView& scales,
                          const TensorView& biases,
                          const TensorView& x,
                          const TensorView& y,
                          int bits, int group_size) {
    int N = 0, K = 0;
    int param_fmt = 0;
    validate_mlx_params_fmt(W_packed, scales, biases, bits, group_size, N, K, param_fmt, true);
    if (!x.valid() || !y.valid() || x.dtype != DType::BF16 || y.dtype != DType::BF16) {
        throw AurexException("gemv_mlx_affine_bf16 requires BF16 x and y");
    }
    const int rows = (x.ndim == 1) ? 1 : static_cast<int>(x.shape[0]);
    const int x_cols = (x.ndim == 1) ? static_cast<int>(x.shape[0]) : static_cast<int>(x.shape[1]);
    if (x_cols != K || y.numel() != static_cast<int64_t>(rows) * N) {
        throw AurexException("gemv_mlx_affine_bf16 x/y dimension mismatch");
    }

    const auto* wp = static_cast<const uint8_t*>(W_packed.data);
    const void* sp = scales.data;
    const void* bp = biases.data;
    const auto* xp = x.ptr<bf16>();
    auto* yp = y.ptr<bf16>();
    auto& q = ctx.sycl_queue();

    if (param_fmt == 2) {
        if (esimd_mlx_gemv_eligible(W_packed, scales, biases, x, 8, group_size, N, K, rows)) {
            switch (rows) {
                case 1: dispatch_esimd_mlx8_gemv_eager<1, 2>(q, wp, sp, bp, xp, yp, N, K); return;
                case 2: dispatch_esimd_mlx8_gemv_eager<2, 2>(q, wp, sp, bp, xp, yp, N, K); return;
                case 3: dispatch_esimd_mlx8_gemv_eager<3, 2>(q, wp, sp, bp, xp, yp, N, K); return;
                case 4: dispatch_esimd_mlx8_gemv_eager<4, 2>(q, wp, sp, bp, xp, yp, N, K); return;
                case 7: dispatch_esimd_mlx8_gemv_eager<7, 2>(q, wp, sp, bp, xp, yp, N, K); return;
                case 8: dispatch_esimd_mlx8_gemv_eager<8, 2>(q, wp, sp, bp, xp, yp, N, K); return;
            }
        }
        if (esimd_mlx_smallm16_eligible(x, W_packed, 8, group_size, rows, N, K) && rows != 7 && rows != 8) {
            dispatch_esimd_mlx_smallm16_eager<8, 2>(q, xp, wp, sp, bp, yp, rows, N, K);
            return;
        }
        const size_t wgs = static_cast<size_t>((N + 15) / 16);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 256), sycl::range<1>(256));
        q.parallel_for(ndr, GemvMlxAffineFallbackKernel<8, 2>{wp, sp, bp, xp, yp, N, K, group_size, rows});
        return;
    }

    const bool param_bf16 = (param_fmt == 1);

    if (esimd_mlx_gemv_eligible(W_packed, scales, biases, x, bits, group_size, N, K, rows)) {
        auto dispatch_r = [&](auto bf16_c) {
            constexpr bool kBf16 = bf16_c.value;
            dispatch_mlx_bits(bits, [&](auto bits_c) {
                constexpr int kB = bits_c.value;
                if constexpr (kB == 4) {
                    if (group_size == 256) {
                        switch (rows) {
                            case 1: dispatch_esimd_mlx4_gemv_eager<1, kBf16, 256>(q, wp, sp, bp, xp, yp, N, K); return;
                            case 2: dispatch_esimd_mlx4_gemv_eager<2, kBf16, 256>(q, wp, sp, bp, xp, yp, N, K); return;
                            case 3: dispatch_esimd_mlx4_gemv_eager<3, kBf16, 256>(q, wp, sp, bp, xp, yp, N, K); return;
                            case 4: dispatch_esimd_mlx4_gemv_eager<4, kBf16, 256>(q, wp, sp, bp, xp, yp, N, K); return;
                            case 7: dispatch_esimd_mlx4_gemv_eager<7, kBf16, 256>(q, wp, sp, bp, xp, yp, N, K); return;
                            case 8: dispatch_esimd_mlx4_gemv_eager<8, kBf16, 256>(q, wp, sp, bp, xp, yp, N, K); return;
                        }
                    } else {
                        switch (rows) {
                            case 1: dispatch_esimd_mlx4_gemv_eager<1, kBf16>(q, wp, sp, bp, xp, yp, N, K); return;
                            case 2: dispatch_esimd_mlx4_gemv_eager<2, kBf16>(q, wp, sp, bp, xp, yp, N, K); return;
                            case 3: dispatch_esimd_mlx4_gemv_eager<3, kBf16>(q, wp, sp, bp, xp, yp, N, K); return;
                            case 4: dispatch_esimd_mlx4_gemv_eager<4, kBf16>(q, wp, sp, bp, xp, yp, N, K); return;
                            case 7: dispatch_esimd_mlx4_gemv_eager<7, kBf16>(q, wp, sp, bp, xp, yp, N, K); return;
                            case 8: dispatch_esimd_mlx4_gemv_eager<8, kBf16>(q, wp, sp, bp, xp, yp, N, K); return;
                        }
                    }
                } else if constexpr (kB == 8) {
                    switch (rows) {
                        case 1: dispatch_esimd_mlx8_gemv_eager<1, kBf16>(q, wp, sp, bp, xp, yp, N, K); return;
                        case 2: dispatch_esimd_mlx8_gemv_eager<2, kBf16>(q, wp, sp, bp, xp, yp, N, K); return;
                        case 3: dispatch_esimd_mlx8_gemv_eager<3, kBf16>(q, wp, sp, bp, xp, yp, N, K); return;
                        case 4: dispatch_esimd_mlx8_gemv_eager<4, kBf16>(q, wp, sp, bp, xp, yp, N, K); return;
                        case 7: dispatch_esimd_mlx8_gemv_eager<7, kBf16>(q, wp, sp, bp, xp, yp, N, K); return;
                        case 8: dispatch_esimd_mlx8_gemv_eager<8, kBf16>(q, wp, sp, bp, xp, yp, N, K); return;
                    }
                } else {
                    switch (rows) {
                        case 1: dispatch_esimd_mlx_bit_gemv_eager<kB, 1, kBf16>(q, wp, sp, bp, xp, yp, N, K); return;
                        case 2: dispatch_esimd_mlx_bit_gemv_eager<kB, 2, kBf16>(q, wp, sp, bp, xp, yp, N, K); return;
                        case 3: dispatch_esimd_mlx_bit_gemv_eager<kB, 3, kBf16>(q, wp, sp, bp, xp, yp, N, K); return;
                        case 4: dispatch_esimd_mlx_bit_gemv_eager<kB, 4, kBf16>(q, wp, sp, bp, xp, yp, N, K); return;
                        case 7: dispatch_esimd_mlx_bit_gemv_eager<kB, 7, kBf16>(q, wp, sp, bp, xp, yp, N, K); return;
                        case 8: dispatch_esimd_mlx_bit_gemv_eager<kB, 8, kBf16>(q, wp, sp, bp, xp, yp, N, K); return;
                    }
                }
            });
        };
        if (param_bf16) dispatch_r(std::true_type{});
        else            dispatch_r(std::false_type{});
        return;
    }

    if (esimd_mlx_smallm16_eligible(x, W_packed, bits, group_size, rows, N, K) && rows != 7 && rows != 8) {
        if (bits == 4 && group_size == 256) {
            if (param_bf16) dispatch_esimd_mlx4_g256_smallm16_eager<true>(q, xp, wp, sp, bp, yp, rows, N, K);
            else            dispatch_esimd_mlx4_g256_smallm16_eager<false>(q, xp, wp, sp, bp, yp, rows, N, K);
            return;
        }
        dispatch_mlx_bits(bits, [&](auto bits_c) {
            if (param_bf16) dispatch_esimd_mlx_smallm16_eager<bits_c.value, true>(q, xp, wp, sp, bp, yp, rows, N, K);
            else            dispatch_esimd_mlx_smallm16_eager<bits_c.value, false>(q, xp, wp, sp, bp, yp, rows, N, K);
        });
        return;
    }

    const size_t wgs = static_cast<size_t>((N + 15) / 16);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 256), sycl::range<1>(256));
    dispatch_mlx_bits(bits, [&](auto bits_c) {
        if (param_bf16) {
            q.parallel_for(ndr, GemvMlxAffineFallbackKernel<bits_c.value, true>{wp, sp, bp, xp, yp, N, K, group_size, rows});
        } else {
            q.parallel_for(ndr, GemvMlxAffineFallbackKernel<bits_c.value, false>{wp, sp, bp, xp, yp, N, K, group_size, rows});
        }
    });
}

void gemv_mlx_affine_gate_up_swiglu_bf16(Context& ctx,
                                         const TensorView& W_packed,
                                         const TensorView& scales,
                                         const TensorView& biases,
                                         const TensorView& x,
                                         const TensorView& y,
                                         int bits, int group_size) {
    int N2 = 0, K = 0;
    bool param_bf16 = false;
    validate_mlx_params(W_packed, scales, biases, bits, group_size, N2, K, param_bf16);
    if ((N2 & 1) != 0) {
        throw AurexException("gemv_mlx_affine_gate_up_swiglu_bf16 requires even W_packed rows (2*ff_dim)");
    }
    const int ff_dim = N2 / 2;
    if (!x.valid() || !y.valid() || x.dtype != DType::BF16 || y.dtype != DType::BF16) {
        throw AurexException("gemv_mlx_affine_gate_up_swiglu_bf16 requires BF16 x and y");
    }
    const int rows = (x.ndim == 1) ? 1 : static_cast<int>(x.shape[0]);
    const int x_cols = (x.ndim == 1) ? static_cast<int>(x.shape[0]) : static_cast<int>(x.shape[1]);
    if (x_cols != K || y.numel() != static_cast<int64_t>(rows) * ff_dim) {
        throw AurexException("gemv_mlx_affine_gate_up_swiglu_bf16 x/y dimension mismatch");
    }

    const auto* wp = static_cast<const uint8_t*>(W_packed.data);
    const void* sp = scales.data;
    const void* bp = biases.data;
    const auto* xp = x.ptr<bf16>();
    auto* yp = y.ptr<bf16>();
    auto& q = ctx.sycl_queue();

    if (esimd_mlx_gemv_eligible(W_packed, scales, biases, x, bits, group_size, ff_dim, K, rows)) {
        auto dispatch_r = [&](auto bf16_c) {
            constexpr bool kBf16 = bf16_c.value;
            dispatch_mlx_bits(bits, [&](auto bits_c) {
                constexpr int kB = bits_c.value;
                if constexpr (kB == 4) {
                    if (group_size == 256) {
                        switch (rows) {
                            case 1: dispatch_esimd_mlx4_gate_up_eager<1, kBf16, 256>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                            case 2: dispatch_esimd_mlx4_gate_up_eager<2, kBf16, 256>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                            case 3: dispatch_esimd_mlx4_gate_up_eager<3, kBf16, 256>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                            case 4: dispatch_esimd_mlx4_gate_up_eager<4, kBf16, 256>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                            case 7: dispatch_esimd_mlx4_gate_up_eager<7, kBf16, 256>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                            case 8: dispatch_esimd_mlx4_gate_up_eager<8, kBf16, 256>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                        }
                    } else {
                        switch (rows) {
                            case 1: dispatch_esimd_mlx4_gate_up_eager<1, kBf16>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                            case 2: dispatch_esimd_mlx4_gate_up_eager<2, kBf16>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                            case 3: dispatch_esimd_mlx4_gate_up_eager<3, kBf16>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                            case 4: dispatch_esimd_mlx4_gate_up_eager<4, kBf16>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                            case 7: dispatch_esimd_mlx4_gate_up_eager<7, kBf16>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                            case 8: dispatch_esimd_mlx4_gate_up_eager<8, kBf16>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                        }
                    }
                } else if constexpr (kB == 8) {
                    switch (rows) {
                        case 1: dispatch_esimd_mlx8_gate_up_eager<1, kBf16>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                        case 2: dispatch_esimd_mlx8_gate_up_eager<2, kBf16>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                        case 3: dispatch_esimd_mlx8_gate_up_eager<3, kBf16>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                        case 4: dispatch_esimd_mlx8_gate_up_eager<4, kBf16>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                        case 7: dispatch_esimd_mlx8_gate_up_eager<7, kBf16>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                        case 8: dispatch_esimd_mlx8_gate_up_eager<8, kBf16>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                    }
                } else {
                    switch (rows) {
                        case 1: dispatch_esimd_mlx_bit_gate_up_eager<kB, 1, kBf16>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                        case 2: dispatch_esimd_mlx_bit_gate_up_eager<kB, 2, kBf16>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                        case 3: dispatch_esimd_mlx_bit_gate_up_eager<kB, 3, kBf16>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                        case 4: dispatch_esimd_mlx_bit_gate_up_eager<kB, 4, kBf16>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                        case 7: dispatch_esimd_mlx_bit_gate_up_eager<kB, 7, kBf16>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                        case 8: dispatch_esimd_mlx_bit_gate_up_eager<kB, 8, kBf16>(q, wp, sp, bp, xp, yp, ff_dim, K); return;
                    }
                }
            });
        };
        if (param_bf16) dispatch_r(std::true_type{});
        else            dispatch_r(std::false_type{});
        return;
    }

    if (esimd_mlx_smallm16_eligible(x, W_packed, bits, group_size, rows, ff_dim, K) && rows != 7 && rows != 8) {
        if (bits == 4 && group_size == 256) {
            if (param_bf16) launch_esimd_mlx4_g256_smallm16_gu_eager<true>(q, xp, wp, sp, bp, yp, rows, ff_dim, K);
            else            launch_esimd_mlx4_g256_smallm16_gu_eager<false>(q, xp, wp, sp, bp, yp, rows, ff_dim, K);
            return;
        }
        dispatch_mlx_bits(bits, [&](auto bits_c) {
            if (param_bf16) launch_esimd_mlx_smallm16_gu_eager<bits_c.value, true>(q, xp, wp, sp, bp, yp, rows, ff_dim, K);
            else            launch_esimd_mlx_smallm16_gu_eager<bits_c.value, false>(q, xp, wp, sp, bp, yp, rows, ff_dim, K);
        });
        return;
    }

    const size_t wgs = static_cast<size_t>((ff_dim + 15) / 16);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 256), sycl::range<1>(256));
    dispatch_mlx_bits(bits, [&](auto bits_c) {
        if (param_bf16) {
            q.parallel_for(ndr, GemvMlxAffineGateUpFallbackKernel<bits_c.value, true>{wp, sp, bp, xp, yp, ff_dim, K, group_size, rows});
        } else {
            q.parallel_for(ndr, GemvMlxAffineGateUpFallbackKernel<bits_c.value, false>{wp, sp, bp, xp, yp, ff_dim, K, group_size, rows});
        }
    });
}

void gemm_mlx_affine_bf16(Context& ctx,
                          const TensorView& A,
                          const TensorView& W_packed,
                          const TensorView& scales,
                          const TensorView& biases,
                          const TensorView& C,
                          int bits, int group_size) {
    int N = 0, K = 0;
    int param_fmt = 0;
    validate_mlx_params_fmt(W_packed, scales, biases, bits, group_size, N, K, param_fmt, true);
    if (!A.valid() || !C.valid() || A.dtype != DType::BF16 || C.dtype != DType::BF16 ||
        A.ndim != 2 || C.ndim != 2) {
        throw AurexException("gemm_mlx_affine_bf16 requires 2D BF16 A and C");
    }
    const int M = static_cast<int>(A.shape[0]);
    if (A.shape[1] != K || C.shape[0] != M || C.shape[1] != N) {
        throw AurexException("gemm_mlx_affine_bf16 A/C dimension mismatch");
    }
    if (M <= 4) {
        gemv_mlx_affine_bf16(ctx, W_packed, scales, biases, A, C, bits, group_size);
        return;
    }

    if (param_fmt == 2) {
        const auto* ap = A.ptr<bf16>();
        const auto* wp = static_cast<const uint8_t*>(W_packed.data);
        const void* sp = scales.data;
        const void* bp = biases.data;
        auto* cp = C.ptr<bf16>();
        auto& q = ctx.sycl_queue();
        if (esimd_mlx_smallm16_eligible(A, W_packed, 8, group_size, M, N, K)) {
            dispatch_esimd_mlx_smallm16_eager<8, 2>(q, ap, wp, sp, bp, cp, M, N, K);
            return;
        }
        if (esimd_mlx_gemm_128x128_eligible(A, W_packed, 8, group_size, M, N, K)) {
            const int grid_m = (M + 127) / 128;
            const int grid_n = (N + 127) / 128;
            const int swizzle = mlx_choose_swizzle(grid_m, grid_n);
            const bool unguarded = ((M & 127) == 0) && ((N & 127) == 0) &&
                                   ((reinterpret_cast<uintptr_t>(cp) & 63u) == 0);
            auto ndr = sycl::nd_range<1>(
                sycl::range<1>(static_cast<size_t>(grid_m) * grid_n * 32), sycl::range<1>(32));
            if (unguarded) {
                q.parallel_for(ndr, EsimdMlxGemm128x128UnguardedKernel<8, 2>{
                    ap, wp, sp, bp, cp, N, K, grid_n, swizzle});
            } else {
                q.parallel_for(ndr, EsimdMlxGemm128x128GuardedKernel<8, 2>{
                    ap, wp, sp, bp, cp, M, N, K, grid_n, swizzle});
            }
            return;
        }
        if (esimd_mlx_gemm_eligible(group_size, M, N, K)) {
            const size_t grid_m = static_cast<size_t>((M + kMlxBM - 1) / kMlxBM);
            const size_t grid_n = static_cast<size_t>((N + kMlxBN - 1) / kMlxBN);
            auto ndr = sycl::nd_range<1>(sycl::range<1>(grid_m * grid_n * kMlxWG), sycl::range<1>(kMlxWG));
            q.parallel_for(ndr, EsimdMlxGemmDpaswKernel<8, 2>{ap, wp, sp, bp, cp, M, N, K});
            return;
        }
        const size_t wgs = static_cast<size_t>((N + 15) / 16);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 256), sycl::range<1>(256));
        q.parallel_for(ndr, GemvMlxAffineFallbackKernel<8, 2>{wp, sp, bp, ap, cp, N, K, group_size, M});
        return;
    }

    const bool param_bf16 = (param_fmt == 1);

    if (esimd_mlx_smallm16_eligible(A, W_packed, bits, group_size, M, N, K)) {
        const auto* ap = A.ptr<bf16>();
        const auto* wp = static_cast<const uint8_t*>(W_packed.data);
        const void* sp = scales.data;
        const void* bp = biases.data;
        auto* cp = C.ptr<bf16>();
        auto& q = ctx.sycl_queue();
        if (bits == 4 && group_size == 256) {
            if (param_bf16) dispatch_esimd_mlx4_g256_smallm16_eager<true>(q, ap, wp, sp, bp, cp, M, N, K);
            else            dispatch_esimd_mlx4_g256_smallm16_eager<false>(q, ap, wp, sp, bp, cp, M, N, K);
            return;
        }
        dispatch_mlx_bits(bits, [&](auto bits_c) {
            if (param_bf16) dispatch_esimd_mlx_smallm16_eager<bits_c.value, true>(q, ap, wp, sp, bp, cp, M, N, K);
            else            dispatch_esimd_mlx_smallm16_eager<bits_c.value, false>(q, ap, wp, sp, bp, cp, M, N, K);
        });
        return;
    }

    if (esimd_mlx_gemm_128x128_eligible(A, W_packed, bits, group_size, M, N, K)) {
        const auto* ap = A.ptr<bf16>();
        const auto* wp = static_cast<const uint8_t*>(W_packed.data);
        const void* sp = scales.data;
        const void* bp = biases.data;
        auto* cp = C.ptr<bf16>();
        const int grid_m = (M + 127) / 128;
        const int grid_n = (N + 127) / 128;
        const int swizzle = mlx_choose_swizzle(grid_m, grid_n);
        const bool unguarded = ((M & 127) == 0) && ((N & 127) == 0) &&
                               ((reinterpret_cast<uintptr_t>(cp) & 63u) == 0);
        auto ndr = sycl::nd_range<1>(
            sycl::range<1>(static_cast<size_t>(grid_m) * grid_n * 32), sycl::range<1>(32));
        auto& q = ctx.sycl_queue();
        if (bits == 4 && group_size == 256) {
            auto launch128_g256 = [&](auto bf16_c) {
                if (unguarded) {
                    q.parallel_for(ndr, EsimdMlxGemm128x128UnguardedKernel<4, bf16_c.value, 256>{
                        ap, wp, sp, bp, cp, N, K, grid_n, swizzle});
                } else {
                    q.parallel_for(ndr, EsimdMlxGemm128x128GuardedKernel<4, bf16_c.value, 256>{
                        ap, wp, sp, bp, cp, M, N, K, grid_n, swizzle});
                }
            };
            if (param_bf16) launch128_g256(std::true_type{});
            else            launch128_g256(std::false_type{});
            return;
        }
        dispatch_mlx_bits(bits, [&](auto bits_c) {
            auto launch128 = [&](auto bf16_c) {
                if (unguarded) {
                    q.parallel_for(ndr, EsimdMlxGemm128x128UnguardedKernel<bits_c.value, bf16_c.value>{
                        ap, wp, sp, bp, cp, N, K, grid_n, swizzle});
                } else {
                    q.parallel_for(ndr, EsimdMlxGemm128x128GuardedKernel<bits_c.value, bf16_c.value>{
                        ap, wp, sp, bp, cp, M, N, K, grid_n, swizzle});
                }
            };
            if (param_bf16) launch128(std::true_type{});
            else            launch128(std::false_type{});
        });
        return;
    }

    if (esimd_mlx_gemm_eligible(group_size, M, N, K)) {
        const auto* ap = A.ptr<bf16>();
        const auto* wp = static_cast<const uint8_t*>(W_packed.data);
        const void* sp = scales.data;
        const void* bp = biases.data;
        auto* cp = C.ptr<bf16>();
        const size_t grid_m = static_cast<size_t>((M + kMlxBM - 1) / kMlxBM);
        const size_t grid_n = static_cast<size_t>((N + kMlxBN - 1) / kMlxBN);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(grid_m * grid_n * kMlxWG), sycl::range<1>(kMlxWG));
        auto& q = ctx.sycl_queue();
        dispatch_mlx_bits(bits, [&](auto bits_c) {
            if (param_bf16) q.parallel_for(ndr, EsimdMlxGemmDpaswKernel<bits_c.value, true>{ap, wp, sp, bp, cp, M, N, K});
            else            q.parallel_for(ndr, EsimdMlxGemmDpaswKernel<bits_c.value, false>{ap, wp, sp, bp, cp, M, N, K});
        });
        return;
    }

    // Generic fallback for non-64 group_size or unaligned K: run batched fallback GEMV.
    const auto* wp = static_cast<const uint8_t*>(W_packed.data);
    const void* sp = scales.data;
    const void* bp = biases.data;
    const auto* xp = A.ptr<bf16>();
    auto* yp = C.ptr<bf16>();
    const size_t wgs = static_cast<size_t>((N + 15) / 16);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 256), sycl::range<1>(256));
    auto& q = ctx.sycl_queue();
    dispatch_mlx_bits(bits, [&](auto bits_c) {
        if (param_bf16) q.parallel_for(ndr, GemvMlxAffineFallbackKernel<bits_c.value, true>{wp, sp, bp, xp, yp, N, K, group_size, M});
        else            q.parallel_for(ndr, GemvMlxAffineFallbackKernel<bits_c.value, false>{wp, sp, bp, xp, yp, N, K, group_size, M});
    });
}

void gemm_mlx_affine_gate_up_swiglu_bf16(Context& ctx,
                                         const TensorView& A,
                                         const TensorView& W_packed,
                                         const TensorView& scales,
                                         const TensorView& biases,
                                         const TensorView& C,
                                         int bits, int group_size) {
    int N2 = 0, K = 0;
    bool param_bf16 = false;
    validate_mlx_params(W_packed, scales, biases, bits, group_size, N2, K, param_bf16);
    if ((N2 & 1) != 0) {
        throw AurexException("gemm_mlx_affine_gate_up_swiglu_bf16 requires even W_packed rows (2*ff_dim)");
    }
    const int ff_dim = N2 / 2;
    if (!A.valid() || !C.valid() || A.dtype != DType::BF16 || C.dtype != DType::BF16 ||
        A.ndim != 2 || C.ndim != 2) {
        throw AurexException("gemm_mlx_affine_gate_up_swiglu_bf16 requires 2D BF16 A and C");
    }
    const int M = static_cast<int>(A.shape[0]);
    if (A.shape[1] != K || C.shape[0] != M || C.shape[1] != ff_dim) {
        throw AurexException("gemm_mlx_affine_gate_up_swiglu_bf16 A/C dimension mismatch");
    }
    if (M <= 4) {
        gemv_mlx_affine_gate_up_swiglu_bf16(ctx, W_packed, scales, biases, A, C, bits, group_size);
        return;
    }
    const auto* ap = A.ptr<bf16>();
    const auto* wp = static_cast<const uint8_t*>(W_packed.data);
    const void* sp = scales.data;
    const void* bp = biases.data;
    auto* cp = C.ptr<bf16>();
    auto& q = ctx.sycl_queue();
    if (esimd_mlx_smallm16_eligible(A, W_packed, bits, group_size, M, ff_dim, K)) {
        if (bits == 4 && group_size == 256) {
            if (param_bf16) launch_esimd_mlx4_g256_smallm16_gu_eager<true>(q, ap, wp, sp, bp, cp, M, ff_dim, K);
            else            launch_esimd_mlx4_g256_smallm16_gu_eager<false>(q, ap, wp, sp, bp, cp, M, ff_dim, K);
            return;
        }
        dispatch_mlx_bits(bits, [&](auto bits_c) {
            if (param_bf16) launch_esimd_mlx_smallm16_gu_eager<bits_c.value, true>(q, ap, wp, sp, bp, cp, M, ff_dim, K);
            else            launch_esimd_mlx_smallm16_gu_eager<bits_c.value, false>(q, ap, wp, sp, bp, cp, M, ff_dim, K);
        });
        return;
    }
    const size_t wgs = static_cast<size_t>((ff_dim + 15) / 16);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 256), sycl::range<1>(256));
    dispatch_mlx_bits(bits, [&](auto bits_c) {
        if (param_bf16) q.parallel_for(ndr, GemvMlxAffineGateUpFallbackKernel<bits_c.value, true>{wp, sp, bp, ap, cp, ff_dim, K, group_size, M});
        else            q.parallel_for(ndr, GemvMlxAffineGateUpFallbackKernel<bits_c.value, false>{wp, sp, bp, ap, cp, ff_dim, K, group_size, M});
    });
}

// ============================================================
// Native Level Zero Command List Appenders (for GraphBuilder)
// ============================================================

namespace detail {

std::string append_embedding_lookup_mlx_affine_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales, const TensorView& biases,
    const TensorView& token_ids, const TensorView& out,
    int bits, int group_size) {
    if (!cmd_list) throw AurexException("append_embedding_lookup_mlx_affine_bf16_l0: null cmd_list");
    int vocab = 0, K = 0;
    bool param_bf16 = false;
    validate_mlx_params(W_packed, scales, biases, bits, group_size, vocab, K, param_bf16);
    if (!token_ids.valid() || token_ids.dtype != DType::I32 ||
        !out.valid() || out.dtype != DType::BF16) {
        throw AurexException("append_embedding_lookup_mlx_affine_bf16_l0 requires valid I32 token_ids and BF16 out");
    }
    const int count = static_cast<int>(token_ids.numel());
    if (count <= 0 || out.numel() != static_cast<int64_t>(count) * K) {
        throw AurexException("append_embedding_lookup_mlx_affine_bf16_l0 output size mismatch");
    }
    const auto* wp = static_cast<const uint8_t*>(W_packed.data);
    const void* sp = scales.data;
    const void* bp = biases.data;
    const auto* ids = token_ids.ptr<int32_t>();
    auto* op = out.ptr<bf16>();

    return dispatch_mlx_bits(bits, [&](auto bits_c) -> std::string {
        auto launch = [&](auto bf16_c) -> std::string {
            const std::string key = "embed_mlx" + std::to_string(bits_c.value) +
                                    (bf16_c.value ? "_bf16" : "_f32");
            ze_kernel_handle_t zk =
                ctx.kernel_registry()
                    .get_or_load<EmbeddingLookupMlxAffineKernel<bits_c.value, bf16_c.value>>(ctx, key, 9)
                    .ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(wp), &wp), "embed_mlx arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(sp), &sp), "embed_mlx arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(bp), &bp), "embed_mlx arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(ids), &ids), "embed_mlx arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(op), &op), "embed_mlx arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(vocab), &vocab), "embed_mlx arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "embed_mlx arg6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(group_size), &group_size), "embed_mlx arg7");
            ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(count), &count), "embed_mlx arg8");
            ze_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(embed_mlx)");
            ze_group_count_t d{static_cast<uint32_t>(count), 1, 1};
            ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                     "append(embed_mlx)");
            return key;
        };
        return param_bf16 ? launch(std::true_type{}) : launch(std::false_type{});
    });
}

std::string append_gemv_mlx_affine_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales, const TensorView& biases,
    const TensorView& x, const TensorView& y,
    int bits, int group_size) {
    if (!cmd_list) throw AurexException("append_gemv_mlx_affine_bf16_l0: null cmd_list");
    int N = 0, K = 0;
    int param_fmt = 0;
    validate_mlx_params_fmt(W_packed, scales, biases, bits, group_size, N, K, param_fmt, true);
    if (!x.valid() || !y.valid() || x.dtype != DType::BF16 || y.dtype != DType::BF16 ||
        (x.ndim != 1 && x.ndim != 2)) {
        throw AurexException("append_gemv_mlx_affine_bf16_l0 requires valid 1D/2D BF16 x and BF16 y");
    }
    const int rows = (x.ndim == 1) ? 1 : static_cast<int>(x.shape[0]);
    const int x_cols = (x.ndim == 1) ? static_cast<int>(x.shape[0]) : static_cast<int>(x.shape[1]);
    if (rows <= 0 || x_cols != K || y.numel() != static_cast<int64_t>(rows) * N) {
        throw AurexException("append_gemv_mlx_affine_bf16_l0 x/y dimension mismatch");
    }
    const auto* wp = static_cast<const uint8_t*>(W_packed.data);
    const void* sp = scales.data;
    const void* bp = biases.data;
    const auto* xp = x.ptr<bf16>();
    auto* yp = y.ptr<bf16>();

    if (param_fmt == 2) {
        if (esimd_mlx_gemv_eligible(W_packed, scales, biases, x, 8, group_size, N, K, rows)) {
            switch (rows) {
                case 1: return dispatch_esimd_mlx8_gemv_l0<1, 2>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                case 2: return dispatch_esimd_mlx8_gemv_l0<2, 2>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                case 3: return dispatch_esimd_mlx8_gemv_l0<3, 2>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                case 4: return dispatch_esimd_mlx8_gemv_l0<4, 2>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                case 7: return dispatch_esimd_mlx8_gemv_l0<7, 2>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                case 8: return dispatch_esimd_mlx8_gemv_l0<8, 2>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
            }
        }
        if (esimd_mlx_smallm16_eligible(x, W_packed, 8, group_size, rows, N, K) && rows != 7 && rows != 8) {
            return dispatch_esimd_mlx_smallm16_l0<8, 2>(ctx, cmd_list, xp, wp, sp, bp, yp, rows, N, K);
        }
        return append_gemv_mlx_fallback_l0<8, 2>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K, group_size, rows);
    }

    const bool param_bf16 = (param_fmt == 1);

    if (esimd_mlx_gemv_eligible(W_packed, scales, biases, x, bits, group_size, N, K, rows)) {
        auto dispatch_r = [&](auto bf16_c) -> std::string {
            constexpr bool kBf16 = bf16_c.value;
            return dispatch_mlx_bits(bits, [&](auto bits_c) -> std::string {
                constexpr int kB = bits_c.value;
                if constexpr (kB == 4) {
                    if (group_size == 256) {
                        switch (rows) {
                            case 1: return dispatch_esimd_mlx4_gemv_l0<1, kBf16, 256>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                            case 2: return dispatch_esimd_mlx4_gemv_l0<2, kBf16, 256>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                            case 3: return dispatch_esimd_mlx4_gemv_l0<3, kBf16, 256>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                            case 4: return dispatch_esimd_mlx4_gemv_l0<4, kBf16, 256>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                            case 7: return dispatch_esimd_mlx4_gemv_l0<7, kBf16, 256>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                            case 8: return dispatch_esimd_mlx4_gemv_l0<8, kBf16, 256>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                        }
                    } else {
                        switch (rows) {
                            case 1: return dispatch_esimd_mlx4_gemv_l0<1, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                            case 2: return dispatch_esimd_mlx4_gemv_l0<2, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                            case 3: return dispatch_esimd_mlx4_gemv_l0<3, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                            case 4: return dispatch_esimd_mlx4_gemv_l0<4, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                            case 7: return dispatch_esimd_mlx4_gemv_l0<7, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                            case 8: return dispatch_esimd_mlx4_gemv_l0<8, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                        }
                    }
                } else if constexpr (kB == 8) {
                    switch (rows) {
                        case 1: return dispatch_esimd_mlx8_gemv_l0<1, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                        case 2: return dispatch_esimd_mlx8_gemv_l0<2, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                        case 3: return dispatch_esimd_mlx8_gemv_l0<3, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                        case 4: return dispatch_esimd_mlx8_gemv_l0<4, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                        case 7: return dispatch_esimd_mlx8_gemv_l0<7, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                        case 8: return dispatch_esimd_mlx8_gemv_l0<8, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                    }
                } else {
                    switch (rows) {
                        case 1: return dispatch_esimd_mlx_bit_gemv_l0<kB, 1, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                        case 2: return dispatch_esimd_mlx_bit_gemv_l0<kB, 2, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                        case 3: return dispatch_esimd_mlx_bit_gemv_l0<kB, 3, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                        case 4: return dispatch_esimd_mlx_bit_gemv_l0<kB, 4, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                        case 7: return dispatch_esimd_mlx_bit_gemv_l0<kB, 7, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                        case 8: return dispatch_esimd_mlx_bit_gemv_l0<kB, 8, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K);
                    }
                }
                return "";
            });
        };
        return param_bf16 ? dispatch_r(std::true_type{}) : dispatch_r(std::false_type{});
    }

    if (esimd_mlx_smallm16_eligible(x, W_packed, bits, group_size, rows, N, K) && rows != 7 && rows != 8) {
        if (bits == 4 && group_size == 256) {
            return param_bf16
                ? dispatch_esimd_mlx4_g256_smallm16_l0<true>(ctx, cmd_list, xp, wp, sp, bp, yp, rows, N, K)
                : dispatch_esimd_mlx4_g256_smallm16_l0<false>(ctx, cmd_list, xp, wp, sp, bp, yp, rows, N, K);
        }
        return dispatch_mlx_bits(bits, [&](auto bits_c) -> std::string {
            return param_bf16
                ? dispatch_esimd_mlx_smallm16_l0<bits_c.value, true>(ctx, cmd_list, xp, wp, sp, bp, yp, rows, N, K)
                : dispatch_esimd_mlx_smallm16_l0<bits_c.value, false>(ctx, cmd_list, xp, wp, sp, bp, yp, rows, N, K);
        });
    }

    return dispatch_mlx_bits(bits, [&](auto bits_c) -> std::string {
        return param_bf16
            ? append_gemv_mlx_fallback_l0<bits_c.value, true>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K, group_size, rows)
            : append_gemv_mlx_fallback_l0<bits_c.value, false>(ctx, cmd_list, wp, sp, bp, xp, yp, N, K, group_size, rows);
    });
}

std::string append_gemv_mlx_affine_gate_up_swiglu_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales, const TensorView& biases,
    const TensorView& x, const TensorView& y,
    int bits, int group_size) {
    if (!cmd_list) throw AurexException("append_gemv_mlx_affine_gate_up_swiglu_bf16_l0: null cmd_list");
    int N2 = 0, K = 0;
    bool param_bf16 = false;
    validate_mlx_params(W_packed, scales, biases, bits, group_size, N2, K, param_bf16);
    if ((N2 & 1) != 0) {
        throw AurexException("append_gemv_mlx_affine_gate_up_swiglu_bf16_l0 requires even W_packed rows");
    }
    const int ff_dim = N2 / 2;
    if (!x.valid() || !y.valid() || x.dtype != DType::BF16 || y.dtype != DType::BF16 ||
        (x.ndim != 1 && x.ndim != 2)) {
        throw AurexException("append_gemv_mlx_affine_gate_up_swiglu_bf16_l0 requires valid 1D/2D BF16 x and BF16 y");
    }
    const int rows = (x.ndim == 1) ? 1 : static_cast<int>(x.shape[0]);
    const int x_cols = (x.ndim == 1) ? static_cast<int>(x.shape[0]) : static_cast<int>(x.shape[1]);
    if (rows <= 0 || x_cols != K || y.numel() != static_cast<int64_t>(rows) * ff_dim) {
        throw AurexException("append_gemv_mlx_affine_gate_up_swiglu_bf16_l0 x/y dimension mismatch");
    }
    const auto* wp = static_cast<const uint8_t*>(W_packed.data);
    const void* sp = scales.data;
    const void* bp = biases.data;
    const auto* xp = x.ptr<bf16>();
    auto* yp = y.ptr<bf16>();

    if (esimd_mlx_gemv_eligible(W_packed, scales, biases, x, bits, group_size, ff_dim, K, rows)) {
        auto dispatch_r = [&](auto bf16_c) -> std::string {
            constexpr bool kBf16 = bf16_c.value;
            return dispatch_mlx_bits(bits, [&](auto bits_c) -> std::string {
                constexpr int kB = bits_c.value;
                if constexpr (kB == 4) {
                    if (group_size == 256) {
                        switch (rows) {
                            case 1: return dispatch_esimd_mlx4_gate_up_l0<1, kBf16, 256>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                            case 2: return dispatch_esimd_mlx4_gate_up_l0<2, kBf16, 256>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                            case 3: return dispatch_esimd_mlx4_gate_up_l0<3, kBf16, 256>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                            case 4: return dispatch_esimd_mlx4_gate_up_l0<4, kBf16, 256>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                            case 7: return dispatch_esimd_mlx4_gate_up_l0<7, kBf16, 256>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                            case 8: return dispatch_esimd_mlx4_gate_up_l0<8, kBf16, 256>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                        }
                    } else {
                        switch (rows) {
                            case 1: return dispatch_esimd_mlx4_gate_up_l0<1, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                            case 2: return dispatch_esimd_mlx4_gate_up_l0<2, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                            case 3: return dispatch_esimd_mlx4_gate_up_l0<3, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                            case 4: return dispatch_esimd_mlx4_gate_up_l0<4, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                            case 7: return dispatch_esimd_mlx4_gate_up_l0<7, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                            case 8: return dispatch_esimd_mlx4_gate_up_l0<8, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                        }
                    }
                } else if constexpr (kB == 8) {
                    switch (rows) {
                        case 1: return dispatch_esimd_mlx8_gate_up_l0<1, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                        case 2: return dispatch_esimd_mlx8_gate_up_l0<2, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                        case 3: return dispatch_esimd_mlx8_gate_up_l0<3, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                        case 4: return dispatch_esimd_mlx8_gate_up_l0<4, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                        case 7: return dispatch_esimd_mlx8_gate_up_l0<7, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                        case 8: return dispatch_esimd_mlx8_gate_up_l0<8, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                    }
                } else {
                    switch (rows) {
                        case 1: return dispatch_esimd_mlx_bit_gate_up_l0<kB, 1, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                        case 2: return dispatch_esimd_mlx_bit_gate_up_l0<kB, 2, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                        case 3: return dispatch_esimd_mlx_bit_gate_up_l0<kB, 3, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                        case 4: return dispatch_esimd_mlx_bit_gate_up_l0<kB, 4, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                        case 7: return dispatch_esimd_mlx_bit_gate_up_l0<kB, 7, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                        case 8: return dispatch_esimd_mlx_bit_gate_up_l0<kB, 8, kBf16>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K);
                    }
                }
                return "";
            });
        };
        return param_bf16 ? dispatch_r(std::true_type{}) : dispatch_r(std::false_type{});
    }

    if (esimd_mlx_smallm16_eligible(x, W_packed, bits, group_size, rows, ff_dim, K) && rows != 7 && rows != 8) {
        if (bits == 4 && group_size == 256) {
            return param_bf16
                ? launch_esimd_mlx4_g256_smallm16_gu_l0<true>(ctx, cmd_list, xp, wp, sp, bp, yp, rows, ff_dim, K)
                : launch_esimd_mlx4_g256_smallm16_gu_l0<false>(ctx, cmd_list, xp, wp, sp, bp, yp, rows, ff_dim, K);
        }
        return dispatch_mlx_bits(bits, [&](auto bits_c) -> std::string {
            return param_bf16
                ? launch_esimd_mlx_smallm16_gu_l0<bits_c.value, true>(ctx, cmd_list, xp, wp, sp, bp, yp, rows, ff_dim, K)
                : launch_esimd_mlx_smallm16_gu_l0<bits_c.value, false>(ctx, cmd_list, xp, wp, sp, bp, yp, rows, ff_dim, K);
        });
    }

    return dispatch_mlx_bits(bits, [&](auto bits_c) -> std::string {
        return param_bf16
            ? append_gate_up_mlx_fallback_l0<bits_c.value, true>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K, group_size, rows)
            : append_gate_up_mlx_fallback_l0<bits_c.value, false>(ctx, cmd_list, wp, sp, bp, xp, yp, ff_dim, K, group_size, rows);
    });
}

std::string append_gemm_mlx_affine_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& A, const TensorView& W_packed,
    const TensorView& scales, const TensorView& biases,
    const TensorView& C, int bits, int group_size) {
    if (!cmd_list) throw AurexException("append_gemm_mlx_affine_bf16_l0: null cmd_list");
    int N = 0, K = 0;
    int param_fmt = 0;
    validate_mlx_params_fmt(W_packed, scales, biases, bits, group_size, N, K, param_fmt, true);
    if (!A.valid() || !C.valid() || A.dtype != DType::BF16 || C.dtype != DType::BF16 ||
        A.ndim != 2 || C.ndim != 2) {
        throw AurexException("append_gemm_mlx_affine_bf16_l0 requires 2D BF16 A and C");
    }
    const int M = static_cast<int>(A.shape[0]);
    if (M <= 0 || A.shape[1] != K || C.shape[0] != M || C.shape[1] != N) {
        throw AurexException("append_gemm_mlx_affine_bf16_l0 A/C dimension mismatch");
    }
    if (M <= 4) {
        return append_gemv_mlx_affine_bf16_l0(ctx, cmd_list, W_packed, scales, biases, A, C, bits, group_size);
    }
    const auto* ap = A.ptr<bf16>();
    const auto* wp = static_cast<const uint8_t*>(W_packed.data);
    const void* sp = scales.data;
    const void* bp = biases.data;
    auto* cp = C.ptr<bf16>();
    if (param_fmt == 2) {
        if (esimd_mlx_smallm16_eligible(A, W_packed, 8, group_size, M, N, K)) {
            return dispatch_esimd_mlx_smallm16_l0<8, 2>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
        }
        if (esimd_mlx_gemm_128x128_eligible(A, W_packed, 8, group_size, M, N, K)) {
            const bool unguarded = ((M & 127) == 0) && ((N & 127) == 0) &&
                                   ((reinterpret_cast<uintptr_t>(cp) & 63u) == 0);
            if (unguarded) {
                return append_esimd_mlx_gemm_128x128_l0<8, 2, false>(
                    ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
            }
            return append_esimd_mlx_gemm_128x128_l0<8, 2, true>(
                ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
        }
        if (esimd_mlx_gemm_eligible(group_size, M, N, K)) {
            return append_esimd_mlx_gemm_l0<8, 2>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
        }
        return append_gemv_mlx_fallback_l0<8, 2>(ctx, cmd_list, wp, sp, bp, ap, cp, N, K, group_size, M);
    }
    const bool param_bf16 = (param_fmt == 1);
    if (esimd_mlx_smallm16_eligible(A, W_packed, bits, group_size, M, N, K)) {
        if (bits == 4 && group_size == 256) {
            return param_bf16
                ? dispatch_esimd_mlx4_g256_smallm16_l0<true>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K)
                : dispatch_esimd_mlx4_g256_smallm16_l0<false>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
        }
        return dispatch_mlx_bits(bits, [&](auto bits_c) -> std::string {
            return param_bf16
                ? dispatch_esimd_mlx_smallm16_l0<bits_c.value, true>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K)
                : dispatch_esimd_mlx_smallm16_l0<bits_c.value, false>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
        });
    }
    if (esimd_mlx_gemm_128x128_eligible(A, W_packed, bits, group_size, M, N, K)) {
        const bool unguarded = ((M & 127) == 0) && ((N & 127) == 0) &&
                               ((reinterpret_cast<uintptr_t>(cp) & 63u) == 0);
        if (bits == 4 && group_size == 256) {
            auto launch128_g256_l0 = [&](auto bf16_c) -> std::string {
                if (unguarded) {
                    return append_esimd_mlx_gemm_128x128_l0<4, bf16_c.value, false, 256>(
                        ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
                }
                return append_esimd_mlx_gemm_128x128_l0<4, bf16_c.value, true, 256>(
                    ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
            };
            return param_bf16 ? launch128_g256_l0(std::true_type{}) : launch128_g256_l0(std::false_type{});
        }
        return dispatch_mlx_bits(bits, [&](auto bits_c) -> std::string {
            auto launch128_l0 = [&](auto bf16_c) -> std::string {
                if (unguarded) {
                    return append_esimd_mlx_gemm_128x128_l0<bits_c.value, bf16_c.value, false>(
                        ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
                }
                return append_esimd_mlx_gemm_128x128_l0<bits_c.value, bf16_c.value, true>(
                    ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
            };
            return param_bf16 ? launch128_l0(std::true_type{}) : launch128_l0(std::false_type{});
        });
    }
    if (esimd_mlx_gemm_eligible(group_size, M, N, K)) {
        return dispatch_mlx_bits(bits, [&](auto bits_c) -> std::string {
            return param_bf16
                ? append_esimd_mlx_gemm_l0<bits_c.value, true>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K)
                : append_esimd_mlx_gemm_l0<bits_c.value, false>(ctx, cmd_list, ap, wp, sp, bp, cp, M, N, K);
        });
    }
    return dispatch_mlx_bits(bits, [&](auto bits_c) -> std::string {
        return param_bf16
            ? append_gemv_mlx_fallback_l0<bits_c.value, true>(ctx, cmd_list, wp, sp, bp, ap, cp, N, K, group_size, M)
            : append_gemv_mlx_fallback_l0<bits_c.value, false>(ctx, cmd_list, wp, sp, bp, ap, cp, N, K, group_size, M);
    });
}

std::string append_gemm_mlx_affine_gate_up_swiglu_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& A, const TensorView& W_packed,
    const TensorView& scales, const TensorView& biases,
    const TensorView& C, int bits, int group_size) {
    if (!cmd_list) throw AurexException("append_gemm_mlx_affine_gate_up_swiglu_bf16_l0: null cmd_list");
    int N2 = 0, K = 0;
    bool param_bf16 = false;
    validate_mlx_params(W_packed, scales, biases, bits, group_size, N2, K, param_bf16);
    if ((N2 & 1) != 0) {
        throw AurexException("append_gemm_mlx_affine_gate_up_swiglu_bf16_l0 requires even W_packed rows");
    }
    const int ff_dim = N2 / 2;
    if (!A.valid() || !C.valid() || A.dtype != DType::BF16 || C.dtype != DType::BF16 ||
        A.ndim != 2 || C.ndim != 2) {
        throw AurexException("append_gemm_mlx_affine_gate_up_swiglu_bf16_l0 requires 2D BF16 A and C");
    }
    const int M = static_cast<int>(A.shape[0]);
    if (M <= 0 || A.shape[1] != K || C.shape[0] != M || C.shape[1] != ff_dim) {
        throw AurexException("append_gemm_mlx_affine_gate_up_swiglu_bf16_l0 A/C dimension mismatch");
    }
    if (M <= 4) {
        return append_gemv_mlx_affine_gate_up_swiglu_bf16_l0(
            ctx, cmd_list, W_packed, scales, biases, A, C, bits, group_size);
    }
    const auto* ap = A.ptr<bf16>();
    const auto* wp = static_cast<const uint8_t*>(W_packed.data);
    const void* sp = scales.data;
    const void* bp = biases.data;
    auto* cp = C.ptr<bf16>();
    if (esimd_mlx_smallm16_eligible(A, W_packed, bits, group_size, M, ff_dim, K)) {
        if (bits == 4 && group_size == 256) {
            return param_bf16
                ? launch_esimd_mlx4_g256_smallm16_gu_l0<true>(ctx, cmd_list, ap, wp, sp, bp, cp, M, ff_dim, K)
                : launch_esimd_mlx4_g256_smallm16_gu_l0<false>(ctx, cmd_list, ap, wp, sp, bp, cp, M, ff_dim, K);
        }
        return dispatch_mlx_bits(bits, [&](auto bits_c) -> std::string {
            return param_bf16
                ? launch_esimd_mlx_smallm16_gu_l0<bits_c.value, true>(ctx, cmd_list, ap, wp, sp, bp, cp, M, ff_dim, K)
                : launch_esimd_mlx_smallm16_gu_l0<bits_c.value, false>(ctx, cmd_list, ap, wp, sp, bp, cp, M, ff_dim, K);
        });
    }
    return dispatch_mlx_bits(bits, [&](auto bits_c) -> std::string {
        return param_bf16
            ? append_gate_up_mlx_fallback_l0<bits_c.value, true>(ctx, cmd_list, wp, sp, bp, ap, cp, ff_dim, K, group_size, M)
            : append_gate_up_mlx_fallback_l0<bits_c.value, false>(ctx, cmd_list, wp, sp, bp, ap, cp, ff_dim, K, group_size, M);
    });
}

} // namespace detail

// =========================================================================
// MLX 4-bit (group_size=64, BF16 scales/biases) Hyper-Connection & MoE Ops
// =========================================================================

namespace {

template <int StaticRows>
struct EsimdHcDecodeDownInjectMlx4Kernel {
    static constexpr int kRowsPerWg = 1;
    static constexpr int kKSplit = 8;
    static constexpr int kWg = kRowsPerWg * kKSplit; // 8
    static constexpr int kSlmBytes = kWg * StaticRows * 4;

    const bf16* N;
    const uint8_t* w_down_packed;
    const bf16* s_down;
    const bf16* b_down;
    const bf16* w_inject;
    bf16* act;
    float* inj;
    int lowrank;
    int group_dim;
    int groups;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int k_tid = lid;
        const int row = static_cast<int>(it.get_group(0));
        const int total_rows = lowrank + (w_inject != nullptr ? groups : 0);
        const bool valid_row = (row < total_rows);

        const int k_dim = groups * group_dim;
        const int total_blks = k_dim >> 8; // 256 elements = 128B packed 4-bit = 4 groups of 64
        const int b_per_t = (total_blks + kKSplit - 1) / kKSplit;
        const int b_start = k_tid * b_per_t;
        const int b_end = std::min(total_blks, b_start + b_per_t);

        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_x64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

        if (valid_row && b_start < b_end) {
            const bool is_inject = (row >= lowrank);
            if (!is_inject) {
                const uint8_t* w_row = w_down_packed + static_cast<size_t>(row) * (k_dim >> 1);
                const int num_sc = k_dim >> 6;
                const size_t sc_row_off = static_cast<size_t>(row) * num_sc;
                constexpr esimd::properties props_p8{
                    esimd::alignment<8>,
                    esimd::cache_hint_L1<esimd::cache_hint::cached>,
                    esimd::cache_hint_L2<esimd::cache_hint::cached>};

                auto process_256 = [&](esimd_simd<uint8_t, 128> w128, int k_base,
                                       esimd_simd<float, 4> sc4,
                                       esimd_simd<float, 4> bi4) SYCL_ESIMD_FUNCTION {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const float sc = sc4[g];
                        const float bi = bi4[g];
                        const esimd_simd<uint8_t, 32> wb = w128.template select<32, 1>(g * 32).read();
                        const esimd_simd<float, 32> we = esimd::convert<float>(wb & uint8_t(0x0F)) * sc + bi;
                        const esimd_simd<float, 32> wo = esimd::convert<float>(wb >> uint8_t(4)) * sc + bi;
                        const int k_off = k_base + (g << 6);
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            auto xu = esimd::block_load<uint32_t, 32>(
                                reinterpret_cast<const uint32_t*>(N + static_cast<size_t>(r) * k_dim + k_off), props_x64);
                            auto x64 = xu.template bit_cast_view<bf16>();
                            acc[r] += we * esimd::convert<float>(x64.template select<32, 2>(0).read()) +
                                      wo * esimd::convert<float>(x64.template select<32, 2>(1).read());
                        }
                    }
                };

                if ((k_dim & 511) == 0 && (k_dim >> 9) >= kKSplit) {
                    const int blks256 = k_dim >> 9;
                    const int b2_per_t = (blks256 + kKSplit - 1) / kKSplit;
                    const int b2_start = k_tid * b2_per_t;
                    const int b2_end = std::min(blks256, b2_start + b2_per_t);
                    auto load_w256 = [&](int b_idx) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 256> {
                        auto u = esimd::block_load<uint32_t, 64>(
                            reinterpret_cast<const uint32_t*>(w_row + (b_idx << 8)), props_w64);
                        return u.template bit_cast_view<uint8_t>().read();
                    };
                    auto load_p8 = [&](const bf16* p, int b_idx) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 8> {
                        return esimd::convert<float>(
                            esimd::block_load<bf16, 8>(p + sc_row_off + static_cast<size_t>(b_idx << 3), props_p8));
                    };
                    if (b2_start < b2_end) {
                        auto w_cur = load_w256(b2_start);
                        auto s_cur = load_p8(s_down, b2_start);
                        auto bi_cur = load_p8(b_down, b2_start);
                        for (int b = b2_start; b < b2_end - 1; ++b) {
                            auto w_nxt = load_w256(b + 1);
                            auto s_nxt = load_p8(s_down, b + 1);
                            auto bi_nxt = load_p8(b_down, b + 1);
                            process_256(w_cur.template select<128, 1>(0).read(), b << 9,
                                        s_cur.template select<4, 1>(0).read(), bi_cur.template select<4, 1>(0).read());
                            process_256(w_cur.template select<128, 1>(128).read(), (b << 9) + 256,
                                        s_cur.template select<4, 1>(4).read(), bi_cur.template select<4, 1>(4).read());
                            w_cur = w_nxt; s_cur = s_nxt; bi_cur = bi_nxt;
                        }
                        const int lb = b2_end - 1;
                        process_256(w_cur.template select<128, 1>(0).read(), lb << 9,
                                    s_cur.template select<4, 1>(0).read(), bi_cur.template select<4, 1>(0).read());
                        process_256(w_cur.template select<128, 1>(128).read(), (lb << 9) + 256,
                                    s_cur.template select<4, 1>(4).read(), bi_cur.template select<4, 1>(4).read());
                    }
                } else {
                    auto load_w128 = [&](int b_idx) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 128> {
                        auto u = esimd::block_load<uint32_t, 32>(
                            reinterpret_cast<const uint32_t*>(w_row + (b_idx << 7)), props_w64);
                        return u.template bit_cast_view<uint8_t>().read();
                    };
                    auto load_p4 = [&](const bf16* p, int b_idx) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
                        const uint64_t raw = *reinterpret_cast<const uint64_t*>(p + sc_row_off + static_cast<size_t>(b_idx << 2));
                        esimd_simd<uint64_t, 1> u(raw);
                        return esimd::convert<float>(u.template bit_cast_view<bf16>().read());
                    };
                    esimd_simd<uint8_t, 128> w_cur = load_w128(b_start);
                    for (int b = b_start; b < b_end - 1; ++b) {
                        esimd_simd<uint8_t, 128> w_nxt = load_w128(b + 1);
                        process_256(w_cur, b << 8, load_p4(s_down, b), load_p4(b_down, b));
                        w_cur = w_nxt;
                    }
                    process_256(w_cur, (b_end - 1) << 8, load_p4(s_down, b_end - 1), load_p4(b_down, b_end - 1));
                }
            } else {
                const bf16* w_row = w_inject + static_cast<size_t>(row - lowrank) * k_dim;
                for (int b = b_start; b < b_end; ++b) {
                    const int k_base = b << 8;
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int k_off = k_base + (half << 7);
                        auto wu = esimd::block_load<uint32_t, 64>(
                            reinterpret_cast<const uint32_t*>(w_row + k_off), props_w64);
                        auto w128 = wu.template bit_cast_view<bf16>();
                        const esimd_simd<float, 32> w0 = esimd::convert<float>(w128.template select<32, 1>(0).read());
                        const esimd_simd<float, 32> w1 = esimd::convert<float>(w128.template select<32, 1>(32).read());
                        const esimd_simd<float, 32> w2 = esimd::convert<float>(w128.template select<32, 1>(64).read());
                        const esimd_simd<float, 32> w3 = esimd::convert<float>(w128.template select<32, 1>(96).read());
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            auto xu = esimd::block_load<uint32_t, 64>(
                                reinterpret_cast<const uint32_t*>(N + static_cast<size_t>(r) * k_dim + k_off), props_x64);
                            auto x128 = xu.template bit_cast_view<bf16>();
                            acc[r] += w0 * esimd::convert<float>(x128.template select<32, 1>(0).read());
                            acc[r] += w1 * esimd::convert<float>(x128.template select<32, 1>(32).read());
                            acc[r] += w2 * esimd::convert<float>(x128.template select<32, 1>(64).read());
                            acc[r] += w3 * esimd::convert<float>(x128.template select<32, 1>(96).read());
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            const float s = reduce_simd32(acc[r]);
            esimd::slm_scalar_store<float>(static_cast<uint32_t>((r * kKSplit + k_tid) * 4), s);
        }
        esimd::barrier();

        if (valid_row && k_tid == 0) {
            const bool is_inject = (row >= lowrank);
            const float inv_groups = 1.0f / static_cast<float>(groups);
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                esimd_simd<float, 8> p8 = esimd::slm_block_load<float, 8>(static_cast<uint32_t>(r * kKSplit * 4));
                esimd_simd<float, 4> p4 = p8.template select<4, 1>(0) + p8.template select<4, 1>(4);
                const float total = (float(p4[0]) + float(p4[1])) + (float(p4[2]) + float(p4[3]));
                const float v = static_cast<float>(bf16(total)) * inv_groups;
                const float s = 1.0f / (1.0f + esimd::exp(-v));
                if (is_inject) {
                    inj[static_cast<size_t>(r) * groups + (row - lowrank)] = 2.0f * s;
                } else {
                    act[static_cast<size_t>(r) * lowrank + row] = bf16(v * s);
                }
            }
        }
    }
};

template <int StaticRows, int Lowrank>
struct EsimdHcDecodeUpMixMlx4Kernel {
    static constexpr int kDimsPerWg = 16;
    static constexpr int kHalfSplits = 2;
    static constexpr int kWg = kDimsPerWg * kHalfSplits; // 32
    static constexpr int kLowrank = Lowrank;
    static constexpr int kHalfLowrank = Lowrank / 2;
    static constexpr int kChunks = Lowrank / 64; // 4 (R=256) or 5 (R=320)
    static constexpr int kGroups = 4;
    static constexpr int kSlmBytes = kDimsPerWg * StaticRows * 4;

    const bf16* act;
    const uint8_t* w_up_packed;
    const bf16* s_up;
    const bf16* b_up;
    const bf16* N;
    bf16* x;
    int group_dim;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int local_d = lid >> 1;
        const int half = lid & 1;
        const int d = static_cast<int>(it.get_group(0)) * kDimsPerWg + local_d;
        const bool valid = (d < group_dim);

        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_a16{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        float mixed[StaticRows];
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) mixed[r] = 0.0f;

        if (valid) {
            esimd_simd<bf16, 64> a_chunks[StaticRows][kChunks];
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                const bf16* a_row = act + static_cast<size_t>(r) * kLowrank;
#pragma unroll
                for (int c = 0; c < kChunks; ++c) {
                    a_chunks[r][c] = esimd::block_load<bf16, 64>(a_row + c * 64, props_a16);
                }
            }

            const size_t n_row_stride = static_cast<size_t>(kGroups) * group_dim;
            const int g_base = half * 2;

            if constexpr (Lowrank == 256) {
                // Prefetch BOTH streams' 128B packed weights + scales/biases in parallel.
                const size_t w_idx0 = static_cast<size_t>(g_base + 0) * group_dim + d;
                const size_t w_idx1 = static_cast<size_t>(g_base + 1) * group_dim + d;
                auto wu_g0 = esimd::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(w_up_packed + w_idx0 * kHalfLowrank), props_w64);
                auto wu_g1 = esimd::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(w_up_packed + w_idx1 * kHalfLowrank), props_w64);
                const uint64_t sr0 = *reinterpret_cast<const uint64_t*>(s_up + w_idx0 * kChunks);
                const uint64_t sr1 = *reinterpret_cast<const uint64_t*>(s_up + w_idx1 * kChunks);
                const uint64_t br0 = *reinterpret_cast<const uint64_t*>(b_up + w_idx0 * kChunks);
                const uint64_t br1 = *reinterpret_cast<const uint64_t*>(b_up + w_idx1 * kChunks);
                esimd_simd<uint64_t, 1> us0(sr0), us1(sr1), ub0(br0), ub1(br1);
                esimd_simd<float, 4> sc4_g0 = esimd::convert<float>(us0.template bit_cast_view<bf16>().read());
                esimd_simd<float, 4> sc4_g1 = esimd::convert<float>(us1.template bit_cast_view<bf16>().read());
                esimd_simd<float, 4> bi4_g0 = esimd::convert<float>(ub0.template bit_cast_view<bf16>().read());
                esimd_simd<float, 4> bi4_g1 = esimd::convert<float>(ub1.template bit_cast_view<bf16>().read());

                auto run_stream = [&](esimd_simd<uint32_t, 32>& wu,
                                      const esimd_simd<float, 4>& sc4,
                                      const esimd_simd<float, 4>& bi4,
                                      size_t w_row_idx) SYCL_ESIMD_FUNCTION {
                    auto w128 = wu.template bit_cast_view<uint8_t>();
                    esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float sc = sc4[c];
                        const float bi = bi4[c];
                        const esimd_simd<uint8_t, 32> wb = w128.template select<32, 1>(c * 32).read();
                        const esimd_simd<float, 32> we = esimd::convert<float>(wb & uint8_t(0x0F)) * sc + bi;
                        const esimd_simd<float, 32> wo = esimd::convert<float>(wb >> uint8_t(4)) * sc + bi;
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            acc[r] += we * esimd::convert<float>(a_chunks[r][c].template select<32, 2>(0).read()) +
                                      wo * esimd::convert<float>(a_chunks[r][c].template select<32, 2>(1).read());
                        }
                    }
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        const float dot = reduce_simd32(acc[r]);
                        const float u = static_cast<float>(bf16(dot));
                        const float m = static_cast<float>(bf16(1.0f / (1.0f + esimd::exp(-u))));
                        mixed[r] += m * static_cast<float>(N[static_cast<size_t>(r) * n_row_stride + w_row_idx]);
                    }
                };
                run_stream(wu_g0, sc4_g0, bi4_g0, w_idx0);
                run_stream(wu_g1, sc4_g1, bi4_g1, w_idx1);
            } else {
#pragma unroll
                for (int gi = 0; gi < 2; ++gi) {
                    const int g = g_base + gi;
                    const size_t w_row_idx = static_cast<size_t>(g) * group_dim + d;
                    const uint8_t* w_row = w_up_packed + w_row_idx * kHalfLowrank;
                    const size_t s_row_off = w_row_idx * kChunks;
                    esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

                    auto wu0 = esimd::block_load<uint32_t, 32>(
                        reinterpret_cast<const uint32_t*>(w_row));
                    auto w0_128 = wu0.template bit_cast_view<uint8_t>();
                    esimd_simd<float, 4> sc4, bi4;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        sc4[c] = static_cast<float>(s_up[s_row_off + c]);
                        bi4[c] = static_cast<float>(b_up[s_row_off + c]);
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float sc = sc4[c];
                        const float bi = bi4[c];
                        const esimd_simd<uint8_t, 32> wb = w0_128.template select<32, 1>(c * 32).read();
                        const esimd_simd<float, 32> we = esimd::convert<float>(wb & uint8_t(0x0F)) * sc + bi;
                        const esimd_simd<float, 32> wo = esimd::convert<float>(wb >> uint8_t(4)) * sc + bi;
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            acc[r] += we * esimd::convert<float>(a_chunks[r][c].template select<32, 2>(0).read()) +
                                      wo * esimd::convert<float>(a_chunks[r][c].template select<32, 2>(1).read());
                        }
                    }

                    auto wu1 = esimd::block_load<uint32_t, 8>(
                        reinterpret_cast<const uint32_t*>(w_row + 128));
                    const esimd_simd<uint8_t, 32> wb4 = wu1.template bit_cast_view<uint8_t>().read();
                    const float sc4_last = static_cast<float>(s_up[s_row_off + 4]);
                    const float bi4_last = static_cast<float>(b_up[s_row_off + 4]);
                    const esimd_simd<float, 32> we4 = esimd::convert<float>(wb4 & uint8_t(0x0F)) * sc4_last + bi4_last;
                    const esimd_simd<float, 32> wo4 = esimd::convert<float>(wb4 >> uint8_t(4)) * sc4_last + bi4_last;
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        acc[r] += we4 * esimd::convert<float>(a_chunks[r][4].template select<32, 2>(0).read()) +
                                  wo4 * esimd::convert<float>(a_chunks[r][4].template select<32, 2>(1).read());
                        const float dot = reduce_simd32(acc[r]);
                        const float u = static_cast<float>(bf16(dot));
                        const float m = static_cast<float>(bf16(1.0f / (1.0f + esimd::exp(-u))));
                        mixed[r] += m * static_cast<float>(N[static_cast<size_t>(r) * n_row_stride + w_row_idx]);
                    }
                }
            }
        }

        if (half == 1) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                esimd::slm_scalar_store<float>(
                    static_cast<uint32_t>((local_d * StaticRows + r) * 4), mixed[r]);
            }
        }
        esimd::barrier();

        if (valid && half == 0) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                const float other = esimd::slm_scalar_load<float>(
                    static_cast<uint32_t>((local_d * StaticRows + r) * 4));
                x[static_cast<size_t>(r) * group_dim + d] = bf16((mixed[r] + other) * 0.25f);
            }
        }
    }
};

// Shared pure-ALU MLX 4-bit Gate+Up+SwiGLU inner compute for one expert row.
// hidden must be a multiple of 256; uses 256B loads when hidden % 512 == 0.
SYCL_ESIMD_FUNCTION inline void run_mlx4_gate_up_row(
    const MoeMlx4SlotDesc& slot,
    const bf16* token_x,
    bf16* out_elem,
    int row,
    int hidden,
    int intermediate) {
    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    const uint8_t* gu_base = reinterpret_cast<const uint8_t*>(slot.gate_up_weight);
    const int half_k = hidden >> 1;
    const int groups_per_row = hidden >> 6;
    const uint8_t* gw_row = gu_base + static_cast<size_t>(row) * half_k;
    const uint8_t* uw_row = gu_base + static_cast<size_t>(row + intermediate) * half_k;
    const bf16* gs_row = slot.gate_up_scales + static_cast<size_t>(row) * groups_per_row;
    const bf16* gb_row = slot.gate_up_biases + static_cast<size_t>(row) * groups_per_row;
    const bf16* us_row = slot.gate_up_scales + static_cast<size_t>(row + intermediate) * groups_per_row;
    const bf16* ub_row = slot.gate_up_biases + static_cast<size_t>(row + intermediate) * groups_per_row;

    esimd_simd<float, 32> g_acc(0.0f);
    esimd_simd<float, 32> u_acc(0.0f);

    auto load_bf16_4 = [](const bf16* p) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
        const uint64_t raw = *reinterpret_cast<const uint64_t*>(p);
        esimd_simd<uint64_t, 1> u(raw);
        return esimd::convert<float>(u.template bit_cast_view<bf16>().read());
    };

    auto process_256 = [&](esimd_simd<uint8_t, 128> gwb,
                           esimd_simd<uint8_t, 128> uwb,
                           int k_base,
                           esimd_simd<float, 4> gsc4,
                           esimd_simd<float, 4> gbi4,
                           esimd_simd<float, 4> usc4,
                           esimd_simd<float, 4> ubi4) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k = k_base + (sub << 6);
            const float gsc = gsc4[sub];
            const float gbi = gbi4[sub];
            const float usc = usc4[sub];
            const float ubi = ubi4[sub];

            esimd_simd<bf16, 64> x64 = esimd::block_load<bf16, 64>(token_x + k, props_x64);
            const esimd_simd<float, 32> xe = esimd::convert<float>(x64.template select<32, 2>(0).read());
            const esimd_simd<float, 32> xo = esimd::convert<float>(x64.template select<32, 2>(1).read());

            const esimd_simd<uint8_t, 32> gr = gwb.template select<32, 1>(sub * 32).read();
            const esimd_simd<float, 32> gwe = esimd::convert<float>(gr & uint8_t(0x0F)) * gsc + gbi;
            const esimd_simd<float, 32> gwo = esimd::convert<float>(gr >> uint8_t(4)) * gsc + gbi;
            g_acc += gwe * xe + gwo * xo;

            const esimd_simd<uint8_t, 32> ur = uwb.template select<32, 1>(sub * 32).read();
            const esimd_simd<float, 32> uwe = esimd::convert<float>(ur & uint8_t(0x0F)) * usc + ubi;
            const esimd_simd<float, 32> uwo = esimd::convert<float>(ur >> uint8_t(4)) * usc + ubi;
            u_acc += uwe * xe + uwo * xo;
        }
    };

    if (hidden == 2048) {
        constexpr esimd::properties props_p8{
            esimd::alignment<8>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        esimd_simd<bf16, 32> gs_all = esimd::block_load<bf16, 32>(gs_row, props_p8);
        esimd_simd<bf16, 32> gb_all = esimd::block_load<bf16, 32>(gb_row, props_p8);
        esimd_simd<bf16, 32> us_all = esimd::block_load<bf16, 32>(us_row, props_p8);
        esimd_simd<bf16, 32> ub_all = esimd::block_load<bf16, 32>(ub_row, props_p8);
        auto load_w256 = [&](const uint8_t* base, int blk) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 256> {
            auto u = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(base + (blk << 8)), props_w64);
            return u.template bit_cast_view<uint8_t>().read();
        };
        auto gw_cur = load_w256(gw_row, 0);
        auto uw_cur = load_w256(uw_row, 0);
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            auto gw_nxt = load_w256(gw_row, b + 1);
            auto uw_nxt = load_w256(uw_row, b + 1);
            const int g0 = b << 3;
            process_256(gw_cur.template select<128, 1>(0).read(),
                        uw_cur.template select<128, 1>(0).read(), b << 9,
                        esimd::convert<float>(gs_all.template select<4, 1>(g0).read()),
                        esimd::convert<float>(gb_all.template select<4, 1>(g0).read()),
                        esimd::convert<float>(us_all.template select<4, 1>(g0).read()),
                        esimd::convert<float>(ub_all.template select<4, 1>(g0).read()));
            process_256(gw_cur.template select<128, 1>(128).read(),
                        uw_cur.template select<128, 1>(128).read(), (b << 9) + 256,
                        esimd::convert<float>(gs_all.template select<4, 1>(g0 + 4).read()),
                        esimd::convert<float>(gb_all.template select<4, 1>(g0 + 4).read()),
                        esimd::convert<float>(us_all.template select<4, 1>(g0 + 4).read()),
                        esimd::convert<float>(ub_all.template select<4, 1>(g0 + 4).read()));
            gw_cur = gw_nxt;
            uw_cur = uw_nxt;
        }
        process_256(gw_cur.template select<128, 1>(0).read(),
                    uw_cur.template select<128, 1>(0).read(), 3 << 9,
                    esimd::convert<float>(gs_all.template select<4, 1>(24).read()),
                    esimd::convert<float>(gb_all.template select<4, 1>(24).read()),
                    esimd::convert<float>(us_all.template select<4, 1>(24).read()),
                    esimd::convert<float>(ub_all.template select<4, 1>(24).read()));
        process_256(gw_cur.template select<128, 1>(128).read(),
                    uw_cur.template select<128, 1>(128).read(), (3 << 9) + 256,
                    esimd::convert<float>(gs_all.template select<4, 1>(28).read()),
                    esimd::convert<float>(gb_all.template select<4, 1>(28).read()),
                    esimd::convert<float>(us_all.template select<4, 1>(28).read()),
                    esimd::convert<float>(ub_all.template select<4, 1>(28).read()));
    } else if ((hidden & 511) == 0) {
        const int num_blks = hidden >> 9; // 512 elems = 256B packed
        auto load_w256 = [&](const uint8_t* base, int blk) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 256> {
            auto u = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(base + (blk << 8)), props_w64);
            return u.template bit_cast_view<uint8_t>().read();
        };
        auto gw_cur = load_w256(gw_row, 0);
        auto uw_cur = load_w256(uw_row, 0);
        for (int b = 0; b < num_blks - 1; ++b) {
            auto gw_nxt = load_w256(gw_row, b + 1);
            auto uw_nxt = load_w256(uw_row, b + 1);
            const int g0 = b << 3;
            process_256(gw_cur.template select<128, 1>(0).read(),
                        uw_cur.template select<128, 1>(0).read(), b << 9,
                        load_bf16_4(gs_row + g0), load_bf16_4(gb_row + g0),
                        load_bf16_4(us_row + g0), load_bf16_4(ub_row + g0));
            process_256(gw_cur.template select<128, 1>(128).read(),
                        uw_cur.template select<128, 1>(128).read(), (b << 9) + 256,
                        load_bf16_4(gs_row + g0 + 4), load_bf16_4(gb_row + g0 + 4),
                        load_bf16_4(us_row + g0 + 4), load_bf16_4(ub_row + g0 + 4));
            gw_cur = gw_nxt;
            uw_cur = uw_nxt;
        }
        const int lb = num_blks - 1;
        const int lg0 = lb << 3;
        process_256(gw_cur.template select<128, 1>(0).read(),
                    uw_cur.template select<128, 1>(0).read(), lb << 9,
                    load_bf16_4(gs_row + lg0), load_bf16_4(gb_row + lg0),
                    load_bf16_4(us_row + lg0), load_bf16_4(ub_row + lg0));
        process_256(gw_cur.template select<128, 1>(128).read(),
                    uw_cur.template select<128, 1>(128).read(), (lb << 9) + 256,
                    load_bf16_4(gs_row + lg0 + 4), load_bf16_4(gb_row + lg0 + 4),
                    load_bf16_4(us_row + lg0 + 4), load_bf16_4(ub_row + lg0 + 4));
    } else {
        const int num_blks = hidden >> 8; // 256 elems = 128B packed
        auto load_w128 = [&](const uint8_t* base, int blk) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 128> {
            auto u = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(base + (blk << 7)), props_w64);
            return u.template bit_cast_view<uint8_t>().read();
        };
        auto gw_cur = load_w128(gw_row, 0);
        auto uw_cur = load_w128(uw_row, 0);
        for (int b = 0; b < num_blks - 1; ++b) {
            auto gw_nxt = load_w128(gw_row, b + 1);
            auto uw_nxt = load_w128(uw_row, b + 1);
            const int g0 = b << 2;
            process_256(gw_cur, uw_cur, b << 8,
                        load_bf16_4(gs_row + g0), load_bf16_4(gb_row + g0),
                        load_bf16_4(us_row + g0), load_bf16_4(ub_row + g0));
            gw_cur = gw_nxt;
            uw_cur = uw_nxt;
        }
        const int lb = num_blks - 1;
        const int lg0 = lb << 2;
        process_256(gw_cur, uw_cur, lb << 8,
                    load_bf16_4(gs_row + lg0), load_bf16_4(gb_row + lg0),
                    load_bf16_4(us_row + lg0), load_bf16_4(ub_row + lg0));
    }

    const float gsum = reduce_simd32(g_acc);
    const float usum = reduce_simd32(u_acc);
    const float sig = 1.0f / (1.0f + esimd::exp(-gsum));
    *out_elem = bf16((gsum * sig) * usum);
}

// Shared pure-ALU MLX 4-bit Down projection for 4 consecutive output rows (zero SLM!).
SYCL_ESIMD_FUNCTION inline void run_mlx4_down_quad(
    const MoeMlx4SlotDesc& slot,
    const bf16* in_h,
    float* out_dst,
    int row0,
    int intermediate) {
    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    const uint8_t* dw_base = reinterpret_cast<const uint8_t*>(slot.down_weight) +
                             static_cast<size_t>(row0) * (intermediate >> 1);
    const int half_k = intermediate >> 1;
    const int blocks_per_row = intermediate >> 6;
    const bf16* ds_base = slot.down_scales + static_cast<size_t>(row0) * blocks_per_row;
    const bf16* db_base = slot.down_biases + static_cast<size_t>(row0) * blocks_per_row;

    if (intermediate == 512) {
        constexpr esimd::properties props_p8{
            esimd::alignment<8>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        esimd_simd<float, 32> sc32 = esimd::convert<float>(esimd::block_load<bf16, 32>(ds_base, props_p8));
        esimd_simd<float, 32> bi32 = esimd::convert<float>(esimd::block_load<bf16, 32>(db_base, props_p8));

        // Load all 512 bf16 inputs once in 4 x 256B coalesced sends (32 GRFs).
        auto load_h128 = [&](int off) SYCL_ESIMD_FUNCTION -> esimd_simd<bf16, 128> {
            auto u = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(in_h + off), props_x64);
            return u.template bit_cast_view<bf16>().read();
        };
        esimd_simd<bf16, 128> h0 = load_h128(0);
        esimd_simd<bf16, 128> h1 = load_h128(128);
        esimd_simd<bf16, 128> h2 = load_h128(256);
        esimd_simd<bf16, 128> h3 = load_h128(384);

        auto load_row256 = [&](int r) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 256> {
            auto u = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(r) * 256), props_w64);
            return u.template bit_cast_view<uint8_t>().read();
        };

        auto eval_row = [&](esimd_simd<uint8_t, 256>& wr, int r) SYCL_ESIMD_FUNCTION -> float {
            const int sb = r * 8;
            esimd_simd<float, 32> acc(0.0f);
            auto step128 = [&](esimd_simd<bf16, 128>& hx, int pair_idx) SYCL_ESIMD_FUNCTION {
                const int g0 = pair_idx * 2;
                const int g1 = g0 + 1;
                const float s0 = sc32[sb + g0], z0 = bi32[sb + g0];
                const float s1 = sc32[sb + g1], z1 = bi32[sb + g1];
                esimd_simd<uint8_t, 32> b0 = wr.template select<32, 1>(g0 * 32).read();
                esimd_simd<uint8_t, 32> b1 = wr.template select<32, 1>(g1 * 32).read();
                acc += (esimd::convert<float>(b0 & uint8_t(0x0F)) * s0 + z0) *
                           esimd::convert<float>(hx.template select<32, 2>(0).read()) +
                       (esimd::convert<float>(b0 >> uint8_t(4)) * s0 + z0) *
                           esimd::convert<float>(hx.template select<32, 2>(1).read());
                acc += (esimd::convert<float>(b1 & uint8_t(0x0F)) * s1 + z1) *
                           esimd::convert<float>(hx.template select<32, 2>(64).read()) +
                       (esimd::convert<float>(b1 >> uint8_t(4)) * s1 + z1) *
                           esimd::convert<float>(hx.template select<32, 2>(65).read());
            };
            step128(h0, 0);
            step128(h1, 1);
            step128(h2, 2);
            step128(h3, 3);
            return reduce_simd32(acc);
        };

        esimd_simd<float, 4> out4;
        auto w_cur = load_row256(0);
        auto w_nxt = load_row256(1);
        out4[0] = eval_row(w_cur, 0);
        w_cur = load_row256(2);
        out4[1] = eval_row(w_nxt, 1);
        w_nxt = load_row256(3);
        out4[2] = eval_row(w_cur, 2);
        out4[3] = eval_row(w_nxt, 3);
        esimd::block_store<float, 4>(out_dst, out4);
        return;
    }

    esimd_simd<float, 32> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
    const int num_steps = intermediate >> 7; // 128 elems = 2 groups of 64 = 64B packed
    for (int s = 0; s < num_steps; ++s) {
        const int k_base = s << 7;
        esimd_simd<bf16, 64> x0_64 = esimd::block_load<bf16, 64>(in_h + k_base, props_x64);
        esimd_simd<bf16, 64> x1_64 = esimd::block_load<bf16, 64>(in_h + k_base + 64, props_x64);
        const esimd_simd<float, 32> x0e = esimd::convert<float>(x0_64.template select<32, 2>(0).read());
        const esimd_simd<float, 32> x0o = esimd::convert<float>(x0_64.template select<32, 2>(1).read());
        const esimd_simd<float, 32> x1e = esimd::convert<float>(x1_64.template select<32, 2>(0).read());
        const esimd_simd<float, 32> x1o = esimd::convert<float>(x1_64.template select<32, 2>(1).read());

        auto wu0 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(0) * half_k + (k_base >> 1)), props_w64);
        auto wu1 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(1) * half_k + (k_base >> 1)), props_w64);
        auto wu2 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(2) * half_k + (k_base >> 1)), props_w64);
        auto wu3 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(3) * half_k + (k_base >> 1)), props_w64);

        auto step_row = [&](esimd_simd<float, 32> cur_acc, size_t soff,
                            esimd_simd<uint32_t, 16> wu) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 32> {
            const float sc0 = static_cast<float>(ds_base[soff + 0]);
            const float bi0 = static_cast<float>(db_base[soff + 0]);
            const float sc1 = static_cast<float>(ds_base[soff + 1]);
            const float bi1 = static_cast<float>(db_base[soff + 1]);
            esimd_simd<uint8_t, 64> wb = wu.template bit_cast_view<uint8_t>().read();
            const esimd_simd<uint8_t, 32> b0 = wb.template select<32, 1>(0).read();
            const esimd_simd<uint8_t, 32> b1 = wb.template select<32, 1>(32).read();
            cur_acc += (esimd::convert<float>(b0 & uint8_t(0x0F)) * sc0 + bi0) * x0e +
                       (esimd::convert<float>(b0 >> uint8_t(4)) * sc0 + bi0) * x0o;
            cur_acc += (esimd::convert<float>(b1 & uint8_t(0x0F)) * sc1 + bi1) * x1e +
                       (esimd::convert<float>(b1 >> uint8_t(4)) * sc1 + bi1) * x1o;
            return cur_acc;
        };

        acc0 = step_row(acc0, static_cast<size_t>(0) * blocks_per_row + (s << 1), wu0);
        acc1 = step_row(acc1, static_cast<size_t>(1) * blocks_per_row + (s << 1), wu1);
        acc2 = step_row(acc2, static_cast<size_t>(2) * blocks_per_row + (s << 1), wu2);
        acc3 = step_row(acc3, static_cast<size_t>(3) * blocks_per_row + (s << 1), wu3);
    }

    esimd_simd<float, 4> out4;
    out4[0] = reduce_simd32(acc0);
    out4[1] = reduce_simd32(acc1);
    out4[2] = reduce_simd32(acc2);
    out4[3] = reduce_simd32(acc3);
    esimd::block_store<float, 4>(out_dst, out4);
}

struct EsimdMoeMlx4GateUpSwigluKernel {
    static constexpr int kWg = 32;

    const MoeMlx4SlotDesc* slots;
    const int* selected;
    const int* token_ids;
    const bf16* x;
    bf16* h;
    int num_experts;
    int hidden;
    int intermediate;
    int slot_capacity;
    int max_tokens;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int global_row = static_cast<int>(it.get_global_linear_id());
        const int total_rows = num_experts * intermediate;
        if (global_row >= total_rows) return;
        const int expert_idx = global_row / intermediate;
        const int row = global_row % intermediate;
        const int slot_idx = selected ? selected[expert_idx] : expert_idx;
        if (slot_idx < 0 || (slot_capacity > 0 && slot_idx >= slot_capacity)) return;
        const int token = token_ids ? token_ids[expert_idx] : 0;
        if (token < 0 || (max_tokens > 0 && token >= max_tokens)) return;
        const MoeMlx4SlotDesc slot = slots[slot_idx];
        if (!slot.gate_up_weight || !slot.gate_up_scales || !slot.gate_up_biases) return;
        run_mlx4_gate_up_row(slot, x + static_cast<size_t>(token) * hidden,
                             h + static_cast<size_t>(global_row), row, hidden, intermediate);
    }
};

struct EsimdMoeMlx4DownToRankF32Kernel {
    static constexpr int kWg = 32;

    const MoeMlx4SlotDesc* slots;
    const int* selected;
    const int* ranks;
    const int* token_ids;
    const bf16* h;
    float* down_acc;
    int num_experts;
    int top_k;
    int intermediate;
    int hidden;
    int slot_capacity;
    int max_tokens;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int row_quads_per_exp = hidden >> 2;
        const int global_quad = static_cast<int>(it.get_global_linear_id());
        if (global_quad >= num_experts * row_quads_per_exp) return;
        const int expert_idx = global_quad / row_quads_per_exp;
        const int row0 = (global_quad % row_quads_per_exp) << 2;
        const int slot_idx = selected ? selected[expert_idx] : expert_idx;
        if (slot_idx < 0 || (slot_capacity > 0 && slot_idx >= slot_capacity)) return;
        const int token = token_ids ? token_ids[expert_idx] : 0;
        if (token < 0 || (max_tokens > 0 && token >= max_tokens)) return;
        const int rank = ranks ? ranks[expert_idx] : expert_idx;
        if (rank < 0 || rank >= top_k) return;
        const MoeMlx4SlotDesc slot = slots[slot_idx];
        if (!slot.down_weight || !slot.down_scales || !slot.down_biases) return;
        float* dst = down_acc + (static_cast<size_t>(token) * top_k + rank) * hidden + row0;
        run_mlx4_down_quad(slot, h + static_cast<size_t>(expert_idx) * intermediate,
                           dst, row0, intermediate);
    }
};

struct EsimdMoeMlx4GateUpSwigluRoutedKernel {
    static constexpr int kWg = 32;

    const MoeMlx4SlotDesc* resident_slots;
    const int* layer_slot_map;
    const int* router_ids;
    const bf16* x;
    bf16* h;
    int num_tokens;
    int top_k;
    int hidden;
    int intermediate;
    int total_experts;
    int slot_capacity;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int wg_row0 = static_cast<int>(it.get_group(0)) * kWg;
        const int global_row = wg_row0 + lid;
        const int total_slots = num_tokens * top_k;
        const bool aligned_exp = ((intermediate & (kWg - 1)) == 0);
        const int expert_idx = aligned_exp ? (wg_row0 / intermediate) : (global_row / intermediate);
        if (expert_idx >= total_slots) return;
        const int exp_id = router_ids[expert_idx];
        if (exp_id < 0 || (total_experts > 0 && exp_id >= total_experts)) return;
        const int slot_idx = layer_slot_map[exp_id];
        if (slot_idx < 0 || (slot_capacity > 0 && slot_idx >= slot_capacity)) return;
        const int row = global_row - expert_idx * intermediate;
        const int token = expert_idx / top_k;
        const MoeMlx4SlotDesc slot = resident_slots[slot_idx];
        if (!slot.gate_up_weight || !slot.gate_up_scales || !slot.gate_up_biases) return;
        run_mlx4_gate_up_row(slot, x + static_cast<size_t>(token) * hidden,
                             h + static_cast<size_t>(global_row), row, hidden, intermediate);
    }
};

struct EsimdMoeMlx4DownToRankRoutedF32Kernel {
    static constexpr int kWg = 32;

    const MoeMlx4SlotDesc* resident_slots;
    const int* layer_slot_map;
    const int* router_ids;
    const bf16* h;
    float* down_acc;
    int num_tokens;
    int top_k;
    int intermediate;
    int hidden;
    int total_experts;
    int slot_capacity;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int row_quads_per_exp = hidden >> 2;
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int wg_quad0 = static_cast<int>(it.get_group(0)) * kWg;
        const int global_quad = wg_quad0 + lid;
        const int total_slots = num_tokens * top_k;
        const bool aligned_exp = ((row_quads_per_exp & (kWg - 1)) == 0);
        const int expert_idx = aligned_exp ? (wg_quad0 / row_quads_per_exp) : (global_quad / row_quads_per_exp);
        if (expert_idx >= total_slots) return;
        const int exp_id = router_ids[expert_idx];
        if (exp_id < 0 || (total_experts > 0 && exp_id >= total_experts)) return;
        const int slot_idx = layer_slot_map[exp_id];
        if (slot_idx < 0 || (slot_capacity > 0 && slot_idx >= slot_capacity)) return;
        const int row0 = (global_quad - expert_idx * row_quads_per_exp) << 2;
        const MoeMlx4SlotDesc slot = resident_slots[slot_idx];
        if (!slot.down_weight || !slot.down_scales || !slot.down_biases) return;
        float* dst = down_acc + static_cast<size_t>(expert_idx) * hidden + row0;
        run_mlx4_down_quad(slot, h + static_cast<size_t>(expert_idx) * intermediate,
                           dst, row0, intermediate);
    }
};

template <int StaticRows>
std::string append_hc_down_mlx4_l0_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* N, const uint8_t* w_down_packed, const bf16* s_down, const bf16* b_down,
    const bf16* w_inject, bf16* act, float* inj,
    int lowrank, int group_dim, int groups) {
    using K = EsimdHcDecodeDownInjectMlx4Kernel<StaticRows>;
    const std::string key = "esimd_hc_down_mlx4_r" + std::to_string(StaticRows);
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 10).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(N), &N), "hc_down_mlx4 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(w_down_packed), &w_down_packed), "hc_down_mlx4 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(s_down), &s_down), "hc_down_mlx4 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(b_down), &b_down), "hc_down_mlx4 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(w_inject), &w_inject), "hc_down_mlx4 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(act), &act), "hc_down_mlx4 arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(inj), &inj), "hc_down_mlx4 arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(lowrank), &lowrank), "hc_down_mlx4 arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(group_dim), &group_dim), "hc_down_mlx4 arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(groups), &groups), "hc_down_mlx4 arg9");
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(hc_down_mlx4)");
    const uint32_t wgs = static_cast<uint32_t>(lowrank + (w_inject != nullptr ? groups : 0));
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(hc_down_mlx4)");
    return key;
}

template <int StaticRows, int Lowrank>
std::string append_hc_up_mlx4_l0_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* act, const uint8_t* w_up_packed, const bf16* s_up, const bf16* b_up,
    const bf16* N, bf16* x, int group_dim) {
    using K = EsimdHcDecodeUpMixMlx4Kernel<StaticRows, Lowrank>;
    const std::string key = "esimd_hc_up_mlx4_r" + std::to_string(StaticRows) + "_lr" + std::to_string(Lowrank);
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 7).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(act), &act), "hc_up_mlx4 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(w_up_packed), &w_up_packed), "hc_up_mlx4 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(s_up), &s_up), "hc_up_mlx4 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(b_up), &b_up), "hc_up_mlx4 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "hc_up_mlx4 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(x), &x), "hc_up_mlx4 arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(group_dim), &group_dim), "hc_up_mlx4 arg6");
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(hc_up_mlx4)");
    const uint32_t wgs = static_cast<uint32_t>((group_dim + K::kDimsPerWg - 1) / K::kDimsPerWg);
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(hc_up_mlx4)");
    return key;
}

} // namespace

void hc_decode_down_inject_mlx4_bf16(
    Context& ctx,
    const bf16* N,
    const void* w_down_packed,
    const bf16* s_down,
    const bf16* b_down,
    const bf16* w_inject,
    bf16* act,
    float* inj,
    int lowrank,
    int group_dim,
    int groups,
    int rows) {
    if (!N || !w_down_packed || !s_down || !b_down || !act ||
        (w_inject != nullptr && inj == nullptr) ||
        lowrank <= 0 || group_dim <= 0 || groups <= 0 || ((groups * group_dim) % 256) != 0 ||
        rows < 1 || rows > 4 ||
        ((reinterpret_cast<uintptr_t>(N) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(w_down_packed) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(s_down) & 7u) != 0) ||
        ((reinterpret_cast<uintptr_t>(b_down) & 7u) != 0) ||
        (w_inject != nullptr && ((reinterpret_cast<uintptr_t>(w_inject) & 63u) != 0))) {
        throw AurexException("hc_decode_down_inject_mlx4_bf16: invalid args or alignment");
    }
    const auto* wp = static_cast<const uint8_t*>(w_down_packed);
    const size_t wgs = static_cast<size_t>(lowrank + (w_inject != nullptr ? groups : 0));
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 8), sycl::range<1>(8));
    auto& q = ctx.sycl_queue();
    switch (rows) {
        case 1: q.parallel_for(ndr, EsimdHcDecodeDownInjectMlx4Kernel<1>{N, wp, s_down, b_down, w_inject, act, inj, lowrank, group_dim, groups}); break;
        case 2: q.parallel_for(ndr, EsimdHcDecodeDownInjectMlx4Kernel<2>{N, wp, s_down, b_down, w_inject, act, inj, lowrank, group_dim, groups}); break;
        case 3: q.parallel_for(ndr, EsimdHcDecodeDownInjectMlx4Kernel<3>{N, wp, s_down, b_down, w_inject, act, inj, lowrank, group_dim, groups}); break;
        case 4: q.parallel_for(ndr, EsimdHcDecodeDownInjectMlx4Kernel<4>{N, wp, s_down, b_down, w_inject, act, inj, lowrank, group_dim, groups}); break;
    }
}

sycl::event hc_decode_up_mix_mlx4_bf16(
    Context& ctx,
    const bf16* act,
    const void* w_up_packed,
    const bf16* s_up,
    const bf16* b_up,
    const bf16* N,
    bf16* x,
    int lowrank,
    int group_dim,
    int groups,
    int rows) {
    const bool up_aligned =
        ((reinterpret_cast<uintptr_t>(act) & 15u) == 0) &&
        (lowrank == 256
             ? (((reinterpret_cast<uintptr_t>(w_up_packed) & 63u) == 0) &&
                ((reinterpret_cast<uintptr_t>(s_up) & 7u) == 0) &&
                ((reinterpret_cast<uintptr_t>(b_up) & 7u) == 0))
             : ((reinterpret_cast<uintptr_t>(w_up_packed) & 15u) == 0));
    if (!act || !w_up_packed || !s_up || !b_up || !N || !x ||
        (lowrank != 256 && lowrank != 320) || groups != 4 || group_dim <= 0 ||
        rows < 1 || rows > 4 || !up_aligned) {
        throw AurexException("hc_decode_up_mix_mlx4_bf16: invalid args or alignment");
    }
    const auto* wp = static_cast<const uint8_t*>(w_up_packed);
    const size_t wgs = static_cast<size_t>((group_dim + 15) / 16);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32));
    auto& q = ctx.sycl_queue();
    if (lowrank == 256) {
        switch (rows) {
            case 1: return q.parallel_for(ndr, EsimdHcDecodeUpMixMlx4Kernel<1, 256>{act, wp, s_up, b_up, N, x, group_dim});
            case 2: return q.parallel_for(ndr, EsimdHcDecodeUpMixMlx4Kernel<2, 256>{act, wp, s_up, b_up, N, x, group_dim});
            case 3: return q.parallel_for(ndr, EsimdHcDecodeUpMixMlx4Kernel<3, 256>{act, wp, s_up, b_up, N, x, group_dim});
            case 4: return q.parallel_for(ndr, EsimdHcDecodeUpMixMlx4Kernel<4, 256>{act, wp, s_up, b_up, N, x, group_dim});
        }
    } else {
        switch (rows) {
            case 1: return q.parallel_for(ndr, EsimdHcDecodeUpMixMlx4Kernel<1, 320>{act, wp, s_up, b_up, N, x, group_dim});
            case 2: return q.parallel_for(ndr, EsimdHcDecodeUpMixMlx4Kernel<2, 320>{act, wp, s_up, b_up, N, x, group_dim});
            case 3: return q.parallel_for(ndr, EsimdHcDecodeUpMixMlx4Kernel<3, 320>{act, wp, s_up, b_up, N, x, group_dim});
            case 4: return q.parallel_for(ndr, EsimdHcDecodeUpMixMlx4Kernel<4, 320>{act, wp, s_up, b_up, N, x, group_dim});
        }
    }
    throw AurexException("hc_decode_up_mix_mlx4_bf16: unreachable");
}

sycl::event moe_mlx4_gate_up_swiglu_bf16(
    Context& ctx,
    const MoeMlx4SlotDesc* slots,
    const int* selected,
    const int* token_ids,
    const bf16* x,
    bf16* h,
    int num_experts,
    int hidden,
    int intermediate,
    const sycl::event* dep_event,
    int slot_capacity,
    int max_tokens) {
    if (!slots || !x || !h || num_experts <= 0 || hidden <= 0 || intermediate <= 0 ||
        (hidden % 256) != 0 || (intermediate % 32) != 0 ||
        slot_capacity < 0 || max_tokens < 0 ||
        ((reinterpret_cast<uintptr_t>(x) & 63u) != 0)) {
        throw AurexException("moe_mlx4_gate_up_swiglu_bf16: invalid args or alignment");
    }
    const size_t total_rows = static_cast<size_t>(num_experts) * intermediate;
    const size_t wgs = (total_rows + 31) / 32;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32));
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(ndr, EsimdMoeMlx4GateUpSwigluKernel{
            slots, selected, token_ids, x, h, num_experts, hidden, intermediate, slot_capacity, max_tokens});
    });
}

sycl::event moe_mlx4_down_to_rank_f32(
    Context& ctx,
    const MoeMlx4SlotDesc* slots,
    const int* selected,
    const int* ranks,
    const int* token_ids,
    const bf16* h,
    float* down_acc,
    int num_experts,
    int top_k,
    int intermediate,
    int hidden,
    const sycl::event* dep_event,
    int slot_capacity,
    int max_tokens) {
    if (!slots || !h || !down_acc || num_experts <= 0 || top_k <= 0 ||
        intermediate <= 0 || hidden <= 0 || (intermediate % 128) != 0 || (hidden % 128) != 0 ||
        slot_capacity < 0 || max_tokens < 0 ||
        ((reinterpret_cast<uintptr_t>(h) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(down_acc) & 15u) != 0)) {
        throw AurexException("moe_mlx4_down_to_rank_f32: invalid args or alignment");
    }
    const size_t total_quads = static_cast<size_t>(num_experts) * (hidden >> 2);
    const size_t wgs = (total_quads + 31) / 32;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32));
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(ndr, EsimdMoeMlx4DownToRankF32Kernel{
            slots, selected, ranks, token_ids, h, down_acc, num_experts, top_k, intermediate, hidden, slot_capacity, max_tokens});
    });
}

sycl::event moe_mlx4_gate_up_swiglu_routed_bf16(
    Context& ctx,
    const MoeMlx4SlotDesc* resident_slots,
    const int* layer_slot_map,
    const int* router_ids,
    const bf16* x,
    bf16* h,
    int num_tokens,
    int top_k,
    int hidden,
    int intermediate,
    int total_experts,
    int slot_capacity) {
    if (!resident_slots || !layer_slot_map || !router_ids || !x || !h ||
        num_tokens <= 0 || top_k <= 0 || hidden <= 0 || intermediate <= 0 ||
        (hidden % 256) != 0 || (intermediate % 32) != 0 ||
        total_experts < 0 || slot_capacity < 0 ||
        ((reinterpret_cast<uintptr_t>(x) & 63u) != 0)) {
        throw AurexException("moe_mlx4_gate_up_swiglu_routed_bf16: invalid args or alignment");
    }
    const size_t total_rows = static_cast<size_t>(num_tokens) * top_k * intermediate;
    const size_t wgs = (total_rows + 31) / 32;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32));
    return ctx.sycl_queue().parallel_for(ndr, EsimdMoeMlx4GateUpSwigluRoutedKernel{
        resident_slots, layer_slot_map, router_ids, x, h, num_tokens, top_k, hidden, intermediate, total_experts, slot_capacity});
}

sycl::event moe_mlx4_down_to_rank_routed_f32(
    Context& ctx,
    const MoeMlx4SlotDesc* resident_slots,
    const int* layer_slot_map,
    const int* router_ids,
    const bf16* h,
    float* down_acc,
    int num_tokens,
    int top_k,
    int intermediate,
    int hidden,
    int total_experts,
    int slot_capacity) {
    if (!resident_slots || !layer_slot_map || !router_ids || !h || !down_acc ||
        num_tokens <= 0 || top_k <= 0 || intermediate <= 0 || hidden <= 0 ||
        (intermediate % 128) != 0 || (hidden % 128) != 0 ||
        total_experts < 0 || slot_capacity < 0 ||
        ((reinterpret_cast<uintptr_t>(h) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(down_acc) & 15u) != 0)) {
        throw AurexException("moe_mlx4_down_to_rank_routed_f32: invalid args or alignment");
    }
    const size_t total_quads = static_cast<size_t>(num_tokens) * top_k * (hidden >> 2);
    const size_t wgs = (total_quads + 31) / 32;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32));
    return ctx.sycl_queue().parallel_for(ndr, EsimdMoeMlx4DownToRankRoutedF32Kernel{
        resident_slots, layer_slot_map, router_ids, h, down_acc, num_tokens, top_k, intermediate, hidden, total_experts, slot_capacity});
}

// =========================================================================
// 7. Online-Dequant MLX 4-bit Grouped XMX Prefill MoE Kernels (GRF256, 12 KB SLM)
//    Zero BF16 dequantization buffer: reads packed MLX4 weights + BF16 scales/biases
//    directly from MoeMlx4SlotDesc[num_experts] and stages VNNI BF16 into 12 KB SLM.
// =========================================================================

// Shared online-dequant MLX4 grouped XMX body:
//   - IsSwiglu == true : BM=64, OutBN=64 (64 Gate + 64 Up = 128 cols), BK=64, BF16 SwiGLU Out[rows, I]
//   - IsSwiglu == false: BM=64, BN=128 (Down projection), BK=64, F32 Out[rows, N]
template <bool IsSwiglu>
SYCL_ESIMD_FUNCTION inline void esimd_grouped_mlx4_xmx_body(
    sycl::nd_item<1> it,
    const bf16* A,
    const MoeMlx4SlotDesc* slots,
    const int32_t* offsets,
    void* Out_ptr,
    int num_experts,
    int total_tokens,
    int OutDim,
    int K) {
    constexpr int kBM = 64;
    constexpr int kTileOut = IsSwiglu ? 64 : 128;
    constexpr int kDpasK = 16;
    constexpr int kBNtiles = 16;                         // 16 x 8 = 128 weight rows
    constexpr int kBOpBytes = 256;                       // 16 * 8 * 2 B
    constexpr int kABufBytes = kBM * kDpasK * 2;         // 2048 B
    constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 4096 B
    constexpr int kStageBytes = kABufBytes + kBBufBytes; // 6144 B
    constexpr int kSlmBytes = 2 * kStageBytes;           // 12288 B (12 KB)

    esimd::slm_init<kSlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id()); // 0..31
    const int grid_n = OutDim / kTileOut;
    const int max_m_tiles = (total_tokens / kBM) + num_experts;
    const int m_tile_idx = gid / grid_n;
    const int bn = gid - m_tile_idx * grid_n;
    if (m_tile_idx >= max_m_tiles) return;

    int tile_acc = 0;
    int expert_id = -1;
    int local_bm = 0;
    int e_start = 0;
    int e_end = 0;
    for (int e = 0; e < num_experts; ++e) {
        int s = offsets[e];
        int t = offsets[e + 1];
        if (s < 0) s = 0;
        if (s > total_tokens) s = total_tokens;
        if (t < s) t = s;
        if (t > total_tokens) t = total_tokens;
        const int cnt = t - s;
        const int tiles = (cnt > 0) ? ((cnt + kBM - 1) / kBM) : 0;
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

    const int row_base = e_start + local_bm * kBM;
    const int n_base = bn * kTileOut;
    const int nk = K >> 6; // group_size == 64

    const MoeMlx4SlotDesc slot = slots[expert_id];
    const uint32_t* w_base = IsSwiglu ? slot.gate_up_weight : slot.down_weight;
    const bf16* s_base = IsSwiglu ? slot.gate_up_scales : slot.down_scales;
    const bf16* b_base = IsSwiglu ? slot.gate_up_biases : slot.down_biases;
    if (!w_base || !s_base || !b_base) return;

    const int tid_m = tid >> 3;    // 0..3 (each owns 16 rows = 2 M-blocks)
    const int tid_n = tid & 7;     // 0..7
    const int lane_half = tid & 1; // 0..1
    const int a_read_off0 = tid_m * 512 + lane_half * 128;
    const int a_read_off1 = a_read_off0 + 256;

    const int b_ntile = tid >> 1;  // 0..15
    const int b_half = tid & 1;    // 0..1
    int b_col0 = 0;
    if constexpr (IsSwiglu) {
        const int b_is_up = b_ntile >> 3;
        const int b_sub = b_ntile & 7;
        b_col0 = (b_is_up ? OutDim : 0) + n_base + b_sub * 8 + b_half * 4;
    } else {
        b_col0 = n_base + b_ntile * 8 + b_half * 4;
    }
    const int b_slm_tile_base = kABufBytes + b_ntile * kBOpBytes + b_half * 16;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t w_word_stride = static_cast<size_t>(K >> 3); // 4-bit: K/8 u32 per row
    const size_t num_groups = static_cast<size_t>(nk);

    const uint16_t* a_u16 = reinterpret_cast<const uint16_t*>(A);
    const int r0 = row_base + tid * 2;
    const int r1 = r0 + 1;
    const bool r0_ok = (r0 < e_end);
    const bool r1_ok = (r1 < e_end);
    const uint16_t* a_ptr0 = a_u16 + static_cast<size_t>(r0) * k_stride;
    const uint16_t* a_ptr1 = a_u16 + static_cast<size_t>(r1) * k_stride;

    const uint32_t* w_ptr0 = w_base + static_cast<size_t>(b_col0 + 0) * w_word_stride;
    const uint32_t* w_ptr1 = w_base + static_cast<size_t>(b_col0 + 1) * w_word_stride;
    const uint32_t* w_ptr2 = w_base + static_cast<size_t>(b_col0 + 2) * w_word_stride;
    const uint32_t* w_ptr3 = w_base + static_cast<size_t>(b_col0 + 3) * w_word_stride;

    const size_t p_row0 = static_cast<size_t>(b_col0 + 0) * num_groups;
    const size_t p_row1 = static_cast<size_t>(b_col0 + 1) * num_groups;
    const size_t p_row2 = static_cast<size_t>(b_col0 + 2) * num_groups;
    const size_t p_row3 = static_cast<size_t>(b_col0 + 3) * num_groups;

    constexpr esimd::properties props_a16{
        esimd::alignment<16>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w32{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<uint16_t, 64> a0, a1, na0, na1;
    esimd_simd<uint32_t, 8> w0, w1, w2, w3, nw0, nw1, nw2, nw3;
    float sc0, sc1, sc2, sc3, nsc0, nsc1, nsc2, nsc3;
    float bi0, bi1, bi2, bi3, nbi0, nbi1, nbi2, nbi3;

    auto load_a = [&](int kt, esimd_simd<uint16_t, 64>& d0, esimd_simd<uint16_t, 64>& d1) SYCL_ESIMD_FUNCTION {
        const size_t k_off = static_cast<size_t>(kt) << 6;
        d0 = r0_ok ? esimd::block_load<uint16_t, 64>(a_ptr0 + k_off, props_a16) : esimd_simd<uint16_t, 64>(0);
        d1 = r1_ok ? esimd::block_load<uint16_t, 64>(a_ptr1 + k_off, props_a16) : esimd_simd<uint16_t, 64>(0);
    };

    auto load_w = [&](int kt,
                      esimd_simd<uint32_t, 8>& d0, esimd_simd<uint32_t, 8>& d1,
                      esimd_simd<uint32_t, 8>& d2, esimd_simd<uint32_t, 8>& d3,
                      float& c0, float& c1, float& c2, float& c3,
                      float& z0, float& z1, float& z2, float& z3) SYCL_ESIMD_FUNCTION {
        const size_t w_off = static_cast<size_t>(kt) << 3;
        d0 = esimd::block_load<uint32_t, 8>(w_ptr0 + w_off, props_w32);
        d1 = esimd::block_load<uint32_t, 8>(w_ptr1 + w_off, props_w32);
        d2 = esimd::block_load<uint32_t, 8>(w_ptr2 + w_off, props_w32);
        d3 = esimd::block_load<uint32_t, 8>(w_ptr3 + w_off, props_w32);
        c0 = static_cast<float>(s_base[p_row0 + kt]);
        c1 = static_cast<float>(s_base[p_row1 + kt]);
        c2 = static_cast<float>(s_base[p_row2 + kt]);
        c3 = static_cast<float>(s_base[p_row3 + kt]);
        z0 = static_cast<float>(b_base[p_row0 + kt]);
        z1 = static_cast<float>(b_base[p_row1 + kt]);
        z2 = static_cast<float>(b_base[p_row2 + kt]);
        z3 = static_cast<float>(b_base[p_row3 + kt]);
    };

    auto store_k16 = [&](int buf, auto ks_c) SYCL_ESIMD_FUNCTION {
        constexpr int ks = ks_c.value;
        const int base = buf * kStageBytes;
        const int ak_off = ks * 16;
        esimd_simd<uint16_t, 32> ak;
        ak.template select<16, 1>(0)  = a0.template select<16, 1>(ak_off);
        ak.template select<16, 1>(16) = a1.template select<16, 1>(ak_off);
        esimd::slm_block_store<uint16_t, 32>(base + tid * 64, ak);

        constexpr int wb_off = ks * 8;
        auto b0 = w0.template bit_cast_view<uint8_t>();
        auto b1 = w1.template bit_cast_view<uint8_t>();
        auto b2 = w2.template bit_cast_view<uint8_t>();
        auto b3 = w3.template bit_cast_view<uint8_t>();
        esimd_simd<uint8_t, 32> raw32;
        raw32.template select<8, 1>(0)  = b0.template select<8, 1>(wb_off);
        raw32.template select<8, 1>(8)  = b1.template select<8, 1>(wb_off);
        raw32.template select<8, 1>(16) = b2.template select<8, 1>(wb_off);
        raw32.template select<8, 1>(24) = b3.template select<8, 1>(wb_off);
        esimd_simd<uint32_t, 32> p32 =
            dequant_mlx4_32bytes_to_bf16_pairs(raw32, sc0, sc1, sc2, sc3, bi0, bi1, bi2, bi3);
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

    const int sb0_off = kABufBytes + (IsSwiglu ? tid_n : (tid_n * 2)) * kBOpBytes;
    const int sb1_off = kABufBytes + (IsSwiglu ? (8 + tid_n) : (tid_n * 2 + 1)) * kBOpBytes;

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
    load_w(0, w0, w1, w2, w3, sc0, sc1, sc2, sc3, bi0, bi1, bi2, bi3);
    store_k16(0, std::integral_constant<int, 0>{});
    mlx_slm_fence_group();
    esimd::barrier();
    load_slm_ops(0);
    store_k16(1, std::integral_constant<int, 1>{});
    mlx_slm_fence_group();
    mlx_sbar_signal();

    for (int kt = 0; kt < nk; ++kt) {
        compute_ops();
        if (kt + 1 < nk) load_a(kt + 1, na0, na1);
        mlx_sbar_wait();
        load_slm_ops(1);
        store_k16(0, std::integral_constant<int, 2>{});
        mlx_slm_fence_group();
        mlx_sbar_signal();

        compute_ops();
        if (kt + 1 < nk) load_w(kt + 1, nw0, nw1, nw2, nw3, nsc0, nsc1, nsc2, nsc3, nbi0, nbi1, nbi2, nbi3);
        mlx_sbar_wait();
        load_slm_ops(0);
        store_k16(1, std::integral_constant<int, 3>{});
        mlx_slm_fence_group();
        mlx_sbar_signal();

        compute_ops();
        if (kt + 1 < nk) {
            a0 = na0; a1 = na1;
            w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
            sc0 = nsc0; sc1 = nsc1; sc2 = nsc2; sc3 = nsc3;
            bi0 = nbi0; bi1 = nbi1; bi2 = nbi2; bi3 = nbi3;
        }
        mlx_sbar_wait();
        load_slm_ops(1);
        if (kt + 1 < nk) {
            store_k16(0, std::integral_constant<int, 0>{});
            mlx_slm_fence_group();
            mlx_sbar_signal();
            compute_ops();
            mlx_sbar_wait();
            load_slm_ops(0);
            store_k16(1, std::integral_constant<int, 1>{});
            mlx_slm_fence_group();
            mlx_sbar_signal();
        } else {
            compute_ops();
        }
    }

    const int out_row0 = row_base + tid_m * 16;
    if constexpr (IsSwiglu) {
        bf16* Out = static_cast<bf16*>(Out_ptr);
        const int col0 = n_base + tid_n * 8;
        constexpr esimd::properties props_st16{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::write_back>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};
        auto write_swiglu8 = [&](int r_base, esimd_simd<float, 64>& cg, esimd_simd<float, 64>& cu) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int r = r_base + m;
                if (r >= e_end) continue;
                esimd_simd<float, 8> g = cg.template select<8, 1>(m * 8).read();
                esimd_simd<float, 8> u = cu.template select<8, 1>(m * 8).read();
                esimd_simd<float, 8> sw = (g * esimd::inv(1.0f + esimd::exp(-g))) * u;
                esimd::block_store<bf16, 8>(
                    Out + static_cast<size_t>(r) * OutDim + col0,
                    esimd::convert<bf16>(sw), props_st16);
            }
        };
        write_swiglu8(out_row0,     acc00, acc01);
        write_swiglu8(out_row0 + 8, acc10, acc11);
    } else {
        float* Out = static_cast<float*>(Out_ptr);
        const int col0 = n_base + tid_n * 16;
        constexpr esimd::properties props_st64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::write_back>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};
        auto write_f32_16 = [&](int r_base, esimd_simd<float, 64>& c0, esimd_simd<float, 64>& c1) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int r = r_base + m;
                if (r >= e_end) continue;
                esimd_simd<float, 16> out16;
                out16.template select<8, 1>(0) = c0.template select<8, 1>(m * 8).read();
                out16.template select<8, 1>(8) = c1.template select<8, 1>(m * 8).read();
                esimd::block_store<float, 16>(
                    Out + static_cast<size_t>(r) * OutDim + col0, out16, props_st64);
            }
        };
        write_f32_16(out_row0,     acc00, acc01);
        write_f32_16(out_row0 + 8, acc10, acc11);
    }
}

struct EsimdGroupedSwigluGemmMlx4Kernel {
    const bf16* A;
    const MoeMlx4SlotDesc* slots;
    const int32_t* offsets;
    bf16* Out;
    int num_experts;
    int total_tokens;
    int I;
    int K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_grouped_mlx4_xmx_body<true>(it, A, slots, offsets, Out, num_experts, total_tokens, I, K);
    }
};

struct EsimdGroupedGemmMlx4DownF32Kernel {
    const bf16* A;
    const MoeMlx4SlotDesc* slots;
    const int32_t* offsets;
    float* Out;
    int num_experts;
    int total_tokens;
    int N;
    int K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_grouped_mlx4_xmx_body<false>(it, A, slots, offsets, Out, num_experts, total_tokens, N, K);
    }
};

sycl::event grouped_swiglu_gemm_mlx4_bf16(
    Context& ctx,
    const bf16* A,
    const MoeMlx4SlotDesc* slots,
    const int32_t* offsets,
    bf16* Out,
    int num_experts,
    int total_tokens,
    int I,
    int K,
    const sycl::event* dep_event) {
    if (!A || !slots || !offsets || !Out || num_experts <= 0 || total_tokens <= 0 ||
        I <= 0 || (I & 63) != 0 || K <= 0 || (K & 63) != 0 ||
        ((reinterpret_cast<uintptr_t>(A) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(Out) & 15u) != 0)) {
        throw AurexException("grouped_swiglu_gemm_mlx4_bf16: invalid args or alignment");
    }
    const size_t grid_n = static_cast<size_t>(I / 64);
    const size_t max_m_tiles = static_cast<size_t>(total_tokens / 64) + static_cast<size_t>(num_experts);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(max_m_tiles * grid_n * 32), sycl::range<1>(32));
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(ndr, EsimdGroupedSwigluGemmMlx4Kernel{
            A, slots, offsets, Out, num_experts, total_tokens, I, K});
    });
}

sycl::event grouped_gemm_mlx4_down_f32(
    Context& ctx,
    const bf16* A,
    const MoeMlx4SlotDesc* slots,
    const int32_t* offsets,
    float* Out,
    int num_experts,
    int total_tokens,
    int N,
    int K,
    const sycl::event* dep_event) {
    if (!A || !slots || !offsets || !Out || num_experts <= 0 || total_tokens <= 0 ||
        N <= 0 || (N & 127) != 0 || K <= 0 || (K & 63) != 0 ||
        ((reinterpret_cast<uintptr_t>(A) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(Out) & 63u) != 0)) {
        throw AurexException("grouped_gemm_mlx4_down_f32: invalid args or alignment");
    }
    const size_t grid_n = static_cast<size_t>(N / 128);
    const size_t max_m_tiles = static_cast<size_t>(total_tokens / 64) + static_cast<size_t>(num_experts);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(max_m_tiles * grid_n * 32), sycl::range<1>(32));
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(ndr, EsimdGroupedGemmMlx4DownF32Kernel{
            A, slots, offsets, Out, num_experts, total_tokens, N, K});
    });
}

namespace detail {

std::string append_hc_decode_down_inject_mlx4_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* N, const void* w_down_packed, const bf16* s_down, const bf16* b_down,
    const bf16* w_inject, bf16* act, float* inj,
    int lowrank, int group_dim, int groups, int rows) {
    if (!cmd_list || !N || !w_down_packed || !s_down || !b_down || !act ||
        (w_inject != nullptr && inj == nullptr) ||
        lowrank <= 0 || group_dim <= 0 || groups <= 0 || ((groups * group_dim) % 256) != 0 ||
        rows < 1 || rows > 4 ||
        ((reinterpret_cast<uintptr_t>(N) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(w_down_packed) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(s_down) & 7u) != 0) ||
        ((reinterpret_cast<uintptr_t>(b_down) & 7u) != 0) ||
        (w_inject != nullptr && ((reinterpret_cast<uintptr_t>(w_inject) & 63u) != 0))) {
        throw AurexException("append_hc_decode_down_inject_mlx4_bf16_l0: invalid args or alignment");
    }
    const auto* wp = static_cast<const uint8_t*>(w_down_packed);
    switch (rows) {
        case 1: return append_hc_down_mlx4_l0_impl<1>(ctx, cmd_list, N, wp, s_down, b_down, w_inject, act, inj, lowrank, group_dim, groups);
        case 2: return append_hc_down_mlx4_l0_impl<2>(ctx, cmd_list, N, wp, s_down, b_down, w_inject, act, inj, lowrank, group_dim, groups);
        case 3: return append_hc_down_mlx4_l0_impl<3>(ctx, cmd_list, N, wp, s_down, b_down, w_inject, act, inj, lowrank, group_dim, groups);
        case 4: return append_hc_down_mlx4_l0_impl<4>(ctx, cmd_list, N, wp, s_down, b_down, w_inject, act, inj, lowrank, group_dim, groups);
    }
    throw AurexException("append_hc_decode_down_inject_mlx4_bf16_l0: rows must be 1..4");
}

std::string append_hc_decode_up_mix_mlx4_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* act, const void* w_up_packed, const bf16* s_up, const bf16* b_up,
    const bf16* N, bf16* x,
    int lowrank, int group_dim, int groups, int rows) {
    const bool up_aligned =
        ((reinterpret_cast<uintptr_t>(act) & 15u) == 0) &&
        (lowrank == 256
             ? (((reinterpret_cast<uintptr_t>(w_up_packed) & 63u) == 0) &&
                ((reinterpret_cast<uintptr_t>(s_up) & 7u) == 0) &&
                ((reinterpret_cast<uintptr_t>(b_up) & 7u) == 0))
             : ((reinterpret_cast<uintptr_t>(w_up_packed) & 15u) == 0));
    if (!cmd_list || !act || !w_up_packed || !s_up || !b_up || !N || !x ||
        (lowrank != 256 && lowrank != 320) || groups != 4 || group_dim <= 0 ||
        rows < 1 || rows > 4 || !up_aligned) {
        throw AurexException("append_hc_decode_up_mix_mlx4_bf16_l0: invalid args or alignment");
    }
    const auto* wp = static_cast<const uint8_t*>(w_up_packed);
    if (lowrank == 256) {
        switch (rows) {
            case 1: return append_hc_up_mlx4_l0_impl<1, 256>(ctx, cmd_list, act, wp, s_up, b_up, N, x, group_dim);
            case 2: return append_hc_up_mlx4_l0_impl<2, 256>(ctx, cmd_list, act, wp, s_up, b_up, N, x, group_dim);
            case 3: return append_hc_up_mlx4_l0_impl<3, 256>(ctx, cmd_list, act, wp, s_up, b_up, N, x, group_dim);
            case 4: return append_hc_up_mlx4_l0_impl<4, 256>(ctx, cmd_list, act, wp, s_up, b_up, N, x, group_dim);
        }
    } else {
        switch (rows) {
            case 1: return append_hc_up_mlx4_l0_impl<1, 320>(ctx, cmd_list, act, wp, s_up, b_up, N, x, group_dim);
            case 2: return append_hc_up_mlx4_l0_impl<2, 320>(ctx, cmd_list, act, wp, s_up, b_up, N, x, group_dim);
            case 3: return append_hc_up_mlx4_l0_impl<3, 320>(ctx, cmd_list, act, wp, s_up, b_up, N, x, group_dim);
            case 4: return append_hc_up_mlx4_l0_impl<4, 320>(ctx, cmd_list, act, wp, s_up, b_up, N, x, group_dim);
        }
    }
    throw AurexException("append_hc_decode_up_mix_mlx4_bf16_l0: unreachable");
}

std::string append_moe_mlx4_gate_up_swiglu_routed_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeMlx4SlotDesc* resident_slots, const int* layer_slot_map,
    const int* router_ids, const bf16* x, bf16* h,
    int num_tokens, int top_k, int hidden, int intermediate,
    int total_experts, int slot_capacity) {
    if (!cmd_list || !resident_slots || !layer_slot_map || !router_ids || !x || !h ||
        num_tokens <= 0 || top_k <= 0 || hidden <= 0 || intermediate <= 0 ||
        (hidden % 256) != 0 || (intermediate % 32) != 0 ||
        total_experts < 0 || slot_capacity < 0 ||
        ((reinterpret_cast<uintptr_t>(x) & 63u) != 0)) {
        throw AurexException("append_moe_mlx4_gate_up_swiglu_routed_bf16_l0: invalid args or alignment");
    }
    using K = EsimdMoeMlx4GateUpSwigluRoutedKernel;
    const std::string key = "esimd_moe_mlx4_gu_routed_bf16";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 11).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(resident_slots), &resident_slots), "moe_mlx4_gu arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(layer_slot_map), &layer_slot_map), "moe_mlx4_gu arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(router_ids), &router_ids), "moe_mlx4_gu arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(x), &x), "moe_mlx4_gu arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(h), &h), "moe_mlx4_gu arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_tokens), &num_tokens), "moe_mlx4_gu arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(top_k), &top_k), "moe_mlx4_gu arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(hidden), &hidden), "moe_mlx4_gu arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(intermediate), &intermediate), "moe_mlx4_gu arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(total_experts), &total_experts), "moe_mlx4_gu arg9");
    ze_check(zeKernelSetArgumentValue(zk, 10, sizeof(slot_capacity), &slot_capacity), "moe_mlx4_gu arg10");
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(moe_mlx4_gu)");
    const uint32_t wgs = static_cast<uint32_t>((static_cast<size_t>(num_tokens) * top_k * intermediate + 31) / 32);
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(moe_mlx4_gu)");
    return key;
}

std::string append_moe_mlx4_down_to_rank_routed_f32_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeMlx4SlotDesc* resident_slots, const int* layer_slot_map,
    const int* router_ids, const bf16* h, float* down_acc,
    int num_tokens, int top_k, int intermediate, int hidden,
    int total_experts, int slot_capacity) {
    if (!cmd_list || !resident_slots || !layer_slot_map || !router_ids || !h || !down_acc ||
        num_tokens <= 0 || top_k <= 0 || intermediate <= 0 || hidden <= 0 ||
        (intermediate % 128) != 0 || (hidden % 128) != 0 ||
        total_experts < 0 || slot_capacity < 0 ||
        ((reinterpret_cast<uintptr_t>(h) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(down_acc) & 15u) != 0)) {
        throw AurexException("append_moe_mlx4_down_to_rank_routed_f32_l0: invalid args or alignment");
    }
    using K = EsimdMoeMlx4DownToRankRoutedF32Kernel;
    const std::string key = "esimd_moe_mlx4_down_routed_f32";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 11).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(resident_slots), &resident_slots), "moe_mlx4_down arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(layer_slot_map), &layer_slot_map), "moe_mlx4_down arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(router_ids), &router_ids), "moe_mlx4_down arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(h), &h), "moe_mlx4_down arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(down_acc), &down_acc), "moe_mlx4_down arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_tokens), &num_tokens), "moe_mlx4_down arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(top_k), &top_k), "moe_mlx4_down arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(intermediate), &intermediate), "moe_mlx4_down arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(hidden), &hidden), "moe_mlx4_down arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(total_experts), &total_experts), "moe_mlx4_down arg9");
    ze_check(zeKernelSetArgumentValue(zk, 10, sizeof(slot_capacity), &slot_capacity), "moe_mlx4_down arg10");
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(moe_mlx4_down)");
    const uint32_t wgs = static_cast<uint32_t>((static_cast<size_t>(num_tokens) * top_k * (hidden >> 2) + 31) / 32);
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(moe_mlx4_down)");
    return key;
}

} // namespace detail
} // namespace aurex
