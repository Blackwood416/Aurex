#include "aurex/ops_fp16.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/group_local_memory.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
namespace exp_esimd = sycl::ext::intel::experimental::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

namespace {

// =========================================================================
// Part 1: FP16 ESIMD XMX dpasw<8, 8, float, float, f16, f16> GEMM Engines
// =========================================================================
// Hardware invariants (Intel Arc A770 / Xe-HPG DG2):
//   - WG <= 128 (all GEMM engines use WG = 32 with GRF = 256)
//   - SLM <= 49,152 B (dual-resident 2 WGs/Xe-core = 64/64 HW threads)
//   - spill == 0 B, priv == 0 B, 100% live kernel arguments
//   - Main loop send.dc0 == 0

constexpr int kBK32 = 32;
constexpr int kDpasK16 = 16;
constexpr int kKSteps = kBK32 / kDpasK16; // 2
constexpr int kBOpBytes = 256;           // 16 * 8 * 2 B

SYCL_ESIMD_FUNCTION inline void f16_slm_fence_group() {
    esimd::fence<esimd::memory_kind::local, esimd::fence_flush_op::none,
                 esimd::fence_scope::group>();
}

SYCL_ESIMD_FUNCTION inline void f16_sbar_signal() {
    exp_esimd::split_barrier<exp_esimd::split_barrier_action::signal>();
}

SYCL_ESIMD_FUNCTION inline void f16_sbar_wait() {
    exp_esimd::split_barrier<exp_esimd::split_barrier_action::wait>();
}

inline int f16_choose_swizzle_128x256(int grid_m, int grid_n, int K = 0) noexcept {
    if (grid_m * grid_n <= 64 || grid_n < 8) return 1;
    if ((grid_m % 8 == 0) && grid_n >= 8) {
        return (K >= 4096 && (grid_n & 3) == 0) ? -8 : 8;
    }
    if ((grid_m % 4 == 0) && grid_n >= 8) return 4;
    if (grid_m % 2 == 0) return 2;
    return 1;
}

inline int f16_choose_swizzle_256x128(int grid_m, int grid_n, int K) noexcept {
    if (grid_m * grid_n < 32 || grid_n < 8) return 1;
    if ((grid_m % 8 == 0) && grid_n >= 8 && !(K >= 4096 && grid_m >= 16)) return 8;
    if ((grid_m % 4 == 0) && grid_n >= 8) return 4;
    if (grid_m % 2 == 0) return 2;
    return 1;
}

inline int f16_choose_swizzle_128x128(int grid_m, int grid_n) noexcept {
    if (grid_m * grid_n < 32 || grid_n < 8) return 1;
    if ((grid_m % 8 == 0) && grid_n >= 8) return 8;
    if ((grid_m % 4 == 0) && grid_n >= 8) return 4;
    if (grid_m % 2 == 0) return 2;
    return 1;
}

// Epilogue helpers (all 10 EpilogueKind values)
SYCL_ESIMD_FUNCTION inline bool f16_epi_has_bias(int e) {
    return (e == static_cast<int>(EpilogueKind::Bias) ||
            e == static_cast<int>(EpilogueKind::BiasSiLU) ||
            e == static_cast<int>(EpilogueKind::BiasResidualAdd) ||
            e == static_cast<int>(EpilogueKind::BiasGELU) ||
            e == static_cast<int>(EpilogueKind::BiasReLU));
}

SYCL_ESIMD_FUNCTION inline bool f16_epi_is_silu(int e) {
    return (e == static_cast<int>(EpilogueKind::SiLU) ||
            e == static_cast<int>(EpilogueKind::BiasSiLU));
}

SYCL_ESIMD_FUNCTION inline bool f16_epi_is_gelu(int e) {
    return (e == static_cast<int>(EpilogueKind::GELU) ||
            e == static_cast<int>(EpilogueKind::BiasGELU));
}

SYCL_ESIMD_FUNCTION inline bool f16_epi_is_relu(int e) {
    return (e == static_cast<int>(EpilogueKind::ReLU) ||
            e == static_cast<int>(EpilogueKind::BiasReLU));
}

SYCL_ESIMD_FUNCTION inline bool f16_epi_has_res(int e) {
    return (e == static_cast<int>(EpilogueKind::ResidualAdd) ||
            e == static_cast<int>(EpilogueKind::BiasResidualAdd));
}

template <int N>
SYCL_ESIMD_FUNCTION inline void f16_apply_act_vec(esimd_simd<float, N>& v, int epi_kind) {
    if (f16_epi_is_silu(epi_kind)) {
        v = v * esimd::inv(1.0f + esimd::exp(-v));
    } else if (f16_epi_is_gelu(epi_kind)) {
        constexpr float kNeg2Sqrt2OverPi = -1.5957691216057308f; // -2 * sqrt(2 / pi)
        esimd_simd<float, N> neg2z = kNeg2Sqrt2OverPi * (v + 0.044715f * v * v * v);
        neg2z = esimd::min<float>(esimd::max<float>(neg2z, esimd_simd<float, N>(-20.0f)),
                                  esimd_simd<float, N>(20.0f));
        // 0.5 * v * (1 + tanh(z)) == v / (1 + exp(-2*z))
        v = v * esimd::inv(1.0f + esimd::exp(neg2z));
    } else if (f16_epi_is_relu(epi_kind)) {
        v = esimd::max<float>(v, esimd_simd<float, N>(0.0f));
    }
}

template <typename OutT>
SYCL_ESIMD_FUNCTION inline void f16_load_bias32(
    const OutT* bias, int n_base,
    esimd_simd<float, 16>& bias0, esimd_simd<float, 16>& bias1) {
    if constexpr (std::is_same_v<OutT, f16>) {
        esimd_simd<f16, 32> b32 = esimd::block_load<f16, 32>(bias + n_base, esimd::overaligned<64>);
        bias0 = esimd::convert<float>(b32.template select<16, 1>(0).read());
        bias1 = esimd::convert<float>(b32.template select<16, 1>(16).read());
    } else {
        bias0 = esimd::block_load<float, 16>(bias + n_base, esimd::overaligned<64>);
        bias1 = esimd::block_load<float, 16>(bias + n_base + 16, esimd::overaligned<64>);
    }
}

template <typename OutT>
SYCL_ESIMD_FUNCTION inline esimd_simd<float, 16> f16_load_bias16(const OutT* bias, int n_base) {
    if constexpr (std::is_same_v<OutT, f16>) {
        return esimd::convert<float>(esimd::block_load<f16, 16>(bias + n_base, esimd::overaligned<32>));
    } else {
        return esimd::block_load<float, 16>(bias + n_base, esimd::overaligned<64>);
    }
}

template <typename OutT, bool HasEpi>
SYCL_ESIMD_FUNCTION inline void f16_epilogue_store32(
    esimd_simd<float, 16>& r0, esimd_simd<float, 16>& r1,
    const esimd_simd<float, 16>& b0, const esimd_simd<float, 16>& b1,
    OutT* C, const OutT* residual, size_t c_off, int epi_kind) {
    bool use_stream = false;
    if constexpr (HasEpi) {
        if (f16_epi_has_bias(epi_kind)) {
            r0 += b0;
            r1 += b1;
        }
        f16_apply_act_vec<16>(r0, epi_kind);
        f16_apply_act_vec<16>(r1, epi_kind);
        if (f16_epi_has_res(epi_kind)) {
            use_stream = true;
            if constexpr (std::is_same_v<OutT, f16>) {
                esimd_simd<f16, 32> res32 = esimd::block_load<f16, 32>(
                    residual + c_off, esimd::overaligned<64>);
                r0 += esimd::convert<float>(res32.template select<16, 1>(0).read());
                r1 += esimd::convert<float>(res32.template select<16, 1>(16).read());
            } else {
                r0 += esimd::block_load<float, 16>(residual + c_off, esimd::overaligned<64>);
                r1 += esimd::block_load<float, 16>(residual + c_off + 16, esimd::overaligned<64>);
            }
        }
    }

    constexpr esimd::properties props_st64_wb{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::write_back>,
        esimd::cache_hint_L2<esimd::cache_hint::write_back>};
    constexpr esimd::properties props_st64_st{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};

    if constexpr (std::is_same_v<OutT, f16>) {
        esimd_simd<f16, 32> out32;
        out32.template select<16, 1>(0) = esimd::convert<f16>(r0);
        out32.template select<16, 1>(16) = esimd::convert<f16>(r1);
        if (use_stream) {
            esimd::block_store<f16, 32>(C + c_off, out32, props_st64_st);
        } else {
            esimd::block_store<f16, 32>(C + c_off, out32, props_st64_wb);
        }
    } else {
        if (use_stream) {
            esimd::block_store<float, 16>(C + c_off, r0, props_st64_st);
            esimd::block_store<float, 16>(C + c_off + 16, r1, props_st64_st);
        } else {
            esimd::block_store<float, 16>(C + c_off, r0, props_st64_wb);
            esimd::block_store<float, 16>(C + c_off + 16, r1, props_st64_wb);
        }
    }
}

template <typename OutT, bool HasEpi>
SYCL_ESIMD_FUNCTION inline void f16_epilogue_store16(
    esimd_simd<float, 16>& r0, const esimd_simd<float, 16>& b0,
    OutT* C, const OutT* residual, size_t c_off, int epi_kind) {
    if constexpr (HasEpi) {
        if (f16_epi_has_bias(epi_kind)) {
            r0 += b0;
        }
        f16_apply_act_vec<16>(r0, epi_kind);
        if (f16_epi_has_res(epi_kind)) {
            if constexpr (std::is_same_v<OutT, f16>) {
                r0 += esimd::convert<float>(
                    esimd::block_load<f16, 16>(residual + c_off, esimd::overaligned<32>));
            } else {
                r0 += esimd::block_load<float, 16>(residual + c_off, esimd::overaligned<64>);
            }
        }
    }
    if constexpr (std::is_same_v<OutT, f16>) {
        constexpr esimd::properties props_st32{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        esimd::block_store<f16, 16>(C + c_off, esimd::convert<f16>(r0), props_st32);
    } else {
        constexpr esimd::properties props_st64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        esimd::block_store<float, 16>(C + c_off, r0, props_st64);
    }
}

template <typename OutT, EpilogueKind Epi>
SYCL_ESIMD_FUNCTION inline void f16_cab4_epilogue_store(
    esimd_simd<float, 64> (&acc)[4][4],
    OutT* C, const OutT* bias, const OutT* residual,
    int m_base, int n_base, int N) {
    constexpr bool kHasBias =
        (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU ||
         Epi == EpilogueKind::BiasGELU || Epi == EpilogueKind::BiasReLU ||
         Epi == EpilogueKind::BiasResidualAdd);
    constexpr bool kHasRes =
        (Epi == EpilogueKind::ResidualAdd || Epi == EpilogueKind::BiasResidualAdd);
    constexpr bool kIsSiLU = (Epi == EpilogueKind::SiLU || Epi == EpilogueKind::BiasSiLU);
    constexpr bool kIsGELU = (Epi == EpilogueKind::GELU || Epi == EpilogueKind::BiasGELU);
    constexpr bool kIsReLU = (Epi == EpilogueKind::ReLU || Epi == EpilogueKind::BiasReLU);

    constexpr esimd::properties props_st64_wb{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::write_back>,
        esimd::cache_hint_L2<esimd::cache_hint::write_back>};
    constexpr esimd::properties props_st64_st{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};

    if constexpr (Epi == EpilogueKind::None) {
#pragma unroll
        for (int h = 0; h < 4; ++h) {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const size_t c_off = static_cast<size_t>(m_base + h * 8 + m) * N + n_base;
                if constexpr (std::is_same_v<OutT, f16>) {
                    esimd_simd<f16, 32> out32;
                    out32.template select<8, 1>(0)  = esimd::convert<f16>(acc[h][0].template select<8, 1>(m * 8).read());
                    out32.template select<8, 1>(8)  = esimd::convert<f16>(acc[h][1].template select<8, 1>(m * 8).read());
                    out32.template select<8, 1>(16) = esimd::convert<f16>(acc[h][2].template select<8, 1>(m * 8).read());
                    out32.template select<8, 1>(24) = esimd::convert<f16>(acc[h][3].template select<8, 1>(m * 8).read());
                    esimd::block_store<f16, 32>(C + c_off, out32, props_st64_wb);
                } else {
                    esimd_simd<float, 16> r0, r1;
                    r0.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
                    r0.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
                    r1.template select<8, 1>(0) = acc[h][2].template select<8, 1>(m * 8);
                    r1.template select<8, 1>(8) = acc[h][3].template select<8, 1>(m * 8);
                    esimd::block_store<float, 16>(C + c_off, r0, props_st64_wb);
                    esimd::block_store<float, 16>(C + c_off + 16, r1, props_st64_wb);
                }
            }
        }
        return;
    }

    esimd_simd<float, 16> bias0(0.0f), bias1(0.0f);
    if constexpr (kHasBias) {
        f16_load_bias32<OutT>(bias, n_base, bias0, bias1);
    }

    size_t c_off = static_cast<size_t>(m_base) * N + n_base;
    const size_t n_step = static_cast<size_t>(N);

#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int m_blk = 0; m_blk < 8; m_blk += 4) {
            esimd_simd<float, 16> r[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int m = m_blk + k;
                r[2 * k + 0].template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
                r[2 * k + 0].template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
                r[2 * k + 1].template select<8, 1>(0) = acc[h][2].template select<8, 1>(m * 8);
                r[2 * k + 1].template select<8, 1>(8) = acc[h][3].template select<8, 1>(m * 8);
                if constexpr (kHasBias) {
                    r[2 * k + 0] += bias0;
                    r[2 * k + 1] += bias1;
                }
            }

            if constexpr (kIsGELU) {
                constexpr float kNeg2Sqrt2OverPi = -1.5957691216057308f;
                esimd_simd<float, 16> ez[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const auto v = r[i];
                    esimd_simd<float, 16> nz = kNeg2Sqrt2OverPi * (v + 0.044715f * v * v * v);
                    nz = esimd::min<float>(esimd::max<float>(nz, esimd_simd<float, 16>(-20.0f)),
                                           esimd_simd<float, 16>(20.0f));
                    ez[i] = esimd::exp(nz);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ez[i] = esimd::inv(1.0f + ez[i]);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    r[i] *= ez[i];
                }
            } else if constexpr (kIsSiLU) {
                esimd_simd<float, 16> ez[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ez[i] = esimd::exp(-r[i]);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ez[i] = esimd::inv(1.0f + ez[i]);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    r[i] *= ez[i];
                }
            } else if constexpr (kIsReLU) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    r[i] = esimd::max<float>(r[i], esimd_simd<float, 16>(0.0f));
                }
            }

#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if constexpr (kHasRes) {
                    if constexpr (std::is_same_v<OutT, f16>) {
                        esimd_simd<f16, 32> res32 = esimd::block_load<f16, 32>(
                            residual + c_off, esimd::overaligned<64>);
                        r[2 * k + 0] += esimd::convert<float>(res32.template select<16, 1>(0).read());
                        r[2 * k + 1] += esimd::convert<float>(res32.template select<16, 1>(16).read());
                    } else {
                        r[2 * k + 0] += esimd::block_load<float, 16>(residual + c_off, esimd::overaligned<64>);
                        r[2 * k + 1] += esimd::block_load<float, 16>(residual + c_off + 16, esimd::overaligned<64>);
                    }
                }
                if constexpr (std::is_same_v<OutT, f16>) {
                    esimd_simd<f16, 32> out32;
                    out32.template select<16, 1>(0) = esimd::convert<f16>(r[2 * k + 0]);
                    out32.template select<16, 1>(16) = esimd::convert<f16>(r[2 * k + 1]);
                    if constexpr (kHasRes) {
                        esimd::block_store<f16, 32>(C + c_off, out32, props_st64_st);
                    } else {
                        esimd::block_store<f16, 32>(C + c_off, out32, props_st64_wb);
                    }
                } else {
                    if constexpr (kHasRes) {
                        esimd::block_store<float, 16>(C + c_off, r[2 * k + 0], props_st64_st);
                        esimd::block_store<float, 16>(C + c_off + 16, r[2 * k + 1], props_st64_st);
                    } else {
                        esimd::block_store<float, 16>(C + c_off, r[2 * k + 0], props_st64_wb);
                        esimd::block_store<float, 16>(C + c_off + 16, r[2 * k + 1], props_st64_wb);
                    }
                }
                c_off += n_step;
            }
        }
    }
}

// =========================================================================
// Engine 1: 128x256 CAB4 48KB WG=32 GRF=256 (NN: RowMajor B[K, N])
// =========================================================================
template <typename OutT, EpilogueKind Epi = EpilogueKind::None, bool StreamB = false, bool L1StreamB = false>
SYCL_ESIMD_FUNCTION inline void f16_gemm_128x256_cab4_nn_body(
    sycl::nd_item<1> it,
    const f16* A, const f16* B, OutT* C,
    const OutT* bias, const OutT* residual,
    int N, int K, int grid_n, int swizzle) {
    constexpr int kBM_ = 128;
    constexpr int kBN_ = 256;
    constexpr int kBK16_ = 16;
    constexpr int kBNtiles = kBN_ / 8;                   // 32
    constexpr int kABufBytes = kBM_ * kBK16_ * 2;        // 4096
    constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 8192
    constexpr int kStageBytes = kABufBytes + kBBufBytes; // 12288
    constexpr int kSlmBytes = 4 * kStageBytes;           // 49152 (48 KB -> 2 WGs/Xe-core!)

    esimd::slm_init<kSlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id()); // 0..31
    int bm, bn;
    if (swizzle == 1) {
        bm = gid / grid_n;
        bn = gid % grid_n;
    } else {
        const int swz_m = (swizzle < 0) ? -swizzle : swizzle;
        const int blk_n = (swizzle < 0)
                              ? (((grid_n & 3) == 0) ? 4 : grid_n)
                              : (((grid_n & 7) == 0) ? 8 : (((grid_n & 3) == 0) ? 4 : grid_n));
        const int n_blks = grid_n / blk_n;
        const int blk_size = swz_m * blk_n;
        const int blk_id = gid / blk_size;
        const int in_blk = gid % blk_size;
        const int band = blk_id / n_blks;
        int blk_col = blk_id % n_blks;
        if ((band & 1) != 0) {
            blk_col = n_blks - 1 - blk_col;
        }
        bm = band * swz_m + (in_blk / blk_n);
        bn = blk_col * blk_n + (in_blk % blk_n);
    }

    const int tid_m = tid >> 3;    // 0..3 (32 rows each)
    const int tid_n = tid & 7;     // 0..7 (32 cols each)
    const int lane_half = tid & 1; // 0..1
    const int nk16 = K / kBK16_;   // Guaranteed multiple of 4 (K % 64 == 0)

    const int a_slm_store_off = (tid_m * 2 + lane_half) * 512 + ((tid & 7) >> 1) * 128;
    const int a_read_off = (tid_m * 2 + lane_half) * 512;
    const int b_read_off_base = kABufBytes + (tid_n * 4) * kBOpBytes;

    const int b_q = tid >> 3;  // 0..3 k-quad
    const int b_seg = tid & 7; // 0..7 -> 32 cols (4 N-tiles)
    const int b_slm_tile_base = kABufBytes + (b_seg * 4) * kBOpBytes + b_q * 64;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t n_stride = static_cast<size_t>(N);
    const uint64_t b_k16_step_bytes = static_cast<uint64_t>(static_cast<uint32_t>(kBK16_ * N)) * 2ULL;

    const uint16_t* ap_base =
        reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(bm * kBM_ + tid * 4) * k_stride;
    const uint16_t* ap0 = ap_base;
    const uint16_t* ap1 = ap_base + k_stride;
    const uint16_t* ap2 = ap_base + 2 * k_stride;
    const uint16_t* ap3 = ap_base + 3 * k_stride;

    const uint16_t* bp_init =
        reinterpret_cast<const uint16_t*>(B) + static_cast<size_t>(4 * b_q) * n_stride + bn * kBN_ + b_seg * 32;
    esimd_simd<uint64_t, 4> bp_vec;
    bp_vec[0] = reinterpret_cast<uint64_t>(bp_init);
    bp_vec[1] = reinterpret_cast<uint64_t>(bp_init + n_stride);
    bp_vec[2] = reinterpret_cast<uint64_t>(bp_init + 2 * n_stride);
    bp_vec[3] = reinterpret_cast<uint64_t>(bp_init + 3 * n_stride);

    constexpr esimd::properties props128{
        esimd::alignment<128>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_b64_l1st_l2ca{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_b64_stream{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};

    esimd_simd<uint16_t, 64> a0_0, a0_1, a0_2, a0_3;
    esimd_simd<uint16_t, 64> a1_0, a1_1, a1_2, a1_3;
    esimd_simd<uint16_t, 32> b0_0, b0_1, b0_2, b0_3;
    esimd_simd<uint16_t, 32> b1_0, b1_1, b1_2, b1_3;

    auto load_a0_r0 = [&]() SYCL_ESIMD_FUNCTION { a0_0 = esimd::block_load<uint16_t, 64>(ap0, props128); ap0 += 64; };
    auto load_a0_r1 = [&]() SYCL_ESIMD_FUNCTION { a0_1 = esimd::block_load<uint16_t, 64>(ap1, props128); ap1 += 64; };
    auto load_a0_r2 = [&]() SYCL_ESIMD_FUNCTION { a0_2 = esimd::block_load<uint16_t, 64>(ap2, props128); ap2 += 64; };
    auto load_a0_r3 = [&]() SYCL_ESIMD_FUNCTION { a0_3 = esimd::block_load<uint16_t, 64>(ap3, props128); ap3 += 64; };
    auto load_a1_r0 = [&]() SYCL_ESIMD_FUNCTION { a1_0 = esimd::block_load<uint16_t, 64>(ap0, props128); ap0 += 64; };
    auto load_a1_r1 = [&]() SYCL_ESIMD_FUNCTION { a1_1 = esimd::block_load<uint16_t, 64>(ap1, props128); ap1 += 64; };
    auto load_a1_r2 = [&]() SYCL_ESIMD_FUNCTION { a1_2 = esimd::block_load<uint16_t, 64>(ap2, props128); ap2 += 64; };
    auto load_a1_r3 = [&]() SYCL_ESIMD_FUNCTION { a1_3 = esimd::block_load<uint16_t, 64>(ap3, props128); ap3 += 64; };

    auto load_b0 = [&]() SYCL_ESIMD_FUNCTION {
        const auto* p0 = reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(bp_vec[0]));
        const auto* p1 = reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(bp_vec[1]));
        const auto* p2 = reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(bp_vec[2]));
        const auto* p3 = reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(bp_vec[3]));
        if constexpr (StreamB) {
            b0_0 = esimd::block_load<uint16_t, 32>(p0, props_b64_stream);
            b0_1 = esimd::block_load<uint16_t, 32>(p1, props_b64_stream);
            b0_2 = esimd::block_load<uint16_t, 32>(p2, props_b64_stream);
            b0_3 = esimd::block_load<uint16_t, 32>(p3, props_b64_stream);
        } else if constexpr (L1StreamB) {
            b0_0 = esimd::block_load<uint16_t, 32>(p0, props_b64_l1st_l2ca);
            b0_1 = esimd::block_load<uint16_t, 32>(p1, props_b64_l1st_l2ca);
            b0_2 = esimd::block_load<uint16_t, 32>(p2, props_b64_l1st_l2ca);
            b0_3 = esimd::block_load<uint16_t, 32>(p3, props_b64_l1st_l2ca);
        } else {
            b0_0 = esimd::block_load<uint16_t, 32>(p0, props64);
            b0_1 = esimd::block_load<uint16_t, 32>(p1, props64);
            b0_2 = esimd::block_load<uint16_t, 32>(p2, props64);
            b0_3 = esimd::block_load<uint16_t, 32>(p3, props64);
        }
        bp_vec += b_k16_step_bytes;
    };
    auto load_b1 = [&]() SYCL_ESIMD_FUNCTION {
        const auto* p0 = reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(bp_vec[0]));
        const auto* p1 = reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(bp_vec[1]));
        const auto* p2 = reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(bp_vec[2]));
        const auto* p3 = reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(bp_vec[3]));
        if constexpr (StreamB) {
            b1_0 = esimd::block_load<uint16_t, 32>(p0, props_b64_stream);
            b1_1 = esimd::block_load<uint16_t, 32>(p1, props_b64_stream);
            b1_2 = esimd::block_load<uint16_t, 32>(p2, props_b64_stream);
            b1_3 = esimd::block_load<uint16_t, 32>(p3, props_b64_stream);
        } else if constexpr (L1StreamB) {
            b1_0 = esimd::block_load<uint16_t, 32>(p0, props_b64_l1st_l2ca);
            b1_1 = esimd::block_load<uint16_t, 32>(p1, props_b64_l1st_l2ca);
            b1_2 = esimd::block_load<uint16_t, 32>(p2, props_b64_l1st_l2ca);
            b1_3 = esimd::block_load<uint16_t, 32>(p3, props_b64_l1st_l2ca);
        } else {
            b1_0 = esimd::block_load<uint16_t, 32>(p0, props64);
            b1_1 = esimd::block_load<uint16_t, 32>(p1, props64);
            b1_2 = esimd::block_load<uint16_t, 32>(p2, props64);
            b1_3 = esimd::block_load<uint16_t, 32>(p3, props64);
        }
        bp_vec += b_k16_step_bytes;
    };

    auto store_buf = [&](int buf, int k_off,
                         esimd_simd<uint16_t, 64>& ar0,
                         esimd_simd<uint16_t, 64>& ar1,
                         esimd_simd<uint16_t, 64>& ar2,
                         esimd_simd<uint16_t, 64>& ar3,
                         esimd_simd<uint16_t, 32>& br0,
                         esimd_simd<uint16_t, 32>& br1,
                         esimd_simd<uint16_t, 32>& br2,
                         esimd_simd<uint16_t, 32>& br3) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
        esimd_simd<uint16_t, 64> ak;
        ak.template select<16, 1>(48) = ar3.template select<16, 1>(k_off);
        ak.template select<16, 1>(32) = ar2.template select<16, 1>(k_off);
        ak.template select<16, 1>(16) = ar1.template select<16, 1>(k_off);
        ak.template select<16, 1>(0)  = ar0.template select<16, 1>(k_off);
        esimd::slm_block_store<uint16_t, 64>(base + a_slm_store_off, ak);

#pragma unroll
        for (int t = 0; t < 4; ++t) {
            esimd_simd<uint16_t, 32> bt;
            bt.template select<8, 2>(1)  = br1.template select<8, 1>(t * 8);
            bt.template select<8, 2>(0)  = br0.template select<8, 1>(t * 8);
            bt.template select<8, 2>(17) = br3.template select<8, 1>(t * 8);
            bt.template select<8, 2>(16) = br2.template select<8, 1>(t * 8);
            esimd::slm_block_store<uint32_t, 16>(
                base + b_slm_tile_base + t * kBOpBytes,
                bt.template bit_cast_view<uint32_t>());
        }
    };

    esimd_simd<float, 64> acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;

    esimd_simd<f16, 128> cur_b0, cur_b1, cur_b2, cur_b3, cur_a01, cur_a23;

    auto load_slm_ops = [&](int r_buf) SYCL_ESIMD_FUNCTION {
        const int a_off = r_buf * kStageBytes + a_read_off;
        const int b_off = r_buf * kStageBytes + b_read_off_base;
        cur_b0  = esimd::slm_block_load<f16, 128>(b_off + 0 * kBOpBytes);
        cur_b1  = esimd::slm_block_load<f16, 128>(b_off + 1 * kBOpBytes);
        cur_b2  = esimd::slm_block_load<f16, 128>(b_off + 2 * kBOpBytes);
        cur_b3  = esimd::slm_block_load<f16, 128>(b_off + 3 * kBOpBytes);
        cur_a01 = esimd::slm_block_load<f16, 128>(a_off);
        cur_a23 = esimd::slm_block_load<f16, 128>(a_off + 256);
    };

    auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
        esimd_simd<f16, 64> a0 = cur_a01.template select<64, 1>(0);
        esimd_simd<f16, 64> a1 = cur_a01.template select<64, 1>(64);
        esimd_simd<f16, 64> a2 = cur_a23.template select<64, 1>(0);
        esimd_simd<f16, 64> a3 = cur_a23.template select<64, 1>(64);

        acc[3][0] = esimd::xmx::dpasw<8, 8, float>(acc[3][0], cur_b0, a3);
        acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], cur_b1, a0);
        acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], cur_b1, a1);
        acc[2][1] = esimd::xmx::dpasw<8, 8, float>(acc[2][1], cur_b1, a2);
        acc[3][1] = esimd::xmx::dpasw<8, 8, float>(acc[3][1], cur_b1, a3);
        acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], cur_b0, a0);
        acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], cur_b0, a1);
        acc[2][0] = esimd::xmx::dpasw<8, 8, float>(acc[2][0], cur_b0, a2);

        acc[3][2] = esimd::xmx::dpasw<8, 8, float>(acc[3][2], cur_b2, a3);
        acc[0][3] = esimd::xmx::dpasw<8, 8, float>(acc[0][3], cur_b3, a0);
        acc[1][3] = esimd::xmx::dpasw<8, 8, float>(acc[1][3], cur_b3, a1);
        acc[2][3] = esimd::xmx::dpasw<8, 8, float>(acc[2][3], cur_b3, a2);
        acc[3][3] = esimd::xmx::dpasw<8, 8, float>(acc[3][3], cur_b3, a3);
        acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], cur_b2, a0);
        acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], cur_b2, a1);
        acc[2][2] = esimd::xmx::dpasw<8, 8, float>(acc[2][2], cur_b2, a2);
    };

    auto step_cab4 = [&](int next_r_buf, int w_buf, int k_off,
                         esimd_simd<uint16_t, 64>& ar0,
                         esimd_simd<uint16_t, 64>& ar1,
                         esimd_simd<uint16_t, 64>& ar2,
                         esimd_simd<uint16_t, 64>& ar3,
                         esimd_simd<uint16_t, 32>& br0,
                         esimd_simd<uint16_t, 32>& br1,
                         esimd_simd<uint16_t, 32>& br2,
                         esimd_simd<uint16_t, 32>& br3,
                         auto&& do_load_b, auto&& do_load_a1) SYCL_ESIMD_FUNCTION {
        compute_ops();
        f16_sbar_wait();
        f16_slm_fence_group();
        f16_sbar_signal();

        store_buf(w_buf, k_off, ar0, ar1, ar2, ar3, br0, br1, br2, br3);
        load_slm_ops(next_r_buf);
        do_load_b();
        do_load_a1();
    };

    auto noop = []() SYCL_ESIMD_FUNCTION {};

    load_a0_r0(); load_a0_r1(); load_a0_r2(); load_a0_r3();
    load_b0();
    store_buf(0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3);
    load_b1();
    f16_slm_fence_group();
    f16_sbar_signal();
    store_buf(1, 16, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3);
    load_b0();
    f16_sbar_wait();
    f16_slm_fence_group();
    f16_sbar_signal();
    store_buf(2, 32, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3);
    load_slm_ops(0);
    load_b1();
    if (nk16 > 4) {
        load_b0();
        load_a1_r0(); load_a1_r1(); load_a1_r2(); load_a1_r3();
    }

    int kt = 0;
    for (; kt + 12 < nk16; kt += 8) {
        step_cab4(1, 3, 48, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, load_b1, load_a0_r0);
        step_cab4(2, 0,  0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, load_b0, load_a0_r1);
        step_cab4(3, 1, 16, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, load_b1, load_a0_r2);
        step_cab4(0, 2, 32, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, load_b0, load_a0_r3);

        step_cab4(1, 3, 48, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, load_b1, load_a1_r0);
        step_cab4(2, 0,  0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, load_b0, load_a1_r1);
        step_cab4(3, 1, 16, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, load_b1, load_a1_r2);
        step_cab4(0, 2, 32, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, load_b0, load_a1_r3);
    }

    auto drain_last3 = [&]() SYCL_ESIMD_FUNCTION {
        compute_ops();
        f16_sbar_wait();
        f16_slm_fence_group();
        f16_sbar_signal();
        load_slm_ops(2);
        compute_ops();
        f16_sbar_wait();
        load_slm_ops(3);
        compute_ops();
    };

    const int rem = nk16 - kt;
    if (rem == 12) {
        step_cab4(1, 3, 48, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, load_b1, load_a0_r0);
        step_cab4(2, 0,  0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, load_b0, load_a0_r1);
        step_cab4(3, 1, 16, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, load_b1, load_a0_r2);
        step_cab4(0, 2, 32, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, load_b0, load_a0_r3);

        step_cab4(1, 3, 48, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, load_b1, noop);
        step_cab4(2, 0,  0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, load_b0, noop);
        step_cab4(3, 1, 16, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, load_b1, noop);
        step_cab4(0, 2, 32, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, noop,    noop);

        step_cab4(1, 3, 48, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, noop,    noop);
        drain_last3();
    } else if (rem == 8) {
        step_cab4(1, 3, 48, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, load_b1, noop);
        step_cab4(2, 0,  0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, load_b0, noop);
        step_cab4(3, 1, 16, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, load_b1, noop);
        step_cab4(0, 2, 32, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, noop,    noop);

        step_cab4(1, 3, 48, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, noop,    noop);
        drain_last3();
    } else {
        step_cab4(1, 3, 48, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, noop,    noop);
        drain_last3();
    }

    const int m_base = bm * kBM_ + tid_m * 32;
    const int n_base = bn * kBN_ + tid_n * 32;
    f16_cab4_epilogue_store<OutT, Epi>(acc, C, bias, residual, m_base, n_base, N);
}

// =========================================================================
// In-Register 8x8 & 8x4 uint32_t Transpose into SLM VNNI Layout (for B_nk[N, K])
// =========================================================================
SYCL_ESIMD_FUNCTION inline void f16_transpose_8x4_u32_to_slm(
    int slm_off,
    const esimd_simd<uint32_t, 4>& r0, const esimd_simd<uint32_t, 4>& r1,
    const esimd_simd<uint32_t, 4>& r2, const esimd_simd<uint32_t, 4>& r3,
    const esimd_simd<uint32_t, 4>& r4, const esimd_simd<uint32_t, 4>& r5,
    const esimd_simd<uint32_t, 4>& r6, const esimd_simd<uint32_t, 4>& r7) {
    esimd_simd<uint32_t, 8> t0, t1, t2, t3;
    t0.select<4, 2>(0) = r0; t0.select<4, 2>(1) = r1;
    t1.select<4, 2>(0) = r2; t1.select<4, 2>(1) = r3;
    t2.select<4, 2>(0) = r4; t2.select<4, 2>(1) = r5;
    t3.select<4, 2>(0) = r6; t3.select<4, 2>(1) = r7;

    auto q0 = t0.bit_cast_view<uint64_t>();
    auto q1 = t1.bit_cast_view<uint64_t>();
    auto q2 = t2.bit_cast_view<uint64_t>();
    auto q3 = t3.bit_cast_view<uint64_t>();

    esimd_simd<uint64_t, 8> u_lo, u_hi;
    u_lo.select<4, 2>(0) = q0;
    u_lo.select<4, 2>(1) = q1;
    u_hi.select<4, 2>(0) = q2;
    u_hi.select<4, 2>(1) = q3;
    auto lo32 = u_lo.bit_cast_view<uint32_t>();
    auto hi32 = u_hi.bit_cast_view<uint32_t>();

    esimd_simd<uint32_t, 32> out;
    out.select<4, 1>(0)  = lo32.select<4, 1>(0);
    out.select<4, 1>(4)  = hi32.select<4, 1>(0);
    out.select<4, 1>(8)  = lo32.select<4, 1>(4);
    out.select<4, 1>(12) = hi32.select<4, 1>(4);
    out.select<4, 1>(16) = lo32.select<4, 1>(8);
    out.select<4, 1>(20) = hi32.select<4, 1>(8);
    out.select<4, 1>(24) = lo32.select<4, 1>(12);
    out.select<4, 1>(28) = hi32.select<4, 1>(12);
    esimd::slm_block_store<uint32_t, 32>(slm_off, out);
}

SYCL_ESIMD_FUNCTION inline void f16_transpose_8x8_u32_to_slm(
    int slm_off,
    esimd_simd<uint32_t, 8> r0, esimd_simd<uint32_t, 8> r1,
    esimd_simd<uint32_t, 8> r2, esimd_simd<uint32_t, 8> r3,
    esimd_simd<uint32_t, 8> r4, esimd_simd<uint32_t, 8> r5,
    esimd_simd<uint32_t, 8> r6, esimd_simd<uint32_t, 8> r7) {
    f16_transpose_8x4_u32_to_slm(
        slm_off,
        r0.select<4, 1>(0).read(), r1.select<4, 1>(0).read(), r2.select<4, 1>(0).read(), r3.select<4, 1>(0).read(),
        r4.select<4, 1>(0).read(), r5.select<4, 1>(0).read(), r6.select<4, 1>(0).read(), r7.select<4, 1>(0).read());
    f16_transpose_8x4_u32_to_slm(
        slm_off + 128,
        r0.select<4, 1>(4).read(), r1.select<4, 1>(4).read(), r2.select<4, 1>(4).read(), r3.select<4, 1>(4).read(),
        r4.select<4, 1>(4).read(), r5.select<4, 1>(4).read(), r6.select<4, 1>(4).read(), r7.select<4, 1>(4).read());
}

// =========================================================================
// Engine 2: Native 128x256 CAB4 48KB WG=32 GRF=256 (NT: B[N, K] RowMajor!)
// =========================================================================
template <typename OutT, EpilogueKind Epi = EpilogueKind::None, bool StreamB = false, bool L1StreamB = false>
SYCL_ESIMD_FUNCTION inline void f16_gemm_128x256_cab4_nt_body(
    sycl::nd_item<1> it,
    const f16* A, const f16* B, OutT* C,
    const OutT* bias, const OutT* residual,
    int N, int K, int grid_n, int swizzle) {
    constexpr int kBM_ = 128;
    constexpr int kBN_ = 256;
    constexpr int kBK16_ = 16;
    constexpr int kBNtiles = kBN_ / 8;                   // 32
    constexpr int kABufBytes = kBM_ * kBK16_ * 2;        // 4096
    constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 8192
    constexpr int kStageBytes = kABufBytes + kBBufBytes; // 12288
    constexpr int kSlmBytes = 4 * kStageBytes;           // 49152 (48 KB -> 2 WGs/Xe-core!)

    esimd::slm_init<kSlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id()); // 0..31
    int bm, bn;
    if (swizzle == 1) {
        bm = gid / grid_n;
        bn = gid % grid_n;
    } else {
        const int swz_m = (swizzle < 0) ? -swizzle : swizzle;
        const int blk_n = (swizzle < 0)
                              ? (((grid_n & 3) == 0) ? 4 : grid_n)
                              : (((grid_n & 7) == 0) ? 8 : (((grid_n & 3) == 0) ? 4 : grid_n));
        const int n_blks = grid_n / blk_n;
        const int blk_size = swz_m * blk_n;
        const int blk_id = gid / blk_size;
        const int in_blk = gid % blk_size;
        const int band = blk_id / n_blks;
        int blk_col = blk_id % n_blks;
        if ((band & 1) != 0) {
            blk_col = n_blks - 1 - blk_col;
        }
        bm = band * swz_m + (in_blk / blk_n);
        bn = blk_col * blk_n + (in_blk % blk_n);
    }

    const int tid_m = tid >> 3;    // 0..3 (32 rows each)
    const int tid_n = tid & 7;     // 0..7 (32 cols each)
    const int lane_half = tid & 1; // 0..1
    const int nk16 = K / kBK16_;   // Guaranteed multiple of 4 (K % 64 == 0)

    const int a_slm_store_off = (tid_m * 2 + lane_half) * 512 + ((tid & 7) >> 1) * 128;
    const int a_read_off = (tid_m * 2 + lane_half) * 512;
    const int b_slm_store_off = kABufBytes + tid * kBOpBytes; // 1 full N-tile per thread!
    const int b_read_off_base = kABufBytes + (tid_n * 4) * kBOpBytes;

    const size_t k_stride = static_cast<size_t>(K);
    const uint64_t k_stride_bytes = static_cast<uint64_t>(k_stride) * 2ULL;

    const uint64_t ap_init = reinterpret_cast<uint64_t>(
        reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(bm * kBM_ + tid * 4) * k_stride);
    esimd_simd<uint64_t, 4> ap_vec;
    ap_vec[0] = ap_init;
    ap_vec[1] = ap_init + k_stride_bytes;
    ap_vec[2] = ap_init + 2ULL * k_stride_bytes;
    ap_vec[3] = ap_init + 3ULL * k_stride_bytes;

    const uint64_t bp_init = reinterpret_cast<uint64_t>(
        reinterpret_cast<const uint16_t*>(B) + static_cast<size_t>(bn * kBN_ + tid * 8) * k_stride);
    esimd_simd<uint64_t, 8> bp_vec;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        bp_vec[r] = bp_init + static_cast<uint64_t>(r) * k_stride_bytes;
    }

    constexpr esimd::properties props128_ca{
        esimd::alignment<128>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props64_ca{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props64_l1st_l2ca{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props64_st{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};

    esimd_simd<uint16_t, 64> a0_0, a0_1, a0_2, a0_3;
    esimd_simd<uint16_t, 64> a1_0, a1_1, a1_2, a1_3;
    esimd_simd<uint32_t, 16> b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7;
    esimd_simd<uint32_t, 16> b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7;

    auto load_a_row = [&](int r) SYCL_ESIMD_FUNCTION -> esimd_simd<uint16_t, 64> {
        return esimd::block_load<uint16_t, 64>(
            reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(ap_vec[r])), props128_ca);
    };
    auto load_a0_r0 = [&]() SYCL_ESIMD_FUNCTION { a0_0 = load_a_row(0); };
    auto load_a0_r1 = [&]() SYCL_ESIMD_FUNCTION { a0_1 = load_a_row(1); };
    auto load_a0_r2 = [&]() SYCL_ESIMD_FUNCTION { a0_2 = load_a_row(2); };
    auto load_a0_r3 = [&]() SYCL_ESIMD_FUNCTION { a0_3 = load_a_row(3); ap_vec += 128ULL; };
    auto load_a1_r0 = [&]() SYCL_ESIMD_FUNCTION { a1_0 = load_a_row(0); };
    auto load_a1_r1 = [&]() SYCL_ESIMD_FUNCTION { a1_1 = load_a_row(1); };
    auto load_a1_r2 = [&]() SYCL_ESIMD_FUNCTION { a1_2 = load_a_row(2); };
    auto load_a1_r3 = [&]() SYCL_ESIMD_FUNCTION { a1_3 = load_a_row(3); ap_vec += 128ULL; };

    auto load_b_row64 = [&](int idx) SYCL_ESIMD_FUNCTION -> esimd_simd<uint32_t, 16> {
        const auto* p = reinterpret_cast<const uint32_t*>(static_cast<uint64_t>(bp_vec[idx]));
        if constexpr (StreamB) {
            return esimd::block_load<uint32_t, 16>(p, props64_st);
        } else if constexpr (L1StreamB) {
            return esimd::block_load<uint32_t, 16>(p, props64_l1st_l2ca);
        } else {
            return esimd::block_load<uint32_t, 16>(p, props64_ca);
        }
    };
    auto load_b0_lo = [&]() SYCL_ESIMD_FUNCTION {
        b0_0 = load_b_row64(0); b0_1 = load_b_row64(1);
        b0_2 = load_b_row64(2); b0_3 = load_b_row64(3);
        bp_vec.template select<4, 1>(0) += 64ULL;
    };
    auto load_b0_hi = [&]() SYCL_ESIMD_FUNCTION {
        b0_4 = load_b_row64(4); b0_5 = load_b_row64(5);
        b0_6 = load_b_row64(6); b0_7 = load_b_row64(7);
        bp_vec.template select<4, 1>(4) += 64ULL;
    };
    auto load_b1_lo = [&]() SYCL_ESIMD_FUNCTION {
        b1_0 = load_b_row64(0); b1_1 = load_b_row64(1);
        b1_2 = load_b_row64(2); b1_3 = load_b_row64(3);
        bp_vec.template select<4, 1>(0) += 64ULL;
    };
    auto load_b1_hi = [&]() SYCL_ESIMD_FUNCTION {
        b1_4 = load_b_row64(4); b1_5 = load_b_row64(5);
        b1_6 = load_b_row64(6); b1_7 = load_b_row64(7);
        bp_vec.template select<4, 1>(4) += 64ULL;
    };

    auto store_buf_nt = [&](int buf, int a_koff, int b_ku,
                            esimd_simd<uint16_t, 64>& ar0, esimd_simd<uint16_t, 64>& ar1,
                            esimd_simd<uint16_t, 64>& ar2, esimd_simd<uint16_t, 64>& ar3,
                            esimd_simd<uint32_t, 16>& br0, esimd_simd<uint32_t, 16>& br1,
                            esimd_simd<uint32_t, 16>& br2, esimd_simd<uint32_t, 16>& br3,
                            esimd_simd<uint32_t, 16>& br4, esimd_simd<uint32_t, 16>& br5,
                            esimd_simd<uint32_t, 16>& br6, esimd_simd<uint32_t, 16>& br7) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
        esimd_simd<uint16_t, 64> ak;
        ak.template select<16, 1>(0)  = ar0.template select<16, 1>(a_koff);
        ak.template select<16, 1>(16) = ar1.template select<16, 1>(a_koff);
        ak.template select<16, 1>(32) = ar2.template select<16, 1>(a_koff);
        ak.template select<16, 1>(48) = ar3.template select<16, 1>(a_koff);
        esimd::slm_block_store<uint16_t, 64>(base + a_slm_store_off, ak);

        f16_transpose_8x8_u32_to_slm(
            base + b_slm_store_off,
            br0.template select<8, 1>(b_ku).read(), br1.template select<8, 1>(b_ku).read(),
            br2.template select<8, 1>(b_ku).read(), br3.template select<8, 1>(b_ku).read(),
            br4.template select<8, 1>(b_ku).read(), br5.template select<8, 1>(b_ku).read(),
            br6.template select<8, 1>(b_ku).read(), br7.template select<8, 1>(b_ku).read());
    };

    esimd_simd<float, 64> acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;

    esimd_simd<f16, 128> cur_b0, cur_b1, cur_b2, cur_b3, cur_a01, cur_a23;

    auto load_slm_ops = [&](int r_buf) SYCL_ESIMD_FUNCTION {
        const int a_off = r_buf * kStageBytes + a_read_off;
        const int b_off = r_buf * kStageBytes + b_read_off_base;
        cur_b0  = esimd::slm_block_load<f16, 128>(b_off + 0 * kBOpBytes);
        cur_b1  = esimd::slm_block_load<f16, 128>(b_off + 1 * kBOpBytes);
        cur_b2  = esimd::slm_block_load<f16, 128>(b_off + 2 * kBOpBytes);
        cur_b3  = esimd::slm_block_load<f16, 128>(b_off + 3 * kBOpBytes);
        cur_a01 = esimd::slm_block_load<f16, 128>(a_off);
        cur_a23 = esimd::slm_block_load<f16, 128>(a_off + 256);
    };

    auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
        esimd_simd<f16, 64> a0 = cur_a01.template select<64, 1>(0);
        esimd_simd<f16, 64> a1 = cur_a01.template select<64, 1>(64);
        esimd_simd<f16, 64> a2 = cur_a23.template select<64, 1>(0);
        esimd_simd<f16, 64> a3 = cur_a23.template select<64, 1>(64);

        acc[3][0] = esimd::xmx::dpasw<8, 8, float>(acc[3][0], cur_b0, a3);
        acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], cur_b1, a0);
        acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], cur_b1, a1);
        acc[2][1] = esimd::xmx::dpasw<8, 8, float>(acc[2][1], cur_b1, a2);
        acc[3][1] = esimd::xmx::dpasw<8, 8, float>(acc[3][1], cur_b1, a3);
        acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], cur_b0, a0);
        acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], cur_b0, a1);
        acc[2][0] = esimd::xmx::dpasw<8, 8, float>(acc[2][0], cur_b0, a2);

        acc[3][2] = esimd::xmx::dpasw<8, 8, float>(acc[3][2], cur_b2, a3);
        acc[0][3] = esimd::xmx::dpasw<8, 8, float>(acc[0][3], cur_b3, a0);
        acc[1][3] = esimd::xmx::dpasw<8, 8, float>(acc[1][3], cur_b3, a1);
        acc[2][3] = esimd::xmx::dpasw<8, 8, float>(acc[2][3], cur_b3, a2);
        acc[3][3] = esimd::xmx::dpasw<8, 8, float>(acc[3][3], cur_b3, a3);
        acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], cur_b2, a0);
        acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], cur_b2, a1);
        acc[2][2] = esimd::xmx::dpasw<8, 8, float>(acc[2][2], cur_b2, a2);
    };

    auto step_cab4_nt = [&](int next_r_buf, int w_buf, int a_koff, int b_ku,
                            esimd_simd<uint16_t, 64>& ar0, esimd_simd<uint16_t, 64>& ar1,
                            esimd_simd<uint16_t, 64>& ar2, esimd_simd<uint16_t, 64>& ar3,
                            esimd_simd<uint32_t, 16>& br0, esimd_simd<uint32_t, 16>& br1,
                            esimd_simd<uint32_t, 16>& br2, esimd_simd<uint32_t, 16>& br3,
                            esimd_simd<uint32_t, 16>& br4, esimd_simd<uint32_t, 16>& br5,
                            esimd_simd<uint32_t, 16>& br6, esimd_simd<uint32_t, 16>& br7,
                            auto&& do_load_b, auto&& do_load_a1) SYCL_ESIMD_FUNCTION {
        compute_ops();
        f16_sbar_wait();
        f16_slm_fence_group();
        f16_sbar_signal();

        store_buf_nt(w_buf, a_koff, b_ku, ar0, ar1, ar2, ar3, br0, br1, br2, br3, br4, br5, br6, br7);
        do_load_b();
        do_load_a1();
        load_slm_ops(next_r_buf);
    };

    auto noop = []() SYCL_ESIMD_FUNCTION {};

    // Prologue (nk16 >= 4, multiple of 4):
    load_a0_r0(); load_a0_r1(); load_a0_r2(); load_a0_r3();
    load_b0_lo(); load_b0_hi(); // B(0, 1)
    store_buf_nt(0, 0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7);
    f16_slm_fence_group();
    f16_sbar_signal(); // SLM[0]
    store_buf_nt(1, 16, 8, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7);
    load_b1_lo(); load_b1_hi(); // B(2, 3)
    f16_sbar_wait();            // SLM[0] visible
    f16_slm_fence_group();
    f16_sbar_signal();          // SLM[1]
    store_buf_nt(2, 32, 0, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7);
    load_slm_ops(0);
    if (nk16 > 4) {
        load_b0_lo(); load_b0_hi(); // B(4, 5)
        load_a1_r0(); load_a1_r1(); load_a1_r2(); load_a1_r3(); // A(4..7)
    }

    int kt = 0;
    for (; kt + 12 < nk16; kt += 8) {
        step_cab4_nt(1, 3, 48, 8, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                     load_b1_lo, load_a0_r0);
        step_cab4_nt(2, 0,  0, 0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                     load_b1_hi, load_a0_r1);
        step_cab4_nt(3, 1, 16, 8, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                     load_b0_lo, load_a0_r2);
        step_cab4_nt(0, 2, 32, 0, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                     load_b0_hi, load_a0_r3);

        step_cab4_nt(1, 3, 48, 8, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                     load_b1_lo, load_a1_r0);
        step_cab4_nt(2, 0,  0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                     load_b1_hi, load_a1_r1);
        step_cab4_nt(3, 1, 16, 8, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                     load_b0_lo, load_a1_r2);
        step_cab4_nt(0, 2, 32, 0, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                     load_b0_hi, load_a1_r3);
    }

    auto drain_last3 = [&]() SYCL_ESIMD_FUNCTION {
        compute_ops();
        f16_sbar_wait();
        f16_slm_fence_group();
        f16_sbar_signal();
        load_slm_ops(2);
        compute_ops();
        f16_sbar_wait();
        load_slm_ops(3);
        compute_ops();
    };

    const int rem = nk16 - kt;
    if (rem == 12) {
        step_cab4_nt(1, 3, 48, 8, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                     load_b1_lo, load_a0_r0);
        step_cab4_nt(2, 0,  0, 0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                     load_b1_hi, load_a0_r1);
        step_cab4_nt(3, 1, 16, 8, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                     load_b0_lo, load_a0_r2);
        step_cab4_nt(0, 2, 32, 0, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                     load_b0_hi, load_a0_r3);

        step_cab4_nt(1, 3, 48, 8, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                     load_b1_lo, noop);
        step_cab4_nt(2, 0,  0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                     load_b1_hi, noop);
        step_cab4_nt(3, 1, 16, 8, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                     noop, noop);
        step_cab4_nt(0, 2, 32, 0, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                     noop, noop);

        step_cab4_nt(1, 3, 48, 8, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                     noop, noop);
        drain_last3();
    } else if (rem == 8) {
        step_cab4_nt(1, 3, 48, 8, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                     load_b1_lo, noop);
        step_cab4_nt(2, 0,  0, 0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                     load_b1_hi, noop);
        step_cab4_nt(3, 1, 16, 8, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                     noop, noop);
        step_cab4_nt(0, 2, 32, 0, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                     noop, noop);

        step_cab4_nt(1, 3, 48, 8, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                     noop, noop);
        drain_last3();
    } else {
        step_cab4_nt(1, 3, 48, 8, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                     noop, noop);
        drain_last3();
    }

    const int m_base = bm * kBM_ + tid_m * 32;
    const int n_base = bn * kBN_ + tid_n * 32;
    f16_cab4_epilogue_store<OutT, Epi>(acc, C, bias, residual, m_base, n_base, N);
}

// =========================================================================
// Engine 3: 256x128 DB48K WG=32 GRF=256 (NN: M%256==0, N%128==0, K%64==0)
// =========================================================================
template <typename OutT, bool HasEpi>
SYCL_ESIMD_FUNCTION inline void f16_gemm_256x128_db48k_nn_body(
    sycl::nd_item<1> it,
    const f16* A, const f16* B, OutT* C,
    const OutT* bias, const OutT* residual,
    int N, int K, int grid_n, int swizzle, int epi_kind) {
    constexpr int kBM_ = 256;
    constexpr int kBN_ = 128;
    constexpr int kBNtiles = kBN_ / 8;                   // 16
    constexpr int kAStepBytes = kBM_ * kDpasK16 * 2;     // 8192
    constexpr int kABufBytes = kKSteps * kAStepBytes;    // 16384
    constexpr int kBStepBytes = kBNtiles * kBOpBytes;    // 4096
    constexpr int kBBufBytes = kKSteps * kBStepBytes;    // 8192
    constexpr int kStageBytes = kABufBytes + kBBufBytes; // 24576
    constexpr int kSlmBytes = 2 * kStageBytes;           // 49152

    esimd::slm_init<kSlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id());
    int bm, bn;
    if (swizzle == 1) {
        bm = gid / grid_n;
        bn = gid % grid_n;
    } else {
        const int blk_n = ((grid_n & 7) == 0) ? 8 : (((grid_n & 3) == 0) ? 4 : grid_n);
        const int n_blks = grid_n / blk_n;
        const int blk_size = swizzle * blk_n;
        const int blk_id = gid / blk_size;
        const int in_blk = gid % blk_size;
        const int band = blk_id / n_blks;
        int blk_col = blk_id % n_blks;
        if ((band & 1) != 0) blk_col = n_blks - 1 - blk_col;
        bm = band * swizzle + (in_blk / blk_n);
        bn = blk_col * blk_n + (in_blk % blk_n);
    }

    const int tid_m = tid >> 2;
    const int tid_n = tid & 3;
    const int lane_half = tid & 1;
    const int nk = K / kBK32;

    const int a_slm_lo_off = (tid_m * 2 + 0) * 512 + (tid & 3) * 128;
    const int a_slm_hi_off = (tid_m * 2 + 1) * 512 + (tid & 3) * 128;
    const int a_read_off = (tid_m * 2 + lane_half) * 512;

    const int b_i = tid >> 1;
    const int b_half = tid & 1;
    const int b_kstep = b_i >> 3;
    const int b_i_in = b_i & 7;
    const int b_slm_tile_base = kABufBytes + (b_kstep * kBNtiles + b_half * 8) * kBOpBytes + b_i_in * 32;
    const int b_read_off_base = kABufBytes + (tid_n * 4) * kBOpBytes;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t n_stride = static_cast<size_t>(N);
    const size_t b_k_step = static_cast<size_t>(kBK32) * n_stride;
    const uint16_t* ap_base =
        reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(bm * kBM_ + tid * 8) * k_stride;
    const uint16_t* ap0 = ap_base;
    const uint16_t* ap1 = ap_base + k_stride;
    const uint16_t* ap2 = ap_base + 2 * k_stride;
    const uint16_t* ap3 = ap_base + 3 * k_stride;
    const uint16_t* ap4 = ap_base + 4 * k_stride;
    const uint16_t* ap5 = ap_base + 5 * k_stride;
    const uint16_t* ap6 = ap_base + 6 * k_stride;
    const uint16_t* ap7 = ap_base + 7 * k_stride;

    const uint16_t* bp0 =
        reinterpret_cast<const uint16_t*>(B) + static_cast<size_t>(2 * b_i) * n_stride + bn * kBN_ + b_half * 64;
    const uint16_t* bp1 = bp0 + n_stride;

    constexpr esimd::properties props128{
        esimd::alignment<128>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<uint16_t, 64> al0_0, al0_1, al0_2, al0_3;
    esimd_simd<uint16_t, 64> al1_0, al1_1, al1_2, al1_3;
    esimd_simd<uint16_t, 64> ah_0, ah_1, ah_2, ah_3;
    esimd_simd<uint16_t, 64> b_lo64, b_hi64;

    auto load_al0 = [&]() SYCL_ESIMD_FUNCTION {
        al0_0 = esimd::block_load<uint16_t, 64>(ap0, props128); ap0 += 64;
        al0_1 = esimd::block_load<uint16_t, 64>(ap1, props128); ap1 += 64;
        al0_2 = esimd::block_load<uint16_t, 64>(ap2, props128); ap2 += 64;
        al0_3 = esimd::block_load<uint16_t, 64>(ap3, props128); ap3 += 64;
    };
    auto load_al1 = [&]() SYCL_ESIMD_FUNCTION {
        al1_0 = esimd::block_load<uint16_t, 64>(ap0, props128); ap0 += 64;
        al1_1 = esimd::block_load<uint16_t, 64>(ap1, props128); ap1 += 64;
        al1_2 = esimd::block_load<uint16_t, 64>(ap2, props128); ap2 += 64;
        al1_3 = esimd::block_load<uint16_t, 64>(ap3, props128); ap3 += 64;
    };
    auto load_ahi = [&]() SYCL_ESIMD_FUNCTION {
        ah_0 = esimd::block_load<uint16_t, 64>(ap4, props128); ap4 += 64;
        ah_1 = esimd::block_load<uint16_t, 64>(ap5, props128); ap5 += 64;
        ah_2 = esimd::block_load<uint16_t, 64>(ap6, props128); ap6 += 64;
        ah_3 = esimd::block_load<uint16_t, 64>(ap7, props128); ap7 += 64;
    };
    auto load_b = [&]() SYCL_ESIMD_FUNCTION {
        b_lo64 = esimd::block_load<uint16_t, 64>(bp0, props128); bp0 += b_k_step;
        b_hi64 = esimd::block_load<uint16_t, 64>(bp1, props128); bp1 += b_k_step;
    };

    auto store_part1 = [&](int buf, int ah_base,
                           esimd_simd<uint16_t, 64>& r0, esimd_simd<uint16_t, 64>& r1,
                           esimd_simd<uint16_t, 64>& r2, esimd_simd<uint16_t, 64>& r3) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
        esimd_simd<uint16_t, 64> ak0, ak1;
        ak0.template select<16, 1>(0)  = r0.template select<16, 1>(ah_base);
        ak0.template select<16, 1>(16) = r1.template select<16, 1>(ah_base);
        ak0.template select<16, 1>(32) = r2.template select<16, 1>(ah_base);
        ak0.template select<16, 1>(48) = r3.template select<16, 1>(ah_base);
        ak1.template select<16, 1>(0)  = ah_0.template select<16, 1>(ah_base);
        ak1.template select<16, 1>(16) = ah_1.template select<16, 1>(ah_base);
        ak1.template select<16, 1>(32) = ah_2.template select<16, 1>(ah_base);
        ak1.template select<16, 1>(48) = ah_3.template select<16, 1>(ah_base);
        esimd::slm_block_store<uint16_t, 64>(base + a_slm_lo_off, ak0);
        esimd::slm_block_store<uint16_t, 64>(base + a_slm_hi_off, ak1);

        ak0.template select<16, 1>(0)  = r0.template select<16, 1>(ah_base + 16);
        ak0.template select<16, 1>(16) = r1.template select<16, 1>(ah_base + 16);
        ak0.template select<16, 1>(32) = r2.template select<16, 1>(ah_base + 16);
        ak0.template select<16, 1>(48) = r3.template select<16, 1>(ah_base + 16);
        ak1.template select<16, 1>(0)  = ah_0.template select<16, 1>(ah_base + 16);
        ak1.template select<16, 1>(16) = ah_1.template select<16, 1>(ah_base + 16);
        ak1.template select<16, 1>(32) = ah_2.template select<16, 1>(ah_base + 16);
        ak1.template select<16, 1>(48) = ah_3.template select<16, 1>(ah_base + 16);
        esimd::slm_block_store<uint16_t, 64>(base + kAStepBytes + a_slm_lo_off, ak0);
        esimd::slm_block_store<uint16_t, 64>(base + kAStepBytes + a_slm_hi_off, ak1);

        esimd_simd<uint16_t, 64> p0;
        p0.template select<32, 2>(0) = b_lo64.template select<32, 1>(0);
        p0.template select<32, 2>(1) = b_hi64.template select<32, 1>(0);
        esimd_simd<uint32_t, 32> b32_0 = p0.template bit_cast_view<uint32_t>();
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            esimd::slm_block_store<uint32_t, 8>(
                base + b_slm_tile_base + t * kBOpBytes,
                b32_0.template select<8, 1>(t * 8).read());
        }
    };

    auto store_part2 = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
        esimd_simd<uint16_t, 64> p1;
        p1.template select<32, 2>(0) = b_lo64.template select<32, 1>(32);
        p1.template select<32, 2>(1) = b_hi64.template select<32, 1>(32);
        esimd_simd<uint32_t, 32> b32_1 = p1.template bit_cast_view<uint32_t>();
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            esimd::slm_block_store<uint32_t, 8>(
                base + b_slm_tile_base + (4 + t) * kBOpBytes,
                b32_1.template select<8, 1>(t * 8).read());
        }
    };

    esimd_simd<float, 64> acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;

    auto run_dpasw_01 = [&](esimd_simd<f16, 128>& a01, esimd_simd<f16, 128>& a23,
                            const esimd_simd<f16, 128>& b0, const esimd_simd<f16, 128>& b1) SYCL_ESIMD_FUNCTION {
        esimd_simd<f16, 64> a0 = a01.template select<64, 1>(0);
        esimd_simd<f16, 64> a1 = a01.template select<64, 1>(64);
        esimd_simd<f16, 64> a2 = a23.template select<64, 1>(0);
        esimd_simd<f16, 64> a3 = a23.template select<64, 1>(64);
        acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
        acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
        acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
        acc[2][1] = esimd::xmx::dpasw<8, 8, float>(acc[2][1], b1, a2);
        acc[3][1] = esimd::xmx::dpasw<8, 8, float>(acc[3][1], b1, a3);
        acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
        acc[2][0] = esimd::xmx::dpasw<8, 8, float>(acc[2][0], b0, a2);
        acc[3][0] = esimd::xmx::dpasw<8, 8, float>(acc[3][0], b0, a3);
    };

    auto run_dpasw_23 = [&](esimd_simd<f16, 128>& a01, esimd_simd<f16, 128>& a23,
                            const esimd_simd<f16, 128>& b2, const esimd_simd<f16, 128>& b3) SYCL_ESIMD_FUNCTION {
        esimd_simd<f16, 64> a0 = a01.template select<64, 1>(0);
        esimd_simd<f16, 64> a1 = a01.template select<64, 1>(64);
        esimd_simd<f16, 64> a2 = a23.template select<64, 1>(0);
        esimd_simd<f16, 64> a3 = a23.template select<64, 1>(64);
        acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], b2, a0);
        acc[0][3] = esimd::xmx::dpasw<8, 8, float>(acc[0][3], b3, a0);
        acc[1][3] = esimd::xmx::dpasw<8, 8, float>(acc[1][3], b3, a1);
        acc[2][3] = esimd::xmx::dpasw<8, 8, float>(acc[2][3], b3, a2);
        acc[3][3] = esimd::xmx::dpasw<8, 8, float>(acc[3][3], b3, a3);
        acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], b2, a1);
        acc[2][2] = esimd::xmx::dpasw<8, 8, float>(acc[2][2], b2, a2);
        acc[3][2] = esimd::xmx::dpasw<8, 8, float>(acc[3][2], b2, a3);
    };

    auto step_stage = [&](int r_buf, int w_buf, int ah_base,
                          esimd_simd<uint16_t, 64>& r0, esimd_simd<uint16_t, 64>& r1,
                          esimd_simd<uint16_t, 64>& r2, esimd_simd<uint16_t, 64>& r3,
                          auto&& do_load_b, auto&& do_load_a4) SYCL_ESIMD_FUNCTION {
        const int a_off0 = r_buf * kStageBytes + a_read_off;
        const int b_off0 = r_buf * kStageBytes + b_read_off_base;
        esimd_simd<f16, 128> a01 = esimd::slm_block_load<f16, 128>(a_off0);
        esimd_simd<f16, 128> a23 = esimd::slm_block_load<f16, 128>(a_off0 + 256);
        esimd_simd<f16, 128> b0 = esimd::slm_block_load<f16, 128>(b_off0 + 0 * kBOpBytes);
        esimd_simd<f16, 128> b1 = esimd::slm_block_load<f16, 128>(b_off0 + 1 * kBOpBytes);
        esimd_simd<f16, 128> b2 = esimd::slm_block_load<f16, 128>(b_off0 + 2 * kBOpBytes);
        esimd_simd<f16, 128> b3 = esimd::slm_block_load<f16, 128>(b_off0 + 3 * kBOpBytes);

        store_part1(w_buf, ah_base, r0, r1, r2, r3);
        run_dpasw_01(a01, a23, b0, b1);

        store_part2(w_buf);
        do_load_b();
        run_dpasw_23(a01, a23, b2, b3);

        f16_slm_fence_group();
        do_load_a4();

        const int a_off1 = a_off0 + kAStepBytes;
        const int b_off1 = b_off0 + kBStepBytes;
        a01 = esimd::slm_block_load<f16, 128>(a_off1);
        a23 = esimd::slm_block_load<f16, 128>(a_off1 + 256);
        b0 = esimd::slm_block_load<f16, 128>(b_off1 + 0 * kBOpBytes);
        b1 = esimd::slm_block_load<f16, 128>(b_off1 + 1 * kBOpBytes);
        b2 = esimd::slm_block_load<f16, 128>(b_off1 + 2 * kBOpBytes);
        b3 = esimd::slm_block_load<f16, 128>(b_off1 + 3 * kBOpBytes);

        esimd_simd<f16, 64> a0 = a01.template select<64, 1>(0);
        esimd_simd<f16, 64> a1 = a01.template select<64, 1>(64);
        esimd_simd<f16, 64> a2 = a23.template select<64, 1>(0);
        esimd_simd<f16, 64> a3 = a23.template select<64, 1>(64);

        acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
        acc[2][1] = esimd::xmx::dpasw<8, 8, float>(acc[2][1], b1, a2);
        acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], b2, a0);
        acc[2][3] = esimd::xmx::dpasw<8, 8, float>(acc[2][3], b3, a2);

        f16_sbar_signal();

        acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
        acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
        acc[2][0] = esimd::xmx::dpasw<8, 8, float>(acc[2][0], b0, a2);
        acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
        acc[3][0] = esimd::xmx::dpasw<8, 8, float>(acc[3][0], b0, a3);
        acc[3][1] = esimd::xmx::dpasw<8, 8, float>(acc[3][1], b1, a3);

        acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], b2, a1);
        acc[0][3] = esimd::xmx::dpasw<8, 8, float>(acc[0][3], b3, a0);
        acc[2][2] = esimd::xmx::dpasw<8, 8, float>(acc[2][2], b2, a2);
        acc[1][3] = esimd::xmx::dpasw<8, 8, float>(acc[1][3], b3, a1);
        acc[3][2] = esimd::xmx::dpasw<8, 8, float>(acc[3][2], b2, a3);
        acc[3][3] = esimd::xmx::dpasw<8, 8, float>(acc[3][3], b3, a3);

        f16_sbar_wait();
    };

    auto final_stage = [&](int r_buf) SYCL_ESIMD_FUNCTION {
        const int a_off0 = r_buf * kStageBytes + a_read_off;
        const int b_off0 = r_buf * kStageBytes + b_read_off_base;
        esimd_simd<f16, 128> a01 = esimd::slm_block_load<f16, 128>(a_off0);
        esimd_simd<f16, 128> a23 = esimd::slm_block_load<f16, 128>(a_off0 + 256);
        esimd_simd<f16, 128> b0 = esimd::slm_block_load<f16, 128>(b_off0 + 0 * kBOpBytes);
        esimd_simd<f16, 128> b1 = esimd::slm_block_load<f16, 128>(b_off0 + 1 * kBOpBytes);
        esimd_simd<f16, 128> b2 = esimd::slm_block_load<f16, 128>(b_off0 + 2 * kBOpBytes);
        esimd_simd<f16, 128> b3 = esimd::slm_block_load<f16, 128>(b_off0 + 3 * kBOpBytes);
        run_dpasw_01(a01, a23, b0, b1);
        run_dpasw_23(a01, a23, b2, b3);

        const int a_off1 = a_off0 + kAStepBytes;
        const int b_off1 = b_off0 + kBStepBytes;
        a01 = esimd::slm_block_load<f16, 128>(a_off1);
        a23 = esimd::slm_block_load<f16, 128>(a_off1 + 256);
        b0 = esimd::slm_block_load<f16, 128>(b_off1 + 0 * kBOpBytes);
        b1 = esimd::slm_block_load<f16, 128>(b_off1 + 1 * kBOpBytes);
        b2 = esimd::slm_block_load<f16, 128>(b_off1 + 2 * kBOpBytes);
        b3 = esimd::slm_block_load<f16, 128>(b_off1 + 3 * kBOpBytes);
        run_dpasw_01(a01, a23, b0, b1);
        run_dpasw_23(a01, a23, b2, b3);
    };
    auto noop = []() SYCL_ESIMD_FUNCTION {};

    load_al0();
    load_ahi();
    load_b();
    store_part1(0, 0, al0_0, al0_1, al0_2, al0_3);
    store_part2(0);
    f16_slm_fence_group();
    f16_sbar_signal();
    load_b();
    if (nk > 2) load_al1();
    f16_sbar_wait();

    int kt = 0;
    for (; kt + 3 < nk - 2; kt += 4) {
        step_stage(0, 1, 32, al0_0, al0_1, al0_2, al0_3, load_b, load_ahi);
        step_stage(1, 0, 0,  al1_0, al1_1, al1_2, al1_3, load_b, load_al0);
        step_stage(0, 1, 32, al1_0, al1_1, al1_2, al1_3, load_b, load_ahi);
        step_stage(1, 0, 0,  al0_0, al0_1, al0_2, al0_3, load_b, load_al1);
    }

    if (kt + 1 < nk - 2) {
        step_stage(0, 1, 32, al0_0, al0_1, al0_2, al0_3, load_b, load_ahi);
        step_stage(1, 0, 0,  al1_0, al1_1, al1_2, al1_3, load_b, noop);
        step_stage(0, 1, 32, al1_0, al1_1, al1_2, al1_3, noop, noop);
        final_stage(1);
    } else {
        step_stage(0, 1, 32, al0_0, al0_1, al0_2, al0_3, noop, noop);
        final_stage(1);
    }

    const int m_base = bm * kBM_ + tid_m * 32;
    const int n_base = bn * kBN_ + tid_n * 32;
    esimd_simd<float, 16> bias0(0.0f), bias1(0.0f);
    if constexpr (HasEpi) {
        if (f16_epi_has_bias(epi_kind)) {
            f16_load_bias32<OutT>(bias, n_base, bias0, bias1);
        }
    }

#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            esimd_simd<float, 16> r0, r1;
            r0.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
            r0.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
            r1.template select<8, 1>(0) = acc[h][2].template select<8, 1>(m * 8);
            r1.template select<8, 1>(8) = acc[h][3].template select<8, 1>(m * 8);
            const size_t c_off = static_cast<size_t>(m_base + h * 8 + m) * N + n_base;
            f16_epilogue_store32<OutT, HasEpi>(r0, r1, bias0, bias1, C, residual, c_off, epi_kind);
        }
    }
}

// =========================================================================
// Engine 4: 128x128 SB16K WG=32 GRF=256 (NN GuardM: handles M>=65, N%128==0, K%32==0)
// =========================================================================
template <typename OutT, bool HasEpi>
SYCL_ESIMD_FUNCTION inline void f16_gemm_128x128_sb16k_nn_body(
    sycl::nd_item<1> it,
    const f16* A, const f16* B, OutT* C,
    const OutT* bias, const OutT* residual,
    int M, int N, int K, int grid_n, int swizzle, int epi_kind) {
    constexpr int kBM_ = 128;
    constexpr int kBN_ = 128;
    constexpr int kBNtiles = kBN_ / 8;                         // 16
    constexpr int kAStepBytes = kBM_ * kDpasK16 * 2;           // 4096
    constexpr int kABufBytes = kKSteps * kAStepBytes;          // 8192
    constexpr int kBBufBytes = kKSteps * kBNtiles * kBOpBytes; // 8192
    constexpr int kSlmBytes = kABufBytes + kBBufBytes;         // 16384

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

    const int tid_m = tid >> 2;
    const int tid_n = tid & 3;
    const int lane_half = tid & 1;
    const int nk = K / kBK32;

    const int a_slm_store_off = ((tid >> 2) * 2 + (tid & 1)) * 256 + ((tid >> 1) & 1) * 128;
    const int a_slm_read_off = (tid_m * 2 + lane_half) * 256;

    const int b_i = tid >> 1;
    const int b_half = tid & 1;
    const int b_kstep = b_i >> 3;
    const int b_i_in = b_i & 7;
    const int b_slm_tile_base = kABufBytes + (b_kstep * kBNtiles + b_half * 8) * kBOpBytes + b_i_in * 32;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t n_stride = static_cast<size_t>(N);
    const size_t b_k_step = static_cast<size_t>(kBK32) * n_stride;
    const int a_row0 = bm * kBM_ + tid * 4;
    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(a_row0) * k_stride;
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(B) + static_cast<size_t>(2 * b_i) * n_stride + bn * kBN_ + b_half * 64;

    constexpr esimd::properties props64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props128{
        esimd::alignment<128>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<uint16_t, 32> a_reg[4];
    esimd_simd<uint16_t, 64> b_lo64, b_hi64;

    auto stage_load = [&]() SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (a_row0 + r < M) {
                a_reg[r] = esimd::block_load<uint16_t, 32>(ap + r * k_stride, props64);
            } else {
                a_reg[r] = 0;
            }
        }
        b_lo64 = esimd::block_load<uint16_t, 64>(bp, props128);
        b_hi64 = esimd::block_load<uint16_t, 64>(bp + n_stride, props128);
        ap += kBK32;
        bp += b_k_step;
    };

    auto stage_store = [&]() SYCL_ESIMD_FUNCTION {
        esimd_simd<uint16_t, 64> ak0, ak1;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            ak0.template select<16, 1>(r * 16) = a_reg[r].template select<16, 1>(0);
            ak1.template select<16, 1>(r * 16) = a_reg[r].template select<16, 1>(16);
        }
        esimd::slm_block_store<uint16_t, 64>(a_slm_store_off, ak0);
        esimd::slm_block_store<uint16_t, 64>(kAStepBytes + a_slm_store_off, ak1);

        esimd_simd<uint16_t, 64> bp0, bp1;
        bp0.template select<32, 2>(0) = b_lo64.template select<32, 1>(0);
        bp0.template select<32, 2>(1) = b_hi64.template select<32, 1>(0);
        bp1.template select<32, 2>(0) = b_lo64.template select<32, 1>(32);
        bp1.template select<32, 2>(1) = b_hi64.template select<32, 1>(32);
        esimd_simd<uint32_t, 32> b32_0 = bp0.template bit_cast_view<uint32_t>();
        esimd_simd<uint32_t, 32> b32_1 = bp1.template bit_cast_view<uint32_t>();
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            esimd::slm_block_store<uint32_t, 8>(
                b_slm_tile_base + t * kBOpBytes,
                b32_0.template select<8, 1>(t * 8).read());
            esimd::slm_block_store<uint32_t, 8>(
                b_slm_tile_base + (4 + t) * kBOpBytes,
                b32_1.template select<8, 1>(t * 8).read());
        }
    };

    esimd_simd<float, 64> acc[2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;

    auto compute_kstep0 = [&]() SYCL_ESIMD_FUNCTION {
        esimd_simd<f16, 128> a01 = esimd::slm_block_load<f16, 128>(a_slm_read_off);
        const int b0_off = kABufBytes + (tid_n * 4) * kBOpBytes;
        esimd_simd<f16, 128> b0 = esimd::slm_block_load<f16, 128>(b0_off + 0 * kBOpBytes);
        esimd_simd<f16, 128> b1 = esimd::slm_block_load<f16, 128>(b0_off + 1 * kBOpBytes);
        esimd_simd<f16, 128> b2 = esimd::slm_block_load<f16, 128>(b0_off + 2 * kBOpBytes);
        esimd_simd<f16, 128> b3 = esimd::slm_block_load<f16, 128>(b0_off + 3 * kBOpBytes);
        esimd_simd<f16, 64> a0 = a01.template select<64, 1>(0);
        esimd_simd<f16, 64> a1 = a01.template select<64, 1>(64);

        acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
        acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
        acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
        acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
        acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], b2, a0);
        acc[0][3] = esimd::xmx::dpasw<8, 8, float>(acc[0][3], b3, a0);
        acc[1][3] = esimd::xmx::dpasw<8, 8, float>(acc[1][3], b3, a1);
        acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], b2, a1);
    };

    auto compute_kstep1 = [&](bool do_signal) SYCL_ESIMD_FUNCTION {
        esimd_simd<f16, 128> a01 = esimd::slm_block_load<f16, 128>(kAStepBytes + a_slm_read_off);
        const int b0_off = kABufBytes + (kBNtiles + tid_n * 4) * kBOpBytes;
        esimd_simd<f16, 128> b0 = esimd::slm_block_load<f16, 128>(b0_off + 0 * kBOpBytes);
        esimd_simd<f16, 128> b1 = esimd::slm_block_load<f16, 128>(b0_off + 1 * kBOpBytes);
        esimd_simd<f16, 128> b2 = esimd::slm_block_load<f16, 128>(b0_off + 2 * kBOpBytes);
        esimd_simd<f16, 128> b3 = esimd::slm_block_load<f16, 128>(b0_off + 3 * kBOpBytes);
        esimd_simd<f16, 64> a0 = a01.template select<64, 1>(0);
        esimd_simd<f16, 64> a1 = a01.template select<64, 1>(64);

        acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
        acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
        acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], b2, a0);
        acc[0][3] = esimd::xmx::dpasw<8, 8, float>(acc[0][3], b3, a0);
        if (do_signal) {
            f16_sbar_signal();
        }
        acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
        acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
        acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], b2, a1);
        acc[1][3] = esimd::xmx::dpasw<8, 8, float>(acc[1][3], b3, a1);
    };

    stage_load();
    stage_store();
    f16_slm_fence_group();
    f16_sbar_signal();
    if (nk > 1) stage_load();
    f16_sbar_wait();

    if (nk == 1) {
        compute_kstep0();
        compute_kstep1(false);
    } else {
        for (int kt = 0; kt < nk - 2; ++kt) {
            compute_kstep0();
            compute_kstep1(true);
            f16_sbar_wait();
            stage_store();
            f16_slm_fence_group();
            f16_sbar_signal();
            stage_load();
            f16_sbar_wait();
        }
        compute_kstep0();
        compute_kstep1(true);
        f16_sbar_wait();
        stage_store();
        f16_slm_fence_group();
        f16_sbar_signal();
        f16_sbar_wait();
        compute_kstep0();
        compute_kstep1(false);
    }

    const int m_base = bm * kBM_ + tid_m * 16;
    const int n_base = bn * kBN_ + tid_n * 32;
    esimd_simd<float, 16> bias0(0.0f), bias1(0.0f);
    if constexpr (HasEpi) {
        if (f16_epi_has_bias(epi_kind)) {
            f16_load_bias32<OutT>(bias, n_base, bias0, bias1);
        }
    }

#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int row = m_base + h * 8 + m;
            if (row >= M) continue;
            esimd_simd<float, 16> r0, r1;
            r0.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
            r0.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
            r1.template select<8, 1>(0) = acc[h][2].template select<8, 1>(m * 8);
            r1.template select<8, 1>(8) = acc[h][3].template select<8, 1>(m * 8);
            const size_t c_off = static_cast<size_t>(row) * N + n_base;
            f16_epilogue_store32<OutT, HasEpi>(r0, r1, bias0, bias1, C, residual, c_off, epi_kind);
        }
    }
}

// =========================================================================
// Engine 5: Narrow-M 64x64 BK=64 DB32K WG=32 GRF=256 (NN: M==64, N%64==0, K%64==0)
// =========================================================================
template <typename OutT, bool HasEpi>
SYCL_ESIMD_FUNCTION inline void f16_gemm_64x64_bk64_nn_body(
    sycl::nd_item<1> it,
    const f16* A, const f16* B, OutT* C,
    const OutT* bias, const OutT* residual,
    int N, int K, int grid_n, int epi_kind) {
    constexpr int kBM_ = 64;
    constexpr int kBN_ = 64;
    constexpr int kBK_ = 64;
    constexpr int kSteps = 4;
    constexpr int kBNtiles = 8;
    constexpr int kAStepBytes = kBM_ * kDpasK16 * 2;          // 2048
    constexpr int kABufBytes = kSteps * kAStepBytes;          // 8192
    constexpr int kBBufBytes = kSteps * kBNtiles * kBOpBytes; // 8192
    constexpr int kStageBytes = kABufBytes + kBBufBytes;      // 16384
    constexpr int kSlmBytes = 2 * kStageBytes;                // 32768

    esimd::slm_init<kSlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int bm = gid / grid_n;
    const int bn = gid % grid_n;
    const int tid_m = tid >> 2;
    const int tid_n = tid & 3;
    const int lane_half = tid & 1;
    const int nk = K / kBK_;

    const int a_read_off = tid_m * 256 + lane_half * 128;
    const int b_kstep = tid >> 3;
    const int b_i_in = tid & 7;
    const int b_slm_tile_base = (b_kstep * kBNtiles) * kBOpBytes + b_i_in * 32;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t n_stride = static_cast<size_t>(N);
    const size_t b_k_step = static_cast<size_t>(kBK_) * n_stride;
    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(bm * kBM_ + tid * 2) * k_stride;
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(B) + static_cast<size_t>(2 * tid) * n_stride + bn * kBN_;

    constexpr esimd::properties props128{
        esimd::alignment<128>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<uint16_t, 64> a_r0, a_r1, b_lo64, b_hi64;

    auto stage_load = [&]() SYCL_ESIMD_FUNCTION {
        a_r0 = esimd::block_load<uint16_t, 64>(ap, props128);
        a_r1 = esimd::block_load<uint16_t, 64>(ap + k_stride, props128);
        b_lo64 = esimd::block_load<uint16_t, 64>(bp, props128);
        b_hi64 = esimd::block_load<uint16_t, 64>(bp + n_stride, props128);
        ap += kBK_;
        bp += b_k_step;
    };

    auto stage_store = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int a_base = buf * kStageBytes;
        const int b_base = a_base + kABufBytes;
#pragma unroll
        for (int ks = 0; ks < kSteps; ++ks) {
            esimd_simd<uint16_t, 32> ak;
            ak.template select<16, 1>(0) = a_r0.template select<16, 1>(ks * 16);
            ak.template select<16, 1>(16) = a_r1.template select<16, 1>(ks * 16);
            esimd::slm_block_store<uint16_t, 32>(a_base + ks * kAStepBytes + tid * 64, ak);
        }
        esimd_simd<uint16_t, 64> bp0, bp1;
        bp0.template select<32, 2>(0) = b_lo64.template select<32, 1>(0);
        bp0.template select<32, 2>(1) = b_hi64.template select<32, 1>(0);
        bp1.template select<32, 2>(0) = b_lo64.template select<32, 1>(32);
        bp1.template select<32, 2>(1) = b_hi64.template select<32, 1>(32);
        esimd_simd<uint32_t, 32> b32_0 = bp0.template bit_cast_view<uint32_t>();
        esimd_simd<uint32_t, 32> b32_1 = bp1.template bit_cast_view<uint32_t>();
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            esimd::slm_block_store<uint32_t, 8>(
                b_base + b_slm_tile_base + t * kBOpBytes,
                b32_0.template select<8, 1>(t * 8).read());
            esimd::slm_block_store<uint32_t, 8>(
                b_base + b_slm_tile_base + (4 + t) * kBOpBytes,
                b32_1.template select<8, 1>(t * 8).read());
        }
    };

    esimd_simd<float, 64> acc0(0.0f), acc1(0.0f);

    auto compute_stage = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int a_base = buf * kStageBytes;
        const int b_base = a_base + kABufBytes;
#pragma unroll
        for (int ks = 0; ks < kSteps; ++ks) {
            esimd_simd<f16, 64> ah =
                esimd::slm_block_load<f16, 64>(a_base + ks * kAStepBytes + a_read_off);
            const int boff = b_base + (ks * kBNtiles + tid_n * 2) * kBOpBytes;
            esimd_simd<f16, 128> b0 = esimd::slm_block_load<f16, 128>(boff);
            esimd_simd<f16, 128> b1 = esimd::slm_block_load<f16, 128>(boff + kBOpBytes);
            acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b0, ah);
            acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b1, ah);
        }
    };

    stage_load();
    stage_store(0);
    esimd::barrier();
    for (int kt = 0; kt < nk - 1; ++kt) {
        const int cur = kt & 1;
        stage_load();
        compute_stage(cur);
        stage_store(cur ^ 1);
        esimd::barrier();
    }
    compute_stage((nk - 1) & 1);

    const int row0 = bm * kBM_ + tid_m * 8;
    const int col0 = bn * kBN_ + tid_n * 16;
    esimd_simd<float, 16> bias_v(0.0f);
    if constexpr (HasEpi) {
        if (f16_epi_has_bias(epi_kind)) {
            bias_v = f16_load_bias16<OutT>(bias, col0);
        }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        esimd_simd<float, 16> r0;
        r0.template select<8, 1>(0) = acc0.template select<8, 1>(m * 8);
        r0.template select<8, 1>(8) = acc1.template select<8, 1>(m * 8);
        const size_t c_off = static_cast<size_t>(row0 + m) * N + col0;
        f16_epilogue_store16<OutT, HasEpi>(r0, bias_v, C, residual, c_off, epi_kind);
    }
}

// =========================================================================
// Engine 6: Boundary-Guarded 64x64 BK=32 ESIMD XMX Tiled Tail (NN & NT, F16 & F32)
// =========================================================================
constexpr int kTBM = 64;
constexpr int kTBN = 64;
constexpr int kTBK = 32;
constexpr int kTWG = 32;
constexpr int kTAKsteps = kTBK / kDpasK16;                       // 2
constexpr int kTBNtiles = kTBN / 8;                              // 8
constexpr int kTAStepBytes = kTBM * kDpasK16 * 2;                // 2048
constexpr int kTABufBytes = kTAKsteps * kTAStepBytes;            // 4096
constexpr int kTBBufBytes = kTAKsteps * kTBNtiles * kBOpBytes;   // 4096
constexpr int kTStageBytes = kTABufBytes + kTBBufBytes;          // 8192
constexpr int kTSlmBytes = 2 * kTStageBytes;                     // 16384

template <bool IsNT, typename OutT>
struct F16GemmEsimdTiledTailKernel {
    const f16* A;
    const f16* B;
    OutT* C;
    const OutT* bias;
    const OutT* residual;
    int M;
    int N;
    int K;
    int epi_kind;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int grid_m = (M + kTBM - 1) / kTBM;
        const int grid_n = (N + kTBN - 1) / kTBN;
        const int swz = ((grid_m >= 8) && (grid_m % 8 == 0) && grid_n >= 16)
                            ? 8
                            : (((grid_m >= 4) && (grid_m % 4 == 0) && grid_n >= 8) ? 4 : 1);
        const int swz_band = swz * grid_n;
        const int bm = (swz == 1) ? (gid / grid_n) : ((gid / swz_band) * swz + (gid % swz_band) % swz);
        const int bn = (swz == 1) ? (gid % grid_n) : ((gid % swz_band) / swz);

        const int tid_m = tid >> 2;
        const int tid_n = tid & 3;
        const int m_base = bm * kTBM;
        const int n_base = bn * kTBN;
        const int nk = (K + kTBK - 1) / kTBK;

        const int a_load_off = tid_m * 256 + (tid & 1) * 128;
        const bool a_aligned16 = ((K & 7) == 0);
        const bool b_aligned16 = ((N & 7) == 0);
        const int r0 = m_base + tid * 2;
        const int r1 = r0 + 1;

        // NN B mapping
        const int b_i = tid >> 1;
        const int b_half = tid & 1;
        const int b_kstep = b_i >> 3;
        const int b_i_in = b_i & 7;
        const int b_tile_base_nn = (b_kstep * kTBNtiles + b_half * 4) * kBOpBytes + b_i_in * 32;
        const int c_start = n_base + b_half * 32;
        const bool full_c = (c_start + 32 <= N) && b_aligned16;
        const int valid_c = (c_start + 32 <= N) ? 32 : (c_start < N ? (N - c_start) : 0);

        // NT B mapping: tid = kq * 8 + t (kq=0..3 for 8-f16 K chunks, t=0..7 for 8-row N-tiles)
        const int nt_kq = tid >> 3;  // 0..3
        const int nt_t = tid & 7;    // 0..7
        const int nt_kstep = nt_kq >> 1;
        const int nt_ksub = nt_kq & 1;
        const int b_tile_off_nt = (nt_kstep * kTBNtiles + nt_t) * kBOpBytes + nt_ksub * 128;
        const int nt_n0 = n_base + nt_t * 8;

        esimd_simd<uint16_t, 32> a_r0, a_r1;
        esimd_simd<uint16_t, 32> b_lo, b_hi;
        esimd_simd<uint16_t, 8> nt_rows[8];

        auto stage_load = [&](int kt) SYCL_ESIMD_FUNCTION {
            const int k0 = kt * kTBK;
            const bool full_k = (k0 + kTBK <= K);
            const int valid_k = full_k ? kTBK : (K - k0);
            if (r0 < M) {
                if (full_k && a_aligned16) {
                    a_r0 = esimd::block_load<uint16_t, 32>(
                        reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(r0) * K + k0);
                } else {
                    a_r0 = 0;
                    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(r0) * K + k0;
                    for (int kk = 0; kk < valid_k; ++kk) a_r0[kk] = ap[kk];
                }
            } else {
                a_r0 = 0;
            }
            if (r1 < M) {
                if (full_k && a_aligned16) {
                    a_r1 = esimd::block_load<uint16_t, 32>(
                        reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(r1) * K + k0);
                } else {
                    a_r1 = 0;
                    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(r1) * K + k0;
                    for (int kk = 0; kk < valid_k; ++kk) a_r1[kk] = ap[kk];
                }
            } else {
                a_r1 = 0;
            }

            if constexpr (!IsNT) {
                const int bk0 = k0 + 2 * b_i;
                const int bk1 = bk0 + 1;
                if (full_k && full_c) {
                    const uint16_t* bp = reinterpret_cast<const uint16_t*>(B) + static_cast<size_t>(bk0) * N + c_start;
                    b_lo = esimd::block_load<uint16_t, 32>(bp);
                    b_hi = esimd::block_load<uint16_t, 32>(bp + N);
                } else {
                    b_lo = 0;
                    b_hi = 0;
                    if (bk0 < K && valid_c > 0) {
                        if (full_c) b_lo = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(B) + static_cast<size_t>(bk0) * N + c_start);
                        else for (int cc = 0; cc < valid_c; ++cc) b_lo[cc] = reinterpret_cast<const uint16_t*>(B)[static_cast<size_t>(bk0) * N + c_start + cc];
                    }
                    if (bk1 < K && valid_c > 0) {
                        if (full_c) b_hi = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(B) + static_cast<size_t>(bk1) * N + c_start);
                        else for (int cc = 0; cc < valid_c; ++cc) b_hi[cc] = reinterpret_cast<const uint16_t*>(B)[static_cast<size_t>(bk1) * N + c_start + cc];
                    }
                }
            } else {
                const int k_sub = k0 + nt_kq * 8;
                const bool full_k8 = (k_sub + 8 <= K) && a_aligned16;
                const int valid_k8 = (k_sub + 8 <= K) ? 8 : (k_sub < K ? (K - k_sub) : 0);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int nr = nt_n0 + r;
                    if (nr < N && valid_k8 > 0) {
                        const uint16_t* bp = reinterpret_cast<const uint16_t*>(B) + static_cast<size_t>(nr) * K + k_sub;
                        if (full_k8) {
                            nt_rows[r] = esimd::block_load<uint16_t, 8>(bp);
                        } else {
                            nt_rows[r] = 0;
                            for (int kk = 0; kk < valid_k8; ++kk) nt_rows[r][kk] = bp[kk];
                        }
                    } else {
                        nt_rows[r] = 0;
                    }
                }
            }
        };

        auto stage_store = [&](int buf) SYCL_ESIMD_FUNCTION {
            const int a_base = buf * kTStageBytes;
            const int b_base = a_base + kTABufBytes;
            esimd_simd<uint16_t, 32> ak0, ak1;
            ak0.template select<16, 1>(0) = a_r0.template select<16, 1>(0);
            ak0.template select<16, 1>(16) = a_r1.template select<16, 1>(0);
            ak1.template select<16, 1>(0) = a_r0.template select<16, 1>(16);
            ak1.template select<16, 1>(16) = a_r1.template select<16, 1>(16);
            esimd::slm_block_store<uint16_t, 32>(a_base + tid * 64, ak0);
            esimd::slm_block_store<uint16_t, 32>(a_base + kTAStepBytes + tid * 64, ak1);

            if constexpr (!IsNT) {
                esimd_simd<uint16_t, 64> b_pack;
                b_pack.template select<32, 2>(0) = b_lo;
                b_pack.template select<32, 2>(1) = b_hi;
                esimd_simd<uint32_t, 32> b32 = b_pack.template bit_cast_view<uint32_t>();
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    esimd::slm_block_store<uint32_t, 8>(
                        b_base + b_tile_base_nn + t * kBOpBytes,
                        b32.template select<8, 1>(t * 8).read());
                }
            } else {
                esimd_simd<uint32_t, 32> bt;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    bt.template select<4, 8>(r) = nt_rows[r].template bit_cast_view<uint32_t>();
                }
                esimd::slm_block_store<uint32_t, 32>(b_base + b_tile_off_nt, bt);
            }
        };

        esimd_simd<float, 64> acc0(0.0f);
        esimd_simd<float, 64> acc1(0.0f);

        auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
            const int a_base = cur * kTStageBytes;
            const int b_base = a_base + kTABufBytes;
#pragma unroll
            for (int kstep = 0; kstep < kTAKsteps; ++kstep) {
                esimd_simd<f16, 64> a_half =
                    esimd::slm_block_load<f16, 64>(a_base + kstep * kTAStepBytes + a_load_off);
                const int t0 = (kstep * kTBNtiles + tid_n * 2 + 0) * kBOpBytes;
                const int t1 = (kstep * kTBNtiles + tid_n * 2 + 1) * kBOpBytes;
                esimd_simd<f16, 128> b0 = esimd::slm_block_load<f16, 128>(b_base + t0);
                esimd_simd<f16, 128> b1 = esimd::slm_block_load<f16, 128>(b_base + t1);
                acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b0, a_half);
                acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b1, a_half);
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

        const int row0 = m_base + tid_m * 8;
        const int col0 = n_base + tid_n * 16;
        const bool out_aligned = ((N & 15) == 0);
        const bool full_c16 = (col0 + 16 <= N) && out_aligned;
        const bool has_bias = f16_epi_has_bias(epi_kind);
        const bool has_res = f16_epi_has_res(epi_kind);

        esimd_simd<float, 16> bias_vec(0.0f);
        if (has_bias) {
            if (full_c16) {
                bias_vec = f16_load_bias16<OutT>(bias, col0);
            } else {
                for (int c = 0; c < 16; ++c) {
                    if (col0 + c < N) bias_vec[c] = static_cast<float>(bias[col0 + c]);
                }
            }
        }

#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = row0 + m;
            if (r < M) {
                esimd_simd<float, 16> row16;
                row16.template select<8, 1>(0) = acc0.template select<8, 1>(m * 8);
                row16.template select<8, 1>(8) = acc1.template select<8, 1>(m * 8);
                if (has_bias) row16 += bias_vec;
                f16_apply_act_vec<16>(row16, epi_kind);
                const size_t c_off = static_cast<size_t>(r) * N + col0;
                if (has_res) {
                    if (full_c16) {
                        if constexpr (std::is_same_v<OutT, f16>) {
                            row16 += esimd::convert<float>(esimd::block_load<f16, 16>(residual + c_off));
                        } else {
                            row16 += esimd::block_load<float, 16>(residual + c_off);
                        }
                    } else {
                        for (int c = 0; c < 16; ++c) {
                            if (col0 + c < N) row16[c] += static_cast<float>(residual[c_off + c]);
                        }
                    }
                }
                if constexpr (std::is_same_v<OutT, f16>) {
                    esimd_simd<f16, 16> out16 = esimd::convert<f16>(row16);
                    if (full_c16) esimd::block_store<f16, 16>(C + c_off, out16);
                    else for (int c = 0; c < 16; ++c) if (col0 + c < N) C[c_off + c] = out16[c];
                } else {
                    if (full_c16) esimd::block_store<float, 16>(C + c_off, row16);
                    else for (int c = 0; c < 16; ++c) if (col0 + c < N) C[c_off + c] = row16[c];
                }
            }
        }
    }
};

// --- GEMM Kernel Functors (100% live arguments!) ---
template <typename OutT, bool StreamB = false, bool L1StreamB = false>
struct F16Gemm128x256Cab4NNNoExtra {
    const f16* A; const f16* B; OutT* C;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        f16_gemm_128x256_cab4_nn_body<OutT, EpilogueKind::None, StreamB, L1StreamB>(
            it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle);
    }
};

template <typename OutT, bool StreamB = false, bool L1StreamB = false>
struct F16Gemm128x256Cab4NTNoExtra {
    const f16* A; const f16* B; OutT* C;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        f16_gemm_128x256_cab4_nt_body<OutT, EpilogueKind::None, StreamB, L1StreamB>(
            it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle);
    }
};

template <bool IsNT, typename OutT, EpilogueKind Epi, bool StreamB = false, bool L1StreamB = false>
struct F16Gemm128x256Cab4Act {
    const f16* A; const f16* B; OutT* C;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (IsNT) {
            f16_gemm_128x256_cab4_nt_body<OutT, Epi, StreamB, L1StreamB>(
                it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle);
        } else {
            f16_gemm_128x256_cab4_nn_body<OutT, Epi, StreamB, L1StreamB>(
                it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle);
        }
    }
};

template <bool IsNT, typename OutT, EpilogueKind Epi, bool StreamB = false, bool L1StreamB = false>
struct F16Gemm128x256Cab4Bias {
    const f16* A; const f16* B; OutT* C; const OutT* bias;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (IsNT) {
            f16_gemm_128x256_cab4_nt_body<OutT, Epi, StreamB, L1StreamB>(
                it, A, B, C, bias, nullptr, N, K, grid_n, swizzle);
        } else {
            f16_gemm_128x256_cab4_nn_body<OutT, Epi, StreamB, L1StreamB>(
                it, A, B, C, bias, nullptr, N, K, grid_n, swizzle);
        }
    }
};

template <bool IsNT, typename OutT, bool StreamB = false, bool L1StreamB = false>
struct F16Gemm128x256Cab4Res {
    const f16* A; const f16* B; OutT* C; const OutT* residual;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (IsNT) {
            f16_gemm_128x256_cab4_nt_body<OutT, EpilogueKind::ResidualAdd, StreamB, L1StreamB>(
                it, A, B, C, nullptr, residual, N, K, grid_n, swizzle);
        } else {
            f16_gemm_128x256_cab4_nn_body<OutT, EpilogueKind::ResidualAdd, StreamB, L1StreamB>(
                it, A, B, C, nullptr, residual, N, K, grid_n, swizzle);
        }
    }
};

template <bool IsNT, typename OutT, bool StreamB = false, bool L1StreamB = false>
struct F16Gemm128x256Cab4BiasRes {
    const f16* A; const f16* B; OutT* C; const OutT* bias; const OutT* residual;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (IsNT) {
            f16_gemm_128x256_cab4_nt_body<OutT, EpilogueKind::BiasResidualAdd, StreamB, L1StreamB>(
                it, A, B, C, bias, residual, N, K, grid_n, swizzle);
        } else {
            f16_gemm_128x256_cab4_nn_body<OutT, EpilogueKind::BiasResidualAdd, StreamB, L1StreamB>(
                it, A, B, C, bias, residual, N, K, grid_n, swizzle);
        }
    }
};

template <typename OutT>
struct F16Gemm256x128NNNoExtra {
    const f16* A; const f16* B; OutT* C;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        f16_gemm_256x128_db48k_nn_body<OutT, false>(
            it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle, 0);
    }
};

template <typename OutT>
struct F16Gemm256x128NNEpi {
    const f16* A; const f16* B; OutT* C; const OutT* bias; const OutT* residual;
    int N; int K; int grid_n; int swizzle; int epi_kind;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        f16_gemm_256x128_db48k_nn_body<OutT, true>(
            it, A, B, C, bias, residual, N, K, grid_n, swizzle, epi_kind);
    }
};

template <typename OutT>
struct F16Gemm128x128NNNoExtra {
    const f16* A; const f16* B; OutT* C;
    int M; int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        f16_gemm_128x128_sb16k_nn_body<OutT, false>(
            it, A, B, C, nullptr, nullptr, M, N, K, grid_n, swizzle, 0);
    }
};

template <typename OutT>
struct F16Gemm128x128NNEpi {
    const f16* A; const f16* B; OutT* C; const OutT* bias; const OutT* residual;
    int M; int N; int K; int grid_n; int swizzle; int epi_kind;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        f16_gemm_128x128_sb16k_nn_body<OutT, true>(
            it, A, B, C, bias, residual, M, N, K, grid_n, swizzle, epi_kind);
    }
};

template <typename OutT>
struct F16Gemm64x64NNNoExtra {
    const f16* A; const f16* B; OutT* C;
    int N; int K; int grid_n;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        f16_gemm_64x64_bk64_nn_body<OutT, false>(
            it, A, B, C, nullptr, nullptr, N, K, grid_n, 0);
    }
};

template <typename OutT>
struct F16Gemm64x64NNEpi {
    const f16* A; const f16* B; OutT* C; const OutT* bias; const OutT* residual;
    int N; int K; int grid_n; int epi_kind;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        f16_gemm_64x64_bk64_nn_body<OutT, true>(
            it, A, B, C, bias, residual, N, K, grid_n, epi_kind);
    }
};

// =========================================================================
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
// Part 4: Validation & Dispatch Helpers
// =========================================================================
struct GemmF16Dims {
    int M = 0;
    int N = 0;
    int K = 0;
    bool is_nt = false;
    bool out_f32 = false;
};

GemmF16Dims validate_gemm_f16(const TensorView& A, const TensorView& B,
                              const TensorView& C, EpilogueKind epi,
                              const TensorView* bias, const TensorView* residual) {
    if (!A.valid() || !B.valid() || !C.valid() || A.ndim != 2 || B.ndim != 2 || C.ndim != 2) {
        throw AurexException("gemm_f16 requires valid 2D tensors A, B, C");
    }
    if (A.dtype != DType::F16 || B.dtype != DType::F16) {
        throw AurexException("gemm_f16 requires F16 A and B");
    }
    if (C.dtype != DType::F16 && C.dtype != DType::F32) {
        throw AurexException("gemm_f16 requires F16 or F32 C");
    }
    if (B.layout != BLayout::RowMajor && B.layout != BLayout::ColMajorNT) {
        throw AurexException("gemm_f16 supports BLayout::RowMajor and BLayout::ColMajorNT");
    }

    GemmF16Dims d;
    d.is_nt = (B.layout == BLayout::ColMajorNT);
    d.out_f32 = (C.dtype == DType::F32);
    d.M = static_cast<int>(A.shape[0]);
    d.K = static_cast<int>(A.shape[1]);
    d.N = static_cast<int>(d.is_nt ? B.shape[0] : B.shape[1]);
    const int64_t b_k = d.is_nt ? B.shape[1] : B.shape[0];
    if (d.M <= 0 || d.N <= 0 || d.K <= 0 || b_k != d.K || C.shape[0] != d.M || C.shape[1] != d.N) {
        throw AurexException("gemm_f16 dimension mismatch");
    }

    switch (epi) {
        case EpilogueKind::None:
        case EpilogueKind::Bias:
        case EpilogueKind::SiLU:
        case EpilogueKind::BiasSiLU:
        case EpilogueKind::ResidualAdd:
        case EpilogueKind::BiasResidualAdd:
        case EpilogueKind::GELU:
        case EpilogueKind::BiasGELU:
        case EpilogueKind::ReLU:
        case EpilogueKind::BiasReLU:
            break;
        default:
            throw AurexException("gemm_f16 unsupported epilogue");
    }

    const int e = static_cast<int>(epi);
    const bool needs_bias = (e == 1 || e == 3 || e == 5 || e == 7 || e == 9);
    const bool needs_res = (e == 4 || e == 5);
    if (needs_bias) {
        if (!bias || !bias->valid() || bias->dtype != C.dtype || bias->numel() < d.N) {
            throw AurexException("gemm_f16 epilogue requires valid bias[N] matching C.dtype");
        }
    }
    if (needs_res) {
        if (!residual || !residual->valid() || residual->dtype != C.dtype || residual->numel() < C.numel()) {
            throw AurexException("gemm_f16 epilogue requires valid residual[M,N] matching C.dtype");
        }
    }
    return d;
}

template <bool IsNT, typename OutT, bool StreamB = false, bool L1StreamB = false>
void launch_cab4_epi_eager(Context& ctx, sycl::nd_range<1> ndr,
                           const f16* ap, const f16* bp, OutT* cp,
                           const OutT* bias_p, const OutT* res_p,
                           int N, int K, int grid_n, int swz, EpilogueKind epi) {
    auto& q = ctx.sycl_queue();
    switch (epi) {
        case EpilogueKind::Bias:
            q.parallel_for(ndr, F16Gemm128x256Cab4Bias<IsNT, OutT, EpilogueKind::Bias, StreamB, L1StreamB>{ap, bp, cp, bias_p, N, K, grid_n, swz}); break;
        case EpilogueKind::SiLU:
            q.parallel_for(ndr, F16Gemm128x256Cab4Act<IsNT, OutT, EpilogueKind::SiLU, StreamB, L1StreamB>{ap, bp, cp, N, K, grid_n, swz}); break;
        case EpilogueKind::BiasSiLU:
            q.parallel_for(ndr, F16Gemm128x256Cab4Bias<IsNT, OutT, EpilogueKind::BiasSiLU, StreamB, L1StreamB>{ap, bp, cp, bias_p, N, K, grid_n, swz}); break;
        case EpilogueKind::GELU:
            q.parallel_for(ndr, F16Gemm128x256Cab4Act<IsNT, OutT, EpilogueKind::GELU, StreamB, L1StreamB>{ap, bp, cp, N, K, grid_n, swz}); break;
        case EpilogueKind::BiasGELU:
            q.parallel_for(ndr, F16Gemm128x256Cab4Bias<IsNT, OutT, EpilogueKind::BiasGELU, StreamB, L1StreamB>{ap, bp, cp, bias_p, N, K, grid_n, swz}); break;
        case EpilogueKind::ReLU:
            q.parallel_for(ndr, F16Gemm128x256Cab4Act<IsNT, OutT, EpilogueKind::ReLU, StreamB, L1StreamB>{ap, bp, cp, N, K, grid_n, swz}); break;
        case EpilogueKind::BiasReLU:
            q.parallel_for(ndr, F16Gemm128x256Cab4Bias<IsNT, OutT, EpilogueKind::BiasReLU, StreamB, L1StreamB>{ap, bp, cp, bias_p, N, K, grid_n, swz}); break;
        case EpilogueKind::ResidualAdd:
            q.parallel_for(ndr, F16Gemm128x256Cab4Res<IsNT, OutT, StreamB, L1StreamB>{ap, bp, cp, res_p, N, K, grid_n, swz}); break;
        case EpilogueKind::BiasResidualAdd:
            q.parallel_for(ndr, F16Gemm128x256Cab4BiasRes<IsNT, OutT, StreamB, L1StreamB>{ap, bp, cp, bias_p, res_p, N, K, grid_n, swz}); break;
        default:
            throw AurexException("gemm_f16 cab4 unsupported epilogue");
    }
}

template <bool IsNT, typename OutT, bool StreamB = false, bool L1StreamB = false>
std::string append_cab4_epi_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const f16* ap, const f16* bp, OutT* cp,
                               const OutT* bias_p, const OutT* res_p,
                               int N, int K, int grid_n, int swz,
                               uint32_t wgs, EpilogueKind epi) {
    const std::string dt_tag = std::is_same_v<OutT, f16> ? "f16" : "f32";
    const std::string key = std::string("f16_gemm_cab4_") + (IsNT ? "nt" : "nn") +
                            (StreamB ? "_128x256s_" : "_128x256_") +
                            epilogue_name(epi) + "_" + dt_tag;
    ze_kernel_handle_t zk = nullptr;

    auto set_ptr7 = [&](ze_kernel_handle_t k) {
        ze_check(zeKernelSetArgumentValue(k, 0, sizeof(ap), &ap), "c4e a0");
        ze_check(zeKernelSetArgumentValue(k, 1, sizeof(bp), &bp), "c4e a1");
        ze_check(zeKernelSetArgumentValue(k, 2, sizeof(cp), &cp), "c4e a2");
        ze_check(zeKernelSetArgumentValue(k, 3, sizeof(N), &N), "c4e a3");
        ze_check(zeKernelSetArgumentValue(k, 4, sizeof(K), &K), "c4e a4");
        ze_check(zeKernelSetArgumentValue(k, 5, sizeof(grid_n), &grid_n), "c4e a5");
        ze_check(zeKernelSetArgumentValue(k, 6, sizeof(swz), &swz), "c4e a6");
    };
    auto set_ptr8 = [&](ze_kernel_handle_t k, const OutT* extra_p) {
        ze_check(zeKernelSetArgumentValue(k, 0, sizeof(ap), &ap), "c4e a0");
        ze_check(zeKernelSetArgumentValue(k, 1, sizeof(bp), &bp), "c4e a1");
        ze_check(zeKernelSetArgumentValue(k, 2, sizeof(cp), &cp), "c4e a2");
        ze_check(zeKernelSetArgumentValue(k, 3, sizeof(extra_p), &extra_p), "c4e a3");
        ze_check(zeKernelSetArgumentValue(k, 4, sizeof(N), &N), "c4e a4");
        ze_check(zeKernelSetArgumentValue(k, 5, sizeof(K), &K), "c4e a5");
        ze_check(zeKernelSetArgumentValue(k, 6, sizeof(grid_n), &grid_n), "c4e a6");
        ze_check(zeKernelSetArgumentValue(k, 7, sizeof(swz), &swz), "c4e a7");
    };

    switch (epi) {
        case EpilogueKind::Bias:
            zk = ctx.kernel_registry().get_or_load<F16Gemm128x256Cab4Bias<IsNT, OutT, EpilogueKind::Bias, StreamB, L1StreamB>>(ctx, key, 8).ze_kernel;
            set_ptr8(zk, bias_p); break;
        case EpilogueKind::SiLU:
            zk = ctx.kernel_registry().get_or_load<F16Gemm128x256Cab4Act<IsNT, OutT, EpilogueKind::SiLU, StreamB, L1StreamB>>(ctx, key, 7).ze_kernel;
            set_ptr7(zk); break;
        case EpilogueKind::BiasSiLU:
            zk = ctx.kernel_registry().get_or_load<F16Gemm128x256Cab4Bias<IsNT, OutT, EpilogueKind::BiasSiLU, StreamB, L1StreamB>>(ctx, key, 8).ze_kernel;
            set_ptr8(zk, bias_p); break;
        case EpilogueKind::GELU:
            zk = ctx.kernel_registry().get_or_load<F16Gemm128x256Cab4Act<IsNT, OutT, EpilogueKind::GELU, StreamB, L1StreamB>>(ctx, key, 7).ze_kernel;
            set_ptr7(zk); break;
        case EpilogueKind::BiasGELU:
            zk = ctx.kernel_registry().get_or_load<F16Gemm128x256Cab4Bias<IsNT, OutT, EpilogueKind::BiasGELU, StreamB, L1StreamB>>(ctx, key, 8).ze_kernel;
            set_ptr8(zk, bias_p); break;
        case EpilogueKind::ReLU:
            zk = ctx.kernel_registry().get_or_load<F16Gemm128x256Cab4Act<IsNT, OutT, EpilogueKind::ReLU, StreamB, L1StreamB>>(ctx, key, 7).ze_kernel;
            set_ptr7(zk); break;
        case EpilogueKind::BiasReLU:
            zk = ctx.kernel_registry().get_or_load<F16Gemm128x256Cab4Bias<IsNT, OutT, EpilogueKind::BiasReLU, StreamB, L1StreamB>>(ctx, key, 8).ze_kernel;
            set_ptr8(zk, bias_p); break;
        case EpilogueKind::ResidualAdd:
            zk = ctx.kernel_registry().get_or_load<F16Gemm128x256Cab4Res<IsNT, OutT, StreamB, L1StreamB>>(ctx, key, 8).ze_kernel;
            set_ptr8(zk, res_p); break;
        case EpilogueKind::BiasResidualAdd:
            zk = ctx.kernel_registry().get_or_load<F16Gemm128x256Cab4BiasRes<IsNT, OutT, StreamB, L1StreamB>>(ctx, key, 9).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "c4e a0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "c4e a1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(cp), &cp), "c4e a2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bias_p), &bias_p), "c4e a3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(res_p), &res_p), "c4e a4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "c4e a5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "c4e a6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "c4e a7");
            ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swz), &swz), "c4e a8");
            break;
        default:
            throw AurexException("append_gemm_f16_l0 cab4 unsupported epilogue");
    }
    ze_check(zeKernelSetGroupSize(zk, 32, 1, 1), "setGroupSize(cab4_epi)");
    ze_group_count_t disp{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &disp, nullptr, 0, nullptr), "append(cab4_epi)");
    return key;
}

template <typename OutT>
void launch_gemm_f16_eager_typed(Context& ctx, const TensorView& A, const TensorView& B,
                                 const TensorView& C, EpilogueKind epi,
                                 const TensorView* bias, const TensorView* residual,
                                 const GemmF16Dims& d) {
    constexpr int kWG_ = 32;
    const int M = d.M, N = d.N, K = d.K;
    const int epi_i = static_cast<int>(epi);
    const bool has_epi = (epi != EpilogueKind::None);
    const f16* ap = A.ptr<f16>();
    const f16* bp = B.ptr<f16>();
    OutT* cp = C.ptr<OutT>();
    const OutT* bias_p = bias ? bias->ptr<OutT>() : nullptr;
    const OutT* res_p = residual ? residual->ptr<OutT>() : nullptr;

    if (d.is_nt) {
        if ((M >= 128) && (M % 128 == 0) && (N % 256 == 0) && (K % 64 == 0)) {
            const int grid_m = M / 128;
            const int grid_n = N / 256;
            const int swz = f16_choose_swizzle_128x256(grid_m, grid_n, K);
            auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kWG_),
                                         sycl::range<1>(kWG_));
            if (!has_epi) {
                if (static_cast<int64_t>(M) * N >= 1024LL * 4096LL) {
                    ctx.sycl_queue().parallel_for(
                        ndr, F16Gemm128x256Cab4NTNoExtra<OutT, false, true>{ap, bp, cp, N, K, grid_n, swz});
                } else {
                    ctx.sycl_queue().parallel_for(
                        ndr, F16Gemm128x256Cab4NTNoExtra<OutT, false, false>{ap, bp, cp, N, K, grid_n, swz});
                }
            } else {
                launch_cab4_epi_eager<true, OutT, false, false>(
                    ctx, ndr, ap, bp, cp, bias_p, res_p, N, K, grid_n, swz, epi);
            }
            return;
        }
        const int grid_m = (M + kTBM - 1) / kTBM;
        const int grid_n = (N + kTBN - 1) / kTBN;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kTWG),
                              sycl::range<1>(kTWG)),
            F16GemmEsimdTiledTailKernel<true, OutT>{ap, bp, cp, bias_p, res_p, M, N, K, epi_i});
        return;
    }

    // NN dispatch
    if (M <= 64 && (M % 64 == 0) && (N % 64 == 0) && (K % 64 == 0)) {
        const int grid_m = M / 64;
        const int grid_n = N / 64;
        auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kWG_),
                                     sycl::range<1>(kWG_));
        if (!has_epi) {
            ctx.sycl_queue().parallel_for(ndr, F16Gemm64x64NNNoExtra<OutT>{ap, bp, cp, N, K, grid_n});
        } else {
            ctx.sycl_queue().parallel_for(ndr, F16Gemm64x64NNEpi<OutT>{ap, bp, cp, bias_p, res_p, N, K, grid_n, epi_i});
        }
        return;
    }
    if ((M == 128) && (N >= 8192) && (N % 256 == 0) && (K % 64 == 0)) {
        const int grid_m = M / 128;
        const int grid_n = N / 256;
        const int swz = f16_choose_swizzle_128x256(grid_m, grid_n, K);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kWG_),
                                     sycl::range<1>(kWG_));
        if (!has_epi) {
            ctx.sycl_queue().parallel_for(
                ndr, F16Gemm128x256Cab4NNNoExtra<OutT, true, false>{ap, bp, cp, N, K, grid_n, swz});
        } else {
            launch_cab4_epi_eager<false, OutT, true, false>(
                ctx, ndr, ap, bp, cp, bias_p, res_p, N, K, grid_n, swz, epi);
        }
        return;
    }
    if ((M >= 512) && (M % 128 == 0) && (N % 256 == 0) && (K % 64 == 0)) {
        const int grid_m = M / 128;
        const int grid_n = N / 256;
        const int swz = f16_choose_swizzle_128x256(grid_m, grid_n, K);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kWG_),
                                     sycl::range<1>(kWG_));
        if (!has_epi) {
            if constexpr (std::is_same_v<OutT, f16>) {
                if (static_cast<int64_t>(M) * N >= 1024LL * 4096LL) {
                    ctx.sycl_queue().parallel_for(
                        ndr, F16Gemm128x256Cab4NNNoExtra<OutT, false, true>{ap, bp, cp, N, K, grid_n, swz});
                    return;
                }
            }
            ctx.sycl_queue().parallel_for(
                ndr, F16Gemm128x256Cab4NNNoExtra<OutT, false, false>{ap, bp, cp, N, K, grid_n, swz});
        } else {
            launch_cab4_epi_eager<false, OutT, false, false>(
                ctx, ndr, ap, bp, cp, bias_p, res_p, N, K, grid_n, swz, epi);
        }
        return;
    }
    if ((M % 256 == 0) && (N % 128 == 0) && (K % 64 == 0)) {
        const int grid_m = M / 256;
        const int grid_n = N / 128;
        const int swz = f16_choose_swizzle_256x128(grid_m, grid_n, K);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kWG_),
                                     sycl::range<1>(kWG_));
        if (!has_epi) {
            ctx.sycl_queue().parallel_for(
                ndr, F16Gemm256x128NNNoExtra<OutT>{ap, bp, cp, N, K, grid_n, swz});
        } else {
            ctx.sycl_queue().parallel_for(
                ndr, F16Gemm256x128NNEpi<OutT>{ap, bp, cp, bias_p, res_p, N, K, grid_n, swz, epi_i});
        }
        return;
    }
    if ((M > 64) && (N % 128 == 0) && (K % 32 == 0)) {
        const int grid_m = (M + 127) / 128;
        const int grid_n = N / 128;
        const int swz = f16_choose_swizzle_128x128(grid_m, grid_n);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kWG_),
                                     sycl::range<1>(kWG_));
        if (!has_epi) {
            ctx.sycl_queue().parallel_for(
                ndr, F16Gemm128x128NNNoExtra<OutT>{ap, bp, cp, M, N, K, grid_n, swz});
        } else {
            ctx.sycl_queue().parallel_for(
                ndr, F16Gemm128x128NNEpi<OutT>{ap, bp, cp, bias_p, res_p, M, N, K, grid_n, swz, epi_i});
        }
        return;
    }
    const int grid_m = (M + kTBM - 1) / kTBM;
    const int grid_n = (N + kTBN - 1) / kTBN;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kTWG),
                          sycl::range<1>(kTWG)),
        F16GemmEsimdTiledTailKernel<false, OutT>{ap, bp, cp, bias_p, res_p, M, N, K, epi_i});
}

template <typename OutT>
std::string append_gemm_f16_l0_typed(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& A, const TensorView& B,
                                     const TensorView& C, EpilogueKind epi,
                                     const TensorView* bias, const TensorView* residual,
                                     const GemmF16Dims& d) {
    constexpr uint32_t kWG_ = 32;
    const int M = d.M, N = d.N, K = d.K;
    const int epi_i = static_cast<int>(epi);
    const bool has_epi = (epi != EpilogueKind::None);
    const f16* ap = A.ptr<f16>();
    const f16* bp = B.ptr<f16>();
    OutT* cp = C.ptr<OutT>();
    const OutT* bias_p = bias ? bias->ptr<OutT>() : nullptr;
    const OutT* res_p = residual ? residual->ptr<OutT>() : nullptr;
    const std::string dt_tag = std::is_same_v<OutT, f16> ? "f16" : "f32";

    auto set_7 = [&](ze_kernel_handle_t zk, int grid_n, int swz) {
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "f16g a0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "f16g a1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(cp), &cp), "f16g a2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(N), &N), "f16g a3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(K), &K), "f16g a4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(grid_n), &grid_n), "f16g a5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(swz), &swz), "f16g a6");
    };
    auto set_10_epi = [&](ze_kernel_handle_t zk, int grid_n, int swz) {
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "f16ge a0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "f16ge a1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(cp), &cp), "f16ge a2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bias_p), &bias_p), "f16ge a3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(res_p), &res_p), "f16ge a4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "f16ge a5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "f16ge a6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "f16ge a7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swz), &swz), "f16ge a8");
        ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(epi_i), &epi_i), "f16ge a9");
    };
    auto launch = [&](ze_kernel_handle_t zk, uint32_t wgs) {
        ze_check(zeKernelSetGroupSize(zk, kWG_, 1, 1), "setGroupSize(gemm_f16)");
        ze_group_count_t disp{wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &disp, nullptr, 0, nullptr),
                 "append(gemm_f16)");
    };

    if (d.is_nt) {
        if ((M >= 128) && (M % 128 == 0) && (N % 256 == 0) && (K % 64 == 0)) {
            const int grid_m = M / 128;
            const int grid_n = N / 256;
            const int swz = f16_choose_swizzle_128x256(grid_m, grid_n, K);
            if (!has_epi) {
                if (static_cast<int64_t>(M) * N >= 1024LL * 4096LL) {
                    const std::string key = "f16_gemm_cab4_nt_128x256_l1sb_" + dt_tag;
                    ze_kernel_handle_t zk =
                        ctx.kernel_registry().get_or_load<F16Gemm128x256Cab4NTNoExtra<OutT, false, true>>(ctx, key, 7).ze_kernel;
                    set_7(zk, grid_n, swz);
                    launch(zk, static_cast<uint32_t>(grid_m * grid_n));
                    return key;
                }
                const std::string key = "f16_gemm_cab4_nt_128x256_" + dt_tag;
                ze_kernel_handle_t zk =
                    ctx.kernel_registry().get_or_load<F16Gemm128x256Cab4NTNoExtra<OutT, false, false>>(ctx, key, 7).ze_kernel;
                set_7(zk, grid_n, swz);
                launch(zk, static_cast<uint32_t>(grid_m * grid_n));
                return key;
            }
            return append_cab4_epi_l0<true, OutT, false, false>(
                ctx, cmd_list, ap, bp, cp, bias_p, res_p, N, K, grid_n, swz,
                static_cast<uint32_t>(grid_m * grid_n), epi);
        }
        const int grid_m = (M + kTBM - 1) / kTBM;
        const int grid_n = (N + kTBN - 1) / kTBN;
        const std::string key = "f16_gemm_tail_nt_" + dt_tag;
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<F16GemmEsimdTiledTailKernel<true, OutT>>(ctx, key, 9).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "f16t a0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "f16t a1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(cp), &cp), "f16t a2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bias_p), &bias_p), "f16t a3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(res_p), &res_p), "f16t a4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(M), &M), "f16t a5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(N), &N), "f16t a6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "f16t a7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(epi_i), &epi_i), "f16t a8");
        launch(zk, static_cast<uint32_t>(grid_m * grid_n));
        return key + "[" + epilogue_name(epi) + "]";
    }

    if (M <= 64 && (M % 64 == 0) && (N % 64 == 0) && (K % 64 == 0)) {
        const int grid_m = M / 64;
        const int grid_n = N / 64;
        if (!has_epi) {
            const std::string key = "f16_gemm_64x64_nn_" + dt_tag;
            ze_kernel_handle_t zk =
                ctx.kernel_registry().get_or_load<F16Gemm64x64NNNoExtra<OutT>>(ctx, key, 6).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "n64 a0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "n64 a1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(cp), &cp), "n64 a2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(N), &N), "n64 a3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(K), &K), "n64 a4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(grid_n), &grid_n), "n64 a5");
            launch(zk, static_cast<uint32_t>(grid_m * grid_n));
            return key;
        }
        const std::string key = "f16_gemm_64x64_nn_epi_" + dt_tag;
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<F16Gemm64x64NNEpi<OutT>>(ctx, key, 9).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "n64e a0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "n64e a1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(cp), &cp), "n64e a2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bias_p), &bias_p), "n64e a3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(res_p), &res_p), "n64e a4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "n64e a5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "n64e a6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "n64e a7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(epi_i), &epi_i), "n64e a8");
        launch(zk, static_cast<uint32_t>(grid_m * grid_n));
        return key + "[" + epilogue_name(epi) + "]";
    }

    if ((M == 128) && (N >= 8192) && (N % 256 == 0) && (K % 64 == 0)) {
        const int grid_m = M / 128;
        const int grid_n = N / 256;
        const int swz = f16_choose_swizzle_128x256(grid_m, grid_n, K);
        if (!has_epi) {
            const std::string key = "f16_gemm_cab4_nn_128x256s_" + dt_tag;
            ze_kernel_handle_t zk =
                ctx.kernel_registry().get_or_load<F16Gemm128x256Cab4NNNoExtra<OutT, true, false>>(ctx, key, 7).ze_kernel;
            set_7(zk, grid_n, swz);
            launch(zk, static_cast<uint32_t>(grid_m * grid_n));
            return key;
        }
        return append_cab4_epi_l0<false, OutT, true, false>(
            ctx, cmd_list, ap, bp, cp, bias_p, res_p, N, K, grid_n, swz,
            static_cast<uint32_t>(grid_m * grid_n), epi);
    }

    if ((M >= 512) && (M % 128 == 0) && (N % 256 == 0) && (K % 64 == 0)) {
        const int grid_m = M / 128;
        const int grid_n = N / 256;
        const int swz = f16_choose_swizzle_128x256(grid_m, grid_n, K);
        if (!has_epi) {
            if constexpr (std::is_same_v<OutT, f16>) {
                if (static_cast<int64_t>(M) * N >= 1024LL * 4096LL) {
                    const std::string key = "f16_gemm_cab4_nn_128x256_l1sb_f16";
                    ze_kernel_handle_t zk =
                        ctx.kernel_registry().get_or_load<F16Gemm128x256Cab4NNNoExtra<OutT, false, true>>(ctx, key, 7).ze_kernel;
                    set_7(zk, grid_n, swz);
                    launch(zk, static_cast<uint32_t>(grid_m * grid_n));
                    return key;
                }
            }
            const std::string key = "f16_gemm_cab4_nn_128x256_" + dt_tag;
            ze_kernel_handle_t zk =
                ctx.kernel_registry().get_or_load<F16Gemm128x256Cab4NNNoExtra<OutT, false, false>>(ctx, key, 7).ze_kernel;
            set_7(zk, grid_n, swz);
            launch(zk, static_cast<uint32_t>(grid_m * grid_n));
            return key;
        }
        return append_cab4_epi_l0<false, OutT, false, false>(
            ctx, cmd_list, ap, bp, cp, bias_p, res_p, N, K, grid_n, swz,
            static_cast<uint32_t>(grid_m * grid_n), epi);
    }

    if ((M % 256 == 0) && (N % 128 == 0) && (K % 64 == 0)) {
        const int grid_m = M / 256;
        const int grid_n = N / 128;
        const int swz = f16_choose_swizzle_256x128(grid_m, grid_n, K);
        if (!has_epi) {
            const std::string key = "f16_gemm_db48k_nn_256x128_" + dt_tag;
            ze_kernel_handle_t zk =
                ctx.kernel_registry().get_or_load<F16Gemm256x128NNNoExtra<OutT>>(ctx, key, 7).ze_kernel;
            set_7(zk, grid_n, swz);
            launch(zk, static_cast<uint32_t>(grid_m * grid_n));
            return key;
        }
        const std::string key = "f16_gemm_db48k_nn_256x128_epi_" + dt_tag;
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<F16Gemm256x128NNEpi<OutT>>(ctx, key, 10).ze_kernel;
        set_10_epi(zk, grid_n, swz);
        launch(zk, static_cast<uint32_t>(grid_m * grid_n));
        return key + "[" + epilogue_name(epi) + "]";
    }

    if ((M > 64) && (N % 128 == 0) && (K % 32 == 0)) {
        const int grid_m = (M + 127) / 128;
        const int grid_n = N / 128;
        const int swz = f16_choose_swizzle_128x128(grid_m, grid_n);
        if (!has_epi) {
            const std::string key = "f16_gemm_sb16k_nn_128x128_" + dt_tag;
            ze_kernel_handle_t zk =
                ctx.kernel_registry().get_or_load<F16Gemm128x128NNNoExtra<OutT>>(ctx, key, 8).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "b128 a0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "b128 a1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(cp), &cp), "b128 a2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(M), &M), "b128 a3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "b128 a4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "b128 a5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "b128 a6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "b128 a7");
            launch(zk, static_cast<uint32_t>(grid_m * grid_n));
            return key;
        }
        const std::string key = "f16_gemm_sb16k_nn_128x128_epi_" + dt_tag;
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<F16Gemm128x128NNEpi<OutT>>(ctx, key, 11).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "b128e a0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "b128e a1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(cp), &cp), "b128e a2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bias_p), &bias_p), "b128e a3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(res_p), &res_p), "b128e a4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(M), &M), "b128e a5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(N), &N), "b128e a6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "b128e a7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(grid_n), &grid_n), "b128e a8");
        ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(swz), &swz), "b128e a9");
        ze_check(zeKernelSetArgumentValue(zk, 10, sizeof(epi_i), &epi_i), "b128e a10");
        launch(zk, static_cast<uint32_t>(grid_m * grid_n));
        return key + "[" + epilogue_name(epi) + "]";
    }

    const int grid_m = (M + kTBM - 1) / kTBM;
    const int grid_n = (N + kTBN - 1) / kTBN;
    const std::string key = "f16_gemm_tail_nn_" + dt_tag;
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<F16GemmEsimdTiledTailKernel<false, OutT>>(ctx, key, 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "f16tn a0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "f16tn a1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(cp), &cp), "f16tn a2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bias_p), &bias_p), "f16tn a3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(res_p), &res_p), "f16tn a4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(M), &M), "f16tn a5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(N), &N), "f16tn a6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "f16tn a7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(epi_i), &epi_i), "f16tn a8");
    launch(zk, static_cast<uint32_t>(grid_m * grid_n));
    return key + "[" + epilogue_name(epi) + "]";
}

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

void gemm_f16(Context& ctx, const TensorView& A, const TensorView& B,
              const TensorView& C, EpilogueKind epi,
              const TensorView* bias, const TensorView* residual) {
    const auto d = validate_gemm_f16(A, B, C, epi, bias, residual);
    if (d.out_f32) {
        launch_gemm_f16_eager_typed<float>(ctx, A, B, C, epi, bias, residual, d);
    } else {
        launch_gemm_f16_eager_typed<f16>(ctx, A, B, C, epi, bias, residual, d);
    }
}

void bmm_f16(Context& ctx, const TensorView& A, const TensorView& B,
             const TensorView& C, bool trans_b, bool broadcast_b) {
    if (!A.valid() || !B.valid() || !C.valid()) {
        throw AurexException("bmm_f16: invalid tensor view");
    }
    if (A.dtype != DType::F16 || B.dtype != DType::F16 ||
        (C.dtype != DType::F16 && C.dtype != DType::F32)) {
        throw AurexException("bmm_f16: A and B must be F16, C must be F16 or F32");
    }
    if ((A.ndim != 3 && A.ndim != 4) || C.ndim != A.ndim) {
        throw AurexException("bmm_f16: A and C must both be 3D or 4D");
    }

    const int64_t batch = (A.ndim == 3) ? A.shape[0] : (A.shape[0] * A.shape[1]);
    const int64_t M = (A.ndim == 3) ? A.shape[1] : A.shape[2];
    const int64_t K = (A.ndim == 3) ? A.shape[2] : A.shape[3];
    const int64_t N = (A.ndim == 3) ? C.shape[2] : C.shape[3];
    if (C.shape[0] != A.shape[0] || C.shape[1] != A.shape[1] ||
        (A.ndim == 4 && C.shape[2] != A.shape[2])) {
        throw AurexException("bmm_f16: C batch/M mismatch");
    }

    const bool is_nt = trans_b || (B.layout == BLayout::ColMajorNT);
    int64_t b_batch = 1;
    int64_t b_d0 = 0;
    int64_t b_d1 = 0;
    if (B.ndim == 2) {
        if (!broadcast_b && batch != 1) {
            throw AurexException("bmm_f16: 2D B requires broadcast_b=true (or batch==1)");
        }
        b_d0 = B.shape[0];
        b_d1 = B.shape[1];
    } else if (B.ndim == 3) {
        b_batch = B.shape[0];
        b_d0 = B.shape[1];
        b_d1 = B.shape[2];
    } else if (B.ndim == 4) {
        b_batch = B.shape[0] * B.shape[1];
        b_d0 = B.shape[2];
        b_d1 = B.shape[3];
    } else {
        throw AurexException("bmm_f16: unsupported B ndim");
    }
    if (b_batch != batch && !(broadcast_b && b_batch == 1)) {
        throw AurexException("bmm_f16: B batch mismatch");
    }
    if (is_nt) {
        if (b_d0 != N || b_d1 != K) {
            throw AurexException("bmm_f16 (NT): B shape must be [..., N, K]");
        }
    } else {
        if (b_d0 != K || b_d1 != N) {
            throw AurexException("bmm_f16 (NN): B shape must be [..., K, N]");
        }
    }

    GemmF16Dims d;
    d.M = static_cast<int>(M);
    d.N = static_cast<int>(N);
    d.K = static_cast<int>(K);
    d.is_nt = is_nt;
    d.out_f32 = (C.dtype == DType::F32);
    const int64_t stride_a = M * K;
    const int64_t stride_b = (b_batch == 1 && (broadcast_b || batch == 1)) ? 0 : (K * N);
    const int64_t stride_c = M * N;
    const f16* ap = A.ptr<f16>();
    const f16* bp = B.ptr<f16>();
    const BLayout blay = is_nt ? BLayout::ColMajorNT : BLayout::RowMajor;
    for (int64_t b = 0; b < batch; ++b) {
        const auto a_slice = TensorView::make_2d(
            const_cast<f16*>(ap + b * stride_a), M, K, DType::F16);
        const auto b_slice = TensorView::make_2d(
            const_cast<f16*>(bp + b * stride_b), b_d0, b_d1, DType::F16, blay);
        void* c_ptr = d.out_f32
            ? static_cast<void*>(C.ptr<float>() + b * stride_c)
            : static_cast<void*>(C.ptr<f16>() + b * stride_c);
        const auto c_slice = TensorView::make_2d(c_ptr, M, N, C.dtype);
        if (d.out_f32) {
            launch_gemm_f16_eager_typed<float>(
                ctx, a_slice, b_slice, c_slice, EpilogueKind::None, nullptr, nullptr, d);
        } else {
            launch_gemm_f16_eager_typed<f16>(
                ctx, a_slice, b_slice, c_slice, EpilogueKind::None, nullptr, nullptr, d);
        }
    }
}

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
namespace detail {

std::string append_gemm_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& A, const TensorView& B,
                               const TensorView& C, EpilogueKind epi,
                               const TensorView* bias, const TensorView* residual) {
    if (!cmd_list) throw AurexException("append_gemm_f16_l0: null cmd_list");
    const auto d = validate_gemm_f16(A, B, C, epi, bias, residual);
    if (d.out_f32) {
        return append_gemm_f16_l0_typed<float>(ctx, cmd_list, A, B, C, epi, bias, residual, d);
    }
    return append_gemm_f16_l0_typed<f16>(ctx, cmd_list, A, B, C, epi, bias, residual, d);
}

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

} // namespace detail
} // namespace aurex
