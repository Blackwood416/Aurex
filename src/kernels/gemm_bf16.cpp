#include "aurex/ops.hpp"
#include "aurex/ops_gemm_ext.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cmath>
#include <cstdint>
#include <string>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
namespace exp_esimd = sycl::ext::intel::experimental::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

namespace {

// P13 winning geometry (docs/97, C0343):
// BM=256, BN=192, BK=32, TM=16, TN=24, WG=128 (16x8), SLM = 57,344 B <= 64 KB.
constexpr int kBM = 256;
constexpr int kBN = 192;
constexpr int kBK = 32;
constexpr int kTM = 16;
constexpr int kTN = 24;
constexpr int kDpasM = 8;
constexpr int kDpasN = 8;
constexpr int kDpasK = 16;
constexpr int kTmHalves = kTM / kDpasM;   // 2
constexpr int kNacc = kTN / kDpasN;       // 3
constexpr int kThreadsM = kBM / kTM;      // 16
constexpr int kThreadsN = kBN / kTN;      // 8
constexpr int kWG = kThreadsM * kThreadsN; // 128
constexpr int kAKsteps = kBK / kDpasK;    // 2
constexpr int kBNtiles = kBN / kDpasN;    // 24
constexpr int kARowBytes = kDpasK * 2;    // 32
constexpr int kAStepBytes = kBM * kARowBytes; // 8192
constexpr int kABufBytes = kAKsteps * kAStepBytes; // 16384
constexpr int kBOpBytes = kDpasK * kDpasN * 2;     // 256
constexpr int kBBufBytes = kAKsteps * kBNtiles * kBOpBytes; // 12288
constexpr int kStageBytes = kABufBytes + kBBufBytes;        // 28672
constexpr int kSlmBytes = 2 * kStageBytes;                  // 57344
constexpr int kPackCol = 32;

inline int choose_swizzle(int grid_m, int grid_n) noexcept {
    const int wgs = grid_m * grid_n;
    if (wgs < 32 || grid_n < 11) return 1;
    if ((grid_m % 8 == 0) && grid_n >= 16) return 8;
    if ((grid_m % 4 == 0) && grid_n >= 12) return 4;
    if (grid_m % 2 == 0) return 2;
    return 1;
}

template <EpilogueKind Epi>
SYCL_ESIMD_FUNCTION inline void apply_bf16_epilogue_and_store(
    esimd_simd<float, 16>& row16,
    esimd_simd<float, 8>& row8,
    bf16* C, const bf16* bias, const bf16* residual,
    size_t c_off, int col0) {
    if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU ||
                  Epi == EpilogueKind::BiasResidualAdd) {
        row16 += esimd::convert<float>(esimd::block_load<bf16, 16>(bias + col0));
        row8 += esimd::convert<float>(esimd::block_load<bf16, 8>(bias + col0 + 16));
    }
    if constexpr (Epi == EpilogueKind::SiLU || Epi == EpilogueKind::BiasSiLU) {
        row16 = row16 / (1.0f + esimd::exp(-row16));
        row8 = row8 / (1.0f + esimd::exp(-row8));
    }
    if constexpr (Epi == EpilogueKind::ResidualAdd ||
                  Epi == EpilogueKind::BiasResidualAdd) {
        row16 += esimd::convert<float>(esimd::block_load<bf16, 16>(residual + c_off));
        row8 += esimd::convert<float>(esimd::block_load<bf16, 8>(residual + c_off + 16));
    }
    esimd::block_store<bf16, 16>(C + c_off, esimd::convert<bf16>(row16));
    esimd::block_store<bf16, 8>(C + c_off + 16, esimd::convert<bf16>(row8));
}

template <int Prepack, EpilogueKind Epi>
SYCL_ESIMD_FUNCTION inline void bf16_gemm_fast_body(
    sycl::nd_item<1> it,
    const bf16* A, const void* B_raw, bf16* C,
    const bf16* bias, const bf16* residual,
    int N, int K, int grid_n, int swizzle) {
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
    const int tid_m = tid / kThreadsN;
    const int tid_n = tid % kThreadsN;
    const int nk = K / kBK;

    const int slm_tid = (tid & ~6) | ((tid & 2) << 1) | ((tid & 4) >> 1);
    const int a_load_off = tid_m * 512 + (tid & 1) * 256;

    esimd_simd<uint16_t, 64> a_reg;
    esimd_simd<uint32_t, 24> b_reg;
    esimd_simd<uint16_t, 24> b_lo, b_hi;

    const int b_i = tid_m;
    const int b_kstep = b_i >> 3;
    const int b_i_in = b_i & 7;
    const int b_slm_base0 = (b_kstep * kBNtiles + tid_n * 2) * kBOpBytes + b_i_in * 32;
    const int b_slm_base2 = (b_kstep * kBNtiles + 16 + tid_n) * kBOpBytes + b_i_in * 32;

    auto stage_load = [&](int kt) SYCL_ESIMD_FUNCTION {
        const int k0 = kt * kBK;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = tid * 2 + r;
            a_reg.template select<32, 1>(r * 32) = esimd::block_load<uint16_t, 32>(
                reinterpret_cast<const uint16_t*>(A) +
                    static_cast<size_t>(bm * kBM + row) * K + k0,
                esimd::overaligned<64>);
        }
        if constexpr (Prepack == 2) {
            const uint32_t* Bp = static_cast<const uint32_t*>(B_raw);
            const uint32_t* bsrc = Bp + static_cast<size_t>(bn * nk + kt) * (kBBufBytes / 4);
            b_reg.template select<16, 1>(0) =
                esimd::block_load<uint32_t, 16>(bsrc + tid * 16, esimd::overaligned<64>);
            b_reg.template select<8, 1>(16) =
                esimd::block_load<uint32_t, 8>(bsrc + 2048 + tid * 8, esimd::overaligned<32>);
        } else {
            const uint16_t* bsrc0 = reinterpret_cast<const uint16_t*>(B_raw) +
                                    static_cast<size_t>(k0 + 2 * b_i) * N + bn * kBN;
            const uint16_t* bsrc1 = bsrc0 + N;
            b_lo.template select<16, 1>(0) =
                esimd::block_load<uint16_t, 16>(bsrc0 + tid_n * 16, esimd::overaligned<32>);
            b_lo.template select<8, 1>(16) =
                esimd::block_load<uint16_t, 8>(bsrc0 + 128 + tid_n * 8);
            b_hi.template select<16, 1>(0) =
                esimd::block_load<uint16_t, 16>(bsrc1 + tid_n * 16, esimd::overaligned<32>);
            b_hi.template select<8, 1>(16) =
                esimd::block_load<uint16_t, 8>(bsrc1 + 128 + tid_n * 8);
        }
    };

    auto stage_store = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int a_base = buf * kStageBytes;
        const int b_base = a_base + kABufBytes;
        esimd_simd<uint16_t, 32> a_k0, a_k1;
        a_k0.template select<16, 1>(0) = a_reg.template select<16, 1>(0);
        a_k0.template select<16, 1>(16) = a_reg.template select<16, 1>(32);
        a_k1.template select<16, 1>(0) = a_reg.template select<16, 1>(16);
        a_k1.template select<16, 1>(16) = a_reg.template select<16, 1>(48);
        esimd::slm_block_store<uint16_t, 32>(a_base + slm_tid * 64, a_k0);
        esimd::slm_block_store<uint16_t, 32>(a_base + kAStepBytes + slm_tid * 64, a_k1);
        if constexpr (Prepack == 2) {
            esimd::slm_block_store<uint32_t, 16>(b_base + tid * 64,
                                                 b_reg.template select<16, 1>(0).read());
            esimd::slm_block_store<uint32_t, 8>(b_base + 8192 + tid * 32,
                                                b_reg.template select<8, 1>(16).read());
        } else {
            esimd_simd<uint16_t, 48> b_pack;
            b_pack.template select<24, 2>(0) = b_lo;
            b_pack.template select<24, 2>(1) = b_hi;
            esimd_simd<uint32_t, 24> b32 = b_pack.template bit_cast_view<uint32_t>();
            esimd::slm_block_store<uint32_t, 8>(b_base + b_slm_base0,
                                                b32.template select<8, 1>(0).read());
            esimd::slm_block_store<uint32_t, 8>(b_base + b_slm_base0 + kBOpBytes,
                                                b32.template select<8, 1>(8).read());
            esimd::slm_block_store<uint32_t, 8>(b_base + b_slm_base2,
                                                b32.template select<8, 1>(16).read());
        }
    };

    esimd_simd<float, kDpasM * kDpasN> acc[kTmHalves][kNacc];
#pragma unroll
    for (int h = 0; h < kTmHalves; ++h)
#pragma unroll
        for (int i = 0; i < kNacc; ++i) acc[h][i] = 0.0f;

    stage_load(0);
    stage_store(0);
    esimd::barrier();

    for (int kt = 0; kt < nk - 1; ++kt) {
        const int cur = kt & 1;
        const int a_base = cur * kStageBytes;
        const int b_base = a_base + kABufBytes;
        stage_load(kt + 1);
#pragma unroll
        for (int kstep = 0; kstep < kAKsteps; ++kstep) {
            esimd_simd<bf16, kDpasM * kDpasK> a_op_both =
                esimd::slm_block_load<bf16, kDpasM * kDpasK>(
                    a_base + kstep * kAStepBytes + a_load_off);
#pragma unroll
            for (int i = 0; i < kNacc; ++i) {
                esimd_simd<bf16, kDpasK * kDpasN> b_op =
                    esimd::slm_block_load<bf16, kDpasK * kDpasN>(
                        b_base + (kstep * kBNtiles + tid_n * kNacc + i) * kBOpBytes);
                acc[0][i] = esimd::xmx::dpasw<8, kDpasN, float>(
                    acc[0][i], b_op, a_op_both.template select<64, 1>(0).read());
                acc[1][i] = esimd::xmx::dpasw<8, kDpasN, float>(
                    acc[1][i], b_op, a_op_both.template select<64, 1>(64).read());
            }
        }
        stage_store(cur ^ 1);
        esimd::barrier();
    }
    {
        const int cur = (nk - 1) & 1;
        const int a_base = cur * kStageBytes;
        const int b_base = a_base + kABufBytes;
#pragma unroll
        for (int kstep = 0; kstep < kAKsteps; ++kstep) {
            esimd_simd<bf16, kDpasM * kDpasK> a_op_both =
                esimd::slm_block_load<bf16, kDpasM * kDpasK>(
                    a_base + kstep * kAStepBytes + a_load_off);
#pragma unroll
            for (int i = 0; i < kNacc; ++i) {
                esimd_simd<bf16, kDpasK * kDpasN> b_op =
                    esimd::slm_block_load<bf16, kDpasK * kDpasN>(
                        b_base + (kstep * kBNtiles + tid_n * kNacc + i) * kBOpBytes);
                acc[0][i] = esimd::xmx::dpasw<8, kDpasN, float>(
                    acc[0][i], b_op, a_op_both.template select<64, 1>(0).read());
                acc[1][i] = esimd::xmx::dpasw<8, kDpasN, float>(
                    acc[1][i], b_op, a_op_both.template select<64, 1>(64).read());
            }
        }
    }

    const int col0 = bn * kBN + tid_n * kTN;
#pragma unroll
    for (int h = 0; h < kTmHalves; ++h) {
#pragma unroll
        for (int m = 0; m < kDpasM; ++m) {
            esimd_simd<float, 16> row16;
            row16.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
            row16.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
            esimd_simd<float, 8> row8 = acc[h][2].template select<8, 1>(m * 8);
            const size_t c_off =
                static_cast<size_t>(bm * kBM + tid_m * kTM + h * kDpasM + m) * N + col0;
            apply_bf16_epilogue_and_store<Epi>(row16, row8, C, bias, residual, c_off, col0);
        }
    }
}

template <int Prepack, EpilogueKind Epi>
struct Bf16GemmFastNoExtra {
    const bf16* A;
    const void* B;
    bf16* C;
    int N;
    int K;
    int grid_n;
    int swizzle;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_fast_body<Prepack, Epi>(
            it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle);
    }
};

template <int Prepack, EpilogueKind Epi>
struct Bf16GemmFastBias {
    const bf16* A;
    const void* B;
    bf16* C;
    const bf16* bias;
    int N;
    int K;
    int grid_n;
    int swizzle;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_fast_body<Prepack, Epi>(
            it, A, B, C, bias, nullptr, N, K, grid_n, swizzle);
    }
};

template <int Prepack>
struct Bf16GemmFastRes {
    const bf16* A;
    const void* B;
    bf16* C;
    const bf16* residual;
    int N;
    int K;
    int grid_n;
    int swizzle;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_fast_body<Prepack, EpilogueKind::ResidualAdd>(
            it, A, B, C, nullptr, residual, N, K, grid_n, swizzle);
    }
};

template <int Prepack>
struct Bf16GemmFastBiasRes {
    const bf16* A;
    const void* B;
    bf16* C;
    const bf16* bias;
    const bf16* residual;
    int N;
    int K;
    int grid_n;
    int swizzle;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_fast_body<Prepack, EpilogueKind::BiasResidualAdd>(
            it, A, B, C, bias, residual, N, K, grid_n, swizzle);
    }
};

// --- High-Performance Software-Pipelined SLM Boundary-Guarded ESIMD XMX dpasw<8,8> Tiled Tail ---
// Geometry: BM=64, BN=64, BK=32, WG=32 (8x4), TM=8, TN=16, SLM = 2*(4096+4096) = 16,384 B (4 WGs/DSS!)
// Software-pipelined stage_load(kt+1) overlaps with dpasw compute; handles narrow M (32/64) and odd shapes.
constexpr int kTBM = 64;
constexpr int kTBN = 64;
constexpr int kTBK = 32;
constexpr int kTWG = 32; // 8 (M) x 4 (N)
constexpr int kTAKsteps = kTBK / kDpasK;          // 2
constexpr int kTBNtiles = kTBN / kDpasN;          // 8
constexpr int kTAStepBytes = kTBM * kDpasK * 2;   // 2048
constexpr int kTABufBytes = kTAKsteps * kTAStepBytes;          // 4096
constexpr int kTBBufBytes = kTAKsteps * kTBNtiles * kBOpBytes; // 4096
constexpr int kTStageBytes = kTABufBytes + kTBBufBytes;        // 8192
constexpr int kTSlmBytes = 2 * kTStageBytes;                   // 16384

struct Bf16GemmEsimdTiledTailKernel {
    const bf16* A;
    const bf16* B;
    bf16* C;
    const bf16* bias;
    const bf16* residual;
    int M;
    int N;
    int K;
    int epi_kind;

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

        const int tid_m = tid >> 2; // 0..7
        const int tid_n = tid & 3;  // 0..3
        const int m_base = bm * kTBM;
        const int n_base = bn * kTBN;
        const int nk = (K + kTBK - 1) / kTBK;

        const int b_i = tid >> 1;      // 0..15 k-pair
        const int b_half = tid & 1;    // 0 -> cols 0..31, 1 -> cols 32..63
        const int b_kstep = b_i >> 3;  // 0..1
        const int b_i_in = b_i & 7;    // 0..7
        const int b_tile_base = (b_kstep * kTBNtiles + b_half * 4) * kBOpBytes + b_i_in * 32;
        const int a_load_off = tid_m * 256 + (tid & 1) * 128;

        const bool a_aligned16 = ((K & 7) == 0);
        const bool b_aligned16 = ((N & 7) == 0);
        const int r0 = m_base + tid * 2;
        const int r1 = r0 + 1;
        const int c_start = n_base + b_half * 32;
        const bool full_c = (c_start + 32 <= N) && b_aligned16;
        const int valid_c = (c_start + 32 <= N) ? 32 : (c_start < N ? (N - c_start) : 0);

        esimd_simd<uint16_t, 32> a_r0, a_r1;
        esimd_simd<uint16_t, 32> b_lo, b_hi;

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
            esimd_simd<uint16_t, 64> b_pack;
            b_pack.template select<32, 2>(0) = b_lo;
            b_pack.template select<32, 2>(1) = b_hi;
            esimd_simd<uint32_t, 32> b32 = b_pack.template bit_cast_view<uint32_t>();
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                esimd::slm_block_store<uint32_t, 8>(
                    b_base + b_tile_base + t * kBOpBytes,
                    b32.template select<8, 1>(t * 8).read());
            }
        };

        esimd_simd<float, 64> acc0(0.0f);
        esimd_simd<float, 64> acc1(0.0f);

        auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
            const int a_base = cur * kTStageBytes;
            const int b_base = a_base + kTABufBytes;
#pragma unroll
            for (int kstep = 0; kstep < kTAKsteps; ++kstep) {
                esimd_simd<bf16, 64> a_half =
                    esimd::slm_block_load<bf16, 64>(a_base + kstep * kTAStepBytes + a_load_off);
                const int t0 = (kstep * kTBNtiles + tid_n * 2 + 0) * kBOpBytes;
                const int t1 = (kstep * kTBNtiles + tid_n * 2 + 1) * kBOpBytes;
                esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(b_base + t0);
                esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(b_base + t1);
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
        const bool full_c16 = (col0 + 16 <= N) && b_aligned16;
        const bool has_bias = (epi_kind == static_cast<int>(EpilogueKind::Bias) ||
                               epi_kind == static_cast<int>(EpilogueKind::BiasSiLU) ||
                               epi_kind == static_cast<int>(EpilogueKind::BiasResidualAdd));
        const bool has_silu = (epi_kind == static_cast<int>(EpilogueKind::SiLU) ||
                               epi_kind == static_cast<int>(EpilogueKind::BiasSiLU));
        const bool has_res = (epi_kind == static_cast<int>(EpilogueKind::ResidualAdd) ||
                              epi_kind == static_cast<int>(EpilogueKind::BiasResidualAdd));

        esimd_simd<float, 16> bias_vec(0.0f);
        if (has_bias) {
            if (full_c16) bias_vec = esimd::convert<float>(esimd::block_load<bf16, 16>(bias + col0));
            else for (int c = 0; c < 16; ++c) if (col0 + c < N) bias_vec[c] = static_cast<float>(bias[col0 + c]);
        }

#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = row0 + m;
            if (r < M) {
                esimd_simd<float, 16> row16;
                row16.template select<8, 1>(0) = acc0.template select<8, 1>(m * 8);
                row16.template select<8, 1>(8) = acc1.template select<8, 1>(m * 8);
                if (has_bias) row16 += bias_vec;
                if (has_silu) row16 = row16 / (1.0f + esimd::exp(-row16));
                const size_t c_off = static_cast<size_t>(r) * N + col0;
                if (has_res) {
                    if (full_c16) row16 += esimd::convert<float>(esimd::block_load<bf16, 16>(residual + c_off));
                    else for (int c = 0; c < 16; ++c) if (col0 + c < N) row16[c] += static_cast<float>(residual[c_off + c]);
                }
                esimd_simd<bf16, 16> out16 = esimd::convert<bf16>(row16);
                if (full_c16) esimd::block_store<bf16, 16>(C + c_off, out16);
                else for (int c = 0; c < 16; ++c) if (col0 + c < N) C[c_off + c] = out16[c];
            }
        }
    }
};

// --- WG=64 GRF=256 Dual-Tile SwiGLU GEMM Engines (Zero-Branch Half-WG W_gate/W_up Split + dpas) ---
// Out[M, N] = SiLU(A[M, K] @ W_gate + b_gate) * (A[M, K] @ W_up + b_up)
// Key design:
//   - WG=64 (GRF=256) saturates 100% of Xe-core HW threads (64/64 -> 2048/2048) with 1 WG/DSS!
//   - Zero-branch pointer split (tid<32 loads W_gate, tid>=32 loads W_up): halves per-thread global
//     loads (4-6 sends -> zero SBID collision!) and halves B-packing ALU & SLM stores!
//   - Standard dpas<8,8> eliminates all 11 dummy dpasw WA instructions per K=32!
constexpr int kSBM = 128;
constexpr int kSBN = 128;
constexpr int kSBK = 32;
constexpr int kSWG = 64; // Full Xe-core occupancy (64/64 HW threads at GRF=256)!
constexpr int kSBNtiles = kSBN / kDpasN;                // 16
constexpr int kSAStepBytes = kSBM * kDpasK * 2;         // 4096
constexpr int kSABufBytes = 2 * kSAStepBytes;           // 8192
constexpr int kSBBufBytes = 2 * kSBNtiles * kBOpBytes;  // 8192
constexpr int kSStageBytes = kSABufBytes + 2 * kSBBufBytes; // 24576
constexpr int kSSlmBytes = 2 * kSStageBytes;                // 49152 (48 KB double-buffered!)

SYCL_ESIMD_FUNCTION inline void bf16_slm_fence_group() {
    esimd::fence<esimd::memory_kind::local, esimd::fence_flush_op::none,
                 esimd::fence_scope::group>();
}

SYCL_ESIMD_FUNCTION inline void bf16_sbar_signal() {
    exp_esimd::split_barrier<exp_esimd::split_barrier_action::signal>();
}

SYCL_ESIMD_FUNCTION inline void bf16_sbar_wait() {
    exp_esimd::split_barrier<exp_esimd::split_barrier_action::wait>();
}

// Engine SwiGLU-128x128-WG64-DB48K: M%128==0, N%128==0, K%32==0 (e.g. 128x9216x2560 Q35-4B)
// Only 4 global loads/thread (2x64B A + 2x128B W), 1 barrier/K=32, 48 KB double-buffered!
template <bool HasBias>
SYCL_ESIMD_FUNCTION inline void swiglu_gemm_128x128_wg64_body(
    sycl::nd_item<1> it,
    const bf16* A, const bf16* W_gate, const bf16* W_up, bf16* Out,
    const bf16* b_gate, const bf16* b_up,
    int N, int K, int stride_b, int grid_n) {
    esimd::slm_init<kSSlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id()); // 0..63
    const int grid_m = static_cast<int>(it.get_group_range(0)) / grid_n;
    const int swz = ((grid_m >= 4) && (grid_m % 4 == 0) && grid_n >= 8)
                        ? 4
                        : (((grid_m >= 2) && (grid_m % 2 == 0) && grid_n >= 8) ? 2 : 1);
    const int swz_band = swz * grid_n;
    const int bm = (swz == 1) ? (gid / grid_n) : ((gid / swz_band) * swz + (gid % swz_band) % swz);
    const int bn = (swz == 1) ? (gid % grid_n) : ((gid % swz_band) / swz);

    const int tid_m = tid >> 3;    // 0..7
    const int tid_n = tid & 7;     // 0..7
    const int lane_half = tid & 1; // 0..1
    const int nk = K / kSBK;

    // dpasw A layout: 8 threads/tid_m write 16 rows (2 rows each) grouped by even/odd 4-row halves
    const int a_slm_store_off =
        (tid_m * 2 + ((tid >> 1) & 1)) * 256 + ((tid >> 2) & 1) * 128 + lane_half * 64;
    const int a_slm_read_off = (tid_m * 2 + lane_half) * 256;

    // Half-WG zero-branch W_gate / W_up split: tid 0..31 -> W_gate, tid 32..63 -> W_up!
    const int is_up = tid >> 5;   // 0 or 1
    const int b_tid = tid & 31;   // 0..31
    const int b_i = b_tid >> 1;   // 0..15 k-pair
    const int b_half = b_tid & 1; // 0 -> cols 0..63, 1 -> cols 64..127
    const int b_kstep = b_i >> 3; // 0..1
    const int b_i_in = b_i & 7;   // 0..7
    const int b_slm_tile_base =
        kSABufBytes + is_up * kSBBufBytes + (b_kstep * kSBNtiles + b_half * 8) * kBOpBytes + b_i_in * 32;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t sb_stride = static_cast<size_t>(stride_b);
    const size_t b_k_step = static_cast<size_t>(kSBK) * sb_stride;
    const uint16_t* ap =
        reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(bm * kSBM + tid * 2) * k_stride;
    const uint16_t* wp =
        reinterpret_cast<const uint16_t*>(is_up ? W_up : W_gate) +
        static_cast<size_t>(2 * b_i) * sb_stride + bn * kSBN + b_half * 64;

    constexpr esimd::properties props64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props128{
        esimd::alignment<128>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    // Only 4 global loads total (2x64B A + 2x128B W -> SBID <= 8/16!)
    esimd_simd<uint16_t, 32> a_r0, a_r1;
    esimd_simd<uint16_t, 64> w_lo64, w_hi64;

    auto stage_load = [&]() SYCL_ESIMD_FUNCTION {
        a_r0 = esimd::block_load<uint16_t, 32>(ap, props64);
        a_r1 = esimd::block_load<uint16_t, 32>(ap + k_stride, props64);
        w_lo64 = esimd::block_load<uint16_t, 64>(wp, props128);
        w_hi64 = esimd::block_load<uint16_t, 64>(wp + sb_stride, props128);
        ap += kSBK;
        wp += b_k_step;
    };

    auto stage_store = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int base = buf * kSStageBytes;
        esimd_simd<uint16_t, 32> ak0, ak1;
        ak0.template select<16, 1>(0) = a_r0.template select<16, 1>(0);
        ak0.template select<16, 1>(16) = a_r1.template select<16, 1>(0);
        ak1.template select<16, 1>(0) = a_r0.template select<16, 1>(16);
        ak1.template select<16, 1>(16) = a_r1.template select<16, 1>(16);
        esimd::slm_block_store<uint16_t, 32>(base + a_slm_store_off, ak0);
        esimd::slm_block_store<uint16_t, 32>(base + kSAStepBytes + a_slm_store_off, ak1);

        esimd_simd<uint16_t, 64> bp0, bp1;
        bp0.template select<32, 2>(0) = w_lo64.template select<32, 1>(0);
        bp0.template select<32, 2>(1) = w_hi64.template select<32, 1>(0);
        bp1.template select<32, 2>(0) = w_lo64.template select<32, 1>(32);
        bp1.template select<32, 2>(1) = w_hi64.template select<32, 1>(32);
        esimd_simd<uint32_t, 32> b32_0 = bp0.template bit_cast_view<uint32_t>();
        esimd_simd<uint32_t, 32> b32_1 = bp1.template bit_cast_view<uint32_t>();
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            esimd::slm_block_store<uint32_t, 8>(
                base + b_slm_tile_base + t * kBOpBytes,
                b32_0.template select<8, 1>(t * 8).read());
            esimd::slm_block_store<uint32_t, 8>(
                base + b_slm_tile_base + (4 + t) * kBOpBytes,
                b32_1.template select<8, 1>(t * 8).read());
        }
    };

    esimd_simd<float, 64> g[2][2], u[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            g[h][i] = 0.0f;
            u[h][i] = 0.0f;
        }

    auto compute_stage = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int a_base = buf * kSStageBytes;
        const int bg_base = a_base + kSABufBytes;
        const int bu_base = bg_base + kSBBufBytes;
#pragma unroll
        for (int kstep = 0; kstep < 2; ++kstep) {
            const int a_off = a_base + kstep * kSAStepBytes + a_slm_read_off;
            const int bg_off = bg_base + (kstep * kSBNtiles + tid_n * 2) * kBOpBytes;
            const int bu_off = bu_base + (kstep * kSBNtiles + tid_n * 2) * kBOpBytes;
            esimd_simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(a_off);
            esimd_simd<bf16, 128> bg0 = esimd::slm_block_load<bf16, 128>(bg_off);
            esimd_simd<bf16, 128> bg1 = esimd::slm_block_load<bf16, 128>(bg_off + kBOpBytes);
            esimd_simd<bf16, 128> bu0 = esimd::slm_block_load<bf16, 128>(bu_off);
            esimd_simd<bf16, 128> bu1 = esimd::slm_block_load<bf16, 128>(bu_off + kBOpBytes);
            esimd_simd<bf16, 64> a0 = a01.template select<64, 1>(0);
            esimd_simd<bf16, 64> a1 = a01.template select<64, 1>(64);

            g[0][0] = esimd::xmx::dpasw<8, 8, float>(g[0][0], bg0, a0);
            g[1][0] = esimd::xmx::dpasw<8, 8, float>(g[1][0], bg0, a1);
            g[0][1] = esimd::xmx::dpasw<8, 8, float>(g[0][1], bg1, a0);
            g[1][1] = esimd::xmx::dpasw<8, 8, float>(g[1][1], bg1, a1);
            u[0][0] = esimd::xmx::dpasw<8, 8, float>(u[0][0], bu0, a0);
            u[1][0] = esimd::xmx::dpasw<8, 8, float>(u[1][0], bu0, a1);
            u[0][1] = esimd::xmx::dpasw<8, 8, float>(u[0][1], bu1, a0);
            u[1][1] = esimd::xmx::dpasw<8, 8, float>(u[1][1], bu1, a1);
        }
    };

    stage_load();
    stage_store(0);
    bf16_slm_fence_group();
    bf16_sbar_signal();
    if (nk > 1) stage_load();
    bf16_sbar_wait();

    if (nk == 1) {
        compute_stage(0);
    } else {
        for (int kt = 0; kt < nk - 2; ++kt) {
            const int cur = kt & 1;
            compute_stage(cur);
            stage_store(cur ^ 1);
            bf16_slm_fence_group();
            bf16_sbar_signal();
            stage_load();
            bf16_sbar_wait();
        }
        const int penult = (nk - 2) & 1;
        compute_stage(penult);
        stage_store(penult ^ 1);
        bf16_slm_fence_group();
        bf16_sbar_signal();
        bf16_sbar_wait();
        compute_stage((nk - 1) & 1);
    }

    const int m_base = bm * kSBM + tid_m * 16;
    const int n_base = bn * kSBN + tid_n * 16;
    esimd_simd<float, 16> bg_v(0.0f), bu_v(0.0f);
    if constexpr (HasBias) {
        bg_v = esimd::convert<float>(esimd::block_load<bf16, 16>(b_gate + n_base, esimd::overaligned<32>));
        bu_v = esimd::convert<float>(esimd::block_load<bf16, 16>(b_up + n_base, esimd::overaligned<32>));
    }

    constexpr esimd::properties props_st32{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::write_back>,
        esimd::cache_hint_L2<esimd::cache_hint::write_back>};

#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            esimd_simd<float, 16> gv, uv;
            gv.template select<8, 1>(0) = g[h][0].template select<8, 1>(m * 8);
            gv.template select<8, 1>(8) = g[h][1].template select<8, 1>(m * 8);
            uv.template select<8, 1>(0) = u[h][0].template select<8, 1>(m * 8);
            uv.template select<8, 1>(8) = u[h][1].template select<8, 1>(m * 8);
            if constexpr (HasBias) {
                gv += bg_v;
                uv += bu_v;
            }
            esimd_simd<bf16, 16> out16 = esimd::convert<bf16>((gv / (1.0f + esimd::exp(-gv))) * uv);
            const size_t c_off = static_cast<size_t>(m_base + h * 8 + m) * N + n_base;
            esimd::block_store<bf16, 16>(Out + c_off, out16, props_st32);
        }
    }
}

// Engine SwiGLU-256x128-WG64-CAB3: M%256==0, N%128==0, K%32==0 (e.g. 512x4096x2560 Qwen4!)
// 48 KB 3-buffer CAB3 BK=16/32 SLM + dpasw (96 B/dpasw, 40% less SLM BW vs 128x128!)
// + 50% less W_gate/W_up DRAM traffic + 2-copy GRF global loads + zero-stall barrier hiding!
template <bool HasBias>
SYCL_ESIMD_FUNCTION inline void swiglu_gemm_256x128_wg64_body(
    sycl::nd_item<1> it,
    const bf16* A, const bf16* W_gate, const bf16* W_up, bf16* Out,
    const bf16* b_gate, const bf16* b_up,
    int N, int K, int stride_b, int grid_n) {
    constexpr int kS2BM = 256;
    constexpr int kS2ABufBytes = kS2BM * kDpasK * 2;        // 8192 (1 BK=16 half-stage)
    constexpr int kS2BBufBytes = kSBNtiles * kBOpBytes;     // 4096 (1 BK=16 half-stage)
    constexpr int kS2StageBytes = kS2ABufBytes + 2 * kS2BBufBytes; // 16384
    constexpr int kS2SlmBytes = 3 * kS2StageBytes;          // 49152 (48 KB 3-buffer CAB3!)

    esimd::slm_init<kS2SlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id()); // 0..63
    const int grid_m = static_cast<int>(it.get_group_range(0)) / grid_n;
    const int swz = ((grid_m >= 4) && (grid_m % 4 == 0) && grid_n >= 8)
                        ? 4
                        : (((grid_m >= 2) && (grid_m % 2 == 0) && grid_n >= 8) ? 2 : 1);
    const int swz_band = swz * grid_n;
    const int bm = (swz == 1) ? (gid / grid_n) : ((gid / swz_band) * swz + (gid % swz_band) % swz);
    const int bn = (swz == 1) ? (gid % grid_n) : ((gid % swz_band) / swz);

    const int tid_m = tid >> 3;    // 0..7 (32 rows each)
    const int tid_n = tid & 7;     // 0..7 (16 cols each)
    const int lane_half = tid & 1; // 0..1
    const int nk = K / kSBK;

    const int a_slm_store_off = (tid_m * 2 + lane_half) * 512 + ((tid & 7) >> 1) * 128;
    const int a_read_off = (tid_m * 2 + lane_half) * 512;

    // Zero-branch half-WG W_gate / W_up split: 32 threads load 16x128 (8 k-pairs x 4 32-col segs)
    const int is_up = tid >> 5;   // 0 -> W_gate, 1 -> W_up
    const int b_tid = tid & 31;   // 0..31
    const int b_i = b_tid >> 2;   // 0..7 k-pair
    const int b_seg = b_tid & 3;  // 0..3 -> 32 cols each
    const int b_slm_tile_base =
        kS2ABufBytes + is_up * kS2BBufBytes + (b_seg * 4) * kBOpBytes + b_i * 32;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t sb_stride = static_cast<size_t>(stride_b);
    const size_t b_half_step = static_cast<size_t>(kDpasK) * sb_stride;
    const size_t b_k_step = static_cast<size_t>(kSBK) * sb_stride;
    const uint16_t* ap =
        reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(bm * kS2BM + tid * 4) * k_stride;
    const uint16_t* wp =
        reinterpret_cast<const uint16_t*>(is_up ? W_up : W_gate) +
        static_cast<size_t>(2 * b_i) * sb_stride + bn * kSBN + b_seg * 32;

    constexpr esimd::properties props64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    // 2-copy GRF staging (named SSA registers -> ZERO private stack spill!)
    esimd_simd<uint16_t, 32> a0_0, a0_1, a0_2, a0_3;
    esimd_simd<uint16_t, 32> a1_0, a1_1, a1_2, a1_3;
    esimd_simd<uint16_t, 32> w0_lo32, w0_hi32, w1_lo32, w1_hi32;

    auto load_a0 = [&]() SYCL_ESIMD_FUNCTION {
        a0_0 = esimd::block_load<uint16_t, 32>(ap, props64);
        a0_1 = esimd::block_load<uint16_t, 32>(ap + k_stride, props64);
        a0_2 = esimd::block_load<uint16_t, 32>(ap + 2 * k_stride, props64);
        a0_3 = esimd::block_load<uint16_t, 32>(ap + 3 * k_stride, props64);
        ap += kSBK;
    };
    auto load_a1 = [&]() SYCL_ESIMD_FUNCTION {
        a1_0 = esimd::block_load<uint16_t, 32>(ap, props64);
        a1_1 = esimd::block_load<uint16_t, 32>(ap + k_stride, props64);
        a1_2 = esimd::block_load<uint16_t, 32>(ap + 2 * k_stride, props64);
        a1_3 = esimd::block_load<uint16_t, 32>(ap + 3 * k_stride, props64);
        ap += kSBK;
    };
    auto load_w0 = [&]() SYCL_ESIMD_FUNCTION {
        w0_lo32 = esimd::block_load<uint16_t, 32>(wp, props64);
        w0_hi32 = esimd::block_load<uint16_t, 32>(wp + sb_stride, props64);
    };
    auto load_w1 = [&]() SYCL_ESIMD_FUNCTION {
        w1_lo32 = esimd::block_load<uint16_t, 32>(wp + b_half_step, props64);
        w1_hi32 = esimd::block_load<uint16_t, 32>(wp + b_half_step + sb_stride, props64);
        wp += b_k_step;
    };

    auto store_half_raw = [&](int buf_off,
                              esimd_simd<uint16_t, 32>& r0, esimd_simd<uint16_t, 32>& r1,
                              esimd_simd<uint16_t, 32>& r2, esimd_simd<uint16_t, 32>& r3,
                              int ah,
                              const esimd_simd<uint16_t, 32>& wlo,
                              const esimd_simd<uint16_t, 32>& whi) SYCL_ESIMD_FUNCTION {
        esimd_simd<uint16_t, 64> ak;
        ak.template select<16, 1>(48) = r3.template select<16, 1>(ah);
        ak.template select<16, 1>(32) = r2.template select<16, 1>(ah);
        ak.template select<16, 1>(16) = r1.template select<16, 1>(ah);
        ak.template select<16, 1>(0) = r0.template select<16, 1>(ah);
        esimd::slm_block_store<uint16_t, 64>(buf_off + a_slm_store_off, ak);

        esimd_simd<uint16_t, 64> bp_pk;
        bp_pk.template select<32, 2>(0) = wlo;
        bp_pk.template select<32, 2>(1) = whi;
        esimd_simd<uint32_t, 32> b32 = bp_pk.template bit_cast_view<uint32_t>();
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            esimd::slm_block_store<uint32_t, 8>(
                buf_off + b_slm_tile_base + t * kBOpBytes,
                b32.template select<8, 1>(t * 8).read());
        }
    };

    esimd_simd<float, 64> g[4][2], u[4][2];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            g[h][i] = 0.0f;
            u[h][i] = 0.0f;
        }

    const int bg_read_base = kS2ABufBytes + (tid_n * 2) * kBOpBytes;
    const int bu_read_base = bg_read_base + kS2BBufBytes;

    auto slm_load_stage = [&](int buf_off,
                              esimd_simd<bf16, 128>& a01,
                              esimd_simd<bf16, 128>& a23,
                              esimd_simd<bf16, 128>& bg0,
                              esimd_simd<bf16, 128>& bg1,
                              esimd_simd<bf16, 128>& bu0,
                              esimd_simd<bf16, 128>& bu1) SYCL_ESIMD_FUNCTION {
        const int a_off = buf_off + a_read_off;
        const int bg_off = buf_off + bg_read_base;
        const int bu_off = buf_off + bu_read_base;
        bg0 = esimd::slm_block_load<bf16, 128>(bg_off);
        bg1 = esimd::slm_block_load<bf16, 128>(bg_off + kBOpBytes);
        bu0 = esimd::slm_block_load<bf16, 128>(bu_off);
        bu1 = esimd::slm_block_load<bf16, 128>(bu_off + kBOpBytes);
        a01 = esimd::slm_block_load<bf16, 128>(a_off);
        a23 = esimd::slm_block_load<bf16, 128>(a_off + 256);
    };

    auto run_dpasw = [&](esimd_simd<bf16, 128>& a01,
                         esimd_simd<bf16, 128>& a23,
                         const esimd_simd<bf16, 128>& bg0,
                         const esimd_simd<bf16, 128>& bg1,
                         const esimd_simd<bf16, 128>& bu0,
                         const esimd_simd<bf16, 128>& bu1) SYCL_ESIMD_FUNCTION {
        esimd_simd<bf16, 64> a0 = a01.template select<64, 1>(0);
        esimd_simd<bf16, 64> a1 = a01.template select<64, 1>(64);
        esimd_simd<bf16, 64> a2 = a23.template select<64, 1>(0);
        esimd_simd<bf16, 64> a3 = a23.template select<64, 1>(64);

        // 2x8 dpasw schedule leading with (bg0/bu0, a3): verified 276.8 us (1.06x WIN vs oneDNN)
        g[3][0] = esimd::xmx::dpasw<8, 8, float>(g[3][0], bg0, a3);
        g[0][1] = esimd::xmx::dpasw<8, 8, float>(g[0][1], bg1, a0);
        g[1][1] = esimd::xmx::dpasw<8, 8, float>(g[1][1], bg1, a1);
        g[2][1] = esimd::xmx::dpasw<8, 8, float>(g[2][1], bg1, a2);
        g[3][1] = esimd::xmx::dpasw<8, 8, float>(g[3][1], bg1, a3);
        g[0][0] = esimd::xmx::dpasw<8, 8, float>(g[0][0], bg0, a0);
        g[1][0] = esimd::xmx::dpasw<8, 8, float>(g[1][0], bg0, a1);
        g[2][0] = esimd::xmx::dpasw<8, 8, float>(g[2][0], bg0, a2);

        u[3][0] = esimd::xmx::dpasw<8, 8, float>(u[3][0], bu0, a3);
        u[0][1] = esimd::xmx::dpasw<8, 8, float>(u[0][1], bu1, a0);
        u[1][1] = esimd::xmx::dpasw<8, 8, float>(u[1][1], bu1, a1);
        u[2][1] = esimd::xmx::dpasw<8, 8, float>(u[2][1], bu1, a2);
        u[3][1] = esimd::xmx::dpasw<8, 8, float>(u[3][1], bu1, a3);
        u[0][0] = esimd::xmx::dpasw<8, 8, float>(u[0][0], bu0, a0);
        u[1][0] = esimd::xmx::dpasw<8, 8, float>(u[1][0], bu0, a1);
        u[2][0] = esimd::xmx::dpasw<8, 8, float>(u[2][0], bu0, a2);
    };

    auto adv3 = [](int off) SYCL_ESIMD_FUNCTION -> int {
        return (off == 2 * kS2StageBytes) ? 0 : (off + kS2StageBytes);
    };

    esimd_simd<bf16, 128> a01, a23, bg0, bg1, bu0, bu1;
    if (nk == 1) {
        load_a0();
        load_w0();
        load_w1();
        store_half_raw(0, a0_0, a0_1, a0_2, a0_3, 0, w0_lo32, w0_hi32);
        store_half_raw(kS2StageBytes, a0_0, a0_1, a0_2, a0_3, 16, w1_lo32, w1_hi32);
        bf16_slm_fence_group();
        bf16_sbar_signal();
        bf16_sbar_wait();
        slm_load_stage(0, a01, a23, bg0, bg1, bu0, bu1);
        run_dpasw(a01, a23, bg0, bg1, bu0, bu1);
        slm_load_stage(kS2StageBytes, a01, a23, bg0, bg1, bu0, bu1);
        run_dpasw(a01, a23, bg0, bg1, bu0, bu1);
    } else {
        load_a0();
        load_w0();
        load_w1();
        store_half_raw(0, a0_0, a0_1, a0_2, a0_3, 0, w0_lo32, w0_hi32);
        store_half_raw(kS2StageBytes, a0_0, a0_1, a0_2, a0_3, 16, w1_lo32, w1_hi32);
        bf16_slm_fence_group();
        bf16_sbar_signal();
        load_a1();
        load_w0();
        load_w1();
        bf16_sbar_wait();

        int r_off = 0;
        int w_off = 2 * kS2StageBytes;

        int kt = 0;
        for (; kt + 1 < nk - 2; kt += 2) {
            slm_load_stage(r_off, a01, a23, bg0, bg1, bu0, bu1);
            store_half_raw(w_off, a1_0, a1_1, a1_2, a1_3, 0, w0_lo32, w0_hi32);
            bf16_slm_fence_group();
            bf16_sbar_signal();
            load_a0();
            load_w0();
            run_dpasw(a01, a23, bg0, bg1, bu0, bu1);
            bf16_sbar_wait();
            r_off = adv3(r_off);
            w_off = adv3(w_off);

            slm_load_stage(r_off, a01, a23, bg0, bg1, bu0, bu1);
            store_half_raw(w_off, a1_0, a1_1, a1_2, a1_3, 16, w1_lo32, w1_hi32);
            bf16_slm_fence_group();
            bf16_sbar_signal();
            load_w1();
            run_dpasw(a01, a23, bg0, bg1, bu0, bu1);
            bf16_sbar_wait();
            r_off = adv3(r_off);
            w_off = adv3(w_off);

            slm_load_stage(r_off, a01, a23, bg0, bg1, bu0, bu1);
            store_half_raw(w_off, a0_0, a0_1, a0_2, a0_3, 0, w0_lo32, w0_hi32);
            bf16_slm_fence_group();
            bf16_sbar_signal();
            load_a1();
            load_w0();
            run_dpasw(a01, a23, bg0, bg1, bu0, bu1);
            bf16_sbar_wait();
            r_off = adv3(r_off);
            w_off = adv3(w_off);

            slm_load_stage(r_off, a01, a23, bg0, bg1, bu0, bu1);
            store_half_raw(w_off, a0_0, a0_1, a0_2, a0_3, 16, w1_lo32, w1_hi32);
            bf16_slm_fence_group();
            bf16_sbar_signal();
            load_w1();
            run_dpasw(a01, a23, bg0, bg1, bu0, bu1);
            bf16_sbar_wait();
            r_off = adv3(r_off);
            w_off = adv3(w_off);
        }
        if (kt < nk - 2) {
            slm_load_stage(r_off, a01, a23, bg0, bg1, bu0, bu1);
            store_half_raw(w_off, a1_0, a1_1, a1_2, a1_3, 0, w0_lo32, w0_hi32);
            bf16_slm_fence_group();
            bf16_sbar_signal();
            load_a0();
            load_w0();
            run_dpasw(a01, a23, bg0, bg1, bu0, bu1);
            bf16_sbar_wait();
            r_off = adv3(r_off);
            w_off = adv3(w_off);

            slm_load_stage(r_off, a01, a23, bg0, bg1, bu0, bu1);
            store_half_raw(w_off, a1_0, a1_1, a1_2, a1_3, 16, w1_lo32, w1_hi32);
            bf16_slm_fence_group();
            bf16_sbar_signal();
            load_w1();
            run_dpasw(a01, a23, bg0, bg1, bu0, bu1);
            bf16_sbar_wait();
            r_off = adv3(r_off);
            w_off = adv3(w_off);
        }

        if (((nk - 1) & 1) == 1) {
            slm_load_stage(r_off, a01, a23, bg0, bg1, bu0, bu1);
            store_half_raw(w_off, a1_0, a1_1, a1_2, a1_3, 0, w0_lo32, w0_hi32);
            bf16_slm_fence_group();
            bf16_sbar_signal();
            run_dpasw(a01, a23, bg0, bg1, bu0, bu1);
            bf16_sbar_wait();
            r_off = adv3(r_off);
            w_off = adv3(w_off);

            slm_load_stage(r_off, a01, a23, bg0, bg1, bu0, bu1);
            store_half_raw(w_off, a1_0, a1_1, a1_2, a1_3, 16, w1_lo32, w1_hi32);
            bf16_slm_fence_group();
            bf16_sbar_signal();
            run_dpasw(a01, a23, bg0, bg1, bu0, bu1);
            bf16_sbar_wait();
            r_off = adv3(r_off);
        } else {
            slm_load_stage(r_off, a01, a23, bg0, bg1, bu0, bu1);
            store_half_raw(w_off, a0_0, a0_1, a0_2, a0_3, 0, w0_lo32, w0_hi32);
            bf16_slm_fence_group();
            bf16_sbar_signal();
            run_dpasw(a01, a23, bg0, bg1, bu0, bu1);
            bf16_sbar_wait();
            r_off = adv3(r_off);
            w_off = adv3(w_off);

            slm_load_stage(r_off, a01, a23, bg0, bg1, bu0, bu1);
            store_half_raw(w_off, a0_0, a0_1, a0_2, a0_3, 16, w1_lo32, w1_hi32);
            bf16_slm_fence_group();
            bf16_sbar_signal();
            run_dpasw(a01, a23, bg0, bg1, bu0, bu1);
            bf16_sbar_wait();
            r_off = adv3(r_off);
        }

        slm_load_stage(r_off, a01, a23, bg0, bg1, bu0, bu1);
        run_dpasw(a01, a23, bg0, bg1, bu0, bu1);
        r_off = adv3(r_off);

        slm_load_stage(r_off, a01, a23, bg0, bg1, bu0, bu1);
        run_dpasw(a01, a23, bg0, bg1, bu0, bu1);
    }

    const int m_base = bm * kS2BM + tid_m * 32;
    const int n_base = bn * kSBN + tid_n * 16;
    esimd_simd<float, 16> bg_v(0.0f), bu_v(0.0f);
    if constexpr (HasBias) {
        bg_v = esimd::convert<float>(esimd::block_load<bf16, 16>(b_gate + n_base, esimd::overaligned<32>));
        bu_v = esimd::convert<float>(esimd::block_load<bf16, 16>(b_up + n_base, esimd::overaligned<32>));
    }

    constexpr esimd::properties props_st32{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::write_back>,
        esimd::cache_hint_L2<esimd::cache_hint::write_back>};

#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            esimd_simd<float, 16> gv, uv;
            gv.template select<8, 1>(0) = g[h][0].template select<8, 1>(m * 8);
            gv.template select<8, 1>(8) = g[h][1].template select<8, 1>(m * 8);
            uv.template select<8, 1>(0) = u[h][0].template select<8, 1>(m * 8);
            uv.template select<8, 1>(8) = u[h][1].template select<8, 1>(m * 8);
            if constexpr (HasBias) {
                gv += bg_v;
                uv += bu_v;
            }
            esimd_simd<bf16, 16> out16 = esimd::convert<bf16>((gv / (1.0f + esimd::exp(-gv))) * uv);
            const size_t c_off = static_cast<size_t>(m_base + h * 8 + m) * N + n_base;
            esimd::block_store<bf16, 16>(Out + c_off, out16, props_st32);
        }
    }
}

struct SwiGLUGemmFastNoBias {
    const bf16* A;
    const bf16* W_gate;
    const bf16* W_up;
    bf16* Out;
    int N;
    int K;
    int stride_b;
    int grid_n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        swiglu_gemm_128x128_wg64_body<false>(it, A, W_gate, W_up, Out, nullptr, nullptr, N, K, stride_b, grid_n);
    }
};

struct SwiGLUGemmFastBias {
    const bf16* A;
    const bf16* W_gate;
    const bf16* W_up;
    bf16* Out;
    const bf16* b_gate;
    const bf16* b_up;
    int N;
    int K;
    int stride_b;
    int grid_n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        swiglu_gemm_128x128_wg64_body<true>(it, A, W_gate, W_up, Out, b_gate, b_up, N, K, stride_b, grid_n);
    }
};

struct SwiGLUGemm256x128NoBias {
    const bf16* A;
    const bf16* W_gate;
    const bf16* W_up;
    bf16* Out;
    int N;
    int K;
    int stride_b;
    int grid_n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        swiglu_gemm_256x128_wg64_body<false>(it, A, W_gate, W_up, Out, nullptr, nullptr, N, K, stride_b, grid_n);
    }
};

struct SwiGLUGemm256x128Bias {
    const bf16* A;
    const bf16* W_gate;
    const bf16* W_up;
    bf16* Out;
    const bf16* b_gate;
    const bf16* b_up;
    int N;
    int K;
    int stride_b;
    int grid_n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        swiglu_gemm_256x128_wg64_body<true>(it, A, W_gate, W_up, Out, b_gate, b_up, N, K, stride_b, grid_n);
    }
};

// Boundary-guarded ESIMD XMX dpasw<8,8> Dual-Tile SwiGLU Tail Kernel (arbitrary M, N, K):
// BM=64, BN=64, BK=32, WG=32 (8x4), SLM = 2*(4096 + 4096 + 4096) = 24,576 B.
constexpr int kSTBM = 64;
constexpr int kSTBN = 64;
constexpr int kSTWG = 32;
constexpr int kSTAStepBytes = kSTBM * kDpasK * 2; // 2048
constexpr int kSTABufBytes = kTAKsteps * kSTAStepBytes; // 4096
constexpr int kSTBNtiles = kSTBN / kDpasN; // 8
constexpr int kSTBBufBytes = kTAKsteps * kSTBNtiles * kBOpBytes; // 4096
constexpr int kSTStageBytes = kSTABufBytes + 2 * kSTBBufBytes;   // 12288
constexpr int kSTSlmBytes = 2 * kSTStageBytes;                   // 24576

struct SwiGLUGemmTailKernel {
    const bf16* A;
    const bf16* W_gate;
    const bf16* W_up;
    bf16* Out;
    const bf16* b_gate;
    const bf16* b_up;
    int M;
    int N;
    int K;
    int stride_b;
    int has_bias;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSTSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int grid_n = (N + kSTBN - 1) / kSTBN;
        const int bm = gid / grid_n;
        const int bn = gid % grid_n;
        const int tid_m = tid / 4;
        const int tid_n = tid % 4;
        const int m_base = bm * kSTBM;
        const int n_base = bn * kSTBN;
        const int nk = (K + kTBK - 1) / kTBK;

        const int b_i = tid >> 1;
        const int b_half = tid & 1;
        const int b_kstep = b_i >> 3;
        const int b_i_in = b_i & 7;
        const int b_tile_base = (b_kstep * kSTBNtiles + b_half * 4) * kBOpBytes + b_i_in * 32;
        const int a_load_off = tid_m * 256 + (tid & 1) * 128;

        esimd_simd<float, 64> g0(0.0f), g1(0.0f), u0(0.0f), u1(0.0f);

        auto load_b_pair = [&](const bf16* W, int bk0, int bk1, int c_start,
                               int valid_c, bool full_c) SYCL_ESIMD_FUNCTION {
            esimd_simd<uint16_t, 32> lo(0), hi(0);
            if (bk0 < K && valid_c > 0) {
                if (full_c) {
                    lo = esimd::block_load<uint16_t, 32>(
                        reinterpret_cast<const uint16_t*>(W) + static_cast<size_t>(bk0) * stride_b + c_start);
                } else {
                    for (int cc = 0; cc < valid_c; ++cc)
                        lo[cc] = reinterpret_cast<const uint16_t*>(W)[static_cast<size_t>(bk0) * stride_b + c_start + cc];
                }
            }
            if (bk1 < K && valid_c > 0) {
                if (full_c) {
                    hi = esimd::block_load<uint16_t, 32>(
                        reinterpret_cast<const uint16_t*>(W) + static_cast<size_t>(bk1) * stride_b + c_start);
                } else {
                    for (int cc = 0; cc < valid_c; ++cc)
                        hi[cc] = reinterpret_cast<const uint16_t*>(W)[static_cast<size_t>(bk1) * stride_b + c_start + cc];
                }
            }
            return esimd::convert<uint32_t>(lo) | (esimd::convert<uint32_t>(hi) << 16);
        };

        const bool a_aligned16 = ((K & 7) == 0);
        const bool b_aligned16 = ((stride_b & 7) == 0) && ((N & 7) == 0);

        for (int kt = 0; kt < nk; ++kt) {
            const int cur = kt & 1;
            const int a_base = cur * kSTStageBytes;
            const int bg_base = a_base + kSTABufBytes;
            const int bu_base = bg_base + kSTBBufBytes;
            const int k0 = kt * kTBK;
            const bool full_k = (k0 + kTBK <= K);
            const int valid_k = full_k ? kTBK : (K - k0);

            esimd_simd<uint16_t, 32> a_r0(0), a_r1(0);
            const int r0 = m_base + tid * 2;
            const int r1 = r0 + 1;
            if (r0 < M) {
                if (full_k && a_aligned16) a_r0 = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(r0) * K + k0);
                else for (int kk = 0; kk < valid_k; ++kk) a_r0[kk] = reinterpret_cast<const uint16_t*>(A)[static_cast<size_t>(r0) * K + k0 + kk];
            }
            if (r1 < M) {
                if (full_k && a_aligned16) a_r1 = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(r1) * K + k0);
                else for (int kk = 0; kk < valid_k; ++kk) a_r1[kk] = reinterpret_cast<const uint16_t*>(A)[static_cast<size_t>(r1) * K + k0 + kk];
            }
            esimd_simd<uint16_t, 32> ak0, ak1;
            ak0.template select<16, 1>(0) = a_r0.template select<16, 1>(0);
            ak0.template select<16, 1>(16) = a_r1.template select<16, 1>(0);
            ak1.template select<16, 1>(0) = a_r0.template select<16, 1>(16);
            ak1.template select<16, 1>(16) = a_r1.template select<16, 1>(16);
            esimd::slm_block_store<uint16_t, 32>(a_base + tid * 64, ak0);
            esimd::slm_block_store<uint16_t, 32>(a_base + kSTAStepBytes + tid * 64, ak1);

            const int bk0 = k0 + 2 * b_i;
            const int bk1 = bk0 + 1;
            const int c_start = n_base + b_half * 32;
            const bool full_c = (c_start + 32 <= N) && b_aligned16;
            const int valid_c = (c_start + 32 <= N) ? 32 : (c_start < N ? (N - c_start) : 0);

            esimd_simd<uint32_t, 32> bg_reg = load_b_pair(W_gate, bk0, bk1, c_start, valid_c, full_c);
            esimd_simd<uint32_t, 32> bu_reg = load_b_pair(W_up, bk0, bk1, c_start, valid_c, full_c);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                esimd::slm_block_store<uint32_t, 8>(bg_base + b_tile_base + t * kBOpBytes,
                                                    bg_reg.template select<8, 1>(t * 8).read());
                esimd::slm_block_store<uint32_t, 8>(bu_base + b_tile_base + t * kBOpBytes,
                                                    bu_reg.template select<8, 1>(t * 8).read());
            }

            esimd::barrier();

#pragma unroll
            for (int kstep = 0; kstep < kTAKsteps; ++kstep) {
                esimd_simd<bf16, 64> a_half =
                    esimd::slm_block_load<bf16, 64>(a_base + kstep * kSTAStepBytes + a_load_off);
                const int t0 = (kstep * kSTBNtiles + tid_n * 2 + 0) * kBOpBytes;
                const int t1 = (kstep * kSTBNtiles + tid_n * 2 + 1) * kBOpBytes;
                esimd_simd<bf16, 128> bg0 = esimd::slm_block_load<bf16, 128>(bg_base + t0);
                esimd_simd<bf16, 128> bg1 = esimd::slm_block_load<bf16, 128>(bg_base + t1);
                esimd_simd<bf16, 128> bu0 = esimd::slm_block_load<bf16, 128>(bu_base + t0);
                esimd_simd<bf16, 128> bu1 = esimd::slm_block_load<bf16, 128>(bu_base + t1);
                g0 = esimd::xmx::dpasw<8, 8, float>(g0, bg0, a_half);
                g1 = esimd::xmx::dpasw<8, 8, float>(g1, bg1, a_half);
                u0 = esimd::xmx::dpasw<8, 8, float>(u0, bu0, a_half);
                u1 = esimd::xmx::dpasw<8, 8, float>(u1, bu1, a_half);
            }
        }

        const int row0 = m_base + tid_m * 8;
        const int col0 = n_base + tid_n * 16;
        const bool full_c16 = (col0 + 16 <= N) && b_aligned16;
        esimd_simd<float, 16> bg_v(0.0f), bu_v(0.0f);
        if (has_bias) {
            if (full_c16) {
                bg_v = esimd::convert<float>(esimd::block_load<bf16, 16>(b_gate + col0));
                bu_v = esimd::convert<float>(esimd::block_load<bf16, 16>(b_up + col0));
            } else {
                for (int c = 0; c < 16; ++c) {
                    if (col0 + c < N) {
                        bg_v[c] = static_cast<float>(b_gate[col0 + c]);
                        bu_v[c] = static_cast<float>(b_up[col0 + c]);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = row0 + m;
            if (r < M) {
                esimd_simd<float, 16> gv, uv;
                gv.template select<8, 1>(0) = g0.template select<8, 1>(m * 8);
                gv.template select<8, 1>(8) = g1.template select<8, 1>(m * 8);
                uv.template select<8, 1>(0) = u0.template select<8, 1>(m * 8);
                uv.template select<8, 1>(8) = u1.template select<8, 1>(m * 8);
                if (has_bias) {
                    gv += bg_v;
                    uv += bu_v;
                }
                esimd_simd<bf16, 16> out16 = esimd::convert<bf16>((gv / (1.0f + esimd::exp(-gv))) * uv);
                const size_t c_off = static_cast<size_t>(r) * N + col0;
                if (full_c16) {
                    esimd::block_store<bf16, 16>(Out + c_off, out16);
                } else {
                    for (int c = 0; c < 16; ++c) {
                        if (col0 + c < N) Out[c_off + c] = out16[c];
                    }
                }
            }
        }
    }
};

// --- 4-Buffer (cab4) 40 KB SLM Dual-Resident Btile192 BF16 GEMM (BM=128, BN=192, BK=16, WG=32) ---
// Geometry: BM=128, BN=192, BK=16, WG=32 (4x8), TM=32, TN=24, GRF=256, dpasw<8,8>
// Key breakthroughs (modeled directly on oneDNN cab4 L601-608):
//   - 4-stage circular SLM ring (4 x 10 KB = 40 KB <= 48 KB -> 2 WGs/Xe-core = 64/64 HW threads!):
//     While computing SLM[s], SLM[s+1] barrier is in-flight, SLM[s+2] stores settle behind 12 dpasw,
//     and SLM[s+3] receives new stores after sbar_wait -> 0-cycle fence & 0-cycle sync.bar!
//   - Uninterrupted 12 dpasw per BK=16 (no split head-3 + sbar_signal + tail-9 fragmentation)!
//   - Balanced per-step I/O: ONLY 1 x 128B A ugm + 2 B ugm (128B+64B) + 3 SLM stores per BK=16, ZERO B movs!
constexpr int kPBM = 128;
constexpr int kPBN = 192;
constexpr int kPBK16 = 16;
constexpr int kPWG = 32; // 4 (M) x 8 (N) -> 2 WGs/Xe-core = 64/64 HW threads!
constexpr int kPAStepBytes = kPBM * kPBK16 * 2;        // 4096 (4 KB A per BK=16)
constexpr int kPBStepBytes = 24 * kBOpBytes;           // 6144 (6 KB B per BK=16)
constexpr int kPStageBytes = kPAStepBytes + kPBStepBytes; // 10240 (10 KB/buffer)
constexpr int kPSlmBytes = 4 * kPStageBytes;           // 40960 (40 KB cab4 -> 2 WGs/Xe-core!)

inline int choose_swizzle_btile192_grf256(int grid_m, int grid_n) noexcept {
    // Single-wave grids (<= 64 WGs): linear N-first; multi-wave: 2D 8x8 N-inner blocks!
    if (grid_m * grid_n <= 64 || grid_n < 8) return 1;
    if ((grid_m % 8 == 0) && grid_n >= 8) return 8;
    if ((grid_m % 4 == 0) && grid_n >= 8) return 4;
    if (grid_m % 2 == 0) return 2;
    return 1;
}

template <EpilogueKind Epi>
SYCL_ESIMD_FUNCTION inline void bf16_btile192_grf256_body(
    sycl::nd_item<1> it,
    const bf16* A, const void* B_raw, bf16* C,
    const bf16* bias, const bf16* residual,
    int N, int K, int grid_n, int swizzle) {
    esimd::slm_init<kPSlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id()); // 0..31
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
        if ((band & 1) != 0) {
            blk_col = n_blks - 1 - blk_col;
        }
        bm = band * swizzle + (in_blk / blk_n);
        bn = blk_col * blk_n + (in_blk % blk_n);
    }

    const int tid_m = tid >> 3;    // 0..3 (32 rows each)
    const int tid_n = tid & 7;     // 0..7 (24 cols each)
    const int lane_half = tid & 1; // 0..1
    const int nk16 = K / kPBK16;   // Guaranteed multiple of 4 (K % 64 == 0)
    const int nk32 = K / 32;

    const int a_slm_store_off = (tid_m * 2 + lane_half) * 512 + ((tid & 7) >> 1) * 128;
    const int a_read_off = (tid_m * 2 + lane_half) * 512;

    // Btile192 contiguous 6,144 B per BK=16: 32 threads x (128B + 64B) -> ZERO packing movs!
    const int b_slm_st0 = kPAStepBytes + tid * 128;
    const int b_slm_st1 = kPAStepBytes + 4096 + tid * 64;
    const int b_read_off = kPAStepBytes + tid_n * 3 * kBOpBytes;

    const size_t k_stride = static_cast<size_t>(K);
    const uint16_t* ap_base =
        reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(bm * kPBM + tid * 4) * k_stride;
    const uint16_t* ap0 = ap_base;
    const uint16_t* ap1 = ap_base + k_stride;
    const uint16_t* ap2 = ap_base + 2 * k_stride;
    const uint16_t* ap3 = ap_base + 3 * k_stride;

    // Btile192 layout: [bn][kt32][kstep=0..1][ntile=0..23][128 bf16] -> +3072 uint16 per BK=16!
    const uint16_t* bp_base =
        static_cast<const uint16_t*>(B_raw) + static_cast<size_t>(bn * nk32) * 6144;
    const uint16_t* bp0 = bp_base + tid * 64;
    const uint16_t* bp1 = bp_base + 2048 + tid * 32;

    constexpr esimd::properties props64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props128{
        esimd::alignment<128>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    // Double-buffered A (BK=64: 32 GRFs) + Double-buffered B (BK=16: 12 GRFs) + acc (96) + ops (40) = 180/256 GRFs!
    esimd_simd<uint16_t, 64> a0_0, a0_1, a0_2, a0_3;
    esimd_simd<uint16_t, 64> a1_0, a1_1, a1_2, a1_3;
    esimd_simd<uint16_t, 64> b0_128, b1_128;
    esimd_simd<uint16_t, 32> b0_64, b1_64;

    auto load_a0_r0 = [&]() SYCL_ESIMD_FUNCTION { a0_0 = esimd::block_load<uint16_t, 64>(ap0, props128); ap0 += 64; };
    auto load_a0_r1 = [&]() SYCL_ESIMD_FUNCTION { a0_1 = esimd::block_load<uint16_t, 64>(ap1, props128); ap1 += 64; };
    auto load_a0_r2 = [&]() SYCL_ESIMD_FUNCTION { a0_2 = esimd::block_load<uint16_t, 64>(ap2, props128); ap2 += 64; };
    auto load_a0_r3 = [&]() SYCL_ESIMD_FUNCTION { a0_3 = esimd::block_load<uint16_t, 64>(ap3, props128); ap3 += 64; };
    auto load_a1_r0 = [&]() SYCL_ESIMD_FUNCTION { a1_0 = esimd::block_load<uint16_t, 64>(ap0, props128); ap0 += 64; };
    auto load_a1_r1 = [&]() SYCL_ESIMD_FUNCTION { a1_1 = esimd::block_load<uint16_t, 64>(ap1, props128); ap1 += 64; };
    auto load_a1_r2 = [&]() SYCL_ESIMD_FUNCTION { a1_2 = esimd::block_load<uint16_t, 64>(ap2, props128); ap2 += 64; };
    auto load_a1_r3 = [&]() SYCL_ESIMD_FUNCTION { a1_3 = esimd::block_load<uint16_t, 64>(ap3, props128); ap3 += 64; };

    auto load_b0 = [&]() SYCL_ESIMD_FUNCTION {
        b0_128 = esimd::block_load<uint16_t, 64>(bp0, props128); bp0 += 3072;
        b0_64  = esimd::block_load<uint16_t, 32>(bp1, props64);  bp1 += 3072;
    };
    auto load_b1 = [&]() SYCL_ESIMD_FUNCTION {
        b1_128 = esimd::block_load<uint16_t, 64>(bp0, props128); bp0 += 3072;
        b1_64  = esimd::block_load<uint16_t, 32>(bp1, props64);  bp1 += 3072;
    };

    // Reverse pack_a avoids IGC redundant 64-elem copy; ONLY 3 SLM stores per BK=16, ZERO B packing movs!
    auto store_buf = [&](int buf, int k_off,
                         esimd_simd<uint16_t, 64>& r0,
                         esimd_simd<uint16_t, 64>& r1,
                         esimd_simd<uint16_t, 64>& r2,
                         esimd_simd<uint16_t, 64>& r3,
                         esimd_simd<uint16_t, 64>& bs128,
                         esimd_simd<uint16_t, 32>& bs64) SYCL_ESIMD_FUNCTION {
        const int base = buf * kPStageBytes;
        esimd_simd<uint16_t, 64> ak;
        ak.template select<16, 1>(48) = r3.template select<16, 1>(k_off);
        ak.template select<16, 1>(32) = r2.template select<16, 1>(k_off);
        ak.template select<16, 1>(16) = r1.template select<16, 1>(k_off);
        ak.template select<16, 1>(0)  = r0.template select<16, 1>(k_off);
        esimd::slm_block_store<uint16_t, 64>(base + a_slm_store_off, ak);
        esimd::slm_block_store<uint16_t, 64>(base + b_slm_st0, bs128);
        esimd::slm_block_store<uint16_t, 32>(base + b_slm_st1, bs64);
    };

    esimd_simd<float, 64> acc[4][3];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int i = 0; i < 3; ++i) acc[h][i] = 0.0f;

    auto compute_buf = [&](int r_buf) SYCL_ESIMD_FUNCTION {
        const int a_off = r_buf * kPStageBytes + a_read_off;
        const int b_off = r_buf * kPStageBytes + b_read_off;
        esimd_simd<bf16, 128> b0  = esimd::slm_block_load<bf16, 128>(b_off + 0 * kBOpBytes);
        esimd_simd<bf16, 128> b1  = esimd::slm_block_load<bf16, 128>(b_off + 1 * kBOpBytes);
        esimd_simd<bf16, 128> b2  = esimd::slm_block_load<bf16, 128>(b_off + 2 * kBOpBytes);
        esimd_simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(a_off);
        esimd_simd<bf16, 128> a23 = esimd::slm_block_load<bf16, 128>(a_off + 256);

        esimd_simd<bf16, 64> a0 = a01.template select<64, 1>(0);
        esimd_simd<bf16, 64> a1 = a01.template select<64, 1>(64);
        esimd_simd<bf16, 64> a2 = a23.template select<64, 1>(0);
        esimd_simd<bf16, 64> a3 = a23.template select<64, 1>(64);

        // Mathematical 0-dummy 3x4 schedule (1 single-inst node per B + 1 size-3 group per B):
        //   All 6 nodes depend on a23 (loaded last) -> 1 unified sync.allwr, dummy=1 across whole 8-step loop!
        acc[3][0] = esimd::xmx::dpasw<8, 8, float>(acc[3][0], b0, a3);
        acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
        acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
        acc[2][1] = esimd::xmx::dpasw<8, 8, float>(acc[2][1], b1, a2);

        acc[3][2] = esimd::xmx::dpasw<8, 8, float>(acc[3][2], b2, a3);
        acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
        acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
        acc[2][0] = esimd::xmx::dpasw<8, 8, float>(acc[2][0], b0, a2);

        acc[3][1] = esimd::xmx::dpasw<8, 8, float>(acc[3][1], b1, a3);
        acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], b2, a0);
        acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], b2, a1);
        acc[2][2] = esimd::xmx::dpasw<8, 8, float>(acc[2][2], b2, a2);
    };

    // Exact oneDNN cab4 step:
    //   compute 12 0-dummy dpasw -> sbar_wait -> fence -> sbar_signal -> store_buf -> load_b + load_a1
    auto step_cab4 = [&](int r_buf, int w_buf, int k_off,
                         esimd_simd<uint16_t, 64>& r0,
                         esimd_simd<uint16_t, 64>& r1,
                         esimd_simd<uint16_t, 64>& r2,
                         esimd_simd<uint16_t, 64>& r3,
                         esimd_simd<uint16_t, 64>& bs128,
                         esimd_simd<uint16_t, 32>& bs64,
                         auto&& do_load_b, auto&& do_load_a1) SYCL_ESIMD_FUNCTION {
        compute_buf(r_buf);
        bf16_sbar_wait();
        bf16_slm_fence_group();
        bf16_sbar_signal();
        store_buf(w_buf, k_off, r0, r1, r2, r3, bs128, bs64);
        do_load_b();
        do_load_a1();
    };

    auto noop = []() SYCL_ESIMD_FUNCTION {};

    // Prologue (nk16 >= 4, multiple of 4):
    load_a0_r0(); load_a0_r1(); load_a0_r2(); load_a0_r3();
    load_b0(); // B(0)
    store_buf(0, 0, a0_0, a0_1, a0_2, a0_3, b0_128, b0_64);
    load_b1(); // B(1)
    bf16_slm_fence_group();
    bf16_sbar_signal(); // signal for SLM[0]
    store_buf(1, 16, a0_0, a0_1, a0_2, a0_3, b1_128, b1_64);
    load_b0(); // B(2)
    bf16_sbar_wait();   // SLM[0] visible!
    bf16_slm_fence_group();
    bf16_sbar_signal(); // signal for SLM[1]
    store_buf(2, 32, a0_0, a0_1, a0_2, a0_3, b0_128, b0_64);
    load_b1(); // B(3)
    if (nk16 > 4) {
        load_b0(); // B(4)
        load_a1_r0(); load_a1_r1(); load_a1_r2(); load_a1_r3(); // A(4..7)
    }

    // Main unrolled 8-step (BK=128) loop:
    int kt = 0;
    for (; kt + 12 < nk16; kt += 8) {
        step_cab4(0, 3, 48, a0_0, a0_1, a0_2, a0_3, b1_128, b1_64, load_b1, load_a0_r0);
        step_cab4(1, 0,  0, a1_0, a1_1, a1_2, a1_3, b0_128, b0_64, load_b0, load_a0_r1);
        step_cab4(2, 1, 16, a1_0, a1_1, a1_2, a1_3, b1_128, b1_64, load_b1, load_a0_r2);
        step_cab4(3, 2, 32, a1_0, a1_1, a1_2, a1_3, b0_128, b0_64, load_b0, load_a0_r3);

        step_cab4(0, 3, 48, a1_0, a1_1, a1_2, a1_3, b1_128, b1_64, load_b1, load_a1_r0);
        step_cab4(1, 0,  0, a0_0, a0_1, a0_2, a0_3, b0_128, b0_64, load_b0, load_a1_r1);
        step_cab4(2, 1, 16, a0_0, a0_1, a0_2, a0_3, b1_128, b1_64, load_b1, load_a1_r2);
        step_cab4(3, 2, 32, a0_0, a0_1, a0_2, a0_3, b0_128, b0_64, load_b0, load_a1_r3);
    }

    // Drain remaining rem = nk16 - kt (guaranteed 4, 8, or 12!)
    auto drain_last3 = [&]() SYCL_ESIMD_FUNCTION {
        compute_buf(1);
        bf16_sbar_wait();       // SLM[2] visible!
        bf16_slm_fence_group(); // SLM[3] fenced!
        bf16_sbar_signal();     // signal for SLM[3]
        compute_buf(2);
        bf16_sbar_wait();       // SLM[3] visible!
        compute_buf(3);
    };

    const int rem = nk16 - kt;
    if (rem == 12) {
        step_cab4(0, 3, 48, a0_0, a0_1, a0_2, a0_3, b1_128, b1_64, load_b1, load_a0_r0);
        step_cab4(1, 0,  0, a1_0, a1_1, a1_2, a1_3, b0_128, b0_64, load_b0, load_a0_r1);
        step_cab4(2, 1, 16, a1_0, a1_1, a1_2, a1_3, b1_128, b1_64, load_b1, load_a0_r2);
        step_cab4(3, 2, 32, a1_0, a1_1, a1_2, a1_3, b0_128, b0_64, load_b0, load_a0_r3);

        step_cab4(0, 3, 48, a1_0, a1_1, a1_2, a1_3, b1_128, b1_64, load_b1, noop);
        step_cab4(1, 0,  0, a0_0, a0_1, a0_2, a0_3, b0_128, b0_64, load_b0, noop);
        step_cab4(2, 1, 16, a0_0, a0_1, a0_2, a0_3, b1_128, b1_64, load_b1, noop);
        step_cab4(3, 2, 32, a0_0, a0_1, a0_2, a0_3, b0_128, b0_64, noop,    noop);

        step_cab4(0, 3, 48, a0_0, a0_1, a0_2, a0_3, b1_128, b1_64, noop,    noop);
        drain_last3();
    } else if (rem == 8) {
        step_cab4(0, 3, 48, a0_0, a0_1, a0_2, a0_3, b1_128, b1_64, load_b1, noop);
        step_cab4(1, 0,  0, a1_0, a1_1, a1_2, a1_3, b0_128, b0_64, load_b0, noop);
        step_cab4(2, 1, 16, a1_0, a1_1, a1_2, a1_3, b1_128, b1_64, load_b1, noop);
        step_cab4(3, 2, 32, a1_0, a1_1, a1_2, a1_3, b0_128, b0_64, noop,    noop);

        step_cab4(0, 3, 48, a1_0, a1_1, a1_2, a1_3, b1_128, b1_64, noop,    noop);
        drain_last3();
    } else {
        step_cab4(0, 3, 48, a0_0, a0_1, a0_2, a0_3, b1_128, b1_64, noop,    noop);
        drain_last3();
    }

    const int m_base = bm * kPBM + tid_m * 32;
    const int col0 = bn * kPBN + tid_n * 24;
    esimd_simd<float, 16> bias16(0.0f);
    esimd_simd<float, 8> bias8(0.0f);
    if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU ||
                  Epi == EpilogueKind::BiasResidualAdd) {
        bias16 = esimd::convert<float>(esimd::block_load<bf16, 16>(bias + col0));
        bias8 = esimd::convert<float>(esimd::block_load<bf16, 8>(bias + col0 + 16));
    }
    constexpr esimd::properties props_st16{
        esimd::alignment<16>,
        esimd::cache_hint_L1<esimd::cache_hint::write_back>,
        esimd::cache_hint_L2<esimd::cache_hint::write_back>};
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            esimd_simd<float, 16> row16;
            row16.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
            row16.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
            esimd_simd<float, 8> row8 = acc[h][2].template select<8, 1>(m * 8);
            if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU ||
                          Epi == EpilogueKind::BiasResidualAdd) {
                row16 += bias16;
                row8 += bias8;
            }
            if constexpr (Epi == EpilogueKind::SiLU || Epi == EpilogueKind::BiasSiLU) {
                row16 = row16 / (1.0f + esimd::exp(-row16));
                row8 = row8 / (1.0f + esimd::exp(-row8));
            }
            const size_t c_off = static_cast<size_t>(m_base + h * 8 + m) * N + col0;
            if constexpr (Epi == EpilogueKind::ResidualAdd ||
                          Epi == EpilogueKind::BiasResidualAdd) {
                row16 += esimd::convert<float>(esimd::block_load<bf16, 16>(residual + c_off));
                row8 += esimd::convert<float>(esimd::block_load<bf16, 8>(residual + c_off + 16));
            }
            esimd::block_store<bf16, 16>(C + c_off, esimd::convert<bf16>(row16), props_st16);
            esimd::block_store<bf16, 8>(C + c_off + 16, esimd::convert<bf16>(row8), props_st16);
        }
    }
}

template <EpilogueKind Epi>
struct Bf16Btile192Grf256NoExtra {
    const bf16* A; const void* B; bf16* C;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_btile192_grf256_body<Epi>(it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle);
    }
};

template <EpilogueKind Epi>
struct Bf16Btile192Grf256Bias {
    const bf16* A; const void* B; bf16* C; const bf16* bias;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_btile192_grf256_body<Epi>(it, A, B, C, bias, nullptr, N, K, grid_n, swizzle);
    }
};

struct Bf16Btile192Grf256Res {
    const bf16* A; const void* B; bf16* C; const bf16* residual;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_btile192_grf256_body<EpilogueKind::ResidualAdd>(it, A, B, C, nullptr, residual, N, K, grid_n, swizzle);
    }
};

struct Bf16Btile192Grf256BiasRes {
    const bf16* A; const void* B; bf16* C; const bf16* bias; const bf16* residual;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_btile192_grf256_body<EpilogueKind::BiasResidualAdd>(it, A, B, C, bias, residual, N, K, grid_n, swizzle);
    }
};

template <EpilogueKind Epi>
void launch_btile192_grf256_eager(Context& ctx, const TensorView& A, const TensorView& B,
                                  const TensorView& C, const TensorView* bias,
                                  const TensorView* residual) {
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(B.shape[1]);
    const int grid_m = M / kPBM;
    const int grid_n = N / kPBN;
    const int swz = choose_swizzle_btile192_grf256(grid_m, grid_n);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kPWG),
                                 sycl::range<1>(kPWG));
    if constexpr (Epi == EpilogueKind::None || Epi == EpilogueKind::SiLU) {
        ctx.sycl_queue().parallel_for(
            ndr, Bf16Btile192Grf256NoExtra<Epi>{A.ptr<bf16>(), B.data, C.ptr<bf16>(), N, K, grid_n, swz});
    } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
        ctx.sycl_queue().parallel_for(
            ndr, Bf16Btile192Grf256Bias<Epi>{A.ptr<bf16>(), B.data, C.ptr<bf16>(), bias->ptr<bf16>(), N, K, grid_n, swz});
    } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
        ctx.sycl_queue().parallel_for(
            ndr, Bf16Btile192Grf256Res{A.ptr<bf16>(), B.data, C.ptr<bf16>(), residual->ptr<bf16>(), N, K, grid_n, swz});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, Bf16Btile192Grf256BiasRes{A.ptr<bf16>(), B.data, C.ptr<bf16>(), bias->ptr<bf16>(), residual->ptr<bf16>(), N, K, grid_n, swz});
    }
}

template <EpilogueKind Epi>
void append_btile192_grf256_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& A, const TensorView& B, const TensorView& C,
                               const TensorView* bias, const TensorView* residual) {
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(B.shape[1]);
    const int grid_m = M / kPBM;
    const int grid_n = N / kPBN;
    const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
    const int swz = choose_swizzle_btile192_grf256(grid_m, grid_n);
    const bf16* a_ptr = A.ptr<bf16>();
    const void* b_ptr = B.data;
    bf16* c_ptr = C.ptr<bf16>();
    const std::string key = "bf16_btile192_grf256_e" + std::to_string(static_cast<int>(Epi));
    ze_kernel_handle_t zk = nullptr;
    if constexpr (Epi == EpilogueKind::None || Epi == EpilogueKind::SiLU) {
        zk = ctx.kernel_registry().get_or_load<Bf16Btile192Grf256NoExtra<Epi>>(ctx, key, 7).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "bp a0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "bp a1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "bp a2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(N), &N), "bp a3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(K), &K), "bp a4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(grid_n), &grid_n), "bp a5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(swz), &swz), "bp a6");
    } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
        const bf16* bp = bias->ptr<bf16>();
        zk = ctx.kernel_registry().get_or_load<Bf16Btile192Grf256Bias<Epi>>(ctx, key, 8).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "bp a0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "bp a1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "bp a2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "bp a3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "bp a4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "bp a5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "bp a6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "bp a7");
    } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
        const bf16* rp = residual->ptr<bf16>();
        zk = ctx.kernel_registry().get_or_load<Bf16Btile192Grf256Res>(ctx, key, 8).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "bp a0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "bp a1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "bp a2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(rp), &rp), "bp a3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "bp a4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "bp a5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "bp a6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "bp a7");
    } else {
        const bf16* bp = bias->ptr<bf16>();
        const bf16* rp = residual->ptr<bf16>();
        zk = ctx.kernel_registry().get_or_load<Bf16Btile192Grf256BiasRes>(ctx, key, 9).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "bp a0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "bp a1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "bp a2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "bp a3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(rp), &rp), "bp a4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "bp a5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "bp a6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "bp a7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swz), &swz), "bp a8");
    }
    ze_check(zeKernelSetGroupSize(zk, kPWG, 1, 1), "setGroupSize(btile192_grf256)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(btile192_grf256)");
}

void dispatch_btile192_grf256_eager(Context& ctx, const TensorView& A, const TensorView& B,
                                    const TensorView& C, EpilogueKind epi,
                                    const TensorView* bias, const TensorView* residual) {
    switch (epi) {
        case EpilogueKind::None: launch_btile192_grf256_eager<EpilogueKind::None>(ctx, A, B, C, bias, residual); return;
        case EpilogueKind::Bias: launch_btile192_grf256_eager<EpilogueKind::Bias>(ctx, A, B, C, bias, residual); return;
        case EpilogueKind::SiLU: launch_btile192_grf256_eager<EpilogueKind::SiLU>(ctx, A, B, C, bias, residual); return;
        case EpilogueKind::BiasSiLU: launch_btile192_grf256_eager<EpilogueKind::BiasSiLU>(ctx, A, B, C, bias, residual); return;
        case EpilogueKind::ResidualAdd: launch_btile192_grf256_eager<EpilogueKind::ResidualAdd>(ctx, A, B, C, bias, residual); return;
        case EpilogueKind::BiasResidualAdd: launch_btile192_grf256_eager<EpilogueKind::BiasResidualAdd>(ctx, A, B, C, bias, residual); return;
        default: throw AurexException("Unsupported epilogue for btile192_grf256");
    }
}

void dispatch_btile192_grf256_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& A, const TensorView& B, const TensorView& C,
                                 EpilogueKind epi, const TensorView* bias, const TensorView* residual) {
    switch (epi) {
        case EpilogueKind::None: append_btile192_grf256_l0<EpilogueKind::None>(ctx, cmd_list, A, B, C, bias, residual); return;
        case EpilogueKind::Bias: append_btile192_grf256_l0<EpilogueKind::Bias>(ctx, cmd_list, A, B, C, bias, residual); return;
        case EpilogueKind::SiLU: append_btile192_grf256_l0<EpilogueKind::SiLU>(ctx, cmd_list, A, B, C, bias, residual); return;
        case EpilogueKind::BiasSiLU: append_btile192_grf256_l0<EpilogueKind::BiasSiLU>(ctx, cmd_list, A, B, C, bias, residual); return;
        case EpilogueKind::ResidualAdd: append_btile192_grf256_l0<EpilogueKind::ResidualAdd>(ctx, cmd_list, A, B, C, bias, residual); return;
        case EpilogueKind::BiasResidualAdd: append_btile192_grf256_l0<EpilogueKind::BiasResidualAdd>(ctx, cmd_list, A, B, C, bias, residual); return;
        default: throw AurexException("Unsupported epilogue for btile192_grf256");
    }
}

// P13 Btile192 prepacker kernel (PACK_COL=32).
struct Bf16PrepackBtile192Kernel {
    const bf16* B;
    uint32_t* Bp;
    int N;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = static_cast<int>(it.get_global_linear_id());
        const int n_col_grps = N / kPackCol;
        const int total_grps = (K / 2) * n_col_grps;
        if (gid >= total_grps) return;
        const int kp = gid / n_col_grps;
        const int col_grp = gid % n_col_grps;
        const int ncol = col_grp * kPackCol;
        const uint16_t* src =
            reinterpret_cast<const uint16_t*>(B) + static_cast<size_t>(2 * kp) * N + ncol;
        esimd_simd<uint16_t, kPackCol> lo = esimd::block_load<uint16_t, kPackCol>(src);
        esimd_simd<uint16_t, kPackCol> hi = esimd::block_load<uint16_t, kPackCol>(src + N);
        esimd_simd<uint32_t, kPackCol> packed =
            esimd::convert<uint32_t>(lo) | (esimd::convert<uint32_t>(hi) << 16);

        const int nk = K / kBK;
        const int bn = ncol / kBN;
        const int ntile_base = (ncol % kBN) / kDpasN;
        const int kt = kp / (kBK / 2);
        const int i = kp % (kBK / 2);
        const int kstep = i / (kDpasK / 2);
        const int i_in = i % (kDpasK / 2);
        uint32_t* dst_base = Bp + static_cast<size_t>(bn * nk + kt) * (kBBufBytes / 4) +
                             (kstep * kBNtiles) * 64 + i_in * kDpasN;
#pragma unroll
        for (int c = 0; c < kPackCol / kDpasN; ++c) {
            esimd::block_store<uint32_t, kDpasN>(
                dst_base + (ntile_base + c) * 64,
                packed.template select<kDpasN, 1>(c * kDpasN).read());
        }
    }
};

void validate_bf16_gemm(const TensorView& A, const TensorView& B, const TensorView& C,
                        EpilogueKind epi, const TensorView* bias,
                        const TensorView* residual) {
    if (!A.valid() || !B.valid() || !C.valid() || A.ndim != 2 || B.ndim != 2 || C.ndim != 2) {
        throw AurexException("gemm_bf16 requires valid 2D tensors A[M,K], B[K,N], C[M,N]");
    }
    if (A.dtype != DType::BF16 || C.dtype != DType::BF16) {
        throw AurexException("gemm_bf16 requires BF16 A and C");
    }
    if (B.layout != BLayout::RowMajor && B.layout != BLayout::Btile192) {
        throw AurexException("gemm_bf16 supports only RowMajor and Btile192 B layouts");
    }
    if (B.layout == BLayout::RowMajor && B.dtype != DType::BF16) {
        throw AurexException("gemm_bf16 RowMajor B must be BF16");
    }
    if (A.shape[0] <= 0 || A.shape[1] <= 0 || B.shape[1] <= 0 ||
        A.shape[1] != B.shape[0] || C.shape[0] != A.shape[0] || C.shape[1] != B.shape[1]) {
        throw AurexException("gemm_bf16 dimension mismatch");
    }
    switch (epi) {
        case EpilogueKind::None:
        case EpilogueKind::Bias:
        case EpilogueKind::SiLU:
        case EpilogueKind::BiasSiLU:
        case EpilogueKind::ResidualAdd:
        case EpilogueKind::BiasResidualAdd:
            break;
        default:
            throw AurexException("gemm_bf16 unsupported epilogue");
    }
    const bool needs_bias = (epi == EpilogueKind::Bias || epi == EpilogueKind::BiasSiLU ||
                             epi == EpilogueKind::BiasResidualAdd);
    const bool needs_res = (epi == EpilogueKind::ResidualAdd ||
                            epi == EpilogueKind::BiasResidualAdd);
    if (needs_bias && (!bias || !bias->valid() || bias->dtype != DType::BF16 ||
                       bias->numel() < B.shape[1])) {
        throw AurexException("gemm_bf16 epilogue requires valid BF16 bias[N]");
    }
    if (needs_res && (!residual || !residual->valid() || residual->dtype != DType::BF16 ||
                      residual->numel() < C.numel())) {
        throw AurexException("gemm_bf16 epilogue requires valid BF16 residual[M,N]");
    }
}

template <int Prepack, EpilogueKind Epi>
void launch_fast_eager(Context& ctx, const TensorView& A, const TensorView& B,
                       const TensorView& C, const TensorView* bias,
                       const TensorView* residual) {
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(B.shape[1]);
    const int grid_m = M / kBM;
    const int grid_n = N / kBN;
    const int wgs = grid_m * grid_n;
    const int swz = choose_swizzle(grid_m, grid_n);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kWG),
                                 sycl::range<1>(kWG));
    if constexpr (Epi == EpilogueKind::None || Epi == EpilogueKind::SiLU) {
        ctx.sycl_queue().parallel_for(
            ndr, Bf16GemmFastNoExtra<Prepack, Epi>{A.ptr<bf16>(), B.data, C.ptr<bf16>(),
                                                   N, K, grid_n, swz});
    } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
        ctx.sycl_queue().parallel_for(
            ndr, Bf16GemmFastBias<Prepack, Epi>{A.ptr<bf16>(), B.data, C.ptr<bf16>(),
                                                bias->ptr<bf16>(), N, K, grid_n, swz});
    } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
        ctx.sycl_queue().parallel_for(
            ndr, Bf16GemmFastRes<Prepack>{A.ptr<bf16>(), B.data, C.ptr<bf16>(),
                                          residual->ptr<bf16>(), N, K, grid_n, swz});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, Bf16GemmFastBiasRes<Prepack>{A.ptr<bf16>(), B.data, C.ptr<bf16>(),
                                              bias->ptr<bf16>(), residual->ptr<bf16>(),
                                              N, K, grid_n, swz});
    }
}

template <int Prepack, EpilogueKind Epi>
void append_fast_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                    const TensorView& A, const TensorView& B, const TensorView& C,
                    const TensorView* bias, const TensorView* residual) {
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(B.shape[1]);
    const int grid_m = M / kBM;
    const int grid_n = N / kBN;
    const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
    const int swz = choose_swizzle(grid_m, grid_n);
    const bf16* a_ptr = A.ptr<bf16>();
    const void* b_ptr = B.data;
    bf16* c_ptr = C.ptr<bf16>();

    ze_kernel_handle_t zk = nullptr;
    const std::string key =
        "bf16_gemm_fast_p" + std::to_string(Prepack) + "_e" +
        std::to_string(static_cast<int>(Epi));

    if constexpr (Epi == EpilogueKind::None || Epi == EpilogueKind::SiLU) {
        using KT = Bf16GemmFastNoExtra<Prepack, Epi>;
        zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 7).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "bf16 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "bf16 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "bf16 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(N), &N), "bf16 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(K), &K), "bf16 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(grid_n), &grid_n), "bf16 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(swz), &swz), "bf16 arg6");
    } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
        using KT = Bf16GemmFastBias<Prepack, Epi>;
        const bf16* bias_ptr = bias->ptr<bf16>();
        zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 8).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "bf16 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "bf16 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "bf16 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bias_ptr), &bias_ptr), "bf16 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "bf16 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "bf16 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "bf16 arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "bf16 arg7");
    } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
        using KT = Bf16GemmFastRes<Prepack>;
        const bf16* res_ptr = residual->ptr<bf16>();
        zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 8).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "bf16 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "bf16 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "bf16 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(res_ptr), &res_ptr), "bf16 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "bf16 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "bf16 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "bf16 arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "bf16 arg7");
    } else {
        using KT = Bf16GemmFastBiasRes<Prepack>;
        const bf16* bias_ptr = bias->ptr<bf16>();
        const bf16* res_ptr = residual->ptr<bf16>();
        zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 9).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "bf16 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "bf16 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "bf16 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bias_ptr), &bias_ptr), "bf16 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(res_ptr), &res_ptr), "bf16 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "bf16 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "bf16 arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "bf16 arg7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swz), &swz), "bf16 arg8");
    }

    ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "zeKernelSetGroupSize(bf16_gemm)");
    ze_group_count_t dispatch{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &dispatch, nullptr, 0, nullptr),
             "zeCommandListAppendLaunchKernel(bf16_gemm)");
}

template <int Prepack>
void dispatch_fast_eager(Context& ctx, const TensorView& A, const TensorView& B,
                         const TensorView& C, EpilogueKind epi,
                         const TensorView* bias, const TensorView* residual) {
    switch (epi) {
        case EpilogueKind::None:
            launch_fast_eager<Prepack, EpilogueKind::None>(ctx, A, B, C, bias, residual);
            return;
        case EpilogueKind::Bias:
            launch_fast_eager<Prepack, EpilogueKind::Bias>(ctx, A, B, C, bias, residual);
            return;
        case EpilogueKind::SiLU:
            launch_fast_eager<Prepack, EpilogueKind::SiLU>(ctx, A, B, C, bias, residual);
            return;
        case EpilogueKind::BiasSiLU:
            launch_fast_eager<Prepack, EpilogueKind::BiasSiLU>(ctx, A, B, C, bias, residual);
            return;
        case EpilogueKind::ResidualAdd:
            launch_fast_eager<Prepack, EpilogueKind::ResidualAdd>(ctx, A, B, C, bias, residual);
            return;
        case EpilogueKind::BiasResidualAdd:
            launch_fast_eager<Prepack, EpilogueKind::BiasResidualAdd>(ctx, A, B, C, bias, residual);
            return;
        default:
            throw AurexException("Unsupported epilogue for gemm_bf16 fast path");
    }
}

template <int Prepack>
void dispatch_fast_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                      const TensorView& A, const TensorView& B, const TensorView& C,
                      EpilogueKind epi, const TensorView* bias,
                      const TensorView* residual) {
    switch (epi) {
        case EpilogueKind::None:
            append_fast_l0<Prepack, EpilogueKind::None>(ctx, cmd_list, A, B, C, bias, residual);
            return;
        case EpilogueKind::Bias:
            append_fast_l0<Prepack, EpilogueKind::Bias>(ctx, cmd_list, A, B, C, bias, residual);
            return;
        case EpilogueKind::SiLU:
            append_fast_l0<Prepack, EpilogueKind::SiLU>(ctx, cmd_list, A, B, C, bias, residual);
            return;
        case EpilogueKind::BiasSiLU:
            append_fast_l0<Prepack, EpilogueKind::BiasSiLU>(ctx, cmd_list, A, B, C, bias, residual);
            return;
        case EpilogueKind::ResidualAdd:
            append_fast_l0<Prepack, EpilogueKind::ResidualAdd>(ctx, cmd_list, A, B, C, bias, residual);
            return;
        case EpilogueKind::BiasResidualAdd:
            append_fast_l0<Prepack, EpilogueKind::BiasResidualAdd>(ctx, cmd_list, A, B, C, bias, residual);
            return;
        default:
            throw AurexException("Unsupported epilogue for gemm_bf16 fast path");
    }
}

void launch_swiglu_internal(Context& ctx, const bf16* A, const bf16* Wg, const bf16* Wu,
                            bf16* Out, const bf16* bg, const bf16* bu,
                            int M, int N, int K, int stride_b) {
    const bool has_bias = (bg != nullptr && bu != nullptr);
    const bool aligned256 =
        (M % 256 == 0) && (N % kSBN == 0) && (K % kSBK == 0) &&
        (static_cast<int64_t>(M) * static_cast<int64_t>(N) >= 512LL * 4096LL);
    if (aligned256) {
        const int grid_m = M / 256;
        const int grid_n = N / kSBN;
        auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kSWG),
                                     sycl::range<1>(kSWG));
        if (has_bias) {
            ctx.sycl_queue().parallel_for(
                ndr, SwiGLUGemm256x128Bias{A, Wg, Wu, Out, bg, bu, N, K, stride_b, grid_n});
        } else {
            ctx.sycl_queue().parallel_for(
                ndr, SwiGLUGemm256x128NoBias{A, Wg, Wu, Out, N, K, stride_b, grid_n});
        }
        return;
    }
    const bool aligned = (M % kSBM == 0) && (N % kSBN == 0) && (K % kSBK == 0);
    if (aligned) {
        const int grid_m = M / kSBM;
        const int grid_n = N / kSBN;
        auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kSWG),
                                     sycl::range<1>(kSWG));
        if (has_bias) {
            ctx.sycl_queue().parallel_for(
                ndr, SwiGLUGemmFastBias{A, Wg, Wu, Out, bg, bu, N, K, stride_b, grid_n});
        } else {
            ctx.sycl_queue().parallel_for(
                ndr, SwiGLUGemmFastNoBias{A, Wg, Wu, Out, N, K, stride_b, grid_n});
        }
        return;
    }
    const int grid_m = (M + kSTBM - 1) / kSTBM;
    const int grid_n = (N + kSTBN - 1) / kSTBN;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kSTWG),
                                 sycl::range<1>(kSTWG));
    ctx.sycl_queue().parallel_for(
        ndr, SwiGLUGemmTailKernel{A, Wg, Wu, Out, bg, bu, M, N, K, stride_b, has_bias ? 1 : 0});
}

} // namespace

size_t btile192_bf16_bytes(int64_t K, int64_t N) {
    if (K <= 0 || N <= 0 || (K % kBK != 0) || (N % kBN != 0)) {
        throw AurexException("btile192_bf16 requires K % 32 == 0 and N % 192 == 0");
    }
    return static_cast<size_t>(K) * static_cast<size_t>(N) * sizeof(bf16);
}

void pack_b_btile192_bf16(Context& ctx, const TensorView& B_rowmajor,
                          const TensorView& B_packed_out) {
    const int K = static_cast<int>(B_rowmajor.shape[0]);
    const int N = static_cast<int>(B_rowmajor.shape[1]);
    const size_t need = btile192_bf16_bytes(K, N);
    if (!B_rowmajor.valid() || !B_packed_out.valid() ||
        B_rowmajor.dtype != DType::BF16 || B_packed_out.nbytes() < need) {
        throw AurexException("pack_b_btile192_bf16 invalid buffer or dtype");
    }
    const int total_grps = (K / 2) * (N / kPackCol);
    constexpr int wg = 64;
    const int wgs = (total_grps + wg - 1) / wg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        Bf16PrepackBtile192Kernel{B_rowmajor.ptr<bf16>(), B_packed_out.ptr<uint32_t>(), N, K});
}

void gemm_bf16_tiled_tail(Context& ctx, const TensorView& A, const TensorView& B,
                          const TensorView& C, EpilogueKind epi,
                          const TensorView* bias, const TensorView* residual) {
    validate_bf16_gemm(A, B, C, epi, bias, residual);
    if (B.layout != BLayout::RowMajor) {
        throw AurexException("gemm_bf16_tiled_tail requires RowMajor B");
    }
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(B.shape[1]);
    const int grid_m = (M + kTBM - 1) / kTBM;
    const int grid_n = (N + kTBN - 1) / kTBN;
    const bf16* b_ptr = bias ? bias->ptr<bf16>() : nullptr;
    const bf16* r_ptr = residual ? residual->ptr<bf16>() : nullptr;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kTWG),
                          sycl::range<1>(kTWG)),
        Bf16GemmEsimdTiledTailKernel{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(),
                                     b_ptr, r_ptr, M, N, K, static_cast<int>(epi)});
}

void gemm_bf16(Context& ctx, const TensorView& A, const TensorView& B,
               const TensorView& C, EpilogueKind epi,
               const TensorView* bias, const TensorView* residual) {
    if (B.layout == BLayout::ColMajorNT ||
        epi == EpilogueKind::GELU || epi == EpilogueKind::BiasGELU ||
        epi == EpilogueKind::ReLU || epi == EpilogueKind::BiasReLU) {
        gemm_bf16_ext(ctx, A, B, C, epi, bias, residual, 1.0f, B.layout == BLayout::ColMajorNT);
        return;
    }
    validate_bf16_gemm(A, B, C, epi, bias, residual);
    const int64_t M = A.shape[0];
    const int64_t K = A.shape[1];
    const int64_t N = B.shape[1];
    const bool aligned_fast = (M % kBM == 0) && (N % kBN == 0) && (K % kBK == 0);
    const bool grf256_ptrs_ok =
        ((reinterpret_cast<uintptr_t>(A.data) & 63u) == 0) &&
        ((reinterpret_cast<uintptr_t>(B.data) & 63u) == 0) &&
        ((reinterpret_cast<uintptr_t>(C.data) & 63u) == 0) &&
        (!bias || !bias->valid() || ((reinterpret_cast<uintptr_t>(bias->data) & 63u) == 0)) &&
        (!residual || !residual->valid() || ((reinterpret_cast<uintptr_t>(residual->data) & 63u) == 0));
    const bool grf256_elig =
        (B.layout == BLayout::RowMajor) && grf256_ptrs_ok &&
        ((M == 64 && N % 64 == 0 && K % 64 == 0) ||
         (((M >= 128 && M % 128 == 0) || M >= 192) && N >= 128 && N % 32 == 0 && K % 32 == 0));
    // Use split-barrier multi-resident GRF=256 path (2 WGs/DSS = 64/64 HW threads!) for:
    //   1) M=64 K%64==0 narrow-M (64x4096x4096), odd-M>=192 (300x2560x1024), and non-192-aligned LLM shapes
    //   2) Wide grids (M >= 2048 or M*N >= 1024*3072)
    const bool prefer_grf256 = grf256_elig && (!aligned_fast || M >= 2048 || (M * N >= 1024LL * 3072LL));

    if (B.layout == BLayout::Btile192) {
        if (!aligned_fast) {
            throw AurexException("gemm_bf16 Btile192 requires M%256==0, N%192==0, K%32==0");
        }
        if ((K % 64 == 0) && (M >= 2048 || (M * N >= 1024LL * 3072LL))) {
            dispatch_btile192_grf256_eager(ctx, A, B, C, epi, bias, residual);
            return;
        }
        dispatch_fast_eager<2>(ctx, A, B, C, epi, bias, residual);
        return;
    }

    if (B.layout == BLayout::RowMajor &&
        ((M < 64 && N % 64 == 0 && K % 64 == 0) ||
         (M > 64 && M <= 192 && (M % 128 != 0) &&
          ((M + 127) / 128) * (N / 128) < 32 && N % 64 == 0 && K % 64 == 0))) {
        gemm_bf16_ext(ctx, A, B, C, epi, bias, residual, 1.0f, false);
        return;
    }

    if (prefer_grf256) {
        gemm_bf16_grf256(ctx, A, B, C, epi, bias, residual);
        return;
    }

    if (aligned_fast) {
        dispatch_fast_eager<0>(ctx, A, B, C, epi, bias, residual);
        return;
    }

    gemm_bf16_tiled_tail(ctx, A, B, C, epi, bias, residual);
}

void swiglu_gemm_bf16(Context& ctx, const TensorView& A,
                      const TensorView& W_gate, const TensorView& W_up,
                      const TensorView& Out,
                      const TensorView* bias_gate, const TensorView* bias_up) {
    if (!A.valid() || !W_gate.valid() || !W_up.valid() || !Out.valid() ||
        A.ndim != 2 || W_gate.ndim != 2 || W_up.ndim != 2 || Out.ndim != 2 ||
        A.dtype != DType::BF16 || W_gate.dtype != DType::BF16 ||
        W_up.dtype != DType::BF16 || Out.dtype != DType::BF16) {
        throw AurexException("swiglu_gemm_bf16 requires valid 2D BF16 A, W_gate, W_up, Out");
    }
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(W_gate.shape[1]);
    if (M <= 0 || K <= 0 || N <= 0 || W_gate.shape[0] != K || W_up.shape[0] != K || W_up.shape[1] != N ||
        Out.shape[0] != M || Out.shape[1] != N) {
        throw AurexException("swiglu_gemm_bf16 dimension mismatch");
    }
    const bf16* bg = (bias_gate && bias_gate->valid()) ? bias_gate->ptr<bf16>() : nullptr;
    const bf16* bu = (bias_up && bias_up->valid()) ? bias_up->ptr<bf16>() : nullptr;
    launch_swiglu_internal(ctx, A.ptr<bf16>(), W_gate.ptr<bf16>(), W_up.ptr<bf16>(),
                           Out.ptr<bf16>(), bg, bu, M, N, K, N);
}

void swiglu_gemm_packed_bf16(Context& ctx, const TensorView& A,
                             const TensorView& W_gate_up, const TensorView& Out,
                             const TensorView* bias_gate_up) {
    if (!A.valid() || !W_gate_up.valid() || !Out.valid() ||
        A.dtype != DType::BF16 || W_gate_up.dtype != DType::BF16 || Out.dtype != DType::BF16) {
        throw AurexException("swiglu_gemm_packed_bf16 requires valid BF16 A, W_gate_up, Out");
    }
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(Out.shape[1]);
    if (A.ndim != 2 || W_gate_up.ndim != 2 || Out.ndim != 2 || M <= 0 || K <= 0 || N <= 0 ||
        W_gate_up.shape[0] != K || W_gate_up.shape[1] != 2 * N || Out.shape[0] != M) {
        throw AurexException("swiglu_gemm_packed_bf16 requires 2D W_gate_up[K, 2*N] and positive dims");
    }
    const bf16* wg = W_gate_up.ptr<bf16>();
    const bf16* wu = wg + N;
    const bf16* bg = (bias_gate_up && bias_gate_up->valid()) ? bias_gate_up->ptr<bf16>() : nullptr;
    const bf16* bu = bg ? (bg + N) : nullptr;
    launch_swiglu_internal(ctx, A.ptr<bf16>(), wg, wu, Out.ptr<bf16>(), bg, bu, M, N, K, 2 * N);
}

namespace detail {

std::string append_gemm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& A, const TensorView& B,
                                const TensorView& C, EpilogueKind epi,
                                const TensorView* bias,
                                const TensorView* residual) {
    if (!cmd_list) throw AurexException("append_gemm_bf16_l0: null cmd_list");
    if (B.layout == BLayout::ColMajorNT ||
        epi == EpilogueKind::GELU || epi == EpilogueKind::BiasGELU ||
        epi == EpilogueKind::ReLU || epi == EpilogueKind::BiasReLU) {
        return l0::append_gemm_bf16_ext_l0(ctx, cmd_list, A, B, C, epi, bias, residual, 1.0f,
                                       B.layout == BLayout::ColMajorNT);
    }
    validate_bf16_gemm(A, B, C, epi, bias, residual);
    const int64_t M = A.shape[0];
    const int64_t K = A.shape[1];
    const int64_t N = B.shape[1];
    const bool aligned_fast = (M % kBM == 0) && (N % kBN == 0) && (K % kBK == 0);
    const bool grf256_ptrs_ok =
        ((reinterpret_cast<uintptr_t>(A.data) & 63u) == 0) &&
        ((reinterpret_cast<uintptr_t>(B.data) & 63u) == 0) &&
        ((reinterpret_cast<uintptr_t>(C.data) & 63u) == 0) &&
        (!bias || !bias->valid() || ((reinterpret_cast<uintptr_t>(bias->data) & 63u) == 0)) &&
        (!residual || !residual->valid() || ((reinterpret_cast<uintptr_t>(residual->data) & 63u) == 0));
    const bool grf256_elig =
        (B.layout == BLayout::RowMajor) && grf256_ptrs_ok &&
        ((M == 64 && N % 64 == 0 && K % 64 == 0) ||
         (((M >= 128 && M % 128 == 0) || M >= 192) && N >= 128 && N % 32 == 0 && K % 32 == 0));
    const bool prefer_grf256 = grf256_elig && (!aligned_fast || M >= 2048 || (M * N >= 1024LL * 3072LL));

    if (B.layout == BLayout::Btile192) {
        if (!aligned_fast) {
            throw AurexException("gemm_bf16 Btile192 requires M%256==0, N%192==0, K%32==0");
        }
        if ((K % 64 == 0) && (M >= 2048 || (M * N >= 1024LL * 3072LL))) {
            dispatch_btile192_grf256_l0(ctx, cmd_list, A, B, C, epi, bias, residual);
            return std::string("gemm_bf16_btile192_grf256[") + epilogue_name(epi) + "]";
        }
        dispatch_fast_l0<2>(ctx, cmd_list, A, B, C, epi, bias, residual);
        return std::string("gemm_bf16_esimd_btile192_dpasw[") + epilogue_name(epi) + "]";
    }

    if (B.layout == BLayout::RowMajor &&
        ((M < 64 && N % 64 == 0 && K % 64 == 0) ||
         (M > 64 && M <= 192 && (M % 128 != 0) &&
          ((M + 127) / 128) * (N / 128) < 32 && N % 64 == 0 && K % 64 == 0))) {
        return l0::append_gemm_bf16_ext_l0(ctx, cmd_list, A, B, C, epi, bias, residual, 1.0f, false);
    }

    if (prefer_grf256) {
        return append_gemm_bf16_grf256_l0(ctx, cmd_list, A, B, C, epi, bias, residual);
    }

    if (aligned_fast) {
        dispatch_fast_l0<0>(ctx, cmd_list, A, B, C, epi, bias, residual);
        return std::string("gemm_bf16_esimd_nopack_dpasw[") + epilogue_name(epi) + "]";
    }

    const int m_i = static_cast<int>(M);
    const int n_i = static_cast<int>(N);
    const int k_i = static_cast<int>(K);
    const int epi_i = static_cast<int>(epi);
    const bf16* a_ptr = A.ptr<bf16>();
    const bf16* b_ptr = B.ptr<bf16>();
    bf16* c_ptr = C.ptr<bf16>();
    const bf16* bias_ptr = bias ? bias->ptr<bf16>() : nullptr;
    const bf16* res_ptr = residual ? residual->ptr<bf16>() : nullptr;

    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<Bf16GemmEsimdTiledTailKernel>(ctx, "bf16_gemm_esimd_tiled_tail", 9)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "tail arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "tail arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "tail arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bias_ptr), &bias_ptr), "tail arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(res_ptr), &res_ptr), "tail arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(m_i), &m_i), "tail arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(n_i), &n_i), "tail arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(k_i), &k_i), "tail arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(epi_i), &epi_i), "tail arg8");

    const uint32_t grid_m = static_cast<uint32_t>((M + kTBM - 1) / kTBM);
    const uint32_t grid_n = static_cast<uint32_t>((N + kTBN - 1) / kTBN);
    ze_check(zeKernelSetGroupSize(zk, kTWG, 1, 1), "zeKernelSetGroupSize(bf16_esimd_tail)");
    ze_group_count_t dispatch{grid_m * grid_n, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &dispatch, nullptr, 0, nullptr),
             "zeCommandListAppendLaunchKernel(bf16_esimd_tail)");
    return std::string("gemm_bf16_esimd_tiled_tail[") + epilogue_name(epi) + "]";
}

static std::string append_swiglu_gemm_bf16_l0_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                                   const bf16* a_ptr, const bf16* wg_ptr, const bf16* wu_ptr,
                                                   bf16* o_ptr, const bf16* bg_ptr, const bf16* bu_ptr,
                                                   int M, int N, int K, int stride_b) {
    const bool has_bias = (bg_ptr != nullptr && bu_ptr != nullptr);
    const bool aligned256 =
        (M % 256 == 0) && (N % kSBN == 0) && (K % kSBK == 0) &&
        (static_cast<int64_t>(M) * static_cast<int64_t>(N) >= 512LL * 4096LL);
    if (aligned256) {
        const int grid_m = M / 256;
        const int grid_n = N / kSBN;
        const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
        if (has_bias) {
            ze_kernel_handle_t zk =
                ctx.kernel_registry().get_or_load<SwiGLUGemm256x128Bias>(ctx, "swiglu_gemm_256x128_bias", 10).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "swiglu2 arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wg_ptr), &wg_ptr), "swiglu2 arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(wu_ptr), &wu_ptr), "swiglu2 arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(o_ptr), &o_ptr), "swiglu2 arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(bg_ptr), &bg_ptr), "swiglu2 arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(bu_ptr), &bu_ptr), "swiglu2 arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(N), &N), "swiglu2 arg6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "swiglu2 arg7");
            ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(stride_b), &stride_b), "swiglu2 arg8");
            ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(grid_n), &grid_n), "swiglu2 arg9");
            ze_check(zeKernelSetGroupSize(zk, kSWG, 1, 1), "setGroupSize(swiglu2_bias)");
            ze_group_count_t d{wgs, 1, 1};
            ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                     "append(swiglu2_bias)");
            return "swiglu_gemm_bf16_256x128_wg64[bias]";
        }
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<SwiGLUGemm256x128NoBias>(ctx, "swiglu_gemm_256x128_nobias", 8).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "swiglu2 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wg_ptr), &wg_ptr), "swiglu2 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(wu_ptr), &wu_ptr), "swiglu2 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(o_ptr), &o_ptr), "swiglu2 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "swiglu2 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "swiglu2 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(stride_b), &stride_b), "swiglu2 arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "swiglu2 arg7");
        ze_check(zeKernelSetGroupSize(zk, kSWG, 1, 1), "setGroupSize(swiglu2)");
        ze_group_count_t d{wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(swiglu2)");
        return "swiglu_gemm_bf16_256x128_wg64";
    }

    const bool aligned = (M % kSBM == 0) && (N % kSBN == 0) && (K % kSBK == 0);

    if (aligned) {
        const int grid_m = M / kSBM;
        const int grid_n = N / kSBN;
        const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
        if (has_bias) {
            ze_kernel_handle_t zk =
                ctx.kernel_registry().get_or_load<SwiGLUGemmFastBias>(ctx, "swiglu_gemm_fast_bias", 10).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "swiglu arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wg_ptr), &wg_ptr), "swiglu arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(wu_ptr), &wu_ptr), "swiglu arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(o_ptr), &o_ptr), "swiglu arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(bg_ptr), &bg_ptr), "swiglu arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(bu_ptr), &bu_ptr), "swiglu arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(N), &N), "swiglu arg6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "swiglu arg7");
            ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(stride_b), &stride_b), "swiglu arg8");
            ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(grid_n), &grid_n), "swiglu arg9");
            ze_check(zeKernelSetGroupSize(zk, kSWG, 1, 1), "setGroupSize(swiglu_bias)");
            ze_group_count_t d{wgs, 1, 1};
            ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                     "append(swiglu_bias)");
            return "swiglu_gemm_bf16_esimd_dpasw[bias]";
        }
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<SwiGLUGemmFastNoBias>(ctx, "swiglu_gemm_fast_nobias", 8).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "swiglu arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wg_ptr), &wg_ptr), "swiglu arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(wu_ptr), &wu_ptr), "swiglu arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(o_ptr), &o_ptr), "swiglu arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "swiglu arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "swiglu arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(stride_b), &stride_b), "swiglu arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "swiglu arg7");
        ze_check(zeKernelSetGroupSize(zk, kSWG, 1, 1), "setGroupSize(swiglu)");
        ze_group_count_t d{wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(swiglu)");
        return "swiglu_gemm_bf16_esimd_dpasw";
    }

    const int has_bias_i = has_bias ? 1 : 0;
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<SwiGLUGemmTailKernel>(ctx, "swiglu_gemm_esimd_tail", 11).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "swiglu_t arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wg_ptr), &wg_ptr), "swiglu_t arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(wu_ptr), &wu_ptr), "swiglu_t arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(o_ptr), &o_ptr), "swiglu_t arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(bg_ptr), &bg_ptr), "swiglu_t arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(bu_ptr), &bu_ptr), "swiglu_t arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(M), &M), "swiglu_t arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(N), &N), "swiglu_t arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(K), &K), "swiglu_t arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(stride_b), &stride_b), "swiglu_t arg9");
    ze_check(zeKernelSetArgumentValue(zk, 10, sizeof(has_bias_i), &has_bias_i), "swiglu_t arg10");
    const uint32_t grid_m = static_cast<uint32_t>((M + kSTBM - 1) / kSTBM);
    const uint32_t grid_n = static_cast<uint32_t>((N + kSTBN - 1) / kSTBN);
    ze_check(zeKernelSetGroupSize(zk, kSTWG, 1, 1), "setGroupSize(swiglu_tail)");
    ze_group_count_t d{grid_m * grid_n, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(swiglu_tail)");
    return "swiglu_gemm_bf16_esimd_tail";
}

std::string append_swiglu_gemm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& A,
                                       const TensorView& W_gate,
                                       const TensorView& W_up,
                                       const TensorView& Out,
                                       const TensorView* bias_gate,
                                       const TensorView* bias_up) {
    if (!cmd_list) throw AurexException("append_swiglu_gemm_bf16_l0: null cmd_list");
    if (!A.valid() || !W_gate.valid() || !W_up.valid() || !Out.valid() ||
        A.ndim != 2 || W_gate.ndim != 2 || W_up.ndim != 2 || Out.ndim != 2 ||
        A.dtype != DType::BF16 || W_gate.dtype != DType::BF16 ||
        W_up.dtype != DType::BF16 || Out.dtype != DType::BF16) {
        throw AurexException("append_swiglu_gemm_bf16_l0 requires valid 2D BF16 A, W_gate, W_up, Out");
    }
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(W_gate.shape[1]);
    if (M <= 0 || K <= 0 || N <= 0 || W_gate.shape[0] != K || W_up.shape[0] != K ||
        W_up.shape[1] != N || Out.shape[0] != M || Out.shape[1] != N) {
        throw AurexException("append_swiglu_gemm_bf16_l0 dimension mismatch");
    }
    const bf16* bg_ptr = (bias_gate && bias_gate->valid()) ? bias_gate->ptr<bf16>() : nullptr;
    const bf16* bu_ptr = (bias_up && bias_up->valid()) ? bias_up->ptr<bf16>() : nullptr;
    return append_swiglu_gemm_bf16_l0_impl(ctx, cmd_list, A.ptr<bf16>(), W_gate.ptr<bf16>(),
                                           W_up.ptr<bf16>(), Out.ptr<bf16>(), bg_ptr, bu_ptr,
                                           M, N, K, N);
}

std::string append_swiglu_gemm_packed_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                              const TensorView& A,
                                              const TensorView& W_gate_up,
                                              const TensorView& Out,
                                              const TensorView* bias_gate_up) {
    if (!cmd_list) throw AurexException("append_swiglu_gemm_packed_bf16_l0: null cmd_list");
    if (!A.valid() || !W_gate_up.valid() || !Out.valid() ||
        A.ndim != 2 || W_gate_up.ndim != 2 || Out.ndim != 2 ||
        A.dtype != DType::BF16 || W_gate_up.dtype != DType::BF16 || Out.dtype != DType::BF16) {
        throw AurexException("append_swiglu_gemm_packed_bf16_l0 requires valid 2D BF16 tensors");
    }
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(Out.shape[1]);
    if (M <= 0 || K <= 0 || N <= 0 || W_gate_up.shape[0] != K ||
        W_gate_up.shape[1] != 2 * N || Out.shape[0] != M) {
        throw AurexException("append_swiglu_gemm_packed_bf16_l0 requires W_gate_up[K, 2*N]");
    }
    const bf16* wg = W_gate_up.ptr<bf16>();
    const bf16* wu = wg + N;
    const bf16* bg = (bias_gate_up && bias_gate_up->valid()) ? bias_gate_up->ptr<bf16>() : nullptr;
    const bf16* bu = bg ? (bg + N) : nullptr;
    return append_swiglu_gemm_bf16_l0_impl(ctx, cmd_list, A.ptr<bf16>(), wg, wu,
                                           Out.ptr<bf16>(), bg, bu, M, N, K, 2 * N);
}

} // namespace detail
} // namespace aurex
