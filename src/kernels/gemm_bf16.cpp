#include "aurex/ops.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

#include <cmath>
#include <cstdint>
#include <string>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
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
    if (wgs >= 32 && (grid_m % 2 == 0) && grid_n >= 11) {
        return 2;
    }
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
            esimd_simd<uint16_t, 24> lo, hi;
            lo.template select<16, 1>(0) =
                esimd::block_load<uint16_t, 16>(bsrc0 + tid_n * 16, esimd::overaligned<32>);
            lo.template select<8, 1>(16) =
                esimd::block_load<uint16_t, 8>(bsrc0 + 128 + tid_n * 8);
            hi.template select<16, 1>(0) =
                esimd::block_load<uint16_t, 16>(bsrc1 + tid_n * 16, esimd::overaligned<32>);
            hi.template select<8, 1>(16) =
                esimd::block_load<uint16_t, 8>(bsrc1 + 128 + tid_n * 8);
            b_reg = esimd::convert<uint32_t>(lo) | (esimd::convert<uint32_t>(hi) << 16);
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
            esimd::slm_block_store<uint32_t, 8>(b_base + b_slm_base0,
                                                b_reg.template select<8, 1>(0).read());
            esimd::slm_block_store<uint32_t, 8>(b_base + b_slm_base0 + kBOpBytes,
                                                b_reg.template select<8, 1>(8).read());
            esimd::slm_block_store<uint32_t, 8>(b_base + b_slm_base2,
                                                b_reg.template select<8, 1>(16).read());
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

// --- High-Performance Boundary-Guarded ESIMD XMX dpasw<8,8> Tiled Tail Kernel ---
// Replaces the v0.1 scalar fallback for ANY unaligned (M, N, K) including large LLM shapes
// like 512x2560x2560, 1000x4096x2560, and odd 73x211x97!
// Geometry: BM=64, BN=64, BK=32, WG=32 (8x4), TM=8, TN=16, SLM=16,384 B (high multi-residency!).
constexpr int kTBM = 64;
constexpr int kTBN = 64;
constexpr int kTBK = 32;
constexpr int kTWG = 32;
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
        const int grid_n = (N + kTBN - 1) / kTBN;
        const int bm = gid / grid_n;
        const int bn = gid % grid_n;
        const int tid_m = tid / 4; // 0..7
        const int tid_n = tid % 4; // 0..3
        const int m_base = bm * kTBM;
        const int n_base = bn * kTBN;
        const int nk = (K + kTBK - 1) / kTBK;

        const bool full_m = (m_base + kTBM <= M);
        const bool full_n = (n_base + kTBN <= N);
        const bool a_aligned16 = ((K & 7) == 0);
        const bool b_aligned16 = ((N & 7) == 0);

        // B staging: 32 threads load 16 k-pairs x 64 cols ->
        // b_i = tid >> 1 (0..15), b_half = tid & 1 (0 -> cols 0..31, 1 -> cols 32..63)
        const int b_i = tid >> 1;
        const int b_half = tid & 1;
        const int b_kstep = b_i >> 3;
        const int b_i_in = b_i & 7;
        const int b_tile_base = (b_kstep * kTBNtiles + b_half * 4) * kBOpBytes + b_i_in * 32;
        const int a_load_off = tid_m * 256 + (tid & 1) * 128;

        esimd_simd<float, 64> acc0(0.0f);
        esimd_simd<float, 64> acc1(0.0f);

        for (int kt = 0; kt < nk; ++kt) {
            const int cur = kt & 1;
            const int a_base = cur * kTStageBytes;
            const int b_base = a_base + kTABufBytes;
            const int k0 = kt * kTBK;
            const bool full_k = (k0 + kTBK <= K);

            // Load 2 rows of A per thread (16B OWord-aligned fast path when K%8==0).
            esimd_simd<uint16_t, 32> a_r0(0), a_r1(0);
            const int r0 = m_base + tid * 2;
            const int r1 = r0 + 1;
            if (full_m && full_k && a_aligned16) {
                a_r0 = esimd::block_load<uint16_t, 32>(
                    reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(r0) * K + k0);
                a_r1 = esimd::block_load<uint16_t, 32>(
                    reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(r1) * K + k0);
            } else {
                const int valid_k = full_k ? kTBK : (K - k0);
                if (r0 < M) {
                    if (full_k && a_aligned16) {
                        a_r0 = esimd::block_load<uint16_t, 32>(
                            reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(r0) * K + k0);
                    } else {
                        for (int kk = 0; kk < valid_k; ++kk)
                            a_r0[kk] = reinterpret_cast<const uint16_t*>(A)[static_cast<size_t>(r0) * K + k0 + kk];
                    }
                }
                if (r1 < M) {
                    if (full_k && a_aligned16) {
                        a_r1 = esimd::block_load<uint16_t, 32>(
                            reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(r1) * K + k0);
                    } else {
                        for (int kk = 0; kk < valid_k; ++kk)
                            a_r1[kk] = reinterpret_cast<const uint16_t*>(A)[static_cast<size_t>(r1) * K + k0 + kk];
                    }
                }
            }
            esimd_simd<uint16_t, 32> ak0, ak1;
            ak0.template select<16, 1>(0) = a_r0.template select<16, 1>(0);
            ak0.template select<16, 1>(16) = a_r1.template select<16, 1>(0);
            ak1.template select<16, 1>(0) = a_r0.template select<16, 1>(16);
            ak1.template select<16, 1>(16) = a_r1.template select<16, 1>(16);
            esimd::slm_block_store<uint16_t, 32>(a_base + tid * 64, ak0);
            esimd::slm_block_store<uint16_t, 32>(a_base + kTAStepBytes + tid * 64, ak1);

            // Load 2 rows x 32 cols of B per thread (16B OWord-aligned fast path when N%8==0).
            esimd_simd<uint16_t, 32> lo(0), hi(0);
            const int bk0 = k0 + 2 * b_i;
            const int bk1 = bk0 + 1;
            const int c_start = n_base + b_half * 32;
            if (full_n && bk1 < K && b_aligned16) {
                lo = esimd::block_load<uint16_t, 32>(
                    reinterpret_cast<const uint16_t*>(B) + static_cast<size_t>(bk0) * N + c_start);
                hi = esimd::block_load<uint16_t, 32>(
                    reinterpret_cast<const uint16_t*>(B) + static_cast<size_t>(bk1) * N + c_start);
            } else {
                const bool full_c = (c_start + 32 <= N) && b_aligned16;
                const int valid_c = (c_start + 32 <= N) ? 32 : (c_start < N ? (N - c_start) : 0);
                if (bk0 < K && valid_c > 0) {
                    if (full_c) {
                        lo = esimd::block_load<uint16_t, 32>(
                            reinterpret_cast<const uint16_t*>(B) + static_cast<size_t>(bk0) * N + c_start);
                    } else {
                        for (int cc = 0; cc < valid_c; ++cc)
                            lo[cc] = reinterpret_cast<const uint16_t*>(B)[static_cast<size_t>(bk0) * N + c_start + cc];
                    }
                }
                if (bk1 < K && valid_c > 0) {
                    if (full_c) {
                        hi = esimd::block_load<uint16_t, 32>(
                            reinterpret_cast<const uint16_t*>(B) + static_cast<size_t>(bk1) * N + c_start);
                    } else {
                        for (int cc = 0; cc < valid_c; ++cc)
                            hi[cc] = reinterpret_cast<const uint16_t*>(B)[static_cast<size_t>(bk1) * N + c_start + cc];
                    }
                }
            }
            esimd_simd<uint32_t, 32> b_reg =
                esimd::convert<uint32_t>(lo) | (esimd::convert<uint32_t>(hi) << 16);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                esimd::slm_block_store<uint32_t, 8>(
                    b_base + b_tile_base + t * kBOpBytes,
                    b_reg.template select<8, 1>(t * 8).read());
            }

            esimd::barrier();

#pragma unroll
            for (int kstep = 0; kstep < kTAKsteps; ++kstep) {
                esimd_simd<bf16, 64> a_half =
                    esimd::slm_block_load<bf16, 64>(a_base + kstep * kTAStepBytes + a_load_off);
                esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(
                    b_base + (kstep * kTBNtiles + tid_n * 2 + 0) * kBOpBytes);
                esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(
                    b_base + (kstep * kTBNtiles + tid_n * 2 + 1) * kBOpBytes);
                acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b0, a_half);
                acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b1, a_half);
            }
        }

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
            if (full_c16) {
                bias_vec = esimd::convert<float>(esimd::block_load<bf16, 16>(bias + col0));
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
                if (has_silu) row16 = row16 / (1.0f + esimd::exp(-row16));
                const size_t c_off = static_cast<size_t>(r) * N + col0;
                if (has_res) {
                    if (full_c16) {
                        row16 += esimd::convert<float>(esimd::block_load<bf16, 16>(residual + c_off));
                    } else {
                        for (int c = 0; c < 16; ++c) {
                            if (col0 + c < N) row16[c] += static_cast<float>(residual[c_off + c]);
                        }
                    }
                }
                esimd_simd<bf16, 16> out16 = esimd::convert<bf16>(row16);
                if (full_c16) {
                    esimd::block_store<bf16, 16>(C + c_off, out16);
                } else {
                    for (int c = 0; c < 16; ++c) {
                        if (col0 + c < N) C[c_off + c] = out16[c];
                    }
                }
            }
        }
    }
};

// --- Dual-Tile Horizontal-Fused SwiGLU GEMM ---
// Out[M, N] = SiLU(A[M, K] @ W_gate + b_gate) * (A[M, K] @ W_up + b_up)
// Supports both separate W_gate[K, N], W_up[K, N] (stride_b = N) and
// Aila-style concatenated W_gate_up[K, 2*N] (stride_b = 2*N, W_up = W_gate + N)!
//
// Fast aligned geometry: BM=128, BN=128, BK=32, WG=128 (16x8), TM=8, TN=16:
//   - acc_gate[2] (16 GRFs) + acc_up[2] (16 GRFs) = 32 GRFs -> ZERO SPILL!
//   - SLM double-buffered: A (8192 B) + Bg (8192 B) + Bu (8192 B) = 24,576 B/stage -> 49,152 B (48 KB)!
//   - A loaded ONCE per K-tile and shared across both Gate & Up matmuls!
constexpr int kSBM = 128;
constexpr int kSBN = 128;
constexpr int kSBK = 32;
constexpr int kSWG = 128; // 16 x 8
constexpr int kSBNtiles = kSBN / kDpasN;          // 16
constexpr int kSAStepBytes = kSBM * kDpasK * 2;   // 4096
constexpr int kSABufBytes = kAKsteps * kSAStepBytes;          // 8192
constexpr int kSBBufBytes = kAKsteps * kSBNtiles * kBOpBytes; // 8192
constexpr int kSStageBytes = kSABufBytes + 2 * kSBBufBytes;   // 24576
constexpr int kSSlmBytes = 2 * kSStageBytes;                  // 49152

template <bool HasBias>
SYCL_ESIMD_FUNCTION inline void swiglu_gemm_fast_body(
    sycl::nd_item<1> it,
    const bf16* A, const bf16* W_gate, const bf16* W_up, bf16* Out,
    const bf16* b_gate, const bf16* b_up,
    int N, int K, int stride_b, int grid_n) {
    esimd::slm_init<kSSlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int bm = gid / grid_n;
    const int bn = gid % grid_n;
    const int tid_m = tid / 8; // 0..15
    const int tid_n = tid % 8; // 0..7
    const int nk = K / kSBK;

    const int b_kstep = tid_m >> 3;
    const int b_i_in = tid_m & 7;
    const int b_slm_off = (b_kstep * kSBNtiles + tid_n * 2) * kBOpBytes + b_i_in * 32;
    const int a_load_off = tid_m * 256 + (tid & 1) * 128;

    esimd_simd<uint16_t, 32> a_reg;
    esimd_simd<uint32_t, 16> bg_reg, bu_reg;

    auto stage_load = [&](int kt) SYCL_ESIMD_FUNCTION {
        const int k0 = kt * kSBK;
        a_reg = esimd::block_load<uint16_t, 32>(
            reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(bm * kSBM + tid) * K + k0,
            esimd::overaligned<64>);

        const size_t b_row0 = static_cast<size_t>(k0 + 2 * tid_m) * stride_b + bn * kSBN + tid_n * 16;
        const size_t b_row1 = b_row0 + stride_b;

        esimd_simd<uint16_t, 16> glo =
            esimd::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(W_gate) + b_row0, esimd::overaligned<32>);
        esimd_simd<uint16_t, 16> ghi =
            esimd::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(W_gate) + b_row1, esimd::overaligned<32>);
        bg_reg = esimd::convert<uint32_t>(glo) | (esimd::convert<uint32_t>(ghi) << 16);

        esimd_simd<uint16_t, 16> ulo =
            esimd::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(W_up) + b_row0, esimd::overaligned<32>);
        esimd_simd<uint16_t, 16> uhi =
            esimd::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(W_up) + b_row1, esimd::overaligned<32>);
        bu_reg = esimd::convert<uint32_t>(ulo) | (esimd::convert<uint32_t>(uhi) << 16);
    };

    auto stage_store = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int a_base = buf * kSStageBytes;
        const int bg_base = a_base + kSABufBytes;
        const int bu_base = bg_base + kSBBufBytes;
        esimd::slm_block_store<uint16_t, 16>(a_base + tid * 32, a_reg.template select<16, 1>(0).read());
        esimd::slm_block_store<uint16_t, 16>(a_base + kSAStepBytes + tid * 32, a_reg.template select<16, 1>(16).read());

        esimd::slm_block_store<uint32_t, 8>(bg_base + b_slm_off, bg_reg.template select<8, 1>(0).read());
        esimd::slm_block_store<uint32_t, 8>(bg_base + b_slm_off + kBOpBytes, bg_reg.template select<8, 1>(8).read());

        esimd::slm_block_store<uint32_t, 8>(bu_base + b_slm_off, bu_reg.template select<8, 1>(0).read());
        esimd::slm_block_store<uint32_t, 8>(bu_base + b_slm_off + kBOpBytes, bu_reg.template select<8, 1>(8).read());
    };

    esimd_simd<float, 64> g0(0.0f), g1(0.0f), u0(0.0f), u1(0.0f);

    auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
        const int a_base = cur * kSStageBytes;
        const int bg_base = a_base + kSABufBytes;
        const int bu_base = bg_base + kSBBufBytes;
#pragma unroll
        for (int kstep = 0; kstep < kAKsteps; ++kstep) {
            esimd_simd<bf16, 64> a_half =
                esimd::slm_block_load<bf16, 64>(a_base + kstep * kSAStepBytes + a_load_off);
            const int t0 = (kstep * kSBNtiles + tid_n * 2 + 0) * kBOpBytes;
            const int t1 = (kstep * kSBNtiles + tid_n * 2 + 1) * kBOpBytes;
            esimd_simd<bf16, 128> bg0 = esimd::slm_block_load<bf16, 128>(bg_base + t0);
            esimd_simd<bf16, 128> bg1 = esimd::slm_block_load<bf16, 128>(bg_base + t1);
            esimd_simd<bf16, 128> bu0 = esimd::slm_block_load<bf16, 128>(bu_base + t0);
            esimd_simd<bf16, 128> bu1 = esimd::slm_block_load<bf16, 128>(bu_base + t1);
            g0 = esimd::xmx::dpasw<8, 8, float>(g0, bg0, a_half);
            g1 = esimd::xmx::dpasw<8, 8, float>(g1, bg1, a_half);
            u0 = esimd::xmx::dpasw<8, 8, float>(u0, bu0, a_half);
            u1 = esimd::xmx::dpasw<8, 8, float>(u1, bu1, a_half);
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

    const int col0 = bn * kSBN + tid_n * 16;
    esimd_simd<float, 16> bg_v(0.0f), bu_v(0.0f);
    if constexpr (HasBias) {
        bg_v = esimd::convert<float>(esimd::block_load<bf16, 16>(b_gate + col0));
        bu_v = esimd::convert<float>(esimd::block_load<bf16, 16>(b_up + col0));
    }

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        esimd_simd<float, 16> gv, uv;
        gv.template select<8, 1>(0) = g0.template select<8, 1>(m * 8);
        gv.template select<8, 1>(8) = g1.template select<8, 1>(m * 8);
        uv.template select<8, 1>(0) = u0.template select<8, 1>(m * 8);
        uv.template select<8, 1>(8) = u1.template select<8, 1>(m * 8);
        if constexpr (HasBias) {
            gv += bg_v;
            uv += bu_v;
        }
        esimd_simd<float, 16> out_f = (gv / (1.0f + esimd::exp(-gv))) * uv;
        const size_t c_off = static_cast<size_t>(bm * kSBM + tid_m * 8 + m) * N + col0;
        esimd::block_store<bf16, 16>(Out + c_off, esimd::convert<bf16>(out_f));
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

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        swiglu_gemm_fast_body<false>(it, A, W_gate, W_up, Out, nullptr, nullptr, N, K, stride_b, grid_n);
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

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        swiglu_gemm_fast_body<true>(it, A, W_gate, W_up, Out, b_gate, b_up, N, K, stride_b, grid_n);
    }
};

// Boundary-guarded ESIMD XMX dpasw<8,8> Dual-Tile SwiGLU Tail Kernel (arbitrary M, N, K):
// BM=64, BN=64, BK=32, WG=32 (8x4), SLM = 2*(4096 + 4096 + 4096) = 24,576 B.
constexpr int kSTStageBytes = kTABufBytes + 2 * kTBBufBytes; // 12288
constexpr int kSTSlmBytes = 2 * kSTStageBytes;               // 24576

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
        const int grid_n = (N + kTBN - 1) / kTBN;
        const int bm = gid / grid_n;
        const int bn = gid % grid_n;
        const int tid_m = tid / 4;
        const int tid_n = tid % 4;
        const int m_base = bm * kTBM;
        const int n_base = bn * kTBN;
        const int nk = (K + kTBK - 1) / kTBK;

        const int b_i = tid >> 1;
        const int b_half = tid & 1;
        const int b_kstep = b_i >> 3;
        const int b_i_in = b_i & 7;
        const int b_tile_base = (b_kstep * kTBNtiles + b_half * 4) * kBOpBytes + b_i_in * 32;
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
            const int bg_base = a_base + kTABufBytes;
            const int bu_base = bg_base + kTBBufBytes;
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
            esimd::slm_block_store<uint16_t, 32>(a_base + kTAStepBytes + tid * 64, ak1);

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
                    esimd::slm_block_load<bf16, 64>(a_base + kstep * kTAStepBytes + a_load_off);
                const int t0 = (kstep * kTBNtiles + tid_n * 2 + 0) * kBOpBytes;
                const int t1 = (kstep * kTBNtiles + tid_n * 2 + 1) * kBOpBytes;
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
    if (B.layout == BLayout::RowMajor && B.dtype != DType::BF16) {
        throw AurexException("gemm_bf16 RowMajor B must be BF16");
    }
    if (A.shape[1] != B.shape[0] || C.shape[0] != A.shape[0] || C.shape[1] != B.shape[1]) {
        throw AurexException("gemm_bf16 dimension mismatch");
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
    }
}

void launch_swiglu_internal(Context& ctx, const bf16* A, const bf16* Wg, const bf16* Wu,
                            bf16* Out, const bf16* bg, const bf16* bu,
                            int M, int N, int K, int stride_b) {
    const bool has_bias = (bg != nullptr && bu != nullptr);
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
    const int grid_m = (M + kTBM - 1) / kTBM;
    const int grid_n = (N + kTBN - 1) / kTBN;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kTWG),
                                 sycl::range<1>(kTWG));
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
    validate_bf16_gemm(A, B, C, epi, bias, residual);
    const int64_t M = A.shape[0];
    const int64_t K = A.shape[1];
    const int64_t N = B.shape[1];
    const bool aligned_fast = (M % kBM == 0) && (N % kBN == 0) && (K % kBK == 0);
    const bool wide_s2_grf256 = (B.layout == BLayout::RowMajor) && (M >= 2048) && (N >= 2048) &&
                                (M % 256 == 0) && (N % 128 == 0) && (K % 32 == 0);

    if (B.layout == BLayout::Btile192) {
        if (!aligned_fast) {
            throw AurexException("gemm_bf16 Btile192 requires M%256==0, N%192==0, K%32==0");
        }
        dispatch_fast_eager<2>(ctx, A, B, C, epi, bias, residual);
        return;
    }

    if (wide_s2_grf256) {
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
        A.dtype != DType::BF16 || W_gate.dtype != DType::BF16 ||
        W_up.dtype != DType::BF16 || Out.dtype != DType::BF16) {
        throw AurexException("swiglu_gemm_bf16 requires valid BF16 A, W_gate, W_up, Out");
    }
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(W_gate.shape[1]);
    if (W_gate.shape[0] != K || W_up.shape[0] != K || W_up.shape[1] != N ||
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
    if (W_gate_up.shape[0] != K || W_gate_up.shape[1] != 2 * N || Out.shape[0] != M) {
        throw AurexException("swiglu_gemm_packed_bf16 requires W_gate_up[K, 2*N]");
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
    validate_bf16_gemm(A, B, C, epi, bias, residual);
    const int64_t M = A.shape[0];
    const int64_t K = A.shape[1];
    const int64_t N = B.shape[1];
    const bool aligned_fast = (M % kBM == 0) && (N % kBN == 0) && (K % kBK == 0);
    const bool wide_s2_grf256 = (B.layout == BLayout::RowMajor) && (M >= 2048) && (N >= 2048) &&
                                (M % 256 == 0) && (N % 128 == 0) && (K % 32 == 0);

    if (B.layout == BLayout::Btile192) {
        if (!aligned_fast) {
            throw AurexException("gemm_bf16 Btile192 requires M%256==0, N%192==0, K%32==0");
        }
        dispatch_fast_l0<2>(ctx, cmd_list, A, B, C, epi, bias, residual);
        return std::string("gemm_bf16_esimd_btile192_dpasw[") + epilogue_name(epi) + "]";
    }

    if (wide_s2_grf256) {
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

std::string append_swiglu_gemm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& A,
                                       const TensorView& W_gate,
                                       const TensorView& W_up,
                                       const TensorView& Out,
                                       const TensorView* bias_gate,
                                       const TensorView* bias_up) {
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(W_gate.shape[1]);
    const int stride_b = N;
    const bf16* a_ptr = A.ptr<bf16>();
    const bf16* wg_ptr = W_gate.ptr<bf16>();
    const bf16* wu_ptr = W_up.ptr<bf16>();
    bf16* o_ptr = Out.ptr<bf16>();
    const bf16* bg_ptr = (bias_gate && bias_gate->valid()) ? bias_gate->ptr<bf16>() : nullptr;
    const bf16* bu_ptr = (bias_up && bias_up->valid()) ? bias_up->ptr<bf16>() : nullptr;
    const bool has_bias = (bg_ptr != nullptr && bu_ptr != nullptr);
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
    const uint32_t grid_m = static_cast<uint32_t>((M + kTBM - 1) / kTBM);
    const uint32_t grid_n = static_cast<uint32_t>((N + kTBN - 1) / kTBN);
    ze_check(zeKernelSetGroupSize(zk, kTWG, 1, 1), "setGroupSize(swiglu_tail)");
    ze_group_count_t d{grid_m * grid_n, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(swiglu_tail)");
    return "swiglu_gemm_bf16_esimd_tail";
}

} // namespace detail
} // namespace aurex
