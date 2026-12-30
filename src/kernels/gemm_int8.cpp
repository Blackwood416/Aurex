#include "aurex/ops.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstdint>
#include <string>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
namespace exp_esimd = sycl::ext::intel::experimental::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

namespace {

// P13 winning int8 full-wave geometry (docs/97, C0344):
// BM=256, BN=192, BK=64, TM=16, TN=24, WG=128 (32 WGs on S1 = 1.0 full wave, 8 barriers, SLM=57,344 B).
constexpr int kBM = 256;
constexpr int kBN = 192;
constexpr int kBK = 64;
constexpr int kTM = 16;
constexpr int kTN = 24;
constexpr int kDpasM = 8;
constexpr int kDpasN = 8;
constexpr int kDpasK = 32;
constexpr int kTmHalves = kTM / kDpasM;   // 2
constexpr int kNacc = kTN / kDpasN;       // 3
constexpr int kThreadsM = kBM / kTM;      // 16
constexpr int kThreadsN = kBN / kTN;      // 8
constexpr int kWG = kThreadsM * kThreadsN; // 128
constexpr int kAKsteps = kBK / kDpasK;    // 2
constexpr int kBNtiles = kBN / kDpasN;    // 24
constexpr int kARowBytes = kDpasK;        // 32
constexpr int kAStepBytes = kBM * kARowBytes; // 8192
constexpr int kABufBytes = kAKsteps * kAStepBytes; // 16384
constexpr int kBOpBytes = kDpasK * kDpasN;         // 256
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
SYCL_ESIMD_FUNCTION inline void apply_int8_epilogue_and_store(
    esimd_simd<int32_t, 16>& row16,
    esimd_simd<int32_t, 8>& row8,
    int32_t* C, const int32_t* bias, const int32_t* residual,
    size_t c_off, int col0) {
    if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasResidualAdd) {
        row16 += esimd::block_load<int32_t, 16>(bias + col0);
        row8 += esimd::block_load<int32_t, 8>(bias + col0 + 16);
    }
    if constexpr (Epi == EpilogueKind::ResidualAdd ||
                  Epi == EpilogueKind::BiasResidualAdd) {
        row16 += esimd::block_load<int32_t, 16>(residual + c_off);
        row8 += esimd::block_load<int32_t, 8>(residual + c_off + 16);
    }
    esimd::block_store<int32_t, 16>(C + c_off, row16);
    esimd::block_store<int32_t, 8>(C + c_off + 16, row8);
}

template <int Prepack, EpilogueKind Epi>
SYCL_ESIMD_FUNCTION inline void int8_gemm_fast_body(
    sycl::nd_item<1> it,
    const int8_t* A, const void* B_raw, int32_t* C,
    const int32_t* bias, const int32_t* residual,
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

    esimd_simd<int8_t, 128> a_reg;
    esimd_simd<int32_t, 24> b_reg;

    const int b_q4 = tid_m;
    const int b_kstep = b_q4 >> 3;
    const int b_q_in = b_q4 & 7;
    const int b_slm_base0 = (b_kstep * kBNtiles + tid_n * 2) * kBOpBytes + b_q_in * 32;
    const int b_slm_base2 = (b_kstep * kBNtiles + 16 + tid_n) * kBOpBytes + b_q_in * 32;

    auto stage_load = [&](int kt) SYCL_ESIMD_FUNCTION {
        const int k0 = kt * kBK;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = tid * 2 + r;
            a_reg.template select<64, 1>(r * 64) = esimd::block_load<int8_t, 64>(
                A + static_cast<size_t>(bm * kBM + row) * K + k0,
                esimd::overaligned<64>);
        }
        if constexpr (Prepack == 2) {
            const int32_t* Bp = static_cast<const int32_t*>(B_raw);
            const int32_t* bsrc = Bp + static_cast<size_t>(bn * nk + kt) * (kBBufBytes / 4);
            b_reg.template select<16, 1>(0) =
                esimd::block_load<int32_t, 16>(bsrc + tid * 16, esimd::overaligned<64>);
            b_reg.template select<8, 1>(16) =
                esimd::block_load<int32_t, 8>(bsrc + 2048 + tid * 8, esimd::overaligned<32>);
        } else {
            const uint8_t* bsrc = static_cast<const uint8_t*>(B_raw) +
                                  static_cast<size_t>(k0 + 4 * b_q4) * N + bn * kBN;
            esimd_simd<uint8_t, 24> r0, r1, r2, r3;
            r0.template select<16, 1>(0) = esimd::block_load<uint8_t, 16>(bsrc + tid_n * 16);
            r0.template select<8, 1>(16) = esimd::block_load<uint8_t, 8>(bsrc + 128 + tid_n * 8);
            r1.template select<16, 1>(0) = esimd::block_load<uint8_t, 16>(bsrc + N + tid_n * 16);
            r1.template select<8, 1>(16) = esimd::block_load<uint8_t, 8>(bsrc + N + 128 + tid_n * 8);
            r2.template select<16, 1>(0) = esimd::block_load<uint8_t, 16>(bsrc + 2 * N + tid_n * 16);
            r2.template select<8, 1>(16) = esimd::block_load<uint8_t, 8>(bsrc + 2 * N + 128 + tid_n * 8);
            r3.template select<16, 1>(0) = esimd::block_load<uint8_t, 16>(bsrc + 3 * N + tid_n * 16);
            r3.template select<8, 1>(16) = esimd::block_load<uint8_t, 8>(bsrc + 3 * N + 128 + tid_n * 8);
            b_reg = esimd::convert<int32_t>(r0) | (esimd::convert<int32_t>(r1) << 8) |
                    (esimd::convert<int32_t>(r2) << 16) | (esimd::convert<int32_t>(r3) << 24);
        }
    };

    auto stage_store = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int a_base = buf * kStageBytes;
        const int b_base = a_base + kABufBytes;
        esimd_simd<int8_t, 64> a_k0, a_k1;
        a_k0.template select<32, 1>(0) = a_reg.template select<32, 1>(0);
        a_k0.template select<32, 1>(32) = a_reg.template select<32, 1>(64);
        a_k1.template select<32, 1>(0) = a_reg.template select<32, 1>(32);
        a_k1.template select<32, 1>(32) = a_reg.template select<32, 1>(96);
        esimd::slm_block_store<int8_t, 64>(a_base + slm_tid * 64, a_k0);
        esimd::slm_block_store<int8_t, 64>(a_base + kAStepBytes + slm_tid * 64, a_k1);
        if constexpr (Prepack == 2) {
            esimd::slm_block_store<int32_t, 16>(b_base + tid * 64,
                                                b_reg.template select<16, 1>(0).read());
            esimd::slm_block_store<int32_t, 8>(b_base + 8192 + tid * 32,
                                               b_reg.template select<8, 1>(16).read());
        } else {
            esimd::slm_block_store<int32_t, 8>(b_base + b_slm_base0,
                                               b_reg.template select<8, 1>(0).read());
            esimd::slm_block_store<int32_t, 8>(b_base + b_slm_base0 + kBOpBytes,
                                               b_reg.template select<8, 1>(8).read());
            esimd::slm_block_store<int32_t, 8>(b_base + b_slm_base2,
                                               b_reg.template select<8, 1>(16).read());
        }
    };

    esimd_simd<int32_t, kDpasM * kDpasN> acc[kTmHalves][kNacc];
#pragma unroll
    for (int h = 0; h < kTmHalves; ++h)
#pragma unroll
        for (int i = 0; i < kNacc; ++i) acc[h][i] = 0;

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
            esimd_simd<int8_t, kDpasM * kDpasK> a_op_both =
                esimd::slm_block_load<int8_t, kDpasM * kDpasK>(
                    a_base + kstep * kAStepBytes + a_load_off);
#pragma unroll
            for (int i = 0; i < kNacc; ++i) {
                esimd_simd<int8_t, kDpasK * kDpasN> b_op =
                    esimd::slm_block_load<int8_t, kDpasK * kDpasN>(
                        b_base + (kstep * kBNtiles + tid_n * kNacc + i) * kBOpBytes);
                acc[0][i] = esimd::xmx::dpasw<8, kDpasN, int32_t>(
                    acc[0][i], b_op, a_op_both.template select<128, 1>(0).read());
                acc[1][i] = esimd::xmx::dpasw<8, kDpasN, int32_t>(
                    acc[1][i], b_op, a_op_both.template select<128, 1>(128).read());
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
            esimd_simd<int8_t, kDpasM * kDpasK> a_op_both =
                esimd::slm_block_load<int8_t, kDpasM * kDpasK>(
                    a_base + kstep * kAStepBytes + a_load_off);
#pragma unroll
            for (int i = 0; i < kNacc; ++i) {
                esimd_simd<int8_t, kDpasK * kDpasN> b_op =
                    esimd::slm_block_load<int8_t, kDpasK * kDpasN>(
                        b_base + (kstep * kBNtiles + tid_n * kNacc + i) * kBOpBytes);
                acc[0][i] = esimd::xmx::dpasw<8, kDpasN, int32_t>(
                    acc[0][i], b_op, a_op_both.template select<128, 1>(0).read());
                acc[1][i] = esimd::xmx::dpasw<8, kDpasN, int32_t>(
                    acc[1][i], b_op, a_op_both.template select<128, 1>(128).read());
            }
        }
    }

    const int col0 = bn * kBN + tid_n * kTN;
#pragma unroll
    for (int h = 0; h < kTmHalves; ++h) {
#pragma unroll
        for (int m = 0; m < kDpasM; ++m) {
            esimd_simd<int32_t, 16> row16;
            row16.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
            row16.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
            esimd_simd<int32_t, 8> row8 = acc[h][2].template select<8, 1>(m * 8);
            const size_t c_off =
                static_cast<size_t>(bm * kBM + tid_m * kTM + h * kDpasM + m) * N + col0;
            apply_int8_epilogue_and_store<Epi>(row16, row8, C, bias, residual, c_off, col0);
        }
    }
}

template <int Prepack>
struct Int8GemmFastNone {
    const int8_t* A;
    const void* B;
    int32_t* C;
    int N;
    int K;
    int grid_n;
    int swizzle;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        int8_gemm_fast_body<Prepack, EpilogueKind::None>(
            it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle);
    }
};

template <int Prepack>
struct Int8GemmFastBias {
    const int8_t* A;
    const void* B;
    int32_t* C;
    const int32_t* bias;
    int N;
    int K;
    int grid_n;
    int swizzle;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        int8_gemm_fast_body<Prepack, EpilogueKind::Bias>(
            it, A, B, C, bias, nullptr, N, K, grid_n, swizzle);
    }
};

template <int Prepack>
struct Int8GemmFastRes {
    const int8_t* A;
    const void* B;
    int32_t* C;
    const int32_t* residual;
    int N;
    int K;
    int grid_n;
    int swizzle;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        int8_gemm_fast_body<Prepack, EpilogueKind::ResidualAdd>(
            it, A, B, C, nullptr, residual, N, K, grid_n, swizzle);
    }
};

template <int Prepack>
struct Int8GemmFastBiasRes {
    const int8_t* A;
    const void* B;
    int32_t* C;
    const int32_t* bias;
    const int32_t* residual;
    int N;
    int K;
    int grid_n;
    int swizzle;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        int8_gemm_fast_body<Prepack, EpilogueKind::BiasResidualAdd>(
            it, A, B, C, bias, residual, N, K, grid_n, swizzle);
    }
};

// --- Wide / Non-192-Aligned GRF=256 Multi-Resident ESIMD int8 GEMM ---
// Geometry: BM=256, BN=128, BK=64, WG=32 (8x4), TM=32, TN=32, SLM=49,152 B (48 KB -> 2 WGs/DSS!)
// Covers 512x4096x4096, 1024x4096x4096, 2048x2304x512, etc.
constexpr int kI8G2BM = 256;
constexpr int kI8G2BN = 128;
constexpr int kI8G2BK = 64;
constexpr int kI8G2WG = 32; // 8 x 4
constexpr int kI8G2BNtiles = kI8G2BN / kDpasN; // 16
constexpr int kI8G2AStepBytes = kI8G2BM * kDpasK;          // 8192
constexpr int kI8G2ABufBytes = kAKsteps * kI8G2AStepBytes; // 16384
constexpr int kI8G2BBufBytes = kAKsteps * kI8G2BNtiles * kBOpBytes; // 8192
constexpr int kI8G2StageBytes = kI8G2ABufBytes + kI8G2BBufBytes;    // 24576
constexpr int kI8G2SlmBytes = 2 * kI8G2StageBytes;                  // 49152

inline int choose_swizzle_i8_grf256(int grid_m, int grid_n) noexcept {
    if (grid_m * grid_n < 32 || grid_n < 8) return 1;
    if ((grid_m % 8 == 0) && grid_n >= 16) return 8;
    if ((grid_m % 4 == 0) && grid_n >= 8) return 4;
    if (grid_m % 2 == 0) return 2;
    return 1;
}

template <EpilogueKind Epi>
SYCL_ESIMD_FUNCTION inline void int8_gemm_grf256_body(
    sycl::nd_item<1> it,
    const int8_t* A, const int8_t* B, int32_t* C,
    const int32_t* bias, const int32_t* residual,
    int N, int K, int grid_n, int swizzle) {
    esimd::slm_init<kI8G2SlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int swz_band = swizzle * grid_n;
    const int bm = (swizzle == 1) ? (gid / grid_n) : ((gid / swz_band) * swizzle + (gid % swz_band) % swizzle);
    const int bn = (swizzle == 1) ? (gid % grid_n) : ((gid % swz_band) / swizzle);
    const int tid_m = tid >> 2;    // 0..7
    const int tid_n = tid & 3;     // 0..3
    const int lane_half = tid & 1; // 0..1
    const int nk = K / kI8G2BK;

    // Raw staging registers (ZERO ALU in stage_load -> full async overlap with 32 dpasw!):
    // BK=64 single-barrier-per-64K -> only half the barriers!
    esimd_simd<int8_t, 64> a_reg[8];
    esimd_simd<uint8_t, 64> b_q0, b_q1, b_q2, b_q3;

    const int b_q = tid >> 1;      // 0..15 k-quad
    const int b_half = tid & 1;    // 0 -> cols 0..63, 1 -> cols 64..127
    const int b_kstep = b_q >> 3;
    const int b_q_in = b_q & 7;
    const int a_slm_lo_off = ((tid >> 2) * 2 + 0) * 512 + (tid & 3) * 128;
    const int a_slm_hi_off = ((tid >> 2) * 2 + 1) * 512 + (tid & 3) * 128;
    const int b_tile_base = (b_kstep * kI8G2BNtiles + b_half * 8) * kBOpBytes + b_q_in * 32;
    const int a_read_off = (tid_m * 2 + lane_half) * 512;

    const int8_t* a_gbase = A + static_cast<size_t>(bm * kI8G2BM + tid * 8) * K;
    const uint8_t* b_gbase = reinterpret_cast<const uint8_t*>(B) + bn * kI8G2BN + b_half * 64;

    auto stage_load = [&](int kt) SYCL_ESIMD_FUNCTION {
        const int k0 = kt * kI8G2BK;
        const int8_t* ap = a_gbase + k0;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            a_reg[r] = esimd::block_load<int8_t, 64>(ap + static_cast<size_t>(r) * K, esimd::overaligned<64>);
        }
        const uint8_t* bp = b_gbase + static_cast<size_t>(k0 + 4 * b_q) * N;
        b_q0 = esimd::block_load<uint8_t, 64>(bp, esimd::overaligned<64>);
        b_q1 = esimd::block_load<uint8_t, 64>(bp + N, esimd::overaligned<64>);
        b_q2 = esimd::block_load<uint8_t, 64>(bp + 2 * N, esimd::overaligned<64>);
        b_q3 = esimd::block_load<uint8_t, 64>(bp + 3 * N, esimd::overaligned<64>);
    };

    auto stage_store = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int a_base = buf * kI8G2StageBytes;
        const int b_base = a_base + kI8G2ABufBytes;
#pragma unroll
        for (int kstep = 0; kstep < 2; ++kstep) {
            esimd_simd<int8_t, 128> lo4, hi4;
            const int k_off = kstep * 32;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                lo4.template select<32, 1>(r * 32) = a_reg[r].template select<32, 1>(k_off);
                hi4.template select<32, 1>(r * 32) = a_reg[r + 4].template select<32, 1>(k_off);
            }
            esimd::slm_block_store<int8_t, 128>(a_base + kstep * kI8G2AStepBytes + a_slm_lo_off, lo4);
            esimd::slm_block_store<int8_t, 128>(a_base + kstep * kI8G2AStepBytes + a_slm_hi_off, hi4);
        }
        esimd_simd<uint8_t, 256> b_pack;
        b_pack.template select<64, 4>(0) = b_q0;
        b_pack.template select<64, 4>(1) = b_q1;
        b_pack.template select<64, 4>(2) = b_q2;
        b_pack.template select<64, 4>(3) = b_q3;
        esimd_simd<int32_t, 64> b32 = b_pack.template bit_cast_view<int32_t>();
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            esimd::slm_block_store<int32_t, 8>(
                b_base + b_tile_base + t * kBOpBytes,
                b32.template select<8, 1>(t * 8).read());
        }
    };

    esimd_simd<int32_t, 64> acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0;

    auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
        const int a_base = cur * kI8G2StageBytes;
        const int b_base = a_base + kI8G2ABufBytes;
#pragma unroll
        for (int kstep = 0; kstep < kAKsteps; ++kstep) {
            esimd_simd<int8_t, 256> a01 =
                esimd::slm_block_load<int8_t, 256>(a_base + kstep * kI8G2AStepBytes + a_read_off);
            esimd_simd<int8_t, 256> a23 =
                esimd::slm_block_load<int8_t, 256>(a_base + kstep * kI8G2AStepBytes + a_read_off + 256);
            esimd_simd<int8_t, 128> a0 = a01.template select<128, 1>(0);
            esimd_simd<int8_t, 128> a1 = a01.template select<128, 1>(128);
            esimd_simd<int8_t, 128> a2 = a23.template select<128, 1>(0);
            esimd_simd<int8_t, 128> a3 = a23.template select<128, 1>(128);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                esimd_simd<int8_t, 256> b_op = esimd::slm_block_load<int8_t, 256>(
                    b_base + (kstep * kI8G2BNtiles + tid_n * 4 + i) * kBOpBytes);
                acc[0][i] = esimd::xmx::dpasw<8, 8, int32_t>(acc[0][i], b_op, a0);
                acc[1][i] = esimd::xmx::dpasw<8, 8, int32_t>(acc[1][i], b_op, a1);
                acc[2][i] = esimd::xmx::dpasw<8, 8, int32_t>(acc[2][i], b_op, a2);
                acc[3][i] = esimd::xmx::dpasw<8, 8, int32_t>(acc[3][i], b_op, a3);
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

    const int col0 = bn * kI8G2BN + tid_n * 32;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            esimd_simd<int32_t, 16> r0, r1;
            r0.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
            r0.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
            r1.template select<8, 1>(0) = acc[h][2].template select<8, 1>(m * 8);
            r1.template select<8, 1>(8) = acc[h][3].template select<8, 1>(m * 8);
            const size_t c_off = static_cast<size_t>(bm * kI8G2BM + tid_m * 32 + h * 8 + m) * N + col0;
            if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasResidualAdd) {
                r0 += esimd::block_load<int32_t, 16>(bias + col0);
                r1 += esimd::block_load<int32_t, 16>(bias + col0 + 16);
            }
            if constexpr (Epi == EpilogueKind::ResidualAdd || Epi == EpilogueKind::BiasResidualAdd) {
                r0 += esimd::block_load<int32_t, 16>(residual + c_off);
                r1 += esimd::block_load<int32_t, 16>(residual + c_off + 16);
            }
            esimd::block_store<int32_t, 16>(C + c_off, r0);
            esimd::block_store<int32_t, 16>(C + c_off + 16, r1);
        }
    }
}

struct Int8GemmGrf256None {
    const int8_t* A;
    const int8_t* B;
    int32_t* C;
    int N;
    int K;
    int grid_n;
    int swizzle;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        int8_gemm_grf256_body<EpilogueKind::None>(it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle);
    }
};

// High-performance boundary-guarded ESIMD XMX dpasw<8,8> tiled tail kernel for int8 GEMM.
// Geometry: BM=64, BN=64, BK=64, WG=32 (8x4), TM=8, TN=16, SLM=16,384 B. Exact int32 match!
constexpr int kI8TBM = 64;
constexpr int kI8TBN = 64;
constexpr int kI8TBK = 64;
constexpr int kI8TWG = 32;
constexpr int kI8TAKsteps = kI8TBK / kDpasK;          // 2
constexpr int kI8TBNtiles = kI8TBN / kDpasN;          // 8
constexpr int kI8TAStepBytes = kI8TBM * kDpasK;       // 2048
constexpr int kI8TABufBytes = kI8TAKsteps * kI8TAStepBytes;      // 4096
constexpr int kI8TBBufBytes = kI8TAKsteps * kI8TBNtiles * kBOpBytes; // 4096
constexpr int kI8TStageBytes = kI8TABufBytes + kI8TBBufBytes;    // 8192
constexpr int kI8TSlmBytes = 2 * kI8TStageBytes;                 // 16384

// Fast GRF=256 narrow-M INT8 GEMM (M%64==0, N%64==0, K%64==0):
// 64x64 BK=64, WG=32 (8x4, TM=8, TN=16), 16 KB SLM -> 2 WGs/Xe-core, split-barrier + double-buffered prefetch.
struct Int8Gemm64x64FastNone {
    const int8_t* A;
    const int8_t* B;
    int32_t* C;
    int N;
    int K;
    int grid_n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kI8TSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int bm = gid / grid_n;
        const int bn = gid % grid_n;
        const int tid_m = tid >> 2; // 0..7
        const int tid_n = tid & 3;  // 0..3
        const int m_base = bm * kI8TBM;
        const int n_base = bn * kI8TBN;
        const int nk = K >> 6; // K / 64

        const int b_q = tid >> 1;      // 0..15 k-quads (64 K / 4)
        const int b_half = tid & 1;    // 0..1 (32 cols each)
        const int b_kstep = b_q >> 3;  // 0..1
        const int b_q_in = b_q & 7;    // 0..7
        const int b_tile_base =
            kI8TABufBytes + (b_kstep * kI8TBNtiles + b_half * 4) * kBOpBytes + b_q_in * 32;
        const int a_load_off = tid_m * 256 + (tid & 1) * 128;

        const size_t k_stride = static_cast<size_t>(K);
        const size_t n_stride = static_cast<size_t>(N);
        const int8_t* ap = A + static_cast<size_t>(m_base + tid * 2) * k_stride;

        const uint8_t* bp_init =
            reinterpret_cast<const uint8_t*>(B) + static_cast<size_t>(4 * b_q) * n_stride +
            n_base + b_half * 32;
        esimd_simd<uint64_t, 4> bp_vec;
        bp_vec[0] = reinterpret_cast<uint64_t>(bp_init);
        bp_vec[1] = reinterpret_cast<uint64_t>(bp_init + n_stride);
        bp_vec[2] = reinterpret_cast<uint64_t>(bp_init + 2 * n_stride);
        bp_vec[3] = reinterpret_cast<uint64_t>(bp_init + 3 * n_stride);
        const uint64_t b_step_bytes = static_cast<uint64_t>(static_cast<uint32_t>(kI8TBK * N));

        constexpr esimd::properties props_a64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_b32{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<int8_t, 64> a0_r0, a0_r1, a1_r0, a1_r1;
        esimd_simd<uint8_t, 32> b0_0, b0_1, b0_2, b0_3;
        esimd_simd<uint8_t, 32> b1_0, b1_1, b1_2, b1_3;

        auto load_stage = [&](esimd_simd<int8_t, 64>& ar0, esimd_simd<int8_t, 64>& ar1,
                              esimd_simd<uint8_t, 32>& br0, esimd_simd<uint8_t, 32>& br1,
                              esimd_simd<uint8_t, 32>& br2, esimd_simd<uint8_t, 32>& br3) SYCL_ESIMD_FUNCTION {
            ar0 = esimd::block_load<int8_t, 64>(ap, props_a64);
            ar1 = esimd::block_load<int8_t, 64>(ap + k_stride, props_a64);
            ap += kI8TBK;
            br0 = esimd::block_load<uint8_t, 32>(reinterpret_cast<const uint8_t*>(static_cast<uint64_t>(bp_vec[0])), props_b32);
            br1 = esimd::block_load<uint8_t, 32>(reinterpret_cast<const uint8_t*>(static_cast<uint64_t>(bp_vec[1])), props_b32);
            br2 = esimd::block_load<uint8_t, 32>(reinterpret_cast<const uint8_t*>(static_cast<uint64_t>(bp_vec[2])), props_b32);
            br3 = esimd::block_load<uint8_t, 32>(reinterpret_cast<const uint8_t*>(static_cast<uint64_t>(bp_vec[3])), props_b32);
            bp_vec += b_step_bytes;
        };

        auto store_stage = [&](int buf,
                               esimd_simd<int8_t, 64>& ar0, esimd_simd<int8_t, 64>& ar1,
                               esimd_simd<uint8_t, 32>& br0, esimd_simd<uint8_t, 32>& br1,
                               esimd_simd<uint8_t, 32>& br2, esimd_simd<uint8_t, 32>& br3) SYCL_ESIMD_FUNCTION {
            const int base = buf * kI8TStageBytes;
            esimd_simd<int8_t, 64> ak0, ak1;
            ak0.template select<32, 1>(32) = ar1.template select<32, 1>(0);
            ak0.template select<32, 1>(0)  = ar0.template select<32, 1>(0);
            ak1.template select<32, 1>(32) = ar1.template select<32, 1>(32);
            ak1.template select<32, 1>(0)  = ar0.template select<32, 1>(32);
            esimd::slm_block_store<int8_t, 64>(base + tid * 64, ak0);
            esimd::slm_block_store<int8_t, 64>(base + kI8TAStepBytes + tid * 64, ak1);

            esimd_simd<uint8_t, 128> bp;
            bp.template select<32, 4>(0) = br0;
            bp.template select<32, 4>(1) = br1;
            bp.template select<32, 4>(2) = br2;
            bp.template select<32, 4>(3) = br3;
            esimd_simd<int32_t, 32> b32 = bp.template bit_cast_view<int32_t>();
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                esimd::slm_block_store<int32_t, 8>(
                    base + b_tile_base + t * kBOpBytes,
                    b32.template select<8, 1>(t * 8).read());
            }
        };

        esimd_simd<int32_t, 64> acc0(0);
        esimd_simd<int32_t, 64> acc1(0);

        auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
            const int base = cur * kI8TStageBytes;
            const int b_base = base + kI8TABufBytes;
#pragma unroll
            for (int kstep = 0; kstep < kI8TAKsteps; ++kstep) {
                esimd_simd<int8_t, 128> a_half =
                    esimd::slm_block_load<int8_t, 128>(base + kstep * kI8TAStepBytes + a_load_off);
                esimd_simd<int8_t, 256> b0 = esimd::slm_block_load<int8_t, 256>(
                    b_base + (kstep * kI8TBNtiles + tid_n * 2 + 0) * kBOpBytes);
                esimd_simd<int8_t, 256> b1 = esimd::slm_block_load<int8_t, 256>(
                    b_base + (kstep * kI8TBNtiles + tid_n * 2 + 1) * kBOpBytes);
                acc0 = esimd::xmx::dpasw<8, 8, int32_t>(acc0, b0, a_half);
                acc1 = esimd::xmx::dpasw<8, 8, int32_t>(acc1, b1, a_half);
            }
        };

        auto fence_sig = []() SYCL_ESIMD_FUNCTION {
            esimd::fence<esimd::memory_kind::local, esimd::fence_flush_op::none, esimd::fence_scope::group>();
            exp_esimd::split_barrier<exp_esimd::split_barrier_action::signal>();
        };
        auto sbar_wait = []() SYCL_ESIMD_FUNCTION {
            exp_esimd::split_barrier<exp_esimd::split_barrier_action::wait>();
        };

        load_stage(a0_r0, a0_r1, b0_0, b0_1, b0_2, b0_3);
        store_stage(0, a0_r0, a0_r1, b0_0, b0_1, b0_2, b0_3);
        fence_sig();
        if (nk > 1) load_stage(a1_r0, a1_r1, b1_0, b1_1, b1_2, b1_3);
        if (nk > 2) load_stage(a0_r0, a0_r1, b0_0, b0_1, b0_2, b0_3);
        sbar_wait();

        if (nk == 1) {
            compute_stage(0);
        } else {
            int kt = 0;
            for (; kt + 1 < nk - 2; kt += 2) {
                store_stage(1, a1_r0, a1_r1, b1_0, b1_1, b1_2, b1_3);
                compute_stage(0);
                fence_sig();
                if (kt + 3 < nk) load_stage(a1_r0, a1_r1, b1_0, b1_1, b1_2, b1_3);
                sbar_wait();

                store_stage(0, a0_r0, a0_r1, b0_0, b0_1, b0_2, b0_3);
                compute_stage(1);
                fence_sig();
                if (kt + 4 < nk) load_stage(a0_r0, a0_r1, b0_0, b0_1, b0_2, b0_3);
                sbar_wait();
            }
            if (kt < nk - 2) {
                store_stage(1, a1_r0, a1_r1, b1_0, b1_1, b1_2, b1_3);
                compute_stage(0);
                fence_sig();
                sbar_wait();
                store_stage(0, a0_r0, a0_r1, b0_0, b0_1, b0_2, b0_3);
                compute_stage(1);
                fence_sig();
                sbar_wait();
                compute_stage(0);
            } else {
                store_stage(1, a1_r0, a1_r1, b1_0, b1_1, b1_2, b1_3);
                compute_stage(0);
                fence_sig();
                sbar_wait();
                compute_stage(1);
            }
        }

        const int row0 = m_base + tid_m * 8;
        const int col0 = n_base + tid_n * 16;
        constexpr esimd::properties props_st64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::write_back>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            esimd_simd<int32_t, 16> row16;
            row16.template select<8, 1>(0) = acc0.template select<8, 1>(m * 8);
            row16.template select<8, 1>(8) = acc1.template select<8, 1>(m * 8);
            esimd::block_store<int32_t, 16>(C + static_cast<size_t>(row0 + m) * N + col0, row16, props_st64);
        }
    }
};

struct Int8GemmEsimdTiledTailKernel {
    const int8_t* A;
    const int8_t* B;
    int32_t* C;
    const int32_t* bias;
    const int32_t* residual;
    int M;
    int N;
    int K;
    int epi_kind;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kI8TSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int grid_n = (N + kI8TBN - 1) / kI8TBN;
        const int bm = gid / grid_n;
        const int bn = gid % grid_n;
        const int tid_m = tid / 4;
        const int tid_n = tid % 4;
        const int m_base = bm * kI8TBM;
        const int n_base = bn * kI8TBN;
        const int nk = (K + kI8TBK - 1) / kI8TBK;

        const bool full_m = (m_base + kI8TBM <= M);
        const bool full_n = (n_base + kI8TBN <= N);
        const bool a_aligned16 = ((K & 15) == 0);
        const bool b_aligned16 = ((N & 15) == 0);
        const bool c_aligned16 = ((N & 3) == 0);

        // 32 threads load 16 k-quads x 64 cols of B:
        // b_q = tid >> 1 (0..15), b_half = tid & 1 (0 -> cols 0..31, 1 -> cols 32..63)
        const int b_q = tid >> 1;
        const int b_half = tid & 1;
        const int b_kstep = b_q >> 3;
        const int b_q_in = b_q & 7;
        const int b_tile_base = (b_kstep * kI8TBNtiles + b_half * 4) * kBOpBytes + b_q_in * 32;
        const int a_load_off = tid_m * 256 + (tid & 1) * 128;

        esimd_simd<int32_t, 64> acc0(0);
        esimd_simd<int32_t, 64> acc1(0);

        auto load_u8_row = [&](int bk, int c_start, int valid_c, bool full_c) SYCL_ESIMD_FUNCTION {
            esimd_simd<uint8_t, 32> v(0);
            if (bk < K && valid_c > 0) {
                const uint8_t* ptr = reinterpret_cast<const uint8_t*>(B) + static_cast<size_t>(bk) * N + c_start;
                if (full_c) {
                    v = esimd::block_load<uint8_t, 32>(ptr);
                } else {
                    for (int cc = 0; cc < valid_c; ++cc) v[cc] = ptr[cc];
                }
            }
            return v;
        };

        for (int kt = 0; kt < nk; ++kt) {
            const int cur = kt & 1;
            const int a_base = cur * kI8TStageBytes;
            const int b_base = a_base + kI8TABufBytes;
            const int k0 = kt * kI8TBK;
            const bool full_k = (k0 + kI8TBK <= K);
            const int valid_k = full_k ? kI8TBK : (K - k0);

            esimd_simd<int8_t, 64> a_r0(0), a_r1(0);
            const int r0 = m_base + tid * 2;
            const int r1 = r0 + 1;
            if (full_m && full_k && a_aligned16) {
                a_r0 = esimd::block_load<int8_t, 64>(A + static_cast<size_t>(r0) * K + k0);
                a_r1 = esimd::block_load<int8_t, 64>(A + static_cast<size_t>(r1) * K + k0);
            } else {
                if (r0 < M) {
                    if (full_k && a_aligned16) a_r0 = esimd::block_load<int8_t, 64>(A + static_cast<size_t>(r0) * K + k0);
                    else for (int kk = 0; kk < valid_k; ++kk) a_r0[kk] = A[static_cast<size_t>(r0) * K + k0 + kk];
                }
                if (r1 < M) {
                    if (full_k && a_aligned16) a_r1 = esimd::block_load<int8_t, 64>(A + static_cast<size_t>(r1) * K + k0);
                    else for (int kk = 0; kk < valid_k; ++kk) a_r1[kk] = A[static_cast<size_t>(r1) * K + k0 + kk];
                }
            }
            esimd_simd<int8_t, 64> ak0, ak1;
            ak0.template select<32, 1>(0) = a_r0.template select<32, 1>(0);
            ak0.template select<32, 1>(32) = a_r1.template select<32, 1>(0);
            ak1.template select<32, 1>(0) = a_r0.template select<32, 1>(32);
            ak1.template select<32, 1>(32) = a_r1.template select<32, 1>(32);
            esimd::slm_block_store<int8_t, 64>(a_base + tid * 64, ak0);
            esimd::slm_block_store<int8_t, 64>(a_base + kI8TAStepBytes + tid * 64, ak1);

            const int bk0 = k0 + 4 * b_q;
            const int c_start = n_base + b_half * 32;
            const bool full_c = (full_n || (c_start + 32 <= N)) && b_aligned16;
            const int valid_c = (c_start + 32 <= N) ? 32 : (c_start < N ? (N - c_start) : 0);
            esimd_simd<uint8_t, 32> q0 = load_u8_row(bk0 + 0, c_start, valid_c, full_c);
            esimd_simd<uint8_t, 32> q1 = load_u8_row(bk0 + 1, c_start, valid_c, full_c);
            esimd_simd<uint8_t, 32> q2 = load_u8_row(bk0 + 2, c_start, valid_c, full_c);
            esimd_simd<uint8_t, 32> q3 = load_u8_row(bk0 + 3, c_start, valid_c, full_c);
            esimd_simd<int32_t, 32> b_reg =
                esimd::convert<int32_t>(q0) | (esimd::convert<int32_t>(q1) << 8) |
                (esimd::convert<int32_t>(q2) << 16) | (esimd::convert<int32_t>(q3) << 24);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                esimd::slm_block_store<int32_t, 8>(
                    b_base + b_tile_base + t * kBOpBytes,
                    b_reg.template select<8, 1>(t * 8).read());
            }

            esimd::barrier();

#pragma unroll
            for (int kstep = 0; kstep < kI8TAKsteps; ++kstep) {
                esimd_simd<int8_t, 128> a_half =
                    esimd::slm_block_load<int8_t, 128>(a_base + kstep * kI8TAStepBytes + a_load_off);
                esimd_simd<int8_t, 256> b0 = esimd::slm_block_load<int8_t, 256>(
                    b_base + (kstep * kI8TBNtiles + tid_n * 2 + 0) * kBOpBytes);
                esimd_simd<int8_t, 256> b1 = esimd::slm_block_load<int8_t, 256>(
                    b_base + (kstep * kI8TBNtiles + tid_n * 2 + 1) * kBOpBytes);
                acc0 = esimd::xmx::dpasw<8, 8, int32_t>(acc0, b0, a_half);
                acc1 = esimd::xmx::dpasw<8, 8, int32_t>(acc1, b1, a_half);
            }
        }

        const int row0 = m_base + tid_m * 8;
        const int col0 = n_base + tid_n * 16;
        const bool full_c16 = (col0 + 16 <= N) && c_aligned16;
        const bool has_bias = (epi_kind == static_cast<int>(EpilogueKind::Bias) ||
                               epi_kind == static_cast<int>(EpilogueKind::BiasResidualAdd));
        const bool has_res = (epi_kind == static_cast<int>(EpilogueKind::ResidualAdd) ||
                              epi_kind == static_cast<int>(EpilogueKind::BiasResidualAdd));

        esimd_simd<int32_t, 16> bias_vec(0);
        if (has_bias) {
            if (full_c16) bias_vec = esimd::block_load<int32_t, 16>(bias + col0);
            else for (int c = 0; c < 16; ++c) if (col0 + c < N) bias_vec[c] = bias[col0 + c];
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = row0 + m;
            if (r < M) {
                esimd_simd<int32_t, 16> row16;
                row16.template select<8, 1>(0) = acc0.template select<8, 1>(m * 8);
                row16.template select<8, 1>(8) = acc1.template select<8, 1>(m * 8);
                if (has_bias) row16 += bias_vec;
                const size_t c_off = static_cast<size_t>(r) * N + col0;
                if (has_res) {
                    if (full_c16) row16 += esimd::block_load<int32_t, 16>(residual + c_off);
                    else for (int c = 0; c < 16; ++c) if (col0 + c < N) row16[c] += residual[c_off + c];
                }
                if (full_c16) {
                    esimd::block_store<int32_t, 16>(C + c_off, row16);
                } else {
                    for (int c = 0; c < 16; ++c) if (col0 + c < N) C[c_off + c] = row16[c];
                }
            }
        }
    }
};

struct Int8PrepackBtile192Kernel {
    const int8_t* B;
    int32_t* Bp;
    int N;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = static_cast<int>(it.get_global_linear_id());
        const int n_col_grps = N / kPackCol;
        const int total_grps = (K / 4) * n_col_grps;
        if (gid >= total_grps) return;
        const int kq = gid / n_col_grps;
        const int col_grp = gid % n_col_grps;
        const int ncol = col_grp * kPackCol;
        const uint8_t* src =
            reinterpret_cast<const uint8_t*>(B) + static_cast<size_t>(4 * kq) * N + ncol;
        esimd_simd<uint8_t, kPackCol> r0 = esimd::block_load<uint8_t, kPackCol>(src);
        esimd_simd<uint8_t, kPackCol> r1 = esimd::block_load<uint8_t, kPackCol>(src + N);
        esimd_simd<uint8_t, kPackCol> r2 = esimd::block_load<uint8_t, kPackCol>(src + 2 * N);
        esimd_simd<uint8_t, kPackCol> r3 = esimd::block_load<uint8_t, kPackCol>(src + 3 * N);
        esimd_simd<int32_t, kPackCol> packed =
            esimd::convert<int32_t>(r0) | (esimd::convert<int32_t>(r1) << 8) |
            (esimd::convert<int32_t>(r2) << 16) | (esimd::convert<int32_t>(r3) << 24);

        const int nk = K / kBK;
        const int bn = ncol / kBN;
        const int ntile_base = (ncol % kBN) / kDpasN;
        const int kt = kq / (kBK / 4);
        const int q4 = kq % (kBK / 4);
        const int kstep = q4 / (kDpasK / 4);
        const int q_in = q4 % (kDpasK / 4);
        int32_t* dst_base = Bp + static_cast<size_t>(bn * nk + kt) * (kBBufBytes / 4) +
                            (kstep * kBNtiles) * 64 + q_in * kDpasN;
#pragma unroll
        for (int c = 0; c < kPackCol / kDpasN; ++c) {
            esimd::block_store<int32_t, kDpasN>(
                dst_base + (ntile_base + c) * 64,
                packed.template select<kDpasN, 1>(c * kDpasN).read());
        }
    }
};

void validate_int8_gemm(const TensorView& A, const TensorView& B, const TensorView& C,
                        EpilogueKind epi, const TensorView* bias,
                        const TensorView* residual) {
    if (!A.valid() || !B.valid() || !C.valid() || A.ndim != 2 || B.ndim != 2 || C.ndim != 2) {
        throw AurexException("gemm_int8 requires valid 2D tensors A[M,K], B[K,N], C[M,N]");
    }
    if (A.dtype != DType::I8 || C.dtype != DType::I32) {
        throw AurexException("gemm_int8 requires I8 A and I32 C");
    }
    if (B.layout != BLayout::RowMajor && B.layout != BLayout::Btile192) {
        throw AurexException("gemm_int8 supports only RowMajor and Btile192 B layouts");
    }
    if (B.layout == BLayout::RowMajor && B.dtype != DType::I8) {
        throw AurexException("gemm_int8 RowMajor B must be I8");
    }
    if (A.shape[0] <= 0 || A.shape[1] <= 0 || B.shape[1] <= 0 ||
        A.shape[1] != B.shape[0] || C.shape[0] != A.shape[0] || C.shape[1] != B.shape[1]) {
        throw AurexException("gemm_int8 dimension mismatch");
    }
    switch (epi) {
        case EpilogueKind::None:
        case EpilogueKind::Bias:
        case EpilogueKind::ResidualAdd:
        case EpilogueKind::BiasResidualAdd:
            break;
        default:
            throw AurexException("gemm_int8 supports only None/Bias/ResidualAdd/BiasResidualAdd epilogues on I32 output");
    }
    const bool needs_bias = (epi == EpilogueKind::Bias || epi == EpilogueKind::BiasResidualAdd);
    const bool needs_res = (epi == EpilogueKind::ResidualAdd ||
                            epi == EpilogueKind::BiasResidualAdd);
    if (needs_bias && (!bias || !bias->valid() || bias->dtype != DType::I32 ||
                       bias->numel() < B.shape[1])) {
        throw AurexException("gemm_int8 epilogue requires valid I32 bias[N]");
    }
    if (needs_res && (!residual || !residual->valid() || residual->dtype != DType::I32 ||
                      residual->numel() < C.numel())) {
        throw AurexException("gemm_int8 epilogue requires valid I32 residual[M,N]");
    }
}

template <int Prepack>
void dispatch_fast_eager(Context& ctx, const TensorView& A, const TensorView& B,
                         const TensorView& C, EpilogueKind epi,
                         const TensorView* bias, const TensorView* residual) {
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(B.shape[1]);
    const int grid_m = M / kBM;
    const int grid_n = N / kBN;
    const int wgs = grid_m * grid_n;
    const int swz = choose_swizzle(grid_m, grid_n);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kWG),
                                 sycl::range<1>(kWG));
    switch (epi) {
        case EpilogueKind::None:
            ctx.sycl_queue().parallel_for(
                ndr, Int8GemmFastNone<Prepack>{A.ptr<int8_t>(), B.data, C.ptr<int32_t>(),
                                               N, K, grid_n, swz});
            return;
        case EpilogueKind::Bias:
            ctx.sycl_queue().parallel_for(
                ndr, Int8GemmFastBias<Prepack>{A.ptr<int8_t>(), B.data, C.ptr<int32_t>(),
                                               bias->ptr<int32_t>(), N, K, grid_n, swz});
            return;
        case EpilogueKind::ResidualAdd:
            ctx.sycl_queue().parallel_for(
                ndr, Int8GemmFastRes<Prepack>{A.ptr<int8_t>(), B.data, C.ptr<int32_t>(),
                                              residual->ptr<int32_t>(), N, K, grid_n, swz});
            return;
        case EpilogueKind::BiasResidualAdd:
            ctx.sycl_queue().parallel_for(
                ndr, Int8GemmFastBiasRes<Prepack>{A.ptr<int8_t>(), B.data, C.ptr<int32_t>(),
                                                  bias->ptr<int32_t>(), residual->ptr<int32_t>(),
                                                  N, K, grid_n, swz});
            return;
        default:
            throw AurexException("Unsupported int8 epilogue");
    }
}

template <int Prepack>
void dispatch_fast_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                      const TensorView& A, const TensorView& B, const TensorView& C,
                      EpilogueKind epi, const TensorView* bias,
                      const TensorView* residual) {
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(B.shape[1]);
    const int grid_m = M / kBM;
    const int grid_n = N / kBN;
    const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
    const int swz = choose_swizzle(grid_m, grid_n);
    const int8_t* a_ptr = A.ptr<int8_t>();
    const void* b_ptr = B.data;
    int32_t* c_ptr = C.ptr<int32_t>();
    const std::string key = "int8_gemm_fast_p" + std::to_string(Prepack) + "_e" +
                            std::to_string(static_cast<int>(epi));
    ze_kernel_handle_t zk = nullptr;

    switch (epi) {
        case EpilogueKind::None: {
            zk = ctx.kernel_registry()
                     .get_or_load<Int8GemmFastNone<Prepack>>(ctx, key, 7)
                     .ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "i8 arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "i8 arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "i8 arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(N), &N), "i8 arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(K), &K), "i8 arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(grid_n), &grid_n), "i8 arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(swz), &swz), "i8 arg6");
            break;
        }
        case EpilogueKind::Bias: {
            const int32_t* bias_ptr = bias->ptr<int32_t>();
            zk = ctx.kernel_registry()
                     .get_or_load<Int8GemmFastBias<Prepack>>(ctx, key, 8)
                     .ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "i8 arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "i8 arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "i8 arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bias_ptr), &bias_ptr), "i8 arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "i8 arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "i8 arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "i8 arg6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "i8 arg7");
            break;
        }
        case EpilogueKind::ResidualAdd: {
            const int32_t* res_ptr = residual->ptr<int32_t>();
            zk = ctx.kernel_registry()
                     .get_or_load<Int8GemmFastRes<Prepack>>(ctx, key, 8)
                     .ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "i8 arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "i8 arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "i8 arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(res_ptr), &res_ptr), "i8 arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "i8 arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "i8 arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "i8 arg6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "i8 arg7");
            break;
        }
        case EpilogueKind::BiasResidualAdd: {
            const int32_t* bias_ptr = bias->ptr<int32_t>();
            const int32_t* res_ptr = residual->ptr<int32_t>();
            zk = ctx.kernel_registry()
                     .get_or_load<Int8GemmFastBiasRes<Prepack>>(ctx, key, 9)
                     .ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "i8 arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "i8 arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "i8 arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bias_ptr), &bias_ptr), "i8 arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(res_ptr), &res_ptr), "i8 arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "i8 arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "i8 arg6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "i8 arg7");
            ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swz), &swz), "i8 arg8");
            break;
        }
        default:
            throw AurexException("Unsupported int8 epilogue");
    }

    ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "zeKernelSetGroupSize(int8_gemm)");
    ze_group_count_t dispatch{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &dispatch, nullptr, 0, nullptr),
             "zeCommandListAppendLaunchKernel(int8_gemm)");
}

} // namespace

size_t btile192_int8_bytes(int64_t K, int64_t N) {
    if (K <= 0 || N <= 0 || (K % kBK != 0) || (N % kBN != 0)) {
        throw AurexException("btile192_int8 requires K % 64 == 0 and N % 192 == 0");
    }
    return static_cast<size_t>(K) * static_cast<size_t>(N) * sizeof(int8_t);
}

void pack_b_btile192_int8(Context& ctx, const TensorView& B_rowmajor,
                          const TensorView& B_packed_out) {
    const int K = static_cast<int>(B_rowmajor.shape[0]);
    const int N = static_cast<int>(B_rowmajor.shape[1]);
    const size_t need = btile192_int8_bytes(K, N);
    if (!B_rowmajor.valid() || !B_packed_out.valid() ||
        B_rowmajor.dtype != DType::I8 || B_packed_out.nbytes() < need) {
        throw AurexException("pack_b_btile192_int8 invalid buffer or dtype");
    }
    const int total_grps = (K / 4) * (N / kPackCol);
    constexpr int wg = 64;
    const int wgs = (total_grps + wg - 1) / wg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        Int8PrepackBtile192Kernel{B_rowmajor.ptr<int8_t>(), B_packed_out.ptr<int32_t>(), N, K});
}

void gemm_int8(Context& ctx, const TensorView& A, const TensorView& B,
               const TensorView& C, EpilogueKind epi,
               const TensorView* bias, const TensorView* residual) {
    validate_int8_gemm(A, B, C, epi, bias, residual);
    const int64_t M = A.shape[0];
    const int64_t K = A.shape[1];
    const int64_t N = B.shape[1];
    const bool aligned_fast = (M % kBM == 0) && (N % kBN == 0) && (K % kBK == 0);
    const bool grf256_elig = (B.layout == BLayout::RowMajor) && (epi == EpilogueKind::None) &&
                             (M >= 256) && (N >= 128) && (M % 256 == 0) && (N % 128 == 0) && (K % 64 == 0);

    if (B.layout == BLayout::Btile192) {
        if (!aligned_fast) {
            throw AurexException("gemm_int8 Btile192 requires M%256==0, N%192==0, K%64==0");
        }
        dispatch_fast_eager<2>(ctx, A, B, C, epi, bias, residual);
        return;
    }

    if (grf256_elig && !aligned_fast) {
        const int grid_m = static_cast<int>(M / kI8G2BM);
        const int grid_n = static_cast<int>(N / kI8G2BN);
        const int swz = choose_swizzle_i8_grf256(grid_m, grid_n);
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kI8G2WG),
                              sycl::range<1>(kI8G2WG)),
            Int8GemmGrf256None{A.ptr<int8_t>(), B.ptr<int8_t>(), C.ptr<int32_t>(),
                               static_cast<int>(N), static_cast<int>(K), grid_n, swz});
        return;
    }

    if (aligned_fast) {
        dispatch_fast_eager<0>(ctx, A, B, C, epi, bias, residual);
        return;
    }

    if (B.layout == BLayout::RowMajor && epi == EpilogueKind::None &&
        (M % 64 == 0) && (N % 64 == 0) && (K % 64 == 0)) {
        const int grid_m = static_cast<int>(M / kI8TBM);
        const int grid_n = static_cast<int>(N / kI8TBN);
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kI8TWG),
                              sycl::range<1>(kI8TWG)),
            Int8Gemm64x64FastNone{A.ptr<int8_t>(), B.ptr<int8_t>(), C.ptr<int32_t>(),
                                  static_cast<int>(N), static_cast<int>(K), grid_n});
        return;
    }

    const int grid_m = static_cast<int>((M + kI8TBM - 1) / kI8TBM);
    const int grid_n = static_cast<int>((N + kI8TBN - 1) / kI8TBN);
    const int32_t* b_ptr = bias ? bias->ptr<int32_t>() : nullptr;
    const int32_t* r_ptr = residual ? residual->ptr<int32_t>() : nullptr;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kI8TWG),
                          sycl::range<1>(kI8TWG)),
        Int8GemmEsimdTiledTailKernel{A.ptr<int8_t>(), B.ptr<int8_t>(), C.ptr<int32_t>(), b_ptr, r_ptr,
                                     static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                                     static_cast<int>(epi)});
}

namespace detail {

std::string append_gemm_int8_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& A, const TensorView& B,
                                const TensorView& C, EpilogueKind epi,
                                const TensorView* bias,
                                const TensorView* residual) {
    if (!cmd_list) throw AurexException("append_gemm_int8_l0: null cmd_list");
    validate_int8_gemm(A, B, C, epi, bias, residual);
    const int64_t M = A.shape[0];
    const int64_t K = A.shape[1];
    const int64_t N = B.shape[1];
    const bool aligned_fast = (M % kBM == 0) && (N % kBN == 0) && (K % kBK == 0);
    const bool grf256_elig = (B.layout == BLayout::RowMajor) && (epi == EpilogueKind::None) &&
                             (M >= 256) && (N >= 128) && (M % 256 == 0) && (N % 128 == 0) && (K % 64 == 0);

    if (B.layout == BLayout::Btile192) {
        if (!aligned_fast) {
            throw AurexException("gemm_int8 Btile192 requires M%256==0, N%192==0, K%64==0");
        }
        dispatch_fast_l0<2>(ctx, cmd_list, A, B, C, epi, bias, residual);
        return std::string("gemm_int8_esimd_btile192_bk64_dpasw[") + epilogue_name(epi) + "]";
    }

    if (grf256_elig && !aligned_fast) {
        const int n_i = static_cast<int>(N);
        const int k_i = static_cast<int>(K);
        const int grid_m = static_cast<int>(M / kI8G2BM);
        const int grid_n = static_cast<int>(N / kI8G2BN);
        const int swz = choose_swizzle_i8_grf256(grid_m, grid_n);
        const int8_t* a_ptr = A.ptr<int8_t>();
        const int8_t* b_ptr = B.ptr<int8_t>();
        int32_t* c_ptr = C.ptr<int32_t>();
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<Int8GemmGrf256None>(ctx, "int8_gemm_grf256_none", 7).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "i8g2 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "i8g2 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "i8g2 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(n_i), &n_i), "i8g2 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(k_i), &k_i), "i8g2 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(grid_n), &grid_n), "i8g2 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(swz), &swz), "i8g2 arg6");
        ze_check(zeKernelSetGroupSize(zk, kI8G2WG, 1, 1), "setGroupSize(i8_grf256)");
        ze_group_count_t d{static_cast<uint32_t>(grid_m * grid_n), 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(i8_grf256)");
        return "gemm_int8_esimd_grf256_bk64_dpasw[none]";
    }

    if (aligned_fast) {
        dispatch_fast_l0<0>(ctx, cmd_list, A, B, C, epi, bias, residual);
        return std::string("gemm_int8_esimd_nopack_bk64_dpasw[") + epilogue_name(epi) + "]";
    }

    if (B.layout == BLayout::RowMajor && epi == EpilogueKind::None &&
        (M % 64 == 0) && (N % 64 == 0) && (K % 64 == 0)) {
        const int n_i = static_cast<int>(N);
        const int k_i = static_cast<int>(K);
        const int grid_m = static_cast<int>(M / kI8TBM);
        const int grid_n = static_cast<int>(N / kI8TBN);
        const int8_t* a_ptr = A.ptr<int8_t>();
        const int8_t* b_ptr = B.ptr<int8_t>();
        int32_t* c_ptr = C.ptr<int32_t>();
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<Int8Gemm64x64FastNone>(ctx, "int8_gemm_64x64_fast_none", 6).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "i8f64 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "i8f64 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "i8f64 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(n_i), &n_i), "i8f64 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(k_i), &k_i), "i8f64 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(grid_n), &grid_n), "i8f64 arg5");
        ze_check(zeKernelSetGroupSize(zk, kI8TWG, 1, 1), "setGroupSize(i8_64x64)");
        ze_group_count_t d{static_cast<uint32_t>(grid_m * grid_n), 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(i8_64x64)");
        return "gemm_int8_esimd_64x64_bk64_dpasw[none]";
    }

    const int m_i = static_cast<int>(M);
    const int n_i = static_cast<int>(N);
    const int k_i = static_cast<int>(K);
    const int epi_i = static_cast<int>(epi);
    const int8_t* a_ptr = A.ptr<int8_t>();
    const int8_t* b_ptr = B.ptr<int8_t>();
    int32_t* c_ptr = C.ptr<int32_t>();
    const int32_t* bias_ptr = bias ? bias->ptr<int32_t>() : nullptr;
    const int32_t* res_ptr = residual ? residual->ptr<int32_t>() : nullptr;

    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<Int8GemmEsimdTiledTailKernel>(ctx, "int8_gemm_esimd_tiled_tail", 9)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "i8_tail arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "i8_tail arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "i8_tail arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bias_ptr), &bias_ptr), "i8_tail arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(res_ptr), &res_ptr), "i8_tail arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(m_i), &m_i), "i8_tail arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(n_i), &n_i), "i8_tail arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(k_i), &k_i), "i8_tail arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(epi_i), &epi_i), "i8_tail arg8");

    const uint32_t grid_m = static_cast<uint32_t>((M + kI8TBM - 1) / kI8TBM);
    const uint32_t grid_n = static_cast<uint32_t>((N + kI8TBN - 1) / kI8TBN);
    ze_check(zeKernelSetGroupSize(zk, kI8TWG, 1, 1), "zeKernelSetGroupSize(int8_esimd_tail)");
    ze_group_count_t dispatch{grid_m * grid_n, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &dispatch, nullptr, 0, nullptr),
             "zeCommandListAppendLaunchKernel(int8_esimd_tail)");
    return std::string("gemm_int8_esimd_tiled_tail[") + epilogue_name(epi) + "]";
}

} // namespace detail
} // namespace aurex
