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

// =========================================================================
// Split-Barrier Multi-Resident GRF=256 ESIMD BF16 GEMM Engines
// =========================================================================
// Engine A-24K-SB : 256x128, BK=32, 24 KB SLM (2 WGs/DSS = 2048 HW threads!) + split_barrier
// Engine B-16K-SB : 128x128, BK=32, 16 KB SLM (2 WGs/DSS + 96KB L1) + split_barrier (+ GuardM)
// Engine N-32K    :  64x64,  BK=64, 32 KB double-buffered SLM (2 WGs/DSS, 4x128B loads, 0 branches)

constexpr int kBK32 = 32;
constexpr int kDpasK16 = 16;
constexpr int kKSteps = kBK32 / kDpasK16; // 2
constexpr int kBOpBytes = 256;           // 16 * 8 * 2 B

SYCL_ESIMD_FUNCTION inline void slm_fence_group() {
    esimd::fence<esimd::memory_kind::local, esimd::fence_flush_op::none,
                 esimd::fence_scope::group>();
}

SYCL_ESIMD_FUNCTION inline void sbar_signal() {
    exp_esimd::split_barrier<exp_esimd::split_barrier_action::signal>();
}

SYCL_ESIMD_FUNCTION inline void sbar_wait() {
    exp_esimd::split_barrier<exp_esimd::split_barrier_action::wait>();
}

inline int choose_swizzle_256x128(int grid_m, int grid_n, int K) noexcept {
    if (grid_m * grid_n < 32 || grid_n < 8) return 1;
    // For K >= 4096 and tall grids (e.g. 4096x4096x4096), swizzle=8 makes A's wave footprint
    // 2048*4096*2 = 16 MB (exact L3 size -> A+B=24 MB thrashes L3). Cap at 4 (8 MB A)!
    if ((grid_m % 8 == 0) && grid_n >= 8 && !(K >= 4096 && grid_m >= 16)) return 8;
    if ((grid_m % 4 == 0) && grid_n >= 8) return 4;
    if (grid_m % 2 == 0) return 2;
    return 1;
}

inline int choose_swizzle_128x128(int grid_m, int grid_n) noexcept {
    if (grid_m * grid_n < 32 || grid_n < 8) return 1;
    if ((grid_m % 8 == 0) && grid_n >= 8) return 8;
    if ((grid_m % 4 == 0) && grid_n >= 8) return 4;
    if (grid_m % 2 == 0) return 2;
    return 1;
}

template <EpilogueKind Epi>
SYCL_ESIMD_FUNCTION inline void grf256_epilogue_store32(
    esimd_simd<float, 16>& r0, esimd_simd<float, 16>& r1,
    const esimd_simd<float, 16>& b0, const esimd_simd<float, 16>& b1,
    bf16* C, const bf16* residual, size_t c_off) {
    if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU ||
                  Epi == EpilogueKind::BiasResidualAdd) {
        r0 += b0;
        r1 += b1;
    }
    if constexpr (Epi == EpilogueKind::SiLU || Epi == EpilogueKind::BiasSiLU) {
        r0 = r0 / (1.0f + esimd::exp(-r0));
        r1 = r1 / (1.0f + esimd::exp(-r1));
    }
    if constexpr (Epi == EpilogueKind::ResidualAdd ||
                  Epi == EpilogueKind::BiasResidualAdd) {
        esimd_simd<bf16, 32> res32 = esimd::block_load<bf16, 32>(
            residual + c_off, esimd::overaligned<64>);
        r0 += esimd::convert<float>(res32.template select<16, 1>(0).read());
        r1 += esimd::convert<float>(res32.template select<16, 1>(16).read());
    }
    esimd_simd<bf16, 32> out32;
    out32.template select<16, 1>(0) = esimd::convert<bf16>(r0);
    out32.template select<16, 1>(16) = esimd::convert<bf16>(r1);
    if constexpr (Epi == EpilogueKind::ResidualAdd ||
                  Epi == EpilogueKind::BiasResidualAdd) {
        constexpr esimd::properties props_st64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        esimd::block_store<bf16, 32>(C + c_off, out32, props_st64);
    } else {
        constexpr esimd::properties props_st64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::write_back>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};
        esimd::block_store<bf16, 32>(C + c_off, out32, props_st64);
    }
}

template <EpilogueKind Epi>
SYCL_ESIMD_FUNCTION inline void grf256_epilogue_store16(
    esimd_simd<float, 16>& r0, const esimd_simd<float, 16>& b0,
    bf16* C, const bf16* residual, size_t c_off) {
    if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU ||
                  Epi == EpilogueKind::BiasResidualAdd) {
        r0 += b0;
    }
    if constexpr (Epi == EpilogueKind::SiLU || Epi == EpilogueKind::BiasSiLU) {
        r0 = r0 / (1.0f + esimd::exp(-r0));
    }
    if constexpr (Epi == EpilogueKind::ResidualAdd ||
                  Epi == EpilogueKind::BiasResidualAdd) {
        r0 += esimd::convert<float>(esimd::block_load<bf16, 16>(residual + c_off, esimd::overaligned<32>));
    }
    constexpr esimd::properties props_st32{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    esimd::block_store<bf16, 16>(C + c_off, esimd::convert<bf16>(r0), props_st32);
}

// =========================================================================
// Engine D2-128x256-DB24K-WG32: 128x256, BK=16/32, WG=32 (4x8), TM=32, TN=32, 24 KB Double-Buffered, Stream-B
// =========================================================================
// Dedicated LM-head engine (e.g. 128x32768x2560):
//   - 24 KB SLM -> 2 WGs/Xe-core = 64/64 HW threads hiding DRAM latency across independent WGs!
//   - Only 4 global loads/half-stage (2x64B cached A + 2x128B streaming B), issued 28-44 dpasw ahead!
//   - 64B streaming C stores (L1=streaming, L2=uncached) + 128 WGs = 2.0 exact dual-resident waves!
template <EpilogueKind Epi>
SYCL_ESIMD_FUNCTION inline void bf16_gemm_128x256_db48k_wg64_body(
    sycl::nd_item<1> it,
    const bf16* A, const bf16* B, bf16* C,
    const bf16* bias, const bf16* residual,
    int N, int K, int grid_n, int swizzle) {
    constexpr int kBM_ = 128;
    constexpr int kBN_ = 256;
    constexpr int kBNtiles = kBN_ / 8;                   // 32
    constexpr int kABufBytes = kBM_ * kDpasK16 * 2;      // 4096 (1 BK=16 half-stage)
    constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 8192 (1 BK=16 half-stage)
    constexpr int kStageBytes = kABufBytes + kBBufBytes; // 12288
    constexpr int kSlmBytes = 2 * kStageBytes;           // 24576 (24 KB -> 2 WGs/Xe-core!)

    esimd::slm_init<kSlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id()); // 0..31
    const int swz_band = swizzle * grid_n;
    const int bm = (swizzle == 1)
                       ? (gid / grid_n)
                       : ((gid / swz_band) * swizzle + (gid % swz_band) % swizzle);
    const int bn = (swizzle == 1)
                       ? (gid % grid_n)
                       : ((gid % swz_band) / swizzle);

    const int tid_m = tid >> 3;    // 0..3 (32 rows each)
    const int tid_n = tid & 7;     // 0..7 (32 cols each)
    const int lane_half = tid & 1; // 0..1
    const int nk = K / kBK32;

    const int a_slm_store_off = (tid_m * 2 + lane_half) * 512 + ((tid & 7) >> 1) * 128;
    const int a_read_off = (tid_m * 2 + lane_half) * 512;
    const int b_read_off_base = kABufBytes + (tid_n * 4) * kBOpBytes;

    // 32 threads = 8 k-pairs x 4 64-col segments (2 x 128B streaming B loads per half-stage!)
    const int b_i = tid >> 2;  // 0..7 k-pair
    const int b_seg = tid & 3; // 0..3 -> 64 cols each (8 tiles)
    const int b_slm_tile_base = kABufBytes + (b_seg * 8) * kBOpBytes + b_i * 32;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t n_stride = static_cast<size_t>(N);
    const size_t b_half_step = static_cast<size_t>(kDpasK16) * n_stride;
    const size_t b_k_step = static_cast<size_t>(kBK32) * n_stride;
    const uint16_t* ap =
        reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(bm * kBM_ + tid * 4) * k_stride;
    const uint16_t* bp =
        reinterpret_cast<const uint16_t*>(B) + static_cast<size_t>(2 * b_i) * n_stride + bn * kBN_ + b_seg * 64;

    constexpr esimd::properties props_a{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_b128_stream{
        esimd::alignment<128>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};

    // Full 2-copy GRF staging (28-44 dpasw DRAM latency hiding window, ZERO spill!)
    esimd_simd<uint16_t, 32> a0_0, a0_1, a0_2, a0_3;
    esimd_simd<uint16_t, 32> a1_0, a1_1, a1_2, a1_3;
    esimd_simd<uint16_t, 64> b0_0lo, b0_0hi, b0_1lo, b0_1hi;
    esimd_simd<uint16_t, 64> b1_0lo, b1_0hi, b1_1lo, b1_1hi;

    auto load_a0_lo = [&]() SYCL_ESIMD_FUNCTION {
        a0_0 = esimd::block_load<uint16_t, 32>(ap, props_a);
        a0_1 = esimd::block_load<uint16_t, 32>(ap + k_stride, props_a);
    };
    auto load_a0_hi = [&]() SYCL_ESIMD_FUNCTION {
        a0_2 = esimd::block_load<uint16_t, 32>(ap + 2 * k_stride, props_a);
        a0_3 = esimd::block_load<uint16_t, 32>(ap + 3 * k_stride, props_a);
        ap += kBK32;
    };
    auto load_a1_lo = [&]() SYCL_ESIMD_FUNCTION {
        a1_0 = esimd::block_load<uint16_t, 32>(ap, props_a);
        a1_1 = esimd::block_load<uint16_t, 32>(ap + k_stride, props_a);
    };
    auto load_a1_hi = [&]() SYCL_ESIMD_FUNCTION {
        a1_2 = esimd::block_load<uint16_t, 32>(ap + 2 * k_stride, props_a);
        a1_3 = esimd::block_load<uint16_t, 32>(ap + 3 * k_stride, props_a);
        ap += kBK32;
    };
    auto load_b0_0 = [&]() SYCL_ESIMD_FUNCTION {
        b0_0lo = esimd::block_load<uint16_t, 64>(bp, props_b128_stream);
        b0_0hi = esimd::block_load<uint16_t, 64>(bp + n_stride, props_b128_stream);
    };
    auto load_b0_1 = [&]() SYCL_ESIMD_FUNCTION {
        b0_1lo = esimd::block_load<uint16_t, 64>(bp + b_half_step, props_b128_stream);
        b0_1hi = esimd::block_load<uint16_t, 64>(bp + b_half_step + n_stride, props_b128_stream);
        bp += b_k_step;
    };
    auto load_b1_0 = [&]() SYCL_ESIMD_FUNCTION {
        b1_0lo = esimd::block_load<uint16_t, 64>(bp, props_b128_stream);
        b1_0hi = esimd::block_load<uint16_t, 64>(bp + n_stride, props_b128_stream);
    };
    auto load_b1_1 = [&]() SYCL_ESIMD_FUNCTION {
        b1_1lo = esimd::block_load<uint16_t, 64>(bp + b_half_step, props_b128_stream);
        b1_1hi = esimd::block_load<uint16_t, 64>(bp + b_half_step + n_stride, props_b128_stream);
        bp += b_k_step;
    };

    auto store_half_raw = [&](int buf,
                              esimd_simd<uint16_t, 32>& r0, esimd_simd<uint16_t, 32>& r1,
                              esimd_simd<uint16_t, 32>& r2, esimd_simd<uint16_t, 32>& r3,
                              int ah,
                              esimd_simd<uint16_t, 64>& blo,
                              esimd_simd<uint16_t, 64>& bhi) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
        esimd_simd<uint16_t, 64> ak;
        ak.template select<16, 1>(0) = r0.template select<16, 1>(ah);
        ak.template select<16, 1>(16) = r1.template select<16, 1>(ah);
        ak.template select<16, 1>(32) = r2.template select<16, 1>(ah);
        ak.template select<16, 1>(48) = r3.template select<16, 1>(ah);
        esimd::slm_block_store<uint16_t, 64>(base + a_slm_store_off, ak);

        esimd_simd<uint16_t, 64> bp0, bp1;
        bp0.template select<32, 2>(0) = blo.template select<32, 1>(0);
        bp0.template select<32, 2>(1) = bhi.template select<32, 1>(0);
        bp1.template select<32, 2>(0) = blo.template select<32, 1>(32);
        bp1.template select<32, 2>(1) = bhi.template select<32, 1>(32);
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

    esimd_simd<float, 64> acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;

    auto db_step = [&](int r_buf, int w_buf,
                       esimd_simd<uint16_t, 32>& r0, esimd_simd<uint16_t, 32>& r1,
                       esimd_simd<uint16_t, 32>& r2, esimd_simd<uint16_t, 32>& r3,
                       int ah,
                       esimd_simd<uint16_t, 64>& blo,
                       esimd_simd<uint16_t, 64>& bhi,
                       auto&& do_global_load) SYCL_ESIMD_FUNCTION {
        const int a_off = r_buf * kStageBytes + a_read_off;
        const int b_off = r_buf * kStageBytes + b_read_off_base;
        esimd_simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(a_off);
        esimd_simd<bf16, 128> a23 = esimd::slm_block_load<bf16, 128>(a_off + 256);
        esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(b_off + 0 * kBOpBytes);
        esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(b_off + 1 * kBOpBytes);
        esimd_simd<bf16, 128> b2 = esimd::slm_block_load<bf16, 128>(b_off + 2 * kBOpBytes);
        esimd_simd<bf16, 128> b3 = esimd::slm_block_load<bf16, 128>(b_off + 3 * kBOpBytes);

        store_half_raw(w_buf, r0, r1, r2, r3, ah, blo, bhi);

        esimd_simd<bf16, 64> a0 = a01.template select<64, 1>(0);
        esimd_simd<bf16, 64> a1 = a01.template select<64, 1>(64);
        esimd_simd<bf16, 64> a2 = a23.template select<64, 1>(0);
        esimd_simd<bf16, 64> a3 = a23.template select<64, 1>(64);

        acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
        acc[2][1] = esimd::xmx::dpasw<8, 8, float>(acc[2][1], b1, a2);
        acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], b2, a0);
        acc[2][3] = esimd::xmx::dpasw<8, 8, float>(acc[2][3], b3, a2);

        slm_fence_group();
        sbar_signal();

        // Tail 12 dpasw: pair-first B alternation prevents IGC DPASFuseRSWA dummy dpasw!
        acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
        acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
        acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
        acc[3][1] = esimd::xmx::dpasw<8, 8, float>(acc[3][1], b1, a3);
        acc[2][0] = esimd::xmx::dpasw<8, 8, float>(acc[2][0], b0, a2);
        acc[3][0] = esimd::xmx::dpasw<8, 8, float>(acc[3][0], b0, a3);

        acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], b2, a1);
        acc[0][3] = esimd::xmx::dpasw<8, 8, float>(acc[0][3], b3, a0);
        acc[1][3] = esimd::xmx::dpasw<8, 8, float>(acc[1][3], b3, a1);
        acc[3][3] = esimd::xmx::dpasw<8, 8, float>(acc[3][3], b3, a3);
        acc[2][2] = esimd::xmx::dpasw<8, 8, float>(acc[2][2], b2, a2);
        acc[3][2] = esimd::xmx::dpasw<8, 8, float>(acc[3][2], b2, a3);

        do_global_load();
        sbar_wait();
    };

    auto final_half = [&](int r_buf) SYCL_ESIMD_FUNCTION {
        const int a_off = r_buf * kStageBytes + a_read_off;
        const int b_off = r_buf * kStageBytes + b_read_off_base;
        esimd_simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(a_off);
        esimd_simd<bf16, 128> a23 = esimd::slm_block_load<bf16, 128>(a_off + 256);
        esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(b_off + 0 * kBOpBytes);
        esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(b_off + 1 * kBOpBytes);
        esimd_simd<bf16, 128> b2 = esimd::slm_block_load<bf16, 128>(b_off + 2 * kBOpBytes);
        esimd_simd<bf16, 128> b3 = esimd::slm_block_load<bf16, 128>(b_off + 3 * kBOpBytes);
        esimd_simd<bf16, 64> a0 = a01.template select<64, 1>(0);
        esimd_simd<bf16, 64> a1 = a01.template select<64, 1>(64);
        esimd_simd<bf16, 64> a2 = a23.template select<64, 1>(0);
        esimd_simd<bf16, 64> a3 = a23.template select<64, 1>(64);

        acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
        acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
        acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
        acc[2][1] = esimd::xmx::dpasw<8, 8, float>(acc[2][1], b1, a2);
        acc[3][1] = esimd::xmx::dpasw<8, 8, float>(acc[3][1], b1, a3);
        acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
        acc[2][0] = esimd::xmx::dpasw<8, 8, float>(acc[2][0], b0, a2);
        acc[3][0] = esimd::xmx::dpasw<8, 8, float>(acc[3][0], b0, a3);

        acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], b2, a0);
        acc[0][3] = esimd::xmx::dpasw<8, 8, float>(acc[0][3], b3, a0);
        acc[1][3] = esimd::xmx::dpasw<8, 8, float>(acc[1][3], b3, a1);
        acc[2][3] = esimd::xmx::dpasw<8, 8, float>(acc[2][3], b3, a2);
        acc[3][3] = esimd::xmx::dpasw<8, 8, float>(acc[3][3], b3, a3);
        acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], b2, a1);
        acc[2][2] = esimd::xmx::dpasw<8, 8, float>(acc[2][2], b2, a2);
        acc[3][2] = esimd::xmx::dpasw<8, 8, float>(acc[3][2], b2, a3);
    };
    auto noop = []() SYCL_ESIMD_FUNCTION {};

    if (nk == 1) {
        load_a0_lo(); load_b0_0(); load_a0_hi(); load_b0_1();
        store_half_raw(0, a0_0, a0_1, a0_2, a0_3, 0, b0_0lo, b0_0hi);
        store_half_raw(1, a0_0, a0_1, a0_2, a0_3, 16, b0_1lo, b0_1hi);
        slm_fence_group(); sbar_signal(); sbar_wait();
        final_half(0);
        final_half(1);
    } else {
        load_a0_lo(); load_b0_0(); load_a0_hi(); load_b0_1();
        store_half_raw(0, a0_0, a0_1, a0_2, a0_3, 0, b0_0lo, b0_0hi);
        slm_fence_group();
        sbar_signal();
        load_a1_lo(); load_b1_0(); load_a1_hi(); load_b1_1();
        sbar_wait();

        int kt = 0;
        for (; kt + 1 < nk - 2; kt += 2) {
            db_step(0, 1, a0_0, a0_1, a0_2, a0_3, 16, b0_1lo, b0_1hi,
                    [&]() SYCL_ESIMD_FUNCTION { load_a0_lo(); load_b0_0(); });
            db_step(1, 0, a1_0, a1_1, a1_2, a1_3, 0, b1_0lo, b1_0hi,
                    [&]() SYCL_ESIMD_FUNCTION { load_a0_hi(); load_b0_1(); });
            db_step(0, 1, a1_0, a1_1, a1_2, a1_3, 16, b1_1lo, b1_1hi,
                    [&]() SYCL_ESIMD_FUNCTION { load_a1_lo(); load_b1_0(); });
            db_step(1, 0, a0_0, a0_1, a0_2, a0_3, 0, b0_0lo, b0_0hi,
                    [&]() SYCL_ESIMD_FUNCTION { load_a1_hi(); load_b1_1(); });
        }

        if (kt == nk - 2) {
            db_step(0, 1, a0_0, a0_1, a0_2, a0_3, 16, b0_1lo, b0_1hi, noop);
            db_step(1, 0, a1_0, a1_1, a1_2, a1_3, 0, b1_0lo, b1_0hi, noop);
            db_step(0, 1, a1_0, a1_1, a1_2, a1_3, 16, b1_1lo, b1_1hi, noop);
            final_half(1);
        } else {
            db_step(0, 1, a0_0, a0_1, a0_2, a0_3, 16, b0_1lo, b0_1hi,
                    [&]() SYCL_ESIMD_FUNCTION { load_a0_lo(); load_b0_0(); });
            db_step(1, 0, a1_0, a1_1, a1_2, a1_3, 0, b1_0lo, b1_0hi,
                    [&]() SYCL_ESIMD_FUNCTION { load_a0_hi(); load_b0_1(); });
            db_step(0, 1, a1_0, a1_1, a1_2, a1_3, 16, b1_1lo, b1_1hi, noop);
            db_step(1, 0, a0_0, a0_1, a0_2, a0_3, 0, b0_0lo, b0_0hi, noop);
            db_step(0, 1, a0_0, a0_1, a0_2, a0_3, 16, b0_1lo, b0_1hi, noop);
            final_half(1);
        }
    }

    const int m_base = bm * kBM_ + tid_m * 32;
    const int n_base = bn * kBN_ + tid_n * 32;
    esimd_simd<float, 16> bias0(0.0f), bias1(0.0f);
    if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU ||
                  Epi == EpilogueKind::BiasResidualAdd) {
        esimd_simd<bf16, 32> b32 = esimd::block_load<bf16, 32>(bias + n_base, esimd::overaligned<64>);
        bias0 = esimd::convert<float>(b32.template select<16, 1>(0).read());
        bias1 = esimd::convert<float>(b32.template select<16, 1>(16).read());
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
            grf256_epilogue_store32<Epi>(r0, r1, bias0, bias1, C, residual, c_off);
        }
    }
}

inline int choose_swizzle_128x256(int grid_m, int grid_n, int K = 0) noexcept {
    // Single-wave grids (<= 64 WGs, e.g. 512x4096x4096): linear N-first shares B across gid & gid+32.
    if (grid_m * grid_n <= 64 || grid_n < 8) return 1;
    if ((grid_m % 8 == 0) && grid_n >= 8) {
        // K >= 4096: 8x8 tile block touches 24 MB (>16 MB LLC); negative -8 forces 8x4 = 16 MB LLC fit.
        return (K >= 4096 && (grid_n & 3) == 0) ? -8 : 8;
    }
    if ((grid_m % 4 == 0) && grid_n >= 8) return 4;
    if (grid_m % 2 == 0) return 2;
    return 1;
}

// =========================================================================
// Engine A7-128x256-CAB4-48K-WG32: 128x256, 4-Buffer BK=16 (48 KB), WG=32 (4x8), dpasw<8,8>
// =========================================================================
// Direct ESIMD realization of Xe-HPG's optimal 94-TFLOPS architecture:
//   1) 4-stage circular SLM ring (cab4: 4 x 12 KB = 48 KB -> 2 WGs/Xe-core = 64/64 HW threads!):
//      Decouples sync.bar / slm_fence_group / store.slm completely -> 0-cycle fence & 0-cycle barrier!
//   2) 4 x 64B store.slm.d64x8t for B + 1 x 128B store.slm.d64x16t for A = ONLY 5 SLM stores/BK=16!
//      Cuts SLM write transaction overhead by 31% vs A6's 8x32B B stores!
//   3) 4 A row pointers (vs 8 in 256x128) + 128x256 cuts A global rereads in half for M=512, N=4096!
//   4) Mathematical 0-dummy 2x8 dpasw schedule (only 2 single-inst nodes with distinct src1 -> dummy=1)!
template <EpilogueKind Epi, bool StreamB = false, bool L1StreamB = false>
SYCL_ESIMD_FUNCTION inline void bf16_gemm_128x256_cab4_body(
    sycl::nd_item<1> it,
    const bf16* A, const bf16* B, bf16* C,
    const bf16* bias, const bf16* residual,
    int N, int K, int grid_n, int swizzle) {
    constexpr int kBM_ = 128;
    constexpr int kBN_ = 256;
    constexpr int kBK16_ = 16;
    constexpr int kBNtiles = kBN_ / 8;                   // 32
    constexpr int kABufBytes = kBM_ * kBK16_ * 2;        // 4096 (4 KB A per BK=16)
    constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 8192 (8 KB B per BK=16)
    constexpr int kStageBytes = kABufBytes + kBBufBytes; // 12288 (12 KB/buffer)
    constexpr int kSlmBytes = 4 * kStageBytes;           // 49152 (48 KB cab4 -> 2 WGs/Xe-core!)

    esimd::slm_init<kSlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id()); // 0..31
    int bm, bn;
    if (swizzle == 1) {
        bm = gid / grid_n;
        bn = gid % grid_n;
    } else {
        // 2D tile-block walk with N-inner order + boustrophedon snake across M-bands.
        // Negative swizzle (e.g. -8) caps blk_n=4 so 8x4 block fits 16 MB LLC at K>=4096.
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

    // 32 threads = 4 k-quads x 8 32-col segments -> 4 x 64B B loads & ONLY 4 x 64B B SLM stores (5 store.slm/step vs 9)!
    const int b_q = tid >> 3;   // 0..3 k-quad (k = 4*b_q .. 4*b_q+3)
    const int b_seg = tid & 7;  // 0..7 -> 32 cols (4 N-tiles)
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

    // Double-buffered A (BK=64: 32 GRFs) + Double-buffered B (BK=16, 4x64B: 16 GRFs) + acc (128) + ops (48) = 224/256 GRFs!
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

    // 1 x 128B A store + 4 x 64B B stores = ONLY 5 store.slm/step (cuts 32 store.slm per 8 steps!)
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

    // Pipelined SLM operands (A7e): issued AFTER store_buf and BEFORE do_load_b + do_load_a1
    // (proven 89.39 TFLOPS on 2048x4096, 87.84 TFLOPS / 1.05x WIN on 4096^3, dummy=1, dc0=0!)
    esimd_simd<bf16, 128> cur_b0, cur_b1, cur_b2, cur_b3, cur_a01, cur_a23;

    auto load_slm_ops = [&](int r_buf) SYCL_ESIMD_FUNCTION {
        const int a_off = r_buf * kStageBytes + a_read_off;
        const int b_off = r_buf * kStageBytes + b_read_off_base;
        cur_b0  = esimd::slm_block_load<bf16, 128>(b_off + 0 * kBOpBytes);
        cur_b1  = esimd::slm_block_load<bf16, 128>(b_off + 1 * kBOpBytes);
        cur_b2  = esimd::slm_block_load<bf16, 128>(b_off + 2 * kBOpBytes);
        cur_b3  = esimd::slm_block_load<bf16, 128>(b_off + 3 * kBOpBytes);
        cur_a01 = esimd::slm_block_load<bf16, 128>(a_off);
        cur_a23 = esimd::slm_block_load<bf16, 128>(a_off + 256);
    };

    auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
        esimd_simd<bf16, 64> a0 = cur_a01.template select<64, 1>(0);
        esimd_simd<bf16, 64> a1 = cur_a01.template select<64, 1>(64);
        esimd_simd<bf16, 64> a2 = cur_a23.template select<64, 1>(0);
        esimd_simd<bf16, 64> a3 = cur_a23.template select<64, 1>(64);

        // Mathematical 0-dummy 2x8 schedule (only 2 size-1 nodes with distinct src1: b0 & b2):
        //   Macro 1 (8 dpasw, {b0,b1}): [b0(a3)](1) -> [b1(a0..3)](4) -> [b0(a0..2)](3) => 0 dummy!
        //   Macro 2 (8 dpasw, {b2,b3}): [b2(a3)](1) -> [b3(a0..3)](4) -> [b2(a0..2)](3) => 0 dummy!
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
        sbar_wait();
        slm_fence_group();
        sbar_signal();

        store_buf(w_buf, k_off, ar0, ar1, ar2, ar3, br0, br1, br2, br3);
        load_slm_ops(next_r_buf);
        do_load_b();
        do_load_a1();
    };

    auto noop = []() SYCL_ESIMD_FUNCTION {};

    // Prologue (nk16 >= 4, multiple of 4):
    load_a0_r0(); load_a0_r1(); load_a0_r2(); load_a0_r3();
    load_b0(); // B(0)
    store_buf(0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3);
    load_b1(); // B(1)
    slm_fence_group();
    sbar_signal(); // signal for SLM[0]
    store_buf(1, 16, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3);
    load_b0(); // B(2)
    sbar_wait();   // SLM[0] visible!
    slm_fence_group();
    sbar_signal(); // signal for SLM[1]
    store_buf(2, 32, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3);
    load_slm_ops(0); // Pre-load SLM[0] before ugm prefetch!
    load_b1(); // B(3)
    if (nk16 > 4) {
        load_b0(); // B(4)
        load_a1_r0(); load_a1_r1(); load_a1_r2(); load_a1_r3(); // A(4..7)
    }

    // Main unrolled 8-step (BK=128) cab4 loop:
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
        sbar_wait();
        slm_fence_group();
        sbar_signal();
        load_slm_ops(2);
        compute_ops();
        sbar_wait();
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
    esimd_simd<float, 16> bias0(0.0f), bias1(0.0f);
    if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU ||
                  Epi == EpilogueKind::BiasResidualAdd) {
        esimd_simd<bf16, 32> b32 = esimd::block_load<bf16, 32>(bias + n_base, esimd::overaligned<64>);
        bias0 = esimd::convert<float>(b32.template select<16, 1>(0).read());
        bias1 = esimd::convert<float>(b32.template select<16, 1>(16).read());
    }

#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const size_t c_off = static_cast<size_t>(m_base + h * 8 + m) * N + n_base;
            if constexpr (L1StreamB && Epi == EpilogueKind::None) {
                esimd_simd<bf16, 32> out32;
                out32.template select<8, 1>(0)  = esimd::convert<bf16>(acc[h][0].template select<8, 1>(m * 8).read());
                out32.template select<8, 1>(8)  = esimd::convert<bf16>(acc[h][1].template select<8, 1>(m * 8).read());
                out32.template select<8, 1>(16) = esimd::convert<bf16>(acc[h][2].template select<8, 1>(m * 8).read());
                out32.template select<8, 1>(24) = esimd::convert<bf16>(acc[h][3].template select<8, 1>(m * 8).read());
                constexpr esimd::properties props_st64_wb{
                    esimd::alignment<64>,
                    esimd::cache_hint_L1<esimd::cache_hint::write_back>,
                    esimd::cache_hint_L2<esimd::cache_hint::write_back>};
                esimd::block_store<bf16, 32>(C + c_off, out32, props_st64_wb);
            } else {
                esimd_simd<float, 16> r0, r1;
                r0.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
                r0.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
                r1.template select<8, 1>(0) = acc[h][2].template select<8, 1>(m * 8);
                r1.template select<8, 1>(8) = acc[h][3].template select<8, 1>(m * 8);
                grf256_epilogue_store32<Epi>(r0, r1, bias0, bias1, C, residual, c_off);
            }
        }
    }
}

// =========================================================================
// Engine A6-256x128-DB48K-K64-DPASW-BALANCED: 256x128, 2-Stage BK=32 (48 KB), WG=32 (8x4), dpasw<8,8>
// =========================================================================
// Combines R19's winning dpasw+WG32+48KB core (81.11 TFLOPS) with 4 ISA-verified upgrades:
//   1) Balanced 6+6 global loads/BK=32 via 16-GRF a_lo_alt (eliminates R19's 10+2 SBID burst; 32-64 dpasw hiding!).
//   2) Split store_stage: store_a(4)+store_b_lo(4) before dpasw[0..7], store_b_hi(4) before dpasw[8..15]
//      -> peak live SBIDs <= 14/16, ALL 12 SLM stores finish BEFORE slm_fence_group() (0-cycle fence!).
//   3) 8 hoisted A row pointers (ap0..ap7) + 2 B pointers (bp0,bp1) -> zero loop `r * k_stride` 64-bit math.
//   4) Adaptive swizzle=4 for 4096^3 XL (eliminates 16 MB L3 thrashing, proven -71 us in R20!).
template <EpilogueKind Epi>
SYCL_ESIMD_FUNCTION inline void bf16_gemm_256x128_sb24k_body(
    sycl::nd_item<1> it,
    const bf16* A, const bf16* B, bf16* C,
    const bf16* bias, const bf16* residual,
    int N, int K, int grid_n, int swizzle) {
    constexpr int kBM_ = 256;
    constexpr int kBN_ = 128;
    constexpr int kBNtiles = kBN_ / 8;                   // 16
    constexpr int kAStepBytes = kBM_ * kDpasK16 * 2;     // 8192
    constexpr int kABufBytes = kKSteps * kAStepBytes;    // 16384 (BK=32 A)
    constexpr int kBStepBytes = kBNtiles * kBOpBytes;    // 4096
    constexpr int kBBufBytes = kKSteps * kBStepBytes;    // 8192 (BK=32 B)
    constexpr int kStageBytes = kABufBytes + kBBufBytes; // 24576 (24 KB/stage)
    constexpr int kSlmBytes = 2 * kStageBytes;           // 49152 (48 KB -> 2 WGs/Xe-core in 128KB!)

    esimd::slm_init<kSlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id()); // 0..31
    int bm, bn;
    if (swizzle == 1) {
        bm = gid / grid_n;
        bn = gid % grid_n;
    } else {
        // 2D tile-block walk with N-inner order + boustrophedon snake across M-bands.
        // Negative swizzle (e.g. -8) caps blk_n=4 so 8x4 block fits 16 MB LLC at K>=4096.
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

    const int tid_m = tid >> 2;    // 0..7
    const int tid_n = tid & 3;     // 0..3
    const int lane_half = tid & 1; // 0..1
    const int nk = K / kBK32;      // Guaranteed even (K % 64 == 0)

    const int a_slm_lo_off = (tid_m * 2 + 0) * 512 + (tid & 3) * 128;
    const int a_slm_hi_off = (tid_m * 2 + 1) * 512 + (tid & 3) * 128;
    const int a_read_off = (tid_m * 2 + lane_half) * 512;

    // Full BK=32 B stage: 16 k-pairs x 2 64-col halves = 32 threads -> ONLY 2 x 128B loads!
    const int b_i = tid >> 1;      // 0..15 k-pair
    const int b_half = tid & 1;    // 0 -> cols 0..63, 1 -> cols 64..127
    const int b_kstep = b_i >> 3;  // 0..1
    const int b_i_in = b_i & 7;    // 0..7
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

    // Balanced 6+6 staging: 2 copies of a_lo (al0, al1: 32 GRFs) + 1 copy of a_hi (ah: 16 GRFs) + b (8 GRFs) = 56 GRFs!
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

    // Split store_stage into Part 1 (4 A + 4 B_lo = 8 sends) & Part 2 (4 B_hi = 4 sends)
    // so live SBIDs stay <= 14/16 and ALL 12 SLM stores complete BEFORE slm_fence_group()!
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

    // Pair-first B alternation (b0, b1, b1, b1, b1, b0, b0, b0) keeps all 8 dpasw in a single
    // {Atomic} macro (src1 footprint = 16 GRFs <= 512B RS cache) while satisfying src1[0] != src1[1].
    auto run_dpasw_01 = [&](esimd_simd<bf16, 128>& a01, esimd_simd<bf16, 128>& a23,
                            const esimd_simd<bf16, 128>& b0, const esimd_simd<bf16, 128>& b1) SYCL_ESIMD_FUNCTION {
        esimd_simd<bf16, 64> a0 = a01.template select<64, 1>(0);
        esimd_simd<bf16, 64> a1 = a01.template select<64, 1>(64);
        esimd_simd<bf16, 64> a2 = a23.template select<64, 1>(0);
        esimd_simd<bf16, 64> a3 = a23.template select<64, 1>(64);
        acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
        acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
        acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
        acc[2][1] = esimd::xmx::dpasw<8, 8, float>(acc[2][1], b1, a2);
        acc[3][1] = esimd::xmx::dpasw<8, 8, float>(acc[3][1], b1, a3);
        acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
        acc[2][0] = esimd::xmx::dpasw<8, 8, float>(acc[2][0], b0, a2);
        acc[3][0] = esimd::xmx::dpasw<8, 8, float>(acc[3][0], b0, a3);
    };

    auto run_dpasw_23 = [&](esimd_simd<bf16, 128>& a01, esimd_simd<bf16, 128>& a23,
                            const esimd_simd<bf16, 128>& b2, const esimd_simd<bf16, 128>& b3) SYCL_ESIMD_FUNCTION {
        esimd_simd<bf16, 64> a0 = a01.template select<64, 1>(0);
        esimd_simd<bf16, 64> a1 = a01.template select<64, 1>(64);
        esimd_simd<bf16, 64> a2 = a23.template select<64, 1>(0);
        esimd_simd<bf16, 64> a3 = a23.template select<64, 1>(64);
        acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], b2, a0);
        acc[0][3] = esimd::xmx::dpasw<8, 8, float>(acc[0][3], b3, a0);
        acc[1][3] = esimd::xmx::dpasw<8, 8, float>(acc[1][3], b3, a1);
        acc[2][3] = esimd::xmx::dpasw<8, 8, float>(acc[2][3], b3, a2);
        acc[3][3] = esimd::xmx::dpasw<8, 8, float>(acc[3][3], b3, a3);
        acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], b2, a1);
        acc[2][2] = esimd::xmx::dpasw<8, 8, float>(acc[2][2], b2, a2);
        acc[3][2] = esimd::xmx::dpasw<8, 8, float>(acc[3][2], b2, a3);
    };

    // Full BK=32 balanced step: ALWAYS 6 global loads (4 A + 2 B), peak SBIDs <= 14/16!
    auto step_stage = [&](int r_buf, int w_buf, int ah_base,
                          esimd_simd<uint16_t, 64>& r0, esimd_simd<uint16_t, 64>& r1,
                          esimd_simd<uint16_t, 64>& r2, esimd_simd<uint16_t, 64>& r3,
                          auto&& do_load_b, auto&& do_load_a4) SYCL_ESIMD_FUNCTION {
        const int a_off0 = r_buf * kStageBytes + a_read_off;
        const int b_off0 = r_buf * kStageBytes + b_read_off_base;
        esimd_simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(a_off0);
        esimd_simd<bf16, 128> a23 = esimd::slm_block_load<bf16, 128>(a_off0 + 256);
        esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(b_off0 + 0 * kBOpBytes);
        esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(b_off0 + 1 * kBOpBytes);
        esimd_simd<bf16, 128> b2 = esimd::slm_block_load<bf16, 128>(b_off0 + 2 * kBOpBytes);
        esimd_simd<bf16, 128> b3 = esimd::slm_block_load<bf16, 128>(b_off0 + 3 * kBOpBytes);

        // Part 1: 4 A + 4 B_lo SLM stores (6+8 = 14 SBIDs <= 16!)
        store_part1(w_buf, ah_base, r0, r1, r2, r3);
        run_dpasw_01(a01, a23, b0, b1);

        // Part 2: 4 B_hi SLM stores + 2 B global loads (drains during dpasw_23 -> 0-cycle fence!)
        store_part2(w_buf);
        do_load_b();
        run_dpasw_23(a01, a23, b2, b3);

        slm_fence_group();
        // Issue 4 A global loads (total 6 ugm + 6 slm = 12 SBIDs <= 16! ZERO SBID collision!)
        do_load_a4();

        const int a_off1 = a_off0 + kAStepBytes;
        const int b_off1 = b_off0 + kBStepBytes;
        a01 = esimd::slm_block_load<bf16, 128>(a_off1);
        a23 = esimd::slm_block_load<bf16, 128>(a_off1 + 256);
        b0 = esimd::slm_block_load<bf16, 128>(b_off1 + 0 * kBOpBytes);
        b1 = esimd::slm_block_load<bf16, 128>(b_off1 + 1 * kBOpBytes);
        b2 = esimd::slm_block_load<bf16, 128>(b_off1 + 2 * kBOpBytes);
        b3 = esimd::slm_block_load<bf16, 128>(b_off1 + 3 * kBOpBytes);

        esimd_simd<bf16, 64> a0 = a01.template select<64, 1>(0);
        esimd_simd<bf16, 64> a1 = a01.template select<64, 1>(64);
        esimd_simd<bf16, 64> a2 = a23.template select<64, 1>(0);
        esimd_simd<bf16, 64> a3 = a23.template select<64, 1>(64);

        // Head 4 dpasw retire all 6 ks=1 SLM reads from r_buf!
        acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
        acc[2][1] = esimd::xmx::dpasw<8, 8, float>(acc[2][1], b1, a2);
        acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], b2, a0);
        acc[2][3] = esimd::xmx::dpasw<8, 8, float>(acc[2][3], b3, a2);

        sbar_signal();

        // Tail 12 uninterrupted dpasw hide split_barrier completely (strict B alternation -> 0 dummy dpasw)!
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

        sbar_wait();
    };

    auto final_stage = [&](int r_buf) SYCL_ESIMD_FUNCTION {
        const int a_off0 = r_buf * kStageBytes + a_read_off;
        const int b_off0 = r_buf * kStageBytes + b_read_off_base;
        esimd_simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(a_off0);
        esimd_simd<bf16, 128> a23 = esimd::slm_block_load<bf16, 128>(a_off0 + 256);
        esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(b_off0 + 0 * kBOpBytes);
        esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(b_off0 + 1 * kBOpBytes);
        esimd_simd<bf16, 128> b2 = esimd::slm_block_load<bf16, 128>(b_off0 + 2 * kBOpBytes);
        esimd_simd<bf16, 128> b3 = esimd::slm_block_load<bf16, 128>(b_off0 + 3 * kBOpBytes);
        run_dpasw_01(a01, a23, b0, b1);
        run_dpasw_23(a01, a23, b2, b3);

        const int a_off1 = a_off0 + kAStepBytes;
        const int b_off1 = b_off0 + kBStepBytes;
        a01 = esimd::slm_block_load<bf16, 128>(a_off1);
        a23 = esimd::slm_block_load<bf16, 128>(a_off1 + 256);
        b0 = esimd::slm_block_load<bf16, 128>(b_off1 + 0 * kBOpBytes);
        b1 = esimd::slm_block_load<bf16, 128>(b_off1 + 1 * kBOpBytes);
        b2 = esimd::slm_block_load<bf16, 128>(b_off1 + 2 * kBOpBytes);
        b3 = esimd::slm_block_load<bf16, 128>(b_off1 + 3 * kBOpBytes);
        run_dpasw_01(a01, a23, b0, b1);
        run_dpasw_23(a01, a23, b2, b3);
    };
    auto noop = []() SYCL_ESIMD_FUNCTION {};

    // Prologue: load A(0,1) [al0 + ahi] + B(0), store SLM[0], load B(1) + next al1(2,3) if nk > 2!
    load_al0();
    load_ahi();
    load_b();
    store_part1(0, 0, al0_0, al0_1, al0_2, al0_3);
    store_part2(0);
    slm_fence_group();
    sbar_signal();
    load_b();
    if (nk > 2) load_al1(); // Pre-load next BK=64's lower 4 rows!
    sbar_wait();

    // Unrolled 4-stage (BK=128) loop alternating al0 / al1 so EVERY stage issues exact 6 loads (4 A + 2 B)!
    int kt = 0;
    for (; kt + 3 < nk - 2; kt += 4) {
        // Stage 0 (even): consume al0@32 + ahi@32, load B(kt+2) + ahi(kt+2,kt+3) [al1 already preloaded!]
        step_stage(0, 1, 32, al0_0, al0_1, al0_2, al0_3, load_b, load_ahi);
        // Stage 1 (odd):  consume al1@0  + ahi@0,  load B(kt+3) + al0(kt+4,kt+5) [al0 preloaded 64 dpasw ahead!]
        step_stage(1, 0, 0,  al1_0, al1_1, al1_2, al1_3, load_b, load_al0);
        // Stage 2 (even): consume al1@32 + ahi@32, load B(kt+4) + ahi(kt+4,kt+5) [al0 already preloaded!]
        step_stage(0, 1, 32, al1_0, al1_1, al1_2, al1_3, load_b, load_ahi);
        // Stage 3 (odd):  consume al0@0  + ahi@0,  load B(kt+5) + al1(kt+6,kt+7) [al1 preloaded 64 dpasw ahead!]
        step_stage(1, 0, 0,  al0_0, al0_1, al0_2, al0_3, load_b, load_al1);
    }

    if (kt + 1 < nk - 2) {
        // Remainder 2 stages (nk % 4 == 0 -> kt == nk - 4):
        // Note: on exit from 4-stage loop, al0 holds current block (kt, kt+1), al1 holds next block (kt+2, kt+3)!
        step_stage(0, 1, 32, al0_0, al0_1, al0_2, al0_3, load_b, load_ahi);
        step_stage(1, 0, 0,  al1_0, al1_1, al1_2, al1_3, load_b, noop);
        // Epilogue uses al1@32 + ahi@32!
        step_stage(0, 1, 32, al1_0, al1_1, al1_2, al1_3, noop, noop);
        final_stage(1);
    } else if (kt < nk - 2) {
        // Impossible since nk is even and kt is multiple of 4, kept for completeness.
        step_stage(0, 1, 32, al0_0, al0_1, al0_2, al0_3, noop, noop);
        final_stage(1);
    } else {
        // nk % 4 == 2 -> kt == nk - 2: al0 holds last block (nk-2, nk-1)!
        step_stage(0, 1, 32, al0_0, al0_1, al0_2, al0_3, noop, noop);
        final_stage(1);
    }

    const int m_base = bm * kBM_ + tid_m * 32;
    const int n_base = bn * kBN_ + tid_n * 32;
    esimd_simd<float, 16> bias0(0.0f), bias1(0.0f);
    if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU ||
                  Epi == EpilogueKind::BiasResidualAdd) {
        esimd_simd<bf16, 32> b32 = esimd::block_load<bf16, 32>(bias + n_base, esimd::overaligned<64>);
        bias0 = esimd::convert<float>(b32.template select<16, 1>(0).read());
        bias1 = esimd::convert<float>(b32.template select<16, 1>(16).read());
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
            grf256_epilogue_store32<Epi>(r0, r1, bias0, bias1, C, residual, c_off);
        }
    }
}

// =========================================================================
// Engine B-16K-SB: 128x128, BK=32, WG=32 (8x4), TM=16, TN=32, GRF=256, SLM=16 KB
// =========================================================================
// Handles M=128 (GuardM=false) AND odd-M shapes like 300x2560x1024 (GuardM=true)!
template <bool GuardM, EpilogueKind Epi>
SYCL_ESIMD_FUNCTION inline void bf16_gemm_128x128_sb16k_body(
    sycl::nd_item<1> it,
    const bf16* A, const bf16* B, bf16* C,
    const bf16* bias, const bf16* residual,
    int M, int N, int K, int grid_n, int swizzle) {
    constexpr int kBM_ = 128;
    constexpr int kBN_ = 128;
    constexpr int kBNtiles = kBN_ / 8;                         // 16
    constexpr int kAStepBytes = kBM_ * kDpasK16 * 2;           // 4096
    constexpr int kABufBytes = kKSteps * kAStepBytes;          // 8192
    constexpr int kBBufBytes = kKSteps * kBNtiles * kBOpBytes; // 8192
    constexpr int kSlmBytes = kABufBytes + kBBufBytes;         // 16384 (16 KB -> 2 WGs/DSS + 96KB L1!)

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
    const int nk = K / kBK32;

    const int a_slm_store_off = ((tid >> 2) * 2 + (tid & 1)) * 256 + ((tid >> 1) & 1) * 128;
    const int a_slm_read_off = (tid_m * 2 + lane_half) * 256;

    const int b_i = tid >> 1;      // 0..15 k-pair
    const int b_half = tid & 1;    // 0 -> cols 0..63, 1 -> cols 64..127
    const int b_kstep = b_i >> 3;  // 0..1
    const int b_i_in = b_i & 7;    // 0..7
    const int b_slm_tile_base = kABufBytes + (b_kstep * kBNtiles + b_half * 8) * kBOpBytes + b_i_in * 32;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t n_stride = static_cast<size_t>(N);
    const size_t b_k_step = static_cast<size_t>(kBK32) * n_stride;
    const int a_row0 = bm * kBM_ + tid * 4;
    const int b_col0 = bn * kBN_ + b_half * 64;
    const int b_rem = N - b_col0;
    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(a_row0) * k_stride;
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(B) + static_cast<size_t>(2 * b_i) * n_stride + b_col0;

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
        if constexpr (GuardM) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (a_row0 + r < M) {
                    a_reg[r] = esimd::block_load<uint16_t, 32>(ap + r * k_stride, props64);
                } else {
                    a_reg[r] = 0;
                }
            }
            if (b_rem >= 64) {
                b_lo64 = esimd::block_load<uint16_t, 64>(bp, props64);
                b_hi64 = esimd::block_load<uint16_t, 64>(bp + n_stride, props64);
            } else if (b_rem >= 32) {
                b_lo64 = 0;
                b_hi64 = 0;
                b_lo64.template select<32, 1>(0) = esimd::block_load<uint16_t, 32>(bp, props64);
                b_hi64.template select<32, 1>(0) = esimd::block_load<uint16_t, 32>(bp + n_stride, props64);
            } else {
                b_lo64 = 0;
                b_hi64 = 0;
            }
        } else {
            a_reg[0] = esimd::block_load<uint16_t, 32>(ap, props64);
            a_reg[1] = esimd::block_load<uint16_t, 32>(ap + k_stride, props64);
            a_reg[2] = esimd::block_load<uint16_t, 32>(ap + 2 * k_stride, props64);
            a_reg[3] = esimd::block_load<uint16_t, 32>(ap + 3 * k_stride, props64);
            b_lo64 = esimd::block_load<uint16_t, 64>(bp, props128);
            b_hi64 = esimd::block_load<uint16_t, 64>(bp + n_stride, props128);
        }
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
        esimd_simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(a_slm_read_off);
        const int b0_off = kABufBytes + (tid_n * 4) * kBOpBytes;
        esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(b0_off + 0 * kBOpBytes);
        esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(b0_off + 1 * kBOpBytes);
        esimd_simd<bf16, 128> b2 = esimd::slm_block_load<bf16, 128>(b0_off + 2 * kBOpBytes);
        esimd_simd<bf16, 128> b3 = esimd::slm_block_load<bf16, 128>(b0_off + 3 * kBOpBytes);
        esimd_simd<bf16, 64> a0 = a01.template select<64, 1>(0);
        esimd_simd<bf16, 64> a1 = a01.template select<64, 1>(64);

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
        esimd_simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(kAStepBytes + a_slm_read_off);
        const int b0_off = kABufBytes + (kBNtiles + tid_n * 4) * kBOpBytes;
        esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(b0_off + 0 * kBOpBytes);
        esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(b0_off + 1 * kBOpBytes);
        esimd_simd<bf16, 128> b2 = esimd::slm_block_load<bf16, 128>(b0_off + 2 * kBOpBytes);
        esimd_simd<bf16, 128> b3 = esimd::slm_block_load<bf16, 128>(b0_off + 3 * kBOpBytes);
        esimd_simd<bf16, 64> a0 = a01.template select<64, 1>(0);
        esimd_simd<bf16, 64> a1 = a01.template select<64, 1>(64);

        // Consume a01, b0, b1, b2, b3 once -> all 5 SLM reads retired!
        acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
        acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
        acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], b2, a0);
        acc[0][3] = esimd::xmx::dpasw<8, 8, float>(acc[0][3], b3, a0);
        if (do_signal) {
            sbar_signal();
        }
        acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
        acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
        acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], b2, a1);
        acc[1][3] = esimd::xmx::dpasw<8, 8, float>(acc[1][3], b3, a1);
    };

    stage_load();
    stage_store();
    slm_fence_group();
    sbar_signal();
    if (nk > 1) stage_load();
    sbar_wait();

    if (nk == 1) {
        compute_kstep0();
        compute_kstep1(false);
    } else {
        for (int kt = 0; kt < nk - 2; ++kt) {
            compute_kstep0();
            compute_kstep1(true);
            sbar_wait();
            stage_store();
            slm_fence_group();
            sbar_signal();
            stage_load();
            sbar_wait();
        }
        compute_kstep0();
        compute_kstep1(true);
        sbar_wait();
        stage_store();
        slm_fence_group();
        sbar_signal();
        sbar_wait();
        compute_kstep0();
        compute_kstep1(false);
    }

    const int m_base = bm * kBM_ + tid_m * 16;
    const int n_base = bn * kBN_ + tid_n * 32;
    if constexpr (GuardM) {
        if (n_base >= N) return;
    }
    esimd_simd<float, 16> bias0(0.0f), bias1(0.0f);
    if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU ||
                  Epi == EpilogueKind::BiasResidualAdd) {
        esimd_simd<bf16, 32> b32 = esimd::block_load<bf16, 32>(bias + n_base, esimd::overaligned<64>);
        bias0 = esimd::convert<float>(b32.template select<16, 1>(0).read());
        bias1 = esimd::convert<float>(b32.template select<16, 1>(16).read());
    }

#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int row = m_base + h * 8 + m;
            if constexpr (GuardM) {
                if (row >= M) continue;
            }
            esimd_simd<float, 16> r0, r1;
            r0.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
            r0.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
            r1.template select<8, 1>(0) = acc[h][2].template select<8, 1>(m * 8);
            r1.template select<8, 1>(8) = acc[h][3].template select<8, 1>(m * 8);
            const size_t c_off = static_cast<size_t>(row) * N + n_base;
            grf256_epilogue_store32<Epi>(r0, r1, bias0, bias1, C, residual, c_off);
        }
    }
}

// =========================================================================
// Engine N-32K: Narrow-M High-Bandwidth 64x64, BK=64, 32 KB Double-Buffered
// =========================================================================
// WG=32 (8x4), TM=8, TN=16, GRF=256, SLM=32 KB (2 WGs/DSS = 64 WGs full wave on 64x4096!)
// Only 4 x 128B global loads per BK=64 (ZERO branches, HALF barriers = 64 for K=4096!)
template <EpilogueKind Epi>
SYCL_ESIMD_FUNCTION inline void bf16_gemm_64x64_bk64_body(
    sycl::nd_item<1> it,
    const bf16* A, const bf16* B, bf16* C,
    const bf16* bias, const bf16* residual,
    int N, int K, int grid_n) {
    constexpr int kBM_ = 64;
    constexpr int kBN_ = 64;
    constexpr int kBK_ = 64;
    constexpr int kSteps = 4;
    constexpr int kBNtiles = 8;
    constexpr int kAStepBytes = kBM_ * kDpasK16 * 2;           // 2048
    constexpr int kABufBytes = kSteps * kAStepBytes;           // 8192
    constexpr int kBBufBytes = kSteps * kBNtiles * kBOpBytes;  // 8192
    constexpr int kStageBytes = kABufBytes + kBBufBytes;       // 16384
    constexpr int kSlmBytes = 2 * kStageBytes;                 // 32768 (32 KB -> 2 WGs/DSS!)

    esimd::slm_init<kSlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int bm = gid / grid_n;
    const int bn = gid % grid_n;
    const int tid_m = tid >> 2;    // 0..7
    const int tid_n = tid & 3;     // 0..3
    const int lane_half = tid & 1; // 0..1
    const int nk = K / kBK_;

    const int a_read_off = tid_m * 256 + lane_half * 128;
    const int b_kstep = tid >> 3;  // 0..3
    const int b_i_in = tid & 7;    // 0..7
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

    // Only 4 x 128B global loads total per BK=64!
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
            esimd_simd<bf16, 64> ah =
                esimd::slm_block_load<bf16, 64>(a_base + ks * kAStepBytes + a_read_off);
            const int boff = b_base + (ks * kBNtiles + tid_n * 2) * kBOpBytes;
            esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(boff);
            esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(boff + kBOpBytes);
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
    if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU ||
                  Epi == EpilogueKind::BiasResidualAdd) {
        bias_v = esimd::convert<float>(esimd::block_load<bf16, 16>(bias + col0, esimd::overaligned<32>));
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        esimd_simd<float, 16> r0;
        r0.template select<8, 1>(0) = acc0.template select<8, 1>(m * 8);
        r0.template select<8, 1>(8) = acc1.template select<8, 1>(m * 8);
        const size_t c_off = static_cast<size_t>(row0 + m) * N + col0;
        grf256_epilogue_store16<Epi>(r0, bias_v, C, residual, c_off);
    }
}

// --- Functors ---
template <EpilogueKind Epi>
struct Bf16Gemm128x256Wg64NoExtra {
    const bf16* A; const bf16* B; bf16* C;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x256_db48k_wg64_body<Epi>(it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle);
    }
};

template <EpilogueKind Epi>
struct Bf16Gemm128x256Wg64Bias {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x256_db48k_wg64_body<Epi>(it, A, B, C, bias, nullptr, N, K, grid_n, swizzle);
    }
};

struct Bf16Gemm128x256Wg64Res {
    const bf16* A; const bf16* B; bf16* C; const bf16* residual;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x256_db48k_wg64_body<EpilogueKind::ResidualAdd>(it, A, B, C, nullptr, residual, N, K, grid_n, swizzle);
    }
};

struct Bf16Gemm128x256Wg64BiasRes {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias; const bf16* residual;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x256_db48k_wg64_body<EpilogueKind::BiasResidualAdd>(it, A, B, C, bias, residual, N, K, grid_n, swizzle);
    }
};

template <EpilogueKind Epi>
struct Bf16Gemm256x128NoExtra {
    const bf16* A; const bf16* B; bf16* C;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_256x128_sb24k_body<Epi>(it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle);
    }
};

template <EpilogueKind Epi>
struct Bf16Gemm256x128Bias {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_256x128_sb24k_body<Epi>(it, A, B, C, bias, nullptr, N, K, grid_n, swizzle);
    }
};

struct Bf16Gemm256x128Res {
    const bf16* A; const bf16* B; bf16* C; const bf16* residual;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_256x128_sb24k_body<EpilogueKind::ResidualAdd>(it, A, B, C, nullptr, residual, N, K, grid_n, swizzle);
    }
};

struct Bf16Gemm256x128BiasRes {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias; const bf16* residual;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_256x128_sb24k_body<EpilogueKind::BiasResidualAdd>(it, A, B, C, bias, residual, N, K, grid_n, swizzle);
    }
};

template <EpilogueKind Epi>
struct Bf16Gemm128x128NoExtra {
    const bf16* A; const bf16* B; bf16* C;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_sb16k_body<false, Epi>(it, A, B, C, nullptr, nullptr, 0, N, K, grid_n, swizzle);
    }
};

template <EpilogueKind Epi>
struct Bf16Gemm128x128Bias {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_sb16k_body<false, Epi>(it, A, B, C, bias, nullptr, 0, N, K, grid_n, swizzle);
    }
};

struct Bf16Gemm128x128Res {
    const bf16* A; const bf16* B; bf16* C; const bf16* residual;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_sb16k_body<false, EpilogueKind::ResidualAdd>(it, A, B, C, nullptr, residual, 0, N, K, grid_n, swizzle);
    }
};

struct Bf16Gemm128x128BiasRes {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias; const bf16* residual;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_sb16k_body<false, EpilogueKind::BiasResidualAdd>(it, A, B, C, bias, residual, 0, N, K, grid_n, swizzle);
    }
};

template <EpilogueKind Epi>
struct Bf16Gemm128x128GuardNoExtra {
    const bf16* A; const bf16* B; bf16* C;
    int M; int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_sb16k_body<true, Epi>(it, A, B, C, nullptr, nullptr, M, N, K, grid_n, swizzle);
    }
};

template <EpilogueKind Epi>
struct Bf16Gemm128x128GuardBias {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias;
    int M; int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_sb16k_body<true, Epi>(it, A, B, C, bias, nullptr, M, N, K, grid_n, swizzle);
    }
};

struct Bf16Gemm128x128GuardRes {
    const bf16* A; const bf16* B; bf16* C; const bf16* residual;
    int M; int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_sb16k_body<true, EpilogueKind::ResidualAdd>(it, A, B, C, nullptr, residual, M, N, K, grid_n, swizzle);
    }
};

struct Bf16Gemm128x128GuardBiasRes {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias; const bf16* residual;
    int M; int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_sb16k_body<true, EpilogueKind::BiasResidualAdd>(it, A, B, C, bias, residual, M, N, K, grid_n, swizzle);
    }
};

template <EpilogueKind Epi>
struct Bf16Gemm64x64NoExtra {
    const bf16* A; const bf16* B; bf16* C;
    int N; int K; int grid_n;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_64x64_bk64_body<Epi>(it, A, B, C, nullptr, nullptr, N, K, grid_n);
    }
};

template <EpilogueKind Epi>
struct Bf16Gemm64x64Bias {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias;
    int N; int K; int grid_n;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_64x64_bk64_body<Epi>(it, A, B, C, bias, nullptr, N, K, grid_n);
    }
};

struct Bf16Gemm64x64Res {
    const bf16* A; const bf16* B; bf16* C; const bf16* residual;
    int N; int K; int grid_n;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_64x64_bk64_body<EpilogueKind::ResidualAdd>(it, A, B, C, nullptr, residual, N, K, grid_n);
    }
};

struct Bf16Gemm64x64BiasRes {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias; const bf16* residual;
    int N; int K; int grid_n;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_64x64_bk64_body<EpilogueKind::BiasResidualAdd>(it, A, B, C, bias, residual, N, K, grid_n);
    }
};

template <EpilogueKind Epi, bool StreamB = false, bool L1StreamB = false>
struct Bf16Gemm128x256Cab4NoExtra {
    const bf16* A; const bf16* B; bf16* C;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x256_cab4_body<Epi, StreamB, L1StreamB>(it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle);
    }
};

template <EpilogueKind Epi, bool StreamB = false>
struct Bf16Gemm128x256Cab4Bias {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x256_cab4_body<Epi, StreamB>(it, A, B, C, bias, nullptr, N, K, grid_n, swizzle);
    }
};

template <bool StreamB = false>
struct Bf16Gemm128x256Cab4Res {
    const bf16* A; const bf16* B; bf16* C; const bf16* residual;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x256_cab4_body<EpilogueKind::ResidualAdd, StreamB>(it, A, B, C, nullptr, residual, N, K, grid_n, swizzle);
    }
};

template <bool StreamB = false>
struct Bf16Gemm128x256Cab4BiasRes {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias; const bf16* residual;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x256_cab4_body<EpilogueKind::BiasResidualAdd, StreamB>(it, A, B, C, bias, residual, N, K, grid_n, swizzle);
    }
};

// Dispatch mode:
//   7 = 128x256 cab4 48KB WG=32 (M>=512, M%128==0, N%256==0, K%64==0)
//   0 = 256x128 SB 24KB WG=32 (M%256==0, N%128==0, K%64==0)
//   1 = 128x128 SB 16KB WG=32 unguarded (M%128==0, N%128==0, K%32==0)
//   2 = 128x128 SB 16KB WG=32 M-guarded (M>64, N%128==0, K%32==0)
//   3 =  64x64  BK64 32KB WG=32 (M%64==0, N%64==0, K%64==0, M<=64)
//   6 = 128x256 cab4 48KB WG=32 Stream-B (LM-head M==128, N>=8192, K%64==0)
inline int select_grf256_mode(int64_t M, int64_t N, int64_t K,
                              bool a_aligned128 = true, bool b_aligned128 = true) noexcept {
    if (a_aligned128 && b_aligned128 && M <= 64 && (M % 64 == 0) && (N % 64 == 0) && (K % 64 == 0)) return 3;
    if (b_aligned128 && (M == 128) && (N >= 8192) && (N % 256 == 0) && (K % 64 == 0)) return 6;
    if (b_aligned128 && (M >= 512) && (M % 128 == 0) && (N % 256 == 0) && (K % 64 == 0)) return 7;
    if (b_aligned128 && (M % 256 == 0) && (N % 128 == 0) && (K % 64 == 0)) return 0;
    if (b_aligned128 && (M % 128 == 0) && (N % 128 == 0) && (K % 32 == 0)) return 1;
    return 2; // GuardM 128x128 (64B-aligned A/B/C, M > 0, N % 32 == 0, K % 32 == 0)
}

inline int validate_bf16_gemm_grf256(const TensorView& A, const TensorView& B, const TensorView& C,
                                     EpilogueKind epi, const TensorView* bias,
                                     const TensorView* residual, const char* op_name) {
    if (!A.valid() || !B.valid() || !C.valid() || A.ndim != 2 || B.ndim != 2 || C.ndim != 2) {
        throw AurexException(std::string(op_name) + " requires valid 2D tensors A[M,K], B[K,N], C[M,N]");
    }
    if (A.dtype != DType::BF16 || B.dtype != DType::BF16 || C.dtype != DType::BF16 ||
        B.layout != BLayout::RowMajor) {
        throw AurexException(std::string(op_name) + " requires RowMajor BF16 A, B, C");
    }
    const int64_t M = A.shape[0];
    const int64_t K = A.shape[1];
    const int64_t N = B.shape[1];
    if (M <= 0 || K <= 0 || N <= 0 || B.shape[0] != K || C.shape[0] != M || C.shape[1] != N) {
        throw AurexException(std::string(op_name) + " requires positive matching dimensions");
    }
    if ((N % 32) != 0 || (K % 32) != 0) {
        throw AurexException(std::string(op_name) + " requires N % 32 == 0 and K % 32 == 0");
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
            throw AurexException(std::string(op_name) + ": unsupported epilogue");
    }
    const bool needs_bias = (epi == EpilogueKind::Bias || epi == EpilogueKind::BiasSiLU ||
                             epi == EpilogueKind::BiasResidualAdd);
    const bool needs_res = (epi == EpilogueKind::ResidualAdd ||
                            epi == EpilogueKind::BiasResidualAdd);
    if (needs_bias && (!bias || !bias->valid() || bias->dtype != DType::BF16 || bias->numel() < N)) {
        throw AurexException(std::string(op_name) + " epilogue requires valid BF16 bias[N]");
    }
    if (needs_res && (!residual || !residual->valid() || residual->dtype != DType::BF16 ||
                      residual->numel() < C.numel())) {
        throw AurexException(std::string(op_name) + " epilogue requires valid BF16 residual[M,N]");
    }
    const bool a128 = ((reinterpret_cast<uintptr_t>(A.data) & 127u) == 0);
    const bool b128 = ((reinterpret_cast<uintptr_t>(B.data) & 127u) == 0);
    const int mode = select_grf256_mode(M, N, K, a128, b128);
    const uintptr_t c_align_mask = (mode == 3) ? 31u : 63u;
    if (((reinterpret_cast<uintptr_t>(A.data) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(B.data) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(C.data) & c_align_mask) != 0)) {
        throw AurexException(std::string(op_name) + " requires 64B-aligned A/B and aligned C buffers");
    }
    if (needs_bias && ((reinterpret_cast<uintptr_t>(bias->data) & c_align_mask) != 0)) {
        throw AurexException(std::string(op_name) + " requires aligned bias buffer");
    }
    if (needs_res && ((reinterpret_cast<uintptr_t>(residual->data) & c_align_mask) != 0)) {
        throw AurexException(std::string(op_name) + " requires aligned residual buffer");
    }
    return mode;
}

template <int Mode, EpilogueKind Epi>
void launch_mode_eager(Context& ctx, const TensorView& A, const TensorView& B,
                       const TensorView& C, const TensorView* bias,
                       const TensorView* residual) {
    constexpr int kWG_ = 32;
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(B.shape[1]);
    if constexpr (Mode == 7) {
        const int grid_m = M / 128;
        const int grid_n = N / 256;
        const int swz = choose_swizzle_128x256(grid_m, grid_n, K);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kWG_), sycl::range<1>(kWG_));
        if constexpr (Epi == EpilogueKind::None) {
            if (static_cast<int64_t>(M) * N >= 1024LL * 4096LL) {
                ctx.sycl_queue().parallel_for(ndr, Bf16Gemm128x256Cab4NoExtra<Epi, false, true>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), N, K, grid_n, swz});
            } else {
                ctx.sycl_queue().parallel_for(ndr, Bf16Gemm128x256Cab4NoExtra<Epi, false, false>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), N, K, grid_n, swz});
            }
        } else if constexpr (Epi == EpilogueKind::SiLU) {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm128x256Cab4NoExtra<Epi, false, false>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), N, K, grid_n, swz});
        } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm128x256Cab4Bias<Epi, false>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), bias->ptr<bf16>(), N, K, grid_n, swz});
        } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm128x256Cab4Res<false>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), residual->ptr<bf16>(), N, K, grid_n, swz});
        } else {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm128x256Cab4BiasRes<false>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), bias->ptr<bf16>(), residual->ptr<bf16>(), N, K, grid_n, swz});
        }
    } else if constexpr (Mode == 6) {
        const int grid_m = M / 128;
        const int grid_n = N / 256;
        const int swz = choose_swizzle_128x256(grid_m, grid_n);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kWG_), sycl::range<1>(kWG_));
        if constexpr (Epi == EpilogueKind::None || Epi == EpilogueKind::SiLU) {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm128x256Cab4NoExtra<Epi, true>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), N, K, grid_n, swz});
        } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm128x256Cab4Bias<Epi, true>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), bias->ptr<bf16>(), N, K, grid_n, swz});
        } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm128x256Cab4Res<true>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), residual->ptr<bf16>(), N, K, grid_n, swz});
        } else {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm128x256Cab4BiasRes<true>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), bias->ptr<bf16>(), residual->ptr<bf16>(), N, K, grid_n, swz});
        }
    } else if constexpr (Mode == 3) {
        const int grid_m = M / 64;
        const int grid_n = N / 64;
        auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kWG_), sycl::range<1>(kWG_));
        if constexpr (Epi == EpilogueKind::None || Epi == EpilogueKind::SiLU) {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm64x64NoExtra<Epi>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), N, K, grid_n});
        } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm64x64Bias<Epi>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), bias->ptr<bf16>(), N, K, grid_n});
        } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm64x64Res{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), residual->ptr<bf16>(), N, K, grid_n});
        } else {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm64x64BiasRes{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), bias->ptr<bf16>(), residual->ptr<bf16>(), N, K, grid_n});
        }
    } else if constexpr (Mode == 0) {
        const int grid_m = M / 256;
        const int grid_n = N / 128;
        const int swz = choose_swizzle_256x128(grid_m, grid_n, K);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kWG_), sycl::range<1>(kWG_));
        if constexpr (Epi == EpilogueKind::None || Epi == EpilogueKind::SiLU) {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm256x128NoExtra<Epi>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), N, K, grid_n, swz});
        } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm256x128Bias<Epi>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), bias->ptr<bf16>(), N, K, grid_n, swz});
        } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm256x128Res{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), residual->ptr<bf16>(), N, K, grid_n, swz});
        } else {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm256x128BiasRes{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), bias->ptr<bf16>(), residual->ptr<bf16>(), N, K, grid_n, swz});
        }
    } else if constexpr (Mode == 1) {
        const int grid_m = M / 128;
        const int grid_n = N / 128;
        const int swz = choose_swizzle_128x128(grid_m, grid_n);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kWG_), sycl::range<1>(kWG_));
        if constexpr (Epi == EpilogueKind::None || Epi == EpilogueKind::SiLU) {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm128x128NoExtra<Epi>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), N, K, grid_n, swz});
        } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm128x128Bias<Epi>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), bias->ptr<bf16>(), N, K, grid_n, swz});
        } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm128x128Res{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), residual->ptr<bf16>(), N, K, grid_n, swz});
        } else {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm128x128BiasRes{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), bias->ptr<bf16>(), residual->ptr<bf16>(), N, K, grid_n, swz});
        }
    } else {
        const int grid_m = (M + 127) / 128;
        const int grid_n = (N + 127) / 128;
        const int swz = choose_swizzle_128x128(grid_m, grid_n);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kWG_), sycl::range<1>(kWG_));
        if constexpr (Epi == EpilogueKind::None || Epi == EpilogueKind::SiLU) {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm128x128GuardNoExtra<Epi>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), M, N, K, grid_n, swz});
        } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm128x128GuardBias<Epi>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), bias->ptr<bf16>(), M, N, K, grid_n, swz});
        } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm128x128GuardRes{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), residual->ptr<bf16>(), M, N, K, grid_n, swz});
        } else {
            ctx.sycl_queue().parallel_for(ndr, Bf16Gemm128x128GuardBiasRes{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), bias->ptr<bf16>(), residual->ptr<bf16>(), M, N, K, grid_n, swz});
        }
    }
}

template <int Mode, EpilogueKind Epi>
void append_mode_l0_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                         const TensorView& A, const TensorView& B, const TensorView& C,
                         const TensorView* bias, const TensorView* residual) {
    constexpr int kWG_ = 32;
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(B.shape[1]);
    const bf16* a_ptr = A.ptr<bf16>();
    const bf16* b_ptr = B.ptr<bf16>();
    bf16* c_ptr = C.ptr<bf16>();
    ze_kernel_handle_t zk = nullptr;
    uint32_t wgs = 0;

    if constexpr (Mode == 7) {
        const int grid_m = M / 128;
        const int grid_n = N / 256;
        wgs = static_cast<uint32_t>(grid_m * grid_n);
        const int swz = choose_swizzle_128x256(grid_m, grid_n, K);
        const std::string key = "bf16_gemm_grf256_cab4_128x256_e" + std::to_string(static_cast<int>(Epi));
        if constexpr (Epi == EpilogueKind::None) {
            if (static_cast<int64_t>(M) * N >= 1024LL * 4096LL) {
                zk = ctx.kernel_registry().get_or_load<Bf16Gemm128x256Cab4NoExtra<Epi, false, true>>(
                    ctx, "bf16_gemm_grf256_cab4_128x256_l1sb_e0", 7).ze_kernel;
            } else {
                zk = ctx.kernel_registry().get_or_load<Bf16Gemm128x256Cab4NoExtra<Epi, false, false>>(
                    ctx, key, 7).ze_kernel;
            }
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "c256 a0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "c256 a1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "c256 a2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(N), &N), "c256 a3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(K), &K), "c256 a4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(grid_n), &grid_n), "c256 a5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(swz), &swz), "c256 a6");
        } else if constexpr (Epi == EpilogueKind::SiLU) {
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm128x256Cab4NoExtra<Epi, false, false>>(ctx, key, 7).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "c256 a0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "c256 a1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "c256 a2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(N), &N), "c256 a3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(K), &K), "c256 a4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(grid_n), &grid_n), "c256 a5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(swz), &swz), "c256 a6");
        } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
            const bf16* bp = bias->ptr<bf16>();
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm128x256Cab4Bias<Epi, false>>(ctx, key, 8).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "c256 a0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "c256 a1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "c256 a2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "c256 a3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "c256 a4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "c256 a5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "c256 a6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "c256 a7");
        } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
            const bf16* rp = residual->ptr<bf16>();
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm128x256Cab4Res<false>>(ctx, key, 8).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "c256 a0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "c256 a1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "c256 a2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(rp), &rp), "c256 a3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "c256 a4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "c256 a5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "c256 a6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "c256 a7");
        } else {
            const bf16* bp = bias->ptr<bf16>();
            const bf16* rp = residual->ptr<bf16>();
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm128x256Cab4BiasRes<false>>(ctx, key, 9).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "c256 a0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "c256 a1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "c256 a2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "c256 a3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(rp), &rp), "c256 a4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "c256 a5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "c256 a6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "c256 a7");
            ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swz), &swz), "c256 a8");
        }
    } else if constexpr (Mode == 6) {
        const int grid_m = M / 128;
        const int grid_n = N / 256;
        wgs = static_cast<uint32_t>(grid_m * grid_n);
        const int swz = choose_swizzle_128x256(grid_m, grid_n);
        const std::string key = "bf16_gemm_grf256_cab4_128x256s_e" + std::to_string(static_cast<int>(Epi));
        if constexpr (Epi == EpilogueKind::None || Epi == EpilogueKind::SiLU) {
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm128x256Cab4NoExtra<Epi, true>>(ctx, key, 7).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "c256s a0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "c256s a1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "c256s a2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(N), &N), "c256s a3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(K), &K), "c256s a4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(grid_n), &grid_n), "c256s a5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(swz), &swz), "c256s a6");
        } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
            const bf16* bp = bias->ptr<bf16>();
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm128x256Cab4Bias<Epi, true>>(ctx, key, 8).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "c256s a0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "c256s a1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "c256s a2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "c256s a3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "c256s a4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "c256s a5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "c256s a6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "c256s a7");
        } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
            const bf16* rp = residual->ptr<bf16>();
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm128x256Cab4Res<true>>(ctx, key, 8).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "c256s a0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "c256s a1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "c256s a2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(rp), &rp), "c256s a3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "c256s a4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "c256s a5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "c256s a6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "c256s a7");
        } else {
            const bf16* bp = bias->ptr<bf16>();
            const bf16* rp = residual->ptr<bf16>();
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm128x256Cab4BiasRes<true>>(ctx, key, 9).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "c256s a0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "c256s a1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "c256s a2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "c256s a3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(rp), &rp), "c256s a4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "c256s a5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "c256s a6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "c256s a7");
            ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swz), &swz), "c256s a8");
        }
    } else if constexpr (Mode == 3) {
        const int grid_m = M / 64;
        const int grid_n = N / 64;
        wgs = static_cast<uint32_t>(grid_m * grid_n);
        const std::string key = "bf16_gemm_grf256_n64_e" + std::to_string(static_cast<int>(Epi));
        if constexpr (Epi == EpilogueKind::None || Epi == EpilogueKind::SiLU) {
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm64x64NoExtra<Epi>>(ctx, key, 6).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "n64 a0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "n64 a1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "n64 a2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(N), &N), "n64 a3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(K), &K), "n64 a4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(grid_n), &grid_n), "n64 a5");
        } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
            const bf16* bp = bias->ptr<bf16>();
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm64x64Bias<Epi>>(ctx, key, 7).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "n64 a0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "n64 a1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "n64 a2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "n64 a3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "n64 a4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "n64 a5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "n64 a6");
        } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
            const bf16* rp = residual->ptr<bf16>();
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm64x64Res>(ctx, key, 7).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "n64 a0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "n64 a1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "n64 a2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(rp), &rp), "n64 a3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "n64 a4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "n64 a5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "n64 a6");
        } else {
            const bf16* bp = bias->ptr<bf16>();
            const bf16* rp = residual->ptr<bf16>();
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm64x64BiasRes>(ctx, key, 8).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "n64 a0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "n64 a1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "n64 a2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "n64 a3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(rp), &rp), "n64 a4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "n64 a5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "n64 a6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "n64 a7");
        }
    } else if constexpr (Mode == 0) {
        const int grid_m = M / 256;
        const int grid_n = N / 128;
        wgs = static_cast<uint32_t>(grid_m * grid_n);
        const int swz = choose_swizzle_256x128(grid_m, grid_n, K);
        const std::string key = "bf16_gemm_grf256_cab4_256x128_e" + std::to_string(static_cast<int>(Epi));
        if constexpr (Epi == EpilogueKind::None || Epi == EpilogueKind::SiLU) {
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm256x128NoExtra<Epi>>(ctx, key, 7).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "g arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "g arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "g arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(N), &N), "g arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(K), &K), "g arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(grid_n), &grid_n), "g arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(swz), &swz), "g arg6");
        } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
            const bf16* bp = bias->ptr<bf16>();
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm256x128Bias<Epi>>(ctx, key, 8).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "g arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "g arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "g arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "g arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "g arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "g arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "g arg6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "g arg7");
        } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
            const bf16* rp = residual->ptr<bf16>();
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm256x128Res>(ctx, key, 8).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "g arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "g arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "g arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(rp), &rp), "g arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "g arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "g arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "g arg6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "g arg7");
        } else {
            const bf16* bp = bias->ptr<bf16>();
            const bf16* rp = residual->ptr<bf16>();
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm256x128BiasRes>(ctx, key, 9).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "g arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "g arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "g arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "g arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(rp), &rp), "g arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "g arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "g arg6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "g arg7");
            ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swz), &swz), "g arg8");
        }
    } else if constexpr (Mode == 1) {
        const int grid_m = M / 128;
        const int grid_n = N / 128;
        wgs = static_cast<uint32_t>(grid_m * grid_n);
        const int swz = choose_swizzle_128x128(grid_m, grid_n);
        const std::string key = "bf16_gemm_grf256_sb16k_128x128_e" + std::to_string(static_cast<int>(Epi));
        if constexpr (Epi == EpilogueKind::None || Epi == EpilogueKind::SiLU) {
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm128x128NoExtra<Epi>>(ctx, key, 7).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "b arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "b arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "b arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(N), &N), "b arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(K), &K), "b arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(grid_n), &grid_n), "b arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(swz), &swz), "b arg6");
        } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
            const bf16* bp = bias->ptr<bf16>();
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm128x128Bias<Epi>>(ctx, key, 8).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "b arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "b arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "b arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "b arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "b arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "b arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "b arg6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "b arg7");
        } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
            const bf16* rp = residual->ptr<bf16>();
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm128x128Res>(ctx, key, 8).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "b arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "b arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "b arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(rp), &rp), "b arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "b arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "b arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "b arg6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "b arg7");
        } else {
            const bf16* bp = bias->ptr<bf16>();
            const bf16* rp = residual->ptr<bf16>();
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm128x128BiasRes>(ctx, key, 9).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "b arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "b arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "b arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "b arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(rp), &rp), "b arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "b arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "b arg6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "b arg7");
            ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swz), &swz), "b arg8");
        }
    } else {
        const int grid_m = (M + 127) / 128;
        const int grid_n = (N + 127) / 128;
        wgs = static_cast<uint32_t>(grid_m * grid_n);
        const int swz = choose_swizzle_128x128(grid_m, grid_n);
        const std::string key = "bf16_gemm_grf256_sb16k_128x128g_e" + std::to_string(static_cast<int>(Epi));
        if constexpr (Epi == EpilogueKind::None || Epi == EpilogueKind::SiLU) {
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm128x128GuardNoExtra<Epi>>(ctx, key, 8).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "bg arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "bg arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "bg arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(M), &M), "bg arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "bg arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "bg arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "bg arg6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "bg arg7");
        } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
            const bf16* bp = bias->ptr<bf16>();
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm128x128GuardBias<Epi>>(ctx, key, 9).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "bg arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "bg arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "bg arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "bg arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(M), &M), "bg arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "bg arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "bg arg6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "bg arg7");
            ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swz), &swz), "bg arg8");
        } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
            const bf16* rp = residual->ptr<bf16>();
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm128x128GuardRes>(ctx, key, 9).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "bg arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "bg arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "bg arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(rp), &rp), "bg arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(M), &M), "bg arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "bg arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "bg arg6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "bg arg7");
            ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swz), &swz), "bg arg8");
        } else {
            const bf16* bp = bias->ptr<bf16>();
            const bf16* rp = residual->ptr<bf16>();
            zk = ctx.kernel_registry().get_or_load<Bf16Gemm128x128GuardBiasRes>(ctx, key, 10).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "bg arg0");
            ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "bg arg1");
            ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "bg arg2");
            ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "bg arg3");
            ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(rp), &rp), "bg arg4");
            ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(M), &M), "bg arg5");
            ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(N), &N), "bg arg6");
            ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "bg arg7");
            ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(grid_n), &grid_n), "bg arg8");
            ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(swz), &swz), "bg arg9");
        }
    }
    ze_check(zeKernelSetGroupSize(zk, kWG_, 1, 1), "setGroupSize(grf_engine)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(grf_engine)");
}

template <int Mode>
void dispatch_mode_eager(Context& ctx, const TensorView& A, const TensorView& B,
                         const TensorView& C, EpilogueKind epi,
                         const TensorView* bias, const TensorView* residual) {
    switch (epi) {
        case EpilogueKind::None: launch_mode_eager<Mode, EpilogueKind::None>(ctx, A, B, C, bias, residual); return;
        case EpilogueKind::Bias: launch_mode_eager<Mode, EpilogueKind::Bias>(ctx, A, B, C, bias, residual); return;
        case EpilogueKind::SiLU: launch_mode_eager<Mode, EpilogueKind::SiLU>(ctx, A, B, C, bias, residual); return;
        case EpilogueKind::BiasSiLU: launch_mode_eager<Mode, EpilogueKind::BiasSiLU>(ctx, A, B, C, bias, residual); return;
        case EpilogueKind::ResidualAdd: launch_mode_eager<Mode, EpilogueKind::ResidualAdd>(ctx, A, B, C, bias, residual); return;
        case EpilogueKind::BiasResidualAdd: launch_mode_eager<Mode, EpilogueKind::BiasResidualAdd>(ctx, A, B, C, bias, residual); return;
        default: throw AurexException("Unsupported epilogue for gemm_bf16_grf256");
    }
}

template <int Mode>
void dispatch_mode_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                      const TensorView& A, const TensorView& B, const TensorView& C,
                      EpilogueKind epi, const TensorView* bias, const TensorView* residual) {
    switch (epi) {
        case EpilogueKind::None: append_mode_l0_impl<Mode, EpilogueKind::None>(ctx, cmd_list, A, B, C, bias, residual); return;
        case EpilogueKind::Bias: append_mode_l0_impl<Mode, EpilogueKind::Bias>(ctx, cmd_list, A, B, C, bias, residual); return;
        case EpilogueKind::SiLU: append_mode_l0_impl<Mode, EpilogueKind::SiLU>(ctx, cmd_list, A, B, C, bias, residual); return;
        case EpilogueKind::BiasSiLU: append_mode_l0_impl<Mode, EpilogueKind::BiasSiLU>(ctx, cmd_list, A, B, C, bias, residual); return;
        case EpilogueKind::ResidualAdd: append_mode_l0_impl<Mode, EpilogueKind::ResidualAdd>(ctx, cmd_list, A, B, C, bias, residual); return;
        case EpilogueKind::BiasResidualAdd: append_mode_l0_impl<Mode, EpilogueKind::BiasResidualAdd>(ctx, cmd_list, A, B, C, bias, residual); return;
        default: throw AurexException("Unsupported epilogue for gemm_bf16_grf256");
    }
}

} // namespace

void gemm_bf16_grf256(Context& ctx, const TensorView& A, const TensorView& B,
                      const TensorView& C, EpilogueKind epi,
                      const TensorView* bias, const TensorView* residual) {
    const int mode = validate_bf16_gemm_grf256(A, B, C, epi, bias, residual, "gemm_bf16_grf256");
    if (mode == 7) dispatch_mode_eager<7>(ctx, A, B, C, epi, bias, residual);
    else if (mode == 6) dispatch_mode_eager<6>(ctx, A, B, C, epi, bias, residual);
    else if (mode == 3) dispatch_mode_eager<3>(ctx, A, B, C, epi, bias, residual);
    else if (mode == 0) dispatch_mode_eager<0>(ctx, A, B, C, epi, bias, residual);
    else if (mode == 1) dispatch_mode_eager<1>(ctx, A, B, C, epi, bias, residual);
    else dispatch_mode_eager<2>(ctx, A, B, C, epi, bias, residual);
}

namespace detail {

std::string append_gemm_bf16_grf256_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& A, const TensorView& B,
                                       const TensorView& C, EpilogueKind epi,
                                       const TensorView* bias,
                                       const TensorView* residual) {
    if (!cmd_list) throw AurexException("append_gemm_bf16_grf256_l0: null cmd_list");
    const int mode = validate_bf16_gemm_grf256(A, B, C, epi, bias, residual, "append_gemm_bf16_grf256_l0");
    if (mode == 7) {
        dispatch_mode_l0<7>(ctx, cmd_list, A, B, C, epi, bias, residual);
        return std::string("gemm_bf16_grf256_cab4_128x256[") + epilogue_name(epi) + "]";
    }
    if (mode == 6) {
        dispatch_mode_l0<6>(ctx, cmd_list, A, B, C, epi, bias, residual);
        return std::string("gemm_bf16_grf256_cab4_128x256s[") + epilogue_name(epi) + "]";
    }
    if (mode == 3) {
        dispatch_mode_l0<3>(ctx, cmd_list, A, B, C, epi, bias, residual);
        return std::string("gemm_bf16_grf256_n64_bk64[") + epilogue_name(epi) + "]";
    }
    if (mode == 0) {
        dispatch_mode_l0<0>(ctx, cmd_list, A, B, C, epi, bias, residual);
        return std::string("gemm_bf16_grf256_sb24k_256x128[") + epilogue_name(epi) + "]";
    }
    if (mode == 1) {
        dispatch_mode_l0<1>(ctx, cmd_list, A, B, C, epi, bias, residual);
        return std::string("gemm_bf16_grf256_sb16k_128x128[") + epilogue_name(epi) + "]";
    }
    dispatch_mode_l0<2>(ctx, cmd_list, A, B, C, epi, bias, residual);
    return std::string("gemm_bf16_grf256_sb16k_128x128g[") + epilogue_name(epi) + "]";
}

} // namespace detail
} // namespace aurex
