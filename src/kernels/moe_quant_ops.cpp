#include "aurex/ops_moe_quant.hpp"
#include "aurex/ops_hc_moe.hpp"
#include "aurex/ops.hpp"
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

// =========================================================================
// Shared XMX Constants, Split-Barrier & Swizzle Helpers
// =========================================================================
constexpr int kBf16DpasK = 16;
constexpr int kBf16BOpBytes = 256; // 16 * 8 * 2 B
constexpr int kI8DpasK = 32;
constexpr int kI8BOpBytes = 256;   // 32 * 8 * 1 B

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

inline int choose_swizzle_2d(int grid_m, int grid_n) noexcept {
    if (grid_m * grid_n <= 64 || grid_n < 8) return 1;
    if ((grid_m % 8 == 0) && grid_n >= 8) return 8;
    if ((grid_m % 4 == 0) && grid_n >= 8) return 4;
    if (grid_m % 2 == 0) return 2;
    return 1;
}

SYCL_ESIMD_FUNCTION inline void mq_transpose_8x4_u32_to_slm(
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

SYCL_ESIMD_FUNCTION inline void mq_transpose_8x8_u32_to_slm(
    int slm_off,
    esimd_simd<uint32_t, 8> r0, esimd_simd<uint32_t, 8> r1,
    esimd_simd<uint32_t, 8> r2, esimd_simd<uint32_t, 8> r3,
    esimd_simd<uint32_t, 8> r4, esimd_simd<uint32_t, 8> r5,
    esimd_simd<uint32_t, 8> r6, esimd_simd<uint32_t, 8> r7) {
    mq_transpose_8x4_u32_to_slm(
        slm_off,
        r0.select<4, 1>(0).read(), r1.select<4, 1>(0).read(), r2.select<4, 1>(0).read(), r3.select<4, 1>(0).read(),
        r4.select<4, 1>(0).read(), r5.select<4, 1>(0).read(), r6.select<4, 1>(0).read(), r7.select<4, 1>(0).read());
    mq_transpose_8x4_u32_to_slm(
        slm_off + 128,
        r0.select<4, 1>(4).read(), r1.select<4, 1>(4).read(), r2.select<4, 1>(4).read(), r3.select<4, 1>(4).read(),
        r4.select<4, 1>(4).read(), r5.select<4, 1>(4).read(), r6.select<4, 1>(4).read(), r7.select<4, 1>(4).read());
}

// =========================================================================
// 1. MoE Grouped GEMM BF16 (Single-Launch Dynamic Tile Distribution)
// =========================================================================
// Engine A (Large/Prefill MoE): BM=128, BN=256, BK=32 (2xBK16 double-buffered 24 KB SLM),
//   WG=32 (4x8), TM=32, TN=32, acc[4][4] = 16 dpasw/BK16 = 32 dpasw/BK32, GRF=256 + split_barrier!
//   - 2 WGs/Xe-core = 64/64 HW threads active!
//   - NT: 32 threads = 32 N-tiles (8 cols/thread x 64B load), 4 x 64B SLM stores/half!
//   - NN: 32 threads = 8 k-pairs x 4 64-col segments (2 x 128B loads/half)!
//   - Full tiles run zero-branch split-barrier pipeline; boundary tiles run exact guarded XMX loop!
// Engine B (Small/Decode MoE): BM=64, BN=128, BK=32, WG=32 (4x8), SLM=24 KB, low tail waste!

constexpr int kGgLBM = 128;
constexpr int kGgLBN = 256;
constexpr int kGgLBK = 32;
constexpr int kGgWG = 32;
constexpr int kGgLBNtiles = kGgLBN / 8;                   // 32
constexpr int kGgLABufBytes = kGgLBM * kBf16DpasK * 2;    // 4096 (1 BK=16 half-stage)
constexpr int kGgLBBufBytes = kGgLBNtiles * kBf16BOpBytes; // 8192 (1 BK=16 half-stage)
constexpr int kGgLStageBytes = kGgLABufBytes + kGgLBBufBytes; // 12288
constexpr int kGgLSlmBytes = 2 * kGgLStageBytes;          // 24576 (24 KB -> 2 WGs/Xe-core!)

template <bool TransB, bool OutF32, bool HasBias>
SYCL_ESIMD_FUNCTION inline void grouped_gemm_bf16_large_body(
    sycl::nd_item<1> it,
    const bf16* A,
    const bf16* W,
    const int32_t* offsets,
    void* C_raw,
    const bf16* bias,
    int num_experts,
    int total_tokens,
    int N,
    int K) {
    esimd::slm_init<kGgLSlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int grid_n = (N + kGgLBN - 1) / kGgLBN;
    const int max_m_tiles = (total_tokens / kGgLBM) + num_experts;

    // 4-tile M-swizzle across N improves W[e] L3 reuse when an expert spans multiple M-tiles.
    int m_tile_idx = 0;
    int bn = 0;
    if (grid_n >= 4 && max_m_tiles >= 4) {
        constexpr int kSwz = 4;
        const int full_bands = max_m_tiles / kSwz;
        const int full_band_wgs = full_bands * kSwz * grid_n;
        if (gid < full_band_wgs) {
            const int band = gid / (kSwz * grid_n);
            const int in_band = gid % (kSwz * grid_n);
            m_tile_idx = band * kSwz + (in_band % kSwz);
            bn = in_band / kSwz;
        } else {
            const int rem_gid = gid - full_band_wgs;
            m_tile_idx = full_bands * kSwz + (rem_gid / grid_n);
            bn = rem_gid % grid_n;
        }
    } else {
        m_tile_idx = gid / grid_n;
        bn = gid % grid_n;
    }
    if (m_tile_idx >= max_m_tiles) return;

    // Device-side dynamic expert resolution (skips empty experts count==0).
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
        const int tiles = (cnt > 0) ? ((cnt + kGgLBM - 1) / kGgLBM) : 0;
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

    const int row_base = e_start + local_bm * kGgLBM;
    const int n_base = bn * kGgLBN;
    const int tid_m = tid >> 3;    // 0..3 (32 rows/thread)
    const int tid_n = tid & 7;     // 0..7 (32 cols/thread = 4 N-tiles)
    const int lane_half = tid & 1; // 0..1

    const int a_slm_store_off = (tid_m * 2 + lane_half) * 512 + ((tid & 7) >> 1) * 128;
    const int a_read_off = (tid_m * 2 + lane_half) * 512;
    const int b_read_off_base = kGgLABufBytes + (tid_n * 4) * kBf16BOpBytes;

    const uint16_t* a_u16 = reinterpret_cast<const uint16_t*>(A);
    const uint16_t* w_e = reinterpret_cast<const uint16_t*>(W) +
                          static_cast<size_t>(expert_id) * static_cast<size_t>(N) * K;

    esimd_simd<float, 64> acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;

    auto compute_half_from_regs = [&](esimd_simd<bf16, 128>& a01, esimd_simd<bf16, 128>& a23,
                                      esimd_simd<bf16, 128>& b0, esimd_simd<bf16, 128>& b1,
                                      esimd_simd<bf16, 128>& b2, esimd_simd<bf16, 128>& b3,
                                      auto&& after_first4) SYCL_ESIMD_FUNCTION {
        esimd_simd<bf16, 64> a0 = a01.template select<64, 1>(0);
        esimd_simd<bf16, 64> a1 = a01.template select<64, 1>(64);
        esimd_simd<bf16, 64> a2 = a23.template select<64, 1>(0);
        esimd_simd<bf16, 64> a3 = a23.template select<64, 1>(64);

        acc[3][0] = esimd::xmx::dpasw<8, 8, float>(acc[3][0], b0, a3);
        acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
        acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
        acc[2][1] = esimd::xmx::dpasw<8, 8, float>(acc[2][1], b1, a2);

        after_first4();

        acc[3][1] = esimd::xmx::dpasw<8, 8, float>(acc[3][1], b1, a3);
        acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
        acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
        acc[2][0] = esimd::xmx::dpasw<8, 8, float>(acc[2][0], b0, a2);

        acc[3][2] = esimd::xmx::dpasw<8, 8, float>(acc[3][2], b2, a3);
        acc[0][3] = esimd::xmx::dpasw<8, 8, float>(acc[0][3], b3, a0);
        acc[1][3] = esimd::xmx::dpasw<8, 8, float>(acc[1][3], b3, a1);
        acc[2][3] = esimd::xmx::dpasw<8, 8, float>(acc[2][3], b3, a2);
        acc[3][3] = esimd::xmx::dpasw<8, 8, float>(acc[3][3], b3, a3);
        acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], b2, a0);
        acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], b2, a1);
        acc[2][2] = esimd::xmx::dpasw<8, 8, float>(acc[2][2], b2, a2);
    };

    auto noop = []() SYCL_ESIMD_FUNCTION {};

    const bool full_ptr_ok =
        ((reinterpret_cast<uintptr_t>(A) & 63u) == 0) &&
        (TransB ? ((reinterpret_cast<uintptr_t>(W) & 63u) == 0)
                : ((reinterpret_cast<uintptr_t>(W) & 127u) == 0));
    const bool full_tile = full_ptr_ok && (n_base + kGgLBN <= N) &&
                           ((K & 31) == 0) && ((N & 63) == 0);

    if (full_tile) {
        const int nk = K >> 5; // BK = 32
        constexpr esimd::properties props_a64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_b64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_b128{
            esimd::alignment<128>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        const int r0_idx = row_base + tid * 4;
        const bool r_ok[4] = {
            r0_idx + 0 < e_end, r0_idx + 1 < e_end,
            r0_idx + 2 < e_end, r0_idx + 3 < e_end};
        const uint16_t* ap_base = a_u16 + static_cast<size_t>(r0_idx) * K;
        esimd_simd<uint16_t, 32> a_reg[4];

        if constexpr (TransB) {
            // NT: 32 threads = 32 N-tiles (8 cols/thread x 32 bf16 = 8 x 64B coalesced loads!).
            const int n_col0 = n_base + tid * 8;
            const int b_tile_slm = kGgLABufBytes + tid * kBf16BOpBytes;
            const uint32_t* wp_base = reinterpret_cast<const uint32_t*>(w_e + static_cast<size_t>(n_col0) * K);
            const size_t k_u32 = static_cast<size_t>(K >> 1);

            esimd_simd<uint32_t, 16> w_col[8];

            auto stage_load = [&](int kt) SYCL_ESIMD_FUNCTION {
                const int k0 = kt << 5;
                const uint16_t* ap = ap_base + k0;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (r_ok[r]) a_reg[r] = esimd::block_load<uint16_t, 32>(ap + static_cast<size_t>(r) * K, props_a64);
                    else a_reg[r] = 0;
                }
                const uint32_t* wp = wp_base + static_cast<size_t>(kt) * 16;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    w_col[c] = esimd::block_load<uint32_t, 16>(wp + static_cast<size_t>(c) * k_u32, props_b64);
                }
            };

            auto store_half = [&](int buf, int ks) SYCL_ESIMD_FUNCTION {
                const int base = buf * kGgLStageBytes;
                const int k_off = ks * 16;
                esimd_simd<uint16_t, 64> ak;
                ak.template select<16, 1>(0) = a_reg[0].template select<16, 1>(k_off);
                ak.template select<16, 1>(16) = a_reg[1].template select<16, 1>(k_off);
                ak.template select<16, 1>(32) = a_reg[2].template select<16, 1>(k_off);
                ak.template select<16, 1>(48) = a_reg[3].template select<16, 1>(k_off);
                esimd::slm_block_store<uint16_t, 64>(base + a_slm_store_off, ak);
#pragma unroll
                for (int kp2 = 0; kp2 < 4; ++kp2) {
                    esimd_simd<uint32_t, 16> blk;
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        blk[c] = w_col[c][ks * 8 + kp2 * 2 + 0];
                        blk[c + 8] = w_col[c][ks * 8 + kp2 * 2 + 1];
                    }
                    esimd::slm_block_store<uint32_t, 16>(base + b_tile_slm + kp2 * 64, blk);
                }
            };

            auto db_step = [&](int r_buf, int w_buf, int ks, auto&& do_load) SYCL_ESIMD_FUNCTION {
                const int a_off = r_buf * kGgLStageBytes + a_read_off;
                const int b_off = r_buf * kGgLStageBytes + b_read_off_base;
                esimd_simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(a_off);
                esimd_simd<bf16, 128> a23 = esimd::slm_block_load<bf16, 128>(a_off + 256);
                esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(b_off + 0 * kBf16BOpBytes);
                esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(b_off + 1 * kBf16BOpBytes);
                esimd_simd<bf16, 128> b2 = esimd::slm_block_load<bf16, 128>(b_off + 2 * kBf16BOpBytes);
                esimd_simd<bf16, 128> b3 = esimd::slm_block_load<bf16, 128>(b_off + 3 * kBf16BOpBytes);

                store_half(w_buf, ks);
                compute_half_from_regs(a01, a23, b0, b1, b2, b3, [&]() SYCL_ESIMD_FUNCTION {
                    slm_fence_group();
                    sbar_signal();
                });
                do_load();
                sbar_wait();
            };

            stage_load(0);
            store_half(0, 0);
            slm_fence_group();
            sbar_signal();
            sbar_wait();

            for (int kt = 0; kt < nk - 1; ++kt) {
                db_step(0, 1, 1, [&]() SYCL_ESIMD_FUNCTION { stage_load(kt + 1); });
                db_step(1, 0, 0, noop);
            }
            db_step(0, 1, 1, noop);
            {
                const int a_off = 1 * kGgLStageBytes + a_read_off;
                const int b_off = 1 * kGgLStageBytes + b_read_off_base;
                esimd_simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(a_off);
                esimd_simd<bf16, 128> a23 = esimd::slm_block_load<bf16, 128>(a_off + 256);
                esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(b_off + 0 * kBf16BOpBytes);
                esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(b_off + 1 * kBf16BOpBytes);
                esimd_simd<bf16, 128> b2 = esimd::slm_block_load<bf16, 128>(b_off + 2 * kBf16BOpBytes);
                esimd_simd<bf16, 128> b3 = esimd::slm_block_load<bf16, 128>(b_off + 3 * kBf16BOpBytes);
                compute_half_from_regs(a01, a23, b0, b1, b2, b3, noop);
            }
        } else {
            // NN: 32 threads = 8 k-pairs x 4 64-col segments (2 x 128B loads per BK=16 half!).
            const int b_i = tid >> 2;  // 0..7 k-pair
            const int b_seg = tid & 3; // 0..3 -> 64 cols each (8 tiles)
            const int b_slm_tile_base = kGgLABufBytes + (b_seg * 8) * kBf16BOpBytes + b_i * 32;
            const size_t n_stride = static_cast<size_t>(N);
            const size_t b_half_step = static_cast<size_t>(kBf16DpasK) * n_stride;
            const uint16_t* bp_base =
                w_e + static_cast<size_t>(2 * b_i) * n_stride + n_base + b_seg * 64;

            esimd_simd<uint16_t, 64> b0_lo, b0_hi, b1_lo, b1_hi;

            auto stage_load = [&](int kt) SYCL_ESIMD_FUNCTION {
                const int k0 = kt << 5;
                const uint16_t* ap = ap_base + k0;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (r_ok[r]) a_reg[r] = esimd::block_load<uint16_t, 32>(ap + static_cast<size_t>(r) * K, props_a64);
                    else a_reg[r] = 0;
                }
                const uint16_t* bp = bp_base + static_cast<size_t>(k0) * n_stride;
                b0_lo = esimd::block_load<uint16_t, 64>(bp, props_b128);
                b0_hi = esimd::block_load<uint16_t, 64>(bp + n_stride, props_b128);
                b1_lo = esimd::block_load<uint16_t, 64>(bp + b_half_step, props_b128);
                b1_hi = esimd::block_load<uint16_t, 64>(bp + b_half_step + n_stride, props_b128);
            };

            auto store_half = [&](int buf, int k_off,
                                  esimd_simd<uint16_t, 64>& blo,
                                  esimd_simd<uint16_t, 64>& bhi) SYCL_ESIMD_FUNCTION {
                const int base = buf * kGgLStageBytes;
                esimd_simd<uint16_t, 64> ak;
                ak.template select<16, 1>(0) = a_reg[0].template select<16, 1>(k_off);
                ak.template select<16, 1>(16) = a_reg[1].template select<16, 1>(k_off);
                ak.template select<16, 1>(32) = a_reg[2].template select<16, 1>(k_off);
                ak.template select<16, 1>(48) = a_reg[3].template select<16, 1>(k_off);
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
                        base + b_slm_tile_base + t * kBf16BOpBytes,
                        b32_0.template select<8, 1>(t * 8).read());
                    esimd::slm_block_store<uint32_t, 8>(
                        base + b_slm_tile_base + (4 + t) * kBf16BOpBytes,
                        b32_1.template select<8, 1>(t * 8).read());
                }
            };

            auto db_step = [&](int r_buf, int w_buf, int k_off,
                               esimd_simd<uint16_t, 64>& blo, esimd_simd<uint16_t, 64>& bhi,
                               auto&& do_load) SYCL_ESIMD_FUNCTION {
                const int a_off = r_buf * kGgLStageBytes + a_read_off;
                const int b_off = r_buf * kGgLStageBytes + b_read_off_base;
                esimd_simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(a_off);
                esimd_simd<bf16, 128> a23 = esimd::slm_block_load<bf16, 128>(a_off + 256);
                esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(b_off + 0 * kBf16BOpBytes);
                esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(b_off + 1 * kBf16BOpBytes);
                esimd_simd<bf16, 128> b2 = esimd::slm_block_load<bf16, 128>(b_off + 2 * kBf16BOpBytes);
                esimd_simd<bf16, 128> b3 = esimd::slm_block_load<bf16, 128>(b_off + 3 * kBf16BOpBytes);

                store_half(w_buf, k_off, blo, bhi);
                compute_half_from_regs(a01, a23, b0, b1, b2, b3, [&]() SYCL_ESIMD_FUNCTION {
                    slm_fence_group();
                    sbar_signal();
                });
                do_load();
                sbar_wait();
            };

            stage_load(0);
            store_half(0, 0, b0_lo, b0_hi);
            slm_fence_group();
            sbar_signal();
            sbar_wait();

            for (int kt = 0; kt < nk - 1; ++kt) {
                db_step(0, 1, 16, b1_lo, b1_hi, [&]() SYCL_ESIMD_FUNCTION { stage_load(kt + 1); });
                db_step(1, 0, 0, b0_lo, b0_hi, noop);
            }
            db_step(0, 1, 16, b1_lo, b1_hi, noop);
            {
                const int a_off = 1 * kGgLStageBytes + a_read_off;
                const int b_off = 1 * kGgLStageBytes + b_read_off_base;
                esimd_simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(a_off);
                esimd_simd<bf16, 128> a23 = esimd::slm_block_load<bf16, 128>(a_off + 256);
                esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(b_off + 0 * kBf16BOpBytes);
                esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(b_off + 1 * kBf16BOpBytes);
                esimd_simd<bf16, 128> b2 = esimd::slm_block_load<bf16, 128>(b_off + 2 * kBf16BOpBytes);
                esimd_simd<bf16, 128> b3 = esimd::slm_block_load<bf16, 128>(b_off + 3 * kBf16BOpBytes);
                compute_half_from_regs(a01, a23, b0, b1, b2, b3, noop);
            }
        }
    } else {
        // --- Exact boundary-guarded XMX tail path (BK=16 steps) ---
        const int nk16 = (K + kBf16DpasK - 1) / kBf16DpasK;
        const bool k_aligned8 = ((K & 7) == 0);
        const bool n_aligned8 = ((N & 7) == 0);

        for (int kt = 0; kt < nk16; ++kt) {
            const int cur = kt & 1;
            const int base = cur * kGgLStageBytes;
            const int k0 = kt * kBf16DpasK;
            const int valid_k = (k0 + 16 <= K) ? 16 : (K - k0);
            const bool full_k16 = (valid_k == 16) && k_aligned8;

            esimd_simd<uint16_t, 64> ak(0);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int gr = row_base + tid * 4 + r;
                if (gr < e_end) {
                    const uint16_t* ptr = a_u16 + static_cast<size_t>(gr) * K + k0;
                    if (full_k16) {
                        ak.template select<16, 1>(r * 16) = esimd::block_load<uint16_t, 16>(ptr);
                    } else {
                        for (int kk = 0; kk < valid_k; ++kk) ak[r * 16 + kk] = ptr[kk];
                    }
                }
            }
            esimd::slm_block_store<uint16_t, 64>(base + a_slm_store_off, ak);

            if constexpr (TransB) {
                const int n_col0 = n_base + tid * 8;
                const int b_tile_slm = kGgLABufBytes + tid * kBf16BOpBytes;
                esimd_simd<uint32_t, 8> w_col[8];
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    w_col[c] = 0u;
                    const int nc = n_col0 + c;
                    if (nc < N) {
                        const uint16_t* ptr = w_e + static_cast<size_t>(nc) * K + k0;
                        esimd_simd<uint16_t, 16> raw(0);
                        if (full_k16) raw = esimd::block_load<uint16_t, 16>(ptr);
                        else for (int kk = 0; kk < valid_k; ++kk) raw[kk] = ptr[kk];
                        w_col[c] = raw.template bit_cast_view<uint32_t>();
                    }
                }
#pragma unroll
                for (int kp2 = 0; kp2 < 4; ++kp2) {
                    esimd_simd<uint32_t, 16> blk;
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        blk[c] = w_col[c][kp2 * 2 + 0];
                        blk[c + 8] = w_col[c][kp2 * 2 + 1];
                    }
                    esimd::slm_block_store<uint32_t, 16>(base + b_tile_slm + kp2 * 64, blk);
                }
            } else {
                const int b_i = tid >> 2;
                const int b_seg = tid & 3;
                const int b_slm_tile_base = kGgLABufBytes + (b_seg * 8) * kBf16BOpBytes + b_i * 32;
                const int bk0 = k0 + 2 * b_i;
                const int c_start = n_base + b_seg * 64;
                const int valid_c = (c_start + 64 <= N) ? 64 : (c_start < N ? (N - c_start) : 0);
                const bool full_c = (valid_c == 64) && n_aligned8;
                esimd_simd<uint16_t, 64> blo(0), bhi(0);
                if (bk0 < K && valid_c > 0) {
                    const uint16_t* p0 = w_e + static_cast<size_t>(bk0) * N + c_start;
                    if (full_c) blo = esimd::block_load<uint16_t, 64>(p0);
                    else for (int cc = 0; cc < valid_c; ++cc) blo[cc] = p0[cc];
                }
                if (bk0 + 1 < K && valid_c > 0) {
                    const uint16_t* p1 = w_e + static_cast<size_t>(bk0 + 1) * N + c_start;
                    if (full_c) bhi = esimd::block_load<uint16_t, 64>(p1);
                    else for (int cc = 0; cc < valid_c; ++cc) bhi[cc] = p1[cc];
                }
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
                        base + b_slm_tile_base + t * kBf16BOpBytes,
                        b32_0.template select<8, 1>(t * 8).read());
                    esimd::slm_block_store<uint32_t, 8>(
                        base + b_slm_tile_base + (4 + t) * kBf16BOpBytes,
                        b32_1.template select<8, 1>(t * 8).read());
                }
            }

            esimd::barrier();
            esimd_simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(base + a_read_off);
            esimd_simd<bf16, 128> a23 = esimd::slm_block_load<bf16, 128>(base + a_read_off + 256);
            esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 0 * kBf16BOpBytes);
            esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 1 * kBf16BOpBytes);
            esimd_simd<bf16, 128> b2 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 2 * kBf16BOpBytes);
            esimd_simd<bf16, 128> b3 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 3 * kBf16BOpBytes);
            compute_half_from_regs(a01, a23, b0, b1, b2, b3, noop);
        }
    }

    // --- Epilogue Writeback (32 cols/row, 64B stores) ---
    const int row0 = row_base + tid_m * 32;
    const int col0 = n_base + tid_n * 32;
    const bool full_c32_bf16 = (col0 + 32 <= N) && ((N & 7) == 0);
    const bool full_c32_f32 = (col0 + 32 <= N) && ((N & 3) == 0);

    esimd_simd<float, 16> bi0(0.0f), bi1(0.0f);
    if constexpr (HasBias) {
        const bf16* b_e = bias + static_cast<size_t>(expert_id) * N;
        if (full_c32_bf16) {
            esimd_simd<bf16, 32> b32 = esimd::block_load<bf16, 32>(b_e + col0);
            bi0 = esimd::convert<float>(b32.template select<16, 1>(0).read());
            bi1 = esimd::convert<float>(b32.template select<16, 1>(16).read());
        } else {
            for (int c = 0; c < 16; ++c) {
                if (col0 + c < N) bi0[c] = static_cast<float>(b_e[col0 + c]);
                if (col0 + 16 + c < N) bi1[c] = static_cast<float>(b_e[col0 + 16 + c]);
            }
        }
    }

#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = row0 + h * 8 + m;
            if (r < e_end) {
                esimd_simd<float, 16> r0, r1;
                r0.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
                r0.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
                r1.template select<8, 1>(0) = acc[h][2].template select<8, 1>(m * 8);
                r1.template select<8, 1>(8) = acc[h][3].template select<8, 1>(m * 8);
                if constexpr (HasBias) {
                    r0 += bi0;
                    r1 += bi1;
                }
                const size_t c_off = static_cast<size_t>(r) * N + col0;
                if constexpr (OutF32) {
                    float* C = static_cast<float*>(C_raw);
                    if (full_c32_f32) {
                        esimd::block_store<float, 16>(C + c_off, r0);
                        esimd::block_store<float, 16>(C + c_off + 16, r1);
                    } else {
                        for (int c = 0; c < 16; ++c) {
                            if (col0 + c < N) C[c_off + c] = r0[c];
                            if (col0 + 16 + c < N) C[c_off + 16 + c] = r1[c];
                        }
                    }
                } else {
                    bf16* C = static_cast<bf16*>(C_raw);
                    esimd_simd<bf16, 32> out32;
                    out32.template select<16, 1>(0) = esimd::convert<bf16>(r0);
                    out32.template select<16, 1>(16) = esimd::convert<bf16>(r1);
                    if (full_c32_bf16) {
                        esimd::block_store<bf16, 32>(C + c_off, out32);
                    } else {
                        for (int c = 0; c < 32; ++c) {
                            if (col0 + c < N) C[c_off + c] = out32[c];
                        }
                    }
                }
            }
        }
    }
}

// Engine B (Small/Decode MoE): BM=64, BN=128, BK=32, WG=32 (4x8), SLM=24 KB
constexpr int kGgSBM = 64;
constexpr int kGgSBN = 128;
constexpr int kGgSBK = 32;
constexpr int kGgSBNtiles = kGgSBN / 8;                   // 16
constexpr int kGgSAStepBytes = kGgSBM * kBf16DpasK * 2;   // 2048
constexpr int kGgSABufBytes = 2 * kGgSAStepBytes;         // 4096
constexpr int kGgSBBufBytes = 2 * kGgSBNtiles * kBf16BOpBytes; // 8192
constexpr int kGgSStageBytes = kGgSABufBytes + kGgSBBufBytes;  // 12288
constexpr int kGgSSlmBytes = 2 * kGgSStageBytes;               // 24576

template <bool TransB, bool OutF32, bool HasBias>
SYCL_ESIMD_FUNCTION inline void grouped_gemm_bf16_small_body(
    sycl::nd_item<1> it,
    const bf16* A,
    const bf16* W,
    const int32_t* offsets,
    void* C_raw,
    const bf16* bias,
    int num_experts,
    int total_tokens,
    int N,
    int K) {
    esimd::slm_init<kGgSSlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int grid_n = (N + kGgSBN - 1) / kGgSBN;
    const int max_m_tiles = (total_tokens / kGgSBM) + num_experts;
    const int m_tile_idx = gid / grid_n;
    const int bn = gid % grid_n;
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
        const int tiles = (cnt > 0) ? ((cnt + kGgSBM - 1) / kGgSBM) : 0;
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

    const int row_base = e_start + local_bm * kGgSBM;
    const int n_base = bn * kGgSBN;
    const int nk = (K + kGgSBK - 1) / kGgSBK;
    const int tid_m = tid >> 3;
    const int tid_n = tid & 7;
    const int lane_half = tid & 1;
    const int a_read_off0 = tid_m * 512 + lane_half * 128;
    const int a_read_off1 = a_read_off0 + 256;

    const uint16_t* a_u16 = reinterpret_cast<const uint16_t*>(A);
    const uint16_t* w_e = reinterpret_cast<const uint16_t*>(W) +
                          static_cast<size_t>(expert_id) * static_cast<size_t>(N) * K;
    const bool k_aligned8 = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0) &&
                            (!TransB || ((reinterpret_cast<uintptr_t>(W) & 15u) == 0));
    const bool n_aligned8 = ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0);

    esimd_simd<float, 64> acc[2][2];
    acc[0][0] = 0.0f; acc[0][1] = 0.0f;
    acc[1][0] = 0.0f; acc[1][1] = 0.0f;

    const bool fast_ptr_ok =
        ((reinterpret_cast<uintptr_t>(A) & 63u) == 0) &&
        (TransB ? ((reinterpret_cast<uintptr_t>(W) & 31u) == 0)
                : (((N & 63) == 0) && ((reinterpret_cast<uintptr_t>(W) & 127u) == 0)));
    const bool fast_tile = fast_ptr_ok && (n_base + kGgSBN <= N) && ((K & 31) == 0);
    if (fast_tile) {
        const size_t k_stride = static_cast<size_t>(K);
        const size_t n_stride = static_cast<size_t>(N);
        const int r0_idx = row_base + tid * 2;
        const bool r0_ok = (r0_idx < e_end);
        const bool r1_ok = (r0_idx + 1 < e_end);
        const uint16_t* ap = a_u16 + static_cast<size_t>(r0_idx) * k_stride;

        constexpr esimd::properties props_a64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w32{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w128{
            esimd::alignment<128>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        const int b_kstep_nt = tid >> 4;
        const int b_ntile_nt = tid & 15;
        const int b_tile_slm_nt = (b_kstep_nt * kGgSBNtiles + b_ntile_nt) * kBf16BOpBytes;
        const uint64_t k_stride_bytes = static_cast<uint64_t>(k_stride) * 2ULL;
        const uint64_t wp_nt_init = reinterpret_cast<uint64_t>(
            w_e + static_cast<size_t>(n_base + b_ntile_nt * 8) * k_stride + b_kstep_nt * kBf16DpasK);
        esimd_simd<uint64_t, 8> wp_nt_vec;
        if constexpr (TransB) {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                wp_nt_vec[c] = wp_nt_init + static_cast<uint64_t>(c) * k_stride_bytes;
            }
        }

        const int b_i_nn = tid >> 1;
        const int b_half_nn = tid & 1;
        const int b_tile_slm_nn =
            ((b_i_nn >> 3) * kGgSBNtiles + b_half_nn * 8) * kBf16BOpBytes + (b_i_nn & 7) * 32;
        const uint16_t* wp_nn =
            w_e + static_cast<size_t>(2 * b_i_nn) * n_stride + n_base + b_half_nn * 64;
        const size_t w_k_step_nn = static_cast<size_t>(kGgSBK) * n_stride;

        esimd_simd<uint16_t, 32> a0_r0, a0_r1, a1_r0, a1_r1;
        esimd_simd<uint32_t, 8> w0_nt[8], w1_nt[8];
        esimd_simd<uint16_t, 64> w0_lo, w0_hi, w1_lo, w1_hi;

        auto load_stage = [&](esimd_simd<uint16_t, 32>& ar0, esimd_simd<uint16_t, 32>& ar1,
                              esimd_simd<uint32_t, 8> (&wnt)[8],
                              esimd_simd<uint16_t, 64>& wlo, esimd_simd<uint16_t, 64>& whi) SYCL_ESIMD_FUNCTION {
            if (r0_ok) ar0 = esimd::block_load<uint16_t, 32>(ap, props_a64);
            else ar0 = 0;
            if (r1_ok) ar1 = esimd::block_load<uint16_t, 32>(ap + k_stride, props_a64);
            else ar1 = 0;
            ap += kGgSBK;
            if constexpr (TransB) {
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    wnt[c] = esimd::block_load<uint32_t, 8>(
                        reinterpret_cast<const uint32_t*>(static_cast<uint64_t>(wp_nt_vec[c])), props_w32);
                }
                wp_nt_vec += 64ULL;
            } else {
                wlo = esimd::block_load<uint16_t, 64>(wp_nn, props_w128);
                whi = esimd::block_load<uint16_t, 64>(wp_nn + n_stride, props_w128);
                wp_nn += w_k_step_nn;
            }
        };

        auto store_stage = [&](int buf,
                               esimd_simd<uint16_t, 32>& ar0, esimd_simd<uint16_t, 32>& ar1,
                               esimd_simd<uint32_t, 8> (&wnt)[8],
                               esimd_simd<uint16_t, 64>& wlo, esimd_simd<uint16_t, 64>& whi) SYCL_ESIMD_FUNCTION {
            const int a_base = buf * kGgSStageBytes;
            const int b_base = a_base + kGgSABufBytes;
            esimd_simd<uint16_t, 32> ak0, ak1;
            ak0.template select<16, 1>(16) = ar1.template select<16, 1>(0);
            ak0.template select<16, 1>(0)  = ar0.template select<16, 1>(0);
            ak1.template select<16, 1>(16) = ar1.template select<16, 1>(16);
            ak1.template select<16, 1>(0)  = ar0.template select<16, 1>(16);
            esimd::slm_block_store<uint16_t, 32>(a_base + tid * 64, ak0);
            esimd::slm_block_store<uint16_t, 32>(a_base + kGgSAStepBytes + tid * 64, ak1);

            if constexpr (TransB) {
                mq_transpose_8x8_u32_to_slm(
                    b_base + b_tile_slm_nt,
                    wnt[0], wnt[1], wnt[2], wnt[3], wnt[4], wnt[5], wnt[6], wnt[7]);
            } else {
                esimd_simd<uint16_t, 64> bp0, bp1;
                bp0.template select<32, 2>(1) = whi.template select<32, 1>(0);
                bp0.template select<32, 2>(0) = wlo.template select<32, 1>(0);
                bp1.template select<32, 2>(1) = whi.template select<32, 1>(32);
                bp1.template select<32, 2>(0) = wlo.template select<32, 1>(32);
                esimd_simd<uint32_t, 32> b32_0 = bp0.template bit_cast_view<uint32_t>();
                esimd_simd<uint32_t, 32> b32_1 = bp1.template bit_cast_view<uint32_t>();
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    esimd::slm_block_store<uint32_t, 8>(
                        b_base + b_tile_slm_nn + t * kBf16BOpBytes,
                        b32_0.template select<8, 1>(t * 8).read());
                    esimd::slm_block_store<uint32_t, 8>(
                        b_base + b_tile_slm_nn + (4 + t) * kBf16BOpBytes,
                        b32_1.template select<8, 1>(t * 8).read());
                }
            }
        };

        auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
            const int a_base = cur * kGgSStageBytes;
            const int b_base = a_base + kGgSABufBytes;
#pragma unroll
            for (int kstep = 0; kstep < 2; ++kstep) {
                esimd_simd<bf16, 64> a0 = esimd::slm_block_load<bf16, 64>(a_base + kstep * kGgSAStepBytes + a_read_off0);
                esimd_simd<bf16, 64> a1 = esimd::slm_block_load<bf16, 64>(a_base + kstep * kGgSAStepBytes + a_read_off1);
                esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(
                    b_base + (kstep * kGgSBNtiles + tid_n * 2 + 0) * kBf16BOpBytes);
                esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(
                    b_base + (kstep * kGgSBNtiles + tid_n * 2 + 1) * kBf16BOpBytes);
                acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
                acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
                acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
                acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
            }
        };

        load_stage(a0_r0, a0_r1, w0_nt, w0_lo, w0_hi);
        store_stage(0, a0_r0, a0_r1, w0_nt, w0_lo, w0_hi);
        slm_fence_group();
        sbar_signal();
        if (nk > 1) load_stage(a1_r0, a1_r1, w1_nt, w1_lo, w1_hi);
        if (nk > 2) load_stage(a0_r0, a0_r1, w0_nt, w0_lo, w0_hi);
        sbar_wait();

        if (nk == 1) {
            compute_stage(0);
        } else {
            int kt = 0;
            for (; kt + 1 < nk - 2; kt += 2) {
                store_stage(1, a1_r0, a1_r1, w1_nt, w1_lo, w1_hi);
                compute_stage(0);
                slm_fence_group();
                sbar_signal();
                if (kt + 3 < nk) load_stage(a1_r0, a1_r1, w1_nt, w1_lo, w1_hi);
                sbar_wait();

                store_stage(0, a0_r0, a0_r1, w0_nt, w0_lo, w0_hi);
                compute_stage(1);
                slm_fence_group();
                sbar_signal();
                if (kt + 4 < nk) load_stage(a0_r0, a0_r1, w0_nt, w0_lo, w0_hi);
                sbar_wait();
            }
            if (kt < nk - 2) {
                store_stage(1, a1_r0, a1_r1, w1_nt, w1_lo, w1_hi);
                compute_stage(0);
                slm_fence_group();
                sbar_signal();
                sbar_wait();
                store_stage(0, a0_r0, a0_r1, w0_nt, w0_lo, w0_hi);
                compute_stage(1);
                slm_fence_group();
                sbar_signal();
                sbar_wait();
                compute_stage(0);
            } else {
                store_stage(1, a1_r0, a1_r1, w1_nt, w1_lo, w1_hi);
                compute_stage(0);
                slm_fence_group();
                sbar_signal();
                sbar_wait();
                compute_stage(1);
            }
        }
    } else {
    for (int kt = 0; kt < nk; ++kt) {
        const int cur = kt & 1;
        const int a_base = cur * kGgSStageBytes;
        const int b_base = a_base + kGgSABufBytes;
        const int k0 = kt * kGgSBK;
        const bool full_k = (k0 + kGgSBK <= K);
        const int valid_k = full_k ? kGgSBK : (K - k0);

        esimd_simd<uint16_t, 32> a_r0(0), a_r1(0);
        const int r0 = row_base + tid * 2;
        const int r1 = r0 + 1;
        if (full_k && k_aligned8) {
            if (r0 < e_end) a_r0 = esimd::block_load<uint16_t, 32>(a_u16 + static_cast<size_t>(r0) * K + k0);
            if (r1 < e_end) a_r1 = esimd::block_load<uint16_t, 32>(a_u16 + static_cast<size_t>(r1) * K + k0);
        } else {
            if (r0 < e_end) {
                const uint16_t* p = a_u16 + static_cast<size_t>(r0) * K + k0;
                for (int kk = 0; kk < valid_k; ++kk) a_r0[kk] = p[kk];
            }
            if (r1 < e_end) {
                const uint16_t* p = a_u16 + static_cast<size_t>(r1) * K + k0;
                for (int kk = 0; kk < valid_k; ++kk) a_r1[kk] = p[kk];
            }
        }
        esimd_simd<uint16_t, 32> ak0, ak1;
        ak0.template select<16, 1>(0) = a_r0.template select<16, 1>(0);
        ak0.template select<16, 1>(16) = a_r1.template select<16, 1>(0);
        ak1.template select<16, 1>(0) = a_r0.template select<16, 1>(16);
        ak1.template select<16, 1>(16) = a_r1.template select<16, 1>(16);
        esimd::slm_block_store<uint16_t, 32>(a_base + tid * 64, ak0);
        esimd::slm_block_store<uint16_t, 32>(a_base + kGgSAStepBytes + tid * 64, ak1);

        if constexpr (TransB) {
            const int b_kstep = tid >> 4;
            const int b_ntile = tid & 15;
            const int n_col0 = n_base + b_ntile * 8;
            const int k_sub = k0 + b_kstep * kBf16DpasK;
            const int vk = (k_sub < K) ? ((k_sub + 16 <= K) ? 16 : (K - k_sub)) : 0;
            esimd_simd<uint32_t, 8> w_col[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                w_col[c] = 0u;
                const int nc = n_col0 + c;
                if (nc < N && vk > 0) {
                    const uint16_t* ptr = w_e + static_cast<size_t>(nc) * K + k_sub;
                    esimd_simd<uint16_t, 16> raw(0);
                    if (vk == 16 && k_aligned8) raw = esimd::block_load<uint16_t, 16>(ptr);
                    else for (int kk = 0; kk < vk; ++kk) raw[kk] = ptr[kk];
                    w_col[c] = raw.template bit_cast_view<uint32_t>();
                }
            }
            const int b_tile_slm = (b_kstep * kGgSBNtiles + b_ntile) * kBf16BOpBytes;
#pragma unroll
            for (int kp2 = 0; kp2 < 4; ++kp2) {
                esimd_simd<uint32_t, 16> blk;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    blk[c] = w_col[c][kp2 * 2 + 0];
                    blk[c + 8] = w_col[c][kp2 * 2 + 1];
                }
                esimd::slm_block_store<uint32_t, 16>(b_base + b_tile_slm + kp2 * 64, blk);
            }
        } else {
            const int b_i = tid >> 1;
            const int b_half = tid & 1;
            const int b_kstep = b_i >> 3;
            const int b_i_in = b_i & 7;
            const int b_tile_base =
                (b_kstep * kGgSBNtiles + b_half * 8) * kBf16BOpBytes + b_i_in * 32;
            const int bk0 = k0 + 2 * b_i;
            const int c_start = n_base + b_half * 64;
            const int valid_c = (c_start + 64 <= N) ? 64 : (c_start < N ? (N - c_start) : 0);
            const bool full_c = (valid_c == 64) && n_aligned8;
            esimd_simd<uint16_t, 64> b_lo(0), b_hi(0);
            if (bk0 < K && valid_c > 0) {
                const uint16_t* p0 = w_e + static_cast<size_t>(bk0) * N + c_start;
                if (full_c) b_lo = esimd::block_load<uint16_t, 64>(p0);
                else for (int cc = 0; cc < valid_c; ++cc) b_lo[cc] = p0[cc];
            }
            if (bk0 + 1 < K && valid_c > 0) {
                const uint16_t* p1 = w_e + static_cast<size_t>(bk0 + 1) * N + c_start;
                if (full_c) b_hi = esimd::block_load<uint16_t, 64>(p1);
                else for (int cc = 0; cc < valid_c; ++cc) b_hi[cc] = p1[cc];
            }
            esimd_simd<uint16_t, 64> bp0, bp1;
            bp0.template select<32, 2>(0) = b_lo.template select<32, 1>(0);
            bp0.template select<32, 2>(1) = b_hi.template select<32, 1>(0);
            bp1.template select<32, 2>(0) = b_lo.template select<32, 1>(32);
            bp1.template select<32, 2>(1) = b_hi.template select<32, 1>(32);
            esimd_simd<uint32_t, 32> b32_0 = bp0.template bit_cast_view<uint32_t>();
            esimd_simd<uint32_t, 32> b32_1 = bp1.template bit_cast_view<uint32_t>();
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                esimd::slm_block_store<uint32_t, 8>(
                    b_base + b_tile_base + t * kBf16BOpBytes,
                    b32_0.template select<8, 1>(t * 8).read());
                esimd::slm_block_store<uint32_t, 8>(
                    b_base + b_tile_base + (4 + t) * kBf16BOpBytes,
                    b32_1.template select<8, 1>(t * 8).read());
            }
        }

        esimd::barrier();
#pragma unroll
        for (int kstep = 0; kstep < 2; ++kstep) {
            esimd_simd<bf16, 64> a0 = esimd::slm_block_load<bf16, 64>(a_base + kstep * kGgSAStepBytes + a_read_off0);
            esimd_simd<bf16, 64> a1 = esimd::slm_block_load<bf16, 64>(a_base + kstep * kGgSAStepBytes + a_read_off1);
            esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(
                b_base + (kstep * kGgSBNtiles + tid_n * 2 + 0) * kBf16BOpBytes);
            esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(
                b_base + (kstep * kGgSBNtiles + tid_n * 2 + 1) * kBf16BOpBytes);
            acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
            acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
            acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
            acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
        }
    }
    }

    const int row0 = row_base + tid_m * 16;
    const int col0 = n_base + tid_n * 16;
    const bool full_c16 = (col0 + 16 <= N) && ((N & 7) == 0);
    esimd_simd<float, 16> bias_f(0.0f);
    if constexpr (HasBias) {
        const bf16* b_e = bias + static_cast<size_t>(expert_id) * N;
        if (full_c16) bias_f = esimd::convert<float>(esimd::block_load<bf16, 16>(b_e + col0));
        else for (int c = 0; c < 16; ++c) if (col0 + c < N) bias_f[c] = static_cast<float>(b_e[col0 + c]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = row0 + h * 8 + m;
            if (r < e_end) {
                esimd_simd<float, 16> row16;
                row16.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
                row16.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
                if constexpr (HasBias) row16 += bias_f;
                const size_t c_off = static_cast<size_t>(r) * N + col0;
                if constexpr (OutF32) {
                    float* C = static_cast<float*>(C_raw);
                    if (col0 + 16 <= N && ((N & 3) == 0)) esimd::block_store<float, 16>(C + c_off, row16);
                    else for (int c = 0; c < 16; ++c) if (col0 + c < N) C[c_off + c] = row16[c];
                } else {
                    bf16* C = static_cast<bf16*>(C_raw);
                    esimd_simd<bf16, 16> out16 = esimd::convert<bf16>(row16);
                    if (full_c16) esimd::block_store<bf16, 16>(C + c_off, out16);
                    else for (int c = 0; c < 16; ++c) if (col0 + c < N) C[c_off + c] = out16[c];
                }
            }
        }
    }
}

template <bool LargeTile, bool TransB, bool OutF32>
struct GroupedGemmBf16NoBiasKernel {
    const bf16* A;
    const bf16* W;
    const int32_t* offsets;
    void* C;
    int num_experts;
    int total_tokens;
    int N;
    int K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (LargeTile) {
            grouped_gemm_bf16_large_body<TransB, OutF32, false>(
                it, A, W, offsets, C, nullptr, num_experts, total_tokens, N, K);
        } else {
            grouped_gemm_bf16_small_body<TransB, OutF32, false>(
                it, A, W, offsets, C, nullptr, num_experts, total_tokens, N, K);
        }
    }
};

template <bool LargeTile, bool TransB, bool OutF32>
struct GroupedGemmBf16BiasKernel {
    const bf16* A;
    const bf16* W;
    const int32_t* offsets;
    void* C;
    const bf16* bias;
    int num_experts;
    int total_tokens;
    int N;
    int K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (LargeTile) {
            grouped_gemm_bf16_large_body<TransB, OutF32, true>(
                it, A, W, offsets, C, bias, num_experts, total_tokens, N, K);
        } else {
            grouped_gemm_bf16_small_body<TransB, OutF32, true>(
                it, A, W, offsets, C, bias, num_experts, total_tokens, N, K);
        }
    }
};

inline bool use_grouped_large(int total_tokens, int num_experts, int N, int K) noexcept {
    if ((total_tokens < num_experts * 96) || (N < 256) || ((K & 31) != 0)) return false;
    // Avoid LargeTile (BM=128) when per-expert count is an odd multiple of 64
    // (e.g. Qwen4Exp canonical band M=192): LargeTile wastes 25% FLOPs and drops
    // the second tile into the slow BK=16 single-barrier tail, whereas SmallTile
    // (BM=64, BN=128) runs 3 clean GRF256 split-barrier tiles with zero waste.
    if ((total_tokens % (num_experts * 64) == 0) &&
        (total_tokens % (num_experts * 128) != 0)) {
        return false;
    }
    return true;
}

// =========================================================================
// 1b. Horizontal-Fused MoE Grouped SwiGLU GEMM BF16 (BM=64, BN_out=64, BK=32)
// =========================================================================
// Reuses the 24 KB double-buffered GRF=256 split-barrier SmallTile engine:
// SLM tiles [0..7] hold Gate columns [bn*64 .. bn*64+63] and tiles [8..15] hold
// Up columns [I + bn*64 .. I + bn*64+63]. Each thread owns the exact matching
// 16x8 Gate (acc[h][0]) and Up (acc[h][1]) tiles in GRF and writes SiLU(Gate)*Up
// directly to Out[total_tokens, I] with zero intermediate DRAM traffic.
template <bool TransB>
SYCL_ESIMD_FUNCTION inline void grouped_swiglu_gemm_bf16_body(
    sycl::nd_item<1> it,
    const bf16* A,
    const bf16* W,
    const int32_t* offsets,
    bf16* Out,
    int num_experts,
    int total_tokens,
    int I,
    int K) {
    esimd::slm_init<kGgSSlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id());
    constexpr int kOutBN = 64;
    const int grid_n = (I + kOutBN - 1) / kOutBN;
    const int max_m_tiles = (total_tokens / kGgSBM) + num_experts;
    const int m_tile_idx = gid / grid_n;
    const int bn = gid % grid_n;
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
        const int tiles = (cnt > 0) ? ((cnt + kGgSBM - 1) / kGgSBM) : 0;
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

    const int row_base = e_start + local_bm * kGgSBM;
    const int n_base = bn * kOutBN;
    const int nk = (K + kGgSBK - 1) / kGgSBK;
    const int tid_m = tid >> 3;
    const int tid_n = tid & 7;
    const int lane_half = tid & 1;
    const int a_read_off0 = tid_m * 512 + lane_half * 128;
    const int a_read_off1 = a_read_off0 + 256;

    const int N2 = 2 * I;
    const uint16_t* a_u16 = reinterpret_cast<const uint16_t*>(A);
    const uint16_t* w_e = reinterpret_cast<const uint16_t*>(W) +
                          static_cast<size_t>(expert_id) * static_cast<size_t>(N2) * K;
    const bool k_aligned8 = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0) &&
                            (!TransB || ((reinterpret_cast<uintptr_t>(W) & 15u) == 0));
    const bool i_aligned8 = ((I & 7) == 0) && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0);

    esimd_simd<float, 64> acc[2][2];
    acc[0][0] = 0.0f; acc[0][1] = 0.0f;
    acc[1][0] = 0.0f; acc[1][1] = 0.0f;

    const bool fast_ptr_ok =
        ((reinterpret_cast<uintptr_t>(A) & 63u) == 0) &&
        (TransB ? ((reinterpret_cast<uintptr_t>(W) & 31u) == 0)
                : (((I & 63) == 0) && ((reinterpret_cast<uintptr_t>(W) & 127u) == 0)));
    const bool fast_tile = fast_ptr_ok && (n_base + kOutBN <= I) && ((K & 31) == 0);
    if (fast_tile) {
        const size_t k_stride = static_cast<size_t>(K);
        const size_t n2_stride = static_cast<size_t>(N2);
        const int r0_idx = row_base + tid * 2;
        const bool r0_ok = (r0_idx < e_end);
        const bool r1_ok = (r0_idx + 1 < e_end);
        const uint16_t* ap = a_u16 + static_cast<size_t>(r0_idx) * k_stride;

        constexpr esimd::properties props_a64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w32{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w128{
            esimd::alignment<128>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        const int b_kstep_nt = tid >> 4;
        const int b_ntile_nt = tid & 15;
        const int b_is_up = b_ntile_nt >> 3;
        const int b_sub_nt = b_ntile_nt & 7;
        const int b_row_base = (b_is_up ? I : 0) + n_base + b_sub_nt * 8;
        const int b_tile_slm_nt = (b_kstep_nt * kGgSBNtiles + b_ntile_nt) * kBf16BOpBytes;
        const uint64_t k_stride_bytes = static_cast<uint64_t>(k_stride) * 2ULL;
        const uint64_t wp_nt_init = reinterpret_cast<uint64_t>(
            w_e + static_cast<size_t>(b_row_base) * k_stride + b_kstep_nt * kBf16DpasK);
        esimd_simd<uint64_t, 8> wp_nt_vec;
        if constexpr (TransB) {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                wp_nt_vec[c] = wp_nt_init + static_cast<uint64_t>(c) * k_stride_bytes;
            }
        }

        const int b_i_nn = tid >> 1;
        const int b_half_nn = tid & 1; // 0 = gate[n_base..+63], 1 = up[I+n_base..+63]
        const int b_tile_slm_nn =
            ((b_i_nn >> 3) * kGgSBNtiles + b_half_nn * 8) * kBf16BOpBytes + (b_i_nn & 7) * 32;
        const uint16_t* wp_nn =
            w_e + static_cast<size_t>(2 * b_i_nn) * n2_stride + (b_half_nn ? I : 0) + n_base;
        const size_t w_k_step_nn = static_cast<size_t>(kGgSBK) * n2_stride;

        esimd_simd<uint16_t, 32> a0_r0, a0_r1, a1_r0, a1_r1;
        esimd_simd<uint32_t, 8> w0_nt[8], w1_nt[8];
        esimd_simd<uint16_t, 64> w0_lo, w0_hi, w1_lo, w1_hi;

        auto load_stage = [&](esimd_simd<uint16_t, 32>& ar0, esimd_simd<uint16_t, 32>& ar1,
                              esimd_simd<uint32_t, 8> (&wnt)[8],
                              esimd_simd<uint16_t, 64>& wlo, esimd_simd<uint16_t, 64>& whi) SYCL_ESIMD_FUNCTION {
            if (r0_ok) ar0 = esimd::block_load<uint16_t, 32>(ap, props_a64);
            else ar0 = 0;
            if (r1_ok) ar1 = esimd::block_load<uint16_t, 32>(ap + k_stride, props_a64);
            else ar1 = 0;
            ap += kGgSBK;
            if constexpr (TransB) {
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    wnt[c] = esimd::block_load<uint32_t, 8>(
                        reinterpret_cast<const uint32_t*>(static_cast<uint64_t>(wp_nt_vec[c])), props_w32);
                }
                wp_nt_vec += 64ULL;
            } else {
                wlo = esimd::block_load<uint16_t, 64>(wp_nn, props_w128);
                whi = esimd::block_load<uint16_t, 64>(wp_nn + n2_stride, props_w128);
                wp_nn += w_k_step_nn;
            }
        };

        auto store_stage = [&](int buf,
                               esimd_simd<uint16_t, 32>& ar0, esimd_simd<uint16_t, 32>& ar1,
                               esimd_simd<uint32_t, 8> (&wnt)[8],
                               esimd_simd<uint16_t, 64>& wlo, esimd_simd<uint16_t, 64>& whi) SYCL_ESIMD_FUNCTION {
            const int a_base = buf * kGgSStageBytes;
            const int b_base = a_base + kGgSABufBytes;
            esimd_simd<uint16_t, 32> ak0, ak1;
            ak0.template select<16, 1>(16) = ar1.template select<16, 1>(0);
            ak0.template select<16, 1>(0)  = ar0.template select<16, 1>(0);
            ak1.template select<16, 1>(16) = ar1.template select<16, 1>(16);
            ak1.template select<16, 1>(0)  = ar0.template select<16, 1>(16);
            esimd::slm_block_store<uint16_t, 32>(a_base + tid * 64, ak0);
            esimd::slm_block_store<uint16_t, 32>(a_base + kGgSAStepBytes + tid * 64, ak1);

            if constexpr (TransB) {
                mq_transpose_8x8_u32_to_slm(
                    b_base + b_tile_slm_nt,
                    wnt[0], wnt[1], wnt[2], wnt[3], wnt[4], wnt[5], wnt[6], wnt[7]);
            } else {
                esimd_simd<uint16_t, 64> bp0, bp1;
                bp0.template select<32, 2>(1) = whi.template select<32, 1>(0);
                bp0.template select<32, 2>(0) = wlo.template select<32, 1>(0);
                bp1.template select<32, 2>(1) = whi.template select<32, 1>(32);
                bp1.template select<32, 2>(0) = wlo.template select<32, 1>(32);
                esimd_simd<uint32_t, 32> b32_0 = bp0.template bit_cast_view<uint32_t>();
                esimd_simd<uint32_t, 32> b32_1 = bp1.template bit_cast_view<uint32_t>();
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    esimd::slm_block_store<uint32_t, 8>(
                        b_base + b_tile_slm_nn + t * kBf16BOpBytes,
                        b32_0.template select<8, 1>(t * 8).read());
                    esimd::slm_block_store<uint32_t, 8>(
                        b_base + b_tile_slm_nn + (4 + t) * kBf16BOpBytes,
                        b32_1.template select<8, 1>(t * 8).read());
                }
            }
        };

        auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
            const int a_base = cur * kGgSStageBytes;
            const int b_base = a_base + kGgSABufBytes;
#pragma unroll
            for (int kstep = 0; kstep < 2; ++kstep) {
                esimd_simd<bf16, 64> a0 = esimd::slm_block_load<bf16, 64>(a_base + kstep * kGgSAStepBytes + a_read_off0);
                esimd_simd<bf16, 64> a1 = esimd::slm_block_load<bf16, 64>(a_base + kstep * kGgSAStepBytes + a_read_off1);
                esimd_simd<bf16, 128> b_gate = esimd::slm_block_load<bf16, 128>(
                    b_base + (kstep * kGgSBNtiles + tid_n) * kBf16BOpBytes);
                esimd_simd<bf16, 128> b_up = esimd::slm_block_load<bf16, 128>(
                    b_base + (kstep * kGgSBNtiles + 8 + tid_n) * kBf16BOpBytes);
                acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b_gate, a0);
                acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b_gate, a1);
                acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b_up, a0);
                acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b_up, a1);
            }
        };

        load_stage(a0_r0, a0_r1, w0_nt, w0_lo, w0_hi);
        store_stage(0, a0_r0, a0_r1, w0_nt, w0_lo, w0_hi);
        slm_fence_group();
        sbar_signal();
        if (nk > 1) load_stage(a1_r0, a1_r1, w1_nt, w1_lo, w1_hi);
        if (nk > 2) load_stage(a0_r0, a0_r1, w0_nt, w0_lo, w0_hi);
        sbar_wait();

        if (nk == 1) {
            compute_stage(0);
        } else {
            int kt = 0;
            for (; kt + 1 < nk - 2; kt += 2) {
                store_stage(1, a1_r0, a1_r1, w1_nt, w1_lo, w1_hi);
                compute_stage(0);
                slm_fence_group();
                sbar_signal();
                if (kt + 3 < nk) load_stage(a1_r0, a1_r1, w1_nt, w1_lo, w1_hi);
                sbar_wait();

                store_stage(0, a0_r0, a0_r1, w0_nt, w0_lo, w0_hi);
                compute_stage(1);
                slm_fence_group();
                sbar_signal();
                if (kt + 4 < nk) load_stage(a0_r0, a0_r1, w0_nt, w0_lo, w0_hi);
                sbar_wait();
            }
            if (kt < nk - 2) {
                store_stage(1, a1_r0, a1_r1, w1_nt, w1_lo, w1_hi);
                compute_stage(0);
                slm_fence_group();
                sbar_signal();
                sbar_wait();
                store_stage(0, a0_r0, a0_r1, w0_nt, w0_lo, w0_hi);
                compute_stage(1);
                slm_fence_group();
                sbar_signal();
                sbar_wait();
                compute_stage(0);
            } else {
                store_stage(1, a1_r0, a1_r1, w1_nt, w1_lo, w1_hi);
                compute_stage(0);
                slm_fence_group();
                sbar_signal();
                sbar_wait();
                compute_stage(1);
            }
        }
    } else {
        for (int kt = 0; kt < nk; ++kt) {
            const int cur = kt & 1;
            const int a_base = cur * kGgSStageBytes;
            const int b_base = a_base + kGgSABufBytes;
            const int k0 = kt * kGgSBK;
            const bool full_k = (k0 + kGgSBK <= K);
            const int valid_k = full_k ? kGgSBK : (K - k0);

            esimd_simd<uint16_t, 32> a_r0(0), a_r1(0);
            const int r0 = row_base + tid * 2;
            const int r1 = r0 + 1;
            if (full_k && k_aligned8) {
                if (r0 < e_end) a_r0 = esimd::block_load<uint16_t, 32>(a_u16 + static_cast<size_t>(r0) * K + k0);
                if (r1 < e_end) a_r1 = esimd::block_load<uint16_t, 32>(a_u16 + static_cast<size_t>(r1) * K + k0);
            } else {
                if (r0 < e_end) {
                    const uint16_t* p = a_u16 + static_cast<size_t>(r0) * K + k0;
                    for (int kk = 0; kk < valid_k; ++kk) a_r0[kk] = p[kk];
                }
                if (r1 < e_end) {
                    const uint16_t* p = a_u16 + static_cast<size_t>(r1) * K + k0;
                    for (int kk = 0; kk < valid_k; ++kk) a_r1[kk] = p[kk];
                }
            }
            esimd_simd<uint16_t, 32> ak0, ak1;
            ak0.template select<16, 1>(0) = a_r0.template select<16, 1>(0);
            ak0.template select<16, 1>(16) = a_r1.template select<16, 1>(0);
            ak1.template select<16, 1>(0) = a_r0.template select<16, 1>(16);
            ak1.template select<16, 1>(16) = a_r1.template select<16, 1>(16);
            esimd::slm_block_store<uint16_t, 32>(a_base + tid * 64, ak0);
            esimd::slm_block_store<uint16_t, 32>(a_base + kGgSAStepBytes + tid * 64, ak1);

            if constexpr (TransB) {
                const int b_kstep = tid >> 4;
                const int b_ntile = tid & 15;
                const int is_up = b_ntile >> 3;
                const int local_col0 = n_base + (b_ntile & 7) * 8;
                const int k_sub = k0 + b_kstep * kBf16DpasK;
                const int vk = (k_sub < K) ? ((k_sub + 16 <= K) ? 16 : (K - k_sub)) : 0;
                esimd_simd<uint32_t, 8> w_col[8];
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    w_col[c] = 0u;
                    const int lc = local_col0 + c;
                    if (lc < I && vk > 0) {
                        const int nc = (is_up ? I : 0) + lc;
                        const uint16_t* ptr = w_e + static_cast<size_t>(nc) * K + k_sub;
                        esimd_simd<uint16_t, 16> raw(0);
                        if (vk == 16 && k_aligned8) raw = esimd::block_load<uint16_t, 16>(ptr);
                        else for (int kk = 0; kk < vk; ++kk) raw[kk] = ptr[kk];
                        w_col[c] = raw.template bit_cast_view<uint32_t>();
                    }
                }
                const int b_tile_slm = (b_kstep * kGgSBNtiles + b_ntile) * kBf16BOpBytes;
#pragma unroll
                for (int kp2 = 0; kp2 < 4; ++kp2) {
                    esimd_simd<uint32_t, 16> blk;
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        blk[c] = w_col[c][kp2 * 2 + 0];
                        blk[c + 8] = w_col[c][kp2 * 2 + 1];
                    }
                    esimd::slm_block_store<uint32_t, 16>(b_base + b_tile_slm + kp2 * 64, blk);
                }
            } else {
                const int b_i = tid >> 1;
                const int b_half = tid & 1;
                const int b_kstep = b_i >> 3;
                const int b_i_in = b_i & 7;
                const int b_tile_base =
                    (b_kstep * kGgSBNtiles + b_half * 8) * kBf16BOpBytes + b_i_in * 32;
                const int bk0 = k0 + 2 * b_i;
                const int valid_c = (n_base + 64 <= I) ? 64 : (n_base < I ? (I - n_base) : 0);
                const int c_start = (b_half ? I : 0) + n_base;
                const bool full_c = (valid_c == 64) && i_aligned8;
                esimd_simd<uint16_t, 64> b_lo(0), b_hi(0);
                if (bk0 < K && valid_c > 0) {
                    const uint16_t* p0 = w_e + static_cast<size_t>(bk0) * N2 + c_start;
                    if (full_c) b_lo = esimd::block_load<uint16_t, 64>(p0);
                    else for (int cc = 0; cc < valid_c; ++cc) b_lo[cc] = p0[cc];
                }
                if (bk0 + 1 < K && valid_c > 0) {
                    const uint16_t* p1 = w_e + static_cast<size_t>(bk0 + 1) * N2 + c_start;
                    if (full_c) b_hi = esimd::block_load<uint16_t, 64>(p1);
                    else for (int cc = 0; cc < valid_c; ++cc) b_hi[cc] = p1[cc];
                }
                esimd_simd<uint16_t, 64> bp0, bp1;
                bp0.template select<32, 2>(0) = b_lo.template select<32, 1>(0);
                bp0.template select<32, 2>(1) = b_hi.template select<32, 1>(0);
                bp1.template select<32, 2>(0) = b_lo.template select<32, 1>(32);
                bp1.template select<32, 2>(1) = b_hi.template select<32, 1>(32);
                esimd_simd<uint32_t, 32> b32_0 = bp0.template bit_cast_view<uint32_t>();
                esimd_simd<uint32_t, 32> b32_1 = bp1.template bit_cast_view<uint32_t>();
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    esimd::slm_block_store<uint32_t, 8>(
                        b_base + b_tile_base + t * kBf16BOpBytes,
                        b32_0.template select<8, 1>(t * 8).read());
                    esimd::slm_block_store<uint32_t, 8>(
                        b_base + b_tile_base + (4 + t) * kBf16BOpBytes,
                        b32_1.template select<8, 1>(t * 8).read());
                }
            }

            esimd::barrier();
#pragma unroll
            for (int kstep = 0; kstep < 2; ++kstep) {
                esimd_simd<bf16, 64> a0 = esimd::slm_block_load<bf16, 64>(a_base + kstep * kGgSAStepBytes + a_read_off0);
                esimd_simd<bf16, 64> a1 = esimd::slm_block_load<bf16, 64>(a_base + kstep * kGgSAStepBytes + a_read_off1);
                esimd_simd<bf16, 128> b_gate = esimd::slm_block_load<bf16, 128>(
                    b_base + (kstep * kGgSBNtiles + tid_n) * kBf16BOpBytes);
                esimd_simd<bf16, 128> b_up = esimd::slm_block_load<bf16, 128>(
                    b_base + (kstep * kGgSBNtiles + 8 + tid_n) * kBf16BOpBytes);
                acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b_gate, a0);
                acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b_gate, a1);
                acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b_up, a0);
                acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b_up, a1);
            }
        }
    }

    const int row0 = row_base + tid_m * 16;
    const int col0 = n_base + tid_n * 8;
    const bool full_c8 = (col0 + 8 <= I) && ((I & 7) == 0);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = row0 + h * 8 + m;
            if (r < e_end) {
                esimd_simd<float, 8> g = acc[h][0].template select<8, 1>(m * 8);
                esimd_simd<float, 8> u = acc[h][1].template select<8, 1>(m * 8);
                esimd_simd<float, 8> y = (g / (1.0f + esimd::exp(-g))) * u;
                esimd_simd<bf16, 8> out8 = esimd::convert<bf16>(y);
                const size_t c_off = static_cast<size_t>(r) * I + col0;
                if (full_c8) esimd::block_store<bf16, 8>(Out + c_off, out8);
                else for (int c = 0; c < 8; ++c) if (col0 + c < I) Out[c_off + c] = out8[c];
            }
        }
    }
}

template <bool TransB>
struct GroupedSwigluGemmBf16Kernel {
    const bf16* A;
    const bf16* W;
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
        grouped_swiglu_gemm_bf16_body<TransB>(
            it, A, W, offsets, Out, num_experts, total_tokens, I, K);
    }
};

// Engine A LargeTile Horizontal-Fused MoE Grouped SwiGLU GEMM BF16 (TransB=true, BM=128, BN_out=128, BK=32)
// Reuses the 24 KB double-buffered GRF=256 split-barrier LargeTile engine (16 dpasw/BK16 = 32 dpasw/BK32):
// SLM tiles [0..15] hold Gate cols [bn*128..+127], tiles [16..31] hold Up cols [I+bn*128..+127].
// Handles arbitrary partial M-tiles right inside the fast split-barrier pipeline!
struct GroupedSwigluGemmLargeBf16Kernel {
    const bf16* A;
    const bf16* W;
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
        esimd::slm_init<kGgLSlmBytes>();
        constexpr int kOutBN = 128;

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int grid_n = I / kOutBN;
        const int max_m_tiles = (total_tokens / kGgLBM) + num_experts;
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
            const int tiles = (cnt > 0) ? ((cnt + kGgLBM - 1) / kGgLBM) : 0;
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

        const int row_base = e_start + local_bm * kGgLBM;
        const int n_base = bn * kOutBN;
        const int tid_m = tid >> 3;    // 0..3 (32 rows/thread)
        const int tid_n = tid & 7;     // 0..7 (16 output cols/thread: 2 Gate + 2 Up tiles)
        const int lane_half = tid & 1; // 0..1

        const int a_slm_store_off = (tid_m * 2 + lane_half) * 512 + ((tid & 7) >> 1) * 128;
        const int a_read_off = (tid_m * 2 + lane_half) * 512;
        const int b_gate_off = kGgLABufBytes + (tid_n * 2) * kBf16BOpBytes;
        const int b_up_off = kGgLABufBytes + (16 + tid_n * 2) * kBf16BOpBytes;

        const int N2 = 2 * I;
        const uint16_t* a_u16 = reinterpret_cast<const uint16_t*>(A);
        const uint16_t* w_e = reinterpret_cast<const uint16_t*>(W) +
                              static_cast<size_t>(expert_id) * static_cast<size_t>(N2) * K;

        esimd_simd<float, 64> acc[4][4];
#pragma unroll
        for (int h = 0; h < 4; ++h)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;

        auto compute_half_from_regs = [&](esimd_simd<bf16, 128>& a01, esimd_simd<bf16, 128>& a23,
                                          esimd_simd<bf16, 128>& b0, esimd_simd<bf16, 128>& b1,
                                          esimd_simd<bf16, 128>& b2, esimd_simd<bf16, 128>& b3,
                                          auto&& after_first4) SYCL_ESIMD_FUNCTION {
            esimd_simd<bf16, 64> a0 = a01.template select<64, 1>(0);
            esimd_simd<bf16, 64> a1 = a01.template select<64, 1>(64);
            esimd_simd<bf16, 64> a2 = a23.template select<64, 1>(0);
            esimd_simd<bf16, 64> a3 = a23.template select<64, 1>(64);

            acc[3][0] = esimd::xmx::dpasw<8, 8, float>(acc[3][0], b0, a3);
            acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
            acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
            acc[2][1] = esimd::xmx::dpasw<8, 8, float>(acc[2][1], b1, a2);

            after_first4();

            acc[3][1] = esimd::xmx::dpasw<8, 8, float>(acc[3][1], b1, a3);
            acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
            acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
            acc[2][0] = esimd::xmx::dpasw<8, 8, float>(acc[2][0], b0, a2);

            acc[3][2] = esimd::xmx::dpasw<8, 8, float>(acc[3][2], b2, a3);
            acc[0][3] = esimd::xmx::dpasw<8, 8, float>(acc[0][3], b3, a0);
            acc[1][3] = esimd::xmx::dpasw<8, 8, float>(acc[1][3], b3, a1);
            acc[2][3] = esimd::xmx::dpasw<8, 8, float>(acc[2][3], b3, a2);
            acc[3][3] = esimd::xmx::dpasw<8, 8, float>(acc[3][3], b3, a3);
            acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], b2, a0);
            acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], b2, a1);
            acc[2][2] = esimd::xmx::dpasw<8, 8, float>(acc[2][2], b2, a2);
        };

        auto noop = []() SYCL_ESIMD_FUNCTION {};

        const int nk = K >> 5;
        constexpr esimd::properties props_a64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_b64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        const int r0_idx = row_base + tid * 4;
        const bool r_ok[4] = {
            r0_idx + 0 < e_end, r0_idx + 1 < e_end,
            r0_idx + 2 < e_end, r0_idx + 3 < e_end};
        const uint16_t* ap_base = a_u16 + static_cast<size_t>(r0_idx) * K;
        esimd_simd<uint16_t, 32> a_reg[4];

        const int is_up = tid >> 4;
        const int local_nt = tid & 15;
        const int n_col0 = (is_up ? I : 0) + n_base + local_nt * 8;
        const int b_tile_slm = kGgLABufBytes + tid * kBf16BOpBytes;
        const uint32_t* wp_base = reinterpret_cast<const uint32_t*>(w_e + static_cast<size_t>(n_col0) * K);
        const size_t k_u32 = static_cast<size_t>(K >> 1);
        esimd_simd<uint32_t, 16> w_col[8];

        auto stage_load = [&](int kt) SYCL_ESIMD_FUNCTION {
            const int k0 = kt << 5;
            const uint16_t* ap = ap_base + k0;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r_ok[r]) a_reg[r] = esimd::block_load<uint16_t, 32>(ap + static_cast<size_t>(r) * K, props_a64);
                else a_reg[r] = 0;
            }
            const uint32_t* wp = wp_base + static_cast<size_t>(kt) * 16;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                w_col[c] = esimd::block_load<uint32_t, 16>(wp + static_cast<size_t>(c) * k_u32, props_b64);
            }
        };

        auto store_half = [&](int buf, int ks) SYCL_ESIMD_FUNCTION {
            const int base = buf * kGgLStageBytes;
            const int k_off = ks * 16;
            esimd_simd<uint16_t, 64> ak;
            ak.template select<16, 1>(0)  = a_reg[0].template select<16, 1>(k_off);
            ak.template select<16, 1>(16) = a_reg[1].template select<16, 1>(k_off);
            ak.template select<16, 1>(32) = a_reg[2].template select<16, 1>(k_off);
            ak.template select<16, 1>(48) = a_reg[3].template select<16, 1>(k_off);
            esimd::slm_block_store<uint16_t, 64>(base + a_slm_store_off, ak);
#pragma unroll
            for (int kp2 = 0; kp2 < 4; ++kp2) {
                esimd_simd<uint32_t, 16> blk;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    blk[c]     = w_col[c][ks * 8 + kp2 * 2 + 0];
                    blk[c + 8] = w_col[c][ks * 8 + kp2 * 2 + 1];
                }
                esimd::slm_block_store<uint32_t, 16>(base + b_tile_slm + kp2 * 64, blk);
            }
        };

        auto db_step = [&](int r_buf, int w_buf, int ks, auto&& do_load) SYCL_ESIMD_FUNCTION {
            const int a_off = r_buf * kGgLStageBytes + a_read_off;
            const int bg_off = r_buf * kGgLStageBytes + b_gate_off;
            const int bu_off = r_buf * kGgLStageBytes + b_up_off;
            esimd_simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(a_off);
            esimd_simd<bf16, 128> a23 = esimd::slm_block_load<bf16, 128>(a_off + 256);
            esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(bg_off + 0 * kBf16BOpBytes);
            esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(bg_off + 1 * kBf16BOpBytes);
            esimd_simd<bf16, 128> b2 = esimd::slm_block_load<bf16, 128>(bu_off + 0 * kBf16BOpBytes);
            esimd_simd<bf16, 128> b3 = esimd::slm_block_load<bf16, 128>(bu_off + 1 * kBf16BOpBytes);

            store_half(w_buf, ks);
            compute_half_from_regs(a01, a23, b0, b1, b2, b3, [&]() SYCL_ESIMD_FUNCTION {
                slm_fence_group();
                sbar_signal();
            });
            do_load();
            sbar_wait();
        };

        stage_load(0);
        store_half(0, 0);
        slm_fence_group();
        sbar_signal();
        sbar_wait();

        for (int kt = 0; kt < nk - 1; ++kt) {
            db_step(0, 1, 1, [&]() SYCL_ESIMD_FUNCTION { stage_load(kt + 1); });
            db_step(1, 0, 0, noop);
        }
        db_step(0, 1, 1, noop);
        {
            const int a_off = 1 * kGgLStageBytes + a_read_off;
            const int bg_off = 1 * kGgLStageBytes + b_gate_off;
            const int bu_off = 1 * kGgLStageBytes + b_up_off;
            esimd_simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(a_off);
            esimd_simd<bf16, 128> a23 = esimd::slm_block_load<bf16, 128>(a_off + 256);
            esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(bg_off + 0 * kBf16BOpBytes);
            esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(bg_off + 1 * kBf16BOpBytes);
            esimd_simd<bf16, 128> b2 = esimd::slm_block_load<bf16, 128>(bu_off + 0 * kBf16BOpBytes);
            esimd_simd<bf16, 128> b3 = esimd::slm_block_load<bf16, 128>(bu_off + 1 * kBf16BOpBytes);
            compute_half_from_regs(a01, a23, b0, b1, b2, b3, noop);
        }

        const int row0 = row_base + tid_m * 32;
        const int col0 = n_base + tid_n * 16;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int r = row0 + h * 8 + m;
                if (r < e_end) {
                    esimd_simd<float, 16> gv, uv;
                    gv.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
                    gv.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
                    uv.template select<8, 1>(0) = acc[h][2].template select<8, 1>(m * 8);
                    uv.template select<8, 1>(8) = acc[h][3].template select<8, 1>(m * 8);
                    esimd_simd<float, 16> res = (gv / (1.0f + esimd::exp(-gv))) * uv;
                    esimd::block_store<bf16, 16>(Out + static_cast<size_t>(r) * I + col0, esimd::convert<bf16>(res));
                }
            }
        }
    }
};

// =========================================================================
// 2. W8A16 Grouped Quantization GEMV (ESIMD Prefetched Streaming + SYCL General)
// =========================================================================

constexpr int kQ8FlagU8        = 1 << 0;
constexpr int kQ8FlagScaleBf16 = 1 << 1;
constexpr int kQ8FlagZpU8      = 1 << 2;
constexpr int kQ8FlagZpI32     = 1 << 3;
constexpr int kQ8FlagZpF32     = 1 << 4;
constexpr int kQ8FlagOutF32    = 1 << 5;
constexpr int kQ8FlagHasBias   = 1 << 6;

inline int make_w8a16_flags(const TensorView& W_q, const TensorView& scales,
                            const TensorView& out, const TensorView* zp,
                            const TensorView* bias) {
    int flags = 0;
    if (W_q.dtype == DType::U8) flags |= kQ8FlagU8;
    if (scales.dtype == DType::BF16) flags |= kQ8FlagScaleBf16;
    if (W_q.dtype == DType::U8 && zp && zp->valid()) {
        if (zp->dtype == DType::U8) flags |= kQ8FlagZpU8;
        else if (zp->dtype == DType::I32) flags |= kQ8FlagZpI32;
        else if (zp->dtype == DType::F32) flags |= kQ8FlagZpF32;
        else throw AurexException("W8A16 zero_points must be U8, I32, or F32");
    }
    if (out.dtype == DType::F32) flags |= kQ8FlagOutF32;
    if (bias && bias->valid()) flags |= kQ8FlagHasBias;
    return flags;
}

constexpr int kGemvQ8FastWG = 64;

template <bool IsU8, bool HasZp, bool ScaleBf16, int StaticRows>
SYCL_ESIMD_FUNCTION inline void gemv_w8a16_esimd_fast_body(
    sycl::nd_item<1> it,
    const void* W_raw,
    const void* scales_raw,
    const uint8_t* zp_u8,
    const bf16* X,
    bf16* Y,
    int N,
    int K,
    int group_size) {
    const int n = static_cast<int>(it.get_global_linear_id());
    if (n >= N) return;

    const int gs_shift = (group_size == 32) ? 5 : ((group_size == 64) ? 6 : 7);
    const int num_groups = K >> gs_shift;
    const int nblk = K >> 6; // K / 64

    using WElT = std::conditional_t<IsU8, uint8_t, int8_t>;
    const WElT* w_row = static_cast<const WElT*>(W_raw) + static_cast<size_t>(n) * K;
    const size_t s_off = static_cast<size_t>(n) * num_groups;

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

    auto read_scale = [&](int g) SYCL_ESIMD_FUNCTION -> float {
        if constexpr (ScaleBf16) {
            return static_cast<float>(static_cast<const bf16*>(scales_raw)[s_off + g]);
        } else {
            return static_cast<const float*>(scales_raw)[s_off + g];
        }
    };
    auto read_zp = [&](int g) SYCL_ESIMD_FUNCTION -> float {
        if constexpr (HasZp) return static_cast<float>(zp_u8[s_off + g]);
        else return 128.0f;
    };

    auto process_chunk = [&](esimd_simd<WElT, 64>& raw, int k, float s0, float s1, float z0, float z1) SYCL_ESIMD_FUNCTION {
        // Issue coalesced 128-byte X row loads early so DRAM/L1 return overlaps weight dequantization.
        esimd_simd<bf16, 64> xrow[StaticRows];
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            xrow[r] = esimd::block_load<bf16, 64>(X + static_cast<size_t>(r) * K + k, props_x64);
        }

        esimd_simd<float, 32> w_lo = esimd::convert<float>(raw.template select<32, 1>(0).read());
        esimd_simd<float, 32> w_hi = esimd::convert<float>(raw.template select<32, 1>(32).read());
        if constexpr (IsU8) {
            w_lo = (w_lo - z0) * s0;
            w_hi = (w_hi - z1) * s1;
        } else {
            w_lo *= s0;
            w_hi *= s1;
        }

#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            esimd_simd<float, 32> xl = esimd::convert<float>(xrow[r].template select<32, 1>(0).read());
            esimd_simd<float, 32> xh = esimd::convert<float>(xrow[r].template select<32, 1>(32).read());
            acc[r] += w_lo * xl;
            acc[r] += w_hi * xh;
        }
    };

    auto load_sz = [&](int b, float& s0, float& s1, float& z0, float& z1) SYCL_ESIMD_FUNCTION {
        const int k = b << 6;
        if (group_size == 32) {
            const int g0 = k >> 5;
            s0 = read_scale(g0);
            s1 = read_scale(g0 + 1);
            if constexpr (IsU8) { z0 = read_zp(g0); z1 = read_zp(g0 + 1); }
        } else {
            const int g = k >> gs_shift;
            s0 = read_scale(g);
            s1 = s0;
            if constexpr (IsU8) { z0 = read_zp(g); z1 = z0; }
        }
    };

    if ((K & 255) == 0 && group_size == 64) {
        constexpr esimd::properties props_s16{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_s8{
            esimd::alignment<8>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_z4{
            esimd::alignment<4>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        auto load_w256 = [&](int k) SYCL_ESIMD_FUNCTION -> esimd_simd<WElT, 256> {
            auto u = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(w_row + k), props_w64);
            return u.template bit_cast_view<WElT>().read();
        };
        auto load_s4 = [&](int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
            if constexpr (ScaleBf16) {
                return esimd::convert<float>(esimd::block_load<bf16, 4>(
                    static_cast<const bf16*>(scales_raw) + s_off + g, props_s8));
            } else {
                return esimd::block_load<float, 4>(
                    static_cast<const float*>(scales_raw) + s_off + g, props_s16);
            }
        };
        auto load_z4 = [&](int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
            if constexpr (HasZp) {
                return esimd::convert<float>(esimd::block_load<uint8_t, 4>(
                    zp_u8 + s_off + g, props_z4));
            } else {
                return esimd_simd<float, 4>(128.0f);
            }
        };

        auto process_256 = [&](esimd_simd<WElT, 256>& w256, int k_base,
                               const esimd_simd<float, 4>& sc4,
                               const esimd_simd<float, 4>& zp4) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int k = k_base + (sub << 6);
                const float s0 = sc4[sub];
                const float z0 = zp4[sub];
                esimd_simd<bf16, 64> xrow[StaticRows];
#pragma unroll
                for (int r = 0; r < StaticRows; ++r) {
                    xrow[r] = esimd::block_load<bf16, 64>(X + static_cast<size_t>(r) * K + k, props_x64);
                }
                esimd_simd<float, 32> w_lo = esimd::convert<float>(w256.template select<32, 1>(sub * 64).read());
                esimd_simd<float, 32> w_hi = esimd::convert<float>(w256.template select<32, 1>(sub * 64 + 32).read());
                if constexpr (IsU8) {
                    w_lo = (w_lo - z0) * s0;
                    w_hi = (w_hi - z0) * s0;
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        esimd_simd<float, 32> xl = esimd::convert<float>(xrow[r].template select<32, 1>(0).read());
                        esimd_simd<float, 32> xh = esimd::convert<float>(xrow[r].template select<32, 1>(32).read());
                        acc[r] += w_lo * xl;
                        acc[r] += w_hi * xh;
                    }
                } else if constexpr (StaticRows == 1) {
                    esimd_simd<float, 32> xl = esimd::convert<float>(xrow[0].template select<32, 1>(0).read());
                    esimd_simd<float, 32> xh = esimd::convert<float>(xrow[0].template select<32, 1>(32).read());
                    esimd_simd<float, 32> grp = w_lo * xl + w_hi * xh;
                    acc[0] += grp * s0;
                } else {
                    w_lo *= s0;
                    w_hi *= s0;
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        esimd_simd<float, 32> xl = esimd::convert<float>(xrow[r].template select<32, 1>(0).read());
                        esimd_simd<float, 32> xh = esimd::convert<float>(xrow[r].template select<32, 1>(32).read());
                        acc[r] += w_lo * xl;
                        acc[r] += w_hi * xh;
                    }
                }
            }
        };

        const int n256 = K >> 8;
        esimd_simd<WElT, 256> w_cur = load_w256(0);
        esimd_simd<float, 4> s_cur = load_s4(0);
        esimd_simd<float, 4> z_cur = load_z4(0);
        for (int b = 0; b < n256 - 1; ++b) {
            esimd_simd<WElT, 256> w_nxt = load_w256((b + 1) << 8);
            esimd_simd<float, 4> s_nxt = load_s4((b + 1) << 2);
            esimd_simd<float, 4> z_nxt = load_z4((b + 1) << 2);
            process_256(w_cur, b << 8, s_cur, z_cur);
            w_cur = w_nxt;
            s_cur = s_nxt;
            z_cur = z_nxt;
        }
        process_256(w_cur, (n256 - 1) << 8, s_cur, z_cur);
    } else {
        esimd_simd<WElT, 64> w_cur = esimd::block_load<WElT, 64>(w_row, props_w64);
        float s0_cur = 0.0f, s1_cur = 0.0f, z0_cur = 128.0f, z1_cur = 128.0f;
        load_sz(0, s0_cur, s1_cur, z0_cur, z1_cur);
        for (int b = 0; b < nblk - 1; ++b) {
            esimd_simd<WElT, 64> w_nxt =
                esimd::block_load<WElT, 64>(w_row + ((b + 1) << 6), props_w64);
            float s0_nxt = 0.0f, s1_nxt = 0.0f, z0_nxt = 128.0f, z1_nxt = 128.0f;
            load_sz(b + 1, s0_nxt, s1_nxt, z0_nxt, z1_nxt);
            process_chunk(w_cur, b << 6, s0_cur, s1_cur, z0_cur, z1_cur);
            w_cur = w_nxt;
            s0_cur = s0_nxt; s1_cur = s1_nxt;
            z0_cur = z0_nxt; z1_cur = z1_nxt;
        }
        process_chunk(w_cur, (nblk - 1) << 6, s0_cur, s1_cur, z0_cur, z1_cur);
    }

#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        esimd_simd<float, 16> s16 = acc[r].template select<16, 1>(0) + acc[r].template select<16, 1>(16);
        esimd_simd<float, 8> s8 = s16.template select<8, 1>(0) + s16.template select<8, 1>(8);
        esimd_simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
        esimd_simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
        Y[static_cast<size_t>(r) * N + n] = bf16(s2[0] + s2[1]);
    }
}

template <bool IsU8, bool ScaleBf16, int StaticRows>
struct GemvW8A16FastNoZpKernel {
    const void* W_q;
    const void* scales;
    const bf16* X;
    bf16* Y;
    int N;
    int K;
    int group_size;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        gemv_w8a16_esimd_fast_body<IsU8, false, ScaleBf16, StaticRows>(
            it, W_q, scales, nullptr, X, Y, N, K, group_size);
    }
};

template <bool ScaleBf16, int StaticRows>
struct GemvW8A16FastZpU8Kernel {
    const void* W_q;
    const void* scales;
    const uint8_t* zp;
    const bf16* X;
    bf16* Y;
    int N;
    int K;
    int group_size;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        gemv_w8a16_esimd_fast_body<true, true, ScaleBf16, StaticRows>(
            it, W_q, scales, zp, X, Y, N, K, group_size);
    }
};

// Single-pass multi-row I8 W8A16 GEMV (group_size=64, K%256==0) for DFlash-2 lm_head/verify (rows=8/15/16).
// Streams X one row at a time from L1 cache with GRF=256 so all StaticRows accumulators stay in registers (spill=0).
template <bool ScaleBf16, int StaticRows>
struct GemvW8A16WideI8NoZpKernel {
    const int8_t* W_q;
    const void* scales;
    const bf16* X;
    bf16* Y;
    int N;
    int K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int n = static_cast<int>(it.get_global_linear_id());
        if (n >= N) return;

        const int num_groups = K >> 6;
        const int8_t* w_row = W_q + static_cast<size_t>(n) * static_cast<size_t>(K);
        const size_t s_off = static_cast<size_t>(n) * static_cast<size_t>(num_groups);

        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_x64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_s16{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_s8{
            esimd::alignment<8>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

        auto load_w256 = [&](int k) SYCL_ESIMD_FUNCTION -> esimd_simd<int8_t, 256> {
            auto u = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(w_row + k), props_w64);
            return u.template bit_cast_view<int8_t>().read();
        };
        auto load_s4 = [&](int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
            if constexpr (ScaleBf16) {
                return esimd::convert<float>(esimd::block_load<bf16, 4>(
                    static_cast<const bf16*>(scales) + s_off + g, props_s8));
            } else {
                return esimd::block_load<float, 4>(
                    static_cast<const float*>(scales) + s_off + g, props_s16);
            }
        };

        auto process_256 = [&](esimd_simd<int8_t, 256>& w256, int k_base,
                               const esimd_simd<float, 4>& sc4) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int k = k_base + (sub << 6);
                const float s0 = sc4[sub];
                esimd_simd<float, 32> w_lo = esimd::convert<float>(w256.template select<32, 1>(sub * 64).read()) * s0;
                esimd_simd<float, 32> w_hi = esimd::convert<float>(w256.template select<32, 1>(sub * 64 + 32).read()) * s0;
#pragma unroll
                for (int r = 0; r < StaticRows; ++r) {
                    esimd_simd<bf16, 64> xr = esimd::block_load<bf16, 64>(
                        X + static_cast<size_t>(r) * static_cast<size_t>(K) + k, props_x64);
                    esimd_simd<float, 32> xl = esimd::convert<float>(xr.template select<32, 1>(0).read());
                    esimd_simd<float, 32> xh = esimd::convert<float>(xr.template select<32, 1>(32).read());
                    acc[r] += w_lo * xl;
                    acc[r] += w_hi * xh;
                }
            }
        };

        const int n256 = K >> 8;
        esimd_simd<int8_t, 256> w_cur = load_w256(0);
        esimd_simd<float, 4> s_cur = load_s4(0);
        for (int b = 0; b < n256 - 1; ++b) {
            esimd_simd<int8_t, 256> w_nxt = load_w256((b + 1) << 8);
            esimd_simd<float, 4> s_nxt = load_s4((b + 1) << 2);
            process_256(w_cur, b << 8, s_cur);
            w_cur = w_nxt;
            s_cur = s_nxt;
        }
        process_256(w_cur, (n256 - 1) << 8, s_cur);

#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            esimd_simd<float, 16> s16 = acc[r].template select<16, 1>(0) + acc[r].template select<16, 1>(16);
            esimd_simd<float, 8> s8 = s16.template select<8, 1>(0) + s16.template select<8, 1>(8);
            esimd_simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
            esimd_simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
            Y[static_cast<size_t>(r) * static_cast<size_t>(N) + n] = bf16(s2[0] + s2[1]);
        }
    }
};

constexpr int kGemvQ8GenWG = 128;

template <int StaticRows>
struct GemvW8A16GeneralKernel {
    const uint8_t* W_q;
    const void* scales;
    const void* zp;
    const bf16* X;
    void* Y;
    const bf16* bias;
    int N;
    int K;
    int group_size;
    int rows;
    int flags;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int n = static_cast<int>(it.get_group(0)) * 8 + sg_id;
        if (n >= N) return;

        const bool is_u8 = (flags & kQ8FlagU8) != 0;
        const bool scale_bf16 = (flags & kQ8FlagScaleBf16) != 0;
        const bool zp_u8 = (flags & kQ8FlagZpU8) != 0;
        const bool zp_i32 = (flags & kQ8FlagZpI32) != 0;
        const bool zp_f32 = (flags & kQ8FlagZpF32) != 0;
        const bool out_f32 = (flags & kQ8FlagOutF32) != 0;
        const bool has_bias = (flags & kQ8FlagHasBias) != 0;

        const int num_groups = (K + group_size - 1) / group_size;
        const uint8_t* w_row = W_q + static_cast<size_t>(n) * K;
        const size_t s_base = static_cast<size_t>(n) * num_groups;

        auto load_scale = [&](int g) -> float {
            if (scale_bf16) return static_cast<float>(static_cast<const bf16*>(scales)[s_base + g]);
            return static_cast<const float*>(scales)[s_base + g];
        };
        auto load_zp = [&](int g) -> float {
            if (!is_u8) return 0.0f;
            if (zp_u8) return static_cast<float>(static_cast<const uint8_t*>(zp)[s_base + g]);
            if (zp_i32) return static_cast<float>(static_cast<const int32_t*>(zp)[s_base + g]);
            if (zp_f32) return static_cast<const float*>(zp)[s_base + g];
            return 128.0f;
        };
        auto decode_one = [&](uint8_t byte_v, float sc, float z) -> float {
            if (is_u8) return (static_cast<float>(byte_v) - z) * sc;
            return static_cast<float>(static_cast<int8_t>(byte_v)) * sc;
        };

        const float bi = has_bias ? static_cast<float>(bias[n]) : 0.0f;

        if constexpr (StaticRows > 0) {
            const int active_rows = (rows > 0) ? StaticRows : 0;
            float acc[StaticRows];
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

            if ((K & 15) == 0 && (group_size & 15) == 0) {
                const int nchunks = K / 16;
                const auto* w16 = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(w_row);
                for (int c = lane; c < nchunks; c += 16) {
                    const sycl::vec<uint32_t, 4> pack = w16[c];
                    const int k0 = c * 16;
                    const int g = k0 / group_size;
                    const float sc = load_scale(g);
                    const float z = load_zp(g);
                    float wf[16];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const uint32_t word = pack[u];
                        wf[u * 4 + 0] = decode_one(static_cast<uint8_t>((word >> 0) & 0xFFu), sc, z);
                        wf[u * 4 + 1] = decode_one(static_cast<uint8_t>((word >> 8) & 0xFFu), sc, z);
                        wf[u * 4 + 2] = decode_one(static_cast<uint8_t>((word >> 16) & 0xFFu), sc, z);
                        wf[u * 4 + 3] = decode_one(static_cast<uint8_t>((word >> 24) & 0xFFu), sc, z);
                    }
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(
                            X + static_cast<size_t>(r) * K + k0);
                        const sycl::vec<float, 8> x0 = xv[0].template convert<float>();
                        const sycl::vec<float, 8> x1 = xv[1].template convert<float>();
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc[r] = sycl::fma(wf[i], x0[i], acc[r]);
                            acc[r] = sycl::fma(wf[i + 8], x1[i], acc[r]);
                        }
                    }
                }
            } else {
                for (int k = lane; k < K; k += 16) {
                    const int g = k / group_size;
                    const float wv = decode_one(w_row[k], load_scale(g), load_zp(g));
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        acc[r] = sycl::fma(wv, static_cast<float>(X[static_cast<size_t>(r) * K + k]), acc[r]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                const float sum = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>{}) + bi;
                if (lane == 0 && r < active_rows) {
                    const size_t y_idx = static_cast<size_t>(r) * N + n;
                    if (out_f32) static_cast<float*>(Y)[y_idx] = sum;
                    else static_cast<bf16*>(Y)[y_idx] = bf16(sum);
                }
            }
        } else {
            for (int r = 0; r < rows; ++r) {
                const bf16* xr = X + static_cast<size_t>(r) * K;
                float acc = 0.0f;
                if ((K & 15) == 0 && (group_size & 15) == 0) {
                    const int nchunks = K / 16;
                    const auto* w16 = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(w_row);
                    for (int c = lane; c < nchunks; c += 16) {
                        const sycl::vec<uint32_t, 4> pack = w16[c];
                        const int k0 = c * 16;
                        const int g = k0 / group_size;
                        const float sc = load_scale(g);
                        const float z = load_zp(g);
                        const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(xr + k0);
                        const sycl::vec<float, 8> x0 = xv[0].template convert<float>();
                        const sycl::vec<float, 8> x1 = xv[1].template convert<float>();
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const uint32_t word = pack[u];
                            const float w0 = decode_one(static_cast<uint8_t>((word >> 0) & 0xFFu), sc, z);
                            const float w1 = decode_one(static_cast<uint8_t>((word >> 8) & 0xFFu), sc, z);
                            const float w2 = decode_one(static_cast<uint8_t>((word >> 16) & 0xFFu), sc, z);
                            const float w3 = decode_one(static_cast<uint8_t>((word >> 24) & 0xFFu), sc, z);
                            if (u < 2) {
                                acc = sycl::fma(w0, x0[u * 4 + 0], acc);
                                acc = sycl::fma(w1, x0[u * 4 + 1], acc);
                                acc = sycl::fma(w2, x0[u * 4 + 2], acc);
                                acc = sycl::fma(w3, x0[u * 4 + 3], acc);
                            } else {
                                const int off = (u - 2) * 4;
                                acc = sycl::fma(w0, x1[off + 0], acc);
                                acc = sycl::fma(w1, x1[off + 1], acc);
                                acc = sycl::fma(w2, x1[off + 2], acc);
                                acc = sycl::fma(w3, x1[off + 3], acc);
                            }
                        }
                    }
                } else {
                    for (int k = lane; k < K; k += 16) {
                        const int g = k / group_size;
                        const float wv = decode_one(w_row[k], load_scale(g), load_zp(g));
                        acc = sycl::fma(wv, static_cast<float>(xr[k]), acc);
                    }
                }
                const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>{}) + bi;
                if (lane == 0) {
                    const size_t y_idx = static_cast<size_t>(r) * N + n;
                    if (out_f32) static_cast<float*>(Y)[y_idx] = sum;
                    else static_cast<bf16*>(Y)[y_idx] = bf16(sum);
                }
            }
        }
    }
};

// High-Throughput Split-Barrier cab4 (48 KB) BK=64 Engine:
//   BM=128, BN=256, BK=64 (4xBK16 cab4 48 KB SLM -> 2 WGs/Xe-core = 64/64 HW threads!), WG=32 (4x8), GRF=256!
//   - Decoupled cab4 beat: 16 uninterrupted 0-Dummy dpasw -> sbar_wait -> fence -> sbar_signal -> store_buf -> load_slm_ops -> UGM loads!
//   - Double-buffered A (BK=32, 64B loads) + Double-buffered W (BK=64, 64B loads) -> 32-64 dpasw DRAM hiding, ZERO spill!

constexpr int kW816FBM = 128;
constexpr int kW816FBN = 256;
constexpr int kW816FBK = 64;
constexpr int kW816FWG = 32;
constexpr int kW816FBNtiles = kW816FBN / 8;                   // 32
constexpr int kW816FABufBytes = kW816FBM * kBf16DpasK * 2;    // 4096
constexpr int kW816FBBufBytes = kW816FBNtiles * kBf16BOpBytes; // 8192
constexpr int kW816FStageBytes = kW816FABufBytes + kW816FBBufBytes; // 12288
constexpr int kW816FSlmBytes = 4 * kW816FStageBytes;          // 49152 (48 KB cab4 -> 2 WGs/Xe-core!)

template <bool IsU8, bool HasZp, bool ScaleBf16, int GsShift, bool L2CachedW>
SYCL_ESIMD_FUNCTION inline void gemm_w8a16_fast128x256_body(
    sycl::nd_item<1> it,
    const bf16* A,
    const void* W_raw,
    const void* scales_raw,
    const uint8_t* zp_u8,
    bf16* C,
    int N,
    int K,
    int grid_n,
    int swizzle) {
    constexpr bool IsGs32 = (GsShift == 5);
    esimd::slm_init<kW816FSlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int swz_band = swizzle * grid_n;
    const int bm = (swizzle == 1)
                       ? (gid / grid_n)
                       : ((gid / swz_band) * swizzle + (gid % swz_band) % swizzle);
    const int bn = (swizzle == 1)
                       ? (gid % grid_n)
                       : ((gid % swz_band) / swizzle);

    const int tid_m = tid >> 3;    // 0..3
    const int tid_n = tid & 7;     // 0..7
    const int lane_half = tid & 1; // 0..1

    const int m_base = bm * kW816FBM;
    const int n_base = bn * kW816FBN;
    const int nk64 = K >> 6; // BK = 64
    const int num_groups = K >> GsShift;

    const int a_slm_store_off = (tid_m * 2 + lane_half) * 512 + ((tid & 7) >> 1) * 128;
    const int a_read_off = (tid_m * 2 + lane_half) * 512;
    const int b_read_off_base = kW816FABufBytes + (tid_n * 4) * kBf16BOpBytes;

    const int n_col0 = n_base + tid * 8;
    const int b_tile_slm = kW816FABufBytes + tid * kBf16BOpBytes;

    const uint16_t* ap_base =
        reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(m_base + tid * 4) * K;
    esimd_simd<uint64_t, 4> ap_vec;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        ap_vec[r] = reinterpret_cast<uint64_t>(ap_base + static_cast<size_t>(r) * K);
    }

    using WElT = std::conditional_t<IsU8, uint8_t, int8_t>;
    const WElT* wp_base = static_cast<const WElT*>(W_raw) + static_cast<size_t>(n_col0) * K;
    esimd_simd<uint64_t, 4> wp_vec0, wp_vec1;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        wp_vec0[c] = reinterpret_cast<uint64_t>(wp_base + static_cast<size_t>(c) * K);
        wp_vec1[c] = reinterpret_cast<uint64_t>(wp_base + static_cast<size_t>(c + 4) * K);
    }

    constexpr esimd::properties props_a64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w64_ca{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w64_uc{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};

    constexpr esimd::properties props_sz{
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    // Double-buffered A (BK=32: 16 GRFs) + Double-buffered W (BK=64: 32 GRFs)
    esimd_simd<uint16_t, 32> a0[4], a1[4];
    esimd_simd<WElT, 64> w0[8], w1[8];

    const size_t sz_base_idx = static_cast<size_t>(n_col0) * num_groups;
    const float* sc_base_f32 = static_cast<const float*>(scales_raw) + sz_base_idx;
    const uint16_t* sc_base_u16 = static_cast<const uint16_t*>(scales_raw) + sz_base_idx;
    const uint8_t* zp_base_u8 = zp_u8 ? (zp_u8 + sz_base_idx) : nullptr;
    const uint32_t sc_elem_bytes = ScaleBf16 ? 2u : 4u;
    esimd_simd<uint32_t, 8> sc_col_offs;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        sc_col_offs[c] = static_cast<uint32_t>(c * num_groups) * sc_elem_bytes;
    }

    esimd_simd<float, 8> sc_lo, neg_zs_lo;
    esimd_simd<float, 8> next_sc_lo;
    esimd_simd<uint16_t, 8> next_sc_u16;
    esimd_simd<uint8_t, 8> next_zp_u8;

    auto load_sz_group = [&](int g) SYCL_ESIMD_FUNCTION {
        const uint32_t g_off = static_cast<uint32_t>(g) * sc_elem_bytes;
        if constexpr (ScaleBf16) {
            next_sc_u16 = esimd::gather<uint16_t, 8>(sc_base_u16, sc_col_offs + g_off, props_sz);
        } else {
            next_sc_lo = esimd::gather<float, 8>(sc_base_f32, sc_col_offs + g_off, props_sz);
        }
        if constexpr (IsU8 && HasZp) {
            const uint32_t sc_shift = ScaleBf16 ? 1u : 2u;
            const esimd_simd<uint32_t, 8> zp_offs = sc_col_offs >> sc_shift;
            next_zp_u8 = esimd::gather<uint8_t, 8>(zp_base_u8, zp_offs + static_cast<uint32_t>(g), props_sz);
        }
    };

    auto load_sz_next = [&](int kt) SYCL_ESIMD_FUNCTION {
        if constexpr (!IsGs32) {
            load_sz_group((kt << 6) >> GsShift);
        }
    };

    auto commit_sz = [&]() SYCL_ESIMD_FUNCTION {
        if constexpr (ScaleBf16) {
            esimd_simd<bf16, 8> sb0 = next_sc_u16.template bit_cast_view<bf16>();
            sc_lo = esimd::convert<float>(sb0);
        } else {
            sc_lo = next_sc_lo;
        }
        if constexpr (IsU8) {
            if constexpr (HasZp) {
                esimd_simd<float, 8> z0 = esimd::convert<float>(next_zp_u8);
                neg_zs_lo = -z0 * sc_lo;
            } else {
                neg_zs_lo = -128.0f * sc_lo;
            }
        }
    };

    auto load_a0_lo = [&]() SYCL_ESIMD_FUNCTION {
        a0[0] = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(ap_vec[0])), props_a64);
        a0[1] = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(ap_vec[1])), props_a64);
    };
    auto load_a0_hi = [&]() SYCL_ESIMD_FUNCTION {
        a0[2] = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(ap_vec[2])), props_a64);
        a0[3] = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(ap_vec[3])), props_a64);
        ap_vec += 64ULL;
    };
    auto load_a1_lo = [&]() SYCL_ESIMD_FUNCTION {
        a1[0] = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(ap_vec[0])), props_a64);
        a1[1] = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(ap_vec[1])), props_a64);
    };
    auto load_a1_hi = [&]() SYCL_ESIMD_FUNCTION {
        a1[2] = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(ap_vec[2])), props_a64);
        a1[3] = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(ap_vec[3])), props_a64);
        ap_vec += 64ULL;
    };

    auto load_w_pair = [&](esimd_simd<WElT, 64>& dst0, esimd_simd<WElT, 64>& dst1,
                           uint64_t p0, uint64_t p1) SYCL_ESIMD_FUNCTION {
        if constexpr (L2CachedW) {
            dst0 = esimd::block_load<WElT, 64>(reinterpret_cast<const WElT*>(p0), props_w64_ca);
            dst1 = esimd::block_load<WElT, 64>(reinterpret_cast<const WElT*>(p1), props_w64_ca);
        } else {
            dst0 = esimd::block_load<WElT, 64>(reinterpret_cast<const WElT*>(p0), props_w64_uc);
            dst1 = esimd::block_load<WElT, 64>(reinterpret_cast<const WElT*>(p1), props_w64_uc);
        }
    };
    auto load_w0_01 = [&]() SYCL_ESIMD_FUNCTION { load_w_pair(w0[0], w0[1], wp_vec0[0], wp_vec0[1]); };
    auto load_w0_23 = [&]() SYCL_ESIMD_FUNCTION { load_w_pair(w0[2], w0[3], wp_vec0[2], wp_vec0[3]); wp_vec0 += 64ULL; };
    auto load_w0_45 = [&]() SYCL_ESIMD_FUNCTION { load_w_pair(w0[4], w0[5], wp_vec1[0], wp_vec1[1]); };
    auto load_w0_67 = [&]() SYCL_ESIMD_FUNCTION { load_w_pair(w0[6], w0[7], wp_vec1[2], wp_vec1[3]); wp_vec1 += 64ULL; };

    auto load_w1_01 = [&]() SYCL_ESIMD_FUNCTION { load_w_pair(w1[0], w1[1], wp_vec0[0], wp_vec0[1]); };
    auto load_w1_23 = [&]() SYCL_ESIMD_FUNCTION { load_w_pair(w1[2], w1[3], wp_vec0[2], wp_vec0[3]); wp_vec0 += 64ULL; };
    auto load_w1_45 = [&]() SYCL_ESIMD_FUNCTION { load_w_pair(w1[4], w1[5], wp_vec1[0], wp_vec1[1]); };
    auto load_w1_67 = [&]() SYCL_ESIMD_FUNCTION { load_w_pair(w1[6], w1[7], wp_vec1[2], wp_vec1[3]); wp_vec1 += 64ULL; };

    auto dequant_w_cols = [&](esimd_simd<WElT, 64>* w_buf, int k_w_off, bool /*use_hi*/,
                              esimd_simd<uint32_t, 64>& col_pairs) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float s = sc_lo[c];
            esimd_simd<float, 16> fw =
                esimd::convert<float>(w_buf[c].template select<16, 1>(k_w_off).read());
            if constexpr (IsU8) {
                const float nzs = neg_zs_lo[c];
                fw = fw * s + nzs;
            } else {
                fw *= s;
            }
            esimd_simd<bf16, 16> bw = esimd::convert<bf16>(fw);
            col_pairs.template select<8, 1>(c * 8) = bw.template bit_cast_view<uint32_t>();
        }
    };

    auto store_slm_prepared = [&](int buf,
                                  esimd_simd<uint16_t, 32>* a_buf, int k_a_off,
                                  esimd_simd<uint32_t, 64>& col_pairs) SYCL_ESIMD_FUNCTION {
        const int base = buf * kW816FStageBytes;
        esimd_simd<uint16_t, 64> ak;
        ak.template select<16, 1>(48) = a_buf[3].template select<16, 1>(k_a_off);
        ak.template select<16, 1>(32) = a_buf[2].template select<16, 1>(k_a_off);
        ak.template select<16, 1>(16) = a_buf[1].template select<16, 1>(k_a_off);
        ak.template select<16, 1>(0)  = a_buf[0].template select<16, 1>(k_a_off);
        esimd::slm_block_store<uint16_t, 64>(base + a_slm_store_off, ak);
#pragma unroll
        for (int kp2 = 0; kp2 < 4; ++kp2) {
            esimd_simd<uint32_t, 16> blk;
            blk.template select<8, 1>(0) = col_pairs.template select<8, 8>(kp2 * 2 + 0);
            blk.template select<8, 1>(8) = col_pairs.template select<8, 8>(kp2 * 2 + 1);
            esimd::slm_block_store<uint32_t, 16>(base + b_tile_slm + kp2 * 64, blk);
        }
    };

    auto store_buf = [&](int buf,
                         esimd_simd<uint16_t, 32>* a_buf, int k_a_off,
                         esimd_simd<WElT, 64>* w_buf, int k_w_off,
                         bool use_hi) SYCL_ESIMD_FUNCTION {
        esimd_simd<uint32_t, 64> col_pairs;
        dequant_w_cols(w_buf, k_w_off, use_hi, col_pairs);
        store_slm_prepared(buf, a_buf, k_a_off, col_pairs);
    };

    esimd_simd<float, 64> acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;

    esimd_simd<bf16, 128> cur_b0, cur_b1, cur_b2, cur_b3, cur_a01, cur_a23;

    // Load b0..b3 BEFORE a01, a23 so cur_a23 is the tail SLM load for 0-Dummy 2x8 DPASW!
    auto load_slm_ops = [&](int r_buf) SYCL_ESIMD_FUNCTION {
        const int a_off = r_buf * kW816FStageBytes + a_read_off;
        const int b_off = r_buf * kW816FStageBytes + b_read_off_base;
        cur_b0  = esimd::slm_block_load<bf16, 128>(b_off + 0 * kBf16BOpBytes);
        cur_b1  = esimd::slm_block_load<bf16, 128>(b_off + 1 * kBf16BOpBytes);
        cur_b2  = esimd::slm_block_load<bf16, 128>(b_off + 2 * kBf16BOpBytes);
        cur_b3  = esimd::slm_block_load<bf16, 128>(b_off + 3 * kBf16BOpBytes);
        cur_a01 = esimd::slm_block_load<bf16, 128>(a_off);
        cur_a23 = esimd::slm_block_load<bf16, 128>(a_off + 256);
    };

    auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
        esimd_simd<bf16, 64> a0 = cur_a01.template select<64, 1>(0);
        esimd_simd<bf16, 64> a1 = cur_a01.template select<64, 1>(64);
        esimd_simd<bf16, 64> a2 = cur_a23.template select<64, 1>(0);
        esimd_simd<bf16, 64> a3 = cur_a23.template select<64, 1>(64);

        // Uninterrupted 0-Dummy 2x8 DPASW macros (anchored on cur_a23 tail SLM load)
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

    auto step_cab4 = [&](int next_r_buf, int w_buf,
                         esimd_simd<uint16_t, 32>* a_buf, int k_a_off,
                         esimd_simd<WElT, 64>* w_buf_reg, int k_w_off,
                         bool use_hi, auto&& do_loads) SYCL_ESIMD_FUNCTION {
        compute_ops();
        sbar_wait();
        slm_fence_group();
        sbar_signal();

        if constexpr (IsGs32) {
            if (w_buf == 2) commit_sz();
        }
        store_buf(w_buf, a_buf, k_a_off, w_buf_reg, k_w_off, use_hi);
        if constexpr (HasZp || (ScaleBf16 && IsGs32)) {
            load_slm_ops(next_r_buf);
            do_loads();
        } else {
            do_loads();
            load_slm_ops(next_r_buf);
        }
    };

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

    auto noop = []() SYCL_ESIMD_FUNCTION {};

    // Prologue (nk64 >= 1):
    if constexpr (IsGs32) load_sz_group(0);
    else load_sz_next(0);
    load_a0_lo();
    load_a0_hi();
    load_w0_01();
    load_w0_23();
    load_w0_45();
    load_w0_67();
    commit_sz();
    store_buf(0, a0, 0, w0, 0, false);
    load_a1_lo();
    load_a1_hi();
    if constexpr (IsGs32) load_sz_group(1);
    slm_fence_group();
    sbar_signal(); // signal SLM[0]
    store_buf(1, a0, 16, w0, 16, false);
    sbar_wait(); // SLM[0] visible
    slm_fence_group();
    sbar_signal(); // signal SLM[1]
    if constexpr (IsGs32) commit_sz();
    store_buf(2, a1, 0, w0, 32, true);
    load_slm_ops(0);

    if (nk64 == 1) {
        compute_ops();
        sbar_wait();
        slm_fence_group();
        sbar_signal(); // signal SLM[2]
        store_buf(3, a1, 16, w0, 48, true);
        load_slm_ops(1);
        drain_last3();
    } else {
        if constexpr (IsGs32) load_sz_group(2);
        else load_sz_next(1);
        load_w1_01();
        load_w1_23();
        load_w1_45();
        load_w1_67();
        load_a0_lo();
        load_a0_hi();

        // Finish kt=0 s=3 while issuing kt=1 a1 prefetch
        step_cab4(1, 3, a1, 16, w0, 48, true, [&]() SYCL_ESIMD_FUNCTION {
            commit_sz();
            load_a1_lo();
            load_a1_hi();
        });

        int kt = 1;
        for (; kt + 2 < nk64; kt += 2) {
            step_cab4(2, 0, a0,  0, w1,  0, false, [&]() SYCL_ESIMD_FUNCTION {
                load_w0_01(); load_w0_23();
                if constexpr (IsGs32) load_sz_group(kt * 2 + 1);
                else load_sz_next(kt + 1);
            });
            step_cab4(3, 1, a0, 16, w1, 16, false, [&]() SYCL_ESIMD_FUNCTION { load_w0_45(); load_w0_67(); load_a0_lo(); });
            step_cab4(0, 2, a1,  0, w1, 32, true,  [&]() SYCL_ESIMD_FUNCTION {
                load_a0_hi();
                if constexpr (IsGs32) load_sz_group((kt + 1) * 2);
            });
            step_cab4(1, 3, a1, 16, w1, 48, true,  [&]() SYCL_ESIMD_FUNCTION { commit_sz(); load_a1_lo(); load_a1_hi(); });

            step_cab4(2, 0, a0,  0, w0,  0, false, [&]() SYCL_ESIMD_FUNCTION {
                load_w1_01(); load_w1_23();
                if constexpr (IsGs32) load_sz_group((kt + 1) * 2 + 1);
                else load_sz_next(kt + 2);
            });
            step_cab4(3, 1, a0, 16, w0, 16, false, [&]() SYCL_ESIMD_FUNCTION { load_w1_45(); load_w1_67(); load_a0_lo(); });
            step_cab4(0, 2, a1,  0, w0, 32, true,  [&]() SYCL_ESIMD_FUNCTION {
                load_a0_hi();
                if constexpr (IsGs32) load_sz_group((kt + 2) * 2);
            });
            step_cab4(1, 3, a1, 16, w0, 48, true,  [&]() SYCL_ESIMD_FUNCTION { commit_sz(); load_a1_lo(); load_a1_hi(); });
        }

        if (nk64 - kt == 2) {
            step_cab4(2, 0, a0,  0, w1,  0, false, [&]() SYCL_ESIMD_FUNCTION {
                load_w0_01(); load_w0_23();
                if constexpr (IsGs32) load_sz_group(kt * 2 + 1);
                else load_sz_next(kt + 1);
            });
            step_cab4(3, 1, a0, 16, w1, 16, false, [&]() SYCL_ESIMD_FUNCTION { load_w0_45(); load_w0_67(); load_a0_lo(); });
            step_cab4(0, 2, a1,  0, w1, 32, true,  [&]() SYCL_ESIMD_FUNCTION {
                load_a0_hi();
                if constexpr (IsGs32) load_sz_group((kt + 1) * 2);
            });
            step_cab4(1, 3, a1, 16, w1, 48, true,  [&]() SYCL_ESIMD_FUNCTION { commit_sz(); load_a1_lo(); load_a1_hi(); });

            step_cab4(2, 0, a0,  0, w0,  0, false, [&]() SYCL_ESIMD_FUNCTION {
                if constexpr (IsGs32) load_sz_group((kt + 1) * 2 + 1);
            });
            step_cab4(3, 1, a0, 16, w0, 16, false, noop);
            step_cab4(0, 2, a1,  0, w0, 32, true,  noop);
            step_cab4(1, 3, a1, 16, w0, 48, true,  noop);
            drain_last3();
        } else {
            step_cab4(2, 0, a0,  0, w1,  0, false, [&]() SYCL_ESIMD_FUNCTION {
                if constexpr (IsGs32) load_sz_group(kt * 2 + 1);
            });
            step_cab4(3, 1, a0, 16, w1, 16, false, noop);
            step_cab4(0, 2, a1,  0, w1, 32, true,  noop);
            step_cab4(1, 3, a1, 16, w1, 48, true,  noop);
            drain_last3();
        }
    }

    const int row0 = m_base + tid_m * 32;
    const int col0 = n_base + tid_n * 32;
    constexpr esimd::properties props_st64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::write_back>,
        esimd::cache_hint_L2<esimd::cache_hint::write_back>};
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            esimd_simd<bf16, 32> out32;
            out32.template select<8, 1>(0)  = esimd::convert<bf16>(acc[h][0].template select<8, 1>(m * 8).read());
            out32.template select<8, 1>(8)  = esimd::convert<bf16>(acc[h][1].template select<8, 1>(m * 8).read());
            out32.template select<8, 1>(16) = esimd::convert<bf16>(acc[h][2].template select<8, 1>(m * 8).read());
            out32.template select<8, 1>(24) = esimd::convert<bf16>(acc[h][3].template select<8, 1>(m * 8).read());
            esimd::block_store<bf16, 32>(
                C + static_cast<size_t>(row0 + h * 8 + m) * N + col0, out32, props_st64);
        }
    }
}

template <bool IsU8, bool ScaleBf16, int GsShift, bool L2CachedW>
struct GemmW8A16FastNoZpKernel {
    const bf16* A;
    const void* W_q;
    const void* scales;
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
        gemm_w8a16_fast128x256_body<IsU8, false, ScaleBf16, GsShift, L2CachedW>(
            it, A, W_q, scales, nullptr, C, N, K, grid_n, swizzle);
    }
};

template <bool ScaleBf16, int GsShift, bool L2CachedW>
struct GemmW8A16FastZpU8Kernel {
    const bf16* A;
    const void* W_q;
    const void* scales;
    const uint8_t* zp;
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
        gemm_w8a16_fast128x256_body<true, true, ScaleBf16, GsShift, L2CachedW>(
            it, A, W_q, scales, zp, C, N, K, grid_n, swizzle);
    }
};

// Engine B (M%256==0, N%128==0, K%64==0): BM=256, BN=128, BK=64, 24 KB SLM -> 2 WGs/Xe-core.
// Halves per-thread weight dequantization & scale/zp loads (4 cols/thread instead of 8).
constexpr int kW816F256BM = 256;
constexpr int kW816F256BN = 128;
constexpr int kW816F256BNtiles = kW816F256BN / 8; // 16
constexpr int kW816F256ABufBytes = kW816F256BM * kBf16DpasK * 2;          // 8192
constexpr int kW816F256BBufBytes = kW816F256BNtiles * kBf16BOpBytes;      // 4096
constexpr int kW816F256StageBytes = kW816F256ABufBytes + kW816F256BBufBytes; // 12288
constexpr int kW816F256SlmBytes = 2 * kW816F256StageBytes;                // 24576

template <bool IsU8, bool HasZp, bool ScaleBf16, int GsShift, bool L2CachedW>
SYCL_ESIMD_FUNCTION inline void gemm_w8a16_fast256x128_body(
    sycl::nd_item<1> it,
    const bf16* A,
    const void* W_raw,
    const void* scales_raw,
    const uint8_t* zp_u8,
    bf16* C,
    int N,
    int K,
    int grid_n,
    int swizzle) {
    constexpr bool IsGs32 = (GsShift == 5);
    esimd::slm_init<kW816F256SlmBytes>();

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

    const int m_base = bm * kW816F256BM;
    const int n_base = bn * kW816F256BN;
    const int nk64 = K >> 6;
    const int num_groups = K >> GsShift;

    const int a_slm_lo_off = (tid_m * 2 + 0) * 512 + (tid & 3) * 128;
    const int a_slm_hi_off = (tid_m * 2 + 1) * 512 + (tid & 3) * 128;
    const int a_read_off = (tid_m * 2 + lane_half) * 512;
    const int b_read_off_base = kW816F256ABufBytes + (tid_n * 4) * kBf16BOpBytes;

    const int b_ntile = tid >> 1;
    const int b_half_n = tid & 1;
    const int n_col0 = n_base + tid * 4;
    const int b_tile_slm = kW816F256ABufBytes + b_ntile * kBf16BOpBytes + b_half_n * 16;

    const uint16_t* ap_base =
        reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(m_base + tid * 8) * K;
    esimd_simd<uint64_t, 8> ap_vec;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        ap_vec[r] = reinterpret_cast<uint64_t>(ap_base + static_cast<size_t>(r) * K);
    }

    using WElT = std::conditional_t<IsU8, uint8_t, int8_t>;
    const WElT* wp_base = static_cast<const WElT*>(W_raw) + static_cast<size_t>(n_col0) * K;
    esimd_simd<uint64_t, 4> wp_vec;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        wp_vec[c] = reinterpret_cast<uint64_t>(wp_base + static_cast<size_t>(c) * K);
    }

    constexpr esimd::properties props_a128{
        esimd::alignment<128>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w64_ca{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w64_uc{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_sz{
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<uint16_t, 64> a_reg[8];
    esimd_simd<WElT, 64> w_raw[4];

    const size_t sz_base_idx = static_cast<size_t>(n_col0) * num_groups;
    const float* sc_base_f32 = static_cast<const float*>(scales_raw) + sz_base_idx;
    const uint16_t* sc_base_u16 = static_cast<const uint16_t*>(scales_raw) + sz_base_idx;
    const uint8_t* zp_base_u8 = zp_u8 ? (zp_u8 + sz_base_idx) : nullptr;
    const uint32_t sc_elem_bytes = ScaleBf16 ? 2u : 4u;
    esimd_simd<uint32_t, 4> sc_col_offs;
    esimd_simd<uint32_t, 4> zp_col_offs;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        sc_col_offs[c] = static_cast<uint32_t>(c * num_groups) * sc_elem_bytes;
        if constexpr (IsU8 && HasZp) {
            zp_col_offs[c] = static_cast<uint32_t>(c * num_groups);
        }
    }

    esimd_simd<float, 4> sc_lo, sc_hi, neg_zs_lo, neg_zs_hi;
    esimd_simd<float, 4> next_sc_lo, next_sc_hi, next_zp_lo, next_zp_hi;
    next_zp_lo = 128.0f;
    next_zp_hi = 128.0f;

    auto gather_sc4 = [&](int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
        const uint32_t goff = static_cast<uint32_t>(g) * sc_elem_bytes;
        if constexpr (ScaleBf16) {
            esimd_simd<uint16_t, 4> su =
                esimd::gather<uint16_t, 4>(sc_base_u16, sc_col_offs + goff, props_sz);
            esimd_simd<bf16, 4> sb = su.template bit_cast_view<bf16>();
            return esimd::convert<float>(sb);
        } else {
            return esimd::gather<float, 4>(sc_base_f32, sc_col_offs + goff, props_sz);
        }
    };

    auto gather_zp4 = [&](int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
        esimd_simd<uint8_t, 4> zv =
            esimd::gather<uint8_t, 4>(zp_base_u8, zp_col_offs + static_cast<uint32_t>(g), props_sz);
        return esimd::convert<float>(zv);
    };

    auto load_sz_next = [&](int kt) SYCL_ESIMD_FUNCTION {
        const int g0 = IsGs32 ? (kt << 1) : ((kt << 6) >> GsShift);
        next_sc_lo = gather_sc4(g0);
        if constexpr (IsGs32) next_sc_hi = gather_sc4(g0 + 1);
        if constexpr (IsU8 && HasZp) {
            next_zp_lo = gather_zp4(g0);
            if constexpr (IsGs32) next_zp_hi = gather_zp4(g0 + 1);
        }
    };

    auto commit_sz = [&]() SYCL_ESIMD_FUNCTION {
        sc_lo = next_sc_lo;
        if constexpr (IsGs32) sc_hi = next_sc_hi;
        if constexpr (IsU8) {
            neg_zs_lo = -next_zp_lo * next_sc_lo;
            if constexpr (IsGs32) neg_zs_hi = -next_zp_hi * next_sc_hi;
        }
    };

    auto load_aw_next = [&]() SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint64_t aaddr = ap_vec[r];
            a_reg[r] = esimd::block_load<uint16_t, 64>(
                reinterpret_cast<const uint16_t*>(aaddr), props_a128);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint64_t waddr = wp_vec[c];
            if constexpr (L2CachedW) {
                w_raw[c] = esimd::block_load<WElT, 64>(
                    reinterpret_cast<const WElT*>(waddr), props_w64_ca);
            } else {
                w_raw[c] = esimd::block_load<WElT, 64>(
                    reinterpret_cast<const WElT*>(waddr), props_w64_uc);
            }
        }
        ap_vec += 128ULL;
        wp_vec += 64ULL;
    };

    auto store_half = [&](int buf, int k_off, bool use_hi) SYCL_ESIMD_FUNCTION {
        const int base = buf * kW816F256StageBytes;
        esimd_simd<uint16_t, 64> lo4, hi4;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            lo4.template select<16, 1>(r * 16) = a_reg[r].template select<16, 1>(k_off);
            hi4.template select<16, 1>(r * 16) = a_reg[r + 4].template select<16, 1>(k_off);
        }
        esimd::slm_block_store<uint16_t, 64>(base + a_slm_lo_off, lo4);
        esimd::slm_block_store<uint16_t, 64>(base + a_slm_hi_off, hi4);

        const esimd_simd<float, 4> sc_cur = (IsGs32 && use_hi) ? sc_hi : sc_lo;
        const esimd_simd<float, 4> nzs_cur = (IsGs32 && use_hi) ? neg_zs_hi : neg_zs_lo;

        esimd_simd<uint32_t, 8> col_pairs[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float s = sc_cur[c];
            esimd_simd<float, 16> fw =
                esimd::convert<float>(w_raw[c].template select<16, 1>(k_off).read());
            if constexpr (IsU8) {
                fw = fw * s + nzs_cur[c];
            } else {
                fw *= s;
            }
            esimd_simd<bf16, 16> bw = esimd::convert<bf16>(fw);
            col_pairs[c] = bw.template bit_cast_view<uint32_t>();
        }
#pragma unroll
        for (int kq = 0; kq < 8; ++kq) {
            esimd_simd<uint32_t, 4> four;
            four[0] = col_pairs[0][kq];
            four[1] = col_pairs[1][kq];
            four[2] = col_pairs[2][kq];
            four[3] = col_pairs[3][kq];
            esimd::slm_block_store<uint32_t, 4>(base + b_tile_slm + kq * 32, four);
        }
    };

    esimd_simd<float, 64> acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;

    auto compute_regs = [&](esimd_simd<bf16, 128>& a01, esimd_simd<bf16, 128>& a23,
                            esimd_simd<bf16, 128>& b0, esimd_simd<bf16, 128>& b1,
                            esimd_simd<bf16, 128>& b2, esimd_simd<bf16, 128>& b3,
                            auto&& between_macros) SYCL_ESIMD_FUNCTION {
        esimd_simd<bf16, 64> a0 = a01.template select<64, 1>(0);
        esimd_simd<bf16, 64> a1 = a01.template select<64, 1>(64);
        esimd_simd<bf16, 64> a2 = a23.template select<64, 1>(0);
        esimd_simd<bf16, 64> a3 = a23.template select<64, 1>(64);

        acc[3][0] = esimd::xmx::dpasw<8, 8, float>(acc[3][0], b0, a3);
        acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
        acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
        acc[2][1] = esimd::xmx::dpasw<8, 8, float>(acc[2][1], b1, a2);
        acc[3][1] = esimd::xmx::dpasw<8, 8, float>(acc[3][1], b1, a3);
        acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
        acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
        acc[2][0] = esimd::xmx::dpasw<8, 8, float>(acc[2][0], b0, a2);

        between_macros();

        acc[3][2] = esimd::xmx::dpasw<8, 8, float>(acc[3][2], b2, a3);
        acc[0][3] = esimd::xmx::dpasw<8, 8, float>(acc[0][3], b3, a0);
        acc[1][3] = esimd::xmx::dpasw<8, 8, float>(acc[1][3], b3, a1);
        acc[2][3] = esimd::xmx::dpasw<8, 8, float>(acc[2][3], b3, a2);
        acc[3][3] = esimd::xmx::dpasw<8, 8, float>(acc[3][3], b3, a3);
        acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], b2, a0);
        acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], b2, a1);
        acc[2][2] = esimd::xmx::dpasw<8, 8, float>(acc[2][2], b2, a2);
    };

    auto db_step = [&](int r_buf, int w_buf, int k_off, bool use_hi, auto&& do_load) SYCL_ESIMD_FUNCTION {
        const int a_off = r_buf * kW816F256StageBytes + a_read_off;
        const int b_off = r_buf * kW816F256StageBytes + b_read_off_base;
        esimd_simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(a_off);
        esimd_simd<bf16, 128> a23 = esimd::slm_block_load<bf16, 128>(a_off + 256);
        esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(b_off + 0 * kBf16BOpBytes);
        esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(b_off + 1 * kBf16BOpBytes);
        esimd_simd<bf16, 128> b2 = esimd::slm_block_load<bf16, 128>(b_off + 2 * kBf16BOpBytes);
        esimd_simd<bf16, 128> b3 = esimd::slm_block_load<bf16, 128>(b_off + 3 * kBf16BOpBytes);

        compute_regs(a01, a23, b0, b1, b2, b3, [&]() SYCL_ESIMD_FUNCTION {
            store_half(w_buf, k_off, use_hi);
            slm_fence_group();
            sbar_signal();
            do_load();
        });
        sbar_wait();
    };

    auto noop = []() SYCL_ESIMD_FUNCTION {};

    load_sz_next(0);
    load_aw_next();
    commit_sz();
    store_half(0, 0, false);
    slm_fence_group();
    sbar_signal();
    sbar_wait();

    for (int kt = 0; kt < nk64 - 1; ++kt) {
        db_step(0, 1, 16, false, noop);
        db_step(1, 0, 32, true,  [&]() SYCL_ESIMD_FUNCTION { load_sz_next(kt + 1); });
        db_step(0, 1, 48, true,  [&]() SYCL_ESIMD_FUNCTION { load_aw_next(); commit_sz(); });
        db_step(1, 0,  0, false, noop);
    }
    db_step(0, 1, 16, false, noop);
    db_step(1, 0, 32, true,  noop);
    db_step(0, 1, 48, true,  noop);
    {
        const int a_off = 1 * kW816F256StageBytes + a_read_off;
        const int b_off = 1 * kW816F256StageBytes + b_read_off_base;
        esimd_simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(a_off);
        esimd_simd<bf16, 128> a23 = esimd::slm_block_load<bf16, 128>(a_off + 256);
        esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(b_off + 0 * kBf16BOpBytes);
        esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(b_off + 1 * kBf16BOpBytes);
        esimd_simd<bf16, 128> b2 = esimd::slm_block_load<bf16, 128>(b_off + 2 * kBf16BOpBytes);
        esimd_simd<bf16, 128> b3 = esimd::slm_block_load<bf16, 128>(b_off + 3 * kBf16BOpBytes);
        compute_regs(a01, a23, b0, b1, b2, b3, noop);
    }

    const int row0 = m_base + tid_m * 32;
    const int col0 = n_base + tid_n * 32;
    constexpr esimd::properties props_st64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::write_back>,
        esimd::cache_hint_L2<esimd::cache_hint::write_back>};
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            esimd_simd<bf16, 32> out32;
            out32.template select<8, 1>(0)  = esimd::convert<bf16>(acc[h][0].template select<8, 1>(m * 8).read());
            out32.template select<8, 1>(8)  = esimd::convert<bf16>(acc[h][1].template select<8, 1>(m * 8).read());
            out32.template select<8, 1>(16) = esimd::convert<bf16>(acc[h][2].template select<8, 1>(m * 8).read());
            out32.template select<8, 1>(24) = esimd::convert<bf16>(acc[h][3].template select<8, 1>(m * 8).read());
            esimd::block_store<bf16, 32>(
                C + static_cast<size_t>(row0 + h * 8 + m) * N + col0, out32, props_st64);
        }
    }
}

template <bool IsU8, bool ScaleBf16, int GsShift, bool L2CachedW>
struct GemmW8A16Fast256NoZpKernel {
    const bf16* A;
    const void* W_q;
    const void* scales;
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
        gemm_w8a16_fast256x128_body<IsU8, false, ScaleBf16, GsShift, L2CachedW>(
            it, A, W_q, scales, nullptr, C, N, K, grid_n, swizzle);
    }
};

template <bool ScaleBf16, int GsShift, bool L2CachedW>
struct GemmW8A16Fast256ZpU8Kernel {
    const bf16* A;
    const void* W_q;
    const void* scales;
    const uint8_t* zp;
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
        gemm_w8a16_fast256x128_body<true, true, ScaleBf16, GsShift, L2CachedW>(
            it, A, W_q, scales, zp, C, N, K, grid_n, swizzle);
    }
};

// Engine C (Narrow-M high-occupancy W8A16, e.g. 128x4096 -> 64 WGs vs 16 WGs!):
// BM=64, BN=128, BK=64, WG=32 (4x8, TM=16, TN=16, acc[2][2]), 12 KB SLM -> 2 WGs/Xe-core.
constexpr int kW816F64BM = 64;
constexpr int kW816F64BN = 128;
constexpr int kW816F64BNtiles = kW816F64BN / 8;                            // 16
constexpr int kW816F64ABufBytes = kW816F64BM * kBf16DpasK * 2;             // 2048
constexpr int kW816F64BBufBytes = kW816F64BNtiles * kBf16BOpBytes;         // 4096
constexpr int kW816F64StageBytes = kW816F64ABufBytes + kW816F64BBufBytes;  // 6144
constexpr int kW816F64SlmBytes = 2 * kW816F64StageBytes;                   // 12288

template <bool IsU8, bool HasZp, bool ScaleBf16, int GsShift, bool L2CachedW>
SYCL_ESIMD_FUNCTION inline void gemm_w8a16_fast64x128_body(
    sycl::nd_item<1> it,
    const bf16* A,
    const void* W_raw,
    const void* scales_raw,
    const uint8_t* zp_u8,
    bf16* C,
    int N,
    int K,
    int grid_n) {
    constexpr bool IsGs32 = (GsShift == 5);
    esimd::slm_init<kW816F64SlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int bm = gid / grid_n;
    const int bn = gid % grid_n;

    const int tid_m = tid >> 3;    // 0..3 (16 rows/thread)
    const int tid_n = tid & 7;     // 0..7 (16 cols/thread = 2 N-tiles)
    const int lane_half = tid & 1; // 0..1

    const int m_base = bm * kW816F64BM;
    const int n_base = bn * kW816F64BN;
    const int nk64 = K >> 6;
    const int num_groups = K >> GsShift;

    const int a_read_off0 = tid_m * 512 + lane_half * 128;
    const int a_read_off1 = a_read_off0 + 256;
    const int b_read_off_base = kW816F64ABufBytes + (tid_n * 2) * kBf16BOpBytes;

    const int b_ntile = tid >> 1;
    const int b_half_n = tid & 1;
    const int n_col0 = n_base + tid * 4;
    const int b_tile_slm = kW816F64ABufBytes + b_ntile * kBf16BOpBytes + b_half_n * 16;

    const uint16_t* ap_base =
        reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(m_base + tid * 2) * K;
    const uint16_t* ap0 = ap_base;
    const uint16_t* ap1 = ap_base + K;

    using WElT = std::conditional_t<IsU8, uint8_t, int8_t>;
    const WElT* wp_base = static_cast<const WElT*>(W_raw) + static_cast<size_t>(n_col0) * K;
    esimd_simd<uint64_t, 4> wp_vec;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        wp_vec[c] = reinterpret_cast<uint64_t>(wp_base + static_cast<size_t>(c) * K);
    }

    constexpr esimd::properties props_a128{
        esimd::alignment<128>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w64_ca{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w64_uc{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_sz{
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<uint16_t, 64> a_reg0, a_reg1;
    esimd_simd<WElT, 64> w_raw[4];

    const size_t sz_base_idx = static_cast<size_t>(n_col0) * num_groups;
    const float* sc_base_f32 = static_cast<const float*>(scales_raw) + sz_base_idx;
    const uint16_t* sc_base_u16 = static_cast<const uint16_t*>(scales_raw) + sz_base_idx;
    const uint8_t* zp_base_u8 = zp_u8 ? (zp_u8 + sz_base_idx) : nullptr;
    const uint32_t sc_elem_bytes = ScaleBf16 ? 2u : 4u;
    esimd_simd<uint32_t, 4> sc_col_offs, zp_col_offs;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        sc_col_offs[c] = static_cast<uint32_t>(c * num_groups) * sc_elem_bytes;
        if constexpr (IsU8 && HasZp) {
            zp_col_offs[c] = static_cast<uint32_t>(c * num_groups);
        }
    }

    esimd_simd<float, 4> sc_lo, sc_hi, neg_zs_lo, neg_zs_hi;
    esimd_simd<float, 4> next_sc_lo, next_sc_hi, next_zp_lo(128.0f), next_zp_hi(128.0f);

    auto gather_sc4 = [&](int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
        const uint32_t goff = static_cast<uint32_t>(g) * sc_elem_bytes;
        if constexpr (ScaleBf16) {
            esimd_simd<uint16_t, 4> su =
                esimd::gather<uint16_t, 4>(sc_base_u16, sc_col_offs + goff, props_sz);
            esimd_simd<bf16, 4> sb = su.template bit_cast_view<bf16>();
            return esimd::convert<float>(sb);
        } else {
            return esimd::gather<float, 4>(sc_base_f32, sc_col_offs + goff, props_sz);
        }
    };
    auto gather_zp4 = [&](int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
        esimd_simd<uint8_t, 4> zv =
            esimd::gather<uint8_t, 4>(zp_base_u8, zp_col_offs + static_cast<uint32_t>(g), props_sz);
        return esimd::convert<float>(zv);
    };
    auto load_sz_next = [&](int kt) SYCL_ESIMD_FUNCTION {
        const int g0 = IsGs32 ? (kt << 1) : ((kt << 6) >> GsShift);
        next_sc_lo = gather_sc4(g0);
        if constexpr (IsGs32) next_sc_hi = gather_sc4(g0 + 1);
        if constexpr (IsU8 && HasZp) {
            next_zp_lo = gather_zp4(g0);
            if constexpr (IsGs32) next_zp_hi = gather_zp4(g0 + 1);
        }
    };
    auto commit_sz = [&]() SYCL_ESIMD_FUNCTION {
        sc_lo = next_sc_lo;
        if constexpr (IsGs32) sc_hi = next_sc_hi;
        if constexpr (IsU8) {
            neg_zs_lo = -next_zp_lo * next_sc_lo;
            if constexpr (IsGs32) neg_zs_hi = -next_zp_hi * next_sc_hi;
        }
    };
    auto load_aw_next = [&]() SYCL_ESIMD_FUNCTION {
        a_reg0 = esimd::block_load<uint16_t, 64>(ap0, props_a128); ap0 += 64;
        a_reg1 = esimd::block_load<uint16_t, 64>(ap1, props_a128); ap1 += 64;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint64_t waddr = wp_vec[c];
            if constexpr (L2CachedW) {
                w_raw[c] = esimd::block_load<WElT, 64>(reinterpret_cast<const WElT*>(waddr), props_w64_ca);
            } else {
                w_raw[c] = esimd::block_load<WElT, 64>(reinterpret_cast<const WElT*>(waddr), props_w64_uc);
            }
        }
        wp_vec += 64ULL;
    };

    auto store_half = [&](int buf, int k_off, bool use_hi) SYCL_ESIMD_FUNCTION {
        const int base = buf * kW816F64StageBytes;
        esimd_simd<uint16_t, 32> ak;
        ak.template select<16, 1>(16) = a_reg1.template select<16, 1>(k_off);
        ak.template select<16, 1>(0)  = a_reg0.template select<16, 1>(k_off);
        esimd::slm_block_store<uint16_t, 32>(base + tid * 64, ak);

        const esimd_simd<float, 4> sc_cur = (IsGs32 && use_hi) ? sc_hi : sc_lo;
        const esimd_simd<float, 4> nzs_cur = (IsGs32 && use_hi) ? neg_zs_hi : neg_zs_lo;

        esimd_simd<uint32_t, 8> col_pairs[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float s = sc_cur[c];
            esimd_simd<float, 16> fw =
                esimd::convert<float>(w_raw[c].template select<16, 1>(k_off).read());
            if constexpr (IsU8) fw = fw * s + nzs_cur[c];
            else fw *= s;
            esimd_simd<bf16, 16> bw = esimd::convert<bf16>(fw);
            col_pairs[c] = bw.template bit_cast_view<uint32_t>();
        }
#pragma unroll
        for (int kq = 0; kq < 8; ++kq) {
            esimd_simd<uint32_t, 4> four;
            four[0] = col_pairs[0][kq];
            four[1] = col_pairs[1][kq];
            four[2] = col_pairs[2][kq];
            four[3] = col_pairs[3][kq];
            esimd::slm_block_store<uint32_t, 4>(base + b_tile_slm + kq * 32, four);
        }
    };

    esimd_simd<float, 64> acc[2][2];
    acc[0][0] = 0.0f; acc[0][1] = 0.0f;
    acc[1][0] = 0.0f; acc[1][1] = 0.0f;

    auto db_step = [&](int r_buf, int w_buf, int k_off, bool use_hi, auto&& do_load) SYCL_ESIMD_FUNCTION {
        const int r_base = r_buf * kW816F64StageBytes;
        esimd_simd<bf16, 64> a0 = esimd::slm_block_load<bf16, 64>(r_base + a_read_off0);
        esimd_simd<bf16, 64> a1 = esimd::slm_block_load<bf16, 64>(r_base + a_read_off1);
        esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(r_base + b_read_off_base);
        esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(r_base + b_read_off_base + kBf16BOpBytes);

        acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
        acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
        store_half(w_buf, k_off, use_hi);
        slm_fence_group();
        sbar_signal();
        do_load();
        acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
        acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
        sbar_wait();
    };

    auto noop = []() SYCL_ESIMD_FUNCTION {};

    load_sz_next(0);
    load_aw_next();
    commit_sz();
    store_half(0, 0, false);
    slm_fence_group();
    sbar_signal();
    sbar_wait();

    for (int kt = 0; kt < nk64 - 1; ++kt) {
        db_step(0, 1, 16, false, noop);
        db_step(1, 0, 32, true,  [&]() SYCL_ESIMD_FUNCTION { load_sz_next(kt + 1); });
        db_step(0, 1, 48, true,  [&]() SYCL_ESIMD_FUNCTION { load_aw_next(); commit_sz(); });
        db_step(1, 0,  0, false, noop);
    }
    db_step(0, 1, 16, false, noop);
    db_step(1, 0, 32, true,  noop);
    db_step(0, 1, 48, true,  noop);
    {
        const int r_base = 1 * kW816F64StageBytes;
        esimd_simd<bf16, 64> a0 = esimd::slm_block_load<bf16, 64>(r_base + a_read_off0);
        esimd_simd<bf16, 64> a1 = esimd::slm_block_load<bf16, 64>(r_base + a_read_off1);
        esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(r_base + b_read_off_base);
        esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(r_base + b_read_off_base + kBf16BOpBytes);
        acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
        acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
        acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
        acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
    }

    const int row0 = m_base + tid_m * 16;
    const int col0 = n_base + tid_n * 16;
    constexpr esimd::properties props_st32{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::write_back>,
        esimd::cache_hint_L2<esimd::cache_hint::write_back>};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            esimd_simd<bf16, 16> out16;
            out16.template select<8, 1>(0) = esimd::convert<bf16>(acc[h][0].template select<8, 1>(m * 8).read());
            out16.template select<8, 1>(8) = esimd::convert<bf16>(acc[h][1].template select<8, 1>(m * 8).read());
            esimd::block_store<bf16, 16>(
                C + static_cast<size_t>(row0 + h * 8 + m) * N + col0, out16, props_st32);
        }
    }
}

template <bool IsU8, bool ScaleBf16, int GsShift, bool L2CachedW>
struct GemmW8A16Fast64NoZpKernel {
    const bf16* A;
    const void* W_q;
    const void* scales;
    bf16* C;
    int N;
    int K;
    int grid_n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        gemm_w8a16_fast64x128_body<IsU8, false, ScaleBf16, GsShift, L2CachedW>(
            it, A, W_q, scales, nullptr, C, N, K, grid_n);
    }
};

template <bool ScaleBf16, int GsShift, bool L2CachedW>
struct GemmW8A16Fast64ZpU8Kernel {
    const bf16* A;
    const void* W_q;
    const void* scales;
    const uint8_t* zp;
    bf16* C;
    int N;
    int K;
    int grid_n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        gemm_w8a16_fast64x128_body<true, true, ScaleBf16, GsShift, L2CachedW>(
            it, A, W_q, scales, zp, C, N, K, grid_n);
    }
};

// General Boundary-Guarded ESIMD XMX dpasw<8,8> W8A16 GEMM (BM=64, BN=64, BK=32, WG=32, SLM=16 KB)
constexpr int kQ8TBM = 64;
constexpr int kQ8TBN = 64;
constexpr int kQ8TBK = 32;
constexpr int kQ8TWG = 32;
constexpr int kQ8TBNtiles = kQ8TBN / 8;                // 8
constexpr int kQ8TAStepBytes = kQ8TBM * kBf16DpasK * 2; // 2048
constexpr int kQ8TABufBytes = 2 * kQ8TAStepBytes;      // 4096
constexpr int kQ8TBBufBytes = 2 * kQ8TBNtiles * kBf16BOpBytes; // 4096
constexpr int kQ8TStageBytes = kQ8TABufBytes + kQ8TBBufBytes;  // 8192
constexpr int kQ8TSlmBytes = 2 * kQ8TStageBytes;               // 16384

struct GemmW8A16GeneralEsimdKernel {
    const bf16* A;
    const uint8_t* W_q;
    const void* scales;
    const void* zp;
    void* C;
    const bf16* bias;
    int M;
    int N;
    int K;
    int group_size;
    int flags;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kQ8TSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int grid_n = (N + kQ8TBN - 1) / kQ8TBN;
        const int bm = gid / grid_n;
        const int bn = gid % grid_n;
        const int tid_m = tid >> 2;
        const int tid_n = tid & 3;

        const int m_base = bm * kQ8TBM;
        const int n_base = bn * kQ8TBN;
        const int nk = (K + kQ8TBK - 1) / kQ8TBK;
        const int num_groups = (K + group_size - 1) / group_size;

        const bool is_u8 = (flags & kQ8FlagU8) != 0;
        const bool scale_bf16 = (flags & kQ8FlagScaleBf16) != 0;
        const bool zp_u8 = (flags & kQ8FlagZpU8) != 0;
        const bool zp_i32 = (flags & kQ8FlagZpI32) != 0;
        const bool zp_f32 = (flags & kQ8FlagZpF32) != 0;
        const bool out_f32 = (flags & kQ8FlagOutF32) != 0;
        const bool has_bias = (flags & kQ8FlagHasBias) != 0;

        const bool a_aligned8 = ((K & 7) == 0);
        const bool w_aligned16 = ((K & 15) == 0);
        const int a_load_off = tid_m * 256 + (tid & 1) * 128;

        const int b_kstep = tid >> 4;
        const int col_grp = tid & 15;
        const int b_ntile = col_grp >> 1;
        const int b_half_n = col_grp & 1;

        const uint16_t* a_u16 = reinterpret_cast<const uint16_t*>(A);

        auto load_scale = [&](int nc, int g) SYCL_ESIMD_FUNCTION -> float {
            const size_t idx = static_cast<size_t>(nc) * num_groups + g;
            if (scale_bf16) return static_cast<float>(static_cast<const bf16*>(scales)[idx]);
            return static_cast<const float*>(scales)[idx];
        };
        auto load_zp = [&](int nc, int g) SYCL_ESIMD_FUNCTION -> float {
            if (!is_u8) return 0.0f;
            const size_t idx = static_cast<size_t>(nc) * num_groups + g;
            if (zp_u8) return static_cast<float>(static_cast<const uint8_t*>(zp)[idx]);
            if (zp_i32) return static_cast<float>(static_cast<const int32_t*>(zp)[idx]);
            if (zp_f32) return static_cast<const float*>(zp)[idx];
            return 128.0f;
        };

        esimd_simd<float, 64> acc0(0.0f);
        esimd_simd<float, 64> acc1(0.0f);

        for (int kt = 0; kt < nk; ++kt) {
            const int cur = kt & 1;
            const int a_base = cur * kQ8TStageBytes;
            const int b_base = a_base + kQ8TABufBytes;
            const int k0 = kt * kQ8TBK;
            const bool full_k = (k0 + kQ8TBK <= K);
            const int valid_k = full_k ? kQ8TBK : (K - k0);

            esimd_simd<uint16_t, 32> a_r0(0), a_r1(0);
            const int r0 = m_base + tid * 2;
            const int r1 = r0 + 1;
            if (full_k && a_aligned8) {
                if (r0 < M) a_r0 = esimd::block_load<uint16_t, 32>(a_u16 + static_cast<size_t>(r0) * K + k0);
                if (r1 < M) a_r1 = esimd::block_load<uint16_t, 32>(a_u16 + static_cast<size_t>(r1) * K + k0);
            } else {
                if (r0 < M) {
                    const uint16_t* ptr = a_u16 + static_cast<size_t>(r0) * K + k0;
                    for (int kk = 0; kk < valid_k; ++kk) a_r0[kk] = ptr[kk];
                }
                if (r1 < M) {
                    const uint16_t* ptr = a_u16 + static_cast<size_t>(r1) * K + k0;
                    for (int kk = 0; kk < valid_k; ++kk) a_r1[kk] = ptr[kk];
                }
            }
            esimd_simd<uint16_t, 32> ak0, ak1;
            ak0.template select<16, 1>(0) = a_r0.template select<16, 1>(0);
            ak0.template select<16, 1>(16) = a_r1.template select<16, 1>(0);
            ak1.template select<16, 1>(0) = a_r0.template select<16, 1>(16);
            ak1.template select<16, 1>(16) = a_r1.template select<16, 1>(16);
            esimd::slm_block_store<uint16_t, 32>(a_base + tid * 64, ak0);
            esimd::slm_block_store<uint16_t, 32>(a_base + kQ8TAStepBytes + tid * 64, ak1);

            const int k_sub = k0 + b_kstep * kBf16DpasK;
            esimd_simd<uint32_t, 8> col_pairs[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                col_pairs[c] = 0u;
                const int nc = n_base + col_grp * 4 + c;
                if (nc < N && k_sub < K) {
                    const int vk = (k_sub + 16 <= K) ? 16 : (K - k_sub);
                    const uint8_t* wptr = W_q + static_cast<size_t>(nc) * K + k_sub;
                    esimd_simd<uint8_t, 16> raw_u8(0);
                    if (vk == 16 && w_aligned16) raw_u8 = esimd::block_load<uint8_t, 16>(wptr);
                    else for (int kk = 0; kk < vk; ++kk) raw_u8[kk] = wptr[kk];

                    esimd_simd<float, 8> fe, fo;
                    if (is_u8) {
                        fe = esimd::convert<float>(raw_u8.template select<8, 2>(0).read());
                        fo = esimd::convert<float>(raw_u8.template select<8, 2>(1).read());
                    } else {
                        esimd_simd<int8_t, 16> raw_i8 = raw_u8.template bit_cast_view<int8_t>();
                        fe = esimd::convert<float>(raw_i8.template select<8, 2>(0).read());
                        fo = esimd::convert<float>(raw_i8.template select<8, 2>(1).read());
                    }

                    if (group_size >= 16 && (k_sub % group_size) == 0 && (group_size % 16) == 0) {
                        const int g = k_sub / group_size;
                        const float sc = load_scale(nc, g);
                        if (is_u8) {
                            const float z = load_zp(nc, g);
                            fe = (fe - z) * sc;
                            fo = (fo - z) * sc;
                        } else {
                            fe *= sc;
                            fo *= sc;
                        }
                    } else {
#pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            const int ke = k_sub + 2 * p;
                            const int ko = ke + 1;
                            if (ke < K) {
                                const int ge = ke / group_size;
                                fe[p] = (fe[p] - load_zp(nc, ge)) * load_scale(nc, ge);
                            } else fe[p] = 0.0f;
                            if (ko < K) {
                                const int go = ko / group_size;
                                fo[p] = (fo[p] - load_zp(nc, go)) * load_scale(nc, go);
                            } else fo[p] = 0.0f;
                        }
                    }
                    if (vk < 16) {
                        for (int p = 0; p < 8; ++p) {
                            if (2 * p >= vk) fe[p] = 0.0f;
                            if (2 * p + 1 >= vk) fo[p] = 0.0f;
                        }
                    }
                    esimd_simd<bf16, 8> be = esimd::convert<bf16>(fe);
                    esimd_simd<bf16, 8> bo = esimd::convert<bf16>(fo);
                    esimd_simd<uint16_t, 8> ue = be.template bit_cast_view<uint16_t>();
                    esimd_simd<uint16_t, 8> uo = bo.template bit_cast_view<uint16_t>();
                    col_pairs[c] = esimd::convert<uint32_t>(ue) | (esimd::convert<uint32_t>(uo) << 16);
                }
            }

            const int tile_slm = b_base + (b_kstep * kQ8TBNtiles + b_ntile) * kBf16BOpBytes + b_half_n * 16;
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                esimd_simd<uint32_t, 4> four;
                four[0] = col_pairs[0][kp];
                four[1] = col_pairs[1][kp];
                four[2] = col_pairs[2][kp];
                four[3] = col_pairs[3][kp];
                esimd::slm_block_store<uint32_t, 4>(tile_slm + kp * 32, four);
            }

            esimd::barrier();
#pragma unroll
            for (int kstep = 0; kstep < 2; ++kstep) {
                esimd_simd<bf16, 64> a_half =
                    esimd::slm_block_load<bf16, 64>(a_base + kstep * kQ8TAStepBytes + a_load_off);
                esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(
                    b_base + (kstep * kQ8TBNtiles + tid_n * 2 + 0) * kBf16BOpBytes);
                esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(
                    b_base + (kstep * kQ8TBNtiles + tid_n * 2 + 1) * kBf16BOpBytes);
                acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b0, a_half);
                acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b1, a_half);
            }
        }

        const int row0 = m_base + tid_m * 8;
        const int col0 = n_base + tid_n * 16;
        const bool full_c16_bf16 = (col0 + 16 <= N) && ((N & 7) == 0);
        const bool full_c16_f32 = (col0 + 16 <= N) && ((N & 3) == 0);

        esimd_simd<float, 16> bias_f(0.0f);
        if (has_bias) {
            if (full_c16_bf16) bias_f = esimd::convert<float>(esimd::block_load<bf16, 16>(bias + col0));
            else for (int c = 0; c < 16; ++c) if (col0 + c < N) bias_f[c] = static_cast<float>(bias[col0 + c]);
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = row0 + m;
            if (r < M) {
                esimd_simd<float, 16> row16;
                row16.template select<8, 1>(0) = acc0.template select<8, 1>(m * 8);
                row16.template select<8, 1>(8) = acc1.template select<8, 1>(m * 8);
                if (has_bias) row16 += bias_f;
                const size_t c_off = static_cast<size_t>(r) * N + col0;
                if (out_f32) {
                    float* cp = static_cast<float*>(C);
                    if (full_c16_f32) esimd::block_store<float, 16>(cp + c_off, row16);
                    else for (int c = 0; c < 16; ++c) if (col0 + c < N) cp[c_off + c] = row16[c];
                } else {
                    bf16* cp = static_cast<bf16*>(C);
                    esimd_simd<bf16, 16> out16 = esimd::convert<bf16>(row16);
                    if (full_c16_bf16) esimd::block_store<bf16, 16>(cp + c_off, out16);
                    else for (int c = 0; c < 16; ++c) if (col0 + c < N) cp[c_off + c] = out16[c];
                }
            }
        }
    }
};

// =========================================================================
// 4. W8A8 Dynamic Quantized GEMM (ESIMD XMX INT8 dpasw<8,8,int32_t>)
// =========================================================================
// Full-Throttle Engine A (M%256==0, N%128==0, K%64==0):
//   BM=256, BN=128, BK=64 (2xBK32 double-buffered 24 KB SLM -> 2 WGs/Xe-core + 96KB L1!),
//   WG=32 (8x4), TM=32, TN=32, acc[4][4] = 16 dpasw/BK32 = 32 dpasw/BK64, GRF=256 + split_barrier!
//   SLM per BK=32 half: A (8192 B) + B (4096 B) = 12288 B -> 2x = 24,576 B (24 KB)!
//   16 threads load cols 0..63, 16 threads load cols 64..127 -> 4 cols/thread x 64B load (4x64B = 4 loads!),
//   storing 2 half-stages cleanly with split-barrier hiding ALL sync & DRAM latency!

constexpr int kW88F256BM = 256;
constexpr int kW88F128BM = 128;
constexpr int kW88FBN = 128;
constexpr int kW88FBK = 64;
constexpr int kW88FWG = 32;
constexpr int kW88FBNtiles = kW88FBN / 8; // 16

constexpr int kW88FlagOutF32  = 1 << 0;
constexpr int kW88FlagBiasBf16 = 1 << 1;
constexpr int kW88FlagBiasF32  = 1 << 2;

template <bool OutF32, int BiasMode>
SYCL_ESIMD_FUNCTION inline void gemm_w8a8_fast256x128_body(
    sycl::nd_item<1> it,
    const int8_t* A_q,
    const float* a_scales,
    const int8_t* W_q,
    const float* w_scales,
    void* C_raw,
    const void* bias_raw,
    int N,
    int K,
    int grid_n,
    int swizzle) {
    constexpr int kABufBytes = kW88F256BM * kI8DpasK;          // 8192 (1 BK=32 half-stage)
    constexpr int kBBufBytes = kW88FBNtiles * kI8BOpBytes;     // 4096 (1 BK=32 half-stage)
    constexpr int kStageBytes = kABufBytes + kBBufBytes;       // 12288
    constexpr int kSlmBytes = 2 * kStageBytes;                 // 24576 (24 KB -> 2 WGs/Xe-core!)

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

    const int tid_m = tid >> 2;    // 0..7 (32 rows/thread)
    const int tid_n = tid & 3;     // 0..3 (32 cols/thread = 4 N-tiles)
    const int lane_half = tid & 1; // 0..1
    const int nk = K >> 6;         // BK = 64

    const int m_base = bm * kW88F256BM;
    const int n_base = bn * kW88FBN;

    const int a_slm_lo_off = ((tid >> 2) * 2 + 0) * 512 + (tid & 3) * 128;
    const int a_slm_hi_off = ((tid >> 2) * 2 + 1) * 512 + (tid & 3) * 128;
    const int a_read_off = (tid_m * 2 + lane_half) * 512;

    // 32 threads load 128 cols x 64 B -> 4 cols/thread x 64B (ONLY 4 x 64B UGM loads!)
    const int b_ntile = tid >> 1;  // 0..15
    const int b_half_n = tid & 1;  // 0..1 (cols 0..3 or 4..7)
    const int n_col0 = n_base + tid * 4;
    const int b_tile_slm = kABufBytes + b_ntile * kI8BOpBytes + b_half_n * 16;

    const int8_t* a_gbase = A_q + static_cast<size_t>(m_base + tid * 8) * K;
    const uint32_t* w_gbase =
        reinterpret_cast<const uint32_t*>(W_q + static_cast<size_t>(n_col0) * K);
    const size_t k_u32 = static_cast<size_t>(K >> 2);

    esimd_simd<uint64_t, 8> ap_vec;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        ap_vec[r] = reinterpret_cast<uint64_t>(a_gbase + static_cast<size_t>(r) * K);
    }
    esimd_simd<uint64_t, 4> wp_vec;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        wp_vec[c] = reinterpret_cast<uint64_t>(w_gbase + static_cast<size_t>(c) * k_u32);
    }

    constexpr esimd::properties props_a64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<int8_t, 64> a_reg[8];
    esimd_simd<uint32_t, 16> w_reg[4];

    auto stage_load = [&]() SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint64_t aaddr = ap_vec[r];
            a_reg[r] = esimd::block_load<int8_t, 64>(
                reinterpret_cast<const int8_t*>(aaddr), props_a64);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint64_t waddr = wp_vec[c];
            w_reg[c] = esimd::block_load<uint32_t, 16>(
                reinterpret_cast<const uint32_t*>(waddr), props_w64);
        }
        ap_vec += 64ULL;
        wp_vec += 64ULL;
    };

    auto store_half = [&](int buf, int ks) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
        const int k_off = ks * 32;
        esimd_simd<int8_t, 128> lo4, hi4;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            lo4.template select<32, 1>(r * 32) = a_reg[r].template select<32, 1>(k_off);
            hi4.template select<32, 1>(r * 32) = a_reg[r + 4].template select<32, 1>(k_off);
        }
        esimd::slm_block_store<int8_t, 128>(base + a_slm_lo_off, lo4);
        esimd::slm_block_store<int8_t, 128>(base + a_slm_hi_off, hi4);

#pragma unroll
        for (int kq = 0; kq < 8; ++kq) {
            esimd_simd<uint32_t, 4> four;
            four[0] = w_reg[0][ks * 8 + kq];
            four[1] = w_reg[1][ks * 8 + kq];
            four[2] = w_reg[2][ks * 8 + kq];
            four[3] = w_reg[3][ks * 8 + kq];
            esimd::slm_block_store<uint32_t, 4>(base + b_tile_slm + kq * 32, four);
        }
    };

    esimd_simd<int32_t, 64> acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0;

    auto compute_regs = [&](esimd_simd<int8_t, 256>& a01, esimd_simd<int8_t, 256>& a23,
                            esimd_simd<int8_t, 256>& b0, esimd_simd<int8_t, 256>& b1,
                            esimd_simd<int8_t, 256>& b2, esimd_simd<int8_t, 256>& b3,
                            auto&& between_macros) SYCL_ESIMD_FUNCTION {
        esimd_simd<int8_t, 128> a0 = a01.template select<128, 1>(0);
        esimd_simd<int8_t, 128> a1 = a01.template select<128, 1>(128);
        esimd_simd<int8_t, 128> a2 = a23.template select<128, 1>(0);
        esimd_simd<int8_t, 128> a3 = a23.template select<128, 1>(128);

        acc[3][0] = esimd::xmx::dpasw<8, 8, int32_t>(acc[3][0], b0, a3);
        acc[0][1] = esimd::xmx::dpasw<8, 8, int32_t>(acc[0][1], b1, a0);
        acc[1][1] = esimd::xmx::dpasw<8, 8, int32_t>(acc[1][1], b1, a1);
        acc[2][1] = esimd::xmx::dpasw<8, 8, int32_t>(acc[2][1], b1, a2);
        acc[3][1] = esimd::xmx::dpasw<8, 8, int32_t>(acc[3][1], b1, a3);
        acc[0][0] = esimd::xmx::dpasw<8, 8, int32_t>(acc[0][0], b0, a0);
        acc[1][0] = esimd::xmx::dpasw<8, 8, int32_t>(acc[1][0], b0, a1);
        acc[2][0] = esimd::xmx::dpasw<8, 8, int32_t>(acc[2][0], b0, a2);

        between_macros();

        acc[3][2] = esimd::xmx::dpasw<8, 8, int32_t>(acc[3][2], b2, a3);
        acc[0][3] = esimd::xmx::dpasw<8, 8, int32_t>(acc[0][3], b3, a0);
        acc[1][3] = esimd::xmx::dpasw<8, 8, int32_t>(acc[1][3], b3, a1);
        acc[2][3] = esimd::xmx::dpasw<8, 8, int32_t>(acc[2][3], b3, a2);
        acc[3][3] = esimd::xmx::dpasw<8, 8, int32_t>(acc[3][3], b3, a3);
        acc[0][2] = esimd::xmx::dpasw<8, 8, int32_t>(acc[0][2], b2, a0);
        acc[1][2] = esimd::xmx::dpasw<8, 8, int32_t>(acc[1][2], b2, a1);
        acc[2][2] = esimd::xmx::dpasw<8, 8, int32_t>(acc[2][2], b2, a2);
    };

    auto db_step = [&](int r_buf, int w_buf, int ks, auto&& do_load) SYCL_ESIMD_FUNCTION {
        const int base = r_buf * kStageBytes;
        const int b_base = base + kABufBytes;
        esimd_simd<int8_t, 256> a01 = esimd::slm_block_load<int8_t, 256>(base + a_read_off);
        esimd_simd<int8_t, 256> a23 = esimd::slm_block_load<int8_t, 256>(base + a_read_off + 256);
        esimd_simd<int8_t, 256> b0 = esimd::slm_block_load<int8_t, 256>(b_base + (tid_n * 4 + 0) * kI8BOpBytes);
        esimd_simd<int8_t, 256> b1 = esimd::slm_block_load<int8_t, 256>(b_base + (tid_n * 4 + 1) * kI8BOpBytes);
        esimd_simd<int8_t, 256> b2 = esimd::slm_block_load<int8_t, 256>(b_base + (tid_n * 4 + 2) * kI8BOpBytes);
        esimd_simd<int8_t, 256> b3 = esimd::slm_block_load<int8_t, 256>(b_base + (tid_n * 4 + 3) * kI8BOpBytes);

        compute_regs(a01, a23, b0, b1, b2, b3, [&]() SYCL_ESIMD_FUNCTION {
            store_half(w_buf, ks);
            slm_fence_group();
            sbar_signal();
            do_load();
        });
        sbar_wait();
    };

    auto noop = []() SYCL_ESIMD_FUNCTION {};

    stage_load();
    store_half(0, 0);
    slm_fence_group();
    sbar_signal();
    sbar_wait();

    for (int kt = 0; kt < nk - 1; ++kt) {
        db_step(0, 1, 1, stage_load);
        db_step(1, 0, 0, noop);
    }
    db_step(0, 1, 1, noop);
    {
        const int base = 1 * kStageBytes;
        const int b_base = base + kABufBytes;
        esimd_simd<int8_t, 256> a01 = esimd::slm_block_load<int8_t, 256>(base + a_read_off);
        esimd_simd<int8_t, 256> a23 = esimd::slm_block_load<int8_t, 256>(base + a_read_off + 256);
        esimd_simd<int8_t, 256> b0 = esimd::slm_block_load<int8_t, 256>(b_base + (tid_n * 4 + 0) * kI8BOpBytes);
        esimd_simd<int8_t, 256> b1 = esimd::slm_block_load<int8_t, 256>(b_base + (tid_n * 4 + 1) * kI8BOpBytes);
        esimd_simd<int8_t, 256> b2 = esimd::slm_block_load<int8_t, 256>(b_base + (tid_n * 4 + 2) * kI8BOpBytes);
        esimd_simd<int8_t, 256> b3 = esimd::slm_block_load<int8_t, 256>(b_base + (tid_n * 4 + 3) * kI8BOpBytes);
        compute_regs(a01, a23, b0, b1, b2, b3, noop);
    }

    // --- Single-Pass Fused Scale + Bias Epilogue ---
    const int row0 = m_base + tid_m * 32;
    const int col0 = n_base + tid_n * 32;
    esimd_simd<float, 32> as_vec = esimd::block_load<float, 32>(a_scales + row0);
    esimd_simd<float, 16> ws0 = esimd::block_load<float, 16>(w_scales + col0);
    esimd_simd<float, 16> ws1 = esimd::block_load<float, 16>(w_scales + col0 + 16);
    esimd_simd<float, 16> bi0(0.0f), bi1(0.0f);
    if constexpr (BiasMode == 1) {
        esimd_simd<bf16, 32> b32 = esimd::block_load<bf16, 32>(static_cast<const bf16*>(bias_raw) + col0);
        bi0 = esimd::convert<float>(b32.template select<16, 1>(0).read());
        bi1 = esimd::convert<float>(b32.template select<16, 1>(16).read());
    } else if constexpr (BiasMode == 2) {
        bi0 = esimd::block_load<float, 16>(static_cast<const float*>(bias_raw) + col0);
        bi1 = esimd::block_load<float, 16>(static_cast<const float*>(bias_raw) + col0 + 16);
    }

    constexpr esimd::properties props_st64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::write_back>,
        esimd::cache_hint_L2<esimd::cache_hint::write_back>};

#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float a_s = as_vec[h * 8 + m];
            esimd_simd<int32_t, 16> ir0, ir1;
            ir0.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
            ir0.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
            ir1.template select<8, 1>(0) = acc[h][2].template select<8, 1>(m * 8);
            ir1.template select<8, 1>(8) = acc[h][3].template select<8, 1>(m * 8);
            esimd_simd<float, 16> fr0 = esimd::convert<float>(ir0) * (ws0 * a_s);
            esimd_simd<float, 16> fr1 = esimd::convert<float>(ir1) * (ws1 * a_s);
            if constexpr (BiasMode != 0) {
                fr0 += bi0;
                fr1 += bi1;
            }
            const size_t c_off = static_cast<size_t>(row0 + h * 8 + m) * N + col0;
            if constexpr (OutF32) {
                esimd::block_store<float, 16>(static_cast<float*>(C_raw) + c_off, fr0, props_st64);
                esimd::block_store<float, 16>(static_cast<float*>(C_raw) + c_off + 16, fr1, props_st64);
            } else {
                esimd_simd<bf16, 32> out32;
                out32.template select<16, 1>(0) = esimd::convert<bf16>(fr0);
                out32.template select<16, 1>(16) = esimd::convert<bf16>(fr1);
                esimd::block_store<bf16, 32>(static_cast<bf16*>(C_raw) + c_off, out32, props_st64);
            }
        }
    }
}

template <bool OutF32, int BiasMode>
SYCL_ESIMD_FUNCTION inline void gemm_w8a8_fast128x128_body(
    sycl::nd_item<1> it,
    const int8_t* A_q,
    const float* a_scales,
    const int8_t* W_q,
    const float* w_scales,
    void* C_raw,
    const void* bias_raw,
    int N,
    int K,
    int grid_n,
    int swizzle) {
    constexpr int kAStepBytes = kW88F128BM * kI8DpasK;          // 4096
    constexpr int kABufBytes = 2 * kAStepBytes;                 // 8192
    constexpr int kBBufBytes = 2 * kW88FBNtiles * kI8BOpBytes;  // 8192
    constexpr int kStageBytes = kABufBytes + kBBufBytes;        // 16384
    constexpr int kSlmBytes = 2 * kStageBytes;                  // 32768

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

    const int tid_m = tid >> 3;
    const int tid_n = tid & 7;
    const int lane_half = tid & 1;
    const int nk = K >> 6;

    const int m_base = bm * kW88F128BM;
    const int n_base = bn * kW88FBN;
    const int b_kstep = tid >> 4;
    const int b_ntile = tid & 15;
    const int n_col0 = n_base + b_ntile * 8;
    const int b_tile_slm = (b_kstep * kW88FBNtiles + b_ntile) * kI8BOpBytes;
    const int a_read_base = tid_m * 1024 + lane_half * 128;

    const int8_t* ap_base = A_q + static_cast<size_t>(m_base + tid * 4) * K;
    const uint32_t* wp_base =
        reinterpret_cast<const uint32_t*>(W_q + static_cast<size_t>(n_col0) * K) + b_kstep * 8;
    const size_t k_u32 = static_cast<size_t>(K >> 2);
    esimd_simd<uint64_t, 4> ap_vec;
#pragma unroll
    for (int r = 0; r < 4; ++r) ap_vec[r] = reinterpret_cast<uint64_t>(ap_base + static_cast<size_t>(r) * K);
    esimd_simd<uint64_t, 8> wp_vec;
#pragma unroll
    for (int c = 0; c < 8; ++c) wp_vec[c] = reinterpret_cast<uint64_t>(wp_base + static_cast<size_t>(c) * k_u32);

    constexpr esimd::properties props_a64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w32{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<int8_t, 64> a0_reg[4], a1_reg[4];
    esimd_simd<uint32_t, 8> w0_reg[8], w1_reg[8];

    auto stage_load = [&](esimd_simd<int8_t, 64> (&areg)[4], esimd_simd<uint32_t, 8> (&wreg)[8]) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            areg[r] = esimd::block_load<int8_t, 64>(
                reinterpret_cast<const int8_t*>(static_cast<uint64_t>(ap_vec[r])), props_a64);
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            wreg[c] = esimd::block_load<uint32_t, 8>(
                reinterpret_cast<const uint32_t*>(static_cast<uint64_t>(wp_vec[c])), props_w32);
        }
        ap_vec += 64ULL;
        wp_vec += 64ULL;
    };

    auto stage_store = [&](int buf, esimd_simd<int8_t, 64> (&areg)[4], esimd_simd<uint32_t, 8> (&wreg)[8]) SYCL_ESIMD_FUNCTION {
        const int a_base = buf * kStageBytes;
        const int b_base = a_base + kABufBytes;
        esimd_simd<int8_t, 128> ak0, ak1;
#pragma unroll
        for (int r = 3; r >= 0; --r) {
            ak0.template select<32, 1>(r * 32) = areg[r].template select<32, 1>(0);
            ak1.template select<32, 1>(r * 32) = areg[r].template select<32, 1>(32);
        }
        esimd::slm_block_store<int8_t, 128>(a_base + tid * 128, ak0);
        esimd::slm_block_store<int8_t, 128>(a_base + kAStepBytes + tid * 128, ak1);
        mq_transpose_8x8_u32_to_slm(
            b_base + b_tile_slm,
            wreg[0], wreg[1], wreg[2], wreg[3], wreg[4], wreg[5], wreg[6], wreg[7]);
    };

    esimd_simd<int32_t, 64> acc[4][2];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        acc[h][0] = 0;
        acc[h][1] = 0;
    }

    auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
        const int a_base = cur * kStageBytes;
        const int b_base = a_base + kABufBytes;
#pragma unroll
        for (int kstep = 0; kstep < 2; ++kstep) {
            const int a_step = a_base + kstep * kAStepBytes + a_read_base;
            esimd_simd<int8_t, 128> a0 = esimd::slm_block_load<int8_t, 128>(a_step + 0 * 256);
            esimd_simd<int8_t, 128> a1 = esimd::slm_block_load<int8_t, 128>(a_step + 1 * 256);
            esimd_simd<int8_t, 128> a2 = esimd::slm_block_load<int8_t, 128>(a_step + 2 * 256);
            esimd_simd<int8_t, 128> a3 = esimd::slm_block_load<int8_t, 128>(a_step + 3 * 256);
            esimd_simd<int8_t, 256> b0 = esimd::slm_block_load<int8_t, 256>(
                b_base + (kstep * kW88FBNtiles + tid_n * 2 + 0) * kI8BOpBytes);
            esimd_simd<int8_t, 256> b1 = esimd::slm_block_load<int8_t, 256>(
                b_base + (kstep * kW88FBNtiles + tid_n * 2 + 1) * kI8BOpBytes);
            acc[3][0] = esimd::xmx::dpasw<8, 8, int32_t>(acc[3][0], b0, a3);
            acc[0][1] = esimd::xmx::dpasw<8, 8, int32_t>(acc[0][1], b1, a0);
            acc[1][1] = esimd::xmx::dpasw<8, 8, int32_t>(acc[1][1], b1, a1);
            acc[2][1] = esimd::xmx::dpasw<8, 8, int32_t>(acc[2][1], b1, a2);
            acc[3][1] = esimd::xmx::dpasw<8, 8, int32_t>(acc[3][1], b1, a3);
            acc[0][0] = esimd::xmx::dpasw<8, 8, int32_t>(acc[0][0], b0, a0);
            acc[1][0] = esimd::xmx::dpasw<8, 8, int32_t>(acc[1][0], b0, a1);
            acc[2][0] = esimd::xmx::dpasw<8, 8, int32_t>(acc[2][0], b0, a2);
        }
    };

    stage_load(a0_reg, w0_reg);
    stage_store(0, a0_reg, w0_reg);
    slm_fence_group();
    sbar_signal();
    if (nk > 1) stage_load(a1_reg, w1_reg);
    if (nk > 2) stage_load(a0_reg, w0_reg);
    sbar_wait();

    if (nk == 1) {
        compute_stage(0);
    } else {
        int kt = 0;
        for (; kt + 1 < nk - 2; kt += 2) {
            stage_store(1, a1_reg, w1_reg);
            compute_stage(0);
            slm_fence_group();
            sbar_signal();
            if (kt + 3 < nk) stage_load(a1_reg, w1_reg);
            sbar_wait();

            stage_store(0, a0_reg, w0_reg);
            compute_stage(1);
            slm_fence_group();
            sbar_signal();
            if (kt + 4 < nk) stage_load(a0_reg, w0_reg);
            sbar_wait();
        }
        if (kt < nk - 2) {
            stage_store(1, a1_reg, w1_reg);
            compute_stage(0);
            slm_fence_group();
            sbar_signal();
            sbar_wait();
            stage_store(0, a0_reg, w0_reg);
            compute_stage(1);
            slm_fence_group();
            sbar_signal();
            sbar_wait();
            compute_stage(0);
        } else {
            stage_store(1, a1_reg, w1_reg);
            compute_stage(0);
            slm_fence_group();
            sbar_signal();
            sbar_wait();
            compute_stage(1);
        }
    }

    const int row0 = m_base + tid_m * 32;
    const int col0 = n_base + tid_n * 16;
    esimd_simd<float, 32> as_vec = esimd::block_load<float, 32>(a_scales + row0);
    esimd_simd<float, 16> ws_vec = esimd::block_load<float, 16>(w_scales + col0);
    esimd_simd<float, 16> bias_vec(0.0f);
    if constexpr (BiasMode == 1) {
        bias_vec = esimd::convert<float>(
            esimd::block_load<bf16, 16>(static_cast<const bf16*>(bias_raw) + col0));
    } else if constexpr (BiasMode == 2) {
        bias_vec = esimd::block_load<float, 16>(static_cast<const float*>(bias_raw) + col0);
    }

#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float a_s = as_vec[h * 8 + m];
            esimd_simd<int32_t, 16> irow;
            irow.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
            irow.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
            esimd_simd<float, 16> frow = esimd::convert<float>(irow) * (ws_vec * a_s);
            if constexpr (BiasMode != 0) frow += bias_vec;
            const size_t c_off = static_cast<size_t>(row0 + h * 8 + m) * N + col0;
            if constexpr (OutF32) esimd::block_store<float, 16>(static_cast<float*>(C_raw) + c_off, frow);
            else esimd::block_store<bf16, 16>(static_cast<bf16*>(C_raw) + c_off, esimd::convert<bf16>(frow));
        }
    }
}

template <bool OutF32, int BiasMode>
SYCL_ESIMD_FUNCTION inline void gemm_w8a8_fast64x64_body(
    sycl::nd_item<1> it,
    const int8_t* A_q,
    const float* a_scales,
    const int8_t* W_q,
    const float* w_scales,
    void* C_raw,
    const void* bias_raw,
    int N,
    int K,
    int grid_n,
    int swizzle) {
    constexpr int kBM_ = 64;
    constexpr int kBN_ = 64;
    constexpr int kBNtiles = kBN_ / 8;                     // 8
    constexpr int kAStepBytes = kBM_ * kI8DpasK;           // 2048
    constexpr int kABufBytes = 2 * kAStepBytes;            // 4096
    constexpr int kBBufBytes = 2 * kBNtiles * kI8BOpBytes; // 4096
    constexpr int kStageBytes = kABufBytes + kBBufBytes;   // 8192
    constexpr int kSlmBytes = 2 * kStageBytes;             // 16384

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
    const int tid_m = tid >> 2;    // 0..7 (8 rows/thread)
    const int tid_n = tid & 3;     // 0..3 (16 cols/thread = 2 N-tiles)
    const int lane_half = tid & 1; // 0..1
    const int nk = K >> 6;         // K / 64

    const int m_base = bm * kBM_;
    const int n_base = bn * kBN_;
    const int a_load_off = tid_m * 256 + lane_half * 128;

    // 32 threads = 2 ksteps x 8 ntiles x 2 khalves (4 u32 = 16B per col)
    const int b_kstep = tid >> 4;        // 0..1
    const int b_ntile = (tid >> 1) & 7;  // 0..7
    const int b_khalf = tid & 1;         // 0..1 (kq=0..3 or 4..7)
    const int b_tile_slm = (b_kstep * kBNtiles + b_ntile) * kI8BOpBytes + b_khalf * 128;

    const int8_t* ap = A_q + static_cast<size_t>(m_base + tid * 2) * K;
    const size_t k_u32 = static_cast<size_t>(K >> 2);
    const uint32_t* wp_base =
        reinterpret_cast<const uint32_t*>(W_q + static_cast<size_t>(n_base + b_ntile * 8) * K) +
        b_kstep * 8 + b_khalf * 4;
    esimd_simd<uint64_t, 8> wp_vec;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        wp_vec[c] = reinterpret_cast<uint64_t>(wp_base + static_cast<size_t>(c) * k_u32);
    }

    constexpr esimd::properties props_a64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w16{
        esimd::alignment<16>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<int8_t, 64> a0_0, a0_1, a1_0, a1_1;
    esimd_simd<uint32_t, 4> w0_reg[8], w1_reg[8];

    auto stage_load = [&](esimd_simd<int8_t, 64>& ar0, esimd_simd<int8_t, 64>& ar1,
                          esimd_simd<uint32_t, 4> (&wreg)[8]) SYCL_ESIMD_FUNCTION {
        ar0 = esimd::block_load<int8_t, 64>(ap, props_a64);
        ar1 = esimd::block_load<int8_t, 64>(ap + K, props_a64);
        ap += 64;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            wreg[c] = esimd::block_load<uint32_t, 4>(
                reinterpret_cast<const uint32_t*>(static_cast<uint64_t>(wp_vec[c])), props_w16);
        }
        wp_vec += 64ULL;
    };

    auto stage_store = [&](int buf, esimd_simd<int8_t, 64>& ar0, esimd_simd<int8_t, 64>& ar1,
                           esimd_simd<uint32_t, 4> (&wreg)[8]) SYCL_ESIMD_FUNCTION {
        const int a_base = buf * kStageBytes;
        const int b_base = a_base + kABufBytes;
        esimd_simd<int8_t, 64> ak0, ak1;
        ak0.template select<32, 1>(32) = ar1.template select<32, 1>(0);
        ak0.template select<32, 1>(0)  = ar0.template select<32, 1>(0);
        ak1.template select<32, 1>(32) = ar1.template select<32, 1>(32);
        ak1.template select<32, 1>(0)  = ar0.template select<32, 1>(32);
        esimd::slm_block_store<int8_t, 64>(a_base + tid * 64, ak0);
        esimd::slm_block_store<int8_t, 64>(a_base + kAStepBytes + tid * 64, ak1);
        mq_transpose_8x4_u32_to_slm(
            b_base + b_tile_slm,
            wreg[0], wreg[1], wreg[2], wreg[3], wreg[4], wreg[5], wreg[6], wreg[7]);
    };

    esimd_simd<int32_t, 64> acc0(0), acc1(0);

    auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
        const int a_base = cur * kStageBytes;
        const int b_base = a_base + kABufBytes;
#pragma unroll
        for (int kstep = 0; kstep < 2; ++kstep) {
            esimd_simd<int8_t, 128> a_half =
                esimd::slm_block_load<int8_t, 128>(a_base + kstep * kAStepBytes + a_load_off);
            esimd_simd<int8_t, 256> b0 = esimd::slm_block_load<int8_t, 256>(
                b_base + (kstep * kBNtiles + tid_n * 2 + 0) * kI8BOpBytes);
            esimd_simd<int8_t, 256> b1 = esimd::slm_block_load<int8_t, 256>(
                b_base + (kstep * kBNtiles + tid_n * 2 + 1) * kI8BOpBytes);
            acc0 = esimd::xmx::dpasw<8, 8, int32_t>(acc0, b0, a_half);
            acc1 = esimd::xmx::dpasw<8, 8, int32_t>(acc1, b1, a_half);
        }
    };

    stage_load(a0_0, a0_1, w0_reg);
    stage_store(0, a0_0, a0_1, w0_reg);
    slm_fence_group();
    sbar_signal();
    if (nk > 1) stage_load(a1_0, a1_1, w1_reg);
    if (nk > 2) stage_load(a0_0, a0_1, w0_reg);
    sbar_wait();

    if (nk == 1) {
        compute_stage(0);
    } else {
        int kt = 0;
        for (; kt + 1 < nk - 2; kt += 2) {
            stage_store(1, a1_0, a1_1, w1_reg);
            compute_stage(0);
            slm_fence_group();
            sbar_signal();
            if (kt + 3 < nk) stage_load(a1_0, a1_1, w1_reg);
            sbar_wait();

            stage_store(0, a0_0, a0_1, w0_reg);
            compute_stage(1);
            slm_fence_group();
            sbar_signal();
            if (kt + 4 < nk) stage_load(a0_0, a0_1, w0_reg);
            sbar_wait();
        }
        if (kt < nk - 2) {
            stage_store(1, a1_0, a1_1, w1_reg);
            compute_stage(0);
            slm_fence_group();
            sbar_signal();
            sbar_wait();
            stage_store(0, a0_0, a0_1, w0_reg);
            compute_stage(1);
            slm_fence_group();
            sbar_signal();
            sbar_wait();
            compute_stage(0);
        } else {
            stage_store(1, a1_0, a1_1, w1_reg);
            compute_stage(0);
            slm_fence_group();
            sbar_signal();
            sbar_wait();
            compute_stage(1);
        }
    }

    const int row0 = m_base + tid_m * 8;
    const int col0 = n_base + tid_n * 16;
    esimd_simd<float, 8> as_vec = esimd::block_load<float, 8>(a_scales + row0);
    esimd_simd<float, 16> ws_vec = esimd::block_load<float, 16>(w_scales + col0);
    esimd_simd<float, 16> bias_vec(0.0f);
    if constexpr (BiasMode == 1) {
        bias_vec = esimd::convert<float>(
            esimd::block_load<bf16, 16>(static_cast<const bf16*>(bias_raw) + col0));
    } else if constexpr (BiasMode == 2) {
        bias_vec = esimd::block_load<float, 16>(static_cast<const float*>(bias_raw) + col0);
    }

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const float a_s = as_vec[m];
        esimd_simd<int32_t, 16> irow;
        irow.template select<8, 1>(0) = acc0.template select<8, 1>(m * 8);
        irow.template select<8, 1>(8) = acc1.template select<8, 1>(m * 8);
        esimd_simd<float, 16> frow = esimd::convert<float>(irow) * (ws_vec * a_s);
        if constexpr (BiasMode != 0) frow += bias_vec;
        const size_t c_off = static_cast<size_t>(row0 + m) * N + col0;
        if constexpr (OutF32) esimd::block_store<float, 16>(static_cast<float*>(C_raw) + c_off, frow);
        else esimd::block_store<bf16, 16>(static_cast<bf16*>(C_raw) + c_off, esimd::convert<bf16>(frow));
    }
}

template <int BM, bool OutF32>
struct GemmW8A8FastNoBiasKernel {
    const int8_t* A_q;
    const float* a_scales;
    const int8_t* W_q;
    const float* w_scales;
    void* C;
    int N;
    int K;
    int grid_n;
    int swizzle;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (BM == 256) {
            gemm_w8a8_fast256x128_body<OutF32, 0>(
                it, A_q, a_scales, W_q, w_scales, C, nullptr, N, K, grid_n, swizzle);
        } else if constexpr (BM == 128) {
            gemm_w8a8_fast128x128_body<OutF32, 0>(
                it, A_q, a_scales, W_q, w_scales, C, nullptr, N, K, grid_n, swizzle);
        } else {
            gemm_w8a8_fast64x64_body<OutF32, 0>(
                it, A_q, a_scales, W_q, w_scales, C, nullptr, N, K, grid_n, swizzle);
        }
    }
};

template <int BM, bool OutF32, int BiasMode>
struct GemmW8A8FastBiasKernel {
    const int8_t* A_q;
    const float* a_scales;
    const int8_t* W_q;
    const float* w_scales;
    void* C;
    const void* bias;
    int N;
    int K;
    int grid_n;
    int swizzle;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (BM == 256) {
            gemm_w8a8_fast256x128_body<OutF32, BiasMode>(
                it, A_q, a_scales, W_q, w_scales, C, bias, N, K, grid_n, swizzle);
        } else if constexpr (BM == 128) {
            gemm_w8a8_fast128x128_body<OutF32, BiasMode>(
                it, A_q, a_scales, W_q, w_scales, C, bias, N, K, grid_n, swizzle);
        } else {
            gemm_w8a8_fast64x64_body<OutF32, BiasMode>(
                it, A_q, a_scales, W_q, w_scales, C, bias, N, K, grid_n, swizzle);
        }
    }
};

// General Boundary-Guarded ESIMD XMX INT8 dpasw<8,8,int32_t> W8A8 GEMM (BM=64, BN=64, BK=64, WG=32, SLM=16 KB)
constexpr int kW88TBM = 64;
constexpr int kW88TBN = 64;
constexpr int kW88TBK = 64;
constexpr int kW88TWG = 32;
constexpr int kW88TBNtiles = kW88TBN / 8;                // 8
constexpr int kW88TAStepBytes = kW88TBM * kI8DpasK;      // 2048
constexpr int kW88TABufBytes = 2 * kW88TAStepBytes;      // 4096
constexpr int kW88TBBufBytes = 2 * kW88TBNtiles * kI8BOpBytes; // 4096
constexpr int kW88TStageBytes = kW88TABufBytes + kW88TBBufBytes; // 8192
constexpr int kW88TSlmBytes = 2 * kW88TStageBytes;               // 16384

struct GemmW8A8GeneralEsimdKernel {
    const int8_t* A_q;
    const float* a_scales;
    const int8_t* W_q;
    const float* w_scales;
    void* C;
    const void* bias;
    int M;
    int N;
    int K;
    int flags;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kW88TSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int grid_n = (N + kW88TBN - 1) / kW88TBN;
        const int bm = gid / grid_n;
        const int bn = gid % grid_n;
        const int tid_m = tid >> 2;
        const int tid_n = tid & 3;

        const int m_base = bm * kW88TBM;
        const int n_base = bn * kW88TBN;
        const int nk = (K + kW88TBK - 1) / kW88TBK;

        const bool a_aligned16 = ((K & 15) == 0);
        const int a_load_off = tid_m * 256 + (tid & 1) * 128;

        const int b_kstep = tid >> 4;
        const int col_grp = tid & 15;
        const int b_ntile = col_grp >> 1;
        const int b_half_n = col_grp & 1;

        esimd_simd<int32_t, 64> acc0(0);
        esimd_simd<int32_t, 64> acc1(0);

        for (int kt = 0; kt < nk; ++kt) {
            const int cur = kt & 1;
            const int a_base = cur * kW88TStageBytes;
            const int b_base = a_base + kW88TABufBytes;
            const int k0 = kt * kW88TBK;
            const bool full_k = (k0 + kW88TBK <= K);
            const int valid_k = full_k ? kW88TBK : (K - k0);

            esimd_simd<int8_t, 64> a_r0(0), a_r1(0);
            const int r0 = m_base + tid * 2;
            const int r1 = r0 + 1;
            if (full_k && a_aligned16) {
                if (r0 < M) a_r0 = esimd::block_load<int8_t, 64>(A_q + static_cast<size_t>(r0) * K + k0);
                if (r1 < M) a_r1 = esimd::block_load<int8_t, 64>(A_q + static_cast<size_t>(r1) * K + k0);
            } else {
                if (r0 < M) {
                    const int8_t* ptr = A_q + static_cast<size_t>(r0) * K + k0;
                    for (int kk = 0; kk < valid_k; ++kk) a_r0[kk] = ptr[kk];
                }
                if (r1 < M) {
                    const int8_t* ptr = A_q + static_cast<size_t>(r1) * K + k0;
                    for (int kk = 0; kk < valid_k; ++kk) a_r1[kk] = ptr[kk];
                }
            }
            esimd_simd<int8_t, 64> ak0, ak1;
            ak0.template select<32, 1>(0) = a_r0.template select<32, 1>(0);
            ak0.template select<32, 1>(32) = a_r1.template select<32, 1>(0);
            ak1.template select<32, 1>(0) = a_r0.template select<32, 1>(32);
            ak1.template select<32, 1>(32) = a_r1.template select<32, 1>(32);
            esimd::slm_block_store<int8_t, 64>(a_base + tid * 64, ak0);
            esimd::slm_block_store<int8_t, 64>(a_base + kW88TAStepBytes + tid * 64, ak1);

            const int k_sub = k0 + b_kstep * kI8DpasK;
            esimd_simd<uint32_t, 8> w_cols[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                w_cols[c] = 0u;
                const int nc = n_base + col_grp * 4 + c;
                if (nc < N && k_sub < K) {
                    const int vk = (k_sub + 32 <= K) ? 32 : (K - k_sub);
                    const int8_t* ptr = W_q + static_cast<size_t>(nc) * K + k_sub;
                    esimd_simd<int8_t, 32> raw(0);
                    if (vk == 32 && a_aligned16) raw = esimd::block_load<int8_t, 32>(ptr);
                    else for (int kk = 0; kk < vk; ++kk) raw[kk] = ptr[kk];
                    w_cols[c] = raw.template bit_cast_view<uint32_t>();
                }
            }

            const int tile_slm = b_base + (b_kstep * kW88TBNtiles + b_ntile) * kI8BOpBytes + b_half_n * 16;
#pragma unroll
            for (int kq = 0; kq < 8; ++kq) {
                esimd_simd<uint32_t, 4> four;
                four[0] = w_cols[0][kq];
                four[1] = w_cols[1][kq];
                four[2] = w_cols[2][kq];
                four[3] = w_cols[3][kq];
                esimd::slm_block_store<uint32_t, 4>(tile_slm + kq * 32, four);
            }

            esimd::barrier();
#pragma unroll
            for (int kstep = 0; kstep < 2; ++kstep) {
                esimd_simd<int8_t, 128> a_half =
                    esimd::slm_block_load<int8_t, 128>(a_base + kstep * kW88TAStepBytes + a_load_off);
                esimd_simd<int8_t, 256> b0 = esimd::slm_block_load<int8_t, 256>(
                    b_base + (kstep * kW88TBNtiles + tid_n * 2 + 0) * kI8BOpBytes);
                esimd_simd<int8_t, 256> b1 = esimd::slm_block_load<int8_t, 256>(
                    b_base + (kstep * kW88TBNtiles + tid_n * 2 + 1) * kI8BOpBytes);
                acc0 = esimd::xmx::dpasw<8, 8, int32_t>(acc0, b0, a_half);
                acc1 = esimd::xmx::dpasw<8, 8, int32_t>(acc1, b1, a_half);
            }
        }

        const bool out_f32 = (flags & kW88FlagOutF32) != 0;
        const bool bias_bf16 = (flags & kW88FlagBiasBf16) != 0;
        const bool bias_f32 = (flags & kW88FlagBiasF32) != 0;
        const int row0 = m_base + tid_m * 8;
        const int col0 = n_base + tid_n * 16;
        const bool full_c16_bf16 = (col0 + 16 <= N) && ((N & 7) == 0);
        const bool full_c16_f32 = (col0 + 16 <= N) && ((N & 3) == 0);

        esimd_simd<float, 16> ws_vec(0.0f);
        esimd_simd<float, 16> bias_vec(0.0f);
        if (full_c16_f32) ws_vec = esimd::block_load<float, 16>(w_scales + col0);
        else for (int c = 0; c < 16; ++c) if (col0 + c < N) ws_vec[c] = w_scales[col0 + c];
        if (bias_bf16) {
            if (full_c16_bf16) bias_vec = esimd::convert<float>(esimd::block_load<bf16, 16>(static_cast<const bf16*>(bias) + col0));
            else for (int c = 0; c < 16; ++c) if (col0 + c < N) bias_vec[c] = static_cast<float>(static_cast<const bf16*>(bias)[col0 + c]);
        } else if (bias_f32) {
            if (full_c16_f32) bias_vec = esimd::block_load<float, 16>(static_cast<const float*>(bias) + col0);
            else for (int c = 0; c < 16; ++c) if (col0 + c < N) bias_vec[c] = static_cast<const float*>(bias)[col0 + c];
        }

#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = row0 + m;
            if (r < M) {
                const float a_s = a_scales[r];
                esimd_simd<int32_t, 16> irow;
                irow.template select<8, 1>(0) = acc0.template select<8, 1>(m * 8);
                irow.template select<8, 1>(8) = acc1.template select<8, 1>(m * 8);
                esimd_simd<float, 16> frow = esimd::convert<float>(irow) * (ws_vec * a_s);
                if (bias_bf16 || bias_f32) frow += bias_vec;
                const size_t c_off = static_cast<size_t>(r) * N + col0;
                if (out_f32) {
                    float* cp = static_cast<float*>(C);
                    if (full_c16_f32) esimd::block_store<float, 16>(cp + c_off, frow);
                    else for (int c = 0; c < 16; ++c) if (col0 + c < N) cp[c_off + c] = frow[c];
                } else {
                    bf16* cp = static_cast<bf16*>(C);
                    esimd_simd<bf16, 16> out16 = esimd::convert<bf16>(frow);
                    if (full_c16_bf16) esimd::block_store<bf16, 16>(cp + c_off, out16);
                    else for (int c = 0; c < 16; ++c) if (col0 + c < N) cp[c_off + c] = out16[c];
                }
            }
        }
    }
};

// =========================================================================
// Validation Helpers
// =========================================================================

void validate_grouped_gemm(const TensorView& A, const TensorView& W,
                           const TensorView& offsets, const TensorView& C,
                           bool trans_b, const TensorView* bias,
                           int& num_experts, int& total_tokens, int& N, int& K) {
    if (!A.valid() || !W.valid() || !offsets.valid() || !C.valid() ||
        A.ndim != 2 || W.ndim != 3 || offsets.ndim != 1 || C.ndim != 2) {
        throw AurexException("grouped_gemm_bf16 requires 2D A/C, 3D W, and 1D offsets");
    }
    if (A.dtype != DType::BF16 || W.dtype != DType::BF16 || offsets.dtype != DType::I32 ||
        (C.dtype != DType::BF16 && C.dtype != DType::F32)) {
        throw AurexException("grouped_gemm_bf16 requires BF16 A/W, I32 offsets, BF16/F32 C");
    }
    total_tokens = static_cast<int>(A.shape[0]);
    K = static_cast<int>(A.shape[1]);
    num_experts = static_cast<int>(W.shape[0]);
    N = trans_b ? static_cast<int>(W.shape[1]) : static_cast<int>(W.shape[2]);
    const int w_k = trans_b ? static_cast<int>(W.shape[2]) : static_cast<int>(W.shape[1]);
    if (total_tokens < 0 || num_experts < 0 || N <= 0 || K <= 0 ||
        w_k != K || offsets.shape[0] != num_experts + 1 || C.shape[0] != total_tokens || C.shape[1] != N) {
        throw AurexException("grouped_gemm_bf16 dimension mismatch");
    }
    if (bias && bias->valid()) {
        if (bias->dtype != DType::BF16 || bias->numel() < static_cast<int64_t>(num_experts) * N) {
            throw AurexException("grouped_gemm_bf16 bias must be BF16 [num_experts, N]");
        }
    }
}

void validate_w8a16_common(const TensorView& W_q, const TensorView& scales,
                           int group_size, const TensorView* zero_points,
                           const TensorView* bias, int& N, int& K) {
    if (!W_q.valid() || !scales.valid() || W_q.ndim != 2 || scales.ndim != 2) {
        throw AurexException("W8A16 requires valid 2D W_q[N,K] and scales[N,num_groups]");
    }
    if (W_q.dtype != DType::I8 && W_q.dtype != DType::U8) {
        throw AurexException("W8A16 requires I8 or U8 W_q");
    }
    if (scales.dtype != DType::F32 && scales.dtype != DType::BF16) {
        throw AurexException("W8A16 requires F32 or BF16 scales");
    }
    if (group_size <= 0) {
        throw AurexException("W8A16 requires group_size > 0");
    }
    N = static_cast<int>(W_q.shape[0]);
    K = static_cast<int>(W_q.shape[1]);
    if (N <= 0 || K <= 0) {
        throw AurexException("W8A16 requires positive N and K");
    }
    const int num_groups = (K + group_size - 1) / group_size;
    if (scales.shape[0] != N || scales.shape[1] != num_groups) {
        throw AurexException("W8A16 scales shape must be [N, ceil(K / group_size)]");
    }
    if (zero_points && zero_points->valid() && W_q.dtype == DType::U8) {
        if (zero_points->ndim != 2 || zero_points->shape[0] != N || zero_points->shape[1] != num_groups) {
            throw AurexException("W8A16 zero_points shape must match scales");
        }
    }
    if (bias && bias->valid()) {
        if (bias->dtype != DType::BF16 || bias->numel() < N) {
            throw AurexException("W8A16 bias must be BF16[N]");
        }
    }
}

void validate_w8a8(const TensorView& A_q, const TensorView& a_scales,
                   const TensorView& W_q, const TensorView& w_scales,
                   const TensorView& C, const TensorView* bias,
                   int& M, int& N, int& K) {
    if (!A_q.valid() || !a_scales.valid() || !W_q.valid() || !w_scales.valid() || !C.valid() ||
        A_q.ndim != 2 || W_q.ndim != 2 || C.ndim != 2) {
        throw AurexException("gemm_w8a8_bf16 requires valid 2D A_q/W_q/C and 1D scales");
    }
    if (A_q.dtype != DType::I8 || W_q.dtype != DType::I8 ||
        a_scales.dtype != DType::F32 || w_scales.dtype != DType::F32 ||
        (C.dtype != DType::BF16 && C.dtype != DType::F32)) {
        throw AurexException("gemm_w8a8_bf16 requires I8 A_q/W_q, F32 scales, BF16/F32 C");
    }
    M = static_cast<int>(A_q.shape[0]);
    K = static_cast<int>(A_q.shape[1]);
    N = static_cast<int>(W_q.shape[0]);
    if (M <= 0 || N <= 0 || K <= 0 || W_q.shape[1] != K || a_scales.numel() < M || w_scales.numel() < N ||
        C.shape[0] != M || C.shape[1] != N) {
        throw AurexException("gemm_w8a8_bf16 dimension mismatch");
    }
    if (bias && bias->valid()) {
        if ((bias->dtype != DType::BF16 && bias->dtype != DType::F32) || bias->numel() < N) {
            throw AurexException("gemm_w8a8_bf16 bias must be BF16[N] or F32[N]");
        }
    }
}

inline void validate_w8a16_gemv_io(const TensorView& x, const TensorView& y,
                                   int N, int K, const char* op_name, int& rows_out) {
    if (!x.valid() || !y.valid() || x.dtype != DType::BF16 ||
        (y.dtype != DType::BF16 && y.dtype != DType::F32)) {
        throw AurexException(std::string(op_name) + " requires valid BF16 x and BF16/F32 y");
    }
    if ((x.ndim != 1 && x.ndim != 2) || (y.ndim != 1 && y.ndim != 2)) {
        throw AurexException(std::string(op_name) + " requires 1D or 2D x and y");
    }
    const int rows = (x.ndim == 1) ? 1 : static_cast<int>(x.shape[0]);
    const int x_k = (x.ndim == 1) ? static_cast<int>(x.shape[0]) : static_cast<int>(x.shape[1]);
    const int y_rows = (y.ndim == 1) ? 1 : static_cast<int>(y.shape[0]);
    const int y_n = (y.ndim == 1) ? static_cast<int>(y.shape[0]) : static_cast<int>(y.shape[1]);
    if (rows <= 0 || x_k != K || y_rows != rows || y_n != N) {
        throw AurexException(std::string(op_name) + " x/y dimension mismatch");
    }
    rows_out = rows;
}

inline void validate_w8a16_gemm_io(const TensorView& A, const TensorView& C,
                                   int N, int K, const char* op_name, int& M_out) {
    if (!A.valid() || !C.valid() || A.ndim != 2 || C.ndim != 2 || A.dtype != DType::BF16 ||
        (C.dtype != DType::BF16 && C.dtype != DType::F32)) {
        throw AurexException(std::string(op_name) + " requires 2D BF16 A and BF16/F32 C");
    }
    const int M = static_cast<int>(A.shape[0]);
    if (M <= 0 || A.shape[1] != K || C.shape[0] != M || C.shape[1] != N) {
        throw AurexException(std::string(op_name) + " dimension mismatch");
    }
    M_out = M;
}

// =========================================================================
// L0 Dispatch Template Helpers
// =========================================================================

template <bool LargeTile, bool TransB, bool OutF32>
std::string append_grouped_gemm_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& A, const TensorView& W,
                                     const TensorView& offsets, const TensorView& C,
                                     const TensorView* bias,
                                     int num_experts, int total_tokens, int N, int K) {
    const bf16* ap = A.ptr<bf16>();
    const bf16* wp = W.ptr<bf16>();
    const int32_t* op = offsets.ptr<int32_t>();
    void* cp = C.data;
    constexpr int kBM_ = LargeTile ? kGgLBM : kGgSBM;
    constexpr int kBN_ = LargeTile ? kGgLBN : kGgSBN;
    const int grid_n = (N + kBN_ - 1) / kBN_;
    const int max_m_tiles = (total_tokens / kBM_) + num_experts;
    const uint32_t wgs = static_cast<uint32_t>(max_m_tiles * grid_n);
    const std::string tag = std::string(LargeTile ? "grouped_gemm_128x256_" : "grouped_gemm_64x128_") +
                            (TransB ? "nt" : "nn") + (OutF32 ? "_f32" : "_bf16") +
                            ((bias && bias->valid()) ? "_bias" : "");
    ze_kernel_handle_t zk = nullptr;
    if (bias && bias->valid()) {
        const bf16* bp = bias->ptr<bf16>();
        zk = ctx.kernel_registry()
                 .get_or_load<GroupedGemmBf16BiasKernel<LargeTile, TransB, OutF32>>(ctx, tag, 9)
                 .ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "gg arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "gg arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "gg arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(cp), &cp), "gg arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(bp), &bp), "gg arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_experts), &num_experts), "gg arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(total_tokens), &total_tokens), "gg arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(N), &N), "gg arg7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(K), &K), "gg arg8");
    } else {
        zk = ctx.kernel_registry()
                 .get_or_load<GroupedGemmBf16NoBiasKernel<LargeTile, TransB, OutF32>>(ctx, tag, 8)
                 .ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "gg arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "gg arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "gg arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(cp), &cp), "gg arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_experts), &num_experts), "gg arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(total_tokens), &total_tokens), "gg arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(N), &N), "gg arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "gg arg7");
    }
    ze_check(zeKernelSetGroupSize(zk, kGgWG, 1, 1), "setGroupSize(gg)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(gg)");
    return tag;
}

template <bool IsU8, bool ScaleBf16, int StaticRows>
std::string append_gemv_w8a16_fast_nozp(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& W_q, const TensorView& scales,
                                        const TensorView& x, const TensorView& y,
                                        int N, int K, int group_size) {
    const void* wp = W_q.data;
    const void* sp = scales.data;
    const bf16* xp = x.ptr<bf16>();
    bf16* yp = y.ptr<bf16>();
    const std::string key = std::string("gemv_w8a16_") + (IsU8 ? "u8def_" : "i8_") +
                            (ScaleBf16 ? "sbf16_" : "sf32_") + "r" + std::to_string(StaticRows);
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<GemvW8A16FastNoZpKernel<IsU8, ScaleBf16, StaticRows>>(ctx, key, 7)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(wp), &wp), "gq8v arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(sp), &sp), "gq8v arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(xp), &xp), "gq8v arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(yp), &yp), "gq8v arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "gq8v arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "gq8v arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(group_size), &group_size), "gq8v arg6");
    const uint32_t wgs = static_cast<uint32_t>((N + kGemvQ8FastWG - 1) / kGemvQ8FastWG);
    ze_check(zeKernelSetGroupSize(zk, kGemvQ8FastWG, 1, 1), "setGroupSize(gq8v)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(gq8v)");
    return key;
}

template <bool ScaleBf16, int StaticRows>
std::string append_gemv_w8a16_fast_zpu8(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& W_q, const TensorView& scales,
                                        const TensorView& zp, const TensorView& x,
                                        const TensorView& y, int N, int K, int group_size) {
    const void* wp = W_q.data;
    const void* sp = scales.data;
    const uint8_t* zpp = zp.ptr<uint8_t>();
    const bf16* xp = x.ptr<bf16>();
    bf16* yp = y.ptr<bf16>();
    const std::string key = std::string("gemv_w8a16_u8zp_") +
                            (ScaleBf16 ? "sbf16_" : "sf32_") + "r" + std::to_string(StaticRows);
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<GemvW8A16FastZpU8Kernel<ScaleBf16, StaticRows>>(ctx, key, 8)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(wp), &wp), "gq8vz arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(sp), &sp), "gq8vz arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(zpp), &zpp), "gq8vz arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(xp), &xp), "gq8vz arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(yp), &yp), "gq8vz arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "gq8vz arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "gq8vz arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(group_size), &group_size), "gq8vz arg7");
    const uint32_t wgs = static_cast<uint32_t>((N + kGemvQ8FastWG - 1) / kGemvQ8FastWG);
    ze_check(zeKernelSetGroupSize(zk, kGemvQ8FastWG, 1, 1), "setGroupSize(gq8vz)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(gq8vz)");
    return key;
}

template <int StaticRows>
std::string append_gemv_w8a16_gen(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& W_q, const TensorView& scales,
                                  const TensorView* zp, const TensorView& x,
                                  const TensorView& y, const TensorView* bias,
                                  int N, int K, int group_size, int rows, int flags) {
    const uint8_t* wp = static_cast<const uint8_t*>(W_q.data);
    const void* sp = scales.data;
    const void* zpp = (zp && zp->valid()) ? zp->data : nullptr;
    const bf16* xp = x.ptr<bf16>();
    void* yp = y.data;
    const bf16* bp = (bias && bias->valid()) ? bias->ptr<bf16>() : nullptr;
    const std::string key = "gemv_w8a16_gen_r" + std::to_string(StaticRows);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<GemvW8A16GeneralKernel<StaticRows>>(ctx, key, 11).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(wp), &wp), "gq8vg arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(sp), &sp), "gq8vg arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(zpp), &zpp), "gq8vg arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(xp), &xp), "gq8vg arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(yp), &yp), "gq8vg arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(bp), &bp), "gq8vg arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(N), &N), "gq8vg arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "gq8vg arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(group_size), &group_size), "gq8vg arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(rows), &rows), "gq8vg arg9");
    ze_check(zeKernelSetArgumentValue(zk, 10, sizeof(flags), &flags), "gq8vg arg10");
    const uint32_t wgs = static_cast<uint32_t>((N + 7) / 8);
    ze_check(zeKernelSetGroupSize(zk, kGemvQ8GenWG, 1, 1), "setGroupSize(gq8vg)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(gq8vg)");
    return key;
}

template <bool IsU8, bool ScaleBf16, int GsShift, bool L2CachedW>
std::string append_gemm_w8a16_fast_nozp(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& A, const TensorView& W_q,
                                        const TensorView& scales, const TensorView& C,
                                        int M, int N, int K) {
    const bf16* ap = A.ptr<bf16>();
    const void* wp = W_q.data;
    const void* sp = scales.data;
    bf16* cp = C.ptr<bf16>();
    const int grid_m = M / kW816FBM;
    const int grid_n = N / kW816FBN;
    const int swz = choose_swizzle_2d(grid_m, grid_n);
    const std::string key = std::string("gemm_w8a16_") + (IsU8 ? "u8def_" : "i8_") +
                            (ScaleBf16 ? "sbf16_" : "sf32_") +
                            (GsShift == 5 ? "gs32_" : (GsShift == 7 ? "gs128_" : "")) +
                            (L2CachedW ? "128x256" : "128x256_l2s");
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<GemmW8A16FastNoZpKernel<IsU8, ScaleBf16, GsShift, L2CachedW>>(ctx, key, 8)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "gq8m arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "gq8m arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "gq8m arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(cp), &cp), "gq8m arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "gq8m arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "gq8m arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "gq8m arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "gq8m arg7");
    ze_check(zeKernelSetGroupSize(zk, kW816FWG, 1, 1), "setGroupSize(gq8m)");
    ze_group_count_t d{static_cast<uint32_t>(grid_m * grid_n), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(gq8m)");
    return key;
}

template <bool ScaleBf16, int GsShift, bool L2CachedW>
std::string append_gemm_w8a16_fast_zpu8(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& A, const TensorView& W_q,
                                        const TensorView& scales, const TensorView& zp,
                                        const TensorView& C, int M, int N, int K) {
    const bf16* ap = A.ptr<bf16>();
    const void* wp = W_q.data;
    const void* sp = scales.data;
    const uint8_t* zpp = zp.ptr<uint8_t>();
    bf16* cp = C.ptr<bf16>();
    const int grid_m = M / kW816FBM;
    const int grid_n = N / kW816FBN;
    const int swz = choose_swizzle_2d(grid_m, grid_n);
    const std::string key = std::string("gemm_w8a16_u8zp_") +
                            (ScaleBf16 ? "sbf16_" : "sf32_") +
                            (GsShift == 5 ? "gs32_" : (GsShift == 7 ? "gs128_" : "")) +
                            (L2CachedW ? "128x256" : "128x256_l2s");
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<GemmW8A16FastZpU8Kernel<ScaleBf16, GsShift, L2CachedW>>(ctx, key, 9)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "gq8mz arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "gq8mz arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "gq8mz arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(zpp), &zpp), "gq8mz arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "gq8mz arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "gq8mz arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "gq8mz arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "gq8mz arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swz), &swz), "gq8mz arg8");
    ze_check(zeKernelSetGroupSize(zk, kW816FWG, 1, 1), "setGroupSize(gq8mz)");
    ze_group_count_t d{static_cast<uint32_t>(grid_m * grid_n), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(gq8mz)");
    return key;
}

template <bool IsU8, bool ScaleBf16, int GsShift, bool L2CachedW>
std::string append_gemm_w8a16_fast256_nozp(Context& ctx, ze_command_list_handle_t cmd_list,
                                           const TensorView& A, const TensorView& W_q,
                                           const TensorView& scales, const TensorView& C,
                                           int M, int N, int K) {
    const bf16* ap = A.ptr<bf16>();
    const void* wp = W_q.data;
    const void* sp = scales.data;
    bf16* cp = C.ptr<bf16>();
    const int grid_m = M / kW816F256BM;
    const int grid_n = N / kW816F256BN;
    const int swz = choose_swizzle_2d(grid_m, grid_n);
    const std::string key = std::string("gemm_w8a16_") + (IsU8 ? "u8def_" : "i8_") +
                            (ScaleBf16 ? "sbf16_" : "sf32_") +
                            (GsShift == 5 ? "gs32_" : (GsShift == 7 ? "gs128_" : "")) +
                            (L2CachedW ? "256x128" : "256x128_l2s");
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<GemmW8A16Fast256NoZpKernel<IsU8, ScaleBf16, GsShift, L2CachedW>>(ctx, key, 8)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "gq8m256 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "gq8m256 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "gq8m256 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(cp), &cp), "gq8m256 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "gq8m256 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "gq8m256 arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "gq8m256 arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "gq8m256 arg7");
    ze_check(zeKernelSetGroupSize(zk, kW816FWG, 1, 1), "setGroupSize(gq8m256)");
    ze_group_count_t d{static_cast<uint32_t>(grid_m * grid_n), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(gq8m256)");
    return key;
}

template <bool ScaleBf16, int GsShift, bool L2CachedW>
std::string append_gemm_w8a16_fast256_zpu8(Context& ctx, ze_command_list_handle_t cmd_list,
                                           const TensorView& A, const TensorView& W_q,
                                           const TensorView& scales, const TensorView& zp,
                                           const TensorView& C, int M, int N, int K) {
    const bf16* ap = A.ptr<bf16>();
    const void* wp = W_q.data;
    const void* sp = scales.data;
    const uint8_t* zpp = zp.ptr<uint8_t>();
    bf16* cp = C.ptr<bf16>();
    const int grid_m = M / kW816F256BM;
    const int grid_n = N / kW816F256BN;
    const int swz = choose_swizzle_2d(grid_m, grid_n);
    const std::string key = std::string("gemm_w8a16_u8zp_") +
                            (ScaleBf16 ? "sbf16_" : "sf32_") +
                            (GsShift == 5 ? "gs32_" : (GsShift == 7 ? "gs128_" : "")) +
                            (L2CachedW ? "256x128" : "256x128_l2s");
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<GemmW8A16Fast256ZpU8Kernel<ScaleBf16, GsShift, L2CachedW>>(ctx, key, 9)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "gq8m256z arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "gq8m256z arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "gq8m256z arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(zpp), &zpp), "gq8m256z arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "gq8m256z arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "gq8m256z arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "gq8m256z arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "gq8m256z arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swz), &swz), "gq8m256z arg8");
    ze_check(zeKernelSetGroupSize(zk, kW816FWG, 1, 1), "setGroupSize(gq8m256z)");
    ze_group_count_t d{static_cast<uint32_t>(grid_m * grid_n), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(gq8m256z)");
    return key;
}

template <bool IsU8, bool ScaleBf16, int GsShift, bool L2CachedW>
std::string append_gemm_w8a16_fast64_nozp(Context& ctx, ze_command_list_handle_t cmd_list,
                                          const TensorView& A, const TensorView& W_q,
                                          const TensorView& scales, const TensorView& C,
                                          int M, int N, int K) {
    const bf16* ap = A.ptr<bf16>();
    const void* wp = W_q.data;
    const void* sp = scales.data;
    bf16* cp = C.ptr<bf16>();
    const int grid_m = M / kW816F64BM;
    const int grid_n = N / kW816F64BN;
    const std::string key = std::string("gemm_w8a16_") + (IsU8 ? "u8def_" : "i8_") +
                            (ScaleBf16 ? "sbf16_" : "sf32_") +
                            (GsShift == 5 ? "gs32_" : (GsShift == 7 ? "gs128_" : "")) +
                            (L2CachedW ? "64x128" : "64x128_l2s");
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<GemmW8A16Fast64NoZpKernel<IsU8, ScaleBf16, GsShift, L2CachedW>>(ctx, key, 7)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "gq8m64 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "gq8m64 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "gq8m64 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(cp), &cp), "gq8m64 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "gq8m64 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "gq8m64 arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "gq8m64 arg6");
    ze_check(zeKernelSetGroupSize(zk, kW816FWG, 1, 1), "setGroupSize(gq8m64)");
    ze_group_count_t d{static_cast<uint32_t>(grid_m * grid_n), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(gq8m64)");
    return key;
}

template <bool ScaleBf16, int GsShift, bool L2CachedW>
std::string append_gemm_w8a16_fast64_zpu8(Context& ctx, ze_command_list_handle_t cmd_list,
                                          const TensorView& A, const TensorView& W_q,
                                          const TensorView& scales, const TensorView& zp,
                                          const TensorView& C, int M, int N, int K) {
    const bf16* ap = A.ptr<bf16>();
    const void* wp = W_q.data;
    const void* sp = scales.data;
    const uint8_t* zpp = zp.ptr<uint8_t>();
    bf16* cp = C.ptr<bf16>();
    const int grid_m = M / kW816F64BM;
    const int grid_n = N / kW816F64BN;
    const std::string key = std::string("gemm_w8a16_u8zp_") +
                            (ScaleBf16 ? "sbf16_" : "sf32_") +
                            (GsShift == 5 ? "gs32_" : (GsShift == 7 ? "gs128_" : "")) +
                            (L2CachedW ? "64x128" : "64x128_l2s");
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<GemmW8A16Fast64ZpU8Kernel<ScaleBf16, GsShift, L2CachedW>>(ctx, key, 8)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "gq8m64z arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "gq8m64z arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "gq8m64z arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(zpp), &zpp), "gq8m64z arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "gq8m64z arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "gq8m64z arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "gq8m64z arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "gq8m64z arg7");
    ze_check(zeKernelSetGroupSize(zk, kW816FWG, 1, 1), "setGroupSize(gq8m64z)");
    ze_group_count_t d{static_cast<uint32_t>(grid_m * grid_n), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(gq8m64z)");
    return key;
}

template <int BM, bool OutF32, int BiasMode>
std::string append_gemm_w8a8_fast_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& A_q, const TensorView& a_scales,
                                       const TensorView& W_q, const TensorView& w_scales,
                                       const TensorView& C, const TensorView* bias,
                                       int M, int N, int K) {
    const int8_t* ap = A_q.ptr<int8_t>();
    const float* asp = a_scales.ptr<float>();
    const int8_t* wp = W_q.ptr<int8_t>();
    const float* wsp = w_scales.ptr<float>();
    void* cp = C.data;
    constexpr int kBN_ = (BM == 64) ? 64 : kW88FBN;
    const int grid_m = M / BM;
    const int grid_n = N / kBN_;
    const int swz = (BM == 64) ? 1 : choose_swizzle_2d(grid_m, grid_n);
    const std::string key = std::string("gemm_w8a8_m") + std::to_string(BM) + "_" +
                            (OutF32 ? "f32" : "bf16") +
                            (BiasMode == 0 ? "" : (BiasMode == 1 ? "_bbf16" : "_bf32"));
    ze_kernel_handle_t zk = nullptr;
    if constexpr (BiasMode == 0) {
        zk = ctx.kernel_registry()
                 .get_or_load<GemmW8A8FastNoBiasKernel<BM, OutF32>>(ctx, key, 9)
                 .ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "w88 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(asp), &asp), "w88 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(wp), &wp), "w88 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(wsp), &wsp), "w88 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "w88 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "w88 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "w88 arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "w88 arg7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swz), &swz), "w88 arg8");
    } else {
        const void* bp = bias->data;
        zk = ctx.kernel_registry()
                 .get_or_load<GemmW8A8FastBiasKernel<BM, OutF32, BiasMode>>(ctx, key, 10)
                 .ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "w88b arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(asp), &asp), "w88b arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(wp), &wp), "w88b arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(wsp), &wsp), "w88b arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "w88b arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(bp), &bp), "w88b arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(N), &N), "w88b arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "w88b arg7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(grid_n), &grid_n), "w88b arg8");
        ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(swz), &swz), "w88b arg9");
    }
    ze_check(zeKernelSetGroupSize(zk, kW88FWG, 1, 1), "setGroupSize(w88)");
    ze_group_count_t d{static_cast<uint32_t>(grid_m * grid_n), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(w88)");
    return key;
}

} // namespace

// =========================================================================
// Host Quantization Helpers
// =========================================================================

void quantize_int8_sym_group_host(const float* w_nk, int N, int K, int group_size,
                                  std::vector<int8_t>& wq_out,
                                  std::vector<float>& scales_out) {
    if (!w_nk || N <= 0 || K <= 0 || group_size <= 0) {
        throw AurexException("quantize_int8_sym_group_host invalid dimensions");
    }
    const int num_groups = (K + group_size - 1) / group_size;
    wq_out.assign(static_cast<size_t>(N) * K, 0);
    scales_out.assign(static_cast<size_t>(N) * num_groups, 0.0f);

    for (int n = 0; n < N; ++n) {
        const float* row = w_nk + static_cast<size_t>(n) * K;
        int8_t* qrow = wq_out.data() + static_cast<size_t>(n) * K;
        float* srow = scales_out.data() + static_cast<size_t>(n) * num_groups;
        for (int g = 0; g < num_groups; ++g) {
            const int k0 = g * group_size;
            const int k1 = std::min(k0 + group_size, K);
            float amax = 0.0f;
            for (int k = k0; k < k1; ++k) amax = std::max(amax, std::abs(row[k]));
            const float sc = amax / 127.0f;
            srow[g] = sc;
            if (sc > 0.0f) {
                const float inv_sc = 1.0f / sc;
                for (int k = k0; k < k1; ++k) {
                    int q = static_cast<int>(std::lround(row[k] * inv_sc));
                    q = std::max(-127, std::min(127, q));
                    qrow[k] = static_cast<int8_t>(q);
                }
            }
        }
    }
}

void quantize_uint8_asym_group_host(const float* w_nk, int N, int K, int group_size,
                                    std::vector<uint8_t>& wq_out,
                                    std::vector<float>& scales_out,
                                    std::vector<uint8_t>& zp_out) {
    if (!w_nk || N <= 0 || K <= 0 || group_size <= 0) {
        throw AurexException("quantize_uint8_asym_group_host invalid dimensions");
    }
    const int num_groups = (K + group_size - 1) / group_size;
    wq_out.assign(static_cast<size_t>(N) * K, 128u);
    scales_out.assign(static_cast<size_t>(N) * num_groups, 0.0f);
    zp_out.assign(static_cast<size_t>(N) * num_groups, 128u);

    for (int n = 0; n < N; ++n) {
        const float* row = w_nk + static_cast<size_t>(n) * K;
        uint8_t* qrow = wq_out.data() + static_cast<size_t>(n) * K;
        float* srow = scales_out.data() + static_cast<size_t>(n) * num_groups;
        uint8_t* zrow = zp_out.data() + static_cast<size_t>(n) * num_groups;
        for (int g = 0; g < num_groups; ++g) {
            const int k0 = g * group_size;
            const int k1 = std::min(k0 + group_size, K);
            float wmin = row[k0];
            float wmax = row[k0];
            for (int k = k0 + 1; k < k1; ++k) {
                wmin = std::min(wmin, row[k]);
                wmax = std::max(wmax, row[k]);
            }
            wmin = std::min(wmin, 0.0f);
            wmax = std::max(wmax, 0.0f);
            const float range = wmax - wmin;
            if (range <= 1e-12f) {
                srow[g] = 0.0f;
                zrow[g] = 128u;
                for (int k = k0; k < k1; ++k) qrow[k] = 128u;
            } else {
                const float sc = range / 255.0f;
                const int zp_i = std::max(0, std::min(255, static_cast<int>(std::lround(-wmin / sc))));
                srow[g] = sc;
                zrow[g] = static_cast<uint8_t>(zp_i);
                const float inv_sc = 1.0f / sc;
                for (int k = k0; k < k1; ++k) {
                    int q = static_cast<int>(std::lround(row[k] * inv_sc)) + zp_i;
                    q = std::max(0, std::min(255, q));
                    qrow[k] = static_cast<uint8_t>(q);
                }
            }
        }
    }
}

// =========================================================================
// Eager Public APIs
// =========================================================================

void grouped_gemm_bf16(Context& ctx,
                       const TensorView& A,
                       const TensorView& W,
                       const TensorView& offsets,
                       const TensorView& C,
                       bool trans_b,
                       const TensorView* bias) {
    int num_experts = 0, total_tokens = 0, N = 0, K = 0;
    validate_grouped_gemm(A, W, offsets, C, trans_b, bias, num_experts, total_tokens, N, K);
    if (total_tokens == 0 || num_experts == 0) return;

    const bool out_f32 = (C.dtype == DType::F32);
    const bool has_bias = (bias && bias->valid());
    const bool large = use_grouped_large(total_tokens, num_experts, N, K);

    auto launch = [&]<bool LT, bool TB, bool F32>() {
        constexpr int kBM_ = LT ? kGgLBM : kGgSBM;
        constexpr int kBN_ = LT ? kGgLBN : kGgSBN;
        const int grid_n = (N + kBN_ - 1) / kBN_;
        const int max_m_tiles = (total_tokens / kBM_) + num_experts;
        auto ndr = sycl::nd_range<1>(
            sycl::range<1>(static_cast<size_t>(max_m_tiles) * grid_n * kGgWG),
            sycl::range<1>(kGgWG));
        if (has_bias) {
            ctx.sycl_queue().parallel_for(
                ndr, GroupedGemmBf16BiasKernel<LT, TB, F32>{
                         A.ptr<bf16>(), W.ptr<bf16>(), offsets.ptr<int32_t>(),
                         C.data, bias->ptr<bf16>(), num_experts, total_tokens, N, K});
        } else {
            ctx.sycl_queue().parallel_for(
                ndr, GroupedGemmBf16NoBiasKernel<LT, TB, F32>{
                         A.ptr<bf16>(), W.ptr<bf16>(), offsets.ptr<int32_t>(),
                         C.data, num_experts, total_tokens, N, K});
        }
    };

    if (large) {
        if (trans_b) {
            if (out_f32) launch.template operator()<true, true, true>();
            else launch.template operator()<true, true, false>();
        } else {
            if (out_f32) launch.template operator()<true, false, true>();
            else launch.template operator()<true, false, false>();
        }
    } else {
        if (trans_b) {
            if (out_f32) launch.template operator()<false, true, true>();
            else launch.template operator()<false, true, false>();
        } else {
            if (out_f32) launch.template operator()<false, false, true>();
            else launch.template operator()<false, false, false>();
        }
    }
}

void grouped_swiglu_gemm_bf16(Context& ctx,
                              const TensorView& A,
                              const TensorView& W,
                              const TensorView& offsets,
                              const TensorView& Out,
                              bool trans_b) {
    if (!A.valid() || !W.valid() || !offsets.valid() || !Out.valid() ||
        A.ndim != 2 || W.ndim != 3 || offsets.ndim != 1 || Out.ndim != 2 ||
        A.dtype != DType::BF16 || W.dtype != DType::BF16 ||
        offsets.dtype != DType::I32 || Out.dtype != DType::BF16) {
        throw AurexException("grouped_swiglu_gemm_bf16 requires valid 2D BF16 A/Out, 3D BF16 W, 1D I32 offsets");
    }
    const int num_experts = static_cast<int>(W.shape[0]);
    const int total_tokens = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int I = static_cast<int>(Out.shape[1]);
    const int w_n2 = static_cast<int>(trans_b ? W.shape[1] : W.shape[2]);
    const int w_k = static_cast<int>(trans_b ? W.shape[2] : W.shape[1]);
    if (total_tokens < 0 || num_experts < 0 || Out.shape[0] != total_tokens || offsets.shape[0] != num_experts + 1 ||
        w_n2 != 2 * I || w_k != K || I <= 0 || K <= 0) {
        throw AurexException("grouped_swiglu_gemm_bf16 dimension mismatch");
    }
    if (total_tokens == 0 || num_experts == 0) return;

    const bool large_ptrs_ok =
        ((reinterpret_cast<uintptr_t>(A.data) & 63u) == 0) &&
        ((reinterpret_cast<uintptr_t>(W.data) & 63u) == 0);
    if (trans_b && large_ptrs_ok && (total_tokens >= num_experts * 96) && (I >= 128) && ((I & 127) == 0) && ((K & 31) == 0)) {
        const int grid_n = I / 128;
        const int max_m_tiles = (total_tokens / kGgLBM) + num_experts;
        auto ndr = sycl::nd_range<1>(
            sycl::range<1>(static_cast<size_t>(max_m_tiles) * grid_n * kGgWG),
            sycl::range<1>(kGgWG));
        ctx.sycl_queue().parallel_for(
            ndr, GroupedSwigluGemmLargeBf16Kernel{
                     A.ptr<bf16>(), W.ptr<bf16>(), offsets.ptr<int32_t>(),
                     Out.ptr<bf16>(), num_experts, total_tokens, I, K});
        return;
    }

    const int grid_n = (I + 63) / 64;
    const int max_m_tiles = (total_tokens / kGgSBM) + num_experts;
    auto ndr = sycl::nd_range<1>(
        sycl::range<1>(static_cast<size_t>(max_m_tiles) * grid_n * kGgWG),
        sycl::range<1>(kGgWG));
    if (trans_b) {
        ctx.sycl_queue().parallel_for(
            ndr, GroupedSwigluGemmBf16Kernel<true>{
                     A.ptr<bf16>(), W.ptr<bf16>(), offsets.ptr<int32_t>(),
                     Out.ptr<bf16>(), num_experts, total_tokens, I, K});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, GroupedSwigluGemmBf16Kernel<false>{
                     A.ptr<bf16>(), W.ptr<bf16>(), offsets.ptr<int32_t>(),
                     Out.ptr<bf16>(), num_experts, total_tokens, I, K});
    }
}

void gemv_w8a16_bf16(Context& ctx,
                     const TensorView& W_q,
                     const TensorView& scales,
                     const TensorView& x,
                     const TensorView& y,
                     int group_size,
                     const TensorView* zero_points,
                     const TensorView* bias) {
    int N = 0, K = 0;
    validate_w8a16_common(W_q, scales, group_size, zero_points, bias, N, K);
    int rows = 0;
    validate_w8a16_gemv_io(x, y, N, K, "gemv_w8a16_bf16", rows);

    const int flags = make_w8a16_flags(W_q, scales, y, zero_points, bias);
    const bool is_u8 = (W_q.dtype == DType::U8);
    const bool scale_bf16 = (scales.dtype == DType::BF16);
    const bool has_zp = (is_u8 && zero_points && zero_points->valid());
    const bool zp_is_u8 = (has_zp && zero_points->dtype == DType::U8);
    const bool fast_ok = (N >= 512) && ((K & 63) == 0) &&
                         (group_size == 32 || group_size == 64 || group_size == 128) &&
                         (y.dtype == DType::BF16) && !(bias && bias->valid()) &&
                         (!has_zp || zp_is_u8) && (rows >= 1 && rows <= 4);

    const bool wide_i8_ok = (N >= 512) && ((K & 255) == 0) && (group_size == 64) &&
                            !is_u8 && !has_zp && (y.dtype == DType::BF16) &&
                            !(bias && bias->valid()) &&
                            (rows == 8 || rows == 15 || rows == 16) &&
                            ((reinterpret_cast<std::uintptr_t>(W_q.data) & 63u) == 0) &&
                            ((reinterpret_cast<std::uintptr_t>(x.data) & 63u) == 0) &&
                            ((reinterpret_cast<std::uintptr_t>(scales.data) & (scale_bf16 ? 7u : 15u)) == 0);
    if (wide_i8_ok) {
        const size_t wgs = static_cast<size_t>((N + kGemvQ8FastWG - 1) / kGemvQ8FastWG);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * kGemvQ8FastWG), sycl::range<1>(kGemvQ8FastWG));
        auto launch_wide = [&]<int SR>() {
            if (scale_bf16) {
                ctx.sycl_queue().parallel_for(
                    ndr, GemvW8A16WideI8NoZpKernel<true, SR>{
                             static_cast<const int8_t*>(W_q.data), scales.data,
                             x.ptr<bf16>(), y.ptr<bf16>(), N, K});
            } else {
                ctx.sycl_queue().parallel_for(
                    ndr, GemvW8A16WideI8NoZpKernel<false, SR>{
                             static_cast<const int8_t*>(W_q.data), scales.data,
                             x.ptr<bf16>(), y.ptr<bf16>(), N, K});
            }
        };
        if (rows == 8) launch_wide.template operator()<8>();
        else if (rows == 15) launch_wide.template operator()<15>();
        else launch_wide.template operator()<16>();
        return;
    }

    if (fast_ok) {
        const size_t wgs = static_cast<size_t>((N + kGemvQ8FastWG - 1) / kGemvQ8FastWG);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * kGemvQ8FastWG), sycl::range<1>(kGemvQ8FastWG));
        auto launch_fast = [&]<int SR>() {
            if (is_u8 && has_zp) {
                if (scale_bf16) {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemvW8A16FastZpU8Kernel<true, SR>{
                                 W_q.data, scales.data, zero_points->ptr<uint8_t>(),
                                 x.ptr<bf16>(), y.ptr<bf16>(), N, K, group_size});
                } else {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemvW8A16FastZpU8Kernel<false, SR>{
                                 W_q.data, scales.data, zero_points->ptr<uint8_t>(),
                                 x.ptr<bf16>(), y.ptr<bf16>(), N, K, group_size});
                }
            } else if (is_u8) {
                if (scale_bf16) {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemvW8A16FastNoZpKernel<true, true, SR>{
                                 W_q.data, scales.data, x.ptr<bf16>(), y.ptr<bf16>(), N, K, group_size});
                } else {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemvW8A16FastNoZpKernel<true, false, SR>{
                                 W_q.data, scales.data, x.ptr<bf16>(), y.ptr<bf16>(), N, K, group_size});
                }
            } else {
                if (scale_bf16) {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemvW8A16FastNoZpKernel<false, true, SR>{
                                 W_q.data, scales.data, x.ptr<bf16>(), y.ptr<bf16>(), N, K, group_size});
                } else {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemvW8A16FastNoZpKernel<false, false, SR>{
                                 W_q.data, scales.data, x.ptr<bf16>(), y.ptr<bf16>(), N, K, group_size});
                }
            }
        };
        if (rows == 1) launch_fast.template operator()<1>();
        else if (rows == 2) launch_fast.template operator()<2>();
        else if (rows == 3) launch_fast.template operator()<3>();
        else launch_fast.template operator()<4>();
        return;
    }

    const size_t wgs = static_cast<size_t>((N + 7) / 8);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * kGemvQ8GenWG), sycl::range<1>(kGemvQ8GenWG));
    const void* zpp = (zero_points && zero_points->valid()) ? zero_points->data : nullptr;
    const bf16* bp = (bias && bias->valid()) ? bias->ptr<bf16>() : nullptr;
    auto launch_gen = [&]<int SR>() {
        ctx.sycl_queue().parallel_for(
            ndr, GemvW8A16GeneralKernel<SR>{
                     static_cast<const uint8_t*>(W_q.data), scales.data, zpp,
                     x.ptr<bf16>(), y.data, bp, N, K, group_size, rows, flags});
    };
    if (rows == 1) launch_gen.template operator()<1>();
    else if (rows == 2) launch_gen.template operator()<2>();
    else if (rows == 3) launch_gen.template operator()<3>();
    else if (rows == 4) launch_gen.template operator()<4>();
    else launch_gen.template operator()<0>();
}

// Fast ESIMD block-64 W8A16 -> BF16 dequantizer for large-M GEMM dispatch (e.g. M>=256, W<=16MB).
// Each thread converts 1 block of 64 int8/uint8 weights using 1 scale load -> 64 BF16 block_store (128B).
template <bool IsU8, bool ScaleBf16>
struct EsimdDequantW8A16Group64ToBf16Kernel {
    static constexpr int kWg = 16;

    const void* W_q;
    const void* scales;
    bf16* W_bf16;
    int total_blocks; // N * (K / 64)

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int b = static_cast<int>(it.get_global_linear_id());
        if (b >= total_blocks) return;

        constexpr esimd::properties props_ld{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_st{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::write_back>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};

        const float sc = ScaleBf16
            ? static_cast<float>(static_cast<const bf16*>(scales)[b])
            : static_cast<const float*>(scales)[b];

        auto u16 = esimd::block_load<uint32_t, 16>(
            reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(W_q) + static_cast<size_t>(b) * 64u),
            props_ld);

        esimd_simd<bf16, 64> out;
        if constexpr (IsU8) {
            auto q64 = u16.template bit_cast_view<uint8_t>();
            esimd_simd<float, 32> f0 = (esimd::convert<float>(q64.template select<32, 1>(0).read()) - 128.0f) * sc;
            esimd_simd<float, 32> f1 = (esimd::convert<float>(q64.template select<32, 1>(32).read()) - 128.0f) * sc;
            out.template select<32, 1>(0) = esimd::convert<bf16>(f0);
            out.template select<32, 1>(32) = esimd::convert<bf16>(f1);
        } else {
            auto q64 = u16.template bit_cast_view<int8_t>();
            esimd_simd<float, 32> f0 = esimd::convert<float>(q64.template select<32, 1>(0).read()) * sc;
            esimd_simd<float, 32> f1 = esimd::convert<float>(q64.template select<32, 1>(32).read()) * sc;
            out.template select<32, 1>(0) = esimd::convert<bf16>(f0);
            out.template select<32, 1>(32) = esimd::convert<bf16>(f1);
        }
        esimd::block_store<bf16, 64>(W_bf16 + static_cast<size_t>(b) * 64u, out, props_st);
    }
};

void gemm_w8a16_bf16(Context& ctx,
                     const TensorView& A,
                     const TensorView& W_q,
                     const TensorView& scales,
                     const TensorView& C,
                     int group_size,
                     const TensorView* zero_points,
                     const TensorView* bias) {
    int N = 0, K = 0;
    validate_w8a16_common(W_q, scales, group_size, zero_points, bias, N, K);
    int M = 0;
    validate_w8a16_gemm_io(A, C, N, K, "gemm_w8a16_bf16", M);

    const int flags = make_w8a16_flags(W_q, scales, C, zero_points, bias);
    const bool is_u8 = (W_q.dtype == DType::U8);
    const bool scale_bf16 = (scales.dtype == DType::BF16);
    const bool has_zp = (is_u8 && zero_points && zero_points->valid());
    const bool zp_is_u8 = (has_zp && zero_points->dtype == DType::U8);

    // For prefill / multi-row M and compact weights (<= 16 MB in BF16, e.g. HC [256, 8192] = 4 MB),
    // dequantizing W_q once into scratch (~10 us) and running full-speed BF16 XMX GEMM avoids
    // both redundant inner-loop int8 dequantization (large M) and the slow tiled fallback
    // for small unaligned M (5..255, e.g. multi-turn prefix-cache suffix prefill).
    const size_t w_bf16_bytes = static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(bf16);
    if ((M >= 256 || (M >= 5 && (N & 63) == 0)) && group_size == 64 && (K & 63) == 0 && !has_zp &&
        !(bias && bias->valid()) && C.dtype == DType::BF16 &&
        w_bf16_bytes > 0 && w_bf16_bytes <= 16ull * 1024ull * 1024ull) {
        bf16* w_bf16 = static_cast<bf16*>(ctx.scratch_buffer(w_bf16_bytes));
        const int total_blocks = static_cast<int>(static_cast<size_t>(N) * static_cast<size_t>(K >> 6));
        constexpr int kWg = EsimdDequantW8A16Group64ToBf16Kernel<false, true>::kWg;
        const size_t global_sz = static_cast<size_t>((total_blocks + kWg - 1) / kWg) * kWg;
        auto ndr = sycl::nd_range<1>(sycl::range<1>(global_sz), sycl::range<1>(kWg));
        if (is_u8) {
            if (scale_bf16) {
                ctx.sycl_queue().parallel_for(ndr, EsimdDequantW8A16Group64ToBf16Kernel<true, true>{
                    W_q.data, scales.data, w_bf16, total_blocks});
            } else {
                ctx.sycl_queue().parallel_for(ndr, EsimdDequantW8A16Group64ToBf16Kernel<true, false>{
                    W_q.data, scales.data, w_bf16, total_blocks});
            }
        } else {
            if (scale_bf16) {
                ctx.sycl_queue().parallel_for(ndr, EsimdDequantW8A16Group64ToBf16Kernel<false, true>{
                    W_q.data, scales.data, w_bf16, total_blocks});
            } else {
                ctx.sycl_queue().parallel_for(ndr, EsimdDequantW8A16Group64ToBf16Kernel<false, false>{
                    W_q.data, scales.data, w_bf16, total_blocks});
            }
        }
        auto W_nt = TensorView::make_2d(w_bf16, N, K, DType::BF16, BLayout::ColMajorNT);
        gemm_bf16(ctx, A, W_nt, C);
        return;
    }
    const bool fast_common = ((K & 63) == 0) &&
                             (group_size == 32 || group_size == 64 || group_size == 128) &&
                             (C.dtype == DType::BF16) && !(bias && bias->valid()) &&
                             (!has_zp || zp_is_u8);
    // Split unaligned M into aligned XMX fast_ok / fast64_ok head + small guarded tail.
    if (fast_common && (N % kW816FBN == 0) && M > kW816FBM && (M % kW816FBM != 0)) {
        const int m_main = (M / kW816FBM) * kW816FBM;
        const int m_tail = M - m_main;
        auto A_main = TensorView::make_2d(A.data, m_main, K, DType::BF16);
        auto C_main = TensorView::make_2d(C.data, m_main, N, DType::BF16);
        auto A_tail = TensorView::make_2d(A.ptr<bf16>() + static_cast<size_t>(m_main) * K, m_tail, K, DType::BF16);
        auto C_tail = TensorView::make_2d(C.ptr<bf16>() + static_cast<size_t>(m_main) * N, m_tail, N, DType::BF16);
        gemm_w8a16_bf16(ctx, A_main, W_q, scales, C_main, group_size, zero_points, bias);
        gemm_w8a16_bf16(ctx, A_tail, W_q, scales, C_tail, group_size, zero_points, bias);
        return;
    }
    if (fast_common && (N % kW816F64BN == 0) && M > kW816F64BM && M < kW816FBM && (M % kW816F64BM != 0)) {
        const int m_main = (M / kW816F64BM) * kW816F64BM;
        const int m_tail = M - m_main;
        auto A_main = TensorView::make_2d(A.data, m_main, K, DType::BF16);
        auto C_main = TensorView::make_2d(C.data, m_main, N, DType::BF16);
        auto A_tail = TensorView::make_2d(A.ptr<bf16>() + static_cast<size_t>(m_main) * K, m_tail, K, DType::BF16);
        auto C_tail = TensorView::make_2d(C.ptr<bf16>() + static_cast<size_t>(m_main) * N, m_tail, N, DType::BF16);
        gemm_w8a16_bf16(ctx, A_main, W_q, scales, C_main, group_size, zero_points, bias);
        gemm_w8a16_bf16(ctx, A_tail, W_q, scales, C_tail, group_size, zero_points, bias);
        return;
    }
    const bool fast64_ok = fast_common && ((M % kW816F64BM) == 0) && ((N % kW816F64BN) == 0) &&
                           (M < 256) && ((M / kW816FBM) * (N / kW816FBN) < 32);
    const bool fast_ok = fast_common && !fast64_ok && ((M % kW816FBM) == 0) && ((N % kW816FBN) == 0);
    const bool fast256_ok = fast_common && !fast64_ok && !fast_ok &&
                            ((M % kW816F256BM) == 0) && ((N % kW816F256BN) == 0);

    if (fast64_ok) {
        const int grid_m = M / kW816F64BM;
        const int grid_n = N / kW816F64BN;
        const bool l2_cached_w = (grid_m > 1);
        auto ndr = sycl::nd_range<1>(
            sycl::range<1>(static_cast<size_t>(grid_m) * grid_n * kW816FWG),
            sycl::range<1>(kW816FWG));
        auto launch64 = [&]<int GsShift, bool L2CachedW>() {
            if (is_u8 && has_zp) {
                if (scale_bf16) {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemmW8A16Fast64ZpU8Kernel<true, GsShift, L2CachedW>{
                                 A.ptr<bf16>(), W_q.data, scales.data, zero_points->ptr<uint8_t>(),
                                 C.ptr<bf16>(), N, K, grid_n});
                } else {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemmW8A16Fast64ZpU8Kernel<false, GsShift, L2CachedW>{
                                 A.ptr<bf16>(), W_q.data, scales.data, zero_points->ptr<uint8_t>(),
                                 C.ptr<bf16>(), N, K, grid_n});
                }
            } else if (is_u8) {
                if (scale_bf16) {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemmW8A16Fast64NoZpKernel<true, true, GsShift, L2CachedW>{
                                 A.ptr<bf16>(), W_q.data, scales.data, C.ptr<bf16>(), N, K, grid_n});
                } else {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemmW8A16Fast64NoZpKernel<true, false, GsShift, L2CachedW>{
                                 A.ptr<bf16>(), W_q.data, scales.data, C.ptr<bf16>(), N, K, grid_n});
                }
            } else {
                if (scale_bf16) {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemmW8A16Fast64NoZpKernel<false, true, GsShift, L2CachedW>{
                                 A.ptr<bf16>(), W_q.data, scales.data, C.ptr<bf16>(), N, K, grid_n});
                } else {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemmW8A16Fast64NoZpKernel<false, false, GsShift, L2CachedW>{
                                 A.ptr<bf16>(), W_q.data, scales.data, C.ptr<bf16>(), N, K, grid_n});
                }
            }
        };
        if (group_size == 32) {
            if (l2_cached_w) launch64.template operator()<5, true>();
            else launch64.template operator()<5, false>();
        } else if (group_size == 64) {
            if (l2_cached_w) launch64.template operator()<6, true>();
            else launch64.template operator()<6, false>();
        } else {
            if (l2_cached_w) launch64.template operator()<7, true>();
            else launch64.template operator()<7, false>();
        }
        return;
    }

    if (fast256_ok) {
        const int grid_m = M / kW816F256BM;
        const int grid_n = N / kW816F256BN;
        const int swz = choose_swizzle_2d(grid_m, grid_n);
        const bool l2_cached_w = (grid_m > 1);
        auto ndr = sycl::nd_range<1>(
            sycl::range<1>(static_cast<size_t>(grid_m) * grid_n * kW816FWG),
            sycl::range<1>(kW816FWG));
        auto launch256 = [&]<int GsShift, bool L2CachedW>() {
            if (is_u8 && has_zp) {
                if (scale_bf16) {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemmW8A16Fast256ZpU8Kernel<true, GsShift, L2CachedW>{
                                 A.ptr<bf16>(), W_q.data, scales.data, zero_points->ptr<uint8_t>(),
                                 C.ptr<bf16>(), N, K, grid_n, swz});
                } else {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemmW8A16Fast256ZpU8Kernel<false, GsShift, L2CachedW>{
                                 A.ptr<bf16>(), W_q.data, scales.data, zero_points->ptr<uint8_t>(),
                                 C.ptr<bf16>(), N, K, grid_n, swz});
                }
            } else if (is_u8) {
                if (scale_bf16) {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemmW8A16Fast256NoZpKernel<true, true, GsShift, L2CachedW>{
                                 A.ptr<bf16>(), W_q.data, scales.data, C.ptr<bf16>(), N, K, grid_n, swz});
                } else {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemmW8A16Fast256NoZpKernel<true, false, GsShift, L2CachedW>{
                                 A.ptr<bf16>(), W_q.data, scales.data, C.ptr<bf16>(), N, K, grid_n, swz});
                }
            } else {
                if (scale_bf16) {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemmW8A16Fast256NoZpKernel<false, true, GsShift, L2CachedW>{
                                 A.ptr<bf16>(), W_q.data, scales.data, C.ptr<bf16>(), N, K, grid_n, swz});
                } else {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemmW8A16Fast256NoZpKernel<false, false, GsShift, L2CachedW>{
                                 A.ptr<bf16>(), W_q.data, scales.data, C.ptr<bf16>(), N, K, grid_n, swz});
                }
            }
        };
        if (group_size == 32) {
            if (l2_cached_w) launch256.template operator()<5, true>();
            else launch256.template operator()<5, false>();
        } else if (group_size == 64) {
            if (l2_cached_w) launch256.template operator()<6, true>();
            else launch256.template operator()<6, false>();
        } else {
            if (l2_cached_w) launch256.template operator()<7, true>();
            else launch256.template operator()<7, false>();
        }
        return;
    }

    if (fast_ok) {
        const int grid_m = M / kW816FBM;
        const int grid_n = N / kW816FBN;
        const int swz = choose_swizzle_2d(grid_m, grid_n);
        const bool l2_cached_w = (grid_m > 1);
        auto ndr = sycl::nd_range<1>(
            sycl::range<1>(static_cast<size_t>(grid_m) * grid_n * kW816FWG),
            sycl::range<1>(kW816FWG));
        auto launch = [&]<int GsShift, bool L2CachedW>() {
            if (is_u8 && has_zp) {
                if (scale_bf16) {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemmW8A16FastZpU8Kernel<true, GsShift, L2CachedW>{
                                 A.ptr<bf16>(), W_q.data, scales.data, zero_points->ptr<uint8_t>(),
                                 C.ptr<bf16>(), N, K, grid_n, swz});
                } else {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemmW8A16FastZpU8Kernel<false, GsShift, L2CachedW>{
                                 A.ptr<bf16>(), W_q.data, scales.data, zero_points->ptr<uint8_t>(),
                                 C.ptr<bf16>(), N, K, grid_n, swz});
                }
            } else if (is_u8) {
                if (scale_bf16) {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemmW8A16FastNoZpKernel<true, true, GsShift, L2CachedW>{
                                 A.ptr<bf16>(), W_q.data, scales.data, C.ptr<bf16>(), N, K, grid_n, swz});
                } else {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemmW8A16FastNoZpKernel<true, false, GsShift, L2CachedW>{
                                 A.ptr<bf16>(), W_q.data, scales.data, C.ptr<bf16>(), N, K, grid_n, swz});
                }
            } else {
                if (scale_bf16) {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemmW8A16FastNoZpKernel<false, true, GsShift, L2CachedW>{
                                 A.ptr<bf16>(), W_q.data, scales.data, C.ptr<bf16>(), N, K, grid_n, swz});
                } else {
                    ctx.sycl_queue().parallel_for(
                        ndr, GemmW8A16FastNoZpKernel<false, false, GsShift, L2CachedW>{
                                 A.ptr<bf16>(), W_q.data, scales.data, C.ptr<bf16>(), N, K, grid_n, swz});
                }
            }
        };
        if (group_size == 32) {
            if (l2_cached_w) launch.template operator()<5, true>();
            else launch.template operator()<5, false>();
        } else if (group_size == 64) {
            if (l2_cached_w) launch.template operator()<6, true>();
            else launch.template operator()<6, false>();
        } else {
            if (l2_cached_w) launch.template operator()<7, true>();
            else launch.template operator()<7, false>();
        }
        return;
    }

    const int grid_m = (M + kQ8TBM - 1) / kQ8TBM;
    const int grid_n = (N + kQ8TBN - 1) / kQ8TBN;
    auto ndr = sycl::nd_range<1>(
        sycl::range<1>(static_cast<size_t>(grid_m) * grid_n * kQ8TWG),
        sycl::range<1>(kQ8TWG));
    const void* zpp = (zero_points && zero_points->valid()) ? zero_points->data : nullptr;
    const bf16* bp = (bias && bias->valid()) ? bias->ptr<bf16>() : nullptr;
    ctx.sycl_queue().parallel_for(
        ndr, GemmW8A16GeneralEsimdKernel{
                 A.ptr<bf16>(), static_cast<const uint8_t*>(W_q.data), scales.data,
                 zpp, C.data, bp, M, N, K, group_size, flags});
}

void gemm_w8a8_bf16(Context& ctx,
                    const TensorView& A_q,
                    const TensorView& a_scales,
                    const TensorView& W_q,
                    const TensorView& w_scales,
                    const TensorView& C,
                    const TensorView* bias) {
    int M = 0, N = 0, K = 0;
    validate_w8a8(A_q, a_scales, W_q, w_scales, C, bias, M, N, K);

    const bool out_f32 = (C.dtype == DType::F32);
    const int bias_mode = (!bias || !bias->valid())
                              ? 0
                              : (bias->dtype == DType::BF16 ? 1 : 2);

    auto launch_fast = [&]<int BM, bool F32>() {
        constexpr int kBN_ = (BM == 64) ? 64 : kW88FBN;
        const int grid_m = M / BM;
        const int grid_n = N / kBN_;
        const int swz = (BM == 64) ? 1 : choose_swizzle_2d(grid_m, grid_n);
        auto ndr = sycl::nd_range<1>(
            sycl::range<1>(static_cast<size_t>(grid_m) * grid_n * kW88FWG),
            sycl::range<1>(kW88FWG));
        if (bias_mode == 0) {
            ctx.sycl_queue().parallel_for(
                ndr, GemmW8A8FastNoBiasKernel<BM, F32>{
                         A_q.ptr<int8_t>(), a_scales.ptr<float>(),
                         W_q.ptr<int8_t>(), w_scales.ptr<float>(),
                         C.data, N, K, grid_n, swz});
        } else if (bias_mode == 1) {
            ctx.sycl_queue().parallel_for(
                ndr, GemmW8A8FastBiasKernel<BM, F32, 1>{
                         A_q.ptr<int8_t>(), a_scales.ptr<float>(),
                         W_q.ptr<int8_t>(), w_scales.ptr<float>(),
                         C.data, bias->data, N, K, grid_n, swz});
        } else {
            ctx.sycl_queue().parallel_for(
                ndr, GemmW8A8FastBiasKernel<BM, F32, 2>{
                         A_q.ptr<int8_t>(), a_scales.ptr<float>(),
                         W_q.ptr<int8_t>(), w_scales.ptr<float>(),
                         C.data, bias->data, N, K, grid_n, swz});
        }
    };

    if ((M % kW88F256BM) == 0 && (N % kW88FBN) == 0 && (K % kW88FBK) == 0) {
        if (out_f32) launch_fast.template operator()<256, true>();
        else launch_fast.template operator()<256, false>();
        return;
    }
    if ((M % kW88F128BM) == 0 && (N % kW88FBN) == 0 && (K % kW88FBK) == 0) {
        if (out_f32) launch_fast.template operator()<128, true>();
        else launch_fast.template operator()<128, false>();
        return;
    }
    if ((M % 64) == 0 && (N % 64) == 0 && (K % kW88FBK) == 0) {
        if (out_f32) launch_fast.template operator()<64, true>();
        else launch_fast.template operator()<64, false>();
        return;
    }

    int flags = 0;
    if (out_f32) flags |= kW88FlagOutF32;
    if (bias_mode == 1) flags |= kW88FlagBiasBf16;
    else if (bias_mode == 2) flags |= kW88FlagBiasF32;

    const int grid_m = (M + kW88TBM - 1) / kW88TBM;
    const int grid_n = (N + kW88TBN - 1) / kW88TBN;
    auto ndr = sycl::nd_range<1>(
        sycl::range<1>(static_cast<size_t>(grid_m) * grid_n * kW88TWG),
        sycl::range<1>(kW88TWG));
    const void* bp = (bias && bias->valid()) ? bias->data : nullptr;
    ctx.sycl_queue().parallel_for(
        ndr, GemmW8A8GeneralEsimdKernel{
                 A_q.ptr<int8_t>(), a_scales.ptr<float>(),
                 W_q.ptr<int8_t>(), w_scales.ptr<float>(),
                 C.data, bp, M, N, K, flags});
}

// =========================================================================
// Native Level Zero Regular Command List Recording Interfaces
// =========================================================================

namespace detail {

std::string append_grouped_gemm_bf16_l0(Context& ctx,
                                        ze_command_list_handle_t cmd_list,
                                        const TensorView& A,
                                        const TensorView& W,
                                        const TensorView& offsets,
                                        const TensorView& C,
                                        bool trans_b,
                                        const TensorView* bias) {
    if (!cmd_list) throw AurexException("append_grouped_gemm_bf16_l0: null cmd_list");
    int num_experts = 0, total_tokens = 0, N = 0, K = 0;
    validate_grouped_gemm(A, W, offsets, C, trans_b, bias, num_experts, total_tokens, N, K);
    if (total_tokens == 0 || num_experts == 0) return "grouped_gemm_noop";

    const bool out_f32 = (C.dtype == DType::F32);
    const bool large = use_grouped_large(total_tokens, num_experts, N, K);
    if (large) {
        if (trans_b) {
            if (out_f32) return append_grouped_gemm_impl<true, true, true>(ctx, cmd_list, A, W, offsets, C, bias, num_experts, total_tokens, N, K);
            return append_grouped_gemm_impl<true, true, false>(ctx, cmd_list, A, W, offsets, C, bias, num_experts, total_tokens, N, K);
        } else {
            if (out_f32) return append_grouped_gemm_impl<true, false, true>(ctx, cmd_list, A, W, offsets, C, bias, num_experts, total_tokens, N, K);
            return append_grouped_gemm_impl<true, false, false>(ctx, cmd_list, A, W, offsets, C, bias, num_experts, total_tokens, N, K);
        }
    }
    if (trans_b) {
        if (out_f32) return append_grouped_gemm_impl<false, true, true>(ctx, cmd_list, A, W, offsets, C, bias, num_experts, total_tokens, N, K);
        return append_grouped_gemm_impl<false, true, false>(ctx, cmd_list, A, W, offsets, C, bias, num_experts, total_tokens, N, K);
    } else {
        if (out_f32) return append_grouped_gemm_impl<false, false, true>(ctx, cmd_list, A, W, offsets, C, bias, num_experts, total_tokens, N, K);
        return append_grouped_gemm_impl<false, false, false>(ctx, cmd_list, A, W, offsets, C, bias, num_experts, total_tokens, N, K);
    }
}

std::string append_gemv_w8a16_bf16_l0(Context& ctx,
                                      ze_command_list_handle_t cmd_list,
                                      const TensorView& W_q,
                                      const TensorView& scales,
                                      const TensorView& x,
                                      const TensorView& y,
                                      int group_size,
                                      const TensorView* zero_points,
                                      const TensorView* bias) {
    if (!cmd_list) throw AurexException("append_gemv_w8a16_bf16_l0: null cmd_list");
    int N = 0, K = 0, rows = 0;
    validate_w8a16_common(W_q, scales, group_size, zero_points, bias, N, K);
    validate_w8a16_gemv_io(x, y, N, K, "append_gemv_w8a16_bf16_l0", rows);
    const int flags = make_w8a16_flags(W_q, scales, y, zero_points, bias);
    const bool is_u8 = (W_q.dtype == DType::U8);
    const bool scale_bf16 = (scales.dtype == DType::BF16);
    const bool has_zp = (is_u8 && zero_points && zero_points->valid());
    const bool zp_is_u8 = (has_zp && zero_points->dtype == DType::U8);
    const bool fast_ok = (N >= 512) && ((K & 63) == 0) &&
                         (group_size == 32 || group_size == 64 || group_size == 128) &&
                         (y.dtype == DType::BF16) && !(bias && bias->valid()) &&
                         (!has_zp || zp_is_u8) && (rows >= 1 && rows <= 4);

    if (fast_ok) {
        auto dispatch_sr = [&]<int SR>() -> std::string {
            if (is_u8 && has_zp) {
                if (scale_bf16) return append_gemv_w8a16_fast_zpu8<true, SR>(ctx, cmd_list, W_q, scales, *zero_points, x, y, N, K, group_size);
                return append_gemv_w8a16_fast_zpu8<false, SR>(ctx, cmd_list, W_q, scales, *zero_points, x, y, N, K, group_size);
            }
            if (is_u8) {
                if (scale_bf16) return append_gemv_w8a16_fast_nozp<true, true, SR>(ctx, cmd_list, W_q, scales, x, y, N, K, group_size);
                return append_gemv_w8a16_fast_nozp<true, false, SR>(ctx, cmd_list, W_q, scales, x, y, N, K, group_size);
            }
            if (scale_bf16) return append_gemv_w8a16_fast_nozp<false, true, SR>(ctx, cmd_list, W_q, scales, x, y, N, K, group_size);
            return append_gemv_w8a16_fast_nozp<false, false, SR>(ctx, cmd_list, W_q, scales, x, y, N, K, group_size);
        };
        if (rows == 1) return dispatch_sr.template operator()<1>();
        if (rows == 2) return dispatch_sr.template operator()<2>();
        if (rows == 3) return dispatch_sr.template operator()<3>();
        return dispatch_sr.template operator()<4>();
    }

    if (rows == 1) return append_gemv_w8a16_gen<1>(ctx, cmd_list, W_q, scales, zero_points, x, y, bias, N, K, group_size, 1, flags);
    if (rows == 2) return append_gemv_w8a16_gen<2>(ctx, cmd_list, W_q, scales, zero_points, x, y, bias, N, K, group_size, 2, flags);
    if (rows == 3) return append_gemv_w8a16_gen<3>(ctx, cmd_list, W_q, scales, zero_points, x, y, bias, N, K, group_size, 3, flags);
    if (rows == 4) return append_gemv_w8a16_gen<4>(ctx, cmd_list, W_q, scales, zero_points, x, y, bias, N, K, group_size, 4, flags);
    return append_gemv_w8a16_gen<0>(ctx, cmd_list, W_q, scales, zero_points, x, y, bias, N, K, group_size, rows, flags);
}

std::string append_gemm_w8a16_bf16_l0(Context& ctx,
                                      ze_command_list_handle_t cmd_list,
                                      const TensorView& A,
                                      const TensorView& W_q,
                                      const TensorView& scales,
                                      const TensorView& C,
                                      int group_size,
                                      const TensorView* zero_points,
                                      const TensorView* bias) {
    if (!cmd_list) throw AurexException("append_gemm_w8a16_bf16_l0: null cmd_list");
    int N = 0, K = 0, M = 0;
    validate_w8a16_common(W_q, scales, group_size, zero_points, bias, N, K);
    validate_w8a16_gemm_io(A, C, N, K, "append_gemm_w8a16_bf16_l0", M);
    const int flags = make_w8a16_flags(W_q, scales, C, zero_points, bias);
    const bool is_u8 = (W_q.dtype == DType::U8);
    const bool scale_bf16 = (scales.dtype == DType::BF16);
    const bool has_zp = (is_u8 && zero_points && zero_points->valid());
    const bool zp_is_u8 = (has_zp && zero_points->dtype == DType::U8);
    const bool fast_common = ((K & 63) == 0) &&
                             (group_size == 32 || group_size == 64 || group_size == 128) &&
                             (C.dtype == DType::BF16) && !(bias && bias->valid()) &&
                             (!has_zp || zp_is_u8);
    // Split unaligned M into aligned XMX fast_ok / fast64_ok head + small guarded tail (L0).
    if (fast_common && (N % kW816FBN == 0) && M > kW816FBM && (M % kW816FBM != 0)) {
        const int m_main = (M / kW816FBM) * kW816FBM;
        const int m_tail = M - m_main;
        auto A_main = TensorView::make_2d(A.data, m_main, K, DType::BF16);
        auto C_main = TensorView::make_2d(C.data, m_main, N, DType::BF16);
        auto A_tail = TensorView::make_2d(A.ptr<bf16>() + static_cast<size_t>(m_main) * K, m_tail, K, DType::BF16);
        auto C_tail = TensorView::make_2d(C.ptr<bf16>() + static_cast<size_t>(m_main) * N, m_tail, N, DType::BF16);
        auto k1 = append_gemm_w8a16_bf16_l0(ctx, cmd_list, A_main, W_q, scales, C_main, group_size, zero_points, bias);
        (void)append_gemm_w8a16_bf16_l0(ctx, cmd_list, A_tail, W_q, scales, C_tail, group_size, zero_points, bias);
        return k1;
    }
    if (fast_common && (N % kW816F64BN == 0) && M > kW816F64BM && M < kW816FBM && (M % kW816F64BM != 0)) {
        const int m_main = (M / kW816F64BM) * kW816F64BM;
        const int m_tail = M - m_main;
        auto A_main = TensorView::make_2d(A.data, m_main, K, DType::BF16);
        auto C_main = TensorView::make_2d(C.data, m_main, N, DType::BF16);
        auto A_tail = TensorView::make_2d(A.ptr<bf16>() + static_cast<size_t>(m_main) * K, m_tail, K, DType::BF16);
        auto C_tail = TensorView::make_2d(C.ptr<bf16>() + static_cast<size_t>(m_main) * N, m_tail, N, DType::BF16);
        auto k1 = append_gemm_w8a16_bf16_l0(ctx, cmd_list, A_main, W_q, scales, C_main, group_size, zero_points, bias);
        (void)append_gemm_w8a16_bf16_l0(ctx, cmd_list, A_tail, W_q, scales, C_tail, group_size, zero_points, bias);
        return k1;
    }
    const bool fast64_ok = fast_common && ((M % kW816F64BM) == 0) && ((N % kW816F64BN) == 0) &&
                           (M < 256) && ((M / kW816FBM) * (N / kW816FBN) < 32);
    const bool fast_ok = fast_common && !fast64_ok && ((M % kW816FBM) == 0) && ((N % kW816FBN) == 0);
    const bool fast256_ok = fast_common && !fast64_ok && !fast_ok &&
                            ((M % kW816F256BM) == 0) && ((N % kW816F256BN) == 0);

    if (fast64_ok) {
        const bool l2_cached_w = ((M / kW816F64BM) > 1);
        auto dispatch64 = [&]<int GsShift, bool L2CachedW>() -> std::string {
            if (is_u8 && has_zp) {
                if (scale_bf16) return append_gemm_w8a16_fast64_zpu8<true, GsShift, L2CachedW>(ctx, cmd_list, A, W_q, scales, *zero_points, C, M, N, K);
                return append_gemm_w8a16_fast64_zpu8<false, GsShift, L2CachedW>(ctx, cmd_list, A, W_q, scales, *zero_points, C, M, N, K);
            }
            if (is_u8) {
                if (scale_bf16) return append_gemm_w8a16_fast64_nozp<true, true, GsShift, L2CachedW>(ctx, cmd_list, A, W_q, scales, C, M, N, K);
                return append_gemm_w8a16_fast64_nozp<true, false, GsShift, L2CachedW>(ctx, cmd_list, A, W_q, scales, C, M, N, K);
            }
            if (scale_bf16) return append_gemm_w8a16_fast64_nozp<false, true, GsShift, L2CachedW>(ctx, cmd_list, A, W_q, scales, C, M, N, K);
            return append_gemm_w8a16_fast64_nozp<false, false, GsShift, L2CachedW>(ctx, cmd_list, A, W_q, scales, C, M, N, K);
        };
        if (group_size == 32) {
            if (l2_cached_w) return dispatch64.template operator()<5, true>();
            return dispatch64.template operator()<5, false>();
        }
        if (group_size == 64) {
            if (l2_cached_w) return dispatch64.template operator()<6, true>();
            return dispatch64.template operator()<6, false>();
        }
        if (l2_cached_w) return dispatch64.template operator()<7, true>();
        return dispatch64.template operator()<7, false>();
    }

    if (fast256_ok) {
        const bool l2_cached_w = ((M / kW816F256BM) > 1);
        auto dispatch256 = [&]<int GsShift, bool L2CachedW>() -> std::string {
            if (is_u8 && has_zp) {
                if (scale_bf16) return append_gemm_w8a16_fast256_zpu8<true, GsShift, L2CachedW>(ctx, cmd_list, A, W_q, scales, *zero_points, C, M, N, K);
                return append_gemm_w8a16_fast256_zpu8<false, GsShift, L2CachedW>(ctx, cmd_list, A, W_q, scales, *zero_points, C, M, N, K);
            }
            if (is_u8) {
                if (scale_bf16) return append_gemm_w8a16_fast256_nozp<true, true, GsShift, L2CachedW>(ctx, cmd_list, A, W_q, scales, C, M, N, K);
                return append_gemm_w8a16_fast256_nozp<true, false, GsShift, L2CachedW>(ctx, cmd_list, A, W_q, scales, C, M, N, K);
            }
            if (scale_bf16) return append_gemm_w8a16_fast256_nozp<false, true, GsShift, L2CachedW>(ctx, cmd_list, A, W_q, scales, C, M, N, K);
            return append_gemm_w8a16_fast256_nozp<false, false, GsShift, L2CachedW>(ctx, cmd_list, A, W_q, scales, C, M, N, K);
        };
        if (group_size == 32) {
            if (l2_cached_w) return dispatch256.template operator()<5, true>();
            return dispatch256.template operator()<5, false>();
        }
        if (group_size == 64) {
            if (l2_cached_w) return dispatch256.template operator()<6, true>();
            return dispatch256.template operator()<6, false>();
        }
        if (l2_cached_w) return dispatch256.template operator()<7, true>();
        return dispatch256.template operator()<7, false>();
    }

    if (fast_ok) {
        const bool l2_cached_w = ((M / kW816FBM) > 1);
        auto dispatch = [&]<int GsShift, bool L2CachedW>() -> std::string {
            if (is_u8 && has_zp) {
                if (scale_bf16) return append_gemm_w8a16_fast_zpu8<true, GsShift, L2CachedW>(ctx, cmd_list, A, W_q, scales, *zero_points, C, M, N, K);
                return append_gemm_w8a16_fast_zpu8<false, GsShift, L2CachedW>(ctx, cmd_list, A, W_q, scales, *zero_points, C, M, N, K);
            }
            if (is_u8) {
                if (scale_bf16) return append_gemm_w8a16_fast_nozp<true, true, GsShift, L2CachedW>(ctx, cmd_list, A, W_q, scales, C, M, N, K);
                return append_gemm_w8a16_fast_nozp<true, false, GsShift, L2CachedW>(ctx, cmd_list, A, W_q, scales, C, M, N, K);
            }
            if (scale_bf16) return append_gemm_w8a16_fast_nozp<false, true, GsShift, L2CachedW>(ctx, cmd_list, A, W_q, scales, C, M, N, K);
            return append_gemm_w8a16_fast_nozp<false, false, GsShift, L2CachedW>(ctx, cmd_list, A, W_q, scales, C, M, N, K);
        };
        if (group_size == 32) {
            if (l2_cached_w) return dispatch.template operator()<5, true>();
            return dispatch.template operator()<5, false>();
        }
        if (group_size == 64) {
            if (l2_cached_w) return dispatch.template operator()<6, true>();
            return dispatch.template operator()<6, false>();
        }
        if (l2_cached_w) return dispatch.template operator()<7, true>();
        return dispatch.template operator()<7, false>();
    }

    const bf16* ap = A.ptr<bf16>();
    const uint8_t* wp = static_cast<const uint8_t*>(W_q.data);
    const void* sp = scales.data;
    const void* zpp = (zero_points && zero_points->valid()) ? zero_points->data : nullptr;
    void* cp = C.data;
    const bf16* bp = (bias && bias->valid()) ? bias->ptr<bf16>() : nullptr;
    const std::string key = "gemm_w8a16_gen_dpasw";
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<GemmW8A16GeneralEsimdKernel>(ctx, key, 11).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "gq8mg arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "gq8mg arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "gq8mg arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(zpp), &zpp), "gq8mg arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "gq8mg arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(bp), &bp), "gq8mg arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(M), &M), "gq8mg arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(N), &N), "gq8mg arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(K), &K), "gq8mg arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(group_size), &group_size), "gq8mg arg9");
    ze_check(zeKernelSetArgumentValue(zk, 10, sizeof(flags), &flags), "gq8mg arg10");
    const uint32_t grid_m = static_cast<uint32_t>((M + kQ8TBM - 1) / kQ8TBM);
    const uint32_t grid_n = static_cast<uint32_t>((N + kQ8TBN - 1) / kQ8TBN);
    ze_check(zeKernelSetGroupSize(zk, kQ8TWG, 1, 1), "setGroupSize(gq8mg)");
    ze_group_count_t d{grid_m * grid_n, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(gq8mg)");
    return key;
}

std::string append_gemm_w8a8_bf16_l0(Context& ctx,
                                     ze_command_list_handle_t cmd_list,
                                     const TensorView& A_q,
                                     const TensorView& a_scales,
                                     const TensorView& W_q,
                                     const TensorView& w_scales,
                                     const TensorView& C,
                                     const TensorView* bias) {
    if (!cmd_list) throw AurexException("append_gemm_w8a8_bf16_l0: null cmd_list");
    int M = 0, N = 0, K = 0;
    validate_w8a8(A_q, a_scales, W_q, w_scales, C, bias, M, N, K);

    const bool out_f32 = (C.dtype == DType::F32);
    const int bias_mode = (!bias || !bias->valid())
                              ? 0
                              : (bias->dtype == DType::BF16 ? 1 : 2);

    auto dispatch = [&]<int BM, bool F32>() -> std::string {
        if (bias_mode == 0) return append_gemm_w8a8_fast_impl<BM, F32, 0>(ctx, cmd_list, A_q, a_scales, W_q, w_scales, C, bias, M, N, K);
        if (bias_mode == 1) return append_gemm_w8a8_fast_impl<BM, F32, 1>(ctx, cmd_list, A_q, a_scales, W_q, w_scales, C, bias, M, N, K);
        return append_gemm_w8a8_fast_impl<BM, F32, 2>(ctx, cmd_list, A_q, a_scales, W_q, w_scales, C, bias, M, N, K);
    };

    if ((M % kW88F256BM) == 0 && (N % kW88FBN) == 0 && (K % kW88FBK) == 0) {
        if (out_f32) return dispatch.template operator()<256, true>();
        return dispatch.template operator()<256, false>();
    }
    if ((M % kW88F128BM) == 0 && (N % kW88FBN) == 0 && (K % kW88FBK) == 0) {
        if (out_f32) return dispatch.template operator()<128, true>();
        return dispatch.template operator()<128, false>();
    }
    if ((M % 64) == 0 && (N % 64) == 0 && (K % kW88FBK) == 0) {
        if (out_f32) return dispatch.template operator()<64, true>();
        return dispatch.template operator()<64, false>();
    }

    int flags = 0;
    if (out_f32) flags |= kW88FlagOutF32;
    if (bias_mode == 1) flags |= kW88FlagBiasBf16;
    else if (bias_mode == 2) flags |= kW88FlagBiasF32;

    const int8_t* ap = A_q.ptr<int8_t>();
    const float* asp = a_scales.ptr<float>();
    const int8_t* wp = W_q.ptr<int8_t>();
    const float* wsp = w_scales.ptr<float>();
    void* cp = C.data;
    const void* bp = (bias && bias->valid()) ? bias->data : nullptr;
    const std::string key = "gemm_w8a8_gen_dpasw";
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<GemmW8A8GeneralEsimdKernel>(ctx, key, 10).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "w88g arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(asp), &asp), "w88g arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(wp), &wp), "w88g arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(wsp), &wsp), "w88g arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "w88g arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(bp), &bp), "w88g arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(M), &M), "w88g arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(N), &N), "w88g arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(K), &K), "w88g arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(flags), &flags), "w88g arg9");
    const uint32_t grid_m = static_cast<uint32_t>((M + kW88TBM - 1) / kW88TBM);
    const uint32_t grid_n = static_cast<uint32_t>((N + kW88TBN - 1) / kW88TBN);
    ze_check(zeKernelSetGroupSize(zk, kW88TWG, 1, 1), "setGroupSize(w88g)");
    ze_group_count_t d{grid_m * grid_n, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(w88g)");
    return key;
}

} // namespace detail

// =========================================================================
// ESIMD XMX dpas<8, GTile> QSA Sparse Prefill Attention (HeadDim = 256)
// =========================================================================
namespace {

SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 32> qsa_transpose_8x4_u32_reg(
    esimd_simd<uint32_t, 4> r0, esimd_simd<uint32_t, 4> r1,
    esimd_simd<uint32_t, 4> r2, esimd_simd<uint32_t, 4> r3,
    esimd_simd<uint32_t, 4> r4, esimd_simd<uint32_t, 4> r5,
    esimd_simd<uint32_t, 4> r6, esimd_simd<uint32_t, 4> r7) {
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
    u_lo.select<4, 2>(0) = q0; u_lo.select<4, 2>(1) = q1;
    u_hi.select<4, 2>(0) = q2; u_hi.select<4, 2>(1) = q3;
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
    return out;
}

template <bool KvIsInt8, bool HasGate, int GTile>
struct EsimdSdpaPrefillQsaD256Kernel {
    static constexpr int kWg = 4;
    static constexpr int kD = 256;
    static constexpr int kDSlice = 64; // kD / kWg
    static constexpr int kAccElems = GTile * 8;
    static constexpr int kAElems = GTile * 16;
    // Double-buffered SLM: 2 banks * 4 threads * 2 halves * (GTile * 8) floats
    static constexpr int kThreadFloats = 2 * kAccElems;
    static constexpr int kBankBytes = kWg * kThreadFloats * 4;
    static constexpr int kSlmBytes = 2 * kBankBytes;

    const bf16* Q;
    const void* K;
    const void* V;
    const float* k_scale;
    const float* v_scale;
    const bf16* gate;
    bf16* O;
    const int32_t* active_blocks;
    const int32_t* valid_counts;
    int active_blocks_stride;
    int count;
    int num_heads;
    int kv_heads;
    int max_seq_len;
    int start_pos;
    int block_topk;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int group_id = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int groups_per_row = num_heads / GTile;
        const int row = group_id / groups_per_row;
        if (row >= count) return;
        const int g_idx = group_id - row * groups_per_row;
        const int h0 = g_idx * GTile;
        const int heads_per_kv = num_heads / kv_heads;
        const int kv_head = h0 / heads_per_kv;
        const int d_base = tid * kDSlice;

        int num_active_blocks = 0;
        int tail_len = 0;
        int tail_start = 0;
        bool is_sparse = false;
        if (valid_counts != nullptr) {
            num_active_blocks = valid_counts[row * 2 + 0];
            tail_len = valid_counts[row * 2 + 1];
            if (num_active_blocks < 0) num_active_blocks = 0;
            if (tail_len < 0) tail_len = 0;
            is_sparse = (num_active_blocks >= block_topk);
            if (is_sparse) {
                if (active_blocks == nullptr || active_blocks_stride <= 0) {
                    num_active_blocks = 0;
                    is_sparse = false;
                } else if (num_active_blocks > active_blocks_stride) {
                    num_active_blocks = active_blocks_stride;
                }
            }
            tail_start = (start_pos + row + 1) - tail_len;
        } else {
            const int visible_len = start_pos + row + 1;
            const int num_complete_blocks = visible_len >> 2;
            is_sparse = (num_complete_blocks > block_topk);
            num_active_blocks = is_sparse ? block_topk : num_complete_blocks;
            tail_start = num_complete_blocks << 2;
            tail_len = visible_len - tail_start;
            if (tail_len < 0) tail_len = 0;
        }

        const int block_toks = num_active_blocks << 2;
        const int total_toks = block_toks + tail_len;

        // Load Q[GTile, 64] into 4 x dpas A-operand tiles [GTile, 16]
        esimd_simd<bf16, kAElems> Q_reg[4];
#pragma unroll
        for (int q = 0; q < GTile; ++q) {
            const size_t q_off = (static_cast<size_t>(row) * num_heads + (h0 + q)) * kD + d_base;
            esimd_simd<bf16, 64> qv = esimd::block_load<bf16, 64>(Q + q_off);
            Q_reg[0].template select<16, 1>(q * 16) = qv.template select<16, 1>(0);
            Q_reg[1].template select<16, 1>(q * 16) = qv.template select<16, 1>(16);
            Q_reg[2].template select<16, 1>(q * 16) = qv.template select<16, 1>(32);
            Q_reg[3].template select<16, 1>(q * 16) = qv.template select<16, 1>(48);
        }

        esimd_simd<float, kAccElems> O_acc[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) O_acc[nt] = 0.0f;

        esimd_simd<float, GTile> running_max(-1e30f);
        esimd_simd<float, GTile> running_sum(0.0f);

        const int32_t* my_blocks = active_blocks + static_cast<size_t>(row) * active_blocks_stride;
        const size_t kv_head_tok_base = static_cast<size_t>(kv_head) * max_seq_len;
        const size_t kv_head_elem_base = kv_head_tok_base * kD;
        const uint32_t* K_u32 = static_cast<const uint32_t*>(K);
        const bf16* V_bf16 = static_cast<const bf16*>(V);
        const int8_t* K_i8 = static_cast<const int8_t*>(K);
        const int8_t* V_i8 = static_cast<const int8_t*>(V);

        constexpr esimd::properties props_kv{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        auto load_k_u32 = [&](int tok) SYCL_ESIMD_FUNCTION -> esimd_simd<uint32_t, 32> {
            if (tok < 0 || tok >= max_seq_len) return esimd_simd<uint32_t, 32>(0u);
            const size_t elem_off = kv_head_elem_base + static_cast<size_t>(tok) * kD + d_base;
            if constexpr (KvIsInt8) {
                const float ks = k_scale[kv_head_tok_base + tok];
                esimd_simd<int8_t, 64> k8 = esimd::block_load<int8_t, 64>(K_i8 + elem_off, props_kv);
                esimd_simd<bf16, 64> kbf = esimd::convert<bf16>(esimd::convert<float>(k8) * ks);
                return kbf.template bit_cast_view<uint32_t>().read();
            } else {
                return esimd::block_load<uint32_t, 32>(K_u32 + (elem_off >> 1), props_kv);
            }
        };

        auto load_v_bf16 = [&](int tok) SYCL_ESIMD_FUNCTION -> esimd_simd<bf16, 64> {
            if (tok < 0 || tok >= max_seq_len) return esimd_simd<bf16, 64>(bf16(0.0f));
            const size_t elem_off = kv_head_elem_base + static_cast<size_t>(tok) * kD + d_base;
            if constexpr (KvIsInt8) {
                const float vs = v_scale[kv_head_tok_base + tok];
                esimd_simd<int8_t, 64> v8 = esimd::block_load<int8_t, 64>(V_i8 + elem_off, props_kv);
                return esimd::convert<bf16>(esimd::convert<float>(v8) * vs);
            } else {
                return esimd::block_load<bf16, 64>(V_bf16 + elem_off, props_kv);
            }
        };

        const esimd_simd<int, 16> iota16(0, 1);
        int parity = 0;

        for (int t0 = 0; t0 < total_toks; t0 += 16) {
            const int valid_n = (total_toks - t0) < 16 ? (total_toks - t0) : 16;
            int tok_pos[16];
            if (t0 + 16 <= block_toks) {
                const int b0 = t0 >> 2;
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const int blk = is_sparse ? my_blocks[b0 + bi] : (b0 + bi);
                    const int base_t = blk << 2;
                    tok_pos[bi * 4 + 0] = base_t + 0;
                    tok_pos[bi * 4 + 1] = base_t + 1;
                    tok_pos[bi * 4 + 2] = base_t + 2;
                    tok_pos[bi * 4 + 3] = base_t + 3;
                }
            } else {
                for (int i = 0; i < 16; ++i) {
                    const int gt = t0 + i;
                    if (gt < block_toks) {
                        const int b = gt >> 2;
                        const int blk = is_sparse ? my_blocks[b] : b;
                        tok_pos[i] = (blk << 2) + (gt & 3);
                    } else if (gt < total_toks) {
                        tok_pos[i] = tail_start + (gt - block_toks);
                    } else {
                        tok_pos[i] = -1;
                    }
                }
            }

            const int bank_off = parity * kBankBytes;

            // Phase 1: Q * K^T for tokens [0..7] and [8..15] via XMX dpas<8, GTile>
#pragma unroll
            for (int th = 0; th < 2; ++th) {
                esimd_simd<uint32_t, 32> kr[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    kr[j] = load_k_u32(tok_pos[th * 8 + j]);
                }
                esimd_simd<float, kAccElems> s_part(0.0f);
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int u0 = ks * 8;
                    esimd_simd<uint32_t, 64> B_u32;
                    B_u32.template select<32, 1>(0) = qsa_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(u0).read(),
                        kr[1].template select<4, 1>(u0).read(),
                        kr[2].template select<4, 1>(u0).read(),
                        kr[3].template select<4, 1>(u0).read(),
                        kr[4].template select<4, 1>(u0).read(),
                        kr[5].template select<4, 1>(u0).read(),
                        kr[6].template select<4, 1>(u0).read(),
                        kr[7].template select<4, 1>(u0).read());
                    B_u32.template select<32, 1>(32) = qsa_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(u0 + 4).read(),
                        kr[1].template select<4, 1>(u0 + 4).read(),
                        kr[2].template select<4, 1>(u0 + 4).read(),
                        kr[3].template select<4, 1>(u0 + 4).read(),
                        kr[4].template select<4, 1>(u0 + 4).read(),
                        kr[5].template select<4, 1>(u0 + 4).read(),
                        kr[6].template select<4, 1>(u0 + 4).read(),
                        kr[7].template select<4, 1>(u0 + 4).read());
                    esimd_simd<bf16, 128> B_bf = B_u32.template bit_cast_view<bf16>().read();
                    s_part = esimd::xmx::dpas<8, GTile, float>(s_part, B_bf, Q_reg[ks]);
                }
                esimd::slm_block_store<float, kAccElems>(
                    static_cast<uint32_t>(bank_off + (tid * kThreadFloats + th * kAccElems) * 4),
                    s_part);
            }

            // Single WG barrier per 16 tokens (double-buffered SLM)
            esimd::barrier();

            const uint32_t s_stride_bytes = static_cast<uint32_t>(kThreadFloats * 4);
            const uint32_t h1_off_bytes = static_cast<uint32_t>(kAccElems * 4);
            esimd_simd<float, kAccElems> s0 =
                esimd::slm_block_load<float, kAccElems>(bank_off + 0 * s_stride_bytes) +
                esimd::slm_block_load<float, kAccElems>(bank_off + 1 * s_stride_bytes) +
                esimd::slm_block_load<float, kAccElems>(bank_off + 2 * s_stride_bytes) +
                esimd::slm_block_load<float, kAccElems>(bank_off + 3 * s_stride_bytes);
            esimd_simd<float, kAccElems> s1 =
                esimd::slm_block_load<float, kAccElems>(bank_off + 0 * s_stride_bytes + h1_off_bytes) +
                esimd::slm_block_load<float, kAccElems>(bank_off + 1 * s_stride_bytes + h1_off_bytes) +
                esimd::slm_block_load<float, kAccElems>(bank_off + 2 * s_stride_bytes + h1_off_bytes) +
                esimd::slm_block_load<float, kAccElems>(bank_off + 3 * s_stride_bytes + h1_off_bytes);

            // Phase 2: Online Softmax across 16 tokens -> P_a [GTile, 16] BF16
            esimd_simd<bf16, kAElems> P_a;
            const esimd::simd_mask<16> invalid_mask = (iota16 >= valid_n);
#pragma unroll
            for (int q = 0; q < GTile; ++q) {
                esimd_simd<float, 16> sc;
                sc.template select<8, 1>(0) = s0.template select<8, 1>(q * 8) * scale;
                sc.template select<8, 1>(8) = s1.template select<8, 1>(q * 8) * scale;
                if (valid_n < 16) {
                    sc.merge(-1e30f, invalid_mask);
                }
                const float tile_max = esimd::hmax<float>(sc);
                const float prev_max = float(running_max[q]);
                const float new_max = (tile_max > prev_max) ? tile_max : prev_max;
                const float rescale = (prev_max <= -1e20f) ? 0.0f : esimd::exp(prev_max - new_max);
                esimd_simd<float, 16> diff = sc - new_max;
                diff = esimd::max<float>(diff, -88.0f);
                esimd_simd<float, 16> pf = esimd::exp(diff);
                if (valid_n < 16) {
                    pf.merge(0.0f, invalid_mask);
                }
                running_sum[q] = float(running_sum[q]) * rescale + esimd::reduce<float>(pf, std::plus<>{});
                running_max[q] = new_max;
                P_a.template select<16, 1>(q * 16) = esimd::convert<bf16>(pf);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    O_acc[nt].template select<8, 1>(q * 8) *= rescale;
                }
            }

            // Phase 3: P * V via 8 x XMX dpas<8, GTile>
            esimd_simd<bf16, 128> B_v[8];
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                esimd_simd<bf16, 64> ve = load_v_bf16(tok_pos[kp * 2 + 0]);
                esimd_simd<bf16, 64> vo = load_v_bf16(tok_pos[kp * 2 + 1]);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    B_v[nt].template select<8, 2>(kp * 16 + 0) = ve.template select<8, 1>(nt * 8);
                    B_v[nt].template select<8, 2>(kp * 16 + 1) = vo.template select<8, 1>(nt * 8);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                O_acc[nt] = esimd::xmx::dpas<8, GTile, float>(O_acc[nt], B_v[nt], P_a);
            }

            parity ^= 1;
        }

        // Write normalized (+ optional sigmoid-gated) BF16 output
#pragma unroll
        for (int q = 0; q < GTile; ++q) {
            const float rsum = float(running_sum[q]);
            const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
            esimd_simd<bf16, 64> out_bf;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                out_bf.template select<8, 1>(nt * 8) =
                    esimd::convert<bf16>(O_acc[nt].template select<8, 1>(q * 8) * inv_sum);
            }
            const size_t out_off = (static_cast<size_t>(row) * num_heads + (h0 + q)) * kD + d_base;
            if constexpr (HasGate) {
                esimd_simd<float, 64> gv = esimd::convert<float>(esimd::block_load<bf16, 64>(gate + out_off));
                esimd_simd<float, 64> sig = 1.0f / (1.0f + esimd::exp(-gv));
                out_bf = esimd::convert<bf16>(esimd::convert<float>(out_bf) * sig);
            }
            esimd::block_store<bf16, 64>(O + out_off, out_bf);
        }
    }
};

} // namespace

void sdpa_prefill_qsa_d256_bf16(
    Context& ctx,
    const bf16* Q,
    const void* K,
    const void* V,
    DType kv_dtype,
    const float* k_scale,
    const float* v_scale,
    const bf16* gate_z,
    bf16* O,
    const int32_t* active_blocks,
    int active_blocks_stride,
    const int32_t* valid_counts,
    int count,
    int num_heads,
    int kv_heads,
    int max_seq_len,
    int start_pos,
    int block_topk,
    float scale) {
    if (count <= 0) return;
    if (!Q || !K || !V || !O || num_heads <= 0 || kv_heads <= 0 ||
        (num_heads % kv_heads) != 0 || max_seq_len <= 0 ||
        start_pos < 0 || start_pos > max_seq_len || count > max_seq_len - start_pos ||
        block_topk < 0) {
        throw AurexException("sdpa_prefill_qsa_d256_bf16 invalid arguments");
    }
    const bool may_be_sparse =
        (valid_counts != nullptr) || (((start_pos + count) >> 2) > block_topk);
    if (may_be_sparse && (!active_blocks || active_blocks_stride < block_topk)) {
        throw AurexException("sdpa_prefill_qsa_d256_bf16 requires active_blocks with active_blocks_stride >= block_topk for sparse prefill");
    }
    if (active_blocks && active_blocks_stride < 0) {
        throw AurexException("sdpa_prefill_qsa_d256_bf16 requires non-negative active_blocks_stride");
    }
    const int heads_per_kv = num_heads / kv_heads;
    if ((heads_per_kv % 4) != 0) {
        throw AurexException("sdpa_prefill_qsa_d256_bf16 requires heads_per_kv % 4 == 0");
    }
    const bool kv_int8 = (kv_dtype == DType::I8);
    if (!kv_int8 && kv_dtype != DType::BF16) {
        throw AurexException("sdpa_prefill_qsa_d256_bf16 supports BF16 or I8 KV");
    }
    if (kv_int8 && (!k_scale || !v_scale)) {
        throw AurexException("sdpa_prefill_qsa_d256_bf16 I8 KV requires k_scale and v_scale");
    }
    const bool use_g8 = ((heads_per_kv % 8) == 0);
    const bool has_gate = (gate_z != nullptr);

    auto launch = [&]<bool I8, bool HG, int GT>() {
        const int groups_per_row = num_heads / GT;
        const size_t num_groups = static_cast<size_t>(count) * groups_per_row;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(num_groups * 4), sycl::range<1>(4)),
            EsimdSdpaPrefillQsaD256Kernel<I8, HG, GT>{
                Q, K, V, k_scale, v_scale, gate_z, O,
                active_blocks, valid_counts, active_blocks_stride,
                count, num_heads, kv_heads, max_seq_len, start_pos, block_topk, scale});
    };

    if (use_g8) {
        if (kv_int8) {
            if (has_gate) launch.template operator()<true, true, 8>();
            else          launch.template operator()<true, false, 8>();
        } else {
            if (has_gate) launch.template operator()<false, true, 8>();
            else          launch.template operator()<false, false, 8>();
        }
    } else {
        if (kv_int8) {
            if (has_gate) launch.template operator()<true, true, 4>();
            else          launch.template operator()<true, false, 4>();
        } else {
            if (has_gate) launch.template operator()<false, true, 4>();
            else          launch.template operator()<false, false, 4>();
        }
    }
}

// =========================================================================
// ESIMD XMX dpas<8,8> Gated DeltaNet Chunk Scan (D=128, T=16, P=386)
// =========================================================================
namespace {

struct EsimdGdnChunkScanXmxKernel {
    static constexpr int kD = 128;
    static constexpr int kT = 16;
    static constexpr int kP = 3 * kD + 2; // 386
    static constexpr int kWg = 16;
    static constexpr int kVCols = kD / kWg; // 8

    const float* p;
    float* state;
    float* raw;
    int heads;
    int count;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kQtOff    = 0;      // 16 * 128 * 4 = 8192 B (FP32 Q)
        constexpr int kKtOff    = 8192;   // 16 * 128 * 4 = 8192 B (FP32 K)
        constexpr int kQtBfOff  = 16384;  // 16 * 128 * 2 = 4096 B (BF16 Q [16][128])
        constexpr int kKtBfOff  = 20480;  // 16 * 128 * 2 = 4096 B (BF16 K [16][128])
        constexpr int kKtTBfOff = 24576;  // 128 * 16 * 2 = 4096 B (BF16 K^T [128][16])
        constexpr int kLOff     = 28672;  // 16 * 16 * 4  = 1024 B
        constexpr int kQkOff    = 29696;  // 16 * 16 * 4  = 1024 B
        constexpr int kAOff     = 30720;  // 16 * 4       = 64 B
        constexpr int kBOff     = 30784;  // 16 * 4       = 64 B
        constexpr int kSlmBytes = 30848;
        esimd::slm_init<kSlmBytes>();

        const int h = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int v0 = tid * kVCols;

        float* col_base = state + static_cast<size_t>(h) * kD * kD + v0;

        esimd_simd<float, kVCols> s0[32], s1[32], s2[32], s3[32];
        for (int u = 0; u < 32; ++u) {
            s0[u] = esimd::block_load<float, kVCols>(col_base + static_cast<size_t>(0 + u) * kD);
            s1[u] = esimd::block_load<float, kVCols>(col_base + static_cast<size_t>(32 + u) * kD);
            s2[u] = esimd::block_load<float, kVCols>(col_base + static_cast<size_t>(64 + u) * kD);
            s3[u] = esimd::block_load<float, kVCols>(col_base + static_cast<size_t>(96 + u) * kD);
        }

        const size_t row_stride = static_cast<size_t>(heads) * kP;
        const size_t out_row_stride = static_cast<size_t>(heads) * kD;

        for (int start = 0; start < count; start += kT) {
            const int n = (count - start) < kT ? (count - start) : kT;
            const float* base = p + static_cast<size_t>(start) * row_stride + static_cast<size_t>(h) * kP;

            if (tid < n) {
                const float* r = base + static_cast<size_t>(tid) * row_stride;
                constexpr esimd::properties props_p8{esimd::alignment<8>};
#pragma unroll
                for (int c = 0; c < kD; c += 16) {
                    esimd_simd<float, 16> qv = esimd::block_load<float, 16>(r + c, props_p8);
                    esimd_simd<float, 16> kv = esimd::block_load<float, 16>(r + kD + c, props_p8);
                    esimd::slm_block_store<float, 16>(kQtOff + (tid * kD + c) * 4, qv);
                    esimd::slm_block_store<float, 16>(kKtOff + (tid * kD + c) * 4, kv);
                    esimd::slm_block_store<bf16, 16>(kQtBfOff + (tid * kD + c) * 2, esimd::convert<bf16>(qv));
                    esimd::slm_block_store<bf16, 16>(kKtBfOff + (tid * kD + c) * 2, esimd::convert<bf16>(kv));
                }
                esimd::slm_scalar_store<float>(kAOff + tid * 4, r[3 * kD + 1]);
                esimd::slm_scalar_store<float>(kBOff + tid * 4, r[3 * kD]);
            } else {
                esimd_simd<float, 16> zf(0.0f);
                esimd_simd<bf16, 16> zb(bf16(0.0f));
#pragma unroll
                for (int c = 0; c < kD; c += 16) {
                    esimd::slm_block_store<float, 16>(kQtOff + (tid * kD + c) * 4, zf);
                    esimd::slm_block_store<float, 16>(kKtOff + (tid * kD + c) * 4, zf);
                    esimd::slm_block_store<bf16, 16>(kQtBfOff + (tid * kD + c) * 2, zb);
                    esimd::slm_block_store<bf16, 16>(kKtBfOff + (tid * kD + c) * 2, zb);
                }
                esimd::slm_scalar_store<float>(kAOff + tid * 4, 1.0f);
                esimd::slm_scalar_store<float>(kBOff + tid * 4, 0.0f);
            }
            esimd::barrier();

            esimd_simd<float, 16> av = esimd::slm_block_load<float, 16>(kAOff);
            esimd_simd<float, 16> bv = esimd::slm_block_load<float, 16>(kBOff);

            esimd_simd<float, 16> pref;
            float prod = 1.0f;
#pragma unroll
            for (int t = 0; t < kT; ++t) {
                prod *= float(av[t]);
                pref[t] = prod;
            }
            const float dec = prod;

            esimd_simd<float, 16> tail_rat(1.0f);
            {
                float r = 1.0f;
                for (int t = n - 1; t >= 0; --t) {
                    tail_rat[t] = r;
                    r *= float(av[t]);
                }
            }

            // Build BF16 K^T [128][16] in SLM (thread tid owns 8 rows: tid*8..tid*8+7)
            {
                esimd_simd<bf16, 128> kt_rows;
#pragma unroll
                for (int t = 0; t < kT; ++t) {
                    esimd_simd<bf16, 8> col = esimd::slm_block_load<bf16, 8>(kKtBfOff + (t * kD + tid * 8) * 2);
#pragma unroll
                    for (int u = 0; u < 8; ++u) kt_rows[u * 16 + t] = col[u];
                }
                esimd::slm_block_store<bf16, 64>(kKtTBfOff + tid * 256, kt_rows.template select<64, 1>(0).read());
                esimd::slm_block_store<bf16, 64>(kKtTBfOff + tid * 256 + 128, kt_rows.template select<64, 1>(64).read());
            }

            // Exact FP32 triangular Gram matrix (K*K^T and Q*K^T) with O(T) backward decay ratio
            {
                esimd_simd<float, 16> l_row(0.0f);
                esimd_simd<float, 16> qk_row(0.0f);
                if (tid < n) {
                    esimd_simd<float, 32> qi0 = esimd::slm_block_load<float, 32>(kQtOff + (tid * kD + 0) * 4);
                    esimd_simd<float, 32> qi1 = esimd::slm_block_load<float, 32>(kQtOff + (tid * kD + 32) * 4);
                    esimd_simd<float, 32> qi2 = esimd::slm_block_load<float, 32>(kQtOff + (tid * kD + 64) * 4);
                    esimd_simd<float, 32> qi3 = esimd::slm_block_load<float, 32>(kQtOff + (tid * kD + 96) * 4);
                    esimd_simd<float, 32> ki0 = esimd::slm_block_load<float, 32>(kKtOff + (tid * kD + 0) * 4);
                    esimd_simd<float, 32> ki1 = esimd::slm_block_load<float, 32>(kKtOff + (tid * kD + 32) * 4);
                    esimd_simd<float, 32> ki2 = esimd::slm_block_load<float, 32>(kKtOff + (tid * kD + 64) * 4);
                    esimd_simd<float, 32> ki3 = esimd::slm_block_load<float, 32>(kKtOff + (tid * kD + 96) * 4);
                    const float bi = float(bv[tid]);
                    float ratio = 1.0f;
                    for (int j = tid; j >= 0; --j) {
                        esimd_simd<float, 32> kj0 = esimd::slm_block_load<float, 32>(kKtOff + (j * kD + 0) * 4);
                        esimd_simd<float, 32> kj1 = esimd::slm_block_load<float, 32>(kKtOff + (j * kD + 32) * 4);
                        esimd_simd<float, 32> kj2 = esimd::slm_block_load<float, 32>(kKtOff + (j * kD + 64) * 4);
                        esimd_simd<float, 32> kj3 = esimd::slm_block_load<float, 32>(kKtOff + (j * kD + 96) * 4);
                        esimd_simd<float, 32> kks = ki0 * kj0 + ki1 * kj1 + ki2 * kj2 + ki3 * kj3;
                        esimd_simd<float, 32> qks = qi0 * kj0 + qi1 * kj1 + qi2 * kj2 + qi3 * kj3;
                        const float kk = esimd::reduce<float>(kks, std::plus<>{});
                        const float qk = esimd::reduce<float>(qks, std::plus<>{});
                        if (j < tid) l_row[j] = bi * ratio * kk;
                        qk_row[j] = ratio * qk;
                        ratio *= float(av[j]);
                    }
                }
                esimd::slm_block_store<float, 16>(kLOff + tid * 64, l_row);
                esimd::slm_block_store<float, 16>(kQkOff + tid * 64, qk_row);
            }
            esimd::barrier();

            // XMX dpas<8,8> projection: d = K * S ([16,128]x[128,8]), qs = Q * S ([16,128]x[128,8])
            esimd_simd<float, 64> d_lo(0.0f), d_hi(0.0f), qs_lo(0.0f), qs_hi(0.0f);
            auto project_quarter_xmx = [&](esimd_simd<float, kVCols>* sb, int j_base) SYCL_ESIMD_FUNCTION {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int j0 = j_base + sub * 16;
                    const int s_off = sub * 16;
                    esimd_simd<bf16, 128> B_s;
#pragma unroll
                    for (int kp = 0; kp < 8; ++kp) {
                        B_s.template select<8, 2>(kp * 16 + 0) = esimd::convert<bf16>(sb[s_off + kp * 2 + 0]);
                        B_s.template select<8, 2>(kp * 16 + 1) = esimd::convert<bf16>(sb[s_off + kp * 2 + 1]);
                    }
                    esimd_simd<bf16, 128> A0, A1;
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        A0.template select<16, 1>(t * 16) = esimd::slm_block_load<bf16, 16>(kKtBfOff + (t * kD + j0) * 2);
                        A1.template select<16, 1>(t * 16) = esimd::slm_block_load<bf16, 16>(kKtBfOff + ((t + 8) * kD + j0) * 2);
                    }
                    d_lo = esimd::xmx::dpas<8, 8, float>(d_lo, B_s, A0);
                    d_hi = esimd::xmx::dpas<8, 8, float>(d_hi, B_s, A1);
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        A0.template select<16, 1>(t * 16) = esimd::slm_block_load<bf16, 16>(kQtBfOff + (t * kD + j0) * 2);
                        A1.template select<16, 1>(t * 16) = esimd::slm_block_load<bf16, 16>(kQtBfOff + ((t + 8) * kD + j0) * 2);
                    }
                    qs_lo = esimd::xmx::dpas<8, 8, float>(qs_lo, B_s, A0);
                    qs_hi = esimd::xmx::dpas<8, 8, float>(qs_hi, B_s, A1);
                }
            };
            project_quarter_xmx(s0, 0);
            project_quarter_xmx(s1, 32);
            project_quarter_xmx(s2, 64);
            project_quarter_xmx(s3, 96);

            esimd_simd<float, kVCols> d_reg[kT];
            esimd_simd<float, kVCols> qs_reg[kT];
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                d_reg[t] = d_lo.template select<8, 1>(t * 8).read();
                d_reg[t + 8] = d_hi.template select<8, 1>(t * 8).read();
                qs_reg[t] = qs_lo.template select<8, 1>(t * 8).read();
                qs_reg[t + 8] = qs_hi.template select<8, 1>(t * 8).read();
            }

            // Exact FP32 WY triangular solve
#pragma unroll
            for (int t = 0; t < kT; ++t) {
                esimd_simd<float, kVCols> val(0.0f);
                if (t < n) {
                    constexpr esimd::properties props_p8{esimd::alignment<8>};
                    val = esimd::block_load<float, kVCols>(
                        base + static_cast<size_t>(t) * row_stride + 2 * kD + v0, props_p8);
                }
                esimd_simd<float, kVCols> dv = float(bv[t]) * (val - float(pref[t]) * d_reg[t]);
                if (t > 0) {
                    esimd_simd<float, 16> lrow = esimd::slm_block_load<float, 16>(kLOff + t * 64);
#pragma unroll
                    for (int j = 0; j < t; ++j) {
                        dv -= float(lrow[j]) * d_reg[j];
                    }
                }
                d_reg[t] = dv;
            }

            // Write FP32 raw outputs
#pragma unroll
            for (int m = 0; m < kT; ++m) {
                if (m < n) {
                    esimd_simd<float, 16> qkrow = esimd::slm_block_load<float, 16>(kQkOff + m * 64);
                    esimd_simd<float, kVCols> sum(0.0f);
#pragma unroll
                    for (int t = 0; t <= m; ++t) {
                        sum += float(qkrow[t]) * d_reg[t];
                    }
                    esimd::block_store<float, kVCols>(
                        raw + static_cast<size_t>(start + m) * out_row_stride + static_cast<size_t>(h) * kD + v0,
                        sum + float(pref[m]) * qs_reg[m]);
                }
            }

            // XMX dpas<8,8> state update: S = dec * S + K^T * (tail_rat * D)
            esimd_simd<bf16, 128> B_d;
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                B_d.template select<8, 2>(kp * 16 + 0) = esimd::convert<bf16>(d_reg[kp * 2 + 0] * float(tail_rat[kp * 2 + 0]));
                B_d.template select<8, 2>(kp * 16 + 1) = esimd::convert<bf16>(d_reg[kp * 2 + 1] * float(tail_rat[kp * 2 + 1]));
            }
            auto update_quarter_xmx = [&](esimd_simd<float, kVCols>* sb, int j_base) SYCL_ESIMD_FUNCTION {
#pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    const int r0 = blk * 8;
                    const int j0 = j_base + r0;
                    esimd_simd<bf16, 128> A_kt;
                    A_kt.template select<64, 1>(0)  = esimd::slm_block_load<bf16, 64>(kKtTBfOff + j0 * 32);
                    A_kt.template select<64, 1>(64) = esimd::slm_block_load<bf16, 64>(kKtTBfOff + j0 * 32 + 128);
                    esimd_simd<float, 64> acc;
#pragma unroll
                    for (int u = 0; u < 8; ++u) acc.template select<8, 1>(u * 8) = sb[r0 + u] * dec;
                    acc = esimd::xmx::dpas<8, 8, float>(acc, B_d, A_kt);
#pragma unroll
                    for (int u = 0; u < 8; ++u) sb[r0 + u] = acc.template select<8, 1>(u * 8).read();
                }
            };
            update_quarter_xmx(s0, 0);
            update_quarter_xmx(s1, 32);
            update_quarter_xmx(s2, 64);
            update_quarter_xmx(s3, 96);
            esimd::barrier();
        }

        for (int u = 0; u < 32; ++u) {
            esimd::block_store<float, kVCols>(col_base + static_cast<size_t>(0 + u) * kD, s0[u]);
            esimd::block_store<float, kVCols>(col_base + static_cast<size_t>(32 + u) * kD, s1[u]);
            esimd::block_store<float, kVCols>(col_base + static_cast<size_t>(64 + u) * kD, s2[u]);
            esimd::block_store<float, kVCols>(col_base + static_cast<size_t>(96 + u) * kD, s3[u]);
        }
    }
};

} // namespace

void gdn_chunk_scan_xmx_f32(
    Context& ctx,
    const TensorView& prepared,
    const TensorView& state,
    const TensorView& raw_out,
    int heads,
    int count) {
    if (count <= 0) return;
    constexpr int kD = EsimdGdnChunkScanXmxKernel::kD;
    constexpr int kP = EsimdGdnChunkScanXmxKernel::kP;
    constexpr int kWg = EsimdGdnChunkScanXmxKernel::kWg;
    if (!prepared.valid() || !state.valid() || !raw_out.valid() ||
        prepared.dtype != DType::F32 || state.dtype != DType::F32 || raw_out.dtype != DType::F32 ||
        heads <= 0 ||
        prepared.numel() < static_cast<int64_t>(count) * heads * kP ||
        state.numel() < static_cast<int64_t>(heads) * kD * kD ||
        raw_out.numel() < static_cast<int64_t>(count) * heads * kD ||
        ((reinterpret_cast<uintptr_t>(prepared.data) & 7u) != 0) ||
        ((reinterpret_cast<uintptr_t>(state.data) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(raw_out.data) & 15u) != 0)) {
        throw AurexException("gdn_chunk_scan_xmx_f32 invalid tensor arguments or alignment");
    }
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(heads) * kWg), sycl::range<1>(kWg)),
        EsimdGdnChunkScanXmxKernel{
            prepared.ptr<float>(), state.ptr<float>(), raw_out.ptr<float>(), heads, count});
}

} // namespace aurex
