#include "aurex/ops_hc_moe.hpp"
#include "internal/kernel_registry.hpp"
#include "internal/esimd_sync.hpp"

#include <sycl/ext/intel/esimd.hpp>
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

namespace l0 {

using aurex::internal::reduce_simd32;

// =========================================================================
// 5. Long-Context 262K QSA Indexer L0 ESIMD Kernels
// =========================================================================

namespace {

template <bool HasQ>
SYCL_ESIMD_FUNCTION inline void run_qsa_prepare_compress(
    sycl::nd_item<1> it,
    const bf16* in_qk_or_k,
    const bf16* q_norm_w, const bf16* k_norm_w,
    bf16* indexer_k, bf16* compressed_k, bf16* q_out,
    const GraphControl* ctrl,
    int rows, float theta, int tail_only) {
    // 1 WG x 32 threads; thread tid handles dims {tid, tid+32, tid+64, tid+96}.
    constexpr int kSlmBytes = 128; // 32 floats for sum_sq reduction
    esimd::slm_init<kSlmBytes>();
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int d0 = tid;
    const int d1 = tid + 32;
    const int d2 = tid + 64;
    const int d3 = tid + 96;

    const float freq = esimd::exp2(-esimd::log2(theta) * (static_cast<float>(2 * tid) / 64.0f));
    const float kn0 = static_cast<float>(k_norm_w[d0]);
    const float kn1 = static_cast<float>(k_norm_w[d1]);
    const float kn2 = static_cast<float>(k_norm_w[d2]);
    const float kn3 = static_cast<float>(k_norm_w[d3]);

    const int start_step = ctrl[0].step;
    const int base_tok = tail_only ? ((start_step >> 2) << 2) : 0;

    if constexpr (HasQ) {
        const float qn0 = static_cast<float>(q_norm_w[d0]);
        const float qn1 = static_cast<float>(q_norm_w[d1]);
        const float qn2 = static_cast<float>(q_norm_w[d2]);
        const float qn3 = static_cast<float>(q_norm_w[d3]);

        for (int r = 0; r < rows; ++r) {
            const int step = ctrl[r].step;
            const float angle = static_cast<float>(step + ctrl[r].reserved0) * freq;
            const float c = esimd::cos(angle);
            const float s = esimd::sin(angle);
            const bf16* row_in = in_qk_or_k + static_cast<size_t>(r) * 640u;
            bf16* row_q_out = q_out + static_cast<size_t>(r) * 512u;

            for (int h = 0; h < 4; ++h) {
                const bf16* h_in = row_in + h * 128;
                const float v0 = static_cast<float>(h_in[d0]);
                const float v1 = static_cast<float>(h_in[d1]);
                const float v2 = static_cast<float>(h_in[d2]);
                const float v3 = static_cast<float>(h_in[d3]);
                const float psum = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid * 4), psum);
                esimd::barrier();
                const float tot_sq = reduce_simd32(esimd::slm_block_load<float, 32>(0u));
                const float inv_rms = 1.0f / esimd::sqrt(tot_sq / 128.0f + 1e-6f);
                const float n0 = (v0 * inv_rms) * qn0;
                const float n1 = (v1 * inv_rms) * qn1;
                const float n2 = (v2 * inv_rms) * qn2;
                const float n3 = (v3 * inv_rms) * qn3;
                bf16* h_out = row_q_out + h * 128;
                h_out[d0] = bf16(n0 * c - n1 * s);
                h_out[d1] = bf16(n1 * c + n0 * s);
                h_out[d2] = bf16(n2);
                h_out[d3] = bf16(n3);
                esimd::barrier();
            }

            const bf16* k_in = row_in + 512;
            bf16* k_dst = indexer_k + static_cast<size_t>(step - base_tok) * 128u;
            k_dst[d0] = k_in[d0];
            k_dst[d1] = k_in[d1];
            k_dst[d2] = k_in[d2];
            k_dst[d3] = k_in[d3];
        }
    } else {
        for (int r = 0; r < rows; ++r) {
            const int step = ctrl[r].step;
            const bf16* k_in = in_qk_or_k + static_cast<size_t>(r) * 128u;
            bf16* k_dst = indexer_k + static_cast<size_t>(step - base_tok) * 128u;
            k_dst[d0] = k_in[d0];
            k_dst[d1] = k_in[d1];
            k_dst[d2] = k_in[d2];
            k_dst[d3] = k_in[d3];
        }
    }
    esimd::barrier();

    const int start_blk = start_step >> 2;
    const int end_len = ctrl[rows - 1].step + 1;
    const int end_blk = end_len >> 2;
    if (end_blk > start_blk) {
        const int b = start_blk;
        const int src_b = tail_only ? 0 : b;
        const bf16* kb0 = indexer_k + static_cast<size_t>(src_b * 4 + 0) * 128u;
        const bf16* kb1 = indexer_k + static_cast<size_t>(src_b * 4 + 1) * 128u;
        const bf16* kb2 = indexer_k + static_cast<size_t>(src_b * 4 + 2) * 128u;
        const bf16* kb3 = indexer_k + static_cast<size_t>(src_b * 4 + 3) * 128u;

        auto pool = [&](int d) SYCL_ESIMD_FUNCTION -> float {
            const float avg = (static_cast<float>(kb0[d]) + static_cast<float>(kb1[d]) +
                               static_cast<float>(kb2[d]) + static_cast<float>(kb3[d])) * 0.25f;
            return static_cast<float>(bf16(avg));
        };
        const float p0 = pool(d0);
        const float p1 = pool(d1);
        const float p2 = pool(d2);
        const float p3 = pool(d3);
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid * 4), p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3);
        esimd::barrier();
        const float tot_sq = reduce_simd32(esimd::slm_block_load<float, 32>(0u));
        const float inv_rms = 1.0f / esimd::sqrt(tot_sq / 128.0f + 1e-6f);
        const float n0 = (p0 * inv_rms) * kn0;
        const float n1 = (p1 * inv_rms) * kn1;
        const float n2 = (p2 * inv_rms) * kn2;
        const float n3 = (p3 * inv_rms) * kn3;

        // The caller enters only once the whole four-token block is in the text suffix.
        const float angle = static_cast<float>(4 * b + ctrl[0].reserved0) * freq;
        const float c = esimd::cos(angle);
        const float s = esimd::sin(angle);
        bf16* c_dst = compressed_k + static_cast<size_t>(b) * 128u;
        c_dst[d0] = bf16(n0 * c - n1 * s);
        c_dst[d1] = bf16(n1 * c + n0 * s);
        c_dst[d2] = bf16(n2);
        c_dst[d3] = bf16(n3);

        if (tail_only) {
            const int rem_out = end_len & 3;
            if (rem_out > 0) {
                esimd::barrier();
                for (int t = 0; t < rem_out; ++t) {
                    const bf16* src_t = indexer_k + static_cast<size_t>(4 + t) * 128u;
                    bf16* dst_t = indexer_k + static_cast<size_t>(t) * 128u;
                    dst_t[d0] = src_t[d0];
                    dst_t[d1] = src_t[d1];
                    dst_t[d2] = src_t[d2];
                    dst_t[d3] = src_t[d3];
                }
            }
        }
    }
}

struct EsimdQsaPrepareQCompressKKernel {
    static constexpr int kWg = 32;
    const bf16* indexer_qk;
    const bf16* q_norm_w;
    const bf16* k_norm_w;
    bf16* indexer_k;
    bf16* compressed_k;
    bf16* q_out;
    const GraphControl* ctrl;
    int rows;
    float theta;
    int tail_only;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        run_qsa_prepare_compress<true>(
            it, indexer_qk, q_norm_w, k_norm_w, indexer_k, compressed_k, q_out,
            ctrl, rows, theta, tail_only);
    }
};

struct EsimdQsaCacheCompressKOnlyKernel {
    static constexpr int kWg = 32;
    const bf16* indexer_k_in;
    const bf16* k_norm_w;
    bf16* indexer_k;
    bf16* compressed_k;
    const GraphControl* ctrl;
    int rows;
    float theta;
    int tail_only;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        run_qsa_prepare_compress<false>(
            it, indexer_k_in, nullptr, k_norm_w, indexer_k, compressed_k, nullptr,
            ctrl, rows, theta, tail_only);
    }
};

// Zero-Atomic Multi-Row QSA Compressed-K Scorer + 256-Bin (12-bit precision) Per-WG Histogram.
// 64 WGs x 32 threads: reads compressed_k ONCE across rows=1..4 with L2::uncached (zero L2 thrashing).
// Each thread maintains a private 256-bin uint16 histogram in SLM (32*256*2B = 16 KB, zero atomics!),
// then reduces per-WG to 256 uint16s written coalesced to wg_hist[wg][r][0..255] (32 KB/row in L2).
struct EsimdQsaScoreHistCompressedKKernel {
    static constexpr int kWg = 32;
    static constexpr int kBins = 256;
    static constexpr int kMaxRows = 4;
    static constexpr int kQSlmBytes = kMaxRows * 4 * 128 * 4;      // 8 KB
    static constexpr uint32_t kHistSlmOff = kQSlmBytes;            // 32 * 256 * 2 = 16 KB (reused per row!)
    static constexpr int kSlmBytes = kQSlmBytes + kWg * kBins * 2; // 24 KB total

    const bf16* indexer_q;
    const bf16* compressed_k;
    float* scores_buf;
    uint16_t* wg_hist;
    const GraphControl* ctrl;
    int rows;
    int score_stride;
    int block_topk;
    int total_wgs;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());

        int n_blocks_row[kMaxRows];
        int max_n_blocks = 0;
        bool any_sparse = false;
#pragma unroll
        for (int r = 0; r < kMaxRows; ++r) {
            if (r < rows) {
                const int nb = ctrl[r].seq_len >> 2;
                n_blocks_row[r] = nb;
                if (nb > block_topk) {
                    any_sparse = true;
                    if (nb > max_n_blocks) max_n_blocks = nb;
                }
            } else {
                n_blocks_row[r] = 0;
            }
        }
        if (!any_sparse) return;

        // 1. Load Q[0..rows-1, 4, 128] into SLM as F32.
        const int q_chunks = rows * 16;
        for (int i = tid; i < q_chunks; i += kWg) {
            esimd_simd<bf16, 32> qv = esimd::block_load<bf16, 32>(indexer_q + static_cast<size_t>(i) * 32u);
            esimd::slm_block_store<float, 32>(static_cast<uint32_t>(i * 128), esimd::convert<float>(qv));
        }

        // For rows==1, accumulate private 256-bin uint16 hist directly in SLM during scoring (zero extra pass!).
        // For rows>1, zero per-row hist after scoring or use rows==1 fast path; here for simplicity zero hist for row 0
        // and for rows>1 accumulate all rows by looping over r (or 4*256 uint16 per thread? 32*1024*2B = 64KB too big).
        // Even better: use 16 threads/WG x 128 WGs -> 16 * 4 * 256 * 2B = 32KB! Wait: for rows==1 (95% of decode),
        // 32 threads x 256 x 2B = 16KB; for rows>1, we store row 0..3 hist in 2nd tiny loop over scores? No, 16 threads x 4 rows fits in 32KB!
        // Let us zero row 0 hist now, and if rows > 1 compute bins for rows 1..3 cleanly via a tiny register/L2 pass at end!
        {
            esimd_simd<uint32_t, 32> z32(0u);
            // 32 * 256 * 2 B = 16384 B = 4096 uint32_t -> 128 uint32_t per thread (4 block_stores)
            const uint32_t my_base = kHistSlmOff + static_cast<uint32_t>(tid * 512);
            esimd::slm_block_store<uint32_t, 32>(my_base + 0u, z32);
            esimd::slm_block_store<uint32_t, 32>(my_base + 128u, z32);
            esimd::slm_block_store<uint32_t, 32>(my_base + 256u, z32);
            esimd::slm_block_store<uint32_t, 32>(my_base + 384u, z32);
        }
        esimd::barrier();

        constexpr float kInvSqrt128 = 0.08838834764831845f;
        constexpr esimd::properties props_ck{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};

        const uint32_t my_hist_base = kHistSlmOff + static_cast<uint32_t>(tid * 512);
        const int stride_b = total_wgs * kWg;
        for (int b = wg * kWg + tid; b < max_n_blocks; b += stride_b) {
            const bf16* ck = compressed_k + static_cast<size_t>(b) * 128u;
            esimd_simd<float, 32> kv0 = esimd::convert<float>(esimd::block_load<bf16, 32>(ck + 0, props_ck));
            esimd_simd<float, 32> kv1 = esimd::convert<float>(esimd::block_load<bf16, 32>(ck + 32, props_ck));
            esimd_simd<float, 32> kv2 = esimd::convert<float>(esimd::block_load<bf16, 32>(ck + 64, props_ck));
            esimd_simd<float, 32> kv3 = esimd::convert<float>(esimd::block_load<bf16, 32>(ck + 96, props_ck));

#pragma unroll
            for (int r = 0; r < kMaxRows; ++r) {
                if (r < rows && n_blocks_row[r] > block_topk && b < n_blocks_row[r]) {
                    const uint32_t q_base = static_cast<uint32_t>(r * 2048);
                    esimd_simd<float, 32> d0 = kv0 * esimd::slm_block_load<float, 32>(q_base + 0 * 512 + 0)
                                             + kv1 * esimd::slm_block_load<float, 32>(q_base + 0 * 512 + 128)
                                             + kv2 * esimd::slm_block_load<float, 32>(q_base + 0 * 512 + 256)
                                             + kv3 * esimd::slm_block_load<float, 32>(q_base + 0 * 512 + 384);
                    esimd_simd<float, 32> d1 = kv0 * esimd::slm_block_load<float, 32>(q_base + 1 * 512 + 0)
                                             + kv1 * esimd::slm_block_load<float, 32>(q_base + 1 * 512 + 128)
                                             + kv2 * esimd::slm_block_load<float, 32>(q_base + 1 * 512 + 256)
                                             + kv3 * esimd::slm_block_load<float, 32>(q_base + 1 * 512 + 384);
                    esimd_simd<float, 32> d2 = kv0 * esimd::slm_block_load<float, 32>(q_base + 2 * 512 + 0)
                                             + kv1 * esimd::slm_block_load<float, 32>(q_base + 2 * 512 + 128)
                                             + kv2 * esimd::slm_block_load<float, 32>(q_base + 2 * 512 + 256)
                                             + kv3 * esimd::slm_block_load<float, 32>(q_base + 2 * 512 + 384);
                    esimd_simd<float, 32> d3 = kv0 * esimd::slm_block_load<float, 32>(q_base + 3 * 512 + 0)
                                             + kv1 * esimd::slm_block_load<float, 32>(q_base + 3 * 512 + 128)
                                             + kv2 * esimd::slm_block_load<float, 32>(q_base + 3 * 512 + 256)
                                             + kv3 * esimd::slm_block_load<float, 32>(q_base + 3 * 512 + 384);
                    const float s0 = reduce_simd32(d0);
                    const float s1 = reduce_simd32(d1);
                    const float s2 = reduce_simd32(d2);
                    const float s3 = reduce_simd32(d3);
                    const float score = ((s0 > 0.0f ? s0 : 0.0f) + (s1 > 0.0f ? s1 : 0.0f) +
                                         (s2 > 0.0f ? s2 : 0.0f) + (s3 > 0.0f ? s3 : 0.0f)) * kInvSqrt128;
                    scores_buf[static_cast<size_t>(r) * score_stride + b] = score;
                    if (r == 0) {
                        esimd_simd<float, 1> sf_bc(score); uint32_t bits = sf_bc.bit_cast_view<uint32_t>()[0];
                        const uint32_t mag = bits & 0x7FFFFFFFu;
                        uint32_t ord = 0u;
                        if (!((mag & 0x7F800000u) == 0x7F800000u && (mag & 0x007FFFFFu) != 0u)) {
                            if (mag == 0u) bits = 0u;
                            ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                        }
                        const int hi12 = static_cast<int>(ord >> 20);
                        int bin = hi12 - 2951;
                        if (bin < 0) bin = 0;
                        else if (bin > 255) bin = 255;
                        const uint32_t off = my_hist_base + static_cast<uint32_t>(bin * 2);
                        const uint16_t cur = esimd::slm_scalar_load<uint16_t>(off);
                        esimd::slm_scalar_store<uint16_t>(off, static_cast<uint16_t>(cur + 1u));
                    }
                }
            }
        }
        esimd::barrier();

        // Reduce row 0 per-thread 256-bin hist -> wg_hist[0][wg][0..255] (each thread reduces 8 bins!).
        if (n_blocks_row[0] > block_topk) {
            esimd_simd<uint16_t, 8> out8(0u);
            const int b_base = tid * 8;
            for (int t = 0; t < kWg; ++t) {
                out8 += esimd::slm_block_load<uint16_t, 8>(kHistSlmOff + static_cast<uint32_t>(t * 512 + b_base * 2));
            }
            uint16_t* dst = wg_hist + static_cast<size_t>(wg) * kBins + b_base;
            esimd::block_store<uint16_t, 8>(dst, out8);
        }

        // For rows 1..rows-1 (batched decode): compute 256-bin hist from L2-hot scores_buf (491KB in L2 = ~3us!)
        for (int r = 1; r < rows; ++r) {
            if (n_blocks_row[r] <= block_topk) continue;
            esimd::barrier();
            esimd_simd<uint32_t, 32> z32(0u);
            esimd::slm_block_store<uint32_t, 32>(my_hist_base + 0u, z32);
            esimd::slm_block_store<uint32_t, 32>(my_hist_base + 128u, z32);
            esimd::slm_block_store<uint32_t, 32>(my_hist_base + 256u, z32);
            esimd::slm_block_store<uint32_t, 32>(my_hist_base + 384u, z32);
            const float* rsc = scores_buf + static_cast<size_t>(r) * score_stride;
            const int nb = n_blocks_row[r];
            for (int b = wg * kWg + tid; b < nb; b += stride_b) {
                esimd_simd<float, 1> sf_bc(rsc[b]); uint32_t bits = sf_bc.bit_cast_view<uint32_t>()[0];
                const uint32_t mag = bits & 0x7FFFFFFFu;
                uint32_t ord = 0u;
                if (!((mag & 0x7F800000u) == 0x7F800000u && (mag & 0x007FFFFFu) != 0u)) {
                    if (mag == 0u) bits = 0u;
                    ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                }
                const int hi12 = static_cast<int>(ord >> 20);
                int bin = hi12 - 2951;
                if (bin < 0) bin = 0;
                else if (bin > 255) bin = 255;
                const uint32_t off = my_hist_base + static_cast<uint32_t>(bin * 2);
                const uint16_t cur = esimd::slm_scalar_load<uint16_t>(off);
                esimd::slm_scalar_store<uint16_t>(off, static_cast<uint16_t>(cur + 1u));
            }
            esimd::barrier();
            esimd_simd<uint16_t, 8> out8(0u);
            const int b_base = tid * 8;
            for (int t = 0; t < kWg; ++t) {
                out8 += esimd::slm_block_load<uint16_t, 8>(kHistSlmOff + static_cast<uint32_t>(t * 512 + b_base * 2));
            }
            uint16_t* dst = wg_hist + (static_cast<size_t>(r) * total_wgs + wg) * kBins + b_base;
            esimd::block_store<uint16_t, 8>(dst, out8);
        }
    }
};

SYCL_ESIMD_FUNCTION inline uint32_t qsa_score_to_ord32_scalar(float score) {
    esimd_simd<float, 1> sf_bc(score); uint32_t bits = sf_bc.bit_cast_view<uint32_t>()[0];
    const uint32_t mag = bits & 0x7FFFFFFFu;
    if ((mag & 0x7F800000u) == 0x7F800000u && (mag & 0x007FFFFFu) != 0u) return 0u;
    if (mag == 0u) bits = 0u;
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 32> qsa_score_to_ord32_v32(esimd_simd<float, 32> sv) {
    esimd_simd<uint32_t, 32> bits = sv.template bit_cast_view<uint32_t>().read();
    esimd_simd<uint32_t, 32> mag = bits & uint32_t(0x7FFFFFFFu);
    auto is_nan = ((mag & uint32_t(0x7F800000u)) == uint32_t(0x7F800000u)) &
                  ((mag & uint32_t(0x007FFFFFu)) != uint32_t(0u));
    bits.merge(uint32_t(0u), mag == uint32_t(0u));
    esimd_simd<uint32_t, 32> ord = esimd::merge(
        esimd_simd<uint32_t, 32>(~bits),
        esimd_simd<uint32_t, 32>(bits ^ uint32_t(0x80000000u)),
        (bits & uint32_t(0x80000000u)) != uint32_t(0u));
    ord.merge(uint32_t(0u), is_nan);
    return ord;
}


// Fast Zero-Atomic 2-Pass SLM-Compacted ESIMD Radix Top-K Block Selector (1 WG x 64 threads per row).
// Sums 64 x 256 uint16 per-WG histograms (~32KB in L2) -> finds exact 12-bit-precision bucket ->
// 2 coalesced scans compact <=4096 candidates into SLM in strict ascending block_id order -> in-SLM finish!
struct EsimdQsaSelectTopKBlocksFastKernel {
    static constexpr int kWg = 64;
    static constexpr int kBins = 256;
    static constexpr int kSlmCap = 4096;

    static constexpr uint32_t kOrdOff    = 0u;     // 4096 * 4 = 16384 B (reused as slm_hist[256] during Step 1)
    static constexpr uint32_t kIdOff     = 16384u; // 4096 * 4 = 16384 B
    static constexpr uint32_t kBinSlmOff = 32768u; // 64*16*4  = 4096 B
    static constexpr uint32_t kMetaOff   = 36864u; // 16 * 4   = 64 B
    static constexpr uint32_t kCntGtOff  = 36928u; // 64 * 4   = 256 B
    static constexpr uint32_t kCntEqOff  = 37184u; // 64 * 4   = 256 B
    static constexpr uint32_t kOffOutOff = 37440u; // 64 * 4   = 256 B
    static constexpr uint32_t kTiesOff   = 37696u; // 64 * 4   = 256 B
    static constexpr uint32_t kCtrlOff   = 37952u; // 16 * 4   = 64 B
    static constexpr int kSlmBytes       = 38016;

    const float* scores_buf;
    const uint16_t* wg_hist;
    int32_t* active_blocks_out;
    const GraphControl* ctrl;
    int score_stride;
    int block_topk;
    int total_wgs;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int row = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());

        const int vis_len = ctrl[row].seq_len;
        const int n_blocks = vis_len >> 2;
        const int tail = vis_len & 3;
        const int selected = (n_blocks < block_topk) ? n_blocks : block_topk;
        const int out_stride = block_topk + 4;
        int32_t* out = active_blocks_out + static_cast<size_t>(row) * out_stride;

        if (tid < tail) out[selected + tid] = (n_blocks << 2) + tid;
        if (n_blocks <= block_topk) {
            for (int b = tid; b < n_blocks; b += kWg) out[b] = b;
            return;
        }

        // Step 1: Sum total_wgs x 256 uint16 histograms from L2 (each of 64 threads owns 4 bins!).
        const uint16_t* rh = wg_hist + static_cast<size_t>(row) * total_wgs * kBins;
        esimd_simd<uint32_t, 4> sum4(0u);
        const int b4 = tid * 4;
        for (int w = 0; w < total_wgs; ++w) {
            esimd_simd<uint16_t, 4> h4 = esimd::block_load<uint16_t, 4>(rh + static_cast<size_t>(w) * kBins + b4);
            sum4 += esimd::convert<uint32_t>(h4);
        }
        esimd::slm_block_store<uint32_t, 4>(kOrdOff + static_cast<uint32_t>(b4 * 4), sum4);
        esimd::barrier();

        if (tid == 0) {
            int acc = 0;
            int cutoff_bin = 0;
            int count_gt = 0;
            int count_eq = 0;
            for (int bin = 255; bin >= 0; --bin) {
                const int c = static_cast<int>(esimd::slm_scalar_load<uint32_t>(kOrdOff + static_cast<uint32_t>(bin * 4)));
                if (acc + c >= block_topk) {
                    cutoff_bin = bin;
                    count_gt = acc;
                    count_eq = c;
                    break;
                }
                acc += c;
            }
            esimd::slm_scalar_store<int32_t>(kCtrlOff + 0u, cutoff_bin);
            esimd::slm_scalar_store<int32_t>(kCtrlOff + 4u, count_gt);
            esimd::slm_scalar_store<int32_t>(kCtrlOff + 8u, count_eq);
        }
        esimd::barrier();

        const int cutoff_bin = esimd::slm_scalar_load<int32_t>(kCtrlOff + 0u);
        const int count_gt = esimd::slm_scalar_load<int32_t>(kCtrlOff + 4u);
        const int count_eq = esimd::slm_scalar_load<int32_t>(kCtrlOff + 8u);
        const int total_cand = count_gt + count_eq;

        // Exact lower bound on ord32 for cutoff_bin:
        //   bin == 0:        ord_min = 0x00000000u (all elements)
        //   bin in 1..254:   hi12 = bin + 2951 -> ord_min = (bin + 2951) << 20
        //   bin == 255:      hi12 >= 3206      -> ord_min = 3206u << 20
        const uint32_t ord_min = (cutoff_bin == 0)
            ? 0u
            : (static_cast<uint32_t>(cutoff_bin + 2951) << 20);
        const bool exact_12bit = (cutoff_bin >= 1 && cutoff_bin <= 254);

        const float* sc = scores_buf + static_cast<size_t>(row) * score_stride;
        const int per = (((n_blocks + kWg - 1) / kWg) + 31) & ~31;
        const int b_start = tid * per;
        const int b_end = std::min(n_blocks, b_start + per);

        // Step 2: Fast Path (total_cand <= 4096): 2 coalesced scans -> strict ascending SLM compaction!
        if (total_cand <= kSlmCap) {
            int my_cand = 0;
            int b = b_start;
            for (; b + 32 <= b_end; b += 32) {
                esimd_simd<float, 32> sv = esimd::block_load<float, 32>(sc + b);
                esimd_simd<uint32_t, 32> ord = qsa_score_to_ord32_v32(sv);
                my_cand += static_cast<int>(esimd::cbit(esimd::pack_mask(ord >= ord_min)));
            }
            for (; b < b_end; ++b) {
                if (qsa_score_to_ord32_scalar(sc[b]) >= ord_min) ++my_cand;
            }
            esimd::slm_scalar_store<int32_t>(kCntGtOff + static_cast<uint32_t>(tid * 4), my_cand);
            esimd::barrier();

            if (tid == 0) {
                int off = 0;
                for (int t = 0; t < kWg; ++t) {
                    const int c = esimd::slm_scalar_load<int32_t>(kCntGtOff + static_cast<uint32_t>(t * 4));
                    esimd::slm_scalar_store<int32_t>(kOffOutOff + static_cast<uint32_t>(t * 4), off);
                    off += c;
                }
                esimd::slm_scalar_store<int32_t>(kCtrlOff + 12u, off);
            }
            esimd::barrier();

            int dst = esimd::slm_scalar_load<int32_t>(kOffOutOff + static_cast<uint32_t>(tid * 4));
            const int M = esimd::slm_scalar_load<int32_t>(kCtrlOff + 12u);

            if (my_cand > 0) {
                if (count_eq == block_topk - count_gt) {
                    b = b_start;
                    for (; b + 32 <= b_end; b += 32) {
                        esimd_simd<float, 32> sv = esimd::block_load<float, 32>(sc + b);
                        esimd_simd<uint32_t, 32> ord = qsa_score_to_ord32_v32(sv);
                        uint32_t m = esimd::pack_mask(ord >= ord_min);
                        while (m != 0u) {
                            const uint32_t l = esimd::cbit((m & (0u - m)) - 1u);
                            m &= (m - 1u);
                            out[dst++] = b + static_cast<int>(l);
                        }
                    }
                    for (; b < b_end; ++b) {
                        if (qsa_score_to_ord32_scalar(sc[b]) >= ord_min) out[dst++] = b;
                    }
                } else {
                    b = b_start;
                    for (; b + 32 <= b_end; b += 32) {
                        esimd_simd<float, 32> sv = esimd::block_load<float, 32>(sc + b);
                        esimd_simd<uint32_t, 32> ord = qsa_score_to_ord32_v32(sv);
                        uint32_t m = esimd::pack_mask(ord >= ord_min);
                        while (m != 0u) {
                            const uint32_t l = esimd::cbit((m & (0u - m)) - 1u);
                            m &= (m - 1u);
                            esimd::slm_scalar_store<uint32_t>(kOrdOff + static_cast<uint32_t>(dst * 4), ord[l]);
                            esimd::slm_scalar_store<int32_t>(kIdOff + static_cast<uint32_t>(dst * 4), b + static_cast<int>(l));
                            ++dst;
                        }
                    }
                    for (; b < b_end; ++b) {
                        const uint32_t ord = qsa_score_to_ord32_scalar(sc[b]);
                        if (ord >= ord_min) {
                            esimd::slm_scalar_store<uint32_t>(kOrdOff + static_cast<uint32_t>(dst * 4), ord);
                            esimd::slm_scalar_store<int32_t>(kIdOff + static_cast<uint32_t>(dst * 4), b);
                            ++dst;
                        }
                    }
                }
            }
            if (count_eq == block_topk - count_gt) return;
            esimd::barrier();

            const int m_per = (M + kWg - 1) / kWg;
            const int m_start = tid * m_per;
            const int m_end = std::min(M, m_start + m_per);

            uint32_t prefix = exact_12bit ? ord_min : 0u;
            uint32_t pmask = exact_12bit ? 0xFFF00000u : 0u;
            int rank = exact_12bit ? (block_topk - count_gt) : block_topk;
            const int start_shift = exact_12bit ? 16 : 28;

            for (int shift = start_shift; shift >= 0; shift -= 4) {
                esimd_simd<uint32_t, 16> my_bins(0u);
                for (int i = m_start; i < m_end; ++i) {
                    const uint32_t ord = esimd::slm_scalar_load<uint32_t>(kOrdOff + static_cast<uint32_t>(i * 4));
                    if ((ord & pmask) == prefix) {
                        const uint32_t bin = (ord >> static_cast<uint32_t>(shift)) & 0xFu;
                        my_bins[bin] = my_bins[bin] + 1u;
                    }
                }
                esimd::slm_block_store<uint32_t, 16>(kBinSlmOff + static_cast<uint32_t>(tid * 64), my_bins);
                esimd::barrier();
                if (tid < 16) {
                    uint32_t sum = 0u;
                    for (int t = 0; t < kWg; ++t) {
                        sum += esimd::slm_scalar_load<uint32_t>(kBinSlmOff + static_cast<uint32_t>((t * 16 + tid) * 4));
                    }
                    esimd::slm_scalar_store<uint32_t>(kMetaOff + static_cast<uint32_t>(tid * 4), sum);
                }
                esimd::barrier();
                esimd_simd<uint32_t, 16> wg_bins = esimd::slm_block_load<uint32_t, 16>(kMetaOff);
                int acc = 0;
                uint32_t digit = 0u;
                for (int bin = 15; bin >= 0; --bin) {
                    const int c = static_cast<int>(wg_bins[bin]);
                    if (acc + c >= rank) { digit = static_cast<uint32_t>(bin); rank -= acc; break; }
                    acc += c;
                }
                prefix |= (digit << static_cast<uint32_t>(shift));
                pmask |= (0xFu << static_cast<uint32_t>(shift));
                esimd::barrier();
            }

            int my_gt = 0, my_eq = 0;
            for (int i = m_start; i < m_end; ++i) {
                const uint32_t ord = esimd::slm_scalar_load<uint32_t>(kOrdOff + static_cast<uint32_t>(i * 4));
                if (ord > prefix) ++my_gt;
                else if (ord == prefix) ++my_eq;
            }
            esimd::slm_scalar_store<int32_t>(kCntGtOff + static_cast<uint32_t>(tid * 4), my_gt);
            esimd::slm_scalar_store<int32_t>(kCntEqOff + static_cast<uint32_t>(tid * 4), my_eq);
            esimd::barrier();

            if (tid == 0) {
                int eq_before = 0;
                int out_off = 0;
                for (int t = 0; t < kWg; ++t) {
                    const int cg = esimd::slm_scalar_load<int32_t>(kCntGtOff + static_cast<uint32_t>(t * 4));
                    const int ce = esimd::slm_scalar_load<int32_t>(kCntEqOff + static_cast<uint32_t>(t * 4));
                    const int rem_eq = rank - eq_before;
                    const int ties = (rem_eq <= 0) ? 0 : (ce < rem_eq ? ce : rem_eq);
                    esimd::slm_scalar_store<int32_t>(kTiesOff + static_cast<uint32_t>(t * 4), ties);
                    esimd::slm_scalar_store<int32_t>(kOffOutOff + static_cast<uint32_t>(t * 4), out_off);
                    eq_before += ce;
                    out_off += cg + ties;
                }
            }
            esimd::barrier();

            int ties = esimd::slm_scalar_load<int32_t>(kTiesOff + static_cast<uint32_t>(tid * 4));
            int off = esimd::slm_scalar_load<int32_t>(kOffOutOff + static_cast<uint32_t>(tid * 4));
            if (my_gt == 0 && ties == 0) return;

            for (int i = m_start; i < m_end; ++i) {
                const uint32_t ord = esimd::slm_scalar_load<uint32_t>(kOrdOff + static_cast<uint32_t>(i * 4));
                if (ord > prefix) {
                    out[off++] = esimd::slm_scalar_load<int32_t>(kIdOff + static_cast<uint32_t>(i * 4));
                } else if (ord == prefix && ties > 0) {
                    out[off++] = esimd::slm_scalar_load<int32_t>(kIdOff + static_cast<uint32_t>(i * 4));
                    --ties;
                }
            }
            return;
        }

        // Exact Fallback (>4096 candidates, e.g., all-equal scores).
        uint32_t prefix = exact_12bit ? ord_min : 0u;
        uint32_t pmask = exact_12bit ? 0xFFF00000u : 0u;
        int rank = exact_12bit ? (block_topk - count_gt) : block_topk;
        const int start_shift = exact_12bit ? 16 : 28;

        for (int shift = start_shift; shift >= 0; shift -= 4) {
            esimd_simd<uint32_t, 16> my_bins(0u);
            int b = b_start;
            for (; b + 32 <= b_end; b += 32) {
                esimd_simd<float, 32> sv = esimd::block_load<float, 32>(sc + b);
                esimd_simd<uint32_t, 32> ord = qsa_score_to_ord32_v32(sv);
                const uint32_t am = esimd::pack_mask((ord & pmask) == prefix);
                if (am != 0u) {
                    esimd_simd<uint32_t, 32> nib = (ord >> static_cast<uint32_t>(shift)) & uint32_t(0xFu);
                    esimd_simd<uint32_t, 16> bm;
#pragma unroll
                    for (int bin = 0; bin < 16; ++bin) {
                        bm[bin] = esimd::pack_mask(nib == static_cast<uint32_t>(bin)) & am;
                    }
                    my_bins += esimd::cbit(bm);
                }
            }
            for (; b < b_end; ++b) {
                const uint32_t ord = qsa_score_to_ord32_scalar(sc[b]);
                if ((ord & pmask) == prefix) {
                    const uint32_t bin = (ord >> static_cast<uint32_t>(shift)) & 0xFu;
                    my_bins[bin] = my_bins[bin] + 1u;
                }
            }
            esimd::slm_block_store<uint32_t, 16>(kBinSlmOff + static_cast<uint32_t>(tid * 64), my_bins);
            esimd::barrier();
            if (tid < 16) {
                uint32_t sum = 0u;
                for (int t = 0; t < kWg; ++t) {
                    sum += esimd::slm_scalar_load<uint32_t>(kBinSlmOff + static_cast<uint32_t>((t * 16 + tid) * 4));
                }
                esimd::slm_scalar_store<uint32_t>(kMetaOff + static_cast<uint32_t>(tid * 4), sum);
            }
            esimd::barrier();
            esimd_simd<uint32_t, 16> wg_bins = esimd::slm_block_load<uint32_t, 16>(kMetaOff);
            int acc = 0;
            uint32_t digit = 0u;
            for (int bin = 15; bin >= 0; --bin) {
                const int c = static_cast<int>(wg_bins[bin]);
                if (acc + c >= rank) { digit = static_cast<uint32_t>(bin); rank -= acc; break; }
                acc += c;
            }
            prefix |= (digit << static_cast<uint32_t>(shift));
            pmask |= (0xFu << static_cast<uint32_t>(shift));
            esimd::barrier();
        }

        int my_gt = 0, my_eq = 0;
        int b = b_start;
        for (; b + 32 <= b_end; b += 32) {
            esimd_simd<float, 32> sv = esimd::block_load<float, 32>(sc + b);
            esimd_simd<uint32_t, 32> ord = qsa_score_to_ord32_v32(sv);
            my_gt += static_cast<int>(esimd::cbit(esimd::pack_mask(ord > prefix)));
            my_eq += static_cast<int>(esimd::cbit(esimd::pack_mask(ord == prefix)));
        }
        for (; b < b_end; ++b) {
            const uint32_t ord = qsa_score_to_ord32_scalar(sc[b]);
            if (ord > prefix) ++my_gt;
            else if (ord == prefix) ++my_eq;
        }
        esimd::slm_scalar_store<int32_t>(kCntGtOff + static_cast<uint32_t>(tid * 4), my_gt);
        esimd::slm_scalar_store<int32_t>(kCntEqOff + static_cast<uint32_t>(tid * 4), my_eq);
        esimd::barrier();

        if (tid == 0) {
            int eq_before = 0;
            int out_off = 0;
            for (int t = 0; t < kWg; ++t) {
                const int cg = esimd::slm_scalar_load<int32_t>(kCntGtOff + static_cast<uint32_t>(t * 4));
                const int ce = esimd::slm_scalar_load<int32_t>(kCntEqOff + static_cast<uint32_t>(t * 4));
                const int rem_eq = rank - eq_before;
                const int ties = (rem_eq <= 0) ? 0 : (ce < rem_eq ? ce : rem_eq);
                esimd::slm_scalar_store<int32_t>(kTiesOff + static_cast<uint32_t>(t * 4), ties);
                esimd::slm_scalar_store<int32_t>(kOffOutOff + static_cast<uint32_t>(t * 4), out_off);
                eq_before += ce;
                out_off += cg + ties;
            }
        }
        esimd::barrier();

        int ties = esimd::slm_scalar_load<int32_t>(kTiesOff + static_cast<uint32_t>(tid * 4));
        int off = esimd::slm_scalar_load<int32_t>(kOffOutOff + static_cast<uint32_t>(tid * 4));
        if (my_gt == 0 && ties == 0) return;

        b = b_start;
        for (; b + 32 <= b_end; b += 32) {
            esimd_simd<float, 32> sv = esimd::block_load<float, 32>(sc + b);
            esimd_simd<uint32_t, 32> ord = qsa_score_to_ord32_v32(sv);
            const uint32_t gt_m = esimd::pack_mask(ord > prefix);
            const uint32_t eq_m = (ties > 0) ? esimd::pack_mask(ord == prefix) : 0u;
            if ((gt_m | eq_m) != 0u) {
                for (int l = 0; l < 32; ++l) {
                    const uint32_t bit = 1u << l;
                    if ((gt_m & bit) != 0u) out[off++] = b + l;
                    else if ((eq_m & bit) != 0u && ties > 0) { out[off++] = b + l; --ties; }
                }
            }
        }
        for (; b < b_end; ++b) {
            const uint32_t ord = qsa_score_to_ord32_scalar(sc[b]);
            if (ord > prefix) out[off++] = b;
            else if (ord == prefix && ties > 0) { out[off++] = b; --ties; }
        }
    }
};

} // namespace

std::string append_qsa_prepare_q_compress_k_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* indexer_qk_or_k,
    const bf16* q_norm_w, const bf16* k_norm_w,
    bf16* indexer_k, bf16* compressed_k, bf16* q_out,
    const GraphControl* d_ctrl,
    int rows, float theta, bool tail_only) {
    if (!indexer_qk_or_k || !k_norm_w || !indexer_k || !compressed_k || !d_ctrl || rows < 1 || rows > 4) {
        throw AurexException("append_qsa_prepare_q_compress_k_ctrl_l0: invalid args");
    }
    const int tail_i = tail_only ? 1 : 0;
    if (q_out != nullptr) {
        if (!q_norm_w) throw AurexException("append_qsa_prepare_q_compress_k_ctrl_l0: q_out requires q_norm_w");
        using K = EsimdQsaPrepareQCompressKKernel;
        if (false) ctx.sycl_queue().parallel_for(sycl::nd_range<1>(K::kWg, K::kWg), K{nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,0,0.0f,0});
        const std::string key = "esimd_qsa_prepare_q_compress_k";
        ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 10).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(indexer_qk_or_k), &indexer_qk_or_k), "qsa_pc a0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(q_norm_w), &q_norm_w), "qsa_pc a1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(k_norm_w), &k_norm_w), "qsa_pc a2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(indexer_k), &indexer_k), "qsa_pc a3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(compressed_k), &compressed_k), "qsa_pc a4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(q_out), &q_out), "qsa_pc a5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(d_ctrl), &d_ctrl), "qsa_pc a6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(rows), &rows), "qsa_pc a7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(theta), &theta), "qsa_pc a8");
        ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(tail_i), &tail_i), "qsa_pc a9");
        ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(qsa_pc)");
        ze_group_count_t gc{1, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &gc, nullptr, 0, nullptr), "append(qsa_pc)");
        return key;
    }
    using K = EsimdQsaCacheCompressKOnlyKernel;
    if (false) ctx.sycl_queue().parallel_for(sycl::nd_range<1>(K::kWg, K::kWg), K{nullptr,nullptr,nullptr,nullptr,nullptr,0,0.0f,0});
    const std::string key = "esimd_qsa_cache_compress_k_only";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 8).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(indexer_qk_or_k), &indexer_qk_or_k), "qsa_kc a0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(k_norm_w), &k_norm_w), "qsa_kc a1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(indexer_k), &indexer_k), "qsa_kc a2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(compressed_k), &compressed_k), "qsa_kc a3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(d_ctrl), &d_ctrl), "qsa_kc a4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(rows), &rows), "qsa_kc a5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(theta), &theta), "qsa_kc a6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(tail_i), &tail_i), "qsa_kc a7");
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(qsa_kc)");
    ze_group_count_t gc{1, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &gc, nullptr, 0, nullptr), "append(qsa_kc)");
    return key;
}

std::string append_qsa_score_and_select_blocks_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* indexer_q, const bf16* compressed_k,
    float* scores_buf, int32_t* active_blocks_out,
    const GraphControl* d_ctrl,
    int rows, int score_stride, int block_topk) {
    if (!indexer_q || !compressed_k || !scores_buf || !active_blocks_out || !d_ctrl ||
        rows < 1 || rows > 4 || score_stride <= 0 || block_topk <= 0) {
        throw AurexException("append_qsa_score_and_select_blocks_ctrl_l0: invalid args");
    }
    const int total_wgs = 64;
    constexpr int kBins = EsimdQsaScoreHistCompressedKKernel::kBins;
    const size_t hist_bytes = static_cast<size_t>(rows) * static_cast<size_t>(total_wgs) *
                              static_cast<size_t>(kBins) * sizeof(uint16_t);
    uint16_t* wg_hist = static_cast<uint16_t*>(ctx.scratch_buffer(hist_bytes));

    using K1 = EsimdQsaScoreHistCompressedKKernel;
    if (false) ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(K1::kWg, K1::kWg),
        K1{nullptr, nullptr, nullptr, nullptr, nullptr, 1, 0, 0, 1});
    ze_kernel_handle_t zk1 = ctx.kernel_registry().get_or_load<K1>(ctx, "esimd_qsa_score_hist256_compressed_k", 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk1, 0, sizeof(indexer_q), &indexer_q), "qsa_sc a0");
    ze_check(zeKernelSetArgumentValue(zk1, 1, sizeof(compressed_k), &compressed_k), "qsa_sc a1");
    ze_check(zeKernelSetArgumentValue(zk1, 2, sizeof(scores_buf), &scores_buf), "qsa_sc a2");
    ze_check(zeKernelSetArgumentValue(zk1, 3, sizeof(wg_hist), &wg_hist), "qsa_sc a3");
    ze_check(zeKernelSetArgumentValue(zk1, 4, sizeof(d_ctrl), &d_ctrl), "qsa_sc a4");
    ze_check(zeKernelSetArgumentValue(zk1, 5, sizeof(rows), &rows), "qsa_sc a5");
    ze_check(zeKernelSetArgumentValue(zk1, 6, sizeof(score_stride), &score_stride), "qsa_sc a6");
    ze_check(zeKernelSetArgumentValue(zk1, 7, sizeof(block_topk), &block_topk), "qsa_sc a7");
    ze_check(zeKernelSetArgumentValue(zk1, 8, sizeof(total_wgs), &total_wgs), "qsa_sc a8");
    ze_check(zeKernelSetGroupSize(zk1, K1::kWg, 1, 1), "setGroupSize(qsa_sc)");
    ze_group_count_t gc1{static_cast<uint32_t>(total_wgs), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk1, &gc1, nullptr, 0, nullptr), "append(qsa_sc)");
    ze_check(zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr), "barrier(qsa_sc)");

    using K2 = EsimdQsaSelectTopKBlocksFastKernel;
    if (false) ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(K2::kWg, K2::kWg),
        K2{nullptr, nullptr, nullptr, nullptr, 0, 0, 1});
    ze_kernel_handle_t zk2 = ctx.kernel_registry().get_or_load<K2>(ctx, "esimd_qsa_select_topk256_blocks", 7).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk2, 0, sizeof(scores_buf), &scores_buf), "qsa_sel a0");
    ze_check(zeKernelSetArgumentValue(zk2, 1, sizeof(wg_hist), &wg_hist), "qsa_sel a1");
    ze_check(zeKernelSetArgumentValue(zk2, 2, sizeof(active_blocks_out), &active_blocks_out), "qsa_sel a2");
    ze_check(zeKernelSetArgumentValue(zk2, 3, sizeof(d_ctrl), &d_ctrl), "qsa_sel a3");
    ze_check(zeKernelSetArgumentValue(zk2, 4, sizeof(score_stride), &score_stride), "qsa_sel a4");
    ze_check(zeKernelSetArgumentValue(zk2, 5, sizeof(block_topk), &block_topk), "qsa_sel a5");
    ze_check(zeKernelSetArgumentValue(zk2, 6, sizeof(total_wgs), &total_wgs), "qsa_sel a6");
    ze_check(zeKernelSetGroupSize(zk2, K2::kWg, 1, 1), "setGroupSize(qsa_sel)");
    ze_group_count_t gc2{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk2, &gc2, nullptr, 0, nullptr), "append(qsa_sel)");
    return "esimd_qsa_score_and_select_blocks_fast";
}

} // namespace l0

} // namespace aurex
