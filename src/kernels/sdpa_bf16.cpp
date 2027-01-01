#include "aurex/ops.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/group_local_memory.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace aurex {

namespace {

namespace esimd = sycl::ext::intel::esimd;
template <typename T, int N>
using esimd_simd = esimd::simd<T, N>;

SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 32> sdpa_transpose_8x4_u32_reg(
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

// ESIMD XMX dpas<8, GTile, float> GQA Prefill SDPA specialized for head_dim == 128.
// Supports optional sliding-window ring KV (slot = abs_t % kv_stride) and fused sigmoid(gate).
// Q, gate, O: [seq_len_q, num_heads * 128] BF16
// K, V:       [num_kv_heads, kv_stride, 128] BF16 (64B-aligned rows)
template <bool HasGate, bool SlidingRing, int GTile>
struct EsimdSdpaPrefillD128GqaKernel {
    static constexpr int kWg = 2;
    static constexpr int kD = 128;
    static constexpr int kDSlice = 64; // kD / kWg
    static constexpr int kAccElems = GTile * 8;
    static constexpr int kAElems = GTile * 16;
    static constexpr int kThreadFloats = 2 * kAccElems;
    static constexpr int kBankBytes = kWg * kThreadFloats * 4;
    static constexpr int kSlmBytes = 2 * kBankBytes;

    const bf16* Q;
    const bf16* K;
    const bf16* V;
    const bf16* gate;
    bf16* O;
    int num_heads;
    int num_kv_heads;
    int seq_len_q;
    int seq_len_kv;
    int kv_stride;
    int causal;
    int start_pos;
    int sliding_window;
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
        if (row >= seq_len_q) return;
        const int g_idx = group_id - row * groups_per_row;
        const int h0 = g_idx * GTile;
        const int heads_per_kv = num_heads / num_kv_heads;
        const int kv_head = h0 / heads_per_kv;
        const int d_base = tid * kDSlice;

        const int q_abs = start_pos + row;
        int t_begin = 0;
        if constexpr (SlidingRing) {
            t_begin = q_abs - sliding_window + 1;
            if (t_begin < 0) t_begin = 0;
        }
        int t_end = causal ? (q_abs + 1) : seq_len_kv;
        if (t_end > seq_len_kv) t_end = seq_len_kv;
        const int total_toks = (t_end > t_begin) ? (t_end - t_begin) : 0;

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

        const size_t kv_head_elem_base = static_cast<size_t>(kv_head) * kv_stride * kD;
        const uint32_t* K_u32 = reinterpret_cast<const uint32_t*>(K);

        constexpr esimd::properties props_kv{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        auto load_k_u32 = [&](int slot) SYCL_ESIMD_FUNCTION -> esimd_simd<uint32_t, 32> {
            if (slot < 0) return esimd_simd<uint32_t, 32>(0u);
            const size_t elem_off = kv_head_elem_base + static_cast<size_t>(slot) * kD + d_base;
            return esimd::block_load<uint32_t, 32>(K_u32 + (elem_off >> 1), props_kv);
        };
        auto load_v_bf16 = [&](int slot) SYCL_ESIMD_FUNCTION -> esimd_simd<bf16, 64> {
            if (slot < 0) return esimd_simd<bf16, 64>(bf16(0.0f));
            const size_t elem_off = kv_head_elem_base + static_cast<size_t>(slot) * kD + d_base;
            return esimd::block_load<bf16, 64>(V + elem_off, props_kv);
        };

        const esimd_simd<int, 16> iota16(0, 1);
        int parity = 0;

        for (int t0 = 0; t0 < total_toks; t0 += 16) {
            const int valid_n = (total_toks - t0) < 16 ? (total_toks - t0) : 16;
            int tok_slot[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int gt = t0 + j;
                if (gt < total_toks) {
                    const int abs_t = t_begin + gt;
                    if constexpr (SlidingRing) {
                        tok_slot[j] = abs_t % kv_stride;
                    } else {
                        tok_slot[j] = abs_t;
                    }
                } else {
                    tok_slot[j] = -1;
                }
            }

            const int bank_off = parity * kBankBytes;

            // Phase 1: Q * K^T for tokens [0..7] and [8..15] via XMX dpas<8, GTile>
#pragma unroll
            for (int th = 0; th < 2; ++th) {
                esimd_simd<uint32_t, 32> kr[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    kr[j] = load_k_u32(tok_slot[th * 8 + j]);
                }
                esimd_simd<float, kAccElems> s_part(0.0f);
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int u0 = ks * 8;
                    esimd_simd<uint32_t, 64> B_u32;
                    B_u32.template select<32, 1>(0) = sdpa_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(u0).read(),
                        kr[1].template select<4, 1>(u0).read(),
                        kr[2].template select<4, 1>(u0).read(),
                        kr[3].template select<4, 1>(u0).read(),
                        kr[4].template select<4, 1>(u0).read(),
                        kr[5].template select<4, 1>(u0).read(),
                        kr[6].template select<4, 1>(u0).read(),
                        kr[7].template select<4, 1>(u0).read());
                    B_u32.template select<32, 1>(32) = sdpa_transpose_8x4_u32_reg(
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
                esimd::slm_block_load<float, kAccElems>(bank_off + 1 * s_stride_bytes);
            esimd_simd<float, kAccElems> s1 =
                esimd::slm_block_load<float, kAccElems>(bank_off + 0 * s_stride_bytes + h1_off_bytes) +
                esimd::slm_block_load<float, kAccElems>(bank_off + 1 * s_stride_bytes + h1_off_bytes);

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
                esimd_simd<bf16, 64> ve = load_v_bf16(tok_slot[kp * 2 + 0]);
                esimd_simd<bf16, 64> vo = load_v_bf16(tok_slot[kp * 2 + 1]);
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

// --- 2-Pass ESIMD XMX dpas<8,8> Split-K GQA FlashDecoding (head_dim == 128, gqa % 4 == 0) ---
// Pass 1 shares each KV tile via double-buffered SLM across (QGroups * 8) Q vectors per WG
// and splits the KV sequence across num_splits WGs to saturate all 32 Xe-cores even at seq_len_q=1..16.
template <bool SlidingRing, int QGroups>
SYCL_ESIMD_FUNCTION inline void sdpa_splitk_pass1_impl(
    sycl::nd_item<1> it,
    const bf16* Q,
    const bf16* K,
    const bf16* V,
    float* part_o,
    float* part_m,
    float* part_l,
    const int32_t* d_start_pos,
    int start_pos_imm,
    int num_heads,
    int num_kv_heads,
    int seq_len_q,
    int kv_stride,
    int num_splits,
    int sliding_window,
    float scale) {
    constexpr int kWg = 2 * QGroups;
    constexpr int kD = 128;
    constexpr int kDSlice = 64;
    constexpr int kGTile = 8;
    constexpr int kAccElems = kGTile * 8;
    constexpr int kAElems = kGTile * 16;
    constexpr int kKTileBytes = 4096;
    constexpr int kVTileBytes = 4096;
    constexpr int kKvBankBytes = kKTileBytes + kVTileBytes; // 8192 B
    constexpr int kSBaseBytes = 2 * kKvBankBytes;           // 16384 B
    constexpr int kSPerQgBytes = 1024;                      // 2 d_halves * 2 th * 64 floats * 4 B
    constexpr int kSlmBytes = kSBaseBytes + QGroups * kSPerQgBytes;

    esimd::slm_init<kSlmBytes>();

    const int heads_per_kv = num_heads / num_kv_heads;
    const int M_total = seq_len_q * heads_per_kv;
    const int m_block_size = QGroups * 8;
    const int num_m_blocks = (M_total + m_block_size - 1) / m_block_size;

    const int group_id = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int qg = tid >> 1;
    const int d_half = tid & 1;
    const int d_base = d_half * kDSlice;

    const int m_block = group_id % num_m_blocks;
    const int tmp = group_id / num_m_blocks;
    const int split_id = tmp % num_splits;
    const int kv_head = tmp / num_splits;

    const int start_pos_raw = d_start_pos ? (*d_start_pos) : start_pos_imm;
    const int start_pos = (start_pos_raw > 0) ? start_pos_raw : 0;

    // Keep per-Q metadata in ESIMD vector registers to prevent private memory spills.
    esimd_simd<int, 8> row_q(-1);
    esimd_simd<int, 8> h_q(0);
    esimd_simd<int, 8> my_begin(1);
    esimd_simd<int, 8> my_end(0);

    esimd_simd<bf16, kAElems> Q_reg[4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) Q_reg[ks] = bf16(0.0f);

#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int m_idx = m_block * m_block_size + qg * 8 + q;
        if (m_idx < M_total) {
            const int rq = m_idx / heads_per_kv;
            const int hq = kv_head * heads_per_kv + (m_idx - rq * heads_per_kv);
            row_q[q] = rq;
            h_q[q] = hq;
            const int q_abs = start_pos + rq;
            if constexpr (SlidingRing) {
                const int b = q_abs - sliding_window + 1;
                my_begin[q] = (b > 0) ? b : 0;
                my_end[q] = q_abs + 1;
            } else {
                my_begin[q] = 0;
                const int q_end = q_abs + 1;
                my_end[q] = (q_end < kv_stride) ? q_end : kv_stride;
            }

            const size_t q_off = (static_cast<size_t>(rq) * num_heads + hq) * kD + d_base;
            esimd_simd<bf16, 64> qv = esimd::block_load<bf16, 64>(Q + q_off);
            Q_reg[0].template select<16, 1>(q * 16) = qv.template select<16, 1>(0);
            Q_reg[1].template select<16, 1>(q * 16) = qv.template select<16, 1>(16);
            Q_reg[2].template select<16, 1>(q * 16) = qv.template select<16, 1>(32);
            Q_reg[3].template select<16, 1>(q * 16) = qv.template select<16, 1>(48);
        }
    }

    int wg_t_begin = 0;
    if constexpr (SlidingRing) {
        const int b = start_pos - sliding_window + 1;
        wg_t_begin = (b > 0) ? b : 0;
    }
    int wg_t_end = start_pos + seq_len_q;
    if constexpr (!SlidingRing) {
        if (wg_t_end > kv_stride) wg_t_end = kv_stride;
    }
    const int total_kv = (wg_t_end > wg_t_begin) ? (wg_t_end - wg_t_begin) : 0;
    const int total_tiles = (total_kv + 15) >> 4;
    const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
    const int split_tile_begin = split_id * tiles_per_split;
    int split_tile_end = split_tile_begin + tiles_per_split;
    if (split_tile_end > total_tiles) split_tile_end = total_tiles;

    if (split_tile_begin >= split_tile_end) {
        if (d_half == 0) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int rq = int(row_q[q]);
                if (rq >= 0) {
                    const int hq = int(h_q[q]);
                    const size_t slot =
                        (static_cast<size_t>(rq) * num_heads + hq) * num_splits + split_id;
                    part_m[slot] = -1e30f;
                    part_l[slot] = 0.0f;
                }
            }
        }
        return;
    }

    esimd_simd<float, kAccElems> O_acc[8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) O_acc[nt] = 0.0f;
    esimd_simd<float, 8> running_max(-1e30f);
    esimd_simd<float, 8> running_sum(0.0f);

    const size_t kv_head_elem_base = static_cast<size_t>(kv_head) * kv_stride * kD;
    const uint32_t* K_u32 = reinterpret_cast<const uint32_t*>(K);
    constexpr esimd::properties props_kv{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    const esimd_simd<int, 16> iota16(0, 1);
    const uint32_t s_qg_base = static_cast<uint32_t>(kSBaseBytes + qg * kSPerQgBytes);
    int parity = 0;

    for (int tile = split_tile_begin; tile < split_tile_end; ++tile) {
        const int t0 = wg_t_begin + (tile << 4);
        int tile_valid_n = wg_t_end - t0;
        if (tile_valid_n > 16) tile_valid_n = 16;

        const uint32_t k_slm_base = static_cast<uint32_t>(parity * kKvBankBytes);
        const uint32_t v_slm_base = k_slm_base + kKTileBytes;

        // Cooperative KV tile load: 32 half-rows (16 tokens x 2 d_halves) x 128 B each.
        for (int ht = tid; ht < 32; ht += kWg) {
            const int tok = ht >> 1;
            const int h = ht & 1;
            const uint32_t off_b = static_cast<uint32_t>(ht * 128);
            const int abs_t = t0 + tok;
            const bool kv_valid = (tok < tile_valid_n) &&
                                  (SlidingRing ? (abs_t >= 0) : (abs_t >= 0 && abs_t < kv_stride));
            if (kv_valid) {
                const int kv_slot = SlidingRing ? (abs_t % kv_stride) : abs_t;
                const size_t elem_off =
                    kv_head_elem_base + static_cast<size_t>(kv_slot) * kD + (h * kDSlice);
                esimd_simd<uint32_t, 32> kv =
                    esimd::block_load<uint32_t, 32>(K_u32 + (elem_off >> 1), props_kv);
                esimd_simd<bf16, 64> vv =
                    esimd::block_load<bf16, 64>(V + elem_off, props_kv);
                esimd::slm_block_store<uint32_t, 32>(k_slm_base + off_b, kv);
                esimd::slm_block_store<bf16, 64>(v_slm_base + off_b, vv);
            } else {
                esimd::slm_block_store<uint32_t, 32>(k_slm_base + off_b, esimd_simd<uint32_t, 32>(0u));
                esimd::slm_block_store<bf16, 64>(v_slm_base + off_b, esimd_simd<bf16, 64>(bf16(0.0f)));
            }
        }
        esimd::barrier(); // B1: KV tile ready in SLM

        // Phase 1: Q * K^T from SLM via XMX dpas<8, 8, float>
#pragma unroll
        for (int th = 0; th < 2; ++th) {
            esimd_simd<uint32_t, 32> kr[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t k_off = k_slm_base + static_cast<uint32_t>(((th * 8 + j) * 2 + d_half) * 128);
                kr[j] = esimd::slm_block_load<uint32_t, 32>(k_off);
            }
            esimd_simd<float, kAccElems> s_part(0.0f);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int u0 = ks * 8;
                esimd_simd<uint32_t, 64> B_u32;
                B_u32.template select<32, 1>(0) = sdpa_transpose_8x4_u32_reg(
                    kr[0].template select<4, 1>(u0).read(),
                    kr[1].template select<4, 1>(u0).read(),
                    kr[2].template select<4, 1>(u0).read(),
                    kr[3].template select<4, 1>(u0).read(),
                    kr[4].template select<4, 1>(u0).read(),
                    kr[5].template select<4, 1>(u0).read(),
                    kr[6].template select<4, 1>(u0).read(),
                    kr[7].template select<4, 1>(u0).read());
                B_u32.template select<32, 1>(32) = sdpa_transpose_8x4_u32_reg(
                    kr[0].template select<4, 1>(u0 + 4).read(),
                    kr[1].template select<4, 1>(u0 + 4).read(),
                    kr[2].template select<4, 1>(u0 + 4).read(),
                    kr[3].template select<4, 1>(u0 + 4).read(),
                    kr[4].template select<4, 1>(u0 + 4).read(),
                    kr[5].template select<4, 1>(u0 + 4).read(),
                    kr[6].template select<4, 1>(u0 + 4).read(),
                    kr[7].template select<4, 1>(u0 + 4).read());
                esimd_simd<bf16, 128> B_bf = B_u32.template bit_cast_view<bf16>().read();
                s_part = esimd::xmx::dpas<8, 8, float>(s_part, B_bf, Q_reg[ks]);
            }
            esimd::slm_block_store<float, kAccElems>(
                s_qg_base + static_cast<uint32_t>(d_half * 512 + th * 256), s_part);
        }
        esimd::barrier(); // B2: both d_halves' scores ready in SLM

        esimd_simd<float, kAccElems> s0 =
            esimd::slm_block_load<float, kAccElems>(s_qg_base + 0u) +
            esimd::slm_block_load<float, kAccElems>(s_qg_base + 512u);
        esimd_simd<float, kAccElems> s1 =
            esimd::slm_block_load<float, kAccElems>(s_qg_base + 256u) +
            esimd::slm_block_load<float, kAccElems>(s_qg_base + 768u);

        // Phase 2: Online Softmax per Q row with exact causal/sliding mask
        const esimd_simd<int, 16> abs_t_vec = iota16 + t0;
        esimd_simd<bf16, kAElems> P_a;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int mb = int(my_begin[q]);
            const int me = int(my_end[q]);
            esimd_simd<float, 16> sc;
            sc.template select<8, 1>(0) = s0.template select<8, 1>(q * 8) * scale;
            sc.template select<8, 1>(8) = s1.template select<8, 1>(q * 8) * scale;
            const bool need_mask = (t0 < mb) || (t0 + 16 > me);
            esimd::simd_mask<16> invalid_mask;
            if (need_mask) {
                invalid_mask = (abs_t_vec < mb) | (abs_t_vec >= me);
                sc.merge(-1e30f, invalid_mask);
            }
            const float tile_max = esimd::hmax<float>(sc);
            if (tile_max <= -1e20f) {
                P_a.template select<16, 1>(q * 16) = bf16(0.0f);
                continue;
            }
            const float prev_max = float(running_max[q]);
            const float new_max = (tile_max > prev_max) ? tile_max : prev_max;
            const float rescale = (prev_max <= -1e20f) ? 0.0f : esimd::exp(prev_max - new_max);
            esimd_simd<float, 16> diff = sc - new_max;
            diff = esimd::max<float>(diff, -88.0f);
            esimd_simd<float, 16> pf = esimd::exp(diff);
            if (need_mask) {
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

        // Phase 3: P * V from SLM via 8 x XMX dpas<8, 8, float>
        esimd_simd<bf16, 128> B_v[8];
#pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
            const uint32_t ve_off = v_slm_base + static_cast<uint32_t>(((kp * 2 + 0) * 2 + d_half) * 128);
            const uint32_t vo_off = v_slm_base + static_cast<uint32_t>(((kp * 2 + 1) * 2 + d_half) * 128);
            esimd_simd<bf16, 64> ve = esimd::slm_block_load<bf16, 64>(ve_off);
            esimd_simd<bf16, 64> vo = esimd::slm_block_load<bf16, 64>(vo_off);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                B_v[nt].template select<8, 2>(kp * 16 + 0) = ve.template select<8, 1>(nt * 8);
                B_v[nt].template select<8, 2>(kp * 16 + 1) = vo.template select<8, 1>(nt * 8);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            O_acc[nt] = esimd::xmx::dpas<8, 8, float>(O_acc[nt], B_v[nt], P_a);
        }

        parity ^= 1;
    }

    // Write partial outputs
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int rq = int(row_q[q]);
        if (rq >= 0) {
            const int hq = int(h_q[q]);
            const size_t slot =
                (static_cast<size_t>(rq) * num_heads + hq) * num_splits + split_id;
            const float rsum = float(running_sum[q]);
            if (d_half == 0) {
                part_m[slot] = (rsum > 0.0f) ? float(running_max[q]) : -1e30f;
                part_l[slot] = rsum;
            }
            if (rsum > 0.0f) {
                esimd_simd<float, 64> out_f;
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    out_f.template select<8, 1>(nt * 8) = O_acc[nt].template select<8, 1>(q * 8);
                }
                esimd::block_store<float, 64>(part_o + slot * kD + d_base, out_f);
            }
        }
    }
}

template <int QGroups>
struct EsimdSdpaSplitKPass1FullKernel {
    static constexpr int kWg = 2 * QGroups;
    const bf16* Q;
    const bf16* K;
    const bf16* V;
    float* part_o;
    float* part_m;
    float* part_l;
    const int32_t* d_start_pos;
    int start_pos_imm;
    int num_heads;
    int num_kv_heads;
    int seq_len_q;
    int kv_stride;
    int num_splits;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        sdpa_splitk_pass1_impl<false, QGroups>(
            it, Q, K, V, part_o, part_m, part_l, d_start_pos, start_pos_imm,
            num_heads, num_kv_heads, seq_len_q, kv_stride, num_splits, 0, scale);
    }
};

template <int QGroups>
struct EsimdSdpaSplitKPass1SwKernel {
    static constexpr int kWg = 2 * QGroups;
    const bf16* Q;
    const bf16* K;
    const bf16* V;
    float* part_o;
    float* part_m;
    float* part_l;
    const int32_t* d_start_pos;
    int start_pos_imm;
    int num_heads;
    int num_kv_heads;
    int seq_len_q;
    int kv_stride;
    int num_splits;
    int sliding_window;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        sdpa_splitk_pass1_impl<true, QGroups>(
            it, Q, K, V, part_o, part_m, part_l, d_start_pos, start_pos_imm,
            num_heads, num_kv_heads, seq_len_q, kv_stride, num_splits, sliding_window, scale);
    }
};

template <bool HasGate>
SYCL_ESIMD_FUNCTION inline void sdpa_splitk_reduce_impl(
    sycl::nd_item<1> it,
    const float* part_o,
    const float* part_m,
    const float* part_l,
    const bf16* gate,
    bf16* O,
    int total_qh,
    int num_splits) {
    const int qh = static_cast<int>(it.get_group(0)) * 16 + static_cast<int>(it.get_local_linear_id());
    if (qh >= total_qh) return;
    const size_t base = static_cast<size_t>(qh) * num_splits;

    float m_glob = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = part_l[base + s];
        const float ms = part_m[base + s];
        if (ls > 0.0f && ms > m_glob) m_glob = ms;
    }

    float l_glob = 0.0f;
    esimd_simd<float, 64> acc_lo(0.0f);
    esimd_simd<float, 64> acc_hi(0.0f);
    for (int s = 0; s < num_splits; ++s) {
        const float ls = part_l[base + s];
        if (ls > 0.0f) {
            const float w = esimd::exp(part_m[base + s] - m_glob);
            l_glob += ls * w;
            const size_t o_off = (base + s) * 128u;
            acc_lo += esimd::block_load<float, 64>(part_o + o_off) * w;
            acc_hi += esimd::block_load<float, 64>(part_o + o_off + 64u) * w;
        }
    }

    const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    acc_lo *= inv_l;
    acc_hi *= inv_l;
    const size_t out_off = static_cast<size_t>(qh) * 128u;
    if constexpr (HasGate) {
        esimd_simd<float, 64> g_lo = esimd::convert<float>(esimd::block_load<bf16, 64>(gate + out_off));
        esimd_simd<float, 64> g_hi = esimd::convert<float>(esimd::block_load<bf16, 64>(gate + out_off + 64u));
        acc_lo *= 1.0f / (1.0f + esimd::exp(-g_lo));
        acc_hi *= 1.0f / (1.0f + esimd::exp(-g_hi));
    }
    esimd::block_store<bf16, 64>(O + out_off, esimd::convert<bf16>(acc_lo));
    esimd::block_store<bf16, 64>(O + out_off + 64u, esimd::convert<bf16>(acc_hi));
}

struct EsimdSdpaSplitKReduceKernel {
    static constexpr int kWg = 16;
    const float* part_o;
    const float* part_m;
    const float* part_l;
    bf16* O;
    int total_qh;
    int num_splits;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        sdpa_splitk_reduce_impl<false>(it, part_o, part_m, part_l, nullptr, O, total_qh, num_splits);
    }
};

struct EsimdSdpaSplitKReduceGatedKernel {
    static constexpr int kWg = 16;
    const float* part_o;
    const float* part_m;
    const float* part_l;
    const bf16* gate;
    bf16* O;
    int total_qh;
    int num_splits;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        sdpa_splitk_reduce_impl<true>(it, part_o, part_m, part_l, gate, O, total_qh, num_splits);
    }
};

inline size_t sdpa_align_up(size_t v, size_t a) noexcept {
    return (v + a - 1) & ~(a - 1);
}

inline int select_splitk_qgroups(int num_heads, int num_kv_heads, int seq_len_q) noexcept {
    const int m_total = seq_len_q * (num_heads / num_kv_heads);
    if (m_total <= 16) return 2;
    if (m_total <= 64) return 8;
    return 16;
}

inline void splitk_scratch_ptrs(void* base_ptr, int num_heads, int seq_len_q, int num_splits,
                                float*& part_o, float*& part_m, float*& part_l) noexcept {
    const size_t total_slots = static_cast<size_t>(seq_len_q) * num_heads * num_splits;
    const size_t o_bytes = sdpa_align_up(total_slots * 128u * sizeof(float), 256);
    const size_t m_bytes = sdpa_align_up(total_slots * sizeof(float), 256);
    uint8_t* p = static_cast<uint8_t*>(base_ptr);
    part_o = reinterpret_cast<float*>(p);
    part_m = reinterpret_cast<float*>(p + o_bytes);
    part_l = reinterpret_cast<float*>(p + o_bytes + m_bytes);
}

void validate_sdpa_gqa_splitk(const TensorView& Q, const TensorView& K,
                              const TensorView& V, const TensorView& Out,
                              int num_heads, int num_kv_heads,
                              int seq_len_q, int kv_stride,
                              int sliding_window, const TensorView* gate) {
    if (!Q.valid() || !K.valid() || !V.valid() || !Out.valid() ||
        Q.dtype != DType::BF16 || K.dtype != DType::BF16 ||
        V.dtype != DType::BF16 || Out.dtype != DType::BF16) {
        throw AurexException("sdpa_gqa_splitk_bf16 requires valid BF16 Q, K, V, Out");
    }
    if (Q.ndim != 2 || Out.ndim != 2 || Q.shape[0] != seq_len_q ||
        Out.shape[0] != seq_len_q || Out.shape[1] != Q.shape[1] ||
        num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0 ||
        seq_len_q <= 0 || kv_stride <= 0 || Q.shape[1] <= 0 || (Q.shape[1] % num_heads) != 0) {
        throw AurexException("sdpa_gqa_splitk_bf16 invalid Q/Out shape or head/seq/stride configuration");
    }
    const int head_dim = static_cast<int>(Q.shape[1] / num_heads);
    const int gqa_group = num_heads / num_kv_heads;
    if (head_dim != 128 || (gqa_group % 4) != 0) {
        throw AurexException("sdpa_gqa_splitk_bf16 requires head_dim == 128 and gqa % 4 == 0");
    }
    if (((reinterpret_cast<uintptr_t>(K.data) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(V.data) & 63u) != 0)) {
        throw AurexException("sdpa_gqa_splitk_bf16 requires 64B-aligned K and V");
    }
    if (sliding_window < 0 || (sliding_window > 0 && kv_stride < sliding_window)) {
        throw AurexException("sdpa_gqa_splitk_bf16 invalid sliding_window / kv_stride");
    }
    if (gate && gate->valid() && (gate->dtype != DType::BF16 || gate->numel() != Q.numel())) {
        throw AurexException("sdpa_gqa_splitk_bf16 gate must be BF16 matching Q numel");
    }
}

template <int QGroups>
void append_splitk_pass1_full_l0(Context& ctx, ze_command_list_handle_t cl,
                                 const bf16* Q, const bf16* K, const bf16* V,
                                 float* part_o, float* part_m, float* part_l,
                                 const int32_t* d_start_pos, int start_pos_imm,
                                 int num_heads, int num_kv_heads, int seq_len_q,
                                 int kv_stride, int num_splits, float scale,
                                 uint32_t num_wgs) {
    using KT = EsimdSdpaSplitKPass1FullKernel<QGroups>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(KT::kWg), sycl::range<1>(KT::kWg)),
            KT{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
               nullptr, 0, 0, 0, 0, 0, 0, 0.0f});
    }
    const std::string key = "esimd_sdpa_splitk_p1_full_qg" + std::to_string(QGroups);
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 14).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(Q), &Q), "sk_p1f arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(K), &K), "sk_p1f arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(V), &V), "sk_p1f arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(part_o), &part_o), "sk_p1f arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(part_m), &part_m), "sk_p1f arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(part_l), &part_l), "sk_p1f arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(d_start_pos), &d_start_pos), "sk_p1f arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(start_pos_imm), &start_pos_imm), "sk_p1f arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(num_heads), &num_heads), "sk_p1f arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(num_kv_heads), &num_kv_heads), "sk_p1f arg9");
    ze_check(zeKernelSetArgumentValue(zk, 10, sizeof(seq_len_q), &seq_len_q), "sk_p1f arg10");
    ze_check(zeKernelSetArgumentValue(zk, 11, sizeof(kv_stride), &kv_stride), "sk_p1f arg11");
    ze_check(zeKernelSetArgumentValue(zk, 12, sizeof(num_splits), &num_splits), "sk_p1f arg12");
    ze_check(zeKernelSetArgumentValue(zk, 13, sizeof(scale), &scale), "sk_p1f arg13");
    ze_check(zeKernelSetGroupSize(zk, KT::kWg, 1, 1), "setGroupSize(sk_p1f)");
    ze_group_count_t d{num_wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(sk_p1f)");
}

template <int QGroups>
void append_splitk_pass1_sw_l0(Context& ctx, ze_command_list_handle_t cl,
                               const bf16* Q, const bf16* K, const bf16* V,
                               float* part_o, float* part_m, float* part_l,
                               const int32_t* d_start_pos, int start_pos_imm,
                               int num_heads, int num_kv_heads, int seq_len_q,
                               int kv_stride, int num_splits, int sliding_window,
                               float scale, uint32_t num_wgs) {
    using KT = EsimdSdpaSplitKPass1SwKernel<QGroups>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(KT::kWg), sycl::range<1>(KT::kWg)),
            KT{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
               nullptr, 0, 0, 0, 0, 0, 0, 0, 0.0f});
    }
    const std::string key = "esimd_sdpa_splitk_p1_sw_qg" + std::to_string(QGroups);
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 15).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(Q), &Q), "sk_p1s arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(K), &K), "sk_p1s arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(V), &V), "sk_p1s arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(part_o), &part_o), "sk_p1s arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(part_m), &part_m), "sk_p1s arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(part_l), &part_l), "sk_p1s arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(d_start_pos), &d_start_pos), "sk_p1s arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(start_pos_imm), &start_pos_imm), "sk_p1s arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(num_heads), &num_heads), "sk_p1s arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(num_kv_heads), &num_kv_heads), "sk_p1s arg9");
    ze_check(zeKernelSetArgumentValue(zk, 10, sizeof(seq_len_q), &seq_len_q), "sk_p1s arg10");
    ze_check(zeKernelSetArgumentValue(zk, 11, sizeof(kv_stride), &kv_stride), "sk_p1s arg11");
    ze_check(zeKernelSetArgumentValue(zk, 12, sizeof(num_splits), &num_splits), "sk_p1s arg12");
    ze_check(zeKernelSetArgumentValue(zk, 13, sizeof(sliding_window), &sliding_window), "sk_p1s arg13");
    ze_check(zeKernelSetArgumentValue(zk, 14, sizeof(scale), &scale), "sk_p1s arg14");
    ze_check(zeKernelSetGroupSize(zk, KT::kWg, 1, 1), "setGroupSize(sk_p1s)");
    ze_group_count_t d{num_wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(sk_p1s)");
}

// --- bf16 Decode SDPA (Q=1, SDPA_ORDER=1 round-robin K/V scan near 403 GB/s DRAM roof) ---
// Ported from Arc-ISA-Research/bench/bf16_sdpa.cpp with:
//   - group_local_memory_for_overwrite (ZERO local_accessor hidden L0 ABI args)
//   - Native GQA support (kv_head = head / heads_per_kv)
//   - Aligned fast-path (zero branch inner loop) + arbitrary tail seq_len support
//   - Supports D=64 (PER_LANE=2, SPLIT=16), D=128 (PER_LANE=4, SPLIT=16), D=256 (PER_LANE=8, SPLIT=8)
template <int HeadDim, int Split, bool AlignedSeq>
struct SdpaDecodeOrder1Kernel {
    static constexpr int kLanes = 32;
    static constexpr int kPerLane = HeadDim / kLanes;
    static constexpr int kUnroll = (HeadDim == 256) ? 4 : 8;
    static constexpr int kWG = kLanes * Split;
    static constexpr int kShareFloats = 2 * kUnroll * kLanes * Split;
    static constexpr int kPartStride = 2 + kPerLane;
    static constexpr int kPartFloats = Split * kLanes * kPartStride;

    const bf16* Q;
    const bf16* K;
    const bf16* V;
    bf16* O;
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

        using kv_vec = sycl::vec<bf16, kPerLane>;
        using acc_vec = sycl::vec<float, kPerLane>;
        using dot4 = sycl::vec<float, 4>;

        const bf16* qp = Q + static_cast<size_t>(bh) * HeadDim;
        const bf16* kp = K + static_cast<size_t>(kv_bh) * kv_stride * HeadDim;
        const bf16* vp = V + static_cast<size_t>(kv_bh) * kv_stride * HeadDim;

        const acc_vec qv =
            (*reinterpret_cast<const kv_vec*>(qp + d0)).template convert<float>();

        acc_vec acc(0.0f);
        float m = -INFINITY;
        float l = 0.0f;

        const int nblk = AlignedSeq
                             ? (seq_len / (Split * kUnroll))
                             : ((seq_len + Split * kUnroll - 1) / (Split * kUnroll));

        for (int blk = 0; blk < nblk; ++blk) {
            const size_t base_key = static_cast<size_t>(slice + blk * Split) * kUnroll;
            float dots[kUnroll];
            kv_vec vA[kUnroll];

            // Compute Q*K dots on-the-fly without caching full FP32 kA[kUnroll] in GRFs,
            // and hold V as compact BF16 kv_vec[kUnroll] (zero register spill on HeadDim=256!).
            if constexpr (AlignedSeq) {
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const size_t key = base_key + u;
                    const acc_vec kv =
                        (*reinterpret_cast<const kv_vec*>(kp + key * HeadDim + d0)).template convert<float>();
                    if constexpr (kPerLane == 2) {
                        dots[u] = kv[0] * qv[0] + kv[1] * qv[1];
                    } else if constexpr (kPerLane == 4) {
                        dots[u] = sycl::dot(kv, qv);
                    } else {
                        float s = 0.0f;
#pragma unroll
                        for (int j = 0; j < kPerLane; ++j) s += kv[j] * qv[j];
                        dots[u] = s;
                    }
                }
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const size_t key = base_key + u;
                    vA[u] = *reinterpret_cast<const kv_vec*>(vp + key * HeadDim + d0);
                }
            } else {
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const size_t key = base_key + u;
                    if (key < static_cast<size_t>(seq_len)) {
                        const acc_vec kv =
                            (*reinterpret_cast<const kv_vec*>(kp + key * HeadDim + d0)).template convert<float>();
                        if constexpr (kPerLane == 2) {
                            dots[u] = kv[0] * qv[0] + kv[1] * qv[1];
                        } else if constexpr (kPerLane == 4) {
                            dots[u] = sycl::dot(kv, qv);
                        } else {
                            float s = 0.0f;
#pragma unroll
                            for (int j = 0; j < kPerLane; ++j) s += kv[j] * qv[j];
                            dots[u] = s;
                        }
                        vA[u] = *reinterpret_cast<const kv_vec*>(vp + key * HeadDim + d0);
                    } else {
                        dots[u] = 0.0f;
                        vA[u] = kv_vec(bf16(0.0f));
                    }
                }
            }

            // Cross-pass-safe SLM all-reduce (SDPA_REDUCE=1, immune to IGC SIMD narrowing bug).
            const int sbase = (slice * 2 + (blk & 1)) * kUnroll * kLanes;
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                shares[sbase + u * kLanes + lane] = dots[u] * scale;
            }
            sycl::group_barrier(grp);

#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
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
            for (int u = 1; u < kUnroll; ++u) block_max = sycl::fmax(block_max, dots[u]);

            if constexpr (AlignedSeq) {
                const float m_new = sycl::fmax(m, block_max);
                const float alpha = sycl::exp(m - m_new);
                l *= alpha;
                acc *= alpha;
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const float p = sycl::exp(dots[u] - m_new);
                    l += p;
                    acc += vA[u].template convert<float>() * p;
                }
                m = m_new;
            } else {
                if (block_max > -INFINITY) {
                    const float m_new = sycl::fmax(m, block_max);
                    const float alpha = (m > -INFINITY) ? sycl::exp(m - m_new) : 0.0f;
                    l *= alpha;
                    acc *= alpha;
#pragma unroll
                    for (int u = 0; u < kUnroll; ++u) {
                        const float p =
                            (dots[u] > -INFINITY) ? sycl::exp(dots[u] - m_new) : 0.0f;
                        l += p;
                        acc += vA[u].template convert<float>() * p;
                    }
                    m = m_new;
                }
            }
        }

        // End-of-kernel merge across Split slices.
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
                out.template convert<bf16>();
        }
    }
};

template <int HeadDim, int Split>
struct SdpaDecodeOrder1CtrlKernel {
    static constexpr int kWG = SdpaDecodeOrder1Kernel<HeadDim, Split, false>::kWG;
    const bf16* Q;
    const bf16* K;
    const bf16* V;
    bf16* O;
    int num_heads;
    int num_kv_heads;
    const GraphControl* ctrl;
    int kv_stride;
    float scale;

    void operator()(sycl::nd_item<1> it) const {
        SdpaDecodeOrder1Kernel<HeadDim, Split, false>{
            Q, K, V, O, num_heads, num_kv_heads, ctrl->seq_len, kv_stride, scale}(it);
    }
};

// Generic fallback for any head_dim (e.g. non-64/128/256 or very small odd shapes).
struct SdpaDecodeGenericKernel {
    const bf16* Q;
    const bf16* K;
    const bf16* V;
    bf16* O;
    int num_heads;
    int num_kv_heads;
    int head_dim;
    int seq_len;
    int kv_stride;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);
        const int bh = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        constexpr int kWG = 256;

        const int b = bh / num_heads;
        const int h = bh % num_heads;
        const int kv_bh = b * num_kv_heads + (h / (num_heads / num_kv_heads));
        const bf16* qp = Q + static_cast<size_t>(bh) * head_dim;
        const bf16* kp = K + static_cast<size_t>(kv_bh) * kv_stride * head_dim;
        const bf16* vp = V + static_cast<size_t>(kv_bh) * kv_stride * head_dim;
        bf16* op = O + static_cast<size_t>(bh) * head_dim;

        // First pass: max logit over seq_len (each work-item handles a subset of keys).
        float lmax = -INFINITY;
        for (int t = lid; t < seq_len; t += kWG) {
            const bf16* kt = kp + static_cast<size_t>(t) * head_dim;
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
            float gmax = sycl::reduce_over_group(sg, (*smem)[lane], sycl::maximum<float>{});
            if (lane == 0) (*smem)[0] = gmax;
        }
        sycl::group_barrier(grp);
        const float max_logit = (*smem)[0];
        sycl::group_barrier(grp);

        // Second pass: sum of exp.
        float lsum = 0.0f;
        for (int t = lid; t < seq_len; t += kWG) {
            const bf16* kt = kp + static_cast<size_t>(t) * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot += static_cast<float>(qp[d]) * static_cast<float>(kt[d]);
            }
            lsum += sycl::exp(dot * scale - max_logit);
        }
        float sg_sum = sycl::reduce_over_group(sg, lsum, sycl::plus<float>{});
        if (lane == 0) (*smem)[sg_id] = sg_sum;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            float gsum = sycl::reduce_over_group(sg, (*smem)[lane], sycl::plus<float>{});
            if (lane == 0) (*smem)[0] = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        }
        sycl::group_barrier(grp);
        const float inv_sum = (*smem)[0];

        // Third pass: each work-item accumulates output dims d = lid, lid+kWG, ...
        for (int d = lid; d < head_dim; d += kWG) {
            float acc = 0.0f;
            for (int t = 0; t < seq_len; ++t) {
                const bf16* kt = kp + static_cast<size_t>(t) * head_dim;
                float dot = 0.0f;
                for (int k = 0; k < head_dim; ++k) {
                    dot += static_cast<float>(qp[k]) * static_cast<float>(kt[k]);
                }
                const float p = sycl::exp(dot * scale - max_logit) * inv_sum;
                acc += p * static_cast<float>(vp[static_cast<size_t>(t) * head_dim + d]);
            }
            op[d] = bf16(acc);
        }
    }
};

// --- bf16 Prefill FlashAttention (Online Softmax, GQA + Causal early exit) ---
// One sub-group (SG=16) handles 1 (q_pos, head); WG=128 = 8 sub-groups = 8 q_rows.
// Q:   [seq_len_q, num_heads * head_dim]
// K/V: [num_kv_heads, kv_stride, head_dim]
// Out: [seq_len_q, num_heads * head_dim]
template <int HeadDim>
struct SdpaPrefillFlashKernel {
    static constexpr int kSG = 16;
    static constexpr int kWG = 128; // 8 sub-groups per WG
    static constexpr int kRowsPerWG = kWG / kSG;
    static constexpr int kDPerLane = HeadDim / kSG; // 4 (D=64), 8 (D=128), 16 (D=256)
    static constexpr int kTileKV = 16;

    const bf16* Q;
    const bf16* K;
    const bf16* V;
    bf16* O;
    int num_heads;
    int num_kv_heads;
    int seq_len_q;
    int seq_len_kv;
    int kv_stride;
    int causal;
    int start_pos;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int total_qh = seq_len_q * num_heads;
        const int qh = static_cast<int>(it.get_group(0)) * kRowsPerWG + sg_id;
        if (qh >= total_qh) return;

        const int q_pos = qh / num_heads;
        const int h = qh % num_heads;
        const int kv_h = h / (num_heads / num_kv_heads);

        const int max_key = causal ? sycl::min(seq_len_kv - 1, start_pos + q_pos) : (seq_len_kv - 1);
        const bf16* qp = Q + (static_cast<size_t>(q_pos) * num_heads + h) * HeadDim;
        const bf16* kp = K + static_cast<size_t>(kv_h) * kv_stride * HeadDim;
        const bf16* vp = V + static_cast<size_t>(kv_h) * kv_stride * HeadDim;
        bf16* op = O + (static_cast<size_t>(q_pos) * num_heads + h) * HeadDim;

        float q_reg[kDPerLane];
        float acc[kDPerLane];
#pragma unroll
        for (int i = 0; i < kDPerLane; ++i) {
            q_reg[i] = static_cast<float>(qp[lane * kDPerLane + i]);
            acc[i] = 0.0f;
        }

        float m = -INFINITY;
        float l = 0.0f;

        for (int kb = 0; kb <= max_key; kb += kTileKV) {
            const int kend = sycl::min(kb + kTileKV, max_key + 1);
            float tile_scores[kTileKV];
            float tile_max = -INFINITY;

            for (int u = 0; u < kTileKV; ++u) {
                const int k_pos = kb + u;
                if (k_pos < kend) {
                    const bf16* krow = kp + static_cast<size_t>(k_pos) * HeadDim + lane * kDPerLane;
                    float partial = 0.0f;
#pragma unroll
                    for (int i = 0; i < kDPerLane; ++i) {
                        partial += q_reg[i] * static_cast<float>(krow[i]);
                    }
                    const float dot =
                        sycl::reduce_over_group(sg, partial, sycl::plus<float>{}) * scale;
                    tile_scores[u] = dot;
                    tile_max = sycl::fmax(tile_max, dot);
                } else {
                    tile_scores[u] = -INFINITY;
                }
            }

            if (tile_max > -INFINITY) {
                // Two-sided safe online softmax rescaling (exponent always <= 0 -> no inf/NaN).
                const float m_new = sycl::fmax(m, tile_max);
                const float rescale_prev = (m > -INFINITY) ? sycl::exp(m - m_new) : 0.0f;
                l *= rescale_prev;
#pragma unroll
                for (int i = 0; i < kDPerLane; ++i) acc[i] *= rescale_prev;

                for (int u = 0; u < kTileKV; ++u) {
                    const int k_pos = kb + u;
                    if (k_pos < kend) {
                        const float p = sycl::exp(tile_scores[u] - m_new);
                        l += p;
                        const bf16* vrow =
                            vp + static_cast<size_t>(k_pos) * HeadDim + lane * kDPerLane;
#pragma unroll
                        for (int i = 0; i < kDPerLane; ++i) {
                            acc[i] += p * static_cast<float>(vrow[i]);
                        }
                    }
                }
                m = m_new;
            }
        }

        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
        for (int i = 0; i < kDPerLane; ++i) {
            op[lane * kDPerLane + i] = bf16(acc[i] * inv_l);
        }
    }
};

struct SdpaPrefillGenericKernel {
    const bf16* Q;
    const bf16* K;
    const bf16* V;
    bf16* O;
    int num_heads;
    int num_kv_heads;
    int head_dim;
    int seq_len_q;
    int seq_len_kv;
    int kv_stride;
    int causal;
    int start_pos;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int qh = static_cast<int>(it.get_group(0)) * 8 + sg_id;
        if (qh >= seq_len_q * num_heads) return;

        const int q_pos = qh / num_heads;
        const int h = qh % num_heads;
        const int kv_h = h / (num_heads / num_kv_heads);
        const int max_key = causal ? sycl::min(seq_len_kv - 1, start_pos + q_pos) : (seq_len_kv - 1);

        const bf16* qp = Q + (static_cast<size_t>(q_pos) * num_heads + h) * head_dim;
        const bf16* kp = K + static_cast<size_t>(kv_h) * kv_stride * head_dim;
        const bf16* vp = V + static_cast<size_t>(kv_h) * kv_stride * head_dim;
        bf16* op = O + (static_cast<size_t>(q_pos) * num_heads + h) * head_dim;

        float m = -INFINITY;
        for (int t = 0; t <= max_key; ++t) {
            const bf16* kt = kp + static_cast<size_t>(t) * head_dim;
            float part = 0.0f;
            for (int d = lane; d < head_dim; d += 16) {
                part += static_cast<float>(qp[d]) * static_cast<float>(kt[d]);
            }
            const float s = sycl::reduce_over_group(sg, part, sycl::plus<float>{}) * scale;
            m = sycl::fmax(m, s);
        }
        float l = 0.0f;
        for (int t = 0; t <= max_key; ++t) {
            const bf16* kt = kp + static_cast<size_t>(t) * head_dim;
            float part = 0.0f;
            for (int d = lane; d < head_dim; d += 16) {
                part += static_cast<float>(qp[d]) * static_cast<float>(kt[d]);
            }
            const float s = sycl::reduce_over_group(sg, part, sycl::plus<float>{}) * scale;
            l += sycl::exp(s - m);
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d = lane; d < head_dim; d += 16) {
            float acc = 0.0f;
            for (int t = 0; t <= max_key; ++t) {
                const bf16* kt = kp + static_cast<size_t>(t) * head_dim;
                float part = 0.0f;
                for (int k = 0; k < head_dim; ++k) {
                    part += static_cast<float>(qp[k]) * static_cast<float>(kt[k]);
                }
                const float p = sycl::exp(part * scale - m) * inv_l;
                acc += p * static_cast<float>(vp[static_cast<size_t>(t) * head_dim + d]);
            }
            op[d] = bf16(acc);
        }
    }
};

// --- bf16 Prefill / Bidi / Masked FlashAttention with BSHD K/V ---
// Q:    [seq_len_q, num_heads * HeadDim]
// K/V:  [seq_len_kv, num_kv_heads * HeadDim] BSHD
// Out:  [seq_len_q, num_heads * HeadDim]
// Mask: optional F32 [seq_len_q, seq_len_kv] additive bias (nullptr = none)
template <int HeadDim>
struct SdpaPrefillBshdFlashKernel {
    static constexpr int kSG = 16;
    static constexpr int kWG = 128;
    static constexpr int kRowsPerWG = kWG / kSG;
    static constexpr int kPaddedD = ((HeadDim + kSG - 1) / kSG) * kSG;
    static constexpr int kDPerLane = kPaddedD / kSG;
    static constexpr int kTileKV = 16;

    const bf16* Q;
    const bf16* K;
    const bf16* V;
    const float* Mask;
    bf16* O;
    int num_heads;
    int num_kv_heads;
    int seq_len_q;
    int seq_len_kv;
    int causal;
    int start_pos;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int total_qh = seq_len_q * num_heads;
        const int qh = static_cast<int>(it.get_group(0)) * kRowsPerWG + sg_id;
        if (qh >= total_qh) return;

        const int q_pos = qh / num_heads;
        const int h = qh % num_heads;
        const int kv_h = h / (num_heads / num_kv_heads);
        const int kv_dim = num_kv_heads * HeadDim;

        const int max_key = causal ? sycl::min(seq_len_kv - 1, start_pos + q_pos) : (seq_len_kv - 1);
        const bf16* qp = Q + (static_cast<size_t>(q_pos) * num_heads + h) * HeadDim;
        const bf16* kp = K + static_cast<size_t>(kv_h) * HeadDim;
        const bf16* vp = V + static_cast<size_t>(kv_h) * HeadDim;
        const float* mp = Mask ? (Mask + static_cast<size_t>(q_pos) * seq_len_kv) : nullptr;
        bf16* op = O + (static_cast<size_t>(q_pos) * num_heads + h) * HeadDim;

        float q_reg[kDPerLane];
        float acc[kDPerLane];
#pragma unroll
        for (int i = 0; i < kDPerLane; ++i) {
            const int d = lane * kDPerLane + i;
            q_reg[i] = (d < HeadDim) ? static_cast<float>(qp[d]) : 0.0f;
            acc[i] = 0.0f;
        }

        float m = -INFINITY;
        float l = 0.0f;

        for (int kb = 0; kb <= max_key; kb += kTileKV) {
            const int kend = sycl::min(kb + kTileKV, max_key + 1);
            float tile_scores[kTileKV];
            float tile_max = -INFINITY;

            for (int u = 0; u < kTileKV; ++u) {
                const int k_pos = kb + u;
                if (k_pos < kend) {
                    const bf16* krow = kp + static_cast<size_t>(k_pos) * kv_dim;
                    float partial = 0.0f;
#pragma unroll
                    for (int i = 0; i < kDPerLane; ++i) {
                        const int d = lane * kDPerLane + i;
                        if (d < HeadDim) {
                            partial += q_reg[i] * static_cast<float>(krow[d]);
                        }
                    }
                    float dot = sycl::reduce_over_group(sg, partial, sycl::plus<float>{}) * scale;
                    if (mp) {
                        dot += mp[k_pos];
                    }
                    tile_scores[u] = dot;
                    tile_max = sycl::fmax(tile_max, dot);
                } else {
                    tile_scores[u] = -INFINITY;
                }
            }

            if (tile_max > -INFINITY) {
                const float m_new = sycl::fmax(m, tile_max);
                const float rescale_prev = (m > -INFINITY) ? sycl::exp(m - m_new) : 0.0f;
                l *= rescale_prev;
#pragma unroll
                for (int i = 0; i < kDPerLane; ++i) acc[i] *= rescale_prev;

                for (int u = 0; u < kTileKV; ++u) {
                    const int k_pos = kb + u;
                    if (k_pos < kend) {
                        const float p = sycl::exp(tile_scores[u] - m_new);
                        l += p;
                        const bf16* vrow = vp + static_cast<size_t>(k_pos) * kv_dim;
#pragma unroll
                        for (int i = 0; i < kDPerLane; ++i) {
                            const int d = lane * kDPerLane + i;
                            if (d < HeadDim) {
                                acc[i] += p * static_cast<float>(vrow[d]);
                            }
                        }
                    }
                }
                m = m_new;
            }
        }

        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
        for (int i = 0; i < kDPerLane; ++i) {
            const int d = lane * kDPerLane + i;
            if (d < HeadDim) {
                op[d] = bf16(acc[i] * inv_l);
            }
        }
    }
};

struct SdpaPrefillBshdGenericKernel {
    const bf16* Q;
    const bf16* K;
    const bf16* V;
    const float* Mask;
    bf16* O;
    int num_heads;
    int num_kv_heads;
    int head_dim;
    int seq_len_q;
    int seq_len_kv;
    int causal;
    int start_pos;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int qh = static_cast<int>(it.get_group(0)) * 8 + sg_id;
        if (qh >= seq_len_q * num_heads) return;

        const int q_pos = qh / num_heads;
        const int h = qh % num_heads;
        const int kv_h = h / (num_heads / num_kv_heads);
        const int kv_dim = num_kv_heads * head_dim;
        const int max_key = causal ? sycl::min(seq_len_kv - 1, start_pos + q_pos) : (seq_len_kv - 1);

        const bf16* qp = Q + (static_cast<size_t>(q_pos) * num_heads + h) * head_dim;
        const bf16* kp = K + static_cast<size_t>(kv_h) * head_dim;
        const bf16* vp = V + static_cast<size_t>(kv_h) * head_dim;
        const float* mp = Mask ? (Mask + static_cast<size_t>(q_pos) * seq_len_kv) : nullptr;
        bf16* op = O + (static_cast<size_t>(q_pos) * num_heads + h) * head_dim;

        float m = -INFINITY;
        for (int t = 0; t <= max_key; ++t) {
            const bf16* kt = kp + static_cast<size_t>(t) * kv_dim;
            float part = 0.0f;
            for (int d = lane; d < head_dim; d += 16) {
                part += static_cast<float>(qp[d]) * static_cast<float>(kt[d]);
            }
            float s = sycl::reduce_over_group(sg, part, sycl::plus<float>{}) * scale;
            if (mp) s += mp[t];
            m = sycl::fmax(m, s);
        }
        float l = 0.0f;
        for (int t = 0; t <= max_key; ++t) {
            const bf16* kt = kp + static_cast<size_t>(t) * kv_dim;
            float part = 0.0f;
            for (int d = lane; d < head_dim; d += 16) {
                part += static_cast<float>(qp[d]) * static_cast<float>(kt[d]);
            }
            float s = sycl::reduce_over_group(sg, part, sycl::plus<float>{}) * scale;
            if (mp) s += mp[t];
            l += sycl::exp(s - m);
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d = lane; d < head_dim; d += 16) {
            float acc = 0.0f;
            for (int t = 0; t <= max_key; ++t) {
                const bf16* kt = kp + static_cast<size_t>(t) * kv_dim;
                float part = 0.0f;
                for (int k = 0; k < head_dim; ++k) {
                    part += static_cast<float>(qp[k]) * static_cast<float>(kt[k]);
                }
                float s = part * scale;
                if (mp) s += mp[t];
                const float p = sycl::exp(s - m) * inv_l;
                acc += p * static_cast<float>(vp[static_cast<size_t>(t) * kv_dim + d]);
            }
            op[d] = bf16(acc);
        }
    }
};

struct DecodeMeta {
    int B = 1;
    int head_dim = 0;
    int kv_stride = 0;
    float scale = 0.0f;
};

DecodeMeta validate_sdpa_decode(const TensorView& Q, const TensorView& K,
                                const TensorView& V, const TensorView& Out,
                                int num_heads, int num_kv_heads,
                                int seq_len, int max_seq_len, float scale) {
    if (!Q.valid() || !K.valid() || !V.valid() || !Out.valid() ||
        Q.dtype != DType::BF16 || K.dtype != DType::BF16 ||
        V.dtype != DType::BF16 || Out.dtype != DType::BF16) {
        throw AurexException("sdpa_decode_bf16 requires valid BF16 Q, K, V, Out");
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0 || seq_len <= 0) {
        throw AurexException("sdpa_decode_bf16 invalid head/seq configuration");
    }
    DecodeMeta meta;
    if (Q.ndim == 3) {
        meta.B = static_cast<int>(Q.shape[0]);
        meta.head_dim = static_cast<int>(Q.shape[2]);
    } else if (Q.ndim == 2) {
        meta.B = static_cast<int>(Q.shape[0]);
        meta.head_dim = static_cast<int>(Q.shape[1] / num_heads);
    } else {
        throw AurexException("sdpa_decode_bf16 Q must be 2D [B, H*D] or 3D [B, H, D]");
    }
    if (meta.head_dim <= 0) {
        throw AurexException("sdpa_decode_bf16 invalid head_dim");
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
        throw AurexException("sdpa_decode_bf16 kv_stride < seq_len");
    }
    meta.scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(meta.head_dim)));
    return meta;
}

template <int HeadDim, int Split, bool AlignedSeq>
void launch_decode_order1_eager(Context& ctx, const TensorView& Q,
                                const TensorView& K, const TensorView& V,
                                const TensorView& Out, int bh_total,
                                int num_heads, int num_kv_heads,
                                int seq_len, int kv_stride, float scale) {
    using KT = SdpaDecodeOrder1Kernel<HeadDim, Split, AlignedSeq>;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(bh_total) * KT::kWG),
                          sycl::range<1>(KT::kWG)),
        KT{Q.ptr<bf16>(), K.ptr<bf16>(), V.ptr<bf16>(), Out.ptr<bf16>(),
           num_heads, num_kv_heads, seq_len, kv_stride, scale});
}

template <int HeadDim, int Split, bool AlignedSeq>
std::string append_decode_order1_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& Q, const TensorView& K,
                                    const TensorView& V, const TensorView& Out,
                                    int bh_total, int num_heads, int num_kv_heads,
                                    int seq_len, int kv_stride, float scale) {
    using KT = SdpaDecodeOrder1Kernel<HeadDim, Split, AlignedSeq>;
    const std::string key = "sdpa_decode_o1_d" + std::to_string(HeadDim) + "_s" +
                            std::to_string(Split) + (AlignedSeq ? "_aligned" : "_tail");
    const bf16* qp = Q.ptr<bf16>();
    const bf16* kp = K.ptr<bf16>();
    const bf16* vp = V.ptr<bf16>();
    bf16* op = Out.ptr<bf16>();
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(qp), &qp), "sdpa arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(kp), &kp), "sdpa arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(vp), &vp), "sdpa arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "sdpa arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_heads), &num_heads), "sdpa arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_kv_heads), &num_kv_heads), "sdpa arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(seq_len), &seq_len), "sdpa arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(kv_stride), &kv_stride), "sdpa arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(scale), &scale), "sdpa arg8");
    ze_check(zeKernelSetGroupSize(zk, KT::kWG, 1, 1), "setGroupSize(sdpa_decode)");
    ze_group_count_t d{static_cast<uint32_t>(bh_total), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(sdpa_decode)");
    return key;
}

template <int HeadDim>
std::string append_prefill_flash_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& Q, const TensorView& K,
                                    const TensorView& V, const TensorView& Out,
                                    int num_heads, int num_kv_heads,
                                    int seq_len_q, int seq_len_kv, int kv_stride,
                                    int causal, int start_pos, float scale) {
    using KT = SdpaPrefillFlashKernel<HeadDim>;
    const std::string key = "sdpa_prefill_flash_d" + std::to_string(HeadDim);
    const bf16* qp = Q.ptr<bf16>();
    const bf16* kp = K.ptr<bf16>();
    const bf16* vp = V.ptr<bf16>();
    bf16* op = Out.ptr<bf16>();
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 12).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(qp), &qp), "prefill arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(kp), &kp), "prefill arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(vp), &vp), "prefill arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "prefill arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_heads), &num_heads), "prefill arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_kv_heads), &num_kv_heads), "prefill arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(seq_len_q), &seq_len_q), "prefill arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(seq_len_kv), &seq_len_kv), "prefill arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(kv_stride), &kv_stride), "prefill arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(causal), &causal), "prefill arg9");
    ze_check(zeKernelSetArgumentValue(zk, 10, sizeof(start_pos), &start_pos), "prefill arg10");
    ze_check(zeKernelSetArgumentValue(zk, 11, sizeof(scale), &scale), "prefill arg11");
    const uint32_t wgs = static_cast<uint32_t>(
        (seq_len_q * num_heads + KT::kRowsPerWG - 1) / KT::kRowsPerWG);
    ze_check(zeKernelSetGroupSize(zk, KT::kWG, 1, 1), "setGroupSize(sdpa_prefill)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(sdpa_prefill)");
    return key;
}

} // namespace

void sdpa_decode_bf16(Context& ctx, const TensorView& Q,
                      const TensorView& K_cache, const TensorView& V_cache,
                      const TensorView& Out,
                      int num_heads, int num_kv_heads,
                      int seq_len, int max_seq_len, float scale) {
    const auto meta = validate_sdpa_decode(Q, K_cache, V_cache, Out, num_heads,
                                           num_kv_heads, seq_len, max_seq_len, scale);
    const int bh_total = meta.B * num_heads;

    if (meta.head_dim == 128) {
        if ((seq_len % 128) == 0) {
            launch_decode_order1_eager<128, 16, true>(
                ctx, Q, K_cache, V_cache, Out, bh_total, num_heads, num_kv_heads,
                seq_len, meta.kv_stride, meta.scale);
        } else {
            launch_decode_order1_eager<128, 16, false>(
                ctx, Q, K_cache, V_cache, Out, bh_total, num_heads, num_kv_heads,
                seq_len, meta.kv_stride, meta.scale);
        }
        return;
    }
    if (meta.head_dim == 64) {
        if ((seq_len % 128) == 0) {
            launch_decode_order1_eager<64, 16, true>(
                ctx, Q, K_cache, V_cache, Out, bh_total, num_heads, num_kv_heads,
                seq_len, meta.kv_stride, meta.scale);
        } else {
            launch_decode_order1_eager<64, 16, false>(
                ctx, Q, K_cache, V_cache, Out, bh_total, num_heads, num_kv_heads,
                seq_len, meta.kv_stride, meta.scale);
        }
        return;
    }
    if (meta.head_dim == 256) {
        if ((seq_len % 32) == 0) {
            launch_decode_order1_eager<256, 8, true>(
                ctx, Q, K_cache, V_cache, Out, bh_total, num_heads, num_kv_heads,
                seq_len, meta.kv_stride, meta.scale);
        } else {
            launch_decode_order1_eager<256, 8, false>(
                ctx, Q, K_cache, V_cache, Out, bh_total, num_heads, num_kv_heads,
                seq_len, meta.kv_stride, meta.scale);
        }
        return;
    }

    constexpr int wg = 256;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(bh_total) * wg),
                          sycl::range<1>(wg)),
        SdpaDecodeGenericKernel{Q.ptr<bf16>(), K_cache.ptr<bf16>(), V_cache.ptr<bf16>(),
                                Out.ptr<bf16>(), num_heads, num_kv_heads,
                                meta.head_dim, seq_len, meta.kv_stride, meta.scale});
}

void sdpa_prefill_bf16(Context& ctx, const TensorView& Q,
                       const TensorView& K, const TensorView& V,
                       const TensorView& Out,
                       int num_heads, int num_kv_heads,
                       int seq_len_q, int seq_len_kv,
                       bool causal, int start_pos, int kv_stride, float scale,
                       int sliding_window, const TensorView* gate) {
    if (!Q.valid() || !K.valid() || !V.valid() || !Out.valid() ||
        Q.dtype != DType::BF16 || K.dtype != DType::BF16 ||
        V.dtype != DType::BF16 || Out.dtype != DType::BF16) {
        throw AurexException("sdpa_prefill_bf16 requires valid BF16 Q, K, V, Out");
    }
    if (Q.ndim != 2 || Out.ndim != 2 || Q.shape[0] != seq_len_q ||
        Out.shape[0] != seq_len_q || Out.shape[1] != Q.shape[1] ||
        num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0 ||
        seq_len_q <= 0 || seq_len_kv <= 0 || start_pos < 0 ||
        Q.shape[1] <= 0 || (Q.shape[1] % num_heads) != 0) {
        throw AurexException("sdpa_prefill_bf16 invalid Q/Out shape or head/seq configuration");
    }
    const int head_dim = static_cast<int>(Q.shape[1] / num_heads);
    const int stride = (kv_stride > 0) ? kv_stride
                                       : ((K.ndim == 3) ? static_cast<int>(K.shape[1]) : seq_len_kv);
    if (stride <= 0 || (sliding_window == 0 && seq_len_kv > stride)) {
        throw AurexException("sdpa_prefill_bf16 invalid kv_stride / seq_len_kv");
    }
    const float sc = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const int causal_i = causal ? 1 : 0;
    const bool has_gate = (gate != nullptr && gate->valid());
    if (has_gate) {
        if (gate->dtype != DType::BF16 || gate->numel() != Q.numel()) {
            throw AurexException("sdpa_prefill_bf16 gate must be BF16 matching Q numel");
        }
    }
    if (sliding_window < 0) {
        throw AurexException("sdpa_prefill_bf16 invalid negative sliding_window");
    }
    if (sliding_window > 0 && stride < sliding_window) {
        throw AurexException("sdpa_prefill_bf16 kv_stride must be >= sliding_window");
    }

    const int gqa_group = num_heads / num_kv_heads;
    const bool aligned_64 = ((reinterpret_cast<uintptr_t>(K.data) & 63u) == 0) &&
                            ((reinterpret_cast<uintptr_t>(V.data) & 63u) == 0);
    if (head_dim == 128 && (gqa_group % 4) == 0 && aligned_64) {
        const bf16* gate_ptr = has_gate ? gate->ptr<bf16>() : nullptr;
        const bool use_g8 = ((gqa_group % 8) == 0);
        const bool use_sw = (sliding_window > 0);
        auto launch_esimd = [&]<bool HG, bool SW, int GT>(const char* name) {
            using KT = EsimdSdpaPrefillD128GqaKernel<HG, SW, GT>;
            (void)ctx.kernel_registry().get_or_load<KT>(ctx, name, 14);
            const size_t wgs = static_cast<size_t>(seq_len_q) * static_cast<size_t>(num_heads / GT);
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs * KT::kWg), sycl::range<1>(KT::kWg)),
                KT{Q.ptr<bf16>(), K.ptr<bf16>(), V.ptr<bf16>(), gate_ptr, Out.ptr<bf16>(),
                   num_heads, num_kv_heads, seq_len_q, seq_len_kv, stride,
                   causal_i, start_pos, sliding_window, sc});
        };
        if (use_g8) {
            if (has_gate && use_sw)       launch_esimd.template operator()<true,  true,  8>("esimd_sdpa_prefill_d128_g8_sw_gate");
            else if (has_gate && !use_sw) launch_esimd.template operator()<true,  false, 8>("esimd_sdpa_prefill_d128_g8_gate");
            else if (!has_gate && use_sw) launch_esimd.template operator()<false, true,  8>("esimd_sdpa_prefill_d128_g8_sw");
            else                          launch_esimd.template operator()<false, false, 8>("esimd_sdpa_prefill_d128_g8");
        } else {
            if (has_gate && use_sw)       launch_esimd.template operator()<true,  true,  4>("esimd_sdpa_prefill_d128_g4_sw_gate");
            else if (has_gate && !use_sw) launch_esimd.template operator()<true,  false, 4>("esimd_sdpa_prefill_d128_g4_gate");
            else if (!has_gate && use_sw) launch_esimd.template operator()<false, true,  4>("esimd_sdpa_prefill_d128_g4_sw");
            else                          launch_esimd.template operator()<false, false, 4>("esimd_sdpa_prefill_d128_g4");
        }
        return;
    }
    if (sliding_window > 0 || has_gate) {
        throw AurexException("sdpa_prefill_bf16 sliding_window/gate require head_dim==128, gqa%4==0, and 64B-aligned K/V");
    }

    auto launch_flash = [&](auto tag) {
        constexpr int D = decltype(tag)::value;
        using KT = SdpaPrefillFlashKernel<D>;
        const int wgs = (seq_len_q * num_heads + KT::kRowsPerWG - 1) / KT::kRowsPerWG;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * KT::kWG),
                              sycl::range<1>(KT::kWG)),
            KT{Q.ptr<bf16>(), K.ptr<bf16>(), V.ptr<bf16>(), Out.ptr<bf16>(),
               num_heads, num_kv_heads, seq_len_q, seq_len_kv, stride,
               causal_i, start_pos, sc});
    };

    if (head_dim == 64) {
        launch_flash(std::integral_constant<int, 64>{});
    } else if (head_dim == 128) {
        launch_flash(std::integral_constant<int, 128>{});
    } else if (head_dim == 256) {
        launch_flash(std::integral_constant<int, 256>{});
    } else {
        const int wgs = (seq_len_q * num_heads + 7) / 8;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128),
                              sycl::range<1>(128)),
            SdpaPrefillGenericKernel{Q.ptr<bf16>(), K.ptr<bf16>(), V.ptr<bf16>(),
                                     Out.ptr<bf16>(), num_heads, num_kv_heads, head_dim,
                                     seq_len_q, seq_len_kv, stride, causal_i, start_pos, sc});
    }
}

void sdpa_prefill_bshd_bf16(Context& ctx, const TensorView& Q,
                            const TensorView& K, const TensorView& V,
                            const TensorView& Out,
                            int num_heads, int num_kv_heads,
                            int seq_len_q, int seq_len_kv,
                            bool causal, int start_pos,
                            float scale,
                            const TensorView* mask) {
    if (!Q.valid() || !K.valid() || !V.valid() || !Out.valid() ||
        Q.dtype != DType::BF16 || K.dtype != DType::BF16 ||
        V.dtype != DType::BF16 || Out.dtype != DType::BF16) {
        throw AurexException("sdpa_prefill_bshd_bf16 requires valid BF16 Q, K, V, Out");
    }
    if (mask && mask->valid() && mask->dtype != DType::F32) {
        throw AurexException("sdpa_prefill_bshd_bf16 requires F32 mask");
    }
    if (Q.ndim != 2 || Out.ndim != 2 || Q.shape[0] != seq_len_q ||
        Out.shape[0] != seq_len_q || Out.shape[1] != Q.shape[1] ||
        num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0 ||
        seq_len_q <= 0 || seq_len_kv <= 0 || start_pos < 0 ||
        Q.shape[1] <= 0 || (Q.shape[1] % num_heads) != 0) {
        throw AurexException("sdpa_prefill_bshd_bf16 invalid Q/Out shape or head/seq configuration");
    }
    const int head_dim = static_cast<int>(Q.shape[1] / num_heads);
    const float sc = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const int causal_i = causal ? 1 : 0;
    const float* mask_ptr = (mask && mask->valid()) ? mask->ptr<float>() : nullptr;

    auto launch_flash = [&](auto tag) {
        constexpr int D = decltype(tag)::value;
        using KT = SdpaPrefillBshdFlashKernel<D>;
        const int wgs = (seq_len_q * num_heads + KT::kRowsPerWG - 1) / KT::kRowsPerWG;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * KT::kWG),
                              sycl::range<1>(KT::kWG)),
            KT{Q.ptr<bf16>(), K.ptr<bf16>(), V.ptr<bf16>(), mask_ptr, Out.ptr<bf16>(),
               num_heads, num_kv_heads, seq_len_q, seq_len_kv, causal_i, start_pos, sc});
    };

    if (head_dim == 64) {
        launch_flash(std::integral_constant<int, 64>{});
    } else if (head_dim == 72) {
        launch_flash(std::integral_constant<int, 72>{});
    } else if (head_dim == 128) {
        launch_flash(std::integral_constant<int, 128>{});
    } else if (head_dim == 256) {
        launch_flash(std::integral_constant<int, 256>{});
    } else {
        const int wgs = (seq_len_q * num_heads + 7) / 8;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128),
                              sycl::range<1>(128)),
            SdpaPrefillBshdGenericKernel{Q.ptr<bf16>(), K.ptr<bf16>(), V.ptr<bf16>(),
                                         mask_ptr, Out.ptr<bf16>(), num_heads, num_kv_heads,
                                         head_dim, seq_len_q, seq_len_kv, causal_i, start_pos, sc});
    }
}

void sdpa_gqa_splitk_bf16(Context& ctx, const TensorView& Q,
                          const TensorView& K_cache, const TensorView& V_cache,
                          const TensorView& Out,
                          int num_heads, int num_kv_heads,
                          int seq_len_q, int start_pos, int kv_stride,
                          float scale, int sliding_window,
                          const TensorView* gate) {
    validate_sdpa_gqa_splitk(Q, K_cache, V_cache, Out, num_heads, num_kv_heads,
                             seq_len_q, kv_stride, sliding_window, gate);
    if (start_pos < 0 || (sliding_window == 0 && start_pos + seq_len_q > kv_stride)) {
        throw AurexException("sdpa_gqa_splitk_bf16 start_pos out of kv_stride bounds");
    }
    if (sliding_window > 0) {
        const int t_min = std::max(0, start_pos - sliding_window + 1);
        const int active_span = (start_pos + seq_len_q) - t_min;
        if (kv_stride < active_span) {
            throw AurexException("sdpa_gqa_splitk_bf16 kv_stride too small for sliding_window multi-token span");
        }
    }
    const float sc = (scale > 0.0f) ? scale : (1.0f / std::sqrt(128.0f));
    const bool has_gate = (gate != nullptr && gate->valid());
    const int num_splits = l0::sdpa_gqa_splitk_num_splits(seq_len_q, sliding_window);
    const int qgroups = select_splitk_qgroups(num_heads, num_kv_heads, seq_len_q);
    const int heads_per_kv = num_heads / num_kv_heads;
    const int m_total = seq_len_q * heads_per_kv;
    const int num_m_blocks = (m_total + qgroups * 8 - 1) / (qgroups * 8);
    const size_t num_wgs = static_cast<size_t>(num_kv_heads) * num_splits * num_m_blocks;

    const size_t scratch_bytes = l0::sdpa_gqa_splitk_scratch_bytes(num_heads, seq_len_q, num_splits);
    void* scratch = ctx.scratch_buffer(scratch_bytes);
    float* part_o = nullptr;
    float* part_m = nullptr;
    float* part_l = nullptr;
    splitk_scratch_ptrs(scratch, num_heads, seq_len_q, num_splits, part_o, part_m, part_l);

    auto launch_p1_full = [&]<int QG>() {
        using KT = EsimdSdpaSplitKPass1FullKernel<QG>;
        const std::string key = "esimd_sdpa_splitk_p1_full_qg" + std::to_string(QG);
        (void)ctx.kernel_registry().get_or_load<KT>(ctx, key, 14);
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(num_wgs * KT::kWg), sycl::range<1>(KT::kWg)),
            KT{Q.ptr<bf16>(), K_cache.ptr<bf16>(), V_cache.ptr<bf16>(),
               part_o, part_m, part_l, nullptr, start_pos,
               num_heads, num_kv_heads, seq_len_q, kv_stride, num_splits, sc});
    };
    auto launch_p1_sw = [&]<int QG>() {
        using KT = EsimdSdpaSplitKPass1SwKernel<QG>;
        const std::string key = "esimd_sdpa_splitk_p1_sw_qg" + std::to_string(QG);
        (void)ctx.kernel_registry().get_or_load<KT>(ctx, key, 15);
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(num_wgs * KT::kWg), sycl::range<1>(KT::kWg)),
            KT{Q.ptr<bf16>(), K_cache.ptr<bf16>(), V_cache.ptr<bf16>(),
               part_o, part_m, part_l, nullptr, start_pos,
               num_heads, num_kv_heads, seq_len_q, kv_stride, num_splits, sliding_window, sc});
    };

    if (sliding_window > 0) {
        if (qgroups == 2) launch_p1_sw.template operator()<2>();
        else if (qgroups == 8) launch_p1_sw.template operator()<8>();
        else launch_p1_sw.template operator()<16>();
    } else {
        if (qgroups == 2) launch_p1_full.template operator()<2>();
        else if (qgroups == 8) launch_p1_full.template operator()<8>();
        else launch_p1_full.template operator()<16>();
    }

    const int total_qh = seq_len_q * num_heads;
    const size_t red_wgs = static_cast<size_t>((total_qh + 15) / 16);
    if (has_gate) {
        using RK = EsimdSdpaSplitKReduceGatedKernel;
        (void)ctx.kernel_registry().get_or_load<RK>(ctx, "esimd_sdpa_splitk_p2_gated", 7);
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(red_wgs * RK::kWg), sycl::range<1>(RK::kWg)),
            RK{part_o, part_m, part_l, gate->ptr<bf16>(), Out.ptr<bf16>(), total_qh, num_splits});
    } else {
        using RK = EsimdSdpaSplitKReduceKernel;
        (void)ctx.kernel_registry().get_or_load<RK>(ctx, "esimd_sdpa_splitk_p2", 6);
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(red_wgs * RK::kWg), sycl::range<1>(RK::kWg)),
            RK{part_o, part_m, part_l, Out.ptr<bf16>(), total_qh, num_splits});
    }
}

namespace detail {
std::string append_sdpa_decode_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& Q,
                                       const TensorView& K_cache,
                                       const TensorView& V_cache,
                                       const TensorView& Out,
                                       int num_heads, int num_kv_heads,
                                       int seq_len, int max_seq_len, float scale) {
    const auto meta = validate_sdpa_decode(Q, K_cache, V_cache, Out, num_heads,
                                           num_kv_heads, seq_len, max_seq_len, scale);
    const int bh_total = meta.B * num_heads;

    if (meta.head_dim == 128) {
        if ((seq_len % 128) == 0) {
            return append_decode_order1_l0<128, 16, true>(
                ctx, cmd_list, Q, K_cache, V_cache, Out, bh_total, num_heads,
                num_kv_heads, seq_len, meta.kv_stride, meta.scale);
        }
        return append_decode_order1_l0<128, 16, false>(
            ctx, cmd_list, Q, K_cache, V_cache, Out, bh_total, num_heads,
            num_kv_heads, seq_len, meta.kv_stride, meta.scale);
    }
    if (meta.head_dim == 64) {
        if ((seq_len % 128) == 0) {
            return append_decode_order1_l0<64, 16, true>(
                ctx, cmd_list, Q, K_cache, V_cache, Out, bh_total, num_heads,
                num_kv_heads, seq_len, meta.kv_stride, meta.scale);
        }
        return append_decode_order1_l0<64, 16, false>(
            ctx, cmd_list, Q, K_cache, V_cache, Out, bh_total, num_heads,
            num_kv_heads, seq_len, meta.kv_stride, meta.scale);
    }
    if (meta.head_dim == 256) {
        if ((seq_len % 32) == 0) {
            return append_decode_order1_l0<256, 8, true>(
                ctx, cmd_list, Q, K_cache, V_cache, Out, bh_total, num_heads,
                num_kv_heads, seq_len, meta.kv_stride, meta.scale);
        }
        return append_decode_order1_l0<256, 8, false>(
            ctx, cmd_list, Q, K_cache, V_cache, Out, bh_total, num_heads,
            num_kv_heads, seq_len, meta.kv_stride, meta.scale);
    }

    const bf16* qp = Q.ptr<bf16>();
    const bf16* kp = K_cache.ptr<bf16>();
    const bf16* vp = V_cache.ptr<bf16>();
    bf16* op = Out.ptr<bf16>();
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<SdpaDecodeGenericKernel>(ctx, "sdpa_decode_generic", 10)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(qp), &qp), "sdpa_g arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(kp), &kp), "sdpa_g arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(vp), &vp), "sdpa_g arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "sdpa_g arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_heads), &num_heads), "sdpa_g arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_kv_heads), &num_kv_heads), "sdpa_g arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(meta.head_dim), &meta.head_dim), "sdpa_g arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(seq_len), &seq_len), "sdpa_g arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(meta.kv_stride), &meta.kv_stride), "sdpa_g arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(meta.scale), &meta.scale), "sdpa_g arg9");
    ze_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(sdpa_generic)");
    ze_group_count_t d{static_cast<uint32_t>(bh_total), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(sdpa_generic)");
    return "sdpa_decode_generic";
}

namespace {
struct SdpaDecodeGenericCtrlKernel {
    const bf16* Q;
    const bf16* K;
    const bf16* V;
    bf16* O;
    int num_heads;
    int num_kv_heads;
    int head_dim;
    const GraphControl* ctrl;
    int kv_stride;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        SdpaDecodeGenericKernel{
            Q, K, V, O, num_heads, num_kv_heads, head_dim, ctrl->seq_len, kv_stride, scale}(it);
    }
};

template <int HeadDim, int Split>
std::string append_decode_order1_ctrl_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                         const TensorView& Q, const TensorView& K,
                                         const TensorView& V, const TensorView& Out,
                                         const GraphControl* d_ctrl, int bh_total,
                                         int num_heads, int num_kv_heads,
                                         int kv_stride, float scale) {
    using KT = SdpaDecodeOrder1CtrlKernel<HeadDim, Split>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(KT::kWG), sycl::range<1>(KT::kWG)),
            KT{nullptr, nullptr, nullptr, nullptr, 0, 0, nullptr, 0, 0.0f});
    }
    const std::string key = "sdpa_decode_order1_ctrl_d" + std::to_string(HeadDim);
    const bf16* qp = Q.ptr<bf16>();
    const bf16* kp = K.ptr<bf16>();
    const bf16* vp = V.ptr<bf16>();
    bf16* op = Out.ptr<bf16>();
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(qp), &qp), "sdpa_ctrl arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(kp), &kp), "sdpa_ctrl arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(vp), &vp), "sdpa_ctrl arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "sdpa_ctrl arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_heads), &num_heads), "sdpa_ctrl arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_kv_heads), &num_kv_heads), "sdpa_ctrl arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(d_ctrl), &d_ctrl), "sdpa_ctrl arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(kv_stride), &kv_stride), "sdpa_ctrl arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(scale), &scale), "sdpa_ctrl arg8");
    ze_check(zeKernelSetGroupSize(zk, KT::kWG, 1, 1), "setGroupSize(sdpa_ctrl)");
    ze_group_count_t d{static_cast<uint32_t>(bh_total), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(sdpa_ctrl)");
    return key;
}
} // namespace

std::string append_sdpa_prefill_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& Q, const TensorView& K,
                                        const TensorView& V, const TensorView& Out,
                                        int num_heads, int num_kv_heads,
                                        int seq_len_q, int seq_len_kv,
                                        bool causal, int start_pos,
                                        int kv_stride, float scale) {
    if (!cmd_list) {
        throw AurexException("append_sdpa_prefill_bf16_l0: null cmd_list");
    }
    if (!Q.valid() || !K.valid() || !V.valid() || !Out.valid() ||
        Q.dtype != DType::BF16 || K.dtype != DType::BF16 ||
        V.dtype != DType::BF16 || Out.dtype != DType::BF16 ||
        Q.ndim != 2 || Out.ndim != 2 || Q.shape[0] != seq_len_q ||
        Out.shape[0] != seq_len_q || Out.shape[1] != Q.shape[1] ||
        num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0 ||
        seq_len_q <= 0 || seq_len_kv <= 0 || start_pos < 0 ||
        Q.shape[1] <= 0 || (Q.shape[1] % num_heads) != 0) {
        throw AurexException("append_sdpa_prefill_bf16_l0: invalid tensor or head/seq args");
    }
    const int head_dim = static_cast<int>(Q.shape[1] / num_heads);
    const int stride = (kv_stride > 0) ? kv_stride
                                       : ((K.ndim == 3) ? static_cast<int>(K.shape[1]) : seq_len_kv);
    if (stride <= 0 || seq_len_kv > stride) {
        throw AurexException("append_sdpa_prefill_bf16_l0: invalid kv_stride / seq_len_kv");
    }
    const float sc = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const int causal_i = causal ? 1 : 0;

    if (head_dim == 64) {
        return append_prefill_flash_l0<64>(ctx, cmd_list, Q, K, V, Out, num_heads,
                                           num_kv_heads, seq_len_q, seq_len_kv, stride,
                                           causal_i, start_pos, sc);
    }
    if (head_dim == 128) {
        return append_prefill_flash_l0<128>(ctx, cmd_list, Q, K, V, Out, num_heads,
                                            num_kv_heads, seq_len_q, seq_len_kv, stride,
                                            causal_i, start_pos, sc);
    }
    if (head_dim == 256) {
        return append_prefill_flash_l0<256>(ctx, cmd_list, Q, K, V, Out, num_heads,
                                            num_kv_heads, seq_len_q, seq_len_kv, stride,
                                            causal_i, start_pos, sc);
    }

    const bf16* qp = Q.ptr<bf16>();
    const bf16* kp = K.ptr<bf16>();
    const bf16* vp = V.ptr<bf16>();
    bf16* op = Out.ptr<bf16>();
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<SdpaPrefillGenericKernel>(ctx, "sdpa_prefill_generic", 13)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(qp), &qp), "prefill_g arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(kp), &kp), "prefill_g arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(vp), &vp), "prefill_g arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "prefill_g arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_heads), &num_heads), "prefill_g arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_kv_heads), &num_kv_heads), "prefill_g arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(head_dim), &head_dim), "prefill_g arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(seq_len_q), &seq_len_q), "prefill_g arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(seq_len_kv), &seq_len_kv), "prefill_g arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(stride), &stride), "prefill_g arg9");
    ze_check(zeKernelSetArgumentValue(zk, 10, sizeof(causal_i), &causal_i), "prefill_g arg10");
    ze_check(zeKernelSetArgumentValue(zk, 11, sizeof(start_pos), &start_pos), "prefill_g arg11");
    ze_check(zeKernelSetArgumentValue(zk, 12, sizeof(sc), &sc), "prefill_g arg12");
    const uint32_t wgs = static_cast<uint32_t>((seq_len_q * num_heads + 7) / 8);
    ze_check(zeKernelSetGroupSize(zk, 128, 1, 1), "setGroupSize(sdpa_prefill_g)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(sdpa_prefill_g)");
    return "sdpa_prefill_generic";
}

} // namespace detail

namespace l0 {
using detail::append_decode_order1_ctrl_l0;
using detail::SdpaDecodeGenericCtrlKernel;


int sdpa_gqa_splitk_num_splits(int seq_len_q, int sliding_window) {
    if (sliding_window > 0) {
        return (seq_len_q <= 4) ? 16 : 8;
    }
    if (seq_len_q <= 1) return 64;
    if (seq_len_q <= 4) return 32;
    return 16;
}

size_t sdpa_gqa_splitk_scratch_bytes(int num_heads, int seq_len_q, int num_splits) {
    const size_t total_slots = static_cast<size_t>(seq_len_q) * num_heads * num_splits;
    const size_t o_bytes = sdpa_align_up(total_slots * 128u * sizeof(float), 256);
    const size_t m_bytes = sdpa_align_up(total_slots * sizeof(float), 256);
    const size_t l_bytes = sdpa_align_up(total_slots * sizeof(float), 256);
    return o_bytes + m_bytes + l_bytes;
}

std::string append_sdpa_gqa_splitk_bf16_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& Q, const TensorView& K_cache, const TensorView& V_cache,
    const TensorView& Out, const int32_t* d_start_pos,
    int num_heads, int num_kv_heads, int seq_len_q, int kv_stride,
    float scale, int sliding_window,
    const TensorView* gate,
    void* scratch_ptr) {
    if (!cmd_list) {
        throw AurexException("append_sdpa_gqa_splitk_bf16_ctrl_l0: null cmd_list");
    }
    if (!d_start_pos) {
        throw AurexException("append_sdpa_gqa_splitk_bf16_ctrl_l0: null d_start_pos");
    }
    validate_sdpa_gqa_splitk(Q, K_cache, V_cache, Out, num_heads, num_kv_heads,
                             seq_len_q, kv_stride, sliding_window, gate);
    if (sliding_window > 0 && kv_stride < sliding_window + seq_len_q - 1) {
        throw AurexException("append_sdpa_gqa_splitk_bf16_ctrl_l0: kv_stride < sliding_window + seq_len_q - 1");
    }
    const float sc = (scale > 0.0f) ? scale : (1.0f / std::sqrt(128.0f));
    const bool has_gate = (gate != nullptr && gate->valid());
    const int num_splits = sdpa_gqa_splitk_num_splits(seq_len_q, sliding_window);
    const int qgroups = select_splitk_qgroups(num_heads, num_kv_heads, seq_len_q);
    const int heads_per_kv = num_heads / num_kv_heads;
    const int m_total = seq_len_q * heads_per_kv;
    const int num_m_blocks = (m_total + qgroups * 8 - 1) / (qgroups * 8);
    const uint32_t num_wgs = static_cast<uint32_t>(num_kv_heads * num_splits * num_m_blocks);

    const size_t scratch_bytes = sdpa_gqa_splitk_scratch_bytes(num_heads, seq_len_q, num_splits);
    void* scratch = scratch_ptr ? scratch_ptr : ctx.scratch_buffer(scratch_bytes);
    float* part_o = nullptr;
    float* part_m = nullptr;
    float* part_l = nullptr;
    splitk_scratch_ptrs(scratch, num_heads, seq_len_q, num_splits, part_o, part_m, part_l);

    const bf16* qp = Q.ptr<bf16>();
    const bf16* kp = K_cache.ptr<bf16>();
    const bf16* vp = V_cache.ptr<bf16>();
    bf16* op = Out.ptr<bf16>();

    if (sliding_window > 0) {
        if (qgroups == 2) {
            append_splitk_pass1_sw_l0<2>(ctx, cmd_list, qp, kp, vp, part_o, part_m, part_l,
                                         d_start_pos, 0, num_heads, num_kv_heads, seq_len_q,
                                         kv_stride, num_splits, sliding_window, sc, num_wgs);
        } else if (qgroups == 8) {
            append_splitk_pass1_sw_l0<8>(ctx, cmd_list, qp, kp, vp, part_o, part_m, part_l,
                                         d_start_pos, 0, num_heads, num_kv_heads, seq_len_q,
                                         kv_stride, num_splits, sliding_window, sc, num_wgs);
        } else {
            append_splitk_pass1_sw_l0<16>(ctx, cmd_list, qp, kp, vp, part_o, part_m, part_l,
                                          d_start_pos, 0, num_heads, num_kv_heads, seq_len_q,
                                          kv_stride, num_splits, sliding_window, sc, num_wgs);
        }
    } else {
        if (qgroups == 2) {
            append_splitk_pass1_full_l0<2>(ctx, cmd_list, qp, kp, vp, part_o, part_m, part_l,
                                           d_start_pos, 0, num_heads, num_kv_heads, seq_len_q,
                                           kv_stride, num_splits, sc, num_wgs);
        } else if (qgroups == 8) {
            append_splitk_pass1_full_l0<8>(ctx, cmd_list, qp, kp, vp, part_o, part_m, part_l,
                                           d_start_pos, 0, num_heads, num_kv_heads, seq_len_q,
                                           kv_stride, num_splits, sc, num_wgs);
        } else {
            append_splitk_pass1_full_l0<16>(ctx, cmd_list, qp, kp, vp, part_o, part_m, part_l,
                                            d_start_pos, 0, num_heads, num_kv_heads, seq_len_q,
                                            kv_stride, num_splits, sc, num_wgs);
        }
    }

    ze_check(zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr), "barrier(sdpa_splitk)");

    const int total_qh = seq_len_q * num_heads;
    const uint32_t red_wgs = static_cast<uint32_t>((total_qh + 15) / 16);
    if (has_gate) {
        using RK = EsimdSdpaSplitKReduceGatedKernel;
        if (false) {
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(RK::kWg), sycl::range<1>(RK::kWg)),
                RK{nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0});
        }
        const bf16* gp = gate->ptr<bf16>();
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<RK>(ctx, "esimd_sdpa_splitk_p2_gated", 7).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(part_o), &part_o), "sk_p2g arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(part_m), &part_m), "sk_p2g arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(part_l), &part_l), "sk_p2g arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(gp), &gp), "sk_p2g arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(op), &op), "sk_p2g arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(total_qh), &total_qh), "sk_p2g arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(num_splits), &num_splits), "sk_p2g arg6");
        ze_check(zeKernelSetGroupSize(zk, RK::kWg, 1, 1), "setGroupSize(sk_p2g)");
        ze_group_count_t d{red_wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(sk_p2g)");
    } else {
        using RK = EsimdSdpaSplitKReduceKernel;
        if (false) {
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(RK::kWg), sycl::range<1>(RK::kWg)),
                RK{nullptr, nullptr, nullptr, nullptr, 0, 0});
        }
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<RK>(ctx, "esimd_sdpa_splitk_p2", 6).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(part_o), &part_o), "sk_p2 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(part_m), &part_m), "sk_p2 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(part_l), &part_l), "sk_p2 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "sk_p2 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(total_qh), &total_qh), "sk_p2 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_splits), &num_splits), "sk_p2 arg5");
        ze_check(zeKernelSetGroupSize(zk, RK::kWg, 1, 1), "setGroupSize(sk_p2)");
        ze_group_count_t d{red_wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(sk_p2)");
    }
    return std::string(sliding_window > 0 ? "esimd_sdpa_splitk_sw_qg" : "esimd_sdpa_splitk_full_qg") +
           std::to_string(qgroups);
}

std::string append_sdpa_decode_bf16_ctrl_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                            const TensorView& Q,
                                            const TensorView& K_cache,
                                            const TensorView& V_cache,
                                            const TensorView& Out,
                                            const GraphControl* d_ctrl,
                                            int num_heads, int num_kv_heads,
                                            int max_seq_len, float scale) {
    const auto meta = validate_sdpa_decode(Q, K_cache, V_cache, Out, num_heads,
                                           num_kv_heads, 1, max_seq_len, scale);
    const int bh_total = meta.B * num_heads;
    if (meta.head_dim == 128) {
        return append_decode_order1_ctrl_l0<128, 16>(
            ctx, cmd_list, Q, K_cache, V_cache, Out, d_ctrl, bh_total,
            num_heads, num_kv_heads, meta.kv_stride, meta.scale);
    }
    if (meta.head_dim == 64) {
        return append_decode_order1_ctrl_l0<64, 16>(
            ctx, cmd_list, Q, K_cache, V_cache, Out, d_ctrl, bh_total,
            num_heads, num_kv_heads, meta.kv_stride, meta.scale);
    }
    if (meta.head_dim == 256) {
        return append_decode_order1_ctrl_l0<256, 8>(
            ctx, cmd_list, Q, K_cache, V_cache, Out, d_ctrl, bh_total,
            num_heads, num_kv_heads, meta.kv_stride, meta.scale);
    }
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            SdpaDecodeGenericCtrlKernel{nullptr, nullptr, nullptr, nullptr, 0, 0, 0, nullptr, 0, 0.0f});
    }
    const bf16* qp = Q.ptr<bf16>();
    const bf16* kp = K_cache.ptr<bf16>();
    const bf16* vp = V_cache.ptr<bf16>();
    bf16* op = Out.ptr<bf16>();
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<SdpaDecodeGenericCtrlKernel>(ctx, "sdpa_decode_generic_ctrl", 10).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(qp), &qp), "sdpa_gc arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(kp), &kp), "sdpa_gc arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(vp), &vp), "sdpa_gc arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "sdpa_gc arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_heads), &num_heads), "sdpa_gc arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_kv_heads), &num_kv_heads), "sdpa_gc arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(meta.head_dim), &meta.head_dim), "sdpa_gc arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(d_ctrl), &d_ctrl), "sdpa_gc arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(meta.kv_stride), &meta.kv_stride), "sdpa_gc arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(meta.scale), &meta.scale), "sdpa_gc arg9");
    ze_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(sdpa_generic_ctrl)");
    ze_group_count_t d{static_cast<uint32_t>(bh_total), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(sdpa_generic_ctrl)");
    return "sdpa_decode_generic_ctrl";
}

} // namespace l0
} // namespace aurex
