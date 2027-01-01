#include "aurex/ops_moe_quant.hpp"
#include "aurex/ops_hc_moe.hpp"
#include "internal/kernel_registry_core.hpp"
#include "internal/esimd_sync.hpp"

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
