#pragma once

#include "aurex/context.hpp"
#include "aurex/types.hpp"

#include <cstdint>

namespace aurex {

// =========================================================================
// Phase 2 Reusable ESIMD LLM / Vision / Multimodal Building-Block Operators
// =========================================================================

// 1. Batched BF16 Embedding Lookup:
//    out[s, h] = table[token_ids[s], h] for s in [0, seq_len), h in [0, hidden_size).
void embedding_lookup_bf16(Context& ctx, const TensorView& table,
                           const int32_t* token_ids, const TensorView& out,
                           int seq_len, int hidden_size);

// 2. Gated Activations (BF16, in-place safe when out == gate):
//    swiglu_bf16: out[i] = silu(gate[i]) * up[i]
void swiglu_bf16(Context& ctx, const TensorView& gate, const TensorView& up,
                 const TensorView& out);

//    fused_gate_up_swiglu_bf16: gate_up[rows, 2*ff_dim] -> out[rows, ff_dim]
void fused_gate_up_swiglu_bf16(Context& ctx, const TensorView& gate_up,
                               const TensorView& out);

//    gelu_tanh_gate_mul_bf16: out[i] = gelu_tanh(gate[i]) * up[i]
void gelu_tanh_gate_mul_bf16(Context& ctx, const TensorView& gate,
                             const TensorView& up, const TensorView& out);

//    gelu_tanh_gate_up_mul_bf16: gate_up[rows, 2*inter_dim] -> out[rows, inter_dim]
void gelu_tanh_gate_up_mul_bf16(Context& ctx, const TensorView& gate_up,
                                const TensorView& out);

// 3. Per-Head & Unweighted RMSNorm (BF16):
//    head_rms_norm_bf16: in-place over x[seq_len * num_heads, head_dim];
//    weight[head_dim] may be BF16 or F32.
void head_rms_norm_bf16(Context& ctx, const TensorView& x,
                        const TensorView& weight, float eps,
                        int total_heads, int head_dim);

//    rms_norm_unweighted_bf16: out[r, c] = x[r, c] * rsqrt(mean(x[r]^2) + eps)
void rms_norm_unweighted_bf16(Context& ctx, const TensorView& x,
                              const TensorView& out, float eps);

// 4. QKV / QGKV / GateUp / QGate Splits (BF16, optional BF16 or F32 bias):
void split_qkv_bf16(Context& ctx, const TensorView& qkv,
                    const TensorView& q, const TensorView& k, const TensorView& v,
                    int seq_len, int q_dim, int kv_dim,
                    const TensorView* bias = nullptr);

void split_gate_up_bf16(Context& ctx, const TensorView& gate_up,
                        const TensorView& gate, const TensorView& up,
                        int seq_len, int ff_dim);

void split_q_gate_bf16(Context& ctx, const TensorView& q_gate,
                       const TensorView& q, const TensorView& gate,
                       int seq_len, int num_heads, int head_dim);

void split_qgkv_bf16(Context& ctx, const TensorView& src,
                     const TensorView& q, const TensorView& gate,
                     const TensorView& k, const TensorView& v,
                     int seq_len, int num_heads, int num_kv_heads, int head_dim);

// 5. KV Cache Write (BSHD src[seq_len, num_heads * head_dim] -> BHSD cache[num_heads, max_seq_len, head_dim]):
void copy_to_kv_cache_bf16(Context& ctx, const TensorView& src,
                           const TensorView& cache, int seq_len, int start_pos,
                           int num_heads, int head_dim, int max_seq_len);

//    Per-(head, token) symmetric INT8 KV cache write:
//    scale[h, pos] = amax / 127.0f; cache_i8[h, pos, d] = round_clamp_i8(src / scale).
void copy_to_kv_cache_int8(Context& ctx, const TensorView& src,
                           const TensorView& cache_i8, float* scale_f32,
                           int seq_len, int start_pos, int num_heads,
                           int head_dim, int max_seq_len);

// 6. Batched Multi-Row Argmax & Greedy Stats (ESIMD 2-Pass):
//    logits: [rows, vocab_size] BF16, out_ids: [rows] I32.
void argmax_rows_bf16(Context& ctx, const TensorView& logits,
                      int32_t* out_ids, int rows, int vocab_size);

struct alignas(16) GreedyStatsResult {
    float value;
    int32_t index;
    uint32_t nonfinite;
    uint32_t margin_bits;
};
static_assert(std::is_standard_layout_v<GreedyStatsResult>, "GreedyStatsResult must remain standard layout");
static_assert(std::is_trivially_copyable_v<GreedyStatsResult>, "GreedyStatsResult must remain trivially copyable");
static_assert(sizeof(GreedyStatsResult) == 16 && alignof(GreedyStatsResult) == 16, "GreedyStatsResult must be 16 bytes");
static_assert(offsetof(GreedyStatsResult, value) == 0, "GreedyStatsResult::value offset mismatch");
static_assert(offsetof(GreedyStatsResult, index) == 4, "GreedyStatsResult::index offset mismatch");
static_assert(offsetof(GreedyStatsResult, nonfinite) == 8, "GreedyStatsResult::nonfinite offset mismatch");
static_assert(offsetof(GreedyStatsResult, margin_bits) == 12, "GreedyStatsResult::margin_bits offset mismatch");

constexpr int kGreedyStatsGroups = 64;

//    Two-pass ESIMD greedy scan returning value, lowest-ID tie-broken index,
//    nonfinite flag (BF16 exponent == 0xFF), and top-2 logit margin bits.
//    partials must hold at least rows * kGreedyStatsGroups elements; result holds rows elements.
sycl::event greedy_stats_bf16(Context& ctx, const bf16* logits, int vocab_size,
                              GreedyStatsResult* partials, GreedyStatsResult* result,
                              int rows = 1);

// 7. Vectorized NF4 -> BF16 Weight Dequantization (row-slice, optional transpose [K, N]):
//    packed_w: [total_out, K/2] U8 (high nibble = even k, low nibble = odd k)
//    absmax:   flat bitsandbytes block scales indexed by flat_elem / blocksize (F32 or BF16)
//    out_bf16: [K, num_rows] if transpose_out==true, else [num_rows, K]
//    quant_map: optional 16-element F32 LUT (nullptr = standard bitsandbytes NF4 table)
void dequant_nf4_bf16(Context& ctx, const uint8_t* packed_w,
                      const void* absmax, DType absmax_dtype,
                      bf16* out_bf16, int row_offset, int num_rows,
                      int in_features, int blocksize, bool transpose_out = true,
                      const float* quant_map = nullptr);

// 8. Block-64 Symmetric BF16 -> INT8 + F32 Scale Quantization (exact RTE, NaN/Inf -> 0):
//    input: [num_blocks * 64] BF16, q8_out: [num_blocks * 64] I8, scales_out: [num_blocks] F32.
//    Optional rank mask: if selected != nullptr and blocks_per_rank > 0, skips blocks where selected[block / blocks_per_rank] < 0.
sycl::event quantize_q8_64_bf16(Context& ctx, const bf16* input,
                                int8_t* q8_out, float* scales_out,
                                size_t num_blocks,
                                const int* selected = nullptr,
                                int blocks_per_rank = 0);

// 9. F32 Gate+Up -> BF16 or F16 SwiGLU:
//    gate_up_f32: [rows, 2 * intermediate] F32, out: [rows, intermediate] BF16 or F16.
sycl::event fused_gate_up_swiglu_f32_to_16(Context& ctx, const float* gate_up_f32,
                                          void* out, DType out_dtype,
                                          int rows, int intermediate);

// 10. Fast Bit-Exact ESIMD Top-K / Top-P Sampling over BF16 Logits (rows in 1..4):
//     - Fast path (top_k in 1..64): 10-bit + 6-bit bit-exact BF16 radix histogram selection
//       (0 B spill, 0 B private memory). Optional out_topk_ids[rows * top_k] &
//       out_topk_probs[rows * top_k] return the final normalized top-k/top-p probabilities
//       (0.0 for truncated slots; id=-1 if invalid).
//     - Wide path (top_k == 0 or top_k > 64, out_topk_ids/probs must be nullptr):
//       O(1)-scratch multi-pass zero-atomic 256-bin BF16 ord16 histogram sampling with
//       exact descending-logit / lowest-id tie-break, temperature scaling, softmax + top-p
//       truncation, and inverse-CDF draw.
sycl::event sample_topk_topp_bf16(Context& ctx,
                                  const bf16* logits,
                                  int vocab_size,
                                  float inv_temperature,
                                  int top_k,
                                  float top_p,
                                  float random_u,
                                  int32_t* d_result,
                                  int32_t* out_topk_ids = nullptr,
                                  float* out_topk_probs = nullptr);

sycl::event sample_topk_topp_rows_bf16(Context& ctx,
                                       const bf16* logits,
                                       int rows,
                                       int vocab_size,
                                       float inv_temperature,
                                       int top_k,
                                       float top_p,
                                       const float* random_u_host,
                                       int32_t* d_result,
                                       int32_t* out_topk_ids = nullptr,
                                       float* out_topk_probs = nullptr);

// 11. Zero-Spill ESIMD Batched-SLM Gated Delta Product (Householder) Scan + Fused Gated RMSNorm:
//     Supports NemoChonk prefill geometry (kd == 128, vd == 64, nh in 1..4, tokens >= 1).
//     Updates ssm_state_f32[H, vd, kd] in-place and writes out_norm_bf16[tokens, H * vd].
//     Returns true if dispatched on the ESIMD fast path, false if caller should fall back.
bool gdp_householder_scan_gated_norm_bf16(Context& ctx,
                                          const bf16* q_c,
                                          const bf16* k_c,
                                          const bf16* v_c,
                                          const float* decay_beta_f32,
                                          const bf16* a_log,
                                          const bf16* dt_bias,
                                          const bf16* gate_src_bf16,
                                          int gate_row_stride,
                                          int gate_col_offset,
                                          const bf16* o_norm_w,
                                          float* ssm_state_f32,
                                          bf16* out_norm_bf16,
                                          int tokens,
                                          int H,
                                          int nh,
                                          int kd,
                                          int vd,
                                          bool has_decay_lb,
                                          float decay_lb,
                                          float eps);

} // namespace aurex
