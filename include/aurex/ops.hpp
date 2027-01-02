#pragma once

#include "aurex/context.hpp"
#include "aurex/memory.hpp"
#include "aurex/types.hpp"

#include <level_zero/ze_api.h>

#include <cstdint>
#include <string>
#include <vector>

namespace aurex {

// --- Prepack helpers (Btile192) ---
size_t btile192_bf16_bytes(int64_t K, int64_t N);
size_t btile192_int8_bytes(int64_t K, int64_t N);

void pack_b_btile192_bf16(Context& ctx, const TensorView& B_rowmajor,
                          const TensorView& B_packed_out);

void pack_b_btile192_int8(Context& ctx, const TensorView& B_rowmajor,
                          const TensorView& B_packed_out);

// --- Domain-II Matrix Kernels (bf16 / int8 / SwiGLU / S2+ grf256) ---
void gemm_bf16(Context& ctx, const TensorView& A, const TensorView& B,
               const TensorView& C, EpilogueKind epi = EpilogueKind::None,
               const TensorView* bias = nullptr,
               const TensorView* residual = nullptr);

// Explicit S2+ wide-grid grf256 multi-resident ESIMD bf16 GEMM (M%256==0, N%128==0, K%32==0).
void gemm_bf16_grf256(Context& ctx, const TensorView& A, const TensorView& B,
                      const TensorView& C, EpilogueKind epi = EpilogueKind::None,
                      const TensorView* bias = nullptr,
                      const TensorView* residual = nullptr);

// Explicit boundary-guarded ESIMD XMX dpasw tiled tail kernel (for benchmarking vs aligned/scalar).
void gemm_bf16_tiled_tail(Context& ctx, const TensorView& A, const TensorView& B,
                          const TensorView& C, EpilogueKind epi = EpilogueKind::None,
                          const TensorView* bias = nullptr,
                          const TensorView* residual = nullptr);

// Dual-tile horizontal-fused SwiGLU GEMM:
// Out[M, N] = SiLU(A[M, K] @ W_gate[K, N] + bias_gate) * (A[M, K] @ W_up[K, N] + bias_up)
// Shares A in SLM and fuses both gate & up accumulators + SiLU*mul in GRF (zero extra DRAM pass).
void swiglu_gemm_bf16(Context& ctx, const TensorView& A,
                      const TensorView& W_gate, const TensorView& W_up,
                      const TensorView& Out,
                      const TensorView* bias_gate = nullptr,
                      const TensorView* bias_up = nullptr);

// Packed Aila-style SwiGLU GEMM with concatenated W_gate_up[K, 2*N] (columns [0..N-1]=gate, [N..2N-1]=up).
void swiglu_gemm_packed_bf16(Context& ctx, const TensorView& A,
                             const TensorView& W_gate_up, const TensorView& Out,
                             const TensorView* bias_gate_up = nullptr);

void gemm_int8(Context& ctx, const TensorView& A, const TensorView& B,
               const TensorView& C, EpilogueKind epi = EpilogueKind::None,
               const TensorView* bias = nullptr,
               const TensorView* residual = nullptr);

// --- Direction A: Aila Core Operators ---

// bf16 Decode SDPA (Q=1 per batch*head, SDPA_ORDER=1 round-robin K/V scan near 403 GB/s DRAM roof).
// Q:       [B, num_heads, head_dim] (or flattened [B, num_heads * head_dim]) BF16
// K_cache: [B, num_kv_heads, max_seq, head_dim] (or [num_kv_heads, max_seq, head_dim] when B==1) BF16
// V_cache: same layout as K_cache, BF16
// Out:     same layout as Q, BF16
// scale <= 0 defaults to 1.0f / sqrt(head_dim).
void sdpa_decode_bf16(Context& ctx, const TensorView& Q,
                      const TensorView& K_cache, const TensorView& V_cache,
                      const TensorView& Out,
                      int num_heads, int num_kv_heads,
                      int seq_len, int max_seq_len = 0,
                      float scale = 0.0f);

// bf16 Prefill SDPA (Online-Softmax FlashAttention, GQA + optional causal mask).
// Q:   [seq_len_q, num_heads * head_dim] BF16
// K/V: [num_kv_heads, max_seq_kv, head_dim] BHSD BF16 (kv_stride = max_seq_kv, defaults to seq_len_kv)
// Out: [seq_len_q, num_heads * head_dim] BF16
void sdpa_prefill_bf16(Context& ctx, const TensorView& Q,
                       const TensorView& K, const TensorView& V,
                       const TensorView& Out,
                       int num_heads, int num_kv_heads,
                       int seq_len_q, int seq_len_kv,
                       bool causal = true, int start_pos = 0,
                       int kv_stride = 0, float scale = 0.0f,
                       int sliding_window = 0,
                       const TensorView* gate = nullptr);

// bf16 Prefill / Bidirectional / Masked SDPA with BSHD K/V layout:
// Q:    [seq_len_q, num_heads * head_dim] BF16
// K/V:  [seq_len_kv, num_kv_heads * head_dim] BSHD BF16
// Out:  [seq_len_q, num_heads * head_dim] BF16
// mask: optional F32 [seq_len_q, seq_len_kv] additive bias (nullptr = none)
// scale <= 0 defaults to 1.0f / sqrt(head_dim).
void sdpa_prefill_bshd_bf16(Context& ctx, const TensorView& Q,
                            const TensorView& K, const TensorView& V,
                            const TensorView& Out,
                            int num_heads, int num_kv_heads,
                            int seq_len_q, int seq_len_kv,
                            bool causal = false, int start_pos = 0,
                            float scale = 0.0f,
                            const TensorView* mask = nullptr);

// Split-K ESIMD XMX dpas<8,8> GQA SDPA for head_dim == 128, gqa % 4 == 0
// (optimized for decode / speculative verify seq_len_q in 1..16).
// Q, gate, Out: [seq_len_q, num_heads * 128] BF16
// K_cache, V_cache: [num_kv_heads, kv_stride, 128] BF16 (64B-aligned)
void sdpa_gqa_splitk_bf16(Context& ctx, const TensorView& Q,
                          const TensorView& K_cache, const TensorView& V_cache,
                          const TensorView& Out,
                          int num_heads, int num_kv_heads,
                          int seq_len_q, int start_pos, int kv_stride,
                          float scale = 0.0f,
                          int sliding_window = 0,
                          const TensorView* gate = nullptr);

// bf16 RMSNorm & Fused ResidualAdd + RMSNorm (Aila semantics: f32 reduction, bf16 IO).
void rmsnorm_bf16(Context& ctx, const TensorView& x, const TensorView& weight,
                  const TensorView& out, float eps = 1e-6f);

void fused_add_rmsnorm_bf16(Context& ctx, const TensorView& x,
                            const TensorView& residual, const TensorView& weight,
                            const TensorView& y_sum_out, const TensorView& norm_out,
                            float eps = 1e-6f);

// bf16 RoPE in-place (Aila half-rotation: i0 = d, i1 = d + rotary_dim/2; supports partial rotary).
// q: [seq_len, num_heads_q * head_dim] BF16 (modified in-place)
// k: [seq_len, num_heads_kv * head_dim] BF16 (modified in-place, may be null/invalid to rotate Q only)
void rope_bf16(Context& ctx, const TensorView& q, const TensorView* k,
               int num_heads_q, int num_heads_kv,
               int head_dim, int rotary_dim,
               int start_pos, float theta = 1000000.0f);

// Single-token fused QK-RMSNorm + RoPE + KV-cache scatter (bitwise symmetric with GraphBuilder::decode_prepare_qkv_bf16_ctrl).
// q_out may alias qkv[0..num_heads_q*head_dim) in-place.
void decode_prepare_qkv_bf16(Context& ctx, const TensorView& qkv,
                             const TensorView& q_norm, const TensorView& k_norm,
                             const TensorView& rope_freq,
                             const TensorView& k_cache, const TensorView& v_cache,
                             const TensorView& q_out,
                             int start_pos, int num_heads_q, int num_heads_kv,
                             int head_dim, float eps);

// Single-token fused gated-Q/K RMSNorm + partial RoPE + KV-cache scatter (Qwen3.5 Hybrid).
void decode_prepare_qgkv_partial_bf16(Context& ctx, const TensorView& full_qkv,
                                      const TensorView& q_norm, const TensorView& k_norm,
                                      const TensorView& k_cache, const TensorView& v_cache,
                                      const TensorView& q_out, const TensorView& gate_out,
                                      int start_pos, int num_heads_q, int num_heads_kv,
                                      int head_dim, int rotary_dim, float theta, float eps);

// Single-token Gated DeltaNet recurrent decode (head_dim=128, kernel=4, conv_rows=3, SiLU gate).
void gdn_decode_bf16(Context& ctx, const TensorView& linear_all,
                     const TensorView& conv_w, const TensorView& norm_w,
                     const TensorView& a_log, const TensorView& dt_bias,
                     const TensorView& state, const TensorView& conv_state,
                     const TensorView& out,
                     int conv_head, int q_heads, int v_heads,
                     float eps, float scale = 0.0f);

// Register-resident 8-wide ESIMD Gated DeltaNet chunked prefill scan
// (head_dim=128, chunk_size=16, prepared row stride P=386 floats: q[128], k[128], v[128], beta, decay).
// Reads state[heads, 128, 128] once at entry and writes once at exit across all chunks.
void gdn_chunk_scan_f32(Context& ctx, const TensorView& prepared,
                        const TensorView& state, const TensorView& raw_out,
                        int heads, int count);

// 2-pass ESIMD BF16 argmax over a 1D/2D single-row logits vector (order-preserving
// IEEE-754 integer-key comparison: tie-breaks by smallest index, -0.0 == +0.0,
// ignores NaNs, returns 0 if all elements are NaN).
void argmax_bf16(Context& ctx, const TensorView& logits, const TensorView& out_idx);

// bf16 Sigmoid-gated multiply: out[i] = x[i] * sigmoid(gate[i]) (in-place safe out == x).
void sigmoid_mul_bf16(Context& ctx, const TensorView& x, const TensorView& gate,
                      const TensorView& out);

// bf16 GEMV aligned with Aila ops::bf16_gemv_bf16:
// Y[rows, M] = X[rows, K] @ W[M, K]^T (W is [out_features, in_features] row-major, zero transpose).
// Supports 1D x[K]/y[M] (rows=1) or 2D X[rows, K]/Y[rows, M] (optimized for rows=1..4 weight reuse).
void gemv_bf16(Context& ctx, const TensorView& W_nk, const TensorView& x,
               const TensorView& y);

// Fused bf16 Gate+Up GEMV + SwiGLU (rows = 1..4): W_nk is [2*ff_dim, K] ColMajorNT.
void gemv_bf16_gate_up_swiglu(Context& ctx, const TensorView& W_nk, const TensorView& x,
                              const TensorView& y);

// --- INT4 / NF4 Weight-Only Quantization Helpers & Operators (Aila Bnb4BitLinear compatible) ---

// Quantizes row-major f32/bf16 weights W[N, K] into packed u8[N, K/2] + f32 scales[N, K/group_size].
// High nibble = even element (2*i), low nibble = odd element (2*i+1).
void quantize_nf4_host(const float* w_nk, int N, int K, int group_size,
                       std::vector<uint8_t>& packed_out,
                       std::vector<float>& absmax_out,
                       const float* quant_map = nullptr);

void quantize_int4_sym_host(const float* w_nk, int N, int K, int group_size,
                            std::vector<uint8_t>& packed_out,
                            std::vector<float>& scales_out);

// Weight-only 4-bit GEMV: Y[rows, N] = X[rows, K] @ dequant(W_packed[N, K/2], scales)^T.
// Supports both F32 and compact BF16 absmax scales (ESIMD fast path for group_size==64, K%256==0, rows in [1,4]).
void gemv_nf4_bf16(Context& ctx, const TensorView& W_packed, const TensorView& absmax,
                   const TensorView& x, const TensorView& y,
                   int group_size = 64, const TensorView* quant_map = nullptr);

// Fused Weight-only NF4 Gate+Up GEMV + SwiGLU (rows = 1..4):
// W_packed: [2*ff_dim, K/2] U8, absmax: [2*ff_dim, K/group_size] F32 or BF16,
// x: [rows, K] or [K] BF16, y: [rows, ff_dim] or [ff_dim] BF16.
void gemv_nf4_gate_up_swiglu_bf16(Context& ctx, const TensorView& W_packed, const TensorView& absmax,
                                  const TensorView& x, const TensorView& y,
                                  int group_size = 64, const TensorView* quant_map = nullptr);

// Weight-only symmetric INT4 GEMV (zero SLM LUT, ESIMD fast path for group_size==64, K%256==0, rows in [1,4]).
// Supports both F32 and compact BF16 scales.
void gemv_int4_bf16(Context& ctx, const TensorView& W_packed, const TensorView& scales,
                    const TensorView& x, const TensorView& y,
                    int group_size = 64, bool s4_ba = false);

// Fused Weight-only symmetric INT4 Gate+Up GEMV + SwiGLU (rows = 1..4):
// W_packed: [2*ff_dim, K/2] U8, scales: [2*ff_dim, K/group_size] F32 or BF16,
// x: [rows, K] or [K] BF16, y: [rows, ff_dim] or [ff_dim] BF16.
void gemv_int4_gate_up_swiglu_bf16(Context& ctx, const TensorView& W_packed, const TensorView& scales,
                                   const TensorView& x, const TensorView& y,
                                   int group_size = 64, bool s4_ba = false);

// Weight-only 4-bit GEMM: C[M, N] = A[M, K] @ dequant(W_packed[N, K/2], scales)^T.
// Uses ESIMD XMX dpasw<8,8> on-the-fly dequantization in SLM staging (zero extra dequant buffer).
// Supports both F32 and compact BF16 absmax scales (standard NF4 split-barrier XMX path for group_size==64, K%64==0).
void gemm_nf4_bf16(Context& ctx, const TensorView& A,
                   const TensorView& W_packed, const TensorView& absmax,
                   const TensorView& C, int group_size = 64,
                   const TensorView* quant_map = nullptr);

// Fused standard-NF4 Gate+Up+SwiGLU ESIMD XMX GEMM:
// Out[M, ff_dim] = SiLU(A[M, K] @ dequant(W_gate)^T) * (A[M, K] @ dequant(W_up)^T)
// Requires group_size == 64, K % 64 == 0, ff_dim % 128 == 0, 64B-aligned A, 32B-aligned W_packed and Out.
// Supports both F32 and compact BF16 absmax scales.
void gemm_nf4_gate_up_swiglu_bf16(Context& ctx, const TensorView& A,
                                  const TensorView& W_packed, const TensorView& absmax,
                                  const TensorView& Out, int group_size = 64);

// Weight-only symmetric-INT4 GEMM: C[M, N] = A[M, K] @ dequant(W_packed[N, K/2], scales)^T.
// Uses split-barrier ESIMD XMX 128x256 / 128x128 / 64x128 kernels for group_size==64, K%64==0 (any M),
// falling back to legacy paths for unaligned pointers or other group sizes.
void gemm_int4_bf16(Context& ctx, const TensorView& A,
                    const TensorView& W_packed, const TensorView& scales,
                    const TensorView& C, int group_size = 64, bool s4_ba = false);

// Fused symmetric-INT4 Gate+Up+SwiGLU ESIMD XMX GEMM:
// Out[M, ff_dim] = SiLU(A[M, K] @ dequant(W_gate)^T) * (A[M, K] @ dequant(W_up)^T)
// Requires group_size == 64, K % 64 == 0, ff_dim % 128 == 0, 64B-aligned A, 32B-aligned W_packed and Out.
// Supports both F32 and BF16 scales.
void gemm_int4_gate_up_swiglu_bf16(Context& ctx, const TensorView& A,
                                   const TensorView& W_packed, const TensorView& scales,
                                   const TensorView& Out, int group_size = 64, bool s4_ba = false);

// Single-pass GRF-cached dynamic per-row BF16 -> symmetric INT8 quantization:
//   scale = row_max > 0 ? row_max / 127.0f : 1.0f; dst_s8 = clamp(rnde(src / scale), -127, 127).
// Supports arbitrary K % 8 == 0 (single-read GRF-cached path for K % 64 == 0 && K <= 32768).
void quantize_bf16_to_s8_per_row(Context& ctx, const TensorView& src_bf16,
                                 const TensorView& dst_s8,
                                 const TensorView& row_scales_f32);

// Native W4A8 (s8 x s4) ESIMD XMX Prefill GEMM:
//   C_bf16[M, N] = (A_s8[M, K] @ W_int4[N, K/2]^T) * W_scales[N, K/group_size] * A_row_scales_f32[M].
// Supports group_size == 64 (K % 64 == 0), BF16 or F32 W_scales, and both native Aurex INT4Sym
// (s4_ba=false) and two's-complement s4 format_tag::ba (s4_ba=true) layouts without extra copies.
void gemm_w4a8_int4_bf16(Context& ctx, const TensorView& A_s8,
                         const TensorView& A_row_scales_f32,
                         const TensorView& W_packed_u8,
                         const TensorView& W_scales,
                         const TensorView& C_bf16,
                         int group_size = 64, bool s4_ba = false);

// Fused W4A8 (s8 x s4) Gate+Up+SwiGLU ESIMD XMX Prefill GEMM:
//   Out_bf16[M, N] = SiLU(A_s8 @ W_gate^T * S_gate * A_row_scales) * (A_s8 @ W_up^T * S_up * A_row_scales)
// where W_gate_up_packed_u8 is [2*N, K/2] and S_gate_up is [2*N, K/group_size] (BF16 or F32).
void gemm_w4a8_int4_gate_up_swiglu_bf16(Context& ctx, const TensorView& A_s8,
                                        const TensorView& A_row_scales_f32,
                                        const TensorView& W_gate_up_packed_u8,
                                        const TensorView& S_gate_up,
                                        const TensorView& Out_bf16,
                                        int group_size = 64, bool s4_ba = false);

// --- Domain-I f32 & bf16 Base Operators ---
void rmsnorm_f32(Context& ctx, const TensorView& x, const TensorView& weight,
                 const TensorView& out, float eps = 1e-5f);

void fused_add_rmsnorm_f32(Context& ctx, const TensorView& x,
                           const TensorView& residual, const TensorView& weight,
                           const TensorView& y_sum_out, const TensorView& norm_out,
                           float eps = 1e-5f);

void softmax_f32(Context& ctx, const TensorView& x, const TensorView& out);

void gemv_f32(Context& ctx, const TensorView& A, const TensorView& x,
              const TensorView& y);

void bias_add_bf16(Context& ctx, const TensorView& x, const TensorView& bias,
                   const TensorView& out);

void silu_bf16(Context& ctx, const TensorView& x, const TensorView& out);

void mul_bf16(Context& ctx, const TensorView& a, const TensorView& b,
              const TensorView& out);

void residual_add_bf16(Context& ctx, const TensorView& x,
                       const TensorView& residual, const TensorView& out);

void residual_add_f32(Context& ctx, const TensorView& x,
                      const TensorView& residual, const TensorView& out);

void mul_f32(Context& ctx, const TensorView& a, const TensorView& b,
             const TensorView& out);

void bias_add_f32(Context& ctx, const TensorView& x, const TensorView& bias,
                  const TensorView& out);

void silu_f32(Context& ctx, const TensorView& x, const TensorView& out);

void gelu_f32(Context& ctx, const TensorView& x, const TensorView& out);

void scale_f32(Context& ctx, const TensorView& x, float alpha, float beta,
               const TensorView& out);

// Launches a single-thread TDR-calibrated GPU doorbell echo kernel over UncachedHostBuffer.
sycl::event launch_doorbell_pingpong(Context& ctx, DoorbellBlock* doorbell,
                                     uint32_t rounds, uint32_t max_spins);

namespace l0 {
int sdpa_gqa_splitk_num_splits(int seq_len_q, int sliding_window);
size_t sdpa_gqa_splitk_scratch_bytes(int num_heads, int seq_len_q, int num_splits);
std::string append_sdpa_gqa_splitk_bf16_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& Q, const TensorView& K_cache, const TensorView& V_cache,
    const TensorView& Out, const int32_t* d_start_pos,
    int num_heads, int num_kv_heads, int seq_len_q, int kv_stride,
    float scale = 0.0f, int sliding_window = 0,
    const TensorView* gate = nullptr,
    void* scratch_ptr = nullptr);

std::string append_quantize_bf16_to_s8_per_row_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& src_bf16, const TensorView& dst_s8,
    const TensorView& row_scales_f32);

std::string append_gemm_w4a8_int4_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& A_s8, const TensorView& A_row_scales_f32,
    const TensorView& W_packed_u8, const TensorView& W_scales,
    const TensorView& C_bf16, int group_size = 64, bool s4_ba = false);

std::string append_gemm_w4a8_int4_gate_up_swiglu_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& A_s8, const TensorView& A_row_scales_f32,
    const TensorView& W_gate_up_packed_u8, const TensorView& S_gate_up,
    const TensorView& Out_bf16, int group_size = 64, bool s4_ba = false);
} // namespace l0

#ifndef AUREX_DISABLE_LEGACY_DETAIL_L0_ALIASES
namespace detail {
using ::aurex::l0::sdpa_gqa_splitk_num_splits;
using ::aurex::l0::sdpa_gqa_splitk_scratch_bytes;
using ::aurex::l0::append_sdpa_gqa_splitk_bf16_ctrl_l0;
using ::aurex::l0::append_quantize_bf16_to_s8_per_row_l0;
using ::aurex::l0::append_gemm_w4a8_int4_bf16_l0;
using ::aurex::l0::append_gemm_w4a8_int4_gate_up_swiglu_bf16_l0;
} // namespace detail
#endif

using l0::sdpa_gqa_splitk_num_splits;
using l0::sdpa_gqa_splitk_scratch_bytes;

} // namespace aurex

#include "aurex/ops_gemm_ext.hpp"
#include "aurex/ops_norm_tensor.hpp"
#include "aurex/ops_conv_pool.hpp"
#include "aurex/ops_fp16.hpp"
#include "aurex/ops_moe_quant.hpp"
#include "aurex/ops_mlx_quant.hpp"
#include "aurex/ops_eltwise_ext.hpp"
