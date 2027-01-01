#pragma once

#include "aurex/context.hpp"
#include "aurex/types.hpp"

#include <level_zero/ze_api.h>

#include <string>

namespace aurex {

// =========================================================================
// FP16 (DType::F16 / sycl::half) High-Performance Operator Line (Intel Arc A770 / DG2)
// =========================================================================

// --- FP16 GEMM (ESIMD XMX dpasw<8,8,float,float,f16,f16>) ---
// Computes C[M, N] = Epilogue(A[M, K] @ B):
//   - B.layout == BLayout::RowMajor   : B is [K, N] row-major (NN)
//   - B.layout == BLayout::ColMajorNT : B is [N, K] row-major (NT: A @ B^T)
//   - C.dtype  : DType::F16 or DType::F32 (F32 output supports Aila MoeExpertXmx)
//   - EpilogueKind: None, Bias, SiLU, BiasSiLU, GELU, BiasGELU, ReLU, BiasReLU,
//                   ResidualAdd, BiasResidualAdd.
//   - When provided, bias[N] and residual[M, N] must match C.dtype (F16 or F32).
void gemm_f16(Context& ctx, const TensorView& A, const TensorView& B,
              const TensorView& C, EpilogueKind epi = EpilogueKind::None,
              const TensorView* bias = nullptr,
              const TensorView* residual = nullptr);

// --- FP16 Batched GEMM (3D/4D; C.dtype may be DType::F16 or DType::F32) ---
//   trans_b == false: C[..., M, N] = A[..., M, K] @ B[..., K, N]
//   trans_b == true : C[..., M, N] = A[..., M, K] @ B[..., N, K]^T
void bmm_f16(Context& ctx, const TensorView& A, const TensorView& B,
             const TensorView& C, bool trans_b = false,
             bool broadcast_b = false);

// --- FP16 GEMV ---
// Computes Y[rows, N] = X[rows, K] @ W[N, K]^T (W_nk is [N, K] row-major F16).
// Supports 1D x[K]/y[N] (rows=1) or 2D X[rows, K]/Y[rows, N] (rows=1..4 static weight reuse).
void gemv_f16(Context& ctx, const TensorView& W_nk, const TensorView& x,
              const TensorView& y);

// --- FP16 Core Normalization / Softmax / RoPE / SDPA Decode ---

// F32 reduction, F16 IO. x[rows, cols], weight[cols], out[rows, cols].
void rmsnorm_f16(Context& ctx, const TensorView& x, const TensorView& weight,
                 const TensorView& out, float eps = 1e-6f);

// Fused y_sum_out = x + residual; norm_out = RMSNorm(y_sum_out, weight, eps).
// Supports in-place y_sum_out == x. F32 reduction, F16 IO.
void fused_add_rmsnorm_f16(Context& ctx, const TensorView& x,
                           const TensorView& residual, const TensorView& weight,
                           const TensorView& y_sum_out, const TensorView& norm_out,
                           float eps = 1e-6f);

// F32 reduction (mean & variance), F16 IO. weight and bias are optional (nullable).
void layernorm_f16(Context& ctx, const TensorView& x,
                   const TensorView* weight, const TensorView* bias,
                   const TensorView& out, float eps = 1e-5f);

// F32 online softmax over last dimension of 2D [rows, cols], F16 IO.
void softmax_f16(Context& ctx, const TensorView& x, const TensorView& out);

// In-place half-rotation RoPE (i0 = d, i1 = d + rotary_dim/2; supports partial rotary & optional k).
// q: [seq_len, num_heads_q * head_dim] F16
// k: [seq_len, num_heads_kv * head_dim] F16 (nullable to rotate Q only)
void rope_f16(Context& ctx, const TensorView& q, const TensorView* k,
              int num_heads_q, int num_heads_kv,
              int head_dim, int rotary_dim,
              int start_pos, float theta = 1000000.0f);

// FP16 Decode SDPA (Q=1 per batch*head, GQA + round-robin K/V scan, F32 online softmax, F16 IO).
// Q:       [B, num_heads, head_dim] or [B, num_heads * head_dim] F16
// K_cache: [B, num_kv_heads, max_seq, head_dim] or [num_kv_heads, max_seq, head_dim] F16
// V_cache: same layout as K_cache, F16
// Out:     same layout as Q, F16
// scale <= 0 defaults to 1.0f / sqrt(head_dim).
void sdpa_decode_f16(Context& ctx, const TensorView& Q,
                     const TensorView& K_cache, const TensorView& V_cache,
                     const TensorView& Out,
                     int num_heads, int num_kv_heads,
                     int seq_len, int max_seq_len = 0,
                     float scale = 0.0f);

// --- FP16 Elementwise Operators ---
void residual_add_f16(Context& ctx, const TensorView& x,
                      const TensorView& residual, const TensorView& out);

void mul_f16(Context& ctx, const TensorView& a, const TensorView& b,
             const TensorView& out);

void bias_add_f16(Context& ctx, const TensorView& x, const TensorView& bias,
                  const TensorView& out);

void silu_f16(Context& ctx, const TensorView& x, const TensorView& out);

void gelu_f16(Context& ctx, const TensorView& x, const TensorView& out);

// =========================================================================
// Native Level Zero Command List Recording APIs (aurex::detail)
// =========================================================================
namespace l0 {

std::string append_gemm_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& A, const TensorView& B,
                               const TensorView& C, EpilogueKind epi = EpilogueKind::None,
                               const TensorView* bias = nullptr,
                               const TensorView* residual = nullptr);

std::string append_gemv_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& W_nk, const TensorView& x,
                               const TensorView& y);

std::string append_rmsnorm_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& x, const TensorView& weight,
                                  const TensorView& out, float eps = 1e-6f);

std::string append_fused_add_rmsnorm_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                            const TensorView& x,
                                            const TensorView& residual,
                                            const TensorView& weight,
                                            const TensorView& y_sum_out,
                                            const TensorView& norm_out,
                                            float eps = 1e-6f);

std::string append_layernorm_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& x,
                                    const TensorView* weight,
                                    const TensorView* bias,
                                    const TensorView& out, float eps = 1e-5f);

std::string append_softmax_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& x, const TensorView& out);

std::string append_rope_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& q, const TensorView* k,
                               int num_heads_q, int num_heads_kv,
                               int head_dim, int rotary_dim,
                               int start_pos, float theta = 1000000.0f);

std::string append_sdpa_decode_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                      const TensorView& Q,
                                      const TensorView& K_cache,
                                      const TensorView& V_cache,
                                      const TensorView& Out,
                                      int num_heads, int num_kv_heads,
                                      int seq_len, int max_seq_len = 0,
                                      float scale = 0.0f);

std::string append_residual_add_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& x, const TensorView& residual,
                                       const TensorView& out);

std::string append_mul_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& a, const TensorView& b,
                              const TensorView& out);

std::string append_bias_add_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const TensorView& x, const TensorView& bias,
                                   const TensorView& out);

std::string append_silu_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out);

std::string append_gelu_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out);

} // namespace l0

#ifndef AUREX_DISABLE_LEGACY_DETAIL_L0_ALIASES
namespace detail {
using ::aurex::l0::append_gemm_f16_l0;
using ::aurex::l0::append_gemv_f16_l0;
using ::aurex::l0::append_rmsnorm_f16_l0;
using ::aurex::l0::append_fused_add_rmsnorm_f16_l0;
using ::aurex::l0::append_layernorm_f16_l0;
using ::aurex::l0::append_softmax_f16_l0;
using ::aurex::l0::append_rope_f16_l0;
using ::aurex::l0::append_sdpa_decode_f16_l0;
using ::aurex::l0::append_residual_add_f16_l0;
using ::aurex::l0::append_mul_f16_l0;
using ::aurex::l0::append_bias_add_f16_l0;
using ::aurex::l0::append_silu_f16_l0;
using ::aurex::l0::append_gelu_f16_l0;
} // namespace detail
#endif
} // namespace aurex
