#pragma once

#include "aurex/context.hpp"
#include "aurex/types.hpp"

#include <level_zero/ze_api.h>

#include <cstdint>
#include <string>
#include <vector>

namespace aurex {

// =========================================================================
// Module 5: MoE Grouped GEMM + W8A16 / W8A8 Grouped Quantization Operators
// =========================================================================

// --- 1. MoE Grouped GEMM BF16 ---
// Computes variable-length expert batched GEMM in a single dynamic-tile kernel launch:
//   For each expert e in [0, num_experts):
//     row_start = offsets[e], row_end = offsets[e + 1], count = row_end - row_start
//     if count > 0:
//       C[row_start:row_end, :] = A[row_start:row_end, :] @ W_e^T (+ bias[e, :])  (trans_b = true)
//       C[row_start:row_end, :] = A[row_start:row_end, :] @ W_e   (+ bias[e, :])  (trans_b = false)
//
// Tensor layouts:
//   A       : [total_tokens, K] DType::BF16 (contiguous per-expert packed tokens)
//   W       : [num_experts, N, K] DType::BF16 if trans_b == true (NT, default)
//             [num_experts, K, N] DType::BF16 if trans_b == false (NN)
//   offsets : [num_experts + 1] DType::I32 on device (prefix sum; empty experts count==0 skipped)
//   C       : [total_tokens, N] DType::BF16 or DType::F32
//   bias    : optional [num_experts, N] DType::BF16 (or nullptr)
void grouped_gemm_bf16(Context& ctx,
                       const TensorView& A,
                       const TensorView& W,
                       const TensorView& offsets,
                       const TensorView& C,
                       bool trans_b = true,
                       const TensorView* bias = nullptr);

// Horizontal-fused MoE Grouped SwiGLU GEMM BF16:
//   For each expert e in [0, num_experts):
//     Gate = A_e @ W_gate_e^T, Up = A_e @ W_up_e^T   (trans_b = true; W_e is [2*I, K])
//     Out_e[r, c] = SiLU(Gate[r, c]) * Up[r, c]      (fused in GRF, zero intermediate DRAM traffic)
//
// Tensor layouts:
//   A       : [total_tokens, K] DType::BF16
//   W       : [num_experts, 2*I, K] DType::BF16 if trans_b == true (rows [0..I-1]=gate, [I..2I-1]=up)
//             [num_experts, K, 2*I] DType::BF16 if trans_b == false (cols [0..I-1]=gate, [I..2I-1]=up)
//   offsets : [num_experts + 1] DType::I32 on device
//   Out     : [total_tokens, I] DType::BF16
void grouped_swiglu_gemm_bf16(Context& ctx,
                              const TensorView& A,
                              const TensorView& W,
                              const TensorView& offsets,
                              const TensorView& Out,
                              bool trans_b = true);

// --- 2. Host Quantization Helpers for W8A16 Grouped Quantization ---

// Symmetric per-group INT8 quantization of row-major weights W[N, K]:
//   wq_out     : [N, K] int8_t in [-127, 127]
//   scales_out : [N, ceil(K / group_size)] float
//   Dequant    : w_approx = float(wq) * scale
void quantize_int8_sym_group_host(const float* w_nk, int N, int K, int group_size,
                                  std::vector<int8_t>& wq_out,
                                  std::vector<float>& scales_out);

// Asymmetric per-group UINT8 quantization of row-major weights W[N, K]:
//   wq_out     : [N, K] uint8_t in [0, 255]
//   scales_out : [N, ceil(K / group_size)] float
//   zp_out     : [N, ceil(K / group_size)] uint8_t
//   Dequant    : w_approx = (float(wq) - float(zp)) * scale
void quantize_uint8_asym_group_host(const float* w_nk, int N, int K, int group_size,
                                    std::vector<uint8_t>& wq_out,
                                    std::vector<float>& scales_out,
                                    std::vector<uint8_t>& zp_out);

// --- 3. W8A16 Grouped Weight-Only GEMV & GEMM ---
// Weight layouts:
//   W_q         : [N, K] DType::I8 (symmetric: q * scale) or DType::U8 (asymmetric: (q - zp) * scale)
//   scales      : [N, ceil(K / group_size)] DType::F32 or DType::BF16
//   zero_points : optional [N, ceil(K / group_size)] DType::U8 (or F32/I32);
//                 when nullptr with DType::U8 W_q, defaults to zp = 128. Ignored for DType::I8.
//   bias        : optional [N] DType::BF16 (or nullptr)
//   group_size  : 32, 64 (default), 128 (arbitrary positive group_size supported on general path)

// W8A16 GEMV: Y[rows, N] = X[rows, K] @ dequant(W_q, scales, zp)^T (+ bias)
//   x : [K] (1D, rows=1) or [rows, K] (2D) DType::BF16; optimized weight reuse for rows = 1..4
//   y : [N] (1D) or [rows, N] (2D) DType::BF16 or DType::F32
void gemv_w8a16_bf16(Context& ctx,
                     const TensorView& W_q,
                     const TensorView& scales,
                     const TensorView& x,
                     const TensorView& y,
                     int group_size = 64,
                     const TensorView* zero_points = nullptr,
                     const TensorView* bias = nullptr);

// W8A16 GEMM: C[M, N] = A[M, K] @ dequant(W_q, scales, zp)^T (+ bias)
// Uses ESIMD XMX dpasw<8,8> with on-the-fly BF16 dequantization during SLM staging (zero extra VRAM).
//   A : [M, K] DType::BF16
//   C : [M, N] DType::BF16 or DType::F32
void gemm_w8a16_bf16(Context& ctx,
                     const TensorView& A,
                     const TensorView& W_q,
                     const TensorView& scales,
                     const TensorView& C,
                     int group_size = 64,
                     const TensorView* zero_points = nullptr,
                     const TensorView* bias = nullptr);

// --- 4. W8A8 Dynamic Quantized GEMM ---
// Single-pass fused epilogue using ESIMD XMX INT8 dpasw<8,8,int32_t> (zero INT32 DRAM writeback):
//   C[m, n] = (sum_k A_q[m, k] * W_q[n, k]) * a_scales[m] * w_scales[n] (+ bias[n])
//
// Tensor layouts:
//   A_q      : [M, K] DType::I8
//   a_scales : [M] DType::F32 (per-row activation scales)
//   W_q      : [N, K] DType::I8 (NT row-major weight)
//   w_scales : [N] DType::F32 (per-col weight scales)
//   C        : [M, N] DType::BF16 or DType::F32
//   bias     : optional [N] DType::BF16 or DType::F32 (or nullptr)
void gemm_w8a8_bf16(Context& ctx,
                    const TensorView& A_q,
                    const TensorView& a_scales,
                    const TensorView& W_q,
                    const TensorView& w_scales,
                    const TensorView& C,
                    const TensorView* bias = nullptr);

// =========================================================================
// Native Level Zero Regular Command List Recording Interfaces
// =========================================================================
namespace l0 {

std::string append_grouped_gemm_bf16_l0(Context& ctx,
                                        ze_command_list_handle_t cmd_list,
                                        const TensorView& A,
                                        const TensorView& W,
                                        const TensorView& offsets,
                                        const TensorView& C,
                                        bool trans_b = true,
                                        const TensorView* bias = nullptr);

std::string append_gemv_w8a16_bf16_l0(Context& ctx,
                                      ze_command_list_handle_t cmd_list,
                                      const TensorView& W_q,
                                      const TensorView& scales,
                                      const TensorView& x,
                                      const TensorView& y,
                                      int group_size = 64,
                                      const TensorView* zero_points = nullptr,
                                      const TensorView* bias = nullptr);

std::string append_gemm_w8a16_bf16_l0(Context& ctx,
                                      ze_command_list_handle_t cmd_list,
                                      const TensorView& A,
                                      const TensorView& W_q,
                                      const TensorView& scales,
                                      const TensorView& C,
                                      int group_size = 64,
                                      const TensorView* zero_points = nullptr,
                                      const TensorView* bias = nullptr);

std::string append_gemm_w8a8_bf16_l0(Context& ctx,
                                     ze_command_list_handle_t cmd_list,
                                     const TensorView& A_q,
                                     const TensorView& a_scales,
                                     const TensorView& W_q,
                                     const TensorView& w_scales,
                                     const TensorView& C,
                                     const TensorView* bias = nullptr);

} // namespace l0

#ifndef AUREX_DISABLE_LEGACY_DETAIL_L0_ALIASES
namespace detail {
using ::aurex::l0::append_grouped_gemm_bf16_l0;
using ::aurex::l0::append_gemv_w8a16_bf16_l0;
using ::aurex::l0::append_gemm_w8a16_bf16_l0;
using ::aurex::l0::append_gemm_w8a8_bf16_l0;
} // namespace detail
#endif
} // namespace aurex
