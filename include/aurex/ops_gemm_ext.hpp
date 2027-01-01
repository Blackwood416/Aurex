#pragma once

#include "aurex/context.hpp"
#include "aurex/types.hpp"

#include <level_zero/ze_api.h>
#include <string>

namespace aurex {

// =========================================================================
// GEMM Extension Operators (BF16 GEMM NT / Extended Epilogues / Batched GEMM)
// =========================================================================

// BF16 GEMM NT (Zero-Transpose Linear Weight Layout):
//   C[M, N] = epilogue(alpha * (A[M, K] @ B_nk[N, K]^T))
//
// - A:        2D [M, K] BF16 RowMajor
// - B_nk:     2D [N, K] BF16 RowMajor / BLayout::ColMajorNT (zero transpose!)
// - C:        2D [M, N] BF16 RowMajor
// - epi:      Supports all 10 EpilogueKind values:
//             None, Bias, SiLU, BiasSiLU, ResidualAdd, BiasResidualAdd,
//             GELU (tanh approx), BiasGELU, ReLU, BiasReLU
// - bias:     optional 1D [N] BF16 (required when epi includes Bias)
// - residual: optional 2D [M, N] BF16 (required when epi includes ResidualAdd)
// - alpha:    scalar multiplier applied to the matrix product (default 1.0f)
void gemm_bf16_nt(Context& ctx,
                  const TensorView& A,
                  const TensorView& B_nk,
                  const TensorView& C,
                  EpilogueKind epi = EpilogueKind::None,
                  const TensorView* bias = nullptr,
                  const TensorView* residual = nullptr,
                  float alpha = 1.0f);

// Extended BF16 GEMM covering both NN (B[K, N]) and NT (B[N, K]) layouts,
// all 10 EpilogueKind variants (including GELU/BiasGELU/ReLU/BiasReLU), and alpha.
// When trans_b == true or B.layout == BLayout::ColMajorNT, dispatches to the NT path.
void gemm_bf16_ext(Context& ctx,
                   const TensorView& A,
                   const TensorView& B,
                   const TensorView& C,
                   EpilogueKind epi = EpilogueKind::None,
                   const TensorView* bias = nullptr,
                   const TensorView* residual = nullptr,
                   float alpha = 1.0f,
                   bool trans_b = false);

// Batched GEMM BF16 (3D [B, M, K] and 4D [B0, B1, M, K]):
//   trans_b == false: C[..., M, N] = alpha * (A[..., M, K] @ B[..., K, N])
//   trans_b == true : C[..., M, N] = alpha * (A[..., M, K] @ B[..., N, K]^T)
//
// - Supports 3D [B, M, K] and 4D [B0, B1, M, K] (flattened to batch = B0 * B1).
// - Supports optional broadcast_b == true: allows B with batch == 1 (e.g. [1, K, N],
//   [1, 1, K, N], or 2D [K, N]) to broadcast across all batches in A/C.
// - Supports arbitrary odd/non-aligned M, N, K dimensions.
void bmm_bf16(Context& ctx,
              const TensorView& A,
              const TensorView& B,
              const TensorView& C,
              bool trans_b = false,
              float alpha = 1.0f,
              bool broadcast_b = false);

namespace l0 {

// Native Level Zero Regular Command List emitters (return selected kernel/path tag).
std::string append_gemm_bf16_nt_l0(Context& ctx,
                                   ze_command_list_handle_t cmd_list,
                                   const TensorView& A,
                                   const TensorView& B_nk,
                                   const TensorView& C,
                                   EpilogueKind epi = EpilogueKind::None,
                                   const TensorView* bias = nullptr,
                                   const TensorView* residual = nullptr,
                                   float alpha = 1.0f);

std::string append_gemm_bf16_ext_l0(Context& ctx,
                                    ze_command_list_handle_t cmd_list,
                                    const TensorView& A,
                                    const TensorView& B,
                                    const TensorView& C,
                                    EpilogueKind epi = EpilogueKind::None,
                                    const TensorView* bias = nullptr,
                                    const TensorView* residual = nullptr,
                                    float alpha = 1.0f,
                                    bool trans_b = false);

std::string append_bmm_bf16_l0(Context& ctx,
                               ze_command_list_handle_t cmd_list,
                               const TensorView& A,
                               const TensorView& B,
                               const TensorView& C,
                               bool trans_b = false,
                               float alpha = 1.0f,
                               bool broadcast_b = false);

} // namespace l0

#ifndef AUREX_DISABLE_LEGACY_DETAIL_L0_ALIASES
namespace detail {
using ::aurex::l0::append_gemm_bf16_nt_l0;
using ::aurex::l0::append_gemm_bf16_ext_l0;
using ::aurex::l0::append_bmm_bf16_l0;
} // namespace detail
#endif
} // namespace aurex
