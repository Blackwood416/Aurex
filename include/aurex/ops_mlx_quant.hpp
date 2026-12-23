#pragma once

#include "aurex/context.hpp"
#include "aurex/types.hpp"

#include <cstdint>
#include <vector>

namespace aurex {

// --- MLX Affine 4-bit / 8-bit Weight-Only Quantization Operators ---
//
// Exact semantics matching MLX affine quantization & InferRef (mlx-affine-uint4/v1,
// mlx-affine-uint8/v1):
//   - W_packed: [N, K / (32 / bits)] as DType::U32 (native safetensors layout) or
//               [N, K * bits / 8] as DType::U8.
//               Codes are unsigned LSB-first inside each little-endian uint32 word:
//                 bits == 4 -> low nibble (b & 0xF) is even index (2*i),
//                              high nibble (b >> 4) is odd index (2*i+1), range [0, 15].
//                 bits == 8 -> byte[i] is unsigned code q[i], range [0, 255].
//   - scales, biases: [N, K / group_size], both DType::BF16 or both DType::F32.
//   - Dequantization: w = float32(q) * float32(scale) + float32(bias).
//   - Accumulation: FP32 accumulation, single round-to-nearest-even to BF16 output.

// Host helper to quantize row-major f32 W[N, K] into MLX affine U32 packed words +
// f32 scales and biases (useful for unit tests and reference checks).
void quantize_mlx_affine_host(const float* w_nk, int N, int K,
                              int bits, int group_size,
                              std::vector<uint32_t>& packed_out,
                              std::vector<float>& scales_out,
                              std::vector<float>& biases_out);

// Dequantize MLX affine weights to BF16:
//   transpose_out == false: out is [N, K] BF16
//   transpose_out == true : out is [K, N] BF16
void dequant_mlx_affine_bf16(Context& ctx,
                             const TensorView& W_packed,
                             const TensorView& scales,
                             const TensorView& biases,
                             const TensorView& out,
                             int bits, int group_size = 64,
                             bool transpose_out = false);

// Quantized embedding lookup:
//   W_packed: [vocab, K_packed] (U32 or U8), scales/biases: [vocab, K/group_size] (BF16 or F32)
//   token_ids: [count] (I32), out: [count, K] (BF16)
void embedding_lookup_mlx_affine_bf16(Context& ctx,
                                      const TensorView& W_packed,
                                      const TensorView& scales,
                                      const TensorView& biases,
                                      const TensorView& token_ids,
                                      const TensorView& out,
                                      int bits, int group_size = 64);

// Weight-only MLX affine GEMV:
//   Y[rows, N] = X[rows, K] @ dequant(W_packed, scales, biases)^T
// Supports 1D x[K]/y[N] (rows=1) or 2D X[rows, K]/Y[rows, N] (ESIMD fast path for
// rows in [1, 4], group_size == 64, K % 256 == 0).
void gemv_mlx_affine_bf16(Context& ctx,
                          const TensorView& W_packed,
                          const TensorView& scales,
                          const TensorView& biases,
                          const TensorView& x,
                          const TensorView& y,
                          int bits, int group_size = 64);

// Fused MLX affine Gate+Up GEMV + SwiGLU (rows = 1..4):
//   W_packed: [2*ff_dim, K_packed], scales/biases: [2*ff_dim, K/group_size]
//   x: [rows, K] or [K] BF16, y: [rows, ff_dim] or [ff_dim] BF16
void gemv_mlx_affine_gate_up_swiglu_bf16(Context& ctx,
                                         const TensorView& W_packed,
                                         const TensorView& scales,
                                         const TensorView& biases,
                                         const TensorView& x,
                                         const TensorView& y,
                                         int bits, int group_size = 64);

// Weight-only MLX affine GEMM:
//   C[M, N] = A[M, K] @ dequant(W_packed, scales, biases)^T
// Uses ESIMD XMX dpasw<8,8> on-the-fly dequantization in SLM staging (zero extra buffer)
// for group_size == 64 and K % 64 == 0; dispatches GEMV for M <= 4.
void gemm_mlx_affine_bf16(Context& ctx,
                          const TensorView& A,
                          const TensorView& W_packed,
                          const TensorView& scales,
                          const TensorView& biases,
                          const TensorView& C,
                          int bits, int group_size = 64);

} // namespace aurex
