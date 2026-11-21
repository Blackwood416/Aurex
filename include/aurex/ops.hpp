#pragma once

#include "aurex/context.hpp"
#include "aurex/memory.hpp"
#include "aurex/types.hpp"

#include <cstdint>

namespace aurex {

// Prepacks row-major B[K, N] into P13 64B-aligned 1:1 SLM-image Btile192 layout
// (requires K % 32 == 0, N % 192 == 0 for bf16; K % 64 == 0, N % 192 == 0 for int8).
size_t btile192_bf16_bytes(int64_t K, int64_t N);
size_t btile192_int8_bytes(int64_t K, int64_t N);

void pack_b_btile192_bf16(Context& ctx, const TensorView& B_rowmajor,
                          const TensorView& B_packed_out);

void pack_b_btile192_int8(Context& ctx, const TensorView& B_rowmajor,
                          const TensorView& B_packed_out);

// Direct eager execution APIs (use the exact same precompiled kernels as GraphBuilder).
void gemm_bf16(Context& ctx, const TensorView& A, const TensorView& B,
               const TensorView& C, EpilogueKind epi = EpilogueKind::None,
               const TensorView* bias = nullptr,
               const TensorView* residual = nullptr);

void gemm_int8(Context& ctx, const TensorView& A, const TensorView& B,
               const TensorView& C, EpilogueKind epi = EpilogueKind::None,
               const TensorView* bias = nullptr,
               const TensorView* residual = nullptr);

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

void residual_add_bf16(Context& ctx, const TensorView& x,
                       const TensorView& residual, const TensorView& out);

void residual_add_f32(Context& ctx, const TensorView& x,
                      const TensorView& residual, const TensorView& out);

// Launches a single-thread TDR-calibrated GPU doorbell echo kernel over UncachedHostBuffer
// for verifying CPU <-> GPU zero-exit ping-pong coherency.
sycl::event launch_doorbell_pingpong(Context& ctx, DoorbellBlock* doorbell,
                                     uint32_t rounds, uint32_t max_spins);

} // namespace aurex
