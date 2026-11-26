#pragma once

#include "aurex/context.hpp"
#include "aurex/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace aurex {

// =========================================================================
// Module 2: Normalization + BF16 Softmax + Generic Reduction + Tensor Glue
// =========================================================================

// --- 1. LayerNorm (F32 reduction, optional weight[cols] & bias[cols]) ---
// x, out: 1D~4D tensor; normalized over the last dimension (cols = shape[ndim-1]).
// weight, bias: optional 1D [cols] (may be nullptr or invalid TensorView).
void layernorm_bf16(Context& ctx, const TensorView& x,
                    const TensorView* weight, const TensorView* bias,
                    const TensorView& out, float eps = 1e-5f);

void layernorm_f32(Context& ctx, const TensorView& x,
                   const TensorView* weight, const TensorView* bias,
                   const TensorView& out, float eps = 1e-5f);

// --- 2. GroupNorm (F32 reduction, optional weight[C] & bias[C]) ---
// x, out: 4D [N, C, H, W] or 3D [N, C, S] with C % num_groups == 0.
// weight, bias: optional 1D [C] (may be nullptr or invalid TensorView).
void groupnorm_bf16(Context& ctx, const TensorView& x, int num_groups,
                    const TensorView* weight, const TensorView* bias,
                    const TensorView& out, float eps = 1e-5f);

void groupnorm_f32(Context& ctx, const TensorView& x, int num_groups,
                   const TensorView* weight, const TensorView* bias,
                   const TensorView& out, float eps = 1e-5f);

// --- 3. BF16 Softmax (F32 reduction along last dimension) ---
// x, out: 1D~4D BF16 tensor; softmax applied along the last dimension.
void softmax_bf16(Context& ctx, const TensorView& x, const TensorView& out);

// --- 4. Generic Reduction (1D~4D along arbitrary axis, Sum/Mean/Max/Min) ---
// axis: in [-ndim, ndim-1].
// out: may be squeezed (ndim-1, or 1D{1}) or keepdim (shape[axis]==1); must match outer*inner.
void reduce_bf16(Context& ctx, const TensorView& in, const TensorView& out,
                 int axis, ReduceOp op);

void reduce_f32(Context& ctx, const TensorView& in, const TensorView& out,
                int axis, ReduceOp op);

// --- 5. High-Frequency Tensor Glue Operators ---

// 2D Transpose: in[M, N] -> out[N, M]. Supports F32, BF16, F16, I8, U8.
void transpose_2d(Context& ctx, const TensorView& in, const TensorView& out);

// General 2D/3D/4D Permute: out.shape[i] == in.shape[perm[i]].
// Fast paths for 2D transpose, NCHW <-> NHWC, and BSHD <-> BHSD.
// Supports F32, BF16, F16, I8, U8.
void permute(Context& ctx, const TensorView& in, const TensorView& out,
             const std::vector<int>& perm);

// Vectorized type conversion across all combinations of F32, BF16, F16, I8, U8.
void cast_tensor(Context& ctx, const TensorView& in, const TensorView& out);

// Concatenate tensors along arbitrary axis in [-ndim, ndim-1].
// Supports F32, BF16, F16, I8, U8.
void concat(Context& ctx, const std::vector<TensorView>& inputs,
            const TensorView& out, int axis);

// =========================================================================
// Native Level Zero Regular Command List Emitters
// =========================================================================
namespace detail {

std::string append_layernorm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& x,
                                     const TensorView* weight, const TensorView* bias,
                                     const TensorView& out, float eps = 1e-5f);

std::string append_layernorm_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& x,
                                    const TensorView* weight, const TensorView* bias,
                                    const TensorView& out, float eps = 1e-5f);

std::string append_groupnorm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& x, int num_groups,
                                     const TensorView* weight, const TensorView* bias,
                                     const TensorView& out, float eps = 1e-5f);

std::string append_groupnorm_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& x, int num_groups,
                                    const TensorView* weight, const TensorView* bias,
                                    const TensorView& out, float eps = 1e-5f);

std::string append_softmax_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const TensorView& x, const TensorView& out);

// Returns required temporary F32 scratch bytes for append_reduce_bf16_l0 (0 if none needed).
size_t reduce_bf16_scratch_bytes(const TensorView& in, const TensorView& out,
                                 int axis, ReduceOp op);

std::string append_reduce_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& in, const TensorView& out,
                                  int axis, ReduceOp op,
                                  void* scratch = nullptr);

std::string append_reduce_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& in, const TensorView& out,
                                 int axis, ReduceOp op);

std::string append_transpose_2d_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const TensorView& in, const TensorView& out);

std::string append_permute_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& in, const TensorView& out,
                              const std::vector<int>& perm);

std::string append_cast_tensor_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& in, const TensorView& out);

std::string append_concat_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                             const std::vector<TensorView>& inputs,
                             const TensorView& out, int axis);

} // namespace detail
} // namespace aurex
