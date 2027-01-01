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

// --- 6. Unit-Offset RMSNorm & 3-in-1 Post-Norm + Residual Add + Pre-Norm (BF16) ---
// If weight == nullptr, computes unweighted RMSNorm.
// Otherwise scales by (unit_offset ? (1.0f + float(weight[c])) : float(weight[c])).
void rms_norm_unit_offset_bf16(Context& ctx, const TensorView& x,
                               const TensorView* weight, const TensorView& out,
                               float eps = 1e-5f, bool unit_offset = true);

// Fused 3-in-1 (per row):
//   p_norm = rms_norm(proj_out, post_w, post_eps, post_unit_offset)
//   hidden = bf16(float(hidden) + p_norm)   (in-place on hidden_inout)
//   if (normed_out != nullptr): normed_out = rms_norm(hidden, next_w, next_eps, next_unit_offset)
void post_norm_add_pre_norm_unit_offset_bf16(
    Context& ctx,
    const TensorView& proj_out,
    const TensorView* post_w,
    const TensorView& hidden_inout,
    const TensorView* next_w,
    const TensorView* normed_out,
    float post_eps = 1e-8f,
    float next_eps = 1e-5f,
    bool post_unit_offset = true,
    bool next_unit_offset = true);

// =========================================================================
// Native Level Zero Regular Command List Emitters
// =========================================================================
namespace l0 {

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

std::string append_residual_add_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& x, const TensorView& residual,
                                        const TensorView& out);

std::string append_rms_norm_unit_offset_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& x, const TensorView* weight, const TensorView& out,
    float eps = 1e-5f, bool unit_offset = true);

std::string append_post_norm_add_pre_norm_unit_offset_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& proj_out, const TensorView* post_w,
    const TensorView& hidden_inout,
    const TensorView* next_w, const TensorView* normed_out,
    float post_eps = 1e-8f, float next_eps = 1e-5f,
    bool post_unit_offset = true, bool next_unit_offset = true);

} // namespace l0

#ifndef AUREX_DISABLE_LEGACY_DETAIL_L0_ALIASES
namespace detail {
using ::aurex::l0::append_layernorm_bf16_l0;
using ::aurex::l0::append_layernorm_f32_l0;
using ::aurex::l0::append_groupnorm_bf16_l0;
using ::aurex::l0::append_groupnorm_f32_l0;
using ::aurex::l0::append_softmax_bf16_l0;
using ::aurex::l0::reduce_bf16_scratch_bytes;
using ::aurex::l0::append_reduce_bf16_l0;
using ::aurex::l0::append_reduce_f32_l0;
using ::aurex::l0::append_transpose_2d_l0;
using ::aurex::l0::append_permute_l0;
using ::aurex::l0::append_cast_tensor_l0;
using ::aurex::l0::append_concat_l0;
using ::aurex::l0::append_residual_add_bf16_l0;
using ::aurex::l0::append_rms_norm_unit_offset_bf16_l0;
using ::aurex::l0::append_post_norm_add_pre_norm_unit_offset_bf16_l0;
} // namespace detail
#endif

using l0::reduce_bf16_scratch_bytes;
} // namespace aurex
