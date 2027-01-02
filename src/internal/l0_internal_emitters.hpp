#pragma once

#include "aurex/context.hpp"
#include "aurex/types.hpp"

#include <level_zero/ze_api.h>

#include <cstdint>
#include <string>

namespace aurex {
namespace detail {

// --- Internal kernel emitters (invoked by GraphBuilder::compile) ---

std::string append_gemm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& A, const TensorView& B,
                                const TensorView& C, EpilogueKind epi,
                                const TensorView* bias,
                                const TensorView* residual);

std::string append_gemm_bf16_grf256_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& A, const TensorView& B,
                                       const TensorView& C, EpilogueKind epi,
                                       const TensorView* bias,
                                       const TensorView* residual);

std::string append_swiglu_gemm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& A,
                                       const TensorView& W_gate,
                                       const TensorView& W_up,
                                       const TensorView& Out,
                                       const TensorView* bias_gate,
                                       const TensorView* bias_up);

std::string append_swiglu_gemm_packed_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                              const TensorView& A,
                                              const TensorView& W_gate_up,
                                              const TensorView& Out,
                                              const TensorView* bias_gate_up);

std::string append_gemm_int8_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& A, const TensorView& B,
                                const TensorView& C, EpilogueKind epi,
                                const TensorView* bias,
                                const TensorView* residual);

std::string append_sdpa_decode_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& Q,
                                       const TensorView& K_cache,
                                       const TensorView& V_cache,
                                       const TensorView& Out,
                                       int num_heads, int num_kv_heads,
                                       int seq_len, int max_seq_len, float scale);

std::string append_embedding_lookup_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                            const TensorView& table,
                                            const TensorView& token_id,
                                            const TensorView& out);

std::string append_decode_prepare_qkv_bf16_ctrl_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                                   const TensorView& qkv,
                                                   const TensorView& q_norm,
                                                   const TensorView& k_norm,
                                                   const TensorView& rope_freq,
                                                   const TensorView& k_cache,
                                                   const TensorView& v_cache,
                                                   const TensorView& q_out,
                                                   const GraphControl* d_ctrl,
                                                   int num_heads_q, int num_heads_kv,
                                                   int head_dim, float eps);

std::string append_fused_gate_up_swiglu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                                const TensorView& gate_up,
                                                const TensorView& out);

std::string append_gemv_bf16_gate_up_swiglu_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                               const TensorView& W_nk, const TensorView& x,
                                               const TensorView& y);

std::string append_gdn_decode_bf16_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& linear_all, const TensorView& conv_w,
    const TensorView& norm_w, const TensorView& a_log, const TensorView& dt_bias,
    const TensorView& state, const TensorView& conv_state, const TensorView& out,
    const GraphControl* d_ctrl, int q_heads, int v_heads, float eps, float scale);

std::string append_sdpa_prefill_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& Q,
                                        const TensorView& K,
                                        const TensorView& V,
                                        const TensorView& Out,
                                        int num_heads, int num_kv_heads,
                                        int seq_len_q, int seq_len_kv,
                                        bool causal, int start_pos,
                                        int kv_stride, float scale);

std::string append_rmsnorm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const TensorView& x, const TensorView& weight,
                                   const TensorView& out, float eps);

std::string append_fused_add_rmsnorm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                             const TensorView& x,
                                             const TensorView& residual,
                                             const TensorView& weight,
                                             const TensorView& y_sum_out,
                                             const TensorView& norm_out,
                                             float eps);

std::string append_rope_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& q, const TensorView* k,
                                int num_heads_q, int num_heads_kv,
                                int head_dim, int rotary_dim,
                                int start_pos, float theta);


std::string append_gemm_nf4_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& A, const TensorView& W_packed,
                                    const TensorView& absmax, const TensorView& C,
                                    int group_size, const TensorView* quant_map);

bool try_esimd_nf4_gemm_bf16(Context& ctx, const TensorView& A,
                             const TensorView& W_packed, const TensorView& absmax,
                             const TensorView& C, int group_size);

bool try_append_esimd_nf4_gemm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& A, const TensorView& W_packed,
                                       const TensorView& absmax, const TensorView& C,
                                       int group_size, std::string& label_out);

std::string append_gemm_nf4_gate_up_swiglu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                                   const TensorView& A, const TensorView& W_packed,
                                                   const TensorView& absmax, const TensorView& Out,
                                                   int group_size);

std::string append_gemm_int4_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& A, const TensorView& W_packed,
                                     const TensorView& scales, const TensorView& C,
                                     int group_size, bool s4_ba = false);

std::string append_bias_add_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& x, const TensorView& bias,
                                    const TensorView& out);

std::string append_silu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, const TensorView& out);

std::string append_mul_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& a, const TensorView& b,
                               const TensorView& out);

std::string append_residual_add_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& x, const TensorView& residual,
                                       const TensorView& out);

std::string append_mul_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& a, const TensorView& b,
                              const TensorView& out);

std::string append_bias_add_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const TensorView& x, const TensorView& bias,
                                   const TensorView& out);

std::string append_silu_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out);

std::string append_gelu_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out);

std::string append_scale_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, float alpha, float beta,
                                const TensorView& out);

std::string append_rmsnorm_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& x, const TensorView& weight,
                                  const TensorView& out, float eps);

std::string append_fused_add_rmsnorm_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                            const TensorView& x,
                                            const TensorView& residual,
                                            const TensorView& weight,
                                            const TensorView& y_sum_out,
                                            const TensorView& norm_out,
                                            float eps);

std::string append_softmax_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& x, const TensorView& out);

std::string append_gemv_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& A, const TensorView& x,
                               const TensorView& y);

std::string append_dynamic_scale_step_f32_l0(Context& ctx,
                                             ze_command_list_handle_t cmd_list,
                                             const TensorView& in,
                                             const TensorView& out,
                                             const GraphControl* d_ctrl,
                                             int32_t step_idx);

bool try_esimd_int4_gemm_bf16(Context& ctx, const TensorView& A,
                              const TensorView& W_packed, const TensorView& scales,
                              const TensorView& C, int group_size, bool s4_ba = false);

bool try_append_esimd_int4_gemm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& A, const TensorView& W_packed,
                                        const TensorView& scales, const TensorView& C,
                                        int group_size, std::string& label_out, bool s4_ba = false);

std::string append_gemm_int4_gate_up_swiglu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                                    const TensorView& A, const TensorView& W_packed,
                                                    const TensorView& scales, const TensorView& Out,
                                                    int group_size, bool s4_ba = false);

} // namespace detail

namespace l0 {

std::string append_sdpa_decode_bf16_ctrl_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                            const TensorView& Q,
                                            const TensorView& K_cache,
                                            const TensorView& V_cache,
                                            const TensorView& Out,
                                            const GraphControl* d_ctrl,
                                            int num_heads, int num_kv_heads,
                                            int max_seq_len, float scale);

std::string append_sigmoid_mul_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& x, const TensorView& gate,
                                       const TensorView& out);

std::string append_decode_prepare_qgkv_partial_bf16_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& full_qkv, const TensorView& q_norm, const TensorView& k_norm,
    const TensorView& k_cache, const TensorView& v_cache,
    const TensorView& q_out, const TensorView& gate_out,
    const GraphControl* d_ctrl,
    int num_heads_q, int num_heads_kv, int head_dim, int rotary_dim,
    float theta, float eps);

std::string append_argmax_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& logits, const TensorView& part_keys,
    const TensorView& part_ids, const TensorView& out_idx,
    int32_t* host_out);

std::string append_gemv_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& W_nk, const TensorView& x,
                                const TensorView& y);

std::string append_gemv_nf4_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& W_packed, const TensorView& absmax,
                                    const TensorView& x, const TensorView& y,
                                    int group_size, const TensorView* quant_map);

std::string append_gemv_nf4_gate_up_swiglu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                                   const TensorView& W_packed, const TensorView& absmax,
                                                   const TensorView& x, const TensorView& y,
                                                   int group_size, const TensorView* quant_map);

std::string append_embedding_lookup_mlx_affine_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales, const TensorView& biases,
    const TensorView& token_ids, const TensorView& out,
    int bits, int group_size);

std::string append_gemv_mlx_affine_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales, const TensorView& biases,
    const TensorView& x, const TensorView& y,
    int bits, int group_size);

std::string append_gemv_mlx_affine_gate_up_swiglu_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales, const TensorView& biases,
    const TensorView& x, const TensorView& y,
    int bits, int group_size);

std::string append_gemm_mlx_affine_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& A, const TensorView& W_packed,
    const TensorView& scales, const TensorView& biases,
    const TensorView& C, int bits, int group_size);

std::string append_residual_add_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& x, const TensorView& residual,
                                        const TensorView& out);

std::string append_gemv_int4_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& W_packed, const TensorView& scales,
                                     const TensorView& x, const TensorView& y,
                                     int group_size, bool s4_ba);

} // namespace l0

#ifndef AUREX_DISABLE_LEGACY_DETAIL_L0_ALIASES
namespace detail {
using ::aurex::l0::append_sdpa_decode_bf16_ctrl_l0;
using ::aurex::l0::append_sigmoid_mul_bf16_l0;
using ::aurex::l0::append_decode_prepare_qgkv_partial_bf16_ctrl_l0;
using ::aurex::l0::append_argmax_bf16_l0;
using ::aurex::l0::append_gemv_bf16_l0;
using ::aurex::l0::append_gemv_nf4_bf16_l0;
using ::aurex::l0::append_gemv_nf4_gate_up_swiglu_bf16_l0;
using ::aurex::l0::append_embedding_lookup_mlx_affine_bf16_l0;
using ::aurex::l0::append_gemv_mlx_affine_bf16_l0;
using ::aurex::l0::append_gemv_mlx_affine_gate_up_swiglu_bf16_l0;
using ::aurex::l0::append_gemm_mlx_affine_bf16_l0;
using ::aurex::l0::append_residual_add_bf16_l0;
using ::aurex::l0::append_gemv_int4_bf16_l0;
} // namespace detail
#endif

} // namespace aurex
