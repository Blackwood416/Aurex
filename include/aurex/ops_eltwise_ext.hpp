#pragma once

#include "aurex/context.hpp"
#include "aurex/types.hpp"

#include <level_zero/ze_api.h>

#include <string>

namespace aurex {

// =========================================================================
// Extended Standalone Eltwise (Unary) Operators (BF16 & F32)
// Vectorized vec<bf16,8> / vec<float,4> + odd-tail safe, WG = 128, SG = 16.
// =========================================================================

// Activations
void gelu_bf16(Context& ctx, const TensorView& x, const TensorView& out);
void gelu_erf_bf16(Context& ctx, const TensorView& x, const TensorView& out);
void gelu_erf_f32(Context& ctx, const TensorView& x, const TensorView& out);

void relu_bf16(Context& ctx, const TensorView& x, const TensorView& out);
void relu_f32(Context& ctx, const TensorView& x, const TensorView& out);

void sigmoid_bf16(Context& ctx, const TensorView& x, const TensorView& out);
void sigmoid_f32(Context& ctx, const TensorView& x, const TensorView& out);

void tanh_bf16(Context& ctx, const TensorView& x, const TensorView& out);
void tanh_f32(Context& ctx, const TensorView& x, const TensorView& out);

// Math unary
void exp_bf16(Context& ctx, const TensorView& x, const TensorView& out);
void exp_f32(Context& ctx, const TensorView& x, const TensorView& out);

void log_bf16(Context& ctx, const TensorView& x, const TensorView& out);
void log_f32(Context& ctx, const TensorView& x, const TensorView& out);

void sqrt_bf16(Context& ctx, const TensorView& x, const TensorView& out);
void sqrt_f32(Context& ctx, const TensorView& x, const TensorView& out);

void rsqrt_bf16(Context& ctx, const TensorView& x, const TensorView& out);
void rsqrt_f32(Context& ctx, const TensorView& x, const TensorView& out);

void abs_bf16(Context& ctx, const TensorView& x, const TensorView& out);
void abs_f32(Context& ctx, const TensorView& x, const TensorView& out);

void neg_bf16(Context& ctx, const TensorView& x, const TensorView& out);
void neg_f32(Context& ctx, const TensorView& x, const TensorView& out);

// Parameterized unary
void clamp_bf16(Context& ctx, const TensorView& x, float lo, float hi, const TensorView& out);
void clamp_f32(Context& ctx, const TensorView& x, float lo, float hi, const TensorView& out);

void scale_bf16(Context& ctx, const TensorView& x, float alpha, float beta, const TensorView& out);

// =========================================================================
// Extended Standalone Binary Operators (BF16 & F32)
// Supports both same-shape elementwise and 1D last-dimension broadcast.
// =========================================================================

void sub_bf16(Context& ctx, const TensorView& a, const TensorView& b, const TensorView& out);
void sub_f32(Context& ctx, const TensorView& a, const TensorView& b, const TensorView& out);

void div_bf16(Context& ctx, const TensorView& a, const TensorView& b, const TensorView& out);
void div_f32(Context& ctx, const TensorView& a, const TensorView& b, const TensorView& out);

void max_bf16(Context& ctx, const TensorView& a, const TensorView& b, const TensorView& out);
void max_f32(Context& ctx, const TensorView& a, const TensorView& b, const TensorView& out);

void min_bf16(Context& ctx, const TensorView& a, const TensorView& b, const TensorView& out);
void min_f32(Context& ctx, const TensorView& a, const TensorView& b, const TensorView& out);

namespace l0 {

// --- Level Zero Regular Command List Emitters (for GraphBuilder & zero-overhead replay) ---

std::string append_gelu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, const TensorView& out);
std::string append_gelu_erf_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& x, const TensorView& out);
std::string append_gelu_erf_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const TensorView& x, const TensorView& out);

std::string append_relu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, const TensorView& out);
std::string append_relu_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out);

std::string append_sigmoid_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const TensorView& x, const TensorView& out);
std::string append_sigmoid_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& x, const TensorView& out);

std::string append_tanh_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, const TensorView& out);
std::string append_tanh_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out);

std::string append_exp_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out);
std::string append_exp_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& x, const TensorView& out);

std::string append_log_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out);
std::string append_log_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& x, const TensorView& out);

std::string append_sqrt_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, const TensorView& out);
std::string append_sqrt_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out);

std::string append_rsqrt_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& x, const TensorView& out);
std::string append_rsqrt_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, const TensorView& out);

std::string append_abs_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out);
std::string append_abs_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& x, const TensorView& out);

std::string append_neg_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out);
std::string append_neg_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& x, const TensorView& out);

std::string append_clamp_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& x, float lo, float hi,
                                 const TensorView& out);
std::string append_clamp_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, float lo, float hi,
                                const TensorView& out);

std::string append_scale_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& x, float alpha, float beta,
                                 const TensorView& out);

std::string append_sub_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& a, const TensorView& b,
                               const TensorView& out);
std::string append_sub_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& a, const TensorView& b,
                              const TensorView& out);

std::string append_div_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& a, const TensorView& b,
                               const TensorView& out);
std::string append_div_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& a, const TensorView& b,
                              const TensorView& out);

std::string append_max_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& a, const TensorView& b,
                               const TensorView& out);
std::string append_max_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& a, const TensorView& b,
                              const TensorView& out);

std::string append_min_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& a, const TensorView& b,
                               const TensorView& out);
std::string append_min_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& a, const TensorView& b,
                              const TensorView& out);

} // namespace l0

#ifndef AUREX_DISABLE_LEGACY_DETAIL_L0_ALIASES
namespace detail {
using ::aurex::l0::append_gelu_bf16_l0;
using ::aurex::l0::append_gelu_erf_bf16_l0;
using ::aurex::l0::append_gelu_erf_f32_l0;
using ::aurex::l0::append_relu_bf16_l0;
using ::aurex::l0::append_relu_f32_l0;
using ::aurex::l0::append_sigmoid_bf16_l0;
using ::aurex::l0::append_sigmoid_f32_l0;
using ::aurex::l0::append_tanh_bf16_l0;
using ::aurex::l0::append_tanh_f32_l0;
using ::aurex::l0::append_exp_bf16_l0;
using ::aurex::l0::append_exp_f32_l0;
using ::aurex::l0::append_log_bf16_l0;
using ::aurex::l0::append_log_f32_l0;
using ::aurex::l0::append_sqrt_bf16_l0;
using ::aurex::l0::append_sqrt_f32_l0;
using ::aurex::l0::append_rsqrt_bf16_l0;
using ::aurex::l0::append_rsqrt_f32_l0;
using ::aurex::l0::append_abs_bf16_l0;
using ::aurex::l0::append_abs_f32_l0;
using ::aurex::l0::append_neg_bf16_l0;
using ::aurex::l0::append_neg_f32_l0;
using ::aurex::l0::append_clamp_bf16_l0;
using ::aurex::l0::append_clamp_f32_l0;
using ::aurex::l0::append_scale_bf16_l0;
using ::aurex::l0::append_sub_bf16_l0;
using ::aurex::l0::append_sub_f32_l0;
using ::aurex::l0::append_div_bf16_l0;
using ::aurex::l0::append_div_f32_l0;
using ::aurex::l0::append_max_bf16_l0;
using ::aurex::l0::append_max_f32_l0;
using ::aurex::l0::append_min_bf16_l0;
using ::aurex::l0::append_min_f32_l0;
} // namespace detail
#endif
} // namespace aurex
