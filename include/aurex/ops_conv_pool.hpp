#pragma once

#include "aurex/context.hpp"
#include "aurex/types.hpp"

#include <level_zero/ze_api.h>

#include <cstdint>
#include <string>

namespace aurex {

// =========================================================================
// Parameter Descriptors (aligned with oneDNN 3.13.2 + PyTorch + Aila)
// =========================================================================

struct Conv2dParams {
    int stride_h = 1;
    int stride_w = 1;
    int pad_h = 0;
    int pad_w = 0;
    int dilation_h = 1;
    int dilation_w = 1;
    int groups = 1;
    ActKind act = ActKind::None;
};

struct Conv1dParams {
    int stride = 1;
    int pad_left = 0;
    int pad_right = 0;
    int dilation = 1;
    int groups = 1;
    ActKind act = ActKind::None;
};

struct ConvTranspose1dParams {
    int stride = 1;
    int pad = 0;
    int output_pad = 0;
    int dilation = 1;
    int groups = 1;
    ActKind act = ActKind::None;
};

struct ConvTranspose2dParams {
    int stride_h = 1;
    int stride_w = 1;
    int pad_h = 0;
    int pad_w = 0;
    int output_pad_h = 0;
    int output_pad_w = 0;
    int dilation_h = 1;
    int dilation_w = 1;
    int groups = 1;
    ActKind act = ActKind::None;
};

struct Pool2dParams {
    PoolKind kind = PoolKind::Max;
    int kh = 2;
    int kw = 2;
    int stride_h = 2;
    int stride_w = 2;
    int pad_h = 0;
    int pad_w = 0;
};

// =========================================================================
// Output Shape Helpers
// =========================================================================

inline constexpr int conv_out_dim(int in_size, int kernel, int stride,
                                  int pad_l, int pad_r, int dilation = 1) noexcept {
    return (in_size + pad_l + pad_r - dilation * (kernel - 1) - 1) / stride + 1;
}

inline constexpr int conv_transpose_out_dim(int in_size, int kernel, int stride,
                                            int pad, int output_pad = 0,
                                            int dilation = 1) noexcept {
    return (in_size - 1) * stride - 2 * pad + dilation * (kernel - 1) + output_pad + 1;
}

inline constexpr int pool_out_dim(int in_size, int kernel, int stride, int pad) noexcept {
    return (in_size + 2 * pad - kernel) / stride + 1;
}

// =========================================================================
// Eager APIs (namespace aurex)
// =========================================================================

// --- 1. Conv2D (NCHW input, OIHW weight, optional [C_out] bias, NCHW output) ---
// Multi-path dispatch:
//   - Path A: BF16 Implicit-GEMM XMX dpasw<8,8> ESIMD (groups==1, C_out>=16, C_in*KH*KW>=16)
//   - Path B: Depthwise Conv2D specialized SLM-tiled / spatial-parallel kernel
//   - Path C: General F32 / grouped / small-channel vectorized direct kernel
void conv2d_bf16(Context& ctx, const TensorView& input, const TensorView& weight,
                 const TensorView* bias, const TensorView& output,
                 const Conv2dParams& params = {});

void conv2d_f16(Context& ctx, const TensorView& input, const TensorView& weight,
                const TensorView* bias, const TensorView& output,
                const Conv2dParams& params = {});

void conv2d_f32(Context& ctx, const TensorView& input, const TensorView& weight,
                const TensorView* bias, const TensorView& output,
                const Conv2dParams& params = {});

// --- 2. Conv1D (NCW input, OIW weight, optional [C_out] bias, NCW output) ---
// Supports asymmetric pad_left/pad_right (Causal Conv1D), Depthwise 1D, and XMX Implicit-GEMM.
void conv1d_bf16(Context& ctx, const TensorView& input, const TensorView& weight,
                 const TensorView* bias, const TensorView& output,
                 const Conv1dParams& params = {});

void conv1d_f32(Context& ctx, const TensorView& input, const TensorView& weight,
                const TensorView* bias, const TensorView& output,
                const Conv1dParams& params = {});

// --- 3. ConvTranspose1D / ConvTranspose2D (IOHW / IOW weight, optional [C_out] bias) ---
void conv_transpose1d_bf16(Context& ctx, const TensorView& input, const TensorView& weight,
                           const TensorView* bias, const TensorView& output,
                           const ConvTranspose1dParams& params = {});

void conv_transpose1d_f32(Context& ctx, const TensorView& input, const TensorView& weight,
                          const TensorView* bias, const TensorView& output,
                          const ConvTranspose1dParams& params = {});

void conv_transpose2d_bf16(Context& ctx, const TensorView& input, const TensorView& weight,
                           const TensorView* bias, const TensorView& output,
                           const ConvTranspose2dParams& params = {});

void conv_transpose2d_f32(Context& ctx, const TensorView& input, const TensorView& weight,
                          const TensorView* bias, const TensorView& output,
                          const ConvTranspose2dParams& params = {});

// --- 4. Pooling 2D (NCHW -> NCHW; Max / AvgIncludePad / AvgExcludePad) ---
void pool2d_bf16(Context& ctx, const TensorView& input, const TensorView& output,
                 PoolKind kind, int kh, int kw, int stride_h, int stride_w,
                 int pad_h = 0, int pad_w = 0);

void pool2d_f16(Context& ctx, const TensorView& input, const TensorView& output,
                PoolKind kind, int kh, int kw, int stride_h, int stride_w,
                int pad_h = 0, int pad_w = 0);

void pool2d_f32(Context& ctx, const TensorView& input, const TensorView& output,
                PoolKind kind, int kh, int kw, int stride_h, int stride_w,
                int pad_h = 0, int pad_w = 0);

inline void pool2d_bf16(Context& ctx, const TensorView& input, const TensorView& output,
                        const Pool2dParams& p) {
    pool2d_bf16(ctx, input, output, p.kind, p.kh, p.kw, p.stride_h, p.stride_w, p.pad_h, p.pad_w);
}

inline void pool2d_f16(Context& ctx, const TensorView& input, const TensorView& output,
                       const Pool2dParams& p) {
    pool2d_f16(ctx, input, output, p.kind, p.kh, p.kw, p.stride_h, p.stride_w, p.pad_h, p.pad_w);
}

inline void pool2d_f32(Context& ctx, const TensorView& input, const TensorView& output,
                       const Pool2dParams& p) {
    pool2d_f32(ctx, input, output, p.kind, p.kh, p.kw, p.stride_h, p.stride_w, p.pad_h, p.pad_w);
}

// --- 5. Resampling / Interpolate 2D (NCHW -> NCHW; Nearest / Bilinear) ---
void resample2d_bf16(Context& ctx, const TensorView& input, const TensorView& output,
                     ResampleMode mode, bool align_corners = false);

void resample2d_f16(Context& ctx, const TensorView& input, const TensorView& output,
                    ResampleMode mode, bool align_corners = false);

void resample2d_f32(Context& ctx, const TensorView& input, const TensorView& output,
                    ResampleMode mode, bool align_corners = false);

// =========================================================================
// Native Level Zero Command List Recording APIs (namespace aurex::detail)
// =========================================================================

namespace l0 {

std::string append_conv2d_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& input, const TensorView& weight,
                                  const TensorView* bias, const TensorView& output,
                                  const Conv2dParams& params = {});

std::string append_conv2d_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& input, const TensorView& weight,
                                 const TensorView* bias, const TensorView& output,
                                 const Conv2dParams& params = {});

std::string append_conv2d_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& input, const TensorView& weight,
                                 const TensorView* bias, const TensorView& output,
                                 const Conv2dParams& params = {});

std::string append_conv1d_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& input, const TensorView& weight,
                                  const TensorView* bias, const TensorView& output,
                                  const Conv1dParams& params = {});

std::string append_conv1d_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& input, const TensorView& weight,
                                 const TensorView* bias, const TensorView& output,
                                 const Conv1dParams& params = {});

std::string append_conv_transpose1d_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                            const TensorView& input, const TensorView& weight,
                                            const TensorView* bias, const TensorView& output,
                                            const ConvTranspose1dParams& params = {});

std::string append_conv_transpose1d_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                           const TensorView& input, const TensorView& weight,
                                           const TensorView* bias, const TensorView& output,
                                           const ConvTranspose1dParams& params = {});

std::string append_conv_transpose2d_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                            const TensorView& input, const TensorView& weight,
                                            const TensorView* bias, const TensorView& output,
                                            const ConvTranspose2dParams& params = {});

std::string append_conv_transpose2d_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                           const TensorView& input, const TensorView& weight,
                                           const TensorView* bias, const TensorView& output,
                                           const ConvTranspose2dParams& params = {});

std::string append_pool2d_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& input, const TensorView& output,
                                  PoolKind kind, int kh, int kw, int stride_h, int stride_w,
                                  int pad_h = 0, int pad_w = 0);

std::string append_pool2d_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& input, const TensorView& output,
                                 PoolKind kind, int kh, int kw, int stride_h, int stride_w,
                                 int pad_h = 0, int pad_w = 0);

std::string append_pool2d_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& input, const TensorView& output,
                                 PoolKind kind, int kh, int kw, int stride_h, int stride_w,
                                 int pad_h = 0, int pad_w = 0);

std::string append_resample2d_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                      const TensorView& input, const TensorView& output,
                                      ResampleMode mode, bool align_corners = false);

std::string append_resample2d_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& input, const TensorView& output,
                                     ResampleMode mode, bool align_corners = false);

std::string append_resample2d_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& input, const TensorView& output,
                                     ResampleMode mode, bool align_corners = false);

} // namespace l0

#ifndef AUREX_DISABLE_LEGACY_DETAIL_L0_ALIASES
namespace detail {
using ::aurex::l0::append_conv2d_bf16_l0;
using ::aurex::l0::append_conv2d_f16_l0;
using ::aurex::l0::append_conv2d_f32_l0;
using ::aurex::l0::append_conv1d_bf16_l0;
using ::aurex::l0::append_conv1d_f32_l0;
using ::aurex::l0::append_conv_transpose1d_bf16_l0;
using ::aurex::l0::append_conv_transpose1d_f32_l0;
using ::aurex::l0::append_conv_transpose2d_bf16_l0;
using ::aurex::l0::append_conv_transpose2d_f32_l0;
using ::aurex::l0::append_pool2d_bf16_l0;
using ::aurex::l0::append_pool2d_f16_l0;
using ::aurex::l0::append_pool2d_f32_l0;
using ::aurex::l0::append_resample2d_bf16_l0;
using ::aurex::l0::append_resample2d_f16_l0;
using ::aurex::l0::append_resample2d_f32_l0;
} // namespace detail
#endif
} // namespace aurex
