#pragma once

#include "aurex/context.hpp"
#include "aurex/types.hpp"

#include <cstdint>
#include <vector>

namespace aurex {

// --- OCP MXFP4 (mlx-mxfp4/v1) Weight-Only Quantization Operators ---
//
// Exact semantics matching OCP Microscaling FP4 (E2M1) & InferRef (mlx-mxfp4/v1):
//   - W_packed: [N, K / 8] as DType::U32 or [N, K / 2] as DType::U8.
//               LSB-first 4-bit codes (low nibble = even col 2j, high nibble = odd col 2j+1).
//   - scales  : [N, K / 32] as DType::U8 (OCP E8M0 exponent, fixed group_size == 32).
//               0xFF is invalid NaN and fails closed in host helpers.
//               e == 0 -> exact FP32 subnormal 2^-127 (0x00400000u).
//               1..254 -> exact FP32 power-of-two (uint32_t(e) << 23).
//   - FP4 E2M1 LUT: {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}.
//   - Dequantization: float32(w) = FP4_E2M1_TABLE[code] * e8m0_to_f32(scale_byte).
//   - Accumulation: FP32 accumulation, single round-to-nearest-even when writing BF16.
//   - clamped_relu2: bf16 c = bf16(clamp_scale * tanh(acc / clamp_scale));
//                    float r = max(float(c), 0.0f); bf16 out = bf16(r * r).

// Host helper to quantize row-major f32 W[N, K] into OCP MXFP4 U32 packed words +
// U8 E8M0 scales (group_size == 32, K % 32 == 0).
void quantize_mxfp4_host(const float* w_nk, int N, int K,
                         std::vector<uint32_t>& packed_out,
                         std::vector<uint8_t>& scales_out);

// Dequantize MXFP4 weights to BF16 or F32:
//   transpose_out == false: out is [N, K]
//   transpose_out == true : out is [K, N]
void dequant_mxfp4_bf16(Context& ctx,
                        const TensorView& W_packed,
                        const TensorView& scales,
                        const TensorView& out,
                        bool transpose_out = false);

// Weight-only MXFP4 GEMV:
//   Y[rows, N] = X[rows, K] @ dequant(W_packed, scales)^T
// Supports 1D x[K]/y[N] (rows=1) or 2D X[rows, K]/Y[rows, N].
// ESIMD weight-reuse fast path for rows in 1..4, K % 256 == 0 (generic fallback otherwise).
// Supports y.dtype in {DType::BF16, DType::F32}.
void gemv_mxfp4_bf16(Context& ctx,
                     const TensorView& W_packed,
                     const TensorView& scales,
                     const TensorView& x,
                     const TensorView& y);

// Weight-only MXFP4 GEMM:
//   C[M, N] = A[M, K] @ dequant(W_packed, scales)^T
// Dispatches to gemv_mxfp4_bf16 for M <= 4.
// For M > 4 uses ESIMD XMX dpasw<8,8> on-the-fly dequantization in SLM staging (BK=64)
// when K % 64 == 0, with generic fallback for K % 32 == 0.
// Supports C.dtype in {DType::BF16, DType::F32}.
void gemm_mxfp4_bf16(Context& ctx,
                     const TensorView& A,
                     const TensorView& W_packed,
                     const TensorView& scales,
                     const TensorView& C);

// Compact 32-byte device slot descriptor for a single MXFP4 MoE expert (no gate_proj).
struct MoeMxfp4SlotDesc {
    const uint32_t* w1_weight = nullptr; // [Eh, L/8] u32 (LSB-first FP4 E2M1)
    const uint8_t*  w1_scales = nullptr; // [Eh, L/32] u8 (OCP E8M0)
    const uint32_t* w2_weight = nullptr; // [L, Eh/8] u32 (LSB-first FP4 E2M1)
    const uint8_t*  w2_scales = nullptr; // [L, Eh/32] u8 (OCP E8M0)
};
static_assert(std::is_standard_layout_v<MoeMxfp4SlotDesc>, "MoeMxfp4SlotDesc must remain standard layout");
static_assert(std::is_trivially_copyable_v<MoeMxfp4SlotDesc>, "MoeMxfp4SlotDesc must remain trivially copyable");
static_assert(sizeof(MoeMxfp4SlotDesc) == 32 && alignof(MoeMxfp4SlotDesc) == 8, "MoeMxfp4SlotDesc must be 32 bytes");
static_assert(offsetof(MoeMxfp4SlotDesc, w1_weight) == 0, "MoeMxfp4SlotDesc::w1_weight offset mismatch");
static_assert(offsetof(MoeMxfp4SlotDesc, w1_scales) == 8, "MoeMxfp4SlotDesc::w1_scales offset mismatch");
static_assert(offsetof(MoeMxfp4SlotDesc, w2_weight) == 16, "MoeMxfp4SlotDesc::w2_weight offset mismatch");
static_assert(offsetof(MoeMxfp4SlotDesc, w2_scales) == 24, "MoeMxfp4SlotDesc::w2_scales offset mismatch");

// Dispatched MXFP4 MoE W1 + clamped_relu2 for active experts (explicit slot indices).
// For d in [0, num_dispatches):
//   slot = selected_slots[d], tok = token_ids[d]
//   h[d, e] = clamped_relu2(dot(x[tok, :], dequant(slots[slot].w1[e, :])), clamp_scale)
// Requires L % 64 == 0, Eh % 64 == 0.
sycl::event moe_mxfp4_w1_clamped_relu2_bf16(
    Context& ctx,
    const MoeMxfp4SlotDesc* slots,
    const int* selected_slots,
    const int* token_ids,
    const bf16* x,
    bf16* h,
    int num_dispatches,
    int L,
    int Eh,
    float clamp_scale = 16.0f,
    const sycl::event* dep_event = nullptr);

// Dispatched MXFP4 MoE W2 projection to FP32 rank accumulator (explicit slot indices).
// For d in [0, num_dispatches):
//   slot = selected_slots[d], tok = token_ids[d], r = ranks[d]
//   out_acc[(tok * top_k + r) * L + l] = dot(h[d, :], dequant(slots[slot].w2[l, :]))
// Requires Eh % 64 == 0, L % 64 == 0.
sycl::event moe_mxfp4_w2_to_rank_f32(
    Context& ctx,
    const MoeMxfp4SlotDesc* slots,
    const int* selected_slots,
    const int* ranks,
    const int* token_ids,
    const bf16* h,
    float* out_acc,
    int num_dispatches,
    int top_k,
    int Eh,
    int L,
    const sycl::event* dep_event = nullptr);

// Online-dequant MXFP4 Grouped W1 + clamped_relu2 GEMM:
//   For each expert e in [0, num_experts), rows [offsets[e], offsets[e+1]):
//     Out[row, i] = clamped_relu2(dot(A[row, :], dequant(slots[e].w1[i, :])), clamp_scale)
// Requires Eh % 64 == 0, L % 64 == 0.
sycl::event grouped_mxfp4_w1_clamped_relu2_bf16(
    Context& ctx,
    const bf16* A,
    const MoeMxfp4SlotDesc* slots,
    const int32_t* offsets,
    bf16* Out,
    int num_experts,
    int total_rows,
    int Eh,
    int L,
    float clamp_scale = 16.0f,
    const sycl::event* dep_event = nullptr);

// Online-dequant MXFP4 Grouped W2 GEMM (BF16 x MXFP4 -> F32):
//   For each expert e in [0, num_experts), rows [offsets[e], offsets[e+1]):
//     Out[row, l] = dot(A[row, :], dequant(slots[e].w2[l, :]))
// Requires L % 64 == 0, Eh % 64 == 0.
sycl::event grouped_mxfp4_w2_f32(
    Context& ctx,
    const bf16* A,
    const MoeMxfp4SlotDesc* slots,
    const int32_t* offsets,
    float* Out,
    int num_experts,
    int total_rows,
    int L,
    int Eh,
    const sycl::event* dep_event = nullptr);

// Zero-transpose column-major OCP MXFP4 Grouped W2 GEMM (BF16 x MXFP4_col -> F32):
//   slots[e].w2_weight is column-major [Eh, L/8] u32 (i.e. [K, N/2] bytes, LSB-first:
//     low nibble = col 2j, high nibble = col 2j+1).
//   slots[e].w2_scales is column-major [Eh/32, L] u8 (i.e. [K/32, N] E8M0 scales).
//   For each expert e in [0, num_experts), rows [offsets[e], offsets[e+1]):
//     Out[row, l] = dot(A[row, :], dequant(slots[e].w2_col[:, l]))
// Requires L % 64 == 0, Eh % 64 == 0.
sycl::event grouped_mxfp4_w2_col_f32(
    Context& ctx,
    const bf16* A,
    const MoeMxfp4SlotDesc* slots,
    const int32_t* offsets,
    float* Out,
    int num_experts,
    int total_rows,
    int L,
    int Eh,
    const sycl::event* dep_event = nullptr);

// Device-routed MXFP4 MoE W1 + clamped_relu2 (avoids host D2H/H2D round-trip).
// For d in [0, num_tokens * top_k):
//   exp_id = router_ids[d]; slot = (exp_id >= 0) ? layer_slot_map[exp_id] : -1;
//   If slot < 0, skips row d (leaving h[d, :] untouched).
//   Otherwise h[d, e] = clamped_relu2(dot(x[d / top_k, :], dequant(resident_slots[slot].w1[e, :])), clamp_scale).
// Requires L % 64 == 0, Eh % 64 == 0.
sycl::event moe_mxfp4_w1_clamped_relu2_routed_bf16(
    Context& ctx,
    const MoeMxfp4SlotDesc* resident_slots,
    const int* layer_slot_map,
    const int* router_ids,
    const bf16* x,
    bf16* h,
    int num_tokens,
    int top_k,
    int L,
    int Eh,
    float clamp_scale = 16.0f,
    const sycl::event* dep_event = nullptr);

// Device-routed MXFP4 MoE W2 projection to FP32 rank accumulator (avoids host round-trip).
// For d in [0, num_tokens * top_k):
//   exp_id = router_ids[d]; slot = (exp_id >= 0) ? layer_slot_map[exp_id] : -1;
//   If slot < 0, skips row d (leaving out_acc[d, :] untouched for CPU/cold-stage merge).
//   Otherwise out_acc[d * L + l] = dot(h[d, :], dequant(resident_slots[slot].w2[l, :])).
// Requires Eh % 64 == 0, L % 64 == 0.
sycl::event moe_mxfp4_w2_to_rank_routed_f32(
    Context& ctx,
    const MoeMxfp4SlotDesc* resident_slots,
    const int* layer_slot_map,
    const int* router_ids,
    const bf16* h,
    float* out_acc,
    int num_tokens,
    int top_k,
    int Eh,
    int L,
    const sycl::event* dep_event = nullptr);

namespace l0 {

// Native Level Zero Regular Command List kernel appenders (strict numKernelArgs ABI).
std::string append_gemv_mxfp4_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales,
    const TensorView& x, const TensorView& y);

std::string append_gemm_mxfp4_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& A, const TensorView& W_packed,
    const TensorView& scales, const TensorView& C);

std::string append_moe_mxfp4_w1_clamped_relu2_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeMxfp4SlotDesc* slots, const int* selected_slots, const int* token_ids,
    const bf16* x, bf16* h,
    int num_dispatches, int L, int Eh, float clamp_scale = 16.0f);

std::string append_moe_mxfp4_w2_to_rank_f32_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeMxfp4SlotDesc* slots, const int* selected_slots,
    const int* ranks, const int* token_ids,
    const bf16* h, float* out_acc,
    int num_dispatches, int top_k, int Eh, int L);

std::string append_moe_mxfp4_w1_clamped_relu2_routed_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeMxfp4SlotDesc* resident_slots, const int* layer_slot_map,
    const int* router_ids, const bf16* x, bf16* h,
    int num_tokens, int top_k, int L, int Eh, float clamp_scale = 16.0f);

std::string append_moe_mxfp4_w2_to_rank_routed_f32_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeMxfp4SlotDesc* resident_slots, const int* layer_slot_map,
    const int* router_ids, const bf16* h, float* out_acc,
    int num_tokens, int top_k, int Eh, int L);

} // namespace l0

#ifndef AUREX_DISABLE_LEGACY_DETAIL_L0_ALIASES
namespace detail {
using ::aurex::l0::append_gemv_mxfp4_bf16_l0;
using ::aurex::l0::append_gemm_mxfp4_bf16_l0;
using ::aurex::l0::append_moe_mxfp4_w1_clamped_relu2_bf16_l0;
using ::aurex::l0::append_moe_mxfp4_w2_to_rank_f32_l0;
using ::aurex::l0::append_moe_mxfp4_w1_clamped_relu2_routed_bf16_l0;
using ::aurex::l0::append_moe_mxfp4_w2_to_rank_routed_f32_l0;
} // namespace detail
#endif

} // namespace aurex
