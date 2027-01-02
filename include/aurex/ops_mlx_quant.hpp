#pragma once

#include "aurex/context.hpp"
#include "aurex/types.hpp"

#include <level_zero/ze_api.h>

#include <cstdint>
#include <string>
#include <vector>

namespace aurex {

// --- MLX Affine 2/3/4/5/6/8-bit Weight-Only Quantization Operators ---
//
// Exact semantics matching MLX affine quantization & InferRef (mlx-affine-uint{2,3,4,5,6,8}/v1):
//   - W_packed: [N, K * bits / 32] as DType::U32 (native safetensors layout) or
//               [N, K * bits / 8] as DType::U8.
//               Codes are unsigned LSB-first inside the contiguous little-endian bit stream:
//                 bits in {2, 4, 8} -> 32/bits independent slots per uint32 word.
//                 bits in {3, 5, 6} -> contiguous little-endian LSB-first bit stream across words
//                   (3 bytes -> eight 3-bit codes, 5 bytes -> eight 5-bit codes,
//                    3 bytes -> four 6-bit codes).
//   - scales, biases: [N, K / group_size], both DType::BF16, both DType::F32, or
//     (for bits == 8 in dequant/gemv/gemm) both DType::F16.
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
// rows in {1..4, 7, 8} with group_size == 64 or (bits == 4 && group_size == 256),
// K % 256 == 0, and XMX dpas<8,8> single-pass small-M path for rows in {5, 6, 9..16}
// with group_size == 64, K % 64 == 0 or bits == 4 && group_size == 256, K % 256 == 0).
void gemv_mlx_affine_bf16(Context& ctx,
                          const TensorView& W_packed,
                          const TensorView& scales,
                          const TensorView& biases,
                          const TensorView& x,
                          const TensorView& y,
                          int bits, int group_size = 64);

// Fused MLX affine Gate+Up GEMV + SwiGLU (rows in {1..16}):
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
// for group_size == 64 (K % 64 == 0) and native bits == 4, group_size == 256 (K % 256 == 0
// on 128x128 and small-M paths); dispatches GEMV for M <= 4 and dedicated small-M
// direct-register XMX dpas<8,8> for 5 <= M <= 16.
void gemm_mlx_affine_bf16(Context& ctx,
                          const TensorView& A,
                          const TensorView& W_packed,
                          const TensorView& scales,
                          const TensorView& biases,
                          const TensorView& C,
                          int bits, int group_size = 64);

// Fused weight-only MLX affine Gate+Up GEMM + SwiGLU:
//   W_packed: [2*ff_dim, K_packed], scales/biases: [2*ff_dim, K/group_size]
//   A: [M, K] BF16, C: [M, ff_dim] BF16
// Uses single-pass XMX dpas<8,8> / dpasw<8,8> for 5 <= M <= 16 and generic SG16 fallback for M > 16.
void gemm_mlx_affine_gate_up_swiglu_bf16(Context& ctx,
                                         const TensorView& A,
                                         const TensorView& W_packed,
                                         const TensorView& scales,
                                         const TensorView& biases,
                                         const TensorView& C,
                                         int bits, int group_size = 64);

// =========================================================================
// MLX 4-bit (group_size=64, BF16 scales/biases) Hyper-Connection & MoE Ops
// =========================================================================

// Compact 48-byte device slot descriptor for a single MLX 4-bit MoE expert
// (concatenated [gate; up] rows and down projection).
struct MoeMlx4SlotDesc {
    const uint32_t* gate_up_weight = nullptr; // [2*I, H/8] u32 (LSB-first 4-bit)
    const bf16*     gate_up_scales = nullptr; // [2*I, H/64] bf16
    const bf16*     gate_up_biases = nullptr; // [2*I, H/64] bf16
    const uint32_t* down_weight    = nullptr; // [H, I/8] u32
    const bf16*     down_scales    = nullptr; // [H, I/64] bf16
    const bf16*     down_biases    = nullptr; // [H, I/64] bf16
};
static_assert(std::is_standard_layout_v<MoeMlx4SlotDesc>, "MoeMlx4SlotDesc must remain standard layout");
static_assert(std::is_trivially_copyable_v<MoeMlx4SlotDesc>, "MoeMlx4SlotDesc must remain trivially copyable");
static_assert(sizeof(MoeMlx4SlotDesc) == 48 && alignof(MoeMlx4SlotDesc) == 8, "MoeMlx4SlotDesc must be 48 bytes");
static_assert(offsetof(MoeMlx4SlotDesc, gate_up_weight) == 0, "MoeMlx4SlotDesc::gate_up_weight offset mismatch");
static_assert(offsetof(MoeMlx4SlotDesc, gate_up_scales) == 8, "MoeMlx4SlotDesc::gate_up_scales offset mismatch");
static_assert(offsetof(MoeMlx4SlotDesc, gate_up_biases) == 16, "MoeMlx4SlotDesc::gate_up_biases offset mismatch");
static_assert(offsetof(MoeMlx4SlotDesc, down_weight) == 24, "MoeMlx4SlotDesc::down_weight offset mismatch");
static_assert(offsetof(MoeMlx4SlotDesc, down_scales) == 32, "MoeMlx4SlotDesc::down_scales offset mismatch");
static_assert(offsetof(MoeMlx4SlotDesc, down_biases) == 40, "MoeMlx4SlotDesc::down_biases offset mismatch");

// Native compressed-tensors AWQ W4A16 (symmetric INT4 group_size=128) slot.
// Packed nibbles are the raw offset-binary codes (stored = signed + 8, LSB-first).
// Dequantization is (stored - 8) * scale, with one BF16 scale per 128 inputs.
struct MoeAwqG128SlotDesc {
    const uint32_t* gate_up_weight = nullptr; // [2*I, H/8] u32 (offset-binary 4-bit)
    const bf16*     gate_up_scales = nullptr; // [2*I, H/128] bf16
    const uint32_t* down_weight    = nullptr; // [H, I/8] u32
    const bf16*     down_scales    = nullptr; // [H, I/128] bf16
};
static_assert(std::is_standard_layout_v<MoeAwqG128SlotDesc>, "MoeAwqG128SlotDesc must remain standard layout");
static_assert(std::is_trivially_copyable_v<MoeAwqG128SlotDesc>, "MoeAwqG128SlotDesc must remain trivially copyable");
static_assert(sizeof(MoeAwqG128SlotDesc) == 32 && alignof(MoeAwqG128SlotDesc) == 8, "MoeAwqG128SlotDesc must be 32 bytes");

// MLX 4-bit Hyper-Connection down projection + optional BF16 block_inject projection:
//   w_down_packed : [lowrank, (groups*group_dim)/2] bytes (U32 LSB-first 4-bit)
//   s_down, b_down: [lowrank, (groups*group_dim)/64] bf16
//   w_inject      : optional [groups, groups*group_dim] bf16
// Supports rows = 1..4 with weight reuse.
void hc_decode_down_inject_mlx4_bf16(
    Context& ctx,
    const bf16* N,
    const void* w_down_packed,
    const bf16* s_down,
    const bf16* b_down,
    const bf16* w_inject,
    bf16* act,
    float* inj,
    int lowrank,
    int group_dim,
    int groups,
    int rows = 1);

// MLX 4-bit Hyper-Connection up projection + sigmoid gate + stream mix reduction:
//   w_up_packed : [groups*group_dim, lowrank/2] bytes (U32 LSB-first 4-bit)
//   s_up, b_up  : [groups*group_dim, lowrank/64] bf16
// Supports rows = 1..4, lowrank in {256, 320}, groups == 4.
sycl::event hc_decode_up_mix_mlx4_bf16(
    Context& ctx,
    const bf16* act,
    const void* w_up_packed,
    const bf16* s_up,
    const bf16* b_up,
    const bf16* N,
    bf16* x,
    int lowrank,
    int group_dim,
    int groups,
    int rows = 1);

// Grouped MLX 4-bit MoE Gate+Up+SwiGLU for active experts (explicit slots).
sycl::event moe_mlx4_gate_up_swiglu_bf16(
    Context& ctx,
    const MoeMlx4SlotDesc* slots,
    const int* selected,
    const int* token_ids,
    const bf16* x,
    bf16* h,
    int num_experts,
    int hidden,
    int intermediate,
    const sycl::event* dep_event = nullptr,
    int slot_capacity = 0,
    int max_tokens = 0);

// Grouped MLX 4-bit MoE Down projection to F32 rank accumulator (explicit slots).
sycl::event moe_mlx4_down_to_rank_f32(
    Context& ctx,
    const MoeMlx4SlotDesc* slots,
    const int* selected,
    const int* ranks,
    const int* token_ids,
    const bf16* h,
    float* down_acc,
    int num_experts,
    int top_k,
    int intermediate,
    int hidden,
    const sycl::event* dep_event = nullptr,
    int slot_capacity = 0,
    int max_tokens = 0);

// Native compressed-tensors AWQ g128 (offset-binary INT4, BF16 g128 scales) MoE ops.
sycl::event moe_awq_gate_up_swiglu_bf16(
    Context& ctx,
    const MoeAwqG128SlotDesc* slots,
    const int* selected,
    const int* token_ids,
    const bf16* x,
    bf16* h,
    int num_experts,
    int hidden,
    int intermediate,
    const sycl::event* dep_event = nullptr,
    int slot_capacity = 0,
    int max_tokens = 0);

sycl::event moe_awq_down_to_rank_f32(
    Context& ctx,
    const MoeAwqG128SlotDesc* slots,
    const int* selected,
    const int* ranks,
    const int* token_ids,
    const bf16* h,
    float* down_acc,
    int num_experts,
    int top_k,
    int intermediate,
    int hidden,
    const sycl::event* dep_event = nullptr,
    int slot_capacity = 0,
    int max_tokens = 0);

sycl::event moe_awq_gate_up_swiglu_routed_bf16(
    Context& ctx,
    const MoeAwqG128SlotDesc* resident_slots,
    const int* layer_slot_map,
    const int* router_ids,
    const bf16* x,
    bf16* h,
    int num_tokens,
    int top_k,
    int hidden,
    int intermediate,
    int total_experts = 0,
    int slot_capacity = 0);

sycl::event moe_awq_down_to_rank_routed_f32(
    Context& ctx,
    const MoeAwqG128SlotDesc* resident_slots,
    const int* layer_slot_map,
    const int* router_ids,
    const bf16* h,
    float* down_acc,
    int num_tokens,
    int top_k,
    int intermediate,
    int hidden,
    int total_experts = 0,
    int slot_capacity = 0);

sycl::event grouped_swiglu_gemm_awq_g128_bf16(
    Context& ctx,
    const bf16* A,
    const MoeAwqG128SlotDesc* slots,
    const int32_t* offsets,
    bf16* Out,
    int num_experts,
    int total_tokens,
    int I,
    int K,
    const sycl::event* dep_event = nullptr);

sycl::event grouped_gemm_awq_g128_down_f32(
    Context& ctx,
    const bf16* A,
    const MoeAwqG128SlotDesc* slots,
    const int32_t* offsets,
    float* Out,
    int num_experts,
    int total_tokens,
    int N,
    int K,
    const sycl::event* dep_event = nullptr);

// Device-routed MLX 4-bit MoE decode (reads router_ids & layer_slot_map directly,
// skipping non-resident cold experts with zero host round-trip).
sycl::event moe_mlx4_gate_up_swiglu_routed_bf16(
    Context& ctx,
    const MoeMlx4SlotDesc* resident_slots,
    const int* layer_slot_map,
    const int* router_ids,
    const bf16* x,
    bf16* h,
    int num_tokens,
    int top_k,
    int hidden,
    int intermediate,
    int total_experts = 0,
    int slot_capacity = 0);

sycl::event moe_mlx4_down_to_rank_routed_f32(
    Context& ctx,
    const MoeMlx4SlotDesc* resident_slots,
    const int* layer_slot_map,
    const int* router_ids,
    const bf16* h,
    float* down_acc,
    int num_tokens,
    int top_k,
    int intermediate,
    int hidden,
    int total_experts = 0,
    int slot_capacity = 0);

// Online-dequant MLX 4-bit (group_size=64, BF16 scales/biases) Grouped SwiGLU GEMM:
//   For each expert e in [0, num_experts), rows [offsets[e], offsets[e+1]):
//     Out[row, i] = bf16(silu(dot(A[row], gate_w[e, i])) * dot(A[row], up_w[e, i]))
//   Reads directly from device array of MoeMlx4SlotDesc (zero BF16 weight dequant buffer).
//   Requires I % 64 == 0, K % 64 == 0.
sycl::event grouped_swiglu_gemm_mlx4_bf16(
    Context& ctx,
    const bf16* A,
    const MoeMlx4SlotDesc* slots,
    const int32_t* offsets,
    bf16* Out,
    int num_experts,
    int total_tokens,
    int I,
    int K,
    const sycl::event* dep_event = nullptr);

// Online-dequant MLX 4-bit (group_size=64, BF16 scales/biases) Grouped Down GEMM (BF16 x MLX4 -> F32):
//   For each expert e in [0, num_experts), rows [offsets[e], offsets[e+1]):
//     Out[row, n] = dot(A[row], down_w[e, n])   (FP32 output)
//   Reads directly from device array of MoeMlx4SlotDesc (zero BF16 weight dequant buffer).
//   Requires N % 128 == 0, K % 64 == 0.
sycl::event grouped_gemm_mlx4_down_f32(
    Context& ctx,
    const bf16* A,
    const MoeMlx4SlotDesc* slots,
    const int32_t* offsets,
    float* Out,
    int num_experts,
    int total_tokens,
    int N,
    int K,
    const sycl::event* dep_event = nullptr);

namespace l0 {

std::string append_embedding_lookup_mlx_affine_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales, const TensorView& biases,
    const TensorView& token_ids, const TensorView& out,
    int bits, int group_size = 64);

std::string append_gemv_mlx_affine_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales, const TensorView& biases,
    const TensorView& x, const TensorView& y,
    int bits, int group_size = 64);

std::string append_gemv_mlx_affine_gate_up_swiglu_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales, const TensorView& biases,
    const TensorView& x, const TensorView& y,
    int bits, int group_size = 64);

std::string append_gemm_mlx_affine_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& A, const TensorView& W_packed,
    const TensorView& scales, const TensorView& biases,
    const TensorView& C, int bits, int group_size = 64);

std::string append_gemm_mlx_affine_gate_up_swiglu_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& A, const TensorView& W_packed,
    const TensorView& scales, const TensorView& biases,
    const TensorView& C, int bits, int group_size = 64);

std::string append_hc_decode_down_inject_mlx4_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* N, const void* w_down_packed, const bf16* s_down, const bf16* b_down,
    const bf16* w_inject, bf16* act, float* inj,
    int lowrank, int group_dim, int groups, int rows = 1);

std::string append_hc_decode_up_mix_mlx4_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* act, const void* w_up_packed, const bf16* s_up, const bf16* b_up,
    const bf16* N, bf16* x,
    int lowrank, int group_dim, int groups, int rows = 1);

std::string append_moe_mlx4_gate_up_swiglu_routed_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeMlx4SlotDesc* resident_slots, const int* layer_slot_map,
    const int* router_ids, const bf16* x, bf16* h,
    int num_tokens, int top_k, int hidden, int intermediate,
    int total_experts = 0, int slot_capacity = 0);

std::string append_moe_mlx4_down_to_rank_routed_f32_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeMlx4SlotDesc* resident_slots, const int* layer_slot_map,
    const int* router_ids, const bf16* h, float* down_acc,
    int num_tokens, int top_k, int intermediate, int hidden,
    int total_experts = 0, int slot_capacity = 0);

std::string append_moe_awq_gate_up_swiglu_routed_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeAwqG128SlotDesc* resident_slots, const int* layer_slot_map,
    const int* router_ids, const bf16* x, bf16* h,
    int num_tokens, int top_k, int hidden, int intermediate,
    int total_experts = 0, int slot_capacity = 0);

std::string append_moe_awq_down_to_rank_routed_f32_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeAwqG128SlotDesc* resident_slots, const int* layer_slot_map,
    const int* router_ids, const bf16* h, float* down_acc,
    int num_tokens, int top_k, int intermediate, int hidden,
    int total_experts = 0, int slot_capacity = 0);

} // namespace l0

#ifndef AUREX_DISABLE_LEGACY_DETAIL_L0_ALIASES
namespace detail {
using ::aurex::l0::append_embedding_lookup_mlx_affine_bf16_l0;
using ::aurex::l0::append_gemv_mlx_affine_bf16_l0;
using ::aurex::l0::append_gemv_mlx_affine_gate_up_swiglu_bf16_l0;
using ::aurex::l0::append_gemm_mlx_affine_bf16_l0;
using ::aurex::l0::append_gemm_mlx_affine_gate_up_swiglu_bf16_l0;
using ::aurex::l0::append_hc_decode_down_inject_mlx4_bf16_l0;
using ::aurex::l0::append_hc_decode_up_mix_mlx4_bf16_l0;
using ::aurex::l0::append_moe_mlx4_gate_up_swiglu_routed_bf16_l0;
using ::aurex::l0::append_moe_mlx4_down_to_rank_routed_f32_l0;
using ::aurex::l0::append_moe_awq_gate_up_swiglu_routed_bf16_l0;
using ::aurex::l0::append_moe_awq_down_to_rank_routed_f32_l0;
} // namespace detail
#endif

} // namespace aurex
