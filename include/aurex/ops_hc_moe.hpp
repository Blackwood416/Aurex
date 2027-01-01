#pragma once

#include "aurex/context.hpp"
#include "aurex/types.hpp"

#include <level_zero/ze_api.h>

#include <cstdint>
#include <string>

namespace aurex {

// =========================================================================
// Hyper-Connection Decode, Nested256 NF4 Grouped MoE Decode & ESIMD GDN
// =========================================================================

// Binary-compatible nested block-256 NF4 scale descriptor (matches Aila ops::MoeNestedScaleDev).
struct MoeNestedScaleDesc {
    const uint8_t* codes = nullptr;
    const float* nested_absmax = nullptr;
    const float* nested_quant_map = nullptr;
    float offset = 0.0f;
    int blocksize = 256;
};
static_assert(std::is_standard_layout_v<MoeNestedScaleDesc>, "MoeNestedScaleDesc must remain standard layout");
static_assert(std::is_trivially_copyable_v<MoeNestedScaleDesc>, "MoeNestedScaleDesc must remain trivially copyable");
static_assert(sizeof(MoeNestedScaleDesc) == 32 && alignof(MoeNestedScaleDesc) == 8, "MoeNestedScaleDesc must be 32 bytes");
static_assert(offsetof(MoeNestedScaleDesc, codes) == 0, "MoeNestedScaleDesc::codes offset mismatch");
static_assert(offsetof(MoeNestedScaleDesc, nested_absmax) == 8, "MoeNestedScaleDesc::nested_absmax offset mismatch");
static_assert(offsetof(MoeNestedScaleDesc, nested_quant_map) == 16, "MoeNestedScaleDesc::nested_quant_map offset mismatch");
static_assert(offsetof(MoeNestedScaleDesc, offset) == 24, "MoeNestedScaleDesc::offset offset mismatch");
static_assert(offsetof(MoeNestedScaleDesc, blocksize) == 28, "MoeNestedScaleDesc::blocksize offset mismatch");

// Binary-compatible expert slot descriptor (matches Aila ops::MoeExpertSlotDev).
struct MoeNf4NestedSlotDesc {
    const uint8_t* gate_up_packed = nullptr;
    const float* gate_up_absmax = nullptr;
    const uint8_t* down_packed = nullptr;
    const float* down_absmax = nullptr;
    MoeNestedScaleDesc gate_up_nested{};
    MoeNestedScaleDesc down_nested{};
};
static_assert(std::is_standard_layout_v<MoeNf4NestedSlotDesc>, "MoeNf4NestedSlotDesc must remain standard layout");
static_assert(std::is_trivially_copyable_v<MoeNf4NestedSlotDesc>, "MoeNf4NestedSlotDesc must remain trivially copyable");
static_assert(sizeof(MoeNf4NestedSlotDesc) == 96 && alignof(MoeNf4NestedSlotDesc) == 8, "MoeNf4NestedSlotDesc must be 96 bytes");
static_assert(offsetof(MoeNf4NestedSlotDesc, gate_up_packed) == 0, "MoeNf4NestedSlotDesc::gate_up_packed offset mismatch");
static_assert(offsetof(MoeNf4NestedSlotDesc, gate_up_absmax) == 8, "MoeNf4NestedSlotDesc::gate_up_absmax offset mismatch");
static_assert(offsetof(MoeNf4NestedSlotDesc, down_packed) == 16, "MoeNf4NestedSlotDesc::down_packed offset mismatch");
static_assert(offsetof(MoeNf4NestedSlotDesc, down_absmax) == 24, "MoeNf4NestedSlotDesc::down_absmax offset mismatch");
static_assert(offsetof(MoeNf4NestedSlotDesc, gate_up_nested) == 32, "MoeNf4NestedSlotDesc::gate_up_nested offset mismatch");
static_assert(offsetof(MoeNf4NestedSlotDesc, down_nested) == 64, "MoeNf4NestedSlotDesc::down_nested offset mismatch");

// Multi-row BF16 argmax + top1/top2 margin + nonfinite flag (16 bytes per row).
struct alignas(16) ArgmaxMarginResult {
    int32_t index = 0;
    float top1 = 0.0f;
    float top2 = 0.0f;
    int32_t nonfinite = 0;
};
static_assert(std::is_standard_layout_v<ArgmaxMarginResult>, "ArgmaxMarginResult must remain standard layout");
static_assert(std::is_trivially_copyable_v<ArgmaxMarginResult>, "ArgmaxMarginResult must remain trivially copyable");
static_assert(sizeof(ArgmaxMarginResult) == 16 && alignof(ArgmaxMarginResult) == 16, "ArgmaxMarginResult must be 16 bytes");
static_assert(offsetof(ArgmaxMarginResult, index) == 0, "ArgmaxMarginResult::index offset mismatch");
static_assert(offsetof(ArgmaxMarginResult, top1) == 4, "ArgmaxMarginResult::top1 offset mismatch");
static_assert(offsetof(ArgmaxMarginResult, top2) == 8, "ArgmaxMarginResult::top2 offset mismatch");
static_assert(offsetof(ArgmaxMarginResult, nonfinite) == 12, "ArgmaxMarginResult::nonfinite offset mismatch");

// --- 1. Hyper-Connection Decode Ops (ESIMD) ---

// Fused optional residual inject-add (H += inj * y) + grouped RMSNorm -> out_N.
// H      : [rows, groups, group_dim] BF16 (updated in-place when y && inj are non-null)
// y      : optional [rows, group_dim] BF16
// inj    : optional [rows, groups] F32
// norm_w : optional [groups, group_dim] F32
// out_N  : [rows, groups, group_dim] BF16
void hc_inject_add_grouped_rms_norm_bf16(
    Context& ctx,
    bf16* H,
    const bf16* y,
    const float* inj,
    const float* norm_w,
    bf16* out_N,
    float eps,
    int rows,
    int groups,
    int group_dim,
    bool plus_one = true);

// Hyper-Connection stream mix reduction:
//   out[r, d] = bf16((1 / groups) * sum_g (m * N[r, g * group_dim + d]))
// where m = apply_sigmoid_to_mix ? float(bf16(sigmoid(mix))) : float(mix).
void hc_mix_reduce_bf16(
    Context& ctx,
    const bf16* N,
    const bf16* mix,
    bf16* out,
    int rows,
    int group_dim,
    int groups,
    bool apply_sigmoid_to_mix = false);

// Hyper-Connection residual injection add:
//   H[r, g * group_dim + d] = bf16(H[r, g * group_dim + d] + inj[r, g] * y[r, d])
// Supports inj_dtype == DType::F32 or DType::BF16.
void hc_inject_add_bf16(
    Context& ctx,
    bf16* H,
    const bf16* y,
    const void* inj,
    DType inj_dtype,
    int rows,
    int group_dim,
    int groups);

// Fused Hyper-Connection down projection + optional block_inject projection:
//   act[r, row] = bf16(v * sigmoid(v)), v = float(bf16(dot(w_down[row], N[r]))) / groups
//   inj[r, g]   = 2 * sigmoid(v),       v = float(bf16(dot(w_inject[g], N[r]))) / groups
// Supports rows = 1..4 with weight reuse.
void hc_decode_down_inject_bf16(
    Context& ctx,
    const bf16* N,
    const bf16* w_down,
    const bf16* w_inject,
    bf16* act,
    float* inj,
    int lowrank,
    int group_dim,
    int groups,
    int rows = 1);

// Fused Hyper-Connection up projection + sigmoid gate + stream mix reduction:
//   x[r, d] = bf16(mean_g(bf16(sigmoid(bf16(dot(w_up[g*D+d], act[r])))) * N[r, g*D+d]))
// Supports rows = 1..4 with weight reuse.
sycl::event hc_decode_up_mix_bf16(
    Context& ctx,
    const bf16* act,
    const bf16* w_up,
    const bf16* N,
    bf16* x,
    int lowrank,
    int group_dim,
    int groups,
    int rows = 1);

// W8A16 (INT8 group-64, BF16/F32 scales) Hyper-Connection down+inject projection:
//   w_down_q : [lowrank, groups * group_dim] int8_t
//   s_down   : [lowrank, (groups * group_dim) / 64] bf16 or f32 (scale_dtype)
//   w_inject : optional [groups, groups * group_dim] bf16
void hc_decode_down_inject_w8a16_bf16(
    Context& ctx,
    const bf16* N,
    const int8_t* w_down_q,
    const void* s_down,
    DType scale_dtype,
    const bf16* w_inject,
    bf16* act,
    float* inj,
    int lowrank,
    int group_dim,
    int groups,
    int rows = 1);

// W8A16 (INT8 group-64, BF16/F32 scales) Hyper-Connection up+sigmoid+mix projection:
//   w_up_q : [groups * group_dim, lowrank] int8_t
//   s_up   : [groups * group_dim, lowrank / 64] bf16 or f32 (scale_dtype)
sycl::event hc_decode_up_mix_w8a16_bf16(
    Context& ctx,
    const bf16* act,
    const int8_t* w_up_q,
    const void* s_up,
    DType scale_dtype,
    const bf16* N,
    bf16* x,
    int lowrank,
    int group_dim,
    int groups,
    int rows = 1);

// PLE gate-value op:
//   g_raw = dot(K[r, s], Q[r, s]) / sqrt(hidden_size)
//   gate  = sigmoid(sign(g_raw) * sqrt(max(|g_raw|, 1e-6)))
//   GV[r, s, d] = bf16(gate * V[r, d])
void ple_gate_value_bf16(
    Context& ctx,
    const bf16* K,
    const bf16* Q,
    const bf16* V,
    bf16* GV,
    int rows,
    int hc_count,
    int hidden_size);

// PLE dilated Conv1D (kernel=4, dilation=3, state_len=9) + SiLU + optional residual add (rows in 1..4).
// If conv_head_dev is non-null, reads conv_head = conv_head_dev[0] % 9 on device; otherwise uses conv_head.
void ple_dilated_conv_silu_add_bf16(
    Context& ctx,
    const bf16* gv_normed,
    const bf16* gv,
    float* conv_state,
    int conv_head,
    const int* conv_head_dev,
    const bf16* conv_w,
    bf16* out,
    bf16* residual,
    int rows,
    int channels);

// Quantize row-major BF16 [rows, cols] (cols % 64 == 0) into standard BNB NF4 packed [rows, cols/2] U8
// (high nibble = even index, low nibble = odd index) + absmax [rows, cols/64] (BF16 or F32).
void quantize_bf16_to_nf4_64(
    Context& ctx,
    const bf16* src,
    uint8_t* packed_out,
    void* absmax_out,
    DType absmax_dtype,
    int rows,
    int cols);

// Quantize row-major BF16 [rows, cols] (cols % 64 == 0) into symmetric INT4 (q in [-8,7], stored as q+8)
// packed [rows, cols/2] U8 (high nibble = even index, low nibble = odd index) + scale [rows, cols/64] (BF16 or F32).
void quantize_bf16_to_int4_sym_64(
    Context& ctx,
    const bf16* src,
    uint8_t* packed_out,
    void* scale_out,
    DType scale_dtype,
    int rows,
    int cols);

// --- 2. Nested256 NF4 Grouped MoE Decode Ops (ESIMD) ---

// Grouped NF4 (blocksize=64, nested_blocksize=256) Gate+Up+SwiGLU for active experts.
// slots          : device or USM-host-accessible array of MoeNf4NestedSlotDesc
// selected       : optional [num_experts] int32 slot index map (<0 skips rank); if null, slot_idx = expert_idx
// token_ids      : optional [num_experts] int32 token row index into x; if null, token = 0
// nested_qmap    : optional [256] float shared nested quant map (if null, read from slots[0].gate_up_nested)
// x              : [num_tokens, hidden] BF16 (64B aligned)
// h              : [num_experts, intermediate] BF16
sycl::event moe_nf4_nested256_gate_up_swiglu_bf16(
    Context& ctx,
    const MoeNf4NestedSlotDesc* slots,
    const int* selected,
    const int* token_ids,
    const float* nested_qmap,
    const bf16* x,
    bf16* h,
    int num_experts,
    int hidden,
    int intermediate,
    const sycl::event* dep_event = nullptr);

// Grouped NF4 (blocksize=64, nested_blocksize=256) Down projection to F32 rank accumulator.
// ranks          : optional [num_experts] int32 output rank index; if null, rank = expert_idx
// token_ids      : optional [num_experts] int32 output token index; if null, token = 0
// down_acc       : [num_tokens, top_k, hidden] F32
sycl::event moe_nf4_nested256_down_to_rank_f32(
    Context& ctx,
    const MoeNf4NestedSlotDesc* slots,
    const int* selected,
    const int* ranks,
    const int* token_ids,
    const float* nested_qmap,
    const bf16* h,
    float* down_acc,
    int num_experts,
    int top_k,
    int intermediate,
    int hidden,
    const sycl::event* dep_event = nullptr);

// Device-routed Nested256 NF4 MoE decode (reads router_ids[num_tokens*top_k] & layer_slot_map[num_experts],
// skipping non-resident cold experts with zero host round-trip).
sycl::event moe_nf4_nested256_gate_up_swiglu_routed_bf16(
    Context& ctx,
    const MoeNf4NestedSlotDesc* resident_slots,
    const int* layer_slot_map,
    const int* router_ids,
    const float* nested_qmap,
    const bf16* x,
    bf16* h,
    int num_tokens,
    int top_k,
    int hidden,
    int intermediate);

sycl::event moe_nf4_nested256_down_to_rank_routed_f32(
    Context& ctx,
    const MoeNf4NestedSlotDesc* resident_slots,
    const int* layer_slot_map,
    const int* router_ids,
    const float* nested_qmap,
    const bf16* h,
    float* down_acc,
    int num_tokens,
    int top_k,
    int intermediate,
    int hidden);

// Zero-spill ESIMD GQA-fused HeadDim=256 decode attention supporting BF16 & INT8 KV,
// dense / block-native sparse QSA / explicit token indices, multi-row (1..4), and optional fused Sigmoid gate.
void sdpa_decode_qsa_d256_bf16(
    Context& ctx,
    const bf16* Q,
    const void* K,
    const void* V,
    DType kv_dtype,
    const float* k_scale,
    const float* v_scale,
    const bf16* gate_z,
    bf16* O,
    float* partials,
    int rows,
    int num_heads,
    int num_kv_heads,
    int kv_stride,
    int effective_len,
    int num_active_blocks,
    const int* active_blocks,
    int active_blocks_stride,
    const int* active_indices,
    int row_start_pos,
    float scale);

// Zero-spill ESIMD XMX dpas<8,GTile> QSA sparse prefill attention (head_dim=256, compress_ratio=4).
// Supports BF16 & INT8 KV, GQA heads_per_kv % 8 == 0 (GTile=8) or % 4 == 0 (GTile=4), optional fused Sigmoid gate.
void sdpa_prefill_qsa_d256_bf16(
    Context& ctx,
    const bf16* Q,
    const void* K,
    const void* V,
    DType kv_dtype,
    const float* k_scale,
    const float* v_scale,
    const bf16* gate_z,
    bf16* O,
    const int32_t* active_blocks,
    int active_blocks_stride,
    const int32_t* valid_counts,
    int count,
    int num_heads,
    int kv_heads,
    int max_seq_len,
    int start_pos,
    int block_topk,
    float scale);

// XMX dpas<8,8> accelerated GDN chunk scan (keeps FP32 state S, FP32 Gram matrix & FP32 WY solve;
// uses BF16 operands with FP32 accumulation for K*S, Q*S, and K^T*D matmuls).
void gdn_chunk_scan_xmx_f32(
    Context& ctx,
    const TensorView& prepared,
    const TensorView& state,
    const TensorView& raw_out,
    int heads,
    int count);

// --- 3. ESIMD Single-Pass GRF-Resident Gated DeltaNet Decode ---

// Single-token GDN decode (head_dim=128, kernel=4, conv_rows=3, v_heads % q_heads == 0).
// Reads S[v_heads, 128, 128] once into GRF (16 threads/head x 8 cols = 32B coalesced block_load/store).
// sigmoid_gate=true uses sigmoid(z) (Qwen4Exp); sigmoid_gate=false uses silu(z) (Qwen3.5).
// If conv_head_dev is non-null, reads conv_head = conv_head_dev[0] % 3 on device; otherwise uses conv_head.
void gdn_decode_esimd_bf16(
    Context& ctx,
    const bf16* linear_all,
    const bf16* conv_w,
    const float* norm_w,
    const float* a_log,
    const bf16* dt_bias,
    float* state,
    float* conv_state,
    bf16* out,
    int conv_head,
    const int* conv_head_dev,
    int q_heads,
    int v_heads,
    float eps,
    float scale,
    bool sigmoid_gate,
    bool commit_history = true,
    const float* state_in = nullptr);

// Fused 2-step sequential GDN decode (for MTP rows=2 verify windows / rollback replay).
// Reads state_in (or state if null) once from VRAM, runs both steps via 2-pass WY update, writes state once.
void gdn_decode_2step_esimd_bf16(
    Context& ctx,
    const bf16* linear_all,
    const bf16* conv_w,
    const float* norm_w,
    const float* a_log,
    const bf16* dt_bias,
    float* state,
    float* conv_state,
    bf16* out,
    int conv_head,
    const int* conv_head_dev,
    int q_heads,
    int v_heads,
    float eps,
    float scale,
    bool sigmoid_gate,
    bool commit_history = true,
    const float* state_in = nullptr);

// Fused 3-step sequential GDN decode (for MTP rows=3 verify windows / emitted==3 rollback replay).
void gdn_decode_3step_esimd_bf16(
    Context& ctx,
    const bf16* linear_all,
    const bf16* conv_w,
    const float* norm_w,
    const float* a_log,
    const bf16* dt_bias,
    float* state,
    float* conv_state,
    bf16* out,
    int conv_head,
    const int* conv_head_dev,
    int q_heads,
    int v_heads,
    float eps,
    float scale,
    bool sigmoid_gate,
    bool commit_history = true,
    const float* state_in = nullptr);

// Fused 4-step sequential GDN decode (for MTP rows=4 verify windows).
void gdn_decode_4step_esimd_bf16(
    Context& ctx,
    const bf16* linear_all,
    const bf16* conv_w,
    const float* norm_w,
    const float* a_log,
    const bf16* dt_bias,
    float* state,
    float* conv_state,
    bf16* out,
    int conv_head,
    const int* conv_head_dev,
    int q_heads,
    int v_heads,
    float eps,
    float scale,
    bool sigmoid_gate,
    bool commit_history = true,
    const float* state_in = nullptr);

// Multi-row (1..4 independent sessions) single-launch ESIMD GDN decode,
// numerically symmetric with gdn_decode_esimd_bf16.
struct GdnDecodeRowState {
    float* state = nullptr;
    float* conv_state = nullptr;
    int conv_head = 0;
};
static_assert(std::is_standard_layout_v<GdnDecodeRowState>, "GdnDecodeRowState must remain standard layout");
static_assert(std::is_trivially_copyable_v<GdnDecodeRowState>, "GdnDecodeRowState must remain trivially copyable");
static_assert(sizeof(GdnDecodeRowState) == 24 && alignof(GdnDecodeRowState) == 8, "GdnDecodeRowState must be 24 bytes");
static_assert(offsetof(GdnDecodeRowState, state) == 0, "GdnDecodeRowState::state offset mismatch");
static_assert(offsetof(GdnDecodeRowState, conv_state) == 8, "GdnDecodeRowState::conv_state offset mismatch");
static_assert(offsetof(GdnDecodeRowState, conv_head) == 16, "GdnDecodeRowState::conv_head offset mismatch");

void gdn_decode_rows_esimd_bf16(
    Context& ctx,
    const bf16* linear_all,
    const bf16* conv_w,
    const float* norm_w,
    const float* a_log,
    const bf16* dt_bias,
    const GdnDecodeRowState* row_states,
    bf16* out,
    int rows,
    int q_heads,
    int v_heads,
    float eps,
    float scale,
    bool sigmoid_gate,
    bool commit_history = true);

// --- 4. MoE Front Fused (Router + SharedGate + optional Host X Copy), Top-K & Ordered Accumulate ---

// Fused BF16 GEMV for router_weight[experts, hidden] + shared_gate_weight[1, hidden],
// optionally copying x[rows, hidden] into pinned host buffer optional_x_host.
// Supports hidden % 64 == 0, rows in 1..4.
void moe_front_fused_bf16(
    Context& ctx,
    const bf16* router_w,
    const bf16* shared_gate_w,
    const bf16* x,
    bf16* router_scores,
    bf16* shared_gate,
    bf16* optional_x_host,
    int hidden,
    int experts,
    int rows = 1);

// ESIMD 512-expert softmax + Top-K (top_k in 1..16). Writes expert_ids[tokens, top_k] & expert_weights[tokens, top_k].
sycl::event router_softmax_topk512_bf16(
    Context& ctx,
    const bf16* router_scores,
    int* expert_ids,
    float* expert_weights,
    int tokens,
    int top_k,
    bool norm_topk_prob = true);

// ESIMD 256-expert softmax + Top-K (top_k in 1..16). Writes expert_ids[tokens, top_k] & expert_weights[tokens, top_k].
sycl::event router_softmax_topk256_bf16(
    Context& ctx,
    const bf16* router_scores,
    int* expert_ids,
    float* expert_weights,
    int tokens,
    int top_k,
    bool norm_topk_prob = true);

// ESIMD ordered accumulation across top_k ranks from GPU down_acc[top_k, hidden] and optional CPU pinned
// cpu_values[cpu_rows, hidden] (selected per rank by rank_to_row[k] >= 0), plus optional fused shared expert:
//   y[d] = bf16(float(bf16(sum_k weights[k] * src[k, d])) + sigmoid(shared_gate[0]) * shared_out[d])
sycl::event moe_ordered_accumulate_bf16(
    Context& ctx,
    const float* down_acc,
    const float* cpu_values,
    const int* rank_to_row,
    const float* weights,
    const bf16* shared_out,
    const bf16* shared_gate,
    bf16* y,
    int top_k,
    int hidden,
    const sycl::event* dep_event = nullptr);

// Per-token CPU pinned host rows descriptor for multi-token ordered MoE accumulate (top_k <= 16).
struct MoeCpuHostRowsDesc {
    const float* values = nullptr;
    int rows = 0;
    int rank_to_row[16] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    float host_weights[16] = {};
    int has_host_weights = 0;
};
static_assert(std::is_standard_layout_v<MoeCpuHostRowsDesc>, "MoeCpuHostRowsDesc must remain standard layout");
static_assert(std::is_trivially_copyable_v<MoeCpuHostRowsDesc>, "MoeCpuHostRowsDesc must remain trivially copyable");
static_assert(sizeof(MoeCpuHostRowsDesc) == 144 && alignof(MoeCpuHostRowsDesc) == 8, "MoeCpuHostRowsDesc must be 144 bytes");
static_assert(offsetof(MoeCpuHostRowsDesc, values) == 0, "MoeCpuHostRowsDesc::values offset mismatch");
static_assert(offsetof(MoeCpuHostRowsDesc, rows) == 8, "MoeCpuHostRowsDesc::rows offset mismatch");
static_assert(offsetof(MoeCpuHostRowsDesc, rank_to_row) == 12, "MoeCpuHostRowsDesc::rank_to_row offset mismatch");
static_assert(offsetof(MoeCpuHostRowsDesc, host_weights) == 76, "MoeCpuHostRowsDesc::host_weights offset mismatch");
static_assert(offsetof(MoeCpuHostRowsDesc, has_host_weights) == 140, "MoeCpuHostRowsDesc::has_host_weights offset mismatch");

// Multi-token ordered MoE accumulate (tokens >= 1, arbitrary hidden, optional host rows / shared expert).
// - When host_rows != nullptr (tokens in 1..4): uses per-token host_rows[t] (falling back to weights if !has_host_weights).
// - When host_rows == nullptr: uses device weights[tokens, top_k] and optional single-token cpu_values_t0/rank_to_row_t0.
sycl::event moe_ordered_accumulate_rows_bf16(
    Context& ctx,
    const float* down_acc,
    const float* weights,
    bf16* y,
    int tokens,
    int top_k,
    int hidden,
    const bf16* shared_out = nullptr,
    const bf16* shared_gate = nullptr,
    const MoeCpuHostRowsDesc* host_rows = nullptr,
    const float* cpu_values_t0 = nullptr,
    const int* rank_to_row_t0 = nullptr,
    const sycl::event* dep_event = nullptr);

// Deterministic race-free Q36 fixed-point merge of compact MoE prefill down tiles into int64_t sum[tokens, hidden].
// Each token is owned by its first activation in [first, first + acts). Flags *invalid = 1 on |term| > 2^20 or NaN/Inf.
sycl::event moe_merge_compact_down_q36_f32(
    Context& ctx,
    const float* down,
    const int* tokens,
    const int* inverse,
    const float* weights,
    int64_t* sum_q36,
    int* invalid,
    int first,
    int acts,
    int top_k,
    int hidden,
    const sycl::event* dep_event = nullptr);

// =========================================================================
// Native Level Zero Regular / Immediate Command List Recording Interfaces
// =========================================================================
enum class RoutedMoeMode { Slot = 0, Pair = 1, TileCachedL1L2 = 2 };

struct KvStreamWriteDesc {
    void* host_k[16] = {};
    void* host_v[16] = {};
    float* host_k_scale[16] = {};
    float* host_v_scale[16] = {};
    const int32_t* page_table = nullptr;
    int host_capacity = 0;
    int segment_tokens = 0;
    int last_segment_tokens = 0;
    int num_segments = 0;
};
static_assert(std::is_standard_layout_v<KvStreamWriteDesc>, "KvStreamWriteDesc must remain standard layout");
static_assert(std::is_trivially_copyable_v<KvStreamWriteDesc>, "KvStreamWriteDesc must remain trivially copyable");
static_assert(sizeof(KvStreamWriteDesc) == 536 && alignof(KvStreamWriteDesc) == 8, "KvStreamWriteDesc must be 536 bytes");
static_assert(offsetof(KvStreamWriteDesc, host_k) == 0, "KvStreamWriteDesc::host_k offset mismatch");
static_assert(offsetof(KvStreamWriteDesc, host_v) == 128, "KvStreamWriteDesc::host_v offset mismatch");
static_assert(offsetof(KvStreamWriteDesc, host_k_scale) == 256, "KvStreamWriteDesc::host_k_scale offset mismatch");
static_assert(offsetof(KvStreamWriteDesc, host_v_scale) == 384, "KvStreamWriteDesc::host_v_scale offset mismatch");
static_assert(offsetof(KvStreamWriteDesc, page_table) == 512, "KvStreamWriteDesc::page_table offset mismatch");
static_assert(offsetof(KvStreamWriteDesc, host_capacity) == 520, "KvStreamWriteDesc::host_capacity offset mismatch");
static_assert(offsetof(KvStreamWriteDesc, segment_tokens) == 524, "KvStreamWriteDesc::segment_tokens offset mismatch");
static_assert(offsetof(KvStreamWriteDesc, last_segment_tokens) == 528, "KvStreamWriteDesc::last_segment_tokens offset mismatch");
static_assert(offsetof(KvStreamWriteDesc, num_segments) == 532, "KvStreamWriteDesc::num_segments offset mismatch");

struct QsaKvStreamMapDesc {
    int32_t* page_table = nullptr;
    int32_t* slot_block = nullptr;
    int32_t* slot_stamp = nullptr;
    int32_t* slot_ref = nullptr;
    int32_t* miss_block = nullptr;
    int32_t* miss_slot = nullptr;
    int32_t* ctl = nullptr;
    int n_blocks = 0;
    int n_slots = 0;
};
static_assert(std::is_standard_layout_v<QsaKvStreamMapDesc>, "QsaKvStreamMapDesc must remain standard layout");
static_assert(std::is_trivially_copyable_v<QsaKvStreamMapDesc>, "QsaKvStreamMapDesc must remain trivially copyable");
static_assert(sizeof(QsaKvStreamMapDesc) == 64 && alignof(QsaKvStreamMapDesc) == 8, "QsaKvStreamMapDesc must be 64 bytes");
static_assert(offsetof(QsaKvStreamMapDesc, page_table) == 0, "QsaKvStreamMapDesc::page_table offset mismatch");
static_assert(offsetof(QsaKvStreamMapDesc, slot_block) == 8, "QsaKvStreamMapDesc::slot_block offset mismatch");
static_assert(offsetof(QsaKvStreamMapDesc, slot_stamp) == 16, "QsaKvStreamMapDesc::slot_stamp offset mismatch");
static_assert(offsetof(QsaKvStreamMapDesc, slot_ref) == 24, "QsaKvStreamMapDesc::slot_ref offset mismatch");
static_assert(offsetof(QsaKvStreamMapDesc, miss_block) == 32, "QsaKvStreamMapDesc::miss_block offset mismatch");
static_assert(offsetof(QsaKvStreamMapDesc, miss_slot) == 40, "QsaKvStreamMapDesc::miss_slot offset mismatch");
static_assert(offsetof(QsaKvStreamMapDesc, ctl) == 48, "QsaKvStreamMapDesc::ctl offset mismatch");
static_assert(offsetof(QsaKvStreamMapDesc, n_blocks) == 56, "QsaKvStreamMapDesc::n_blocks offset mismatch");
static_assert(offsetof(QsaKvStreamMapDesc, n_slots) == 60, "QsaKvStreamMapDesc::n_slots offset mismatch");

namespace l0 {

std::string append_hc_inject_add_grouped_rms_norm_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    bf16* H, const bf16* y, const float* inj, const float* norm_w,
    bf16* out_N, float eps, int rows, int groups, int group_dim, bool plus_one = true);

std::string append_hc_decode_down_inject_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* N, const bf16* w_down, const bf16* w_inject,
    bf16* act, float* inj, int lowrank, int group_dim, int groups, int rows = 1);

std::string append_hc_decode_up_mix_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* act, const bf16* w_up, const bf16* N,
    bf16* x, int lowrank, int group_dim, int groups, int rows = 1);

std::string append_hc_inject_add_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    bf16* H, const bf16* y, const void* inj, DType inj_dtype,
    int rows, int group_dim, int groups);

std::string append_hc_decode_down_inject_w8a16_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* N, const int8_t* w_down_q, const void* s_down, DType scale_dtype,
    const bf16* w_inject, bf16* act, float* inj,
    int lowrank, int group_dim, int groups, int rows = 1);

std::string append_hc_decode_up_mix_w8a16_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* act, const int8_t* w_up_q, const void* s_up, DType scale_dtype,
    const bf16* N, bf16* x, int lowrank, int group_dim, int groups, int rows = 1);

std::string append_ple_gate_value_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* K, const bf16* Q, const bf16* V, bf16* GV,
    int rows, int hc_count, int hidden_size);

std::string append_ple_dilated_conv_silu_add_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* gv_normed, const bf16* gv, float* conv_state,
    int conv_head, const int* conv_head_dev, const bf16* conv_w,
    bf16* out, bf16* residual, int rows, int channels);

// Broadcast row add: dst[g * dim + d] = bf16(float(dst[g * dim + d]) + float(src[d])).
std::string append_broadcast_add_rows_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    bf16* dst, const bf16* src, int groups, int dim);

std::string append_moe_nf4_nested256_gate_up_swiglu_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeNf4NestedSlotDesc* slots, const int* selected,
    const int* token_ids, const float* nested_qmap,
    const bf16* x, bf16* h, int num_experts, int hidden, int intermediate);

std::string append_moe_nf4_nested256_down_to_rank_f32_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeNf4NestedSlotDesc* slots, const int* selected,
    const int* ranks, const int* token_ids, const float* nested_qmap,
    const bf16* h, float* down_acc, int num_experts, int top_k,
    int intermediate, int hidden);

// Omitting mode keeps Slot dispatch at source level. The C++ signatures
// changed, so rebuild callers against this header.
// Two Top-8 rows at H=2048, I=512 support optional weight reuse modes.
// Pair requires distinct IDs within each row. Duplicates can leave ranks
// unwritten or cause concurrent writes. Use Slot or TileCachedL1L2 if IDs may repeat.
// TileCachedL1L2 interleaves tiles across slots and requests L1/L2 caching.
// Other valid shapes fall back to Slot. Callers must still satisfy the original
// alignment and dimension requirements (Gate+Up: H divisible by 256, I by 32,
// Down: H and I divisible by 128). Nonresident outputs remain untouched.
// Invalid mode values throw AurexException even for fallback shapes.
using ::aurex::RoutedMoeMode;

std::string append_moe_nf4_nested256_gate_up_swiglu_routed_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeNf4NestedSlotDesc* resident_slots, const int* layer_slot_map,
    const int* router_ids, const float* nested_qmap,
    const bf16* x, bf16* h, int num_tokens, int top_k,
    int hidden, int intermediate, RoutedMoeMode mode = RoutedMoeMode::Slot);

std::string append_moe_nf4_nested256_down_to_rank_routed_f32_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeNf4NestedSlotDesc* resident_slots, const int* layer_slot_map,
    const int* router_ids, const float* nested_qmap,
    const bf16* h, float* down_acc, int num_tokens, int top_k,
    int intermediate, int hidden, RoutedMoeMode mode = RoutedMoeMode::Slot);

std::string append_sdpa_decode_qsa_d256_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* Q, const void* K, const void* V, DType kv_dtype,
    const float* k_scale, const float* v_scale,
    const bf16* gate_z, bf16* O, float* partials,
    const GraphControl* d_ctrl,
    int rows, int num_heads, int num_kv_heads, int kv_stride, int split,
    int block_topk, const int* active_blocks, int active_blocks_stride,
    float scale);

std::string append_gdn_decode_esimd_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, float* state, float* conv_state,
    bf16* out, int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, float eps, float scale,
    bool sigmoid_gate, bool commit_history = true,
    const float* state_in = nullptr);

// Fused 2-step sequential GDN decode (for MTP rows=2 verify windows):
// reads S from VRAM once, runs step 0 and step 1 via 2-pass WY update in L2, writes S back once, and commits 2 conv rows.
std::string append_gdn_decode_2step_esimd_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, float* state, float* conv_state,
    bf16* out, int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, float eps, float scale,
    bool sigmoid_gate, bool commit_history = true,
    const float* state_in = nullptr);

// Fused 3-step sequential GDN decode (for MTP rows=3 verify windows): reads S once, updates 3 steps in GRF, writes S once.
std::string append_gdn_decode_3step_esimd_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, float* state, float* conv_state,
    bf16* out, int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, float eps, float scale,
    bool sigmoid_gate, bool commit_history = true,
    const float* state_in = nullptr);

// Fused 4-step sequential GDN decode (for MTP rows=4 verify windows): reads S once, updates 4 steps in GRF, writes S once.
std::string append_gdn_decode_4step_esimd_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, float* state, float* conv_state,
    bf16* out, int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, float eps, float scale,
    bool sigmoid_gate, bool commit_history = true,
    const float* state_in = nullptr);

// Standalone GDN conv-history commit emitter (1..4 steps), allowing callers
// to overlap conv_state commit with linear_o_proj between the same L0 barriers.
std::string append_gdn_commit_conv_history_esimd_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* linear_all, float* conv_state,
    int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, int steps = 1);

std::string append_moe_front_fused_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* router_w, const bf16* shared_gate_w, const bf16* x,
    bf16* router_scores, bf16* shared_gate, bf16* optional_x_host,
    int hidden, int experts, int rows = 1);

std::string append_router_softmax_topk512_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* router_scores, int* expert_ids, float* expert_weights,
    int tokens, int top_k, bool norm_topk_prob = true);

// Optional device_ids mirrors the same [tokens, top_k] indices for GPU consumers.
std::string append_router_softmax_topk256_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* router_scores, int* expert_ids, float* expert_weights,
    int tokens, int top_k, bool norm_topk_prob = true, int* device_ids = nullptr);

std::string append_moe_ordered_accumulate_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const float* down_acc, const float* cpu_values, const int* rank_to_row,
    const float* weights, const bf16* shared_out, const bf16* shared_gate,
    bf16* y, int top_k, int hidden);

// Core GEMV / Attention L0 command-list emitters (implemented in aurex library).
std::string append_gemv_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_nk, const TensorView& x, const TensorView& y);

std::string append_gemv_nf4_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& absmax,
    const TensorView& x, const TensorView& y,
    int group_size, const TensorView* quant_map);

// Single-pass ESIMD 16x128 NF4 GEMM for M in [5..16], group_size==64, K%128==0, N%8==0.
// Returns true if appended to cmd_list; false if caller should fall back to 4-row GEMV chunks.
bool append_gemm_nf4_16x128_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& absmax,
    const TensorView& x, const TensorView& y,
    int group_size);

bool append_gemm_nf4_gate_up_swiglu_16x128_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& absmax,
    const TensorView& x, const TensorView& y,
    int group_size);

// Single-pass ESIMD scale-factored INT4Sym 16x128 dpas GEMM for M in [2..16],
// group_size==64, K%128==0, N%8==0. Returns true if appended to cmd_list.
bool append_gemm_int4_16x128_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales,
    const TensorView& x, const TensorView& y,
    int group_size, bool s4_ba = false);

// SplitK=4 variant for narrow-N, large-K shapes (attn_gate, qkv, mlp_down) using
// caller-owned device scratch (`>= 4 * M * N * sizeof(float)` bytes).
// Falls back to SplitK=1 when K < 6144 or grid_n > 64 or scratch is insufficient.
bool append_gemm_int4_16x128_splitk_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales,
    const TensorView& x, const TensorView& y,
    float* part_scratch, size_t part_scratch_bytes,
    int group_size, bool s4_ba = false);

// Phase 3: SplitK (BK=256) INT4Sym GEMM fused with PostNormResidual + NextRmsNorm
// inside the SplitK reduce epilogue (zero extra register pressure on the GEMM).
// Eliminates intermediate output BF16 R/W, 1 barrier, and 1 launch per projection.
// Returns false if ineligible so caller can fall back to separate SplitK + norm.
bool append_gemm_int4_16x256_splitk_post_norm_rms_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales,
    const TensorView& x,
    bf16* hidden, const bf16* post_w, const bf16* next_w, bf16* norm_out,
    float post_eps, float next_eps,
    float* part_scratch, size_t part_scratch_bytes,
    int group_size, bool s4_ba = false);

bool append_gemm_int4_gate_up_swiglu_16x128_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales,
    const TensorView& x, const TensorView& y,
    int group_size, bool s4_ba = false);

// Vectorized BF16 SwiGLU over rows: GU [M, 2*FF] -> Out [M, FF].
// Requires M >= 1, FF % 16 == 0, 16-byte aligned pointers.
bool append_swiglu_rows_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& gu, const TensorView& out);

// C1m-2: Dual-output single-launch BK=256 (128B W burst) INT4Sym GEMM sharing input A.
// Runs [M, K] x W0[N0, K]^T -> C0 and [M, K] x W1[N1, K]^T -> C1 in ONE dispatch
// (e.g. qkv 36 WGs + attn_gate 32 WGs = 68 WGs filling A770's 64 active slots -> 1.74x faster).
bool append_gemm_int4_dual_16x256_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W0, const TensorView& S0, const TensorView& C0,
    const TensorView& W1, const TensorView& S1, const TensorView& C1,
    const TensorView& x, int group_size, bool s4_ba = false);

std::string append_gemv_nf4_gate_up_swiglu_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& absmax,
    const TensorView& x, const TensorView& y,
    int group_size, const TensorView* quant_map);

std::string append_gemv_int4_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales,
    const TensorView& x, const TensorView& y,
    int group_size, bool s4_ba = false);

std::string append_gemv_int4_gate_up_swiglu_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales,
    const TensorView& x, const TensorView& y,
    int group_size, bool s4_ba = false);

std::string append_decode_prepare_qgkv_partial_bf16_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& full_qkv, const TensorView& q_norm, const TensorView& k_norm,
    const TensorView& k_cache, const TensorView& v_cache,
    const TensorView& q_out, const TensorView& gate_out,
    const GraphControl* d_ctrl,
    int num_heads_q, int num_heads_kv, int head_dim, int rotary_dim,
    float theta, float eps);

std::string append_sdpa_decode_bf16_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& Q, const TensorView& K_cache, const TensorView& V_cache,
    const TensorView& Out, const GraphControl* d_ctrl,
    int num_heads, int num_kv_heads, int max_seq_len, float scale);

std::string append_sigmoid_mul_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& x, const TensorView& gate, const TensorView& out);

// Copies `rows` contiguous BF16 rows of `row_elems` (multiple of 32) from `src`
// to `dst_base + (d_ctrl->step + step_offset + r) * row_elems` for r in [0, rows).
std::string append_copy_row_by_ctrl_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* src, bf16* dst_base, const GraphControl* d_ctrl,
    int row_elems, int rows = 1, int step_offset = 0);

// --- 5. Long-Context 262K QSA Indexer, INT8 KV & Streamed KV L0 Emitters ---

using ::aurex::KvStreamWriteDesc;
using ::aurex::QsaKvStreamMapDesc;

// Multi-row (1..4) Q/K RMSNorm + partial RoPE + gate split + BF16/INT8 KV write
// (supports both direct device KV cache and dual-write streamed host+device KV).
std::string append_decode_prepare_qgkv_partial_ext_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* full_qkv, const bf16* q_norm, const bf16* k_norm,
    bf16* q_out, bf16* gate_out,
    void* k_cache, void* v_cache, DType kv_dtype,
    float* k_scale, float* v_scale,
    const KvStreamWriteDesc* stream_desc,
    const GraphControl* d_ctrl,
    int rows, int num_heads_q, int num_heads_kv, int head_dim,
    int rotary_dim, int max_seq_len, float theta, float eps);

// QSA Indexer Q prepare (RMSNorm + partial RoPE) + raw K write + automatic 4-token block compression
// (+ tail_only ring compaction when crossing a 4-token boundary).
// If q_out == nullptr, expects indexer_qk_or_k to hold K-only [rows, 128] BF16 (dense fast path);
// otherwise expects [rows, 640] BF16 (4 Q heads + 1 K head).
std::string append_qsa_prepare_q_compress_k_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* indexer_qk_or_k,
    const bf16* q_norm_w, const bf16* k_norm_w,
    bf16* indexer_k, bf16* compressed_k, bf16* q_out,
    const GraphControl* d_ctrl,
    int rows, float theta, bool tail_only);

// QSA Indexer compressed-K scoring + exact zero-atomic radix Top-K block selection (rows=1..4).
// Writes ascending active block IDs + trailing token IDs to active_blocks_out[rows, block_topk + 4].
// Automatically takes the dense fast path when (d_ctrl[r].seq_len / 4) <= block_topk.
std::string append_qsa_score_and_select_blocks_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* indexer_q, const bf16* compressed_k,
    float* scores_buf, int32_t* active_blocks_out,
    const GraphControl* d_ctrl,
    int rows, int score_stride, int block_topk);

// QSA Streamed KV CLOCK page-table lookup/eviction + vectorized host->device miss copy (rows=1..4).
// logical_blocks may be nullptr in dense phase (uses blocks 0..n_act-1).
// Writes physical slot block IDs + physical tail token indices to resolved_blocks_out[rows, block_topk + 4].
std::string append_qsa_kv_stream_resolve_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const QsaKvStreamMapDesc* map_desc,
    const KvStreamWriteDesc* stream_desc,
    void* slots_k, void* slots_v, DType kv_dtype,
    float* slots_k_scale, float* slots_v_scale,
    const int32_t* logical_blocks,
    int32_t* resolved_blocks_out,
    const GraphControl* d_ctrl,
    int rows, int kv_heads, int slot_tokens, int head_dim, int block_topk);

// 2-pass ESIMD BF16 argmax on native Level Zero command list (with optional pinned host_out D2H copy).
std::string append_argmax_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& logits, const TensorView& part_keys,
    const TensorView& part_ids, const TensorView& out_idx,
    int32_t* host_out);

// Multi-row (1..4) 2-pass ESIMD BF16 argmax + top1/top2 margin + nonfinite check on native L0 command list.
// scratch_i32 must hold at least rows * 320 int32 elements; dev_out holds `rows` ArgmaxMarginResult;
// optional host_out receives `rows` ArgmaxMarginResult via L0 D2H copy.
std::string append_argmax_margin_rows_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* logits, int32_t* scratch_i32,
    ArgmaxMarginResult* dev_out, ArgmaxMarginResult* host_out,
    int rows, int vocab_size);

} // namespace l0

#ifndef AUREX_DISABLE_LEGACY_DETAIL_L0_ALIASES
namespace detail {
using ::aurex::l0::RoutedMoeMode;
using ::aurex::l0::KvStreamWriteDesc;
using ::aurex::l0::QsaKvStreamMapDesc;
using ::aurex::l0::append_hc_inject_add_grouped_rms_norm_bf16_l0;
using ::aurex::l0::append_hc_decode_down_inject_bf16_l0;
using ::aurex::l0::append_hc_decode_up_mix_bf16_l0;
using ::aurex::l0::append_hc_inject_add_bf16_l0;
using ::aurex::l0::append_hc_decode_down_inject_w8a16_bf16_l0;
using ::aurex::l0::append_hc_decode_up_mix_w8a16_bf16_l0;
using ::aurex::l0::append_ple_gate_value_bf16_l0;
using ::aurex::l0::append_ple_dilated_conv_silu_add_bf16_l0;
using ::aurex::l0::append_broadcast_add_rows_bf16_l0;
using ::aurex::l0::append_moe_nf4_nested256_gate_up_swiglu_bf16_l0;
using ::aurex::l0::append_moe_nf4_nested256_down_to_rank_f32_l0;
using ::aurex::l0::append_moe_nf4_nested256_gate_up_swiglu_routed_bf16_l0;
using ::aurex::l0::append_moe_nf4_nested256_down_to_rank_routed_f32_l0;
using ::aurex::l0::append_sdpa_decode_qsa_d256_ctrl_l0;
using ::aurex::l0::append_gdn_decode_esimd_bf16_l0;
using ::aurex::l0::append_gdn_decode_2step_esimd_bf16_l0;
using ::aurex::l0::append_gdn_decode_3step_esimd_bf16_l0;
using ::aurex::l0::append_gdn_decode_4step_esimd_bf16_l0;
using ::aurex::l0::append_gdn_commit_conv_history_esimd_l0;
using ::aurex::l0::append_moe_front_fused_bf16_l0;
using ::aurex::l0::append_router_softmax_topk512_bf16_l0;
using ::aurex::l0::append_router_softmax_topk256_bf16_l0;
using ::aurex::l0::append_moe_ordered_accumulate_bf16_l0;
using ::aurex::l0::append_gemv_bf16_l0;
using ::aurex::l0::append_gemv_nf4_bf16_l0;
using ::aurex::l0::append_gemv_nf4_gate_up_swiglu_bf16_l0;
using ::aurex::l0::append_decode_prepare_qgkv_partial_bf16_ctrl_l0;
using ::aurex::l0::append_sdpa_decode_bf16_ctrl_l0;
using ::aurex::l0::append_sigmoid_mul_bf16_l0;
using ::aurex::l0::append_copy_row_by_ctrl_bf16_l0;
using ::aurex::l0::append_decode_prepare_qgkv_partial_ext_ctrl_l0;
using ::aurex::l0::append_qsa_prepare_q_compress_k_ctrl_l0;
using ::aurex::l0::append_qsa_score_and_select_blocks_ctrl_l0;
using ::aurex::l0::append_qsa_kv_stream_resolve_ctrl_l0;
using ::aurex::l0::append_argmax_bf16_l0;
using ::aurex::l0::append_argmax_margin_rows_bf16_l0;
using ::aurex::l0::append_gemm_nf4_16x128_l0;
using ::aurex::l0::append_gemm_nf4_gate_up_swiglu_16x128_l0;
using ::aurex::l0::append_gemm_int4_16x128_l0;
using ::aurex::l0::append_gemm_int4_gate_up_swiglu_16x128_l0;
using ::aurex::l0::append_gemv_int4_bf16_l0;
using ::aurex::l0::append_gemv_int4_gate_up_swiglu_bf16_l0;
using ::aurex::l0::append_gemm_int4_16x128_splitk_l0;
using ::aurex::l0::append_gemm_int4_16x256_splitk_post_norm_rms_l0;
using ::aurex::l0::append_swiglu_rows_bf16_l0;
using ::aurex::l0::append_gemm_int4_dual_16x256_l0;

std::string append_gemv_bf16_gate_up_swiglu_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_nk, const TensorView& x, const TensorView& y);
} // namespace detail
#endif
} // namespace aurex
