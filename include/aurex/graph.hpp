#pragma once

#include "aurex/context.hpp"
#include "aurex/fusion.hpp"
#include "aurex/memory.hpp"
#include "aurex/ops_conv_pool.hpp"
#include "aurex/types.hpp"

#include <level_zero/ze_api.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace aurex {

// Callback invoked during GraphBuilder::compile() Pass 4 to append custom native
// Level Zero commands directly into the graph's Regular Command List.
// `in_ptrs` and `out_ptrs` contain the resolved device USM pointers for the
// corresponding `inputs` / `outputs` TensorIds (including Arena-allocated virtual tensors).
using CustomL0Callback = std::function<void(
    ze_command_list_handle_t cmd_list,
    const std::vector<void*>& in_ptrs,
    const std::vector<void*>& out_ptrs)>;

// Rich callback context for custom_l0_node_ex(), providing Context& and full TensorView
// metadata (shape, dtype, layout, resolved device USM pointer) without raw pointer captures.
struct CustomL0Context {
    Context& ctx;
    ze_command_list_handle_t cmd_list;
    const std::vector<TensorView>& inputs;
    const std::vector<TensorView>& outputs;
};

using CustomL0CallbackEx = std::function<void(const CustomL0Context&)>;

// Virtual tensor handle produced inside a GraphBuilder.
struct TensorId {
    int32_t id = -1;
    bool valid() const noexcept { return id >= 0; }
};

struct GraphStats {
    size_t recorded_ops = 0;
    size_t lowered_kernels = 0;
    size_t absorbed_epilogues = 0;
    size_t fused_swiglu_ops = 0;
    size_t fused_domain1_ops = 0;
    size_t tier3_fused_clusters = 0;
    size_t tier3_eliminated_ops = 0;
    size_t arena_bytes_used = 0;
    size_t arena_bytes_unshared = 0;
    double compile_us = 0.0;
    std::vector<std::string> lowered_plan;
};

// Closed native Level Zero Regular Command List + Arena bindings.
// P14 (docs/100, C0351): single zeCommandQueueExecuteCommandLists dispatch
// with 0.484 us/edge hardware gap and 1-replay break-even.
//
// Lifetime & async contract:
// - Caller must keep Context, DeviceArena (without reset()), and all bound external
//   buffers alive while ExecutableGraph may still be replayed.
// - replay(true) is synchronous with zero extra tracking overhead.
// - replay(false) submits asynchronously; update_control(), move-assignment, and
//   ~ExecutableGraph() automatically wait for in-flight compute completion only when
//   a prior replay(false) is pending.
class ExecutableGraph {
public:
    ExecutableGraph() = default;
    ~ExecutableGraph();

    ExecutableGraph(const ExecutableGraph&) = delete;
    ExecutableGraph& operator=(const ExecutableGraph&) = delete;
    ExecutableGraph(ExecutableGraph&& other) noexcept;
    ExecutableGraph& operator=(ExecutableGraph&& other) noexcept;

    // Replays the pre-recorded native Level Zero Regular Command List.
    void replay(bool sync = true);

    // Updates the fixed-address GraphControl block before replay (zero rebuild).
    void update_control(const GraphControl& ctrl);
    GraphControl* device_control_ptr() const noexcept { return d_ctrl_; }

    const GraphStats& stats() const noexcept { return stats_; }
    ze_command_list_handle_t native_command_list() const noexcept { return cmd_list_; }

private:
    friend class GraphBuilder;

    Context* ctx_ = nullptr;
    ze_command_list_handle_t cmd_list_ = nullptr;
    GraphControl* d_ctrl_ = nullptr;
    bool owns_ctrl_ = false;
    bool pending_async_ = false;
    GraphStats stats_;
};

// Tier-1 Control-Plane Graph Recorder + Tier-2/Tier-3 Automatic Fusion Lowering Pass.
// compile() executes:
//   Pass 1  : Epilogue Absorption (GEMM -> Bias / SiLU / ResidualAdd) & Horizontal SwiGLU GEMM Fusion
//   Pass 2  : Hand-tuned Domain-I Fusion (ResidualAdd + RMSNorm for F32 & BF16)
//   Pass 2.5: Tier-3 Generic Domain-I DAG Fusion (OpenCL-C codegen + ocloc/zeModuleCreate + disk cache)
//   Pass 3  : Tensor Liveness Arena Allocation (memory reuse inside caller's DeviceArena)
//   Pass 4  : Native L0 Regular Command List emission with zeCommandListAppendBarrier
class GraphBuilder {
public:
    GraphBuilder(Context& ctx, DeviceArena& arena);

    // Registers an external device tensor (input, weight, or persistent output).
    TensorId bind_external(const TensorView& view);

    // Declares a virtual intermediate tensor allocated from the arena during compile().
    TensorId alloc_virtual_1d(int64_t n, DType dt);
    TensorId alloc_virtual_2d(int64_t rows, int64_t cols, DType dt);
    TensorId alloc_virtual_3d(int64_t d0, int64_t d1, int64_t d2, DType dt);
    TensorId alloc_virtual_4d(int64_t d0, int64_t d1, int64_t d2, int64_t d3, DType dt);

    // --- Domain-II Matrix Ops ---
    TensorId gemm_bf16(TensorId a, TensorId b, TensorId out = {},
                       EpilogueKind epi = EpilogueKind::None,
                       TensorId bias = {}, TensorId residual = {});

    TensorId gemm_bf16_nt(TensorId a, TensorId b_nk, TensorId out = {},
                          EpilogueKind epi = EpilogueKind::None,
                          TensorId bias = {}, TensorId residual = {},
                          float alpha = 1.0f);

    TensorId gemm_bf16_ext(TensorId a, TensorId b, TensorId out = {},
                           EpilogueKind epi = EpilogueKind::None,
                           TensorId bias = {}, TensorId residual = {},
                           float alpha = 1.0f, bool trans_b = false);

    TensorId bmm_bf16(TensorId a, TensorId b, TensorId out = {},
                      bool trans_b = false, float alpha = 1.0f,
                      bool broadcast_b = false);

    TensorId swiglu_gemm_bf16(TensorId a, TensorId w_gate, TensorId w_up,
                              TensorId out = {}, TensorId bias_gate = {},
                              TensorId bias_up = {});

    TensorId swiglu_gemm_packed_bf16(TensorId a, TensorId w_gate_up,
                                     TensorId out = {},
                                     TensorId bias_gate_up = {});

    TensorId gemm_int8(TensorId a, TensorId b, TensorId out = {},
                       EpilogueKind epi = EpilogueKind::None,
                       TensorId bias = {}, TensorId residual = {});

    // --- Direction A Ops ---
    TensorId embedding_lookup_bf16(TensorId table, TensorId token_id,
                                   TensorId out = {});

    TensorId decode_prepare_qkv_bf16_ctrl(TensorId qkv, TensorId q_norm,
                                          TensorId k_norm, TensorId rope_freq,
                                          TensorId k_cache, TensorId v_cache,
                                          int num_heads_q, int num_heads_kv,
                                          int head_dim, float eps,
                                          TensorId q_out = {});

    TensorId decode_prepare_qgkv_partial_bf16_ctrl(TensorId full_qkv, TensorId q_norm,
                                                   TensorId k_norm, TensorId k_cache,
                                                   TensorId v_cache, TensorId gate_out,
                                                   int num_heads_q, int num_heads_kv,
                                                   int head_dim, int rotary_dim,
                                                   float theta, float eps,
                                                   TensorId q_out = {});

    TensorId gdn_decode_bf16_ctrl(TensorId linear_all, TensorId conv_w,
                                  TensorId norm_w, TensorId a_log, TensorId dt_bias,
                                  TensorId state, TensorId conv_state,
                                  int q_heads, int v_heads, float eps,
                                  float scale = 0.0f, TensorId out = {});

    TensorId sigmoid_mul_bf16(TensorId x, TensorId gate, TensorId out = {});

    TensorId gemv_bf16_gate_up_swiglu(TensorId w_nk, TensorId x, TensorId out = {});

    TensorId sdpa_decode_bf16(TensorId q, TensorId k_cache, TensorId v_cache,
                              int num_heads, int num_kv_heads, int seq_len,
                              int max_seq_len = 0, float scale = 0.0f,
                              TensorId out = {});

    // Dynamic single-token decode SDPA reading seq_len from GraphControl::seq_len.
    TensorId sdpa_decode_bf16_ctrl(TensorId q, TensorId k_cache, TensorId v_cache,
                                   int num_heads, int num_kv_heads,
                                   int max_seq_len = 0, float scale = 0.0f,
                                   TensorId out = {});

    TensorId fused_gate_up_swiglu_bf16(TensorId gate_up, TensorId out = {});

    TensorId sdpa_prefill_bf16(TensorId q, TensorId k, TensorId v,
                               int num_heads, int num_kv_heads,
                               int seq_len_q, int seq_len_kv,
                               bool causal = true, int start_pos = 0,
                               int kv_stride = 0, float scale = 0.0f,
                               TensorId out = {});

    TensorId rmsnorm_bf16(TensorId x, TensorId weight, float eps = 1e-6f,
                          TensorId out = {});

    // Explicit fused ResidualAdd + RMSNorm: y_sum_out = x + residual; norm_out = rmsnorm(y_sum_out, weight).
    // Supports in-place y_sum_out == x.
    TensorId fused_add_rmsnorm_bf16(TensorId x, TensorId residual, TensorId weight,
                                    float eps, TensorId y_sum_out,
                                    TensorId norm_out = {});

    void rope_bf16(TensorId q, TensorId k, int num_heads_q, int num_heads_kv,
                   int head_dim, int rotary_dim, int start_pos,
                   float theta = 1000000.0f);

    TensorId gemv_bf16(TensorId w_nk, TensorId x, TensorId out = {});

    TensorId gemv_nf4_bf16(TensorId w_packed, TensorId absmax, TensorId x,
                           int group_size = 64, TensorId quant_map = {},
                           TensorId out = {});

    TensorId gemv_nf4_gate_up_swiglu_bf16(TensorId w_packed, TensorId absmax, TensorId x,
                                          int group_size = 64, TensorId quant_map = {},
                                          TensorId out = {});

    TensorId gemv_int4_bf16(TensorId w_packed, TensorId scales, TensorId x,
                            int group_size = 64, TensorId out = {});

    TensorId gemm_nf4_bf16(TensorId a, TensorId w_packed, TensorId absmax,
                           int group_size = 64, TensorId quant_map = {},
                           TensorId out = {});

    TensorId gemm_nf4_gate_up_swiglu_bf16(TensorId a, TensorId w_packed, TensorId absmax,
                                          int group_size = 64, TensorId out = {});

    // 2-pass ESIMD BF16 argmax returning 1-element I32 device TensorId.
    // If pinned `host_out` is non-null, appends a 4-byte D2H copy directly into the L0 command list.
    TensorId argmax_bf16(TensorId logits, TensorId out = {}, int32_t* host_out = nullptr);

    TensorId gemm_int4_bf16(TensorId a, TensorId w_packed, TensorId scales,
                            int group_size = 64, TensorId out = {});

    // --- MLX Affine 2/3/4/5/6/8-bit Quantized Ops ---
    TensorId embedding_lookup_mlx_affine_bf16(TensorId w_packed, TensorId scales,
                                              TensorId biases, TensorId token_id,
                                              int bits, int group_size = 64,
                                              TensorId out = {});

    TensorId gemv_mlx_affine_bf16(TensorId w_packed, TensorId scales, TensorId biases,
                                  TensorId x, int bits, int group_size = 64,
                                  TensorId out = {});

    TensorId gemv_mlx_affine_gate_up_swiglu_bf16(TensorId w_packed, TensorId scales,
                                                 TensorId biases, TensorId x,
                                                 int bits, int group_size = 64,
                                                 TensorId out = {});

    TensorId gemm_mlx_affine_bf16(TensorId a, TensorId w_packed, TensorId scales,
                                  TensorId biases, int bits, int group_size = 64,
                                  TensorId out = {});

    // --- Domain-I Pointwise / Reduction Ops (eligible for Tier-2 & Tier-3 Fusion) ---
    TensorId bias_add_bf16(TensorId x, TensorId bias, TensorId out = {});
    TensorId silu_bf16(TensorId x, TensorId out = {});
    TensorId mul_bf16(TensorId a, TensorId b, TensorId out = {});
    TensorId residual_add_bf16(TensorId x, TensorId residual, TensorId out = {});

    TensorId gelu_bf16(TensorId x, TensorId out = {});
    TensorId gelu_erf_bf16(TensorId x, TensorId out = {});
    TensorId relu_bf16(TensorId x, TensorId out = {});
    TensorId sigmoid_bf16(TensorId x, TensorId out = {});
    TensorId tanh_bf16(TensorId x, TensorId out = {});
    TensorId exp_bf16(TensorId x, TensorId out = {});
    TensorId log_bf16(TensorId x, TensorId out = {});
    TensorId sqrt_bf16(TensorId x, TensorId out = {});
    TensorId rsqrt_bf16(TensorId x, TensorId out = {});
    TensorId abs_bf16(TensorId x, TensorId out = {});
    TensorId neg_bf16(TensorId x, TensorId out = {});
    TensorId clamp_bf16(TensorId x, float lo, float hi, TensorId out = {});
    TensorId scale_bf16(TensorId x, float alpha, float beta = 0.0f, TensorId out = {});
    TensorId sub_bf16(TensorId a, TensorId b, TensorId out = {});
    TensorId div_bf16(TensorId a, TensorId b, TensorId out = {});
    TensorId max_bf16(TensorId a, TensorId b, TensorId out = {});
    TensorId min_bf16(TensorId a, TensorId b, TensorId out = {});

    TensorId residual_add_f32(TensorId x, TensorId residual, TensorId out = {});
    TensorId mul_f32(TensorId a, TensorId b, TensorId out = {});
    TensorId bias_add_f32(TensorId x, TensorId bias, TensorId out = {});
    TensorId silu_f32(TensorId x, TensorId out = {});
    TensorId gelu_f32(TensorId x, TensorId out = {});
    TensorId gelu_erf_f32(TensorId x, TensorId out = {});
    TensorId relu_f32(TensorId x, TensorId out = {});
    TensorId sigmoid_f32(TensorId x, TensorId out = {});
    TensorId tanh_f32(TensorId x, TensorId out = {});
    TensorId exp_f32(TensorId x, TensorId out = {});
    TensorId log_f32(TensorId x, TensorId out = {});
    TensorId sqrt_f32(TensorId x, TensorId out = {});
    TensorId rsqrt_f32(TensorId x, TensorId out = {});
    TensorId abs_f32(TensorId x, TensorId out = {});
    TensorId neg_f32(TensorId x, TensorId out = {});
    TensorId clamp_f32(TensorId x, float lo, float hi, TensorId out = {});
    TensorId scale_f32(TensorId x, float alpha, float beta = 0.0f, TensorId out = {});
    TensorId sub_f32(TensorId a, TensorId b, TensorId out = {});
    TensorId div_f32(TensorId a, TensorId b, TensorId out = {});
    TensorId max_f32(TensorId a, TensorId b, TensorId out = {});
    TensorId min_f32(TensorId a, TensorId b, TensorId out = {});

    TensorId rmsnorm_f32(TensorId x, TensorId weight, float eps = 1e-5f,
                         TensorId out = {});
    TensorId softmax_f32(TensorId x, TensorId out = {});
    TensorId gemv_f32(TensorId a, TensorId x, TensorId out = {});

    // --- Normalization / Reduction / Tensor Glue Ops ---
    TensorId layernorm_bf16(TensorId x, TensorId weight = {}, TensorId bias = {},
                            float eps = 1e-5f, TensorId out = {});
    TensorId layernorm_f32(TensorId x, TensorId weight = {}, TensorId bias = {},
                           float eps = 1e-5f, TensorId out = {});
    TensorId groupnorm_bf16(TensorId x, int num_groups, TensorId weight = {},
                            TensorId bias = {}, float eps = 1e-5f, TensorId out = {});
    TensorId groupnorm_f32(TensorId x, int num_groups, TensorId weight = {},
                           TensorId bias = {}, float eps = 1e-5f, TensorId out = {});
    TensorId softmax_bf16(TensorId x, TensorId out = {});
    TensorId reduce_bf16(TensorId in, int axis, ReduceOp op, bool keepdim = false,
                         TensorId out = {});
    TensorId reduce_f32(TensorId in, int axis, ReduceOp op, bool keepdim = false,
                        TensorId out = {});
    TensorId transpose_2d(TensorId in, TensorId out = {});
    TensorId permute(TensorId in, const std::vector<int>& perm, TensorId out = {});
    TensorId cast_tensor(TensorId in, DType target_dtype, TensorId out = {});
    TensorId concat(const std::vector<TensorId>& inputs, int axis, TensorId out = {});

    // --- Vision / Audio Convolution, Pooling & Resampling Ops ---
    TensorId conv2d_bf16(TensorId input, TensorId weight, TensorId bias = {},
                         const Conv2dParams& params = {}, TensorId out = {});
    TensorId conv2d_f32(TensorId input, TensorId weight, TensorId bias = {},
                        const Conv2dParams& params = {}, TensorId out = {});
    TensorId conv1d_bf16(TensorId input, TensorId weight, TensorId bias = {},
                         const Conv1dParams& params = {}, TensorId out = {});
    TensorId conv1d_f32(TensorId input, TensorId weight, TensorId bias = {},
                        const Conv1dParams& params = {}, TensorId out = {});
    TensorId conv_transpose1d_bf16(TensorId input, TensorId weight, TensorId bias = {},
                                   const ConvTranspose1dParams& params = {}, TensorId out = {});
    TensorId conv_transpose1d_f32(TensorId input, TensorId weight, TensorId bias = {},
                                  const ConvTranspose1dParams& params = {}, TensorId out = {});
    TensorId conv_transpose2d_bf16(TensorId input, TensorId weight, TensorId bias = {},
                                   const ConvTranspose2dParams& params = {}, TensorId out = {});
    TensorId conv_transpose2d_f32(TensorId input, TensorId weight, TensorId bias = {},
                                  const ConvTranspose2dParams& params = {}, TensorId out = {});
    TensorId pool2d_bf16(TensorId input, const Pool2dParams& params, TensorId out = {});
    TensorId pool2d_f32(TensorId input, const Pool2dParams& params, TensorId out = {});
    TensorId resample2d_bf16(TensorId input, int out_h, int out_w,
                             ResampleMode mode, bool align_corners = false,
                             TensorId out = {});
    TensorId resample2d_f32(TensorId input, int out_h, int out_w,
                            ResampleMode mode, bool align_corners = false,
                            TensorId out = {});

    // --- FP16 (DType::F16) Operator Line ---
    TensorId gemm_f16(TensorId a, TensorId b, TensorId out = {},
                      EpilogueKind epi = EpilogueKind::None,
                      TensorId bias = {}, TensorId residual = {},
                      DType out_dtype = DType::F16);
    TensorId gemv_f16(TensorId w_nk, TensorId x, TensorId out = {});
    TensorId rmsnorm_f16(TensorId x, TensorId weight, float eps = 1e-6f, TensorId out = {});
    TensorId layernorm_f16(TensorId x, TensorId weight = {}, TensorId bias = {},
                           float eps = 1e-5f, TensorId out = {});
    TensorId softmax_f16(TensorId x, TensorId out = {});
    void rope_f16(TensorId q, TensorId k, int num_heads_q, int num_heads_kv,
                  int head_dim, int rotary_dim, int start_pos,
                  float theta = 1000000.0f);
    TensorId sdpa_decode_f16(TensorId q, TensorId k_cache, TensorId v_cache,
                             int num_heads, int num_kv_heads, int seq_len,
                             int max_seq_len = 0, float scale = 0.0f,
                             TensorId out = {});
    TensorId residual_add_f16(TensorId x, TensorId residual, TensorId out = {});
    TensorId mul_f16(TensorId a, TensorId b, TensorId out = {});
    TensorId bias_add_f16(TensorId x, TensorId bias, TensorId out = {});
    TensorId silu_f16(TensorId x, TensorId out = {});
    TensorId gelu_f16(TensorId x, TensorId out = {});

    // --- MoE Grouped GEMM & W8A16 / W8A8 Quantized Ops ---
    TensorId grouped_gemm_bf16(TensorId a, TensorId w, TensorId offsets,
                               TensorId out = {}, bool trans_b = true,
                               TensorId bias = {}, DType out_dtype = DType::BF16);
    TensorId gemv_w8a16_bf16(TensorId w_q, TensorId scales, TensorId x,
                             int group_size = 64, TensorId zero_points = {},
                             TensorId bias = {}, TensorId out = {},
                             DType out_dtype = DType::BF16);
    TensorId gemm_w8a16_bf16(TensorId a, TensorId w_q, TensorId scales,
                             int group_size = 64, TensorId zero_points = {},
                             TensorId bias = {}, TensorId out = {},
                             DType out_dtype = DType::BF16);
    TensorId gemm_w8a8_bf16(TensorId a_q, TensorId a_scales, TensorId w_q, TensorId w_scales,
                            TensorId bias = {}, TensorId out = {},
                            DType out_dtype = DType::BF16);

    // Dynamic control-block-driven vector step (zero-rebuild dynamic replay).
    TensorId dynamic_scale_step_f32(TensorId x, TensorId out = {});

    // Records a custom native Level Zero node as a strict fusion barrier.
    // Passes 1-2.5 never fuse or reorder across it; Pass 3 tracks liveness and
    // allocates DeviceArena storage for any virtual TensorIds in `inputs`/`outputs`;
    // Pass 4 resolves all pointers and invokes `callback(cmd_list, in_ptrs, out_ptrs)`.
    void custom_l0_node(const std::vector<TensorId>& inputs,
                        const std::vector<TensorId>& outputs,
                        CustomL0Callback callback,
                        std::string label = "custom_l0");

    // Metadata-aware variant of custom_l0_node(): Pass 4 invokes callback(CustomL0Context{...})
    // with Context& and full resolved TensorView descriptors for inputs and outputs.
    void custom_l0_node_ex(const std::vector<TensorId>& inputs,
                           const std::vector<TensorId>& outputs,
                           CustomL0CallbackEx callback,
                           std::string label = "custom_l0");

    // Compiles, fuses, assigns arena memory, and closes the native L0 Regular Command List.
    // Optional `dev_ts_pair` (2x uint64_t USM pointers) brackets lowered kernels with L0 global timestamps.
    ExecutableGraph compile(bool enable_fusion = true, bool enable_tier3_jit = true,
                            uint64_t* dev_ts_pair = nullptr);

    // Queries the resolved device pointer of a virtual tensor after compile().
    TensorView resolved_tensor(TensorId id) const;

private:
    enum class OpKind : uint16_t {
        GemmBF16,
        GemmBF16NT,
        GemmBF16Ext,
        BmmBF16,
        SwiGLUGemmBF16,
        GemmINT8,
        SdpaDecodeBF16,
        SdpaPrefillBF16,
        RmsNormBF16,
        FusedAddRmsNormBF16,
        RoPEBF16,
        GemvBF16,
        GemvNF4BF16,
        GemvNF4GateUpSwiGLUBF16,
        GemvINT4BF16,
        GemmNF4BF16,
        GemmINT4BF16,
        BiasAddBF16,
        SiLUBF16,
        MulBF16,
        ResidualAddBF16,
        GeluBF16,
        GeluErfBF16,
        ReLUBF16,
        SigmoidBF16,
        TanhBF16,
        ExpBF16,
        LogBF16,
        SqrtBF16,
        RsqrtBF16,
        AbsBF16,
        NegBF16,
        ClampBF16,
        ScaleBF16,
        SubBF16,
        DivBF16,
        MaxBF16,
        MinBF16,
        ResidualAddF32,
        MulF32,
        BiasAddF32,
        SiLUF32,
        GELUF32,
        GeluErfF32,
        ReLUF32,
        SigmoidF32,
        TanhF32,
        ExpF32,
        LogF32,
        SqrtF32,
        RsqrtF32,
        AbsF32,
        NegF32,
        ClampF32,
        ScaleF32,
        SubF32,
        DivF32,
        MaxF32,
        MinF32,
        RmsNormF32,
        FusedAddRmsNormF32,
        SoftmaxF32,
        GemvF32,
        LayerNormBF16,
        LayerNormF32,
        GroupNormBF16,
        GroupNormF32,
        SoftmaxBF16,
        ReduceBF16,
        ReduceF32,
        Transpose2D,
        Permute,
        CastTensor,
        Concat,
        Conv2dBF16,
        Conv2dF32,
        Conv1dBF16,
        Conv1dF32,
        ConvTranspose1dBF16,
        ConvTranspose1dF32,
        ConvTranspose2dBF16,
        ConvTranspose2dF32,
        Pool2dBF16,
        Pool2dF32,
        Resample2dBF16,
        Resample2dF32,
        GemmF16,
        GemvF16,
        RmsNormF16,
        FusedAddRmsNormF16,
        LayerNormF16,
        SoftmaxF16,
        RoPEF16,
        SdpaDecodeF16,
        ResidualAddF16,
        MulF16,
        BiasAddF16,
        SiLUF16,
        GELUF16,
        GroupedGemmBF16,
        GemvW8A16BF16,
        GemmW8A16BF16,
        GemmW8A8BF16,
        DynamicScaleStepF32,
        SwiGLUGemmPackedBF16,
        EmbeddingLookupBF16,
        DecodePrepareQkvBF16Ctrl,
        DecodePrepareQgkvPartialBF16Ctrl,
        GdnDecodeBF16Ctrl,
        SigmoidMulBF16,
        GemvBF16GateUpSwiGLU,
        SdpaDecodeBF16Ctrl,
        FusedGateUpSwiGLUBF16,
        GemmNF4GateUpSwiGLUBF16,
        EmbeddingLookupMlxAffineBF16,
        GemvMlxAffineBF16,
        GemvMlxAffineGateUpSwiGLUBF16,
        GemmMlxAffineBF16,
        ArgmaxBF16,
        CustomL0Node,
        Tier3FusedCluster,
    };

    struct TensorDesc {
        TensorView view;
        bool is_external = false;
        int first_use = -1;
        int last_use = -1;
        int consumer_count = 0;
        bool eliminated = false;
    };

    struct Tier3NodePayload {
        Tier3ClusterSpec spec;
        std::vector<TensorId> input_tids;
        std::vector<TensorId> output_tids;
    };

    struct CustomL0NodePayload {
        std::vector<TensorId> input_tids;
        std::vector<TensorId> output_tids;
        std::string label;
        CustomL0Callback callback;
        CustomL0CallbackEx callback_ex;
    };

    struct OpNode {
        OpKind kind;
        TensorId in0;
        TensorId in1;
        TensorId in2;
        TensorId in3;
        TensorId in4;
        TensorId out;
        EpilogueKind epilogue = EpilogueKind::None;
        ReduceOp reduce_op = ReduceOp::Sum;
        PoolKind pool_kind = PoolKind::Max;
        ResampleMode resample_mode = ResampleMode::Nearest;
        ActKind act_kind = ActKind::None;
        bool bflag0 = false;
        bool bflag1 = false;
        float eps = 1e-5f;
        float param0 = 0.0f;
        float param1 = 0.0f;
        int32_t iarg0 = 0;
        int32_t iarg1 = 0;
        int32_t iarg2 = 0;
        int32_t iarg3 = 0;
        int32_t iarg4 = 0;
        int32_t step_idx = 0;
        bool alive = true;
        void* host_ptr = nullptr;
        std::vector<TensorId> extra_ins;
        std::vector<int32_t> iparams;
        std::shared_ptr<Tier3NodePayload> tier3;
        std::shared_ptr<CustomL0NodePayload> custom_l0;
    };

    void ensure_not_compiled(const char* what) const;
    TensorId ensure_out_1d(TensorId out, int64_t n, DType dt);
    TensorId ensure_out_2d(TensorId out, int64_t rows, int64_t cols, DType dt);
    TensorId ensure_out_3d(TensorId out, int64_t d0, int64_t d1, int64_t d2, DType dt);
    TensorId ensure_out_4d(TensorId out, int64_t d0, int64_t d1, int64_t d2, int64_t d3, DType dt);
    TensorId ensure_out_like(TensorId out, const TensorView& like, DType dt);
    void run_fusion_passes(bool enable_tier3_jit, GraphStats& stats);
    void run_liveness_and_arena(std::vector<size_t>& alive_indices, GraphStats& stats);
    std::string lower_op_node(const OpNode& op, ze_command_list_handle_t cmd_list,
                              const GraphControl* d_ctrl, void* reduce_scratch_ptr);

    Context& ctx_;
    DeviceArena& arena_;
    std::vector<TensorDesc> tensors_;
    std::vector<OpNode> ops_;
    int32_t dynamic_step_counter_ = 0;
    bool compiled_ = false;
};

} // namespace aurex
