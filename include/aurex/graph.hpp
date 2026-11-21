#pragma once

#include "aurex/context.hpp"
#include "aurex/fusion.hpp"
#include "aurex/memory.hpp"
#include "aurex/types.hpp"

#include <level_zero/ze_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace aurex {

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
    TensorId alloc_virtual_2d(int64_t rows, int64_t cols, DType dt);
    TensorId alloc_virtual_1d(int64_t n, DType dt);

    // --- Domain-II Matrix Ops ---
    TensorId gemm_bf16(TensorId a, TensorId b, TensorId out = {},
                       EpilogueKind epi = EpilogueKind::None,
                       TensorId bias = {}, TensorId residual = {});

    TensorId swiglu_gemm_bf16(TensorId a, TensorId w_gate, TensorId w_up,
                              TensorId out = {}, TensorId bias_gate = {},
                              TensorId bias_up = {});

    TensorId gemm_int8(TensorId a, TensorId b, TensorId out = {},
                       EpilogueKind epi = EpilogueKind::None,
                       TensorId bias = {}, TensorId residual = {});

    // --- Direction A Ops ---
    TensorId sdpa_decode_bf16(TensorId q, TensorId k_cache, TensorId v_cache,
                              int num_heads, int num_kv_heads, int seq_len,
                              int max_seq_len = 0, float scale = 0.0f,
                              TensorId out = {});

    TensorId sdpa_prefill_bf16(TensorId q, TensorId k, TensorId v,
                               int num_heads, int num_kv_heads,
                               int seq_len_q, int seq_len_kv,
                               bool causal = true, int start_pos = 0,
                               int kv_stride = 0, float scale = 0.0f,
                               TensorId out = {});

    TensorId rmsnorm_bf16(TensorId x, TensorId weight, float eps = 1e-6f,
                          TensorId out = {});

    void rope_bf16(TensorId q, TensorId k, int num_heads_q, int num_heads_kv,
                   int head_dim, int rotary_dim, int start_pos,
                   float theta = 1000000.0f);

    TensorId gemv_bf16(TensorId w_nk, TensorId x, TensorId out = {});

    TensorId gemv_nf4_bf16(TensorId w_packed, TensorId absmax, TensorId x,
                           int group_size = 64, TensorId quant_map = {},
                           TensorId out = {});

    TensorId gemv_int4_bf16(TensorId w_packed, TensorId scales, TensorId x,
                            int group_size = 64, TensorId out = {});

    TensorId gemm_nf4_bf16(TensorId a, TensorId w_packed, TensorId absmax,
                           int group_size = 64, TensorId quant_map = {},
                           TensorId out = {});

    TensorId gemm_int4_bf16(TensorId a, TensorId w_packed, TensorId scales,
                            int group_size = 64, TensorId out = {});

    // --- Domain-I Pointwise / Reduction Ops (eligible for Tier-2 & Tier-3 Fusion) ---
    TensorId bias_add_bf16(TensorId x, TensorId bias, TensorId out = {});
    TensorId silu_bf16(TensorId x, TensorId out = {});
    TensorId mul_bf16(TensorId a, TensorId b, TensorId out = {});
    TensorId residual_add_bf16(TensorId x, TensorId residual, TensorId out = {});

    TensorId residual_add_f32(TensorId x, TensorId residual, TensorId out = {});
    TensorId mul_f32(TensorId a, TensorId b, TensorId out = {});
    TensorId bias_add_f32(TensorId x, TensorId bias, TensorId out = {});
    TensorId silu_f32(TensorId x, TensorId out = {});
    TensorId gelu_f32(TensorId x, TensorId out = {});
    TensorId scale_f32(TensorId x, float alpha, float beta = 0.0f, TensorId out = {});

    TensorId rmsnorm_f32(TensorId x, TensorId weight, float eps = 1e-5f,
                         TensorId out = {});
    TensorId softmax_f32(TensorId x, TensorId out = {});
    TensorId gemv_f32(TensorId a, TensorId x, TensorId out = {});

    // Dynamic control-block-driven vector step (zero-rebuild dynamic replay).
    TensorId dynamic_scale_step_f32(TensorId x, TensorId out = {});

    // Compiles, fuses, assigns arena memory, and closes the native L0 Regular Command List.
    ExecutableGraph compile(bool enable_fusion = true, bool enable_tier3_jit = true);

    // Queries the resolved device pointer of a virtual tensor after compile().
    TensorView resolved_tensor(TensorId id) const;

private:
    enum class OpKind : uint8_t {
        GemmBF16,
        SwiGLUGemmBF16,
        GemmINT8,
        SdpaDecodeBF16,
        SdpaPrefillBF16,
        RmsNormBF16,
        FusedAddRmsNormBF16,
        RoPEBF16,
        GemvBF16,
        GemvNF4BF16,
        GemvINT4BF16,
        GemmNF4BF16,
        GemmINT4BF16,
        BiasAddBF16,
        SiLUBF16,
        MulBF16,
        ResidualAddBF16,
        ResidualAddF32,
        MulF32,
        BiasAddF32,
        SiLUF32,
        GELUF32,
        ScaleF32,
        RmsNormF32,
        FusedAddRmsNormF32,
        SoftmaxF32,
        GemvF32,
        DynamicScaleStepF32,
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

    struct OpNode {
        OpKind kind;
        TensorId in0;
        TensorId in1;
        TensorId in2;
        TensorId in3;
        TensorId in4;
        TensorId out;
        EpilogueKind epilogue = EpilogueKind::None;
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
        std::shared_ptr<Tier3NodePayload> tier3;
    };

    TensorId ensure_out_2d(TensorId out, int64_t rows, int64_t cols, DType dt);
    TensorId ensure_out_1d(TensorId out, int64_t n, DType dt);

    Context& ctx_;
    DeviceArena& arena_;
    std::vector<TensorDesc> tensors_;
    std::vector<OpNode> ops_;
    int32_t dynamic_step_counter_ = 0;
};

} // namespace aurex
