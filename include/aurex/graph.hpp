#pragma once

#include "aurex/context.hpp"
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
    size_t fused_domain1_ops = 0;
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

// Tier-1 Control-Plane Graph Recorder + Automatic Fusion Lowering Pass.
// Records logical ops with zero immediate GPU submission, then compile() executes:
//   Pass 1: Epilogue Absorption (GEMM -> Bias / SiLU / ResidualAdd -> single ESIMD kernel)
//   Pass 2: Domain-I Chain Fusion (ResidualAdd -> RMSNorm -> single DRAM-pass FusedAddRMSNorm)
//   Pass 3: Tensor Liveness Arena Allocation (memory reuse inside caller's DeviceArena)
//   Pass 4: Native L0 Regular Command List emission with zeCommandListAppendBarrier (no per-node zeEvent)
class GraphBuilder {
public:
    GraphBuilder(Context& ctx, DeviceArena& arena);

    // Registers an external device tensor (input, weight, or persistent output).
    TensorId bind_external(const TensorView& view);

    // Declares a virtual intermediate tensor allocated from the arena during compile().
    TensorId alloc_virtual_2d(int64_t rows, int64_t cols, DType dt);
    TensorId alloc_virtual_1d(int64_t n, DType dt);

    // Logical op recording APIs (returning destination TensorId for fluent chaining).
    TensorId gemm_bf16(TensorId a, TensorId b, TensorId out = {},
                       EpilogueKind epi = EpilogueKind::None,
                       TensorId bias = {}, TensorId residual = {});

    TensorId gemm_int8(TensorId a, TensorId b, TensorId out = {},
                       EpilogueKind epi = EpilogueKind::None,
                       TensorId bias = {}, TensorId residual = {});

    TensorId bias_add_bf16(TensorId x, TensorId bias, TensorId out = {});
    TensorId silu_bf16(TensorId x, TensorId out = {});
    TensorId residual_add_bf16(TensorId x, TensorId residual, TensorId out = {});
    TensorId residual_add_f32(TensorId x, TensorId residual, TensorId out = {});

    TensorId rmsnorm_f32(TensorId x, TensorId weight, float eps = 1e-5f,
                         TensorId out = {});
    TensorId softmax_f32(TensorId x, TensorId out = {});
    TensorId gemv_f32(TensorId a, TensorId x, TensorId out = {});

    // Dynamic control-block-driven vector step (demonstrating zero-rebuild dynamic replay).
    TensorId dynamic_scale_step_f32(TensorId x, TensorId out = {});

    // Compiles, fuses, assigns arena memory, and closes the native L0 Regular Command List.
    ExecutableGraph compile(bool enable_fusion = true);

    // Queries the resolved device pointer of a virtual tensor after compile().
    TensorView resolved_tensor(TensorId id) const;

private:
    enum class OpKind : uint8_t {
        GemmBF16,
        GemmINT8,
        BiasAddBF16,
        SiLUBF16,
        ResidualAddBF16,
        ResidualAddF32,
        RmsNormF32,
        FusedAddRmsNormF32,
        SoftmaxF32,
        GemvF32,
        DynamicScaleStepF32,
    };

    struct TensorDesc {
        TensorView view;
        bool is_external = false;
        int first_use = -1;
        int last_use = -1;
        int consumer_count = 0;
        bool eliminated = false;
    };

    struct OpNode {
        OpKind kind;
        TensorId in0;
        TensorId in1;
        TensorId in2; // bias or residual
        TensorId in3; // second epilogue input (residual when bias also present)
        TensorId out;
        EpilogueKind epilogue = EpilogueKind::None;
        float eps = 1e-5f;
        int32_t step_idx = 0;
        bool alive = true;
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
