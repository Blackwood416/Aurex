#include "aurex/graph.hpp"
#include "internal/kernel_registry.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

namespace aurex {

namespace {
double steady_now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(
               clock::now().time_since_epoch())
        .count();
}

size_t align256(size_t n) noexcept {
    return (n + 255u) & ~size_t{255u};
}
} // namespace

// --- ExecutableGraph ---

ExecutableGraph::~ExecutableGraph() {
    if (cmd_list_) {
        (void)zeCommandListDestroy(cmd_list_);
        cmd_list_ = nullptr;
    }
    if (owns_ctrl_ && d_ctrl_ && ctx_) {
        (void)zeMemFree(ctx_->ze_context(), d_ctrl_);
        d_ctrl_ = nullptr;
    }
}

ExecutableGraph::ExecutableGraph(ExecutableGraph&& other) noexcept
    : ctx_(other.ctx_),
      cmd_list_(other.cmd_list_),
      d_ctrl_(other.d_ctrl_),
      owns_ctrl_(other.owns_ctrl_),
      stats_(std::move(other.stats_)) {
    other.ctx_ = nullptr;
    other.cmd_list_ = nullptr;
    other.d_ctrl_ = nullptr;
    other.owns_ctrl_ = false;
}

ExecutableGraph& ExecutableGraph::operator=(ExecutableGraph&& other) noexcept {
    if (this != &other) {
        if (cmd_list_) (void)zeCommandListDestroy(cmd_list_);
        if (owns_ctrl_ && d_ctrl_ && ctx_) {
            (void)zeMemFree(ctx_->ze_context(), d_ctrl_);
        }
        ctx_ = other.ctx_;
        cmd_list_ = other.cmd_list_;
        d_ctrl_ = other.d_ctrl_;
        owns_ctrl_ = other.owns_ctrl_;
        stats_ = std::move(other.stats_);
        other.ctx_ = nullptr;
        other.cmd_list_ = nullptr;
        other.d_ctrl_ = nullptr;
        other.owns_ctrl_ = false;
    }
    return *this;
}

void ExecutableGraph::replay(bool sync) {
    if (!ctx_ || !cmd_list_) {
        throw AurexException("Cannot replay empty ExecutableGraph");
    }
    ctx_->execute_command_list(cmd_list_, sync);
}

void ExecutableGraph::update_control(const GraphControl& ctrl) {
    if (!ctx_ || !d_ctrl_) {
        throw AurexException("ExecutableGraph has no control block");
    }
    ctx_->copy_sync(d_ctrl_, &ctrl, sizeof(GraphControl));
}

// --- GraphBuilder ---

GraphBuilder::GraphBuilder(Context& ctx, DeviceArena& arena)
    : ctx_(ctx), arena_(arena) {}

TensorId GraphBuilder::bind_external(const TensorView& view) {
    if (!view.valid()) {
        throw AurexException("GraphBuilder::bind_external requires valid TensorView");
    }
    TensorDesc desc;
    desc.view = view;
    desc.is_external = true;
    const int32_t id = static_cast<int32_t>(tensors_.size());
    tensors_.push_back(desc);
    return TensorId{id};
}

TensorId GraphBuilder::alloc_virtual_2d(int64_t rows, int64_t cols, DType dt) {
    TensorDesc desc;
    desc.view = TensorView::make_2d(nullptr, rows, cols, dt);
    desc.is_external = false;
    const int32_t id = static_cast<int32_t>(tensors_.size());
    tensors_.push_back(desc);
    return TensorId{id};
}

TensorId GraphBuilder::alloc_virtual_1d(int64_t n, DType dt) {
    TensorDesc desc;
    desc.view = TensorView::make_1d(nullptr, n, dt);
    desc.is_external = false;
    const int32_t id = static_cast<int32_t>(tensors_.size());
    tensors_.push_back(desc);
    return TensorId{id};
}

TensorId GraphBuilder::ensure_out_2d(TensorId out, int64_t rows, int64_t cols, DType dt) {
    if (out.valid()) return out;
    return alloc_virtual_2d(rows, cols, dt);
}

TensorId GraphBuilder::ensure_out_1d(TensorId out, int64_t n, DType dt) {
    if (out.valid()) return out;
    return alloc_virtual_1d(n, dt);
}

TensorId GraphBuilder::gemm_bf16(TensorId a, TensorId b, TensorId out,
                                 EpilogueKind epi, TensorId bias, TensorId residual) {
    const auto& va = tensors_.at(a.id).view;
    const auto& vb = tensors_.at(b.id).view;
    const int64_t M = va.shape[0];
    const int64_t N = vb.shape[1];
    out = ensure_out_2d(out, M, N, DType::BF16);

    OpNode node;
    node.kind = OpKind::GemmBF16;
    node.in0 = a;
    node.in1 = b;
    node.in2 = bias;
    node.in3 = residual;
    node.out = out;
    node.epilogue = epi;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gemm_int8(TensorId a, TensorId b, TensorId out,
                                 EpilogueKind epi, TensorId bias, TensorId residual) {
    const auto& va = tensors_.at(a.id).view;
    const auto& vb = tensors_.at(b.id).view;
    const int64_t M = va.shape[0];
    const int64_t N = vb.shape[1];
    out = ensure_out_2d(out, M, N, DType::I32);

    OpNode node;
    node.kind = OpKind::GemmINT8;
    node.in0 = a;
    node.in1 = b;
    node.in2 = bias;
    node.in3 = residual;
    node.out = out;
    node.epilogue = epi;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::bias_add_bf16(TensorId x, TensorId bias, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_2d(out, vx.shape[0], vx.shape[1], DType::BF16);
    OpNode node;
    node.kind = OpKind::BiasAddBF16;
    node.in0 = x;
    node.in1 = bias;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::silu_bf16(TensorId x, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_2d(out, vx.shape[0], vx.shape[1], DType::BF16);
    OpNode node;
    node.kind = OpKind::SiLUBF16;
    node.in0 = x;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::residual_add_bf16(TensorId x, TensorId residual, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_2d(out, vx.shape[0], vx.shape[1], DType::BF16);
    OpNode node;
    node.kind = OpKind::ResidualAddBF16;
    node.in0 = x;
    node.in1 = residual;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::residual_add_f32(TensorId x, TensorId residual, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_2d(out, vx.shape[0], vx.shape[1], DType::F32);
    OpNode node;
    node.kind = OpKind::ResidualAddF32;
    node.in0 = x;
    node.in1 = residual;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::rmsnorm_f32(TensorId x, TensorId weight, float eps, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_2d(out, vx.shape[0], vx.shape[1], DType::F32);
    OpNode node;
    node.kind = OpKind::RmsNormF32;
    node.in0 = x;
    node.in1 = weight;
    node.out = out;
    node.eps = eps;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::softmax_f32(TensorId x, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_2d(out, vx.shape[0], vx.shape[1], DType::F32);
    OpNode node;
    node.kind = OpKind::SoftmaxF32;
    node.in0 = x;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gemv_f32(TensorId a, TensorId x, TensorId out) {
    const auto& va = tensors_.at(a.id).view;
    out = ensure_out_1d(out, va.shape[0], DType::F32);
    OpNode node;
    node.kind = OpKind::GemvF32;
    node.in0 = a;
    node.in1 = x;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::dynamic_scale_step_f32(TensorId x, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    if (vx.ndim == 1) {
        out = ensure_out_1d(out, vx.shape[0], DType::F32);
    } else {
        out = ensure_out_2d(out, vx.shape[0], vx.shape[1], DType::F32);
    }
    OpNode node;
    node.kind = OpKind::DynamicScaleStepF32;
    node.in0 = x;
    node.out = out;
    node.step_idx = dynamic_step_counter_++;
    ops_.push_back(node);
    return out;
}

TensorView GraphBuilder::resolved_tensor(TensorId id) const {
    return tensors_.at(id.id).view;
}

ExecutableGraph GraphBuilder::compile(bool enable_fusion) {
    const double t0 = steady_now_us();

    GraphStats stats;
    stats.recorded_ops = ops_.size();

    // Count consumers of each tensor across recorded ops.
    auto recompute_consumers = [&]() {
        for (auto& td : tensors_) td.consumer_count = 0;
        for (const auto& op : ops_) {
            if (!op.alive) continue;
            if (op.in0.valid()) tensors_[op.in0.id].consumer_count++;
            if (op.in1.valid()) tensors_[op.in1.id].consumer_count++;
            if (op.in2.valid()) tensors_[op.in2.id].consumer_count++;
            if (op.in3.valid()) tensors_[op.in3.id].consumer_count++;
        }
    };
    recompute_consumers();

    // --- Pass 1 & 2: Automatic Epilogue Absorption + Domain-I Add+RMSNorm Fusion ---
    if (enable_fusion) {
        for (size_t i = 0; i < ops_.size(); ++i) {
            if (!ops_[i].alive) continue;

            // Pass 1: Absorb trailing Bias / SiLU / ResidualAdd into GemmBF16.
            if (ops_[i].kind == OpKind::GemmBF16) {
                bool changed = true;
                while (changed) {
                    changed = false;
                    TensorId cur_out = ops_[i].out;
                    // Only absorb if cur_out is an internal virtual tensor with single consumer.
                    if (tensors_[cur_out.id].is_external ||
                        tensors_[cur_out.id].consumer_count != 1) {
                        break;
                    }
                    // Find immediate next alive op consuming cur_out.
                    size_t next_idx = ops_.size();
                    for (size_t j = i + 1; j < ops_.size(); ++j) {
                        if (!ops_[j].alive) continue;
                        if (ops_[j].in0.id == cur_out.id || ops_[j].in1.id == cur_out.id) {
                            next_idx = j;
                            break;
                        }
                    }
                    if (next_idx >= ops_.size()) break;

                    auto& next = ops_[next_idx];
                    if (next.kind == OpKind::BiasAddBF16 && next.in0.id == cur_out.id &&
                        ops_[i].epilogue == EpilogueKind::None) {
                        ops_[i].epilogue = EpilogueKind::Bias;
                        ops_[i].in2 = next.in1;
                        ops_[i].out = next.out;
                        tensors_[cur_out.id].eliminated = true;
                        next.alive = false;
                        stats.absorbed_epilogues++;
                        changed = true;
                        recompute_consumers();
                    } else if (next.kind == OpKind::SiLUBF16 && next.in0.id == cur_out.id &&
                               (ops_[i].epilogue == EpilogueKind::None ||
                                ops_[i].epilogue == EpilogueKind::Bias)) {
                        ops_[i].epilogue = (ops_[i].epilogue == EpilogueKind::Bias)
                                               ? EpilogueKind::BiasSiLU
                                               : EpilogueKind::SiLU;
                        ops_[i].out = next.out;
                        tensors_[cur_out.id].eliminated = true;
                        next.alive = false;
                        stats.absorbed_epilogues++;
                        changed = true;
                        recompute_consumers();
                    } else if (next.kind == OpKind::ResidualAddBF16 &&
                               (next.in0.id == cur_out.id || next.in1.id == cur_out.id) &&
                               (ops_[i].epilogue == EpilogueKind::None ||
                                ops_[i].epilogue == EpilogueKind::Bias)) {
                        TensorId res_id =
                            (next.in0.id == cur_out.id) ? next.in1 : next.in0;
                        ops_[i].epilogue = (ops_[i].epilogue == EpilogueKind::Bias)
                                               ? EpilogueKind::BiasResidualAdd
                                               : EpilogueKind::ResidualAdd;
                        ops_[i].in3 = res_id;
                        ops_[i].out = next.out;
                        tensors_[cur_out.id].eliminated = true;
                        next.alive = false;
                        stats.absorbed_epilogues++;
                        changed = true;
                        recompute_consumers();
                    }
                }
            }

            // Pass 2: Fuse ResidualAddF32(x, r) -> RmsNormF32(sum, w) into FusedAddRmsNormF32.
            if (ops_[i].kind == OpKind::ResidualAddF32) {
                TensorId sum_id = ops_[i].out;
                // Even if sum_id is external or consumed later, FusedAddRmsNormF32 writes both sum and norm!
                // Fuse when the immediately following alive op is RmsNormF32(sum_id, weight).
                for (size_t j = i + 1; j < ops_.size(); ++j) {
                    if (!ops_[j].alive) continue;
                    if (ops_[j].kind == OpKind::RmsNormF32 &&
                        ops_[j].in0.id == sum_id.id) {
                        ops_[i].kind = OpKind::FusedAddRmsNormF32;
                        ops_[i].in2 = ops_[j].in1; // weight
                        ops_[i].in3 = sum_id;      // y_sum_out
                        ops_[i].out = ops_[j].out; // norm_out
                        ops_[i].eps = ops_[j].eps;
                        ops_[j].alive = false;
                        stats.fused_domain1_ops++;
                        recompute_consumers();
                    }
                    break;
                }
            }
        }
    }

    // --- Pass 3: Tensor Liveness Analysis + Arena Slot Reuse ---
    std::vector<size_t> alive_indices;
    for (size_t i = 0; i < ops_.size(); ++i) {
        if (ops_[i].alive) alive_indices.push_back(i);
    }

    for (auto& td : tensors_) {
        td.first_use = -1;
        td.last_use = -1;
    }
    auto mark_use = [&](TensorId tid, int step) {
        if (!tid.valid()) return;
        auto& td = tensors_[tid.id];
        if (td.first_use < 0) td.first_use = step;
        td.last_use = step;
    };

    for (int step = 0; step < static_cast<int>(alive_indices.size()); ++step) {
        const auto& op = ops_[alive_indices[step]];
        mark_use(op.in0, step);
        mark_use(op.in1, step);
        mark_use(op.in2, step);
        mark_use(op.in3, step);
        mark_use(op.out, step);
    }

    // Greedy interval-coloring allocator backed by caller's DeviceArena.
    struct ArenaSlot {
        void* ptr = nullptr;
        size_t size = 0;
        int free_after_step = -1;
    };
    std::vector<ArenaSlot> slots;
    const size_t arena_start_used = arena_.used();

    for (size_t tid = 0; tid < tensors_.size(); ++tid) {
        auto& td = tensors_[tid];
        if (td.is_external || td.eliminated || td.first_use < 0) continue;
        const size_t need = align256(td.view.nbytes());
        stats.arena_bytes_unshared += need;

        // Try reusing a dead slot that is large enough.
        int best_slot = -1;
        size_t best_waste = SIZE_MAX;
        for (int s = 0; s < static_cast<int>(slots.size()); ++s) {
            if (slots[s].free_after_step < td.first_use && slots[s].size >= need) {
                const size_t waste = slots[s].size - need;
                if (waste < best_waste) {
                    best_waste = waste;
                    best_slot = s;
                }
            }
        }
        if (best_slot >= 0) {
            td.view.data = slots[best_slot].ptr;
            slots[best_slot].free_after_step = td.last_use;
        } else {
            void* ptr = arena_.allocate(need, 256);
            td.view.data = ptr;
            slots.push_back(ArenaSlot{ptr, need, td.last_use});
        }
    }
    stats.arena_bytes_used = arena_.used() - arena_start_used;

    // --- Pass 4: Emit Native Level Zero Regular Command List + AppendBarrier ---
    ExecutableGraph exec;
    exec.ctx_ = &ctx_;

    // Allocate fixed-address GraphControl block if any dynamic node exists.
    bool needs_ctrl = false;
    for (size_t idx : alive_indices) {
        if (ops_[idx].kind == OpKind::DynamicScaleStepF32) {
            needs_ctrl = true;
            break;
        }
    }
    if (needs_ctrl) {
        ze_device_mem_alloc_desc_t mdesc{
            ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
        void* raw_ctrl = nullptr;
        ze_check(zeMemAllocDevice(ctx_.ze_context(), &mdesc, sizeof(GraphControl),
                                  64, ctx_.ze_device(), &raw_ctrl),
                 "zeMemAllocDevice(GraphControl)");
        exec.d_ctrl_ = static_cast<GraphControl*>(raw_ctrl);
        exec.owns_ctrl_ = true;
        GraphControl init_ctrl{};
        ctx_.copy_sync(exec.d_ctrl_, &init_ctrl, sizeof(GraphControl));
    }

    ze_command_list_desc_t cl_desc{
        ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx_.compute_ordinal(), 0};
    ze_check(zeCommandListCreate(ctx_.ze_context(), ctx_.ze_device(),
                                 &cl_desc, &exec.cmd_list_),
             "zeCommandListCreate(GraphBuilder)");

    for (size_t k = 0; k < alive_indices.size(); ++k) {
        const auto& op = ops_[alive_indices[k]];
        std::string label;
        switch (op.kind) {
            case OpKind::GemmBF16: {
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                const TensorView* r_ptr = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = detail::append_gemm_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view,
                    op.epilogue, b_ptr, r_ptr);
                break;
            }
            case OpKind::GemmINT8: {
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                const TensorView* r_ptr = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = detail::append_gemm_int8_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view,
                    op.epilogue, b_ptr, r_ptr);
                break;
            }
            case OpKind::BiasAddBF16:
                label = detail::append_bias_add_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::SiLUBF16:
                label = detail::append_silu_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.out.id].view);
                break;
            case OpKind::ResidualAddBF16:
                label = detail::append_residual_add_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::ResidualAddF32:
                label = detail::append_residual_add_f32_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::RmsNormF32:
                label = detail::append_rmsnorm_f32_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view, op.eps);
                break;
            case OpKind::FusedAddRmsNormF32:
                label = detail::append_fused_add_rmsnorm_f32_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.in3.id].view, tensors_[op.out.id].view, op.eps);
                break;
            case OpKind::SoftmaxF32:
                label = detail::append_softmax_f32_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.out.id].view);
                break;
            case OpKind::GemvF32:
                label = detail::append_gemv_f32_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::DynamicScaleStepF32:
                label = detail::append_dynamic_scale_step_f32_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.out.id].view, exec.d_ctrl_, op.step_idx);
                break;
        }
        stats.lowered_plan.push_back(std::move(label));
        if (k + 1 < alive_indices.size()) {
            // P14 (docs/100, C0352): AppendBarrier beats per-node zeEvent by ~2x inside Regular Lists.
            ze_check(zeCommandListAppendBarrier(exec.cmd_list_, nullptr, 0, nullptr),
                     "zeCommandListAppendBarrier");
        }
    }

    ze_check(zeCommandListClose(exec.cmd_list_), "zeCommandListClose");
    stats.lowered_kernels = alive_indices.size();
    stats.compile_us = steady_now_us() - t0;
    exec.stats_ = std::move(stats);
    return exec;
}

} // namespace aurex
