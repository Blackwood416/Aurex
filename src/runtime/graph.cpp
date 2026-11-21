#include "aurex/graph.hpp"
#include "aurex/fusion.hpp"
#include "internal/kernel_registry.hpp"

#include <algorithm>
#include <chrono>
#include <unordered_map>
#include <unordered_set>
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
    out = ensure_out_2d(out, va.shape[0], vb.shape[1], DType::BF16);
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

TensorId GraphBuilder::swiglu_gemm_bf16(TensorId a, TensorId w_gate, TensorId w_up,
                                        TensorId out, TensorId bias_gate, TensorId bias_up) {
    const auto& va = tensors_.at(a.id).view;
    const auto& wg = tensors_.at(w_gate.id).view;
    out = ensure_out_2d(out, va.shape[0], wg.shape[1], DType::BF16);
    OpNode node;
    node.kind = OpKind::SwiGLUGemmBF16;
    node.in0 = a;
    node.in1 = w_gate;
    node.in2 = w_up;
    node.in3 = bias_gate;
    node.in4 = bias_up;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gemm_int8(TensorId a, TensorId b, TensorId out,
                                 EpilogueKind epi, TensorId bias, TensorId residual) {
    const auto& va = tensors_.at(a.id).view;
    const auto& vb = tensors_.at(b.id).view;
    out = ensure_out_2d(out, va.shape[0], vb.shape[1], DType::I32);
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

TensorId GraphBuilder::sdpa_decode_bf16(TensorId q, TensorId k_cache, TensorId v_cache,
                                        int num_heads, int num_kv_heads, int seq_len,
                                        int max_seq_len, float scale, TensorId out) {
    const auto& vq = tensors_.at(q.id).view;
    if (!out.valid()) {
        TensorDesc desc;
        desc.view = vq;
        desc.view.data = nullptr;
        desc.is_external = false;
        out = TensorId{static_cast<int32_t>(tensors_.size())};
        tensors_.push_back(desc);
    }
    OpNode node;
    node.kind = OpKind::SdpaDecodeBF16;
    node.in0 = q;
    node.in1 = k_cache;
    node.in2 = v_cache;
    node.out = out;
    node.iarg0 = num_heads;
    node.iarg1 = num_kv_heads;
    node.iarg2 = seq_len;
    node.iarg3 = max_seq_len;
    node.param0 = scale;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::sdpa_prefill_bf16(TensorId q, TensorId k, TensorId v,
                                         int num_heads, int num_kv_heads,
                                         int seq_len_q, int seq_len_kv,
                                         bool causal, int start_pos, int kv_stride,
                                         float scale, TensorId out) {
    const auto& vq = tensors_.at(q.id).view;
    out = ensure_out_2d(out, vq.shape[0], vq.shape[1], DType::BF16);
    OpNode node;
    node.kind = OpKind::SdpaPrefillBF16;
    node.in0 = q;
    node.in1 = k;
    node.in2 = v;
    node.out = out;
    node.iarg0 = num_heads;
    node.iarg1 = num_kv_heads;
    node.iarg2 = seq_len_q;
    node.iarg3 = seq_len_kv;
    node.iarg4 = kv_stride;
    node.step_idx = causal ? 1 : 0;
    node.param0 = scale;
    node.param1 = static_cast<float>(start_pos);
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::rmsnorm_bf16(TensorId x, TensorId weight, float eps, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_2d(out, vx.shape[0], vx.shape[1], DType::BF16);
    OpNode node;
    node.kind = OpKind::RmsNormBF16;
    node.in0 = x;
    node.in1 = weight;
    node.out = out;
    node.eps = eps;
    ops_.push_back(node);
    return out;
}

void GraphBuilder::rope_bf16(TensorId q, TensorId k, int num_heads_q, int num_heads_kv,
                             int head_dim, int rotary_dim, int start_pos, float theta) {
    OpNode node;
    node.kind = OpKind::RoPEBF16;
    node.in0 = q;
    node.in1 = k;
    node.out = q; // in-place on q (and k)
    node.iarg0 = num_heads_q;
    node.iarg1 = num_heads_kv;
    node.iarg2 = head_dim;
    node.iarg3 = rotary_dim;
    node.iarg4 = start_pos;
    node.param0 = theta;
    ops_.push_back(node);
}

TensorId GraphBuilder::gemv_bf16(TensorId w_nk, TensorId x, TensorId out) {
    const auto& vw = tensors_.at(w_nk.id).view;
    const auto& vx = tensors_.at(x.id).view;
    if (vx.ndim == 1) {
        out = ensure_out_1d(out, vw.shape[0], DType::BF16);
    } else {
        out = ensure_out_2d(out, vx.shape[0], vw.shape[0], DType::BF16);
    }
    OpNode node;
    node.kind = OpKind::GemvBF16;
    node.in0 = w_nk;
    node.in1 = x;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gemv_nf4_bf16(TensorId w_packed, TensorId absmax, TensorId x,
                                     int group_size, TensorId quant_map, TensorId out) {
    const auto& vw = tensors_.at(w_packed.id).view;
    const auto& vx = tensors_.at(x.id).view;
    out = (vx.ndim == 1) ? ensure_out_1d(out, vw.shape[0], DType::BF16)
                         : ensure_out_2d(out, vx.shape[0], vw.shape[0], DType::BF16);
    OpNode node;
    node.kind = OpKind::GemvNF4BF16;
    node.in0 = w_packed;
    node.in1 = absmax;
    node.in2 = x;
    node.in3 = quant_map;
    node.out = out;
    node.iarg0 = group_size;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gemv_int4_bf16(TensorId w_packed, TensorId scales, TensorId x,
                                      int group_size, TensorId out) {
    const auto& vw = tensors_.at(w_packed.id).view;
    const auto& vx = tensors_.at(x.id).view;
    out = (vx.ndim == 1) ? ensure_out_1d(out, vw.shape[0], DType::BF16)
                         : ensure_out_2d(out, vx.shape[0], vw.shape[0], DType::BF16);
    OpNode node;
    node.kind = OpKind::GemvINT4BF16;
    node.in0 = w_packed;
    node.in1 = scales;
    node.in2 = x;
    node.out = out;
    node.iarg0 = group_size;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gemm_nf4_bf16(TensorId a, TensorId w_packed, TensorId absmax,
                                     int group_size, TensorId quant_map, TensorId out) {
    const auto& va = tensors_.at(a.id).view;
    const auto& vw = tensors_.at(w_packed.id).view;
    out = ensure_out_2d(out, va.shape[0], vw.shape[0], DType::BF16);
    OpNode node;
    node.kind = OpKind::GemmNF4BF16;
    node.in0 = a;
    node.in1 = w_packed;
    node.in2 = absmax;
    node.in3 = quant_map;
    node.out = out;
    node.iarg0 = group_size;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gemm_int4_bf16(TensorId a, TensorId w_packed, TensorId scales,
                                      int group_size, TensorId out) {
    const auto& va = tensors_.at(a.id).view;
    const auto& vw = tensors_.at(w_packed.id).view;
    out = ensure_out_2d(out, va.shape[0], vw.shape[0], DType::BF16);
    OpNode node;
    node.kind = OpKind::GemmINT4BF16;
    node.in0 = a;
    node.in1 = w_packed;
    node.in2 = scales;
    node.out = out;
    node.iarg0 = group_size;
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

TensorId GraphBuilder::mul_bf16(TensorId a, TensorId b, TensorId out) {
    const auto& va = tensors_.at(a.id).view;
    out = ensure_out_2d(out, va.shape[0], va.shape[1], DType::BF16);
    OpNode node;
    node.kind = OpKind::MulBF16;
    node.in0 = a;
    node.in1 = b;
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

TensorId GraphBuilder::mul_f32(TensorId a, TensorId b, TensorId out) {
    const auto& va = tensors_.at(a.id).view;
    out = ensure_out_2d(out, va.shape[0], va.shape[1], DType::F32);
    OpNode node;
    node.kind = OpKind::MulF32;
    node.in0 = a;
    node.in1 = b;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::bias_add_f32(TensorId x, TensorId bias, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_2d(out, vx.shape[0], vx.shape[1], DType::F32);
    OpNode node;
    node.kind = OpKind::BiasAddF32;
    node.in0 = x;
    node.in1 = bias;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::silu_f32(TensorId x, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_2d(out, vx.shape[0], vx.shape[1], DType::F32);
    OpNode node;
    node.kind = OpKind::SiLUF32;
    node.in0 = x;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gelu_f32(TensorId x, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_2d(out, vx.shape[0], vx.shape[1], DType::F32);
    OpNode node;
    node.kind = OpKind::GELUF32;
    node.in0 = x;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::scale_f32(TensorId x, float alpha, float beta, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_2d(out, vx.shape[0], vx.shape[1], DType::F32);
    OpNode node;
    node.kind = OpKind::ScaleF32;
    node.in0 = x;
    node.out = out;
    node.param0 = alpha;
    node.param1 = beta;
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

ExecutableGraph GraphBuilder::compile(bool enable_fusion, bool enable_tier3_jit) {
    const double t0 = steady_now_us();

    GraphStats stats;
    stats.recorded_ops = ops_.size();

    auto recompute_consumers = [&]() {
        for (auto& td : tensors_) td.consumer_count = 0;
        for (const auto& op : ops_) {
            if (!op.alive) continue;
            if (op.kind == OpKind::Tier3FusedCluster && op.tier3) {
                for (auto tid : op.tier3->input_tids) {
                    if (tid.valid()) tensors_[tid.id].consumer_count++;
                }
                continue;
            }
            if (op.in0.valid()) tensors_[op.in0.id].consumer_count++;
            if (op.in1.valid()) tensors_[op.in1.id].consumer_count++;
            if (op.in2.valid()) tensors_[op.in2.id].consumer_count++;
            if (op.in3.valid()) tensors_[op.in3.id].consumer_count++;
            if (op.in4.valid()) tensors_[op.in4.id].consumer_count++;
        }
    };
    recompute_consumers();

    // --- Pass 1: Epilogue Absorption + Horizontal Dual-Tile SwiGLU GEMM Fusion ---
    if (enable_fusion) {
        for (size_t i = 0; i < ops_.size(); ++i) {
            if (!ops_[i].alive) continue;

            // 1a. Absorb trailing Bias / SiLU / ResidualAdd into GemmBF16.
            if (ops_[i].kind == OpKind::GemmBF16) {
                bool changed = true;
                while (changed) {
                    changed = false;
                    TensorId cur_out = ops_[i].out;
                    if (tensors_[cur_out.id].is_external ||
                        tensors_[cur_out.id].consumer_count != 1) {
                        break;
                    }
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
                        TensorId res_id = (next.in0.id == cur_out.id) ? next.in1 : next.in0;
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
        }

        // 1b. Horizontal Dual-Tile SwiGLU Fusion:
        // Recognizes GemmBF16[SiLU/BiasSiLU](X, W_gate) + GemmBF16[None/Bias](X, W_up) -> MulBF16 -> single SwiGLUGemmBF16!
        for (size_t m = 0; m < ops_.size(); ++m) {
            if (!ops_[m].alive || ops_[m].kind != OpKind::MulBF16) continue;
            TensorId lhs = ops_[m].in0;
            TensorId rhs = ops_[m].in1;
            if (tensors_[lhs.id].is_external || tensors_[rhs.id].is_external ||
                tensors_[lhs.id].consumer_count != 1 || tensors_[rhs.id].consumer_count != 1) {
                continue;
            }
            int idx_a = -1, idx_b = -1;
            for (size_t j = 0; j < m; ++j) {
                if (!ops_[j].alive || ops_[j].kind != OpKind::GemmBF16) continue;
                if (ops_[j].out.id == lhs.id) idx_a = static_cast<int>(j);
                if (ops_[j].out.id == rhs.id) idx_b = static_cast<int>(j);
            }
            if (idx_a < 0 || idx_b < 0 || idx_a == idx_b) continue;

            // Identify which branch has SiLU (gate) and which has None/Bias (up).
            int gate_idx = -1, up_idx = -1;
            auto is_gate_epi = [](EpilogueKind e) {
                return e == EpilogueKind::SiLU || e == EpilogueKind::BiasSiLU;
            };
            auto is_up_epi = [](EpilogueKind e) {
                return e == EpilogueKind::None || e == EpilogueKind::Bias;
            };
            if (is_gate_epi(ops_[idx_a].epilogue) && is_up_epi(ops_[idx_b].epilogue)) {
                gate_idx = idx_a;
                up_idx = idx_b;
            } else if (is_gate_epi(ops_[idx_b].epilogue) && is_up_epi(ops_[idx_a].epilogue)) {
                gate_idx = idx_b;
                up_idx = idx_a;
            } else {
                continue;
            }
            // Must share the exact same input X and RowMajor weights with matching bias presence.
            if (ops_[gate_idx].in0.id != ops_[up_idx].in0.id) continue;
            if (tensors_[ops_[gate_idx].in1.id].view.layout != BLayout::RowMajor ||
                tensors_[ops_[up_idx].in1.id].view.layout != BLayout::RowMajor) {
                continue;
            }
            const bool gate_bias = (ops_[gate_idx].epilogue == EpilogueKind::BiasSiLU);
            const bool up_bias = (ops_[up_idx].epilogue == EpilogueKind::Bias);
            if (gate_bias != up_bias) continue;

            // Fuse into the later position (mul node) so all dependencies are already ready.
            tensors_[ops_[gate_idx].out.id].eliminated = true;
            tensors_[ops_[up_idx].out.id].eliminated = true;
            ops_[m].kind = OpKind::SwiGLUGemmBF16;
            ops_[m].in0 = ops_[gate_idx].in0;
            ops_[m].in1 = ops_[gate_idx].in1; // W_gate
            ops_[m].in2 = ops_[up_idx].in1;   // W_up
            ops_[m].in3 = gate_bias ? ops_[gate_idx].in2 : TensorId{};
            ops_[m].in4 = up_bias ? ops_[up_idx].in2 : TensorId{};
            ops_[gate_idx].alive = false;
            ops_[up_idx].alive = false;
            stats.fused_swiglu_ops++;
            recompute_consumers();
        }

        // --- Pass 2: Hand-Tuned Domain-I Add + RMSNorm Fusion (F32 & BF16) ---
        for (size_t i = 0; i < ops_.size(); ++i) {
            if (!ops_[i].alive) continue;
            if (ops_[i].kind == OpKind::ResidualAddF32) {
                TensorId sum_id = ops_[i].out;
                for (size_t j = i + 1; j < ops_.size(); ++j) {
                    if (!ops_[j].alive) continue;
                    if (ops_[j].kind == OpKind::RmsNormF32 && ops_[j].in0.id == sum_id.id) {
                        ops_[i].kind = OpKind::FusedAddRmsNormF32;
                        ops_[i].in2 = ops_[j].in1;
                        ops_[i].in3 = sum_id;
                        ops_[i].out = ops_[j].out;
                        ops_[i].eps = ops_[j].eps;
                        ops_[j].alive = false;
                        stats.fused_domain1_ops++;
                        recompute_consumers();
                    }
                    break;
                }
            } else if (ops_[i].kind == OpKind::ResidualAddBF16) {
                TensorId sum_id = ops_[i].out;
                for (size_t j = i + 1; j < ops_.size(); ++j) {
                    if (!ops_[j].alive) continue;
                    if (ops_[j].kind == OpKind::RmsNormBF16 && ops_[j].in0.id == sum_id.id) {
                        ops_[i].kind = OpKind::FusedAddRmsNormBF16;
                        ops_[i].in2 = ops_[j].in1;
                        ops_[i].in3 = sum_id;
                        ops_[i].out = ops_[j].out;
                        ops_[i].eps = ops_[j].eps;
                        ops_[j].alive = false;
                        stats.fused_domain1_ops++;
                        recompute_consumers();
                    }
                    break;
                }
            }
        }

        // --- Pass 2.5: Tier-3 Generic Domain-I DAG Fusion (OpenCL-C/SPIR-V + disk cache) ---
        if (enable_tier3_jit) {
            auto to_tier3_kind = [](OpKind k, bool& is_reduction, bool& in1_broadcast) -> int {
                is_reduction = false;
                in1_broadcast = false;
                switch (k) {
                    case OpKind::ResidualAddF32:
                    case OpKind::ResidualAddBF16:
                        return static_cast<int>(Tier3OpKind::Add);
                    case OpKind::MulF32:
                    case OpKind::MulBF16:
                        return static_cast<int>(Tier3OpKind::Mul);
                    case OpKind::BiasAddF32:
                    case OpKind::BiasAddBF16:
                        in1_broadcast = true;
                        return static_cast<int>(Tier3OpKind::BiasAdd);
                    case OpKind::SiLUF32:
                    case OpKind::SiLUBF16:
                        return static_cast<int>(Tier3OpKind::SiLU);
                    case OpKind::GELUF32:
                        return static_cast<int>(Tier3OpKind::GELU);
                    case OpKind::ScaleF32:
                        return static_cast<int>(Tier3OpKind::Scale);
                    case OpKind::RmsNormF32:
                    case OpKind::RmsNormBF16:
                        is_reduction = true;
                        in1_broadcast = true;
                        return static_cast<int>(Tier3OpKind::RmsNorm);
                    case OpKind::SoftmaxF32:
                        is_reduction = true;
                        return static_cast<int>(Tier3OpKind::Softmax);
                    default:
                        return -1;
                }
            };

            size_t i = 0;
            while (i < ops_.size()) {
                if (!ops_[i].alive) {
                    ++i;
                    continue;
                }
                bool is_red0 = false, bcast0 = false;
                int tk0 = to_tier3_kind(ops_[i].kind, is_red0, bcast0);
                // Only start a cluster on a pointwise 2D op (a standalone reduction needs no JIT).
                if (tk0 < 0 || is_red0 || tensors_[ops_[i].out.id].view.ndim != 2) {
                    ++i;
                    continue;
                }
                const int64_t c_rows = tensors_[ops_[i].out.id].view.shape[0];
                const int64_t c_cols = tensors_[ops_[i].out.id].view.shape[1];

                std::vector<size_t> cluster_ops = {i};
                std::unordered_set<int32_t> produced_in_cluster = {ops_[i].out.id};
                bool cluster_has_red = false;
                Tier3OpKind cluster_red_kind = Tier3OpKind::RmsNorm;

                size_t j = i + 1;
                while (j < ops_.size()) {
                    if (!ops_[j].alive) {
                        ++j;
                        continue;
                    }
                    bool is_red = false, bcast = false;
                    int tk = to_tier3_kind(ops_[j].kind, is_red, bcast);
                    if (tk < 0) break;
                    const auto& ov = tensors_[ops_[j].out.id].view;
                    if (ov.ndim != 2 || ov.shape[0] != c_rows || ov.shape[1] != c_cols) break;

                    // Must consume at least one tensor produced inside this cluster to form a connected DAG.
                    bool connected = produced_in_cluster.count(ops_[j].in0.id) > 0 ||
                                     (ops_[j].in1.valid() && produced_in_cluster.count(ops_[j].in1.id) > 0);
                    if (!connected) break;

                    cluster_ops.push_back(j);
                    produced_in_cluster.insert(ops_[j].out.id);
                    ++j;
                    if (is_red) {
                        cluster_has_red = true;
                        cluster_red_kind = static_cast<Tier3OpKind>(tk);
                        break; // Trailing reduction terminates this Domain-I cluster.
                    }
                }

                if (cluster_ops.size() >= 2) {
                    // Count how many consumers of each produced tensor exist OUTSIDE this cluster.
                    std::unordered_set<size_t> cluster_op_set(cluster_ops.begin(), cluster_ops.end());
                    std::unordered_map<int32_t, int> external_uses;
                    for (size_t k = 0; k < ops_.size(); ++k) {
                        if (!ops_[k].alive || cluster_op_set.count(k)) continue;
                        const auto& op = ops_[k];
                        auto bump = [&](TensorId tid) {
                            if (tid.valid() && produced_in_cluster.count(tid.id)) {
                                external_uses[tid.id]++;
                            }
                        };
                        if (op.kind == OpKind::Tier3FusedCluster && op.tier3) {
                            for (auto tid : op.tier3->input_tids) bump(tid);
                        } else {
                            bump(op.in0); bump(op.in1); bump(op.in2); bump(op.in3); bump(op.in4);
                        }
                    }

                    auto payload = std::make_shared<Tier3NodePayload>();
                    payload->spec.rows = c_rows;
                    payload->spec.cols = c_cols;
                    payload->spec.has_row_reduction = cluster_has_red;
                    payload->spec.reduction_kind = cluster_red_kind;

                    std::unordered_map<int32_t, int32_t> tid_to_vid;
                    auto get_or_add_val = [&](TensorId tid, bool is_in, bool is_out, bool is_1d) -> int32_t {
                        auto it = tid_to_vid.find(tid.id);
                        if (it != tid_to_vid.end()) {
                            auto& vs = payload->spec.values[it->second];
                            if (is_out) vs.is_output = true;
                            if (is_1d) vs.is_1d_broadcast = true;
                            return it->second;
                        }
                        int32_t vid = static_cast<int32_t>(payload->spec.values.size());
                        Tier3ValueSpec vs;
                        vs.dtype = tensors_[tid.id].view.dtype;
                        vs.is_input = is_in;
                        vs.is_output = is_out;
                        vs.is_1d_broadcast = is_1d;
                        payload->spec.values.push_back(vs);
                        tid_to_vid[tid.id] = vid;
                        return vid;
                    };

                    for (size_t op_idx : cluster_ops) {
                        const auto& op = ops_[op_idx];
                        bool is_red = false, bcast = false;
                        int tk = to_tier3_kind(op.kind, is_red, bcast);
                        Tier3NodeSpec nd;
                        nd.kind = static_cast<Tier3OpKind>(tk);
                        nd.in0 = get_or_add_val(op.in0, produced_in_cluster.count(op.in0.id) == 0, false, false);
                        if (op.in1.valid()) {
                            nd.in1 = get_or_add_val(op.in1, produced_in_cluster.count(op.in1.id) == 0, false, bcast);
                        }
                        const bool is_last_op = (op_idx == cluster_ops.back());
                        const bool needs_materialize =
                            is_last_op || tensors_[op.out.id].is_external || external_uses[op.out.id] > 0;
                        nd.out = get_or_add_val(op.out, false, needs_materialize, false);
                        if (nd.kind == Tier3OpKind::Scale) {
                            nd.param0 = op.param0;
                            nd.param1 = op.param1;
                        } else if (nd.kind == Tier3OpKind::RmsNorm) {
                            nd.param0 = op.eps;
                        }
                        payload->spec.nodes.push_back(nd);
                        if (!needs_materialize) {
                            tensors_[op.out.id].eliminated = true;
                        }
                    }

                    // Populate ordered input_tids / output_tids matching value index order in codegen.
                    std::vector<int32_t> vid_to_tid(payload->spec.values.size(), -1);
                    for (const auto& kv : tid_to_vid) vid_to_tid[kv.second] = kv.first;
                    for (size_t vid = 0; vid < payload->spec.values.size(); ++vid) {
                        if (payload->spec.values[vid].is_input) {
                            payload->input_tids.push_back(TensorId{vid_to_tid[vid]});
                        }
                        if (payload->spec.values[vid].is_output) {
                            payload->output_tids.push_back(TensorId{vid_to_tid[vid]});
                        }
                    }

                    // Replace the first op in cluster with Tier3FusedCluster and kill the rest.
                    const size_t head = cluster_ops.front();
                    ops_[head].kind = OpKind::Tier3FusedCluster;
                    ops_[head].in0 = {};
                    ops_[head].in1 = {};
                    ops_[head].in2 = {};
                    ops_[head].in3 = {};
                    ops_[head].in4 = {};
                    ops_[head].out = ops_[cluster_ops.back()].out;
                    ops_[head].tier3 = std::move(payload);
                    for (size_t k = 1; k < cluster_ops.size(); ++k) {
                        ops_[cluster_ops[k]].alive = false;
                    }
                    stats.tier3_fused_clusters++;
                    stats.tier3_eliminated_ops += (cluster_ops.size() - 1);
                    recompute_consumers();
                    i = j;
                } else {
                    ++i;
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
        if (op.kind == OpKind::Tier3FusedCluster && op.tier3) {
            for (auto tid : op.tier3->input_tids) mark_use(tid, step);
            for (auto tid : op.tier3->output_tids) mark_use(tid, step);
        } else {
            mark_use(op.in0, step);
            mark_use(op.in1, step);
            mark_use(op.in2, step);
            mark_use(op.in3, step);
            mark_use(op.in4, step);
            mark_use(op.out, step);
        }
    }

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
            case OpKind::SwiGLUGemmBF16: {
                const TensorView* bg = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                const TensorView* bu = op.in4.valid() ? &tensors_[op.in4.id].view : nullptr;
                label = detail::append_swiglu_gemm_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, bg, bu);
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
            case OpKind::SdpaDecodeBF16:
                label = detail::append_sdpa_decode_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, op.iarg0, op.iarg1, op.iarg2, op.iarg3, op.param0);
                break;
            case OpKind::SdpaPrefillBF16:
                label = detail::append_sdpa_prefill_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, op.iarg0, op.iarg1, op.iarg2, op.iarg3,
                    op.step_idx != 0, static_cast<int>(op.param1), op.iarg4, op.param0);
                break;
            case OpKind::RmsNormBF16:
                label = detail::append_rmsnorm_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view, op.eps);
                break;
            case OpKind::FusedAddRmsNormBF16:
                label = detail::append_fused_add_rmsnorm_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.in3.id].view, tensors_[op.out.id].view, op.eps);
                break;
            case OpKind::RoPEBF16: {
                const TensorView* k_ptr = op.in1.valid() ? &tensors_[op.in1.id].view : nullptr;
                label = detail::append_rope_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view, k_ptr,
                    op.iarg0, op.iarg1, op.iarg2, op.iarg3, op.iarg4, op.param0);
                break;
            }
            case OpKind::GemvBF16:
                label = detail::append_gemv_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::GemvNF4BF16: {
                const TensorView* qm = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = detail::append_gemv_nf4_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, op.iarg0, qm);
                break;
            }
            case OpKind::GemvINT4BF16:
                label = detail::append_gemv_int4_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, op.iarg0);
                break;
            case OpKind::GemmNF4BF16: {
                const TensorView* qm = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = detail::append_gemm_nf4_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, op.iarg0, qm);
                break;
            }
            case OpKind::GemmINT4BF16:
                label = detail::append_gemm_int4_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, op.iarg0);
                break;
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
            case OpKind::MulBF16:
                label = detail::append_mul_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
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
            case OpKind::MulF32:
                label = detail::append_mul_f32_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::BiasAddF32:
                label = detail::append_bias_add_f32_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::SiLUF32:
                label = detail::append_silu_f32_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.out.id].view);
                break;
            case OpKind::GELUF32:
                label = detail::append_gelu_f32_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.out.id].view);
                break;
            case OpKind::ScaleF32:
                label = detail::append_scale_f32_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    op.param0, op.param1, tensors_[op.out.id].view);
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
            case OpKind::Tier3FusedCluster: {
                auto& compiler = ctx_.tier3_compiler();
                const auto& compiled = compiler.compile_or_load(op.tier3->spec);
                std::vector<void*> in_ptrs, out_ptrs;
                for (auto tid : op.tier3->input_tids) in_ptrs.push_back(tensors_[tid.id].view.data);
                for (auto tid : op.tier3->output_tids) out_ptrs.push_back(tensors_[tid.id].view.data);
                compiler.append_to_command_list(
                    exec.cmd_list_, compiled, in_ptrs, out_ptrs,
                    op.tier3->spec.rows, op.tier3->spec.cols);
                label = "tier3_ocl_fused[" + std::to_string(op.tier3->spec.nodes.size()) +
                        "ops," + compiled.hash_hex.substr(0, 8) + "]";
                break;
            }
        }
        stats.lowered_plan.push_back(std::move(label));
        if (k + 1 < alive_indices.size()) {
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
