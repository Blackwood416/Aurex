#include "aurex/graph.hpp"
#include "aurex/fusion.hpp"
#include "aurex/ops.hpp"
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
    if (pending_async_ && ctx_) {
        try {
            ctx_->sync_compute();
        } catch (...) {
        }
        pending_async_ = false;
    }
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
      pending_async_(other.pending_async_),
      stats_(std::move(other.stats_)) {
    other.ctx_ = nullptr;
    other.cmd_list_ = nullptr;
    other.d_ctrl_ = nullptr;
    other.owns_ctrl_ = false;
    other.pending_async_ = false;
}

ExecutableGraph& ExecutableGraph::operator=(ExecutableGraph&& other) noexcept {
    if (this != &other) {
        if (pending_async_ && ctx_) {
            try {
                ctx_->sync_compute();
            } catch (...) {
            }
            pending_async_ = false;
        }
        if (cmd_list_) (void)zeCommandListDestroy(cmd_list_);
        if (owns_ctrl_ && d_ctrl_ && ctx_) {
            (void)zeMemFree(ctx_->ze_context(), d_ctrl_);
        }
        ctx_ = other.ctx_;
        cmd_list_ = other.cmd_list_;
        d_ctrl_ = other.d_ctrl_;
        owns_ctrl_ = other.owns_ctrl_;
        pending_async_ = other.pending_async_;
        stats_ = std::move(other.stats_);
        other.ctx_ = nullptr;
        other.cmd_list_ = nullptr;
        other.d_ctrl_ = nullptr;
        other.owns_ctrl_ = false;
        other.pending_async_ = false;
    }
    return *this;
}

void ExecutableGraph::replay(bool sync) {
    if (!ctx_ || !cmd_list_) {
        throw AurexException("Cannot replay empty ExecutableGraph");
    }
    // Mark in-flight before submission so a failing sync still drains in ~ExecutableGraph().
    pending_async_ = true;
    ctx_->execute_command_list(cmd_list_, sync);
    if (sync) {
        pending_async_ = false;
    }
}

void ExecutableGraph::update_control(const GraphControl& ctrl) {
    if (!ctx_ || !d_ctrl_) {
        throw AurexException("ExecutableGraph has no control block");
    }
    if (pending_async_) {
        ctx_->sync_compute();
        pending_async_ = false;
    }
    ctx_->copy_sync(d_ctrl_, &ctrl, sizeof(GraphControl));
}

// --- GraphBuilder ---

GraphBuilder::GraphBuilder(Context& ctx, DeviceArena& arena)
    : ctx_(ctx), arena_(arena) {}

void GraphBuilder::ensure_not_compiled(const char* what) const {
    if (compiled_) {
        throw AurexException(std::string("GraphBuilder is one-shot and already compiled (called ") +
                             what + "); construct a new GraphBuilder for another graph");
    }
}

TensorId GraphBuilder::bind_external(const TensorView& view) {
    ensure_not_compiled("bind_external");
    if (!view.valid() || view.ndim < 1 || view.ndim > 4) {
        throw AurexException("GraphBuilder::bind_external requires valid 1D-4D TensorView with positive dims");
    }
    for (int d = 0; d < view.ndim; ++d) {
        if (view.shape[d] <= 0) {
            throw AurexException("GraphBuilder::bind_external requires positive dimensions");
        }
    }
    if (view.nbytes() == 0) {
        throw AurexException("GraphBuilder::bind_external tensor size overflow or zero bytes");
    }
    TensorDesc desc;
    desc.view = view;
    desc.is_external = true;
    const int32_t id = static_cast<int32_t>(tensors_.size());
    tensors_.push_back(desc);
    return TensorId{id};
}

TensorId GraphBuilder::alloc_virtual_1d(int64_t n, DType dt) {
    ensure_not_compiled("alloc_virtual_1d");
    if (n <= 0) throw AurexException("alloc_virtual_1d requires positive dim");
    TensorDesc desc;
    desc.view = TensorView::make_1d(nullptr, n, dt);
    if (desc.view.nbytes() == 0) throw AurexException("alloc_virtual_1d size overflow");
    desc.is_external = false;
    const int32_t id = static_cast<int32_t>(tensors_.size());
    tensors_.push_back(desc);
    return TensorId{id};
}

TensorId GraphBuilder::alloc_virtual_2d(int64_t rows, int64_t cols, DType dt) {
    ensure_not_compiled("alloc_virtual_2d");
    if (rows <= 0 || cols <= 0) throw AurexException("alloc_virtual_2d requires positive dims");
    TensorDesc desc;
    desc.view = TensorView::make_2d(nullptr, rows, cols, dt);
    if (desc.view.nbytes() == 0) throw AurexException("alloc_virtual_2d size overflow");
    desc.is_external = false;
    const int32_t id = static_cast<int32_t>(tensors_.size());
    tensors_.push_back(desc);
    return TensorId{id};
}

TensorId GraphBuilder::alloc_virtual_3d(int64_t d0, int64_t d1, int64_t d2, DType dt) {
    ensure_not_compiled("alloc_virtual_3d");
    if (d0 <= 0 || d1 <= 0 || d2 <= 0) throw AurexException("alloc_virtual_3d requires positive dims");
    TensorDesc desc;
    desc.view = TensorView::make_3d(nullptr, d0, d1, d2, dt);
    if (desc.view.nbytes() == 0) throw AurexException("alloc_virtual_3d size overflow");
    desc.is_external = false;
    const int32_t id = static_cast<int32_t>(tensors_.size());
    tensors_.push_back(desc);
    return TensorId{id};
}

TensorId GraphBuilder::alloc_virtual_4d(int64_t d0, int64_t d1, int64_t d2, int64_t d3, DType dt) {
    ensure_not_compiled("alloc_virtual_4d");
    if (d0 <= 0 || d1 <= 0 || d2 <= 0 || d3 <= 0) throw AurexException("alloc_virtual_4d requires positive dims");
    TensorDesc desc;
    desc.view = TensorView::make_4d(nullptr, d0, d1, d2, d3, dt);
    if (desc.view.nbytes() == 0) throw AurexException("alloc_virtual_4d size overflow");
    desc.is_external = false;
    const int32_t id = static_cast<int32_t>(tensors_.size());
    tensors_.push_back(desc);
    return TensorId{id};
}

TensorId GraphBuilder::ensure_out_1d(TensorId out, int64_t n, DType dt) {
    ensure_not_compiled("op recording");
    if (out.valid()) return out;
    return alloc_virtual_1d(n, dt);
}

TensorId GraphBuilder::ensure_out_2d(TensorId out, int64_t rows, int64_t cols, DType dt) {
    ensure_not_compiled("op recording");
    if (out.valid()) return out;
    return alloc_virtual_2d(rows, cols, dt);
}

TensorId GraphBuilder::ensure_out_3d(TensorId out, int64_t d0, int64_t d1, int64_t d2, DType dt) {
    ensure_not_compiled("op recording");
    if (out.valid()) return out;
    return alloc_virtual_3d(d0, d1, d2, dt);
}

TensorId GraphBuilder::ensure_out_4d(TensorId out, int64_t d0, int64_t d1, int64_t d2, int64_t d3, DType dt) {
    ensure_not_compiled("op recording");
    if (out.valid()) return out;
    return alloc_virtual_4d(d0, d1, d2, d3, dt);
}

TensorId GraphBuilder::ensure_out_like(TensorId out, const TensorView& like, DType dt) {
    ensure_not_compiled("op recording");
    if (out.valid()) return out;
    TensorDesc desc;
    desc.view = like;
    desc.view.data = nullptr;
    desc.view.dtype = dt;
    desc.view.layout = BLayout::RowMajor;
    if (desc.view.nbytes() == 0) throw AurexException("ensure_out_like invalid shape or size overflow");
    desc.is_external = false;
    const int32_t id = static_cast<int32_t>(tensors_.size());
    tensors_.push_back(desc);
    return TensorId{id};
}

TensorId GraphBuilder::gemm_bf16(TensorId a, TensorId b, TensorId out,
                                 EpilogueKind epi, TensorId bias, TensorId residual) {
    const auto& va = tensors_.at(a.id).view;
    const auto& vb = tensors_.at(b.id).view;
    const int64_t out_n = (vb.layout == BLayout::ColMajorNT) ? vb.shape[0] : vb.shape[1];
    out = ensure_out_2d(out, va.shape[0], out_n, DType::BF16);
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

TensorId GraphBuilder::gemm_bf16_nt(TensorId a, TensorId b_nk, TensorId out,
                                    EpilogueKind epi, TensorId bias, TensorId residual,
                                    float alpha) {
    const auto& va = tensors_.at(a.id).view;
    const auto& vb = tensors_.at(b_nk.id).view;
    out = ensure_out_2d(out, va.shape[0], vb.shape[0], DType::BF16);
    OpNode node;
    node.kind = OpKind::GemmBF16NT;
    node.in0 = a;
    node.in1 = b_nk;
    node.in2 = bias;
    node.in3 = residual;
    node.out = out;
    node.epilogue = epi;
    node.param0 = alpha;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gemm_bf16_ext(TensorId a, TensorId b, TensorId out,
                                     EpilogueKind epi, TensorId bias, TensorId residual,
                                     float alpha, bool trans_b) {
    const auto& va = tensors_.at(a.id).view;
    const auto& vb = tensors_.at(b.id).view;
    const bool nt = trans_b || (vb.layout == BLayout::ColMajorNT);
    const int64_t out_n = nt ? vb.shape[0] : vb.shape[1];
    out = ensure_out_2d(out, va.shape[0], out_n, DType::BF16);
    OpNode node;
    node.kind = OpKind::GemmBF16Ext;
    node.in0 = a;
    node.in1 = b;
    node.in2 = bias;
    node.in3 = residual;
    node.out = out;
    node.epilogue = epi;
    node.param0 = alpha;
    node.bflag0 = nt;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::bmm_bf16(TensorId a, TensorId b, TensorId out,
                                bool trans_b, float alpha, bool broadcast_b) {
    const auto& va = tensors_.at(a.id).view;
    const auto& vb = tensors_.at(b.id).view;
    const int64_t m = (va.ndim >= 2) ? va.shape[va.ndim - 2] : va.shape[0];
    const int64_t n = trans_b ? vb.shape[vb.ndim - 2] : vb.shape[vb.ndim - 1];
    if (!out.valid()) {
        if (va.ndim == 4) {
            out = alloc_virtual_4d(va.shape[0], va.shape[1], m, n, DType::BF16);
        } else {
            out = alloc_virtual_3d(va.shape[0], m, n, DType::BF16);
        }
    }
    OpNode node;
    node.kind = OpKind::BmmBF16;
    node.in0 = a;
    node.in1 = b;
    node.out = out;
    node.bflag0 = trans_b;
    node.bflag1 = broadcast_b;
    node.param0 = alpha;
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

TensorId GraphBuilder::swiglu_gemm_packed_bf16(TensorId a, TensorId w_gate_up,
                                               TensorId out, TensorId bias_gate_up) {
    const auto& va = tensors_.at(a.id).view;
    const auto& wgu = tensors_.at(w_gate_up.id).view;
    if (wgu.ndim != 2 || (wgu.shape[1] & 1) != 0) {
        throw AurexException("GraphBuilder::swiglu_gemm_packed_bf16 requires 2D W_gate_up[K, 2*N]");
    }
    out = ensure_out_2d(out, va.shape[0], wgu.shape[1] / 2, DType::BF16);
    OpNode node;
    node.kind = OpKind::SwiGLUGemmPackedBF16;
    node.in0 = a;
    node.in1 = w_gate_up;
    node.in2 = bias_gate_up;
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

TensorId GraphBuilder::embedding_lookup_bf16(TensorId table, TensorId token_id, TensorId out) {
    const auto& vt = tensors_.at(table.id).view;
    out = ensure_out_2d(out, 1, vt.shape[1], DType::BF16);
    OpNode node;
    node.kind = OpKind::EmbeddingLookupBF16;
    node.in0 = table;
    node.in1 = token_id;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::decode_prepare_qkv_bf16_ctrl(TensorId qkv, TensorId q_norm,
                                                    TensorId k_norm, TensorId rope_freq,
                                                    TensorId k_cache, TensorId v_cache,
                                                    int num_heads_q, int num_heads_kv,
                                                    int head_dim, float eps,
                                                    TensorId q_out) {
    q_out = ensure_out_2d(q_out, 1, static_cast<int64_t>(num_heads_q) * head_dim, DType::BF16);
    OpNode node;
    node.kind = OpKind::DecodePrepareQkvBF16Ctrl;
    node.in0 = qkv;
    node.in1 = q_norm;
    node.in2 = k_norm;
    node.in3 = rope_freq;
    node.extra_ins = {k_cache, v_cache};
    node.out = q_out;
    node.iarg0 = num_heads_q;
    node.iarg1 = num_heads_kv;
    node.iarg2 = head_dim;
    node.eps = eps;
    ops_.push_back(std::move(node));
    return q_out;
}

TensorId GraphBuilder::decode_prepare_qgkv_partial_bf16_ctrl(
    TensorId full_qkv, TensorId q_norm, TensorId k_norm,
    TensorId k_cache, TensorId v_cache, TensorId gate_out,
    int num_heads_q, int num_heads_kv, int head_dim, int rotary_dim,
    float theta, float eps, TensorId q_out) {
    q_out = ensure_out_2d(q_out, 1, static_cast<int64_t>(num_heads_q) * head_dim, DType::BF16);
    OpNode node;
    node.kind = OpKind::DecodePrepareQgkvPartialBF16Ctrl;
    node.in0 = full_qkv;
    node.in1 = q_norm;
    node.in2 = k_norm;
    node.extra_ins = {k_cache, v_cache, gate_out};
    node.out = q_out;
    node.iarg0 = num_heads_q;
    node.iarg1 = num_heads_kv;
    node.iarg2 = head_dim;
    node.iarg3 = rotary_dim;
    node.param0 = theta;
    node.eps = eps;
    ops_.push_back(std::move(node));
    return q_out;
}

TensorId GraphBuilder::gdn_decode_bf16_ctrl(
    TensorId linear_all, TensorId conv_w, TensorId norm_w,
    TensorId a_log, TensorId dt_bias, TensorId state, TensorId conv_state,
    int q_heads, int v_heads, float eps, float scale, TensorId out) {
    out = ensure_out_2d(out, 1, static_cast<int64_t>(v_heads) * 128, DType::BF16);
    OpNode node;
    node.kind = OpKind::GdnDecodeBF16Ctrl;
    node.in0 = linear_all;
    node.in1 = conv_w;
    node.in2 = norm_w;
    node.in3 = a_log;
    node.in4 = dt_bias;
    node.extra_ins = {state, conv_state};
    node.out = out;
    node.iarg0 = q_heads;
    node.iarg1 = v_heads;
    node.eps = eps;
    node.param0 = scale;
    ops_.push_back(std::move(node));
    return out;
}

TensorId GraphBuilder::sigmoid_mul_bf16(TensorId x, TensorId gate, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::BF16);
    OpNode node;
    node.kind = OpKind::SigmoidMulBF16;
    node.in0 = x;
    node.in1 = gate;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gemv_bf16_gate_up_swiglu(TensorId w_nk, TensorId x, TensorId out) {
    const auto& vw = tensors_.at(w_nk.id).view;
    const auto& vx = tensors_.at(x.id).view;
    const int64_t ff_dim = vw.shape[0] / 2;
    out = (vx.ndim == 1) ? ensure_out_1d(out, ff_dim, DType::BF16)
                         : ensure_out_2d(out, vx.shape[0], ff_dim, DType::BF16);
    OpNode node;
    node.kind = OpKind::GemvBF16GateUpSwiGLU;
    node.in0 = w_nk;
    node.in1 = x;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::sdpa_decode_bf16_ctrl(TensorId q, TensorId k_cache, TensorId v_cache,
                                             int num_heads, int num_kv_heads,
                                             int max_seq_len, float scale, TensorId out) {
    const auto& vq = tensors_.at(q.id).view;
    out = ensure_out_like(out, vq, DType::BF16);
    OpNode node;
    node.kind = OpKind::SdpaDecodeBF16Ctrl;
    node.in0 = q;
    node.in1 = k_cache;
    node.in2 = v_cache;
    node.out = out;
    node.iarg0 = num_heads;
    node.iarg1 = num_kv_heads;
    node.iarg3 = max_seq_len;
    node.param0 = scale;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::fused_gate_up_swiglu_bf16(TensorId gate_up, TensorId out) {
    const auto& vgu = tensors_.at(gate_up.id).view;
    const int64_t ff_dim = vgu.numel() / 2;
    if (vgu.ndim == 2) {
        out = ensure_out_2d(out, vgu.shape[0], vgu.shape[1] / 2, DType::BF16);
    } else {
        out = ensure_out_1d(out, ff_dim, DType::BF16);
    }
    OpNode node;
    node.kind = OpKind::FusedGateUpSwiGLUBF16;
    node.in0 = gate_up;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::rmsnorm_bf16(TensorId x, TensorId weight, float eps, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::BF16);
    OpNode node;
    node.kind = OpKind::RmsNormBF16;
    node.in0 = x;
    node.in1 = weight;
    node.out = out;
    node.eps = eps;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::fused_add_rmsnorm_bf16(TensorId x, TensorId residual, TensorId weight,
                                              float eps, TensorId y_sum_out, TensorId norm_out) {
    // Copy by value before ensure_out_like(), which may reallocate tensors_.
    const TensorView vx = tensors_.at(x.id).view;
    y_sum_out = ensure_out_like(y_sum_out, vx, DType::BF16);
    norm_out = ensure_out_like(norm_out, vx, DType::BF16);
    OpNode node;
    node.kind = OpKind::FusedAddRmsNormBF16;
    node.in0 = x;
    node.in1 = residual;
    node.in2 = weight;
    node.in3 = y_sum_out;
    node.out = norm_out;
    node.eps = eps;
    ops_.push_back(node);
    return norm_out;
}

void GraphBuilder::rope_bf16(TensorId q, TensorId k, int num_heads_q, int num_heads_kv,
                             int head_dim, int rotary_dim, int start_pos, float theta) {
    ensure_not_compiled("rope_bf16");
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

TensorId GraphBuilder::gemv_nf4_gate_up_swiglu_bf16(TensorId w_packed, TensorId absmax, TensorId x,
                                                    int group_size, TensorId quant_map, TensorId out) {
    const TensorView vw = tensors_.at(w_packed.id).view;
    const TensorView vx = tensors_.at(x.id).view;
    const int64_t ff_dim = vw.shape[0] / 2;
    const int64_t K = vw.shape[1] * 2;
    const int64_t rows = (vx.ndim == 1) ? 1 : vx.shape[0];
    // For wide standard NF4 FFN (e.g. ff_dim >= 4096, K % 512 == 0, rows == 1),
    // lowering to 256B OVL GEMV [2*ff_dim, K] + fused_gate_up_swiglu_bf16 achieves
    // higher memory bandwidth via sequential DRAM row access and halved register pressure.
    if (!quant_map.valid() && rows == 1 && group_size == 64 && ff_dim >= 4096 && (K & 511) == 0) {
        TensorId t_gu = gemv_nf4_bf16(w_packed, absmax, x, group_size, TensorId{}, TensorId{});
        return fused_gate_up_swiglu_bf16(t_gu, out);
    }
    out = (vx.ndim == 1) ? ensure_out_1d(out, ff_dim, DType::BF16)
                         : ensure_out_2d(out, vx.shape[0], ff_dim, DType::BF16);
    OpNode node;
    node.kind = OpKind::GemvNF4GateUpSwiGLUBF16;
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
    const TensorView va = tensors_.at(a.id).view;
    const TensorView vw = tensors_.at(w_packed.id).view;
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

TensorId GraphBuilder::gemm_nf4_gate_up_swiglu_bf16(TensorId a, TensorId w_packed, TensorId absmax,
                                                    int group_size, TensorId out) {
    const TensorView va = tensors_.at(a.id).view;
    const TensorView vw = tensors_.at(w_packed.id).view;
    out = ensure_out_2d(out, va.shape[0], vw.shape[0] / 2, DType::BF16);
    OpNode node;
    node.kind = OpKind::GemmNF4GateUpSwiGLUBF16;
    node.in0 = a;
    node.in1 = w_packed;
    node.in2 = absmax;
    node.out = out;
    node.iarg0 = group_size;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::embedding_lookup_mlx_affine_bf16(TensorId w_packed, TensorId scales,
                                                        TensorId biases, TensorId token_id,
                                                        int bits, int group_size, TensorId out) {
    ensure_not_compiled("embedding_lookup_mlx_affine_bf16");
    const TensorView vw = tensors_.at(w_packed.id).view;
    const TensorView vt = tensors_.at(token_id.id).view;
    const int64_t total_bits = (vw.dtype == DType::U32) ? (vw.shape[1] * 32)
                                                        : (vw.shape[1] * 8);
    if (bits <= 0 || (total_bits % bits) != 0) {
        throw AurexException("embedding_lookup_mlx_affine_bf16 invalid packed bit width");
    }
    const int64_t K = total_bits / bits;
    out = ensure_out_2d(out, vt.numel(), K, DType::BF16);
    OpNode node;
    node.kind = OpKind::EmbeddingLookupMlxAffineBF16;
    node.in0 = w_packed;
    node.in1 = scales;
    node.in2 = biases;
    node.in3 = token_id;
    node.out = out;
    node.iarg0 = bits;
    node.iarg1 = group_size;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gemv_mlx_affine_bf16(TensorId w_packed, TensorId scales, TensorId biases,
                                            TensorId x, int bits, int group_size, TensorId out) {
    ensure_not_compiled("gemv_mlx_affine_bf16");
    const TensorView vw = tensors_.at(w_packed.id).view;
    const TensorView vx = tensors_.at(x.id).view;
    out = (vx.ndim == 1) ? ensure_out_1d(out, vw.shape[0], DType::BF16)
                         : ensure_out_2d(out, vx.shape[0], vw.shape[0], DType::BF16);
    OpNode node;
    node.kind = OpKind::GemvMlxAffineBF16;
    node.in0 = w_packed;
    node.in1 = scales;
    node.in2 = biases;
    node.in3 = x;
    node.out = out;
    node.iarg0 = bits;
    node.iarg1 = group_size;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gemv_mlx_affine_gate_up_swiglu_bf16(TensorId w_packed, TensorId scales,
                                                           TensorId biases, TensorId x,
                                                           int bits, int group_size, TensorId out) {
    ensure_not_compiled("gemv_mlx_affine_gate_up_swiglu_bf16");
    const TensorView vw = tensors_.at(w_packed.id).view;
    const TensorView vx = tensors_.at(x.id).view;
    const int64_t ff_dim = vw.shape[0] / 2;
    out = (vx.ndim == 1) ? ensure_out_1d(out, ff_dim, DType::BF16)
                         : ensure_out_2d(out, vx.shape[0], ff_dim, DType::BF16);
    OpNode node;
    node.kind = OpKind::GemvMlxAffineGateUpSwiGLUBF16;
    node.in0 = w_packed;
    node.in1 = scales;
    node.in2 = biases;
    node.in3 = x;
    node.out = out;
    node.iarg0 = bits;
    node.iarg1 = group_size;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gemm_mlx_affine_bf16(TensorId a, TensorId w_packed, TensorId scales,
                                            TensorId biases, int bits, int group_size, TensorId out) {
    ensure_not_compiled("gemm_mlx_affine_bf16");
    const TensorView va = tensors_.at(a.id).view;
    const TensorView vw = tensors_.at(w_packed.id).view;
    out = ensure_out_2d(out, va.shape[0], vw.shape[0], DType::BF16);
    OpNode node;
    node.kind = OpKind::GemmMlxAffineBF16;
    node.in0 = a;
    node.in1 = w_packed;
    node.in2 = scales;
    node.in3 = biases;
    node.out = out;
    node.iarg0 = bits;
    node.iarg1 = group_size;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::argmax_bf16(TensorId logits, TensorId out, int32_t* host_out) {
    ensure_not_compiled("argmax_bf16");
    TensorId part_keys = alloc_virtual_1d(64, DType::I32);
    TensorId part_ids = alloc_virtual_1d(64, DType::I32);
    out = ensure_out_1d(out, 1, DType::I32);
    OpNode node;
    node.kind = OpKind::ArgmaxBF16;
    node.in0 = logits;
    node.extra_ins = {part_keys, part_ids};
    node.out = out;
    node.host_ptr = host_out;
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
    out = ensure_out_like(out, vx, DType::BF16);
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
    out = ensure_out_like(out, vx, DType::BF16);
    OpNode node;
    node.kind = OpKind::SiLUBF16;
    node.in0 = x;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::mul_bf16(TensorId a, TensorId b, TensorId out) {
    const auto& va = tensors_.at(a.id).view;
    out = ensure_out_like(out, va, DType::BF16);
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
    out = ensure_out_like(out, vx, DType::BF16);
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
    out = ensure_out_like(out, vx, DType::F32);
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
    out = ensure_out_like(out, va, DType::F32);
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
    out = ensure_out_like(out, vx, DType::F32);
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
    out = ensure_out_like(out, vx, DType::F32);
    OpNode node;
    node.kind = OpKind::SiLUF32;
    node.in0 = x;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gelu_f32(TensorId x, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::F32);
    OpNode node;
    node.kind = OpKind::GELUF32;
    node.in0 = x;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::scale_f32(TensorId x, float alpha, float beta, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::F32);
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
    out = ensure_out_like(out, vx, DType::F32);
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
    out = ensure_out_like(out, vx, DType::F32);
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
    out = ensure_out_like(out, vx, DType::F32);
    OpNode node;
    node.kind = OpKind::DynamicScaleStepF32;
    node.in0 = x;
    node.out = out;
    node.step_idx = dynamic_step_counter_++;
    ops_.push_back(node);
    return out;
}

// --- Extended Eltwise / Binary (BF16 & F32) ---
#define AUREX_GB_UNARY(method, kind_enum, dt)                                  \
    TensorId GraphBuilder::method(TensorId x, TensorId out) {                  \
        const auto& vx = tensors_.at(x.id).view;                               \
        out = ensure_out_like(out, vx, dt);                                    \
        OpNode node;                                                           \
        node.kind = OpKind::kind_enum;                                         \
        node.in0 = x;                                                          \
        node.out = out;                                                        \
        ops_.push_back(node);                                                  \
        return out;                                                            \
    }

#define AUREX_GB_BINARY(method, kind_enum, dt)                                 \
    TensorId GraphBuilder::method(TensorId a, TensorId b, TensorId out) {      \
        const auto& va = tensors_.at(a.id).view;                               \
        const auto& vb = tensors_.at(b.id).view;                               \
        const auto& main_v = (va.numel() >= vb.numel()) ? va : vb;             \
        out = ensure_out_like(out, main_v, dt);                                \
        OpNode node;                                                           \
        node.kind = OpKind::kind_enum;                                         \
        node.in0 = a;                                                          \
        node.in1 = b;                                                          \
        node.out = out;                                                        \
        ops_.push_back(node);                                                  \
        return out;                                                            \
    }

AUREX_GB_UNARY(gelu_bf16, GeluBF16, DType::BF16)
AUREX_GB_UNARY(gelu_erf_bf16, GeluErfBF16, DType::BF16)
AUREX_GB_UNARY(relu_bf16, ReLUBF16, DType::BF16)
AUREX_GB_UNARY(sigmoid_bf16, SigmoidBF16, DType::BF16)
AUREX_GB_UNARY(tanh_bf16, TanhBF16, DType::BF16)
AUREX_GB_UNARY(exp_bf16, ExpBF16, DType::BF16)
AUREX_GB_UNARY(log_bf16, LogBF16, DType::BF16)
AUREX_GB_UNARY(sqrt_bf16, SqrtBF16, DType::BF16)
AUREX_GB_UNARY(rsqrt_bf16, RsqrtBF16, DType::BF16)
AUREX_GB_UNARY(abs_bf16, AbsBF16, DType::BF16)
AUREX_GB_UNARY(neg_bf16, NegBF16, DType::BF16)

TensorId GraphBuilder::clamp_bf16(TensorId x, float lo, float hi, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::BF16);
    OpNode node;
    node.kind = OpKind::ClampBF16;
    node.in0 = x;
    node.out = out;
    node.param0 = lo;
    node.param1 = hi;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::scale_bf16(TensorId x, float alpha, float beta, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::BF16);
    OpNode node;
    node.kind = OpKind::ScaleBF16;
    node.in0 = x;
    node.out = out;
    node.param0 = alpha;
    node.param1 = beta;
    ops_.push_back(node);
    return out;
}

AUREX_GB_BINARY(sub_bf16, SubBF16, DType::BF16)
AUREX_GB_BINARY(div_bf16, DivBF16, DType::BF16)
AUREX_GB_BINARY(max_bf16, MaxBF16, DType::BF16)
AUREX_GB_BINARY(min_bf16, MinBF16, DType::BF16)

AUREX_GB_UNARY(gelu_erf_f32, GeluErfF32, DType::F32)
AUREX_GB_UNARY(relu_f32, ReLUF32, DType::F32)
AUREX_GB_UNARY(sigmoid_f32, SigmoidF32, DType::F32)
AUREX_GB_UNARY(tanh_f32, TanhF32, DType::F32)
AUREX_GB_UNARY(exp_f32, ExpF32, DType::F32)
AUREX_GB_UNARY(log_f32, LogF32, DType::F32)
AUREX_GB_UNARY(sqrt_f32, SqrtF32, DType::F32)
AUREX_GB_UNARY(rsqrt_f32, RsqrtF32, DType::F32)
AUREX_GB_UNARY(abs_f32, AbsF32, DType::F32)
AUREX_GB_UNARY(neg_f32, NegF32, DType::F32)

TensorId GraphBuilder::clamp_f32(TensorId x, float lo, float hi, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::F32);
    OpNode node;
    node.kind = OpKind::ClampF32;
    node.in0 = x;
    node.out = out;
    node.param0 = lo;
    node.param1 = hi;
    ops_.push_back(node);
    return out;
}

AUREX_GB_BINARY(sub_f32, SubF32, DType::F32)
AUREX_GB_BINARY(div_f32, DivF32, DType::F32)
AUREX_GB_BINARY(max_f32, MaxF32, DType::F32)
AUREX_GB_BINARY(min_f32, MinF32, DType::F32)

#undef AUREX_GB_UNARY
#undef AUREX_GB_BINARY

// --- Normalization / Reduction / Tensor Glue Ops ---
TensorId GraphBuilder::layernorm_bf16(TensorId x, TensorId weight, TensorId bias,
                                      float eps, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::BF16);
    OpNode node;
    node.kind = OpKind::LayerNormBF16;
    node.in0 = x;
    node.in1 = weight;
    node.in2 = bias;
    node.out = out;
    node.eps = eps;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::layernorm_f32(TensorId x, TensorId weight, TensorId bias,
                                     float eps, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::F32);
    OpNode node;
    node.kind = OpKind::LayerNormF32;
    node.in0 = x;
    node.in1 = weight;
    node.in2 = bias;
    node.out = out;
    node.eps = eps;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::groupnorm_bf16(TensorId x, int num_groups, TensorId weight,
                                      TensorId bias, float eps, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::BF16);
    OpNode node;
    node.kind = OpKind::GroupNormBF16;
    node.in0 = x;
    node.in1 = weight;
    node.in2 = bias;
    node.out = out;
    node.iarg0 = num_groups;
    node.eps = eps;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::groupnorm_f32(TensorId x, int num_groups, TensorId weight,
                                     TensorId bias, float eps, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::F32);
    OpNode node;
    node.kind = OpKind::GroupNormF32;
    node.in0 = x;
    node.in1 = weight;
    node.in2 = bias;
    node.out = out;
    node.iarg0 = num_groups;
    node.eps = eps;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::softmax_bf16(TensorId x, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::BF16);
    OpNode node;
    node.kind = OpKind::SoftmaxBF16;
    node.in0 = x;
    node.out = out;
    ops_.push_back(node);
    return out;
}

static TensorView make_reduced_view_desc(const TensorView& vi, int axis, bool keepdim, DType dt) {
    const int nd = vi.ndim;
    int ax = (axis < 0) ? (nd + axis) : axis;
    TensorView out = vi;
    out.data = nullptr;
    out.dtype = dt;
    out.layout = BLayout::RowMajor;
    if (keepdim) {
        out.shape[ax] = 1;
        return out;
    }
    if (nd <= 1) {
        return TensorView::make_1d(nullptr, 1, dt);
    }
    std::array<int64_t, 4> dims{1, 1, 1, 1};
    int j = 0;
    for (int i = 0; i < nd; ++i) {
        if (i != ax) dims[j++] = vi.shape[i];
    }
    out.ndim = nd - 1;
    out.shape = dims;
    return out;
}

TensorId GraphBuilder::reduce_bf16(TensorId in, int axis, ReduceOp op, bool keepdim, TensorId out) {
    ensure_not_compiled("reduce_bf16");
    const auto& vi = tensors_.at(in.id).view;
    if (!out.valid()) {
        TensorDesc desc;
        desc.view = make_reduced_view_desc(vi, axis, keepdim, DType::BF16);
        desc.is_external = false;
        out = TensorId{static_cast<int32_t>(tensors_.size())};
        tensors_.push_back(desc);
    }
    OpNode node;
    node.kind = OpKind::ReduceBF16;
    node.in0 = in;
    node.out = out;
    node.iarg0 = axis;
    node.reduce_op = op;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::reduce_f32(TensorId in, int axis, ReduceOp op, bool keepdim, TensorId out) {
    ensure_not_compiled("reduce_f32");
    const auto& vi = tensors_.at(in.id).view;
    if (!out.valid()) {
        TensorDesc desc;
        desc.view = make_reduced_view_desc(vi, axis, keepdim, DType::F32);
        desc.is_external = false;
        out = TensorId{static_cast<int32_t>(tensors_.size())};
        tensors_.push_back(desc);
    }
    OpNode node;
    node.kind = OpKind::ReduceF32;
    node.in0 = in;
    node.out = out;
    node.iarg0 = axis;
    node.reduce_op = op;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::transpose_2d(TensorId in, TensorId out) {
    const auto& vi = tensors_.at(in.id).view;
    out = ensure_out_2d(out, vi.shape[1], vi.shape[0], vi.dtype);
    OpNode node;
    node.kind = OpKind::Transpose2D;
    node.in0 = in;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::permute(TensorId in, const std::vector<int>& perm, TensorId out) {
    const auto& vi = tensors_.at(in.id).view;
    if (!out.valid()) {
        TensorView pv = vi;
        pv.data = nullptr;
        pv.layout = BLayout::RowMajor;
        for (int i = 0; i < vi.ndim; ++i) {
            pv.shape[i] = vi.shape[perm[static_cast<size_t>(i)]];
        }
        TensorDesc desc;
        desc.view = pv;
        desc.is_external = false;
        out = TensorId{static_cast<int32_t>(tensors_.size())};
        tensors_.push_back(desc);
    }
    OpNode node;
    node.kind = OpKind::Permute;
    node.in0 = in;
    node.out = out;
    node.iparams.assign(perm.begin(), perm.end());
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::cast_tensor(TensorId in, DType target_dtype, TensorId out) {
    const auto& vi = tensors_.at(in.id).view;
    out = ensure_out_like(out, vi, target_dtype);
    OpNode node;
    node.kind = OpKind::CastTensor;
    node.in0 = in;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::concat(const std::vector<TensorId>& inputs, int axis, TensorId out) {
    if (inputs.empty()) {
        throw AurexException("GraphBuilder::concat requires at least 1 input");
    }
    const auto& v0 = tensors_.at(inputs[0].id).view;
    const int ax = (axis < 0) ? (v0.ndim + axis) : axis;
    if (!out.valid()) {
        TensorView cv = v0;
        cv.data = nullptr;
        cv.layout = BLayout::RowMajor;
        int64_t sum_ax = 0;
        for (TensorId tid : inputs) {
            sum_ax += tensors_.at(tid.id).view.shape[ax];
        }
        cv.shape[ax] = sum_ax;
        TensorDesc desc;
        desc.view = cv;
        desc.is_external = false;
        out = TensorId{static_cast<int32_t>(tensors_.size())};
        tensors_.push_back(desc);
    }
    OpNode node;
    node.kind = OpKind::Concat;
    node.extra_ins = inputs;
    node.out = out;
    node.iarg0 = axis;
    ops_.push_back(node);
    return out;
}

// --- Vision / Audio Convolution, Pooling & Resampling Ops ---
TensorId GraphBuilder::conv2d_bf16(TensorId input, TensorId weight, TensorId bias,
                                   const Conv2dParams& params, TensorId out) {
    const auto& vi = tensors_.at(input.id).view;
    const auto& vw = tensors_.at(weight.id).view;
    if (!out.valid()) {
        const int oh = conv_out_dim(static_cast<int>(vi.shape[2]), static_cast<int>(vw.shape[2]),
                                    params.stride_h, params.pad_h, params.pad_h, params.dilation_h);
        const int ow = conv_out_dim(static_cast<int>(vi.shape[3]), static_cast<int>(vw.shape[3]),
                                    params.stride_w, params.pad_w, params.pad_w, params.dilation_w);
        out = alloc_virtual_4d(vi.shape[0], vw.shape[0], oh, ow, DType::BF16);
    }
    OpNode node;
    node.kind = OpKind::Conv2dBF16;
    node.in0 = input;
    node.in1 = weight;
    node.in2 = bias;
    node.out = out;
    node.act_kind = params.act;
    node.iparams = {params.stride_h, params.stride_w, params.pad_h, params.pad_w,
                    params.dilation_h, params.dilation_w, params.groups};
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::conv2d_f32(TensorId input, TensorId weight, TensorId bias,
                                  const Conv2dParams& params, TensorId out) {
    const auto& vi = tensors_.at(input.id).view;
    const auto& vw = tensors_.at(weight.id).view;
    if (!out.valid()) {
        const int oh = conv_out_dim(static_cast<int>(vi.shape[2]), static_cast<int>(vw.shape[2]),
                                    params.stride_h, params.pad_h, params.pad_h, params.dilation_h);
        const int ow = conv_out_dim(static_cast<int>(vi.shape[3]), static_cast<int>(vw.shape[3]),
                                    params.stride_w, params.pad_w, params.pad_w, params.dilation_w);
        out = alloc_virtual_4d(vi.shape[0], vw.shape[0], oh, ow, DType::F32);
    }
    OpNode node;
    node.kind = OpKind::Conv2dF32;
    node.in0 = input;
    node.in1 = weight;
    node.in2 = bias;
    node.out = out;
    node.act_kind = params.act;
    node.iparams = {params.stride_h, params.stride_w, params.pad_h, params.pad_w,
                    params.dilation_h, params.dilation_w, params.groups};
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::conv1d_bf16(TensorId input, TensorId weight, TensorId bias,
                                   const Conv1dParams& params, TensorId out) {
    const auto& vi = tensors_.at(input.id).view;
    const auto& vw = tensors_.at(weight.id).view;
    if (!out.valid()) {
        const int ol = conv_out_dim(static_cast<int>(vi.shape[2]), static_cast<int>(vw.shape[2]),
                                    params.stride, params.pad_left, params.pad_right, params.dilation);
        out = alloc_virtual_3d(vi.shape[0], vw.shape[0], ol, DType::BF16);
    }
    OpNode node;
    node.kind = OpKind::Conv1dBF16;
    node.in0 = input;
    node.in1 = weight;
    node.in2 = bias;
    node.out = out;
    node.act_kind = params.act;
    node.iparams = {params.stride, params.pad_left, params.pad_right, params.dilation, params.groups};
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::conv1d_f32(TensorId input, TensorId weight, TensorId bias,
                                  const Conv1dParams& params, TensorId out) {
    const auto& vi = tensors_.at(input.id).view;
    const auto& vw = tensors_.at(weight.id).view;
    if (!out.valid()) {
        const int ol = conv_out_dim(static_cast<int>(vi.shape[2]), static_cast<int>(vw.shape[2]),
                                    params.stride, params.pad_left, params.pad_right, params.dilation);
        out = alloc_virtual_3d(vi.shape[0], vw.shape[0], ol, DType::F32);
    }
    OpNode node;
    node.kind = OpKind::Conv1dF32;
    node.in0 = input;
    node.in1 = weight;
    node.in2 = bias;
    node.out = out;
    node.act_kind = params.act;
    node.iparams = {params.stride, params.pad_left, params.pad_right, params.dilation, params.groups};
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::conv_transpose1d_bf16(TensorId input, TensorId weight, TensorId bias,
                                             const ConvTranspose1dParams& params, TensorId out) {
    const auto& vi = tensors_.at(input.id).view;
    const auto& vw = tensors_.at(weight.id).view;
    if (!out.valid()) {
        const int ol = conv_transpose_out_dim(static_cast<int>(vi.shape[2]), static_cast<int>(vw.shape[2]),
                                              params.stride, params.pad, params.output_pad, params.dilation);
        out = alloc_virtual_3d(vi.shape[0], vw.shape[1] * params.groups, ol, DType::BF16);
    }
    OpNode node;
    node.kind = OpKind::ConvTranspose1dBF16;
    node.in0 = input;
    node.in1 = weight;
    node.in2 = bias;
    node.out = out;
    node.act_kind = params.act;
    node.iparams = {params.stride, params.pad, params.output_pad, params.dilation, params.groups};
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::conv_transpose1d_f32(TensorId input, TensorId weight, TensorId bias,
                                            const ConvTranspose1dParams& params, TensorId out) {
    const auto& vi = tensors_.at(input.id).view;
    const auto& vw = tensors_.at(weight.id).view;
    if (!out.valid()) {
        const int ol = conv_transpose_out_dim(static_cast<int>(vi.shape[2]), static_cast<int>(vw.shape[2]),
                                              params.stride, params.pad, params.output_pad, params.dilation);
        out = alloc_virtual_3d(vi.shape[0], vw.shape[1] * params.groups, ol, DType::F32);
    }
    OpNode node;
    node.kind = OpKind::ConvTranspose1dF32;
    node.in0 = input;
    node.in1 = weight;
    node.in2 = bias;
    node.out = out;
    node.act_kind = params.act;
    node.iparams = {params.stride, params.pad, params.output_pad, params.dilation, params.groups};
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::conv_transpose2d_bf16(TensorId input, TensorId weight, TensorId bias,
                                             const ConvTranspose2dParams& params, TensorId out) {
    const auto& vi = tensors_.at(input.id).view;
    const auto& vw = tensors_.at(weight.id).view;
    if (!out.valid()) {
        const int oh = conv_transpose_out_dim(static_cast<int>(vi.shape[2]), static_cast<int>(vw.shape[2]),
                                              params.stride_h, params.pad_h, params.output_pad_h, params.dilation_h);
        const int ow = conv_transpose_out_dim(static_cast<int>(vi.shape[3]), static_cast<int>(vw.shape[3]),
                                              params.stride_w, params.pad_w, params.output_pad_w, params.dilation_w);
        out = alloc_virtual_4d(vi.shape[0], vw.shape[1] * params.groups, oh, ow, DType::BF16);
    }
    OpNode node;
    node.kind = OpKind::ConvTranspose2dBF16;
    node.in0 = input;
    node.in1 = weight;
    node.in2 = bias;
    node.out = out;
    node.act_kind = params.act;
    node.iparams = {params.stride_h, params.stride_w, params.pad_h, params.pad_w,
                    params.output_pad_h, params.output_pad_w,
                    params.dilation_h, params.dilation_w, params.groups};
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::conv_transpose2d_f32(TensorId input, TensorId weight, TensorId bias,
                                            const ConvTranspose2dParams& params, TensorId out) {
    const auto& vi = tensors_.at(input.id).view;
    const auto& vw = tensors_.at(weight.id).view;
    if (!out.valid()) {
        const int oh = conv_transpose_out_dim(static_cast<int>(vi.shape[2]), static_cast<int>(vw.shape[2]),
                                              params.stride_h, params.pad_h, params.output_pad_h, params.dilation_h);
        const int ow = conv_transpose_out_dim(static_cast<int>(vi.shape[3]), static_cast<int>(vw.shape[3]),
                                              params.stride_w, params.pad_w, params.output_pad_w, params.dilation_w);
        out = alloc_virtual_4d(vi.shape[0], vw.shape[1] * params.groups, oh, ow, DType::F32);
    }
    OpNode node;
    node.kind = OpKind::ConvTranspose2dF32;
    node.in0 = input;
    node.in1 = weight;
    node.in2 = bias;
    node.out = out;
    node.act_kind = params.act;
    node.iparams = {params.stride_h, params.stride_w, params.pad_h, params.pad_w,
                    params.output_pad_h, params.output_pad_w,
                    params.dilation_h, params.dilation_w, params.groups};
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::pool2d_bf16(TensorId input, const Pool2dParams& params, TensorId out) {
    const auto& vi = tensors_.at(input.id).view;
    if (!out.valid()) {
        const int oh = pool_out_dim(static_cast<int>(vi.shape[2]), params.kh, params.stride_h, params.pad_h);
        const int ow = pool_out_dim(static_cast<int>(vi.shape[3]), params.kw, params.stride_w, params.pad_w);
        out = alloc_virtual_4d(vi.shape[0], vi.shape[1], oh, ow, DType::BF16);
    }
    OpNode node;
    node.kind = OpKind::Pool2dBF16;
    node.in0 = input;
    node.out = out;
    node.pool_kind = params.kind;
    node.iparams = {params.kh, params.kw, params.stride_h, params.stride_w, params.pad_h, params.pad_w};
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::pool2d_f32(TensorId input, const Pool2dParams& params, TensorId out) {
    const auto& vi = tensors_.at(input.id).view;
    if (!out.valid()) {
        const int oh = pool_out_dim(static_cast<int>(vi.shape[2]), params.kh, params.stride_h, params.pad_h);
        const int ow = pool_out_dim(static_cast<int>(vi.shape[3]), params.kw, params.stride_w, params.pad_w);
        out = alloc_virtual_4d(vi.shape[0], vi.shape[1], oh, ow, DType::F32);
    }
    OpNode node;
    node.kind = OpKind::Pool2dF32;
    node.in0 = input;
    node.out = out;
    node.pool_kind = params.kind;
    node.iparams = {params.kh, params.kw, params.stride_h, params.stride_w, params.pad_h, params.pad_w};
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::resample2d_bf16(TensorId input, int out_h, int out_w,
                                       ResampleMode mode, bool align_corners, TensorId out) {
    const auto& vi = tensors_.at(input.id).view;
    out = ensure_out_4d(out, vi.shape[0], vi.shape[1], out_h, out_w, DType::BF16);
    OpNode node;
    node.kind = OpKind::Resample2dBF16;
    node.in0 = input;
    node.out = out;
    node.resample_mode = mode;
    node.bflag0 = align_corners;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::resample2d_f32(TensorId input, int out_h, int out_w,
                                      ResampleMode mode, bool align_corners, TensorId out) {
    const auto& vi = tensors_.at(input.id).view;
    out = ensure_out_4d(out, vi.shape[0], vi.shape[1], out_h, out_w, DType::F32);
    OpNode node;
    node.kind = OpKind::Resample2dF32;
    node.in0 = input;
    node.out = out;
    node.resample_mode = mode;
    node.bflag0 = align_corners;
    ops_.push_back(node);
    return out;
}

// --- FP16 (DType::F16) Operator Line ---
TensorId GraphBuilder::gemm_f16(TensorId a, TensorId b, TensorId out,
                                EpilogueKind epi, TensorId bias, TensorId residual,
                                DType out_dtype) {
    const auto& va = tensors_.at(a.id).view;
    const auto& vb = tensors_.at(b.id).view;
    const int64_t out_n = (vb.layout == BLayout::ColMajorNT) ? vb.shape[0] : vb.shape[1];
    out = ensure_out_2d(out, va.shape[0], out_n, out_dtype);
    OpNode node;
    node.kind = OpKind::GemmF16;
    node.in0 = a;
    node.in1 = b;
    node.in2 = bias;
    node.in3 = residual;
    node.out = out;
    node.epilogue = epi;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gemv_f16(TensorId w_nk, TensorId x, TensorId out) {
    const auto& vw = tensors_.at(w_nk.id).view;
    const auto& vx = tensors_.at(x.id).view;
    out = (vx.ndim == 1) ? ensure_out_1d(out, vw.shape[0], DType::F16)
                         : ensure_out_2d(out, vx.shape[0], vw.shape[0], DType::F16);
    OpNode node;
    node.kind = OpKind::GemvF16;
    node.in0 = w_nk;
    node.in1 = x;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::rmsnorm_f16(TensorId x, TensorId weight, float eps, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::F16);
    OpNode node;
    node.kind = OpKind::RmsNormF16;
    node.in0 = x;
    node.in1 = weight;
    node.out = out;
    node.eps = eps;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::layernorm_f16(TensorId x, TensorId weight, TensorId bias,
                                     float eps, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::F16);
    OpNode node;
    node.kind = OpKind::LayerNormF16;
    node.in0 = x;
    node.in1 = weight;
    node.in2 = bias;
    node.out = out;
    node.eps = eps;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::softmax_f16(TensorId x, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::F16);
    OpNode node;
    node.kind = OpKind::SoftmaxF16;
    node.in0 = x;
    node.out = out;
    ops_.push_back(node);
    return out;
}

void GraphBuilder::rope_f16(TensorId q, TensorId k, int num_heads_q, int num_heads_kv,
                            int head_dim, int rotary_dim, int start_pos, float theta) {
    ensure_not_compiled("rope_f16");
    OpNode node;
    node.kind = OpKind::RoPEF16;
    node.in0 = q;
    node.in1 = k;
    node.out = q;
    node.iarg0 = num_heads_q;
    node.iarg1 = num_heads_kv;
    node.iarg2 = head_dim;
    node.iarg3 = rotary_dim;
    node.iarg4 = start_pos;
    node.param0 = theta;
    ops_.push_back(node);
}

TensorId GraphBuilder::sdpa_decode_f16(TensorId q, TensorId k_cache, TensorId v_cache,
                                       int num_heads, int num_kv_heads, int seq_len,
                                       int max_seq_len, float scale, TensorId out) {
    const auto& vq = tensors_.at(q.id).view;
    out = ensure_out_like(out, vq, DType::F16);
    OpNode node;
    node.kind = OpKind::SdpaDecodeF16;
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

TensorId GraphBuilder::residual_add_f16(TensorId x, TensorId residual, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::F16);
    OpNode node;
    node.kind = OpKind::ResidualAddF16;
    node.in0 = x;
    node.in1 = residual;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::mul_f16(TensorId a, TensorId b, TensorId out) {
    const auto& va = tensors_.at(a.id).view;
    out = ensure_out_like(out, va, DType::F16);
    OpNode node;
    node.kind = OpKind::MulF16;
    node.in0 = a;
    node.in1 = b;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::bias_add_f16(TensorId x, TensorId bias, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::F16);
    OpNode node;
    node.kind = OpKind::BiasAddF16;
    node.in0 = x;
    node.in1 = bias;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::silu_f16(TensorId x, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::F16);
    OpNode node;
    node.kind = OpKind::SiLUF16;
    node.in0 = x;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gelu_f16(TensorId x, TensorId out) {
    const auto& vx = tensors_.at(x.id).view;
    out = ensure_out_like(out, vx, DType::F16);
    OpNode node;
    node.kind = OpKind::GELUF16;
    node.in0 = x;
    node.out = out;
    ops_.push_back(node);
    return out;
}

// --- MoE Grouped GEMM & W8A16 / W8A8 Quantized Ops ---
TensorId GraphBuilder::grouped_gemm_bf16(TensorId a, TensorId w, TensorId offsets,
                                           TensorId out, bool trans_b, TensorId bias,
                                           DType out_dtype) {
    const auto& va = tensors_.at(a.id).view;
    const auto& vw = tensors_.at(w.id).view;
    const int64_t out_n = trans_b ? vw.shape[1] : vw.shape[2];
    out = ensure_out_2d(out, va.shape[0], out_n, out_dtype);
    OpNode node;
    node.kind = OpKind::GroupedGemmBF16;
    node.in0 = a;
    node.in1 = w;
    node.in2 = offsets;
    node.in3 = bias;
    node.out = out;
    node.bflag0 = trans_b;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gemv_w8a16_bf16(TensorId w_q, TensorId scales, TensorId x,
                                         int group_size, TensorId zero_points,
                                         TensorId bias, TensorId out, DType out_dtype) {
    const auto& vw = tensors_.at(w_q.id).view;
    const auto& vx = tensors_.at(x.id).view;
    out = (vx.ndim == 1) ? ensure_out_1d(out, vw.shape[0], out_dtype)
                         : ensure_out_2d(out, vx.shape[0], vw.shape[0], out_dtype);
    OpNode node;
    node.kind = OpKind::GemvW8A16BF16;
    node.in0 = w_q;
    node.in1 = scales;
    node.in2 = x;
    node.in3 = zero_points;
    node.in4 = bias;
    node.out = out;
    node.iarg0 = group_size;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gemm_w8a16_bf16(TensorId a, TensorId w_q, TensorId scales,
                                         int group_size, TensorId zero_points,
                                         TensorId bias, TensorId out, DType out_dtype) {
    const auto& va = tensors_.at(a.id).view;
    const auto& vw = tensors_.at(w_q.id).view;
    out = ensure_out_2d(out, va.shape[0], vw.shape[0], out_dtype);
    OpNode node;
    node.kind = OpKind::GemmW8A16BF16;
    node.in0 = a;
    node.in1 = w_q;
    node.in2 = scales;
    node.in3 = zero_points;
    node.in4 = bias;
    node.out = out;
    node.iarg0 = group_size;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::gemm_w8a8_bf16(TensorId a_q, TensorId a_scales, TensorId w_q, TensorId w_scales,
                                        TensorId bias, TensorId out, DType out_dtype) {
    const auto& va = tensors_.at(a_q.id).view;
    const auto& vw = tensors_.at(w_q.id).view;
    out = ensure_out_2d(out, va.shape[0], vw.shape[0], out_dtype);
    OpNode node;
    node.kind = OpKind::GemmW8A8BF16;
    node.in0 = a_q;
    node.in1 = a_scales;
    node.in2 = w_q;
    node.in3 = w_scales;
    node.in4 = bias;
    node.out = out;
    ops_.push_back(node);
    return out;
}

void GraphBuilder::custom_l0_node(const std::vector<TensorId>& inputs,
                                  const std::vector<TensorId>& outputs,
                                  CustomL0Callback callback,
                                  std::string label) {
    ensure_not_compiled("custom_l0_node");
    if (!callback) {
        throw AurexException("GraphBuilder::custom_l0_node requires a non-empty callback");
    }
    for (auto tid : inputs) {
        if (!tid.valid() || static_cast<size_t>(tid.id) >= tensors_.size()) {
            throw AurexException("GraphBuilder::custom_l0_node: invalid input TensorId");
        }
    }
    for (auto tid : outputs) {
        if (!tid.valid() || static_cast<size_t>(tid.id) >= tensors_.size()) {
            throw AurexException("GraphBuilder::custom_l0_node: invalid output TensorId");
        }
    }
    auto payload = std::make_shared<CustomL0NodePayload>();
    payload->input_tids = inputs;
    payload->output_tids = outputs;
    payload->label = label.empty() ? std::string("custom_l0") : std::move(label);
    payload->callback = std::move(callback);

    OpNode node;
    node.kind = OpKind::CustomL0Node;
    node.custom_l0 = std::move(payload);
    ops_.push_back(std::move(node));
}

TensorView GraphBuilder::resolved_tensor(TensorId id) const {
    if (!id.valid() || static_cast<size_t>(id.id) >= tensors_.size()) {
        throw AurexException("GraphBuilder::resolved_tensor: invalid TensorId");
    }
    return tensors_[static_cast<size_t>(id.id)].view;
}

ExecutableGraph GraphBuilder::compile(bool enable_fusion, bool enable_tier3_jit,
                                        uint64_t* dev_ts_pair) {
    ensure_not_compiled("compile");
    compiled_ = true;
    const double t0 = steady_now_us();

    GraphStats stats;
    stats.recorded_ops = ops_.size();

    auto tensors_may_alias = [&](TensorId a, TensorId b) -> bool {
        if (!a.valid() || !b.valid()) return false;
        if (a.id == b.id) return true;
        const auto& ta = tensors_[static_cast<size_t>(a.id)];
        const auto& tb = tensors_[static_cast<size_t>(b.id)];
        if (ta.is_external && tb.is_external && ta.view.data && tb.view.data) {
            const uintptr_t pa = reinterpret_cast<uintptr_t>(ta.view.data);
            const uintptr_t pb = reinterpret_cast<uintptr_t>(tb.view.data);
            const size_t sa = ta.view.nbytes();
            const size_t sb = tb.view.nbytes();
            if (sa > 0 && sb > 0) {
                return (pa < pb + sb) && (pb < pa + sa);
            }
            return pa == pb;
        }
        return false;
    };

    auto for_each_op_read = [](const OpNode& op, auto&& fn) {
        if (op.kind == OpKind::Tier3FusedCluster && op.tier3) {
            for (auto tid : op.tier3->input_tids) {
                if (tid.valid()) fn(tid);
            }
            return;
        }
        if (op.kind == OpKind::CustomL0Node && op.custom_l0) {
            for (auto tid : op.custom_l0->input_tids) {
                if (tid.valid()) fn(tid);
            }
            return;
        }
        if (op.in0.valid()) fn(op.in0);
        if (op.in1.valid()) fn(op.in1);
        if (op.in2.valid()) fn(op.in2);
        const bool in3_is_out = (op.kind == OpKind::FusedAddRmsNormF32 ||
                                 op.kind == OpKind::FusedAddRmsNormBF16 ||
                                 op.kind == OpKind::FusedAddRmsNormF16);
        if (!in3_is_out && op.in3.valid()) fn(op.in3);
        if (op.in4.valid()) fn(op.in4);
        for (auto tid : op.extra_ins) {
            if (tid.valid()) fn(tid);
        }
    };

    auto for_each_op_write = [](const OpNode& op, auto&& fn) {
        if (op.kind == OpKind::Tier3FusedCluster && op.tier3) {
            for (auto tid : op.tier3->output_tids) {
                if (tid.valid()) fn(tid);
            }
            return;
        }
        if (op.kind == OpKind::CustomL0Node && op.custom_l0) {
            for (auto tid : op.custom_l0->output_tids) {
                if (tid.valid()) fn(tid);
            }
            return;
        }
        if (op.out.valid()) fn(op.out);
        if ((op.kind == OpKind::RoPEBF16 || op.kind == OpKind::RoPEF16) && op.in1.valid()) {
            fn(op.in1);
        }
        if ((op.kind == OpKind::FusedAddRmsNormF32 ||
             op.kind == OpKind::FusedAddRmsNormBF16 ||
             op.kind == OpKind::FusedAddRmsNormF16) &&
            op.in3.valid()) {
            fn(op.in3);
        }
        if (op.kind == OpKind::DecodePrepareQkvBF16Ctrl ||
            op.kind == OpKind::DecodePrepareQgkvPartialBF16Ctrl ||
            op.kind == OpKind::GdnDecodeBF16Ctrl ||
            op.kind == OpKind::ArgmaxBF16) {
            for (auto tid : op.extra_ins) {
                if (tid.valid()) fn(tid);
            }
        }
    };

    auto op_uses_ctrl = [](OpKind kind) -> bool {
        return kind == OpKind::DynamicScaleStepF32 ||
               kind == OpKind::DecodePrepareQkvBF16Ctrl ||
               kind == OpKind::DecodePrepareQgkvPartialBF16Ctrl ||
               kind == OpKind::GdnDecodeBF16Ctrl ||
               kind == OpKind::SdpaDecodeBF16Ctrl;
    };

    auto op_writes_tid = [&](const OpNode& op, TensorId tid) -> bool {
        if (!tid.valid()) return false;
        bool matched = false;
        for_each_op_write(op, [&](TensorId ot) {
            if (!matched && tensors_may_alias(ot, tid)) matched = true;
        });
        return matched;
    };

    auto op_reads_tid = [&](const OpNode& op, TensorId tid) -> bool {
        if (!tid.valid()) return false;
        bool matched = false;
        for_each_op_read(op, [&](TensorId it) {
            if (!matched && tensors_may_alias(it, tid)) matched = true;
        });
        return matched;
    };

    auto virtual_producer_idx = [&](TensorId tid) -> int64_t {
        if (!tid.valid() || tensors_[static_cast<size_t>(tid.id)].is_external) return -1;
        int64_t prod = -1;
        for (size_t k = 0; k < ops_.size(); ++k) {
            if (!ops_[k].alive) continue;
            if (op_writes_tid(ops_[k], tid)) prod = static_cast<int64_t>(k);
        }
        return prod;
    };

    auto can_absorb_epilogue = [&](size_t head, size_t next_idx,
                                   TensorId extra_in, TensorId next_out) -> bool {
        if (extra_in.valid()) {
            if (!tensors_[static_cast<size_t>(extra_in.id)].is_external) {
                const int64_t prod = virtual_producer_idx(extra_in);
                if (prod < 0 || static_cast<size_t>(prod) >= head) {
                    return false;
                }
            }
            // No op in [head .. next_idx - 1] may write extra_in (or alias it).
            for (size_t k = head; k < next_idx; ++k) {
                if (!ops_[k].alive) continue;
                if (op_writes_tid(ops_[k], extra_in)) return false;
            }
        }
        // Writing next_out directly from `head` must not alias any input read by `head` or extra_in.
        if (op_reads_tid(ops_[head], next_out) ||
            (extra_in.valid() && tensors_may_alias(next_out, extra_in))) {
            return false;
        }
        // Moving write of next_out up to `head` must not conflict with any op in (head .. next_idx).
        for (size_t k = head + 1; k < next_idx; ++k) {
            if (!ops_[k].alive) continue;
            if (op_reads_tid(ops_[k], next_out) || op_writes_tid(ops_[k], next_out)) {
                return false;
            }
        }
        return true;
    };

    auto recompute_consumers = [&]() {
        for (auto& td : tensors_) td.consumer_count = 0;
        for (const auto& op : ops_) {
            if (!op.alive) continue;
            for_each_op_read(op, [&](TensorId tid) {
                tensors_[tid.id].consumer_count++;
            });
        }
    };
    recompute_consumers();

    // --- Pass 1: Epilogue Absorption + Horizontal Dual-Tile SwiGLU GEMM Fusion ---
    if (enable_fusion) {
        auto op_uses_tid = [&](const OpNode& op, int32_t tid_val) -> bool {
            bool found = false;
            for_each_op_read(op, [&](TensorId tid) {
                if (tid.id == tid_val) found = true;
            });
            return found;
        };

        for (size_t i = 0; i < ops_.size(); ++i) {
            if (!ops_[i].alive) continue;

            // 1a. Absorb trailing Bias / SiLU / GELU / ReLU / ResidualAdd into BF16 / F16 GEMM.
            const bool is_bf16_gemm =
                (ops_[i].kind == OpKind::GemmBF16 ||
                 ops_[i].kind == OpKind::GemmBF16NT ||
                 ops_[i].kind == OpKind::GemmBF16Ext);
            const bool is_f16_gemm =
                (ops_[i].kind == OpKind::GemmF16 &&
                 tensors_[ops_[i].out.id].view.dtype == DType::F16);

            if (is_bf16_gemm || is_f16_gemm) {
                bool changed = true;
                while (changed) {
                    changed = false;
                    TensorId cur_out = ops_[i].out;
                    if (tensors_[cur_out.id].is_external ||
                        tensors_[cur_out.id].consumer_count != 1) {
                        break;
                    }
                    size_t next_idx = ops_.size();
                    bool blocked_by_write = false;
                    for (size_t j = i + 1; j < ops_.size(); ++j) {
                        if (!ops_[j].alive) continue;
                        if (op_uses_tid(ops_[j], cur_out.id)) {
                            next_idx = j;
                            break;
                        }
                        if (op_writes_tid(ops_[j], cur_out) ||
                            ops_[j].kind == OpKind::CustomL0Node) {
                            blocked_by_write = true;
                            break;
                        }
                    }
                    if (blocked_by_write || next_idx >= ops_.size()) break;

                    auto& next = ops_[next_idx];
                    if (is_bf16_gemm) {
                        if (next.kind == OpKind::BiasAddBF16 && next.in0.id == cur_out.id &&
                            ops_[i].epilogue == EpilogueKind::None &&
                            can_absorb_epilogue(i, next_idx, next.in1, next.out)) {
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
                                    ops_[i].epilogue == EpilogueKind::Bias) &&
                                   can_absorb_epilogue(i, next_idx, TensorId{}, next.out)) {
                            ops_[i].epilogue = (ops_[i].epilogue == EpilogueKind::Bias)
                                                   ? EpilogueKind::BiasSiLU
                                                   : EpilogueKind::SiLU;
                            ops_[i].out = next.out;
                            tensors_[cur_out.id].eliminated = true;
                            next.alive = false;
                            stats.absorbed_epilogues++;
                            changed = true;
                            recompute_consumers();
                        } else if (next.kind == OpKind::GeluBF16 && next.in0.id == cur_out.id &&
                                   (ops_[i].epilogue == EpilogueKind::None ||
                                    ops_[i].epilogue == EpilogueKind::Bias) &&
                                   can_absorb_epilogue(i, next_idx, TensorId{}, next.out)) {
                            ops_[i].epilogue = (ops_[i].epilogue == EpilogueKind::Bias)
                                                   ? EpilogueKind::BiasGELU
                                                   : EpilogueKind::GELU;
                            ops_[i].out = next.out;
                            tensors_[cur_out.id].eliminated = true;
                            next.alive = false;
                            stats.absorbed_epilogues++;
                            changed = true;
                            recompute_consumers();
                        } else if (next.kind == OpKind::ReLUBF16 && next.in0.id == cur_out.id &&
                                   (ops_[i].epilogue == EpilogueKind::None ||
                                    ops_[i].epilogue == EpilogueKind::Bias) &&
                                   can_absorb_epilogue(i, next_idx, TensorId{}, next.out)) {
                            ops_[i].epilogue = (ops_[i].epilogue == EpilogueKind::Bias)
                                                   ? EpilogueKind::BiasReLU
                                                   : EpilogueKind::ReLU;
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
                            if (can_absorb_epilogue(i, next_idx, res_id, next.out)) {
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
                    } else { // is_f16_gemm
                        if (next.kind == OpKind::BiasAddF16 && next.in0.id == cur_out.id &&
                            ops_[i].epilogue == EpilogueKind::None &&
                            can_absorb_epilogue(i, next_idx, next.in1, next.out)) {
                            ops_[i].epilogue = EpilogueKind::Bias;
                            ops_[i].in2 = next.in1;
                            ops_[i].out = next.out;
                            tensors_[cur_out.id].eliminated = true;
                            next.alive = false;
                            stats.absorbed_epilogues++;
                            changed = true;
                            recompute_consumers();
                        } else if (next.kind == OpKind::SiLUF16 && next.in0.id == cur_out.id &&
                                   (ops_[i].epilogue == EpilogueKind::None ||
                                    ops_[i].epilogue == EpilogueKind::Bias) &&
                                   can_absorb_epilogue(i, next_idx, TensorId{}, next.out)) {
                            ops_[i].epilogue = (ops_[i].epilogue == EpilogueKind::Bias)
                                                   ? EpilogueKind::BiasSiLU
                                                   : EpilogueKind::SiLU;
                            ops_[i].out = next.out;
                            tensors_[cur_out.id].eliminated = true;
                            next.alive = false;
                            stats.absorbed_epilogues++;
                            changed = true;
                            recompute_consumers();
                        } else if (next.kind == OpKind::GELUF16 && next.in0.id == cur_out.id &&
                                   (ops_[i].epilogue == EpilogueKind::None ||
                                    ops_[i].epilogue == EpilogueKind::Bias) &&
                                   can_absorb_epilogue(i, next_idx, TensorId{}, next.out)) {
                            ops_[i].epilogue = (ops_[i].epilogue == EpilogueKind::Bias)
                                                   ? EpilogueKind::BiasGELU
                                                   : EpilogueKind::GELU;
                            ops_[i].out = next.out;
                            tensors_[cur_out.id].eliminated = true;
                            next.alive = false;
                            stats.absorbed_epilogues++;
                            changed = true;
                            recompute_consumers();
                        } else if (next.kind == OpKind::ResidualAddF16 &&
                                   (next.in0.id == cur_out.id || next.in1.id == cur_out.id) &&
                                   (ops_[i].epilogue == EpilogueKind::None ||
                                    ops_[i].epilogue == EpilogueKind::Bias)) {
                            TensorId res_id = (next.in0.id == cur_out.id) ? next.in1 : next.in0;
                            if (can_absorb_epilogue(i, next_idx, res_id, next.out)) {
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
            bool blocked_a = false, blocked_b = false;
            for (size_t j = 0; j < m; ++j) {
                if (!ops_[j].alive) continue;
                if (op_writes_tid(ops_[j], lhs)) {
                    if (ops_[j].kind == OpKind::GemmBF16 && ops_[j].out.id == lhs.id) {
                        idx_a = static_cast<int>(j);
                        blocked_a = false;
                    } else {
                        idx_a = -1;
                        blocked_a = true;
                    }
                }
                if (op_writes_tid(ops_[j], rhs)) {
                    if (ops_[j].kind == OpKind::GemmBF16 && ops_[j].out.id == rhs.id) {
                        idx_b = static_cast<int>(j);
                        blocked_b = false;
                    } else {
                        idx_b = -1;
                        blocked_b = true;
                    }
                }
                if (ops_[j].kind == OpKind::CustomL0Node) {
                    if (idx_a >= 0) blocked_a = true;
                    if (idx_b >= 0) blocked_b = true;
                }
            }
            if (blocked_a || blocked_b || idx_a < 0 || idx_b < 0 || idx_a == idx_b) continue;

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

            // Verify deferring gate_idx / up_idx to position `m` sees no intervening writes
            // (or in-place/alias overwrites) to any of their inputs.
            auto inputs_clobbered_before_m = [&](int branch_idx, bool has_b) -> bool {
                const auto& b_op = ops_[static_cast<size_t>(branch_idx)];
                for (size_t k = static_cast<size_t>(branch_idx) + 1; k < m; ++k) {
                    if (!ops_[k].alive) continue;
                    if (op_writes_tid(ops_[k], b_op.in0) ||
                        op_writes_tid(ops_[k], b_op.in1) ||
                        (has_b && op_writes_tid(ops_[k], b_op.in2))) {
                        return true;
                    }
                }
                return false;
            };
            if (inputs_clobbered_before_m(gate_idx, gate_bias) ||
                inputs_clobbered_before_m(up_idx, up_bias)) {
                continue;
            }
            // Reject fusion if the SwiGLU output aliases any input of either branch GEMM.
            if (tensors_may_alias(ops_[m].out, ops_[gate_idx].in0) ||
                tensors_may_alias(ops_[m].out, ops_[gate_idx].in1) ||
                tensors_may_alias(ops_[m].out, ops_[up_idx].in1) ||
                (gate_bias && tensors_may_alias(ops_[m].out, ops_[gate_idx].in2)) ||
                (up_bias && tensors_may_alias(ops_[m].out, ops_[up_idx].in2))) {
                continue;
            }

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

        // --- Pass 2: Hand-Tuned Domain-I Add + RMSNorm Fusion (F32, BF16 & F16) ---
        auto can_fuse_add_rmsnorm = [&](size_t add_idx, size_t norm_idx) -> bool {
            const auto& add_op = ops_[add_idx];
            const auto& norm_op = ops_[norm_idx];
            // Weight must be ready before add_idx and must not alias sum_id.
            if (!can_absorb_epilogue(add_idx, norm_idx, norm_op.in1, norm_op.out)) {
                return false;
            }
            // Norm output and sum output must not alias norm weight, and norm output must not alias add inputs/sum.
            if (tensors_may_alias(norm_op.out, add_op.in0) ||
                tensors_may_alias(norm_op.out, add_op.in1) ||
                tensors_may_alias(norm_op.out, add_op.out) ||
                tensors_may_alias(norm_op.out, norm_op.in1) ||
                tensors_may_alias(add_op.out, norm_op.in1)) {
                return false;
            }
            return true;
        };
        for (size_t i = 0; i < ops_.size(); ++i) {
            if (!ops_[i].alive) continue;
            if (ops_[i].kind == OpKind::ResidualAddF32) {
                TensorId sum_id = ops_[i].out;
                for (size_t j = i + 1; j < ops_.size(); ++j) {
                    if (!ops_[j].alive) continue;
                    if (ops_[j].kind == OpKind::RmsNormF32 && ops_[j].in0.id == sum_id.id &&
                        can_fuse_add_rmsnorm(i, j)) {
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
                    if (ops_[j].kind == OpKind::RmsNormBF16 && ops_[j].in0.id == sum_id.id &&
                        can_fuse_add_rmsnorm(i, j)) {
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
            } else if (ops_[i].kind == OpKind::ResidualAddF16) {
                TensorId sum_id = ops_[i].out;
                for (size_t j = i + 1; j < ops_.size(); ++j) {
                    if (!ops_[j].alive) continue;
                    if (ops_[j].kind == OpKind::RmsNormF16 && ops_[j].in0.id == sum_id.id &&
                        can_fuse_add_rmsnorm(i, j)) {
                        ops_[i].kind = OpKind::FusedAddRmsNormF16;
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

        // --- Pass 2.5: Tier-3 Generic Domain-I DAG Fusion v2 (OpenCL-C/SPIR-V + disk cache) ---
        if (enable_tier3_jit) {
            auto to_tier3_kind = [](OpKind k, bool& is_reduction, bool& in1_broadcast) -> int {
                is_reduction = false;
                in1_broadcast = false;
                switch (k) {
                    case OpKind::ResidualAddF32:
                    case OpKind::ResidualAddBF16:
                    case OpKind::ResidualAddF16:
                        return static_cast<int>(Tier3OpKind::Add);
                    case OpKind::MulF32:
                    case OpKind::MulBF16:
                    case OpKind::MulF16:
                        return static_cast<int>(Tier3OpKind::Mul);
                    case OpKind::BiasAddF32:
                    case OpKind::BiasAddBF16:
                    case OpKind::BiasAddF16:
                        in1_broadcast = true;
                        return static_cast<int>(Tier3OpKind::BiasAdd);
                    case OpKind::SiLUF32:
                    case OpKind::SiLUBF16:
                    case OpKind::SiLUF16:
                        return static_cast<int>(Tier3OpKind::SiLU);
                    case OpKind::GELUF32:
                    case OpKind::GeluBF16:
                    case OpKind::GELUF16:
                        return static_cast<int>(Tier3OpKind::GELU);
                    case OpKind::GeluErfF32:
                    case OpKind::GeluErfBF16:
                        return static_cast<int>(Tier3OpKind::GeluErf);
                    case OpKind::ScaleF32:
                    case OpKind::ScaleBF16:
                        return static_cast<int>(Tier3OpKind::Scale);
                    case OpKind::SubF32:
                    case OpKind::SubBF16:
                        return static_cast<int>(Tier3OpKind::Sub);
                    case OpKind::DivF32:
                    case OpKind::DivBF16:
                        return static_cast<int>(Tier3OpKind::Div);
                    case OpKind::MaxF32:
                    case OpKind::MaxBF16:
                        return static_cast<int>(Tier3OpKind::Max);
                    case OpKind::MinF32:
                    case OpKind::MinBF16:
                        return static_cast<int>(Tier3OpKind::Min);
                    case OpKind::ReLUF32:
                    case OpKind::ReLUBF16:
                        return static_cast<int>(Tier3OpKind::ReLU);
                    case OpKind::SigmoidF32:
                    case OpKind::SigmoidBF16:
                        return static_cast<int>(Tier3OpKind::Sigmoid);
                    case OpKind::TanhF32:
                    case OpKind::TanhBF16:
                        return static_cast<int>(Tier3OpKind::Tanh);
                    case OpKind::ExpF32:
                    case OpKind::ExpBF16:
                        return static_cast<int>(Tier3OpKind::Exp);
                    case OpKind::LogF32:
                    case OpKind::LogBF16:
                        return static_cast<int>(Tier3OpKind::Log);
                    case OpKind::SqrtF32:
                    case OpKind::SqrtBF16:
                        return static_cast<int>(Tier3OpKind::Sqrt);
                    case OpKind::RsqrtF32:
                    case OpKind::RsqrtBF16:
                        return static_cast<int>(Tier3OpKind::Rsqrt);
                    case OpKind::AbsF32:
                    case OpKind::AbsBF16:
                        return static_cast<int>(Tier3OpKind::Abs);
                    case OpKind::NegF32:
                    case OpKind::NegBF16:
                        return static_cast<int>(Tier3OpKind::Neg);
                    case OpKind::ClampF32:
                    case OpKind::ClampBF16:
                        return static_cast<int>(Tier3OpKind::Clamp);
                    case OpKind::CastTensor:
                        return static_cast<int>(Tier3OpKind::Cast);
                    case OpKind::RmsNormF32:
                    case OpKind::RmsNormBF16:
                    case OpKind::RmsNormF16:
                        is_reduction = true;
                        in1_broadcast = true;
                        return static_cast<int>(Tier3OpKind::RmsNorm);
                    case OpKind::LayerNormF32:
                    case OpKind::LayerNormBF16:
                    case OpKind::LayerNormF16:
                        is_reduction = true;
                        in1_broadcast = true;
                        return static_cast<int>(Tier3OpKind::LayerNorm);
                    case OpKind::SoftmaxF32:
                    case OpKind::SoftmaxBF16:
                    case OpKind::SoftmaxF16:
                        is_reduction = true;
                        return static_cast<int>(Tier3OpKind::Softmax);
                    default:
                        return -1;
                }
            };

            auto is_tier3_dtype = [](DType dt) -> bool {
                return dt == DType::F32 || dt == DType::BF16 || dt == DType::F16;
            };

            // Flatten any >=2D contiguous tensor [d0, ..., d_{k-2}, d_{k-1}] -> (rows, cols).
            auto flatten_row_col = [&](const TensorView& v, int64_t& rows, int64_t& cols) -> bool {
                if (!is_tier3_dtype(v.dtype) || v.ndim < 2) return false;
                cols = v.shape[v.ndim - 1];
                int64_t r = 1;
                for (int d = 0; d < v.ndim - 1; ++d) r *= v.shape[d];
                if (r <= 0 || cols <= 0) return false;
                rows = r;
                return true;
            };

            auto valid_tier3_tensor = [&](TensorId tid, int64_t rows, int64_t cols, bool allow_1d) -> bool {
                if (!tid.valid()) return true;
                const auto& v = tensors_[tid.id].view;
                if (!is_tier3_dtype(v.dtype)) return false;
                if (allow_1d && v.ndim == 1 && v.shape[0] == cols) return true;
                int64_t tr = 0, tc = 0;
                if (flatten_row_col(v, tr, tc) && tr == rows && tc == cols) return true;
                return false;
            };

            auto op_uses_any_tid = [&](const OpNode& op, const std::unordered_set<int32_t>& tids) -> bool {
                auto hit = [&](TensorId tid) { return tid.valid() && tids.count(tid.id) > 0; };
                if (op.kind == OpKind::Tier3FusedCluster && op.tier3) {
                    for (auto tid : op.tier3->input_tids) if (hit(tid)) return true;
                    return false;
                }
                if (op.kind == OpKind::CustomL0Node && op.custom_l0) {
                    for (auto tid : op.custom_l0->input_tids) if (hit(tid)) return true;
                    return false;
                }
                if (hit(op.in0) || hit(op.in1) || hit(op.in2) || hit(op.in3) || hit(op.in4)) return true;
                for (auto tid : op.extra_ins) if (hit(tid)) return true;
                return false;
            };

            size_t i = 0;
            while (i < ops_.size()) {
                if (!ops_[i].alive) {
                    ++i;
                    continue;
                }
                bool is_red0 = false, bcast0 = false;
                int tk0 = to_tier3_kind(ops_[i].kind, is_red0, bcast0);
                // Allow starting a candidate cluster on pointwise, Cast, OR row-reduction
                // (standalone reduction stays un-fused because we require cluster_ops.size() >= 2).
                if (tk0 < 0 || !ops_[i].out.valid()) {
                    ++i;
                    continue;
                }
                int64_t c_rows = 0, c_cols = 0;
                if (!flatten_row_col(tensors_[ops_[i].out.id].view, c_rows, c_cols)) {
                    ++i;
                    continue;
                }
                if (!valid_tier3_tensor(ops_[i].in0, c_rows, c_cols, !is_red0) ||
                    !valid_tier3_tensor(ops_[i].in1, c_rows, c_cols, true) ||
                    !valid_tier3_tensor(ops_[i].in2, c_rows, c_cols, is_red0) ||
                    !valid_tier3_tensor(ops_[i].out, c_rows, c_cols, false)) {
                    ++i;
                    continue;
                }
                // Reject in-place / self-aliasing seed ops (Tier-3 assumes disjoint inputs and outputs).
                if (tensors_may_alias(ops_[i].out, ops_[i].in0) ||
                    tensors_may_alias(ops_[i].out, ops_[i].in1) ||
                    tensors_may_alias(ops_[i].out, ops_[i].in2)) {
                    ++i;
                    continue;
                }

                std::vector<size_t> cluster_ops = {i};
                std::unordered_set<int32_t> produced_in_cluster = {ops_[i].out.id};
                std::unordered_set<int32_t> pre_red_produced;
                bool cluster_has_red = is_red0;
                Tier3OpKind cluster_red_kind = is_red0 ? static_cast<Tier3OpKind>(tk0) : Tier3OpKind::RmsNorm;
                int32_t cluster_red_node_idx = is_red0 ? 0 : -1;

                // Dependency-safe lookahead window: skip unrelated intervening ops up to 16 slots
                // while tracking their outputs & memory aliases so pulled-in ops never violate order.
                std::unordered_set<int32_t> skipped_outputs;
                std::vector<size_t> skipped_op_indices;
                int skipped_count = 0;
                constexpr int kMaxLookaheadSkip = 16;

                size_t j = i + 1;
                while (j < ops_.size() && skipped_count <= kMaxLookaheadSkip) {
                    if (!ops_[j].alive) {
                        ++j;
                        continue;
                    }
                    // CustomL0Node is a strict fusion barrier: never pull ops across it.
                    if (ops_[j].kind == OpKind::CustomL0Node) {
                        break;
                    }
                    auto record_skip = [&]() {
                        if (ops_[j].kind == OpKind::Tier3FusedCluster && ops_[j].tier3) {
                            for (auto ot : ops_[j].tier3->output_tids) skipped_outputs.insert(ot.id);
                        } else if (ops_[j].out.valid()) {
                            skipped_outputs.insert(ops_[j].out.id);
                        }
                        skipped_op_indices.push_back(j);
                        ++skipped_count;
                        ++j;
                    };

                    // Cannot pull in an op that depends on or aliases with any earlier skipped op.
                    if (!skipped_outputs.empty() && op_uses_any_tid(ops_[j], skipped_outputs)) {
                        record_skip();
                        continue;
                    }
                    bool alias_conflict = false;
                    for (size_t sk : skipped_op_indices) {
                        if (op_writes_tid(ops_[sk], ops_[j].in0) ||
                            op_writes_tid(ops_[sk], ops_[j].in1) ||
                            op_writes_tid(ops_[sk], ops_[j].in2) ||
                            op_reads_tid(ops_[sk], ops_[j].out) ||
                            op_writes_tid(ops_[sk], ops_[j].out)) {
                            alias_conflict = true;
                            break;
                        }
                    }
                    if (alias_conflict) {
                        record_skip();
                        continue;
                    }

                    bool is_red = false, bcast = false;
                    int tk = to_tier3_kind(ops_[j].kind, is_red, bcast);
                    if (tk < 0 || !ops_[j].out.valid()) {
                        record_skip();
                        continue;
                    }
                    // At most one row reduction per Domain-I cluster (supports Prologue -> Red -> Epilogue).
                    if (is_red && cluster_has_red) {
                        record_skip();
                        continue;
                    }
                    int64_t jr = 0, jc = 0;
                    if (!flatten_row_col(tensors_[ops_[j].out.id].view, jr, jc) ||
                        jr != c_rows || jc != c_cols) {
                        record_skip();
                        continue;
                    }
                    if (!valid_tier3_tensor(ops_[j].in0, c_rows, c_cols, !is_red) ||
                        !valid_tier3_tensor(ops_[j].in1, c_rows, c_cols, true) ||
                        !valid_tier3_tensor(ops_[j].in2, c_rows, c_cols, is_red) ||
                        !valid_tier3_tensor(ops_[j].out, c_rows, c_cols, false)) {
                        record_skip();
                        continue;
                    }

                    // Guard Pass 2.5 SSA assumption: reject in-place or repeated overwrites of
                    // any tensor already read or written inside this cluster.
                    bool ssa_conflict = (produced_in_cluster.count(ops_[j].out.id) > 0);
                    if (!ssa_conflict) {
                        for (size_t c_idx : cluster_ops) {
                            if (op_reads_tid(ops_[c_idx], ops_[j].out) ||
                                op_writes_tid(ops_[c_idx], ops_[j].out)) {
                                ssa_conflict = true;
                                break;
                            }
                        }
                    }
                    if (!ssa_conflict &&
                        (tensors_may_alias(ops_[j].out, ops_[j].in0) ||
                         tensors_may_alias(ops_[j].out, ops_[j].in1) ||
                         tensors_may_alias(ops_[j].out, ops_[j].in2))) {
                        ssa_conflict = true;
                    }
                    // Reject external inputs of ops_[j] that alias any output produced by this cluster.
                    if (!ssa_conflict) {
                        auto ext_aliases_cluster_out = [&](TensorId tid) -> bool {
                            if (!tid.valid() || produced_in_cluster.count(tid.id) > 0) return false;
                            for (size_t c_idx : cluster_ops) {
                                if (tensors_may_alias(tid, ops_[c_idx].out)) return true;
                            }
                            return false;
                        };
                        if (ext_aliases_cluster_out(ops_[j].in0) ||
                            ext_aliases_cluster_out(ops_[j].in1) ||
                            ext_aliases_cluster_out(ops_[j].in2)) {
                            ssa_conflict = true;
                        }
                    }
                    // Tier-3 codegen loads RmsNorm/LayerNorm weights & biases as external input pointers;
                    // reject cluster-produced norm weights/biases (or 1D broadcast operands).
                    if (!ssa_conflict && is_red &&
                        (tk == static_cast<int>(Tier3OpKind::RmsNorm) ||
                         tk == static_cast<int>(Tier3OpKind::LayerNorm))) {
                        if ((ops_[j].in1.valid() && produced_in_cluster.count(ops_[j].in1.id) > 0) ||
                            (ops_[j].in2.valid() && produced_in_cluster.count(ops_[j].in2.id) > 0)) {
                            ssa_conflict = true;
                        }
                    }
                    if (!ssa_conflict && bcast && !is_red &&
                        ops_[j].in1.valid() && produced_in_cluster.count(ops_[j].in1.id) > 0) {
                        ssa_conflict = true;
                    }
                    if (ssa_conflict) {
                        record_skip();
                        continue;
                    }

                    // Must consume at least one tensor produced inside this cluster to form a connected DAG.
                    bool connected = produced_in_cluster.count(ops_[j].in0.id) > 0 ||
                                     (ops_[j].in1.valid() && produced_in_cluster.count(ops_[j].in1.id) > 0) ||
                                     (ops_[j].in2.valid() && produced_in_cluster.count(ops_[j].in2.id) > 0);
                    if (!connected) {
                        record_skip();
                        continue;
                    }

                    // Epilogue nodes after a row reduction cannot read un-materialized prologue temporaries
                    // (they can read the reduction output, external inputs, or earlier epilogue outputs).
                    if (cluster_has_red && !pre_red_produced.empty()) {
                        const bool uses_pre_red =
                            pre_red_produced.count(ops_[j].in0.id) > 0 ||
                            (ops_[j].in1.valid() && pre_red_produced.count(ops_[j].in1.id) > 0) ||
                            (ops_[j].in2.valid() && pre_red_produced.count(ops_[j].in2.id) > 0);
                        if (uses_pre_red) {
                            record_skip();
                            continue;
                        }
                    }

                    if (is_red) {
                        pre_red_produced = produced_in_cluster;
                        cluster_has_red = true;
                        cluster_red_kind = static_cast<Tier3OpKind>(tk);
                        cluster_red_node_idx = static_cast<int32_t>(cluster_ops.size());
                    }
                    cluster_ops.push_back(j);
                    produced_in_cluster.insert(ops_[j].out.id);
                    ++j;
                }

                if (cluster_ops.size() >= 2) {
                    // Count how many consumers of each produced tensor exist OUTSIDE this cluster.
                    std::unordered_set<size_t> cluster_op_set(cluster_ops.begin(), cluster_ops.end());
                    std::unordered_map<int32_t, int> external_uses;
                    for (size_t k = 0; k < ops_.size(); ++k) {
                        if (!ops_[k].alive || cluster_op_set.count(k)) continue;
                        for_each_op_read(ops_[k], [&](TensorId tid) {
                            if (produced_in_cluster.count(tid.id)) {
                                external_uses[tid.id]++;
                            }
                        });
                    }

                    auto payload = std::make_shared<Tier3NodePayload>();
                    payload->spec.rows = c_rows;
                    payload->spec.cols = c_cols;
                    payload->spec.has_row_reduction = cluster_has_red;
                    payload->spec.reduction_kind = cluster_red_kind;
                    payload->spec.reduction_node_idx = cluster_red_node_idx;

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
                        const bool in0_is_ext = (produced_in_cluster.count(op.in0.id) == 0);
                        const bool in0_1d = in0_is_ext && (tensors_[op.in0.id].view.ndim == 1);
                        nd.in0 = get_or_add_val(op.in0, in0_is_ext, false, in0_1d);
                        if (op.in1.valid()) {
                            const bool in1_is_ext = (produced_in_cluster.count(op.in1.id) == 0);
                            const bool in1_1d = bcast || (in1_is_ext && tensors_[op.in1.id].view.ndim == 1);
                            nd.in1 = get_or_add_val(op.in1, in1_is_ext, false, in1_1d);
                        }
                        if (op.in2.valid()) {
                            const bool in2_is_ext = (produced_in_cluster.count(op.in2.id) == 0);
                            const bool in2_1d = (tensors_[op.in2.id].view.ndim == 1);
                            nd.in2 = get_or_add_val(op.in2, in2_is_ext, false, in2_1d);
                        }
                        const bool is_last_op = (op_idx == cluster_ops.back());
                        const bool needs_materialize =
                            is_last_op || tensors_[op.out.id].is_external || external_uses[op.out.id] > 0;
                        nd.out = get_or_add_val(op.out, false, needs_materialize, false);
                        if (nd.kind == Tier3OpKind::Scale || nd.kind == Tier3OpKind::Clamp) {
                            nd.param0 = op.param0;
                            nd.param1 = op.param1;
                        } else if (nd.kind == Tier3OpKind::RmsNorm || nd.kind == Tier3OpKind::LayerNorm) {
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
                    ++i; // Advance by 1 so skipped intervening ops still get their own fusion chance!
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
        if (!td.is_external && td.eliminated) {
            throw AurexException("GraphBuilder internal error: alive op references eliminated virtual tensor");
        }
        if (td.first_use < 0) td.first_use = step;
        td.last_use = step;
    };

    for (int step = 0; step < static_cast<int>(alive_indices.size()); ++step) {
        const auto& op = ops_[alive_indices[step]];
        for_each_op_read(op, [&](TensorId tid) { mark_use(tid, step); });
        for_each_op_write(op, [&](TensorId tid) { mark_use(tid, step); });
    }

    struct ArenaSlot {
        void* ptr = nullptr;
        size_t size = 0;
        int free_after_step = -1;
    };
    std::vector<ArenaSlot> slots;
    const size_t arena_start_used = arena_.used();
    struct ArenaRollbackGuard {
        DeviceArena& arena;
        size_t saved_offset;
        bool active = true;
        ~ArenaRollbackGuard() {
            if (active) arena.rewind(saved_offset);
        }
    } arena_guard{arena_, arena_start_used, true};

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
    // Allocate a stable graph-owned Arena scratch slice for any ReduceBF16 atomic path
    // so closed Command Lists never depend on Context::scratch_buffer().
    size_t max_reduce_scratch = 0;
    for (size_t idx : alive_indices) {
        const auto& op = ops_[idx];
        if (op.kind == OpKind::ReduceBF16) {
            const size_t sb = detail::reduce_bf16_scratch_bytes(
                tensors_[op.in0.id].view, tensors_[op.out.id].view, op.iarg0, op.reduce_op);
            if (sb > max_reduce_scratch) max_reduce_scratch = sb;
        }
    }
    void* reduce_scratch_ptr = nullptr;
    if (max_reduce_scratch > 0) {
        reduce_scratch_ptr = arena_.allocate(align256(max_reduce_scratch), 256);
    }
    stats.arena_bytes_used = arena_.used() - arena_start_used;

    // --- Pass 4: Emit Native Level Zero Regular Command List + AppendBarrier ---
    ExecutableGraph exec;
    exec.ctx_ = &ctx_;

    bool needs_ctrl = false;
    for (size_t idx : alive_indices) {
        if (op_uses_ctrl(ops_[idx].kind)) {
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
    if (dev_ts_pair) {
        ze_check(zeCommandListAppendBarrier(exec.cmd_list_, nullptr, 0, nullptr),
                 "zeCommandListAppendBarrier(ts0)");
        ze_check(zeCommandListAppendWriteGlobalTimestamp(
                     exec.cmd_list_, dev_ts_pair, nullptr, 0, nullptr),
                 "zeCommandListAppendWriteGlobalTimestamp(start)");
        ze_check(zeCommandListAppendBarrier(exec.cmd_list_, nullptr, 0, nullptr),
                 "zeCommandListAppendBarrier(ts1)");
    }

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
            case OpKind::GemmBF16NT: {
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                const TensorView* r_ptr = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = detail::append_gemm_bf16_nt_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view,
                    op.epilogue, b_ptr, r_ptr, op.param0);
                break;
            }
            case OpKind::GemmBF16Ext: {
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                const TensorView* r_ptr = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = detail::append_gemm_bf16_ext_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view,
                    op.epilogue, b_ptr, r_ptr, op.param0, op.bflag0);
                break;
            }
            case OpKind::BmmBF16:
                label = detail::append_bmm_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view,
                    op.bflag0, op.param0, op.bflag1);
                break;
            case OpKind::SwiGLUGemmBF16: {
                const TensorView* bg = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                const TensorView* bu = op.in4.valid() ? &tensors_[op.in4.id].view : nullptr;
                label = detail::append_swiglu_gemm_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, bg, bu);
                break;
            }
            case OpKind::SwiGLUGemmPackedBF16: {
                const TensorView* bgu = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = detail::append_swiglu_gemm_packed_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view, bgu);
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
            case OpKind::EmbeddingLookupBF16:
                label = detail::append_embedding_lookup_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::DecodePrepareQkvBF16Ctrl:
                label = detail::append_decode_prepare_qkv_bf16_ctrl_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.in3.id].view, tensors_[op.extra_ins[0].id].view,
                    tensors_[op.extra_ins[1].id].view, tensors_[op.out.id].view,
                    exec.d_ctrl_, op.iarg0, op.iarg1, op.iarg2, op.eps);
                break;
            case OpKind::DecodePrepareQgkvPartialBF16Ctrl:
                label = detail::append_decode_prepare_qgkv_partial_bf16_ctrl_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.extra_ins[0].id].view, tensors_[op.extra_ins[1].id].view,
                    tensors_[op.out.id].view, tensors_[op.extra_ins[2].id].view,
                    exec.d_ctrl_, op.iarg0, op.iarg1, op.iarg2, op.iarg3, op.param0, op.eps);
                break;
            case OpKind::GdnDecodeBF16Ctrl:
                label = detail::append_gdn_decode_bf16_ctrl_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.in3.id].view, tensors_[op.in4.id].view,
                    tensors_[op.extra_ins[0].id].view, tensors_[op.extra_ins[1].id].view,
                    tensors_[op.out.id].view, exec.d_ctrl_, op.iarg0, op.iarg1, op.eps, op.param0);
                break;
            case OpKind::SigmoidMulBF16:
                label = detail::append_sigmoid_mul_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::GemvBF16GateUpSwiGLU:
                label = detail::append_gemv_bf16_gate_up_swiglu_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::SdpaDecodeBF16Ctrl:
                label = detail::append_sdpa_decode_bf16_ctrl_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, exec.d_ctrl_, op.iarg0, op.iarg1,
                    op.iarg3, op.param0);
                break;
            case OpKind::FusedGateUpSwiGLUBF16:
                label = detail::append_fused_gate_up_swiglu_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.out.id].view);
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
            case OpKind::GemvNF4GateUpSwiGLUBF16: {
                const TensorView* qm = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = detail::append_gemv_nf4_gate_up_swiglu_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, op.iarg0, qm);
                break;
            }
            case OpKind::GemvINT4BF16:
                label = detail::append_gemv_int4_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, op.iarg0, /*s4_ba=*/false);
                break;
            case OpKind::GemmNF4BF16: {
                const TensorView* qm = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = detail::append_gemm_nf4_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, op.iarg0, qm);
                break;
            }
            case OpKind::GemmNF4GateUpSwiGLUBF16:
                label = detail::append_gemm_nf4_gate_up_swiglu_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, op.iarg0);
                break;
            case OpKind::EmbeddingLookupMlxAffineBF16:
                label = detail::append_embedding_lookup_mlx_affine_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.in3.id].view, tensors_[op.out.id].view,
                    op.iarg0, op.iarg1);
                break;
            case OpKind::GemvMlxAffineBF16:
                label = detail::append_gemv_mlx_affine_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.in3.id].view, tensors_[op.out.id].view,
                    op.iarg0, op.iarg1);
                break;
            case OpKind::GemvMlxAffineGateUpSwiGLUBF16:
                label = detail::append_gemv_mlx_affine_gate_up_swiglu_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.in3.id].view, tensors_[op.out.id].view,
                    op.iarg0, op.iarg1);
                break;
            case OpKind::GemmMlxAffineBF16:
                label = detail::append_gemm_mlx_affine_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.in3.id].view, tensors_[op.out.id].view,
                    op.iarg0, op.iarg1);
                break;
            case OpKind::ArgmaxBF16:
                label = detail::append_argmax_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view,
                    tensors_[op.extra_ins[0].id].view, tensors_[op.extra_ins[1].id].view,
                    tensors_[op.out.id].view, static_cast<int32_t*>(op.host_ptr));
                break;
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
            case OpKind::GeluBF16:
                label = detail::append_gelu_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::GeluErfBF16:
                label = detail::append_gelu_erf_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::ReLUBF16:
                label = detail::append_relu_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::SigmoidBF16:
                label = detail::append_sigmoid_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::TanhBF16:
                label = detail::append_tanh_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::ExpBF16:
                label = detail::append_exp_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::LogBF16:
                label = detail::append_log_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::SqrtBF16:
                label = detail::append_sqrt_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::RsqrtBF16:
                label = detail::append_rsqrt_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::AbsBF16:
                label = detail::append_abs_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::NegBF16:
                label = detail::append_neg_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::ClampBF16:
                label = detail::append_clamp_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, op.param0, op.param1, tensors_[op.out.id].view);
                break;
            case OpKind::ScaleBF16:
                label = detail::append_scale_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, op.param0, op.param1, tensors_[op.out.id].view);
                break;
            case OpKind::SubBF16:
                label = detail::append_sub_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::DivBF16:
                label = detail::append_div_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::MaxBF16:
                label = detail::append_max_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::MinBF16:
                label = detail::append_min_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::GeluErfF32:
                label = detail::append_gelu_erf_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::ReLUF32:
                label = detail::append_relu_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::SigmoidF32:
                label = detail::append_sigmoid_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::TanhF32:
                label = detail::append_tanh_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::ExpF32:
                label = detail::append_exp_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::LogF32:
                label = detail::append_log_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::SqrtF32:
                label = detail::append_sqrt_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::RsqrtF32:
                label = detail::append_rsqrt_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::AbsF32:
                label = detail::append_abs_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::NegF32:
                label = detail::append_neg_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::ClampF32:
                label = detail::append_clamp_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, op.param0, op.param1, tensors_[op.out.id].view);
                break;
            case OpKind::SubF32:
                label = detail::append_sub_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::DivF32:
                label = detail::append_div_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::MaxF32:
                label = detail::append_max_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::MinF32:
                label = detail::append_min_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::LayerNormBF16: {
                const TensorView* w_ptr = op.in1.valid() ? &tensors_[op.in1.id].view : nullptr;
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = detail::append_layernorm_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, w_ptr, b_ptr, tensors_[op.out.id].view, op.eps);
                break;
            }
            case OpKind::LayerNormF32: {
                const TensorView* w_ptr = op.in1.valid() ? &tensors_[op.in1.id].view : nullptr;
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = detail::append_layernorm_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, w_ptr, b_ptr, tensors_[op.out.id].view, op.eps);
                break;
            }
            case OpKind::GroupNormBF16: {
                const TensorView* w_ptr = op.in1.valid() ? &tensors_[op.in1.id].view : nullptr;
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = detail::append_groupnorm_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, op.iarg0, w_ptr, b_ptr, tensors_[op.out.id].view, op.eps);
                break;
            }
            case OpKind::GroupNormF32: {
                const TensorView* w_ptr = op.in1.valid() ? &tensors_[op.in1.id].view : nullptr;
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = detail::append_groupnorm_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, op.iarg0, w_ptr, b_ptr, tensors_[op.out.id].view, op.eps);
                break;
            }
            case OpKind::SoftmaxBF16:
                label = detail::append_softmax_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::ReduceBF16:
                label = detail::append_reduce_bf16_l0(
                    ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view,
                    op.iarg0, op.reduce_op, reduce_scratch_ptr);
                break;
            case OpKind::ReduceF32:
                label = detail::append_reduce_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view, op.iarg0, op.reduce_op);
                break;
            case OpKind::Transpose2D:
                label = detail::append_transpose_2d_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::Permute: {
                std::vector<int> pv(op.iparams.begin(), op.iparams.end());
                label = detail::append_permute_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view, pv);
                break;
            }
            case OpKind::CastTensor:
                label = detail::append_cast_tensor_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::Concat: {
                std::vector<TensorView> inv;
                inv.reserve(op.extra_ins.size());
                for (auto tid : op.extra_ins) inv.push_back(tensors_[tid.id].view);
                label = detail::append_concat_l0(ctx_, exec.cmd_list_, inv, tensors_[op.out.id].view, op.iarg0);
                break;
            }
            case OpKind::Conv2dBF16: {
                Conv2dParams p{op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3],
                               op.iparams[4], op.iparams[5], op.iparams[6], op.act_kind};
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = detail::append_conv2d_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, b_ptr, tensors_[op.out.id].view, p);
                break;
            }
            case OpKind::Conv2dF32: {
                Conv2dParams p{op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3],
                               op.iparams[4], op.iparams[5], op.iparams[6], op.act_kind};
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = detail::append_conv2d_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, b_ptr, tensors_[op.out.id].view, p);
                break;
            }
            case OpKind::Conv1dBF16: {
                Conv1dParams p{op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3], op.iparams[4], op.act_kind};
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = detail::append_conv1d_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, b_ptr, tensors_[op.out.id].view, p);
                break;
            }
            case OpKind::Conv1dF32: {
                Conv1dParams p{op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3], op.iparams[4], op.act_kind};
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = detail::append_conv1d_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, b_ptr, tensors_[op.out.id].view, p);
                break;
            }
            case OpKind::ConvTranspose1dBF16: {
                ConvTranspose1dParams p{op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3], op.iparams[4], op.act_kind};
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = detail::append_conv_transpose1d_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, b_ptr, tensors_[op.out.id].view, p);
                break;
            }
            case OpKind::ConvTranspose1dF32: {
                ConvTranspose1dParams p{op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3], op.iparams[4], op.act_kind};
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = detail::append_conv_transpose1d_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, b_ptr, tensors_[op.out.id].view, p);
                break;
            }
            case OpKind::ConvTranspose2dBF16: {
                ConvTranspose2dParams p{op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3],
                                        op.iparams[4], op.iparams[5], op.iparams[6], op.iparams[7], op.iparams[8], op.act_kind};
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = detail::append_conv_transpose2d_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, b_ptr, tensors_[op.out.id].view, p);
                break;
            }
            case OpKind::ConvTranspose2dF32: {
                ConvTranspose2dParams p{op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3],
                                        op.iparams[4], op.iparams[5], op.iparams[6], op.iparams[7], op.iparams[8], op.act_kind};
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = detail::append_conv_transpose2d_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, b_ptr, tensors_[op.out.id].view, p);
                break;
            }
            case OpKind::Pool2dBF16:
                label = detail::append_pool2d_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view,
                                                      op.pool_kind, op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3], op.iparams[4], op.iparams[5]);
                break;
            case OpKind::Pool2dF32:
                label = detail::append_pool2d_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view,
                                                     op.pool_kind, op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3], op.iparams[4], op.iparams[5]);
                break;
            case OpKind::Resample2dBF16:
                label = detail::append_resample2d_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view, op.resample_mode, op.bflag0);
                break;
            case OpKind::Resample2dF32:
                label = detail::append_resample2d_f32_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view, op.resample_mode, op.bflag0);
                break;
            case OpKind::GemmF16: {
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                const TensorView* r_ptr = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = detail::append_gemm_f16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view, op.epilogue, b_ptr, r_ptr);
                break;
            }
            case OpKind::GemvF16:
                label = detail::append_gemv_f16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::RmsNormF16:
                label = detail::append_rmsnorm_f16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view, op.eps);
                break;
            case OpKind::FusedAddRmsNormF16:
                label = detail::append_fused_add_rmsnorm_f16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.in2.id].view, tensors_[op.in3.id].view, tensors_[op.out.id].view, op.eps);
                break;
            case OpKind::LayerNormF16: {
                const TensorView* w_ptr = op.in1.valid() ? &tensors_[op.in1.id].view : nullptr;
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = detail::append_layernorm_f16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, w_ptr, b_ptr, tensors_[op.out.id].view, op.eps);
                break;
            }
            case OpKind::SoftmaxF16:
                label = detail::append_softmax_f16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::RoPEF16: {
                const TensorView* k_ptr = op.in1.valid() ? &tensors_[op.in1.id].view : nullptr;
                label = detail::append_rope_f16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, k_ptr, op.iarg0, op.iarg1, op.iarg2, op.iarg3, op.iarg4, op.param0);
                break;
            }
            case OpKind::SdpaDecodeF16:
                label = detail::append_sdpa_decode_f16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.in2.id].view, tensors_[op.out.id].view, op.iarg0, op.iarg1, op.iarg2, op.iarg3, op.param0);
                break;
            case OpKind::ResidualAddF16:
                label = detail::append_residual_add_f16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::MulF16:
                label = detail::append_mul_f16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::BiasAddF16:
                label = detail::append_bias_add_f16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::SiLUF16:
                label = detail::append_silu_f16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::GELUF16:
                label = detail::append_gelu_f16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::GroupedGemmBF16: {
                const TensorView* b_ptr = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = detail::append_grouped_gemm_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.in2.id].view, tensors_[op.out.id].view, op.bflag0, b_ptr);
                break;
            }
            case OpKind::GemvW8A16BF16: {
                const TensorView* zp_ptr = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                const TensorView* b_ptr = op.in4.valid() ? &tensors_[op.in4.id].view : nullptr;
                label = detail::append_gemv_w8a16_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.in2.id].view, tensors_[op.out.id].view, op.iarg0, zp_ptr, b_ptr);
                break;
            }
            case OpKind::GemmW8A16BF16: {
                const TensorView* zp_ptr = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                const TensorView* b_ptr = op.in4.valid() ? &tensors_[op.in4.id].view : nullptr;
                label = detail::append_gemm_w8a16_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.in2.id].view, tensors_[op.out.id].view, op.iarg0, zp_ptr, b_ptr);
                break;
            }
            case OpKind::GemmW8A8BF16: {
                const TensorView* b_ptr = op.in4.valid() ? &tensors_[op.in4.id].view : nullptr;
                label = detail::append_gemm_w8a8_bf16_l0(ctx_, exec.cmd_list_, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.in2.id].view, tensors_[op.in3.id].view, tensors_[op.out.id].view, b_ptr);
                break;
            }
            case OpKind::CustomL0Node: {
                std::vector<void*> in_ptrs, out_ptrs;
                in_ptrs.reserve(op.custom_l0->input_tids.size());
                out_ptrs.reserve(op.custom_l0->output_tids.size());
                for (auto tid : op.custom_l0->input_tids) {
                    in_ptrs.push_back(tensors_[tid.id].view.data);
                }
                for (auto tid : op.custom_l0->output_tids) {
                    out_ptrs.push_back(tensors_[tid.id].view.data);
                }
                op.custom_l0->callback(exec.cmd_list_, in_ptrs, out_ptrs);
                label = op.custom_l0->label;
                break;
            }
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

    if (dev_ts_pair) {
        ze_check(zeCommandListAppendBarrier(exec.cmd_list_, nullptr, 0, nullptr),
                 "zeCommandListAppendBarrier(ts2)");
        ze_check(zeCommandListAppendWriteGlobalTimestamp(
                     exec.cmd_list_, dev_ts_pair + 1, nullptr, 0, nullptr),
                 "zeCommandListAppendWriteGlobalTimestamp(end)");
    }
    ze_check(zeCommandListClose(exec.cmd_list_), "zeCommandListClose");
    stats.lowered_kernels = alive_indices.size();
    stats.compile_us = steady_now_us() - t0;
    exec.stats_ = std::move(stats);
    arena_guard.active = false;
    return exec;
}

} // namespace aurex
