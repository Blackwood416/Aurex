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

template <typename TensorVec>
inline const TensorView& checked_tensor_view(const TensorVec& tensors,
                                             TensorId tid, const char* what) {
    if (!tid.valid() || static_cast<size_t>(tid.id) >= tensors.size()) {
        throw AurexException(std::string(what) + ": invalid TensorId");
    }
    return tensors[static_cast<size_t>(tid.id)].view;
}

inline int normalize_axis_checked(int ndim, int axis, const char* what) {
    if (ndim < 1 || ndim > 4) {
        throw AurexException(std::string(what) + ": tensor ndim must be in [1, 4]");
    }
    const int ax = (axis < 0) ? (ndim + axis) : axis;
    if (ax < 0 || ax >= ndim) {
        throw AurexException(std::string(what) + ": axis out of range for tensor rank");
    }
    return ax;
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
    if (out.valid()) {
        if (static_cast<size_t>(out.id) >= tensors_.size()) {
            throw AurexException("GraphBuilder: explicit output TensorId out of range");
        }
        return out;
    }
    return alloc_virtual_1d(n, dt);
}

TensorId GraphBuilder::ensure_out_2d(TensorId out, int64_t rows, int64_t cols, DType dt) {
    ensure_not_compiled("op recording");
    if (out.valid()) {
        if (static_cast<size_t>(out.id) >= tensors_.size()) {
            throw AurexException("GraphBuilder: explicit output TensorId out of range");
        }
        return out;
    }
    return alloc_virtual_2d(rows, cols, dt);
}

TensorId GraphBuilder::ensure_out_3d(TensorId out, int64_t d0, int64_t d1, int64_t d2, DType dt) {
    ensure_not_compiled("op recording");
    if (out.valid()) {
        if (static_cast<size_t>(out.id) >= tensors_.size()) {
            throw AurexException("GraphBuilder: explicit output TensorId out of range");
        }
        return out;
    }
    return alloc_virtual_3d(d0, d1, d2, dt);
}

TensorId GraphBuilder::ensure_out_4d(TensorId out, int64_t d0, int64_t d1, int64_t d2, int64_t d3, DType dt) {
    ensure_not_compiled("op recording");
    if (out.valid()) {
        if (static_cast<size_t>(out.id) >= tensors_.size()) {
            throw AurexException("GraphBuilder: explicit output TensorId out of range");
        }
        return out;
    }
    return alloc_virtual_4d(d0, d1, d2, d3, dt);
}

TensorId GraphBuilder::ensure_out_like(TensorId out, const TensorView& like, DType dt) {
    ensure_not_compiled("op recording");
    if (out.valid()) {
        if (static_cast<size_t>(out.id) >= tensors_.size()) {
            throw AurexException("GraphBuilder: explicit output TensorId out of range");
        }
        return out;
    }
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
    ensure_not_compiled("gemm_bf16");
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
    ensure_not_compiled("gemm_bf16_nt");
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
    ensure_not_compiled("gemm_bf16_ext");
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
    ensure_not_compiled("bmm_bf16");
    const auto& va = checked_tensor_view(tensors_, a, "GraphBuilder::bmm_bf16");
    const auto& vb = checked_tensor_view(tensors_, b, "GraphBuilder::bmm_bf16");
    if ((va.ndim != 3 && va.ndim != 4) || (vb.ndim < 2 || vb.ndim > 4)) {
        throw AurexException("GraphBuilder::bmm_bf16: requires 3D/4D A and 2D/3D/4D B");
    }
    const int64_t m = va.shape[va.ndim - 2];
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
    ensure_not_compiled("swiglu_gemm_bf16");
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
    ensure_not_compiled("swiglu_gemm_packed_bf16");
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
    ensure_not_compiled("gemm_int8");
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
    ensure_not_compiled("sdpa_decode_bf16");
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
    ensure_not_compiled("sdpa_prefill_bf16");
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
    ensure_not_compiled("embedding_lookup_bf16");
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
    ensure_not_compiled("decode_prepare_qkv_bf16_ctrl");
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
    ensure_not_compiled("decode_prepare_qgkv_partial_bf16_ctrl");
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
    ensure_not_compiled("gdn_decode_bf16_ctrl");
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
    ensure_not_compiled("sigmoid_mul_bf16");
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
    ensure_not_compiled("gemv_bf16_gate_up_swiglu");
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
    ensure_not_compiled("sdpa_decode_bf16_ctrl");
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
    ensure_not_compiled("fused_gate_up_swiglu_bf16");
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
    ensure_not_compiled("rmsnorm_bf16");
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
    ensure_not_compiled("fused_add_rmsnorm_bf16");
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
    ensure_not_compiled("gemv_bf16");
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
    ensure_not_compiled("gemv_nf4_bf16");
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
    ensure_not_compiled("gemv_nf4_gate_up_swiglu_bf16");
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
    ensure_not_compiled("gemv_int4_bf16");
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
    ensure_not_compiled("gemm_nf4_bf16");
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
    ensure_not_compiled("gemm_nf4_gate_up_swiglu_bf16");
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
    ensure_not_compiled("gemm_int4_bf16");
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
    ensure_not_compiled("bias_add_bf16");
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
    ensure_not_compiled("silu_bf16");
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
    ensure_not_compiled("mul_bf16");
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
    ensure_not_compiled("residual_add_bf16");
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
    ensure_not_compiled("residual_add_f32");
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
    ensure_not_compiled("mul_f32");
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
    ensure_not_compiled("bias_add_f32");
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
    ensure_not_compiled("silu_f32");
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
    ensure_not_compiled("gelu_f32");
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
    ensure_not_compiled("scale_f32");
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
    ensure_not_compiled("rmsnorm_f32");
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
    ensure_not_compiled("softmax_f32");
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
    ensure_not_compiled("gemv_f32");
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
    ensure_not_compiled("dynamic_scale_step_f32");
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
    ensure_not_compiled("clamp_bf16");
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
    ensure_not_compiled("scale_bf16");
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
    ensure_not_compiled("clamp_f32");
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
    ensure_not_compiled("layernorm_bf16");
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
    ensure_not_compiled("layernorm_f32");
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
    ensure_not_compiled("groupnorm_bf16");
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
    ensure_not_compiled("groupnorm_f32");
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
    ensure_not_compiled("softmax_bf16");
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
    const int ax = normalize_axis_checked(nd, axis, "GraphBuilder::reduce");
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
    const auto& vi = checked_tensor_view(tensors_, in, "GraphBuilder::reduce_bf16");
    (void)normalize_axis_checked(vi.ndim, axis, "GraphBuilder::reduce_bf16");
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
    const auto& vi = checked_tensor_view(tensors_, in, "GraphBuilder::reduce_f32");
    (void)normalize_axis_checked(vi.ndim, axis, "GraphBuilder::reduce_f32");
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
    ensure_not_compiled("transpose_2d");
    const auto& vi = checked_tensor_view(tensors_, in, "GraphBuilder::transpose_2d");
    if (vi.ndim != 2) {
        throw AurexException("GraphBuilder::transpose_2d requires a 2D input tensor");
    }
    out = ensure_out_2d(out, vi.shape[1], vi.shape[0], vi.dtype);
    OpNode node;
    node.kind = OpKind::Transpose2D;
    node.in0 = in;
    node.out = out;
    ops_.push_back(node);
    return out;
}

TensorId GraphBuilder::permute(TensorId in, const std::vector<int>& perm, TensorId out) {
    ensure_not_compiled("permute");
    const auto& vi = checked_tensor_view(tensors_, in, "GraphBuilder::permute");
    if (vi.ndim < 1 || vi.ndim > 4) {
        throw AurexException("GraphBuilder::permute: input tensor ndim must be in [1, 4]");
    }
    if (perm.size() != static_cast<size_t>(vi.ndim)) {
        throw AurexException("GraphBuilder::permute: permutation length must match input ndim");
    }
    bool seen[4] = {false, false, false, false};
    for (int i = 0; i < vi.ndim; ++i) {
        const int axis = perm[static_cast<size_t>(i)];
        if (axis < 0 || axis >= vi.ndim) {
            throw AurexException("GraphBuilder::permute: permutation axis out of bounds");
        }
        if (seen[axis]) {
            throw AurexException("GraphBuilder::permute: duplicate axis in permutation");
        }
        seen[axis] = true;
    }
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
    ensure_not_compiled("cast_tensor");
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
    ensure_not_compiled("concat");
    if (inputs.empty()) {
        throw AurexException("GraphBuilder::concat requires at least 1 input");
    }
    const auto& v0 = checked_tensor_view(tensors_, inputs[0], "GraphBuilder::concat");
    const int ax = normalize_axis_checked(v0.ndim, axis, "GraphBuilder::concat");
    int64_t sum_ax = 0;
    for (TensorId tid : inputs) {
        const auto& vt = checked_tensor_view(tensors_, tid, "GraphBuilder::concat");
        if (vt.ndim != v0.ndim || vt.dtype != v0.dtype) {
            throw AurexException("GraphBuilder::concat: input rank or dtype mismatch");
        }
        for (int d = 0; d < v0.ndim; ++d) {
            if (d != ax && vt.shape[d] != v0.shape[d]) {
                throw AurexException("GraphBuilder::concat: non-concat dimension mismatch");
            }
        }
        if (vt.shape[ax] <= 0 || sum_ax > INT64_MAX - vt.shape[ax]) {
            throw AurexException("GraphBuilder::concat: invalid or overflowing concat dimension");
        }
        sum_ax += vt.shape[ax];
    }
    if (!out.valid()) {
        TensorView cv = v0;
        cv.data = nullptr;
        cv.layout = BLayout::RowMajor;
        cv.shape[ax] = sum_ax;
        if (cv.nbytes() == 0) {
            throw AurexException("GraphBuilder::concat: output size overflow");
        }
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
    ensure_not_compiled("conv2d_bf16");
    const auto& vi = checked_tensor_view(tensors_, input, "GraphBuilder::conv2d_bf16");
    const auto& vw = checked_tensor_view(tensors_, weight, "GraphBuilder::conv2d_bf16");
    if (vi.ndim != 4 || vw.ndim != 4) throw AurexException("GraphBuilder::conv2d_bf16 requires 4D input and weight");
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
    ensure_not_compiled("conv2d_f32");
    const auto& vi = checked_tensor_view(tensors_, input, "GraphBuilder::conv2d_f32");
    const auto& vw = checked_tensor_view(tensors_, weight, "GraphBuilder::conv2d_f32");
    if (vi.ndim != 4 || vw.ndim != 4) throw AurexException("GraphBuilder::conv2d_f32 requires 4D input and weight");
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
    ensure_not_compiled("conv1d_bf16");
    const auto& vi = checked_tensor_view(tensors_, input, "GraphBuilder::conv1d_bf16");
    const auto& vw = checked_tensor_view(tensors_, weight, "GraphBuilder::conv1d_bf16");
    if (vi.ndim != 3 || vw.ndim != 3) throw AurexException("GraphBuilder::conv1d_bf16 requires 3D input and weight");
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
    ensure_not_compiled("conv1d_f32");
    const auto& vi = checked_tensor_view(tensors_, input, "GraphBuilder::conv1d_f32");
    const auto& vw = checked_tensor_view(tensors_, weight, "GraphBuilder::conv1d_f32");
    if (vi.ndim != 3 || vw.ndim != 3) throw AurexException("GraphBuilder::conv1d_f32 requires 3D input and weight");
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
    ensure_not_compiled("conv_transpose1d_bf16");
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
    ensure_not_compiled("conv_transpose1d_f32");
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
    ensure_not_compiled("conv_transpose2d_bf16");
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
    ensure_not_compiled("conv_transpose2d_f32");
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
    ensure_not_compiled("pool2d_bf16");
    const auto& vi = checked_tensor_view(tensors_, input, "GraphBuilder::pool2d_bf16");
    if (vi.ndim != 4) throw AurexException("GraphBuilder::pool2d_bf16 requires 4D input");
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
    ensure_not_compiled("pool2d_f32");
    const auto& vi = checked_tensor_view(tensors_, input, "GraphBuilder::pool2d_f32");
    if (vi.ndim != 4) throw AurexException("GraphBuilder::pool2d_f32 requires 4D input");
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
    ensure_not_compiled("resample2d_bf16");
    const auto& vi = checked_tensor_view(tensors_, input, "GraphBuilder::resample2d_bf16");
    if (vi.ndim != 4 || out_h <= 0 || out_w <= 0) throw AurexException("GraphBuilder::resample2d_bf16 requires 4D input and positive out_h/out_w");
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
    ensure_not_compiled("resample2d_f32");
    const auto& vi = checked_tensor_view(tensors_, input, "GraphBuilder::resample2d_f32");
    if (vi.ndim != 4 || out_h <= 0 || out_w <= 0) throw AurexException("GraphBuilder::resample2d_f32 requires 4D input and positive out_h/out_w");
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
    ensure_not_compiled("gemm_f16");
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
    ensure_not_compiled("gemv_f16");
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
    ensure_not_compiled("rmsnorm_f16");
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
    ensure_not_compiled("layernorm_f16");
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
    ensure_not_compiled("softmax_f16");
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
    ensure_not_compiled("sdpa_decode_f16");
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
    ensure_not_compiled("residual_add_f16");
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
    ensure_not_compiled("mul_f16");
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
    ensure_not_compiled("bias_add_f16");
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
    ensure_not_compiled("silu_f16");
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
    ensure_not_compiled("gelu_f16");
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
    ensure_not_compiled("grouped_gemm_bf16");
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
    ensure_not_compiled("gemv_w8a16_bf16");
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
    ensure_not_compiled("gemm_w8a16_bf16");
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
    ensure_not_compiled("gemm_w8a8_bf16");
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


void GraphBuilder::custom_l0_node_ex(const std::vector<TensorId>& inputs,
                                     const std::vector<TensorId>& outputs,
                                     CustomL0CallbackEx callback,
                                     std::string label) {
    ensure_not_compiled("custom_l0_node_ex");
    if (!callback) {
        throw AurexException("custom_l0_node_ex: callback must not be null");
    }
    for (auto tid : inputs) {
        if (!tid.valid() || static_cast<size_t>(tid.id) >= tensors_.size()) {
            throw AurexException("custom_l0_node_ex: invalid input TensorId");
        }
    }
    for (auto tid : outputs) {
        if (!tid.valid() || static_cast<size_t>(tid.id) >= tensors_.size()) {
            throw AurexException("custom_l0_node_ex: invalid output TensorId");
        }
    }
    auto payload = std::make_shared<CustomL0NodePayload>();
    payload->input_tids = inputs;
    payload->output_tids = outputs;
    payload->label = label.empty() ? "custom_l0" : std::move(label);
    payload->callback_ex = std::move(callback);

    OpNode n{};
    n.kind = OpKind::CustomL0Node;
    n.custom_l0 = std::move(payload);
    ops_.push_back(std::move(n));
}

} // namespace aurex
