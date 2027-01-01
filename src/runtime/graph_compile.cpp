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

size_t align256_checked(size_t n, const char* what) {
    if (n > SIZE_MAX - 255u) {
        throw AurexException(std::string(what) + ": align256 size overflow");
    }
    return (n + 255u) & ~size_t{255u};
}
} // namespace

// --- ExecutableGraph ---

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
        std::vector<TensorDesc>& tensors;
        size_t saved_offset;
        std::vector<size_t> assigned_tids;
        bool active = true;
        ~ArenaRollbackGuard() {
            if (active) {
                for (size_t tid : assigned_tids) {
                    if (tid < tensors.size() && !tensors[tid].is_external) {
                        tensors[tid].view.data = nullptr;
                        tensors[tid].first_use = -1;
                        tensors[tid].last_use = -1;
                    }
                }
                arena.rewind(saved_offset);
            }
        }
    } arena_guard{arena_, tensors_, arena_start_used, {}, true};

    for (size_t tid = 0; tid < tensors_.size(); ++tid) {
        auto& td = tensors_[tid];
        if (td.is_external || td.eliminated || td.first_use < 0) continue;
        const size_t raw_bytes = td.view.nbytes();
        if (raw_bytes == 0) {
            throw AurexException("GraphBuilder::compile: virtual tensor has zero or overflowing byte size");
        }
        const size_t need = align256_checked(raw_bytes, "GraphBuilder::compile(tensor)");
        if (need > SIZE_MAX - stats.arena_bytes_unshared) {
            throw AurexException("GraphBuilder::compile: total virtual tensor bytes overflow");
        }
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
            arena_guard.assigned_tids.push_back(tid);
            slots[best_slot].free_after_step = td.last_use;
        } else {
            void* ptr = arena_.allocate(need, 256);
            td.view.data = ptr;
            arena_guard.assigned_tids.push_back(tid);
            slots.push_back(ArenaSlot{ptr, need, td.last_use});
        }
    }
    // Allocate a stable graph-owned Arena scratch slice for any ReduceBF16 atomic path
    // so closed Command Lists never depend on Context::scratch_buffer().
    size_t max_reduce_scratch = 0;
    for (size_t idx : alive_indices) {
        const auto& op = ops_[idx];
        if (op.kind == OpKind::ReduceBF16) {
            const size_t sb = l0::reduce_bf16_scratch_bytes(
                tensors_[op.in0.id].view, tensors_[op.out.id].view, op.iarg0, op.reduce_op);
            if (sb > max_reduce_scratch) max_reduce_scratch = sb;
        }
    }
    void* reduce_scratch_ptr = nullptr;
    if (max_reduce_scratch > 0) {
        reduce_scratch_ptr = arena_.allocate(align256_checked(max_reduce_scratch, "GraphBuilder::compile(reduce_scratch)"), 256);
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
        label = lower_op_node(op, exec.cmd_list_, exec.d_ctrl_, reduce_scratch_ptr);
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
