#include "aurex/graph.hpp"
#include "aurex/ops.hpp"
#include "aurex/ops_conv_pool.hpp"
#include "aurex/ops_eltwise_ext.hpp"
#include "aurex/ops_fp16.hpp"
#include "aurex/ops_gemm_ext.hpp"
#include "aurex/ops_hc_moe.hpp"
#include "aurex/ops_mlx_quant.hpp"
#include "aurex/ops_moe_quant.hpp"
#include "aurex/ops_mxfp4.hpp"
#include "aurex/ops_norm_tensor.hpp"
#include "internal/kernel_registry.hpp"

#include <string>
#include <vector>

namespace aurex {

std::string GraphBuilder::lower_op_node(const OpNode& op, ze_command_list_handle_t cmd_list,
                                        const GraphControl* d_ctrl, void* reduce_scratch_ptr) {
    std::string label;
        switch (op.kind) {
            case OpKind::GemmBF16: {
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                const TensorView* r_ptr = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = detail::append_gemm_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view,
                    op.epilogue, b_ptr, r_ptr);
                break;
            }
            case OpKind::GemmBF16NT: {
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                const TensorView* r_ptr = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = l0::append_gemm_bf16_nt_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view,
                    op.epilogue, b_ptr, r_ptr, op.param0);
                break;
            }
            case OpKind::GemmBF16Ext: {
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                const TensorView* r_ptr = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = l0::append_gemm_bf16_ext_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view,
                    op.epilogue, b_ptr, r_ptr, op.param0, op.bflag0);
                break;
            }
            case OpKind::BmmBF16:
                label = l0::append_bmm_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view,
                    op.bflag0, op.param0, op.bflag1);
                break;
            case OpKind::SwiGLUGemmBF16: {
                const TensorView* bg = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                const TensorView* bu = op.in4.valid() ? &tensors_[op.in4.id].view : nullptr;
                label = detail::append_swiglu_gemm_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, bg, bu);
                break;
            }
            case OpKind::SwiGLUGemmPackedBF16: {
                const TensorView* bgu = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = detail::append_swiglu_gemm_packed_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view, bgu);
                break;
            }
            case OpKind::GemmINT8: {
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                const TensorView* r_ptr = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = detail::append_gemm_int8_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view,
                    op.epilogue, b_ptr, r_ptr);
                break;
            }
            case OpKind::SdpaDecodeBF16:
                label = detail::append_sdpa_decode_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, op.iarg0, op.iarg1, op.iarg2, op.iarg3, op.param0);
                break;
            case OpKind::EmbeddingLookupBF16:
                label = detail::append_embedding_lookup_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::DecodePrepareQkvBF16Ctrl:
                label = detail::append_decode_prepare_qkv_bf16_ctrl_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.in3.id].view, tensors_[op.extra_ins[0].id].view,
                    tensors_[op.extra_ins[1].id].view, tensors_[op.out.id].view,
                    d_ctrl, op.iarg0, op.iarg1, op.iarg2, op.eps);
                break;
            case OpKind::DecodePrepareQgkvPartialBF16Ctrl:
                label = l0::append_decode_prepare_qgkv_partial_bf16_ctrl_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.extra_ins[0].id].view, tensors_[op.extra_ins[1].id].view,
                    tensors_[op.out.id].view, tensors_[op.extra_ins[2].id].view,
                    d_ctrl, op.iarg0, op.iarg1, op.iarg2, op.iarg3, op.param0, op.eps);
                break;
            case OpKind::GdnDecodeBF16Ctrl:
                label = detail::append_gdn_decode_bf16_ctrl_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.in3.id].view, tensors_[op.in4.id].view,
                    tensors_[op.extra_ins[0].id].view, tensors_[op.extra_ins[1].id].view,
                    tensors_[op.out.id].view, d_ctrl, op.iarg0, op.iarg1, op.eps, op.param0);
                break;
            case OpKind::SigmoidMulBF16:
                label = l0::append_sigmoid_mul_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::GemvBF16GateUpSwiGLU:
                label = detail::append_gemv_bf16_gate_up_swiglu_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::SdpaDecodeBF16Ctrl:
                label = l0::append_sdpa_decode_bf16_ctrl_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, d_ctrl, op.iarg0, op.iarg1,
                    op.iarg3, op.param0);
                break;
            case OpKind::FusedGateUpSwiGLUBF16:
                label = detail::append_fused_gate_up_swiglu_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.out.id].view);
                break;
            case OpKind::SdpaPrefillBF16:
                label = detail::append_sdpa_prefill_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, op.iarg0, op.iarg1, op.iarg2, op.iarg3,
                    op.step_idx != 0, static_cast<int>(op.param1), op.iarg4, op.param0);
                break;
            case OpKind::RmsNormBF16:
                label = detail::append_rmsnorm_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view, op.eps);
                break;
            case OpKind::FusedAddRmsNormBF16:
                label = detail::append_fused_add_rmsnorm_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.in3.id].view, tensors_[op.out.id].view, op.eps);
                break;
            case OpKind::RoPEBF16: {
                const TensorView* k_ptr = op.in1.valid() ? &tensors_[op.in1.id].view : nullptr;
                label = detail::append_rope_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view, k_ptr,
                    op.iarg0, op.iarg1, op.iarg2, op.iarg3, op.iarg4, op.param0);
                break;
            }
            case OpKind::GemvBF16:
                label = l0::append_gemv_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::GemvNF4BF16: {
                const TensorView* qm = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = l0::append_gemv_nf4_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, op.iarg0, qm);
                break;
            }
            case OpKind::GemvNF4GateUpSwiGLUBF16: {
                const TensorView* qm = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = l0::append_gemv_nf4_gate_up_swiglu_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, op.iarg0, qm);
                break;
            }
            case OpKind::GemvINT4BF16:
                label = l0::append_gemv_int4_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, op.iarg0, /*s4_ba=*/false);
                break;
            case OpKind::GemmNF4BF16: {
                const TensorView* qm = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = detail::append_gemm_nf4_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, op.iarg0, qm);
                break;
            }
            case OpKind::GemmNF4GateUpSwiGLUBF16:
                label = detail::append_gemm_nf4_gate_up_swiglu_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, op.iarg0);
                break;
            case OpKind::EmbeddingLookupMlxAffineBF16:
                label = l0::append_embedding_lookup_mlx_affine_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.in3.id].view, tensors_[op.out.id].view,
                    op.iarg0, op.iarg1);
                break;
            case OpKind::GemvMlxAffineBF16:
                label = l0::append_gemv_mlx_affine_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.in3.id].view, tensors_[op.out.id].view,
                    op.iarg0, op.iarg1);
                break;
            case OpKind::GemvMlxAffineGateUpSwiGLUBF16:
                label = l0::append_gemv_mlx_affine_gate_up_swiglu_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.in3.id].view, tensors_[op.out.id].view,
                    op.iarg0, op.iarg1);
                break;
            case OpKind::GemmMlxAffineBF16:
                label = l0::append_gemm_mlx_affine_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.in3.id].view, tensors_[op.out.id].view,
                    op.iarg0, op.iarg1);
                break;
            case OpKind::ArgmaxBF16:
                label = l0::append_argmax_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.extra_ins[0].id].view, tensors_[op.extra_ins[1].id].view,
                    tensors_[op.out.id].view, static_cast<int32_t*>(op.host_ptr));
                break;
            case OpKind::GemmINT4BF16:
                label = detail::append_gemm_int4_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.out.id].view, op.iarg0);
                break;
            case OpKind::BiasAddBF16:
                label = detail::append_bias_add_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::SiLUBF16:
                label = detail::append_silu_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.out.id].view);
                break;
            case OpKind::MulBF16:
                label = detail::append_mul_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::ResidualAddBF16:
                label = l0::append_residual_add_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::ResidualAddF32:
                label = detail::append_residual_add_f32_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::MulF32:
                label = detail::append_mul_f32_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::BiasAddF32:
                label = detail::append_bias_add_f32_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::SiLUF32:
                label = detail::append_silu_f32_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.out.id].view);
                break;
            case OpKind::GELUF32:
                label = detail::append_gelu_f32_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.out.id].view);
                break;
            case OpKind::ScaleF32:
                label = detail::append_scale_f32_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    op.param0, op.param1, tensors_[op.out.id].view);
                break;
            case OpKind::RmsNormF32:
                label = detail::append_rmsnorm_f32_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view, op.eps);
                break;
            case OpKind::FusedAddRmsNormF32:
                label = detail::append_fused_add_rmsnorm_f32_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.in2.id].view,
                    tensors_[op.in3.id].view, tensors_[op.out.id].view, op.eps);
                break;
            case OpKind::SoftmaxF32:
                label = detail::append_softmax_f32_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.out.id].view);
                break;
            case OpKind::GemvF32:
                label = detail::append_gemv_f32_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::DynamicScaleStepF32:
                label = detail::append_dynamic_scale_step_f32_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view,
                    tensors_[op.out.id].view, d_ctrl, op.step_idx);
                break;
            case OpKind::GeluBF16:
                label = l0::append_gelu_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::GeluErfBF16:
                label = l0::append_gelu_erf_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::ReLUBF16:
                label = l0::append_relu_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::SigmoidBF16:
                label = l0::append_sigmoid_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::TanhBF16:
                label = l0::append_tanh_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::ExpBF16:
                label = l0::append_exp_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::LogBF16:
                label = l0::append_log_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::SqrtBF16:
                label = l0::append_sqrt_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::RsqrtBF16:
                label = l0::append_rsqrt_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::AbsBF16:
                label = l0::append_abs_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::NegBF16:
                label = l0::append_neg_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::ClampBF16:
                label = l0::append_clamp_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, op.param0, op.param1, tensors_[op.out.id].view);
                break;
            case OpKind::ScaleBF16:
                label = l0::append_scale_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, op.param0, op.param1, tensors_[op.out.id].view);
                break;
            case OpKind::SubBF16:
                label = l0::append_sub_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::DivBF16:
                label = l0::append_div_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::MaxBF16:
                label = l0::append_max_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::MinBF16:
                label = l0::append_min_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::GeluErfF32:
                label = l0::append_gelu_erf_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::ReLUF32:
                label = l0::append_relu_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::SigmoidF32:
                label = l0::append_sigmoid_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::TanhF32:
                label = l0::append_tanh_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::ExpF32:
                label = l0::append_exp_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::LogF32:
                label = l0::append_log_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::SqrtF32:
                label = l0::append_sqrt_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::RsqrtF32:
                label = l0::append_rsqrt_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::AbsF32:
                label = l0::append_abs_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::NegF32:
                label = l0::append_neg_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::ClampF32:
                label = l0::append_clamp_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, op.param0, op.param1, tensors_[op.out.id].view);
                break;
            case OpKind::SubF32:
                label = l0::append_sub_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::DivF32:
                label = l0::append_div_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::MaxF32:
                label = l0::append_max_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::MinF32:
                label = l0::append_min_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::LayerNormBF16: {
                const TensorView* w_ptr = op.in1.valid() ? &tensors_[op.in1.id].view : nullptr;
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = l0::append_layernorm_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, w_ptr, b_ptr, tensors_[op.out.id].view, op.eps);
                break;
            }
            case OpKind::LayerNormF32: {
                const TensorView* w_ptr = op.in1.valid() ? &tensors_[op.in1.id].view : nullptr;
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = l0::append_layernorm_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, w_ptr, b_ptr, tensors_[op.out.id].view, op.eps);
                break;
            }
            case OpKind::GroupNormBF16: {
                const TensorView* w_ptr = op.in1.valid() ? &tensors_[op.in1.id].view : nullptr;
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = l0::append_groupnorm_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, op.iarg0, w_ptr, b_ptr, tensors_[op.out.id].view, op.eps);
                break;
            }
            case OpKind::GroupNormF32: {
                const TensorView* w_ptr = op.in1.valid() ? &tensors_[op.in1.id].view : nullptr;
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = l0::append_groupnorm_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, op.iarg0, w_ptr, b_ptr, tensors_[op.out.id].view, op.eps);
                break;
            }
            case OpKind::SoftmaxBF16:
                label = l0::append_softmax_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::ReduceBF16:
                label = l0::append_reduce_bf16_l0(
                    ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view,
                    op.iarg0, op.reduce_op, reduce_scratch_ptr);
                break;
            case OpKind::ReduceF32:
                label = l0::append_reduce_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view, op.iarg0, op.reduce_op);
                break;
            case OpKind::Transpose2D:
                label = l0::append_transpose_2d_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::Permute: {
                std::vector<int> pv(op.iparams.begin(), op.iparams.end());
                label = l0::append_permute_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view, pv);
                break;
            }
            case OpKind::CastTensor:
                label = l0::append_cast_tensor_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::Concat: {
                std::vector<TensorView> inv;
                inv.reserve(op.extra_ins.size());
                for (auto tid : op.extra_ins) inv.push_back(tensors_[tid.id].view);
                label = l0::append_concat_l0(ctx_, cmd_list, inv, tensors_[op.out.id].view, op.iarg0);
                break;
            }
            case OpKind::Conv2dBF16: {
                Conv2dParams p{op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3],
                               op.iparams[4], op.iparams[5], op.iparams[6], op.act_kind};
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = l0::append_conv2d_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, b_ptr, tensors_[op.out.id].view, p);
                break;
            }
            case OpKind::Conv2dF32: {
                Conv2dParams p{op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3],
                               op.iparams[4], op.iparams[5], op.iparams[6], op.act_kind};
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = l0::append_conv2d_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, b_ptr, tensors_[op.out.id].view, p);
                break;
            }
            case OpKind::Conv1dBF16: {
                Conv1dParams p{op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3], op.iparams[4], op.act_kind};
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = l0::append_conv1d_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, b_ptr, tensors_[op.out.id].view, p);
                break;
            }
            case OpKind::Conv1dF32: {
                Conv1dParams p{op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3], op.iparams[4], op.act_kind};
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = l0::append_conv1d_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, b_ptr, tensors_[op.out.id].view, p);
                break;
            }
            case OpKind::ConvTranspose1dBF16: {
                ConvTranspose1dParams p{op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3], op.iparams[4], op.act_kind};
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = l0::append_conv_transpose1d_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, b_ptr, tensors_[op.out.id].view, p);
                break;
            }
            case OpKind::ConvTranspose1dF32: {
                ConvTranspose1dParams p{op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3], op.iparams[4], op.act_kind};
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = l0::append_conv_transpose1d_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, b_ptr, tensors_[op.out.id].view, p);
                break;
            }
            case OpKind::ConvTranspose2dBF16: {
                ConvTranspose2dParams p{op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3],
                                        op.iparams[4], op.iparams[5], op.iparams[6], op.iparams[7], op.iparams[8], op.act_kind};
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = l0::append_conv_transpose2d_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, b_ptr, tensors_[op.out.id].view, p);
                break;
            }
            case OpKind::ConvTranspose2dF32: {
                ConvTranspose2dParams p{op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3],
                                        op.iparams[4], op.iparams[5], op.iparams[6], op.iparams[7], op.iparams[8], op.act_kind};
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = l0::append_conv_transpose2d_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, b_ptr, tensors_[op.out.id].view, p);
                break;
            }
            case OpKind::Pool2dBF16:
                label = l0::append_pool2d_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view,
                                                      op.pool_kind, op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3], op.iparams[4], op.iparams[5]);
                break;
            case OpKind::Pool2dF32:
                label = l0::append_pool2d_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view,
                                                     op.pool_kind, op.iparams[0], op.iparams[1], op.iparams[2], op.iparams[3], op.iparams[4], op.iparams[5]);
                break;
            case OpKind::Resample2dBF16:
                label = l0::append_resample2d_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view, op.resample_mode, op.bflag0);
                break;
            case OpKind::Resample2dF32:
                label = l0::append_resample2d_f32_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view, op.resample_mode, op.bflag0);
                break;
            case OpKind::GemmF16: {
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                const TensorView* r_ptr = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = l0::append_gemm_f16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view, op.epilogue, b_ptr, r_ptr);
                break;
            }
            case OpKind::GemvF16:
                label = l0::append_gemv_f16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::RmsNormF16:
                label = l0::append_rmsnorm_f16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view, op.eps);
                break;
            case OpKind::FusedAddRmsNormF16:
                label = l0::append_fused_add_rmsnorm_f16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.in2.id].view, tensors_[op.in3.id].view, tensors_[op.out.id].view, op.eps);
                break;
            case OpKind::LayerNormF16: {
                const TensorView* w_ptr = op.in1.valid() ? &tensors_[op.in1.id].view : nullptr;
                const TensorView* b_ptr = op.in2.valid() ? &tensors_[op.in2.id].view : nullptr;
                label = l0::append_layernorm_f16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, w_ptr, b_ptr, tensors_[op.out.id].view, op.eps);
                break;
            }
            case OpKind::SoftmaxF16:
                label = l0::append_softmax_f16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::RoPEF16: {
                const TensorView* k_ptr = op.in1.valid() ? &tensors_[op.in1.id].view : nullptr;
                label = l0::append_rope_f16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, k_ptr, op.iarg0, op.iarg1, op.iarg2, op.iarg3, op.iarg4, op.param0);
                break;
            }
            case OpKind::SdpaDecodeF16:
                label = l0::append_sdpa_decode_f16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.in2.id].view, tensors_[op.out.id].view, op.iarg0, op.iarg1, op.iarg2, op.iarg3, op.param0);
                break;
            case OpKind::ResidualAddF16:
                label = l0::append_residual_add_f16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::MulF16:
                label = l0::append_mul_f16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::BiasAddF16:
                label = l0::append_bias_add_f16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::SiLUF16:
                label = l0::append_silu_f16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::GELUF16:
                label = l0::append_gelu_f16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.out.id].view);
                break;
            case OpKind::GroupedGemmBF16: {
                const TensorView* b_ptr = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                label = l0::append_grouped_gemm_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.in2.id].view, tensors_[op.out.id].view, op.bflag0, b_ptr);
                break;
            }
            case OpKind::GemvW8A16BF16: {
                const TensorView* zp_ptr = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                const TensorView* b_ptr = op.in4.valid() ? &tensors_[op.in4.id].view : nullptr;
                label = l0::append_gemv_w8a16_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.in2.id].view, tensors_[op.out.id].view, op.iarg0, zp_ptr, b_ptr);
                break;
            }
            case OpKind::GemmW8A16BF16: {
                const TensorView* zp_ptr = op.in3.valid() ? &tensors_[op.in3.id].view : nullptr;
                const TensorView* b_ptr = op.in4.valid() ? &tensors_[op.in4.id].view : nullptr;
                label = l0::append_gemm_w8a16_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.in2.id].view, tensors_[op.out.id].view, op.iarg0, zp_ptr, b_ptr);
                break;
            }
            case OpKind::GemmW8A8BF16: {
                const TensorView* b_ptr = op.in4.valid() ? &tensors_[op.in4.id].view : nullptr;
                label = l0::append_gemm_w8a8_bf16_l0(ctx_, cmd_list, tensors_[op.in0.id].view, tensors_[op.in1.id].view, tensors_[op.in2.id].view, tensors_[op.in3.id].view, tensors_[op.out.id].view, b_ptr);
                break;
            }
            case OpKind::CustomL0Node: {
                if (op.custom_l0->callback_ex) {
                    std::vector<TensorView> in_views, out_views;
                    in_views.reserve(op.custom_l0->input_tids.size());
                    out_views.reserve(op.custom_l0->output_tids.size());
                    for (auto tid : op.custom_l0->input_tids) {
                        in_views.push_back(tensors_[tid.id].view);
                    }
                    for (auto tid : op.custom_l0->output_tids) {
                        out_views.push_back(tensors_[tid.id].view);
                    }
                    op.custom_l0->callback_ex(CustomL0Context{ctx_, cmd_list, in_views, out_views});
                } else {
                    std::vector<void*> in_ptrs, out_ptrs;
                    in_ptrs.reserve(op.custom_l0->input_tids.size());
                    out_ptrs.reserve(op.custom_l0->output_tids.size());
                    for (auto tid : op.custom_l0->input_tids) {
                        in_ptrs.push_back(tensors_[tid.id].view.data);
                    }
                    for (auto tid : op.custom_l0->output_tids) {
                        out_ptrs.push_back(tensors_[tid.id].view.data);
                    }
                    op.custom_l0->callback(cmd_list, in_ptrs, out_ptrs);
                }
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
                    cmd_list, compiled, in_ptrs, out_ptrs,
                    op.tier3->spec.rows, op.tier3->spec.cols);
                label = "tier3_ocl_fused[" + std::to_string(op.tier3->spec.nodes.size()) +
                        "ops," + compiled.hash_hex.substr(0, 8) + "]";
                break;
            }
        }

    return label;
}

} // namespace aurex
