#pragma once

#include "aurex/context.hpp"
#include "aurex/types.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace aurex {
namespace detail {

struct NativeKernelEntry {
    sycl::kernel_bundle<sycl::bundle_state::executable> bundle;
    sycl::kernel sycl_kernel;
    ze_kernel_handle_t ze_kernel = nullptr;
    uint32_t num_args = 0;
    uint32_t spill_mem_size = 0;
    uint32_t private_mem_size = 0;
    uint32_t local_mem_size = 0;
    uint32_t max_subgroup_size = 0;
};

// Per-Context cache keeping extracted SYCL executable bundles alive so their
// native ze_kernel_handle_t handles remain valid for the lifetime of Context.
class KernelRegistry {
public:
    KernelRegistry() = default;

    template <typename KernelT>
    NativeKernelEntry& get_or_load(Context& ctx, const std::string& key,
                                   uint32_t expected_args) {
        auto it = entries_.find(key);
        if (it != entries_.end()) {
            return *it->second;
        }
        auto kid = sycl::get_kernel_id<KernelT>();
        auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
            ctx.sycl_context(), {ctx.sycl_device()}, {kid});
        auto sk = bundle.get_kernel(kid);
        ze_kernel_handle_t zk =
            sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sk);
        if (!zk) {
            throw AurexException("Failed to extract native Level Zero kernel for " + key);
        }
        ze_kernel_properties_t kprops{ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES};
        ze_check(zeKernelGetProperties(zk, &kprops), "zeKernelGetProperties");
        if (kprops.numKernelArgs != expected_args) {
            std::ostringstream oss;
            oss << "Kernel ABI mismatch for '" << key
                << "': Level Zero reports numKernelArgs=" << kprops.numKernelArgs
                << " but expected " << expected_args;
            throw AurexException(oss.str());
        }
        auto entry = std::make_unique<NativeKernelEntry>(
            NativeKernelEntry{std::move(bundle), std::move(sk), zk, kprops.numKernelArgs,
                              kprops.spillMemSize, kprops.privateMemSize,
                              kprops.localMemSize, kprops.maxSubgroupSize});
        auto* raw = entry.get();
        entries_.emplace(key, std::move(entry));
        return *raw;
    }

    void dump_diagnostics() const {
        std::string dump_dir;
#ifdef _WIN32
        char* env_val = nullptr;
        size_t env_len = 0;
        if (_dupenv_s(&env_val, &env_len, "AUREX_DUMP_ISA_DIR") == 0 && env_val) {
            dump_dir = env_val;
            std::free(env_val);
        }
#else
        if (const char* p = std::getenv("AUREX_DUMP_ISA_DIR")) dump_dir = p;
#endif
        for (const auto& kv : entries_) {
            const auto& e = *kv.second;
            std::printf("  [KernelDiag] %-34s args=%2u spill=%5u B priv=%5u B slm=%5u B maxSG=%2u\n",
                        kv.first.c_str(), e.num_args, e.spill_mem_size, e.private_mem_size,
                        e.local_mem_size, e.max_subgroup_size);
            if (!dump_dir.empty()) {
                auto mods = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(e.bundle);
                if (!mods.empty()) {
                    size_t sz = 0;
                    if (zeModuleGetNativeBinary(mods[0], &sz, nullptr) == ZE_RESULT_SUCCESS && sz > 0) {
                        std::vector<uint8_t> bin(sz);
                        if (zeModuleGetNativeBinary(mods[0], &sz, bin.data()) == ZE_RESULT_SUCCESS) {
                            std::ofstream ofs(dump_dir + "/" + kv.first + ".zebin", std::ios::binary);
                            ofs.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(sz));
                        }
                    }
                }
            }
        }
    }

private:
    std::unordered_map<std::string, std::unique_ptr<NativeKernelEntry>> entries_;
};

// --- Internal kernel emitters (invoked by GraphBuilder::compile) ---

std::string append_gemm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& A, const TensorView& B,
                                const TensorView& C, EpilogueKind epi,
                                const TensorView* bias,
                                const TensorView* residual);

std::string append_gemm_bf16_grf256_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& A, const TensorView& B,
                                       const TensorView& C, EpilogueKind epi,
                                       const TensorView* bias,
                                       const TensorView* residual);

std::string append_swiglu_gemm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& A,
                                       const TensorView& W_gate,
                                       const TensorView& W_up,
                                       const TensorView& Out,
                                       const TensorView* bias_gate,
                                       const TensorView* bias_up);

std::string append_swiglu_gemm_packed_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                              const TensorView& A,
                                              const TensorView& W_gate_up,
                                              const TensorView& Out,
                                              const TensorView* bias_gate_up);

std::string append_gemm_int8_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& A, const TensorView& B,
                                const TensorView& C, EpilogueKind epi,
                                const TensorView* bias,
                                const TensorView* residual);

std::string append_sdpa_decode_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& Q,
                                       const TensorView& K_cache,
                                       const TensorView& V_cache,
                                       const TensorView& Out,
                                       int num_heads, int num_kv_heads,
                                       int seq_len, int max_seq_len, float scale);

std::string append_sdpa_decode_bf16_ctrl_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                            const TensorView& Q,
                                            const TensorView& K_cache,
                                            const TensorView& V_cache,
                                            const TensorView& Out,
                                            const GraphControl* d_ctrl,
                                            int num_heads, int num_kv_heads,
                                            int max_seq_len, float scale);

std::string append_embedding_lookup_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                            const TensorView& table,
                                            const TensorView& token_id,
                                            const TensorView& out);

std::string append_decode_prepare_qkv_bf16_ctrl_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                                   const TensorView& qkv,
                                                   const TensorView& q_norm,
                                                   const TensorView& k_norm,
                                                   const TensorView& rope_freq,
                                                   const TensorView& k_cache,
                                                   const TensorView& v_cache,
                                                   const TensorView& q_out,
                                                   const GraphControl* d_ctrl,
                                                   int num_heads_q, int num_heads_kv,
                                                   int head_dim, float eps);

std::string append_fused_gate_up_swiglu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                                const TensorView& gate_up,
                                                const TensorView& out);

std::string append_sigmoid_mul_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& x, const TensorView& gate,
                                       const TensorView& out);

std::string append_gemv_bf16_gate_up_swiglu_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                               const TensorView& W_nk, const TensorView& x,
                                               const TensorView& y);

std::string append_decode_prepare_qgkv_partial_bf16_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& full_qkv, const TensorView& q_norm, const TensorView& k_norm,
    const TensorView& k_cache, const TensorView& v_cache,
    const TensorView& q_out, const TensorView& gate_out,
    const GraphControl* d_ctrl,
    int num_heads_q, int num_heads_kv, int head_dim, int rotary_dim,
    float theta, float eps);

std::string append_gdn_decode_bf16_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& linear_all, const TensorView& conv_w,
    const TensorView& norm_w, const TensorView& a_log, const TensorView& dt_bias,
    const TensorView& state, const TensorView& conv_state, const TensorView& out,
    const GraphControl* d_ctrl, int q_heads, int v_heads, float eps, float scale);

std::string append_argmax_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& logits, const TensorView& part_keys,
    const TensorView& part_ids, const TensorView& out_idx,
    int32_t* host_out);

std::string append_sdpa_prefill_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& Q,
                                        const TensorView& K,
                                        const TensorView& V,
                                        const TensorView& Out,
                                        int num_heads, int num_kv_heads,
                                        int seq_len_q, int seq_len_kv,
                                        bool causal, int start_pos,
                                        int kv_stride, float scale);

std::string append_rmsnorm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const TensorView& x, const TensorView& weight,
                                   const TensorView& out, float eps);

std::string append_fused_add_rmsnorm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                             const TensorView& x,
                                             const TensorView& residual,
                                             const TensorView& weight,
                                             const TensorView& y_sum_out,
                                             const TensorView& norm_out,
                                             float eps);

std::string append_rope_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& q, const TensorView* k,
                                int num_heads_q, int num_heads_kv,
                                int head_dim, int rotary_dim,
                                int start_pos, float theta);

std::string append_gemv_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& W_nk, const TensorView& x,
                                const TensorView& y);

std::string append_gemv_nf4_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& W_packed, const TensorView& absmax,
                                    const TensorView& x, const TensorView& y,
                                    int group_size, const TensorView* quant_map);

std::string append_gemv_nf4_gate_up_swiglu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                                   const TensorView& W_packed, const TensorView& absmax,
                                                   const TensorView& x, const TensorView& y,
                                                   int group_size, const TensorView* quant_map);

std::string append_gemv_int4_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& W_packed, const TensorView& scales,
                                     const TensorView& x, const TensorView& y,
                                     int group_size, bool s4_ba);

std::string append_gemm_nf4_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& A, const TensorView& W_packed,
                                    const TensorView& absmax, const TensorView& C,
                                    int group_size, const TensorView* quant_map);

bool try_esimd_nf4_gemm_bf16(Context& ctx, const TensorView& A,
                             const TensorView& W_packed, const TensorView& absmax,
                             const TensorView& C, int group_size);

bool try_append_esimd_nf4_gemm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& A, const TensorView& W_packed,
                                       const TensorView& absmax, const TensorView& C,
                                       int group_size, std::string& label_out);

std::string append_gemm_nf4_gate_up_swiglu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                                   const TensorView& A, const TensorView& W_packed,
                                                   const TensorView& absmax, const TensorView& Out,
                                                   int group_size);

std::string append_gemm_int4_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& A, const TensorView& W_packed,
                                     const TensorView& scales, const TensorView& C,
                                     int group_size, bool s4_ba = false);

std::string append_embedding_lookup_mlx_affine_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales, const TensorView& biases,
    const TensorView& token_ids, const TensorView& out,
    int bits, int group_size);

std::string append_gemv_mlx_affine_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales, const TensorView& biases,
    const TensorView& x, const TensorView& y,
    int bits, int group_size);

std::string append_gemv_mlx_affine_gate_up_swiglu_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& W_packed, const TensorView& scales, const TensorView& biases,
    const TensorView& x, const TensorView& y,
    int bits, int group_size);

std::string append_gemm_mlx_affine_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& A, const TensorView& W_packed,
    const TensorView& scales, const TensorView& biases,
    const TensorView& C, int bits, int group_size);

bool try_esimd_int4_gemm_bf16(Context& ctx, const TensorView& A,
                              const TensorView& W_packed, const TensorView& scales,
                              const TensorView& C, int group_size, bool s4_ba = false);

bool try_append_esimd_int4_gemm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& A, const TensorView& W_packed,
                                        const TensorView& scales, const TensorView& C,
                                        int group_size, std::string& label_out, bool s4_ba = false);

std::string append_gemm_int4_gate_up_swiglu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                                    const TensorView& A, const TensorView& W_packed,
                                                    const TensorView& scales, const TensorView& Out,
                                                    int group_size, bool s4_ba = false);

std::string append_bias_add_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& x, const TensorView& bias,
                                    const TensorView& out);

std::string append_silu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, const TensorView& out);

std::string append_mul_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& a, const TensorView& b,
                               const TensorView& out);

std::string append_residual_add_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& x, const TensorView& residual,
                                        const TensorView& out);

std::string append_residual_add_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& x, const TensorView& residual,
                                       const TensorView& out);

std::string append_mul_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& a, const TensorView& b,
                              const TensorView& out);

std::string append_bias_add_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const TensorView& x, const TensorView& bias,
                                   const TensorView& out);

std::string append_silu_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out);

std::string append_gelu_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out);

std::string append_scale_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, float alpha, float beta,
                                const TensorView& out);

std::string append_rmsnorm_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& x, const TensorView& weight,
                                  const TensorView& out, float eps);

std::string append_fused_add_rmsnorm_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                            const TensorView& x,
                                            const TensorView& residual,
                                            const TensorView& weight,
                                            const TensorView& y_sum_out,
                                            const TensorView& norm_out,
                                            float eps);

std::string append_softmax_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& x, const TensorView& out);

std::string append_gemv_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& A, const TensorView& x,
                               const TensorView& y);

std::string append_dynamic_scale_step_f32_l0(Context& ctx,
                                             ze_command_list_handle_t cmd_list,
                                             const TensorView& in,
                                             const TensorView& out,
                                             const GraphControl* d_ctrl,
                                             int32_t step_idx);

} // namespace detail
} // namespace aurex
