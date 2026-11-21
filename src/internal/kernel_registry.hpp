#pragma once

#include "aurex/context.hpp"
#include "aurex/types.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>

#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>

namespace aurex {
namespace detail {

struct NativeKernelEntry {
    sycl::kernel_bundle<sycl::bundle_state::executable> bundle;
    sycl::kernel sycl_kernel;
    ze_kernel_handle_t ze_kernel = nullptr;
    uint32_t num_args = 0;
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
            NativeKernelEntry{std::move(bundle), std::move(sk), zk, kprops.numKernelArgs});
        auto* raw = entry.get();
        entries_.emplace(key, std::move(entry));
        return *raw;
    }

private:
    std::unordered_map<std::string, std::unique_ptr<NativeKernelEntry>> entries_;
};

// --- Internal kernel emitters (defined in src/kernels/*.cpp, invoked by GraphBuilder::compile) ---

std::string append_gemm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& A, const TensorView& B,
                                const TensorView& C, EpilogueKind epi,
                                const TensorView* bias,
                                const TensorView* residual);

std::string append_gemm_int8_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& A, const TensorView& B,
                                const TensorView& C, EpilogueKind epi,
                                const TensorView* bias,
                                const TensorView* residual);

std::string append_bias_add_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& x, const TensorView& bias,
                                    const TensorView& out);

std::string append_silu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, const TensorView& out);

std::string append_residual_add_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& x, const TensorView& residual,
                                        const TensorView& out);

std::string append_residual_add_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& x, const TensorView& residual,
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
