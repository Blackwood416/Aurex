#include "aurex/context.hpp"
#include "aurex/fusion.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <variant>

namespace aurex {

namespace {
sycl::device select_arc_device() {
    auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    for (const auto& d : devs) {
        if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) {
            return d;
        }
    }
    return sycl::device{sycl::gpu_selector_v};
}
} // namespace

Context::Context() : Context(select_arc_device()) {}

Context::Context(const sycl::device& dev)
    : queue_(dev, sycl::property_list{sycl::property::queue::in_order{}}),
      registry_(std::make_unique<detail::KernelRegistry>()) {
    if (queue_.get_backend() != sycl::backend::ext_oneapi_level_zero) {
        throw AurexException("Aurex requires the SYCL Level Zero backend");
    }
    init_level_zero();
}

Context::~Context() {
    try {
        sync_all();
    } catch (...) {
    }
    tier3_compiler_.reset();
    registry_.reset();
    if (scratch_ptr_ && ze_ctx_) {
        (void)zeMemFree(ze_ctx_, scratch_ptr_);
        scratch_ptr_ = nullptr;
        scratch_bytes_ = 0;
    }
    if (ze_copy_imm_) {
        (void)zeCommandListDestroy(ze_copy_imm_);
        ze_copy_imm_ = nullptr;
    }
    if (ze_compute_q_) {
        (void)zeCommandQueueDestroy(ze_compute_q_);
        ze_compute_q_ = nullptr;
    }
}

void* Context::scratch_buffer(size_t bytes) {
    if (bytes == 0) return scratch_ptr_;
    if (bytes <= scratch_bytes_ && scratch_ptr_ != nullptr) {
        return scratch_ptr_;
    }
    sync_compute();
    if (scratch_ptr_) {
        (void)zeMemFree(ze_ctx_, scratch_ptr_);
        scratch_ptr_ = nullptr;
        scratch_bytes_ = 0;
    }
    const size_t alloc_bytes = (bytes + 255u) & ~size_t{255u};
    ze_device_mem_alloc_desc_t mdesc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
    ze_check(zeMemAllocDevice(ze_ctx_, &mdesc, alloc_bytes, 256, ze_dev_, &scratch_ptr_),
             "zeMemAllocDevice(Context::scratch_buffer)");
    scratch_bytes_ = alloc_bytes;
    return scratch_ptr_;
}

Tier3FusionCompiler& Context::tier3_compiler() {
    if (!tier3_compiler_) {
        tier3_compiler_ = std::make_unique<Tier3FusionCompiler>(*this);
    }
    return *tier3_compiler_;
}

void Context::dump_kernel_diagnostics() const {
    if (registry_) registry_->dump_diagnostics();
}

void Context::init_level_zero() {
    ze_ctx_ = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(
        queue_.get_context());
    ze_dev_ = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(
        queue_.get_device());
    if (!ze_ctx_ || !ze_dev_) {
        throw AurexException("Failed to obtain native Level Zero context/device");
    }

    // Detect UR L0 v1 (ze_command_queue_handle_t) vs v2 (ze_command_list_handle_t).
    auto native_q = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(queue_);
    info_.sycl_queue_is_immediate =
        std::holds_alternative<ze_command_list_handle_t>(native_q);

    info_.name = queue_.get_device().get_info<sycl::info::device::name>();
    info_.driver_version =
        queue_.get_device().get_info<sycl::info::device::driver_version>();

    ze_device_properties_t dprops{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2};
    ze_check(zeDeviceGetProperties(ze_dev_, &dprops), "zeDeviceGetProperties");
    info_.vendor_id = dprops.vendorId;
    info_.device_id = dprops.deviceId;
    info_.num_eus = dprops.numSlices * dprops.numSubslicesPerSlice *
                    dprops.numEUsPerSubslice;
    info_.core_clock_mhz = dprops.coreClockRate;
    info_.timer_resolution_hz = dprops.timerResolution;

    uint32_t mem_count = 0;
    ze_check(zeDeviceGetMemoryProperties(ze_dev_, &mem_count, nullptr),
             "zeDeviceGetMemoryProperties count");
    if (mem_count > 0) {
        std::vector<ze_device_memory_properties_t> mprops(
            mem_count, {ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES});
        ze_check(zeDeviceGetMemoryProperties(ze_dev_, &mem_count, mprops.data()),
                 "zeDeviceGetMemoryProperties");
        info_.vram_bytes = mprops[0].totalSize;
    }

    // Enumerate hardware Command Queue Groups: compute_ordinal vs COPY-only copy_ordinal.
    uint32_t qg_count = 0;
    ze_check(zeDeviceGetCommandQueueGroupProperties(ze_dev_, &qg_count, nullptr),
             "zeDeviceGetCommandQueueGroupProperties count");
    std::vector<ze_command_queue_group_properties_t> qgs(
        qg_count, {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES});
    ze_check(zeDeviceGetCommandQueueGroupProperties(ze_dev_, &qg_count, qgs.data()),
             "zeDeviceGetCommandQueueGroupProperties");

    bool found_compute = false;
    bool found_copy_only = false;
    info_.queue_groups.clear();
    for (uint32_t i = 0; i < qg_count; ++i) {
        info_.queue_groups.push_back(
            QueueGroupInfo{i, qgs[i].numQueues, qgs[i].flags});
        const bool is_compute =
            (qgs[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) != 0;
        const bool is_copy =
            (qgs[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) != 0;
        if (is_compute && !found_compute) {
            info_.compute_ordinal = i;
            found_compute = true;
        }
        if (is_copy && !is_compute && !found_copy_only) {
            info_.copy_ordinal = i;
            found_copy_only = true;
        }
    }
    info_.has_dedicated_copy_engine = found_copy_only;
    if (!found_copy_only) {
        info_.copy_ordinal = info_.compute_ordinal;
    }

    // Native Regular Command Queue on compute_ordinal for l0_reg_replay.
    ze_command_queue_desc_t comp_q_desc{
        ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        nullptr,
        info_.compute_ordinal,
        0,
        0,
        ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
        ZE_COMMAND_QUEUE_PRIORITY_NORMAL};
    ze_check(zeCommandQueueCreate(ze_ctx_, ze_dev_, &comp_q_desc, &ze_compute_q_),
             "zeCommandQueueCreate(compute)");

    // Dedicated Immediate Command List on copy_ordinal (ordinal 1 Main Copy Engine on A770).
    // Preserves 91.6%-99.95% hardware Compute+Copy overlap even under UR L0 v2.
    ze_command_queue_desc_t copy_q_desc{
        ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        nullptr,
        info_.copy_ordinal,
        0,
        0,
        ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
        ZE_COMMAND_QUEUE_PRIORITY_NORMAL};
    ze_check(zeCommandListCreateImmediate(ze_ctx_, ze_dev_, &copy_q_desc, &ze_copy_imm_),
             "zeCommandListCreateImmediate(copy)");
}

void Context::sync_compute() {
    queue_.wait_and_throw();
    if (ze_compute_q_) {
        ze_check(zeCommandQueueSynchronize(ze_compute_q_, UINT64_MAX),
                 "zeCommandQueueSynchronize(compute)");
    }
}

void Context::sync_copy() {
    if (ze_copy_imm_) {
        ze_check(zeCommandListHostSynchronize(ze_copy_imm_, UINT64_MAX),
                 "zeCommandListHostSynchronize(copy)");
    }
}

void Context::sync_all() {
    sync_compute();
    sync_copy();
}

void Context::copy_async(void* dst, const void* src, size_t bytes,
                         ze_event_handle_t signal_event,
                         uint32_t num_wait_events,
                         ze_event_handle_t* wait_events) {
    if (bytes == 0) return;
    ze_check(zeCommandListAppendMemoryCopy(
                 ze_copy_imm_, dst, src, bytes, signal_event,
                 num_wait_events, wait_events),
             "zeCommandListAppendMemoryCopy(copy_engine)");
}

void Context::copy_sync(void* dst, const void* src, size_t bytes) {
    copy_async(dst, src, bytes);
    sync_copy();
}

void Context::execute_command_list(ze_command_list_handle_t cmd_list, bool sync) {
    ze_check(zeCommandQueueExecuteCommandLists(ze_compute_q_, 1, &cmd_list, nullptr),
             "zeCommandQueueExecuteCommandLists");
    if (sync) {
        ze_check(zeCommandQueueSynchronize(ze_compute_q_, UINT64_MAX),
                 "zeCommandQueueSynchronize");
    }
}

} // namespace aurex
