#include "aurex/context.hpp"
#include "aurex/fusion.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <variant>

namespace aurex {

namespace {
std::string to_lower_copy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

sycl::device select_arc_device() {
    auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    std::vector<sycl::device> l0_devs;
    for (const auto& d : devs) {
        if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) {
            l0_devs.push_back(d);
        }
    }
    if (l0_devs.empty()) {
        return sycl::device{sycl::gpu_selector_v};
    }

    // Optional explicit device index override (AUREX_DEVICE_INDEX=0,1,...)
    const char* env_idx = nullptr;
#ifdef _WIN32
    char* env_buf = nullptr;
    size_t env_len = 0;
    if (_dupenv_s(&env_buf, &env_len, "AUREX_DEVICE_INDEX") == 0 && env_buf) {
        env_idx = env_buf;
    }
#else
    env_idx = std::getenv("AUREX_DEVICE_INDEX");
#endif
    if (env_idx && env_idx[0] != '\0') {
        const long idx = std::strtol(env_idx, nullptr, 10);
#ifdef _WIN32
        std::free(env_buf);
#endif
        if (idx >= 0 && static_cast<size_t>(idx) < l0_devs.size()) {
            return l0_devs[static_cast<size_t>(idx)];
        }
        throw AurexException("AUREX_DEVICE_INDEX out of range for detected Level Zero GPUs");
    }
#ifdef _WIN32
    if (env_buf) std::free(env_buf);
#endif

    // Prefer discrete Intel Arc (DG2) GPU with largest global memory when multiple L0 GPUs exist.
    size_t best_idx = 0;
    int best_score = -1;
    uint64_t best_mem = 0;
    for (size_t i = 0; i < l0_devs.size(); ++i) {
        const auto& d = l0_devs[i];
        const std::string name = to_lower_copy(d.get_info<sycl::info::device::name>());
        const uint64_t mem = d.get_info<sycl::info::device::global_mem_size>();
        int score = 0;
        if (name.find("a770") != std::string::npos || name.find("a750") != std::string::npos ||
            name.find("a580") != std::string::npos || name.find("a380") != std::string::npos ||
            name.find("dg2") != std::string::npos) {
            score = 3;
        } else if (name.find("arc") != std::string::npos) {
            score = 2;
        } else if (name.find("intel") != std::string::npos) {
            score = 1;
        }
        if (score > best_score || (score == best_score && mem > best_mem)) {
            best_score = score;
            best_mem = mem;
            best_idx = i;
        }
    }
    return l0_devs[best_idx];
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

Context::Context(const sycl::queue& external_queue,
                 ExternalAllocFn scratch_alloc,
                 ExternalFreeFn scratch_free,
                 void* scratch_user_data)
    : queue_(external_queue),
      registry_(std::make_unique<detail::KernelRegistry>()),
      ext_scratch_alloc_(scratch_alloc),
      ext_scratch_free_(scratch_free),
      ext_scratch_user_(scratch_user_data) {
    if (queue_.get_backend() != sycl::backend::ext_oneapi_level_zero) {
        throw AurexException("Aurex requires the SYCL Level Zero backend");
    }
    if (!queue_.is_in_order()) {
        throw AurexException("Aurex external sycl::queue wrapper requires an in-order queue");
    }
    if ((ext_scratch_alloc_ != nullptr) != (ext_scratch_free_ != nullptr)) {
        throw AurexException("Aurex external scratch alloc and free hooks must both be provided");
    }
    init_level_zero();
}

void Context::release_scratch_allocations(bool external_only) noexcept {
    auto free_one = [this](const ScratchAllocation& alloc) noexcept {
        if (!alloc.raw_ptr) return;
        if (alloc.external) {
            if (ext_scratch_free_) {
                try {
                    ext_scratch_free_(alloc.raw_ptr, ext_scratch_user_);
                } catch (...) {
                }
            }
        } else if (ze_ctx_) {
            (void)zeMemFree(ze_ctx_, alloc.raw_ptr);
        }
    };

    if (active_scratch_.raw_ptr && (!external_only || active_scratch_.external)) {
        free_one(active_scratch_);
        active_scratch_ = {};
    }

    if (external_only) {
        std::vector<ScratchAllocation> remaining;
        remaining.reserve(retired_scratch_allocs_.size());
        for (const auto& alloc : retired_scratch_allocs_) {
            if (alloc.external) {
                free_one(alloc);
            } else {
                remaining.push_back(alloc);
            }
        }
        retired_scratch_allocs_.swap(remaining);
    } else {
        for (const auto& alloc : retired_scratch_allocs_) {
            free_one(alloc);
        }
        retired_scratch_allocs_.clear();
    }
}

size_t Context::trim_scratch() {
    size_t freed = active_scratch_.usable_bytes;
    for (const auto& alloc : retired_scratch_allocs_) {
        freed += alloc.usable_bytes;
    }
    if (!active_scratch_.raw_ptr && retired_scratch_allocs_.empty()) {
        return 0;
    }
    // Never release USM scratch allocations if GPU synchronization fails:
    // active command lists may still reference those device pointers.
    sync_all();
    release_scratch_allocations(/*external_only=*/false);
    return freed;
}

void Context::detach_external_scratch() {
    if (!ext_scratch_alloc_ && !ext_scratch_free_) {
        return;
    }
    sync_compute();
    release_scratch_allocations(/*external_only=*/true);
    ext_scratch_alloc_ = nullptr;
    ext_scratch_free_ = nullptr;
    ext_scratch_user_ = nullptr;
}

Context::~Context() {
    try {
        sync_all();
    } catch (...) {
    }
    tier3_compiler_.reset();
    registry_.reset();
    release_scratch_allocations(/*external_only=*/false);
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
    if (bytes == 0) return active_scratch_.aligned_ptr;
    constexpr size_t kAlign = 256u;
    const size_t max_bytes =
        ext_scratch_alloc_ ? (SIZE_MAX - (2u * kAlign - 1u)) : (SIZE_MAX - (kAlign - 1u));
    if (bytes > max_bytes) {
        throw AurexException("Context::scratch_buffer: requested size overflows 256-byte alignment");
    }
    if (bytes <= active_scratch_.usable_bytes && active_scratch_.aligned_ptr != nullptr) {
        return active_scratch_.aligned_ptr;
    }
    sync_compute();
    const size_t alloc_bytes = (bytes + (kAlign - 1u)) & ~(kAlign - 1u);
    if (active_scratch_.raw_ptr) {
        // Reserve before device allocation so retiring active_scratch_ cannot throw after alloc.
        retired_scratch_allocs_.reserve(retired_scratch_allocs_.size() + 1);
    }
    ScratchAllocation next{};
    if (ext_scratch_alloc_) {
        // Request extra padding so external allocators with <256B alignment (e.g. 64B)
        // still yield a guaranteed 256-byte aligned scratch pointer while preserving raw_ptr for free.
        void* raw = ext_scratch_alloc_(alloc_bytes + kAlign, ext_scratch_user_);
        if (!raw) {
            throw AurexException("External scratch allocator returned null");
        }
        const uintptr_t addr = reinterpret_cast<uintptr_t>(raw);
        if (addr > UINTPTR_MAX - (kAlign - 1u)) {
            ext_scratch_free_(raw, ext_scratch_user_);
            throw AurexException("External scratch allocator returned overflowing address");
        }
        const uintptr_t aligned_addr = (addr + (kAlign - 1u)) & ~uintptr_t{kAlign - 1u};
        next.raw_ptr = raw;
        next.aligned_ptr = reinterpret_cast<void*>(aligned_addr);
        next.usable_bytes = alloc_bytes;
        next.external = true;
    } else {
        void* raw = nullptr;
        ze_device_mem_alloc_desc_t mdesc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
        ze_check(zeMemAllocDevice(ze_ctx_, &mdesc, alloc_bytes, kAlign, ze_dev_, &raw),
                 "zeMemAllocDevice(Context::scratch_buffer)");
        next.raw_ptr = raw;
        next.aligned_ptr = raw;
        next.usable_bytes = alloc_bytes;
        next.external = false;
    }
    // Retain prior scratch chunk until ~Context() or detach_external_scratch()
    // so pre-recorded L0 command lists stay valid.
    if (active_scratch_.raw_ptr) {
        retired_scratch_allocs_.push_back(active_scratch_);
    }
    active_scratch_ = next;
    return active_scratch_.aligned_ptr;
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
    const ze_result_t copy_res =
        zeCommandListCreateImmediate(ze_ctx_, ze_dev_, &copy_q_desc, &ze_copy_imm_);
    if (copy_res != ZE_RESULT_SUCCESS) {
        if (ze_compute_q_) {
            (void)zeCommandQueueDestroy(ze_compute_q_);
            ze_compute_q_ = nullptr;
        }
        ze_check(copy_res, "zeCommandListCreateImmediate(copy)");
    }
}

void Context::sync_compute() {
    std::exception_ptr first_exc;
    try {
        queue_.wait_and_throw();
    } catch (...) {
        first_exc = std::current_exception();
    }
    if (ze_compute_q_) {
        try {
            ze_check(zeCommandQueueSynchronize(ze_compute_q_, UINT64_MAX),
                     "zeCommandQueueSynchronize(compute)");
        } catch (...) {
            if (!first_exc) first_exc = std::current_exception();
        }
    }
    if (first_exc) {
        std::rethrow_exception(first_exc);
    }
}

void Context::sync_copy() {
    if (ze_copy_imm_) {
        ze_check(zeCommandListHostSynchronize(ze_copy_imm_, UINT64_MAX),
                 "zeCommandListHostSynchronize(copy)");
    }
}

void Context::sync_all() {
    std::exception_ptr first_exc;
    try {
        sync_compute();
    } catch (...) {
        first_exc = std::current_exception();
    }
    try {
        sync_copy();
    } catch (...) {
        if (!first_exc) first_exc = std::current_exception();
    }
    if (first_exc) {
        std::rethrow_exception(first_exc);
    }
}

void Context::copy_async(void* dst, const void* src, size_t bytes,
                         ze_event_handle_t signal_event,
                         uint32_t num_wait_events,
                         ze_event_handle_t* wait_events) {
    if (num_wait_events > 0 && !wait_events) {
        throw AurexException("Context::copy_async: wait_events must not be null when num_wait_events > 0");
    }
    if (bytes == 0) {
        // Still preserve event ordering and signal completion event so waiters never deadlock.
        if (num_wait_events > 0) {
            ze_check(zeCommandListAppendWaitOnEvents(ze_copy_imm_, num_wait_events, wait_events),
                     "zeCommandListAppendWaitOnEvents(copy_engine_zero_bytes)");
        }
        if (signal_event) {
            ze_check(zeCommandListAppendSignalEvent(ze_copy_imm_, signal_event),
                     "zeCommandListAppendSignalEvent(copy_engine_zero_bytes)");
        }
        return;
    }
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
