#pragma once

#include "aurex/types.hpp"

#include <sycl/sycl.hpp>
#include <level_zero/ze_api.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace aurex {

struct QueueGroupInfo {
    uint32_t ordinal = 0;
    uint32_t num_queues = 0;
    uint32_t flags = 0;
};

struct DeviceInfo {
    std::string name;
    std::string driver_version;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint32_t num_eus = 0;
    uint32_t core_clock_mhz = 0;
    uint64_t vram_bytes = 0;
    uint64_t timer_resolution_hz = 0;
    uint32_t compute_ordinal = 0;
    uint32_t copy_ordinal = 0;
    bool has_dedicated_copy_engine = false;
    bool sycl_queue_is_immediate = false; // true under UR L0 v2
    std::vector<QueueGroupInfo> queue_groups;
};

namespace detail {
class KernelRegistry;
}
class Tier3FusionCompiler;

// Native Level Zero + SYCL execution context tailored for Intel Arc (DG2).
// Threading & lifetime contract:
// - Single-threaded graph construction, compilation, and submission per Context.
// - All ExecutableGraph, DeviceArena, and external USM buffers bound to a Context
//   must be destroyed (or no longer executed) before ~Context().
// - Owns a SYCL in-order compute queue (for eager ESIMD/SYCL dispatch and kernel bundles).
// - Owns a native Level Zero Regular Command Queue on compute_ordinal (ordinal 0)
//   for zero-tax Regular Command List replay (0.484 us/edge hardware gap).
// - Owns a dedicated native Level Zero Immediate Command List on copy_ordinal (ordinal 1,
//   COPY-only Main Copy Engine) for true Compute+Copy hardware overlap (91.6%-99.95%),
//   immune to the UR L0 v2 dual-SYCL overlap collapse.
class Context {
public:
    using ExternalAllocFn = void* (*)(size_t bytes, void* user_data);
    using ExternalFreeFn = void (*)(void* ptr, void* user_data);

    Context();
    explicit Context(const sycl::device& dev);
    // Wraps an existing external in-order Level Zero SYCL queue without
    // creating a separate SYCL queue or ze_context. Optional scratch hooks
    // route Context::scratch_buffer() through the caller's USM ledger.
    explicit Context(const sycl::queue& external_queue,
                     ExternalAllocFn scratch_alloc = nullptr,
                     ExternalFreeFn scratch_free = nullptr,
                     void* scratch_user_data = nullptr);
    ~Context();

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    Context(Context&&) = delete;
    Context& operator=(Context&&) = delete;

    sycl::queue& sycl_queue() noexcept { return queue_; }
    const sycl::queue& sycl_queue() const noexcept { return queue_; }
    sycl::context sycl_context() const { return queue_.get_context(); }
    sycl::device sycl_device() const { return queue_.get_device(); }

    ze_context_handle_t ze_context() const noexcept { return ze_ctx_; }
    ze_device_handle_t ze_device() const noexcept { return ze_dev_; }
    ze_command_queue_handle_t ze_compute_queue() const noexcept { return ze_compute_q_; }
    ze_command_list_handle_t ze_copy_imm_list() const noexcept { return ze_copy_imm_; }

    const DeviceInfo& device_info() const noexcept { return info_; }
    uint32_t compute_ordinal() const noexcept { return info_.compute_ordinal; }
    uint32_t copy_ordinal() const noexcept { return info_.copy_ordinal; }

    // Synchronizes both the SYCL compute queue and native L0 compute/copy queues.
    void sync_all();
    void sync_compute();
    void sync_copy();

    // Dedicated Main Copy Engine (ordinal 1) async DMA helpers.
    // Pass optional pre-allocated ze_event_handle_t from EventPool for zero-tax tracking.
    void copy_async(void* dst, const void* src, size_t bytes,
                    ze_event_handle_t signal_event = nullptr,
                    uint32_t num_wait_events = 0,
                    ze_event_handle_t* wait_events = nullptr);

    void copy_sync(void* dst, const void* src, size_t bytes);

    // Executes a closed native Level Zero Regular Command List on compute_ordinal.
    void execute_command_list(ze_command_list_handle_t cmd_list,
                              bool sync = true);

    detail::KernelRegistry& kernel_registry() noexcept { return *registry_; }
    Tier3FusionCompiler& tier3_compiler();
    void dump_kernel_diagnostics() const;

    // Reusable device scratch buffer (256-byte aligned, grows lazily).
    // Previous allocations are retained until ~Context() or detach_external_scratch()
    // so any pre-recorded L0 command list referencing an earlier pointer stays valid.
    void* scratch_buffer(size_t bytes);

    // Synchronizes compute & copy work and releases all active and retired scratch buffers
    // while keeping external scratch hooks intact so subsequent scratch_buffer() calls lazily
    // reallocate. Caller must ensure no pre-recorded L0 command lists referencing prior
    // scratch pointers will be replayed afterward (e.g. Level 1 VRAM Yield after session teardown).
    // Returns the total usable scratch bytes released.
    size_t trim_scratch();

    // Synchronizes compute work, releases all externally allocated scratch buffers via the
    // external free hook, and clears external scratch hooks so subsequent ~Context() will
    // never invoke dangling caller callbacks. Safe to call multiple times (idempotent).
    void detach_external_scratch();
    bool has_external_scratch_hooks() const noexcept { return ext_scratch_alloc_ != nullptr; }

private:
    void init_level_zero();

    sycl::queue queue_;
    ze_context_handle_t ze_ctx_ = nullptr;
    ze_device_handle_t ze_dev_ = nullptr;
    ze_command_queue_handle_t ze_compute_q_ = nullptr;
    ze_command_list_handle_t ze_copy_imm_ = nullptr;
    DeviceInfo info_;
    std::unique_ptr<detail::KernelRegistry> registry_;
    std::unique_ptr<Tier3FusionCompiler> tier3_compiler_;
    struct ScratchAllocation {
        void* raw_ptr = nullptr;
        void* aligned_ptr = nullptr;
        size_t usable_bytes = 0;
        bool external = false;
    };
    void release_scratch_allocations(bool external_only) noexcept;

    ScratchAllocation active_scratch_{};
    std::vector<ScratchAllocation> retired_scratch_allocs_;
    ExternalAllocFn ext_scratch_alloc_ = nullptr;
    ExternalFreeFn ext_scratch_free_ = nullptr;
    void* ext_scratch_user_ = nullptr;
};

} // namespace aurex
