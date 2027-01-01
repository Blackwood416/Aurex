#pragma once

#include "aurex/context.hpp"
#include "aurex/types.hpp"

#include <level_zero/ze_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace aurex {

// Pre-allocated Device VRAM Arena.
// Eliminates the oneAPI 2026.2 UMF >= 16 MB allocation cliff (636-1863 us) by
// performing one upfront zeMemAllocDevice and serving 256 B-aligned sub-slices in O(1).
class DeviceArena {
public:
    DeviceArena(Context& ctx, size_t capacity_bytes, size_t alignment = 256);
    ~DeviceArena();

    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;

    void* allocate(size_t bytes, size_t align = 256);
    void reset() noexcept { offset_ = 0; }
    void rewind(size_t saved_offset) noexcept {
        if (saved_offset <= offset_) {
            offset_ = saved_offset;
        }
    }

    void* base() const noexcept { return base_; }
    size_t capacity() const noexcept { return capacity_; }
    size_t used() const noexcept { return offset_; }
    size_t high_water_mark() const noexcept { return peak_; }

private:
    ze_context_handle_t ze_ctx_ = nullptr;
    void* base_ = nullptr;
    size_t capacity_ = 0;
    size_t base_alignment_ = 256;
    size_t offset_ = 0;
    size_t peak_ = 0;
};

// Pinned host buffer backed by Level Zero host USM (cached, ~9.4-10.3 GB/s PCIe DMA).
class PinnedHostBuffer {
public:
    PinnedHostBuffer(Context& ctx, size_t bytes, size_t alignment = 64);
    ~PinnedHostBuffer();

    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

    void* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return bytes_; }
    template <typename T>
    T* as() const noexcept { return static_cast<T*>(ptr_); }

private:
    ze_context_handle_t ze_ctx_ = nullptr;
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

// Uncached host USM (ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED).
// P14 (docs/99, docs/101): zero DMA bandwidth loss AND the ONLY host memory class
// that guarantees GPU-polled doorbell coherency (10/10, 6.00 us RTT).
class UncachedHostBuffer {
public:
    // Measured A770 uncached PCIe spin duration (docs/101, C0354): ~1123 ns/spin.
    static constexpr double kMeasuredNsPerSpin = 1123.12;

    // Returns a TDR-safe spin ceiling for a desired millisecond timeout budget.
    // Keeps GPU polling strictly below Windows 2 s WDDM TDR.
    static constexpr uint32_t max_spins_for_ms(double budget_ms) noexcept {
        const double safe_ms = budget_ms > 500.0 ? 500.0 : (budget_ms < 1.0 ? 1.0 : budget_ms);
        const double spins = (safe_ms * 1e6) / kMeasuredNsPerSpin;
        return static_cast<uint32_t>(spins < 1.0 ? 1.0 : spins);
    }

    UncachedHostBuffer(Context& ctx, size_t bytes, size_t alignment = 64);
    ~UncachedHostBuffer();

    UncachedHostBuffer(const UncachedHostBuffer&) = delete;
    UncachedHostBuffer& operator=(const UncachedHostBuffer&) = delete;

    void* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return bytes_; }
    template <typename T>
    T* as() const noexcept { return static_cast<T*>(ptr_); }

private:
    ze_context_handle_t ze_ctx_ = nullptr;
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

// Wire-layout doorbell block for low-latency CPU <-> GPU handshakes inside a running kernel.
struct alignas(64) DoorbellBlock {
    volatile uint32_t gpu_seq;
    volatile uint32_t host_seq;
    volatile uint32_t status; // 0=ok, 1=timeout, 2=error
    uint32_t total_spins;
    uint32_t reserved[12];
};
static_assert(std::is_standard_layout_v<DoorbellBlock>, "DoorbellBlock must remain standard layout");
static_assert(sizeof(DoorbellBlock) == 64 && alignof(DoorbellBlock) == 64, "DoorbellBlock must be 64 bytes");
static_assert(offsetof(DoorbellBlock, gpu_seq) == 0, "DoorbellBlock::gpu_seq offset mismatch");
static_assert(offsetof(DoorbellBlock, host_seq) == 4, "DoorbellBlock::host_seq offset mismatch");
static_assert(offsetof(DoorbellBlock, status) == 8, "DoorbellBlock::status offset mismatch");
static_assert(offsetof(DoorbellBlock, total_spins) == 12, "DoorbellBlock::total_spins offset mismatch");
static_assert(offsetof(DoorbellBlock, reserved) == 16, "DoorbellBlock::reserved offset mismatch");

// Static Level Zero Event Pool.
// P14 (docs/101, C0355): zeEventPoolCreate+Destroy costs 103-232 us, whereas
// reusing a static pool via zeEventHostReset costs 0.10-0.20 us (>1000x faster).
class EventPool {
public:
    EventPool(Context& ctx, uint32_t capacity, bool host_visible = true,
              bool kernel_timestamp = false);
    ~EventPool();

    EventPool(const EventPool&) = delete;
    EventPool& operator=(const EventPool&) = delete;

    ze_event_handle_t event(uint32_t idx) const;
    void reset(uint32_t idx);
    void reset_all();
    void host_sync(uint32_t idx, uint64_t timeout_ns = UINT64_MAX);
    void host_signal(uint32_t idx);

    uint32_t capacity() const noexcept { return static_cast<uint32_t>(events_.size()); }

private:
    ze_event_pool_handle_t pool_ = nullptr;
    std::vector<ze_event_handle_t> events_;
};

} // namespace aurex
