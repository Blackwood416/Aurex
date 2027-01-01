#include "aurex/memory.hpp"

#include <algorithm>
#include <cstring>

namespace aurex {

namespace {
inline bool is_power_of_two(size_t v) noexcept {
    return v > 0 && (v & (v - 1)) == 0;
}

inline size_t align_up_checked(size_t value, size_t align, const char* what) {
    if (align == 0) align = 1;
    if (!is_power_of_two(align)) {
        throw AurexException(std::string(what) + ": alignment must be a power of two");
    }
    if (align <= 1) return value;
    if (value > SIZE_MAX - (align - 1)) {
        throw AurexException(std::string(what) + ": alignment rounding overflow");
    }
    return (value + align - 1) & ~(align - 1);
}
} // namespace

// --- DeviceArena ---

DeviceArena::DeviceArena(Context& ctx, size_t capacity_bytes, size_t alignment)
    : ze_ctx_(ctx.ze_context()),
      capacity_(align_up_checked(capacity_bytes, alignment, "DeviceArena")),
      base_alignment_(alignment == 0 ? 1 : alignment) {
    if (capacity_ == 0) {
        throw AurexException("DeviceArena capacity must be positive");
    }
    ze_device_mem_alloc_desc_t desc{
        ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
    ze_check(zeMemAllocDevice(ze_ctx_, &desc, capacity_, base_alignment_,
                              ctx.ze_device(), &base_),
             "zeMemAllocDevice(DeviceArena)");
}

DeviceArena::~DeviceArena() {
    if (base_ && ze_ctx_) {
        (void)zeMemFree(ze_ctx_, base_);
        base_ = nullptr;
    }
}

void* DeviceArena::allocate(size_t bytes, size_t align) {
    const size_t eff_align = (align == 0) ? 1 : align;
    if (!is_power_of_two(eff_align)) {
        throw AurexException("DeviceArena::allocate alignment must be a power of two");
    }
    if (eff_align > base_alignment_) {
        throw AurexException("DeviceArena::allocate requested alignment (" +
                             std::to_string(eff_align) + ") exceeds arena base alignment (" +
                             std::to_string(base_alignment_) + ")");
    }
    const size_t aligned_off = align_up_checked(offset_, eff_align, "DeviceArena::allocate");
    if (bytes > SIZE_MAX - aligned_off) {
        throw AurexException("DeviceArena::allocate size overflow");
    }
    const size_t next_off = aligned_off + bytes;
    if (next_off > capacity_) {
        throw AurexException("DeviceArena out of capacity (requested " +
                             std::to_string(next_off) + " > " +
                             std::to_string(capacity_) + " bytes)");
    }
    offset_ = next_off;
    if (offset_ > peak_) peak_ = offset_;
    return static_cast<uint8_t*>(base_) + aligned_off;
}

// --- PinnedHostBuffer ---

PinnedHostBuffer::PinnedHostBuffer(Context& ctx, size_t bytes, size_t alignment)
    : ze_ctx_(ctx.ze_context()), bytes_(bytes) {
    if (bytes_ == 0) {
        throw AurexException("PinnedHostBuffer size must be positive");
    }
    if (alignment != 0 && !is_power_of_two(alignment)) {
        throw AurexException("PinnedHostBuffer alignment must be a power of two");
    }
    ze_host_mem_alloc_desc_t desc{
        ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
    ze_check(zeMemAllocHost(ze_ctx_, &desc, bytes_, alignment, &ptr_),
             "zeMemAllocHost(PinnedHostBuffer)");
}

PinnedHostBuffer::~PinnedHostBuffer() {
    if (ptr_ && ze_ctx_) {
        (void)zeMemFree(ze_ctx_, ptr_);
        ptr_ = nullptr;
    }
}

// --- UncachedHostBuffer ---

UncachedHostBuffer::UncachedHostBuffer(Context& ctx, size_t bytes, size_t alignment)
    : ze_ctx_(ctx.ze_context()), bytes_(bytes) {
    if (bytes_ == 0) {
        throw AurexException("UncachedHostBuffer size must be positive");
    }
    if (alignment != 0 && !is_power_of_two(alignment)) {
        throw AurexException("UncachedHostBuffer alignment must be a power of two");
    }
    ze_host_mem_alloc_desc_t desc{
        ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr,
        ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED};
    ze_check(zeMemAllocHost(ze_ctx_, &desc, bytes_, alignment, &ptr_),
             "zeMemAllocHost(UncachedHostBuffer)");
    std::memset(ptr_, 0, bytes_);
}

UncachedHostBuffer::~UncachedHostBuffer() {
    if (ptr_ && ze_ctx_) {
        (void)zeMemFree(ze_ctx_, ptr_);
        ptr_ = nullptr;
    }
}

// --- EventPool ---

EventPool::EventPool(Context& ctx, uint32_t capacity, bool host_visible,
                     bool kernel_timestamp) {
    if (capacity == 0) {
        throw AurexException("EventPool capacity must be positive");
    }
    ze_event_pool_flags_t flags = 0;
    if (host_visible) flags |= ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    if (kernel_timestamp) flags |= ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP;

    ze_event_pool_desc_t pdesc{
        ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr, flags, capacity};
    ze_device_handle_t dev = ctx.ze_device();
    ze_check(zeEventPoolCreate(ctx.ze_context(), &pdesc, 1, &dev, &pool_),
             "zeEventPoolCreate");

    try {
        events_.resize(capacity, nullptr);
        for (uint32_t i = 0; i < capacity; ++i) {
            ze_event_desc_t edesc{
                ZE_STRUCTURE_TYPE_EVENT_DESC,
                nullptr,
                i,
                host_visible ? ZE_EVENT_SCOPE_FLAG_HOST : ZE_EVENT_SCOPE_FLAG_DEVICE,
                host_visible ? ZE_EVENT_SCOPE_FLAG_HOST : ZE_EVENT_SCOPE_FLAG_DEVICE};
            ze_check(zeEventCreate(pool_, &edesc, &events_[i]), "zeEventCreate");
        }
    } catch (...) {
        for (auto ev : events_) {
            if (ev) (void)zeEventDestroy(ev);
        }
        events_.clear();
        if (pool_) {
            (void)zeEventPoolDestroy(pool_);
            pool_ = nullptr;
        }
        throw;
    }
}

EventPool::~EventPool() {
    for (auto ev : events_) {
        if (ev) (void)zeEventDestroy(ev);
    }
    events_.clear();
    if (pool_) {
        (void)zeEventPoolDestroy(pool_);
        pool_ = nullptr;
    }
}

ze_event_handle_t EventPool::event(uint32_t idx) const {
    if (idx >= events_.size()) {
        throw AurexException("EventPool index out of bounds");
    }
    return events_[idx];
}

void EventPool::reset(uint32_t idx) {
    ze_check(zeEventHostReset(event(idx)), "zeEventHostReset");
}

void EventPool::reset_all() {
    for (auto ev : events_) {
        ze_check(zeEventHostReset(ev), "zeEventHostReset(all)");
    }
}

void EventPool::host_sync(uint32_t idx, uint64_t timeout_ns) {
    ze_check(zeEventHostSynchronize(event(idx), timeout_ns),
             "zeEventHostSynchronize");
}

void EventPool::host_signal(uint32_t idx) {
    ze_check(zeEventHostSignal(event(idx)), "zeEventHostSignal");
}

} // namespace aurex
