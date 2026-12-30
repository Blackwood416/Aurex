#pragma once

#include "aurex/host_types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace aurex {

inline constexpr bool is_power_of_two(size_t v) noexcept {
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

// Measured A770 uncached PCIe spin duration (docs/101, C0354): ~1123 ns/spin.
inline constexpr double kMeasuredNsPerSpin = 1123.12;

// Returns a TDR-safe spin ceiling for a desired millisecond timeout budget.
// Keeps GPU polling strictly below Windows 2 s WDDM TDR.
inline constexpr uint32_t max_spins_for_ms(double budget_ms) noexcept {
    const double safe_ms = budget_ms > 500.0 ? 500.0 : (budget_ms < 1.0 ? 1.0 : budget_ms);
    const double spins = (safe_ms * 1e6) / kMeasuredNsPerSpin;
    return static_cast<uint32_t>(spins < 1.0 ? 1.0 : spins);
}

// Wire-layout doorbell block for low-latency CPU <-> GPU handshakes inside a running kernel.
struct alignas(64) DoorbellBlock {
    volatile uint32_t gpu_seq;
    volatile uint32_t host_seq;
    volatile uint32_t status; // 0=ok, 1=timeout, 2=error
    uint32_t total_spins;
    uint32_t reserved[12];
};
static_assert(sizeof(DoorbellBlock) == 64, "DoorbellBlock must be 64 bytes");

} // namespace aurex
