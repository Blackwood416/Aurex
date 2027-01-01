#pragma once

#define AUREX_VERSION_MAJOR 0
#define AUREX_VERSION_MINOR 2
#define AUREX_VERSION_PATCH 0
#define AUREX_VERSION_STRING "0.2.0"

// Monotonic ABI contract version for Aurex public headers, POD descriptors, and Context hooks.
#define AUREX_ABI_VERSION 1

// Feature-detection macros for downstream consumers (e.g. Aila).
#ifndef AUREX_HAS_QSA_ROPE_DELTA
#define AUREX_HAS_QSA_ROPE_DELTA 1
#endif
#define AUREX_HAS_PUBLIC_L0_NAMESPACE 1
#define AUREX_HAS_SCRATCH_DETACH_HOOK 1
#define AUREX_HAS_ABI_LAYOUT_CHECKS 1

namespace aurex {

struct VersionInfo {
    int major;
    int minor;
    int patch;
    int abi_version;
};

inline constexpr VersionInfo version_info() noexcept {
    return VersionInfo{
        AUREX_VERSION_MAJOR,
        AUREX_VERSION_MINOR,
        AUREX_VERSION_PATCH,
        AUREX_ABI_VERSION,
    };
}

} // namespace aurex
