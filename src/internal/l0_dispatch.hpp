#pragma once

#include "aurex/context.hpp"
#include "aurex/types.hpp"
#include "internal/kernel_registry_core.hpp"

#include <level_zero/ze_api.h>

#include <cstdint>
#include <string>

namespace aurex::internal {

template <typename... Args>
inline void set_ze_args(ze_kernel_handle_t zk, const char* tag, const Args&... args) {
    uint32_t idx = 0;
    ((ze_check(zeKernelSetArgumentValue(zk, idx++, sizeof(args), &args), tag)), ...);
}

inline void launch_ze_1d(ze_command_list_handle_t cmd_list, ze_kernel_handle_t zk,
                         uint32_t num_groups, uint32_t wg_size, const char* tag) {
    ze_check(zeKernelSetGroupSize(zk, wg_size, 1, 1), tag);
    ze_group_count_t gc{num_groups, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &gc, nullptr, 0, nullptr), tag);
}

inline void launch_ze_nd(ze_command_list_handle_t cmd_list, ze_kernel_handle_t zk,
                         ze_group_count_t gc, uint32_t wg_x, uint32_t wg_y, uint32_t wg_z,
                         const char* tag) {
    ze_check(zeKernelSetGroupSize(zk, wg_x, wg_y, wg_z), tag);
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &gc, nullptr, 0, nullptr), tag);
}

template <typename KernelT, typename... Args>
inline std::string launch_l0_1d(Context& ctx, ze_command_list_handle_t cmd_list,
                                const std::string& key, uint32_t wg_size,
                                uint32_t num_groups, const Args&... args) {
    constexpr uint32_t expected_args = static_cast<uint32_t>(sizeof...(Args));
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<KernelT>(ctx, key, expected_args).ze_kernel;
    set_ze_args(zk, key.c_str(), args...);
    launch_ze_1d(cmd_list, zk, num_groups, wg_size, key.c_str());
    return key;
}

template <typename KernelT, typename... Args>
inline std::string launch_l0_nd(Context& ctx, ze_command_list_handle_t cmd_list,
                                const std::string& key, uint32_t wg_x, uint32_t wg_y, uint32_t wg_z,
                                ze_group_count_t gc, const Args&... args) {
    constexpr uint32_t expected_args = static_cast<uint32_t>(sizeof...(Args));
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<KernelT>(ctx, key, expected_args).ze_kernel;
    set_ze_args(zk, key.c_str(), args...);
    launch_ze_nd(cmd_list, zk, gc, wg_x, wg_y, wg_z, key.c_str());
    return key;
}

} // namespace aurex::internal
