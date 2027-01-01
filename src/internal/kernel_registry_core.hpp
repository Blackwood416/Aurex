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

} // namespace detail
} // namespace aurex
