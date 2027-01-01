#pragma once

#include "aurex/context.hpp"
#include "aurex/types.hpp"

#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace aurex::test {

// RAII USM device buffer (zero leak on exception or early return).
template <typename T>
class ScopedDeviceBuffer {
public:
    ScopedDeviceBuffer() = default;
    ScopedDeviceBuffer(Context& ctx, size_t count)
        : q_(&ctx.sycl_queue()), count_(count) {
        if (count > 0) {
            ptr_ = sycl::malloc_device<T>(count, *q_);
            if (!ptr_) {
                throw AurexException("ScopedDeviceBuffer: sycl::malloc_device failed");
            }
        }
    }
    ~ScopedDeviceBuffer() { reset(); }

    ScopedDeviceBuffer(const ScopedDeviceBuffer&) = delete;
    ScopedDeviceBuffer& operator=(const ScopedDeviceBuffer&) = delete;

    ScopedDeviceBuffer(ScopedDeviceBuffer&& o) noexcept
        : q_(o.q_), ptr_(o.ptr_), count_(o.count_) {
        o.q_ = nullptr;
        o.ptr_ = nullptr;
        o.count_ = 0;
    }
    ScopedDeviceBuffer& operator=(ScopedDeviceBuffer&& o) noexcept {
        if (this != &o) {
            reset();
            q_ = o.q_;
            ptr_ = o.ptr_;
            count_ = o.count_;
            o.q_ = nullptr;
            o.ptr_ = nullptr;
            o.count_ = 0;
        }
        return *this;
    }

    void reset() noexcept {
        if (ptr_ && q_) {
            sycl::free(ptr_, *q_);
        }
        ptr_ = nullptr;
        count_ = 0;
    }

    T* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return count_; }
    size_t nbytes() const noexcept { return count_ * sizeof(T); }

    void upload(const std::vector<T>& host) {
        if (host.size() > count_) {
            throw AurexException("ScopedDeviceBuffer::upload: host vector exceeds capacity");
        }
        if (!host.empty()) {
            q_->memcpy(ptr_, host.data(), host.size() * sizeof(T)).wait_and_throw();
        }
    }

    std::vector<T> download() const {
        std::vector<T> out(count_);
        if (count_ > 0) {
            q_->memcpy(out.data(), ptr_, count_ * sizeof(T)).wait_and_throw();
        }
        return out;
    }

private:
    sycl::queue* q_ = nullptr;
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

// RAII USM host buffer.
template <typename T>
class ScopedHostBuffer {
public:
    ScopedHostBuffer() = default;
    ScopedHostBuffer(Context& ctx, size_t count)
        : q_(&ctx.sycl_queue()), count_(count) {
        if (count > 0) {
            ptr_ = sycl::malloc_host<T>(count, *q_);
            if (!ptr_) {
                throw AurexException("ScopedHostBuffer: sycl::malloc_host failed");
            }
        }
    }
    ~ScopedHostBuffer() { reset(); }

    ScopedHostBuffer(const ScopedHostBuffer&) = delete;
    ScopedHostBuffer& operator=(const ScopedHostBuffer&) = delete;

    void reset() noexcept {
        if (ptr_ && q_) {
            sycl::free(ptr_, *q_);
        }
        ptr_ = nullptr;
        count_ = 0;
    }

    T* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return count_; }

private:
    sycl::queue* q_ = nullptr;
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

// RAII native Level Zero Regular Command List.
class ScopedL0CommandList {
public:
    explicit ScopedL0CommandList(Context& ctx) {
        ze_command_list_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr,
                                    ctx.compute_ordinal(), 0};
        ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &desc, &handle_),
                 "ScopedL0CommandList: zeCommandListCreate");
    }
    ~ScopedL0CommandList() {
        if (handle_) {
            (void)zeCommandListDestroy(handle_);
            handle_ = nullptr;
        }
    }

    ScopedL0CommandList(const ScopedL0CommandList&) = delete;
    ScopedL0CommandList& operator=(const ScopedL0CommandList&) = delete;

    ze_command_list_handle_t get() const noexcept { return handle_; }
    operator ze_command_list_handle_t() const noexcept { return handle_; }

    void close() { ze_check(zeCommandListClose(handle_), "ScopedL0CommandList::close"); }
    void reset() { ze_check(zeCommandListReset(handle_), "ScopedL0CommandList::reset"); }

private:
    ze_command_list_handle_t handle_ = nullptr;
};

// RAII scoped temporary directory (auto-removed on scope exit).
class ScopedTempDir {
public:
    explicit ScopedTempDir(const std::string& prefix = "aurex_test_") {
        std::random_device rd;
        const auto base = std::filesystem::temp_directory_path();
        for (int attempt = 0; attempt < 32; ++attempt) {
            const auto candidate = base / (prefix + std::to_string(rd()) + "_" + std::to_string(attempt));
            std::error_code ec;
            if (std::filesystem::create_directories(candidate, ec) && !ec) {
                path_ = candidate;
                return;
            }
        }
        throw AurexException("ScopedTempDir: failed to create unique temporary directory");
    }
    ~ScopedTempDir() {
        if (!path_.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path_, ec);
        }
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;

    const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

// Continue-on-failure test runner so one failure never hides later regressions.
class TestRunner {
public:
    explicit TestRunner(std::string suite_name) : suite_name_(std::move(suite_name)) {}

    bool check(bool cond, const std::string& msg) {
        if (cond) {
            ++checks_passed_;
            return true;
        }
        ++checks_failed_;
        failures_.push_back(msg);
        std::fprintf(stderr, "  [FAIL] %s\n", msg.c_str());
        return false;
    }

    void run_case(const std::string& name, const std::function<void()>& fn) {
        const size_t before = checks_failed_;
        try {
            fn();
        } catch (const std::exception& ex) {
            ++checks_failed_;
            failures_.push_back(name + ": exception: " + ex.what());
            std::fprintf(stderr, "  [FAIL] %s threw exception: %s\n", name.c_str(), ex.what());
        }
        if (checks_failed_ == before) {
            ++cases_passed_;
        } else {
            ++cases_failed_;
        }
    }

    int summarize() const {
        if (checks_failed_ == 0 && cases_failed_ == 0) {
            std::printf("\n[%s] PASSED (%zu cases, %zu checks, 0 failures)\n",
                        suite_name_.c_str(), cases_passed_, checks_passed_);
            return 0;
        }
        std::fprintf(stderr, "\n[%s] FAILED (%zu/%zu cases failed, %zu failed checks)\n",
                     suite_name_.c_str(), cases_failed_, cases_passed_ + cases_failed_, checks_failed_);
        return 1;
    }

    size_t failed_checks() const noexcept { return checks_failed_; }

private:
    std::string suite_name_;
    size_t cases_passed_ = 0;
    size_t cases_failed_ = 0;
    size_t checks_passed_ = 0;
    size_t checks_failed_ = 0;
    std::vector<std::string> failures_;
};

} // namespace aurex::test
