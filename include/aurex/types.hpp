#pragma once

#include "aurex/host_types.hpp"

#include <sycl/sycl.hpp>
#include <level_zero/ze_api.h>

#include <iomanip>
#include <sstream>

namespace aurex {

using bf16 = sycl::ext::oneapi::bfloat16;
using f16 = sycl::half;

inline void ze_check(ze_result_t res, const char* what) {
    if (res != ZE_RESULT_SUCCESS) {
        std::ostringstream oss;
        oss << "Aurex Level Zero error at " << what << ": 0x"
            << std::hex << std::setw(8) << std::setfill('0')
            << static_cast<uint32_t>(res);
        throw AurexException(oss.str());
    }
}

} // namespace aurex
