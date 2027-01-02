#pragma once

#include <sycl/ext/intel/esimd.hpp>

namespace aurex::internal {

SYCL_ESIMD_FUNCTION inline void esimd_slm_fence_group() {
    namespace esimd = sycl::ext::intel::esimd;
    esimd::fence<esimd::memory_kind::local, esimd::fence_flush_op::none,
                 esimd::fence_scope::group>();
}

SYCL_ESIMD_FUNCTION inline void esimd_split_barrier_signal() {
    // DG2/oneAPI 2026.3: split_barrier<signal> does not emit an implicit SLM fence,
    // causing non-deterministic stale SLM reads across threads without this fence.
    esimd_slm_fence_group();
    sycl::ext::intel::experimental::esimd::split_barrier<
        sycl::ext::intel::experimental::esimd::split_barrier_action::signal>();
}

SYCL_ESIMD_FUNCTION inline void esimd_split_barrier_wait() {
    sycl::ext::intel::experimental::esimd::split_barrier<
        sycl::ext::intel::experimental::esimd::split_barrier_action::wait>();
}

SYCL_ESIMD_FUNCTION inline float reduce_simd32(sycl::ext::intel::esimd::simd<float, 32> v) {
    namespace esimd = sycl::ext::intel::esimd;
    esimd::simd<float, 16> s16 = v.template select<16, 1>(0) + v.template select<16, 1>(16);
    esimd::simd<float, 8>  s8  = s16.template select<8, 1>(0) + s16.template select<8, 1>(8);
    esimd::simd<float, 4>  s4  = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
    esimd::simd<float, 2>  s2  = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
    return s2[0] + s2[1];
}

} // namespace aurex::internal
