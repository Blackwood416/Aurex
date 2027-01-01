#pragma once

#include "aurex/types.hpp"

#include <sycl/ext/intel/esimd.hpp>

#include <cstdint>

namespace aurex::internal {

// Standard bitsandbytes / Aila 16-entry NF4 nibble decoder (32 nibbles -> 32 FP16 values).
// Pure register merge tree: zero SLM bank conflicts, zero send.dc0, zero register spill.
SYCL_ESIMD_FUNCTION inline sycl::ext::intel::esimd::simd<sycl::half, 32>
decode_std_nf4_h32(sycl::ext::intel::esimd::simd<uint8_t, 32> nib) {
    namespace esimd = sycl::ext::intel::esimd;
    using fp16 = sycl::half;
    auto m0 = (nib & uint8_t(1)) != uint8_t(0);
    auto m1 = (nib & uint8_t(2)) != uint8_t(0);
    auto m2 = (nib & uint8_t(4)) != uint8_t(0);
    auto m3 = (nib & uint8_t(8)) != uint8_t(0);
    esimd::simd<fp16, 32> t0 = esimd::merge(
        esimd::simd<fp16, 32>(fp16(kDefaultNf4QuantMap[1])),  esimd::simd<fp16, 32>(fp16(kDefaultNf4QuantMap[0])),  m0);
    esimd::simd<fp16, 32> t1 = esimd::merge(
        esimd::simd<fp16, 32>(fp16(kDefaultNf4QuantMap[3])),  esimd::simd<fp16, 32>(fp16(kDefaultNf4QuantMap[2])),  m0);
    esimd::simd<fp16, 32> t2 = esimd::merge(
        esimd::simd<fp16, 32>(fp16(kDefaultNf4QuantMap[5])),  esimd::simd<fp16, 32>(fp16(kDefaultNf4QuantMap[4])),  m0);
    esimd::simd<fp16, 32> t3 = esimd::merge(
        esimd::simd<fp16, 32>(fp16(kDefaultNf4QuantMap[7])),  esimd::simd<fp16, 32>(fp16(kDefaultNf4QuantMap[6])),  m0);
    esimd::simd<fp16, 32> t4 = esimd::merge(
        esimd::simd<fp16, 32>(fp16(kDefaultNf4QuantMap[9])),  esimd::simd<fp16, 32>(fp16(kDefaultNf4QuantMap[8])),  m0);
    esimd::simd<fp16, 32> t5 = esimd::merge(
        esimd::simd<fp16, 32>(fp16(kDefaultNf4QuantMap[11])), esimd::simd<fp16, 32>(fp16(kDefaultNf4QuantMap[10])), m0);
    esimd::simd<fp16, 32> t6 = esimd::merge(
        esimd::simd<fp16, 32>(fp16(kDefaultNf4QuantMap[13])), esimd::simd<fp16, 32>(fp16(kDefaultNf4QuantMap[12])), m0);
    esimd::simd<fp16, 32> t7 = esimd::merge(
        esimd::simd<fp16, 32>(fp16(kDefaultNf4QuantMap[15])), esimd::simd<fp16, 32>(fp16(kDefaultNf4QuantMap[14])), m0);
    esimd::simd<fp16, 32> u0 = esimd::merge(t1, t0, m1);
    esimd::simd<fp16, 32> u1 = esimd::merge(t3, t2, m1);
    esimd::simd<fp16, 32> u2 = esimd::merge(t5, t4, m1);
    esimd::simd<fp16, 32> u3 = esimd::merge(t7, t6, m1);
    esimd::simd<fp16, 32> v0 = esimd::merge(u1, u0, m2);
    esimd::simd<fp16, 32> v1 = esimd::merge(u3, u2, m2);
    return esimd::merge(v1, v0, m3);
}

} // namespace aurex::internal
