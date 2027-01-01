#pragma once

#include "aurex/types.hpp"

#include <sycl/ext/intel/esimd.hpp>

#include <cstdint>

namespace aurex::internal {

namespace esimd = sycl::ext::intel::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 32> dequant_mlx4_32bytes_to_bf16_pairs(
    esimd_simd<uint8_t, 32> raw32,
    float s0, float s1, float s2, float s3,
    float b0, float b1, float b2, float b3) {
    esimd_simd<float, 32> sv, bv;
    sv.template select<8, 1>(0)  = s0;
    sv.template select<8, 1>(8)  = s1;
    sv.template select<8, 1>(16) = s2;
    sv.template select<8, 1>(24) = s3;
    bv.template select<8, 1>(0)  = b0;
    bv.template select<8, 1>(8)  = b1;
    bv.template select<8, 1>(16) = b2;
    bv.template select<8, 1>(24) = b3;
    // MLX LSB-first: low nibble = even K index, high nibble = odd K index
    esimd_simd<bf16, 32> be =
        esimd::convert<bf16>(esimd::convert<float>(raw32 & uint8_t(0xFu)) * sv + bv);
    esimd_simd<bf16, 32> bo =
        esimd::convert<bf16>(esimd::convert<float>(raw32 >> uint8_t(4)) * sv + bv);
    esimd_simd<uint16_t, 32> ue = be.template bit_cast_view<uint16_t>();
    esimd_simd<uint16_t, 32> uo = bo.template bit_cast_view<uint16_t>();
    return esimd::convert<uint32_t>(ue) | (esimd::convert<uint32_t>(uo) << 16);
}

} // namespace aurex::internal
