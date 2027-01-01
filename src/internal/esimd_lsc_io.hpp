#pragma once

#include "aurex/types.hpp"

#include <sycl/ext/intel/esimd.hpp>

#include <cstdint>

namespace aurex::internal {

namespace esimd = sycl::ext::intel::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

// =========================================================================
// ESIMD LSC Memory Helpers (Guaranteed send.ugm, send.dc0 == 0!)
// =========================================================================

constexpr esimd::properties kLscCachedProps{
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>};

constexpr esimd::properties kLscBlockProps{
    esimd::alignment<4>,
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>};

constexpr esimd::properties kLscStoreProps{
    esimd::cache_hint_L1<esimd::cache_hint::write_back>,
    esimd::cache_hint_L2<esimd::cache_hint::write_back>};

constexpr esimd::properties kLscBlockStoreProps{
    esimd::alignment<4>,
    esimd::cache_hint_L1<esimd::cache_hint::write_back>,
    esimd::cache_hint_L2<esimd::cache_hint::write_back>};

SYCL_ESIMD_FUNCTION inline esimd_simd<uint16_t, 32> esimd_lsc_gather_u16_32(
    const uint16_t* base,
    esimd_simd<int32_t, 32> elem_off,
    esimd::simd_mask<32> mask) {
    esimd_simd<int32_t, 32> safe_off = esimd::merge(elem_off, esimd_simd<int32_t, 32>(0), mask);
    esimd_simd<uint32_t, 32> byte_off = esimd::convert<uint32_t>(safe_off) * 2u;
    esimd_simd<uint16_t, 32> out;
    esimd_simd<uint16_t, 16> zero16(0);
    out.template select<16, 1>(0) = esimd::gather<uint16_t, 16>(
        base, byte_off.template select<16, 1>(0).read(),
        mask.template select<16, 1>(0), zero16, kLscCachedProps);
    out.template select<16, 1>(16) = esimd::gather<uint16_t, 16>(
        base, byte_off.template select<16, 1>(16).read(),
        mask.template select<16, 1>(16), zero16, kLscCachedProps);
    return out;
}

SYCL_ESIMD_FUNCTION inline esimd_simd<uint16_t, 32> esimd_lsc_load_row_u16_32(
    const uint16_t* base,
    int64_t row_off,
    int valid_elems) {
    if (valid_elems >= 32 && ((reinterpret_cast<uintptr_t>(base + row_off) & 3u) == 0)) {
        return esimd::block_load<uint16_t, 32>(base + row_off, kLscBlockProps);
    }
    if (valid_elems <= 0) {
        return esimd_simd<uint16_t, 32>(0);
    }
    esimd_simd<int32_t, 32> idx(0, 1);
    esimd::simd_mask<32> m = (idx < valid_elems);
    return esimd_lsc_gather_u16_32(base + row_off, idx, m);
}

SYCL_ESIMD_FUNCTION inline uint16_t esimd_lsc_load_scalar_u16(const uint16_t* ptr) {
    esimd_simd<uint32_t, 1> off(0u);
    esimd::simd_mask<1> m(1);
    esimd_simd<uint16_t, 1> z(0);
    return esimd::gather<uint16_t, 1>(ptr, off, m, z, kLscCachedProps)[0];
}



template <typename T, int N>
SYCL_ESIMD_FUNCTION inline esimd_simd<float, N> esimd_load_f32(const T* ptr) {
    if constexpr (std::is_same_v<T, bf16>) {
        esimd_simd<bf16, N> v = esimd::block_load<bf16, N>(ptr, kLscBlockProps);
        return esimd::convert<float>(v);
    } else if constexpr (std::is_same_v<T, f16>) {
        esimd_simd<f16, N> v = esimd::block_load<f16, N>(ptr, kLscBlockProps);
        return esimd::convert<float>(v);
    } else {
        return esimd::block_load<float, N>(ptr, kLscBlockProps);
    }
}

template <typename T, int N>
SYCL_ESIMD_FUNCTION inline void esimd_store_from_f32(T* ptr, esimd_simd<float, N> v) {
    if constexpr (std::is_same_v<T, bf16>) {
        esimd_simd<bf16, N> out = esimd::convert<bf16>(v);
        esimd::block_store<bf16, N>(ptr, out, kLscBlockStoreProps);
    } else if constexpr (std::is_same_v<T, f16>) {
        esimd_simd<f16, N> out = esimd::convert<f16>(v);
        esimd::block_store<f16, N>(ptr, out, kLscBlockStoreProps);
    } else {
        esimd::block_store<float, N>(ptr, v, kLscBlockStoreProps);
    }
}


template <typename T>
SYCL_ESIMD_FUNCTION inline float esimd_load_scalar_f32(const T* ptr) {
    if constexpr (std::is_same_v<T, bf16>) {
        return static_cast<float>(sycl::bit_cast<bf16>(
            esimd_lsc_load_scalar_u16(reinterpret_cast<const uint16_t*>(ptr))));
    } else if constexpr (std::is_same_v<T, f16>) {
        return static_cast<float>(sycl::bit_cast<f16>(
            esimd_lsc_load_scalar_u16(reinterpret_cast<const uint16_t*>(ptr))));
    } else {
        esimd_simd<uint32_t, 1> off(0u);
        esimd::simd_mask<1> m(1);
        esimd_simd<float, 1> z(0.0f);
        return esimd::gather<float, 1>(ptr, off, m, z, kLscCachedProps)[0];
    }
}

} // namespace aurex::internal
