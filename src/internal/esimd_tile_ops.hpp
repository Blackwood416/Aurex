#pragma once

#include <sycl/ext/intel/esimd.hpp>

#include <cstdint>

namespace aurex::internal {

// In-register 8x4 uint32_t transpose into SLM VNNI layout (for B_nk[N, K]).
// Uses native stride-1 / stride-2 register moves (zero send.dc0, zero scratch, 1x128B SLM store).
SYCL_ESIMD_FUNCTION inline void transpose_8x4_u32_to_slm(
    int slm_off,
    const sycl::ext::intel::esimd::simd<uint32_t, 4>& r0,
    const sycl::ext::intel::esimd::simd<uint32_t, 4>& r1,
    const sycl::ext::intel::esimd::simd<uint32_t, 4>& r2,
    const sycl::ext::intel::esimd::simd<uint32_t, 4>& r3,
    const sycl::ext::intel::esimd::simd<uint32_t, 4>& r4,
    const sycl::ext::intel::esimd::simd<uint32_t, 4>& r5,
    const sycl::ext::intel::esimd::simd<uint32_t, 4>& r6,
    const sycl::ext::intel::esimd::simd<uint32_t, 4>& r7) {
    namespace esimd = sycl::ext::intel::esimd;
    esimd::simd<uint32_t, 8> t0, t1, t2, t3;
    t0.select<4, 2>(0) = r0; t0.select<4, 2>(1) = r1;
    t1.select<4, 2>(0) = r2; t1.select<4, 2>(1) = r3;
    t2.select<4, 2>(0) = r4; t2.select<4, 2>(1) = r5;
    t3.select<4, 2>(0) = r6; t3.select<4, 2>(1) = r7;

    auto q0 = t0.bit_cast_view<uint64_t>();
    auto q1 = t1.bit_cast_view<uint64_t>();
    auto q2 = t2.bit_cast_view<uint64_t>();
    auto q3 = t3.bit_cast_view<uint64_t>();

    esimd::simd<uint64_t, 8> u_lo, u_hi;
    u_lo.select<4, 2>(0) = q0;
    u_lo.select<4, 2>(1) = q1;
    u_hi.select<4, 2>(0) = q2;
    u_hi.select<4, 2>(1) = q3;
    auto lo32 = u_lo.bit_cast_view<uint32_t>();
    auto hi32 = u_hi.bit_cast_view<uint32_t>();

    esimd::simd<uint32_t, 32> out;
    out.select<4, 1>(0)  = lo32.select<4, 1>(0);
    out.select<4, 1>(4)  = hi32.select<4, 1>(0);
    out.select<4, 1>(8)  = lo32.select<4, 1>(4);
    out.select<4, 1>(12) = hi32.select<4, 1>(4);
    out.select<4, 1>(16) = lo32.select<4, 1>(8);
    out.select<4, 1>(20) = hi32.select<4, 1>(8);
    out.select<4, 1>(24) = lo32.select<4, 1>(12);
    out.select<4, 1>(28) = hi32.select<4, 1>(12);
    esimd::slm_block_store<uint32_t, 32>(slm_off, out);
}

SYCL_ESIMD_FUNCTION inline void transpose_8x8_u32_to_slm(
    int slm_off,
    sycl::ext::intel::esimd::simd<uint32_t, 8> r0,
    sycl::ext::intel::esimd::simd<uint32_t, 8> r1,
    sycl::ext::intel::esimd::simd<uint32_t, 8> r2,
    sycl::ext::intel::esimd::simd<uint32_t, 8> r3,
    sycl::ext::intel::esimd::simd<uint32_t, 8> r4,
    sycl::ext::intel::esimd::simd<uint32_t, 8> r5,
    sycl::ext::intel::esimd::simd<uint32_t, 8> r6,
    sycl::ext::intel::esimd::simd<uint32_t, 8> r7) {
    transpose_8x4_u32_to_slm(
        slm_off,
        r0.select<4, 1>(0).read(), r1.select<4, 1>(0).read(),
        r2.select<4, 1>(0).read(), r3.select<4, 1>(0).read(),
        r4.select<4, 1>(0).read(), r5.select<4, 1>(0).read(),
        r6.select<4, 1>(0).read(), r7.select<4, 1>(0).read());
    transpose_8x4_u32_to_slm(
        slm_off + 128,
        r0.select<4, 1>(4).read(), r1.select<4, 1>(4).read(),
        r2.select<4, 1>(4).read(), r3.select<4, 1>(4).read(),
        r4.select<4, 1>(4).read(), r5.select<4, 1>(4).read(),
        r6.select<4, 1>(4).read(), r7.select<4, 1>(4).read());
}

} // namespace aurex::internal
