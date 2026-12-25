#include "aurex/ops.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstdint>
#include <string>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
namespace exp_esimd = sycl::ext::intel::experimental::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;
using fp16 = f16;

namespace {

SYCL_ESIMD_FUNCTION inline void slm_fence_group() {
    esimd::fence<esimd::memory_kind::local, esimd::fence_flush_op::none,
                 esimd::fence_scope::group>();
}

SYCL_ESIMD_FUNCTION inline void sbar_signal() {
    exp_esimd::split_barrier<exp_esimd::split_barrier_action::signal>();
}

SYCL_ESIMD_FUNCTION inline void sbar_wait() {
    exp_esimd::split_barrier<exp_esimd::split_barrier_action::wait>();
}

SYCL_ESIMD_FUNCTION inline esimd_simd<fp16, 32> decode_std_nf4_h32(esimd_simd<uint8_t, 32> nib) {
    auto m0 = (nib & uint8_t(1)) != uint8_t(0);
    auto m1 = (nib & uint8_t(2)) != uint8_t(0);
    auto m2 = (nib & uint8_t(4)) != uint8_t(0);
    auto m3 = (nib & uint8_t(8)) != uint8_t(0);
    esimd_simd<fp16, 32> t0 = esimd::merge(
        esimd_simd<fp16, 32>(fp16(kDefaultNf4QuantMap[1])),  esimd_simd<fp16, 32>(fp16(kDefaultNf4QuantMap[0])),  m0);
    esimd_simd<fp16, 32> t1 = esimd::merge(
        esimd_simd<fp16, 32>(fp16(kDefaultNf4QuantMap[3])),  esimd_simd<fp16, 32>(fp16(kDefaultNf4QuantMap[2])),  m0);
    esimd_simd<fp16, 32> t2 = esimd::merge(
        esimd_simd<fp16, 32>(fp16(kDefaultNf4QuantMap[5])),  esimd_simd<fp16, 32>(fp16(kDefaultNf4QuantMap[4])),  m0);
    esimd_simd<fp16, 32> t3 = esimd::merge(
        esimd_simd<fp16, 32>(fp16(kDefaultNf4QuantMap[7])),  esimd_simd<fp16, 32>(fp16(kDefaultNf4QuantMap[6])),  m0);
    esimd_simd<fp16, 32> t4 = esimd::merge(
        esimd_simd<fp16, 32>(fp16(kDefaultNf4QuantMap[9])),  esimd_simd<fp16, 32>(fp16(kDefaultNf4QuantMap[8])),  m0);
    esimd_simd<fp16, 32> t5 = esimd::merge(
        esimd_simd<fp16, 32>(fp16(kDefaultNf4QuantMap[11])), esimd_simd<fp16, 32>(fp16(kDefaultNf4QuantMap[10])), m0);
    esimd_simd<fp16, 32> t6 = esimd::merge(
        esimd_simd<fp16, 32>(fp16(kDefaultNf4QuantMap[13])), esimd_simd<fp16, 32>(fp16(kDefaultNf4QuantMap[12])), m0);
    esimd_simd<fp16, 32> t7 = esimd::merge(
        esimd_simd<fp16, 32>(fp16(kDefaultNf4QuantMap[15])), esimd_simd<fp16, 32>(fp16(kDefaultNf4QuantMap[14])), m0);
    esimd_simd<fp16, 32> u0 = esimd::merge(t1, t0, m1);
    esimd_simd<fp16, 32> u1 = esimd::merge(t3, t2, m1);
    esimd_simd<fp16, 32> u2 = esimd::merge(t5, t4, m1);
    esimd_simd<fp16, 32> u3 = esimd::merge(t7, t6, m1);
    esimd_simd<fp16, 32> v0 = esimd::merge(u1, u0, m2);
    esimd_simd<fp16, 32> v1 = esimd::merge(u3, u2, m2);
    return esimd::merge(v1, v0, m3);
}

template <bool ScaleBf16>
SYCL_ESIMD_FUNCTION inline float load_scale_scalar(const void* base, size_t idx) {
    if constexpr (ScaleBf16) {
        return static_cast<float>(static_cast<const bf16*>(base)[idx]);
    } else {
        return static_cast<const float*>(base)[idx];
    }
}

template <QuantKind Kind>
SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 32> dequant_32bytes_to_bf16_pairs(
    esimd_simd<uint8_t, 32> raw32,
    float s0, float s1, float s2, float s3) {
    esimd_simd<float, 32> sv;
    sv.template select<8, 1>(0)  = s0;
    sv.template select<8, 1>(8)  = s1;
    sv.template select<8, 1>(16) = s2;
    sv.template select<8, 1>(24) = s3;
    esimd_simd<fp16, 32> he, ho;
    if constexpr (Kind == QuantKind::NF4) {
        he = decode_std_nf4_h32(raw32 >> uint8_t(4));
        ho = decode_std_nf4_h32(raw32 & uint8_t(0xF));
    } else if constexpr (Kind == QuantKind::INT4SymS4Ba) {
        raw32 ^= uint8_t(0x88);
        he = esimd::convert<fp16>(esimd::convert<int16_t>(raw32 & uint8_t(0xF)) - int16_t(8));
        ho = esimd::convert<fp16>(esimd::convert<int16_t>(raw32 >> uint8_t(4)) - int16_t(8));
    } else {
        // INT4Sym: nibble = q + 8, q in [-8, 7] (exact in fp16).
        he = esimd::convert<fp16>(esimd::convert<int16_t>(raw32 >> uint8_t(4)) - int16_t(8));
        ho = esimd::convert<fp16>(esimd::convert<int16_t>(raw32 & uint8_t(0xF)) - int16_t(8));
    }
    esimd_simd<bf16, 32> be = esimd::convert<bf16>(esimd::convert<float>(he) * sv);
    esimd_simd<bf16, 32> bo = esimd::convert<bf16>(esimd::convert<float>(ho) * sv);
    esimd_simd<uint16_t, 32> ue = be.template bit_cast_view<uint16_t>();
    esimd_simd<uint16_t, 32> uo = bo.template bit_cast_view<uint16_t>();
    return esimd::convert<uint32_t>(ue) | (esimd::convert<uint32_t>(uo) << 16);
}

inline int choose_swizzle(int grid_m, int grid_n) noexcept {
    if (grid_m * grid_n >= 32 && grid_n >= 8) {
        if (grid_m % 4 == 0) return 4;
        if (grid_m % 2 == 0) return 2;
    }
    return 1;
}

// =========================================================================
// 1. 128x128 BK=64 WG=32 GRF256 Pipelined Split-Barrier NF4 GEMM (16 KB SLM)
//    - 2 WGs/Xe-Core (64 HW threads) + 96 KB L1 cache!
//    - Pipelined next-K-tile A/W prefetch overlapped with XMX dpasw compute.
//    - Covers arbitrary M and N when Guarded=true.
// =========================================================================
template <QuantKind Kind, bool ScaleBf16, bool Guarded>
SYCL_ESIMD_FUNCTION inline void esimd_nf4_gemm_128x128_body(
    sycl::nd_item<1> it,
    const bf16* A,
    const uint8_t* W,
    const void* S,
    bf16* C,
    int M,
    int N,
    int K,
    int grid_n,
    int swizzle) {
        constexpr int kBM = 128;
        constexpr int kBN = 128;
        constexpr int kDpasK = 16;
        constexpr int kBNtiles = kBN / 8;                    // 16
        constexpr int kBOpBytes = 256;                       // 16 * 8 * 2
        constexpr int kABufBytes = kBM * kDpasK * 2;         // 4096
        constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 4096
        constexpr int kStageBytes = kABufBytes + kBBufBytes; // 8192
        constexpr int kSlmBytes = 2 * kStageBytes;           // 16384 (16 KB)

        esimd::slm_init<kSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int swz_band = swizzle * grid_n;
        const int bm = (swizzle == 1)
                           ? (gid / grid_n)
                           : ((gid / swz_band) * swizzle + (gid % swz_band) % swizzle);
        const int bn = (swizzle == 1)
                           ? (gid % grid_n)
                           : ((gid % swz_band) / swizzle);

        // 8 (M) x 4 (N) -> each thread computes 16 rows x 32 cols = 2x4 dpasw<8,8>
        const int tid_m = tid >> 2;    // 0..7
        const int tid_n = tid & 3;     // 0..3
        const int lane_half = tid & 1; // 0..1 (adjacent threads share tid_m for dpasw)

        const int a_read_off0 = tid_m * 512 + lane_half * 128;
        const int a_read_off1 = tid_m * 512 + 256 + lane_half * 128;
        const int b_read_off_base = kABufBytes + (tid_n * 4) * kBOpBytes;

        const int a_row_base = bm * kBM + tid * 4;
        const int a_slm_store_off = tid * 128;

        const int b_ntile = tid >> 1;  // 0..15
        const int b_half = tid & 1;    // 0..1
        const int b_col0 = bn * kBN + b_ntile * 8 + b_half * 4;
        const int b_slm_tile_base = kABufBytes + b_ntile * kBOpBytes + b_half * 16;

        const size_t k_stride = static_cast<size_t>(K);
        const size_t half_k = static_cast<size_t>(K >> 1);
        const size_t num_groups = static_cast<size_t>(K >> 6);
        const int nk = K >> 6;

        auto clamp_m = [&](int r) SYCL_ESIMD_FUNCTION {
            if constexpr (Guarded) return (r < M) ? r : (M - 1);
            else return r;
        };
        auto clamp_n = [&](int c) SYCL_ESIMD_FUNCTION {
            if constexpr (Guarded) return (c < N) ? c : (N - 1);
            else return c;
        };

        const uint16_t* a_ptr0 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 0)) * k_stride;
        const uint16_t* a_ptr1 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 1)) * k_stride;
        const uint16_t* a_ptr2 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 2)) * k_stride;
        const uint16_t* a_ptr3 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 3)) * k_stride;

        const int gn0 = clamp_n(b_col0 + 0);
        const int gn1 = clamp_n(b_col0 + 1);
        const int gn2 = clamp_n(b_col0 + 2);
        const int gn3 = clamp_n(b_col0 + 3);

        const uint8_t* w_ptr0 = W + static_cast<size_t>(gn0) * half_k;
        const uint8_t* w_ptr1 = W + static_cast<size_t>(gn1) * half_k;
        const uint8_t* w_ptr2 = W + static_cast<size_t>(gn2) * half_k;
        const uint8_t* w_ptr3 = W + static_cast<size_t>(gn3) * half_k;

        const size_t s_row0 = static_cast<size_t>(gn0) * num_groups;
        const size_t s_row1 = static_cast<size_t>(gn1) * num_groups;
        const size_t s_row2 = static_cast<size_t>(gn2) * num_groups;
        const size_t s_row3 = static_cast<size_t>(gn3) * num_groups;

        constexpr esimd::properties props_a{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<uint16_t, 64> a0, a1, a2, a3;
        esimd_simd<uint8_t, 32> w0, w1, w2, w3;
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;

        esimd_simd<uint16_t, 64> na0, na1, na2, na3;
        esimd_simd<uint8_t, 32> nw0, nw1, nw2, nw3;
        float nsc0 = 0.0f, nsc1 = 0.0f, nsc2 = 0.0f, nsc3 = 0.0f;

        auto load_a = [&](int kt, esimd_simd<uint16_t, 64>& d0, esimd_simd<uint16_t, 64>& d1,
                          esimd_simd<uint16_t, 64>& d2, esimd_simd<uint16_t, 64>& d3) SYCL_ESIMD_FUNCTION {
            const size_t k_off = static_cast<size_t>(kt) << 6;
            d0 = esimd::block_load<uint16_t, 64>(a_ptr0 + k_off, props_a);
            d1 = esimd::block_load<uint16_t, 64>(a_ptr1 + k_off, props_a);
            d2 = esimd::block_load<uint16_t, 64>(a_ptr2 + k_off, props_a);
            d3 = esimd::block_load<uint16_t, 64>(a_ptr3 + k_off, props_a);
        };
        auto load_w = [&](int kt, esimd_simd<uint8_t, 32>& d0, esimd_simd<uint8_t, 32>& d1,
                          esimd_simd<uint8_t, 32>& d2, esimd_simd<uint8_t, 32>& d3,
                          float& c0, float& c1, float& c2, float& c3) SYCL_ESIMD_FUNCTION {
            const size_t b_off = static_cast<size_t>(kt) << 5;
            auto u0 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr0 + b_off), props_w);
            auto u1 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr1 + b_off), props_w);
            auto u2 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr2 + b_off), props_w);
            auto u3 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr3 + b_off), props_w);
            d0 = u0.template bit_cast_view<uint8_t>().read();
            d1 = u1.template bit_cast_view<uint8_t>().read();
            d2 = u2.template bit_cast_view<uint8_t>().read();
            d3 = u3.template bit_cast_view<uint8_t>().read();
            c0 = load_scale_scalar<ScaleBf16>(S, s_row0 + kt);
            c1 = load_scale_scalar<ScaleBf16>(S, s_row1 + kt);
            c2 = load_scale_scalar<ScaleBf16>(S, s_row2 + kt);
            c3 = load_scale_scalar<ScaleBf16>(S, s_row3 + kt);
        };

        auto store_k16 = [&](int buf, int ks) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStageBytes;
            const int ak_off = ks * 16;
            esimd_simd<uint16_t, 64> ak;
            ak.template select<16, 1>(0)  = a0.template select<16, 1>(ak_off);
            ak.template select<16, 1>(16) = a1.template select<16, 1>(ak_off);
            ak.template select<16, 1>(32) = a2.template select<16, 1>(ak_off);
            ak.template select<16, 1>(48) = a3.template select<16, 1>(ak_off);
            esimd::slm_block_store<uint16_t, 64>(base + a_slm_store_off, ak);

            const int wb_off = ks * 8;
            esimd_simd<uint8_t, 32> raw32;
            raw32.template select<8, 1>(0)  = w0.template select<8, 1>(wb_off);
            raw32.template select<8, 1>(8)  = w1.template select<8, 1>(wb_off);
            raw32.template select<8, 1>(16) = w2.template select<8, 1>(wb_off);
            raw32.template select<8, 1>(24) = w3.template select<8, 1>(wb_off);

            esimd_simd<uint32_t, 32> p32 = dequant_32bytes_to_bf16_pairs<Kind>(raw32, sc0, sc1, sc2, sc3);
            const int b_slm = base + b_slm_tile_base;
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                esimd_simd<uint32_t, 4> four = p32.template select<4, 8>(kp).read();
                esimd::slm_block_store<uint32_t, 4>(b_slm + kp * 32, four);
            }
        };

        esimd_simd<float, 64> acc00(0.0f), acc01(0.0f), acc02(0.0f), acc03(0.0f);
        esimd_simd<float, 64> acc10(0.0f), acc11(0.0f), acc12(0.0f), acc13(0.0f);
        esimd_simd<bf16, 64> sa0, sa1;
        esimd_simd<bf16, 128> sb0, sb1, sb2, sb3;

        auto load_slm_ops = [&](int buf) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStageBytes;
            sa0 = esimd::slm_block_load<bf16, 64>(base + a_read_off0);
            sa1 = esimd::slm_block_load<bf16, 64>(base + a_read_off1);
            sb0 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 0 * kBOpBytes);
            sb1 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 1 * kBOpBytes);
            sb2 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 2 * kBOpBytes);
            sb3 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 3 * kBOpBytes);
        };

        auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
            acc00 = esimd::xmx::dpasw<8, 8, float>(acc00, sb0, sa0);
            acc10 = esimd::xmx::dpasw<8, 8, float>(acc10, sb0, sa1);
            acc01 = esimd::xmx::dpasw<8, 8, float>(acc01, sb1, sa0);
            acc11 = esimd::xmx::dpasw<8, 8, float>(acc11, sb1, sa1);
            acc02 = esimd::xmx::dpasw<8, 8, float>(acc02, sb2, sa0);
            acc12 = esimd::xmx::dpasw<8, 8, float>(acc12, sb2, sa1);
            acc03 = esimd::xmx::dpasw<8, 8, float>(acc03, sb3, sa0);
            acc13 = esimd::xmx::dpasw<8, 8, float>(acc13, sb3, sa1);
        };

        load_a(0, a0, a1, a2, a3);
        load_w(0, w0, w1, w2, w3, sc0, sc1, sc2, sc3);
        store_k16(0, 0);
        slm_fence_group();
        esimd::barrier();
        load_slm_ops(0);
        store_k16(1, 1);
        slm_fence_group();
        sbar_signal();

        for (int kt = 0; kt < nk; ++kt) {
            compute_ops();
            if (kt + 1 < nk) load_a(kt + 1, na0, na1, na2, na3);
            sbar_wait();
            load_slm_ops(1);
            store_k16(0, 2);
            slm_fence_group();
            sbar_signal();

            compute_ops();
            if (kt + 1 < nk) load_w(kt + 1, nw0, nw1, nw2, nw3, nsc0, nsc1, nsc2, nsc3);
            sbar_wait();
            load_slm_ops(0);
            store_k16(1, 3);
            slm_fence_group();
            sbar_signal();

            compute_ops();
            if (kt + 1 < nk) {
                a0 = na0; a1 = na1; a2 = na2; a3 = na3;
                w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
                sc0 = nsc0; sc1 = nsc1; sc2 = nsc2; sc3 = nsc3;
            }
            sbar_wait();
            load_slm_ops(1);
            if (kt + 1 < nk) {
                store_k16(0, 0);
                slm_fence_group();
                sbar_signal();
                compute_ops();
                sbar_wait();
                load_slm_ops(0);
                store_k16(1, 1);
                slm_fence_group();
                sbar_signal();
            } else {
                compute_ops();
            }
        }

        const int row0 = bm * kBM + tid_m * 16;
        const int col0 = bn * kBN + tid_n * 32;
        if constexpr (Guarded) {
            if (col0 >= N) return;
        }
        constexpr esimd::properties props_st64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::write_back>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};

        auto store_block8 = [&](int r_base,
                                esimd_simd<float, 64>& c0, esimd_simd<float, 64>& c1,
                                esimd_simd<float, 64>& c2, esimd_simd<float, 64>& c3) SYCL_ESIMD_FUNCTION {
            const bool aligned_vec_store = ((N & 7) == 0) && (col0 + 32 <= N);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int r = r_base + m;
                if constexpr (Guarded) {
                    if (r >= M) continue;
                }
                esimd_simd<bf16, 32> out32;
                out32.template select<8, 1>(0)  = esimd::convert<bf16>(c0.template select<8, 1>(m * 8).read());
                out32.template select<8, 1>(8)  = esimd::convert<bf16>(c1.template select<8, 1>(m * 8).read());
                out32.template select<8, 1>(16) = esimd::convert<bf16>(c2.template select<8, 1>(m * 8).read());
                out32.template select<8, 1>(24) = esimd::convert<bf16>(c3.template select<8, 1>(m * 8).read());
                if constexpr (Guarded) {
                    if (aligned_vec_store) {
                        esimd::block_store<bf16, 32>(C + static_cast<size_t>(r) * N + col0, out32);
                    } else {
                        for (int j = 0; j < 32 && col0 + j < N; ++j) {
                            C[static_cast<size_t>(r) * N + col0 + j] = out32[j];
                        }
                    }
                } else {
                    esimd::block_store<bf16, 32>(C + static_cast<size_t>(r) * N + col0, out32, props_st64);
                }
            }
        };
        store_block8(row0,     acc00, acc01, acc02, acc03);
        store_block8(row0 + 8, acc10, acc11, acc12, acc13);
}

template <QuantKind Kind, bool ScaleBf16>
struct Esimd4BitGemm128x128GuardedKernel {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    bf16* C;
    int M;
    int N;
    int K;
    int grid_n;
    int swizzle;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_nf4_gemm_128x128_body<Kind, ScaleBf16, true>(it, A, W, S, C, M, N, K, grid_n, swizzle);
    }
};

template <QuantKind Kind, bool ScaleBf16>
struct Esimd4BitGemm128x128UnguardedKernel {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    bf16* C;
    int N;
    int K;
    int grid_n;
    int swizzle;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_nf4_gemm_128x128_body<Kind, ScaleBf16, false>(it, A, W, S, C, 0, N, K, grid_n, swizzle);
    }
};

// =========================================================================
// 2. 128x256 BK=64 WG=32 GRF256 Split-Barrier NF4 GEMM (24 KB SLM)
//    - FusedSwiglu=false: standard GEMM (N % 256 == 0, 128x256 output tile).
//    - FusedSwiglu=true : fused Gate+Up+SwiGLU (N == ff_dim, ff_dim % 128 == 0,
//      loads 128 gate cols + 128 matching up cols, shares A in SLM, fuses
//      SiLU(gate) * up in GRF, writes 128x128 output tile).
// =========================================================================
template <QuantKind Kind, bool ScaleBf16, bool GuardM, bool FusedSwiglu>
SYCL_ESIMD_FUNCTION inline void esimd_nf4_gemm_128x256_body(
    sycl::nd_item<1> it,
    const bf16* A,
    const uint8_t* W,
    const void* S,
    bf16* C,
    int M,
    int N,
    int K,
    int grid_n,
    int swizzle) {
        constexpr int kBM = 128;
        constexpr int kBN = 256;
        constexpr int kDpasK = 16;
        constexpr int kBNtiles = kBN / 8;                    // 32
        constexpr int kBOpBytes = 256;
        constexpr int kABufBytes = kBM * kDpasK * 2;         // 4096
        constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 8192
        constexpr int kStageBytes = kABufBytes + kBBufBytes; // 12288
        constexpr int kSlmBytes = 2 * kStageBytes;           // 24576 (24 KB)

        esimd::slm_init<kSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int swz_band = swizzle * grid_n;
        const int bm = (swizzle == 1)
                           ? (gid / grid_n)
                           : ((gid / swz_band) * swizzle + (gid % swz_band) % swizzle);
        const int bn = (swizzle == 1)
                           ? (gid % grid_n)
                           : ((gid % swz_band) / swizzle);

        const int tid_m = tid >> 3;    // 0..3 -> 32 rows
        const int tid_n = tid & 7;     // 0..7 -> 32 cols (standard) or 16 gate + 16 up cols (SwiGLU)
        const int lane_half = tid & 1; // 0..1

        const int a_read_base = tid_m * 1024 + lane_half * 128;
        const int b_read_off_base = FusedSwiglu
            ? (kABufBytes + (tid_n * 2) * kBOpBytes)
            : (kABufBytes + (tid_n * 4) * kBOpBytes);

        const int a_row_base = bm * kBM + tid * 4;
        const int a_slm_store_off = tid * 128;

        const int b_ntile = tid; // 0..31
        const int b_col0 = FusedSwiglu
            ? ((b_ntile < 16) ? (bn * 128 + b_ntile * 8) : (N + bn * 128 + (b_ntile - 16) * 8))
            : (bn * kBN + b_ntile * 8);
        const int b_slm_tile_base = kABufBytes + b_ntile * kBOpBytes;

        const size_t k_stride = static_cast<size_t>(K);
        const size_t half_k = static_cast<size_t>(K >> 1);
        const size_t num_groups = static_cast<size_t>(K >> 6);
        const int nk = K >> 6;

        auto clamp_m = [&](int r) SYCL_ESIMD_FUNCTION {
            if constexpr (GuardM) return (r < M) ? r : (M - 1);
            else return r;
        };

        const uint16_t* a_ptr0 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 0)) * k_stride;
        const uint16_t* a_ptr1 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 1)) * k_stride;
        const uint16_t* a_ptr2 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 2)) * k_stride;
        const uint16_t* a_ptr3 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 3)) * k_stride;

        const uint8_t* w_base = W + static_cast<size_t>(b_col0) * half_k;
        const size_t s_base = static_cast<size_t>(b_col0) * num_groups;

        constexpr esimd::properties props_a{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<uint16_t, 64> a0, a1, a2, a3;
        esimd_simd<uint8_t, 32> wr[8];
        float sc[8];

        auto load_tile = [&](int kt) SYCL_ESIMD_FUNCTION {
            const size_t k_off = static_cast<size_t>(kt) << 6;
            a0 = esimd::block_load<uint16_t, 64>(a_ptr0 + k_off, props_a);
            a1 = esimd::block_load<uint16_t, 64>(a_ptr1 + k_off, props_a);
            a2 = esimd::block_load<uint16_t, 64>(a_ptr2 + k_off, props_a);
            a3 = esimd::block_load<uint16_t, 64>(a_ptr3 + k_off, props_a);
            const size_t b_off = static_cast<size_t>(kt) << 5;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                auto u = esimd::block_load<uint32_t, 8>(
                    reinterpret_cast<const uint32_t*>(w_base + static_cast<size_t>(c) * half_k + b_off), props_w);
                wr[c] = u.template bit_cast_view<uint8_t>().read();
                sc[c] = load_scale_scalar<ScaleBf16>(S, s_base + static_cast<size_t>(c) * num_groups + kt);
            }
        };

        auto store_k16 = [&](int buf, int ks) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStageBytes;
            const int ak_off = ks * 16;
            esimd_simd<uint16_t, 64> ak;
            ak.template select<16, 1>(0)  = a0.template select<16, 1>(ak_off);
            ak.template select<16, 1>(16) = a1.template select<16, 1>(ak_off);
            ak.template select<16, 1>(32) = a2.template select<16, 1>(ak_off);
            ak.template select<16, 1>(48) = a3.template select<16, 1>(ak_off);
            esimd::slm_block_store<uint16_t, 64>(base + a_slm_store_off, ak);

            const int wb_off = ks * 8;
            const int b_slm = base + b_slm_tile_base;
            esimd_simd<uint8_t, 32> r_lo, r_hi;
            r_lo.template select<8, 1>(0)  = wr[0].template select<8, 1>(wb_off);
            r_lo.template select<8, 1>(8)  = wr[1].template select<8, 1>(wb_off);
            r_lo.template select<8, 1>(16) = wr[2].template select<8, 1>(wb_off);
            r_lo.template select<8, 1>(24) = wr[3].template select<8, 1>(wb_off);
            r_hi.template select<8, 1>(0)  = wr[4].template select<8, 1>(wb_off);
            r_hi.template select<8, 1>(8)  = wr[5].template select<8, 1>(wb_off);
            r_hi.template select<8, 1>(16) = wr[6].template select<8, 1>(wb_off);
            r_hi.template select<8, 1>(24) = wr[7].template select<8, 1>(wb_off);

            esimd_simd<uint32_t, 32> p_lo = dequant_32bytes_to_bf16_pairs<Kind>(r_lo, sc[0], sc[1], sc[2], sc[3]);
            esimd_simd<uint32_t, 32> p_hi = dequant_32bytes_to_bf16_pairs<Kind>(r_hi, sc[4], sc[5], sc[6], sc[7]);
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                esimd_simd<uint32_t, 8> eight;
                eight.template select<4, 1>(0) = p_lo.template select<4, 8>(kp).read();
                eight.template select<4, 1>(4) = p_hi.template select<4, 8>(kp).read();
                esimd::slm_block_store<uint32_t, 8>(b_slm + kp * 32, eight);
            }
        };

        esimd_simd<float, 64> acc[4][4];
#pragma unroll
        for (int h = 0; h < 4; ++h)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;

        esimd_simd<bf16, 64> sa0, sa1, sa2, sa3;
        esimd_simd<bf16, 128> sb0, sb1, sb2, sb3;

        auto load_slm_ops = [&](int buf) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStageBytes;
            sa0 = esimd::slm_block_load<bf16, 64>(base + a_read_base + 0);
            sa1 = esimd::slm_block_load<bf16, 64>(base + a_read_base + 256);
            sa2 = esimd::slm_block_load<bf16, 64>(base + a_read_base + 512);
            sa3 = esimd::slm_block_load<bf16, 64>(base + a_read_base + 768);
            sb0 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 0 * kBOpBytes);
            sb1 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 1 * kBOpBytes);
            if constexpr (FusedSwiglu) {
                sb2 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 16 * kBOpBytes);
                sb3 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 17 * kBOpBytes);
            } else {
                sb2 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 2 * kBOpBytes);
                sb3 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 3 * kBOpBytes);
            }
        };

        auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
            acc[3][0] = esimd::xmx::dpasw<8, 8, float>(acc[3][0], sb0, sa3);
            acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], sb1, sa0);
            acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], sb1, sa1);
            acc[2][1] = esimd::xmx::dpasw<8, 8, float>(acc[2][1], sb1, sa2);
            acc[3][1] = esimd::xmx::dpasw<8, 8, float>(acc[3][1], sb1, sa3);
            acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], sb0, sa0);
            acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], sb0, sa1);
            acc[2][0] = esimd::xmx::dpasw<8, 8, float>(acc[2][0], sb0, sa2);

            acc[3][2] = esimd::xmx::dpasw<8, 8, float>(acc[3][2], sb2, sa3);
            acc[0][3] = esimd::xmx::dpasw<8, 8, float>(acc[0][3], sb3, sa0);
            acc[1][3] = esimd::xmx::dpasw<8, 8, float>(acc[1][3], sb3, sa1);
            acc[2][3] = esimd::xmx::dpasw<8, 8, float>(acc[2][3], sb3, sa2);
            acc[3][3] = esimd::xmx::dpasw<8, 8, float>(acc[3][3], sb3, sa3);
            acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], sb2, sa0);
            acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], sb2, sa1);
            acc[2][2] = esimd::xmx::dpasw<8, 8, float>(acc[2][2], sb2, sa2);
        };

        load_tile(0);
        store_k16(0, 0);
        slm_fence_group();
        esimd::barrier();
        load_slm_ops(0);
        store_k16(1, 1);
        slm_fence_group();
        sbar_signal();

        for (int kt = 0; kt < nk; ++kt) {
            compute_ops();
            sbar_wait();
            load_slm_ops(1);
            store_k16(0, 2);
            slm_fence_group();
            sbar_signal();

            compute_ops();
            sbar_wait();
            load_slm_ops(0);
            store_k16(1, 3);
            slm_fence_group();
            sbar_signal();

            compute_ops();
            if (kt + 1 < nk) load_tile(kt + 1);
            sbar_wait();
            load_slm_ops(1);
            if (kt + 1 < nk) {
                store_k16(0, 0);
                slm_fence_group();
                sbar_signal();
                compute_ops();
                sbar_wait();
                load_slm_ops(0);
                store_k16(1, 1);
                slm_fence_group();
                sbar_signal();
            } else {
                compute_ops();
            }
        }

        const int row0 = bm * kBM + tid_m * 32;
        if constexpr (FusedSwiglu) {
            const int col0 = bn * 128 + tid_n * 16;
            constexpr esimd::properties props_st32{
                esimd::alignment<32>,
                esimd::cache_hint_L1<esimd::cache_hint::write_back>,
                esimd::cache_hint_L2<esimd::cache_hint::write_back>};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int r = row0 + h * 8 + m;
                    if constexpr (GuardM) {
                        if (r >= M) continue;
                    }
                    esimd_simd<float, 8> g0 = acc[h][0].template select<8, 1>(m * 8).read();
                    esimd_simd<float, 8> g1 = acc[h][1].template select<8, 1>(m * 8).read();
                    esimd_simd<float, 8> u0 = acc[h][2].template select<8, 1>(m * 8).read();
                    esimd_simd<float, 8> u1 = acc[h][3].template select<8, 1>(m * 8).read();
                    esimd_simd<float, 8> y0 = (g0 / (1.0f + esimd::exp(-g0))) * u0;
                    esimd_simd<float, 8> y1 = (g1 / (1.0f + esimd::exp(-g1))) * u1;
                    esimd_simd<bf16, 16> out16;
                    out16.template select<8, 1>(0) = esimd::convert<bf16>(y0);
                    out16.template select<8, 1>(8) = esimd::convert<bf16>(y1);
                    esimd::block_store<bf16, 16>(C + static_cast<size_t>(r) * N + col0, out16, props_st32);
                }
            }
        } else {
            const int col0 = bn * kBN + tid_n * 32;
            constexpr esimd::properties props_st64{
                esimd::alignment<64>,
                esimd::cache_hint_L1<esimd::cache_hint::write_back>,
                esimd::cache_hint_L2<esimd::cache_hint::write_back>};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int r = row0 + h * 8 + m;
                    if constexpr (GuardM) {
                        if (r >= M) continue;
                    }
                    esimd_simd<bf16, 32> out32;
                    out32.template select<8, 1>(0)  = esimd::convert<bf16>(acc[h][0].template select<8, 1>(m * 8).read());
                    out32.template select<8, 1>(8)  = esimd::convert<bf16>(acc[h][1].template select<8, 1>(m * 8).read());
                    out32.template select<8, 1>(16) = esimd::convert<bf16>(acc[h][2].template select<8, 1>(m * 8).read());
                    out32.template select<8, 1>(24) = esimd::convert<bf16>(acc[h][3].template select<8, 1>(m * 8).read());
                    esimd::block_store<bf16, 32>(C + static_cast<size_t>(r) * N + col0, out32, props_st64);
                }
            }
        }
}

template <QuantKind Kind, bool ScaleBf16, bool FusedSwiglu = false>
struct Esimd4BitGemm128x256GuardedKernel {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    bf16* C;
    int M;
    int N;
    int K;
    int grid_n;
    int swizzle;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_nf4_gemm_128x256_body<Kind, ScaleBf16, true, FusedSwiglu>(it, A, W, S, C, M, N, K, grid_n, swizzle);
    }
};

template <QuantKind Kind, bool ScaleBf16, bool FusedSwiglu = false>
struct Esimd4BitGemm128x256UnguardedKernel {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    bf16* C;
    int N;
    int K;
    int grid_n;
    int swizzle;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_nf4_gemm_128x256_body<Kind, ScaleBf16, false, FusedSwiglu>(it, A, W, S, C, 0, N, K, grid_n, swizzle);
    }
};

// =========================================================================
// 3. 64x128 BK=64 WG=32 GRF256 Split-Barrier NF4 GEMM (12 KB SLM, M <= 64)
//    - Fast path for short prompts (e.g. M=9..64) and small VL tail chunks.
// =========================================================================
template <QuantKind Kind, bool ScaleBf16, bool Guarded>
SYCL_ESIMD_FUNCTION inline void esimd_nf4_gemm_64x128_body(
    sycl::nd_item<1> it,
    const bf16* A,
    const uint8_t* W,
    const void* S,
    bf16* C,
    int M,
    int N,
    int K,
    int grid_n) {
        constexpr int kBM = 64;
        constexpr int kBN = 128;
        constexpr int kDpasK = 16;
        constexpr int kBNtiles = kBN / 8;                    // 16
        constexpr int kBOpBytes = 256;
        constexpr int kABufBytes = kBM * kDpasK * 2;         // 2048
        constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 4096
        constexpr int kStageBytes = kABufBytes + kBBufBytes; // 6144
        constexpr int kSlmBytes = 2 * kStageBytes;           // 12288 (12 KB)

        esimd::slm_init<kSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int bm = gid / grid_n;
        const int bn = gid % grid_n;

        const int tid_m = tid >> 3;    // 0..3 -> 16 rows
        const int tid_n = tid & 7;     // 0..7 -> 16 cols
        const int lane_half = tid & 1; // 0..1

        const int a_read_off0 = tid_m * 512 + lane_half * 128;
        const int a_read_off1 = tid_m * 512 + 256 + lane_half * 128;
        const int b_read_off_base = kABufBytes + (tid_n * 2) * kBOpBytes;

        const int a_row_base = bm * kBM + tid * 2;
        const int a_slm_store_off = tid * 64;

        const int b_ntile = tid >> 1;
        const int b_half = tid & 1;
        const int b_col0 = bn * kBN + b_ntile * 8 + b_half * 4;
        const int b_slm_tile_base = kABufBytes + b_ntile * kBOpBytes + b_half * 16;

        const size_t k_stride = static_cast<size_t>(K);
        const size_t half_k = static_cast<size_t>(K >> 1);
        const size_t num_groups = static_cast<size_t>(K >> 6);
        const int nk = K >> 6;

        auto clamp_m = [&](int r) SYCL_ESIMD_FUNCTION {
            if constexpr (Guarded) return (r < M) ? r : (M - 1);
            else return r;
        };
        auto clamp_n = [&](int c) SYCL_ESIMD_FUNCTION {
            if constexpr (Guarded) return (c < N) ? c : (N - 1);
            else return c;
        };

        const uint16_t* a_ptr0 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 0)) * k_stride;
        const uint16_t* a_ptr1 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 1)) * k_stride;

        const int gn0 = clamp_n(b_col0 + 0);
        const int gn1 = clamp_n(b_col0 + 1);
        const int gn2 = clamp_n(b_col0 + 2);
        const int gn3 = clamp_n(b_col0 + 3);

        const uint8_t* w_ptr0 = W + static_cast<size_t>(gn0) * half_k;
        const uint8_t* w_ptr1 = W + static_cast<size_t>(gn1) * half_k;
        const uint8_t* w_ptr2 = W + static_cast<size_t>(gn2) * half_k;
        const uint8_t* w_ptr3 = W + static_cast<size_t>(gn3) * half_k;

        const size_t s_row0 = static_cast<size_t>(gn0) * num_groups;
        const size_t s_row1 = static_cast<size_t>(gn1) * num_groups;
        const size_t s_row2 = static_cast<size_t>(gn2) * num_groups;
        const size_t s_row3 = static_cast<size_t>(gn3) * num_groups;

        constexpr esimd::properties props_a{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<uint16_t, 64> a0, a1;
        esimd_simd<uint8_t, 32> w0, w1, w2, w3;
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;

        auto load_tile = [&](int kt) SYCL_ESIMD_FUNCTION {
            const size_t k_off = static_cast<size_t>(kt) << 6;
            a0 = esimd::block_load<uint16_t, 64>(a_ptr0 + k_off, props_a);
            a1 = esimd::block_load<uint16_t, 64>(a_ptr1 + k_off, props_a);
            const size_t b_off = static_cast<size_t>(kt) << 5;
            auto u0 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr0 + b_off), props_w);
            auto u1 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr1 + b_off), props_w);
            auto u2 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr2 + b_off), props_w);
            auto u3 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr3 + b_off), props_w);
            w0 = u0.template bit_cast_view<uint8_t>().read();
            w1 = u1.template bit_cast_view<uint8_t>().read();
            w2 = u2.template bit_cast_view<uint8_t>().read();
            w3 = u3.template bit_cast_view<uint8_t>().read();
            sc0 = load_scale_scalar<ScaleBf16>(S, s_row0 + kt);
            sc1 = load_scale_scalar<ScaleBf16>(S, s_row1 + kt);
            sc2 = load_scale_scalar<ScaleBf16>(S, s_row2 + kt);
            sc3 = load_scale_scalar<ScaleBf16>(S, s_row3 + kt);
        };

        auto store_k16 = [&](int buf, int ks) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStageBytes;
            const int ak_off = ks * 16;
            esimd_simd<uint16_t, 32> ak;
            ak.template select<16, 1>(0)  = a0.template select<16, 1>(ak_off);
            ak.template select<16, 1>(16) = a1.template select<16, 1>(ak_off);
            esimd::slm_block_store<uint16_t, 32>(base + a_slm_store_off, ak);

            const int wb_off = ks * 8;
            esimd_simd<uint8_t, 32> raw32;
            raw32.template select<8, 1>(0)  = w0.template select<8, 1>(wb_off);
            raw32.template select<8, 1>(8)  = w1.template select<8, 1>(wb_off);
            raw32.template select<8, 1>(16) = w2.template select<8, 1>(wb_off);
            raw32.template select<8, 1>(24) = w3.template select<8, 1>(wb_off);

            esimd_simd<uint32_t, 32> p32 = dequant_32bytes_to_bf16_pairs<Kind>(raw32, sc0, sc1, sc2, sc3);
            const int b_slm = base + b_slm_tile_base;
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                esimd_simd<uint32_t, 4> four = p32.template select<4, 8>(kp).read();
                esimd::slm_block_store<uint32_t, 4>(b_slm + kp * 32, four);
            }
        };

        esimd_simd<float, 64> acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);
        esimd_simd<bf16, 64> sa0, sa1;
        esimd_simd<bf16, 128> sb0, sb1;

        auto load_slm_ops = [&](int buf) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStageBytes;
            sa0 = esimd::slm_block_load<bf16, 64>(base + a_read_off0);
            sa1 = esimd::slm_block_load<bf16, 64>(base + a_read_off1);
            sb0 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 0 * kBOpBytes);
            sb1 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 1 * kBOpBytes);
        };
        auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
            acc00 = esimd::xmx::dpasw<8, 8, float>(acc00, sb0, sa0);
            acc10 = esimd::xmx::dpasw<8, 8, float>(acc10, sb0, sa1);
            acc01 = esimd::xmx::dpasw<8, 8, float>(acc01, sb1, sa0);
            acc11 = esimd::xmx::dpasw<8, 8, float>(acc11, sb1, sa1);
        };

        load_tile(0);
        store_k16(0, 0);
        slm_fence_group();
        esimd::barrier();
        load_slm_ops(0);
        store_k16(1, 1);
        slm_fence_group();
        sbar_signal();

        for (int kt = 0; kt < nk; ++kt) {
            compute_ops();
            sbar_wait();
            load_slm_ops(1);
            store_k16(0, 2);
            slm_fence_group();
            sbar_signal();

            compute_ops();
            sbar_wait();
            load_slm_ops(0);
            store_k16(1, 3);
            slm_fence_group();
            sbar_signal();

            compute_ops();
            if (kt + 1 < nk) load_tile(kt + 1);
            sbar_wait();
            load_slm_ops(1);
            if (kt + 1 < nk) {
                store_k16(0, 0);
                slm_fence_group();
                sbar_signal();
                compute_ops();
                sbar_wait();
                load_slm_ops(0);
                store_k16(1, 1);
                slm_fence_group();
                sbar_signal();
            } else {
                compute_ops();
            }
        }

        const int row0 = bm * kBM + tid_m * 16;
        const int col0 = bn * kBN + tid_n * 16;
        if constexpr (Guarded) {
            if (col0 >= N) return;
        }
        auto store_block8 = [&](int r_base, esimd_simd<float, 64>& c0, esimd_simd<float, 64>& c1) SYCL_ESIMD_FUNCTION {
            const bool aligned_vec_store = ((N & 7) == 0) && (col0 + 16 <= N);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int r = r_base + m;
                if constexpr (Guarded) {
                    if (r >= M) continue;
                }
                esimd_simd<bf16, 16> out16;
                out16.template select<8, 1>(0) = esimd::convert<bf16>(c0.template select<8, 1>(m * 8).read());
                out16.template select<8, 1>(8) = esimd::convert<bf16>(c1.template select<8, 1>(m * 8).read());
                if constexpr (Guarded) {
                    if (aligned_vec_store) {
                        esimd::block_store<bf16, 16>(C + static_cast<size_t>(r) * N + col0, out16);
                    } else {
                        for (int j = 0; j < 16 && col0 + j < N; ++j) {
                            C[static_cast<size_t>(r) * N + col0 + j] = out16[j];
                        }
                    }
                } else {
                    esimd::block_store<bf16, 16>(C + static_cast<size_t>(r) * N + col0, out16);
                }
            }
        };
        store_block8(row0,     acc00, acc01);
        store_block8(row0 + 8, acc10, acc11);
}

template <QuantKind Kind, bool ScaleBf16>
struct Esimd4BitGemm64x128GuardedKernel {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    bf16* C;
    int M;
    int N;
    int K;
    int grid_n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_nf4_gemm_64x128_body<Kind, ScaleBf16, true>(it, A, W, S, C, M, N, K, grid_n);
    }
};

template <QuantKind Kind, bool ScaleBf16>
struct Esimd4BitGemm64x128UnguardedKernel {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    bf16* C;
    int N;
    int K;
    int grid_n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_nf4_gemm_64x128_body<Kind, ScaleBf16, false>(it, A, W, S, C, 0, N, K, grid_n);
    }
};

// =========================================================================
// 4. Cooperative-SLM 16x128 BK=128 4-bit XMX dpas GEMM (+ Fused SwiGLU)
//    - Designed for DFlash-2 verify (M=5..16), small-batch decode, and lm_head.
//    - Loads A[16,128] once into 4 KB SLM shared across 16 threads (128 cols/WG).
//    - Streams W with 64B (K=128) L1::streaming, L2::uncached loads.
//    - Uses magic-bias INT4Sym dequant (bf16(0x4300|nib) - 136.0f, exact!).
// =========================================================================
template <QuantKind Kind, bool ScaleBf16, bool FusedSwiglu>
struct Esimd4BitGemm16x128Kernel {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    bf16* C;
    int M;
    int N; // output width (ff_dim when FusedSwiglu=true)
    int K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        static constexpr int kBN = 128;
        static constexpr int kWg = 16;      // 16 threads x 8 cols = 128 cols/WG
        static constexpr int kBK = 128;
        static constexpr int kKSlices = 8;  // 8 x K=16 slices
        static constexpr int kASlmBytes = 16 * kBK * 2; // 4096 B
        esimd::slm_init<kASlmBytes>();

        const int lid = static_cast<int>(it.get_local_linear_id());
        const int col0 = static_cast<int>(it.get_group(0)) * kBN + lid * 8;
        const size_t half_k = static_cast<size_t>(K >> 1);
        const size_t num_groups = static_cast<size_t>(K >> 6);
        const int nk = K >> 7; // number of K=128 tiles

        // DG2/Xe-HPG workaround: bypass L1 on A loads to prevent stale L0 v1 barrier reads.
        // Xe2/BMG (Issue #1) may re-evaluate cached vs uncached L1 hint for props_a.
        constexpr esimd::properties props_a{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::uncached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};

        auto load_a_slm = [&](int kt) SYCL_ESIMD_FUNCTION {
            const size_t k_base = static_cast<size_t>(kt) << 7;
            const uint32_t r_off = static_cast<uint32_t>(lid < 8 ? lid * 32 : 256 + (lid - 8) * 32);
            if (lid < M) {
                auto ab = esimd::block_load<bf16, kBK>(A + static_cast<size_t>(lid) * K + k_base, props_a);
#pragma unroll
                for (int ks = 0; ks < kKSlices; ++ks) {
                    esimd::slm_block_store<bf16, 16>(ks * 512u + r_off, ab.template select<16, 1>(ks * 16).read());
                }
            } else {
                esimd_simd<bf16, 16> z(bf16(0.0f));
#pragma unroll
                for (int ks = 0; ks < kKSlices; ++ks) {
                    esimd::slm_block_store<bf16, 16>(ks * 512u + r_off, z);
                }
            }
        };

        auto deq_32 = [&](esimd_simd<uint8_t, 32> r, float s0, float s1, float s2, float s3) SYCL_ESIMD_FUNCTION {
            esimd_simd<float, 32> sv;
            sv.template select<8, 1>(0) = s0;
            sv.template select<8, 1>(8) = s1;
            sv.template select<8, 1>(16) = s2;
            sv.template select<8, 1>(24) = s3;
            esimd_simd<bf16, 32> be, bo;
            if constexpr (Kind == QuantKind::INT4Sym) {
                esimd_simd<uint16_t, 32> b_hi = (esimd::convert<uint16_t>(r >> uint8_t(4)) | uint16_t(0x4300));
                esimd_simd<uint16_t, 32> b_lo = (esimd::convert<uint16_t>(r & uint8_t(0xF)) | uint16_t(0x4300));
                esimd_simd<bf16, 32> bh = b_hi.template bit_cast_view<bf16>();
                esimd_simd<bf16, 32> bl = b_lo.template bit_cast_view<bf16>();
                be = esimd::convert<bf16>((esimd::convert<float>(bh) - 136.0f) * sv);
                bo = esimd::convert<bf16>((esimd::convert<float>(bl) - 136.0f) * sv);
            } else if constexpr (Kind == QuantKind::INT4SymS4Ba) {
                r ^= uint8_t(0x88);
                esimd_simd<uint16_t, 32> b_ev = (esimd::convert<uint16_t>(r & uint8_t(0xF)) | uint16_t(0x4300));
                esimd_simd<uint16_t, 32> b_od = (esimd::convert<uint16_t>(r >> uint8_t(4)) | uint16_t(0x4300));
                esimd_simd<bf16, 32> bh = b_ev.template bit_cast_view<bf16>();
                esimd_simd<bf16, 32> bl = b_od.template bit_cast_view<bf16>();
                be = esimd::convert<bf16>((esimd::convert<float>(bh) - 136.0f) * sv);
                bo = esimd::convert<bf16>((esimd::convert<float>(bl) - 136.0f) * sv);
            } else {
                auto he = decode_std_nf4_h32(r >> uint8_t(4));
                auto ho = decode_std_nf4_h32(r & uint8_t(0xF));
                be = esimd::convert<bf16>(esimd::convert<float>(he) * sv);
                bo = esimd::convert<bf16>(esimd::convert<float>(ho) * sv);
            }
            esimd_simd<uint16_t, 32> ue = be.template bit_cast_view<uint16_t>();
            esimd_simd<uint16_t, 32> uo = bo.template bit_cast_view<uint16_t>();
            return esimd::convert<uint32_t>(ue) | (esimd::convert<uint32_t>(uo) << 16);
        };

        auto deq_sb = [&](esimd_simd<uint8_t, 64> wb[8], const float sc0[8], const float sc1[8], int ks) SYCL_ESIMD_FUNCTION -> esimd_simd<bf16, 128> {
            const int bo = ks * 8;
            esimd_simd<uint8_t, 32> rlo, rhi;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                rlo.template select<8, 1>(c * 8) = wb[c].template select<8, 1>(bo);
                rhi.template select<8, 1>(c * 8) = wb[c + 4].template select<8, 1>(bo);
            }
            const float* sc = (ks < 4) ? sc0 : sc1;
            auto plo = deq_32(rlo, sc[0], sc[1], sc[2], sc[3]);
            auto phi = deq_32(rhi, sc[4], sc[5], sc[6], sc[7]);
            esimd_simd<uint32_t, 64> sb;
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                sb.template select<4, 1>(kp * 8 + 0) = plo.template select<4, 8>(kp).read();
                sb.template select<4, 1>(kp * 8 + 4) = phi.template select<4, 8>(kp).read();
            }
            return sb.template bit_cast_view<bf16>().read();
        };

        auto load_w = [&](int row_base, int kt, esimd_simd<uint8_t, 64> wb[8], float sc0[8], float sc1[8]) SYCL_ESIMD_FUNCTION {
            const size_t bo = static_cast<size_t>(kt) << 6;
            const size_t g0 = static_cast<size_t>(kt) << 1;
            const int rmax = FusedSwiglu ? (2 * N - 1) : (N - 1);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int gc = (row_base + c <= rmax) ? (row_base + c) : rmax;
                auto u = esimd::block_load<uint32_t, 16>(
                    reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(gc) * half_k + bo), props_w64);
                wb[c] = u.template bit_cast_view<uint8_t>().read();
                const size_t sr = static_cast<size_t>(gc) * num_groups;
                sc0[c] = load_scale_scalar<ScaleBf16>(S, sr + g0);
                sc1[c] = load_scale_scalar<ScaleBf16>(S, sr + g0 + 1);
            }
        };

        esimd_simd<float, 64> g0(0.0f), g1(0.0f), u0(0.0f), u1(0.0f);
        esimd_simd<uint8_t, 64> wb_cur[8], wu_cur[8];
        float sg0[8], sg1[8], su0[8], su1[8];

        for (int kt = 0; kt < nk; ++kt) {
            load_a_slm(kt);
            load_w(col0, kt, wb_cur, sg0, sg1);
            if constexpr (FusedSwiglu) {
                load_w(N + col0, kt, wu_cur, su0, su1);
            }
            esimd::barrier();
#pragma unroll
            for (int ks = 0; ks < kKSlices; ++ks) {
                auto sa0 = esimd::slm_block_load<bf16, 128>(ks * 512u);
                auto sa1 = esimd::slm_block_load<bf16, 128>(ks * 512u + 256u);
                auto sb_g = deq_sb(wb_cur, sg0, sg1, ks);
                g0 = esimd::xmx::dpas<8, 8, float>(g0, sb_g, sa0);
                g1 = esimd::xmx::dpas<8, 8, float>(g1, sb_g, sa1);
                if constexpr (FusedSwiglu) {
                    auto sb_u = deq_sb(wu_cur, su0, su1, ks);
                    u0 = esimd::xmx::dpas<8, 8, float>(u0, sb_u, sa0);
                    u1 = esimd::xmx::dpas<8, 8, float>(u1, sb_u, sa1);
                }
            }
            esimd::barrier();
        }

        if (col0 >= N) return;
        if constexpr (FusedSwiglu) {
            g0 = (g0 / (1.0f + esimd::exp(-g0))) * u0;
            g1 = (g1 / (1.0f + esimd::exp(-g1))) * u1;
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) esimd::block_store<bf16, 8>(C + static_cast<size_t>(m) * N + col0, esimd::convert<bf16>(g0.template select<8, 1>(m * 8).read()));
            if (8 + m < M) esimd::block_store<bf16, 8>(C + static_cast<size_t>(8 + m) * N + col0, esimd::convert<bf16>(g1.template select<8, 1>(m * 8).read()));
        }
    }
};

// =========================================================================
// Scale-factored magic-bias INT4Sym 16x128 dpas kernel (C1e-gemm v3)
//   Math: w = (nib - 8) * s = ((128 + nib) - 136) * s
//     sum_{k in g} A[m,k] * w[n,k]
//       = s[n,g] * (sum_{k in g} A[m,k] * bf16(0x4300 | nib) - 136 * sumA[m,g])
//   - bf16(0x4300 | nib) is exact integer 128..143 (zero float convs in dequant).
//   - Transposes 8x8 packed uint8 bytes BEFORE widening to uint16/bf16.
//   - Applies scale s[n,g] once per group of 64 (4 dpas slices) instead of 64x.
//   - Bench (M=16, 52L Muse-30B): 99.2 -> 75.8 ms (1.31x; mlp_down 1.47x).
// =========================================================================
template <bool ScaleBf16, bool FusedSwiglu, int SplitK, bool S4Ba = false>
SYCL_ESIMD_FUNCTION void run_int4sym_16x128_factored(
    sycl::nd_item<1> it,
    const bf16* A,
    const uint8_t* W,
    const void* S,
    bf16* C,
    int M,
    int N,
    int K,
    float* Part) {
        static constexpr int kBN = 128;
        static constexpr int kBK = 128;
        static constexpr int kNGroups = 2; // BK / 64
        static constexpr int kKSlices = 8; // BK / 16
        static constexpr int kASlmBytes = 16 * kBK * 2;          // 4096 B
        static constexpr int kSumOff = kASlmBytes;               // float sumA[2][16] = 128 B
        static constexpr int kSlmBytes = kASlmBytes + kNGroups * 16 * 4;
        esimd::slm_init<kSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int grid_n = (N + kBN - 1) / kBN;
        const int sk = (SplitK > 1) ? (gid / grid_n) : 0;
        const int gn = (SplitK > 1) ? (gid % grid_n) : gid;
        const int col0 = gn * kBN + lid * 8;
        const size_t half_k = static_cast<size_t>(K >> 1);
        const size_t num_groups = static_cast<size_t>(K >> 6);
        const int nk = K >> 7;
        const int k_per = (SplitK > 1) ? ((nk + SplitK - 1) / SplitK) : nk;
        const int kt_beg = sk * k_per;
        const int kt_end = (kt_beg + k_per < nk) ? (kt_beg + k_per) : nk;

        // DG2/Xe-HPG workaround: bypass L1 on A loads to prevent stale L0 v1 barrier reads.
        // Xe2/BMG (Issue #1) may re-evaluate cached vs uncached L1 hint for props_a.
        constexpr esimd::properties props_a{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::uncached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};

        const uint32_t r_off = static_cast<uint32_t>(lid < 8 ? lid * 32 : 256 + (lid - 8) * 32);

        auto load_a_slm = [&](int kt) SYCL_ESIMD_FUNCTION {
            const size_t k_base = static_cast<size_t>(kt) << 7;
            if (lid < M) {
                auto ab = esimd::block_load<bf16, kBK>(A + static_cast<size_t>(lid) * K + k_base, props_a);
#pragma unroll
                for (int g = 0; g < kNGroups; ++g) {
                    float s = 0.0f;
#pragma unroll
                    for (int ks_l = 0; ks_l < 4; ++ks_l) {
                        const int ks = g * 4 + ks_l;
                        auto sl = ab.template select<16, 1>(ks * 16).read();
                        esimd::slm_block_store<bf16, 16>(ks * 512u + r_off, sl);
                        s += esimd::reduce<float>(esimd::convert<float>(sl), std::plus<>{});
                    }
                    esimd::slm_scalar_store<float>(kSumOff + (g * 16 + lid) * 4u, s * -136.0f);
                }
            } else {
                esimd_simd<bf16, 16> z(bf16(0.0f));
#pragma unroll
                for (int ks = 0; ks < kKSlices; ++ks) {
                    esimd::slm_block_store<bf16, 16>(ks * 512u + r_off, z);
                }
#pragma unroll
                for (int g = 0; g < kNGroups; ++g) {
                    esimd::slm_scalar_store<float>(kSumOff + (g * 16 + lid) * 4u, 0.0f);
                }
            }
        };

        auto unpack_sb_fast = [&](esimd_simd<uint8_t, 64> wb[8], int ks) SYCL_ESIMD_FUNCTION -> esimd_simd<bf16, 128> {
            const int bo = ks * 8;
            esimd_simd<uint8_t, 64> raw;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                raw.template select<8, 1>(c * 8) = wb[c].template select<8, 1>(bo);
                raw.template select<8, 1>(32 + c * 8) = wb[c + 4].template select<8, 1>(bo);
            }
            esimd_simd<uint8_t, 64> tr;
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                tr.template select<8, 1>(kp * 8) = raw.template select<8, 8>(kp).read();
            }
            esimd_simd<uint16_t, 128> sb16;
            if constexpr (S4Ba) {
                tr ^= uint8_t(0x88);
                sb16.template select<64, 2>(0) = esimd::convert<uint16_t>(tr & uint8_t(0xF)) | uint16_t(0x4300);
                sb16.template select<64, 2>(1) = esimd::convert<uint16_t>(tr >> uint8_t(4)) | uint16_t(0x4300);
            } else {
                sb16.template select<64, 2>(0) = esimd::convert<uint16_t>(tr >> uint8_t(4)) | uint16_t(0x4300);
                sb16.template select<64, 2>(1) = esimd::convert<uint16_t>(tr & uint8_t(0xF)) | uint16_t(0x4300);
            }
            return sb16.template bit_cast_view<bf16>().read();
        };

        auto load_w = [&](int row_base, int kt, esimd_simd<uint8_t, 64> wb[8],
                          esimd_simd<float, 8> sc[kNGroups]) SYCL_ESIMD_FUNCTION {
            const size_t bo = static_cast<size_t>(kt) << 6;
            const size_t g0 = static_cast<size_t>(kt) << 1;
            const int rmax = FusedSwiglu ? (2 * N - 1) : (N - 1);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int gc = (row_base + c <= rmax) ? (row_base + c) : rmax;
                auto u = esimd::block_load<uint32_t, 16>(
                    reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(gc) * half_k + bo), props_w64);
                wb[c] = u.template bit_cast_view<uint8_t>().read();
                const size_t sr = static_cast<size_t>(gc) * num_groups + g0;
#pragma unroll
                for (int g = 0; g < kNGroups; ++g) {
                    sc[g][c] = load_scale_scalar<ScaleBf16>(S, sr + g);
                }
            }
        };

        auto fold_group = [&](esimd_simd<float, 64>& tot0, esimd_simd<float, 64>& tot1,
                              esimd_simd<float, 64>& acc0, esimd_simd<float, 64>& acc1,
                              const esimd_simd<float, 8>& s8,
                              const esimd_simd<float, 8>& sum0, const esimd_simd<float, 8>& sum1) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                tot0.template select<8, 1>(m * 8) += (acc0.template select<8, 1>(m * 8).read() + sum0[m]) * s8;
                tot1.template select<8, 1>(m * 8) += (acc1.template select<8, 1>(m * 8).read() + sum1[m]) * s8;
            }
        };

        esimd_simd<float, 64> g0(0.0f), g1(0.0f), u0(0.0f), u1(0.0f);
        esimd_simd<uint8_t, 64> wb[8], wu[8];
        esimd_simd<float, 8> sg[kNGroups], su[kNGroups];

        for (int kt = kt_beg; kt < kt_end; ++kt) {
            load_a_slm(kt);
            load_w(col0, kt, wb, sg);
            if constexpr (FusedSwiglu) {
                load_w(N + col0, kt, wu, su);
            }
            esimd::barrier();
#pragma unroll
            for (int g = 0; g < kNGroups; ++g) {
                esimd_simd<float, 8> sum0 = esimd::slm_block_load<float, 8>(kSumOff + g * 64u);
                esimd_simd<float, 8> sum1 = esimd::slm_block_load<float, 8>(kSumOff + g * 64u + 32u);
                esimd_simd<float, 64> gg0(0.0f), gg1(0.0f), gu0(0.0f), gu1(0.0f);
#pragma unroll
                for (int ks_l = 0; ks_l < 4; ++ks_l) {
                    const int ks = g * 4 + ks_l;
                    auto sa0 = esimd::slm_block_load<bf16, 128>(ks * 512u);
                    auto sa1 = esimd::slm_block_load<bf16, 128>(ks * 512u + 256u);
                    auto sb_g = unpack_sb_fast(wb, ks);
                    gg0 = esimd::xmx::dpas<8, 8, float>(gg0, sb_g, sa0);
                    gg1 = esimd::xmx::dpas<8, 8, float>(gg1, sb_g, sa1);
                    if constexpr (FusedSwiglu) {
                        auto sb_u = unpack_sb_fast(wu, ks);
                        gu0 = esimd::xmx::dpas<8, 8, float>(gu0, sb_u, sa0);
                        gu1 = esimd::xmx::dpas<8, 8, float>(gu1, sb_u, sa1);
                    }
                }
                fold_group(g0, g1, gg0, gg1, sg[g], sum0, sum1);
                if constexpr (FusedSwiglu) {
                    fold_group(u0, u1, gu0, gu1, su[g], sum0, sum1);
                }
            }
            esimd::barrier();
        }

        if (col0 >= N) return;
        if constexpr (SplitK == 1) {
            if constexpr (FusedSwiglu) {
                g0 = (g0 / (1.0f + esimd::exp(-g0))) * u0;
                g1 = (g1 / (1.0f + esimd::exp(-g1))) * u1;
            }
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) esimd::block_store<bf16, 8>(C + static_cast<size_t>(m) * N + col0, esimd::convert<bf16>(g0.template select<8, 1>(m * 8).read()));
                if (8 + m < M) esimd::block_store<bf16, 8>(C + static_cast<size_t>(8 + m) * N + col0, esimd::convert<bf16>(g1.template select<8, 1>(m * 8).read()));
            }
        } else {
            float* dst = Part + static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) esimd::block_store<float, 8>(dst + static_cast<size_t>(m) * N + col0, g0.template select<8, 1>(m * 8).read());
                if (8 + m < M) esimd::block_store<float, 8>(dst + static_cast<size_t>(8 + m) * N + col0, g1.template select<8, 1>(m * 8).read());
            }
        }
}

// Keep SplitK=1 kernel strictly 7-arg so Level Zero numKernelArgs matches L0 emitters
// across all compiler dead-argument-elimination choices.
template <bool ScaleBf16, bool FusedSwiglu, bool S4Ba = false>
struct EsimdInt4SymGemm16x128FactoredKernel {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    bf16* C;
    int M;
    int N; // output width (ff_dim when FusedSwiglu=true)
    int K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        run_int4sym_16x128_factored<ScaleBf16, FusedSwiglu, 1, S4Ba>(it, A, W, S, C, M, N, K, nullptr);
    }
};

// C1m: Single-barrier BK=256 (128B contiguous W bursts) scale-factored INT4Sym 16x256 GEMM.
// Strictly 7-arg struct to guarantee Level Zero kernel ABI match across all compiler passes.
// Hits ~240 GB/s on mlp_down (1.50x vs BK=128) and ~341 GB/s on unfused mlp_gu (312 WGs).
// Requires K % 256 == 0, K >= 256, N % 8 == 0, M in [2..16], W 64B, A 32B, S 16B, C 16B aligned.
template <bool ScaleBf16, bool S4Ba = false>
struct EsimdInt4SymGemm16x256Kernel {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    bf16* C;
    int M;
    int N;
    int K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        static constexpr int kWG = 16;
        static constexpr int kBN = kWG * 8;
        static constexpr int kBK = 256;
        static constexpr int kNG = 4;
        static constexpr int kKSlices = 16;
        static constexpr int kWBytes = 128;
        static constexpr int kWU32 = 32;
        static constexpr int kABufBytes = 16 * kBK * 2;
        static constexpr int kSumBufBytes = kNG * 16 * 4;
        static constexpr int kSlotBytes = (kABufBytes + kSumBufBytes + 63) & ~63;
        esimd::slm_init<kSlotBytes * 2>();

        const int gid = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int col0 = gid * kBN + lid * 8;
        const size_t half_k = static_cast<size_t>(K >> 1);
        const size_t num_groups = static_cast<size_t>(K >> 6);
        const int nk = K >> 8;

        constexpr esimd::properties props_a{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_s{
            esimd::alignment<ScaleBf16 ? 8 : 16>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        auto load_a_slm = [&](int kt, int buf_idx) SYCL_ESIMD_FUNCTION {
            const uint32_t slot = static_cast<uint32_t>(buf_idx * kSlotBytes);
            const uint32_t sum_off = slot + kABufBytes;
            const size_t k_base = static_cast<size_t>(kt) << 8;
            const uint32_t r_off = static_cast<uint32_t>(lid < 8 ? lid * 32 : 256 + (lid - 8) * 32);
            if (lid < M) {
#pragma unroll
                for (int h_i = 0; h_i < 2; ++h_i) {
                    auto ab = esimd::block_load<bf16, 128>(
                        A + static_cast<size_t>(lid) * K + k_base + h_i * 128, props_a);
#pragma unroll
                    for (int g_l = 0; g_l < 2; ++g_l) {
                        const int g = h_i * 2 + g_l;
                        float s = 0.0f;
#pragma unroll
                        for (int ks_l = 0; ks_l < 4; ++ks_l) {
                            const int ks = g * 4 + ks_l;
                            auto sl = ab.template select<16, 1>(g_l * 64 + ks_l * 16).read();
                            esimd::slm_block_store<bf16, 16>(slot + ks * 512u + r_off, sl);
                            s += esimd::reduce<float>(esimd::convert<float>(sl), std::plus<>{});
                        }
                        esimd::slm_scalar_store<float>(sum_off + (g * 16 + lid) * 4u, s * -136.0f);
                    }
                }
            } else {
                esimd_simd<bf16, 16> z(bf16(0.0f));
#pragma unroll
                for (int ks = 0; ks < kKSlices; ++ks) {
                    esimd::slm_block_store<bf16, 16>(slot + ks * 512u + r_off, z);
                }
#pragma unroll
                for (int g = 0; g < kNG; ++g) {
                    esimd::slm_scalar_store<float>(sum_off + (g * 16 + lid) * 4u, 0.0f);
                }
            }
        };

        auto unpack_sb = [&](esimd_simd<uint8_t, kWBytes> wb[8], int ks) SYCL_ESIMD_FUNCTION -> esimd_simd<bf16, 128> {
            const int bo = ks * 8;
            esimd_simd<uint8_t, 64> raw;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                raw.template select<8, 1>(c * 8) = wb[c].template select<8, 1>(bo);
                raw.template select<8, 1>(32 + c * 8) = wb[c + 4].template select<8, 1>(bo);
            }
            esimd_simd<uint8_t, 64> tr;
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                tr.template select<8, 1>(kp * 8) = raw.template select<8, 8>(kp).read();
            }
            esimd_simd<uint16_t, 128> sb16;
            if constexpr (S4Ba) {
                tr ^= uint8_t(0x88);
                sb16.template select<64, 2>(0) = esimd::convert<uint16_t>(tr & uint8_t(0xF)) | uint16_t(0x4300);
                sb16.template select<64, 2>(1) = esimd::convert<uint16_t>(tr >> uint8_t(4)) | uint16_t(0x4300);
            } else {
                sb16.template select<64, 2>(0) = esimd::convert<uint16_t>(tr >> uint8_t(4)) | uint16_t(0x4300);
                sb16.template select<64, 2>(1) = esimd::convert<uint16_t>(tr & uint8_t(0xF)) | uint16_t(0x4300);
            }
            return sb16.template bit_cast_view<bf16>().read();
        };

        esimd_simd<float, 64> g0(0.0f), g1(0.0f);
        esimd_simd<uint8_t, kWBytes> wb[8];
        esimd_simd<float, 8> sc[kNG];

        if (nk > 0) load_a_slm(0, 0);
        esimd::barrier();

        for (int kt = 0; kt < nk; ++kt) {
            const uint32_t slot = static_cast<uint32_t>((kt & 1) * kSlotBytes);
            const uint32_t sum_off = slot + kABufBytes;
            const size_t bo = static_cast<size_t>(kt) << 7;
            const size_t g0_i = static_cast<size_t>(kt) << 2;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int gc = (col0 + c < N) ? (col0 + c) : (N - 1);
                auto u = esimd::block_load<uint32_t, kWU32>(
                    reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(gc) * half_k + bo), props_w);
                wb[c] = u.template bit_cast_view<uint8_t>().read();
                if constexpr (ScaleBf16) {
                    const auto* sp = static_cast<const bf16*>(S) + static_cast<size_t>(gc) * num_groups + g0_i;
                    auto sv = esimd::block_load<bf16, kNG>(sp, props_s);
#pragma unroll
                    for (int g = 0; g < kNG; ++g) sc[g][c] = static_cast<float>(static_cast<bf16>(sv[g]));
                } else {
                    const auto* sp = static_cast<const float*>(S) + static_cast<size_t>(gc) * num_groups + g0_i;
                    auto sv = esimd::block_load<float, kNG>(sp, props_s);
#pragma unroll
                    for (int g = 0; g < kNG; ++g) sc[g][c] = sv[g];
                }
            }
            if (kt + 1 < nk) load_a_slm(kt + 1, (kt + 1) & 1);
#pragma unroll
            for (int g = 0; g < kNG; ++g) {
                esimd_simd<float, 8> sum0 = esimd::slm_block_load<float, 8>(sum_off + g * 64u);
                esimd_simd<float, 8> sum1 = esimd::slm_block_load<float, 8>(sum_off + g * 64u + 32u);
                esimd_simd<float, 64> acc0(0.0f), acc1(0.0f);
#pragma unroll
                for (int ks_l = 0; ks_l < 4; ks_l += 2) {
                    const int ks0 = g * 4 + ks_l;
                    const int ks1 = ks0 + 1;
                    // S2: dpasw pairs even/odd threads (lid 2k, 2k+1) on the fused EU pair and
                    // each thread reads only half of A (4 of 8 rows): lane_off selects the
                    // low/high 4-row half. Adjacent lids own different columns
                    // DG2/Xe-HPG note: dpasw pairs even/odd threads (lid 2k, 2k+1) on a fused EU pair
                    // (col0 = gid*kBN + lid*8), so the pair's B operands stay distinct.
                    // Xe2/BMG (Issue #1) lacks fused-EU dpasw pairing and should use dpas or a separate path.
                    // Macro order [b0:1][b1:2][b0:1] keeps the 0-Dummy grouping.
                    const uint32_t lane_off = static_cast<uint32_t>(lid & 1) * 128u;
                    auto b0 = unpack_sb(wb, ks0);
                    auto b1 = unpack_sb(wb, ks1);
                    auto a00 = esimd::slm_block_load<bf16, 64>(slot + ks0 * 512u + lane_off);
                    auto a10 = esimd::slm_block_load<bf16, 64>(slot + ks0 * 512u + 256u + lane_off);
                    auto a01 = esimd::slm_block_load<bf16, 64>(slot + ks1 * 512u + lane_off);
                    auto a11 = esimd::slm_block_load<bf16, 64>(slot + ks1 * 512u + 256u + lane_off);
                    acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b0, a00);
                    acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b1, a11);
                    acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b1, a01);
                    acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b0, a10);
                }
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    g0.template select<8, 1>(m * 8) += (acc0.template select<8, 1>(m * 8).read() + static_cast<float>(sum0[m])) * sc[g];
                    g1.template select<8, 1>(m * 8) += (acc1.template select<8, 1>(m * 8).read() + static_cast<float>(sum1[m])) * sc[g];
                }
            }
            esimd::barrier();
        }
        if (col0 >= N) return;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) esimd::block_store<bf16, 8>(C + static_cast<size_t>(m) * N + col0, esimd::convert<bf16>(g0.template select<8, 1>(m * 8).read()));
            if (8 + m < M) esimd::block_store<bf16, 8>(C + static_cast<size_t>(8 + m) * N + col0, esimd::convert<bf16>(g1.template select<8, 1>(m * 8).read()));
        }
    }
};

struct EsimdSwigluRowsBf16Kernel {
    const bf16* GU; // [M, 2*FF]
    bf16* Out;      // [M, FF]
    int M;
    int FF;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int blocks_per_row = (FF + 255) / 256;
        const int gid = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_linear_id()); // 0..15
        const int row = gid / blocks_per_row;
        const int col = (gid % blocks_per_row) * 256 + lid * 16;
        if (row >= M || col >= FF) return;
        const bf16* gr = GU + static_cast<size_t>(row) * static_cast<size_t>(2 * FF) + col;
        const bf16* ur = gr + FF;
        auto g = esimd::convert<float>(esimd::block_load<bf16, 16>(gr));
        auto u = esimd::convert<float>(esimd::block_load<bf16, 16>(ur));
        auto o = (g / (1.0f + esimd::exp(-g))) * u;
        esimd::block_store<bf16, 16>(Out + static_cast<size_t>(row) * static_cast<size_t>(FF) + col, esimd::convert<bf16>(o));
    }
};

// C1m-2: Dual-output BK=256 (128B W burst) INT4Sym 16x256 GEMM sharing input A.
// Dispatches WGs [0, gn0) to (W0, S0, C0, N0) and [gn0, gn0+gn1) to (W1, S1, C1, N1)
// in a single Level Zero launch so narrow shapes (qkv 36 + attn_gate 32 = 68 WGs) fill the GPU.
template <bool ScaleBf16, bool S4Ba = false>
struct EsimdInt4SymGemm16x256DualKernel {
    const bf16* A;
    const uint8_t* W0;
    const void* S0;
    bf16* C0;
    int N0;
    const uint8_t* W1;
    const void* S1;
    bf16* C1;
    int N1;
    int M;
    int K;
    int gn0;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        static constexpr int kWG = 16;
        static constexpr int kBN = kWG * 8;
        static constexpr int kBK = 256;
        static constexpr int kNG = 4;
        static constexpr int kKSlices = 16;
        static constexpr int kWBytes = 128;
        static constexpr int kWU32 = 32;
        static constexpr int kABufBytes = 16 * kBK * 2;
        static constexpr int kSumBufBytes = kNG * 16 * 4;
        static constexpr int kSlotBytes = (kABufBytes + kSumBufBytes + 63) & ~63;
        esimd::slm_init<kSlotBytes * 2>();

        const int raw_gid = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_linear_id());
        const bool is_second = (raw_gid >= gn0);
        const int gid = is_second ? (raw_gid - gn0) : raw_gid;
        const uint8_t* W = is_second ? W1 : W0;
        const void* S = is_second ? S1 : S0;
        bf16* C = is_second ? C1 : C0;
        const int N = is_second ? N1 : N0;

        const int col0 = gid * kBN + lid * 8;
        const size_t half_k = static_cast<size_t>(K >> 1);
        const size_t num_groups = static_cast<size_t>(K >> 6);
        const int nk = K >> 8;

        constexpr esimd::properties props_a{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_s{
            esimd::alignment<ScaleBf16 ? 8 : 16>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        auto load_a_slm = [&](int kt, int buf_idx) SYCL_ESIMD_FUNCTION {
            const uint32_t slot = static_cast<uint32_t>(buf_idx * kSlotBytes);
            const uint32_t sum_off = slot + kABufBytes;
            const size_t k_base = static_cast<size_t>(kt) << 8;
            const uint32_t r_off = static_cast<uint32_t>(lid < 8 ? lid * 32 : 256 + (lid - 8) * 32);
            if (lid < M) {
#pragma unroll
                for (int h_i = 0; h_i < 2; ++h_i) {
                    auto ab = esimd::block_load<bf16, 128>(
                        A + static_cast<size_t>(lid) * K + k_base + h_i * 128, props_a);
#pragma unroll
                    for (int g_l = 0; g_l < 2; ++g_l) {
                        const int g = h_i * 2 + g_l;
                        float s = 0.0f;
#pragma unroll
                        for (int ks_l = 0; ks_l < 4; ++ks_l) {
                            const int ks = g * 4 + ks_l;
                            auto sl = ab.template select<16, 1>(g_l * 64 + ks_l * 16).read();
                            esimd::slm_block_store<bf16, 16>(slot + ks * 512u + r_off, sl);
                            s += esimd::reduce<float>(esimd::convert<float>(sl), std::plus<>{});
                        }
                        esimd::slm_scalar_store<float>(sum_off + (g * 16 + lid) * 4u, s * -136.0f);
                    }
                }
            } else {
                esimd_simd<bf16, 16> z(bf16(0.0f));
#pragma unroll
                for (int ks = 0; ks < kKSlices; ++ks) {
                    esimd::slm_block_store<bf16, 16>(slot + ks * 512u + r_off, z);
                }
#pragma unroll
                for (int g = 0; g < kNG; ++g) {
                    esimd::slm_scalar_store<float>(sum_off + (g * 16 + lid) * 4u, 0.0f);
                }
            }
        };

        auto unpack_sb = [&](esimd_simd<uint8_t, kWBytes> wb[8], int ks) SYCL_ESIMD_FUNCTION -> esimd_simd<bf16, 128> {
            const int bo = ks * 8;
            esimd_simd<uint8_t, 64> raw;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                raw.template select<8, 1>(c * 8) = wb[c].template select<8, 1>(bo);
                raw.template select<8, 1>(32 + c * 8) = wb[c + 4].template select<8, 1>(bo);
            }
            esimd_simd<uint8_t, 64> tr;
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                tr.template select<8, 1>(kp * 8) = raw.template select<8, 8>(kp).read();
            }
            esimd_simd<uint16_t, 128> sb16;
            if constexpr (S4Ba) {
                tr ^= uint8_t(0x88);
                sb16.template select<64, 2>(0) = esimd::convert<uint16_t>(tr & uint8_t(0xF)) | uint16_t(0x4300);
                sb16.template select<64, 2>(1) = esimd::convert<uint16_t>(tr >> uint8_t(4)) | uint16_t(0x4300);
            } else {
                sb16.template select<64, 2>(0) = esimd::convert<uint16_t>(tr >> uint8_t(4)) | uint16_t(0x4300);
                sb16.template select<64, 2>(1) = esimd::convert<uint16_t>(tr & uint8_t(0xF)) | uint16_t(0x4300);
            }
            return sb16.template bit_cast_view<bf16>().read();
        };

        esimd_simd<float, 64> g0(0.0f), g1(0.0f);
        esimd_simd<uint8_t, kWBytes> wb[8];
        esimd_simd<float, 8> sc[kNG];

        if (nk > 0) load_a_slm(0, 0);
        esimd::barrier();

        for (int kt = 0; kt < nk; ++kt) {
            const uint32_t slot = static_cast<uint32_t>((kt & 1) * kSlotBytes);
            const uint32_t sum_off = slot + kABufBytes;
            const size_t bo = static_cast<size_t>(kt) << 7;
            const size_t g0_i = static_cast<size_t>(kt) << 2;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int gc = (col0 + c < N) ? (col0 + c) : (N - 1);
                auto u = esimd::block_load<uint32_t, kWU32>(
                    reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(gc) * half_k + bo), props_w);
                wb[c] = u.template bit_cast_view<uint8_t>().read();
                if constexpr (ScaleBf16) {
                    const auto* sp = static_cast<const bf16*>(S) + static_cast<size_t>(gc) * num_groups + g0_i;
                    auto sv = esimd::block_load<bf16, kNG>(sp, props_s);
#pragma unroll
                    for (int g = 0; g < kNG; ++g) sc[g][c] = static_cast<float>(static_cast<bf16>(sv[g]));
                } else {
                    const auto* sp = static_cast<const float*>(S) + static_cast<size_t>(gc) * num_groups + g0_i;
                    auto sv = esimd::block_load<float, kNG>(sp, props_s);
#pragma unroll
                    for (int g = 0; g < kNG; ++g) sc[g][c] = sv[g];
                }
            }
            if (kt + 1 < nk) load_a_slm(kt + 1, (kt + 1) & 1);
#pragma unroll
            for (int g = 0; g < kNG; ++g) {
                esimd_simd<float, 8> sum0 = esimd::slm_block_load<float, 8>(sum_off + g * 64u);
                esimd_simd<float, 8> sum1 = esimd::slm_block_load<float, 8>(sum_off + g * 64u + 32u);
                esimd_simd<float, 64> acc0(0.0f), acc1(0.0f);
#pragma unroll
                for (int ks_l = 0; ks_l < 4; ks_l += 2) {
                    const int ks0 = g * 4 + ks_l;
                    const int ks1 = ks0 + 1;
                    // S2b: dpasw pairs even/odd threads on the fused EU pair and each
                    // thread reads half of A (lane_off = (lid&1)*128 selects the 4-row
                    // half); adjacent lids own different columns (col0 = ... + lid*8), so
                    // DG2/Xe-HPG note: dpasw requires fused-EU pair distinct B operands (Xe2/BMG Issue #1 must guard/fallback).
                    // the pair keeps distinct B operands. Macro order [b0:1][b1:2][b0:1]
                    // is the 0-Dummy grouping (same recipe as the single 16x256 kernel).
                    const uint32_t lane_off = static_cast<uint32_t>(lid & 1) * 128u;
                    auto b0 = unpack_sb(wb, ks0);
                    auto b1 = unpack_sb(wb, ks1);
                    auto a00 = esimd::slm_block_load<bf16, 64>(slot + ks0 * 512u + lane_off);
                    auto a10 = esimd::slm_block_load<bf16, 64>(slot + ks0 * 512u + 256u + lane_off);
                    auto a01 = esimd::slm_block_load<bf16, 64>(slot + ks1 * 512u + lane_off);
                    auto a11 = esimd::slm_block_load<bf16, 64>(slot + ks1 * 512u + 256u + lane_off);
                    acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b0, a00);
                    acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b1, a11);
                    acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b1, a01);
                    acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b0, a10);
                }
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    g0.template select<8, 1>(m * 8) += (acc0.template select<8, 1>(m * 8).read() + static_cast<float>(sum0[m])) * sc[g];
                    g1.template select<8, 1>(m * 8) += (acc1.template select<8, 1>(m * 8).read() + static_cast<float>(sum1[m])) * sc[g];
                }
            }
            esimd::barrier();
        }
        if (col0 >= N) return;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) esimd::block_store<bf16, 8>(C + static_cast<size_t>(m) * N + col0, esimd::convert<bf16>(g0.template select<8, 1>(m * 8).read()));
            if (8 + m < M) esimd::block_store<bf16, 8>(C + static_cast<size_t>(8 + m) * N + col0, esimd::convert<bf16>(g1.template select<8, 1>(m * 8).read()));
        }
    }
};

// C9-4: Single-barrier BK=256 (128B W burst) Split-K INT4Sym 16x256 GEMM for narrow-N,
// large-K shapes (e.g. mlp_down N=6656 K=19968 -> 52 WGs=40.6% occ, o_proj 52 WGs) that
// under-fill DG2's 2048 HW threads. Strictly 7-arg struct matching L0 ABI.
template <bool ScaleBf16, int SplitK, bool S4Ba = false>
struct EsimdInt4SymGemm16x256SplitKKernel {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    int M;
    int N;
    int K;
    float* Part; // size: SplitK * M * N floats

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        static constexpr int kWG = 16;
        static constexpr int kBN = kWG * 8;
        static constexpr int kBK = 256;
        static constexpr int kNG = 4;
        static constexpr int kKSlices = 16;
        static constexpr int kWBytes = 128;
        static constexpr int kWU32 = 32;
        static constexpr int kABufBytes = 16 * kBK * 2;
        static constexpr int kSumBufBytes = kNG * 16 * 4;
        static constexpr int kSlotBytes = (kABufBytes + kSumBufBytes + 63) & ~63;
        esimd::slm_init<kSlotBytes * 2>();

        const int gid_full = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int gn = (N + kBN - 1) / kBN;
        const int sk_id = gid_full / gn;
        const int gid = gid_full - sk_id * gn;

        const int col0 = gid * kBN + lid * 8;
        const size_t half_k = static_cast<size_t>(K >> 1);
        const size_t num_groups = static_cast<size_t>(K >> 6);
        const int nk_total = K >> 8;
        const int nk_per_sk = (nk_total + SplitK - 1) / SplitK;
        const int kt_beg = sk_id * nk_per_sk;
        const int kt_end = (kt_beg + nk_per_sk < nk_total) ? (kt_beg + nk_per_sk) : nk_total;

        constexpr esimd::properties props_a{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::uncached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_s{
            esimd::alignment<ScaleBf16 ? 8 : 16>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        auto load_a_slm = [&](int kt, int buf_idx) SYCL_ESIMD_FUNCTION {
            const uint32_t slot = static_cast<uint32_t>(buf_idx * kSlotBytes);
            const uint32_t sum_off = slot + kABufBytes;
            const size_t k_base = static_cast<size_t>(kt) << 8;
            const uint32_t r_off = static_cast<uint32_t>(lid < 8 ? lid * 32 : 256 + (lid - 8) * 32);
            if (lid < M) {
#pragma unroll
                for (int h_i = 0; h_i < 2; ++h_i) {
                    auto ab = esimd::block_load<bf16, 128>(
                        A + static_cast<size_t>(lid) * K + k_base + h_i * 128, props_a);
#pragma unroll
                    for (int g_l = 0; g_l < 2; ++g_l) {
                        const int g = h_i * 2 + g_l;
                        float s = 0.0f;
#pragma unroll
                        for (int ks_l = 0; ks_l < 4; ++ks_l) {
                            const int ks = g * 4 + ks_l;
                            auto sl = ab.template select<16, 1>(g_l * 64 + ks_l * 16).read();
                            esimd::slm_block_store<bf16, 16>(slot + ks * 512u + r_off, sl);
                            s += esimd::reduce<float>(esimd::convert<float>(sl), std::plus<>{});
                        }
                        esimd::slm_scalar_store<float>(sum_off + (g * 16 + lid) * 4u, s * -136.0f);
                    }
                }
            } else {
                esimd_simd<bf16, 16> z(bf16(0.0f));
#pragma unroll
                for (int ks = 0; ks < kKSlices; ++ks) {
                    esimd::slm_block_store<bf16, 16>(slot + ks * 512u + r_off, z);
                }
#pragma unroll
                for (int g = 0; g < kNG; ++g) {
                    esimd::slm_scalar_store<float>(sum_off + (g * 16 + lid) * 4u, 0.0f);
                }
            }
        };

        auto unpack_sb = [&](esimd_simd<uint8_t, kWBytes> wb[8], int ks) SYCL_ESIMD_FUNCTION -> esimd_simd<bf16, 128> {
            const int bo = ks * 8;
            esimd_simd<uint8_t, 64> raw;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                raw.template select<8, 1>(c * 8) = wb[c].template select<8, 1>(bo);
                raw.template select<8, 1>(32 + c * 8) = wb[c + 4].template select<8, 1>(bo);
            }
            esimd_simd<uint8_t, 64> tr;
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                tr.template select<8, 1>(kp * 8) = raw.template select<8, 8>(kp).read();
            }
            esimd_simd<uint16_t, 128> sb16;
            if constexpr (S4Ba) {
                tr ^= uint8_t(0x88);
                sb16.template select<64, 2>(0) = esimd::convert<uint16_t>(tr & uint8_t(0xF)) | uint16_t(0x4300);
                sb16.template select<64, 2>(1) = esimd::convert<uint16_t>(tr >> uint8_t(4)) | uint16_t(0x4300);
            } else {
                sb16.template select<64, 2>(0) = esimd::convert<uint16_t>(tr >> uint8_t(4)) | uint16_t(0x4300);
                sb16.template select<64, 2>(1) = esimd::convert<uint16_t>(tr & uint8_t(0xF)) | uint16_t(0x4300);
            }
            return sb16.template bit_cast_view<bf16>().read();
        };

        esimd_simd<float, 64> g0(0.0f), g1(0.0f);
        esimd_simd<uint8_t, kWBytes> wb[8];
        esimd_simd<float, 8> sc[kNG];

        if (kt_beg < kt_end) load_a_slm(kt_beg, 0);
        esimd::barrier();

        for (int kt = kt_beg; kt < kt_end; ++kt) {
            const int local_kt = kt - kt_beg;
            const uint32_t slot = static_cast<uint32_t>((local_kt & 1) * kSlotBytes);
            const uint32_t sum_off = slot + kABufBytes;
            const size_t bo = static_cast<size_t>(kt) << 7;
            const size_t g0_i = static_cast<size_t>(kt) << 2;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int gc = (col0 + c < N) ? (col0 + c) : (N - 1);
                auto u = esimd::block_load<uint32_t, kWU32>(
                    reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(gc) * half_k + bo), props_w);
                wb[c] = u.template bit_cast_view<uint8_t>().read();
                if constexpr (ScaleBf16) {
                    const auto* sp = static_cast<const bf16*>(S) + static_cast<size_t>(gc) * num_groups + g0_i;
                    auto sv = esimd::block_load<bf16, kNG>(sp, props_s);
#pragma unroll
                    for (int g = 0; g < kNG; ++g) sc[g][c] = static_cast<float>(static_cast<bf16>(sv[g]));
                } else {
                    const auto* sp = static_cast<const float*>(S) + static_cast<size_t>(gc) * num_groups + g0_i;
                    auto sv = esimd::block_load<float, kNG>(sp, props_s);
#pragma unroll
                    for (int g = 0; g < kNG; ++g) sc[g][c] = sv[g];
                }
            }
            if (kt + 1 < kt_end) load_a_slm(kt + 1, (local_kt + 1) & 1);
#pragma unroll
            for (int g = 0; g < kNG; ++g) {
                esimd_simd<float, 8> sum0 = esimd::slm_block_load<float, 8>(sum_off + g * 64u);
                esimd_simd<float, 8> sum1 = esimd::slm_block_load<float, 8>(sum_off + g * 64u + 32u);
                esimd_simd<float, 64> acc0(0.0f), acc1(0.0f);
#pragma unroll
                for (int ks_l = 0; ks_l < 4; ks_l += 2) {
                    const int ks0 = g * 4 + ks_l;
                    const int ks1 = ks0 + 1;
                    // Phase 2A (DG2/Xe-HPG): dpasw pairs even/odd threads (lid 2k, 2k+1) on the fused EU pair
                    // (same legality as S2/S2b: kWG=16, col0 = gid*kBN + lid*8 distinct per thread).
                    // Xe2/BMG (Issue #1) lacks fused-EU dpasw pairing and should guard/fallback to dpas.
                    // Macro order [b0:1][b1:2][b0:1] preserves the 0-Dummy grouping.
                    const uint32_t lane_off = static_cast<uint32_t>(lid & 1) * 128u;
                    auto b0 = unpack_sb(wb, ks0);
                    auto b1 = unpack_sb(wb, ks1);
                    auto a00 = esimd::slm_block_load<bf16, 64>(slot + ks0 * 512u + lane_off);
                    auto a10 = esimd::slm_block_load<bf16, 64>(slot + ks0 * 512u + 256u + lane_off);
                    auto a01 = esimd::slm_block_load<bf16, 64>(slot + ks1 * 512u + lane_off);
                    auto a11 = esimd::slm_block_load<bf16, 64>(slot + ks1 * 512u + 256u + lane_off);
                    acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b0, a00);
                    acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b1, a11);
                    acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b1, a01);
                    acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b0, a10);
                }
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    g0.template select<8, 1>(m * 8) += (acc0.template select<8, 1>(m * 8).read() + static_cast<float>(sum0[m])) * sc[g];
                    g1.template select<8, 1>(m * 8) += (acc1.template select<8, 1>(m * 8).read() + static_cast<float>(sum1[m])) * sc[g];
                }
            }
            esimd::barrier();
        }
        if (col0 >= N) return;
        const size_t base = static_cast<size_t>(sk_id) * static_cast<size_t>(M) * static_cast<size_t>(N);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) esimd::block_store<float, 8>(Part + base + static_cast<size_t>(m) * N + col0, g0.template select<8, 1>(m * 8).read());
            if (8 + m < M) esimd::block_store<float, 8>(Part + base + static_cast<size_t>(8 + m) * N + col0, g1.template select<8, 1>(m * 8).read());
        }
    }
};

template <bool ScaleBf16, int SplitK, bool S4Ba = false>
struct EsimdInt4SymGemm16x128FactoredSplitKKernel {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    int M;
    int N;
    int K;
    float* Part; // size: SplitK * M * N floats

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        run_int4sym_16x128_factored<ScaleBf16, false, SplitK, S4Ba>(it, A, W, S, nullptr, M, N, K, Part);
    }
};

template <int SplitK>
struct Int4SymSplitKReduceVec8Kernel {
    const float* Part;
    bf16* C;
    int total;
    void operator()(sycl::id<1> idx) const {
        const int i = static_cast<int>(idx[0]) * 8;
        if (i + 8 <= total) {
            sycl::vec<float, 8> acc = *reinterpret_cast<const sycl::vec<float, 8>*>(Part + i);
#pragma unroll
            for (int k = 1; k < SplitK; ++k) {
                const auto v = *reinterpret_cast<const sycl::vec<float, 8>*>(
                    Part + static_cast<size_t>(k) * static_cast<size_t>(total) + i);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] += v[e];
            }
            sycl::vec<bf16, 8> ov;
#pragma unroll
            for (int e = 0; e < 8; ++e) ov[e] = bf16(acc[e]);
            *reinterpret_cast<sycl::vec<bf16, 8>*>(C + i) = ov;
        }
    }
};

template <int SplitK>
struct Int4SymSplitKReduceVec8L0Kernel {
    const float* Part;
    bf16* C;
    int total;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const int i = static_cast<int>(item.get_global_id(0)) * 8;
        if (i + 8 <= total) {
            sycl::vec<float, 8> acc = *reinterpret_cast<const sycl::vec<float, 8>*>(Part + i);
#pragma unroll
            for (int k = 1; k < SplitK; ++k) {
                const auto v = *reinterpret_cast<const sycl::vec<float, 8>*>(
                    Part + static_cast<size_t>(k) * static_cast<size_t>(total) + i);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] += v[e];
            }
            sycl::vec<bf16, 8> ov;
#pragma unroll
            for (int e = 0; e < 8; ++e) ov[e] = bf16(acc[e]);
            *reinterpret_cast<sycl::vec<bf16, 8>*>(C + i) = ov;
        }
    }
};

// Phase 3: Fused SplitK reduce + post_norm_residual + next_rms_norm (WG=256, SG=16, H<=8192).
// Keeps reduced projection in FP32 registers (even more accurate than BF16 round-trip) and
// eliminates 1 barrier + 1 launch + proj_out DRAM R/W per o_proj/mlp_down.
template <int SplitK>
struct Int4SymSplitKReducePostNormRmsL0Kernel {
    const float* Part;
    bf16* hidden;
    const bf16* post_w;
    const bf16* next_w;
    bf16* norm_out;
    int total;
    int H;
    float post_eps;
    float next_eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const size_t row = item.get_group(0);
        const int n8 = H >> 3;
        const size_t row_off8 = row * static_cast<size_t>(n8);
        const size_t roff = row * static_cast<size_t>(H);

        auto grp = item.get_group();
        auto sg = item.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int sg_lane = static_cast<int>(sg.get_local_linear_id());

        auto wg_rsqrt = [&](float sum_sq, float eps) -> float {
            sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            if (sg_lane == 0) (*smem)[sg_id] = sum_sq;
            item.barrier(sycl::access::fence_space::local_space);
            if (sg_id == 0) {
                const float tot = sycl::reduce_over_group(sg, (*smem)[sg_lane], sycl::plus<float>());
                if (sg_lane == 0) (*smem)[0] = sycl::rsqrt(tot / static_cast<float>(H) + eps);
            }
            item.barrier(sycl::access::fence_space::local_space);
            return (*smem)[0];
        };

        using vec8_bf16 = sycl::vec<bf16, 8>;
        using vec8_f32 = sycl::vec<float, 8>;
        auto* h8 = reinterpret_cast<vec8_bf16*>(hidden + roff);
        const auto* pw8 = reinterpret_cast<const vec8_bf16*>(post_w);
        const auto* nw8 = reinterpret_cast<const vec8_bf16*>(next_w);
        auto* o8 = reinterpret_cast<vec8_bf16*>(norm_out + roff);

        constexpr int kMaxV = 4; // H <= 8192 (n8 <= 1024)
        vec8_f32 sv_reg[kMaxV];
        vec8_bf16 hv_reg[kMaxV];
        float sum_s = 0.0f;
#pragma unroll
        for (int t = 0; t < kMaxV; ++t) {
            const int i = lid + t * 256;
            if (i < n8) {
                const size_t idx_f = (row_off8 + static_cast<size_t>(i)) * 8u;
                vec8_f32 acc = *reinterpret_cast<const vec8_f32*>(Part + idx_f);
#pragma unroll
                for (int k = 1; k < SplitK; ++k) {
                    const vec8_f32 v = *reinterpret_cast<const vec8_f32*>(
                        Part + static_cast<size_t>(k) * static_cast<size_t>(total) + idx_f);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[e] += v[e];
                }
                sv_reg[t] = acc;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    sum_s = sycl::fma(acc[e], acc[e], sum_s);
                }
            }
        }
        const float inv_post = wg_rsqrt(sum_s, post_eps);
        float sum_h = 0.0f;
#pragma unroll
        for (int t = 0; t < kMaxV; ++t) {
            const int i = lid + t * 256;
            if (i < n8) {
                const vec8_bf16 hv = h8[i];
                const vec8_bf16 pw = pw8[i];
                vec8_bf16 nh;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const bf16 nrm = bf16(sv_reg[t][e] * inv_post * static_cast<float>(pw[e]));
                    const bf16 res = bf16(static_cast<float>(hv[e]) + static_cast<float>(nrm));
                    nh[e] = res;
                    const float f = static_cast<float>(res);
                    sum_h = sycl::fma(f, f, sum_h);
                }
                hv_reg[t] = nh;
                h8[i] = nh;
            }
        }
        const float inv_next = wg_rsqrt(sum_h, next_eps);
#pragma unroll
        for (int t = 0; t < kMaxV; ++t) {
            const int i = lid + t * 256;
            if (i < n8) {
                const vec8_bf16 nw = nw8[i];
                vec8_bf16 ov;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    ov[e] = bf16(static_cast<float>(hv_reg[t][e]) * inv_next * static_cast<float>(nw[e]));
                }
                o8[i] = ov;
            }
        }
    }
};

template <QuantKind Kind, bool ScaleBf16>
void dispatch_4bit_gemm_eager(Context& ctx,
                              const uint8_t* w_packed,
                              const void* scales,
                              const bf16* a,
                              bf16* c,
                              int M,
                              int N,
                              int K) {
    auto& q = ctx.sycl_queue();
    const bool c_aligned64 = (reinterpret_cast<uintptr_t>(c) & 63u) == 0;
    const bool c_aligned16 = (reinterpret_cast<uintptr_t>(c) & 15u) == 0;
    if ((M >= 2 && M <= 16) && ((K & 255) == 0) && (K >= 256) && ((N & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_packed) & 63u) == 0) &&
        ((reinterpret_cast<uintptr_t>(a) & 31u) == 0) &&
        ((reinterpret_cast<uintptr_t>(scales) & 15u) == 0) && c_aligned16) {
        if constexpr (Kind == QuantKind::INT4Sym || Kind == QuantKind::INT4SymS4Ba) {
            constexpr bool kS4Ba = (Kind == QuantKind::INT4SymS4Ba);
            const int grid_n = (N + 127) / 128;
            auto ndr = sycl::nd_range<1>(static_cast<size_t>(grid_n) * 16u, 16u);
            q.parallel_for(ndr, EsimdInt4SymGemm16x256Kernel<ScaleBf16, kS4Ba>{a, w_packed, scales, c, M, N, K});
            return;
        }
    }
    if ((M >= 5 && M <= 16) && ((K & 127) == 0) && ((N & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_packed) & 63u) == 0) &&
        ((reinterpret_cast<uintptr_t>(a) & 31u) == 0) && c_aligned16) {
        const int grid_n = (N + 127) / 128;
        if constexpr (Kind == QuantKind::INT4Sym || Kind == QuantKind::INT4SymS4Ba) {
            constexpr bool kS4Ba = (Kind == QuantKind::INT4SymS4Ba);
            // C1m: Single-barrier BK=256 (128B W burst) beats SplitK=4 by 1.24-1.50x on mlp_down/o_proj/qkv.
            if (((K & 255) == 0) && (K >= 256) && ((reinterpret_cast<uintptr_t>(scales) & 15u) == 0)) {
                auto ndr = sycl::nd_range<1>(static_cast<size_t>(grid_n) * 16u, 16u);
                q.parallel_for(ndr, EsimdInt4SymGemm16x256Kernel<ScaleBf16, kS4Ba>{a, w_packed, scales, c, M, N, K});
                return;
            }
            // SplitK=4 fallback for K % 256 != 0 narrow-N, large-K shapes.
            const bool use_sk4 = (K >= 6144) && (grid_n <= 64) && ((K >> 7) >= 16);
            if (use_sk4) {
                const int tot = M * N;
                auto* part = static_cast<float*>(ctx.scratch_buffer(static_cast<size_t>(4) * static_cast<size_t>(tot) * sizeof(float)));
                auto ndr = sycl::nd_range<1>(static_cast<size_t>(grid_n * 4) * 16u, 16u);
                q.parallel_for(ndr, EsimdInt4SymGemm16x128FactoredSplitKKernel<ScaleBf16, 4, kS4Ba>{a, w_packed, scales, M, N, K, part});
                q.parallel_for(sycl::range<1>(static_cast<size_t>((tot + 7) / 8)), Int4SymSplitKReduceVec8Kernel<4>{part, c, tot});
            } else {
                auto ndr = sycl::nd_range<1>(static_cast<size_t>(grid_n) * 16u, 16u);
                q.parallel_for(ndr, EsimdInt4SymGemm16x128FactoredKernel<ScaleBf16, false, kS4Ba>{a, w_packed, scales, c, M, N, K});
            }
        } else {
            auto ndr = sycl::nd_range<1>(static_cast<size_t>(grid_n) * 16u, 16u);
            q.parallel_for(ndr, Esimd4BitGemm16x128Kernel<Kind, ScaleBf16, false>{a, w_packed, scales, c, M, N, K});
        }
        return;
    }

    if (M <= 64) {
        const int grid_m = (M + 63) / 64;
        const int grid_n = (N + 127) / 128;
        auto ndr = sycl::nd_range<1>(static_cast<size_t>(grid_m * grid_n) * 32, 32);
        if ((M % 64 == 0) && (N % 128 == 0) && c_aligned16) {
            q.parallel_for(ndr, Esimd4BitGemm64x128UnguardedKernel<Kind, ScaleBf16>{a, w_packed, scales, c, N, K, grid_n});
        } else {
            q.parallel_for(ndr, Esimd4BitGemm64x128GuardedKernel<Kind, ScaleBf16>{a, w_packed, scales, c, M, N, K, grid_n});
        }
        return;
    }

    if constexpr (Kind == QuantKind::INT4Sym || Kind == QuantKind::INT4SymS4Ba) {
        // C5-1: Split off tiny M % 128 tails onto the 16x256/64x128 kernels instead of
        // wasting a full 128-row 128x256 wave (mlp_down_262: 2.69->2.19ms, mlp_down_170: 1.82->1.58ms).
        if (M > 128 && (M % 128) != 0 && ((K & 255) == 0) && (K >= 256) && ((N & 7) == 0) &&
            ((reinterpret_cast<uintptr_t>(w_packed) & 63u) == 0) &&
            ((reinterpret_cast<uintptr_t>(a) & 31u) == 0) &&
            ((reinterpret_cast<uintptr_t>(scales) & 15u) == 0) && c_aligned16) {
            const int m_full = (M / 128) * 128;
            const int m_tail = M - m_full;
            const bool split_tail = (m_tail <= 16 && N >= 6656) || (m_tail <= 48 && K >= 16384);
            if (split_tail) {
                dispatch_4bit_gemm_eager<Kind, ScaleBf16>(ctx, w_packed, scales, a, c, m_full, N, K);
                dispatch_4bit_gemm_eager<Kind, ScaleBf16>(
                    ctx, w_packed, scales,
                    a + static_cast<size_t>(m_full) * static_cast<size_t>(K),
                    c + static_cast<size_t>(m_full) * static_cast<size_t>(N),
                    m_tail, N, K);
                return;
            }
        }
    }

    if (M >= 192 && (N % 256 == 0) && c_aligned64) {
        const int grid_m = (M + 127) / 128;
        const int grid_n = N / 256;
        const int wgs = grid_m * grid_n;
        if (wgs >= 32 && ((wgs % 32 == 0) || N >= 16384 || K >= 6144)) {
            const int swz = choose_swizzle(grid_m, grid_n);
            auto ndr = sycl::nd_range<1>(static_cast<size_t>(wgs) * 32, 32);
            if (M % 128 == 0) {
                q.parallel_for(ndr, Esimd4BitGemm128x256UnguardedKernel<Kind, ScaleBf16, false>{
                    a, w_packed, scales, c, N, K, grid_n, swz});
            } else {
                q.parallel_for(ndr, Esimd4BitGemm128x256GuardedKernel<Kind, ScaleBf16, false>{
                    a, w_packed, scales, c, M, N, K, grid_n, swz});
            }
            return;
        }
    }

    const int grid_m = (M + 127) / 128;
    const int grid_n = (N + 127) / 128;
    const int swz = choose_swizzle(grid_m, grid_n);
    auto ndr = sycl::nd_range<1>(static_cast<size_t>(grid_m * grid_n) * 32, 32);
    if ((M % 128 == 0) && (N % 128 == 0) && c_aligned64) {
        q.parallel_for(ndr, Esimd4BitGemm128x128UnguardedKernel<Kind, ScaleBf16>{
            a, w_packed, scales, c, N, K, grid_n, swz});
    } else {
        q.parallel_for(ndr, Esimd4BitGemm128x128GuardedKernel<Kind, ScaleBf16>{
            a, w_packed, scales, c, M, N, K, grid_n, swz});
    }
}

template <QuantKind Kind, bool ScaleBf16>
void dispatch_4bit_swiglu_gemm_eager(sycl::queue& q,
                                     const uint8_t* w_packed,
                                     const void* scales,
                                     const bf16* a,
                                     bf16* out,
                                     int M,
                                     int ff_dim,
                                     int K) {
    if ((M >= 5 && M <= 16) && ((K & 127) == 0) && ((ff_dim & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_packed) & 63u) == 0) &&
        ((reinterpret_cast<uintptr_t>(a) & 31u) == 0) &&
        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0)) {
        const int wgs = (ff_dim + 127) / 128;
        auto ndr = sycl::nd_range<1>(static_cast<size_t>(wgs) * 16u, 16u);
        if constexpr (Kind == QuantKind::INT4Sym || Kind == QuantKind::INT4SymS4Ba) {
            constexpr bool kS4Ba = (Kind == QuantKind::INT4SymS4Ba);
            q.parallel_for(ndr, EsimdInt4SymGemm16x128FactoredKernel<ScaleBf16, true, kS4Ba>{a, w_packed, scales, out, M, ff_dim, K});
        } else {
            q.parallel_for(ndr, Esimd4BitGemm16x128Kernel<Kind, ScaleBf16, true>{a, w_packed, scales, out, M, ff_dim, K});
        }
        return;
    }
    if constexpr (Kind == QuantKind::INT4Sym || Kind == QuantKind::INT4SymS4Ba) {
        // C5-1: Split off tiny M % 128 <= 16 tails onto 16x128 fused SwiGLU instead of
        // wasting a full 128-row wave (mlp_gu_262: 3.67->3.07ms).
        if (M > 128 && (M % 128) != 0 && ((K & 127) == 0) && ((ff_dim & 7) == 0) &&
            (ff_dim >= 4096) &&
            ((reinterpret_cast<uintptr_t>(w_packed) & 63u) == 0) &&
            ((reinterpret_cast<uintptr_t>(a) & 31u) == 0) &&
            ((reinterpret_cast<uintptr_t>(out) & 15u) == 0)) {
            const int m_full = (M / 128) * 128;
            const int m_tail = M - m_full;
            if (m_tail <= 16) {
                dispatch_4bit_swiglu_gemm_eager<Kind, ScaleBf16>(q, w_packed, scales, a, out, m_full, ff_dim, K);
                dispatch_4bit_swiglu_gemm_eager<Kind, ScaleBf16>(
                    q, w_packed, scales,
                    a + static_cast<size_t>(m_full) * static_cast<size_t>(K),
                    out + static_cast<size_t>(m_full) * static_cast<size_t>(ff_dim),
                    m_tail, ff_dim, K);
                return;
            }
        }
    }

    const int grid_m = (M + 127) / 128;
    const int grid_n = ff_dim / 128;
    const int swz = choose_swizzle(grid_m, grid_n);
    auto ndr = sycl::nd_range<1>(static_cast<size_t>(grid_m * grid_n) * 32, 32);
    if (M % 128 == 0) {
        q.parallel_for(ndr, Esimd4BitGemm128x256UnguardedKernel<Kind, ScaleBf16, true>{
            a, w_packed, scales, out, ff_dim, K, grid_n, swz});
    } else {
        q.parallel_for(ndr, Esimd4BitGemm128x256GuardedKernel<Kind, ScaleBf16, true>{
            a, w_packed, scales, out, M, ff_dim, K, grid_n, swz});
    }
}

template <bool ScaleBf16, bool FusedSwiglu>
static bool append_nf4_16x128_l0_impl(Context& ctx,
                                      ze_command_list_handle_t cmd_list,
                                      const uint8_t* w_packed,
                                      const void* scales,
                                      const bf16* a,
                                      bf16* c,
                                      int M,
                                      int N,
                                      int K) {
    const char* key = FusedSwiglu
        ? (ScaleBf16 ? "nf4_gemm_16x128_sw_bf16" : "nf4_gemm_16x128_sw_f32")
        : (ScaleBf16 ? "nf4_gemm_16x128_bf16" : "nf4_gemm_16x128_f32");
    using KernelT = Esimd4BitGemm16x128Kernel<QuantKind::NF4, ScaleBf16, FusedSwiglu>;
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KernelT>(ctx, key, 7).ze_kernel;
    if (zeKernelSetArgumentValue(zk, 0, sizeof(a), &a) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 1, sizeof(w_packed), &w_packed) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 2, sizeof(scales), &scales) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 3, sizeof(c), &c) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 4, sizeof(M), &M) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 5, sizeof(N), &N) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 6, sizeof(K), &K) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_nf4_16x128_l0_impl: zeKernelSetArgumentValue failed");
    }
    if (zeKernelSetGroupSize(zk, 16, 1, 1) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_nf4_16x128_l0_impl: zeKernelSetGroupSize failed");
    }
    ze_group_count_t d{static_cast<uint32_t>((N + 127) / 128), 1, 1};
    if (zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_nf4_16x128_l0_impl: zeCommandListAppendLaunchKernel failed");
    }
    return true;
}

template <bool ScaleBf16, bool FusedSwiglu, bool S4Ba = false>
static bool append_int4_16x128_l0_impl(Context& ctx,
                                       ze_command_list_handle_t cmd_list,
                                       const uint8_t* w_packed,
                                       const void* scales,
                                       const bf16* a,
                                       bf16* c,
                                       int M,
                                       int N,
                                       int K) {
    if constexpr (!FusedSwiglu) {
        if (((K & 255) == 0) && (K >= 256) && ((reinterpret_cast<uintptr_t>(scales) & 15u) == 0)) {
            const char* key256 = S4Ba
                ? (ScaleBf16 ? "int4_gemm_16x256_b256_bf16_s4ba" : "int4_gemm_16x256_b256_f32_s4ba")
                : (ScaleBf16 ? "int4_gemm_16x256_b256_bf16" : "int4_gemm_16x256_b256_f32");
            using Kernel256T = EsimdInt4SymGemm16x256Kernel<ScaleBf16, S4Ba>;
            if (false) {
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
                    Kernel256T{nullptr, nullptr, nullptr, nullptr, 0, 0, 0});
            }
            ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<Kernel256T>(ctx, key256, 7).ze_kernel;
            if (zeKernelSetArgumentValue(zk, 0, sizeof(a), &a) != ZE_RESULT_SUCCESS ||
                zeKernelSetArgumentValue(zk, 1, sizeof(w_packed), &w_packed) != ZE_RESULT_SUCCESS ||
                zeKernelSetArgumentValue(zk, 2, sizeof(scales), &scales) != ZE_RESULT_SUCCESS ||
                zeKernelSetArgumentValue(zk, 3, sizeof(c), &c) != ZE_RESULT_SUCCESS ||
                zeKernelSetArgumentValue(zk, 4, sizeof(M), &M) != ZE_RESULT_SUCCESS ||
                zeKernelSetArgumentValue(zk, 5, sizeof(N), &N) != ZE_RESULT_SUCCESS ||
                zeKernelSetArgumentValue(zk, 6, sizeof(K), &K) != ZE_RESULT_SUCCESS) {
                throw AurexException("append_int4_16x128_l0_impl(b256): zeKernelSetArgumentValue failed");
            }
            if (zeKernelSetGroupSize(zk, 16, 1, 1) != ZE_RESULT_SUCCESS) {
                throw AurexException("append_int4_16x128_l0_impl(b256): zeKernelSetGroupSize failed");
            }
            ze_group_count_t d{static_cast<uint32_t>((N + 127) / 128), 1, 1};
            if (zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                throw AurexException("append_int4_16x128_l0_impl(b256): zeCommandListAppendLaunchKernel failed");
            }
            return true;
        }
    }
    const char* key = FusedSwiglu
        ? (S4Ba ? (ScaleBf16 ? "int4_gemm_16x128_fact_sw_bf16_s4ba" : "int4_gemm_16x128_fact_sw_f32_s4ba")
                : (ScaleBf16 ? "int4_gemm_16x128_fact_sw_bf16" : "int4_gemm_16x128_fact_sw_f32"))
        : (S4Ba ? (ScaleBf16 ? "int4_gemm_16x128_fact_bf16_s4ba" : "int4_gemm_16x128_fact_f32_s4ba")
                : (ScaleBf16 ? "int4_gemm_16x128_fact_bf16" : "int4_gemm_16x128_fact_f32"));
    using KernelT = EsimdInt4SymGemm16x128FactoredKernel<ScaleBf16, FusedSwiglu, S4Ba>;
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KernelT>(ctx, key, 7).ze_kernel;
    if (zeKernelSetArgumentValue(zk, 0, sizeof(a), &a) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 1, sizeof(w_packed), &w_packed) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 2, sizeof(scales), &scales) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 3, sizeof(c), &c) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 4, sizeof(M), &M) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 5, sizeof(N), &N) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 6, sizeof(K), &K) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x128_l0_impl: zeKernelSetArgumentValue failed");
    }
    if (zeKernelSetGroupSize(zk, 16, 1, 1) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x128_l0_impl: zeKernelSetGroupSize failed");
    }
    ze_group_count_t d{static_cast<uint32_t>((N + 127) / 128), 1, 1};
    if (zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x128_l0_impl: zeCommandListAppendLaunchKernel failed");
    }
    return true;
}

template <bool ScaleBf16, int SplitK, bool S4Ba = false>
static bool append_int4_16x256_splitk_l0_impl(Context& ctx,
                                              ze_command_list_handle_t cmd_list,
                                              const uint8_t* w_packed,
                                              const void* scales,
                                              const bf16* a,
                                              bf16* c,
                                              float* part_scratch,
                                              int M,
                                              int N,
                                              int K) {
    const char* key = (SplitK == 2)
        ? (S4Ba ? (ScaleBf16 ? "int4_gemm_16x256_b256_sk2_bf16_s4ba" : "int4_gemm_16x256_b256_sk2_f32_s4ba")
                : (ScaleBf16 ? "int4_gemm_16x256_b256_sk2_bf16" : "int4_gemm_16x256_b256_sk2_f32"))
        : (S4Ba ? (ScaleBf16 ? "int4_gemm_16x256_b256_sk4_bf16_s4ba" : "int4_gemm_16x256_b256_sk4_f32_s4ba")
                : (ScaleBf16 ? "int4_gemm_16x256_b256_sk4_bf16" : "int4_gemm_16x256_b256_sk4_f32"));
    using KernelT = EsimdInt4SymGemm16x256SplitKKernel<ScaleBf16, SplitK, S4Ba>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            KernelT{});
    }
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KernelT>(ctx, key, 7).ze_kernel;
    if (zeKernelSetArgumentValue(zk, 0, sizeof(a), &a) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 1, sizeof(w_packed), &w_packed) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 2, sizeof(scales), &scales) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 3, sizeof(M), &M) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 4, sizeof(N), &N) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 5, sizeof(K), &K) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 6, sizeof(part_scratch), &part_scratch) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x256_splitk_l0_impl: zeKernelSetArgumentValue failed");
    }
    if (zeKernelSetGroupSize(zk, 16, 1, 1) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x256_splitk_l0_impl: zeKernelSetGroupSize failed");
    }
    const uint32_t grid_n = static_cast<uint32_t>((N + 127) / 128);
    ze_group_count_t d{grid_n * static_cast<uint32_t>(SplitK), 1, 1};
    if (zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x256_splitk_l0_impl: zeCommandListAppendLaunchKernel failed");
    }
    if (zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x256_splitk_l0_impl: zeCommandListAppendBarrier failed");
    }
    const int tot = M * N;
    using RedKernelT = Int4SymSplitKReduceVec8L0Kernel<SplitK>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            RedKernelT{nullptr, nullptr, 0});
    }
    const char* rkey = (SplitK == 2) ? "int4_gemm_16x256_sk2_red_l0" : "int4_gemm_16x128_sk4_red_l0";
    ze_kernel_handle_t zr = ctx.kernel_registry().get_or_load<RedKernelT>(ctx, rkey, 3).ze_kernel;
    if (zeKernelSetArgumentValue(zr, 0, sizeof(part_scratch), &part_scratch) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zr, 1, sizeof(c), &c) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zr, 2, sizeof(tot), &tot) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x256_splitk_l0_impl: reduce setArg failed");
    }
    if (zeKernelSetGroupSize(zr, 256, 1, 1) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x256_splitk_l0_impl: reduce setGroupSize failed");
    }
    const uint32_t vec8 = static_cast<uint32_t>((tot + 7) / 8);
    ze_group_count_t dr{(vec8 + 255u) / 256u, 1, 1};
    if (zeCommandListAppendLaunchKernel(cmd_list, zr, &dr, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x256_splitk_l0_impl: reduce launch failed");
    }
    return true;
}

template <bool ScaleBf16, bool S4Ba = false>
static bool append_int4_16x128_splitk_l0_impl(Context& ctx,
                                              ze_command_list_handle_t cmd_list,
                                              const uint8_t* w_packed,
                                              const void* scales,
                                              const bf16* a,
                                              bf16* c,
                                              float* part_scratch,
                                              int M,
                                              int N,
                                              int K) {
    const char* key = S4Ba
        ? (ScaleBf16 ? "int4_gemm_16x128_fact_sk4_bf16_s4ba" : "int4_gemm_16x128_fact_sk4_f32_s4ba")
        : (ScaleBf16 ? "int4_gemm_16x128_fact_sk4_bf16" : "int4_gemm_16x128_fact_sk4_f32");
    using KernelT = EsimdInt4SymGemm16x128FactoredSplitKKernel<ScaleBf16, 4, S4Ba>;
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KernelT>(ctx, key, 7).ze_kernel;
    if (zeKernelSetArgumentValue(zk, 0, sizeof(a), &a) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 1, sizeof(w_packed), &w_packed) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 2, sizeof(scales), &scales) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 3, sizeof(M), &M) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 4, sizeof(N), &N) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 5, sizeof(K), &K) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 6, sizeof(part_scratch), &part_scratch) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x128_splitk_l0_impl: zeKernelSetArgumentValue failed");
    }
    if (zeKernelSetGroupSize(zk, 16, 1, 1) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x128_splitk_l0_impl: zeKernelSetGroupSize failed");
    }
    const uint32_t grid_n = static_cast<uint32_t>((N + 127) / 128);
    ze_group_count_t d{grid_n * 4u, 1, 1};
    if (zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x128_splitk_l0_impl: zeCommandListAppendLaunchKernel failed");
    }
    if (zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x128_splitk_l0_impl: zeCommandListAppendBarrier failed");
    }
    const int tot = M * N;
    using RedKernelT = Int4SymSplitKReduceVec8L0Kernel<4>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            RedKernelT{nullptr, nullptr, 0});
    }
    ze_kernel_handle_t zr = ctx.kernel_registry().get_or_load<RedKernelT>(ctx, "int4_gemm_16x128_sk4_red_l0", 3).ze_kernel;
    if (zeKernelSetArgumentValue(zr, 0, sizeof(part_scratch), &part_scratch) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zr, 1, sizeof(c), &c) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zr, 2, sizeof(tot), &tot) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x128_splitk_l0_impl: reduce setArg failed");
    }
    if (zeKernelSetGroupSize(zr, 256, 1, 1) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x128_splitk_l0_impl: reduce setGroupSize failed");
    }
    const uint32_t vec8 = static_cast<uint32_t>((tot + 7) / 8);
    ze_group_count_t dr{(vec8 + 255u) / 256u, 1, 1};
    if (zeCommandListAppendLaunchKernel(cmd_list, zr, &dr, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x128_splitk_l0_impl: reduce launch failed");
    }
    return true;
}

template <typename KernelT>
std::string append_gemm_9arg_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const char* key,
                                const bf16* a, const uint8_t* w, const void* s, bf16* c,
                                int M, int N, int K, int grid_n, int swz, uint32_t wgs) {
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KernelT>(ctx, key, 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a), &a), "nf4gemm9 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(w), &w), "nf4gemm9 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(s), &s), "nf4gemm9 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(c), &c), "nf4gemm9 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(M), &M), "nf4gemm9 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "nf4gemm9 arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "nf4gemm9 arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "nf4gemm9 arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swz), &swz), "nf4gemm9 arg8");
    ze_check(zeKernelSetGroupSize(zk, 32, 1, 1), "setGroupSize(nf4gemm9)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(nf4gemm9)");
    return key;
}

template <typename KernelT>
std::string append_gemm_8arg_swz_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const char* key,
                                    const bf16* a, const uint8_t* w, const void* s, bf16* c,
                                    int N, int K, int grid_n, int swz, uint32_t wgs) {
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KernelT>(ctx, key, 8).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a), &a), "nf4gemm8s arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(w), &w), "nf4gemm8s arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(s), &s), "nf4gemm8s arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(c), &c), "nf4gemm8s arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "nf4gemm8s arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "nf4gemm8s arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "nf4gemm8s arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "nf4gemm8s arg7");
    ze_check(zeKernelSetGroupSize(zk, 32, 1, 1), "setGroupSize(nf4gemm8s)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(nf4gemm8s)");
    return key;
}

template <typename KernelT>
std::string append_gemm_8arg_m_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const char* key,
                                  const bf16* a, const uint8_t* w, const void* s, bf16* c,
                                  int M, int N, int K, int grid_n, uint32_t wgs) {
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KernelT>(ctx, key, 8).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a), &a), "nf4gemm8m arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(w), &w), "nf4gemm8m arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(s), &s), "nf4gemm8m arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(c), &c), "nf4gemm8m arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(M), &M), "nf4gemm8m arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "nf4gemm8m arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "nf4gemm8m arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "nf4gemm8m arg7");
    ze_check(zeKernelSetGroupSize(zk, 32, 1, 1), "setGroupSize(nf4gemm8m)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(nf4gemm8m)");
    return key;
}

template <typename KernelT>
std::string append_gemm_7arg_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const char* key,
                                const bf16* a, const uint8_t* w, const void* s, bf16* c,
                                int N, int K, int grid_n, uint32_t wgs) {
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KernelT>(ctx, key, 7).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a), &a), "nf4gemm7 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(w), &w), "nf4gemm7 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(s), &s), "nf4gemm7 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(c), &c), "nf4gemm7 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "nf4gemm7 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "nf4gemm7 arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "nf4gemm7 arg6");
    ze_check(zeKernelSetGroupSize(zk, 32, 1, 1), "setGroupSize(nf4gemm7)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(nf4gemm7)");
    return key;
}

template <QuantKind Kind, bool ScaleBf16>
std::string dispatch_4bit_gemm_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const uint8_t* w_packed, const void* scales,
                                  const bf16* a, bf16* c,
                                  int M, int N, int K) {
    constexpr bool is_nf4 = (Kind == QuantKind::NF4);
    const bool c_aligned64 = (reinterpret_cast<uintptr_t>(c) & 63u) == 0;
    const bool c_aligned16 = (reinterpret_cast<uintptr_t>(c) & 15u) == 0;

    if (M <= 64) {
        const int grid_m = (M + 63) / 64;
        const int grid_n = (N + 127) / 128;
        const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
        if ((M % 64 == 0) && (N % 128 == 0) && c_aligned16) {
            return append_gemm_7arg_l0<Esimd4BitGemm64x128UnguardedKernel<Kind, ScaleBf16>>(
                ctx, cmd_list,
                is_nf4 ? (ScaleBf16 ? "gemm_nf4_64x128_u_bf16" : "gemm_nf4_64x128_u_f32")
                       : (ScaleBf16 ? "gemm_int4_64x128_u_bf16" : "gemm_int4_64x128_u_f32"),
                a, w_packed, scales, c, N, K, grid_n, wgs);
        }
        return append_gemm_8arg_m_l0<Esimd4BitGemm64x128GuardedKernel<Kind, ScaleBf16>>(
            ctx, cmd_list,
            is_nf4 ? (ScaleBf16 ? "gemm_nf4_64x128_g_bf16" : "gemm_nf4_64x128_g_f32")
                   : (ScaleBf16 ? "gemm_int4_64x128_g_bf16" : "gemm_int4_64x128_g_f32"),
            a, w_packed, scales, c, M, N, K, grid_n, wgs);
    }

    if (M >= 192 && (N % 256 == 0) && c_aligned64) {
        const int grid_m = (M + 127) / 128;
        const int grid_n = N / 256;
        const int wgs = grid_m * grid_n;
        if (wgs >= 32 && ((wgs % 32 == 0) || N >= 16384 || K >= 6144)) {
            const int swz = choose_swizzle(grid_m, grid_n);
            if (M % 128 == 0) {
                return append_gemm_8arg_swz_l0<Esimd4BitGemm128x256UnguardedKernel<Kind, ScaleBf16, false>>(
                    ctx, cmd_list,
                    is_nf4 ? (ScaleBf16 ? "gemm_nf4_128x256_u_bf16" : "gemm_nf4_128x256_u_f32")
                           : (ScaleBf16 ? "gemm_int4_128x256_u_bf16" : "gemm_int4_128x256_u_f32"),
                    a, w_packed, scales, c, N, K, grid_n, swz, static_cast<uint32_t>(wgs));
            }
            return append_gemm_9arg_l0<Esimd4BitGemm128x256GuardedKernel<Kind, ScaleBf16, false>>(
                ctx, cmd_list,
                is_nf4 ? (ScaleBf16 ? "gemm_nf4_128x256_g_bf16" : "gemm_nf4_128x256_g_f32")
                       : (ScaleBf16 ? "gemm_int4_128x256_g_bf16" : "gemm_int4_128x256_g_f32"),
                a, w_packed, scales, c, M, N, K, grid_n, swz, static_cast<uint32_t>(wgs));
        }
    }

    const int grid_m = (M + 127) / 128;
    const int grid_n = (N + 127) / 128;
    const int swz = choose_swizzle(grid_m, grid_n);
    const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
    if ((M % 128 == 0) && (N % 128 == 0) && c_aligned64) {
        return append_gemm_8arg_swz_l0<Esimd4BitGemm128x128UnguardedKernel<Kind, ScaleBf16>>(
            ctx, cmd_list,
            is_nf4 ? (ScaleBf16 ? "gemm_nf4_128x128_u_bf16" : "gemm_nf4_128x128_u_f32")
                   : (ScaleBf16 ? "gemm_int4_128x128_u_bf16" : "gemm_int4_128x128_u_f32"),
            a, w_packed, scales, c, N, K, grid_n, swz, wgs);
    }
    return append_gemm_9arg_l0<Esimd4BitGemm128x128GuardedKernel<Kind, ScaleBf16>>(
        ctx, cmd_list,
        is_nf4 ? (ScaleBf16 ? "gemm_nf4_128x128_g_bf16" : "gemm_nf4_128x128_g_f32")
               : (ScaleBf16 ? "gemm_int4_128x128_g_bf16" : "gemm_int4_128x128_g_f32"),
        a, w_packed, scales, c, M, N, K, grid_n, swz, wgs);
}

template <QuantKind Kind, bool ScaleBf16>
std::string dispatch_4bit_swiglu_gemm_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                         const uint8_t* w_packed, const void* scales,
                                         const bf16* a, bf16* out,
                                         int M, int ff_dim, int K) {
    constexpr bool is_nf4 = (Kind == QuantKind::NF4);
    const int grid_m = (M + 127) / 128;
    const int grid_n = ff_dim / 128;
    const int swz = choose_swizzle(grid_m, grid_n);
    const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
    if (M % 128 == 0) {
        return append_gemm_8arg_swz_l0<Esimd4BitGemm128x256UnguardedKernel<Kind, ScaleBf16, true>>(
            ctx, cmd_list,
            is_nf4 ? (ScaleBf16 ? "gemm_nf4_swiglu_u_bf16" : "gemm_nf4_swiglu_u_f32")
                   : (ScaleBf16 ? "gemm_int4_swiglu_u_bf16" : "gemm_int4_swiglu_u_f32"),
            a, w_packed, scales, out, ff_dim, K, grid_n, swz, wgs);
    }
    return append_gemm_9arg_l0<Esimd4BitGemm128x256GuardedKernel<Kind, ScaleBf16, true>>(
        ctx, cmd_list,
        is_nf4 ? (ScaleBf16 ? "gemm_nf4_swiglu_g_bf16" : "gemm_nf4_swiglu_g_f32")
               : (ScaleBf16 ? "gemm_int4_swiglu_g_bf16" : "gemm_int4_swiglu_g_f32"),
        a, w_packed, scales, out, M, ff_dim, K, grid_n, swz, wgs);
}

bool nf4_esimd_gemm_eligible(const TensorView& A, const TensorView& W_packed,
                             const TensorView& absmax, const TensorView& C,
                             int group_size) {
    if (!A.valid() || !W_packed.valid() || !absmax.valid() || !C.valid() ||
        A.dtype != DType::BF16 || W_packed.dtype != DType::U8 || C.dtype != DType::BF16 ||
        (absmax.dtype != DType::F32 && absmax.dtype != DType::BF16) ||
        group_size != 64) {
        return false;
    }
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(W_packed.shape[0]);
    if (M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0 ||
        W_packed.shape[1] * 2 != K || C.shape[0] != M || C.shape[1] != N) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(A.data) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W_packed.data) & 31u) != 0)) {
        return false;
    }
    return true;
}

void validate_4bit_swiglu_gemm(const char* op_name,
                               const TensorView& A, const TensorView& W_packed,
                               const TensorView& scales, const TensorView& Out,
                               int group_size, int& M, int& ff_dim, int& K) {
    if (!A.valid() || !W_packed.valid() || !scales.valid() || !Out.valid() ||
        A.ndim != 2 || W_packed.ndim != 2 || Out.ndim != 2 ||
        A.dtype != DType::BF16 || W_packed.dtype != DType::U8 || Out.dtype != DType::BF16 ||
        (scales.dtype != DType::F32 && scales.dtype != DType::BF16)) {
        throw AurexException(std::string(op_name) + " requires BF16 A/Out, U8 W_packed, F32/BF16 scales");
    }
    if (group_size != 64) {
        throw AurexException(std::string(op_name) + " requires group_size == 64");
    }
    M = static_cast<int>(A.shape[0]);
    K = static_cast<int>(A.shape[1]);
    if ((W_packed.shape[0] & 1) != 0) {
        throw AurexException(std::string(op_name) + " requires even W_packed.shape[0] = 2*ff_dim");
    }
    ff_dim = static_cast<int>(W_packed.shape[0] / 2);
    if (M <= 0 || ff_dim <= 0 || (ff_dim & 127) != 0 || K <= 0 || (K & 63) != 0 ||
        W_packed.shape[1] * 2 != K || Out.shape[0] != M || Out.shape[1] != ff_dim) {
        throw AurexException(std::string(op_name) + " requires ff_dim % 128 == 0, K % 64 == 0, and matching shapes");
    }
    if (((reinterpret_cast<uintptr_t>(A.data) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W_packed.data) & 31u) != 0) ||
        ((reinterpret_cast<uintptr_t>(Out.data) & 31u) != 0)) {
        throw AurexException(std::string(op_name) + " requires 64B-aligned A and 32B-aligned W_packed/Out");
    }
}

} // namespace

void gemm_nf4_gate_up_swiglu_bf16(Context& ctx, const TensorView& A,
                                  const TensorView& W_packed, const TensorView& absmax,
                                  const TensorView& Out, int group_size) {
    int M = 0, ff_dim = 0, K = 0;
    validate_4bit_swiglu_gemm("gemm_nf4_gate_up_swiglu_bf16", A, W_packed, absmax, Out, group_size, M, ff_dim, K);
    auto& q = ctx.sycl_queue();
    if (absmax.dtype == DType::BF16) {
        dispatch_4bit_swiglu_gemm_eager<QuantKind::NF4, true>(
            q, W_packed.ptr<uint8_t>(), absmax.data, A.ptr<bf16>(), Out.ptr<bf16>(), M, ff_dim, K);
    } else {
        dispatch_4bit_swiglu_gemm_eager<QuantKind::NF4, false>(
            q, W_packed.ptr<uint8_t>(), absmax.data, A.ptr<bf16>(), Out.ptr<bf16>(), M, ff_dim, K);
    }
}

void gemm_int4_gate_up_swiglu_bf16(Context& ctx, const TensorView& A,
                                   const TensorView& W_packed, const TensorView& scales,
                                   const TensorView& Out, int group_size, bool s4_ba) {
    int M = 0, ff_dim = 0, K = 0;
    validate_4bit_swiglu_gemm("gemm_int4_gate_up_swiglu_bf16", A, W_packed, scales, Out, group_size, M, ff_dim, K);
    auto& q = ctx.sycl_queue();
    if (s4_ba) {
        if (scales.dtype == DType::BF16) {
            dispatch_4bit_swiglu_gemm_eager<QuantKind::INT4SymS4Ba, true>(
                q, W_packed.ptr<uint8_t>(), scales.data, A.ptr<bf16>(), Out.ptr<bf16>(), M, ff_dim, K);
        } else {
            dispatch_4bit_swiglu_gemm_eager<QuantKind::INT4SymS4Ba, false>(
                q, W_packed.ptr<uint8_t>(), scales.data, A.ptr<bf16>(), Out.ptr<bf16>(), M, ff_dim, K);
        }
        return;
    }
    if (scales.dtype == DType::BF16) {
        dispatch_4bit_swiglu_gemm_eager<QuantKind::INT4Sym, true>(
            q, W_packed.ptr<uint8_t>(), scales.data, A.ptr<bf16>(), Out.ptr<bf16>(), M, ff_dim, K);
    } else {
        dispatch_4bit_swiglu_gemm_eager<QuantKind::INT4Sym, false>(
            q, W_packed.ptr<uint8_t>(), scales.data, A.ptr<bf16>(), Out.ptr<bf16>(), M, ff_dim, K);
    }
}

namespace detail {

bool append_gemm_nf4_16x128_l0(Context& ctx,
                               ze_command_list_handle_t cmd_list,
                               const TensorView& W_packed,
                               const TensorView& absmax,
                               const TensorView& x,
                               const TensorView& y,
                               int group_size) {
    if (!cmd_list || group_size != 64 || !W_packed.valid() || !absmax.valid() || !x.valid() || !y.valid()) return false;
    if (x.ndim != 2 || y.ndim != 2 || W_packed.ndim != 2) return false;
    const int M = static_cast<int>(x.shape[0]);
    const int K = static_cast<int>(x.shape[1]);
    const int N = static_cast<int>(W_packed.shape[0]);
    if (M < 5 || M > 16 || (K & 127) != 0 || (N & 7) != 0 || N <= 0 || K <= 0) return false;
    if (static_cast<int>(W_packed.shape[1]) * 2 != K) return false;
    const auto* wp = W_packed.ptr<uint8_t>();
    const auto* xp = x.ptr<bf16>();
    auto* yp = y.ptr<bf16>();
    if (((reinterpret_cast<uintptr_t>(wp) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(xp) & 31u) != 0) ||
        ((reinterpret_cast<uintptr_t>(yp) & 15u) != 0)) {
        return false;
    }
    if (absmax.dtype == DType::BF16) {
        return append_nf4_16x128_l0_impl<true, false>(ctx, cmd_list, wp, absmax.data, xp, yp, M, N, K);
    }
    if (absmax.dtype == DType::F32) {
        return append_nf4_16x128_l0_impl<false, false>(ctx, cmd_list, wp, absmax.data, xp, yp, M, N, K);
    }
    return false;
}

bool append_gemm_nf4_gate_up_swiglu_16x128_l0(Context& ctx,
                                              ze_command_list_handle_t cmd_list,
                                              const TensorView& W_packed,
                                              const TensorView& absmax,
                                              const TensorView& x,
                                              const TensorView& y,
                                              int group_size) {
    if (!cmd_list || group_size != 64 || !W_packed.valid() || !absmax.valid() || !x.valid() || !y.valid()) return false;
    if (x.ndim != 2 || y.ndim != 2 || W_packed.ndim != 2) return false;
    const int M = static_cast<int>(x.shape[0]);
    const int K = static_cast<int>(x.shape[1]);
    const int two_ff = static_cast<int>(W_packed.shape[0]);
    if ((two_ff & 1) != 0) return false;
    const int ff_dim = two_ff / 2;
    if (M < 2 || M > 16 || (K & 127) != 0 || (ff_dim & 7) != 0 || ff_dim <= 0 || K <= 0) return false;
    if (static_cast<int>(W_packed.shape[1]) * 2 != K) return false;
    const auto* wp = W_packed.ptr<uint8_t>();
    const auto* xp = x.ptr<bf16>();
    auto* yp = y.ptr<bf16>();
    if (((reinterpret_cast<uintptr_t>(wp) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(xp) & 31u) != 0) ||
        ((reinterpret_cast<uintptr_t>(yp) & 15u) != 0)) {
        return false;
    }
    if (absmax.dtype == DType::BF16) {
        return append_nf4_16x128_l0_impl<true, true>(ctx, cmd_list, wp, absmax.data, xp, yp, M, ff_dim, K);
    }
    if (absmax.dtype == DType::F32) {
        return append_nf4_16x128_l0_impl<false, true>(ctx, cmd_list, wp, absmax.data, xp, yp, M, ff_dim, K);
    }
    return false;
}

bool append_gemm_int4_16x128_l0(Context& ctx,
                                ze_command_list_handle_t cmd_list,
                                const TensorView& W_packed,
                                const TensorView& scales,
                                const TensorView& x,
                                const TensorView& y,
                                int group_size, bool s4_ba) {
    if (!cmd_list || group_size != 64 || !W_packed.valid() || !scales.valid() || !x.valid() || !y.valid()) return false;
    if (x.ndim != 2 || y.ndim != 2 || W_packed.ndim != 2) return false;
    const int M = static_cast<int>(x.shape[0]);
    const int K = static_cast<int>(x.shape[1]);
    const int N = static_cast<int>(W_packed.shape[0]);
    if (M < 2 || M > 16 || (K & 127) != 0 || (N & 7) != 0 || N <= 0 || K <= 0) return false;
    if (static_cast<int>(W_packed.shape[1]) * 2 != K) return false;
    const auto* wp = W_packed.ptr<uint8_t>();
    const auto* xp = x.ptr<bf16>();
    auto* yp = y.ptr<bf16>();
    if (((reinterpret_cast<uintptr_t>(wp) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(xp) & 31u) != 0) ||
        ((reinterpret_cast<uintptr_t>(yp) & 15u) != 0)) {
        return false;
    }
    if (s4_ba) {
        if (scales.dtype == DType::BF16) {
            return append_int4_16x128_l0_impl<true, false, true>(ctx, cmd_list, wp, scales.data, xp, yp, M, N, K);
        }
        if (scales.dtype == DType::F32) {
            return append_int4_16x128_l0_impl<false, false, true>(ctx, cmd_list, wp, scales.data, xp, yp, M, N, K);
        }
        return false;
    }
    if (scales.dtype == DType::BF16) {
        return append_int4_16x128_l0_impl<true, false>(ctx, cmd_list, wp, scales.data, xp, yp, M, N, K);
    }
    if (scales.dtype == DType::F32) {
        return append_int4_16x128_l0_impl<false, false>(ctx, cmd_list, wp, scales.data, xp, yp, M, N, K);
    }
    return false;
}

template <bool ScaleBf16, int SplitK, bool S4Ba = false>
static bool append_int4_16x256_splitk_pnrnr_l0_impl(Context& ctx,
                                                    ze_command_list_handle_t cmd_list,
                                                    const uint8_t* w_packed,
                                                    const void* scales,
                                                    const bf16* a,
                                                    bf16* hidden,
                                                    const bf16* post_w,
                                                    const bf16* next_w,
                                                    bf16* norm_out,
                                                    float post_eps,
                                                    float next_eps,
                                                    float* part_scratch,
                                                    int M,
                                                    int N,
                                                    int K) {
    const char* key = (SplitK == 2)
        ? (S4Ba ? (ScaleBf16 ? "int4_gemm_16x256_b256_sk2_bf16_s4ba" : "int4_gemm_16x256_b256_sk2_f32_s4ba")
                : (ScaleBf16 ? "int4_gemm_16x256_b256_sk2_bf16" : "int4_gemm_16x256_b256_sk2_f32"))
        : (S4Ba ? (ScaleBf16 ? "int4_gemm_16x256_b256_sk4_bf16_s4ba" : "int4_gemm_16x256_b256_sk4_f32_s4ba")
                : (ScaleBf16 ? "int4_gemm_16x256_b256_sk4_bf16" : "int4_gemm_16x256_b256_sk4_f32"));
    using KernelT = EsimdInt4SymGemm16x256SplitKKernel<ScaleBf16, SplitK, S4Ba>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            KernelT{});
    }
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KernelT>(ctx, key, 7).ze_kernel;
    if (zeKernelSetArgumentValue(zk, 0, sizeof(a), &a) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 1, sizeof(w_packed), &w_packed) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 2, sizeof(scales), &scales) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 3, sizeof(M), &M) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 4, sizeof(N), &N) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 5, sizeof(K), &K) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 6, sizeof(part_scratch), &part_scratch) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x256_splitk_pnrnr_l0_impl: zeKernelSetArgumentValue failed");
    }
    if (zeKernelSetGroupSize(zk, 16, 1, 1) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x256_splitk_pnrnr_l0_impl: zeKernelSetGroupSize failed");
    }
    const uint32_t grid_n = static_cast<uint32_t>((N + 127) / 128);
    ze_group_count_t d{grid_n * static_cast<uint32_t>(SplitK), 1, 1};
    if (zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x256_splitk_pnrnr_l0_impl: launch failed");
    }
    if (zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x256_splitk_pnrnr_l0_impl: barrier failed");
    }
    const int tot = M * N;
    using RedKernelT = Int4SymSplitKReducePostNormRmsL0Kernel<SplitK>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            RedKernelT{nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0.0f, 0.0f});
    }
    const char* rkey = (SplitK == 2) ? "int4_gemm_16x256_sk2_red_pnrnr_l0" : "int4_gemm_16x256_sk4_red_pnrnr_l0";
    ze_kernel_handle_t zr = ctx.kernel_registry().get_or_load<RedKernelT>(ctx, rkey, 9).ze_kernel;
    if (zeKernelSetArgumentValue(zr, 0, sizeof(part_scratch), &part_scratch) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zr, 1, sizeof(hidden), &hidden) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zr, 2, sizeof(post_w), &post_w) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zr, 3, sizeof(next_w), &next_w) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zr, 4, sizeof(norm_out), &norm_out) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zr, 5, sizeof(tot), &tot) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zr, 6, sizeof(N), &N) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zr, 7, sizeof(post_eps), &post_eps) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zr, 8, sizeof(next_eps), &next_eps) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x256_splitk_pnrnr_l0_impl: reduce setArg failed");
    }
    if (zeKernelSetGroupSize(zr, 256, 1, 1) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x256_splitk_pnrnr_l0_impl: reduce setGroupSize failed");
    }
    ze_group_count_t dr{static_cast<uint32_t>(M), 1, 1};
    if (zeCommandListAppendLaunchKernel(cmd_list, zr, &dr, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_int4_16x256_splitk_pnrnr_l0_impl: reduce launch failed");
    }
    return true;
}

bool append_gemm_int4_16x256_splitk_post_norm_rms_l0(Context& ctx,
                                                     ze_command_list_handle_t cmd_list,
                                                     const TensorView& W_packed,
                                                     const TensorView& scales,
                                                     const TensorView& x,
                                                     bf16* hidden,
                                                     const bf16* post_w,
                                                     const bf16* next_w,
                                                     bf16* norm_out,
                                                     float post_eps,
                                                     float next_eps,
                                                     float* part_scratch,
                                                     size_t part_scratch_bytes,
                                                     int group_size,
                                                     bool s4_ba) {
    if (!cmd_list || group_size != 64 || !W_packed.valid() || !scales.valid() || !x.valid() ||
        !hidden || !post_w || !next_w || !norm_out || !part_scratch) {
        return false;
    }
    if (x.ndim != 2 || W_packed.ndim != 2) return false;
    const int M = static_cast<int>(x.shape[0]);
    const int K = static_cast<int>(x.shape[1]);
    const int N = static_cast<int>(W_packed.shape[0]);
    if (M < 2 || M > 16 || (K & 255) != 0 || K < 256 || (N & 7) != 0 || N <= 0 || (N >> 3) > 1024) return false;
    if (static_cast<int>(W_packed.shape[1]) * 2 != K) return false;
    const auto* wp = W_packed.ptr<uint8_t>();
    const auto* xp = x.ptr<bf16>();
    if (((reinterpret_cast<uintptr_t>(wp) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(xp) & 31u) != 0) ||
        ((reinterpret_cast<uintptr_t>(scales.data) & 15u) != 0) ||
        (((reinterpret_cast<uintptr_t>(hidden) | reinterpret_cast<uintptr_t>(post_w) |
           reinterpret_cast<uintptr_t>(next_w) | reinterpret_cast<uintptr_t>(norm_out)) & 15u) != 0)) {
        return false;
    }
    static const int s_b256_sk = []() {
        const char* v = std::getenv("AILA_I4_16X256_SK");
        if (!v || !*v) return 4;
        const int n = std::atoi(v);
        return (n == 1 || n == 2 || n == 4) ? n : 4;
    }();
    static const int s_b256_sk_min_k = []() {
        const char* v = std::getenv("AILA_I4_16X256_SK_MIN_K");
        if (!v || !*v) return 4096;
        const int n = std::atoi(v);
        return (n >= 256) ? n : 4096;
    }();
    const int grid_n_256 = (N + 127) / 128;
    const size_t need_sk = static_cast<size_t>(s_b256_sk) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
    if (s_b256_sk <= 1 || part_scratch_bytes < need_sk || grid_n_256 > 64 || K < s_b256_sk_min_k) {
        return false;
    }
    if (s_b256_sk == 2) {
        if (s4_ba) {
            if (scales.dtype == DType::BF16) return append_int4_16x256_splitk_pnrnr_l0_impl<true, 2, true>(ctx, cmd_list, wp, scales.data, xp, hidden, post_w, next_w, norm_out, post_eps, next_eps, part_scratch, M, N, K);
            if (scales.dtype == DType::F32)  return append_int4_16x256_splitk_pnrnr_l0_impl<false, 2, true>(ctx, cmd_list, wp, scales.data, xp, hidden, post_w, next_w, norm_out, post_eps, next_eps, part_scratch, M, N, K);
        } else {
            if (scales.dtype == DType::BF16) return append_int4_16x256_splitk_pnrnr_l0_impl<true, 2, false>(ctx, cmd_list, wp, scales.data, xp, hidden, post_w, next_w, norm_out, post_eps, next_eps, part_scratch, M, N, K);
            if (scales.dtype == DType::F32)  return append_int4_16x256_splitk_pnrnr_l0_impl<false, 2, false>(ctx, cmd_list, wp, scales.data, xp, hidden, post_w, next_w, norm_out, post_eps, next_eps, part_scratch, M, N, K);
        }
    } else {
        if (s4_ba) {
            if (scales.dtype == DType::BF16) return append_int4_16x256_splitk_pnrnr_l0_impl<true, 4, true>(ctx, cmd_list, wp, scales.data, xp, hidden, post_w, next_w, norm_out, post_eps, next_eps, part_scratch, M, N, K);
            if (scales.dtype == DType::F32)  return append_int4_16x256_splitk_pnrnr_l0_impl<false, 4, true>(ctx, cmd_list, wp, scales.data, xp, hidden, post_w, next_w, norm_out, post_eps, next_eps, part_scratch, M, N, K);
        } else {
            if (scales.dtype == DType::BF16) return append_int4_16x256_splitk_pnrnr_l0_impl<true, 4, false>(ctx, cmd_list, wp, scales.data, xp, hidden, post_w, next_w, norm_out, post_eps, next_eps, part_scratch, M, N, K);
            if (scales.dtype == DType::F32)  return append_int4_16x256_splitk_pnrnr_l0_impl<false, 4, false>(ctx, cmd_list, wp, scales.data, xp, hidden, post_w, next_w, norm_out, post_eps, next_eps, part_scratch, M, N, K);
        }
    }
    return false;
}

bool append_gemm_int4_16x128_splitk_l0(Context& ctx,
                                       ze_command_list_handle_t cmd_list,
                                       const TensorView& W_packed,
                                       const TensorView& scales,
                                       const TensorView& x,
                                       const TensorView& y,
                                       float* part_scratch,
                                       size_t part_scratch_bytes,
                                       int group_size, bool s4_ba) {
    if (!cmd_list || group_size != 64 || !W_packed.valid() || !scales.valid() || !x.valid() || !y.valid()) return false;
    if (x.ndim != 2 || y.ndim != 2 || W_packed.ndim != 2) return false;
    const int M = static_cast<int>(x.shape[0]);
    const int K = static_cast<int>(x.shape[1]);
    const int N = static_cast<int>(W_packed.shape[0]);
    if (M < 2 || M > 16 || (K & 127) != 0 || (N & 7) != 0 || N <= 0 || K <= 0) return false;
    if (static_cast<int>(W_packed.shape[1]) * 2 != K) return false;
    const auto* wp = W_packed.ptr<uint8_t>();
    const auto* xp = x.ptr<bf16>();
    auto* yp = y.ptr<bf16>();
    if (((reinterpret_cast<uintptr_t>(wp) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(xp) & 31u) != 0) ||
        ((reinterpret_cast<uintptr_t>(yp) & 15u) != 0)) {
        return false;
    }
    // C1m/C9-4b: Single-barrier BK=256 (128B W burst) with optional SplitK=2/4 for narrow-N, large-K shapes.
    if (((K & 255) == 0) && (K >= 256) && ((reinterpret_cast<uintptr_t>(scales.data) & 15u) == 0)) {
        static const int s_b256_sk = []() {
            const char* v = std::getenv("AILA_I4_16X256_SK");
            if (!v || !*v) return 4;
            const int n = std::atoi(v);
            return (n == 1 || n == 2 || n == 4) ? n : 4;
        }();
        // S1: the floor is a shape predicate, not just a K size. grid_n_256 <= 64 already
        // keeps the wide mlp_gu (N=19968, grid_n 156) on the single-pass kernel; inside that
        // window every projection with >= 16 BK=256 K-tiles (K >= 4096) is wave-starved
        // (o_proj: K=4096, N=6656, grid_n 52 -> 81 % of the last wave) and SplitK=2/4 cuts
        // that tail. AILA_I4_16X256_SK_MIN_K raises the floor again (16384 = pre-S1).
        static const int s_b256_sk_min_k = []() {
            const char* v = std::getenv("AILA_I4_16X256_SK_MIN_K");
            if (!v || !*v) return 4096;
            const int n = std::atoi(v);
            return (n >= 256) ? n : 4096;
        }();
        const int grid_n_256 = (N + 127) / 128;
        const size_t need_sk = static_cast<size_t>(s_b256_sk) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
        if (s_b256_sk > 1 && part_scratch && part_scratch_bytes >= need_sk &&
            grid_n_256 <= 64 && (K >= s_b256_sk_min_k) && (((M * N) & 7) == 0)) {
            if (s_b256_sk == 2) {
                if (s4_ba) {
                    if (scales.dtype == DType::BF16) return append_int4_16x256_splitk_l0_impl<true, 2, true>(ctx, cmd_list, wp, scales.data, xp, yp, part_scratch, M, N, K);
                    if (scales.dtype == DType::F32)  return append_int4_16x256_splitk_l0_impl<false, 2, true>(ctx, cmd_list, wp, scales.data, xp, yp, part_scratch, M, N, K);
                } else {
                    if (scales.dtype == DType::BF16) return append_int4_16x256_splitk_l0_impl<true, 2, false>(ctx, cmd_list, wp, scales.data, xp, yp, part_scratch, M, N, K);
                    if (scales.dtype == DType::F32)  return append_int4_16x256_splitk_l0_impl<false, 2, false>(ctx, cmd_list, wp, scales.data, xp, yp, part_scratch, M, N, K);
                }
            } else {
                if (s4_ba) {
                    if (scales.dtype == DType::BF16) return append_int4_16x256_splitk_l0_impl<true, 4, true>(ctx, cmd_list, wp, scales.data, xp, yp, part_scratch, M, N, K);
                    if (scales.dtype == DType::F32)  return append_int4_16x256_splitk_l0_impl<false, 4, true>(ctx, cmd_list, wp, scales.data, xp, yp, part_scratch, M, N, K);
                } else {
                    if (scales.dtype == DType::BF16) return append_int4_16x256_splitk_l0_impl<true, 4, false>(ctx, cmd_list, wp, scales.data, xp, yp, part_scratch, M, N, K);
                    if (scales.dtype == DType::F32)  return append_int4_16x256_splitk_l0_impl<false, 4, false>(ctx, cmd_list, wp, scales.data, xp, yp, part_scratch, M, N, K);
                }
            }
        }
        if (s4_ba) {
            if (scales.dtype == DType::BF16) {
                return append_int4_16x128_l0_impl<true, false, true>(ctx, cmd_list, wp, scales.data, xp, yp, M, N, K);
            }
            if (scales.dtype == DType::F32) {
                return append_int4_16x128_l0_impl<false, false, true>(ctx, cmd_list, wp, scales.data, xp, yp, M, N, K);
            }
            return false;
        }
        if (scales.dtype == DType::BF16) {
            return append_int4_16x128_l0_impl<true, false>(ctx, cmd_list, wp, scales.data, xp, yp, M, N, K);
        }
        if (scales.dtype == DType::F32) {
            return append_int4_16x128_l0_impl<false, false>(ctx, cmd_list, wp, scales.data, xp, yp, M, N, K);
        }
        return false;
    }
    const int grid_n = (N + 127) / 128;
    const size_t need_bytes = static_cast<size_t>(4) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
    const bool use_sk4 = part_scratch && part_scratch_bytes >= need_bytes &&
                         (K >= 6144) && (grid_n <= 64) && ((K >> 7) >= 16) && (((M * N) & 7) == 0);
    if (use_sk4) {
        if (s4_ba) {
            if (scales.dtype == DType::BF16) {
                return append_int4_16x128_splitk_l0_impl<true, true>(ctx, cmd_list, wp, scales.data, xp, yp, part_scratch, M, N, K);
            }
            if (scales.dtype == DType::F32) {
                return append_int4_16x128_splitk_l0_impl<false, true>(ctx, cmd_list, wp, scales.data, xp, yp, part_scratch, M, N, K);
            }
            return false;
        }
        if (scales.dtype == DType::BF16) {
            return append_int4_16x128_splitk_l0_impl<true>(ctx, cmd_list, wp, scales.data, xp, yp, part_scratch, M, N, K);
        }
        if (scales.dtype == DType::F32) {
            return append_int4_16x128_splitk_l0_impl<false>(ctx, cmd_list, wp, scales.data, xp, yp, part_scratch, M, N, K);
        }
        return false;
    }
    if (s4_ba) {
        if (scales.dtype == DType::BF16) {
            return append_int4_16x128_l0_impl<true, false, true>(ctx, cmd_list, wp, scales.data, xp, yp, M, N, K);
        }
        if (scales.dtype == DType::F32) {
            return append_int4_16x128_l0_impl<false, false, true>(ctx, cmd_list, wp, scales.data, xp, yp, M, N, K);
        }
        return false;
    }
    if (scales.dtype == DType::BF16) {
        return append_int4_16x128_l0_impl<true, false>(ctx, cmd_list, wp, scales.data, xp, yp, M, N, K);
    }
    if (scales.dtype == DType::F32) {
        return append_int4_16x128_l0_impl<false, false>(ctx, cmd_list, wp, scales.data, xp, yp, M, N, K);
    }
    return false;
}

bool append_gemm_int4_gate_up_swiglu_16x128_l0(Context& ctx,
                                               ze_command_list_handle_t cmd_list,
                                               const TensorView& W_packed,
                                               const TensorView& scales,
                                               const TensorView& x,
                                               const TensorView& y,
                                               int group_size, bool s4_ba) {
    if (!cmd_list || group_size != 64 || !W_packed.valid() || !scales.valid() || !x.valid() || !y.valid()) return false;
    if (x.ndim != 2 || y.ndim != 2 || W_packed.ndim != 2) return false;
    const int M = static_cast<int>(x.shape[0]);
    const int K = static_cast<int>(x.shape[1]);
    const int two_ff = static_cast<int>(W_packed.shape[0]);
    if ((two_ff & 1) != 0) return false;
    const int ff_dim = two_ff / 2;
    if (M < 2 || M > 16 || (K & 127) != 0 || (ff_dim & 7) != 0 || ff_dim <= 0 || K <= 0) return false;
    if (static_cast<int>(W_packed.shape[1]) * 2 != K) return false;
    const auto* wp = W_packed.ptr<uint8_t>();
    const auto* xp = x.ptr<bf16>();
    auto* yp = y.ptr<bf16>();
    if (((reinterpret_cast<uintptr_t>(wp) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(xp) & 31u) != 0) ||
        ((reinterpret_cast<uintptr_t>(yp) & 15u) != 0)) {
        return false;
    }
    if (s4_ba) {
        if (scales.dtype == DType::BF16) {
            return append_int4_16x128_l0_impl<true, true, true>(ctx, cmd_list, wp, scales.data, xp, yp, M, ff_dim, K);
        }
        if (scales.dtype == DType::F32) {
            return append_int4_16x128_l0_impl<false, true, true>(ctx, cmd_list, wp, scales.data, xp, yp, M, ff_dim, K);
        }
        return false;
    }
    if (scales.dtype == DType::BF16) {
        return append_int4_16x128_l0_impl<true, true>(ctx, cmd_list, wp, scales.data, xp, yp, M, ff_dim, K);
    }
    if (scales.dtype == DType::F32) {
        return append_int4_16x128_l0_impl<false, true>(ctx, cmd_list, wp, scales.data, xp, yp, M, ff_dim, K);
    }
    return false;
}

bool append_swiglu_rows_bf16_l0(Context& ctx,
                                ze_command_list_handle_t cmd_list,
                                const TensorView& gu,
                                const TensorView& out) {
    if (!cmd_list || !gu.valid() || !out.valid() || gu.ndim != 2 || out.ndim != 2) return false;
    if (gu.dtype != DType::BF16 || out.dtype != DType::BF16) return false;
    const int M = static_cast<int>(out.shape[0]);
    const int FF = static_cast<int>(out.shape[1]);
    if (M < 1 || FF <= 0 || (FF & 15) != 0) return false;
    if (static_cast<int>(gu.shape[0]) != M || static_cast<int>(gu.shape[1]) != 2 * FF) return false;
    const auto* gu_p = gu.ptr<bf16>();
    auto* out_p = out.ptr<bf16>();
    if (((reinterpret_cast<uintptr_t>(gu_p) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(out_p) & 15u) != 0)) {
        return false;
    }
    using KernelT = EsimdSwigluRowsBf16Kernel;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            KernelT{nullptr, nullptr, 0, 0});
    }
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KernelT>(ctx, "swiglu_rows_bf16_l0", 4).ze_kernel;
    if (zeKernelSetArgumentValue(zk, 0, sizeof(gu_p), &gu_p) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 1, sizeof(out_p), &out_p) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 2, sizeof(M), &M) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 3, sizeof(FF), &FF) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_swiglu_rows_bf16_l0: zeKernelSetArgumentValue failed");
    }
    if (zeKernelSetGroupSize(zk, 16, 1, 1) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_swiglu_rows_bf16_l0: zeKernelSetGroupSize failed");
    }
    const uint32_t blocks_per_row = static_cast<uint32_t>((FF + 255) / 256);
    ze_group_count_t d{static_cast<uint32_t>(M) * blocks_per_row, 1, 1};
    if (zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_swiglu_rows_bf16_l0: zeCommandListAppendLaunchKernel failed");
    }
    return true;
}

template <bool ScaleBf16, bool S4Ba = false>
static bool append_gemm_int4_dual_16x256_l0_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                                 const bf16* a,
                                                 const uint8_t* w0, const void* s0, bf16* c0, int N0,
                                                 const uint8_t* w1, const void* s1, bf16* c1, int N1,
                                                 int M, int K) {
    const char* key = S4Ba
        ? (ScaleBf16 ? "int4_gemm_16x256_dual_bf16_s4ba" : "int4_gemm_16x256_dual_f32_s4ba")
        : (ScaleBf16 ? "int4_gemm_16x256_dual_bf16" : "int4_gemm_16x256_dual_f32");
    using KernelT = EsimdInt4SymGemm16x256DualKernel<ScaleBf16, S4Ba>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            KernelT{nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, 0, 0, 0});
    }
    const int gn0 = (N0 + 127) / 128;
    const int gn1 = (N1 + 127) / 128;
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KernelT>(ctx, key, 12).ze_kernel;
    if (zeKernelSetArgumentValue(zk, 0, sizeof(a), &a) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 1, sizeof(w0), &w0) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 2, sizeof(s0), &s0) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 3, sizeof(c0), &c0) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 4, sizeof(N0), &N0) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 5, sizeof(w1), &w1) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 6, sizeof(s1), &s1) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 7, sizeof(c1), &c1) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 8, sizeof(N1), &N1) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 9, sizeof(M), &M) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 10, sizeof(K), &K) != ZE_RESULT_SUCCESS ||
        zeKernelSetArgumentValue(zk, 11, sizeof(gn0), &gn0) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_gemm_int4_dual_16x256_l0_impl: zeKernelSetArgumentValue failed");
    }
    if (zeKernelSetGroupSize(zk, 16, 1, 1) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_gemm_int4_dual_16x256_l0_impl: zeKernelSetGroupSize failed");
    }
    ze_group_count_t d{static_cast<uint32_t>(gn0 + gn1), 1, 1};
    if (zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
        throw AurexException("append_gemm_int4_dual_16x256_l0_impl: zeCommandListAppendLaunchKernel failed");
    }
    return true;
}

bool append_gemm_int4_dual_16x256_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& W0, const TensorView& S0, const TensorView& C0,
                                     const TensorView& W1, const TensorView& S1, const TensorView& C1,
                                     const TensorView& x, int group_size, bool s4_ba) {
    if (!cmd_list || group_size != 64 || !W0.valid() || !S0.valid() || !C0.valid() ||
        !W1.valid() || !S1.valid() || !C1.valid() || !x.valid()) return false;
    if (S0.dtype != S1.dtype) return false;
    const int M = static_cast<int>(x.shape[0]);
    const int K = static_cast<int>(x.shape[1]);
    const int N0 = static_cast<int>(W0.shape[0]);
    const int N1 = static_cast<int>(W1.shape[0]);
    if (M < 2 || M > 16 || (K & 255) != 0 || K < 256 || (N0 & 7) != 0 || (N1 & 7) != 0 ||
        N0 <= 0 || N1 <= 0) return false;
    if (static_cast<int>(W0.shape[1]) * 2 != K || static_cast<int>(W1.shape[1]) * 2 != K) return false;
    const auto* a = x.ptr<bf16>();
    const auto* w0 = W0.ptr<uint8_t>();
    const auto* w1 = W1.ptr<uint8_t>();
    auto* c0 = C0.ptr<bf16>();
    auto* c1 = C1.ptr<bf16>();
    if (((reinterpret_cast<uintptr_t>(a) & 31u) != 0) ||
        ((reinterpret_cast<uintptr_t>(w0) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(w1) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(S0.data) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(S1.data) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(c0) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(c1) & 15u) != 0)) {
        return false;
    }
    if (s4_ba) {
        if (S0.dtype == DType::BF16) {
            return append_gemm_int4_dual_16x256_l0_impl<true, true>(ctx, cmd_list, a, w0, S0.data, c0, N0, w1, S1.data, c1, N1, M, K);
        }
        if (S0.dtype == DType::F32) {
            return append_gemm_int4_dual_16x256_l0_impl<false, true>(ctx, cmd_list, a, w0, S0.data, c0, N0, w1, S1.data, c1, N1, M, K);
        }
        return false;
    }
    if (S0.dtype == DType::BF16) {
        return append_gemm_int4_dual_16x256_l0_impl<true>(ctx, cmd_list, a, w0, S0.data, c0, N0, w1, S1.data, c1, N1, M, K);
    }
    if (S0.dtype == DType::F32) {
        return append_gemm_int4_dual_16x256_l0_impl<false>(ctx, cmd_list, a, w0, S0.data, c0, N0, w1, S1.data, c1, N1, M, K);
    }
    return false;
}

bool try_esimd_nf4_gemm_bf16(Context& ctx, const TensorView& A,
                             const TensorView& W_packed, const TensorView& absmax,
                             const TensorView& C, int group_size) {
    if (!nf4_esimd_gemm_eligible(A, W_packed, absmax, C, group_size)) {
        return false;
    }
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(W_packed.shape[0]);
    if (absmax.dtype == DType::BF16) {
        dispatch_4bit_gemm_eager<QuantKind::NF4, true>(
            ctx, W_packed.ptr<uint8_t>(), absmax.data, A.ptr<bf16>(), C.ptr<bf16>(), M, N, K);
    } else {
        dispatch_4bit_gemm_eager<QuantKind::NF4, false>(
            ctx, W_packed.ptr<uint8_t>(), absmax.data, A.ptr<bf16>(), C.ptr<bf16>(), M, N, K);
    }
    return true;
}

bool try_append_esimd_nf4_gemm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& A, const TensorView& W_packed,
                                       const TensorView& absmax, const TensorView& C,
                                       int group_size, std::string& label_out) {
    if (!nf4_esimd_gemm_eligible(A, W_packed, absmax, C, group_size)) {
        return false;
    }
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(W_packed.shape[0]);
    if (absmax.dtype == DType::BF16) {
        label_out = dispatch_4bit_gemm_l0<QuantKind::NF4, true>(
            ctx, cmd_list, W_packed.ptr<uint8_t>(), absmax.data, A.ptr<bf16>(), C.ptr<bf16>(), M, N, K);
    } else {
        label_out = dispatch_4bit_gemm_l0<QuantKind::NF4, false>(
            ctx, cmd_list, W_packed.ptr<uint8_t>(), absmax.data, A.ptr<bf16>(), C.ptr<bf16>(), M, N, K);
    }
    return true;
}

std::string append_gemm_nf4_gate_up_swiglu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                                   const TensorView& A, const TensorView& W_packed,
                                                   const TensorView& absmax, const TensorView& Out,
                                                   int group_size) {
    int M = 0, ff_dim = 0, K = 0;
    validate_4bit_swiglu_gemm("gemm_nf4_gate_up_swiglu_bf16", A, W_packed, absmax, Out, group_size, M, ff_dim, K);
    if (absmax.dtype == DType::BF16) {
        return dispatch_4bit_swiglu_gemm_l0<QuantKind::NF4, true>(
            ctx, cmd_list, W_packed.ptr<uint8_t>(), absmax.data, A.ptr<bf16>(), Out.ptr<bf16>(), M, ff_dim, K);
    }
    return dispatch_4bit_swiglu_gemm_l0<QuantKind::NF4, false>(
        ctx, cmd_list, W_packed.ptr<uint8_t>(), absmax.data, A.ptr<bf16>(), Out.ptr<bf16>(), M, ff_dim, K);
}

bool try_esimd_int4_gemm_bf16(Context& ctx, const TensorView& A,
                              const TensorView& W_packed, const TensorView& scales,
                              const TensorView& C, int group_size, bool s4_ba) {
    if (!nf4_esimd_gemm_eligible(A, W_packed, scales, C, group_size)) {
        return false;
    }
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(W_packed.shape[0]);
    if (s4_ba) {
        if (scales.dtype == DType::BF16) {
            dispatch_4bit_gemm_eager<QuantKind::INT4SymS4Ba, true>(
                ctx, W_packed.ptr<uint8_t>(), scales.data, A.ptr<bf16>(), C.ptr<bf16>(), M, N, K);
        } else {
            dispatch_4bit_gemm_eager<QuantKind::INT4SymS4Ba, false>(
                ctx, W_packed.ptr<uint8_t>(), scales.data, A.ptr<bf16>(), C.ptr<bf16>(), M, N, K);
        }
        return true;
    }
    if (scales.dtype == DType::BF16) {
        dispatch_4bit_gemm_eager<QuantKind::INT4Sym, true>(
            ctx, W_packed.ptr<uint8_t>(), scales.data, A.ptr<bf16>(), C.ptr<bf16>(), M, N, K);
    } else {
        dispatch_4bit_gemm_eager<QuantKind::INT4Sym, false>(
            ctx, W_packed.ptr<uint8_t>(), scales.data, A.ptr<bf16>(), C.ptr<bf16>(), M, N, K);
    }
    return true;
}

bool try_append_esimd_int4_gemm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& A, const TensorView& W_packed,
                                        const TensorView& scales, const TensorView& C,
                                        int group_size, std::string& label_out, bool s4_ba) {
    if (!nf4_esimd_gemm_eligible(A, W_packed, scales, C, group_size)) {
        return false;
    }
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(W_packed.shape[0]);
    if (s4_ba) {
        if (scales.dtype == DType::BF16) {
            label_out = dispatch_4bit_gemm_l0<QuantKind::INT4SymS4Ba, true>(
                ctx, cmd_list, W_packed.ptr<uint8_t>(), scales.data, A.ptr<bf16>(), C.ptr<bf16>(), M, N, K);
        } else {
            label_out = dispatch_4bit_gemm_l0<QuantKind::INT4SymS4Ba, false>(
                ctx, cmd_list, W_packed.ptr<uint8_t>(), scales.data, A.ptr<bf16>(), C.ptr<bf16>(), M, N, K);
        }
        return true;
    }
    if (scales.dtype == DType::BF16) {
        label_out = dispatch_4bit_gemm_l0<QuantKind::INT4Sym, true>(
            ctx, cmd_list, W_packed.ptr<uint8_t>(), scales.data, A.ptr<bf16>(), C.ptr<bf16>(), M, N, K);
    } else {
        label_out = dispatch_4bit_gemm_l0<QuantKind::INT4Sym, false>(
            ctx, cmd_list, W_packed.ptr<uint8_t>(), scales.data, A.ptr<bf16>(), C.ptr<bf16>(), M, N, K);
    }
    return true;
}

std::string append_gemm_int4_gate_up_swiglu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                                    const TensorView& A, const TensorView& W_packed,
                                                    const TensorView& scales, const TensorView& Out,
                                                    int group_size, bool s4_ba) {
    int M = 0, ff_dim = 0, K = 0;
    validate_4bit_swiglu_gemm("gemm_int4_gate_up_swiglu_bf16", A, W_packed, scales, Out, group_size, M, ff_dim, K);
    if (s4_ba) {
        if (scales.dtype == DType::BF16) {
            return dispatch_4bit_swiglu_gemm_l0<QuantKind::INT4SymS4Ba, true>(
                ctx, cmd_list, W_packed.ptr<uint8_t>(), scales.data, A.ptr<bf16>(), Out.ptr<bf16>(), M, ff_dim, K);
        }
        return dispatch_4bit_swiglu_gemm_l0<QuantKind::INT4SymS4Ba, false>(
            ctx, cmd_list, W_packed.ptr<uint8_t>(), scales.data, A.ptr<bf16>(), Out.ptr<bf16>(), M, ff_dim, K);
    }
    if (scales.dtype == DType::BF16) {
        return dispatch_4bit_swiglu_gemm_l0<QuantKind::INT4Sym, true>(
            ctx, cmd_list, W_packed.ptr<uint8_t>(), scales.data, A.ptr<bf16>(), Out.ptr<bf16>(), M, ff_dim, K);
    }
    return dispatch_4bit_swiglu_gemm_l0<QuantKind::INT4Sym, false>(
        ctx, cmd_list, W_packed.ptr<uint8_t>(), scales.data, A.ptr<bf16>(), Out.ptr<bf16>(), M, ff_dim, K);
}

} // namespace detail
} // namespace aurex
