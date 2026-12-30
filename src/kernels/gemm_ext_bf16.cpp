#include "aurex/ops_gemm_ext.hpp"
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

namespace {

constexpr int kBK32 = 32;
constexpr int kDpasK16 = 16;
constexpr int kBOpBytes = 256; // 16 * 8 * 2 B

enum class EpiClass : int {
    PureNone = 0, // alpha * acc
    ActOnly  = 1, // act(alpha * acc), act_id: 1=SiLU, 2=GELU, 3=ReLU
    PureBias = 2, // alpha * acc + bias
    BiasAct  = 3, // act(alpha * acc + bias)
    ResOnly  = 4, // alpha * acc + residual
    BiasRes  = 5, // alpha * acc + bias + residual
};

inline EpiClass classify_epilogue(EpilogueKind epi, int& act_id) noexcept {
    act_id = 0;
    switch (epi) {
        case EpilogueKind::None:            return EpiClass::PureNone;
        case EpilogueKind::SiLU:            act_id = 1; return EpiClass::ActOnly;
        case EpilogueKind::GELU:            act_id = 2; return EpiClass::ActOnly;
        case EpilogueKind::ReLU:            act_id = 3; return EpiClass::ActOnly;
        case EpilogueKind::Bias:            return EpiClass::PureBias;
        case EpilogueKind::BiasSiLU:        act_id = 1; return EpiClass::BiasAct;
        case EpilogueKind::BiasGELU:        act_id = 2; return EpiClass::BiasAct;
        case EpilogueKind::BiasReLU:        act_id = 3; return EpiClass::BiasAct;
        case EpilogueKind::ResidualAdd:     return EpiClass::ResOnly;
        case EpilogueKind::BiasResidualAdd: return EpiClass::BiasRes;
    }
    return EpiClass::PureNone;
}

inline bool epilogue_needs_bias(EpilogueKind epi) noexcept {
    return epi == EpilogueKind::Bias || epi == EpilogueKind::BiasSiLU ||
           epi == EpilogueKind::BiasGELU || epi == EpilogueKind::BiasReLU ||
           epi == EpilogueKind::BiasResidualAdd;
}

inline bool epilogue_needs_residual(EpilogueKind epi) noexcept {
    return epi == EpilogueKind::ResidualAdd || epi == EpilogueKind::BiasResidualAdd;
}

SYCL_ESIMD_FUNCTION inline void ext_slm_fence_group() {
    esimd::fence<esimd::memory_kind::local, esimd::fence_flush_op::none,
                 esimd::fence_scope::group>();
}

SYCL_ESIMD_FUNCTION inline void ext_sbar_signal() {
    exp_esimd::split_barrier<exp_esimd::split_barrier_action::signal>();
}

SYCL_ESIMD_FUNCTION inline void ext_sbar_wait() {
    exp_esimd::split_barrier<exp_esimd::split_barrier_action::wait>();
}

inline int choose_swizzle_ext_128x256(int grid_m, int grid_n, int K = 0) noexcept {
    if (grid_m * grid_n <= 64 || grid_n < 8) return 1;
    if ((grid_m % 8 == 0) && grid_n >= 8) {
        return (K >= 4096 && (grid_n & 3) == 0) ? -8 : 8;
    }
    if ((grid_m % 4 == 0) && grid_n >= 8) return 4;
    if (grid_m % 2 == 0) return 2;
    return 1;
}

inline int choose_swizzle_ext_128x128(int grid_m, int grid_n) noexcept {
    if (grid_m * grid_n < 32 || grid_n < 8) return 1;
    if ((grid_m % 8 == 0) && grid_n >= 8) return 8;
    if ((grid_m % 4 == 0) && grid_n >= 8) return 4;
    if (grid_m % 2 == 0) return 2;
    return 1;
}

// =========================================================================
// Activation & Epilogue Helpers (Overflow-Safe Tanh-GELU, SiLU, ReLU)
// =========================================================================

template <int Width, int ActId>
SYCL_ESIMD_FUNCTION inline esimd_simd<float, Width> apply_act_vec_static(
    esimd_simd<float, Width> x) {
    if constexpr (ActId == 1) {
        // SiLU: x * inv(1 + exp(-x))
        return x * esimd::inv(1.0f + esimd::exp(-x));
    } else if constexpr (ActId == 2) {
        // GELU (tanh approximation): 0.5 * x * (1 + tanh(z)) == x * inv(1 + exp(-2*z))
        constexpr float kNeg2Sqrt2OverPi = -1.5957691216057308f;
        esimd_simd<float, Width> nz = kNeg2Sqrt2OverPi * (x + 0.044715f * x * x * x);
        nz = esimd::min<float>(esimd::max<float>(nz, esimd_simd<float, Width>(-20.0f)),
                               esimd_simd<float, Width>(20.0f));
        return x * esimd::inv(1.0f + esimd::exp(nz));
    } else if constexpr (ActId == 3) {
        // ReLU: max(x, 0)
        return esimd::max<float>(x, esimd_simd<float, Width>(0.0f));
    } else {
        return x;
    }
}

template <int Width>
SYCL_ESIMD_FUNCTION inline esimd_simd<float, Width> apply_act_vec(
    esimd_simd<float, Width> x, int act_id) {
    if (act_id == 1) {
        return apply_act_vec_static<Width, 1>(x);
    } else if (act_id == 2) {
        return apply_act_vec_static<Width, 2>(x);
    } else {
        return apply_act_vec_static<Width, 3>(x);
    }
}

template <EpiClass EC, int StaticActId = 0>
SYCL_ESIMD_FUNCTION inline void ext_epilogue_store32(
    esimd_simd<float, 16>& r0, esimd_simd<float, 16>& r1,
    const esimd_simd<float, 16>& b0, const esimd_simd<float, 16>& b1,
    bf16* C, const bf16* residual, size_t c_off,
    float alpha, int act_id) {
    r0 *= alpha;
    r1 *= alpha;
    if constexpr (EC == EpiClass::PureBias || EC == EpiClass::BiasAct || EC == EpiClass::BiasRes) {
        r0 += b0;
        r1 += b1;
    }
    if constexpr (EC == EpiClass::ActOnly || EC == EpiClass::BiasAct) {
        if constexpr (StaticActId != 0) {
            r0 = apply_act_vec_static<16, StaticActId>(r0);
            r1 = apply_act_vec_static<16, StaticActId>(r1);
        } else {
            r0 = apply_act_vec<16>(r0, act_id);
            r1 = apply_act_vec<16>(r1, act_id);
        }
    }
    if constexpr (EC == EpiClass::ResOnly || EC == EpiClass::BiasRes) {
        esimd_simd<bf16, 32> res32 = esimd::block_load<bf16, 32>(
            residual + c_off, esimd::overaligned<64>);
        r0 += esimd::convert<float>(res32.template select<16, 1>(0).read());
        r1 += esimd::convert<float>(res32.template select<16, 1>(16).read());
    }
    esimd_simd<bf16, 32> out32;
    out32.template select<16, 1>(0) = esimd::convert<bf16>(r0);
    out32.template select<16, 1>(16) = esimd::convert<bf16>(r1);
    if constexpr (EC == EpiClass::ResOnly || EC == EpiClass::BiasRes) {
        constexpr esimd::properties props_st64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        esimd::block_store<bf16, 32>(C + c_off, out32, props_st64);
    } else {
        constexpr esimd::properties props_st64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::write_back>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};
        esimd::block_store<bf16, 32>(C + c_off, out32, props_st64);
    }
}

template <EpiClass EC>
SYCL_ESIMD_FUNCTION inline void ext_epilogue_store16(
    esimd_simd<float, 16>& r0, const esimd_simd<float, 16>& b0,
    bf16* C, const bf16* residual, size_t c_off,
    float alpha, int act_id) {
    r0 *= alpha;
    if constexpr (EC == EpiClass::PureBias || EC == EpiClass::BiasAct || EC == EpiClass::BiasRes) {
        r0 += b0;
    }
    if constexpr (EC == EpiClass::ActOnly || EC == EpiClass::BiasAct) {
        r0 = apply_act_vec<16>(r0, act_id);
    }
    if constexpr (EC == EpiClass::ResOnly || EC == EpiClass::BiasRes) {
        r0 += esimd::convert<float>(
            esimd::block_load<bf16, 16>(residual + c_off, esimd::overaligned<32>));
    }
    constexpr esimd::properties props_st32{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::write_back>,
        esimd::cache_hint_L2<esimd::cache_hint::write_back>};
    esimd::block_store<bf16, 16>(C + c_off, esimd::convert<bf16>(r0), props_st32);
}

// =========================================================================
// In-Register 8x8 & 8x4 uint32_t Transpose into SLM VNNI Layout (for B_nk[N, K])
// =========================================================================
// Uses only native stride-1 / stride-2 register moves (zero send.dc0, zero scratch, 2x128B SLM stores).
SYCL_ESIMD_FUNCTION inline void transpose_8x4_u32_to_slm(
    int slm_off,
    const esimd_simd<uint32_t, 4>& r0, const esimd_simd<uint32_t, 4>& r1,
    const esimd_simd<uint32_t, 4>& r2, const esimd_simd<uint32_t, 4>& r3,
    const esimd_simd<uint32_t, 4>& r4, const esimd_simd<uint32_t, 4>& r5,
    const esimd_simd<uint32_t, 4>& r6, const esimd_simd<uint32_t, 4>& r7) {
    esimd_simd<uint32_t, 8> t0, t1, t2, t3;
    t0.select<4, 2>(0) = r0; t0.select<4, 2>(1) = r1;
    t1.select<4, 2>(0) = r2; t1.select<4, 2>(1) = r3;
    t2.select<4, 2>(0) = r4; t2.select<4, 2>(1) = r5;
    t3.select<4, 2>(0) = r6; t3.select<4, 2>(1) = r7;

    auto q0 = t0.bit_cast_view<uint64_t>();
    auto q1 = t1.bit_cast_view<uint64_t>();
    auto q2 = t2.bit_cast_view<uint64_t>();
    auto q3 = t3.bit_cast_view<uint64_t>();

    esimd_simd<uint64_t, 8> u_lo, u_hi;
    u_lo.select<4, 2>(0) = q0;
    u_lo.select<4, 2>(1) = q1;
    u_hi.select<4, 2>(0) = q2;
    u_hi.select<4, 2>(1) = q3;
    auto lo32 = u_lo.bit_cast_view<uint32_t>();
    auto hi32 = u_hi.bit_cast_view<uint32_t>();

    esimd_simd<uint32_t, 32> out;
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
    esimd_simd<uint32_t, 8> r0, esimd_simd<uint32_t, 8> r1,
    esimd_simd<uint32_t, 8> r2, esimd_simd<uint32_t, 8> r3,
    esimd_simd<uint32_t, 8> r4, esimd_simd<uint32_t, 8> r5,
    esimd_simd<uint32_t, 8> r6, esimd_simd<uint32_t, 8> r7) {
    transpose_8x4_u32_to_slm(
        slm_off,
        r0.select<4, 1>(0).read(), r1.select<4, 1>(0).read(), r2.select<4, 1>(0).read(), r3.select<4, 1>(0).read(),
        r4.select<4, 1>(0).read(), r5.select<4, 1>(0).read(), r6.select<4, 1>(0).read(), r7.select<4, 1>(0).read());
    transpose_8x4_u32_to_slm(
        slm_off + 128,
        r0.select<4, 1>(4).read(), r1.select<4, 1>(4).read(), r2.select<4, 1>(4).read(), r3.select<4, 1>(4).read(),
        r4.select<4, 1>(4).read(), r5.select<4, 1>(4).read(), r6.select<4, 1>(4).read(), r7.select<4, 1>(4).read());
}

// =========================================================================
// Engine 1: NT-128x256-CAB4-48K-WG32 (GRF=256, 4-Buffer BK=16, Dual-Resident!)
// =========================================================================
// - Zero-transpose B_nk[N, K] contiguous 64B cacheline loads + in-register 8x8 u32 transpose
// - ONLY 3 SLM stores / BK=16 (1x128B A + 2x128B B) vs 5 in NN CAB4!
// - 48 KB SLM -> 2 WGs/Xe-core = 64/64 HW threads, 224/256 GRFs (0 spill, 0 send.dc0)
// - Supports both 2D GEMM NT (IsBatched=false) and 3D/4D BMM NT (IsBatched=true).
template <bool IsBatched, EpiClass EC, bool StreamB = false, bool L1StreamB = false, int StaticActId = 0>
SYCL_ESIMD_FUNCTION inline void bf16_gemm_nt_128x256_cab4_body(
    sycl::nd_item<1> it,
    const bf16* A, const bf16* B_nk, bf16* C,
    const bf16* bias, const bf16* residual,
    int N, int K, int grid_n, int swizzle,
    float alpha, int act_id,
    int tiles_mn, int64_t stride_a, int64_t stride_b, int64_t stride_c) {
    constexpr int kBM_ = 128;
    constexpr int kBN_ = 256;
    constexpr int kBK16_ = 16;
    constexpr int kBNtiles = kBN_ / 8;                   // 32
    constexpr int kABufBytes = kBM_ * kBK16_ * 2;        // 4096
    constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 8192
    constexpr int kStageBytes = kABufBytes + kBBufBytes; // 12288
    constexpr int kSlmBytes = 4 * kStageBytes;           // 49152 (48 KB -> 2 WGs/Xe-core!)

    esimd::slm_init<kSlmBytes>();

    const int raw_gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id()); // 0..31

    int gid = raw_gid;
    const bf16* A_b = A;
    const bf16* B_b = B_nk;
    bf16* C_b = C;
    if constexpr (IsBatched) {
        const int b_idx = raw_gid / tiles_mn;
        gid = raw_gid - b_idx * tiles_mn;
        A_b = A + static_cast<size_t>(b_idx) * static_cast<size_t>(stride_a);
        B_b = B_nk + static_cast<size_t>(b_idx) * static_cast<size_t>(stride_b);
        C_b = C + static_cast<size_t>(b_idx) * static_cast<size_t>(stride_c);
    }

    int bm, bn;
    if (swizzle == 1) {
        bm = gid / grid_n;
        bn = gid % grid_n;
    } else {
        const int swz_m = (swizzle < 0) ? -swizzle : swizzle;
        const int blk_n = (swizzle < 0)
                              ? (((grid_n & 3) == 0) ? 4 : grid_n)
                              : (((grid_n & 7) == 0) ? 8 : (((grid_n & 3) == 0) ? 4 : grid_n));
        const int n_blks = grid_n / blk_n;
        const int blk_size = swz_m * blk_n;
        const int blk_id = gid / blk_size;
        const int in_blk = gid % blk_size;
        const int band = blk_id / n_blks;
        int blk_col = blk_id % n_blks;
        if ((band & 1) != 0) {
            blk_col = n_blks - 1 - blk_col;
        }
        bm = band * swz_m + (in_blk / blk_n);
        bn = blk_col * blk_n + (in_blk % blk_n);
    }

    const int tid_m = tid >> 3;    // 0..3 (32 rows)
    const int tid_n = tid & 7;     // 0..7 (32 cols)
    const int lane_half = tid & 1; // 0..1
    const int nk16 = K / kBK16_;   // Guaranteed multiple of 4 (K % 64 == 0)

    const int a_slm_store_off = (tid_m * 2 + lane_half) * 512 + ((tid & 7) >> 1) * 128;
    const int a_read_off = (tid_m * 2 + lane_half) * 512;
    const int b_slm_store_off = kABufBytes + tid * kBOpBytes; // 1 full N-tile per thread!
    const int b_read_off_base = kABufBytes + (tid_n * 4) * kBOpBytes;

    const size_t k_stride = static_cast<size_t>(K);
    const uint64_t k_stride_bytes = static_cast<uint64_t>(k_stride) * 2ULL;

    const uint64_t ap_init = reinterpret_cast<uint64_t>(
        reinterpret_cast<const uint16_t*>(A_b) + static_cast<size_t>(bm * kBM_ + tid * 4) * k_stride);
    esimd_simd<uint64_t, 4> ap_vec;
    ap_vec[0] = ap_init;
    ap_vec[1] = ap_init + k_stride_bytes;
    ap_vec[2] = ap_init + 2ULL * k_stride_bytes;
    ap_vec[3] = ap_init + 3ULL * k_stride_bytes;

    const uint64_t bp_init = reinterpret_cast<uint64_t>(
        reinterpret_cast<const uint16_t*>(B_b) + static_cast<size_t>(bn * kBN_ + tid * 8) * k_stride);
    esimd_simd<uint64_t, 8> bp_vec;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        bp_vec[r] = bp_init + static_cast<uint64_t>(r) * k_stride_bytes;
    }

    constexpr esimd::properties props128_ca{
        esimd::alignment<128>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props64_ca{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props64_l1st_l2ca{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props64_st{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};

    // NT-CAB4 Optimal (matches NN CAB4's 5 ugm loads/step, ONLY 3 SLM stores/step!):
    //   - Double-buffered A    (BK=64, 128B loads: 32 GRFs -> ONLY 1 x 128B A load/step!)
    //   - Double-buffered B_nk (BK=32,  64B loads: 32 GRFs -> ONLY 4 x  64B B loads/step!)
    //   - All 6 SLM operands pre-loaded before compute_ops (16 uninterrupted dpasw, 0 spill!)
    esimd_simd<uint16_t, 64> a0_0, a0_1, a0_2, a0_3;
    esimd_simd<uint16_t, 64> a1_0, a1_1, a1_2, a1_3;
    esimd_simd<uint32_t, 16> b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7;
    esimd_simd<uint32_t, 16> b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7;

    auto load_a_row = [&](int r) SYCL_ESIMD_FUNCTION -> esimd_simd<uint16_t, 64> {
        return esimd::block_load<uint16_t, 64>(
            reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(ap_vec[r])), props128_ca);
    };
    auto load_a0_r0 = [&]() SYCL_ESIMD_FUNCTION { a0_0 = load_a_row(0); };
    auto load_a0_r1 = [&]() SYCL_ESIMD_FUNCTION { a0_1 = load_a_row(1); };
    auto load_a0_r2 = [&]() SYCL_ESIMD_FUNCTION { a0_2 = load_a_row(2); };
    auto load_a0_r3 = [&]() SYCL_ESIMD_FUNCTION { a0_3 = load_a_row(3); ap_vec += 128ULL; };
    auto load_a1_r0 = [&]() SYCL_ESIMD_FUNCTION { a1_0 = load_a_row(0); };
    auto load_a1_r1 = [&]() SYCL_ESIMD_FUNCTION { a1_1 = load_a_row(1); };
    auto load_a1_r2 = [&]() SYCL_ESIMD_FUNCTION { a1_2 = load_a_row(2); };
    auto load_a1_r3 = [&]() SYCL_ESIMD_FUNCTION { a1_3 = load_a_row(3); ap_vec += 128ULL; };

    auto load_b_row64 = [&](int idx) SYCL_ESIMD_FUNCTION -> esimd_simd<uint32_t, 16> {
        const auto* p = reinterpret_cast<const uint32_t*>(static_cast<uint64_t>(bp_vec[idx]));
        if constexpr (StreamB) {
            return esimd::block_load<uint32_t, 16>(p, props64_st);
        } else if constexpr (L1StreamB) {
            return esimd::block_load<uint32_t, 16>(p, props64_l1st_l2ca);
        } else {
            return esimd::block_load<uint32_t, 16>(p, props64_ca);
        }
    };
    auto load_b0_lo = [&]() SYCL_ESIMD_FUNCTION {
        b0_0 = load_b_row64(0); b0_1 = load_b_row64(1);
        b0_2 = load_b_row64(2); b0_3 = load_b_row64(3);
        bp_vec.template select<4, 1>(0) += 64ULL;
    };
    auto load_b0_hi = [&]() SYCL_ESIMD_FUNCTION {
        b0_4 = load_b_row64(4); b0_5 = load_b_row64(5);
        b0_6 = load_b_row64(6); b0_7 = load_b_row64(7);
        bp_vec.template select<4, 1>(4) += 64ULL;
    };
    auto load_b1_lo = [&]() SYCL_ESIMD_FUNCTION {
        b1_0 = load_b_row64(0); b1_1 = load_b_row64(1);
        b1_2 = load_b_row64(2); b1_3 = load_b_row64(3);
        bp_vec.template select<4, 1>(0) += 64ULL;
    };
    auto load_b1_hi = [&]() SYCL_ESIMD_FUNCTION {
        b1_4 = load_b_row64(4); b1_5 = load_b_row64(5);
        b1_6 = load_b_row64(6); b1_7 = load_b_row64(7);
        bp_vec.template select<4, 1>(4) += 64ULL;
    };

    auto store_buf = [&](int buf, int a_koff, int b_ku,
                         esimd_simd<uint16_t, 64>& ar0, esimd_simd<uint16_t, 64>& ar1,
                         esimd_simd<uint16_t, 64>& ar2, esimd_simd<uint16_t, 64>& ar3,
                         esimd_simd<uint32_t, 16>& br0, esimd_simd<uint32_t, 16>& br1,
                         esimd_simd<uint32_t, 16>& br2, esimd_simd<uint32_t, 16>& br3,
                         esimd_simd<uint32_t, 16>& br4, esimd_simd<uint32_t, 16>& br5,
                         esimd_simd<uint32_t, 16>& br6, esimd_simd<uint32_t, 16>& br7) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
        esimd_simd<uint16_t, 64> ak;
        ak.template select<16, 1>(0)  = ar0.template select<16, 1>(a_koff);
        ak.template select<16, 1>(16) = ar1.template select<16, 1>(a_koff);
        ak.template select<16, 1>(32) = ar2.template select<16, 1>(a_koff);
        ak.template select<16, 1>(48) = ar3.template select<16, 1>(a_koff);
        esimd::slm_block_store<uint16_t, 64>(base + a_slm_store_off, ak);

        transpose_8x8_u32_to_slm(
            base + b_slm_store_off,
            br0.template select<8, 1>(b_ku).read(), br1.template select<8, 1>(b_ku).read(),
            br2.template select<8, 1>(b_ku).read(), br3.template select<8, 1>(b_ku).read(),
            br4.template select<8, 1>(b_ku).read(), br5.template select<8, 1>(b_ku).read(),
            br6.template select<8, 1>(b_ku).read(), br7.template select<8, 1>(b_ku).read());
    };

    esimd_simd<float, 64> acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;

    esimd_simd<bf16, 128> cur_b0, cur_b1, cur_b2, cur_b3, cur_a01, cur_a23;

    auto load_slm_ops = [&](int r_buf) SYCL_ESIMD_FUNCTION {
        const int a_off = r_buf * kStageBytes + a_read_off;
        const int b_off = r_buf * kStageBytes + b_read_off_base;
        cur_b0  = esimd::slm_block_load<bf16, 128>(b_off + 0 * kBOpBytes);
        cur_b1  = esimd::slm_block_load<bf16, 128>(b_off + 1 * kBOpBytes);
        cur_b2  = esimd::slm_block_load<bf16, 128>(b_off + 2 * kBOpBytes);
        cur_b3  = esimd::slm_block_load<bf16, 128>(b_off + 3 * kBOpBytes);
        cur_a01 = esimd::slm_block_load<bf16, 128>(a_off);
        cur_a23 = esimd::slm_block_load<bf16, 128>(a_off + 256);
    };

    auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
        esimd_simd<bf16, 64> a0 = cur_a01.template select<64, 1>(0);
        esimd_simd<bf16, 64> a1 = cur_a01.template select<64, 1>(64);
        esimd_simd<bf16, 64> a2 = cur_a23.template select<64, 1>(0);
        esimd_simd<bf16, 64> a3 = cur_a23.template select<64, 1>(64);

        // 0-dummy 2x8 dpasw macro schedule
        acc[3][0] = esimd::xmx::dpasw<8, 8, float>(acc[3][0], cur_b0, a3);
        acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], cur_b1, a0);
        acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], cur_b1, a1);
        acc[2][1] = esimd::xmx::dpasw<8, 8, float>(acc[2][1], cur_b1, a2);
        acc[3][1] = esimd::xmx::dpasw<8, 8, float>(acc[3][1], cur_b1, a3);
        acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], cur_b0, a0);
        acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], cur_b0, a1);
        acc[2][0] = esimd::xmx::dpasw<8, 8, float>(acc[2][0], cur_b0, a2);

        acc[3][2] = esimd::xmx::dpasw<8, 8, float>(acc[3][2], cur_b2, a3);
        acc[0][3] = esimd::xmx::dpasw<8, 8, float>(acc[0][3], cur_b3, a0);
        acc[1][3] = esimd::xmx::dpasw<8, 8, float>(acc[1][3], cur_b3, a1);
        acc[2][3] = esimd::xmx::dpasw<8, 8, float>(acc[2][3], cur_b3, a2);
        acc[3][3] = esimd::xmx::dpasw<8, 8, float>(acc[3][3], cur_b3, a3);
        acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], cur_b2, a0);
        acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], cur_b2, a1);
        acc[2][2] = esimd::xmx::dpasw<8, 8, float>(acc[2][2], cur_b2, a2);
    };

    auto step_cab4 = [&](int next_r_buf, int w_buf, int a_koff, int b_ku,
                         esimd_simd<uint16_t, 64>& ar0, esimd_simd<uint16_t, 64>& ar1,
                         esimd_simd<uint16_t, 64>& ar2, esimd_simd<uint16_t, 64>& ar3,
                         esimd_simd<uint32_t, 16>& br0, esimd_simd<uint32_t, 16>& br1,
                         esimd_simd<uint32_t, 16>& br2, esimd_simd<uint32_t, 16>& br3,
                         esimd_simd<uint32_t, 16>& br4, esimd_simd<uint32_t, 16>& br5,
                         esimd_simd<uint32_t, 16>& br6, esimd_simd<uint32_t, 16>& br7,
                         auto&& do_load_b, auto&& do_load_a) SYCL_ESIMD_FUNCTION {
        compute_ops();
        ext_sbar_wait();
        ext_slm_fence_group();
        ext_sbar_signal();

        store_buf(w_buf, a_koff, b_ku, ar0, ar1, ar2, ar3, br0, br1, br2, br3, br4, br5, br6, br7);
        do_load_b();
        do_load_a();
        load_slm_ops(next_r_buf);
    };

    auto noop = []() SYCL_ESIMD_FUNCTION {};

    // Prologue (nk16 >= 4, multiple of 4):
    load_a0_r0(); load_a0_r1(); load_a0_r2(); load_a0_r3();
    load_b0_lo(); load_b0_hi(); // B(0,1)
    store_buf(0, 0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7);
    ext_slm_fence_group();
    ext_sbar_signal(); // signal for SLM[0]
    store_buf(1, 16, 8, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7);
    load_b1_lo(); load_b1_hi(); // B(2,3)
    ext_sbar_wait();   // SLM[0] visible!
    ext_slm_fence_group();
    ext_sbar_signal(); // signal for SLM[1]
    store_buf(2, 32, 0, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7);
    load_slm_ops(0);
    if (nk16 > 4) {
        load_b0_lo(); load_b0_hi(); // B(4,5)
        load_a1_r0(); load_a1_r1(); load_a1_r2(); load_a1_r3(); // A(4..7)
    }

    // Main unrolled 8-step (BK=128) circular 4-stage loop: 1x128B A + 4x64B B = 5 ugm loads/step!
    int kt = 0;
    for (; kt + 12 < nk16; kt += 8) {
        step_cab4(1, 3, 48, 8, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                  load_b1_lo, load_a0_r0);
        step_cab4(2, 0,  0, 0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                  load_b1_hi, load_a0_r1);
        step_cab4(3, 1, 16, 8, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                  load_b0_lo, load_a0_r2);
        step_cab4(0, 2, 32, 0, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                  load_b0_hi, load_a0_r3);

        step_cab4(1, 3, 48, 8, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                  load_b1_lo, load_a1_r0);
        step_cab4(2, 0,  0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                  load_b1_hi, load_a1_r1);
        step_cab4(3, 1, 16, 8, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                  load_b0_lo, load_a1_r2);
        step_cab4(0, 2, 32, 0, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                  load_b0_hi, load_a1_r3);
    }

    auto drain_last3 = [&]() SYCL_ESIMD_FUNCTION {
        compute_ops();
        ext_sbar_wait();
        ext_slm_fence_group();
        ext_sbar_signal();
        load_slm_ops(2);
        compute_ops();
        ext_sbar_wait();
        load_slm_ops(3);
        compute_ops();
    };

    const int rem = nk16 - kt;
    if (rem == 12) {
        step_cab4(1, 3, 48, 8, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                  load_b1_lo, load_a0_r0);
        step_cab4(2, 0,  0, 0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                  load_b1_hi, load_a0_r1);
        step_cab4(3, 1, 16, 8, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                  load_b0_lo, load_a0_r2);
        step_cab4(0, 2, 32, 0, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                  load_b0_hi, load_a0_r3);

        step_cab4(1, 3, 48, 8, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                  load_b1_lo, noop);
        step_cab4(2, 0,  0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                  load_b1_hi, noop);
        step_cab4(3, 1, 16, 8, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                  noop, noop);
        step_cab4(0, 2, 32, 0, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                  noop, noop);

        step_cab4(1, 3, 48, 8, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                  noop, noop);
        drain_last3();
    } else if (rem == 8) {
        step_cab4(1, 3, 48, 8, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                  load_b1_lo, noop);
        step_cab4(2, 0,  0, 0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                  load_b1_hi, noop);
        step_cab4(3, 1, 16, 8, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7,
                  noop, noop);
        step_cab4(0, 2, 32, 0, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                  noop, noop);

        step_cab4(1, 3, 48, 8, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                  noop, noop);
        drain_last3();
    } else {
        step_cab4(1, 3, 48, 8, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7,
                  noop, noop);
        drain_last3();
    }

    const int m_base = bm * kBM_ + tid_m * 32;
    const int n_base = bn * kBN_ + tid_n * 32;
    esimd_simd<float, 16> bias0(0.0f), bias1(0.0f);
    if constexpr (EC == EpiClass::PureBias || EC == EpiClass::BiasAct || EC == EpiClass::BiasRes) {
        esimd_simd<bf16, 32> b32 = esimd::block_load<bf16, 32>(bias + n_base, esimd::overaligned<64>);
        bias0 = esimd::convert<float>(b32.template select<16, 1>(0).read());
        bias1 = esimd::convert<float>(b32.template select<16, 1>(16).read());
    }

#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const size_t c_off = static_cast<size_t>(m_base + h * 8 + m) * N + n_base;
            if constexpr (L1StreamB && EC == EpiClass::PureNone) {
                esimd_simd<bf16, 32> out32;
                out32.template select<8, 1>(0)  = esimd::convert<bf16>(acc[h][0].template select<8, 1>(m * 8).read());
                out32.template select<8, 1>(8)  = esimd::convert<bf16>(acc[h][1].template select<8, 1>(m * 8).read());
                out32.template select<8, 1>(16) = esimd::convert<bf16>(acc[h][2].template select<8, 1>(m * 8).read());
                out32.template select<8, 1>(24) = esimd::convert<bf16>(acc[h][3].template select<8, 1>(m * 8).read());
                constexpr esimd::properties props_st64_wb{
                    esimd::alignment<64>,
                    esimd::cache_hint_L1<esimd::cache_hint::write_back>,
                    esimd::cache_hint_L2<esimd::cache_hint::write_back>};
                esimd::block_store<bf16, 32>(C_b + c_off, out32, props_st64_wb);
            } else {
                esimd_simd<float, 16> r0, r1;
                r0.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
                r0.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
                r1.template select<8, 1>(0) = acc[h][2].template select<8, 1>(m * 8);
                r1.template select<8, 1>(8) = acc[h][3].template select<8, 1>(m * 8);
                ext_epilogue_store32<EC, StaticActId>(r0, r1, bias0, bias1, C_b, residual, c_off, alpha, act_id);
            }
        }
    }
}

// =========================================================================
// Engine 2: NN-128x256-CAB4-48K-WG32 (for BMM NN & gemm_bf16_ext NN GELU/ReLU/alpha)
// =========================================================================
template <bool IsBatched, EpiClass EC, int StaticActId = 0>
SYCL_ESIMD_FUNCTION inline void bf16_gemm_nn_128x256_cab4_body(
    sycl::nd_item<1> it,
    const bf16* A, const bf16* B, bf16* C,
    const bf16* bias, const bf16* residual,
    int N, int K, int grid_n, int swizzle,
    float alpha, int act_id,
    int tiles_mn, int64_t stride_a, int64_t stride_b, int64_t stride_c) {
    constexpr int kBM_ = 128;
    constexpr int kBN_ = 256;
    constexpr int kBK16_ = 16;
    constexpr int kBNtiles = kBN_ / 8;                   // 32
    constexpr int kABufBytes = kBM_ * kBK16_ * 2;        // 4096
    constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 8192
    constexpr int kStageBytes = kABufBytes + kBBufBytes; // 12288
    constexpr int kSlmBytes = 4 * kStageBytes;           // 49152

    esimd::slm_init<kSlmBytes>();

    const int raw_gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id());

    int gid = raw_gid;
    const bf16* A_b = A;
    const bf16* B_b = B;
    bf16* C_b = C;
    if constexpr (IsBatched) {
        const int b_idx = raw_gid / tiles_mn;
        gid = raw_gid - b_idx * tiles_mn;
        A_b = A + static_cast<size_t>(b_idx) * static_cast<size_t>(stride_a);
        B_b = B + static_cast<size_t>(b_idx) * static_cast<size_t>(stride_b);
        C_b = C + static_cast<size_t>(b_idx) * static_cast<size_t>(stride_c);
    }

    int bm, bn;
    if (swizzle == 1) {
        bm = gid / grid_n;
        bn = gid % grid_n;
    } else {
        const int swz_m = (swizzle < 0) ? -swizzle : swizzle;
        const int blk_n = (swizzle < 0)
                              ? (((grid_n & 3) == 0) ? 4 : grid_n)
                              : (((grid_n & 7) == 0) ? 8 : (((grid_n & 3) == 0) ? 4 : grid_n));
        const int n_blks = grid_n / blk_n;
        const int blk_size = swz_m * blk_n;
        const int blk_id = gid / blk_size;
        const int in_blk = gid % blk_size;
        const int band = blk_id / n_blks;
        int blk_col = blk_id % n_blks;
        if ((band & 1) != 0) blk_col = n_blks - 1 - blk_col;
        bm = band * swz_m + (in_blk / blk_n);
        bn = blk_col * blk_n + (in_blk % blk_n);
    }

    const int tid_m = tid >> 3;
    const int tid_n = tid & 7;
    const int lane_half = tid & 1;
    const int nk16 = K / kBK16_;

    const int a_slm_store_off = (tid_m * 2 + lane_half) * 512 + ((tid & 7) >> 1) * 128;
    const int a_read_off = (tid_m * 2 + lane_half) * 512;
    const int b_read_off_base = kABufBytes + (tid_n * 4) * kBOpBytes;

    const int b_q = tid >> 3;
    const int b_seg = tid & 7;
    const int b_slm_tile_base = kABufBytes + (b_seg * 4) * kBOpBytes + b_q * 64;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t n_stride = static_cast<size_t>(N);
    const uint64_t b_k16_step_bytes = static_cast<uint64_t>(static_cast<uint32_t>(kBK16_ * N)) * 2ULL;

    const uint16_t* ap_base =
        reinterpret_cast<const uint16_t*>(A_b) + static_cast<size_t>(bm * kBM_ + tid * 4) * k_stride;
    const uint16_t* ap0 = ap_base;
    const uint16_t* ap1 = ap_base + k_stride;
    const uint16_t* ap2 = ap_base + 2 * k_stride;
    const uint16_t* ap3 = ap_base + 3 * k_stride;

    const uint16_t* bp_init =
        reinterpret_cast<const uint16_t*>(B_b) + static_cast<size_t>(4 * b_q) * n_stride + bn * kBN_ + b_seg * 32;
    esimd_simd<uint64_t, 4> bp_vec;
    bp_vec[0] = reinterpret_cast<uint64_t>(bp_init);
    bp_vec[1] = reinterpret_cast<uint64_t>(bp_init + n_stride);
    bp_vec[2] = reinterpret_cast<uint64_t>(bp_init + 2 * n_stride);
    bp_vec[3] = reinterpret_cast<uint64_t>(bp_init + 3 * n_stride);

    constexpr esimd::properties props128{
        esimd::alignment<128>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<uint16_t, 64> a0_0, a0_1, a0_2, a0_3;
    esimd_simd<uint16_t, 64> a1_0, a1_1, a1_2, a1_3;
    esimd_simd<uint16_t, 32> b0_0, b0_1, b0_2, b0_3;
    esimd_simd<uint16_t, 32> b1_0, b1_1, b1_2, b1_3;

    auto load_a0_r0 = [&]() SYCL_ESIMD_FUNCTION { a0_0 = esimd::block_load<uint16_t, 64>(ap0, props128); ap0 += 64; };
    auto load_a0_r1 = [&]() SYCL_ESIMD_FUNCTION { a0_1 = esimd::block_load<uint16_t, 64>(ap1, props128); ap1 += 64; };
    auto load_a0_r2 = [&]() SYCL_ESIMD_FUNCTION { a0_2 = esimd::block_load<uint16_t, 64>(ap2, props128); ap2 += 64; };
    auto load_a0_r3 = [&]() SYCL_ESIMD_FUNCTION { a0_3 = esimd::block_load<uint16_t, 64>(ap3, props128); ap3 += 64; };
    auto load_a1_r0 = [&]() SYCL_ESIMD_FUNCTION { a1_0 = esimd::block_load<uint16_t, 64>(ap0, props128); ap0 += 64; };
    auto load_a1_r1 = [&]() SYCL_ESIMD_FUNCTION { a1_1 = esimd::block_load<uint16_t, 64>(ap1, props128); ap1 += 64; };
    auto load_a1_r2 = [&]() SYCL_ESIMD_FUNCTION { a1_2 = esimd::block_load<uint16_t, 64>(ap2, props128); ap2 += 64; };
    auto load_a1_r3 = [&]() SYCL_ESIMD_FUNCTION { a1_3 = esimd::block_load<uint16_t, 64>(ap3, props128); ap3 += 64; };

    auto load_b0 = [&]() SYCL_ESIMD_FUNCTION {
        b0_0 = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(bp_vec[0])), props64);
        b0_1 = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(bp_vec[1])), props64);
        b0_2 = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(bp_vec[2])), props64);
        b0_3 = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(bp_vec[3])), props64);
        bp_vec += b_k16_step_bytes;
    };
    auto load_b1 = [&]() SYCL_ESIMD_FUNCTION {
        b1_0 = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(bp_vec[0])), props64);
        b1_1 = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(bp_vec[1])), props64);
        b1_2 = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(bp_vec[2])), props64);
        b1_3 = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t*>(static_cast<uint64_t>(bp_vec[3])), props64);
        bp_vec += b_k16_step_bytes;
    };

    auto store_buf = [&](int buf, int k_off,
                         esimd_simd<uint16_t, 64>& ar0, esimd_simd<uint16_t, 64>& ar1,
                         esimd_simd<uint16_t, 64>& ar2, esimd_simd<uint16_t, 64>& ar3,
                         esimd_simd<uint16_t, 32>& br0, esimd_simd<uint16_t, 32>& br1,
                         esimd_simd<uint16_t, 32>& br2, esimd_simd<uint16_t, 32>& br3) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
        esimd_simd<uint16_t, 64> ak;
        ak.template select<16, 1>(48) = ar3.template select<16, 1>(k_off);
        ak.template select<16, 1>(32) = ar2.template select<16, 1>(k_off);
        ak.template select<16, 1>(16) = ar1.template select<16, 1>(k_off);
        ak.template select<16, 1>(0)  = ar0.template select<16, 1>(k_off);
        esimd::slm_block_store<uint16_t, 64>(base + a_slm_store_off, ak);

#pragma unroll
        for (int t = 0; t < 4; ++t) {
            esimd_simd<uint16_t, 32> bt;
            bt.template select<8, 2>(1)  = br1.template select<8, 1>(t * 8);
            bt.template select<8, 2>(0)  = br0.template select<8, 1>(t * 8);
            bt.template select<8, 2>(17) = br3.template select<8, 1>(t * 8);
            bt.template select<8, 2>(16) = br2.template select<8, 1>(t * 8);
            esimd::slm_block_store<uint32_t, 16>(
                base + b_slm_tile_base + t * kBOpBytes,
                bt.template bit_cast_view<uint32_t>());
        }
    };

    esimd_simd<float, 64> acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;

    esimd_simd<bf16, 128> cur_b0, cur_b1, cur_b2, cur_b3, cur_a01, cur_a23;

    auto load_slm_ops = [&](int r_buf) SYCL_ESIMD_FUNCTION {
        const int a_off = r_buf * kStageBytes + a_read_off;
        const int b_off = r_buf * kStageBytes + b_read_off_base;
        cur_b0  = esimd::slm_block_load<bf16, 128>(b_off + 0 * kBOpBytes);
        cur_b1  = esimd::slm_block_load<bf16, 128>(b_off + 1 * kBOpBytes);
        cur_b2  = esimd::slm_block_load<bf16, 128>(b_off + 2 * kBOpBytes);
        cur_b3  = esimd::slm_block_load<bf16, 128>(b_off + 3 * kBOpBytes);
        cur_a01 = esimd::slm_block_load<bf16, 128>(a_off);
        cur_a23 = esimd::slm_block_load<bf16, 128>(a_off + 256);
    };

    auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
        esimd_simd<bf16, 64> a0 = cur_a01.template select<64, 1>(0);
        esimd_simd<bf16, 64> a1 = cur_a01.template select<64, 1>(64);
        esimd_simd<bf16, 64> a2 = cur_a23.template select<64, 1>(0);
        esimd_simd<bf16, 64> a3 = cur_a23.template select<64, 1>(64);

        acc[3][0] = esimd::xmx::dpasw<8, 8, float>(acc[3][0], cur_b0, a3);
        acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], cur_b1, a0);
        acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], cur_b1, a1);
        acc[2][1] = esimd::xmx::dpasw<8, 8, float>(acc[2][1], cur_b1, a2);
        acc[3][1] = esimd::xmx::dpasw<8, 8, float>(acc[3][1], cur_b1, a3);
        acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], cur_b0, a0);
        acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], cur_b0, a1);
        acc[2][0] = esimd::xmx::dpasw<8, 8, float>(acc[2][0], cur_b0, a2);

        acc[3][2] = esimd::xmx::dpasw<8, 8, float>(acc[3][2], cur_b2, a3);
        acc[0][3] = esimd::xmx::dpasw<8, 8, float>(acc[0][3], cur_b3, a0);
        acc[1][3] = esimd::xmx::dpasw<8, 8, float>(acc[1][3], cur_b3, a1);
        acc[2][3] = esimd::xmx::dpasw<8, 8, float>(acc[2][3], cur_b3, a2);
        acc[3][3] = esimd::xmx::dpasw<8, 8, float>(acc[3][3], cur_b3, a3);
        acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], cur_b2, a0);
        acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], cur_b2, a1);
        acc[2][2] = esimd::xmx::dpasw<8, 8, float>(acc[2][2], cur_b2, a2);
    };

    auto step_cab4 = [&](int next_r_buf, int w_buf, int k_off,
                         esimd_simd<uint16_t, 64>& ar0, esimd_simd<uint16_t, 64>& ar1,
                         esimd_simd<uint16_t, 64>& ar2, esimd_simd<uint16_t, 64>& ar3,
                         esimd_simd<uint16_t, 32>& br0, esimd_simd<uint16_t, 32>& br1,
                         esimd_simd<uint16_t, 32>& br2, esimd_simd<uint16_t, 32>& br3,
                         auto&& do_load_b, auto&& do_load_a1) SYCL_ESIMD_FUNCTION {
        compute_ops();
        ext_sbar_wait();
        ext_slm_fence_group();
        ext_sbar_signal();

        store_buf(w_buf, k_off, ar0, ar1, ar2, ar3, br0, br1, br2, br3);
        load_slm_ops(next_r_buf);
        do_load_b();
        do_load_a1();
    };

    auto noop = []() SYCL_ESIMD_FUNCTION {};

    load_a0_r0(); load_a0_r1(); load_a0_r2(); load_a0_r3();
    load_b0();
    store_buf(0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3);
    load_b1();
    ext_slm_fence_group();
    ext_sbar_signal();
    store_buf(1, 16, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3);
    load_b0();
    ext_sbar_wait();
    ext_slm_fence_group();
    ext_sbar_signal();
    store_buf(2, 32, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3);
    load_slm_ops(0);
    load_b1();
    if (nk16 > 4) {
        load_b0();
        load_a1_r0(); load_a1_r1(); load_a1_r2(); load_a1_r3();
    }

    int kt = 0;
    for (; kt + 12 < nk16; kt += 8) {
        step_cab4(1, 3, 48, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, load_b1, load_a0_r0);
        step_cab4(2, 0,  0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, load_b0, load_a0_r1);
        step_cab4(3, 1, 16, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, load_b1, load_a0_r2);
        step_cab4(0, 2, 32, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, load_b0, load_a0_r3);

        step_cab4(1, 3, 48, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, load_b1, load_a1_r0);
        step_cab4(2, 0,  0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, load_b0, load_a1_r1);
        step_cab4(3, 1, 16, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, load_b1, load_a1_r2);
        step_cab4(0, 2, 32, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, load_b0, load_a1_r3);
    }

    auto drain_last3 = [&]() SYCL_ESIMD_FUNCTION {
        compute_ops();
        ext_sbar_wait();
        ext_slm_fence_group();
        ext_sbar_signal();
        load_slm_ops(2);
        compute_ops();
        ext_sbar_wait();
        load_slm_ops(3);
        compute_ops();
    };

    const int rem = nk16 - kt;
    if (rem == 12) {
        step_cab4(1, 3, 48, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, load_b1, load_a0_r0);
        step_cab4(2, 0,  0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, load_b0, load_a0_r1);
        step_cab4(3, 1, 16, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, load_b1, load_a0_r2);
        step_cab4(0, 2, 32, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, load_b0, load_a0_r3);

        step_cab4(1, 3, 48, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, load_b1, noop);
        step_cab4(2, 0,  0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, load_b0, noop);
        step_cab4(3, 1, 16, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, load_b1, noop);
        step_cab4(0, 2, 32, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b0_2, b0_3, noop,    noop);

        step_cab4(1, 3, 48, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, noop,    noop);
        drain_last3();
    } else if (rem == 8) {
        step_cab4(1, 3, 48, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, load_b1, noop);
        step_cab4(2, 0,  0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, load_b0, noop);
        step_cab4(3, 1, 16, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, load_b1, noop);
        step_cab4(0, 2, 32, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b0_2, b0_3, noop,    noop);

        step_cab4(1, 3, 48, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, b1_2, b1_3, noop,    noop);
        drain_last3();
    } else {
        step_cab4(1, 3, 48, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, b1_2, b1_3, noop,    noop);
        drain_last3();
    }

    const int m_base = bm * kBM_ + tid_m * 32;
    const int n_base = bn * kBN_ + tid_n * 32;
    esimd_simd<float, 16> bias0(0.0f), bias1(0.0f);
    if constexpr (EC == EpiClass::PureBias || EC == EpiClass::BiasAct || EC == EpiClass::BiasRes) {
        esimd_simd<bf16, 32> b32 = esimd::block_load<bf16, 32>(bias + n_base, esimd::overaligned<64>);
        bias0 = esimd::convert<float>(b32.template select<16, 1>(0).read());
        bias1 = esimd::convert<float>(b32.template select<16, 1>(16).read());
    }

#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            esimd_simd<float, 16> r0, r1;
            r0.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
            r0.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
            r1.template select<8, 1>(0) = acc[h][2].template select<8, 1>(m * 8);
            r1.template select<8, 1>(8) = acc[h][3].template select<8, 1>(m * 8);
            const size_t c_off = static_cast<size_t>(m_base + h * 8 + m) * N + n_base;
            ext_epilogue_store32<EC, StaticActId>(r0, r1, bias0, bias1, C_b, residual, c_off, alpha, act_id);
        }
    }
}

// =========================================================================
// Engine 3: 128x128 DB32K-WG32 (GRF=256, 2-Buffer BK=32, 32 KB SLM -> 2 WGs/DSS)
// =========================================================================
// Unified high-speed engine for both NT (IsNT=true) and NN (IsNT=false),
// both 2D GEMM (with optional GuardM for odd M) and 3D/4D BMM (e.g. PV [B, 1024, 1024]@[B, 1024, 128]).
template <bool IsBatched, bool IsNT, bool GuardM, EpiClass EC>
SYCL_ESIMD_FUNCTION inline void bf16_gemm_128x128_db32k_body(
    sycl::nd_item<1> it,
    const bf16* A, const bf16* B, bf16* C,
    const bf16* bias, const bf16* residual,
    int M, int N, int K, int grid_n, int swizzle,
    float alpha, int act_id,
    int tiles_mn, int64_t stride_a, int64_t stride_b, int64_t stride_c) {
    constexpr int kBM_ = 128;
    constexpr int kBN_ = 128;
    constexpr int kBNtiles = kBN_ / 8;                   // 16
    constexpr int kAStepBytes = kBM_ * kDpasK16 * 2;     // 4096
    constexpr int kABufBytes = 2 * kAStepBytes;          // 8192
    constexpr int kBBufBytes = 2 * kBNtiles * kBOpBytes; // 8192
    constexpr int kStageBytes = kABufBytes + kBBufBytes; // 16384
    constexpr int kSlmBytes = 2 * kStageBytes;           // 32768 (32 KB -> 2 WGs/Xe-core!)

    esimd::slm_init<kSlmBytes>();

    const int raw_gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id());

    int gid = raw_gid;
    const bf16* A_b = A;
    const bf16* B_b = B;
    bf16* C_b = C;
    if constexpr (IsBatched) {
        const int b_idx = raw_gid / tiles_mn;
        gid = raw_gid - b_idx * tiles_mn;
        A_b = A + static_cast<size_t>(b_idx) * static_cast<size_t>(stride_a);
        B_b = B + static_cast<size_t>(b_idx) * static_cast<size_t>(stride_b);
        C_b = C + static_cast<size_t>(b_idx) * static_cast<size_t>(stride_c);
    }

    const int swz_band = swizzle * grid_n;
    const int bm = (swizzle == 1)
                       ? (gid / grid_n)
                       : ((gid / swz_band) * swizzle + (gid % swz_band) % swizzle);
    const int bn = (swizzle == 1)
                       ? (gid % grid_n)
                       : ((gid % swz_band) / swizzle);

    const int tid_m = tid >> 2;    // 0..7
    const int tid_n = tid & 3;     // 0..3
    const int lane_half = tid & 1; // 0..1
    const int nk = K / kBK32;

    const int a_slm_store_off = ((tid >> 2) * 2 + (tid & 1)) * 256 + ((tid >> 1) & 1) * 128;
    const int a_slm_read_off = (tid_m * 2 + lane_half) * 256;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t n_stride = static_cast<size_t>(N);
    const int a_row0 = bm * kBM_ + tid * 4;
    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A_b) + static_cast<size_t>(a_row0) * k_stride;

    // NT: b_kstep = tid >> 4 (0..1), b_ntile = tid & 15 (0..15) -> 8 rows x 16 bf16 (8 x 32B)
    // NN: b_i = tid >> 1 (0..15), b_half = tid & 1 -> 2 rows x 64 bf16 (2 x 128B)
    const int b_kstep_nt = tid >> 4;
    const int b_ntile_nt = tid & 15;
    const int b_slm_nt_off = kABufBytes + (b_kstep_nt * kBNtiles + b_ntile_nt) * kBOpBytes;
    const uint64_t k_stride_bytes = static_cast<uint64_t>(k_stride) * 2ULL;
    const uint64_t bp_nt_init = reinterpret_cast<uint64_t>(
        reinterpret_cast<const uint16_t*>(B_b) +
        static_cast<size_t>(bn * kBN_ + b_ntile_nt * 8) * k_stride +
        b_kstep_nt * kDpasK16);
    esimd_simd<uint64_t, 8> bp_nt_vec;
    if constexpr (IsNT) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            bp_nt_vec[r] = bp_nt_init + static_cast<uint64_t>(r) * k_stride_bytes;
        }
    }

    const int b_i_nn = tid >> 1;
    const int b_half_nn = tid & 1;
    const int b_slm_nn_base = kABufBytes + ((b_i_nn >> 3) * kBNtiles + b_half_nn * 8) * kBOpBytes + (b_i_nn & 7) * 32;
    const size_t b_k_step_nn = static_cast<size_t>(kBK32) * n_stride;
    const uint16_t* bp_nn =
        reinterpret_cast<const uint16_t*>(B_b) + static_cast<size_t>(2 * b_i_nn) * n_stride + bn * kBN_ + b_half_nn * 64;

    constexpr esimd::properties props32{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props128{
        esimd::alignment<128>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<uint16_t, 32> a_reg[4];
    esimd_simd<uint32_t, 8> b_nt[8];
    esimd_simd<uint16_t, 64> b_lo64, b_hi64;

    auto stage_load = [&]() SYCL_ESIMD_FUNCTION {
        if constexpr (GuardM) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (a_row0 + r < M) {
                    a_reg[r] = esimd::block_load<uint16_t, 32>(ap + r * k_stride, props64);
                } else {
                    a_reg[r] = 0;
                }
            }
        } else {
            a_reg[0] = esimd::block_load<uint16_t, 32>(ap, props64);
            a_reg[1] = esimd::block_load<uint16_t, 32>(ap + k_stride, props64);
            a_reg[2] = esimd::block_load<uint16_t, 32>(ap + 2 * k_stride, props64);
            a_reg[3] = esimd::block_load<uint16_t, 32>(ap + 3 * k_stride, props64);
        }
        ap += kBK32;

        if constexpr (IsNT) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                b_nt[r] = esimd::block_load<uint32_t, 8>(
                    reinterpret_cast<const uint32_t*>(static_cast<uint64_t>(bp_nt_vec[r])), props32);
            }
            bp_nt_vec += 64ULL; // BK=32 bf16 = 64 bytes
        } else {
            b_lo64 = esimd::block_load<uint16_t, 64>(bp_nn, props128);
            b_hi64 = esimd::block_load<uint16_t, 64>(bp_nn + n_stride, props128);
            bp_nn += b_k_step_nn;
        }
    };

    auto stage_store = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
        esimd_simd<uint16_t, 64> ak0, ak1;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            ak0.template select<16, 1>(r * 16) = a_reg[r].template select<16, 1>(0);
            ak1.template select<16, 1>(r * 16) = a_reg[r].template select<16, 1>(16);
        }
        esimd::slm_block_store<uint16_t, 64>(base + a_slm_store_off, ak0);
        esimd::slm_block_store<uint16_t, 64>(base + kAStepBytes + a_slm_store_off, ak1);

        if constexpr (IsNT) {
            transpose_8x8_u32_to_slm(
                base + b_slm_nt_off,
                b_nt[0], b_nt[1], b_nt[2], b_nt[3], b_nt[4], b_nt[5], b_nt[6], b_nt[7]);
        } else {
            esimd_simd<uint16_t, 64> bp0, bp1;
            bp0.template select<32, 2>(0) = b_lo64.template select<32, 1>(0);
            bp0.template select<32, 2>(1) = b_hi64.template select<32, 1>(0);
            bp1.template select<32, 2>(0) = b_lo64.template select<32, 1>(32);
            bp1.template select<32, 2>(1) = b_hi64.template select<32, 1>(32);
            esimd_simd<uint32_t, 32> b32_0 = bp0.template bit_cast_view<uint32_t>();
            esimd_simd<uint32_t, 32> b32_1 = bp1.template bit_cast_view<uint32_t>();
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                esimd::slm_block_store<uint32_t, 8>(
                    base + b_slm_nn_base + t * kBOpBytes,
                    b32_0.template select<8, 1>(t * 8).read());
                esimd::slm_block_store<uint32_t, 8>(
                    base + b_slm_nn_base + (4 + t) * kBOpBytes,
                    b32_1.template select<8, 1>(t * 8).read());
            }
        }
    };

    esimd_simd<float, 64> acc[2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;

    auto compute_stage = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            esimd_simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(
                base + ks * kAStepBytes + a_slm_read_off);
            const int b0_off = base + kABufBytes + (ks * kBNtiles + tid_n * 4) * kBOpBytes;
            esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(b0_off + 0 * kBOpBytes);
            esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(b0_off + 1 * kBOpBytes);
            esimd_simd<bf16, 128> b2 = esimd::slm_block_load<bf16, 128>(b0_off + 2 * kBOpBytes);
            esimd_simd<bf16, 128> b3 = esimd::slm_block_load<bf16, 128>(b0_off + 3 * kBOpBytes);
            esimd_simd<bf16, 64> a0 = a01.template select<64, 1>(0);
            esimd_simd<bf16, 64> a1 = a01.template select<64, 1>(64);

            acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], b0, a0);
            acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], b1, a0);
            acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], b1, a1);
            acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], b0, a1);
            acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], b2, a0);
            acc[0][3] = esimd::xmx::dpasw<8, 8, float>(acc[0][3], b3, a0);
            acc[1][3] = esimd::xmx::dpasw<8, 8, float>(acc[1][3], b3, a1);
            acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], b2, a1);
        }
    };

    // Keep stage_load() + compute_stage() + stage_store() inside a single loop
    // basic block so IGC -SWSBDepReduction never drops live-out UGM SBID waits
    // across multi-predecessor loop-exit join blocks on DG2.
    stage_load();
    stage_store(0);
    esimd::barrier();
    for (int kt = 0; kt < nk - 1; ++kt) {
        const int cur = kt & 1;
        stage_load();
        compute_stage(cur);
        stage_store(cur ^ 1);
        esimd::barrier();
    }
    compute_stage((nk - 1) & 1);

    const int m_base = bm * kBM_ + tid_m * 16;
    const int n_base = bn * kBN_ + tid_n * 32;
    esimd_simd<float, 16> bias0(0.0f), bias1(0.0f);
    if constexpr (EC == EpiClass::PureBias || EC == EpiClass::BiasAct || EC == EpiClass::BiasRes) {
        esimd_simd<bf16, 32> b32 = esimd::block_load<bf16, 32>(bias + n_base, esimd::overaligned<64>);
        bias0 = esimd::convert<float>(b32.template select<16, 1>(0).read());
        bias1 = esimd::convert<float>(b32.template select<16, 1>(16).read());
    }

#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int row = m_base + h * 8 + m;
            if constexpr (GuardM) {
                if (row >= M) continue;
            }
            esimd_simd<float, 16> r0, r1;
            r0.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
            r0.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
            r1.template select<8, 1>(0) = acc[h][2].template select<8, 1>(m * 8);
            r1.template select<8, 1>(8) = acc[h][3].template select<8, 1>(m * 8);
            const size_t c_off = static_cast<size_t>(row) * N + n_base;
            ext_epilogue_store32<EC>(r0, r1, bias0, bias1, C_b, residual, c_off, alpha, act_id);
        }
    }
}

// =========================================================================
// Engine 4: 64x64 BK=64 DB32K-WG32 (GRF=256, Narrow-M & Small-N BMM PV/QKT)
// =========================================================================
template <bool IsBatched, bool IsNT, bool GuardM, EpiClass EC, bool StreamB = false>
SYCL_ESIMD_FUNCTION inline void bf16_gemm_64x64_bk64_body(
    sycl::nd_item<1> it,
    const bf16* A, const bf16* B, bf16* C,
    const bf16* bias, const bf16* residual,
    int M, int N, int K, int grid_n,
    float alpha, int act_id,
    int tiles_mn, int64_t stride_a, int64_t stride_b, int64_t stride_c) {
    constexpr int kBM_ = 64;
    constexpr int kBN_ = 64;
    constexpr int kBK_ = 64;
    constexpr int kSteps = 4;
    constexpr int kBNtiles = 8;
    constexpr int kAStepBytes = kBM_ * kDpasK16 * 2;          // 2048
    constexpr int kABufBytes = kSteps * kAStepBytes;          // 8192
    constexpr int kBBufBytes = kSteps * kBNtiles * kBOpBytes; // 8192
    constexpr int kStageBytes = kABufBytes + kBBufBytes;      // 16384
    constexpr int kSlmBytes = 2 * kStageBytes;                // 32768 (32 KB -> 2 WGs/DSS!)

    esimd::slm_init<kSlmBytes>();

    const int raw_gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id());

    int gid = raw_gid;
    const bf16* A_b = A;
    const bf16* B_b = B;
    bf16* C_b = C;
    if constexpr (IsBatched) {
        const int b_idx = raw_gid / tiles_mn;
        gid = raw_gid - b_idx * tiles_mn;
        A_b = A + static_cast<size_t>(b_idx) * static_cast<size_t>(stride_a);
        B_b = B + static_cast<size_t>(b_idx) * static_cast<size_t>(stride_b);
        C_b = C + static_cast<size_t>(b_idx) * static_cast<size_t>(stride_c);
    }

    const int bm = gid / grid_n;
    const int bn = gid % grid_n;
    const int tid_m = tid >> 2;    // 0..7
    const int tid_n = tid & 3;     // 0..3
    const int lane_half = tid & 1; // 0..1
    const int nk = K / kBK_;

    const int a_read_off = tid_m * 256 + lane_half * 128;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t n_stride = static_cast<size_t>(N);
    const int a_row0 = bm * kBM_ + tid * 2;
    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A_b) + static_cast<size_t>(a_row0) * k_stride;

    // NT: 4 ksteps x 8 ntiles = 32 threads (1-to-1)
    const int b_kstep_nt = tid >> 3;
    const int b_ntile_nt = tid & 7;
    const int b_slm_nt_off = kABufBytes + (b_kstep_nt * kBNtiles + b_ntile_nt) * kBOpBytes;
    const uint64_t k_stride_bytes = static_cast<uint64_t>(k_stride) * 2ULL;
    const uint64_t bp_nt_init = reinterpret_cast<uint64_t>(
        reinterpret_cast<const uint16_t*>(B_b) +
        static_cast<size_t>(bn * kBN_ + b_ntile_nt * 8) * k_stride +
        b_kstep_nt * kDpasK16);
    esimd_simd<uint64_t, 8> bp_nt_vec;
    if constexpr (IsNT) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            bp_nt_vec[r] = bp_nt_init + static_cast<uint64_t>(r) * k_stride_bytes;
        }
    }

    // NN: 32 k-pairs x 64 cols
    const int b_kstep_nn = tid >> 3;
    const int b_i_in_nn = tid & 7;
    const int b_slm_nn_base = kABufBytes + (b_kstep_nn * kBNtiles) * kBOpBytes + b_i_in_nn * 32;
    const size_t b_k_step_nn = static_cast<size_t>(kBK_) * n_stride;
    const uint16_t* bp_nn =
        reinterpret_cast<const uint16_t*>(B_b) + static_cast<size_t>(2 * tid) * n_stride + bn * kBN_;

    constexpr esimd::properties props32_ca{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props32_st{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props64_ca{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props64_st{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props128{
        esimd::alignment<128>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    const bool r0_ok = (a_row0 < M);
    const bool r1_ok = (a_row0 + 1 < M);

    esimd_simd<uint16_t, 64> a_r0, a_r1;
    esimd_simd<uint16_t, 64> a1_r0, a1_r1;

    esimd_simd<float, 64> acc0(0.0f), acc1(0.0f);

    auto compute_stage = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
#pragma unroll
        for (int ks = 0; ks < kSteps; ++ks) {
            esimd_simd<bf16, 64> ah =
                esimd::slm_block_load<bf16, 64>(base + ks * kAStepBytes + a_read_off);
            const int boff = base + kABufBytes + (ks * kBNtiles + tid_n * 2) * kBOpBytes;
            esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(boff);
            esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(boff + kBOpBytes);
            acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b0, ah);
            acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b1, ah);
        }
    };

    if constexpr (IsNT) {
        if (nk >= 4 && (nk & 1) == 0) {
            const uint64_t bp64_init = reinterpret_cast<uint64_t>(
                reinterpret_cast<const uint16_t*>(B_b) +
                static_cast<size_t>(bn * kBN_ + b_ntile_nt * 8) * k_stride +
                b_kstep_nt * 32);
            esimd_simd<uint64_t, 8> bp64_vec;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                bp64_vec[r] = bp64_init + static_cast<uint64_t>(r) * k_stride_bytes;
            }
            const int b_slm_p0 = kABufBytes + (((b_kstep_nt & 1) * 2) * kBNtiles + b_ntile_nt) * kBOpBytes;
            const int b_slm_p1 = kABufBytes + (((b_kstep_nt & 1) * 2 + 1) * kBNtiles + b_ntile_nt) * kBOpBytes;

            esimd_simd<uint32_t, 16> b64_0[8];
            esimd_simd<uint32_t, 16> b64_1[8];

            auto load_a_nt = [&](esimd_simd<uint16_t, 64>& ar0,
                                 esimd_simd<uint16_t, 64>& ar1) SYCL_ESIMD_FUNCTION {
                if constexpr (GuardM) {
                    ar0 = r0_ok ? esimd::block_load<uint16_t, 64>(ap, props128) : esimd_simd<uint16_t, 64>(0);
                    ar1 = r1_ok ? esimd::block_load<uint16_t, 64>(ap + k_stride, props128) : esimd_simd<uint16_t, 64>(0);
                } else {
                    ar0 = esimd::block_load<uint16_t, 64>(ap, props128);
                    ar1 = esimd::block_load<uint16_t, 64>(ap + k_stride, props128);
                }
                ap += kBK_;
            };

            auto load_b64_nt = [&](esimd_simd<uint32_t, 16> (&b64)[8]) SYCL_ESIMD_FUNCTION {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const auto* p = reinterpret_cast<const uint32_t*>(static_cast<uint64_t>(bp64_vec[r]));
                    if constexpr (StreamB) {
                        b64[r] = esimd::block_load<uint32_t, 16>(p, props64_st);
                    } else {
                        b64[r] = esimd::block_load<uint32_t, 16>(p, props64_ca);
                    }
                }
                bp64_vec += 256ULL; // 128 bf16 = 256 bytes (2 BK=64 stages)
            };

            auto store_a_nt = [&](int buf,
                                  esimd_simd<uint16_t, 64>& ar0,
                                  esimd_simd<uint16_t, 64>& ar1) SYCL_ESIMD_FUNCTION {
                const int base = buf * kStageBytes;
#pragma unroll
                for (int ks = 0; ks < kSteps; ++ks) {
                    esimd_simd<uint16_t, 32> ak;
                    ak.template select<16, 1>(0)  = ar0.template select<16, 1>(ks * 16);
                    ak.template select<16, 1>(16) = ar1.template select<16, 1>(ks * 16);
                    esimd::slm_block_store<uint16_t, 32>(base + ks * kAStepBytes + tid * 64, ak);
                }
            };

            auto store_b64_nt = [&](int buf,
                                    esimd_simd<uint32_t, 16> (&b64)[8],
                                    int phase) SYCL_ESIMD_FUNCTION {
                const bool active = (phase == 0) ? (b_kstep_nt < 2) : (b_kstep_nt >= 2);
                if (active) {
                    const int base = buf * kStageBytes;
                    transpose_8x8_u32_to_slm(
                        base + b_slm_p0,
                        b64[0].template select<8, 1>(0).read(), b64[1].template select<8, 1>(0).read(),
                        b64[2].template select<8, 1>(0).read(), b64[3].template select<8, 1>(0).read(),
                        b64[4].template select<8, 1>(0).read(), b64[5].template select<8, 1>(0).read(),
                        b64[6].template select<8, 1>(0).read(), b64[7].template select<8, 1>(0).read());
                    transpose_8x8_u32_to_slm(
                        base + b_slm_p1,
                        b64[0].template select<8, 1>(8).read(), b64[1].template select<8, 1>(8).read(),
                        b64[2].template select<8, 1>(8).read(), b64[3].template select<8, 1>(8).read(),
                        b64[4].template select<8, 1>(8).read(), b64[5].template select<8, 1>(8).read(),
                        b64[6].template select<8, 1>(8).read(), b64[7].template select<8, 1>(8).read());
                }
            };

            auto pair_step = [&](esimd_simd<uint32_t, 16> (&b_odd)[8],
                                 esimd_simd<uint32_t, 16> (&b_even)[8],
                                 esimd_simd<uint32_t, 16> (&b_next)[8]) SYCL_ESIMD_FUNCTION {
                store_a_nt(1, a1_r0, a1_r1);
                store_b64_nt(1, b_odd, 1);
                compute_stage(0);
                ext_slm_fence_group();
                ext_sbar_signal();
                load_a_nt(a1_r0, a1_r1);
                ext_sbar_wait();

                store_a_nt(0, a_r0, a_r1);
                store_b64_nt(0, b_even, 0);
                compute_stage(1);
                ext_slm_fence_group();
                ext_sbar_signal();
                load_a_nt(a_r0, a_r1);
                load_b64_nt(b_next);
                ext_sbar_wait();
            };

            auto drain_last4 = [&](esimd_simd<uint32_t, 16> (&b_odd)[8],
                                   esimd_simd<uint32_t, 16> (&b_even)[8]) SYCL_ESIMD_FUNCTION {
                store_a_nt(1, a1_r0, a1_r1);
                store_b64_nt(1, b_odd, 1);
                compute_stage(0);
                ext_slm_fence_group();
                ext_sbar_signal();
                load_a_nt(a1_r0, a1_r1);
                ext_sbar_wait();

                store_a_nt(0, a_r0, a_r1);
                store_b64_nt(0, b_even, 0);
                compute_stage(1);
                ext_slm_fence_group();
                ext_sbar_signal();
                ext_sbar_wait();

                store_a_nt(1, a1_r0, a1_r1);
                store_b64_nt(1, b_even, 1);
                compute_stage(0);
                ext_slm_fence_group();
                ext_sbar_signal();
                ext_sbar_wait();

                compute_stage(1);
            };

            load_a_nt(a_r0, a_r1);
            load_b64_nt(b64_0);
            store_a_nt(0, a_r0, a_r1);
            store_b64_nt(0, b64_0, 0);
            ext_slm_fence_group();
            ext_sbar_signal();
            load_a_nt(a1_r0, a1_r1);
            load_b64_nt(b64_1);
            load_a_nt(a_r0, a_r1);
            ext_sbar_wait();

            int kt = 0;
            for (; kt + 6 < nk; kt += 4) {
                pair_step(b64_0, b64_1, b64_0);
                pair_step(b64_1, b64_0, b64_1);
            }
            if (nk - kt == 6) {
                pair_step(b64_0, b64_1, b64_0);
                drain_last4(b64_1, b64_0);
            } else {
                drain_last4(b64_0, b64_1);
            }
        } else {
            esimd_simd<uint32_t, 8> b_nt[8];
            esimd_simd<uint32_t, 8> b1_nt[8];

            auto stage_load_nt = [&](esimd_simd<uint16_t, 64>& ar0,
                                     esimd_simd<uint16_t, 64>& ar1,
                                     esimd_simd<uint32_t, 8> (&bnt)[8]) SYCL_ESIMD_FUNCTION {
                if constexpr (GuardM) {
                    ar0 = r0_ok ? esimd::block_load<uint16_t, 64>(ap, props128) : esimd_simd<uint16_t, 64>(0);
                    ar1 = r1_ok ? esimd::block_load<uint16_t, 64>(ap + k_stride, props128) : esimd_simd<uint16_t, 64>(0);
                } else {
                    ar0 = esimd::block_load<uint16_t, 64>(ap, props128);
                    ar1 = esimd::block_load<uint16_t, 64>(ap + k_stride, props128);
                }
                ap += kBK_;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const auto* p = reinterpret_cast<const uint32_t*>(static_cast<uint64_t>(bp_nt_vec[r]));
                    if constexpr (StreamB) {
                        bnt[r] = esimd::block_load<uint32_t, 8>(p, props32_st);
                    } else {
                        bnt[r] = esimd::block_load<uint32_t, 8>(p, props32_ca);
                    }
                }
                bp_nt_vec += 128ULL; // BK=64 bf16 = 128 bytes
            };

            auto stage_store_nt = [&](int buf,
                                      esimd_simd<uint16_t, 64>& ar0,
                                      esimd_simd<uint16_t, 64>& ar1,
                                      esimd_simd<uint32_t, 8> (&bnt)[8]) SYCL_ESIMD_FUNCTION {
                const int base = buf * kStageBytes;
#pragma unroll
                for (int ks = 0; ks < kSteps; ++ks) {
                    esimd_simd<uint16_t, 32> ak;
                    ak.template select<16, 1>(0)  = ar0.template select<16, 1>(ks * 16);
                    ak.template select<16, 1>(16) = ar1.template select<16, 1>(ks * 16);
                    esimd::slm_block_store<uint16_t, 32>(base + ks * kAStepBytes + tid * 64, ak);
                }
                transpose_8x8_u32_to_slm(
                    base + b_slm_nt_off,
                    bnt[0], bnt[1], bnt[2], bnt[3], bnt[4], bnt[5], bnt[6], bnt[7]);
            };

            stage_load_nt(a_r0, a_r1, b_nt);
            stage_store_nt(0, a_r0, a_r1, b_nt);
            ext_slm_fence_group();
            ext_sbar_signal();
            if (nk > 1) stage_load_nt(a1_r0, a1_r1, b1_nt);
            if (nk > 2) stage_load_nt(a_r0, a_r1, b_nt);
            ext_sbar_wait();
            if (nk == 1) {
                compute_stage(0);
            } else {
                int kt = 0;
                for (; kt + 1 < nk - 2; kt += 2) {
                    stage_store_nt(1, a1_r0, a1_r1, b1_nt);
                    compute_stage(0);
                    ext_slm_fence_group();
                    ext_sbar_signal();
                    if (kt + 3 < nk) stage_load_nt(a1_r0, a1_r1, b1_nt);
                    ext_sbar_wait();

                    stage_store_nt(0, a_r0, a_r1, b_nt);
                    compute_stage(1);
                    ext_slm_fence_group();
                    ext_sbar_signal();
                    if (kt + 4 < nk) stage_load_nt(a_r0, a_r1, b_nt);
                    ext_sbar_wait();
                }
                if (kt < nk - 2) {
                    stage_store_nt(1, a1_r0, a1_r1, b1_nt);
                    compute_stage(0);
                    ext_slm_fence_group();
                    ext_sbar_signal();
                    ext_sbar_wait();

                    stage_store_nt(0, a_r0, a_r1, b_nt);
                    compute_stage(1);
                    ext_slm_fence_group();
                    ext_sbar_signal();
                    ext_sbar_wait();
                    compute_stage(0);
                } else {
                    stage_store_nt(1, a1_r0, a1_r1, b1_nt);
                    compute_stage(0);
                    ext_slm_fence_group();
                    ext_sbar_signal();
                    ext_sbar_wait();
                    compute_stage(1);
                }
            }
        }
    } else {
        esimd_simd<uint16_t, 64> b_lo64, b_hi64;

        auto stage_load = [&](esimd_simd<uint16_t, 64>& ar0, esimd_simd<uint16_t, 64>& ar1,
                              esimd_simd<uint16_t, 64>& blo, esimd_simd<uint16_t, 64>& bhi) SYCL_ESIMD_FUNCTION {
            if constexpr (GuardM) {
                if (r0_ok) ar0 = esimd::block_load<uint16_t, 64>(ap, props128);
                else ar0 = 0;
                if (r1_ok) ar1 = esimd::block_load<uint16_t, 64>(ap + k_stride, props128);
                else ar1 = 0;
            } else {
                ar0 = esimd::block_load<uint16_t, 64>(ap, props128);
                ar1 = esimd::block_load<uint16_t, 64>(ap + k_stride, props128);
            }
            ap += kBK_;
            blo = esimd::block_load<uint16_t, 64>(bp_nn, props128);
            bhi = esimd::block_load<uint16_t, 64>(bp_nn + n_stride, props128);
            bp_nn += b_k_step_nn;
        };

        auto stage_store = [&](int buf,
                               esimd_simd<uint16_t, 64>& ar0, esimd_simd<uint16_t, 64>& ar1,
                               esimd_simd<uint16_t, 64>& blo, esimd_simd<uint16_t, 64>& bhi) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStageBytes;
#pragma unroll
            for (int ks = 0; ks < kSteps; ++ks) {
                esimd_simd<uint16_t, 32> ak;
                ak.template select<16, 1>(0)  = ar0.template select<16, 1>(ks * 16);
                ak.template select<16, 1>(16) = ar1.template select<16, 1>(ks * 16);
                esimd::slm_block_store<uint16_t, 32>(base + ks * kAStepBytes + tid * 64, ak);
            }
            esimd_simd<uint16_t, 64> bp0, bp1;
            bp0.template select<32, 2>(0) = blo.template select<32, 1>(0);
            bp0.template select<32, 2>(1) = bhi.template select<32, 1>(0);
            bp1.template select<32, 2>(0) = blo.template select<32, 1>(32);
            bp1.template select<32, 2>(1) = bhi.template select<32, 1>(32);
            esimd_simd<uint32_t, 32> b32_0 = bp0.template bit_cast_view<uint32_t>();
            esimd_simd<uint32_t, 32> b32_1 = bp1.template bit_cast_view<uint32_t>();
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                esimd::slm_block_store<uint32_t, 8>(
                    base + b_slm_nn_base + t * kBOpBytes,
                    b32_0.template select<8, 1>(t * 8).read());
                esimd::slm_block_store<uint32_t, 8>(
                    base + b_slm_nn_base + (4 + t) * kBOpBytes,
                    b32_1.template select<8, 1>(t * 8).read());
            }
        };

        esimd_simd<uint16_t, 64> a1_r0, a1_r1, b1_lo64, b1_hi64;
        stage_load(a_r0, a_r1, b_lo64, b_hi64);
        stage_store(0, a_r0, a_r1, b_lo64, b_hi64);
        ext_slm_fence_group();
        ext_sbar_signal();
        if (nk > 1) stage_load(a1_r0, a1_r1, b1_lo64, b1_hi64);
        if (nk > 2) stage_load(a_r0, a_r1, b_lo64, b_hi64);
        ext_sbar_wait();
        if (nk == 1) {
            compute_stage(0);
        } else {
            int kt = 0;
            for (; kt + 1 < nk - 2; kt += 2) {
                stage_store(1, a1_r0, a1_r1, b1_lo64, b1_hi64);
                compute_stage(0);
                ext_slm_fence_group();
                ext_sbar_signal();
                if (kt + 3 < nk) stage_load(a1_r0, a1_r1, b1_lo64, b1_hi64);
                ext_sbar_wait();

                stage_store(0, a_r0, a_r1, b_lo64, b_hi64);
                compute_stage(1);
                ext_slm_fence_group();
                ext_sbar_signal();
                if (kt + 4 < nk) stage_load(a_r0, a_r1, b_lo64, b_hi64);
                ext_sbar_wait();
            }
            if (kt < nk - 2) {
                stage_store(1, a1_r0, a1_r1, b1_lo64, b1_hi64);
                compute_stage(0);
                ext_slm_fence_group();
                ext_sbar_signal();
                ext_sbar_wait();

                stage_store(0, a_r0, a_r1, b_lo64, b_hi64);
                compute_stage(1);
                ext_slm_fence_group();
                ext_sbar_signal();
                ext_sbar_wait();
                compute_stage(0);
            } else {
                stage_store(1, a1_r0, a1_r1, b1_lo64, b1_hi64);
                compute_stage(0);
                ext_slm_fence_group();
                ext_sbar_signal();
                ext_sbar_wait();
                compute_stage(1);
            }
        }
    }

    const int row0 = bm * kBM_ + tid_m * 8;
    const int col0 = bn * kBN_ + tid_n * 16;
    esimd_simd<float, 16> bias_v(0.0f);
    if constexpr (EC == EpiClass::PureBias || EC == EpiClass::BiasAct || EC == EpiClass::BiasRes) {
        bias_v = esimd::convert<float>(esimd::block_load<bf16, 16>(bias + col0, esimd::overaligned<32>));
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int r = row0 + m;
        if constexpr (GuardM) {
            if (r >= M) continue;
        }
        esimd_simd<float, 16> r0;
        r0.template select<8, 1>(0) = acc0.template select<8, 1>(m * 8);
        r0.template select<8, 1>(8) = acc1.template select<8, 1>(m * 8);
        const size_t c_off = static_cast<size_t>(r) * N + col0;
        ext_epilogue_store16<EC>(r0, bias_v, C_b, residual, c_off, alpha, act_id);
    }
}

// =========================================================================
// Engine 5: General Boundary-Guarded XMX dpasw<8,8> Tail (64x64, BK=32, 16KB SLM)
// =========================================================================
// Safely handles ANY arbitrary/odd M >= 1, N >= 1, K >= 1 for both NT & NN,
// both 2D GEMM (all 10 EpilogueKind + alpha) and 3D/4D BMM (+ alpha + broadcast_b).
template <bool IsBatched, bool IsNT>
SYCL_ESIMD_FUNCTION inline void bf16_gemm_ext_tail_body(
    sycl::nd_item<1> it,
    const bf16* A, const bf16* B, bf16* C,
    const bf16* bias, const bf16* residual,
    int M, int N, int K,
    float alpha, int epi_kind,
    int tiles_mn, int64_t stride_a, int64_t stride_b, int64_t stride_c) {
    constexpr int kTBM = 64;
    constexpr int kTBN = 64;
    constexpr int kTBK = 32;
    constexpr int kTBNtiles = 8;
    constexpr int kTAStepBytes = kTBM * kDpasK16 * 2;          // 2048
    constexpr int kTABufBytes = 2 * kTAStepBytes;             // 4096
    constexpr int kTBBufBytes = 2 * kTBNtiles * kBOpBytes;    // 4096
    constexpr int kTStageBytes = kTABufBytes + kTBBufBytes;   // 8192
    constexpr int kTSlmBytes = 2 * kTStageBytes;              // 16384

    esimd::slm_init<kTSlmBytes>();

    const int raw_gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id()); // 0..31

    int gid = raw_gid;
    const bf16* A_b = A;
    const bf16* B_b = B;
    bf16* C_b = C;
    if constexpr (IsBatched) {
        const int b_idx = raw_gid / tiles_mn;
        gid = raw_gid - b_idx * tiles_mn;
        A_b = A + static_cast<size_t>(b_idx) * static_cast<size_t>(stride_a);
        B_b = B + static_cast<size_t>(b_idx) * static_cast<size_t>(stride_b);
        C_b = C + static_cast<size_t>(b_idx) * static_cast<size_t>(stride_c);
    }

    const int grid_m = (M + kTBM - 1) / kTBM;
    const int grid_n = (N + kTBN - 1) / kTBN;
    const int swz = ((grid_m >= 8) && (grid_m % 8 == 0) && grid_n >= 16)
                        ? 8
                        : (((grid_m >= 4) && (grid_m % 4 == 0) && grid_n >= 8) ? 4 : 1);
    const int swz_band = swz * grid_n;
    const int bm = (swz == 1) ? (gid / grid_n) : ((gid / swz_band) * swz + (gid % swz_band) % swz);
    const int bn = (swz == 1) ? (gid % grid_n) : ((gid % swz_band) / swz);

    const int tid_m = tid >> 2; // 0..7
    const int tid_n = tid & 3;  // 0..3
    const int m_base = bm * kTBM;
    const int n_base = bn * kTBN;
    const int nk = (K + kTBK - 1) / kTBK;

    const int a_load_off = tid_m * 256 + (tid & 1) * 128;
    const bool a_aligned16 = ((K & 7) == 0);
    const bool b_aligned16 = ((N & 7) == 0);
    const int r0 = m_base + tid * 2;
    const int r1 = r0 + 1;

    // NT B mapping: 2 kstep x 8 ntiles x 2 khalf = 32 threads (each loads 8 rows x 8 bf16)
    const int b_kstep_nt = tid >> 4;        // 0..1
    const int b_ntile_nt = (tid >> 1) & 7;  // 0..7
    const int b_khalf_nt = tid & 1;         // 0..1 (0: kp=0..3, 1: kp=4..7)
    const int b_slm_nt_off = (b_kstep_nt * kTBNtiles + b_ntile_nt) * kBOpBytes + b_khalf_nt * 128;

    // NN B mapping: 16 k-pairs x 2 halves (32 cols each) = 32 threads
    const int b_i_nn = tid >> 1;
    const int b_half_nn = tid & 1;
    const int b_tile_base_nn = ((b_i_nn >> 3) * kTBNtiles + b_half_nn * 4) * kBOpBytes + (b_i_nn & 7) * 32;
    const int c_start_nn = n_base + b_half_nn * 32;
    const bool full_c_nn = (c_start_nn + 32 <= N) && b_aligned16;
    const int valid_c_nn = (c_start_nn + 32 <= N) ? 32 : (c_start_nn < N ? (N - c_start_nn) : 0);

    esimd_simd<uint16_t, 32> a_r0, a_r1;
    esimd_simd<uint32_t, 4> b_nt_r[8];
    esimd_simd<uint16_t, 32> b_lo_nn, b_hi_nn;

    auto stage_load = [&](int kt) SYCL_ESIMD_FUNCTION {
        const int k0 = kt * kTBK;
        const bool full_k = (k0 + kTBK <= K);
        const int valid_k = full_k ? kTBK : (K - k0);
        if (r0 < M) {
            if (full_k && a_aligned16) {
                a_r0 = esimd::block_load<uint16_t, 32>(
                    reinterpret_cast<const uint16_t*>(A_b) + static_cast<size_t>(r0) * K + k0);
            } else {
                a_r0 = 0;
                const uint16_t* ap = reinterpret_cast<const uint16_t*>(A_b) + static_cast<size_t>(r0) * K + k0;
                for (int kk = 0; kk < valid_k; ++kk) a_r0[kk] = ap[kk];
            }
        } else {
            a_r0 = 0;
        }
        if (r1 < M) {
            if (full_k && a_aligned16) {
                a_r1 = esimd::block_load<uint16_t, 32>(
                    reinterpret_cast<const uint16_t*>(A_b) + static_cast<size_t>(r1) * K + k0);
            } else {
                a_r1 = 0;
                const uint16_t* ap = reinterpret_cast<const uint16_t*>(A_b) + static_cast<size_t>(r1) * K + k0;
                for (int kk = 0; kk < valid_k; ++kk) a_r1[kk] = ap[kk];
            }
        } else {
            a_r1 = 0;
        }

        if constexpr (IsNT) {
            const int k_sub = k0 + b_kstep_nt * kDpasK16 + b_khalf_nt * 8;
            const bool full_k8 = (k_sub + 8 <= K) && a_aligned16;
            const int valid_k8 = (k_sub + 8 <= K) ? 8 : (k_sub < K ? (K - k_sub) : 0);
            const int n_row0 = n_base + b_ntile_nt * 8;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int nr = n_row0 + r;
                if (nr < N && valid_k8 > 0) {
                    const uint16_t* bp = reinterpret_cast<const uint16_t*>(B_b) + static_cast<size_t>(nr) * K + k_sub;
                    if (full_k8) {
                        esimd_simd<uint16_t, 8> v8 = esimd::block_load<uint16_t, 8>(bp);
                        b_nt_r[r] = v8.template bit_cast_view<uint32_t>();
                    } else {
                        esimd_simd<uint16_t, 8> v8(0);
                        for (int kk = 0; kk < valid_k8; ++kk) v8[kk] = bp[kk];
                        b_nt_r[r] = v8.template bit_cast_view<uint32_t>();
                    }
                } else {
                    b_nt_r[r] = 0;
                }
            }
        } else {
            const int bk0 = k0 + 2 * b_i_nn;
            const int bk1 = bk0 + 1;
            if (full_k && full_c_nn) {
                const uint16_t* bp = reinterpret_cast<const uint16_t*>(B_b) + static_cast<size_t>(bk0) * N + c_start_nn;
                b_lo_nn = esimd::block_load<uint16_t, 32>(bp);
                b_hi_nn = esimd::block_load<uint16_t, 32>(bp + N);
            } else {
                b_lo_nn = 0;
                b_hi_nn = 0;
                if (bk0 < K && valid_c_nn > 0) {
                    const uint16_t* bp = reinterpret_cast<const uint16_t*>(B_b) + static_cast<size_t>(bk0) * N + c_start_nn;
                    if (full_c_nn) b_lo_nn = esimd::block_load<uint16_t, 32>(bp);
                    else for (int cc = 0; cc < valid_c_nn; ++cc) b_lo_nn[cc] = bp[cc];
                }
                if (bk1 < K && valid_c_nn > 0) {
                    const uint16_t* bp = reinterpret_cast<const uint16_t*>(B_b) + static_cast<size_t>(bk1) * N + c_start_nn;
                    if (full_c_nn) b_hi_nn = esimd::block_load<uint16_t, 32>(bp);
                    else for (int cc = 0; cc < valid_c_nn; ++cc) b_hi_nn[cc] = bp[cc];
                }
            }
        }
    };

    auto stage_store = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int a_base = buf * kTStageBytes;
        const int b_base = a_base + kTABufBytes;
        esimd_simd<uint16_t, 32> ak0, ak1;
        ak0.template select<16, 1>(0)  = a_r0.template select<16, 1>(0);
        ak0.template select<16, 1>(16) = a_r1.template select<16, 1>(0);
        ak1.template select<16, 1>(0)  = a_r0.template select<16, 1>(16);
        ak1.template select<16, 1>(16) = a_r1.template select<16, 1>(16);
        esimd::slm_block_store<uint16_t, 32>(a_base + tid * 64, ak0);
        esimd::slm_block_store<uint16_t, 32>(a_base + kTAStepBytes + tid * 64, ak1);

        if constexpr (IsNT) {
            transpose_8x4_u32_to_slm(
                b_base + b_slm_nt_off,
                b_nt_r[0], b_nt_r[1], b_nt_r[2], b_nt_r[3],
                b_nt_r[4], b_nt_r[5], b_nt_r[6], b_nt_r[7]);
        } else {
            esimd_simd<uint16_t, 64> b_pack;
            b_pack.template select<32, 2>(0) = b_lo_nn;
            b_pack.template select<32, 2>(1) = b_hi_nn;
            esimd_simd<uint32_t, 32> b32 = b_pack.template bit_cast_view<uint32_t>();
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                esimd::slm_block_store<uint32_t, 8>(
                    b_base + b_tile_base_nn + t * kBOpBytes,
                    b32.template select<8, 1>(t * 8).read());
            }
        }
    };

    esimd_simd<float, 64> acc0(0.0f);
    esimd_simd<float, 64> acc1(0.0f);

    auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
        const int a_base = cur * kTStageBytes;
        const int b_base = a_base + kTABufBytes;
#pragma unroll
        for (int kstep = 0; kstep < 2; ++kstep) {
            esimd_simd<bf16, 64> a_half =
                esimd::slm_block_load<bf16, 64>(a_base + kstep * kTAStepBytes + a_load_off);
            const int t0 = (kstep * kTBNtiles + tid_n * 2 + 0) * kBOpBytes;
            const int t1 = (kstep * kTBNtiles + tid_n * 2 + 1) * kBOpBytes;
            esimd_simd<bf16, 128> b0 = esimd::slm_block_load<bf16, 128>(b_base + t0);
            esimd_simd<bf16, 128> b1 = esimd::slm_block_load<bf16, 128>(b_base + t1);
            acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b0, a_half);
            acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b1, a_half);
        }
    };

    stage_load(0);
    stage_store(0);
    esimd::barrier();
    for (int kt = 0; kt < nk - 1; ++kt) {
        const int cur = kt & 1;
        stage_load(kt + 1);
        compute_stage(cur);
        stage_store(cur ^ 1);
        esimd::barrier();
    }
    compute_stage((nk - 1) & 1);

    const int row0 = m_base + tid_m * 8;
    const int col0 = n_base + tid_n * 16;
    const bool full_c16 = (col0 + 16 <= N) && b_aligned16;

    esimd_simd<float, 16> bias_vec(0.0f);
    bool has_bias = false;
    bool has_res = false;
    int act_id = 0;
    if constexpr (!IsBatched) {
        has_bias = (epi_kind == static_cast<int>(EpilogueKind::Bias) ||
                    epi_kind == static_cast<int>(EpilogueKind::BiasSiLU) ||
                    epi_kind == static_cast<int>(EpilogueKind::BiasGELU) ||
                    epi_kind == static_cast<int>(EpilogueKind::BiasReLU) ||
                    epi_kind == static_cast<int>(EpilogueKind::BiasResidualAdd));
        has_res = (epi_kind == static_cast<int>(EpilogueKind::ResidualAdd) ||
                   epi_kind == static_cast<int>(EpilogueKind::BiasResidualAdd));
        if (epi_kind == static_cast<int>(EpilogueKind::SiLU) ||
            epi_kind == static_cast<int>(EpilogueKind::BiasSiLU)) act_id = 1;
        else if (epi_kind == static_cast<int>(EpilogueKind::GELU) ||
                 epi_kind == static_cast<int>(EpilogueKind::BiasGELU)) act_id = 2;
        else if (epi_kind == static_cast<int>(EpilogueKind::ReLU) ||
                 epi_kind == static_cast<int>(EpilogueKind::BiasReLU)) act_id = 3;

        if (has_bias) {
            if (full_c16) bias_vec = esimd::convert<float>(esimd::block_load<bf16, 16>(bias + col0));
            else for (int c = 0; c < 16; ++c) if (col0 + c < N) bias_vec[c] = static_cast<float>(bias[col0 + c]);
        }
    }

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int r = row0 + m;
        if (r < M) {
            esimd_simd<float, 16> row16;
            row16.template select<8, 1>(0) = acc0.template select<8, 1>(m * 8);
            row16.template select<8, 1>(8) = acc1.template select<8, 1>(m * 8);
            row16 *= alpha;
            const size_t c_off = static_cast<size_t>(r) * N + col0;
            if constexpr (!IsBatched) {
                if (has_bias) row16 += bias_vec;
                if (act_id != 0) row16 = apply_act_vec<16>(row16, act_id);
                if (has_res) {
                    if (full_c16) row16 += esimd::convert<float>(esimd::block_load<bf16, 16>(residual + c_off));
                    else for (int c = 0; c < 16; ++c) if (col0 + c < N) row16[c] += static_cast<float>(residual[c_off + c]);
                }
            }
            esimd_simd<bf16, 16> out16 = esimd::convert<bf16>(row16);
            if (full_c16) esimd::block_store<bf16, 16>(C_b + c_off, out16);
            else for (int c = 0; c < 16; ++c) if (col0 + c < N) C_b[c_off + c] = out16[c];
        }
    }
}

// =========================================================================
// Kernel Functors (100% Active Kernel Args, GRF=256 for Fast Engines)
// =========================================================================

// --- 2D GEMM NT/NN CAB4 128x256 Functors ---
template <bool IsNT, bool StreamB, bool L1StreamB = false>
struct GemmExt128x256PureNone {
    const bf16* A; const bf16* B; bf16* C;
    int N; int K; int grid_n; int swizzle; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (IsNT)
            bf16_gemm_nt_128x256_cab4_body<false, EpiClass::PureNone, StreamB, L1StreamB>(
                it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle, alpha, 0, 0, 0, 0, 0);
        else
            bf16_gemm_nn_128x256_cab4_body<false, EpiClass::PureNone>(
                it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle, alpha, 0, 0, 0, 0, 0);
    }
};

struct GemmExt128x256Cab4L1sb {
    const bf16* A; const bf16* B; bf16* C;
    int N; int K; int grid_n; int swizzle;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_nt_128x256_cab4_body<false, EpiClass::PureNone, false, true>(
            it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle, 1.0f, 0, 0, 0, 0, 0);
    }
};

template <bool IsNT, bool StreamB, bool L1StreamB = false, int StaticActId = 1>
struct GemmExt128x256ActOnly {
    const bf16* A; const bf16* B; bf16* C;
    int N; int K; int grid_n; int swizzle; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (IsNT)
            bf16_gemm_nt_128x256_cab4_body<false, EpiClass::ActOnly, StreamB, L1StreamB, StaticActId>(
                it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle, alpha, StaticActId, 0, 0, 0, 0);
        else
            bf16_gemm_nn_128x256_cab4_body<false, EpiClass::ActOnly, StaticActId>(
                it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle, alpha, StaticActId, 0, 0, 0, 0);
    }
};

template <bool IsNT, bool StreamB, bool L1StreamB = false>
struct GemmExt128x256PureBias {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias;
    int N; int K; int grid_n; int swizzle; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (IsNT)
            bf16_gemm_nt_128x256_cab4_body<false, EpiClass::PureBias, StreamB, L1StreamB>(
                it, A, B, C, bias, nullptr, N, K, grid_n, swizzle, alpha, 0, 0, 0, 0, 0);
        else
            bf16_gemm_nn_128x256_cab4_body<false, EpiClass::PureBias>(
                it, A, B, C, bias, nullptr, N, K, grid_n, swizzle, alpha, 0, 0, 0, 0, 0);
    }
};

template <bool IsNT, bool StreamB, bool L1StreamB = false, int StaticActId = 1>
struct GemmExt128x256BiasAct {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias;
    int N; int K; int grid_n; int swizzle; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (IsNT)
            bf16_gemm_nt_128x256_cab4_body<false, EpiClass::BiasAct, StreamB, L1StreamB, StaticActId>(
                it, A, B, C, bias, nullptr, N, K, grid_n, swizzle, alpha, StaticActId, 0, 0, 0, 0);
        else
            bf16_gemm_nn_128x256_cab4_body<false, EpiClass::BiasAct, StaticActId>(
                it, A, B, C, bias, nullptr, N, K, grid_n, swizzle, alpha, StaticActId, 0, 0, 0, 0);
    }
};

template <bool IsNT, bool StreamB, bool L1StreamB = false>
struct GemmExt128x256ResOnly {
    const bf16* A; const bf16* B; bf16* C; const bf16* residual;
    int N; int K; int grid_n; int swizzle; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (IsNT)
            bf16_gemm_nt_128x256_cab4_body<false, EpiClass::ResOnly, StreamB, L1StreamB>(
                it, A, B, C, nullptr, residual, N, K, grid_n, swizzle, alpha, 0, 0, 0, 0, 0);
        else
            bf16_gemm_nn_128x256_cab4_body<false, EpiClass::ResOnly>(
                it, A, B, C, nullptr, residual, N, K, grid_n, swizzle, alpha, 0, 0, 0, 0, 0);
    }
};

template <bool IsNT, bool StreamB, bool L1StreamB = false>
struct GemmExt128x256BiasRes {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias; const bf16* residual;
    int N; int K; int grid_n; int swizzle; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (IsNT)
            bf16_gemm_nt_128x256_cab4_body<false, EpiClass::BiasRes, StreamB, L1StreamB>(
                it, A, B, C, bias, residual, N, K, grid_n, swizzle, alpha, 0, 0, 0, 0, 0);
        else
            bf16_gemm_nn_128x256_cab4_body<false, EpiClass::BiasRes>(
                it, A, B, C, bias, residual, N, K, grid_n, swizzle, alpha, 0, 0, 0, 0, 0);
    }
};

// --- 2D GEMM NT/NN 128x128 DB32K Functors (GuardM=true covers both aligned and odd M cleanly) ---
template <bool IsNT, bool GuardM>
struct GemmExt128x128PureNone {
    const bf16* A; const bf16* B; bf16* C;
    int M; int N; int K; int grid_n; int swizzle; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_db32k_body<false, IsNT, GuardM, EpiClass::PureNone>(
            it, A, B, C, nullptr, nullptr, M, N, K, grid_n, swizzle, alpha, 0, 0, 0, 0, 0);
    }
};

template <bool IsNT, bool GuardM>
struct GemmExt128x128ActOnly {
    const bf16* A; const bf16* B; bf16* C;
    int M; int N; int K; int grid_n; int swizzle; float alpha; int act_id;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_db32k_body<false, IsNT, GuardM, EpiClass::ActOnly>(
            it, A, B, C, nullptr, nullptr, M, N, K, grid_n, swizzle, alpha, act_id, 0, 0, 0, 0);
    }
};

template <bool IsNT, bool GuardM>
struct GemmExt128x128PureBias {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias;
    int M; int N; int K; int grid_n; int swizzle; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_db32k_body<false, IsNT, GuardM, EpiClass::PureBias>(
            it, A, B, C, bias, nullptr, M, N, K, grid_n, swizzle, alpha, 0, 0, 0, 0, 0);
    }
};

template <bool IsNT, bool GuardM>
struct GemmExt128x128BiasAct {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias;
    int M; int N; int K; int grid_n; int swizzle; float alpha; int act_id;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_db32k_body<false, IsNT, GuardM, EpiClass::BiasAct>(
            it, A, B, C, bias, nullptr, M, N, K, grid_n, swizzle, alpha, act_id, 0, 0, 0, 0);
    }
};

template <bool IsNT, bool GuardM>
struct GemmExt128x128ResOnly {
    const bf16* A; const bf16* B; bf16* C; const bf16* residual;
    int M; int N; int K; int grid_n; int swizzle; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_db32k_body<false, IsNT, GuardM, EpiClass::ResOnly>(
            it, A, B, C, nullptr, residual, M, N, K, grid_n, swizzle, alpha, 0, 0, 0, 0, 0);
    }
};

template <bool IsNT, bool GuardM>
struct GemmExt128x128BiasRes {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias; const bf16* residual;
    int M; int N; int K; int grid_n; int swizzle; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_db32k_body<false, IsNT, GuardM, EpiClass::BiasRes>(
            it, A, B, C, bias, residual, M, N, K, grid_n, swizzle, alpha, 0, 0, 0, 0, 0);
    }
};

// Note: for GuardM=false, M would be unused! So keep GuardM=false functors WITHOUT M member!
template <bool IsNT>
struct GemmExt128x128NoGuardPureNone {
    const bf16* A; const bf16* B; bf16* C;
    int N; int K; int grid_n; int swizzle; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_db32k_body<false, IsNT, false, EpiClass::PureNone>(
            it, A, B, C, nullptr, nullptr, 0, N, K, grid_n, swizzle, alpha, 0, 0, 0, 0, 0);
    }
};

template <bool IsNT>
struct GemmExt128x128NoGuardActOnly {
    const bf16* A; const bf16* B; bf16* C;
    int N; int K; int grid_n; int swizzle; float alpha; int act_id;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_db32k_body<false, IsNT, false, EpiClass::ActOnly>(
            it, A, B, C, nullptr, nullptr, 0, N, K, grid_n, swizzle, alpha, act_id, 0, 0, 0, 0);
    }
};

template <bool IsNT>
struct GemmExt128x128NoGuardPureBias {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias;
    int N; int K; int grid_n; int swizzle; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_db32k_body<false, IsNT, false, EpiClass::PureBias>(
            it, A, B, C, bias, nullptr, 0, N, K, grid_n, swizzle, alpha, 0, 0, 0, 0, 0);
    }
};

template <bool IsNT>
struct GemmExt128x128NoGuardBiasAct {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias;
    int N; int K; int grid_n; int swizzle; float alpha; int act_id;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_db32k_body<false, IsNT, false, EpiClass::BiasAct>(
            it, A, B, C, bias, nullptr, 0, N, K, grid_n, swizzle, alpha, act_id, 0, 0, 0, 0);
    }
};

template <bool IsNT>
struct GemmExt128x128NoGuardResOnly {
    const bf16* A; const bf16* B; bf16* C; const bf16* residual;
    int N; int K; int grid_n; int swizzle; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_db32k_body<false, IsNT, false, EpiClass::ResOnly>(
            it, A, B, C, nullptr, residual, 0, N, K, grid_n, swizzle, alpha, 0, 0, 0, 0, 0);
    }
};

template <bool IsNT>
struct GemmExt128x128NoGuardBiasRes {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias; const bf16* residual;
    int N; int K; int grid_n; int swizzle; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_db32k_body<false, IsNT, false, EpiClass::BiasRes>(
            it, A, B, C, bias, residual, 0, N, K, grid_n, swizzle, alpha, 0, 0, 0, 0, 0);
    }
};

// --- 2D GEMM NT/NN 64x64 BK64 Functors ---
template <bool IsNT, bool StreamB = false>
struct GemmExt64x64NoGuardPureNone {
    const bf16* A; const bf16* B; bf16* C;
    int N; int K; int grid_n; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_64x64_bk64_body<false, IsNT, false, EpiClass::PureNone, StreamB>(
            it, A, B, C, nullptr, nullptr, 0, N, K, grid_n, alpha, 0, 0, 0, 0, 0);
    }
};

template <bool IsNT>
struct GemmExt64x64PureNone {
    const bf16* A; const bf16* B; bf16* C;
    int M; int N; int K; int grid_n; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_64x64_bk64_body<false, IsNT, true, EpiClass::PureNone>(
            it, A, B, C, nullptr, nullptr, M, N, K, grid_n, alpha, 0, 0, 0, 0, 0);
    }
};

template <bool IsNT>
struct GemmExt64x64ActOnly {
    const bf16* A; const bf16* B; bf16* C;
    int M; int N; int K; int grid_n; float alpha; int act_id;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_64x64_bk64_body<false, IsNT, true, EpiClass::ActOnly>(
            it, A, B, C, nullptr, nullptr, M, N, K, grid_n, alpha, act_id, 0, 0, 0, 0);
    }
};

template <bool IsNT>
struct GemmExt64x64PureBias {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias;
    int M; int N; int K; int grid_n; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_64x64_bk64_body<false, IsNT, true, EpiClass::PureBias>(
            it, A, B, C, bias, nullptr, M, N, K, grid_n, alpha, 0, 0, 0, 0, 0);
    }
};

template <bool IsNT>
struct GemmExt64x64BiasAct {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias;
    int M; int N; int K; int grid_n; float alpha; int act_id;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_64x64_bk64_body<false, IsNT, true, EpiClass::BiasAct>(
            it, A, B, C, bias, nullptr, M, N, K, grid_n, alpha, act_id, 0, 0, 0, 0);
    }
};

template <bool IsNT>
struct GemmExt64x64ResOnly {
    const bf16* A; const bf16* B; bf16* C; const bf16* residual;
    int M; int N; int K; int grid_n; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_64x64_bk64_body<false, IsNT, true, EpiClass::ResOnly>(
            it, A, B, C, nullptr, residual, M, N, K, grid_n, alpha, 0, 0, 0, 0, 0);
    }
};

template <bool IsNT>
struct GemmExt64x64BiasRes {
    const bf16* A; const bf16* B; bf16* C; const bf16* bias; const bf16* residual;
    int M; int N; int K; int grid_n; float alpha;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_64x64_bk64_body<false, IsNT, true, EpiClass::BiasRes>(
            it, A, B, C, bias, residual, M, N, K, grid_n, alpha, 0, 0, 0, 0, 0);
    }
};

// --- 2D GEMM NT/NN Tail Functor ---
template <bool IsNT>
struct GemmExtTailKernel {
    const bf16* A; const bf16* B; bf16* C;
    const bf16* bias; const bf16* residual;
    int M; int N; int K; float alpha; int epi_kind;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_ext_tail_body<false, IsNT>(
            it, A, B, C, bias, residual, M, N, K, alpha, epi_kind, 0, 0, 0, 0);
    }
};

// --- 2D GEMM NT Narrow-N Streaming Functor (1 <= N <= 4, K % 128 == 0) ---
// Replaces under-occupied 64x64 Tail (e.g. 8 WGs for M=512, N=4, K=8192 -> 257 us)
// with a 2-row x 16-KSplit (256 WGs) Domain-I 256B-streaming kernel (~22 us, >10x faster).
struct GemmExtNarrowN4NtKernel {
    static constexpr int kRowsPerWg = 2;
    static constexpr int kKSplit = 16;
    static constexpr int kWg = kRowsPerWg * kKSplit; // 32
    static constexpr int kSlmBytes = kRowsPerWg * 4 * kKSplit * 4; // 512 B

    const bf16* A; const bf16* B; bf16* C;
    const bf16* bias; const bf16* residual;
    int M; int N; int K; float alpha; int epi_kind;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int lid = static_cast<int>(it.get_local_linear_id());
        const int local_row = lid >> 4; // 0..1
        const int k_tid = lid & 15;     // 0..15
        const int row = static_cast<int>(it.get_group(0)) * kRowsPerWg + local_row;
        const bool valid_row = (row < M);

        const int total_blks = K >> 7; // 128 bf16 = 256 B per block
        const int b_per_t = (total_blks + kKSplit - 1) / kKSplit;
        const int b_start = k_tid * b_per_t;
        const int b_end = std::min(total_blks, b_start + b_per_t);

        constexpr esimd::properties props_a16{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_b16{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<float, 32> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);

        if (valid_row && b_start < b_end) {
            const bf16* a_row = A + static_cast<size_t>(row) * K;
            const bf16* b_row0 = B;
            const bf16* b_row1 = (N > 1) ? (B + static_cast<size_t>(K)) : B;
            const bf16* b_row2 = (N > 2) ? (B + static_cast<size_t>(2) * K) : B;
            const bf16* b_row3 = (N > 3) ? (B + static_cast<size_t>(3) * K) : B;

            auto load_128 = [](const bf16* p, auto props) SYCL_ESIMD_FUNCTION -> esimd_simd<bf16, 128> {
                auto u = esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(p), props);
                return u.template bit_cast_view<bf16>().read();
            };

            auto dot128 = [](esimd_simd<float, 32>& acc,
                             const esimd_simd<float, 32>& af0, const esimd_simd<float, 32>& af1,
                             const esimd_simd<float, 32>& af2, const esimd_simd<float, 32>& af3,
                             esimd_simd<bf16, 128>& bv) SYCL_ESIMD_FUNCTION {
                acc += af0 * esimd::convert<float>(bv.template select<32, 1>(0).read());
                acc += af1 * esimd::convert<float>(bv.template select<32, 1>(32).read());
                acc += af2 * esimd::convert<float>(bv.template select<32, 1>(64).read());
                acc += af3 * esimd::convert<float>(bv.template select<32, 1>(96).read());
            };

            for (int b = b_start; b < b_end; ++b) {
                const int k_off = b << 7;
                esimd_simd<bf16, 128> av = load_128(a_row + k_off, props_a16);
                const esimd_simd<float, 32> af0 = esimd::convert<float>(av.template select<32, 1>(0).read());
                const esimd_simd<float, 32> af1 = esimd::convert<float>(av.template select<32, 1>(32).read());
                const esimd_simd<float, 32> af2 = esimd::convert<float>(av.template select<32, 1>(64).read());
                const esimd_simd<float, 32> af3 = esimd::convert<float>(av.template select<32, 1>(96).read());
                {
                    esimd_simd<bf16, 128> bv = load_128(b_row0 + k_off, props_b16);
                    dot128(acc0, af0, af1, af2, af3, bv);
                }
                if (N > 1) {
                    esimd_simd<bf16, 128> bv = load_128(b_row1 + k_off, props_b16);
                    dot128(acc1, af0, af1, af2, af3, bv);
                }
                if (N > 2) {
                    esimd_simd<bf16, 128> bv = load_128(b_row2 + k_off, props_b16);
                    dot128(acc2, af0, af1, af2, af3, bv);
                }
                if (N > 3) {
                    esimd_simd<bf16, 128> bv = load_128(b_row3 + k_off, props_b16);
                    dot128(acc3, af0, af1, af2, af3, bv);
                }
            }
        }

        auto reduce32 = [](esimd_simd<float, 32>& v) SYCL_ESIMD_FUNCTION -> float {
            esimd_simd<float, 16> s16 = v.template select<16, 1>(0).read() + v.template select<16, 1>(16).read();
            esimd_simd<float, 8> s8 = s16.template select<8, 1>(0).read() + s16.template select<8, 1>(8).read();
            esimd_simd<float, 4> s4 = s8.template select<4, 1>(0).read() + s8.template select<4, 1>(4).read();
            return (float(s4[0]) + float(s4[1])) + (float(s4[2]) + float(s4[3]));
        };

        const uint32_t slm_row_base = static_cast<uint32_t>(local_row * 64 * 4);
        esimd::slm_scalar_store<float>(slm_row_base + static_cast<uint32_t>((0 * kKSplit + k_tid) * 4), reduce32(acc0));
        if (N > 1) esimd::slm_scalar_store<float>(slm_row_base + static_cast<uint32_t>((1 * kKSplit + k_tid) * 4), reduce32(acc1));
        if (N > 2) esimd::slm_scalar_store<float>(slm_row_base + static_cast<uint32_t>((2 * kKSplit + k_tid) * 4), reduce32(acc2));
        if (N > 3) esimd::slm_scalar_store<float>(slm_row_base + static_cast<uint32_t>((3 * kKSplit + k_tid) * 4), reduce32(acc3));
        esimd::barrier();

        if (valid_row && k_tid < N) {
            esimd_simd<float, 16> p16 = esimd::slm_block_load<float, 16>(
                slm_row_base + static_cast<uint32_t>(k_tid * kKSplit * 4));
            esimd_simd<float, 8> p8 = p16.template select<8, 1>(0).read() + p16.template select<8, 1>(8).read();
            esimd_simd<float, 4> p4 = p8.template select<4, 1>(0).read() + p8.template select<4, 1>(4).read();
            float val = ((float(p4[0]) + float(p4[1])) + (float(p4[2]) + float(p4[3]))) * alpha;

            const auto ek = static_cast<EpilogueKind>(epi_kind);
            if (ek == EpilogueKind::Bias || ek == EpilogueKind::BiasSiLU ||
                ek == EpilogueKind::BiasGELU || ek == EpilogueKind::BiasReLU ||
                ek == EpilogueKind::BiasResidualAdd) {
                val += static_cast<float>(bias[k_tid]);
            }
            if (ek == EpilogueKind::SiLU || ek == EpilogueKind::BiasSiLU) {
                val = val / (1.0f + esimd::exp(-val));
            } else if (ek == EpilogueKind::GELU || ek == EpilogueKind::BiasGELU) {
                constexpr float kNeg2Sqrt2OverPi = -1.5957691216057308f;
                float nz = kNeg2Sqrt2OverPi * (val + 0.044715f * val * val * val);
                if (nz < -20.0f) nz = -20.0f;
                if (nz > 20.0f) nz = 20.0f;
                val = val / (1.0f + esimd::exp(nz));
            } else if (ek == EpilogueKind::ReLU || ek == EpilogueKind::BiasReLU) {
                if (val < 0.0f) val = 0.0f;
            }
            const size_t c_idx = static_cast<size_t>(row) * N + k_tid;
            if (ek == EpilogueKind::ResidualAdd || ek == EpilogueKind::BiasResidualAdd) {
                val += static_cast<float>(residual[c_idx]);
            }
            C[c_idx] = bf16(val);
        }
    }
};

// --- Batched GEMM (BMM) Functors (NT & NN x 128x256 CAB4 / 128x128 DB32K / 64x64 BK64 / Tail) ---
template <bool IsNT, bool StreamB = false>
struct BmmBf16Cab4_128x256 {
    const bf16* A; const bf16* B; bf16* C;
    int N; int K; int grid_n; int swizzle; float alpha;
    int tiles_mn; int64_t stride_a; int64_t stride_b; int64_t stride_c;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (IsNT)
            bf16_gemm_nt_128x256_cab4_body<true, EpiClass::PureNone, StreamB, false>(
                it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle, alpha, 0,
                tiles_mn, stride_a, stride_b, stride_c);
        else
            bf16_gemm_nn_128x256_cab4_body<true, EpiClass::PureNone>(
                it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle, alpha, 0,
                tiles_mn, stride_a, stride_b, stride_c);
    }
};

template <bool IsNT>
struct BmmBf16Db32k_128x128 {
    const bf16* A; const bf16* B; bf16* C;
    int N; int K; int grid_n; int swizzle; float alpha;
    int tiles_mn; int64_t stride_a; int64_t stride_b; int64_t stride_c;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_128x128_db32k_body<true, IsNT, false, EpiClass::PureNone>(
            it, A, B, C, nullptr, nullptr, 0, N, K, grid_n, swizzle, alpha, 0,
            tiles_mn, stride_a, stride_b, stride_c);
    }
};

template <bool IsNT>
struct BmmBf16Bk64_64x64 {
    const bf16* A; const bf16* B; bf16* C;
    int N; int K; int grid_n; float alpha;
    int tiles_mn; int64_t stride_a; int64_t stride_b; int64_t stride_c;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_64x64_bk64_body<true, IsNT, false, EpiClass::PureNone>(
            it, A, B, C, nullptr, nullptr, 0, N, K, grid_n, alpha, 0,
            tiles_mn, stride_a, stride_b, stride_c);
    }
};

template <bool IsNT>
struct BmmBf16TailKernel {
    const bf16* A; const bf16* B; bf16* C;
    int M; int N; int K; float alpha;
    int tiles_mn; int64_t stride_a; int64_t stride_b; int64_t stride_c;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_ext_tail_body<true, IsNT>(
            it, A, B, C, nullptr, nullptr, M, N, K, alpha, 0,
            tiles_mn, stride_a, stride_b, stride_c);
    }
};

// =========================================================================
// Validation & Dispatch Helpers
// =========================================================================

void validate_gemm_ext_args(const TensorView& A, const TensorView& B, const TensorView& C,
                            EpilogueKind epi, const TensorView* bias, const TensorView* residual,
                            bool is_nt, const char* op_name) {
    if (!A.valid() || !B.valid() || !C.valid()) {
        throw AurexException(std::string(op_name) + ": invalid tensor view");
    }
    if (A.ndim != 2 || B.ndim != 2 || C.ndim != 2) {
        throw AurexException(std::string(op_name) + ": A, B, C must be 2D");
    }
    if (A.dtype != DType::BF16 || B.dtype != DType::BF16 || C.dtype != DType::BF16) {
        throw AurexException(std::string(op_name) + ": A, B, C must be BF16");
    }
    if (is_nt) {
        if (B.layout != BLayout::RowMajor && B.layout != BLayout::ColMajorNT) {
            throw AurexException(std::string(op_name) + ": unsupported B layout (Btile192 not supported)");
        }
    } else {
        if (B.layout != BLayout::RowMajor) {
            throw AurexException(std::string(op_name) + ": non-transposed path requires RowMajor B");
        }
    }
    switch (epi) {
        case EpilogueKind::None:
        case EpilogueKind::Bias:
        case EpilogueKind::SiLU:
        case EpilogueKind::BiasSiLU:
        case EpilogueKind::ResidualAdd:
        case EpilogueKind::BiasResidualAdd:
        case EpilogueKind::GELU:
        case EpilogueKind::BiasGELU:
        case EpilogueKind::ReLU:
        case EpilogueKind::BiasReLU:
            break;
        default:
            throw AurexException(std::string(op_name) + ": unsupported epilogue");
    }
    const int64_t M = A.shape[0];
    const int64_t K = A.shape[1];
    const int64_t N = is_nt ? B.shape[0] : B.shape[1];
    const int64_t BK = is_nt ? B.shape[1] : B.shape[0];
    if (M <= 0 || K <= 0 || N <= 0 || K != BK || C.shape[0] != M || C.shape[1] != N) {
        throw AurexException(std::string(op_name) + ": shape mismatch");
    }
    if (epilogue_needs_bias(epi)) {
        if (!bias || !bias->valid() || bias->dtype != DType::BF16 || bias->numel() != N) {
            throw AurexException(std::string(op_name) + ": invalid BF16 bias tensor");
        }
    }
    if (epilogue_needs_residual(epi)) {
        if (!residual || !residual->valid() || residual->dtype != DType::BF16 ||
            residual->ndim != 2 || residual->shape[0] != M || residual->shape[1] != N) {
            throw AurexException(std::string(op_name) + ": invalid BF16 residual tensor");
        }
    }
}

struct BmmDims {
    int64_t batch = 1;
    int64_t M = 0;
    int64_t N = 0;
    int64_t K = 0;
    int64_t stride_a = 0;
    int64_t stride_b = 0;
    int64_t stride_c = 0;
    bool is_nt = false;
};

BmmDims validate_and_parse_bmm(const TensorView& A, const TensorView& B, const TensorView& C,
                               bool trans_b, bool broadcast_b) {
    if (!A.valid() || !B.valid() || !C.valid()) {
        throw AurexException("bmm_bf16: invalid tensor view");
    }
    if (A.dtype != DType::BF16 || B.dtype != DType::BF16 || C.dtype != DType::BF16) {
        throw AurexException("bmm_bf16: A, B, C must be BF16");
    }
    if ((A.ndim != 3 && A.ndim != 4) || C.ndim != A.ndim) {
        throw AurexException("bmm_bf16: A and C must both be 3D or 4D");
    }

    BmmDims d;
    d.is_nt = trans_b || (B.layout == BLayout::ColMajorNT);

    if (A.ndim == 3) {
        d.batch = A.shape[0];
        d.M = A.shape[1];
        d.K = A.shape[2];
        if (C.shape[0] != d.batch || C.shape[1] != d.M) {
            throw AurexException("bmm_bf16: 3D C batch/M mismatch");
        }
        d.N = C.shape[2];
    } else {
        if (C.shape[0] != A.shape[0] || C.shape[1] != A.shape[1] || C.shape[2] != A.shape[2]) {
            throw AurexException("bmm_bf16: 4D C batch/M mismatch");
        }
        d.batch = A.shape[0] * A.shape[1];
        d.M = A.shape[2];
        d.K = A.shape[3];
        d.N = C.shape[3];
    }

    int64_t b_batch = 1;
    int64_t b_d0 = 0, b_d1 = 0;
    if (B.ndim == 2) {
        if (!broadcast_b && d.batch != 1) {
            throw AurexException("bmm_bf16: 2D B requires broadcast_b=true (or batch==1)");
        }
        b_batch = 1;
        b_d0 = B.shape[0];
        b_d1 = B.shape[1];
    } else if (B.ndim == 3) {
        b_batch = B.shape[0];
        b_d0 = B.shape[1];
        b_d1 = B.shape[2];
    } else if (B.ndim == 4) {
        b_batch = B.shape[0] * B.shape[1];
        b_d0 = B.shape[2];
        b_d1 = B.shape[3];
    } else {
        throw AurexException("bmm_bf16: unsupported B ndim");
    }

    if (b_batch != d.batch) {
        if (!(broadcast_b && b_batch == 1)) {
            throw AurexException("bmm_bf16: B batch mismatch (set broadcast_b=true for batch=1 broadcast)");
        }
    }

    if (d.is_nt) {
        if (b_d0 != d.N || b_d1 != d.K) {
            throw AurexException("bmm_bf16 (NT): B shape must be [..., N, K]");
        }
    } else {
        if (b_d0 != d.K || b_d1 != d.N) {
            throw AurexException("bmm_bf16 (NN): B shape must be [..., K, N]");
        }
    }

    d.stride_a = d.M * d.K;
    d.stride_b = (b_batch == 1 && (broadcast_b || d.batch == 1)) ? 0 : (d.K * d.N);
    d.stride_c = d.M * d.N;
    return d;
}

// Engine selector for 2D GEMM Ext (NT & NN):
//   0 = 128x256 CAB4 (48KB GRF256, cached B)
//   1 = 128x256 CAB4 StreamB (48KB GRF256, LM-Head M==128, N>=8192, NT only)
//   2 = 128x128 DB32K unguarded (32KB GRF256)
//   3 = 128x128 DB32K M-guarded (32KB GRF256, odd M > 64)
//   4 =  64x64  BK64 DB32K M-guarded (32KB GRF256, narrow M <= 64 or small-grid)
//   5 =  64x64  Tail (16KB, arbitrary odd M/N/K)
//   6 = Narrow-N streaming (NT, 1 <= N <= 4, K % 128 == 0)
inline int select_gemm_ext_mode(int64_t M, int64_t N, int64_t K, bool is_nt) noexcept {
    if (is_nt && N >= 1 && N <= 4 && K >= 128 && (K % 128 == 0)) return 6;
    if (M <= 64 && (N % 64 == 0) && (K % 64 == 0)) return 4;
    if (is_nt && (M == 128) && (N >= 8192) && (N % 256 == 0) && (K % 64 == 0)) return 1;
    // Narrow-M 128x<4096: 128x128 (1x B reads) beats 128x256 (10 WGs) & 64x64 (2x B reads).
    if ((M == 128) && (N < 4096) && (N % 128 == 0) && (K % 32 == 0)) return 2;
    if ((M > 64 && M <= 192) && (M % 128 != 0) && (N % 64 == 0) && (K % 64 == 0) && (((M + 127) / 128) * (N / 128) < 32)) return 4;
    // Avoid severe under-occupancy (< 16 WGs on 128x128, e.g. M=512, N=256 -> 4/8 WGs) when 64x64 fills the GPU.
    if ((M >= 128) && (M % 64 == 0) && (N % 64 == 0) && (K % 64 == 0) &&
        ((M / 128) * (N / 128) < 16) && ((M / 64) * (N / 64) >= 32)) return 4;
    if ((M >= 128) && (M % 128 == 0) && (N % 256 == 0) && (K % 64 == 0) &&
        ((M / 128) * (N / 256) >= 32)) return 0;
    if ((M % 128 == 0) && (N % 128 == 0) && (K % 32 == 0)) return 2;
    if ((M > 64) && (N % 128 == 0) && (K % 32 == 0)) return 3;
    return 5;
}

// Engine selector for BMM BF16:
//   0 = 128x256 CAB4 (M%128==0, N%256==0, K%64==0)
//   1 = 128x128 DB32K (M%128==0, N%128==0, K%32==0)
//   2 =  64x64  BK64 DB32K (M%64==0, N%64==0, K%64==0)
//   3 =  64x64  Tail (arbitrary M, N, K)
inline int select_bmm_mode(int64_t batch, int64_t M, int64_t N, int64_t K) noexcept {
    if ((M % 128 == 0) && (N % 256 == 0) && (K % 64 == 0)) {
        const int64_t wgs = batch * (M / 128) * (N / 256);
        if (wgs >= 32) return 0;
    }
    if ((M % 128 == 0) && (N % 128 == 0) && (K % 32 == 0)) {
        const int64_t wgs = batch * (M / 128) * (N / 128);
        if (wgs >= 32 || (K % 64 != 0)) return 1;
    }
    if ((M % 64 == 0) && (N % 64 == 0) && (K % 64 == 0)) return 2;
    return 3;
}

template <typename... Args>
inline void set_ze_args(ze_kernel_handle_t zk, const char* tag, const Args&... args) {
    uint32_t idx = 0;
    ((ze_check(zeKernelSetArgumentValue(zk, idx++, sizeof(args), &args), tag)), ...);
}

inline void launch_ze_1d(ze_command_list_handle_t cmd_list, ze_kernel_handle_t zk,
                         uint32_t wgs, uint32_t wg_size, const char* tag) {
    ze_check(zeKernelSetGroupSize(zk, wg_size, 1, 1), tag);
    ze_group_count_t gc{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &gc, nullptr, 0, nullptr), tag);
}

// --- 2D GEMM Ext Eager Launcher ---
template <bool IsNT>
void launch_gemm_ext_eager(Context& ctx, const TensorView& A, const TensorView& B,
                           const TensorView& C, EpilogueKind epi,
                           const TensorView* bias, const TensorView* residual, float alpha) {
    constexpr int kWG_ = 32;
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(IsNT ? B.shape[0] : B.shape[1]);
    const int mode = select_gemm_ext_mode(M, N, K, IsNT);
    int act_id = 0;
    const EpiClass ec = classify_epilogue(epi, act_id);
    const bf16* a_ptr = A.ptr<bf16>();
    const bf16* b_ptr = B.ptr<bf16>();
    bf16* c_ptr = C.ptr<bf16>();
    const bf16* bi_ptr = bias ? bias->ptr<bf16>() : nullptr;
    const bf16* rs_ptr = residual ? residual->ptr<bf16>() : nullptr;

    if (mode == 0 || mode == 1) {
        const int grid_m = M / 128;
        const int grid_n = N / 256;
        const int swz = choose_swizzle_ext_128x256(grid_m, grid_n, K);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kWG_), sycl::range<1>(kWG_));
        auto dispatch_cab4 = [&](auto stream_tag, auto l1st_tag) {
            constexpr bool kSB = decltype(stream_tag)::value;
            constexpr bool kL1 = decltype(l1st_tag)::value;
            switch (ec) {
                case EpiClass::PureNone:
                    ctx.sycl_queue().parallel_for(ndr, GemmExt128x256PureNone<IsNT, kSB, kL1>{a_ptr, b_ptr, c_ptr, N, K, grid_n, swz, alpha}); break;
                case EpiClass::ActOnly:
                    if (act_id == 1)
                        ctx.sycl_queue().parallel_for(ndr, GemmExt128x256ActOnly<IsNT, kSB, kL1, 1>{a_ptr, b_ptr, c_ptr, N, K, grid_n, swz, alpha});
                    else if (act_id == 2)
                        ctx.sycl_queue().parallel_for(ndr, GemmExt128x256ActOnly<IsNT, kSB, kL1, 2>{a_ptr, b_ptr, c_ptr, N, K, grid_n, swz, alpha});
                    else
                        ctx.sycl_queue().parallel_for(ndr, GemmExt128x256ActOnly<IsNT, kSB, kL1, 3>{a_ptr, b_ptr, c_ptr, N, K, grid_n, swz, alpha});
                    break;
                case EpiClass::PureBias:
                    ctx.sycl_queue().parallel_for(ndr, GemmExt128x256PureBias<IsNT, kSB, kL1>{a_ptr, b_ptr, c_ptr, bi_ptr, N, K, grid_n, swz, alpha}); break;
                case EpiClass::BiasAct:
                    if (act_id == 1)
                        ctx.sycl_queue().parallel_for(ndr, GemmExt128x256BiasAct<IsNT, kSB, kL1, 1>{a_ptr, b_ptr, c_ptr, bi_ptr, N, K, grid_n, swz, alpha});
                    else if (act_id == 2)
                        ctx.sycl_queue().parallel_for(ndr, GemmExt128x256BiasAct<IsNT, kSB, kL1, 2>{a_ptr, b_ptr, c_ptr, bi_ptr, N, K, grid_n, swz, alpha});
                    else
                        ctx.sycl_queue().parallel_for(ndr, GemmExt128x256BiasAct<IsNT, kSB, kL1, 3>{a_ptr, b_ptr, c_ptr, bi_ptr, N, K, grid_n, swz, alpha});
                    break;
                case EpiClass::ResOnly:
                    ctx.sycl_queue().parallel_for(ndr, GemmExt128x256ResOnly<IsNT, kSB, kL1>{a_ptr, b_ptr, c_ptr, rs_ptr, N, K, grid_n, swz, alpha}); break;
                case EpiClass::BiasRes:
                    ctx.sycl_queue().parallel_for(ndr, GemmExt128x256BiasRes<IsNT, kSB, kL1>{a_ptr, b_ptr, c_ptr, bi_ptr, rs_ptr, N, K, grid_n, swz, alpha}); break;
            }
        };
        if (mode == 1) {
            dispatch_cab4(std::true_type{}, std::false_type{});
        } else if constexpr (IsNT) {
            if (ec == EpiClass::PureNone && alpha == 1.0f && static_cast<int64_t>(M) * N >= 1024LL * 4096LL) {
                ctx.sycl_queue().parallel_for(ndr, GemmExt128x256Cab4L1sb{a_ptr, b_ptr, c_ptr, N, K, grid_n, swz});
            } else {
                dispatch_cab4(std::false_type{}, std::false_type{});
            }
        } else {
            dispatch_cab4(std::false_type{}, std::false_type{});
        }
        return;
    }
    if (mode == 2) {
        const int grid_m = M / 128;
        const int grid_n = N / 128;
        const int swz = choose_swizzle_ext_128x128(grid_m, grid_n);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kWG_), sycl::range<1>(kWG_));
        switch (ec) {
            case EpiClass::PureNone:
                ctx.sycl_queue().parallel_for(ndr, GemmExt128x128NoGuardPureNone<IsNT>{a_ptr, b_ptr, c_ptr, N, K, grid_n, swz, alpha}); break;
            case EpiClass::ActOnly:
                ctx.sycl_queue().parallel_for(ndr, GemmExt128x128NoGuardActOnly<IsNT>{a_ptr, b_ptr, c_ptr, N, K, grid_n, swz, alpha, act_id}); break;
            case EpiClass::PureBias:
                ctx.sycl_queue().parallel_for(ndr, GemmExt128x128NoGuardPureBias<IsNT>{a_ptr, b_ptr, c_ptr, bi_ptr, N, K, grid_n, swz, alpha}); break;
            case EpiClass::BiasAct:
                ctx.sycl_queue().parallel_for(ndr, GemmExt128x128NoGuardBiasAct<IsNT>{a_ptr, b_ptr, c_ptr, bi_ptr, N, K, grid_n, swz, alpha, act_id}); break;
            case EpiClass::ResOnly:
                ctx.sycl_queue().parallel_for(ndr, GemmExt128x128NoGuardResOnly<IsNT>{a_ptr, b_ptr, c_ptr, rs_ptr, N, K, grid_n, swz, alpha}); break;
            case EpiClass::BiasRes:
                ctx.sycl_queue().parallel_for(ndr, GemmExt128x128NoGuardBiasRes<IsNT>{a_ptr, b_ptr, c_ptr, bi_ptr, rs_ptr, N, K, grid_n, swz, alpha}); break;
        }
        return;
    }
    if (mode == 3) {
        const int grid_m = (M + 127) / 128;
        const int grid_n = N / 128;
        const int swz = choose_swizzle_ext_128x128(grid_m, grid_n);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kWG_), sycl::range<1>(kWG_));
        switch (ec) {
            case EpiClass::PureNone:
                ctx.sycl_queue().parallel_for(ndr, GemmExt128x128PureNone<IsNT, true>{a_ptr, b_ptr, c_ptr, M, N, K, grid_n, swz, alpha}); break;
            case EpiClass::ActOnly:
                ctx.sycl_queue().parallel_for(ndr, GemmExt128x128ActOnly<IsNT, true>{a_ptr, b_ptr, c_ptr, M, N, K, grid_n, swz, alpha, act_id}); break;
            case EpiClass::PureBias:
                ctx.sycl_queue().parallel_for(ndr, GemmExt128x128PureBias<IsNT, true>{a_ptr, b_ptr, c_ptr, bi_ptr, M, N, K, grid_n, swz, alpha}); break;
            case EpiClass::BiasAct:
                ctx.sycl_queue().parallel_for(ndr, GemmExt128x128BiasAct<IsNT, true>{a_ptr, b_ptr, c_ptr, bi_ptr, M, N, K, grid_n, swz, alpha, act_id}); break;
            case EpiClass::ResOnly:
                ctx.sycl_queue().parallel_for(ndr, GemmExt128x128ResOnly<IsNT, true>{a_ptr, b_ptr, c_ptr, rs_ptr, M, N, K, grid_n, swz, alpha}); break;
            case EpiClass::BiasRes:
                ctx.sycl_queue().parallel_for(ndr, GemmExt128x128BiasRes<IsNT, true>{a_ptr, b_ptr, c_ptr, bi_ptr, rs_ptr, M, N, K, grid_n, swz, alpha}); break;
        }
        return;
    }
    if (mode == 4) {
        const int grid_m = (M + 63) / 64;
        const int grid_n = N / 64;
        auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kWG_), sycl::range<1>(kWG_));
        switch (ec) {
            case EpiClass::PureNone:
                if (M % 64 == 0) {
                    if (IsNT && static_cast<int64_t>(N) * K >= 8LL * 1024 * 1024) {
                        ctx.sycl_queue().parallel_for(ndr, GemmExt64x64NoGuardPureNone<IsNT, true>{a_ptr, b_ptr, c_ptr, N, K, grid_n, alpha});
                    } else {
                        ctx.sycl_queue().parallel_for(ndr, GemmExt64x64NoGuardPureNone<IsNT, false>{a_ptr, b_ptr, c_ptr, N, K, grid_n, alpha});
                    }
                } else {
                    ctx.sycl_queue().parallel_for(ndr, GemmExt64x64PureNone<IsNT>{a_ptr, b_ptr, c_ptr, M, N, K, grid_n, alpha});
                }
                break;
            case EpiClass::ActOnly:
                ctx.sycl_queue().parallel_for(ndr, GemmExt64x64ActOnly<IsNT>{a_ptr, b_ptr, c_ptr, M, N, K, grid_n, alpha, act_id}); break;
            case EpiClass::PureBias:
                ctx.sycl_queue().parallel_for(ndr, GemmExt64x64PureBias<IsNT>{a_ptr, b_ptr, c_ptr, bi_ptr, M, N, K, grid_n, alpha}); break;
            case EpiClass::BiasAct:
                ctx.sycl_queue().parallel_for(ndr, GemmExt64x64BiasAct<IsNT>{a_ptr, b_ptr, c_ptr, bi_ptr, M, N, K, grid_n, alpha, act_id}); break;
            case EpiClass::ResOnly:
                ctx.sycl_queue().parallel_for(ndr, GemmExt64x64ResOnly<IsNT>{a_ptr, b_ptr, c_ptr, rs_ptr, M, N, K, grid_n, alpha}); break;
            case EpiClass::BiasRes:
                ctx.sycl_queue().parallel_for(ndr, GemmExt64x64BiasRes<IsNT>{a_ptr, b_ptr, c_ptr, bi_ptr, rs_ptr, M, N, K, grid_n, alpha}); break;
        }
        return;
    }
    if constexpr (IsNT) {
        if (mode == 6 &&
            ((reinterpret_cast<uintptr_t>(a_ptr) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(b_ptr) & 15u) == 0)) {
            const size_t wgs = static_cast<size_t>((M + GemmExtNarrowN4NtKernel::kRowsPerWg - 1) /
                                                   GemmExtNarrowN4NtKernel::kRowsPerWg);
            auto ndr = sycl::nd_range<1>(
                sycl::range<1>(wgs * GemmExtNarrowN4NtKernel::kWg),
                sycl::range<1>(GemmExtNarrowN4NtKernel::kWg));
            ctx.sycl_queue().parallel_for(
                ndr, GemmExtNarrowN4NtKernel{a_ptr, b_ptr, c_ptr, bi_ptr, rs_ptr, M, N, K, alpha, static_cast<int>(epi)});
            return;
        }
    }
    const int grid_m = (M + 63) / 64;
    const int grid_n = (N + 63) / 64;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kWG_), sycl::range<1>(kWG_));
    ctx.sycl_queue().parallel_for(
        ndr, GemmExtTailKernel<IsNT>{a_ptr, b_ptr, c_ptr, bi_ptr, rs_ptr, M, N, K, alpha, static_cast<int>(epi)});
}

// --- 2D GEMM Ext Native L0 Command List Emitter ---
template <bool IsNT>
std::string append_gemm_ext_l0_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& A, const TensorView& B, const TensorView& C,
                                    EpilogueKind epi, const TensorView* bias, const TensorView* residual,
                                    float alpha) {
    constexpr uint32_t kWG_ = 32;
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(IsNT ? B.shape[0] : B.shape[1]);
    const int mode = select_gemm_ext_mode(M, N, K, IsNT);
    int act_id = 0;
    const EpiClass ec = classify_epilogue(epi, act_id);
    const bf16* a_ptr = A.ptr<bf16>();
    const bf16* b_ptr = B.ptr<bf16>();
    bf16* c_ptr = C.ptr<bf16>();
    const bf16* bi_ptr = bias ? bias->ptr<bf16>() : nullptr;
    const bf16* rs_ptr = residual ? residual->ptr<bf16>() : nullptr;
    const std::string tag_lay = IsNT ? "nt" : "nn";
    const std::string tag_ec = "_c" + std::to_string(static_cast<int>(ec));

    if (mode == 0 || mode == 1) {
        const int grid_m = M / 128;
        const int grid_n = N / 256;
        const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
        const int swz = choose_swizzle_ext_128x256(grid_m, grid_n, K);
        auto emit_cab4 = [&](auto stream_tag, auto l1st_tag, const char* sfx) -> std::string {
            constexpr bool kSB = decltype(stream_tag)::value;
            constexpr bool kL1 = decltype(l1st_tag)::value;
            const std::string key = "gemm_" + tag_lay + "_cab4_128x256" + sfx + tag_ec;
            ze_kernel_handle_t zk = nullptr;
            switch (ec) {
                case EpiClass::PureNone:
                    zk = ctx.kernel_registry().get_or_load<GemmExt128x256PureNone<IsNT, kSB, kL1>>(ctx, key, 8).ze_kernel;
                    set_ze_args(zk, "cab4", a_ptr, b_ptr, c_ptr, N, K, grid_n, swz, alpha); break;
                case EpiClass::ActOnly: {
                    const std::string akey = key + "_a" + std::to_string(act_id);
                    if (act_id == 1)
                        zk = ctx.kernel_registry().get_or_load<GemmExt128x256ActOnly<IsNT, kSB, kL1, 1>>(ctx, akey, 8).ze_kernel;
                    else if (act_id == 2)
                        zk = ctx.kernel_registry().get_or_load<GemmExt128x256ActOnly<IsNT, kSB, kL1, 2>>(ctx, akey, 8).ze_kernel;
                    else
                        zk = ctx.kernel_registry().get_or_load<GemmExt128x256ActOnly<IsNT, kSB, kL1, 3>>(ctx, akey, 8).ze_kernel;
                    set_ze_args(zk, "cab4", a_ptr, b_ptr, c_ptr, N, K, grid_n, swz, alpha);
                    launch_ze_1d(cmd_list, zk, wgs, kWG_, "gemm_ext_cab4");
                    return akey;
                }
                case EpiClass::PureBias:
                    zk = ctx.kernel_registry().get_or_load<GemmExt128x256PureBias<IsNT, kSB, kL1>>(ctx, key, 9).ze_kernel;
                    set_ze_args(zk, "cab4", a_ptr, b_ptr, c_ptr, bi_ptr, N, K, grid_n, swz, alpha); break;
                case EpiClass::BiasAct: {
                    const std::string akey = key + "_a" + std::to_string(act_id);
                    if (act_id == 1)
                        zk = ctx.kernel_registry().get_or_load<GemmExt128x256BiasAct<IsNT, kSB, kL1, 1>>(ctx, akey, 9).ze_kernel;
                    else if (act_id == 2)
                        zk = ctx.kernel_registry().get_or_load<GemmExt128x256BiasAct<IsNT, kSB, kL1, 2>>(ctx, akey, 9).ze_kernel;
                    else
                        zk = ctx.kernel_registry().get_or_load<GemmExt128x256BiasAct<IsNT, kSB, kL1, 3>>(ctx, akey, 9).ze_kernel;
                    set_ze_args(zk, "cab4", a_ptr, b_ptr, c_ptr, bi_ptr, N, K, grid_n, swz, alpha);
                    launch_ze_1d(cmd_list, zk, wgs, kWG_, "gemm_ext_cab4");
                    return akey;
                }
                case EpiClass::ResOnly:
                    zk = ctx.kernel_registry().get_or_load<GemmExt128x256ResOnly<IsNT, kSB, kL1>>(ctx, key, 9).ze_kernel;
                    set_ze_args(zk, "cab4", a_ptr, b_ptr, c_ptr, rs_ptr, N, K, grid_n, swz, alpha); break;
                case EpiClass::BiasRes:
                    zk = ctx.kernel_registry().get_or_load<GemmExt128x256BiasRes<IsNT, kSB, kL1>>(ctx, key, 10).ze_kernel;
                    set_ze_args(zk, "cab4", a_ptr, b_ptr, c_ptr, bi_ptr, rs_ptr, N, K, grid_n, swz, alpha); break;
            }
            launch_ze_1d(cmd_list, zk, wgs, kWG_, "gemm_ext_cab4");
            return key;
        };
        if (mode == 1) return emit_cab4(std::true_type{}, std::false_type{}, "s");
        if constexpr (IsNT) {
            if (ec == EpiClass::PureNone && alpha == 1.0f && static_cast<int64_t>(M) * N >= 1024LL * 4096LL) {
                const std::string key = "gemm_nt_cab4_128x256l1_c0";
                ze_kernel_handle_t zk =
                    ctx.kernel_registry().get_or_load<GemmExt128x256Cab4L1sb>(ctx, key, 7).ze_kernel;
                set_ze_args(zk, "cab4_l1sb", a_ptr, b_ptr, c_ptr, N, K, grid_n, swz);
                launch_ze_1d(cmd_list, zk, wgs, kWG_, "gemm_ext_cab4_l1sb");
                return key;
            }
        }
        return emit_cab4(std::false_type{}, std::false_type{}, "");
    }
    if (mode == 2) {
        const int grid_m = M / 128;
        const int grid_n = N / 128;
        const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
        const int swz = choose_swizzle_ext_128x128(grid_m, grid_n);
        const std::string key = "gemm_" + tag_lay + "_db32k_128x128" + tag_ec;
        ze_kernel_handle_t zk = nullptr;
        switch (ec) {
            case EpiClass::PureNone:
                zk = ctx.kernel_registry().get_or_load<GemmExt128x128NoGuardPureNone<IsNT>>(ctx, key, 8).ze_kernel;
                set_ze_args(zk, "db128", a_ptr, b_ptr, c_ptr, N, K, grid_n, swz, alpha); break;
            case EpiClass::ActOnly:
                zk = ctx.kernel_registry().get_or_load<GemmExt128x128NoGuardActOnly<IsNT>>(ctx, key, 9).ze_kernel;
                set_ze_args(zk, "db128", a_ptr, b_ptr, c_ptr, N, K, grid_n, swz, alpha, act_id); break;
            case EpiClass::PureBias:
                zk = ctx.kernel_registry().get_or_load<GemmExt128x128NoGuardPureBias<IsNT>>(ctx, key, 9).ze_kernel;
                set_ze_args(zk, "db128", a_ptr, b_ptr, c_ptr, bi_ptr, N, K, grid_n, swz, alpha); break;
            case EpiClass::BiasAct:
                zk = ctx.kernel_registry().get_or_load<GemmExt128x128NoGuardBiasAct<IsNT>>(ctx, key, 10).ze_kernel;
                set_ze_args(zk, "db128", a_ptr, b_ptr, c_ptr, bi_ptr, N, K, grid_n, swz, alpha, act_id); break;
            case EpiClass::ResOnly:
                zk = ctx.kernel_registry().get_or_load<GemmExt128x128NoGuardResOnly<IsNT>>(ctx, key, 9).ze_kernel;
                set_ze_args(zk, "db128", a_ptr, b_ptr, c_ptr, rs_ptr, N, K, grid_n, swz, alpha); break;
            case EpiClass::BiasRes:
                zk = ctx.kernel_registry().get_or_load<GemmExt128x128NoGuardBiasRes<IsNT>>(ctx, key, 10).ze_kernel;
                set_ze_args(zk, "db128", a_ptr, b_ptr, c_ptr, bi_ptr, rs_ptr, N, K, grid_n, swz, alpha); break;
        }
        launch_ze_1d(cmd_list, zk, wgs, kWG_, "gemm_ext_128");
        return key;
    }
    if (mode == 3) {
        const int grid_m = (M + 127) / 128;
        const int grid_n = N / 128;
        const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
        const int swz = choose_swizzle_ext_128x128(grid_m, grid_n);
        const std::string key = "gemm_" + tag_lay + "_db32k_128x128g" + tag_ec;
        ze_kernel_handle_t zk = nullptr;
        switch (ec) {
            case EpiClass::PureNone:
                zk = ctx.kernel_registry().get_or_load<GemmExt128x128PureNone<IsNT, true>>(ctx, key, 9).ze_kernel;
                set_ze_args(zk, "db128g", a_ptr, b_ptr, c_ptr, M, N, K, grid_n, swz, alpha); break;
            case EpiClass::ActOnly:
                zk = ctx.kernel_registry().get_or_load<GemmExt128x128ActOnly<IsNT, true>>(ctx, key, 10).ze_kernel;
                set_ze_args(zk, "db128g", a_ptr, b_ptr, c_ptr, M, N, K, grid_n, swz, alpha, act_id); break;
            case EpiClass::PureBias:
                zk = ctx.kernel_registry().get_or_load<GemmExt128x128PureBias<IsNT, true>>(ctx, key, 10).ze_kernel;
                set_ze_args(zk, "db128g", a_ptr, b_ptr, c_ptr, bi_ptr, M, N, K, grid_n, swz, alpha); break;
            case EpiClass::BiasAct:
                zk = ctx.kernel_registry().get_or_load<GemmExt128x128BiasAct<IsNT, true>>(ctx, key, 11).ze_kernel;
                set_ze_args(zk, "db128g", a_ptr, b_ptr, c_ptr, bi_ptr, M, N, K, grid_n, swz, alpha, act_id); break;
            case EpiClass::ResOnly:
                zk = ctx.kernel_registry().get_or_load<GemmExt128x128ResOnly<IsNT, true>>(ctx, key, 10).ze_kernel;
                set_ze_args(zk, "db128g", a_ptr, b_ptr, c_ptr, rs_ptr, M, N, K, grid_n, swz, alpha); break;
            case EpiClass::BiasRes:
                zk = ctx.kernel_registry().get_or_load<GemmExt128x128BiasRes<IsNT, true>>(ctx, key, 11).ze_kernel;
                set_ze_args(zk, "db128g", a_ptr, b_ptr, c_ptr, bi_ptr, rs_ptr, M, N, K, grid_n, swz, alpha); break;
        }
        launch_ze_1d(cmd_list, zk, wgs, kWG_, "gemm_ext_128g");
        return key;
    }
    if (mode == 4) {
        const int grid_m = (M + 63) / 64;
        const int grid_n = N / 64;
        const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
        std::string key = "gemm_" + tag_lay + "_bk64_64x64" + tag_ec;
        ze_kernel_handle_t zk = nullptr;
        switch (ec) {
            case EpiClass::PureNone:
                if (M % 64 == 0) {
                    if (IsNT && static_cast<int64_t>(N) * K >= 8LL * 1024 * 1024) {
                        key = "gemm_nt_bk64_64x64ng_s_c0";
                        zk = ctx.kernel_registry().get_or_load<GemmExt64x64NoGuardPureNone<IsNT, true>>(ctx, key, 7).ze_kernel;
                    } else {
                        key = "gemm_" + tag_lay + "_bk64_64x64ng_c0";
                        zk = ctx.kernel_registry().get_or_load<GemmExt64x64NoGuardPureNone<IsNT, false>>(ctx, key, 7).ze_kernel;
                    }
                    set_ze_args(zk, "n64ng", a_ptr, b_ptr, c_ptr, N, K, grid_n, alpha);
                } else {
                    zk = ctx.kernel_registry().get_or_load<GemmExt64x64PureNone<IsNT>>(ctx, key, 8).ze_kernel;
                    set_ze_args(zk, "n64", a_ptr, b_ptr, c_ptr, M, N, K, grid_n, alpha);
                }
                break;
            case EpiClass::ActOnly:
                zk = ctx.kernel_registry().get_or_load<GemmExt64x64ActOnly<IsNT>>(ctx, key, 9).ze_kernel;
                set_ze_args(zk, "n64", a_ptr, b_ptr, c_ptr, M, N, K, grid_n, alpha, act_id); break;
            case EpiClass::PureBias:
                zk = ctx.kernel_registry().get_or_load<GemmExt64x64PureBias<IsNT>>(ctx, key, 9).ze_kernel;
                set_ze_args(zk, "n64", a_ptr, b_ptr, c_ptr, bi_ptr, M, N, K, grid_n, alpha); break;
            case EpiClass::BiasAct:
                zk = ctx.kernel_registry().get_or_load<GemmExt64x64BiasAct<IsNT>>(ctx, key, 10).ze_kernel;
                set_ze_args(zk, "n64", a_ptr, b_ptr, c_ptr, bi_ptr, M, N, K, grid_n, alpha, act_id); break;
            case EpiClass::ResOnly:
                zk = ctx.kernel_registry().get_or_load<GemmExt64x64ResOnly<IsNT>>(ctx, key, 9).ze_kernel;
                set_ze_args(zk, "n64", a_ptr, b_ptr, c_ptr, rs_ptr, M, N, K, grid_n, alpha); break;
            case EpiClass::BiasRes:
                zk = ctx.kernel_registry().get_or_load<GemmExt64x64BiasRes<IsNT>>(ctx, key, 10).ze_kernel;
                set_ze_args(zk, "n64", a_ptr, b_ptr, c_ptr, bi_ptr, rs_ptr, M, N, K, grid_n, alpha); break;
        }
        launch_ze_1d(cmd_list, zk, wgs, kWG_, "gemm_ext_64");
        return key;
    }

    if constexpr (IsNT) {
        if (mode == 6 &&
            ((reinterpret_cast<uintptr_t>(a_ptr) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(b_ptr) & 15u) == 0)) {
            const uint32_t wgs = static_cast<uint32_t>(
                (M + GemmExtNarrowN4NtKernel::kRowsPerWg - 1) / GemmExtNarrowN4NtKernel::kRowsPerWg);
            const std::string key = "gemm_nt_narrow_n4";
            const int epi_int = static_cast<int>(epi);
            ze_kernel_handle_t zk =
                ctx.kernel_registry().get_or_load<GemmExtNarrowN4NtKernel>(ctx, key, 10).ze_kernel;
            set_ze_args(zk, "narrow_n4", a_ptr, b_ptr, c_ptr, bi_ptr, rs_ptr, M, N, K, alpha, epi_int);
            launch_ze_1d(cmd_list, zk, wgs, GemmExtNarrowN4NtKernel::kWg, "gemm_ext_narrow_n4");
            return key;
        }
    }

    const int grid_m = (M + 63) / 64;
    const int grid_n = (N + 63) / 64;
    const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
    const std::string key = "gemm_" + tag_lay + "_tail_64x64";
    const int epi_int = static_cast<int>(epi);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<GemmExtTailKernel<IsNT>>(ctx, key, 10).ze_kernel;
    set_ze_args(zk, "tail", a_ptr, b_ptr, c_ptr, bi_ptr, rs_ptr, M, N, K, alpha, epi_int);
    launch_ze_1d(cmd_list, zk, wgs, kWG_, "gemm_ext_tail");
    return key;
}

template <bool IsNT>
void launch_bmm_eager(Context& ctx, const TensorView& A, const TensorView& B, const TensorView& C,
                      const BmmDims& d, float alpha) {
    constexpr int kWG_ = 32;
    const int M = static_cast<int>(d.M);
    const int N = static_cast<int>(d.N);
    const int K = static_cast<int>(d.K);
    const int mode = select_bmm_mode(d.batch, d.M, d.N, d.K);
    const bf16* a_ptr = A.ptr<bf16>();
    const bf16* b_ptr = B.ptr<bf16>();
    bf16* c_ptr = C.ptr<bf16>();

    if (mode == 0) {
        const int grid_m = M / 128;
        const int grid_n = N / 256;
        const int tiles_mn = grid_m * grid_n;
        const int swz = choose_swizzle_ext_128x256(grid_m, grid_n, K);
        const size_t total_wgs = static_cast<size_t>(d.batch) * static_cast<size_t>(tiles_mn);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(total_wgs * kWG_), sycl::range<1>(kWG_));
        if (IsNT && grid_m == 1 && d.stride_b != 0 && static_cast<int64_t>(N) * K >= 1024LL * 1024LL) {
            ctx.sycl_queue().parallel_for(
                ndr, BmmBf16Cab4_128x256<IsNT, true>{a_ptr, b_ptr, c_ptr, N, K, grid_n, swz, alpha,
                                                     tiles_mn, d.stride_a, d.stride_b, d.stride_c});
        } else {
            ctx.sycl_queue().parallel_for(
                ndr, BmmBf16Cab4_128x256<IsNT, false>{a_ptr, b_ptr, c_ptr, N, K, grid_n, swz, alpha,
                                                      tiles_mn, d.stride_a, d.stride_b, d.stride_c});
        }
    } else if (mode == 1) {
        const int grid_m = M / 128;
        const int grid_n = N / 128;
        const int tiles_mn = grid_m * grid_n;
        const int swz = choose_swizzle_ext_128x128(grid_m, grid_n);
        const size_t total_wgs = static_cast<size_t>(d.batch) * static_cast<size_t>(tiles_mn);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(total_wgs * kWG_), sycl::range<1>(kWG_));
        ctx.sycl_queue().parallel_for(
            ndr, BmmBf16Db32k_128x128<IsNT>{a_ptr, b_ptr, c_ptr, N, K, grid_n, swz, alpha,
                                            tiles_mn, d.stride_a, d.stride_b, d.stride_c});
    } else if (mode == 2) {
        const int grid_m = M / 64;
        const int grid_n = N / 64;
        const int tiles_mn = grid_m * grid_n;
        const size_t total_wgs = static_cast<size_t>(d.batch) * static_cast<size_t>(tiles_mn);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(total_wgs * kWG_), sycl::range<1>(kWG_));
        ctx.sycl_queue().parallel_for(
            ndr, BmmBf16Bk64_64x64<IsNT>{a_ptr, b_ptr, c_ptr, N, K, grid_n, alpha,
                                         tiles_mn, d.stride_a, d.stride_b, d.stride_c});
    } else {
        const int grid_m = (M + 63) / 64;
        const int grid_n = (N + 63) / 64;
        const int tiles_mn = grid_m * grid_n;
        const size_t total_wgs = static_cast<size_t>(d.batch) * static_cast<size_t>(tiles_mn);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(total_wgs * kWG_), sycl::range<1>(kWG_));
        ctx.sycl_queue().parallel_for(
            ndr, BmmBf16TailKernel<IsNT>{a_ptr, b_ptr, c_ptr, M, N, K, alpha,
                                         tiles_mn, d.stride_a, d.stride_b, d.stride_c});
    }
}

template <bool IsNT>
std::string append_bmm_l0_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& A, const TensorView& B, const TensorView& C,
                               const BmmDims& d, float alpha) {
    constexpr uint32_t kWG_ = 32;
    const int M = static_cast<int>(d.M);
    const int N = static_cast<int>(d.N);
    const int K = static_cast<int>(d.K);
    const int mode = select_bmm_mode(d.batch, d.M, d.N, d.K);
    const bf16* a_ptr = A.ptr<bf16>();
    const bf16* b_ptr = B.ptr<bf16>();
    bf16* c_ptr = C.ptr<bf16>();
    const std::string tag_lay = IsNT ? "nt" : "nn";

    if (mode == 0) {
        const int grid_m = M / 128;
        const int grid_n = N / 256;
        const int tiles_mn = grid_m * grid_n;
        const int swz = choose_swizzle_ext_128x256(grid_m, grid_n, K);
        const uint32_t wgs = static_cast<uint32_t>(d.batch * tiles_mn);
        const bool stream_b = (IsNT && grid_m == 1 && d.stride_b != 0 && static_cast<int64_t>(N) * K >= 1024LL * 1024LL);
        const std::string key = "bmm_" + tag_lay + (stream_b ? "_cab4s_128x256" : "_cab4_128x256");
        ze_kernel_handle_t zk = stream_b
            ? ctx.kernel_registry().get_or_load<BmmBf16Cab4_128x256<IsNT, true>>(ctx, key, 12).ze_kernel
            : ctx.kernel_registry().get_or_load<BmmBf16Cab4_128x256<IsNT, false>>(ctx, key, 12).ze_kernel;
        set_ze_args(zk, "bmm_cab4", a_ptr, b_ptr, c_ptr, N, K, grid_n, swz, alpha,
                    tiles_mn, d.stride_a, d.stride_b, d.stride_c);
        launch_ze_1d(cmd_list, zk, wgs, kWG_, "bmm_cab4");
        return key;
    }
    if (mode == 1) {
        const int grid_m = M / 128;
        const int grid_n = N / 128;
        const int tiles_mn = grid_m * grid_n;
        const int swz = choose_swizzle_ext_128x128(grid_m, grid_n);
        const uint32_t wgs = static_cast<uint32_t>(d.batch * tiles_mn);
        const std::string key = "bmm_" + tag_lay + "_db32k_128x128";
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<BmmBf16Db32k_128x128<IsNT>>(ctx, key, 12).ze_kernel;
        set_ze_args(zk, "bmm_128", a_ptr, b_ptr, c_ptr, N, K, grid_n, swz, alpha,
                    tiles_mn, d.stride_a, d.stride_b, d.stride_c);
        launch_ze_1d(cmd_list, zk, wgs, kWG_, "bmm_128");
        return key;
    }
    if (mode == 2) {
        const int grid_m = M / 64;
        const int grid_n = N / 64;
        const int tiles_mn = grid_m * grid_n;
        const uint32_t wgs = static_cast<uint32_t>(d.batch * tiles_mn);
        const std::string key = "bmm_" + tag_lay + "_bk64_64x64";
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<BmmBf16Bk64_64x64<IsNT>>(ctx, key, 11).ze_kernel;
        set_ze_args(zk, "bmm_64", a_ptr, b_ptr, c_ptr, N, K, grid_n, alpha,
                    tiles_mn, d.stride_a, d.stride_b, d.stride_c);
        launch_ze_1d(cmd_list, zk, wgs, kWG_, "bmm_64");
        return key;
    }

    const int grid_m = (M + 63) / 64;
    const int grid_n = (N + 63) / 64;
    const int tiles_mn = grid_m * grid_n;
    const uint32_t wgs = static_cast<uint32_t>(d.batch * tiles_mn);
    const std::string key = "bmm_" + tag_lay + "_tail_64x64";
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<BmmBf16TailKernel<IsNT>>(ctx, key, 11).ze_kernel;
    set_ze_args(zk, "bmm_tail", a_ptr, b_ptr, c_ptr, M, N, K, alpha,
                tiles_mn, d.stride_a, d.stride_b, d.stride_c);
    launch_ze_1d(cmd_list, zk, wgs, kWG_, "bmm_tail");
    return key;
}

inline bool is_legacy_gemm_epi(EpilogueKind epi) noexcept {
    return epi == EpilogueKind::None || epi == EpilogueKind::Bias ||
           epi == EpilogueKind::SiLU || epi == EpilogueKind::BiasSiLU ||
           epi == EpilogueKind::ResidualAdd || epi == EpilogueKind::BiasResidualAdd;
}

// Keep in sync with gemm_bf16.cpp forwarding so ext<->legacy never recurse.
inline bool prefer_ext_nn_64x64(int64_t M, int64_t N, int64_t K, BLayout layout) noexcept {
    return (layout == BLayout::RowMajor) &&
           ((M < 64 && (N % 64 == 0) && (K % 64 == 0)) ||
            (M > 64 && M <= 192 && (M % 128 != 0) &&
             (((M + 127) / 128) * (N / 128) < 32) &&
             (N % 64 == 0) && (K % 64 == 0)));
}

} // namespace

// =========================================================================
// Public Eager APIs
// =========================================================================

void gemm_bf16_nt(Context& ctx, const TensorView& A, const TensorView& B_nk,
                  const TensorView& C, EpilogueKind epi,
                  const TensorView* bias, const TensorView* residual, float alpha) {
    validate_gemm_ext_args(A, B_nk, C, epi, bias, residual, true, "gemm_bf16_nt");
    launch_gemm_ext_eager<true>(ctx, A, B_nk, C, epi, bias, residual, alpha);
}

void gemm_bf16_ext(Context& ctx, const TensorView& A, const TensorView& B,
                   const TensorView& C, EpilogueKind epi,
                   const TensorView* bias, const TensorView* residual,
                   float alpha, bool trans_b) {
    const bool is_nt = trans_b || (B.layout == BLayout::ColMajorNT);
    if (is_nt) {
        gemm_bf16_nt(ctx, A, B, C, epi, bias, residual, alpha);
        return;
    }
    validate_gemm_ext_args(A, B, C, epi, bias, residual, false, "gemm_bf16_ext");
    if (alpha == 1.0f && is_legacy_gemm_epi(epi) &&
        !prefer_ext_nn_64x64(A.shape[0], B.shape[1], A.shape[1], B.layout)) {
        gemm_bf16(ctx, A, B, C, epi, bias, residual);
        return;
    }
    launch_gemm_ext_eager<false>(ctx, A, B, C, epi, bias, residual, alpha);
}

void bmm_bf16(Context& ctx, const TensorView& A, const TensorView& B,
              const TensorView& C, bool trans_b, float alpha, bool broadcast_b) {
    const BmmDims d = validate_and_parse_bmm(A, B, C, trans_b, broadcast_b);
    if (d.is_nt) launch_bmm_eager<true>(ctx, A, B, C, d, alpha);
    else launch_bmm_eager<false>(ctx, A, B, C, d, alpha);
}

// =========================================================================
// Native Level Zero Regular Command List Emitters
// =========================================================================

namespace detail {

std::string append_gemm_bf16_nt_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const TensorView& A, const TensorView& B_nk,
                                   const TensorView& C, EpilogueKind epi,
                                   const TensorView* bias, const TensorView* residual,
                                   float alpha) {
    if (!cmd_list) throw AurexException("append_gemm_bf16_nt_l0: null cmd_list");
    validate_gemm_ext_args(A, B_nk, C, epi, bias, residual, true, "append_gemm_bf16_nt_l0");
    return append_gemm_ext_l0_impl<true>(ctx, cmd_list, A, B_nk, C, epi, bias, residual, alpha);
}

std::string append_gemm_bf16_ext_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& A, const TensorView& B,
                                    const TensorView& C, EpilogueKind epi,
                                    const TensorView* bias, const TensorView* residual,
                                    float alpha, bool trans_b) {
    if (!cmd_list) throw AurexException("append_gemm_bf16_ext_l0: null cmd_list");
    const bool is_nt = trans_b || (B.layout == BLayout::ColMajorNT);
    if (is_nt) {
        return append_gemm_bf16_nt_l0(ctx, cmd_list, A, B, C, epi, bias, residual, alpha);
    }
    validate_gemm_ext_args(A, B, C, epi, bias, residual, false, "append_gemm_bf16_ext_l0");
    if (alpha == 1.0f && is_legacy_gemm_epi(epi) &&
        !prefer_ext_nn_64x64(A.shape[0], B.shape[1], A.shape[1], B.layout)) {
        return append_gemm_bf16_l0(ctx, cmd_list, A, B, C, epi, bias, residual);
    }
    return append_gemm_ext_l0_impl<false>(ctx, cmd_list, A, B, C, epi, bias, residual, alpha);
}

std::string append_bmm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& A, const TensorView& B,
                               const TensorView& C, bool trans_b, float alpha,
                               bool broadcast_b) {
    if (!cmd_list) throw AurexException("append_bmm_bf16_l0: null cmd_list");
    const BmmDims d = validate_and_parse_bmm(A, B, C, trans_b, broadcast_b);
    if (d.is_nt) return append_bmm_l0_impl<true>(ctx, cmd_list, A, B, C, d, alpha);
    return append_bmm_l0_impl<false>(ctx, cmd_list, A, B, C, d, alpha);
}

} // namespace detail
} // namespace aurex
