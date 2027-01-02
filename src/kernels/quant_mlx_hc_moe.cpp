#include "aurex/ops_mlx_quant.hpp"
#include "internal/kernel_registry_core.hpp"
#include "internal/l0_dispatch.hpp"
#include "internal/esimd_sync.hpp"
#include "internal/esimd_mlx_common.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
namespace exp_esimd = sycl::ext::intel::experimental::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

namespace {
SYCL_ESIMD_FUNCTION inline void mlx_slm_fence_group() { aurex::internal::esimd_slm_fence_group(); }
SYCL_ESIMD_FUNCTION inline void mlx_sbar_signal() { aurex::internal::esimd_split_barrier_signal(); }
SYCL_ESIMD_FUNCTION inline void mlx_sbar_wait() { aurex::internal::esimd_split_barrier_wait(); }
using aurex::internal::reduce_simd32;
using aurex::internal::dequant_mlx4_32bytes_to_bf16_pairs;
} // namespace

// =========================================================================
// MLX 4-bit (group_size=64, BF16 scales/biases) Hyper-Connection & MoE Ops
// =========================================================================

namespace {

template <int StaticRows>
struct EsimdHcDecodeDownInjectMlx4Kernel {
    static constexpr int kRowsPerWg = 1;
    static constexpr int kKSplit = 8;
    static constexpr int kWg = kRowsPerWg * kKSplit; // 8
    static constexpr int kSlmBytes = kWg * StaticRows * 4;

    const bf16* N;
    const uint8_t* w_down_packed;
    const bf16* s_down;
    const bf16* b_down;
    const bf16* w_inject;
    bf16* act;
    float* inj;
    int lowrank;
    int group_dim;
    int groups;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int k_tid = lid;
        const int row = static_cast<int>(it.get_group(0));
        const int total_rows = lowrank + (w_inject != nullptr ? groups : 0);
        const bool valid_row = (row < total_rows);

        const int k_dim = groups * group_dim;
        const int total_blks = k_dim >> 8; // 256 elements = 128B packed 4-bit = 4 groups of 64
        const int b_per_t = (total_blks + kKSplit - 1) / kKSplit;
        const int b_start = k_tid * b_per_t;
        const int b_end = std::min(total_blks, b_start + b_per_t);

        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_x64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

        if (valid_row && b_start < b_end) {
            const bool is_inject = (row >= lowrank);
            if (!is_inject) {
                const uint8_t* w_row = w_down_packed + static_cast<size_t>(row) * (k_dim >> 1);
                const int num_sc = k_dim >> 6;
                const size_t sc_row_off = static_cast<size_t>(row) * num_sc;
                constexpr esimd::properties props_p8{
                    esimd::alignment<8>,
                    esimd::cache_hint_L1<esimd::cache_hint::cached>,
                    esimd::cache_hint_L2<esimd::cache_hint::cached>};

                auto process_256 = [&](esimd_simd<uint8_t, 128> w128, int k_base,
                                       esimd_simd<float, 4> sc4,
                                       esimd_simd<float, 4> bi4) SYCL_ESIMD_FUNCTION {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const float sc = sc4[g];
                        const float bi = bi4[g];
                        const esimd_simd<uint8_t, 32> wb = w128.template select<32, 1>(g * 32).read();
                        const esimd_simd<float, 32> we = esimd::convert<float>(wb & uint8_t(0x0F)) * sc + bi;
                        const esimd_simd<float, 32> wo = esimd::convert<float>(wb >> uint8_t(4)) * sc + bi;
                        const int k_off = k_base + (g << 6);
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            auto xu = esimd::block_load<uint32_t, 32>(
                                reinterpret_cast<const uint32_t*>(N + static_cast<size_t>(r) * k_dim + k_off), props_x64);
                            auto x64 = xu.template bit_cast_view<bf16>();
                            acc[r] += we * esimd::convert<float>(x64.template select<32, 2>(0).read()) +
                                      wo * esimd::convert<float>(x64.template select<32, 2>(1).read());
                        }
                    }
                };

                if ((k_dim & 511) == 0 && (k_dim >> 9) >= kKSplit) {
                    const int blks256 = k_dim >> 9;
                    const int b2_per_t = (blks256 + kKSplit - 1) / kKSplit;
                    const int b2_start = k_tid * b2_per_t;
                    const int b2_end = std::min(blks256, b2_start + b2_per_t);
                    auto load_w256 = [&](int b_idx) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 256> {
                        auto u = esimd::block_load<uint32_t, 64>(
                            reinterpret_cast<const uint32_t*>(w_row + (b_idx << 8)), props_w64);
                        return u.template bit_cast_view<uint8_t>().read();
                    };
                    auto load_p8 = [&](const bf16* p, int b_idx) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 8> {
                        return esimd::convert<float>(
                            esimd::block_load<bf16, 8>(p + sc_row_off + static_cast<size_t>(b_idx << 3), props_p8));
                    };
                    if (b2_start < b2_end) {
                        auto w_cur = load_w256(b2_start);
                        auto s_cur = load_p8(s_down, b2_start);
                        auto bi_cur = load_p8(b_down, b2_start);
                        for (int b = b2_start; b < b2_end - 1; ++b) {
                            auto w_nxt = load_w256(b + 1);
                            auto s_nxt = load_p8(s_down, b + 1);
                            auto bi_nxt = load_p8(b_down, b + 1);
                            process_256(w_cur.template select<128, 1>(0).read(), b << 9,
                                        s_cur.template select<4, 1>(0).read(), bi_cur.template select<4, 1>(0).read());
                            process_256(w_cur.template select<128, 1>(128).read(), (b << 9) + 256,
                                        s_cur.template select<4, 1>(4).read(), bi_cur.template select<4, 1>(4).read());
                            w_cur = w_nxt; s_cur = s_nxt; bi_cur = bi_nxt;
                        }
                        const int lb = b2_end - 1;
                        process_256(w_cur.template select<128, 1>(0).read(), lb << 9,
                                    s_cur.template select<4, 1>(0).read(), bi_cur.template select<4, 1>(0).read());
                        process_256(w_cur.template select<128, 1>(128).read(), (lb << 9) + 256,
                                    s_cur.template select<4, 1>(4).read(), bi_cur.template select<4, 1>(4).read());
                    }
                } else {
                    auto load_w128 = [&](int b_idx) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 128> {
                        auto u = esimd::block_load<uint32_t, 32>(
                            reinterpret_cast<const uint32_t*>(w_row + (b_idx << 7)), props_w64);
                        return u.template bit_cast_view<uint8_t>().read();
                    };
                    auto load_p4 = [&](const bf16* p, int b_idx) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
                        const uint64_t raw = *reinterpret_cast<const uint64_t*>(p + sc_row_off + static_cast<size_t>(b_idx << 2));
                        esimd_simd<uint64_t, 1> u(raw);
                        return esimd::convert<float>(u.template bit_cast_view<bf16>().read());
                    };
                    esimd_simd<uint8_t, 128> w_cur = load_w128(b_start);
                    for (int b = b_start; b < b_end - 1; ++b) {
                        esimd_simd<uint8_t, 128> w_nxt = load_w128(b + 1);
                        process_256(w_cur, b << 8, load_p4(s_down, b), load_p4(b_down, b));
                        w_cur = w_nxt;
                    }
                    process_256(w_cur, (b_end - 1) << 8, load_p4(s_down, b_end - 1), load_p4(b_down, b_end - 1));
                }
            } else {
                const bf16* w_row = w_inject + static_cast<size_t>(row - lowrank) * k_dim;
                for (int b = b_start; b < b_end; ++b) {
                    const int k_base = b << 8;
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int k_off = k_base + (half << 7);
                        auto wu = esimd::block_load<uint32_t, 64>(
                            reinterpret_cast<const uint32_t*>(w_row + k_off), props_w64);
                        auto w128 = wu.template bit_cast_view<bf16>();
                        const esimd_simd<float, 32> w0 = esimd::convert<float>(w128.template select<32, 1>(0).read());
                        const esimd_simd<float, 32> w1 = esimd::convert<float>(w128.template select<32, 1>(32).read());
                        const esimd_simd<float, 32> w2 = esimd::convert<float>(w128.template select<32, 1>(64).read());
                        const esimd_simd<float, 32> w3 = esimd::convert<float>(w128.template select<32, 1>(96).read());
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            auto xu = esimd::block_load<uint32_t, 64>(
                                reinterpret_cast<const uint32_t*>(N + static_cast<size_t>(r) * k_dim + k_off), props_x64);
                            auto x128 = xu.template bit_cast_view<bf16>();
                            acc[r] += w0 * esimd::convert<float>(x128.template select<32, 1>(0).read());
                            acc[r] += w1 * esimd::convert<float>(x128.template select<32, 1>(32).read());
                            acc[r] += w2 * esimd::convert<float>(x128.template select<32, 1>(64).read());
                            acc[r] += w3 * esimd::convert<float>(x128.template select<32, 1>(96).read());
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            const float s = reduce_simd32(acc[r]);
            esimd::slm_scalar_store<float>(static_cast<uint32_t>((r * kKSplit + k_tid) * 4), s);
        }
        esimd::barrier();

        if (valid_row && k_tid == 0) {
            const bool is_inject = (row >= lowrank);
            const float inv_groups = 1.0f / static_cast<float>(groups);
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                esimd_simd<float, 8> p8 = esimd::slm_block_load<float, 8>(static_cast<uint32_t>(r * kKSplit * 4));
                esimd_simd<float, 4> p4 = p8.template select<4, 1>(0) + p8.template select<4, 1>(4);
                const float total = (float(p4[0]) + float(p4[1])) + (float(p4[2]) + float(p4[3]));
                const float v = static_cast<float>(bf16(total)) * inv_groups;
                const float s = 1.0f / (1.0f + esimd::exp(-v));
                if (is_inject) {
                    inj[static_cast<size_t>(r) * groups + (row - lowrank)] = 2.0f * s;
                } else {
                    act[static_cast<size_t>(r) * lowrank + row] = bf16(v * s);
                }
            }
        }
    }
};

template <int StaticRows, int Lowrank>
struct EsimdHcDecodeUpMixMlx4Kernel {
    static constexpr int kDimsPerWg = 16;
    static constexpr int kHalfSplits = 2;
    static constexpr int kWg = kDimsPerWg * kHalfSplits; // 32
    static constexpr int kLowrank = Lowrank;
    static constexpr int kHalfLowrank = Lowrank / 2;
    static constexpr int kChunks = Lowrank / 64; // 4 (R=256) or 5 (R=320)
    static constexpr int kGroups = 4;
    static constexpr int kSlmBytes = kDimsPerWg * StaticRows * 4;

    const bf16* act;
    const uint8_t* w_up_packed;
    const bf16* s_up;
    const bf16* b_up;
    const bf16* N;
    bf16* x;
    int group_dim;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int local_d = lid >> 1;
        const int half = lid & 1;
        const int d = static_cast<int>(it.get_group(0)) * kDimsPerWg + local_d;
        const bool valid = (d < group_dim);

        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_a16{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        float mixed[StaticRows];
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) mixed[r] = 0.0f;

        if (valid) {
            esimd_simd<bf16, 64> a_chunks[StaticRows][kChunks];
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                const bf16* a_row = act + static_cast<size_t>(r) * kLowrank;
#pragma unroll
                for (int c = 0; c < kChunks; ++c) {
                    a_chunks[r][c] = esimd::block_load<bf16, 64>(a_row + c * 64, props_a16);
                }
            }

            const size_t n_row_stride = static_cast<size_t>(kGroups) * group_dim;
            const int g_base = half * 2;

            if constexpr (Lowrank == 256) {
                // Prefetch BOTH streams' 128B packed weights + scales/biases in parallel.
                const size_t w_idx0 = static_cast<size_t>(g_base + 0) * group_dim + d;
                const size_t w_idx1 = static_cast<size_t>(g_base + 1) * group_dim + d;
                auto wu_g0 = esimd::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(w_up_packed + w_idx0 * kHalfLowrank), props_w64);
                auto wu_g1 = esimd::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(w_up_packed + w_idx1 * kHalfLowrank), props_w64);
                const uint64_t sr0 = *reinterpret_cast<const uint64_t*>(s_up + w_idx0 * kChunks);
                const uint64_t sr1 = *reinterpret_cast<const uint64_t*>(s_up + w_idx1 * kChunks);
                const uint64_t br0 = *reinterpret_cast<const uint64_t*>(b_up + w_idx0 * kChunks);
                const uint64_t br1 = *reinterpret_cast<const uint64_t*>(b_up + w_idx1 * kChunks);
                esimd_simd<uint64_t, 1> us0(sr0), us1(sr1), ub0(br0), ub1(br1);
                esimd_simd<float, 4> sc4_g0 = esimd::convert<float>(us0.template bit_cast_view<bf16>().read());
                esimd_simd<float, 4> sc4_g1 = esimd::convert<float>(us1.template bit_cast_view<bf16>().read());
                esimd_simd<float, 4> bi4_g0 = esimd::convert<float>(ub0.template bit_cast_view<bf16>().read());
                esimd_simd<float, 4> bi4_g1 = esimd::convert<float>(ub1.template bit_cast_view<bf16>().read());

                auto run_stream = [&](esimd_simd<uint32_t, 32>& wu,
                                      const esimd_simd<float, 4>& sc4,
                                      const esimd_simd<float, 4>& bi4,
                                      size_t w_row_idx) SYCL_ESIMD_FUNCTION {
                    auto w128 = wu.template bit_cast_view<uint8_t>();
                    esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float sc = sc4[c];
                        const float bi = bi4[c];
                        const esimd_simd<uint8_t, 32> wb = w128.template select<32, 1>(c * 32).read();
                        const esimd_simd<float, 32> we = esimd::convert<float>(wb & uint8_t(0x0F)) * sc + bi;
                        const esimd_simd<float, 32> wo = esimd::convert<float>(wb >> uint8_t(4)) * sc + bi;
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            acc[r] += we * esimd::convert<float>(a_chunks[r][c].template select<32, 2>(0).read()) +
                                      wo * esimd::convert<float>(a_chunks[r][c].template select<32, 2>(1).read());
                        }
                    }
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        const float dot = reduce_simd32(acc[r]);
                        const float u = static_cast<float>(bf16(dot));
                        const float m = static_cast<float>(bf16(1.0f / (1.0f + esimd::exp(-u))));
                        mixed[r] += m * static_cast<float>(N[static_cast<size_t>(r) * n_row_stride + w_row_idx]);
                    }
                };
                run_stream(wu_g0, sc4_g0, bi4_g0, w_idx0);
                run_stream(wu_g1, sc4_g1, bi4_g1, w_idx1);
            } else {
#pragma unroll
                for (int gi = 0; gi < 2; ++gi) {
                    const int g = g_base + gi;
                    const size_t w_row_idx = static_cast<size_t>(g) * group_dim + d;
                    const uint8_t* w_row = w_up_packed + w_row_idx * kHalfLowrank;
                    const size_t s_row_off = w_row_idx * kChunks;
                    esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

                    auto wu0 = esimd::block_load<uint32_t, 32>(
                        reinterpret_cast<const uint32_t*>(w_row));
                    auto w0_128 = wu0.template bit_cast_view<uint8_t>();
                    esimd_simd<float, 4> sc4, bi4;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        sc4[c] = static_cast<float>(s_up[s_row_off + c]);
                        bi4[c] = static_cast<float>(b_up[s_row_off + c]);
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float sc = sc4[c];
                        const float bi = bi4[c];
                        const esimd_simd<uint8_t, 32> wb = w0_128.template select<32, 1>(c * 32).read();
                        const esimd_simd<float, 32> we = esimd::convert<float>(wb & uint8_t(0x0F)) * sc + bi;
                        const esimd_simd<float, 32> wo = esimd::convert<float>(wb >> uint8_t(4)) * sc + bi;
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            acc[r] += we * esimd::convert<float>(a_chunks[r][c].template select<32, 2>(0).read()) +
                                      wo * esimd::convert<float>(a_chunks[r][c].template select<32, 2>(1).read());
                        }
                    }

                    auto wu1 = esimd::block_load<uint32_t, 8>(
                        reinterpret_cast<const uint32_t*>(w_row + 128));
                    const esimd_simd<uint8_t, 32> wb4 = wu1.template bit_cast_view<uint8_t>().read();
                    const float sc4_last = static_cast<float>(s_up[s_row_off + 4]);
                    const float bi4_last = static_cast<float>(b_up[s_row_off + 4]);
                    const esimd_simd<float, 32> we4 = esimd::convert<float>(wb4 & uint8_t(0x0F)) * sc4_last + bi4_last;
                    const esimd_simd<float, 32> wo4 = esimd::convert<float>(wb4 >> uint8_t(4)) * sc4_last + bi4_last;
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        acc[r] += we4 * esimd::convert<float>(a_chunks[r][4].template select<32, 2>(0).read()) +
                                  wo4 * esimd::convert<float>(a_chunks[r][4].template select<32, 2>(1).read());
                        const float dot = reduce_simd32(acc[r]);
                        const float u = static_cast<float>(bf16(dot));
                        const float m = static_cast<float>(bf16(1.0f / (1.0f + esimd::exp(-u))));
                        mixed[r] += m * static_cast<float>(N[static_cast<size_t>(r) * n_row_stride + w_row_idx]);
                    }
                }
            }
        }

        if (half == 1) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                esimd::slm_scalar_store<float>(
                    static_cast<uint32_t>((local_d * StaticRows + r) * 4), mixed[r]);
            }
        }
        esimd::barrier();

        if (valid && half == 0) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                const float other = esimd::slm_scalar_load<float>(
                    static_cast<uint32_t>((local_d * StaticRows + r) * 4));
                x[static_cast<size_t>(r) * group_dim + d] = bf16((mixed[r] + other) * 0.25f);
            }
        }
    }
};

// Shared pure-ALU MLX 4-bit Gate+Up+SwiGLU inner compute for one expert row.
// hidden must be a multiple of 256; uses 256B loads when hidden % 512 == 0.
SYCL_ESIMD_FUNCTION inline void run_mlx4_gate_up_row(
    const MoeMlx4SlotDesc& slot,
    const bf16* token_x,
    bf16* out_elem,
    int row,
    int hidden,
    int intermediate) {
    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    const uint8_t* gu_base = reinterpret_cast<const uint8_t*>(slot.gate_up_weight);
    const int half_k = hidden >> 1;
    const int groups_per_row = hidden >> 6;
    const uint8_t* gw_row = gu_base + static_cast<size_t>(row) * half_k;
    const uint8_t* uw_row = gu_base + static_cast<size_t>(row + intermediate) * half_k;
    const bf16* gs_row = slot.gate_up_scales + static_cast<size_t>(row) * groups_per_row;
    const bf16* gb_row = slot.gate_up_biases + static_cast<size_t>(row) * groups_per_row;
    const bf16* us_row = slot.gate_up_scales + static_cast<size_t>(row + intermediate) * groups_per_row;
    const bf16* ub_row = slot.gate_up_biases + static_cast<size_t>(row + intermediate) * groups_per_row;

    esimd_simd<float, 32> g_acc(0.0f);
    esimd_simd<float, 32> u_acc(0.0f);

    auto load_bf16_4 = [](const bf16* p) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
        const uint64_t raw = *reinterpret_cast<const uint64_t*>(p);
        esimd_simd<uint64_t, 1> u(raw);
        return esimd::convert<float>(u.template bit_cast_view<bf16>().read());
    };

    auto process_256 = [&](esimd_simd<uint8_t, 128> gwb,
                           esimd_simd<uint8_t, 128> uwb,
                           int k_base,
                           esimd_simd<float, 4> gsc4,
                           esimd_simd<float, 4> gbi4,
                           esimd_simd<float, 4> usc4,
                           esimd_simd<float, 4> ubi4) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k = k_base + (sub << 6);
            const float gsc = gsc4[sub];
            const float gbi = gbi4[sub];
            const float usc = usc4[sub];
            const float ubi = ubi4[sub];

            esimd_simd<bf16, 64> x64 = esimd::block_load<bf16, 64>(token_x + k, props_x64);
            const esimd_simd<float, 32> xe = esimd::convert<float>(x64.template select<32, 2>(0).read());
            const esimd_simd<float, 32> xo = esimd::convert<float>(x64.template select<32, 2>(1).read());

            const esimd_simd<uint8_t, 32> gr = gwb.template select<32, 1>(sub * 32).read();
            const esimd_simd<float, 32> gwe = esimd::convert<float>(gr & uint8_t(0x0F)) * gsc + gbi;
            const esimd_simd<float, 32> gwo = esimd::convert<float>(gr >> uint8_t(4)) * gsc + gbi;
            g_acc += gwe * xe + gwo * xo;

            const esimd_simd<uint8_t, 32> ur = uwb.template select<32, 1>(sub * 32).read();
            const esimd_simd<float, 32> uwe = esimd::convert<float>(ur & uint8_t(0x0F)) * usc + ubi;
            const esimd_simd<float, 32> uwo = esimd::convert<float>(ur >> uint8_t(4)) * usc + ubi;
            u_acc += uwe * xe + uwo * xo;
        }
    };

    if (hidden == 2048) {
        constexpr esimd::properties props_p8{
            esimd::alignment<8>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        esimd_simd<bf16, 32> gs_all = esimd::block_load<bf16, 32>(gs_row, props_p8);
        esimd_simd<bf16, 32> gb_all = esimd::block_load<bf16, 32>(gb_row, props_p8);
        esimd_simd<bf16, 32> us_all = esimd::block_load<bf16, 32>(us_row, props_p8);
        esimd_simd<bf16, 32> ub_all = esimd::block_load<bf16, 32>(ub_row, props_p8);
        auto load_w256 = [&](const uint8_t* base, int blk) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 256> {
            auto u = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(base + (blk << 8)), props_w64);
            return u.template bit_cast_view<uint8_t>().read();
        };
        auto gw_cur = load_w256(gw_row, 0);
        auto uw_cur = load_w256(uw_row, 0);
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            auto gw_nxt = load_w256(gw_row, b + 1);
            auto uw_nxt = load_w256(uw_row, b + 1);
            const int g0 = b << 3;
            process_256(gw_cur.template select<128, 1>(0).read(),
                        uw_cur.template select<128, 1>(0).read(), b << 9,
                        esimd::convert<float>(gs_all.template select<4, 1>(g0).read()),
                        esimd::convert<float>(gb_all.template select<4, 1>(g0).read()),
                        esimd::convert<float>(us_all.template select<4, 1>(g0).read()),
                        esimd::convert<float>(ub_all.template select<4, 1>(g0).read()));
            process_256(gw_cur.template select<128, 1>(128).read(),
                        uw_cur.template select<128, 1>(128).read(), (b << 9) + 256,
                        esimd::convert<float>(gs_all.template select<4, 1>(g0 + 4).read()),
                        esimd::convert<float>(gb_all.template select<4, 1>(g0 + 4).read()),
                        esimd::convert<float>(us_all.template select<4, 1>(g0 + 4).read()),
                        esimd::convert<float>(ub_all.template select<4, 1>(g0 + 4).read()));
            gw_cur = gw_nxt;
            uw_cur = uw_nxt;
        }
        process_256(gw_cur.template select<128, 1>(0).read(),
                    uw_cur.template select<128, 1>(0).read(), 3 << 9,
                    esimd::convert<float>(gs_all.template select<4, 1>(24).read()),
                    esimd::convert<float>(gb_all.template select<4, 1>(24).read()),
                    esimd::convert<float>(us_all.template select<4, 1>(24).read()),
                    esimd::convert<float>(ub_all.template select<4, 1>(24).read()));
        process_256(gw_cur.template select<128, 1>(128).read(),
                    uw_cur.template select<128, 1>(128).read(), (3 << 9) + 256,
                    esimd::convert<float>(gs_all.template select<4, 1>(28).read()),
                    esimd::convert<float>(gb_all.template select<4, 1>(28).read()),
                    esimd::convert<float>(us_all.template select<4, 1>(28).read()),
                    esimd::convert<float>(ub_all.template select<4, 1>(28).read()));
    } else if ((hidden & 511) == 0) {
        const int num_blks = hidden >> 9; // 512 elems = 256B packed
        auto load_w256 = [&](const uint8_t* base, int blk) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 256> {
            auto u = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(base + (blk << 8)), props_w64);
            return u.template bit_cast_view<uint8_t>().read();
        };
        auto gw_cur = load_w256(gw_row, 0);
        auto uw_cur = load_w256(uw_row, 0);
        for (int b = 0; b < num_blks - 1; ++b) {
            auto gw_nxt = load_w256(gw_row, b + 1);
            auto uw_nxt = load_w256(uw_row, b + 1);
            const int g0 = b << 3;
            process_256(gw_cur.template select<128, 1>(0).read(),
                        uw_cur.template select<128, 1>(0).read(), b << 9,
                        load_bf16_4(gs_row + g0), load_bf16_4(gb_row + g0),
                        load_bf16_4(us_row + g0), load_bf16_4(ub_row + g0));
            process_256(gw_cur.template select<128, 1>(128).read(),
                        uw_cur.template select<128, 1>(128).read(), (b << 9) + 256,
                        load_bf16_4(gs_row + g0 + 4), load_bf16_4(gb_row + g0 + 4),
                        load_bf16_4(us_row + g0 + 4), load_bf16_4(ub_row + g0 + 4));
            gw_cur = gw_nxt;
            uw_cur = uw_nxt;
        }
        const int lb = num_blks - 1;
        const int lg0 = lb << 3;
        process_256(gw_cur.template select<128, 1>(0).read(),
                    uw_cur.template select<128, 1>(0).read(), lb << 9,
                    load_bf16_4(gs_row + lg0), load_bf16_4(gb_row + lg0),
                    load_bf16_4(us_row + lg0), load_bf16_4(ub_row + lg0));
        process_256(gw_cur.template select<128, 1>(128).read(),
                    uw_cur.template select<128, 1>(128).read(), (lb << 9) + 256,
                    load_bf16_4(gs_row + lg0 + 4), load_bf16_4(gb_row + lg0 + 4),
                    load_bf16_4(us_row + lg0 + 4), load_bf16_4(ub_row + lg0 + 4));
    } else {
        const int num_blks = hidden >> 8; // 256 elems = 128B packed
        auto load_w128 = [&](const uint8_t* base, int blk) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 128> {
            auto u = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(base + (blk << 7)), props_w64);
            return u.template bit_cast_view<uint8_t>().read();
        };
        auto gw_cur = load_w128(gw_row, 0);
        auto uw_cur = load_w128(uw_row, 0);
        for (int b = 0; b < num_blks - 1; ++b) {
            auto gw_nxt = load_w128(gw_row, b + 1);
            auto uw_nxt = load_w128(uw_row, b + 1);
            const int g0 = b << 2;
            process_256(gw_cur, uw_cur, b << 8,
                        load_bf16_4(gs_row + g0), load_bf16_4(gb_row + g0),
                        load_bf16_4(us_row + g0), load_bf16_4(ub_row + g0));
            gw_cur = gw_nxt;
            uw_cur = uw_nxt;
        }
        const int lb = num_blks - 1;
        const int lg0 = lb << 2;
        process_256(gw_cur, uw_cur, lb << 8,
                    load_bf16_4(gs_row + lg0), load_bf16_4(gb_row + lg0),
                    load_bf16_4(us_row + lg0), load_bf16_4(ub_row + lg0));
    }

    const float gsum = reduce_simd32(g_acc);
    const float usum = reduce_simd32(u_acc);
    const float sig = 1.0f / (1.0f + esimd::exp(-gsum));
    *out_elem = bf16((gsum * sig) * usum);
}

// Shared pure-ALU MLX 4-bit Down projection for 4 consecutive output rows (zero SLM!).
SYCL_ESIMD_FUNCTION inline void run_mlx4_down_quad(
    const MoeMlx4SlotDesc& slot,
    const bf16* in_h,
    float* out_dst,
    int row0,
    int intermediate) {
    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    const uint8_t* dw_base = reinterpret_cast<const uint8_t*>(slot.down_weight) +
                             static_cast<size_t>(row0) * (intermediate >> 1);
    const int half_k = intermediate >> 1;
    const int blocks_per_row = intermediate >> 6;
    const bf16* ds_base = slot.down_scales + static_cast<size_t>(row0) * blocks_per_row;
    const bf16* db_base = slot.down_biases + static_cast<size_t>(row0) * blocks_per_row;

    if (intermediate == 512) {
        constexpr esimd::properties props_p8{
            esimd::alignment<8>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        esimd_simd<float, 32> sc32 = esimd::convert<float>(esimd::block_load<bf16, 32>(ds_base, props_p8));
        esimd_simd<float, 32> bi32 = esimd::convert<float>(esimd::block_load<bf16, 32>(db_base, props_p8));

        // Load all 512 bf16 inputs once in 4 x 256B coalesced sends (32 GRFs).
        auto load_h128 = [&](int off) SYCL_ESIMD_FUNCTION -> esimd_simd<bf16, 128> {
            auto u = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(in_h + off), props_x64);
            return u.template bit_cast_view<bf16>().read();
        };
        esimd_simd<bf16, 128> h0 = load_h128(0);
        esimd_simd<bf16, 128> h1 = load_h128(128);
        esimd_simd<bf16, 128> h2 = load_h128(256);
        esimd_simd<bf16, 128> h3 = load_h128(384);

        auto load_row256 = [&](int r) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 256> {
            auto u = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(r) * 256), props_w64);
            return u.template bit_cast_view<uint8_t>().read();
        };

        auto eval_row = [&](esimd_simd<uint8_t, 256>& wr, int r) SYCL_ESIMD_FUNCTION -> float {
            const int sb = r * 8;
            esimd_simd<float, 32> acc(0.0f);
            auto step128 = [&](esimd_simd<bf16, 128>& hx, int pair_idx) SYCL_ESIMD_FUNCTION {
                const int g0 = pair_idx * 2;
                const int g1 = g0 + 1;
                const float s0 = sc32[sb + g0], z0 = bi32[sb + g0];
                const float s1 = sc32[sb + g1], z1 = bi32[sb + g1];
                esimd_simd<uint8_t, 32> b0 = wr.template select<32, 1>(g0 * 32).read();
                esimd_simd<uint8_t, 32> b1 = wr.template select<32, 1>(g1 * 32).read();
                acc += (esimd::convert<float>(b0 & uint8_t(0x0F)) * s0 + z0) *
                           esimd::convert<float>(hx.template select<32, 2>(0).read()) +
                       (esimd::convert<float>(b0 >> uint8_t(4)) * s0 + z0) *
                           esimd::convert<float>(hx.template select<32, 2>(1).read());
                acc += (esimd::convert<float>(b1 & uint8_t(0x0F)) * s1 + z1) *
                           esimd::convert<float>(hx.template select<32, 2>(64).read()) +
                       (esimd::convert<float>(b1 >> uint8_t(4)) * s1 + z1) *
                           esimd::convert<float>(hx.template select<32, 2>(65).read());
            };
            step128(h0, 0);
            step128(h1, 1);
            step128(h2, 2);
            step128(h3, 3);
            return reduce_simd32(acc);
        };

        esimd_simd<float, 4> out4;
        auto w_cur = load_row256(0);
        auto w_nxt = load_row256(1);
        out4[0] = eval_row(w_cur, 0);
        w_cur = load_row256(2);
        out4[1] = eval_row(w_nxt, 1);
        w_nxt = load_row256(3);
        out4[2] = eval_row(w_cur, 2);
        out4[3] = eval_row(w_nxt, 3);
        esimd::block_store<float, 4>(out_dst, out4);
        return;
    }

    esimd_simd<float, 32> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
    const int num_steps = intermediate >> 7; // 128 elems = 2 groups of 64 = 64B packed
    for (int s = 0; s < num_steps; ++s) {
        const int k_base = s << 7;
        esimd_simd<bf16, 64> x0_64 = esimd::block_load<bf16, 64>(in_h + k_base, props_x64);
        esimd_simd<bf16, 64> x1_64 = esimd::block_load<bf16, 64>(in_h + k_base + 64, props_x64);
        const esimd_simd<float, 32> x0e = esimd::convert<float>(x0_64.template select<32, 2>(0).read());
        const esimd_simd<float, 32> x0o = esimd::convert<float>(x0_64.template select<32, 2>(1).read());
        const esimd_simd<float, 32> x1e = esimd::convert<float>(x1_64.template select<32, 2>(0).read());
        const esimd_simd<float, 32> x1o = esimd::convert<float>(x1_64.template select<32, 2>(1).read());

        auto wu0 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(0) * half_k + (k_base >> 1)), props_w64);
        auto wu1 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(1) * half_k + (k_base >> 1)), props_w64);
        auto wu2 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(2) * half_k + (k_base >> 1)), props_w64);
        auto wu3 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(3) * half_k + (k_base >> 1)), props_w64);

        auto step_row = [&](esimd_simd<float, 32> cur_acc, size_t soff,
                            esimd_simd<uint32_t, 16> wu) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 32> {
            const float sc0 = static_cast<float>(ds_base[soff + 0]);
            const float bi0 = static_cast<float>(db_base[soff + 0]);
            const float sc1 = static_cast<float>(ds_base[soff + 1]);
            const float bi1 = static_cast<float>(db_base[soff + 1]);
            esimd_simd<uint8_t, 64> wb = wu.template bit_cast_view<uint8_t>().read();
            const esimd_simd<uint8_t, 32> b0 = wb.template select<32, 1>(0).read();
            const esimd_simd<uint8_t, 32> b1 = wb.template select<32, 1>(32).read();
            cur_acc += (esimd::convert<float>(b0 & uint8_t(0x0F)) * sc0 + bi0) * x0e +
                       (esimd::convert<float>(b0 >> uint8_t(4)) * sc0 + bi0) * x0o;
            cur_acc += (esimd::convert<float>(b1 & uint8_t(0x0F)) * sc1 + bi1) * x1e +
                       (esimd::convert<float>(b1 >> uint8_t(4)) * sc1 + bi1) * x1o;
            return cur_acc;
        };

        acc0 = step_row(acc0, static_cast<size_t>(0) * blocks_per_row + (s << 1), wu0);
        acc1 = step_row(acc1, static_cast<size_t>(1) * blocks_per_row + (s << 1), wu1);
        acc2 = step_row(acc2, static_cast<size_t>(2) * blocks_per_row + (s << 1), wu2);
        acc3 = step_row(acc3, static_cast<size_t>(3) * blocks_per_row + (s << 1), wu3);
    }

    esimd_simd<float, 4> out4;
    out4[0] = reduce_simd32(acc0);
    out4[1] = reduce_simd32(acc1);
    out4[2] = reduce_simd32(acc2);
    out4[3] = reduce_simd32(acc3);
    esimd::block_store<float, 4>(out_dst, out4);
}

struct EsimdMoeMlx4GateUpSwigluKernel {
    static constexpr int kWg = 32;

    const MoeMlx4SlotDesc* slots;
    const int* selected;
    const int* token_ids;
    const bf16* x;
    bf16* h;
    int num_experts;
    int hidden;
    int intermediate;
    int slot_capacity;
    int max_tokens;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int global_row = static_cast<int>(it.get_global_linear_id());
        const int total_rows = num_experts * intermediate;
        if (global_row >= total_rows) return;
        const int expert_idx = global_row / intermediate;
        const int row = global_row % intermediate;
        const int slot_idx = selected ? selected[expert_idx] : expert_idx;
        if (slot_idx < 0 || (slot_capacity > 0 && slot_idx >= slot_capacity)) return;
        const int token = token_ids ? token_ids[expert_idx] : 0;
        if (token < 0 || (max_tokens > 0 && token >= max_tokens)) return;
        const MoeMlx4SlotDesc slot = slots[slot_idx];
        if (!slot.gate_up_weight || !slot.gate_up_scales || !slot.gate_up_biases) return;
        run_mlx4_gate_up_row(slot, x + static_cast<size_t>(token) * hidden,
                             h + static_cast<size_t>(global_row), row, hidden, intermediate);
    }
};

struct EsimdMoeMlx4DownToRankF32Kernel {
    static constexpr int kWg = 32;

    const MoeMlx4SlotDesc* slots;
    const int* selected;
    const int* ranks;
    const int* token_ids;
    const bf16* h;
    float* down_acc;
    int num_experts;
    int top_k;
    int intermediate;
    int hidden;
    int slot_capacity;
    int max_tokens;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int row_quads_per_exp = hidden >> 2;
        const int global_quad = static_cast<int>(it.get_global_linear_id());
        if (global_quad >= num_experts * row_quads_per_exp) return;
        const int expert_idx = global_quad / row_quads_per_exp;
        const int row0 = (global_quad % row_quads_per_exp) << 2;
        const int slot_idx = selected ? selected[expert_idx] : expert_idx;
        if (slot_idx < 0 || (slot_capacity > 0 && slot_idx >= slot_capacity)) return;
        const int token = token_ids ? token_ids[expert_idx] : 0;
        if (token < 0 || (max_tokens > 0 && token >= max_tokens)) return;
        const int rank = ranks ? ranks[expert_idx] : expert_idx;
        if (rank < 0 || rank >= top_k) return;
        const MoeMlx4SlotDesc slot = slots[slot_idx];
        if (!slot.down_weight || !slot.down_scales || !slot.down_biases) return;
        float* dst = down_acc + (static_cast<size_t>(token) * top_k + rank) * hidden + row0;
        run_mlx4_down_quad(slot, h + static_cast<size_t>(expert_idx) * intermediate,
                           dst, row0, intermediate);
    }
};

struct EsimdMoeMlx4GateUpSwigluRoutedKernel {
    static constexpr int kWg = 32;

    const MoeMlx4SlotDesc* resident_slots;
    const int* layer_slot_map;
    const int* router_ids;
    const bf16* x;
    bf16* h;
    int num_tokens;
    int top_k;
    int hidden;
    int intermediate;
    int total_experts;
    int slot_capacity;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int wg_row0 = static_cast<int>(it.get_group(0)) * kWg;
        const int global_row = wg_row0 + lid;
        const int total_slots = num_tokens * top_k;
        const bool aligned_exp = ((intermediate & (kWg - 1)) == 0);
        const int expert_idx = aligned_exp ? (wg_row0 / intermediate) : (global_row / intermediate);
        if (expert_idx >= total_slots) return;
        const int exp_id = router_ids[expert_idx];
        if (exp_id < 0 || (total_experts > 0 && exp_id >= total_experts)) return;
        const int slot_idx = layer_slot_map[exp_id];
        if (slot_idx < 0 || (slot_capacity > 0 && slot_idx >= slot_capacity)) return;
        const int row = global_row - expert_idx * intermediate;
        const int token = expert_idx / top_k;
        const MoeMlx4SlotDesc slot = resident_slots[slot_idx];
        if (!slot.gate_up_weight || !slot.gate_up_scales || !slot.gate_up_biases) return;
        run_mlx4_gate_up_row(slot, x + static_cast<size_t>(token) * hidden,
                             h + static_cast<size_t>(global_row), row, hidden, intermediate);
    }
};

struct EsimdMoeMlx4DownToRankRoutedF32Kernel {
    static constexpr int kWg = 32;

    const MoeMlx4SlotDesc* resident_slots;
    const int* layer_slot_map;
    const int* router_ids;
    const bf16* h;
    float* down_acc;
    int num_tokens;
    int top_k;
    int intermediate;
    int hidden;
    int total_experts;
    int slot_capacity;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int row_quads_per_exp = hidden >> 2;
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int wg_quad0 = static_cast<int>(it.get_group(0)) * kWg;
        const int global_quad = wg_quad0 + lid;
        const int total_slots = num_tokens * top_k;
        const bool aligned_exp = ((row_quads_per_exp & (kWg - 1)) == 0);
        const int expert_idx = aligned_exp ? (wg_quad0 / row_quads_per_exp) : (global_quad / row_quads_per_exp);
        if (expert_idx >= total_slots) return;
        const int exp_id = router_ids[expert_idx];
        if (exp_id < 0 || (total_experts > 0 && exp_id >= total_experts)) return;
        const int slot_idx = layer_slot_map[exp_id];
        if (slot_idx < 0 || (slot_capacity > 0 && slot_idx >= slot_capacity)) return;
        const int row0 = (global_quad - expert_idx * row_quads_per_exp) << 2;
        const MoeMlx4SlotDesc slot = resident_slots[slot_idx];
        if (!slot.down_weight || !slot.down_scales || !slot.down_biases) return;
        float* dst = down_acc + static_cast<size_t>(expert_idx) * hidden + row0;
        run_mlx4_down_quad(slot, h + static_cast<size_t>(expert_idx) * intermediate,
                           dst, row0, intermediate);
    }
};

template <int StaticRows>
std::string append_hc_down_mlx4_l0_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* N, const uint8_t* w_down_packed, const bf16* s_down, const bf16* b_down,
    const bf16* w_inject, bf16* act, float* inj,
    int lowrank, int group_dim, int groups) {
    using K = EsimdHcDecodeDownInjectMlx4Kernel<StaticRows>;
    const std::string key = "esimd_hc_down_mlx4_r" + std::to_string(StaticRows);
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 10).ze_kernel;
    aurex::internal::set_ze_args(zk, "hc_down_mlx4 arg0", N, w_down_packed, s_down, b_down, w_inject, act, inj, lowrank, group_dim, groups);
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(hc_down_mlx4)");
    const uint32_t wgs = static_cast<uint32_t>(lowrank + (w_inject != nullptr ? groups : 0));
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(hc_down_mlx4)");
    return key;
}

template <int StaticRows, int Lowrank>
std::string append_hc_up_mlx4_l0_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* act, const uint8_t* w_up_packed, const bf16* s_up, const bf16* b_up,
    const bf16* N, bf16* x, int group_dim) {
    using K = EsimdHcDecodeUpMixMlx4Kernel<StaticRows, Lowrank>;
    const std::string key = "esimd_hc_up_mlx4_r" + std::to_string(StaticRows) + "_lr" + std::to_string(Lowrank);
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 7).ze_kernel;
    aurex::internal::set_ze_args(zk, "hc_up_mlx4 arg0", act, w_up_packed, s_up, b_up, N, x, group_dim);
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(hc_up_mlx4)");
    const uint32_t wgs = static_cast<uint32_t>((group_dim + K::kDimsPerWg - 1) / K::kDimsPerWg);
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(hc_up_mlx4)");
    return key;
}

} // namespace

void hc_decode_down_inject_mlx4_bf16(
    Context& ctx,
    const bf16* N,
    const void* w_down_packed,
    const bf16* s_down,
    const bf16* b_down,
    const bf16* w_inject,
    bf16* act,
    float* inj,
    int lowrank,
    int group_dim,
    int groups,
    int rows) {
    if (!N || !w_down_packed || !s_down || !b_down || !act ||
        (w_inject != nullptr && inj == nullptr) ||
        lowrank <= 0 || group_dim <= 0 || groups <= 0 || ((groups * group_dim) % 256) != 0 ||
        rows < 1 || rows > 4 ||
        ((reinterpret_cast<uintptr_t>(N) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(w_down_packed) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(s_down) & 7u) != 0) ||
        ((reinterpret_cast<uintptr_t>(b_down) & 7u) != 0) ||
        (w_inject != nullptr && ((reinterpret_cast<uintptr_t>(w_inject) & 63u) != 0))) {
        throw AurexException("hc_decode_down_inject_mlx4_bf16: invalid args or alignment");
    }
    const auto* wp = static_cast<const uint8_t*>(w_down_packed);
    const size_t wgs = static_cast<size_t>(lowrank + (w_inject != nullptr ? groups : 0));
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 8), sycl::range<1>(8));
    auto& q = ctx.sycl_queue();
    switch (rows) {
        case 1: q.parallel_for(ndr, EsimdHcDecodeDownInjectMlx4Kernel<1>{N, wp, s_down, b_down, w_inject, act, inj, lowrank, group_dim, groups}); break;
        case 2: q.parallel_for(ndr, EsimdHcDecodeDownInjectMlx4Kernel<2>{N, wp, s_down, b_down, w_inject, act, inj, lowrank, group_dim, groups}); break;
        case 3: q.parallel_for(ndr, EsimdHcDecodeDownInjectMlx4Kernel<3>{N, wp, s_down, b_down, w_inject, act, inj, lowrank, group_dim, groups}); break;
        case 4: q.parallel_for(ndr, EsimdHcDecodeDownInjectMlx4Kernel<4>{N, wp, s_down, b_down, w_inject, act, inj, lowrank, group_dim, groups}); break;
    }
}

sycl::event hc_decode_up_mix_mlx4_bf16(
    Context& ctx,
    const bf16* act,
    const void* w_up_packed,
    const bf16* s_up,
    const bf16* b_up,
    const bf16* N,
    bf16* x,
    int lowrank,
    int group_dim,
    int groups,
    int rows) {
    const bool up_aligned =
        ((reinterpret_cast<uintptr_t>(act) & 15u) == 0) &&
        (lowrank == 256
             ? (((reinterpret_cast<uintptr_t>(w_up_packed) & 63u) == 0) &&
                ((reinterpret_cast<uintptr_t>(s_up) & 7u) == 0) &&
                ((reinterpret_cast<uintptr_t>(b_up) & 7u) == 0))
             : ((reinterpret_cast<uintptr_t>(w_up_packed) & 15u) == 0));
    if (!act || !w_up_packed || !s_up || !b_up || !N || !x ||
        (lowrank != 256 && lowrank != 320) || groups != 4 || group_dim <= 0 ||
        rows < 1 || rows > 4 || !up_aligned) {
        throw AurexException("hc_decode_up_mix_mlx4_bf16: invalid args or alignment");
    }
    const auto* wp = static_cast<const uint8_t*>(w_up_packed);
    const size_t wgs = static_cast<size_t>((group_dim + 15) / 16);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32));
    auto& q = ctx.sycl_queue();
    if (lowrank == 256) {
        switch (rows) {
            case 1: return q.parallel_for(ndr, EsimdHcDecodeUpMixMlx4Kernel<1, 256>{act, wp, s_up, b_up, N, x, group_dim});
            case 2: return q.parallel_for(ndr, EsimdHcDecodeUpMixMlx4Kernel<2, 256>{act, wp, s_up, b_up, N, x, group_dim});
            case 3: return q.parallel_for(ndr, EsimdHcDecodeUpMixMlx4Kernel<3, 256>{act, wp, s_up, b_up, N, x, group_dim});
            case 4: return q.parallel_for(ndr, EsimdHcDecodeUpMixMlx4Kernel<4, 256>{act, wp, s_up, b_up, N, x, group_dim});
        }
    } else {
        switch (rows) {
            case 1: return q.parallel_for(ndr, EsimdHcDecodeUpMixMlx4Kernel<1, 320>{act, wp, s_up, b_up, N, x, group_dim});
            case 2: return q.parallel_for(ndr, EsimdHcDecodeUpMixMlx4Kernel<2, 320>{act, wp, s_up, b_up, N, x, group_dim});
            case 3: return q.parallel_for(ndr, EsimdHcDecodeUpMixMlx4Kernel<3, 320>{act, wp, s_up, b_up, N, x, group_dim});
            case 4: return q.parallel_for(ndr, EsimdHcDecodeUpMixMlx4Kernel<4, 320>{act, wp, s_up, b_up, N, x, group_dim});
        }
    }
    throw AurexException("hc_decode_up_mix_mlx4_bf16: unreachable");
}

sycl::event moe_mlx4_gate_up_swiglu_bf16(
    Context& ctx,
    const MoeMlx4SlotDesc* slots,
    const int* selected,
    const int* token_ids,
    const bf16* x,
    bf16* h,
    int num_experts,
    int hidden,
    int intermediate,
    const sycl::event* dep_event,
    int slot_capacity,
    int max_tokens) {
    if (!slots || !x || !h || num_experts <= 0 || hidden <= 0 || intermediate <= 0 ||
        (hidden % 256) != 0 || (intermediate % 32) != 0 ||
        slot_capacity < 0 || max_tokens < 0 ||
        ((reinterpret_cast<uintptr_t>(x) & 63u) != 0)) {
        throw AurexException("moe_mlx4_gate_up_swiglu_bf16: invalid args or alignment");
    }
    const size_t total_rows = static_cast<size_t>(num_experts) * intermediate;
    const size_t wgs = (total_rows + 31) / 32;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32));
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(ndr, EsimdMoeMlx4GateUpSwigluKernel{
            slots, selected, token_ids, x, h, num_experts, hidden, intermediate, slot_capacity, max_tokens});
    });
}

sycl::event moe_mlx4_down_to_rank_f32(
    Context& ctx,
    const MoeMlx4SlotDesc* slots,
    const int* selected,
    const int* ranks,
    const int* token_ids,
    const bf16* h,
    float* down_acc,
    int num_experts,
    int top_k,
    int intermediate,
    int hidden,
    const sycl::event* dep_event,
    int slot_capacity,
    int max_tokens) {
    if (!slots || !h || !down_acc || num_experts <= 0 || top_k <= 0 ||
        intermediate <= 0 || hidden <= 0 || (intermediate % 128) != 0 || (hidden % 128) != 0 ||
        slot_capacity < 0 || max_tokens < 0 ||
        ((reinterpret_cast<uintptr_t>(h) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(down_acc) & 15u) != 0)) {
        throw AurexException("moe_mlx4_down_to_rank_f32: invalid args or alignment");
    }
    const size_t total_quads = static_cast<size_t>(num_experts) * (hidden >> 2);
    const size_t wgs = (total_quads + 31) / 32;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32));
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(ndr, EsimdMoeMlx4DownToRankF32Kernel{
            slots, selected, ranks, token_ids, h, down_acc, num_experts, top_k, intermediate, hidden, slot_capacity, max_tokens});
    });
}

sycl::event moe_mlx4_gate_up_swiglu_routed_bf16(
    Context& ctx,
    const MoeMlx4SlotDesc* resident_slots,
    const int* layer_slot_map,
    const int* router_ids,
    const bf16* x,
    bf16* h,
    int num_tokens,
    int top_k,
    int hidden,
    int intermediate,
    int total_experts,
    int slot_capacity) {
    if (!resident_slots || !layer_slot_map || !router_ids || !x || !h ||
        num_tokens <= 0 || top_k <= 0 || hidden <= 0 || intermediate <= 0 ||
        (hidden % 256) != 0 || (intermediate % 32) != 0 ||
        total_experts < 0 || slot_capacity < 0 ||
        ((reinterpret_cast<uintptr_t>(x) & 63u) != 0)) {
        throw AurexException("moe_mlx4_gate_up_swiglu_routed_bf16: invalid args or alignment");
    }
    const size_t total_rows = static_cast<size_t>(num_tokens) * top_k * intermediate;
    const size_t wgs = (total_rows + 31) / 32;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32));
    return ctx.sycl_queue().parallel_for(ndr, EsimdMoeMlx4GateUpSwigluRoutedKernel{
        resident_slots, layer_slot_map, router_ids, x, h, num_tokens, top_k, hidden, intermediate, total_experts, slot_capacity});
}

sycl::event moe_mlx4_down_to_rank_routed_f32(
    Context& ctx,
    const MoeMlx4SlotDesc* resident_slots,
    const int* layer_slot_map,
    const int* router_ids,
    const bf16* h,
    float* down_acc,
    int num_tokens,
    int top_k,
    int intermediate,
    int hidden,
    int total_experts,
    int slot_capacity) {
    if (!resident_slots || !layer_slot_map || !router_ids || !h || !down_acc ||
        num_tokens <= 0 || top_k <= 0 || intermediate <= 0 || hidden <= 0 ||
        (intermediate % 128) != 0 || (hidden % 128) != 0 ||
        total_experts < 0 || slot_capacity < 0 ||
        ((reinterpret_cast<uintptr_t>(h) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(down_acc) & 15u) != 0)) {
        throw AurexException("moe_mlx4_down_to_rank_routed_f32: invalid args or alignment");
    }
    const size_t total_quads = static_cast<size_t>(num_tokens) * top_k * (hidden >> 2);
    const size_t wgs = (total_quads + 31) / 32;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32));
    return ctx.sycl_queue().parallel_for(ndr, EsimdMoeMlx4DownToRankRoutedF32Kernel{
        resident_slots, layer_slot_map, router_ids, h, down_acc, num_tokens, top_k, intermediate, hidden, total_experts, slot_capacity});
}

// =========================================================================
// 6b. Native compressed-tensors AWQ W4A16 (INT4 g128 offset-binary) MoE
//     Decode Kernels.  Dequantization is (q_store - 8) * scale, computed as
//     q_store * scale + (-8 * scale) with float bias.
// =========================================================================

SYCL_ESIMD_FUNCTION inline float awq_g128_bias(float s) {
    return -8.0f * s;
}

SYCL_ESIMD_FUNCTION inline void run_awq_g128_gate_up_row(
    const MoeAwqG128SlotDesc& slot,
    const bf16* token_x,
    bf16* out_elem,
    int row,
    int hidden,
    int intermediate) {
    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    const uint8_t* gu_base = reinterpret_cast<const uint8_t*>(slot.gate_up_weight);
    const int half_k = hidden >> 1;
    const int groups_per_row = hidden >> 7;
    const uint8_t* gw_row = gu_base + static_cast<size_t>(row) * half_k;
    const uint8_t* uw_row = gu_base + static_cast<size_t>(row + intermediate) * half_k;
    const bf16* gs_row = slot.gate_up_scales + static_cast<size_t>(row) * groups_per_row;
    const bf16* us_row = slot.gate_up_scales + static_cast<size_t>(row + intermediate) * groups_per_row;

    esimd_simd<float, 32> g_acc(0.0f);
    esimd_simd<float, 32> u_acc(0.0f);

    auto process_256 = [&](esimd_simd<uint8_t, 128> gwb,
                           esimd_simd<uint8_t, 128> uwb,
                           int k_base,
                           float gs0, float gs1,
                           float us0, float us1) SYCL_ESIMD_FUNCTION {
        const float gb0 = awq_g128_bias(gs0);
        const float gb1 = awq_g128_bias(gs1);
        const float ub0 = awq_g128_bias(us0);
        const float ub1 = awq_g128_bias(us1);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k = k_base + (sub << 6);
            const float gsc = (sub < 2) ? gs0 : gs1;
            const float gbi = (sub < 2) ? gb0 : gb1;
            const float usc = (sub < 2) ? us0 : us1;
            const float ubi = (sub < 2) ? ub0 : ub1;

            esimd_simd<bf16, 64> x64 = esimd::block_load<bf16, 64>(token_x + k, props_x64);
            const esimd_simd<float, 32> xe = esimd::convert<float>(x64.template select<32, 2>(0).read());
            const esimd_simd<float, 32> xo = esimd::convert<float>(x64.template select<32, 2>(1).read());

            const esimd_simd<uint8_t, 32> gr = gwb.template select<32, 1>(sub * 32).read();
            const esimd_simd<float, 32> gwe = esimd::convert<float>(gr & uint8_t(0x0F)) * gsc + gbi;
            const esimd_simd<float, 32> gwo = esimd::convert<float>(gr >> uint8_t(4)) * gsc + gbi;
            g_acc += gwe * xe + gwo * xo;

            const esimd_simd<uint8_t, 32> ur = uwb.template select<32, 1>(sub * 32).read();
            const esimd_simd<float, 32> uwe = esimd::convert<float>(ur & uint8_t(0x0F)) * usc + ubi;
            const esimd_simd<float, 32> uwo = esimd::convert<float>(ur >> uint8_t(4)) * usc + ubi;
            u_acc += uwe * xe + uwo * xo;
        }
    };

    if ((hidden & 511) == 0) {
        const int num_blks = hidden >> 9; // 512 weights = 256 B packed = 4 g128 scales
        auto load_w256 = [&](const uint8_t* base, int blk) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 256> {
            auto u = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(base + (blk << 8)), props_w64);
            return u.template bit_cast_view<uint8_t>().read();
        };
        for (int b = 0; b < num_blks; ++b) {
            auto gw_cur = load_w256(gw_row, b);
            auto uw_cur = load_w256(uw_row, b);
            const int g0 = b << 2;
            const float gs0 = static_cast<float>(gs_row[g0 + 0]);
            const float gs1 = static_cast<float>(gs_row[g0 + 1]);
            const float gs2 = static_cast<float>(gs_row[g0 + 2]);
            const float gs3 = static_cast<float>(gs_row[g0 + 3]);
            const float us0 = static_cast<float>(us_row[g0 + 0]);
            const float us1 = static_cast<float>(us_row[g0 + 1]);
            const float us2 = static_cast<float>(us_row[g0 + 2]);
            const float us3 = static_cast<float>(us_row[g0 + 3]);
            process_256(gw_cur.template select<128, 1>(0).read(),
                        uw_cur.template select<128, 1>(0).read(), b << 9,
                        gs0, gs1, us0, us1);
            process_256(gw_cur.template select<128, 1>(128).read(),
                        uw_cur.template select<128, 1>(128).read(), (b << 9) + 256,
                        gs2, gs3, us2, us3);
        }
    } else {
        const int num_blks = hidden >> 8; // 256 weights = 128 B packed = 2 g128 scales
        auto load_w128 = [&](const uint8_t* base, int blk) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 128> {
            auto u = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(base + (blk << 7)), props_w64);
            return u.template bit_cast_view<uint8_t>().read();
        };
        for (int b = 0; b < num_blks; ++b) {
            auto gw_cur = load_w128(gw_row, b);
            auto uw_cur = load_w128(uw_row, b);
            const int g0 = b << 1;
            process_256(gw_cur, uw_cur, b << 8,
                        static_cast<float>(gs_row[g0 + 0]),
                        static_cast<float>(gs_row[g0 + 1]),
                        static_cast<float>(us_row[g0 + 0]),
                        static_cast<float>(us_row[g0 + 1]));
        }
    }

    const float gsum = reduce_simd32(g_acc);
    const float usum = reduce_simd32(u_acc);
    const float sig = 1.0f / (1.0f + esimd::exp(-gsum));
    *out_elem = bf16((gsum * sig) * usum);
}

SYCL_ESIMD_FUNCTION inline void run_awq_g128_down_quad(
    const MoeAwqG128SlotDesc& slot,
    const bf16* in_h,
    float* out_dst,
    int row0,
    int intermediate) {
    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    const uint8_t* dw_base = reinterpret_cast<const uint8_t*>(slot.down_weight) +
                             static_cast<size_t>(row0) * (intermediate >> 1);
    const int half_k = intermediate >> 1;
    const int scale_groups_per_row = intermediate >> 7;
    const bf16* ds_base = slot.down_scales + static_cast<size_t>(row0) * scale_groups_per_row;

    if (intermediate == 512) {
        auto load_h128 = [&](int off) SYCL_ESIMD_FUNCTION -> esimd_simd<bf16, 128> {
            auto u = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(in_h + off), props_x64);
            return u.template bit_cast_view<bf16>().read();
        };
        esimd_simd<bf16, 128> h0 = load_h128(0);
        esimd_simd<bf16, 128> h1 = load_h128(128);
        esimd_simd<bf16, 128> h2 = load_h128(256);
        esimd_simd<bf16, 128> h3 = load_h128(384);

        auto load_row256 = [&](int r) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 256> {
            auto u = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(r) * 256), props_w64);
            return u.template bit_cast_view<uint8_t>().read();
        };

        auto eval_row = [&](esimd_simd<uint8_t, 256>& wr, int r) SYCL_ESIMD_FUNCTION -> float {
            const bf16* sr = ds_base + r * scale_groups_per_row;
            esimd_simd<float, 32> acc(0.0f);
            auto step128 = [&](esimd_simd<bf16, 128>& hx, int pair_idx, float s) SYCL_ESIMD_FUNCTION {
                const float z = awq_g128_bias(s);
                const int boff = pair_idx * 64;
                esimd_simd<uint8_t, 32> b0 = wr.template select<32, 1>(boff).read();
                esimd_simd<uint8_t, 32> b1 = wr.template select<32, 1>(boff + 32).read();
                acc += (esimd::convert<float>(b0 & uint8_t(0x0F)) * s + z) *
                           esimd::convert<float>(hx.template select<32, 2>(0).read()) +
                       (esimd::convert<float>(b0 >> uint8_t(4)) * s + z) *
                           esimd::convert<float>(hx.template select<32, 2>(1).read());
                acc += (esimd::convert<float>(b1 & uint8_t(0x0F)) * s + z) *
                           esimd::convert<float>(hx.template select<32, 2>(64).read()) +
                       (esimd::convert<float>(b1 >> uint8_t(4)) * s + z) *
                           esimd::convert<float>(hx.template select<32, 2>(65).read());
            };
            step128(h0, 0, static_cast<float>(sr[0]));
            step128(h1, 1, static_cast<float>(sr[1]));
            step128(h2, 2, static_cast<float>(sr[2]));
            step128(h3, 3, static_cast<float>(sr[3]));
            return reduce_simd32(acc);
        };

        esimd_simd<float, 4> out4;
        auto w_cur = load_row256(0);
        auto w_nxt = load_row256(1);
        out4[0] = eval_row(w_cur, 0);
        w_cur = load_row256(2);
        out4[1] = eval_row(w_nxt, 1);
        w_nxt = load_row256(3);
        out4[2] = eval_row(w_cur, 2);
        out4[3] = eval_row(w_nxt, 3);
        esimd::block_store<float, 4>(out_dst, out4);
        return;
    }

    esimd_simd<float, 32> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
    const int num_steps = intermediate >> 7;
    for (int s = 0; s < num_steps; ++s) {
        const int k_base = s << 7;
        esimd_simd<bf16, 64> x0_64 = esimd::block_load<bf16, 64>(in_h + k_base, props_x64);
        esimd_simd<bf16, 64> x1_64 = esimd::block_load<bf16, 64>(in_h + k_base + 64, props_x64);
        const esimd_simd<float, 32> x0e = esimd::convert<float>(x0_64.template select<32, 2>(0).read());
        const esimd_simd<float, 32> x0o = esimd::convert<float>(x0_64.template select<32, 2>(1).read());
        const esimd_simd<float, 32> x1e = esimd::convert<float>(x1_64.template select<32, 2>(0).read());
        const esimd_simd<float, 32> x1o = esimd::convert<float>(x1_64.template select<32, 2>(1).read());

        auto wu0 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(0) * half_k + (k_base >> 1)), props_w64);
        auto wu1 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(1) * half_k + (k_base >> 1)), props_w64);
        auto wu2 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(2) * half_k + (k_base >> 1)), props_w64);
        auto wu3 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(3) * half_k + (k_base >> 1)), props_w64);

        auto step_row = [&](esimd_simd<float, 32> cur_acc, size_t soff,
                            esimd_simd<uint32_t, 16> wu) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 32> {
            const float sc = static_cast<float>(ds_base[soff]);
            const float bi = awq_g128_bias(sc);
            esimd_simd<uint8_t, 64> wb = wu.template bit_cast_view<uint8_t>().read();
            const esimd_simd<uint8_t, 32> b0 = wb.template select<32, 1>(0).read();
            const esimd_simd<uint8_t, 32> b1 = wb.template select<32, 1>(32).read();
            cur_acc += (esimd::convert<float>(b0 & uint8_t(0x0F)) * sc + bi) * x0e +
                       (esimd::convert<float>(b0 >> uint8_t(4)) * sc + bi) * x0o;
            cur_acc += (esimd::convert<float>(b1 & uint8_t(0x0F)) * sc + bi) * x1e +
                       (esimd::convert<float>(b1 >> uint8_t(4)) * sc + bi) * x1o;
            return cur_acc;
        };

        acc0 = step_row(acc0, static_cast<size_t>(0) * scale_groups_per_row + s, wu0);
        acc1 = step_row(acc1, static_cast<size_t>(1) * scale_groups_per_row + s, wu1);
        acc2 = step_row(acc2, static_cast<size_t>(2) * scale_groups_per_row + s, wu2);
        acc3 = step_row(acc3, static_cast<size_t>(3) * scale_groups_per_row + s, wu3);
    }

    esimd_simd<float, 4> out4;
    out4[0] = reduce_simd32(acc0);
    out4[1] = reduce_simd32(acc1);
    out4[2] = reduce_simd32(acc2);
    out4[3] = reduce_simd32(acc3);
    esimd::block_store<float, 4>(out_dst, out4);
}

struct EsimdMoeAwqGateUpSwigluKernel {
    static constexpr int kWg = 32;

    const MoeAwqG128SlotDesc* slots;
    const int* selected;
    const int* token_ids;
    const bf16* x;
    bf16* h;
    int num_experts;
    int hidden;
    int intermediate;
    int slot_capacity;
    int max_tokens;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int global_row = static_cast<int>(it.get_global_linear_id());
        const int total_rows = num_experts * intermediate;
        if (global_row >= total_rows) return;
        const int expert_idx = global_row / intermediate;
        const int row = global_row % intermediate;
        const int slot_idx = selected ? selected[expert_idx] : expert_idx;
        if (slot_idx < 0 || (slot_capacity > 0 && slot_idx >= slot_capacity)) return;
        const int token = token_ids ? token_ids[expert_idx] : 0;
        if (token < 0 || (max_tokens > 0 && token >= max_tokens)) return;
        const MoeAwqG128SlotDesc slot = slots[slot_idx];
        if (!slot.gate_up_weight || !slot.gate_up_scales) return;
        run_awq_g128_gate_up_row(slot, x + static_cast<size_t>(token) * hidden,
                                 h + static_cast<size_t>(global_row), row, hidden, intermediate);
    }
};

struct EsimdMoeAwqDownToRankF32Kernel {
    static constexpr int kWg = 32;

    const MoeAwqG128SlotDesc* slots;
    const int* selected;
    const int* ranks;
    const int* token_ids;
    const bf16* h;
    float* down_acc;
    int num_experts;
    int top_k;
    int intermediate;
    int hidden;
    int slot_capacity;
    int max_tokens;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int row_quads_per_exp = hidden >> 2;
        const int global_quad = static_cast<int>(it.get_global_linear_id());
        if (global_quad >= num_experts * row_quads_per_exp) return;
        const int expert_idx = global_quad / row_quads_per_exp;
        const int row0 = (global_quad % row_quads_per_exp) << 2;
        const int slot_idx = selected ? selected[expert_idx] : expert_idx;
        if (slot_idx < 0 || (slot_capacity > 0 && slot_idx >= slot_capacity)) return;
        const int token = token_ids ? token_ids[expert_idx] : 0;
        if (token < 0 || (max_tokens > 0 && token >= max_tokens)) return;
        const int rank = ranks ? ranks[expert_idx] : expert_idx;
        if (rank < 0 || rank >= top_k) return;
        const MoeAwqG128SlotDesc slot = slots[slot_idx];
        if (!slot.down_weight || !slot.down_scales) return;
        float* dst = down_acc + (static_cast<size_t>(token) * top_k + rank) * hidden + row0;
        run_awq_g128_down_quad(slot, h + static_cast<size_t>(expert_idx) * intermediate,
                               dst, row0, intermediate);
    }
};

struct EsimdMoeAwqGateUpSwigluRoutedKernel {
    static constexpr int kWg = 32;

    const MoeAwqG128SlotDesc* resident_slots;
    const int* layer_slot_map;
    const int* router_ids;
    const bf16* x;
    bf16* h;
    int num_tokens;
    int top_k;
    int hidden;
    int intermediate;
    int total_experts;
    int slot_capacity;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int wg_row0 = static_cast<int>(it.get_group(0)) * kWg;
        const int global_row = wg_row0 + lid;
        const int total_slots = num_tokens * top_k;
        const bool aligned_exp = ((intermediate & (kWg - 1)) == 0);
        const int expert_idx = aligned_exp ? (wg_row0 / intermediate) : (global_row / intermediate);
        if (expert_idx >= total_slots) return;
        const int exp_id = router_ids[expert_idx];
        if (exp_id < 0 || (total_experts > 0 && exp_id >= total_experts)) return;
        const int slot_idx = layer_slot_map[exp_id];
        if (slot_idx < 0 || (slot_capacity > 0 && slot_idx >= slot_capacity)) return;
        const int row = global_row - expert_idx * intermediate;
        const int token = expert_idx / top_k;
        const MoeAwqG128SlotDesc slot = resident_slots[slot_idx];
        if (!slot.gate_up_weight || !slot.gate_up_scales) return;
        run_awq_g128_gate_up_row(slot, x + static_cast<size_t>(token) * hidden,
                                 h + static_cast<size_t>(global_row), row, hidden, intermediate);
    }
};

struct EsimdMoeAwqDownToRankRoutedF32Kernel {
    static constexpr int kWg = 32;

    const MoeAwqG128SlotDesc* resident_slots;
    const int* layer_slot_map;
    const int* router_ids;
    const bf16* h;
    float* down_acc;
    int num_tokens;
    int top_k;
    int intermediate;
    int hidden;
    int total_experts;
    int slot_capacity;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int row_quads_per_exp = hidden >> 2;
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int wg_quad0 = static_cast<int>(it.get_group(0)) * kWg;
        const int global_quad = wg_quad0 + lid;
        const int total_slots = num_tokens * top_k;
        const bool aligned_exp = ((row_quads_per_exp & (kWg - 1)) == 0);
        const int expert_idx = aligned_exp ? (wg_quad0 / row_quads_per_exp) : (global_quad / row_quads_per_exp);
        if (expert_idx >= total_slots) return;
        const int exp_id = router_ids[expert_idx];
        if (exp_id < 0 || (total_experts > 0 && exp_id >= total_experts)) return;
        const int slot_idx = layer_slot_map[exp_id];
        if (slot_idx < 0 || (slot_capacity > 0 && slot_idx >= slot_capacity)) return;
        const int row0 = (global_quad - expert_idx * row_quads_per_exp) << 2;
        const MoeAwqG128SlotDesc slot = resident_slots[slot_idx];
        if (!slot.down_weight || !slot.down_scales) return;
        float* dst = down_acc + static_cast<size_t>(expert_idx) * hidden + row0;
        run_awq_g128_down_quad(slot, h + static_cast<size_t>(expert_idx) * intermediate,
                               dst, row0, intermediate);
    }
};

sycl::event moe_awq_gate_up_swiglu_bf16(
    Context& ctx,
    const MoeAwqG128SlotDesc* slots,
    const int* selected,
    const int* token_ids,
    const bf16* x,
    bf16* h,
    int num_experts,
    int hidden,
    int intermediate,
    const sycl::event* dep_event,
    int slot_capacity,
    int max_tokens) {
    if (!slots || !x || !h || num_experts <= 0 || hidden <= 0 || intermediate <= 0 ||
        (hidden % 256) != 0 || (intermediate % 32) != 0 ||
        (hidden % 128) != 0 || (intermediate % 128) != 0 ||
        slot_capacity < 0 || max_tokens < 0 ||
        ((reinterpret_cast<uintptr_t>(x) & 63u) != 0)) {
        throw AurexException("moe_awq_gate_up_swiglu_bf16: invalid args or alignment");
    }
    const size_t total_rows = static_cast<size_t>(num_experts) * intermediate;
    const size_t wgs = (total_rows + 31) / 32;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32));
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(ndr, EsimdMoeAwqGateUpSwigluKernel{
            slots, selected, token_ids, x, h, num_experts, hidden, intermediate, slot_capacity, max_tokens});
    });
}

sycl::event moe_awq_down_to_rank_f32(
    Context& ctx,
    const MoeAwqG128SlotDesc* slots,
    const int* selected,
    const int* ranks,
    const int* token_ids,
    const bf16* h,
    float* down_acc,
    int num_experts,
    int top_k,
    int intermediate,
    int hidden,
    const sycl::event* dep_event,
    int slot_capacity,
    int max_tokens) {
    if (!slots || !h || !down_acc || num_experts <= 0 || top_k <= 0 ||
        intermediate <= 0 || hidden <= 0 || (intermediate % 128) != 0 || (hidden % 128) != 0 ||
        slot_capacity < 0 || max_tokens < 0 ||
        ((reinterpret_cast<uintptr_t>(h) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(down_acc) & 15u) != 0)) {
        throw AurexException("moe_awq_down_to_rank_f32: invalid args or alignment");
    }
    const size_t total_quads = static_cast<size_t>(num_experts) * (hidden >> 2);
    const size_t wgs = (total_quads + 31) / 32;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32));
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(ndr, EsimdMoeAwqDownToRankF32Kernel{
            slots, selected, ranks, token_ids, h, down_acc, num_experts, top_k, intermediate, hidden, slot_capacity, max_tokens});
    });
}

sycl::event moe_awq_gate_up_swiglu_routed_bf16(
    Context& ctx,
    const MoeAwqG128SlotDesc* resident_slots,
    const int* layer_slot_map,
    const int* router_ids,
    const bf16* x,
    bf16* h,
    int num_tokens,
    int top_k,
    int hidden,
    int intermediate,
    int total_experts,
    int slot_capacity) {
    if (!resident_slots || !layer_slot_map || !router_ids || !x || !h ||
        num_tokens <= 0 || top_k <= 0 || hidden <= 0 || intermediate <= 0 ||
        (hidden % 256) != 0 || (intermediate % 32) != 0 ||
        (hidden % 128) != 0 || (intermediate % 128) != 0 ||
        total_experts < 0 || slot_capacity < 0 ||
        ((reinterpret_cast<uintptr_t>(x) & 63u) != 0)) {
        throw AurexException("moe_awq_gate_up_swiglu_routed_bf16: invalid args or alignment");
    }
    const size_t total_rows = static_cast<size_t>(num_tokens) * top_k * intermediate;
    const size_t wgs = (total_rows + 31) / 32;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32));
    return ctx.sycl_queue().parallel_for(ndr, EsimdMoeAwqGateUpSwigluRoutedKernel{
        resident_slots, layer_slot_map, router_ids, x, h, num_tokens, top_k, hidden, intermediate, total_experts, slot_capacity});
}

sycl::event moe_awq_down_to_rank_routed_f32(
    Context& ctx,
    const MoeAwqG128SlotDesc* resident_slots,
    const int* layer_slot_map,
    const int* router_ids,
    const bf16* h,
    float* down_acc,
    int num_tokens,
    int top_k,
    int intermediate,
    int hidden,
    int total_experts,
    int slot_capacity) {
    if (!resident_slots || !layer_slot_map || !router_ids || !h || !down_acc ||
        num_tokens <= 0 || top_k <= 0 || intermediate <= 0 || hidden <= 0 ||
        (intermediate % 128) != 0 || (hidden % 128) != 0 ||
        total_experts < 0 || slot_capacity < 0 ||
        ((reinterpret_cast<uintptr_t>(h) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(down_acc) & 15u) != 0)) {
        throw AurexException("moe_awq_down_to_rank_routed_f32: invalid args or alignment");
    }
    const size_t total_quads = static_cast<size_t>(num_tokens) * top_k * (hidden >> 2);
    const size_t wgs = (total_quads + 31) / 32;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32));
    return ctx.sycl_queue().parallel_for(ndr, EsimdMoeAwqDownToRankRoutedF32Kernel{
        resident_slots, layer_slot_map, router_ids, h, down_acc, num_tokens, top_k, intermediate, hidden, total_experts, slot_capacity});
}

// =========================================================================
// 7. Online-Dequant MLX 4-bit Grouped XMX Prefill MoE Kernels (GRF256, 12 KB SLM)
//    Zero BF16 dequantization buffer: reads packed MLX4 weights + BF16 scales/biases
//    directly from MoeMlx4SlotDesc[num_experts] and stages VNNI BF16 into 12 KB SLM.
// =========================================================================

// Shared online-dequant MLX4 grouped XMX body:
//   - IsSwiglu == true : BM=64, OutBN=64 (64 Gate + 64 Up = 128 cols), BK=64, BF16 SwiGLU Out[rows, I]
//   - IsSwiglu == false: BM=64, BN=128 (Down projection), BK=64, F32 Out[rows, N]
template <bool IsSwiglu, bool AwqG128, typename SlotT>
SYCL_ESIMD_FUNCTION inline void esimd_grouped_mlx4_xmx_body(
    sycl::nd_item<1> it,
    const bf16* A,
    const SlotT* slots,
    const int32_t* offsets,
    void* Out_ptr,
    int num_experts,
    int total_tokens,
    int OutDim,
    int K) {
    constexpr int kBM = 64;
    constexpr int kTileOut = IsSwiglu ? 64 : 128;
    constexpr int kDpasK = 16;
    constexpr int kBNtiles = 16;                         // 16 x 8 = 128 weight rows
    constexpr int kBOpBytes = 256;                       // 16 * 8 * 2 B
    constexpr int kABufBytes = kBM * kDpasK * 2;         // 2048 B
    constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 4096 B
    constexpr int kStageBytes = kABufBytes + kBBufBytes; // 6144 B
    constexpr int kSlmBytes = 2 * kStageBytes;           // 12288 B (12 KB)

    esimd::slm_init<kSlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id()); // 0..31
    const int grid_n = OutDim / kTileOut;
    const int max_m_tiles = (total_tokens / kBM) + num_experts;
    const int m_tile_idx = gid / grid_n;
    const int bn = gid - m_tile_idx * grid_n;
    if (m_tile_idx >= max_m_tiles) return;

    int tile_acc = 0;
    int expert_id = -1;
    int local_bm = 0;
    int e_start = 0;
    int e_end = 0;
    for (int e = 0; e < num_experts; ++e) {
        int s = offsets[e];
        int t = offsets[e + 1];
        if (s < 0) s = 0;
        if (s > total_tokens) s = total_tokens;
        if (t < s) t = s;
        if (t > total_tokens) t = total_tokens;
        const int cnt = t - s;
        const int tiles = (cnt > 0) ? ((cnt + kBM - 1) / kBM) : 0;
        if (m_tile_idx < tile_acc + tiles) {
            expert_id = e;
            local_bm = m_tile_idx - tile_acc;
            e_start = s;
            e_end = t;
            break;
        }
        tile_acc += tiles;
    }
    if (expert_id < 0) return;

    const int row_base = e_start + local_bm * kBM;
    const int n_base = bn * kTileOut;
    const int nk = K >> 6; // 64-element XMX K tile

    const SlotT slot = slots[expert_id];
    const uint32_t* w_base = IsSwiglu ? slot.gate_up_weight : slot.down_weight;
    const bf16* s_base = IsSwiglu ? slot.gate_up_scales : slot.down_scales;
    const bf16* b_base = nullptr;
    if constexpr (!AwqG128) {
        b_base = IsSwiglu ? slot.gate_up_biases : slot.down_biases;
    }
    if (!w_base || !s_base || (!AwqG128 && !b_base)) return;

    const int tid_m = tid >> 3;    // 0..3 (each owns 16 rows = 2 M-blocks)
    const int tid_n = tid & 7;     // 0..7
    const int lane_half = tid & 1; // 0..1
    const int a_read_off0 = tid_m * 512 + lane_half * 128;
    const int a_read_off1 = a_read_off0 + 256;

    const int b_ntile = tid >> 1;  // 0..15
    const int b_half = tid & 1;    // 0..1
    int b_col0 = 0;
    if constexpr (IsSwiglu) {
        const int b_is_up = b_ntile >> 3;
        const int b_sub = b_ntile & 7;
        b_col0 = (b_is_up ? OutDim : 0) + n_base + b_sub * 8 + b_half * 4;
    } else {
        b_col0 = n_base + b_ntile * 8 + b_half * 4;
    }
    const int b_slm_tile_base = kABufBytes + b_ntile * kBOpBytes + b_half * 16;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t w_word_stride = static_cast<size_t>(K >> 3); // 4-bit: K/8 u32 per row
    const size_t num_groups = static_cast<size_t>(AwqG128 ? (K >> 7) : nk);

    const uint16_t* a_u16 = reinterpret_cast<const uint16_t*>(A);
    const int r0 = row_base + tid * 2;
    const int r1 = r0 + 1;
    const bool r0_ok = (r0 < e_end);
    const bool r1_ok = (r1 < e_end);
    const uint16_t* a_ptr0 = a_u16 + static_cast<size_t>(r0) * k_stride;
    const uint16_t* a_ptr1 = a_u16 + static_cast<size_t>(r1) * k_stride;

    const uint32_t* w_ptr0 = w_base + static_cast<size_t>(b_col0 + 0) * w_word_stride;
    const uint32_t* w_ptr1 = w_base + static_cast<size_t>(b_col0 + 1) * w_word_stride;
    const uint32_t* w_ptr2 = w_base + static_cast<size_t>(b_col0 + 2) * w_word_stride;
    const uint32_t* w_ptr3 = w_base + static_cast<size_t>(b_col0 + 3) * w_word_stride;

    const size_t p_row0 = static_cast<size_t>(b_col0 + 0) * num_groups;
    const size_t p_row1 = static_cast<size_t>(b_col0 + 1) * num_groups;
    const size_t p_row2 = static_cast<size_t>(b_col0 + 2) * num_groups;
    const size_t p_row3 = static_cast<size_t>(b_col0 + 3) * num_groups;

    constexpr esimd::properties props_a16{
        esimd::alignment<16>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_w32{
        esimd::alignment<32>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    esimd_simd<uint16_t, 64> a0, a1, na0, na1;
    esimd_simd<uint32_t, 8> w0, w1, w2, w3, nw0, nw1, nw2, nw3;
    float sc0, sc1, sc2, sc3, nsc0, nsc1, nsc2, nsc3;
    float bi0, bi1, bi2, bi3, nbi0, nbi1, nbi2, nbi3;

    auto load_a = [&](int kt, esimd_simd<uint16_t, 64>& d0, esimd_simd<uint16_t, 64>& d1) SYCL_ESIMD_FUNCTION {
        const size_t k_off = static_cast<size_t>(kt) << 6;
        d0 = r0_ok ? esimd::block_load<uint16_t, 64>(a_ptr0 + k_off, props_a16) : esimd_simd<uint16_t, 64>(0);
        d1 = r1_ok ? esimd::block_load<uint16_t, 64>(a_ptr1 + k_off, props_a16) : esimd_simd<uint16_t, 64>(0);
    };

    auto load_w = [&](int kt,
                      esimd_simd<uint32_t, 8>& d0, esimd_simd<uint32_t, 8>& d1,
                      esimd_simd<uint32_t, 8>& d2, esimd_simd<uint32_t, 8>& d3,
                      float& c0, float& c1, float& c2, float& c3,
                      float& z0, float& z1, float& z2, float& z3) SYCL_ESIMD_FUNCTION {
        const size_t w_off = static_cast<size_t>(kt) << 3;
        d0 = esimd::block_load<uint32_t, 8>(w_ptr0 + w_off, props_w32);
        d1 = esimd::block_load<uint32_t, 8>(w_ptr1 + w_off, props_w32);
        d2 = esimd::block_load<uint32_t, 8>(w_ptr2 + w_off, props_w32);
        d3 = esimd::block_load<uint32_t, 8>(w_ptr3 + w_off, props_w32);
        const int sg = AwqG128 ? (kt >> 1) : kt;
        c0 = static_cast<float>(s_base[p_row0 + sg]);
        c1 = static_cast<float>(s_base[p_row1 + sg]);
        c2 = static_cast<float>(s_base[p_row2 + sg]);
        c3 = static_cast<float>(s_base[p_row3 + sg]);
        if constexpr (AwqG128) {
            z0 = awq_g128_bias(c0);
            z1 = awq_g128_bias(c1);
            z2 = awq_g128_bias(c2);
            z3 = awq_g128_bias(c3);
        } else {
            z0 = static_cast<float>(b_base[p_row0 + kt]);
            z1 = static_cast<float>(b_base[p_row1 + kt]);
            z2 = static_cast<float>(b_base[p_row2 + kt]);
            z3 = static_cast<float>(b_base[p_row3 + kt]);
        }
    };

    auto store_k16 = [&](int buf, auto ks_c) SYCL_ESIMD_FUNCTION {
        constexpr int ks = ks_c.value;
        const int base = buf * kStageBytes;
        const int ak_off = ks * 16;
        esimd_simd<uint16_t, 32> ak;
        ak.template select<16, 1>(0)  = a0.template select<16, 1>(ak_off);
        ak.template select<16, 1>(16) = a1.template select<16, 1>(ak_off);
        esimd::slm_block_store<uint16_t, 32>(base + tid * 64, ak);

        constexpr int wb_off = ks * 8;
        auto b0 = w0.template bit_cast_view<uint8_t>();
        auto b1 = w1.template bit_cast_view<uint8_t>();
        auto b2 = w2.template bit_cast_view<uint8_t>();
        auto b3 = w3.template bit_cast_view<uint8_t>();
        esimd_simd<uint8_t, 32> raw32;
        raw32.template select<8, 1>(0)  = b0.template select<8, 1>(wb_off);
        raw32.template select<8, 1>(8)  = b1.template select<8, 1>(wb_off);
        raw32.template select<8, 1>(16) = b2.template select<8, 1>(wb_off);
        raw32.template select<8, 1>(24) = b3.template select<8, 1>(wb_off);
        esimd_simd<uint32_t, 32> p32 =
            dequant_mlx4_32bytes_to_bf16_pairs(raw32, sc0, sc1, sc2, sc3, bi0, bi1, bi2, bi3);
        const int b_slm = base + b_slm_tile_base;
#pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
            esimd_simd<uint32_t, 4> four = p32.template select<4, 8>(kp).read();
            esimd::slm_block_store<uint32_t, 4>(b_slm + kp * 32, four);
        }
    };

    esimd_simd<float, 64> acc00(0.0f), acc10(0.0f), acc01(0.0f), acc11(0.0f);
    esimd_simd<bf16, 64> sa0, sa1;
    esimd_simd<bf16, 128> sb0, sb1;

    const int sb0_off = kABufBytes + (IsSwiglu ? tid_n : (tid_n * 2)) * kBOpBytes;
    const int sb1_off = kABufBytes + (IsSwiglu ? (8 + tid_n) : (tid_n * 2 + 1)) * kBOpBytes;

    auto load_slm_ops = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int base = buf * kStageBytes;
        sa0 = esimd::slm_block_load<bf16, 64>(base + a_read_off0);
        sa1 = esimd::slm_block_load<bf16, 64>(base + a_read_off1);
        sb0 = esimd::slm_block_load<bf16, 128>(base + sb0_off);
        sb1 = esimd::slm_block_load<bf16, 128>(base + sb1_off);
    };

    auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
        acc00 = esimd::xmx::dpasw<8, 8, float>(acc00, sb0, sa0);
        acc10 = esimd::xmx::dpasw<8, 8, float>(acc10, sb0, sa1);
        acc01 = esimd::xmx::dpasw<8, 8, float>(acc01, sb1, sa0);
        acc11 = esimd::xmx::dpasw<8, 8, float>(acc11, sb1, sa1);
    };

    load_a(0, a0, a1);
    load_w(0, w0, w1, w2, w3, sc0, sc1, sc2, sc3, bi0, bi1, bi2, bi3);
    store_k16(0, std::integral_constant<int, 0>{});
    mlx_slm_fence_group();
    esimd::barrier();
    load_slm_ops(0);
    store_k16(1, std::integral_constant<int, 1>{});
    mlx_slm_fence_group();
    mlx_sbar_signal();

    for (int kt = 0; kt < nk; ++kt) {
        compute_ops();
        if (kt + 1 < nk) load_a(kt + 1, na0, na1);
        mlx_sbar_wait();
        load_slm_ops(1);
        store_k16(0, std::integral_constant<int, 2>{});
        mlx_slm_fence_group();
        mlx_sbar_signal();

        compute_ops();
        if (kt + 1 < nk) load_w(kt + 1, nw0, nw1, nw2, nw3, nsc0, nsc1, nsc2, nsc3, nbi0, nbi1, nbi2, nbi3);
        mlx_sbar_wait();
        load_slm_ops(0);
        store_k16(1, std::integral_constant<int, 3>{});
        mlx_slm_fence_group();
        mlx_sbar_signal();

        compute_ops();
        if (kt + 1 < nk) {
            a0 = na0; a1 = na1;
            w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
            sc0 = nsc0; sc1 = nsc1; sc2 = nsc2; sc3 = nsc3;
            bi0 = nbi0; bi1 = nbi1; bi2 = nbi2; bi3 = nbi3;
        }
        mlx_sbar_wait();
        load_slm_ops(1);
        if (kt + 1 < nk) {
            store_k16(0, std::integral_constant<int, 0>{});
            mlx_slm_fence_group();
            mlx_sbar_signal();
            compute_ops();
            mlx_sbar_wait();
            load_slm_ops(0);
            store_k16(1, std::integral_constant<int, 1>{});
            mlx_slm_fence_group();
            mlx_sbar_signal();
        } else {
            compute_ops();
        }
    }

    const int out_row0 = row_base + tid_m * 16;
    if constexpr (IsSwiglu) {
        bf16* Out = static_cast<bf16*>(Out_ptr);
        const int col0 = n_base + tid_n * 8;
        constexpr esimd::properties props_st16{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::write_back>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};
        auto write_swiglu8 = [&](int r_base, esimd_simd<float, 64>& cg, esimd_simd<float, 64>& cu) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int r = r_base + m;
                if (r >= e_end) continue;
                esimd_simd<float, 8> g = cg.template select<8, 1>(m * 8).read();
                esimd_simd<float, 8> u = cu.template select<8, 1>(m * 8).read();
                esimd_simd<float, 8> sw = (g * esimd::inv(1.0f + esimd::exp(-g))) * u;
                esimd::block_store<bf16, 8>(
                    Out + static_cast<size_t>(r) * OutDim + col0,
                    esimd::convert<bf16>(sw), props_st16);
            }
        };
        write_swiglu8(out_row0,     acc00, acc01);
        write_swiglu8(out_row0 + 8, acc10, acc11);
    } else {
        float* Out = static_cast<float*>(Out_ptr);
        const int col0 = n_base + tid_n * 16;
        constexpr esimd::properties props_st64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::write_back>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};
        auto write_f32_16 = [&](int r_base, esimd_simd<float, 64>& c0, esimd_simd<float, 64>& c1) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int r = r_base + m;
                if (r >= e_end) continue;
                esimd_simd<float, 16> out16;
                out16.template select<8, 1>(0) = c0.template select<8, 1>(m * 8).read();
                out16.template select<8, 1>(8) = c1.template select<8, 1>(m * 8).read();
                esimd::block_store<float, 16>(
                    Out + static_cast<size_t>(r) * OutDim + col0, out16, props_st64);
            }
        };
        write_f32_16(out_row0,     acc00, acc01);
        write_f32_16(out_row0 + 8, acc10, acc11);
    }
}

struct EsimdGroupedSwigluGemmMlx4Kernel {
    const bf16* A;
    const MoeMlx4SlotDesc* slots;
    const int32_t* offsets;
    bf16* Out;
    int num_experts;
    int total_tokens;
    int I;
    int K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_grouped_mlx4_xmx_body<true, false, MoeMlx4SlotDesc>(it, A, slots, offsets, Out, num_experts, total_tokens, I, K);
    }
};

struct EsimdGroupedGemmMlx4DownF32Kernel {
    const bf16* A;
    const MoeMlx4SlotDesc* slots;
    const int32_t* offsets;
    float* Out;
    int num_experts;
    int total_tokens;
    int N;
    int K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_grouped_mlx4_xmx_body<false, false, MoeMlx4SlotDesc>(it, A, slots, offsets, Out, num_experts, total_tokens, N, K);
    }
};

sycl::event grouped_swiglu_gemm_mlx4_bf16(
    Context& ctx,
    const bf16* A,
    const MoeMlx4SlotDesc* slots,
    const int32_t* offsets,
    bf16* Out,
    int num_experts,
    int total_tokens,
    int I,
    int K,
    const sycl::event* dep_event) {
    if (!A || !slots || !offsets || !Out || num_experts <= 0 || total_tokens <= 0 ||
        I <= 0 || (I & 63) != 0 || K <= 0 || (K & 63) != 0 ||
        ((reinterpret_cast<uintptr_t>(A) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(Out) & 15u) != 0)) {
        throw AurexException("grouped_swiglu_gemm_mlx4_bf16: invalid args or alignment");
    }
    const size_t grid_n = static_cast<size_t>(I / 64);
    const size_t max_m_tiles = static_cast<size_t>(total_tokens / 64) + static_cast<size_t>(num_experts);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(max_m_tiles * grid_n * 32), sycl::range<1>(32));
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(ndr, EsimdGroupedSwigluGemmMlx4Kernel{
            A, slots, offsets, Out, num_experts, total_tokens, I, K});
    });
}

sycl::event grouped_gemm_mlx4_down_f32(
    Context& ctx,
    const bf16* A,
    const MoeMlx4SlotDesc* slots,
    const int32_t* offsets,
    float* Out,
    int num_experts,
    int total_tokens,
    int N,
    int K,
    const sycl::event* dep_event) {
    if (!A || !slots || !offsets || !Out || num_experts <= 0 || total_tokens <= 0 ||
        N <= 0 || (N & 127) != 0 || K <= 0 || (K & 63) != 0 ||
        ((reinterpret_cast<uintptr_t>(A) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(Out) & 63u) != 0)) {
        throw AurexException("grouped_gemm_mlx4_down_f32: invalid args or alignment");
    }
    const size_t grid_n = static_cast<size_t>(N / 128);
    const size_t max_m_tiles = static_cast<size_t>(total_tokens / 64) + static_cast<size_t>(num_experts);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(max_m_tiles * grid_n * 32), sycl::range<1>(32));
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(ndr, EsimdGroupedGemmMlx4DownF32Kernel{
            A, slots, offsets, Out, num_experts, total_tokens, N, K});
    });
}

struct EsimdGroupedSwigluGemmAwqKernel {
    const bf16* A;
    const MoeAwqG128SlotDesc* slots;
    const int32_t* offsets;
    bf16* Out;
    int num_experts;
    int total_tokens;
    int I;
    int K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_grouped_mlx4_xmx_body<true, true, MoeAwqG128SlotDesc>(
            it, A, slots, offsets, Out, num_experts, total_tokens, I, K);
    }
};

struct EsimdGroupedGemmAwqDownF32Kernel {
    const bf16* A;
    const MoeAwqG128SlotDesc* slots;
    const int32_t* offsets;
    float* Out;
    int num_experts;
    int total_tokens;
    int N;
    int K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_grouped_mlx4_xmx_body<false, true, MoeAwqG128SlotDesc>(
            it, A, slots, offsets, Out, num_experts, total_tokens, N, K);
    }
};

sycl::event grouped_swiglu_gemm_awq_g128_bf16(
    Context& ctx,
    const bf16* A,
    const MoeAwqG128SlotDesc* slots,
    const int32_t* offsets,
    bf16* Out,
    int num_experts,
    int total_tokens,
    int I,
    int K,
    const sycl::event* dep_event) {
    if (!A || !slots || !offsets || !Out || num_experts <= 0 || total_tokens <= 0 ||
        I <= 0 || (I & 63) != 0 || K <= 0 || (K & 127) != 0 ||
        ((reinterpret_cast<uintptr_t>(A) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(Out) & 15u) != 0)) {
        throw AurexException("grouped_swiglu_gemm_awq_g128_bf16: invalid args or alignment");
    }
    const size_t grid_n = static_cast<size_t>(I / 64);
    const size_t max_m_tiles = static_cast<size_t>(total_tokens / 64) + static_cast<size_t>(num_experts);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(max_m_tiles * grid_n * 32), sycl::range<1>(32));
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(ndr, EsimdGroupedSwigluGemmAwqKernel{
            A, slots, offsets, Out, num_experts, total_tokens, I, K});
    });
}

sycl::event grouped_gemm_awq_g128_down_f32(
    Context& ctx,
    const bf16* A,
    const MoeAwqG128SlotDesc* slots,
    const int32_t* offsets,
    float* Out,
    int num_experts,
    int total_tokens,
    int N,
    int K,
    const sycl::event* dep_event) {
    if (!A || !slots || !offsets || !Out || num_experts <= 0 || total_tokens <= 0 ||
        N <= 0 || (N & 127) != 0 || K <= 0 || (K & 127) != 0 ||
        ((reinterpret_cast<uintptr_t>(A) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(Out) & 63u) != 0)) {
        throw AurexException("grouped_gemm_awq_g128_down_f32: invalid args or alignment");
    }
    const size_t grid_n = static_cast<size_t>(N / 128);
    const size_t max_m_tiles = static_cast<size_t>(total_tokens / 64) + static_cast<size_t>(num_experts);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(max_m_tiles * grid_n * 32), sycl::range<1>(32));
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(ndr, EsimdGroupedGemmAwqDownF32Kernel{
            A, slots, offsets, Out, num_experts, total_tokens, N, K});
    });
}

namespace l0 {

std::string append_hc_decode_down_inject_mlx4_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* N, const void* w_down_packed, const bf16* s_down, const bf16* b_down,
    const bf16* w_inject, bf16* act, float* inj,
    int lowrank, int group_dim, int groups, int rows) {
    if (!cmd_list || !N || !w_down_packed || !s_down || !b_down || !act ||
        (w_inject != nullptr && inj == nullptr) ||
        lowrank <= 0 || group_dim <= 0 || groups <= 0 || ((groups * group_dim) % 256) != 0 ||
        rows < 1 || rows > 4 ||
        ((reinterpret_cast<uintptr_t>(N) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(w_down_packed) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(s_down) & 7u) != 0) ||
        ((reinterpret_cast<uintptr_t>(b_down) & 7u) != 0) ||
        (w_inject != nullptr && ((reinterpret_cast<uintptr_t>(w_inject) & 63u) != 0))) {
        throw AurexException("append_hc_decode_down_inject_mlx4_bf16_l0: invalid args or alignment");
    }
    const auto* wp = static_cast<const uint8_t*>(w_down_packed);
    switch (rows) {
        case 1: return append_hc_down_mlx4_l0_impl<1>(ctx, cmd_list, N, wp, s_down, b_down, w_inject, act, inj, lowrank, group_dim, groups);
        case 2: return append_hc_down_mlx4_l0_impl<2>(ctx, cmd_list, N, wp, s_down, b_down, w_inject, act, inj, lowrank, group_dim, groups);
        case 3: return append_hc_down_mlx4_l0_impl<3>(ctx, cmd_list, N, wp, s_down, b_down, w_inject, act, inj, lowrank, group_dim, groups);
        case 4: return append_hc_down_mlx4_l0_impl<4>(ctx, cmd_list, N, wp, s_down, b_down, w_inject, act, inj, lowrank, group_dim, groups);
    }
    throw AurexException("append_hc_decode_down_inject_mlx4_bf16_l0: rows must be 1..4");
}

std::string append_hc_decode_up_mix_mlx4_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* act, const void* w_up_packed, const bf16* s_up, const bf16* b_up,
    const bf16* N, bf16* x,
    int lowrank, int group_dim, int groups, int rows) {
    const bool up_aligned =
        ((reinterpret_cast<uintptr_t>(act) & 15u) == 0) &&
        (lowrank == 256
             ? (((reinterpret_cast<uintptr_t>(w_up_packed) & 63u) == 0) &&
                ((reinterpret_cast<uintptr_t>(s_up) & 7u) == 0) &&
                ((reinterpret_cast<uintptr_t>(b_up) & 7u) == 0))
             : ((reinterpret_cast<uintptr_t>(w_up_packed) & 15u) == 0));
    if (!cmd_list || !act || !w_up_packed || !s_up || !b_up || !N || !x ||
        (lowrank != 256 && lowrank != 320) || groups != 4 || group_dim <= 0 ||
        rows < 1 || rows > 4 || !up_aligned) {
        throw AurexException("append_hc_decode_up_mix_mlx4_bf16_l0: invalid args or alignment");
    }
    const auto* wp = static_cast<const uint8_t*>(w_up_packed);
    if (lowrank == 256) {
        switch (rows) {
            case 1: return append_hc_up_mlx4_l0_impl<1, 256>(ctx, cmd_list, act, wp, s_up, b_up, N, x, group_dim);
            case 2: return append_hc_up_mlx4_l0_impl<2, 256>(ctx, cmd_list, act, wp, s_up, b_up, N, x, group_dim);
            case 3: return append_hc_up_mlx4_l0_impl<3, 256>(ctx, cmd_list, act, wp, s_up, b_up, N, x, group_dim);
            case 4: return append_hc_up_mlx4_l0_impl<4, 256>(ctx, cmd_list, act, wp, s_up, b_up, N, x, group_dim);
        }
    } else {
        switch (rows) {
            case 1: return append_hc_up_mlx4_l0_impl<1, 320>(ctx, cmd_list, act, wp, s_up, b_up, N, x, group_dim);
            case 2: return append_hc_up_mlx4_l0_impl<2, 320>(ctx, cmd_list, act, wp, s_up, b_up, N, x, group_dim);
            case 3: return append_hc_up_mlx4_l0_impl<3, 320>(ctx, cmd_list, act, wp, s_up, b_up, N, x, group_dim);
            case 4: return append_hc_up_mlx4_l0_impl<4, 320>(ctx, cmd_list, act, wp, s_up, b_up, N, x, group_dim);
        }
    }
    throw AurexException("append_hc_decode_up_mix_mlx4_bf16_l0: unreachable");
}

std::string append_moe_mlx4_gate_up_swiglu_routed_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeMlx4SlotDesc* resident_slots, const int* layer_slot_map,
    const int* router_ids, const bf16* x, bf16* h,
    int num_tokens, int top_k, int hidden, int intermediate,
    int total_experts, int slot_capacity) {
    if (!cmd_list || !resident_slots || !layer_slot_map || !router_ids || !x || !h ||
        num_tokens <= 0 || top_k <= 0 || hidden <= 0 || intermediate <= 0 ||
        (hidden % 256) != 0 || (intermediate % 32) != 0 ||
        total_experts < 0 || slot_capacity < 0 ||
        ((reinterpret_cast<uintptr_t>(x) & 63u) != 0)) {
        throw AurexException("append_moe_mlx4_gate_up_swiglu_routed_bf16_l0: invalid args or alignment");
    }
    using K = EsimdMoeMlx4GateUpSwigluRoutedKernel;
    const std::string key = "esimd_moe_mlx4_gu_routed_bf16";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 11).ze_kernel;
    aurex::internal::set_ze_args(zk, "moe_mlx4_gu arg0", resident_slots, layer_slot_map, router_ids, x, h, num_tokens, top_k, hidden, intermediate, total_experts, slot_capacity);
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(moe_mlx4_gu)");
    const uint32_t wgs = static_cast<uint32_t>((static_cast<size_t>(num_tokens) * top_k * intermediate + 31) / 32);
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(moe_mlx4_gu)");
    return key;
}

std::string append_moe_mlx4_down_to_rank_routed_f32_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeMlx4SlotDesc* resident_slots, const int* layer_slot_map,
    const int* router_ids, const bf16* h, float* down_acc,
    int num_tokens, int top_k, int intermediate, int hidden,
    int total_experts, int slot_capacity) {
    if (!cmd_list || !resident_slots || !layer_slot_map || !router_ids || !h || !down_acc ||
        num_tokens <= 0 || top_k <= 0 || intermediate <= 0 || hidden <= 0 ||
        (intermediate % 128) != 0 || (hidden % 128) != 0 ||
        total_experts < 0 || slot_capacity < 0 ||
        ((reinterpret_cast<uintptr_t>(h) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(down_acc) & 15u) != 0)) {
        throw AurexException("append_moe_mlx4_down_to_rank_routed_f32_l0: invalid args or alignment");
    }
    using K = EsimdMoeMlx4DownToRankRoutedF32Kernel;
    const std::string key = "esimd_moe_mlx4_down_routed_f32";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 11).ze_kernel;
    aurex::internal::set_ze_args(zk, "moe_mlx4_down arg0", resident_slots, layer_slot_map, router_ids, h, down_acc, num_tokens, top_k, intermediate, hidden, total_experts, slot_capacity);
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(moe_mlx4_down)");
    const uint32_t wgs = static_cast<uint32_t>((static_cast<size_t>(num_tokens) * top_k * (hidden >> 2) + 31) / 32);
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(moe_mlx4_down)");
    return key;
}

std::string append_moe_awq_gate_up_swiglu_routed_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeAwqG128SlotDesc* resident_slots, const int* layer_slot_map,
    const int* router_ids, const bf16* x, bf16* h,
    int num_tokens, int top_k, int hidden, int intermediate,
    int total_experts, int slot_capacity) {
    if (!cmd_list || !resident_slots || !layer_slot_map || !router_ids || !x || !h ||
        num_tokens <= 0 || top_k <= 0 || hidden <= 0 || intermediate <= 0 ||
        (hidden % 256) != 0 || (intermediate % 32) != 0 ||
        (hidden % 128) != 0 || (intermediate % 128) != 0 ||
        total_experts < 0 || slot_capacity < 0 ||
        ((reinterpret_cast<uintptr_t>(x) & 63u) != 0)) {
        throw AurexException("append_moe_awq_gate_up_swiglu_routed_bf16_l0: invalid args or alignment");
    }
    using K = EsimdMoeAwqGateUpSwigluRoutedKernel;
    const std::string key = "esimd_moe_awq_g128_gu_routed_bf16";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 11).ze_kernel;
    aurex::internal::set_ze_args(zk, "moe_awq_gu arg0", resident_slots, layer_slot_map, router_ids, x, h, num_tokens, top_k, hidden, intermediate, total_experts, slot_capacity);
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(moe_awq_gu)");
    const uint32_t wgs = static_cast<uint32_t>((static_cast<size_t>(num_tokens) * top_k * intermediate + 31) / 32);
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(moe_awq_gu)");
    return key;
}

std::string append_moe_awq_down_to_rank_routed_f32_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeAwqG128SlotDesc* resident_slots, const int* layer_slot_map,
    const int* router_ids, const bf16* h, float* down_acc,
    int num_tokens, int top_k, int intermediate, int hidden,
    int total_experts, int slot_capacity) {
    if (!cmd_list || !resident_slots || !layer_slot_map || !router_ids || !h || !down_acc ||
        num_tokens <= 0 || top_k <= 0 || intermediate <= 0 || hidden <= 0 ||
        (intermediate % 128) != 0 || (hidden % 128) != 0 ||
        total_experts < 0 || slot_capacity < 0 ||
        ((reinterpret_cast<uintptr_t>(h) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(down_acc) & 15u) != 0)) {
        throw AurexException("append_moe_awq_down_to_rank_routed_f32_l0: invalid args or alignment");
    }
    using K = EsimdMoeAwqDownToRankRoutedF32Kernel;
    const std::string key = "esimd_moe_awq_g128_down_routed_f32";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 11).ze_kernel;
    aurex::internal::set_ze_args(zk, "moe_awq_down arg0", resident_slots, layer_slot_map, router_ids, h, down_acc, num_tokens, top_k, intermediate, hidden, total_experts, slot_capacity);
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(moe_awq_down)");
    const uint32_t wgs = static_cast<uint32_t>((static_cast<size_t>(num_tokens) * top_k * (hidden >> 2) + 31) / 32);
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(moe_awq_down)");
    return key;
}

} // namespace l0
} // namespace aurex
