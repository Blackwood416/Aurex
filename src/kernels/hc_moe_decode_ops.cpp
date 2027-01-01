#include "aurex/ops_hc_moe.hpp"
#include "aurex/graph.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;
using fp16 = f16;

namespace {

constexpr int kNf4LutHalf2Bytes = 256 * 4;       // 1024 B: 256-entry half2 byte-pair NF4 LUT in SLM[0..1024)
constexpr int kNestedQmapSlmOff = 1024;        // 1024 B: 256-entry float nested_quant_map in SLM[1024..2048)
constexpr int kMoeBaseSlmBytes  = 2048;        // 2048 B total static LUTs in SLM (64B-aligned)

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

SYCL_ESIMD_FUNCTION inline float reduce_simd32(esimd_simd<float, 32> v) {
    esimd_simd<float, 16> s16 = v.template select<16, 1>(0) + v.template select<16, 1>(16);
    esimd_simd<float, 8>  s8  = s16.template select<8, 1>(0) + s16.template select<8, 1>(8);
    esimd_simd<float, 4>  s4  = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
    esimd_simd<float, 2>  s2  = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
    return s2[0] + s2[1];
}

SYCL_ESIMD_FUNCTION inline float reduce_simd16(esimd_simd<float, 16> v) {
    esimd_simd<float, 8> s8 = v.template select<8, 1>(0) + v.template select<8, 1>(8);
    esimd_simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
    esimd_simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
    return s2[0] + s2[1];
}

SYCL_ESIMD_FUNCTION inline float reduce_simd8(esimd_simd<float, 8> v) {
    esimd_simd<float, 4> s4 = v.template select<4, 1>(0) + v.template select<4, 1>(4);
    esimd_simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
    return s2[0] + s2[1];
}

// =========================================================================
// 1. Hyper-Connection Decode Kernels (ESIMD)
// =========================================================================

// Fused optional inject-add (H += inj * y) + grouped RMSNorm -> out_N.
// 16 ESIMD threads per (row, group); each thread handles 32-element SIMD chunks.
// For group_dim == 2560, 2560 / (16 * 32) = 5 chunks stay resident in registers (zero re-read of H).
struct EsimdHcInjectGroupedRmsNormKernel {
    static constexpr int kWg = 16;
    static constexpr int kRegChunks = 5;

    bf16* H;
    const bf16* y;
    const float* inj;
    const float* norm_w;
    bf16* out_N;
    float eps;
    int groups;
    int group_dim;
    int plus_one;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kWg * 4>();
        const int group_idx = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int r = group_idx / groups;
        const int g = group_idx % groups;

        const size_t stream_base = static_cast<size_t>(group_idx) * group_dim;
        const size_t y_base = static_cast<size_t>(r) * group_dim;
        const size_t w_base = static_cast<size_t>(g) * group_dim;
        const bool do_inject = (y != nullptr) && (inj != nullptr);
        const float inj_val = do_inject ? inj[group_idx] : 0.0f;

        const int num_chunks = group_dim >> 5; // group_dim / 32
        esimd_simd<float, 32> sq_acc(0.0f);

        if (group_dim == 2560) {
            // 2560 / (16 * 32) = 5 static chunks -> keep in explicit GRF registers (0 B private memory).
            esimd_simd<bf16, 32> r0, r1, r2, r3, r4;
            auto load_and_acc = [&](int c, esimd_simd<bf16, 32>& reg) SYCL_ESIMD_FUNCTION {
                const int d = c << 5;
                esimd_simd<bf16, 32> vh = esimd::block_load<bf16, 32>(H + stream_base + d);
                if (do_inject) {
                    esimd_simd<bf16, 32> vy = esimd::block_load<bf16, 32>(y + y_base + d);
                    esimd_simd<float, 32> fh = esimd::convert<float>(vh) + inj_val * esimd::convert<float>(vy);
                    vh = esimd::convert<bf16>(fh);
                    esimd::block_store<bf16, 32>(H + stream_base + d, vh);
                }
                reg = vh;
                esimd_simd<float, 32> fv = esimd::convert<float>(vh);
                sq_acc += fv * fv;
            };
            load_and_acc(tid +  0, r0);
            load_and_acc(tid + 16, r1);
            load_and_acc(tid + 32, r2);
            load_and_acc(tid + 48, r3);
            load_and_acc(tid + 64, r4);

            const float local_sq = reduce_simd32(sq_acc);
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid * 4), local_sq);
            esimd::barrier();

            esimd_simd<float, 16> all_sq = esimd::slm_block_load<float, 16>(0u);
            const float total_sq = reduce_simd16(all_sq);
            const float inv_rms = 1.0f / esimd::sqrt(total_sq / 2560.0f + eps);

            auto norm_and_store = [&](int c, esimd_simd<bf16, 32>& reg) SYCL_ESIMD_FUNCTION {
                const int d = c << 5;
                esimd_simd<float, 32> scale(inv_rms);
                if (norm_w != nullptr) {
                    esimd_simd<float, 32> vw = esimd::block_load<float, 32>(norm_w + w_base + d);
                    scale *= (plus_one ? (vw + 1.0f) : vw);
                }
                esimd::block_store<bf16, 32>(out_N + stream_base + d,
                                             esimd::convert<bf16>(esimd::convert<float>(reg) * scale));
            };
            norm_and_store(tid +  0, r0);
            norm_and_store(tid + 16, r1);
            norm_and_store(tid + 32, r2);
            norm_and_store(tid + 48, r3);
            norm_and_store(tid + 64, r4);
            return;
        }
        if (group_dim == 2048) {
            // 2048 / (16 * 32) = 4 static chunks -> keep in explicit GRF registers (0 B private memory).
            esimd_simd<bf16, 32> r0, r1, r2, r3;
            auto load_and_acc = [&](int c, esimd_simd<bf16, 32>& reg) SYCL_ESIMD_FUNCTION {
                const int d = c << 5;
                esimd_simd<bf16, 32> vh = esimd::block_load<bf16, 32>(H + stream_base + d);
                if (do_inject) {
                    esimd_simd<bf16, 32> vy = esimd::block_load<bf16, 32>(y + y_base + d);
                    esimd_simd<float, 32> fh = esimd::convert<float>(vh) + inj_val * esimd::convert<float>(vy);
                    vh = esimd::convert<bf16>(fh);
                    esimd::block_store<bf16, 32>(H + stream_base + d, vh);
                }
                reg = vh;
                esimd_simd<float, 32> fv = esimd::convert<float>(vh);
                sq_acc += fv * fv;
            };
            load_and_acc(tid +  0, r0);
            load_and_acc(tid + 16, r1);
            load_and_acc(tid + 32, r2);
            load_and_acc(tid + 48, r3);

            const float local_sq = reduce_simd32(sq_acc);
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid * 4), local_sq);
            esimd::barrier();

            esimd_simd<float, 16> all_sq = esimd::slm_block_load<float, 16>(0u);
            const float total_sq = reduce_simd16(all_sq);
            const float inv_rms = 1.0f / esimd::sqrt(total_sq / 2048.0f + eps);

            auto norm_and_store = [&](int c, esimd_simd<bf16, 32>& reg) SYCL_ESIMD_FUNCTION {
                const int d = c << 5;
                esimd_simd<float, 32> scale(inv_rms);
                if (norm_w != nullptr) {
                    esimd_simd<float, 32> vw = esimd::block_load<float, 32>(norm_w + w_base + d);
                    scale *= (plus_one ? (vw + 1.0f) : vw);
                }
                esimd::block_store<bf16, 32>(out_N + stream_base + d,
                                             esimd::convert<bf16>(esimd::convert<float>(reg) * scale));
            };
            norm_and_store(tid +  0, r0);
            norm_and_store(tid + 16, r1);
            norm_and_store(tid + 32, r2);
            norm_and_store(tid + 48, r3);
            return;
        }

        const bool aligned4 =
            ((reinterpret_cast<uintptr_t>(H + stream_base) & 3u) == 0) &&
            ((reinterpret_cast<uintptr_t>(out_N + stream_base) & 3u) == 0) &&
            (!do_inject || ((reinterpret_cast<uintptr_t>(y + y_base) & 3u) == 0)) &&
            (!norm_w || ((reinterpret_cast<uintptr_t>(norm_w + w_base) & 3u) == 0));
        const int vec_chunks = aligned4 ? num_chunks : 0;
        const int tail_start = vec_chunks << 5;

        for (int c = tid; c < vec_chunks; c += kWg) {
            const int d = c << 5;
            esimd_simd<bf16, 32> vh = esimd::block_load<bf16, 32>(H + stream_base + d);
            if (do_inject) {
                esimd_simd<bf16, 32> vy = esimd::block_load<bf16, 32>(y + y_base + d);
                esimd_simd<float, 32> fh = esimd::convert<float>(vh) + inj_val * esimd::convert<float>(vy);
                vh = esimd::convert<bf16>(fh);
                esimd::block_store<bf16, 32>(H + stream_base + d, vh);
            }
            esimd_simd<float, 32> fv = esimd::convert<float>(vh);
            sq_acc += fv * fv;
        }
        float tail_sq = 0.0f;
        for (int d = tail_start + tid; d < group_dim; d += kWg) {
            bf16 vh = H[stream_base + d];
            if (do_inject) {
                vh = bf16(static_cast<float>(vh) + inj_val * static_cast<float>(y[y_base + d]));
                H[stream_base + d] = vh;
            }
            const float fv = static_cast<float>(vh);
            tail_sq += fv * fv;
        }

        const float local_sq = reduce_simd32(sq_acc) + tail_sq;
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid * 4), local_sq);
        esimd::barrier();

        esimd_simd<float, 16> all_sq = esimd::slm_block_load<float, 16>(0u);
        const float total_sq = reduce_simd16(all_sq);
        const float inv_rms = 1.0f / esimd::sqrt(total_sq / static_cast<float>(group_dim) + eps);

        for (int c = tid; c < vec_chunks; c += kWg) {
            const int d = c << 5;
            esimd_simd<bf16, 32> vh = esimd::block_load<bf16, 32>(H + stream_base + d);
            esimd_simd<float, 32> scale(inv_rms);
            if (norm_w != nullptr) {
                esimd_simd<float, 32> vw = esimd::block_load<float, 32>(norm_w + w_base + d);
                scale *= (plus_one ? (vw + 1.0f) : vw);
            }
            esimd_simd<bf16, 32> vo = esimd::convert<bf16>(esimd::convert<float>(vh) * scale);
            esimd::block_store<bf16, 32>(out_N + stream_base + d, vo);
        }
        for (int d = tail_start + tid; d < group_dim; d += kWg) {
            float scale = inv_rms;
            if (norm_w != nullptr) {
                const float wv = norm_w[w_base + d];
                scale *= (plus_one ? (wv + 1.0f) : wv);
            }
            out_N[stream_base + d] = bf16(static_cast<float>(H[stream_base + d]) * scale);
        }
    }
};

// Fused HC Down + Inject projection (BF16 GEMV + SiLU / 2*Sigmoid).
// RowsPerWG = 2, KSplit = 8 -> 16 threads/WG. For total_rows = 260 -> 130 WGs (2080 HW threads, single wave,
// zero 2-WG tail wave on 32 Xe-cores!) with 8x 256B loads per thread for deep latency hiding.
template <int StaticRows>
struct EsimdHcDecodeDownInjectKernel {
    static constexpr int kRowsPerWg = 2;
    static constexpr int kKSplit = 8;
    static constexpr int kWg = kRowsPerWg * kKSplit; // 16
    static constexpr int kSlmBytes = kWg * StaticRows * 4;

    const bf16* N;
    const bf16* w_down;
    const bf16* w_inject;
    bf16* act;
    float* inj;
    int lowrank;
    int group_dim;
    int groups;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int local_row = lid / kKSplit;
        const int k_tid = lid % kKSplit;
        const int row = static_cast<int>(it.get_group(0)) * kRowsPerWg + local_row;
        const int total_rows = lowrank + (w_inject != nullptr ? groups : 0);
        const bool valid_row = (row < total_rows);

        const int k_dim = groups * group_dim;
        const int total_blks = k_dim >> 7; // k_dim / 128 (256B blocks)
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
            const bf16* w_row = is_inject
                ? (w_inject + static_cast<size_t>(row - lowrank) * k_dim)
                : (w_down + static_cast<size_t>(row) * k_dim);

            auto load_w256 = [&](int b_idx) SYCL_ESIMD_FUNCTION -> esimd_simd<bf16, 128> {
                auto u = esimd::block_load<uint32_t, 64>(
                    reinterpret_cast<const uint32_t*>(w_row + (b_idx << 7)), props_w64);
                return u.template bit_cast_view<bf16>().read();
            };

            auto process_128 = [&](esimd_simd<bf16, 128>& w128, int k_off) SYCL_ESIMD_FUNCTION {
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
            };

            esimd_simd<bf16, 128> w_cur = load_w256(b_start);
            for (int b = b_start; b < b_end - 1; ++b) {
                esimd_simd<bf16, 128> w_nxt = load_w256(b + 1);
                process_128(w_cur, b << 7);
                w_cur = w_nxt;
            }
            process_128(w_cur, (b_end - 1) << 7);
        }

        float sums[StaticRows];
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            sums[r] = reduce_simd32(acc[r]);
            esimd::slm_scalar_store<float>(static_cast<uint32_t>((lid * StaticRows + r) * 4), sums[r]);
        }
        esimd::barrier();

        if (valid_row && k_tid == 0) {
            const bool is_inject = (row >= lowrank);
            const float inv_groups = 1.0f / static_cast<float>(groups);
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                float total = sums[r];
#pragma unroll
                for (int t = 1; t < kKSplit; ++t) {
                    total += esimd::slm_scalar_load<float>(
                        static_cast<uint32_t>(((local_row * kKSplit + t) * StaticRows + r) * 4));
                }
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

// Fused HC Up + Sigmoid + Stream Mix Reduction for Lowrank in {256, 320}, groups == 4.
// 2 threads per output dim d (each owns 2 streams, 16 dims/WG -> kWg=32, 4096 HW threads for D=2048 = 100% A770!).
// Uses 256B max-width LSC loads (block_load<uint32_t, 64>) with L2::uncached streaming weights.
template <int StaticRows, int Lowrank>
struct EsimdHcDecodeUpMixKernel {
    static constexpr int kDimsPerWg = 16;
    static constexpr int kHalfSplits = 2;
    static constexpr int kWg = kDimsPerWg * kHalfSplits; // 32
    static constexpr int kLowrank = Lowrank;
    static constexpr int kChunks = Lowrank / 64; // 4 (R=256) or 5 (R=320)
    static constexpr int kGroups = 4;
    static constexpr int kSlmBytes = kDimsPerWg * StaticRows * 4;

    const bf16* act;
    const bf16* w_up;
    const bf16* N;
    bf16* x;
    int group_dim;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int local_d = lid >> 1;
        const int half = lid & 1; // 0 handles g={0,1}, 1 handles g={2,3}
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
#pragma unroll
            for (int gi = 0; gi < 2; ++gi) {
                const int g = g_base + gi;
                const size_t w_row_idx = static_cast<size_t>(g) * group_dim + d;
                const bf16* w_row = w_up + w_row_idx * kLowrank;
                esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
                for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

                if constexpr (Lowrank == 256) {
                    // 256 bf16 = 512B -> two 256B max-width LSC loads issued concurrently!
                    auto wu0 = esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(w_row), props_w64);
                    auto wu1 = esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(w_row + 128), props_w64);
                    auto w0_128 = wu0.template bit_cast_view<bf16>();
                    auto w1_128 = wu1.template bit_cast_view<bf16>();
                    {
                        const esimd_simd<float, 32> wl0 = esimd::convert<float>(w0_128.template select<32, 1>(0).read());
                        const esimd_simd<float, 32> wh0 = esimd::convert<float>(w0_128.template select<32, 1>(32).read());
                        const esimd_simd<float, 32> wl1 = esimd::convert<float>(w0_128.template select<32, 1>(64).read());
                        const esimd_simd<float, 32> wh1 = esimd::convert<float>(w0_128.template select<32, 1>(96).read());
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            acc[r] += wl0 * esimd::convert<float>(a_chunks[r][0].template select<32, 1>(0).read());
                            acc[r] += wh0 * esimd::convert<float>(a_chunks[r][0].template select<32, 1>(32).read());
                            acc[r] += wl1 * esimd::convert<float>(a_chunks[r][1].template select<32, 1>(0).read());
                            acc[r] += wh1 * esimd::convert<float>(a_chunks[r][1].template select<32, 1>(32).read());
                        }
                    }
                    {
                        const esimd_simd<float, 32> wl2 = esimd::convert<float>(w1_128.template select<32, 1>(0).read());
                        const esimd_simd<float, 32> wh2 = esimd::convert<float>(w1_128.template select<32, 1>(32).read());
                        const esimd_simd<float, 32> wl3 = esimd::convert<float>(w1_128.template select<32, 1>(64).read());
                        const esimd_simd<float, 32> wh3 = esimd::convert<float>(w1_128.template select<32, 1>(96).read());
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            acc[r] += wl2 * esimd::convert<float>(a_chunks[r][2].template select<32, 1>(0).read());
                            acc[r] += wh2 * esimd::convert<float>(a_chunks[r][2].template select<32, 1>(32).read());
                            acc[r] += wl3 * esimd::convert<float>(a_chunks[r][3].template select<32, 1>(0).read());
                            acc[r] += wh3 * esimd::convert<float>(a_chunks[r][3].template select<32, 1>(32).read());
                        }
                    }
                } else {
                    // Lowrank == 320: two 256B loads + one 128B load.
                    auto wu0 = esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(w_row), props_w64);
                    auto wu1 = esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(w_row + 128), props_w64);
                    esimd_simd<bf16, 64> w4 = esimd::block_load<bf16, 64>(w_row + 256, props_w64);
                    auto w0_128 = wu0.template bit_cast_view<bf16>();
                    auto w1_128 = wu1.template bit_cast_view<bf16>();
                    {
                        const esimd_simd<float, 32> wl0 = esimd::convert<float>(w0_128.template select<32, 1>(0).read());
                        const esimd_simd<float, 32> wh0 = esimd::convert<float>(w0_128.template select<32, 1>(32).read());
                        const esimd_simd<float, 32> wl1 = esimd::convert<float>(w0_128.template select<32, 1>(64).read());
                        const esimd_simd<float, 32> wh1 = esimd::convert<float>(w0_128.template select<32, 1>(96).read());
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            acc[r] += wl0 * esimd::convert<float>(a_chunks[r][0].template select<32, 1>(0).read());
                            acc[r] += wh0 * esimd::convert<float>(a_chunks[r][0].template select<32, 1>(32).read());
                            acc[r] += wl1 * esimd::convert<float>(a_chunks[r][1].template select<32, 1>(0).read());
                            acc[r] += wh1 * esimd::convert<float>(a_chunks[r][1].template select<32, 1>(32).read());
                        }
                    }
                    {
                        const esimd_simd<float, 32> wl2 = esimd::convert<float>(w1_128.template select<32, 1>(0).read());
                        const esimd_simd<float, 32> wh2 = esimd::convert<float>(w1_128.template select<32, 1>(32).read());
                        const esimd_simd<float, 32> wl3 = esimd::convert<float>(w1_128.template select<32, 1>(64).read());
                        const esimd_simd<float, 32> wh3 = esimd::convert<float>(w1_128.template select<32, 1>(96).read());
                        const esimd_simd<float, 32> wl4 = esimd::convert<float>(w4.template select<32, 1>(0).read());
                        const esimd_simd<float, 32> wh4 = esimd::convert<float>(w4.template select<32, 1>(32).read());
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            acc[r] += wl2 * esimd::convert<float>(a_chunks[r][2].template select<32, 1>(0).read());
                            acc[r] += wh2 * esimd::convert<float>(a_chunks[r][2].template select<32, 1>(32).read());
                            acc[r] += wl3 * esimd::convert<float>(a_chunks[r][3].template select<32, 1>(0).read());
                            acc[r] += wh3 * esimd::convert<float>(a_chunks[r][3].template select<32, 1>(32).read());
                            acc[r] += wl4 * esimd::convert<float>(a_chunks[r][4].template select<32, 1>(0).read());
                            acc[r] += wh4 * esimd::convert<float>(a_chunks[r][4].template select<32, 1>(32).read());
                        }
                    }
                }

#pragma unroll
                for (int r = 0; r < StaticRows; ++r) {
                    const float dot = reduce_simd32(acc[r]);
                    const float u = static_cast<float>(bf16(dot));
                    const float m = static_cast<float>(bf16(1.0f / (1.0f + esimd::exp(-u))));
                    mixed[r] += m * static_cast<float>(N[static_cast<size_t>(r) * n_row_stride + w_row_idx]);
                }
            }
        }

        if (half == 1) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                esimd::slm_scalar_store<float>(static_cast<uint32_t>((local_d * StaticRows + r) * 4), mixed[r]);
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

// Generic fallback ESIMD kernel for hc_decode_down_inject_bf16 (arbitrary k_dim / alignment, rows 1..4).
struct EsimdHcDecodeDownInjectGenericKernel {
    const bf16* N;
    const bf16* w_down;
    const bf16* w_inject;
    bf16* act;
    float* inj;
    int lowrank;
    int group_dim;
    int groups;
    int rows;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int row = static_cast<int>(it.get_global_linear_id());
        const int total_rows = lowrank + (w_inject != nullptr ? groups : 0);
        if (row >= total_rows) return;
        const int k_dim = groups * group_dim;
        const bool is_inject = (row >= lowrank);
        const bf16* w_row = is_inject
            ? (w_inject + static_cast<size_t>(row - lowrank) * k_dim)
            : (w_down + static_cast<size_t>(row) * k_dim);
        const float inv_g = 1.0f / static_cast<float>(groups);
        for (int r = 0; r < rows; ++r) {
            const bf16* n_row = N + static_cast<size_t>(r) * k_dim;
            float acc = 0.0f;
            int k = 0;
            if (((reinterpret_cast<uintptr_t>(w_row) & 3u) == 0) &&
                ((reinterpret_cast<uintptr_t>(n_row) & 3u) == 0)) {
                esimd_simd<float, 32> vacc(0.0f);
                for (; k + 32 <= k_dim; k += 32) {
                    esimd_simd<bf16, 32> vw = esimd::block_load<bf16, 32>(w_row + k);
                    esimd_simd<bf16, 32> vn = esimd::block_load<bf16, 32>(n_row + k);
                    vacc += esimd::convert<float>(vw) * esimd::convert<float>(vn);
                }
                acc = reduce_simd32(vacc);
            }
            for (; k < k_dim; ++k) {
                acc += static_cast<float>(w_row[k]) * static_cast<float>(n_row[k]);
            }
            const float v = static_cast<float>(bf16(acc)) * inv_g;
            const float sig = 1.0f / (1.0f + esimd::exp(-v));
            if (is_inject) {
                inj[static_cast<size_t>(r) * groups + (row - lowrank)] = 2.0f * sig;
            } else {
                act[static_cast<size_t>(r) * lowrank + row] = bf16(v * sig);
            }
        }
    }
};

// Generic fallback ESIMD kernel for hc_decode_up_mix_bf16 (arbitrary lowrank/groups/alignment, rows 1..4).
struct EsimdHcDecodeUpMixGenericKernel {
    const bf16* act;
    const bf16* w_up;
    const bf16* N;
    bf16* x;
    int lowrank;
    int group_dim;
    int groups;
    int rows;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int d = static_cast<int>(it.get_global_linear_id());
        if (d >= group_dim) return;
        const size_t n_row_stride = static_cast<size_t>(groups) * group_dim;
        const float inv_g = 1.0f / static_cast<float>(groups);
        for (int r = 0; r < rows; ++r) {
            const bf16* a_row = act + static_cast<size_t>(r) * lowrank;
            const bf16* n_row = N + static_cast<size_t>(r) * n_row_stride;
            float mixed = 0.0f;
            for (int g = 0; g < groups; ++g) {
                const size_t w_row_idx = static_cast<size_t>(g) * group_dim + d;
                const bf16* w_row = w_up + w_row_idx * lowrank;
                float acc = 0.0f;
                int k = 0;
                if (((reinterpret_cast<uintptr_t>(w_row) & 3u) == 0) &&
                    ((reinterpret_cast<uintptr_t>(a_row) & 3u) == 0)) {
                    esimd_simd<float, 32> vacc(0.0f);
                    for (; k + 32 <= lowrank; k += 32) {
                        esimd_simd<bf16, 32> vw = esimd::block_load<bf16, 32>(w_row + k);
                        esimd_simd<bf16, 32> va = esimd::block_load<bf16, 32>(a_row + k);
                        vacc += esimd::convert<float>(vw) * esimd::convert<float>(va);
                    }
                    acc = reduce_simd32(vacc);
                }
                for (; k < lowrank; ++k) {
                    acc += static_cast<float>(w_row[k]) * static_cast<float>(a_row[k]);
                }
                const float u = static_cast<float>(bf16(acc));
                const float m = static_cast<float>(bf16(1.0f / (1.0f + esimd::exp(-u))));
                mixed += m * static_cast<float>(n_row[w_row_idx]);
            }
            x[static_cast<size_t>(r) * group_dim + d] = bf16(mixed * inv_g);
        }
    }
};

// ESIMD HC stream mix reduction: out[r, d] = bf16((1/groups) * sum_g(m * N[r, g*D + d]))
template <bool ApplySigmoid>
struct EsimdHcMixReduceKernel {
    const bf16* N;
    const bf16* mix;
    bf16* out;
    int rows;
    int group_dim;
    int groups;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(it.get_global_id(0));
        const int d0 = static_cast<int>(it.get_global_id(1)) * 32;
        if (r >= rows || d0 >= group_dim) return;
        const int rem = (group_dim - d0) < 32 ? (group_dim - d0) : 32;
        const size_t row_base = static_cast<size_t>(r) * groups * group_dim;
        const float inv_g = 1.0f / static_cast<float>(groups);
        bf16* dst = out + static_cast<size_t>(r) * group_dim + d0;

        if (rem == 32 &&
            ((reinterpret_cast<uintptr_t>(N + row_base + d0) & 3u) == 0) &&
            ((reinterpret_cast<uintptr_t>(mix + row_base + d0) & 3u) == 0) &&
            ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0) &&
            ((group_dim & 1) == 0)) {
            esimd_simd<float, 32> sum(0.0f);
            for (int g = 0; g < groups; ++g) {
                const size_t off = row_base + static_cast<size_t>(g) * group_dim + d0;
                esimd_simd<float, 32> vm = esimd::convert<float>(esimd::block_load<bf16, 32>(mix + off));
                esimd_simd<float, 32> vn = esimd::convert<float>(esimd::block_load<bf16, 32>(N + off));
                if constexpr (ApplySigmoid) {
                    vm = esimd::convert<float>(esimd::convert<bf16>(1.0f / (1.0f + esimd::exp(-vm))));
                }
                sum += vm * vn;
            }
            esimd::block_store<bf16, 32>(dst, esimd::convert<bf16>(sum * inv_g));
        } else {
            for (int i = 0; i < rem; ++i) {
                float sum = 0.0f;
                for (int g = 0; g < groups; ++g) {
                    const size_t off = row_base + static_cast<size_t>(g) * group_dim + d0 + i;
                    float m = static_cast<float>(mix[off]);
                    if constexpr (ApplySigmoid) {
                        m = static_cast<float>(bf16(1.0f / (1.0f + esimd::exp(-m))));
                    }
                    sum += m * static_cast<float>(N[off]);
                }
                dst[i] = bf16(sum * inv_g);
            }
        }
    }
};

// ESIMD HC residual injection add (1D L0-safe variant): H[r, g*D + d] = bf16(H[...] + inj[r, g] * y[r, d])
template <bool Bf16Inj>
struct EsimdHcInjectAdd1DKernel {
    static constexpr int kWg = 16;

    bf16* H;
    const bf16* y;
    const void* inj;
    int rows;
    int group_dim;
    int groups;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int chunks_per_group = (group_dim + 31) >> 5;
        const int gid = static_cast<int>(it.get_global_linear_id());
        const int total_groups = rows * groups;
        const int rg = gid / chunks_per_group;
        if (rg >= total_groups) return;
        const int d0 = (gid - rg * chunks_per_group) << 5;
        const int r = rg / groups;
        const int rem = (group_dim - d0) < 32 ? (group_dim - d0) : 32;
        float inj_val = 0.0f;
        if constexpr (Bf16Inj) {
            inj_val = static_cast<float>(static_cast<const bf16*>(inj)[rg]);
        } else {
            inj_val = static_cast<const float*>(inj)[rg];
        }
        bf16* h_ptr = H + static_cast<size_t>(rg) * group_dim + d0;
        const bf16* y_ptr = y + static_cast<size_t>(r) * group_dim + d0;
        if (rem == 32 &&
            ((reinterpret_cast<uintptr_t>(h_ptr) & 3u) == 0) &&
            ((reinterpret_cast<uintptr_t>(y_ptr) & 3u) == 0)) {
            esimd_simd<float, 32> vh = esimd::convert<float>(esimd::block_load<bf16, 32>(h_ptr));
            esimd_simd<float, 32> vy = esimd::convert<float>(esimd::block_load<bf16, 32>(y_ptr));
            esimd::block_store<bf16, 32>(h_ptr, esimd::convert<bf16>(vh + inj_val * vy));
        } else {
            for (int i = 0; i < rem; ++i) {
                h_ptr[i] = bf16(static_cast<float>(h_ptr[i]) + inj_val * static_cast<float>(y_ptr[i]));
            }
        }
    }
};

// W8A16 (INT8 group-64, BF16/F32 scales) Fused HC Down + BF16 Inject projection.
// Loads 256 int8 weights (256B = 4 groups of 64) per iteration: 2x less DRAM traffic than BF16 HC.
template <int StaticRows, bool Bf16Scale>
struct EsimdHcDecodeDownInjectW8A16Kernel {
    static constexpr int kRowsPerWg = 1;
    static constexpr int kKSplit = 8;
    static constexpr int kWg = kRowsPerWg * kKSplit; // 8 (260 WGs x 8 = 2080 HW threads = exact 1 wave on A770!)
    static constexpr int kSlmBytes = kWg * StaticRows * 4;

    const bf16* N;
    const int8_t* w_down_q;
    const void* s_down;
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
        const int total_blks = k_dim >> 8; // k_dim / 256 (256B int8 blocks = 4 x 64-elem groups)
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
                const int8_t* w_row = w_down_q + static_cast<size_t>(row) * k_dim;
                const int num_sc = k_dim >> 6;
                const size_t sc_row_off = static_cast<size_t>(row) * num_sc;

                auto load_w256 = [&](int b_idx) SYCL_ESIMD_FUNCTION -> esimd_simd<int8_t, 256> {
                    auto u = esimd::block_load<uint32_t, 64>(
                        reinterpret_cast<const uint32_t*>(w_row + (b_idx << 8)), props_w64);
                    return u.template bit_cast_view<int8_t>().read();
                };

                auto process_256 = [&](esimd_simd<int8_t, 256>& w256, int b_idx) SYCL_ESIMD_FUNCTION {
                    const size_t sc_base = sc_row_off + static_cast<size_t>(b_idx << 2);
                    const int k_base = b_idx << 8;
                    esimd_simd<float, 4> sc4;
                    if constexpr (Bf16Scale) {
                        const uint64_t sc_raw = *reinterpret_cast<const uint64_t*>(
                            static_cast<const bf16*>(s_down) + sc_base);
                        esimd_simd<uint64_t, 1> sc_u64(sc_raw);
                        sc4 = esimd::convert<float>(sc_u64.template bit_cast_view<bf16>().read());
                    } else {
                        const float* sp = static_cast<const float*>(s_down) + sc_base;
                        sc4 = esimd::block_load<float, 4>(sp);
                    }
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const float sc = sc4[g];
                        const esimd_simd<float, 32> w0 = esimd::convert<float>(w256.template select<32, 1>(g * 64).read());
                        const esimd_simd<float, 32> w1 = esimd::convert<float>(w256.template select<32, 1>(g * 64 + 32).read());
                        const int k_off = k_base + (g << 6);
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            auto xu = esimd::block_load<uint32_t, 32>(
                                reinterpret_cast<const uint32_t*>(N + static_cast<size_t>(r) * k_dim + k_off), props_x64);
                            auto x64 = xu.template bit_cast_view<bf16>();
                            esimd_simd<float, 32> dot =
                                w0 * esimd::convert<float>(x64.template select<32, 1>(0).read()) +
                                w1 * esimd::convert<float>(x64.template select<32, 1>(32).read());
                            acc[r] += dot * sc;
                        }
                    }
                };

                esimd_simd<int8_t, 256> w_cur = load_w256(b_start);
                for (int b = b_start; b < b_end - 1; ++b) {
                    esimd_simd<int8_t, 256> w_nxt = load_w256(b + 1);
                    process_256(w_cur, b);
                    w_cur = w_nxt;
                }
                process_256(w_cur, b_end - 1);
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

        // Layout SLM as [StaticRows, kKSplit] so k_tid==0 does one vectorized slm_block_load<float, 8> per row!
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

// W8A16 (INT8 group-64, BF16/F32 scales) Fused HC Up + Sigmoid + Stream Mix Reduction.
// Lowrank==256 prefetches BOTH streams' 256B LSC weight blocks in parallel (2x MLP!).
template <int StaticRows, int Lowrank, bool Bf16Scale>
struct EsimdHcDecodeUpMixW8A16Kernel {
    static constexpr int kDimsPerWg = 16;
    static constexpr int kHalfSplits = 2;
    static constexpr int kWg = kDimsPerWg * kHalfSplits; // 32
    static constexpr int kLowrank = Lowrank;
    static constexpr int kChunks = Lowrank / 64; // 4 (R=256) or 5 (R=320)
    static constexpr int kGroups = 4;
    static constexpr int kSlmBytes = kDimsPerWg * StaticRows * 4;

    const bf16* act;
    const int8_t* w_up_q;
    const void* s_up;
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
                // Issue BOTH streams' 256B weight + scale loads back-to-back before ALU (2x MLP!).
                const size_t w_idx0 = static_cast<size_t>(g_base + 0) * group_dim + d;
                const size_t w_idx1 = static_cast<size_t>(g_base + 1) * group_dim + d;
                auto wu_g0 = esimd::block_load<uint32_t, 64>(
                    reinterpret_cast<const uint32_t*>(w_up_q + w_idx0 * kLowrank), props_w64);
                auto wu_g1 = esimd::block_load<uint32_t, 64>(
                    reinterpret_cast<const uint32_t*>(w_up_q + w_idx1 * kLowrank), props_w64);
                esimd_simd<float, 4> sc4_g0, sc4_g1;
                if constexpr (Bf16Scale) {
                    const uint64_t r0 = *reinterpret_cast<const uint64_t*>(
                        static_cast<const bf16*>(s_up) + w_idx0 * kChunks);
                    const uint64_t r1 = *reinterpret_cast<const uint64_t*>(
                        static_cast<const bf16*>(s_up) + w_idx1 * kChunks);
                    esimd_simd<uint64_t, 1> u0(r0), u1(r1);
                    sc4_g0 = esimd::convert<float>(u0.template bit_cast_view<bf16>().read());
                    sc4_g1 = esimd::convert<float>(u1.template bit_cast_view<bf16>().read());
                } else {
                    sc4_g0 = esimd::block_load<float, 4>(static_cast<const float*>(s_up) + w_idx0 * kChunks);
                    sc4_g1 = esimd::block_load<float, 4>(static_cast<const float*>(s_up) + w_idx1 * kChunks);
                }

                auto run_stream = [&](esimd_simd<uint32_t, 64>& wu, const esimd_simd<float, 4>& sc4,
                                      size_t w_row_idx) SYCL_ESIMD_FUNCTION {
                    auto w_256 = wu.template bit_cast_view<int8_t>();
                    esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float sc = sc4[c];
                        const esimd_simd<float, 32> wl = esimd::convert<float>(w_256.template select<32, 1>(c * 64).read());
                        const esimd_simd<float, 32> wh = esimd::convert<float>(w_256.template select<32, 1>(c * 64 + 32).read());
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            esimd_simd<float, 32> dot =
                                wl * esimd::convert<float>(a_chunks[r][c].template select<32, 1>(0).read()) +
                                wh * esimd::convert<float>(a_chunks[r][c].template select<32, 1>(32).read());
                            acc[r] += dot * sc;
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
                run_stream(wu_g0, sc4_g0, w_idx0);
                run_stream(wu_g1, sc4_g1, w_idx1);
            } else {
#pragma unroll
                for (int gi = 0; gi < 2; ++gi) {
                    const int g = g_base + gi;
                    const size_t w_row_idx = static_cast<size_t>(g) * group_dim + d;
                    const int8_t* w_row = w_up_q + w_row_idx * kLowrank;
                    const size_t s_row_off = w_row_idx * kChunks;
                    esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

                    auto wu0 = esimd::block_load<uint32_t, 64>(
                        reinterpret_cast<const uint32_t*>(w_row), props_w64);
                    auto w0_256 = wu0.template bit_cast_view<int8_t>();

                    esimd_simd<float, 4> sc4;
                    if constexpr (Bf16Scale) {
                        const uint64_t sc_raw = *reinterpret_cast<const uint64_t*>(
                            static_cast<const bf16*>(s_up) + s_row_off);
                        esimd_simd<uint64_t, 1> sc_u64(sc_raw);
                        sc4 = esimd::convert<float>(sc_u64.template bit_cast_view<bf16>().read());
                    } else {
                        sc4 = esimd::block_load<float, 4>(static_cast<const float*>(s_up) + s_row_off);
                    }

#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float sc = sc4[c];
                        const esimd_simd<float, 32> wl = esimd::convert<float>(w0_256.template select<32, 1>(c * 64).read());
                        const esimd_simd<float, 32> wh = esimd::convert<float>(w0_256.template select<32, 1>(c * 64 + 32).read());
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            esimd_simd<float, 32> dot =
                                wl * esimd::convert<float>(a_chunks[r][c].template select<32, 1>(0).read()) +
                                wh * esimd::convert<float>(a_chunks[r][c].template select<32, 1>(32).read());
                            acc[r] += dot * sc;
                        }
                    }

                    auto wu1 = esimd::block_load<uint32_t, 16>(
                        reinterpret_cast<const uint32_t*>(w_row + 256), props_w64);
                    auto w1_64 = wu1.template bit_cast_view<int8_t>();
                    const float sc4_last = Bf16Scale
                        ? static_cast<float>(static_cast<const bf16*>(s_up)[s_row_off + 4])
                        : static_cast<const float*>(s_up)[s_row_off + 4];
                    const esimd_simd<float, 32> wl4 = esimd::convert<float>(w1_64.template select<32, 1>(0).read());
                    const esimd_simd<float, 32> wh4 = esimd::convert<float>(w1_64.template select<32, 1>(32).read());
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        esimd_simd<float, 32> dot =
                            wl4 * esimd::convert<float>(a_chunks[r][4].template select<32, 1>(0).read()) +
                            wh4 * esimd::convert<float>(a_chunks[r][4].template select<32, 1>(32).read());
                        acc[r] += dot * sc4_last;
                    }

#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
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
                esimd::slm_scalar_store<float>(static_cast<uint32_t>((local_d * StaticRows + r) * 4), mixed[r]);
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

// ESIMD PLE Gate-Value kernel: 1 WG (16 threads) per (row, stream) pair.
struct EsimdPleGateValueKernel {
    static constexpr int kWg = 16;

    const bf16* K;
    const bf16* Q;
    const bf16* V;
    bf16* GV;
    int rows;
    int hc_count;
    int hidden_size;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kWg * 4>();
        const int pair_idx = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        if (pair_idx >= rows * hc_count) return;
        const int r = pair_idx / hc_count;
        const int s = pair_idx % hc_count;
        const size_t stream_stride = static_cast<size_t>(hc_count) * hidden_size;
        const size_t base = static_cast<size_t>(r) * stream_stride + static_cast<size_t>(s) * hidden_size;
        const size_t v_base = static_cast<size_t>(r) * hidden_size;

        const bool aligned4 = ((hidden_size & 31) == 0) &&
            ((reinterpret_cast<uintptr_t>(K + base) & 3u) == 0) &&
            ((reinterpret_cast<uintptr_t>(Q + base) & 3u) == 0) &&
            ((reinterpret_cast<uintptr_t>(V + v_base) & 3u) == 0) &&
            ((reinterpret_cast<uintptr_t>(GV + base) & 3u) == 0);
        const int vec_chunks = aligned4 ? (hidden_size >> 5) : 0;

        esimd_simd<float, 32> dot_acc(0.0f);
        for (int c = tid; c < vec_chunks; c += kWg) {
            const int d = c << 5;
            esimd_simd<float, 32> vk = esimd::convert<float>(esimd::block_load<bf16, 32>(K + base + d));
            esimd_simd<float, 32> vq = esimd::convert<float>(esimd::block_load<bf16, 32>(Q + base + d));
            dot_acc += vk * vq;
        }
        float local_dot = reduce_simd32(dot_acc);
        for (int d = (vec_chunks << 5) + tid; d < hidden_size; d += kWg) {
            local_dot += static_cast<float>(K[base + d]) * static_cast<float>(Q[base + d]);
        }

        esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid * 4), local_dot);
        esimd::barrier();

        esimd_simd<float, 16> all_dot = esimd::slm_block_load<float, 16>(0u);
        const float total_dot = reduce_simd16(all_dot);
        const float g_raw = total_dot / esimd::sqrt(static_cast<float>(hidden_size));
        const float sign = (g_raw >= 0.0f) ? 1.0f : -1.0f;
        const float g_abs = (g_raw >= 0.0f) ? g_raw : -g_raw;
        const float g_clamped = (g_abs > 1.0e-6f) ? g_abs : 1.0e-6f;
        const float g = sign * esimd::sqrt(g_clamped);
        const float gate = 1.0f / (1.0f + esimd::exp(-g));

        for (int c = tid; c < vec_chunks; c += kWg) {
            const int d = c << 5;
            esimd_simd<float, 32> vv = esimd::convert<float>(esimd::block_load<bf16, 32>(V + v_base + d));
            esimd::block_store<bf16, 32>(GV + base + d, esimd::convert<bf16>(vv * gate));
        }
        for (int d = (vec_chunks << 5) + tid; d < hidden_size; d += kWg) {
            GV[base + d] = bf16(gate * static_cast<float>(V[v_base + d]));
        }
    }
};

// ESIMD PLE dilated Conv1D (kernel=4, dilation=3, state_len=9) + SiLU + optional residual add (rows in 1..4).
struct EsimdPleDilatedConvSiluAddKernel {
    static constexpr int kWg = 16;
    static constexpr int kStateLen = 9;

    const bf16* gv_normed;
    const bf16* gv;
    float* conv_state;
    int conv_head;
    const int* conv_head_dev;
    const bf16* conv_w;
    bf16* out;
    bf16* residual;
    int rows;
    int channels;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int c0 = static_cast<int>(it.get_global_linear_id()) << 5;
        if (c0 >= channels) return;
        const int rem = (channels - c0) < 32 ? (channels - c0) : 32;
        const int init_head = (conv_head_dev ? conv_head_dev[0] : conv_head) % kStateLen;

        if (rem == 32 &&
            ((reinterpret_cast<uintptr_t>(gv_normed + c0) & 3u) == 0) &&
            ((reinterpret_cast<uintptr_t>(gv + c0) & 3u) == 0) &&
            ((reinterpret_cast<uintptr_t>(conv_w + static_cast<size_t>(c0) * 4) & 3u) == 0) &&
            ((channels & 1) == 0)) {
            esimd_simd<bf16, 128> w128 = esimd::block_load<bf16, 128>(conv_w + static_cast<size_t>(c0) * 4);
            const esimd_simd<float, 32> w0 = esimd::convert<float>(w128.template select<32, 4>(0).read());
            const esimd_simd<float, 32> w1 = esimd::convert<float>(w128.template select<32, 4>(1).read());
            const esimd_simd<float, 32> w2 = esimd::convert<float>(w128.template select<32, 4>(2).read());
            const esimd_simd<float, 32> w3 = esimd::convert<float>(w128.template select<32, 4>(3).read());

            auto load_hist = [&](int t, int tap_idx) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 32> {
                const int prior = t - (3 - tap_idx) * 3;
                if (prior >= 0) {
                    return esimd::convert<float>(
                        esimd::block_load<bf16, 32>(gv_normed + static_cast<size_t>(prior) * channels + c0));
                }
                const int hist_row = (init_head + prior + kStateLen * 4) % kStateLen;
                return esimd::block_load<float, 32>(conv_state + static_cast<size_t>(hist_row) * channels + c0);
            };

            for (int t = 0; t < rows; ++t) {
                const size_t off = static_cast<size_t>(t) * channels + c0;
                const esimd_simd<float, 32> tap0 = load_hist(t, 0);
                const esimd_simd<float, 32> tap1 = load_hist(t, 1);
                const esimd_simd<float, 32> tap2 = load_hist(t, 2);
                const esimd_simd<float, 32> tap3 = esimd::convert<float>(esimd::block_load<bf16, 32>(gv_normed + off));
                const esimd_simd<float, 32> conv_val = tap0 * w0 + tap1 * w1 + tap2 * w2 + tap3 * w3;
                const esimd_simd<float, 32> silu_val = conv_val / (1.0f + esimd::exp(-conv_val));
                const esimd_simd<float, 32> gv_val = esimd::convert<float>(esimd::block_load<bf16, 32>(gv + off));
                const esimd_simd<bf16, 32> ple_elem = esimd::convert<bf16>(gv_val + silu_val);
                if (out) {
                    esimd::block_store<bf16, 32>(out + off, ple_elem);
                }
                if (residual) {
                    const esimd_simd<float, 32> res_in =
                        esimd::convert<float>(esimd::block_load<bf16, 32>(residual + off));
                    esimd::block_store<bf16, 32>(residual + off,
                                                 esimd::convert<bf16>(res_in + esimd::convert<float>(ple_elem)));
                }
            }
            for (int t = 0; t < rows; ++t) {
                const int dst_row = (init_head + t) % kStateLen;
                const esimd_simd<float, 32> tap3 = esimd::convert<float>(
                    esimd::block_load<bf16, 32>(gv_normed + static_cast<size_t>(t) * channels + c0));
                esimd::block_store<float, 32>(conv_state + static_cast<size_t>(dst_row) * channels + c0, tap3);
            }
        } else {
            for (int i = 0; i < rem; ++i) {
                const int c = c0 + i;
                const bf16* w = conv_w + static_cast<size_t>(c) * 4;
                const float w0 = static_cast<float>(w[0]);
                const float w1 = static_cast<float>(w[1]);
                const float w2 = static_cast<float>(w[2]);
                const float w3 = static_cast<float>(w[3]);
                auto hist_s = [&](int t, int tap_idx) SYCL_ESIMD_FUNCTION -> float {
                    const int prior = t - (3 - tap_idx) * 3;
                    if (prior >= 0) return static_cast<float>(gv_normed[static_cast<size_t>(prior) * channels + c]);
                    const int hr = (init_head + prior + kStateLen * 4) % kStateLen;
                    return conv_state[static_cast<size_t>(hr) * channels + c];
                };
                for (int t = 0; t < rows; ++t) {
                    const size_t off = static_cast<size_t>(t) * channels + c;
                    const float cv = hist_s(t, 0) * w0 + hist_s(t, 1) * w1 + hist_s(t, 2) * w2 +
                                     static_cast<float>(gv_normed[off]) * w3;
                    const float sv = cv / (1.0f + esimd::exp(-cv));
                    const bf16 pe = bf16(static_cast<float>(gv[off]) + sv);
                    if (out) out[off] = pe;
                    if (residual) residual[off] = bf16(static_cast<float>(residual[off]) + static_cast<float>(pe));
                }
                for (int t = 0; t < rows; ++t) {
                    const int dst_row = (init_head + t) % kStateLen;
                    conv_state[static_cast<size_t>(dst_row) * channels + c] =
                        static_cast<float>(gv_normed[static_cast<size_t>(t) * channels + c]);
                }
            }
        }
    }
};

// Broadcast row add: dst[g * dim + d] = bf16(float(dst[g * dim + d]) + float(src[d])).
struct EsimdBroadcastAddRowsBf16Kernel {
    static constexpr int kWg = 16;

    bf16* dst;
    const bf16* src;
    int groups;
    int dim;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int chunks = (dim + 31) >> 5;
        const int gid = static_cast<int>(it.get_global_linear_id());
        const int g = gid / chunks;
        if (g >= groups) return;
        const int d0 = (gid - g * chunks) << 5;
        const int rem = (dim - d0) < 32 ? (dim - d0) : 32;
        bf16* dp = dst + static_cast<size_t>(g) * dim + d0;
        const bf16* sp = src + d0;
        if (rem == 32 && ((reinterpret_cast<uintptr_t>(dp) & 3u) == 0) &&
            ((reinterpret_cast<uintptr_t>(sp) & 3u) == 0)) {
            esimd_simd<float, 32> vd = esimd::convert<float>(esimd::block_load<bf16, 32>(dp));
            esimd_simd<float, 32> vs = esimd::convert<float>(esimd::block_load<bf16, 32>(sp));
            esimd::block_store<bf16, 32>(dp, esimd::convert<bf16>(vd + vs));
        } else {
            for (int i = 0; i < rem; ++i) {
                dp[i] = bf16(static_cast<float>(dp[i]) + static_cast<float>(sp[i]));
            }
        }
    }
};

// ESIMD BNB NF4 block-64 GPU quantizer (high nibble = even idx, low nibble = odd idx).
template <bool Bf16Absmax>
struct EsimdQuantizeBf16ToNf464Kernel {
    static constexpr int kWg = 16;

    const bf16* src;
    uint8_t* packed_out;
    void* absmax_out;
    int rows;
    int cols;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t blk = static_cast<size_t>(it.get_global_linear_id());
        const size_t total_blks = static_cast<size_t>(rows) * static_cast<size_t>(cols >> 6);
        if (blk >= total_blks) return;

        esimd_simd<bf16, 64> raw = esimd::block_load<bf16, 64>(src + (blk << 6));
        esimd_simd<float, 32> v0 = esimd::convert<float>(raw.template select<32, 1>(0).read());
        esimd_simd<float, 32> v1 = esimd::convert<float>(raw.template select<32, 1>(32).read());

        esimd_simd<float, 32> a0 = esimd::abs(v0);
        esimd_simd<float, 32> a1 = esimd::abs(v1);
        esimd_simd<float, 32> am = esimd::max<float>(a0, a1);
        esimd_simd<float, 16> m16 = esimd::max<float>(am.template select<16, 1>(0).read(), am.template select<16, 1>(16).read());
        esimd_simd<float, 8>  m8  = esimd::max<float>(m16.template select<8, 1>(0).read(), m16.template select<8, 1>(8).read());
        esimd_simd<float, 4>  m4  = esimd::max<float>(m8.template select<4, 1>(0).read(), m8.template select<4, 1>(4).read());
        esimd_simd<float, 2>  m2  = esimd::max<float>(m4.template select<2, 1>(0).read(), m4.template select<2, 1>(2).read());
        float amax = (m2[0] > m2[1]) ? m2[0] : m2[1];

        float eff_amax = amax;
        if constexpr (Bf16Absmax) {
            bf16 am_b = bf16(amax);
            static_cast<bf16*>(absmax_out)[blk] = am_b;
            eff_amax = static_cast<float>(am_b);
        } else {
            static_cast<float*>(absmax_out)[blk] = amax;
        }
        const float inv = (eff_amax > 0.0f) ? (1.0f / eff_amax) : 0.0f;

        auto quant32 = [&](esimd_simd<float, 32> vf) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 32> {
            esimd_simd<float, 32> vn = vf * inv;
            esimd_simd<uint8_t, 32> q(0);
#pragma unroll
            for (int i = 0; i < 15; ++i) {
                const float mid = 0.5f * (kDefaultNf4QuantMap[i] + kDefaultNf4QuantMap[i + 1]);
                q.merge(q + uint8_t(1), vn > mid);
            }
            return q;
        };

        esimd_simd<uint8_t, 32> q0 = quant32(v0);
        esimd_simd<uint8_t, 32> q1 = quant32(v1);
        esimd_simd<uint8_t, 32> packed;
        packed.template select<16, 1>(0) =
            (q0.template select<16, 2>(0).read() << uint8_t(4)) | q0.template select<16, 2>(1).read();
        packed.template select<16, 1>(16) =
            (q1.template select<16, 2>(0).read() << uint8_t(4)) | q1.template select<16, 2>(1).read();
        esimd::block_store<uint8_t, 32>(packed_out + (blk << 5), packed);
    }
};

// ESIMD symmetric INT4 block-64 GPU quantizer (nib = clamp(rnde(v/scale), -8, 7) + 8; high = even, low = odd).
template <bool Bf16Scale>
struct EsimdQuantizeBf16ToInt4Sym64Kernel {
    static constexpr int kWg = 16;

    const bf16* src;
    uint8_t* packed_out;
    void* scale_out;
    int rows;
    int cols;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t blk = static_cast<size_t>(it.get_global_linear_id());
        const size_t total_blks = static_cast<size_t>(rows) * static_cast<size_t>(cols >> 6);
        if (blk >= total_blks) return;

        esimd_simd<bf16, 64> raw = esimd::block_load<bf16, 64>(src + (blk << 6));
        esimd_simd<float, 32> v0 = esimd::convert<float>(raw.template select<32, 1>(0).read());
        esimd_simd<float, 32> v1 = esimd::convert<float>(raw.template select<32, 1>(32).read());

        esimd_simd<float, 32> am = esimd::max<float>(esimd::abs(v0), esimd::abs(v1));
        esimd_simd<float, 16> m16 = esimd::max<float>(am.template select<16, 1>(0).read(), am.template select<16, 1>(16).read());
        esimd_simd<float, 8>  m8  = esimd::max<float>(m16.template select<8, 1>(0).read(), m16.template select<8, 1>(8).read());
        esimd_simd<float, 4>  m4  = esimd::max<float>(m8.template select<4, 1>(0).read(), m8.template select<4, 1>(4).read());
        esimd_simd<float, 2>  m2  = esimd::max<float>(m4.template select<2, 1>(0).read(), m4.template select<2, 1>(2).read());
        float amax = (m2[0] > m2[1]) ? m2[0] : m2[1];

        const float sc_raw = amax * (1.0f / 7.0f);
        float eff_sc = sc_raw;
        if constexpr (Bf16Scale) {
            bf16 sc_b = bf16(sc_raw);
            static_cast<bf16*>(scale_out)[blk] = sc_b;
            eff_sc = static_cast<float>(sc_b);
        } else {
            static_cast<float*>(scale_out)[blk] = sc_raw;
        }
        const float inv = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;

        auto quant32 = [&](esimd_simd<float, 32> vf) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 32> {
            auto qf = esimd::convert<int32_t>(esimd::rnde<float>(vf * inv));
            qf = esimd::max<int32_t>(esimd::min<int32_t>(qf, int32_t(7)), int32_t(-8));
            return esimd::convert<uint8_t>(qf + int32_t(8));
        };

        esimd_simd<uint8_t, 32> q0 = quant32(v0);
        esimd_simd<uint8_t, 32> q1 = quant32(v1);
        esimd_simd<uint8_t, 32> packed;
        packed.template select<16, 1>(0) =
            (q0.template select<16, 2>(0).read() << uint8_t(4)) | q0.template select<16, 2>(1).read();
        packed.template select<16, 1>(16) =
            (q1.template select<16, 2>(0).read() << uint8_t(4)) | q1.template select<16, 2>(1).read();
        esimd::block_store<uint8_t, 32>(packed_out + (blk << 5), packed);
    }
};

// ESIMD HC residual injection add: H[r, g*D + d] = bf16(H[...] + inj[r, g] * y[r, d])
template <bool Bf16Inj>
struct EsimdHcInjectAddKernel {
    bf16* H;
    const bf16* y;
    const void* inj;
    int rows;
    int group_dim;
    int groups;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int rg = static_cast<int>(it.get_global_id(0));
        const int d0 = static_cast<int>(it.get_global_id(1)) * 32;
        if (rg >= rows * groups || d0 >= group_dim) return;
        const int r = rg / groups;
        const int rem = (group_dim - d0) < 32 ? (group_dim - d0) : 32;
        float inj_val = 0.0f;
        if constexpr (Bf16Inj) {
            inj_val = static_cast<float>(static_cast<const bf16*>(inj)[rg]);
        } else {
            inj_val = static_cast<const float*>(inj)[rg];
        }
        bf16* h_ptr = H + static_cast<size_t>(rg) * group_dim + d0;
        const bf16* y_ptr = y + static_cast<size_t>(r) * group_dim + d0;
        if (rem == 32 &&
            ((reinterpret_cast<uintptr_t>(h_ptr) & 3u) == 0) &&
            ((reinterpret_cast<uintptr_t>(y_ptr) & 3u) == 0)) {
            esimd_simd<float, 32> vh = esimd::convert<float>(esimd::block_load<bf16, 32>(h_ptr));
            esimd_simd<float, 32> vy = esimd::convert<float>(esimd::block_load<bf16, 32>(y_ptr));
            esimd::block_store<bf16, 32>(h_ptr, esimd::convert<bf16>(vh + inj_val * vy));
        } else {
            for (int i = 0; i < rem; ++i) {
                h_ptr[i] = bf16(static_cast<float>(h_ptr[i]) + inj_val * static_cast<float>(y_ptr[i]));
            }
        }
    }
};

// =========================================================================
// 2. Nested256 NF4 Grouped MoE Decode Kernels (ESIMD)
// =========================================================================

// Reconstructs 4 consecutive nested block-256 NF4 scales starting at scale_idx (blocksize=64).
// Uses SLM-cached 256-entry nested_quant_map and exact two-step FMA matching Aila load_expert_absmax.
SYCL_ESIMD_FUNCTION inline esimd_simd<float, 4> load_nested256_scales4(
    const uint8_t* codes, const float* nested_absmax, float offset, size_t scale_idx) {
    // Load 4 uint8 codes (scale_idx is a multiple of 4 when processing 256 weights/step).
    uint32_t c4 = *reinterpret_cast<const uint32_t*>(codes + scale_idx);
    esimd_simd<uint32_t, 4> off_qm;
    off_qm[0] = kNestedQmapSlmOff + ((c4 & 0xFFu) << 2);
    off_qm[1] = kNestedQmapSlmOff + (((c4 >> 8) & 0xFFu) << 2);
    off_qm[2] = kNestedQmapSlmOff + (((c4 >> 16) & 0xFFu) << 2);
    off_qm[3] = kNestedQmapSlmOff + (((c4 >> 24) & 0xFFu) << 2);
    esimd_simd<float, 4> qm = esimd::slm_gather<float, 4>(off_qm);

    const size_t nb0 = scale_idx >> 8;
    const size_t nb3 = (scale_idx + 3) >> 8;
    esimd_simd<float, 4> na;
    if (nb0 == nb3) {
        na = nested_absmax[nb0];
    } else {
        na[0] = nested_absmax[nb0];
        na[1] = nested_absmax[(scale_idx + 1) >> 8];
        na[2] = nested_absmax[(scale_idx + 2) >> 8];
        na[3] = nested_absmax[nb3];
    }
    esimd_simd<float, 4> out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float prod = float(qm[i]) * float(na[i]);
        out[i] = prod + offset;
    }
    return out;
}

// Batch-decode 32 consecutive nested block-256 scales when scale_idx is a multiple of 32.
// Because (scale_idx & 255) <= 224, all 32 entries share a single nested_absmax[scale_idx >> 8].
SYCL_ESIMD_FUNCTION inline esimd_simd<float, 32> load_nested256_scales32_aligned(
    const uint8_t* codes, const float* nested_absmax, float offset, size_t scale_idx) {
    esimd_simd<uint32_t, 8> cw = esimd::block_load<uint32_t, 8>(
        reinterpret_cast<const uint32_t*>(codes + scale_idx));
    esimd_simd<uint8_t, 32> cb = cw.template bit_cast_view<uint8_t>().read();
    esimd_simd<uint32_t, 32> off_qm = (esimd::convert<uint32_t>(cb) << 2) + static_cast<uint32_t>(kNestedQmapSlmOff);
    esimd_simd<float, 32> qm = esimd::slm_gather<float, 32>(off_qm);
    const float na = nested_absmax[scale_idx >> 8];
    return qm * na + offset;
}

SYCL_ESIMD_FUNCTION inline void load_nested256_scales2(
    const uint8_t* codes, const float* nested_absmax, float offset, size_t scale_idx,
    float& s0, float& s1) {
    const uint32_t c0 = codes[scale_idx];
    const uint32_t c1 = codes[scale_idx + 1];
    const float qm0 = esimd::slm_scalar_load<float>(kNestedQmapSlmOff + (c0 << 2));
    const float qm1 = esimd::slm_scalar_load<float>(kNestedQmapSlmOff + (c1 << 2));
    const float na0 = nested_absmax[scale_idx >> 8];
    const float na1 = nested_absmax[(scale_idx + 1) >> 8];
    const float p0 = qm0 * na0;
    const float p1 = qm1 * na1;
    s0 = p0 + offset;
    s1 = p1 + offset;
}

template <int RowsPerWG, int KSplit>
struct EsimdMoeNested256GateUpSwigluKernel {
    static constexpr int kWg = RowsPerWG * KSplit;
    static constexpr int kSlmBytes = kMoeBaseSlmBytes + (KSplit > 1 ? kWg * 8 : 0);

    const MoeNf4NestedSlotDesc* slots;
    const int* selected;
    const int* token_ids;
    const float* nested_qmap;
    const bf16* x;
    bf16* h;
    int num_experts;
    int hidden;
    int intermediate;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int lid = static_cast<int>(it.get_local_linear_id());

        // Populate 256-entry half2 byte-pair NF4 codebook in SLM[0..1024).
        for (int b = lid; b < 256; b += kWg) {
            const uint16_t u0 = sycl::bit_cast<uint16_t>(fp16(kDefaultNf4QuantMap[(b >> 4) & 0xF]));
            const uint16_t u1 = sycl::bit_cast<uint16_t>(fp16(kDefaultNf4QuantMap[b & 0xF]));
            esimd::slm_scalar_store<uint32_t>(
                static_cast<uint32_t>(b * 4),
                static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16));
        }

        // Populate 256-entry nested_quant_map in SLM[1024..2048).
        const float* qmap_src = nested_qmap;
        if (!qmap_src) {
            const int s0 = selected ? selected[0] : 0;
            if (s0 >= 0) qmap_src = slots[s0].gate_up_nested.nested_quant_map;
        }
        for (int i = lid * 16; i < 256; i += kWg * 16) {
            esimd_simd<float, 16> v = qmap_src ? esimd::block_load<float, 16>(qmap_src + i)
                                               : esimd_simd<float, 16>(0.0f);
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>(kNestedQmapSlmOff + i * 4), v);
        }
        esimd::barrier();

        const int local_row = lid / KSplit;
        const int k_tid = lid % KSplit;
        const int global_row = static_cast<int>(it.get_group(0)) * RowsPerWG + local_row;
        const int total_rows = num_experts * intermediate;

        bool active = (global_row < total_rows);
        int expert_idx = 0;
        int row = 0;
        int slot_idx = -1;
        if (active) {
            expert_idx = global_row / intermediate;
            row = global_row % intermediate;
            slot_idx = selected ? selected[expert_idx] : expert_idx;
            if (slot_idx < 0) active = false;
        }
        if constexpr (KSplit == 1) {
            if (!active) return;
        }

        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_x64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<float, 32> g_acc(0.0f);
        esimd_simd<float, 32> u_acc(0.0f);

        const bool use_256b = ((hidden & 511) == 0) && ((hidden >> 9) >= KSplit);
        const int total_blks = use_256b ? (hidden >> 9) : (hidden >> 8);
        const int b_per_t = (total_blks + KSplit - 1) / KSplit;
        const int b_start = k_tid * b_per_t;
        const int b_end = std::min(total_blks, b_start + b_per_t);

        if (active && b_start < b_end) {
            const MoeNf4NestedSlotDesc& slot = slots[slot_idx];
            const int half_k = hidden >> 1;
            const int blocks_per_row = hidden >> 6;
            const uint8_t* gw_row = slot.gate_up_packed + static_cast<size_t>(row) * half_k;
            const uint8_t* uw_row = slot.gate_up_packed + static_cast<size_t>(row + intermediate) * half_k;
            const size_t g_sbase = static_cast<size_t>(row) * blocks_per_row;
            const size_t u_sbase = static_cast<size_t>(row + intermediate) * blocks_per_row;
            const uint8_t* codes = slot.gate_up_nested.codes;
            const float* n_abs = slot.gate_up_nested.nested_absmax;
            const float n_off = slot.gate_up_nested.offset;
            const int token = token_ids ? token_ids[expert_idx] : 0;
            const bf16* token_x = x + static_cast<size_t>(token) * hidden;

            auto load_w128 = [&](const uint8_t* base, int k) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 128> {
                auto u = esimd::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(base + (k >> 1)), props_w64);
                return u.template bit_cast_view<uint8_t>().read();
            };
            auto load_w256 = [&](const uint8_t* base, int k) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 256> {
                auto u = esimd::block_load<uint32_t, 64>(
                    reinterpret_cast<const uint32_t*>(base + (k >> 1)), props_w64);
                return u.template bit_cast_view<uint8_t>().read();
            };

            auto process_256 = [&](esimd_simd<uint8_t, 128> gwb,
                                   esimd_simd<uint8_t, 128> uwb,
                                   int k_base,
                                   esimd_simd<float, 4> gscv,
                                   esimd_simd<float, 4> uscv) SYCL_ESIMD_FUNCTION {
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int k = k_base + (sub << 6);
                    const float gsc = gscv[sub];
                    const float usc = uscv[sub];
                    // Issue 256-entry half2 SLM gather for gate while decoding up via pure ALU.
                    esimd_simd<uint32_t, 32> goff =
                        esimd::convert<uint32_t>(gwb.template select<32, 1>(sub * 32).read()) << 2;
                    esimd_simd<uint32_t, 32> gpairs = esimd::slm_gather<uint32_t, 32>(goff);

                    esimd_simd<bf16, 64> x64 = esimd::block_load<bf16, 64>(token_x + k, props_x64);
                    const esimd_simd<uint8_t, 32> uraw = uwb.template select<32, 1>(sub * 32).read();
                    const esimd_simd<float, 32> uwe = esimd::convert<float>(decode_std_nf4_h32(uraw >> uint8_t(4)));
                    const esimd_simd<float, 32> uwo = esimd::convert<float>(decode_std_nf4_h32(uraw & uint8_t(0xF)));
                    u_acc += (uwe * esimd::convert<float>(x64.template select<32, 2>(0).read())
                            + uwo * esimd::convert<float>(x64.template select<32, 2>(1).read())) * usc;

                    auto gh64 = gpairs.template bit_cast_view<fp16>();
                    g_acc += (esimd::convert<float>(gh64.template select<32, 1>(0).read())
                                  * esimd::convert<float>(x64.template select<32, 1>(0).read())
                            + esimd::convert<float>(gh64.template select<32, 1>(32).read())
                                  * esimd::convert<float>(x64.template select<32, 1>(32).read())) * gsc;
                }
            };

            if (use_256b) {
                auto gw_cur = load_w256(gw_row, b_start << 9);
                auto uw_cur = load_w256(uw_row, b_start << 9);
                auto gs0_cur = load_nested256_scales4(codes, n_abs, n_off, g_sbase + (b_start << 3));
                auto gs1_cur = load_nested256_scales4(codes, n_abs, n_off, g_sbase + (b_start << 3) + 4);
                auto us0_cur = load_nested256_scales4(codes, n_abs, n_off, u_sbase + (b_start << 3));
                auto us1_cur = load_nested256_scales4(codes, n_abs, n_off, u_sbase + (b_start << 3) + 4);
                for (int b = b_start; b < b_end - 1; ++b) {
                    auto gw_nxt = load_w256(gw_row, (b + 1) << 9);
                    auto uw_nxt = load_w256(uw_row, (b + 1) << 9);
                    auto gs0_nxt = load_nested256_scales4(codes, n_abs, n_off, g_sbase + ((b + 1) << 3));
                    auto gs1_nxt = load_nested256_scales4(codes, n_abs, n_off, g_sbase + ((b + 1) << 3) + 4);
                    auto us0_nxt = load_nested256_scales4(codes, n_abs, n_off, u_sbase + ((b + 1) << 3));
                    auto us1_nxt = load_nested256_scales4(codes, n_abs, n_off, u_sbase + ((b + 1) << 3) + 4);
                    process_256(gw_cur.template select<128, 1>(0).read(),
                                uw_cur.template select<128, 1>(0).read(), b << 9, gs0_cur, us0_cur);
                    process_256(gw_cur.template select<128, 1>(128).read(),
                                uw_cur.template select<128, 1>(128).read(), (b << 9) + 256, gs1_cur, us1_cur);
                    gw_cur = gw_nxt; uw_cur = uw_nxt;
                    gs0_cur = gs0_nxt; gs1_cur = gs1_nxt;
                    us0_cur = us0_nxt; us1_cur = us1_nxt;
                }
                const int lb = b_end - 1;
                process_256(gw_cur.template select<128, 1>(0).read(),
                            uw_cur.template select<128, 1>(0).read(), lb << 9, gs0_cur, us0_cur);
                process_256(gw_cur.template select<128, 1>(128).read(),
                            uw_cur.template select<128, 1>(128).read(), (lb << 9) + 256, gs1_cur, us1_cur);
            } else {
                auto gw_cur = load_w128(gw_row, b_start << 8);
                auto uw_cur = load_w128(uw_row, b_start << 8);
                auto gs_cur = load_nested256_scales4(codes, n_abs, n_off, g_sbase + (b_start << 2));
                auto us_cur = load_nested256_scales4(codes, n_abs, n_off, u_sbase + (b_start << 2));
                for (int b = b_start; b < b_end - 1; ++b) {
                    auto gw_nxt = load_w128(gw_row, (b + 1) << 8);
                    auto uw_nxt = load_w128(uw_row, (b + 1) << 8);
                    auto gs_nxt = load_nested256_scales4(codes, n_abs, n_off, g_sbase + ((b + 1) << 2));
                    auto us_nxt = load_nested256_scales4(codes, n_abs, n_off, u_sbase + ((b + 1) << 2));
                    process_256(gw_cur, uw_cur, b << 8, gs_cur, us_cur);
                    gw_cur = gw_nxt;
                    uw_cur = uw_nxt;
                    gs_cur = gs_nxt;
                    us_cur = us_nxt;
                }
                process_256(gw_cur, uw_cur, (b_end - 1) << 8, gs_cur, us_cur);
            }
        }

        const float gsum = reduce_simd32(g_acc);
        const float usum = reduce_simd32(u_acc);
        if constexpr (KSplit == 1) {
            const float sig = 1.0f / (1.0f + esimd::exp(-gsum));
            h[static_cast<size_t>(global_row)] = bf16((gsum * sig) * usum);
        } else {
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(kMoeBaseSlmBytes + lid * 8 + 0), gsum);
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(kMoeBaseSlmBytes + lid * 8 + 4), usum);
            esimd::barrier();
            if (active && k_tid == 0) {
                float gt = gsum;
                float ut = usum;
#pragma unroll
                for (int t = 1; t < KSplit; ++t) {
                    gt += esimd::slm_scalar_load<float>(
                        static_cast<uint32_t>(kMoeBaseSlmBytes + (local_row * KSplit + t) * 8 + 0));
                    ut += esimd::slm_scalar_load<float>(
                        static_cast<uint32_t>(kMoeBaseSlmBytes + (local_row * KSplit + t) * 8 + 4));
                }
                const float sig = 1.0f / (1.0f + esimd::exp(-gt));
                h[static_cast<size_t>(global_row)] = bf16((gt * sig) * ut);
            }
        }
    }
};

// Grouped Nested256 NF4 Down projection to F32 rank accumulator.
// 4 consecutive output rows per thread (kWg=32 -> 128 output rows/WG):
//   - Reuses in_h[0..intermediate) 4x in registers (4x fewer loads & bf16->f32 converts)
//   - 256-entry half2 byte-pair NF4 LUT in SLM[0..1024) + nested_quant_map in SLM[1024..2048)
//   - Zero 32-wide predicate masks (avoids IGC multi-row flag-register miscompilation)
//   - Single coalesced 16B vector block_store<float, 4> to down_acc!
struct EsimdMoeNested256DownToRankF32Kernel {
    static constexpr int kWg = 32;
    static constexpr int kRowsPerThread = 4;

    const MoeNf4NestedSlotDesc* slots;
    const int* selected;
    const int* ranks;
    const int* token_ids;
    const float* nested_qmap;
    const bf16* h;
    float* down_acc;
    int num_experts;
    int top_k;
    int intermediate;
    int hidden;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kMoeBaseSlmBytes>();
        const int lid = static_cast<int>(it.get_local_linear_id());

        // Populate 256-entry half2 byte-pair NF4 codebook in SLM[0..1024) (8 stores/thread at kWg=32).
        for (int b = lid; b < 256; b += kWg) {
            const uint16_t u0 = sycl::bit_cast<uint16_t>(fp16(kDefaultNf4QuantMap[(b >> 4) & 0xF]));
            const uint16_t u1 = sycl::bit_cast<uint16_t>(fp16(kDefaultNf4QuantMap[b & 0xF]));
            esimd::slm_scalar_store<uint32_t>(
                static_cast<uint32_t>(b * 4),
                static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16));
        }

        const float* qmap_src = nested_qmap;
        if (!qmap_src) {
            const int s0 = selected ? selected[0] : 0;
            if (s0 >= 0) qmap_src = slots[s0].down_nested.nested_quant_map;
        }
        if (lid < 16) {
            esimd_simd<float, 16> v = qmap_src ? esimd::block_load<float, 16>(qmap_src + lid * 16)
                                               : esimd_simd<float, 16>(0.0f);
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>(kNestedQmapSlmOff + lid * 64), v);
        }
        esimd::barrier();

        const int row_quads_per_exp = hidden >> 2;
        const int global_quad = static_cast<int>(it.get_global_linear_id());
        const int total_quads = num_experts * row_quads_per_exp;
        if (global_quad >= total_quads) return;

        const int expert_idx = global_quad / row_quads_per_exp;
        const int row0 = (global_quad % row_quads_per_exp) << 2;
        const int slot_idx = selected ? selected[expert_idx] : expert_idx;
        if (slot_idx < 0) return;

        const MoeNf4NestedSlotDesc& slot = slots[slot_idx];
        const int half_k = intermediate >> 1;
        const int blocks_per_row = intermediate >> 6;
        const uint8_t* dw_base = slot.down_packed + static_cast<size_t>(row0) * half_k;
        const size_t sbase0 = static_cast<size_t>(row0) * blocks_per_row;
        const uint8_t* codes = slot.down_nested.codes;
        const float* n_abs = slot.down_nested.nested_absmax;
        const float n_off = slot.down_nested.offset;
        const bf16* in_h = h + static_cast<size_t>(expert_idx) * intermediate;

        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_x64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<float, 32> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);

        const int num_steps = intermediate >> 7; // intermediate / 128 (4 for I=512, 5 for I=640)
        for (int s = 0; s < num_steps; ++s) {
            const int k_base = s << 7;
            // Load and convert 128 bf16 activations ONCE, reused across all 4 output rows!
            esimd_simd<bf16, 64> x0_64 = esimd::block_load<bf16, 64>(in_h + k_base, props_x64);
            esimd_simd<bf16, 64> x1_64 = esimd::block_load<bf16, 64>(in_h + k_base + 64, props_x64);
            const esimd_simd<float, 32> x0_lo = esimd::convert<float>(x0_64.template select<32, 1>(0).read());
            const esimd_simd<float, 32> x0_hi = esimd::convert<float>(x0_64.template select<32, 1>(32).read());
            const esimd_simd<float, 32> x1_lo = esimd::convert<float>(x1_64.template select<32, 1>(0).read());
            const esimd_simd<float, 32> x1_hi = esimd::convert<float>(x1_64.template select<32, 1>(32).read());

            // Prefetch all 4 rows' 64B weights concurrently to saturate memory pipes.
            auto wu0 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(0) * half_k + (k_base >> 1)), props_w64);
            auto wu1 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(1) * half_k + (k_base >> 1)), props_w64);
            auto wu2 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(2) * half_k + (k_base >> 1)), props_w64);
            auto wu3 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(3) * half_k + (k_base >> 1)), props_w64);

            auto step_row = [&](esimd_simd<float, 32> cur_acc, size_t si,
                                esimd_simd<uint32_t, 16> wu) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 32> {
                float sc0 = 0.0f, sc1 = 0.0f;
                load_nested256_scales2(codes, n_abs, n_off, si, sc0, sc1);
                esimd_simd<uint8_t, 64> wb = wu.template bit_cast_view<uint8_t>().read();
                esimd_simd<uint32_t, 32> p0 = esimd::slm_gather<uint32_t, 32>(
                    esimd::convert<uint32_t>(wb.template select<32, 1>(0).read()) << 2);
                esimd_simd<uint32_t, 32> p1 = esimd::slm_gather<uint32_t, 32>(
                    esimd::convert<uint32_t>(wb.template select<32, 1>(32).read()) << 2);
                auto h0 = p0.template bit_cast_view<fp16>();
                auto h1 = p1.template bit_cast_view<fp16>();
                cur_acc += (esimd::convert<float>(h0.template select<32, 1>(0).read()) * x0_lo
                          + esimd::convert<float>(h0.template select<32, 1>(32).read()) * x0_hi) * sc0;
                cur_acc += (esimd::convert<float>(h1.template select<32, 1>(0).read()) * x1_lo
                          + esimd::convert<float>(h1.template select<32, 1>(32).read()) * x1_hi) * sc1;
                return cur_acc;
            };

            acc0 = step_row(acc0, sbase0 + static_cast<size_t>(0) * blocks_per_row + (s << 1), wu0);
            acc1 = step_row(acc1, sbase0 + static_cast<size_t>(1) * blocks_per_row + (s << 1), wu1);
            acc2 = step_row(acc2, sbase0 + static_cast<size_t>(2) * blocks_per_row + (s << 1), wu2);
            acc3 = step_row(acc3, sbase0 + static_cast<size_t>(3) * blocks_per_row + (s << 1), wu3);
        }

        esimd_simd<float, 4> out4;
        out4[0] = reduce_simd32(acc0);
        out4[1] = reduce_simd32(acc1);
        out4[2] = reduce_simd32(acc2);
        out4[3] = reduce_simd32(acc3);

        const int token = token_ids ? token_ids[expert_idx] : 0;
        const int rank = ranks ? ranks[expert_idx] : expert_idx;
        const size_t out_pos = (static_cast<size_t>(token) * top_k + rank) * hidden + row0;
        esimd::block_store<float, 4>(down_acc + out_pos, out4);
    }
};

// The router guarantees unique ids within each row. The matched row-zero WG
// writes both original rank slots. Its row-one peer exits before the SLM barrier.
SYCL_ESIMD_FUNCTION inline int find_top8_peer(const int* ids, int index, int expert) {
    const int other = index < 8 ? 8 : 0;
    auto candidates = esimd::block_load<int, 8>(ids + other);
    int peer = -1;
#pragma unroll
    for (int k = 0; k < 8; ++k)
        if (candidates[k] == expert) peer = other + k;
    return peer;
}

template<detail::RoutedMoeMode Mode>
struct RoutedProjection {
    static constexpr bool paired = Mode == detail::RoutedMoeMode::Pair;
    static constexpr bool tiled = Mode == detail::RoutedMoeMode::TileCachedL1L2;
    static constexpr auto weight_l1 = tiled ? esimd::cache_hint::cached : esimd::cache_hint::streaming;
    static constexpr auto weight_l2 = tiled ? esimd::cache_hint::cached : esimd::cache_hint::uncached;

    // Transpose the 16-slot x 16-tile grid without changing per-rank output indices.
    SYCL_ESIMD_FUNCTION static inline int logical_group(int group) {
        if constexpr (tiled) return ((group & 15) << 4) | (group >> 4);
        return group;
    }
};

// Device-routed Nested256 NF4 Gate+Up+SwiGLU for static L0 layer_cl inlining.
// Every WG owns 32 rows of a single (token, rank) slot (intermediate % 32 == 0).
// Cold/non-resident experts (layer_slot_map[router_ids[expert_idx]] < 0) exit immediately as a whole WG!
template<detail::RoutedMoeMode Mode>
struct EsimdMoeNested256GateUpSwigluRoutedKernel {
    static constexpr int kWg = 32;
    using Projection = RoutedProjection<Mode>;
    static constexpr int kSlmBytes = kMoeBaseSlmBytes;

    const MoeNf4NestedSlotDesc* resident_slots;
    const int* layer_slot_map;
    const int* router_ids;
    const float* nested_qmap;
    const bf16* x;
    bf16* h;
    int num_tokens;
    int top_k;
    int hidden;
    int intermediate;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int wg_row0 = Projection::logical_group(static_cast<int>(it.get_group(0))) * kWg;
        const int expert_idx = wg_row0 / intermediate;
        if (expert_idx >= num_tokens * top_k) return;
        const int exp_id = router_ids[expert_idx];
        const int slot_idx = (exp_id >= 0) ? layer_slot_map[exp_id] : -1;
        if (slot_idx < 0) return;

        const int peer = Projection::paired ? find_top8_peer(router_ids, expert_idx, exp_id) : -1;
        if (peer >= 0 && expert_idx >= 8) return;

        // Whole WG is active for this resident expert -> populate SLM LUTs.
        for (int b = lid; b < 256; b += kWg) {
            const uint16_t u0 = sycl::bit_cast<uint16_t>(fp16(kDefaultNf4QuantMap[(b >> 4) & 0xF]));
            const uint16_t u1 = sycl::bit_cast<uint16_t>(fp16(kDefaultNf4QuantMap[b & 0xF]));
            esimd::slm_scalar_store<uint32_t>(
                static_cast<uint32_t>(b * 4),
                static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16));
        }
        const MoeNf4NestedSlotDesc& slot = resident_slots[slot_idx];
        const float* qmap_src = nested_qmap ? nested_qmap : slot.gate_up_nested.nested_quant_map;
        if (lid < 16) {
            esimd_simd<float, 16> v = qmap_src ? esimd::block_load<float, 16>(qmap_src + lid * 16)
                                               : esimd_simd<float, 16>(0.0f);
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>(kNestedQmapSlmOff + lid * 64), v);
        }
        esimd::barrier();

        const int global_row = wg_row0 + lid;
        const int row = global_row - expert_idx * intermediate;
        if (row >= intermediate) return;

        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<Projection::weight_l1>,
            esimd::cache_hint_L2<Projection::weight_l2>};
        constexpr esimd::properties props_x64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        const int half_k = hidden >> 1;
        const int blocks_per_row = hidden >> 6;
        const uint8_t* gw_row = slot.gate_up_packed + static_cast<size_t>(row) * half_k;
        const uint8_t* uw_row = slot.gate_up_packed + static_cast<size_t>(row + intermediate) * half_k;
        const size_t g_sbase = static_cast<size_t>(row) * blocks_per_row;
        const size_t u_sbase = static_cast<size_t>(row + intermediate) * blocks_per_row;
        const uint8_t* codes = slot.gate_up_nested.codes;
        const float* n_abs = slot.gate_up_nested.nested_absmax;
        const float n_off = slot.gate_up_nested.offset;
        const int token = expert_idx / top_k;
        const bf16* token_x = x + static_cast<size_t>(token) * hidden;

        esimd_simd<float, 32> g_acc(0.0f);
        esimd_simd<float, 32> u_acc(0.0f);

        esimd_simd<float, 32> g_peer(0.0f), u_peer(0.0f);
        auto load_w256 = [&](const uint8_t* base, int k) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 256> {
            auto u = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(base + (k >> 1)), props_w64);
            return u.template bit_cast_view<uint8_t>().read();
        };
        auto load_w128 = [&](const uint8_t* base, int k) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 128> {
            auto u = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(base + (k >> 1)), props_w64);
            return u.template bit_cast_view<uint8_t>().read();
        };
        auto process_256 = [&](esimd_simd<uint8_t, 128> gwb,
                               esimd_simd<uint8_t, 128> uwb,
                               int k_base,
                               esimd_simd<float, 4> gscv,
                               esimd_simd<float, 4> uscv) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int k = k_base + (sub << 6);
                const float gsc = gscv[sub];
                const float usc = uscv[sub];
                esimd_simd<uint32_t, 32> goff =
                    esimd::convert<uint32_t>(gwb.template select<32, 1>(sub * 32).read()) << 2;
                esimd_simd<uint32_t, 32> gpairs = esimd::slm_gather<uint32_t, 32>(goff);

                esimd_simd<bf16, 64> x64 = esimd::block_load<bf16, 64>(token_x + k, props_x64);
                const esimd_simd<uint8_t, 32> uraw = uwb.template select<32, 1>(sub * 32).read();
                const esimd_simd<float, 32> uwe = esimd::convert<float>(decode_std_nf4_h32(uraw >> uint8_t(4)));
                const esimd_simd<float, 32> uwo = esimd::convert<float>(decode_std_nf4_h32(uraw & uint8_t(0xF)));
                u_acc += (uwe * esimd::convert<float>(x64.template select<32, 2>(0).read())
                        + uwo * esimd::convert<float>(x64.template select<32, 2>(1).read())) * usc;

                auto gh64 = gpairs.template bit_cast_view<fp16>();
                g_acc += (esimd::convert<float>(gh64.template select<32, 1>(0).read())
                              * esimd::convert<float>(x64.template select<32, 1>(0).read())
                        + esimd::convert<float>(gh64.template select<32, 1>(32).read())
                              * esimd::convert<float>(x64.template select<32, 1>(32).read())) * gsc;
                if constexpr (Projection::paired) {
                    if (peer >= 0) {
                        auto x2 = esimd::block_load<bf16, 64>(x + hidden + k, props_x64);
                        u_peer += (uwe * esimd::convert<float>(x2.template select<32, 2>(0).read())
                                + uwo * esimd::convert<float>(x2.template select<32, 2>(1).read())) * usc;
                        g_peer += (esimd::convert<float>(gh64.template select<32, 1>(0).read())
                                        * esimd::convert<float>(x2.template select<32, 1>(0).read())
                                + esimd::convert<float>(gh64.template select<32, 1>(32).read())
                                        * esimd::convert<float>(x2.template select<32, 1>(32).read())) * gsc;
                    }
                }
            }
        };

        if (hidden == 2048) {
            // Fast 35B path: batch-load all 32 gate & 32 up scales once before the K-loop (2 x 32B loads total).
            esimd_simd<float, 32> g_sc = load_nested256_scales32_aligned(codes, n_abs, n_off, g_sbase);
            esimd_simd<float, 32> u_sc = load_nested256_scales32_aligned(codes, n_abs, n_off, u_sbase);
            auto gw_cur = load_w256(gw_row, 0);
            auto uw_cur = load_w256(uw_row, 0);
#pragma unroll
            for (int b = 0; b < 3; ++b) {
                auto gw_nxt = load_w256(gw_row, (b + 1) << 9);
                auto uw_nxt = load_w256(uw_row, (b + 1) << 9);
                process_256(gw_cur.template select<128, 1>(0).read(),
                            uw_cur.template select<128, 1>(0).read(), b << 9,
                            g_sc.template select<4, 1>(b * 8).read(),
                            u_sc.template select<4, 1>(b * 8).read());
                process_256(gw_cur.template select<128, 1>(128).read(),
                            uw_cur.template select<128, 1>(128).read(), (b << 9) + 256,
                            g_sc.template select<4, 1>(b * 8 + 4).read(),
                            u_sc.template select<4, 1>(b * 8 + 4).read());
                gw_cur = gw_nxt; uw_cur = uw_nxt;
            }
            process_256(gw_cur.template select<128, 1>(0).read(),
                        uw_cur.template select<128, 1>(0).read(), 3 << 9,
                        g_sc.template select<4, 1>(24).read(),
                        u_sc.template select<4, 1>(24).read());
            process_256(gw_cur.template select<128, 1>(128).read(),
                        uw_cur.template select<128, 1>(128).read(), (3 << 9) + 256,
                        g_sc.template select<4, 1>(28).read(),
                        u_sc.template select<4, 1>(28).read());
        } else if ((hidden & 511) == 0) {
            const int total_blks = hidden >> 9;
            auto gw_cur = load_w256(gw_row, 0);
            auto uw_cur = load_w256(uw_row, 0);
            auto gs0_cur = load_nested256_scales4(codes, n_abs, n_off, g_sbase);
            auto gs1_cur = load_nested256_scales4(codes, n_abs, n_off, g_sbase + 4);
            auto us0_cur = load_nested256_scales4(codes, n_abs, n_off, u_sbase);
            auto us1_cur = load_nested256_scales4(codes, n_abs, n_off, u_sbase + 4);
            for (int b = 0; b < total_blks - 1; ++b) {
                auto gw_nxt = load_w256(gw_row, (b + 1) << 9);
                auto uw_nxt = load_w256(uw_row, (b + 1) << 9);
                auto gs0_nxt = load_nested256_scales4(codes, n_abs, n_off, g_sbase + ((b + 1) << 3));
                auto gs1_nxt = load_nested256_scales4(codes, n_abs, n_off, g_sbase + ((b + 1) << 3) + 4);
                auto us0_nxt = load_nested256_scales4(codes, n_abs, n_off, u_sbase + ((b + 1) << 3));
                auto us1_nxt = load_nested256_scales4(codes, n_abs, n_off, u_sbase + ((b + 1) << 3) + 4);
                process_256(gw_cur.template select<128, 1>(0).read(),
                            uw_cur.template select<128, 1>(0).read(), b << 9, gs0_cur, us0_cur);
                process_256(gw_cur.template select<128, 1>(128).read(),
                            uw_cur.template select<128, 1>(128).read(), (b << 9) + 256, gs1_cur, us1_cur);
                gw_cur = gw_nxt; uw_cur = uw_nxt;
                gs0_cur = gs0_nxt; gs1_cur = gs1_nxt;
                us0_cur = us0_nxt; us1_cur = us1_nxt;
            }
            const int lb = total_blks - 1;
            process_256(gw_cur.template select<128, 1>(0).read(),
                        uw_cur.template select<128, 1>(0).read(), lb << 9, gs0_cur, us0_cur);
            process_256(gw_cur.template select<128, 1>(128).read(),
                        uw_cur.template select<128, 1>(128).read(), (lb << 9) + 256, gs1_cur, us1_cur);
        } else {
            const int total_blks = hidden >> 8;
            auto gw_cur = load_w128(gw_row, 0);
            auto uw_cur = load_w128(uw_row, 0);
            auto gs_cur = load_nested256_scales4(codes, n_abs, n_off, g_sbase);
            auto us_cur = load_nested256_scales4(codes, n_abs, n_off, u_sbase);
            for (int b = 0; b < total_blks - 1; ++b) {
                auto gw_nxt = load_w128(gw_row, (b + 1) << 8);
                auto uw_nxt = load_w128(uw_row, (b + 1) << 8);
                auto gs_nxt = load_nested256_scales4(codes, n_abs, n_off, g_sbase + ((b + 1) << 2));
                auto us_nxt = load_nested256_scales4(codes, n_abs, n_off, u_sbase + ((b + 1) << 2));
                process_256(gw_cur, uw_cur, b << 8, gs_cur, us_cur);
                gw_cur = gw_nxt; uw_cur = uw_nxt; gs_cur = gs_nxt; us_cur = us_nxt;
            }
            process_256(gw_cur, uw_cur, (total_blks - 1) << 8, gs_cur, us_cur);
        }

        const float gsum = reduce_simd32(g_acc);
        const float usum = reduce_simd32(u_acc);
        const float sig = 1.0f / (1.0f + esimd::exp(-gsum));
        h[static_cast<size_t>(global_row)] = bf16((gsum * sig) * usum);
        if constexpr (Projection::paired) {
            if (peer >= 0) {
                const float g = reduce_simd32(g_peer);
                const float u = reduce_simd32(u_peer);
                const float sigma = 1.0f / (1.0f + esimd::exp(-g));
                h[size_t(peer) * intermediate + row] = bf16((g * sigma) * u);
            }
        }
    }
};

// Device-routed Nested256 NF4 Down projection to F32 rank accumulator.
// Every WG owns 128 output rows of a single (token, rank) slot (hidden % 128 == 0).
template<detail::RoutedMoeMode Mode>
struct EsimdMoeNested256DownToRankRoutedF32Kernel {
    static constexpr int kWg = 32;
    using Projection = RoutedProjection<Mode>;
    static constexpr int kRowsPerThread = 4;

    const MoeNf4NestedSlotDesc* resident_slots;
    const int* layer_slot_map;
    const int* router_ids;
    const float* nested_qmap;
    const bf16* h;
    float* down_acc;
    int num_tokens;
    int top_k;
    int intermediate;
    int hidden;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kMoeBaseSlmBytes>();
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int row_quads_per_exp = hidden >> 2;
        const int wg_quad0 = Projection::logical_group(static_cast<int>(it.get_group(0))) * kWg;
        const int expert_idx = wg_quad0 / row_quads_per_exp;
        if (expert_idx >= num_tokens * top_k) return;
        const int exp_id = router_ids[expert_idx];
        const int slot_idx = (exp_id >= 0) ? layer_slot_map[exp_id] : -1;
        if (slot_idx < 0) return;

        const int peer = Projection::paired ? find_top8_peer(router_ids, expert_idx, exp_id) : -1;
        if (peer >= 0 && expert_idx >= 8) return;

        for (int b = lid; b < 256; b += kWg) {
            const uint16_t u0 = sycl::bit_cast<uint16_t>(fp16(kDefaultNf4QuantMap[(b >> 4) & 0xF]));
            const uint16_t u1 = sycl::bit_cast<uint16_t>(fp16(kDefaultNf4QuantMap[b & 0xF]));
            esimd::slm_scalar_store<uint32_t>(
                static_cast<uint32_t>(b * 4),
                static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16));
        }
        const MoeNf4NestedSlotDesc& slot = resident_slots[slot_idx];
        const float* qmap_src = nested_qmap ? nested_qmap : slot.down_nested.nested_quant_map;
        if (lid < 16) {
            esimd_simd<float, 16> v = qmap_src ? esimd::block_load<float, 16>(qmap_src + lid * 16)
                                               : esimd_simd<float, 16>(0.0f);
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>(kNestedQmapSlmOff + lid * 64), v);
        }
        esimd::barrier();

        const int global_quad = wg_quad0 + lid;
        const int row0 = (global_quad - expert_idx * row_quads_per_exp) << 2;
        if (row0 >= hidden) return;

        const int half_k = intermediate >> 1;
        const int blocks_per_row = intermediate >> 6;
        const uint8_t* dw_base = slot.down_packed + static_cast<size_t>(row0) * half_k;
        const size_t sbase0 = static_cast<size_t>(row0) * blocks_per_row;
        const uint8_t* codes = slot.down_nested.codes;
        const float* n_abs = slot.down_nested.nested_absmax;
        const float n_off = slot.down_nested.offset;
        const bf16* in_h = h + static_cast<size_t>(expert_idx) * intermediate;

        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<Projection::weight_l1>,
            esimd::cache_hint_L2<Projection::weight_l2>};
        constexpr esimd::properties props_x64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        if constexpr (Projection::paired) {
            if (peer >= 0) {
                constexpr esimd::properties props_w32{
                    esimd::alignment<32>,
                    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                    esimd::cache_hint_L2<Projection::weight_l2>};
                const bf16* second = h + size_t(peer) * intermediate;
                const auto scales = load_nested256_scales32_aligned(codes, n_abs, n_off, sbase0);
                esimd_simd<float, 4> first_out, second_out;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    esimd_simd<float, 32> a(0.0f), b(0.0f);
                    #pragma unroll
                    for (int block = 0; block < 8; ++block) {
                        auto packed = esimd::block_load<uint32_t, 8>(
                            reinterpret_cast<const uint32_t*>(dw_base + j * 256 + block * 32), props_w32);
                        auto bytes = packed.template bit_cast_view<uint8_t>().read();
                        auto table = esimd::slm_gather<uint32_t, 32>(esimd::convert<uint32_t>(bytes) << 2);
                        auto w = table.template bit_cast_view<fp16>();
                        const auto lo = esimd::convert<float>(w.template select<32, 1>(0).read());
                        const auto hi = esimd::convert<float>(w.template select<32, 1>(32).read());
                        auto dot = [&](const bf16* input) SYCL_ESIMD_FUNCTION {
                            auto x = esimd::block_load<bf16, 64>(input + block * 64, props_x64);
                            return (lo * esimd::convert<float>(x.template select<32, 1>(0).read()) +
                                    hi * esimd::convert<float>(x.template select<32, 1>(32).read())) *
                                   float(scales[j * 8 + block]);
                        };
                        a += dot(in_h);
                        b += dot(second);
                    }
                    first_out[j] = reduce_simd32(a);
                    second_out[j] = reduce_simd32(b);
                }
                esimd::block_store<float, 4>(down_acc + size_t(expert_idx) * hidden + row0, first_out);
                esimd::block_store<float, 4>(down_acc + size_t(peer) * hidden + row0, second_out);
                return;
            }
        }
        esimd_simd<float, 32> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
        if (intermediate == 512) {
            // Fast 35B path: load all 32 aligned nested scales (4 rows x 8 blocks) once before the 4-step loop.
            esimd_simd<float, 32> sc32 = load_nested256_scales32_aligned(codes, n_abs, n_off, sbase0);
            auto step_s = [&]<int S>() SYCL_ESIMD_FUNCTION {
                constexpr int k_base = S << 7;
                esimd_simd<bf16, 64> x0_64 = esimd::block_load<bf16, 64>(in_h + k_base, props_x64);
                esimd_simd<bf16, 64> x1_64 = esimd::block_load<bf16, 64>(in_h + k_base + 64, props_x64);
                const esimd_simd<float, 32> x0_lo = esimd::convert<float>(x0_64.template select<32, 1>(0).read());
                const esimd_simd<float, 32> x0_hi = esimd::convert<float>(x0_64.template select<32, 1>(32).read());
                const esimd_simd<float, 32> x1_lo = esimd::convert<float>(x1_64.template select<32, 1>(0).read());
                const esimd_simd<float, 32> x1_hi = esimd::convert<float>(x1_64.template select<32, 1>(32).read());

                auto wu0 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + 0 * 256 + (k_base >> 1)), props_w64);
                auto wu1 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + 1 * 256 + (k_base >> 1)), props_w64);
                auto wu2 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + 2 * 256 + (k_base >> 1)), props_w64);
                auto wu3 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + 3 * 256 + (k_base >> 1)), props_w64);

                auto step_row = [&](esimd_simd<float, 32> cur_acc, float sc0, float sc1,
                                    esimd_simd<uint32_t, 16> wu) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 32> {
                    esimd_simd<uint8_t, 64> wb = wu.template bit_cast_view<uint8_t>().read();
                    esimd_simd<uint32_t, 32> p0 = esimd::slm_gather<uint32_t, 32>(
                        esimd::convert<uint32_t>(wb.template select<32, 1>(0).read()) << 2);
                    esimd_simd<uint32_t, 32> p1 = esimd::slm_gather<uint32_t, 32>(
                        esimd::convert<uint32_t>(wb.template select<32, 1>(32).read()) << 2);
                    auto h0 = p0.template bit_cast_view<fp16>();
                    auto h1 = p1.template bit_cast_view<fp16>();
                    cur_acc += (esimd::convert<float>(h0.template select<32, 1>(0).read()) * x0_lo
                              + esimd::convert<float>(h0.template select<32, 1>(32).read()) * x0_hi) * sc0;
                    cur_acc += (esimd::convert<float>(h1.template select<32, 1>(0).read()) * x1_lo
                              + esimd::convert<float>(h1.template select<32, 1>(32).read()) * x1_hi) * sc1;
                    return cur_acc;
                };

                acc0 = step_row(acc0, float(sc32[0 * 8 + S * 2]), float(sc32[0 * 8 + S * 2 + 1]), wu0);
                acc1 = step_row(acc1, float(sc32[1 * 8 + S * 2]), float(sc32[1 * 8 + S * 2 + 1]), wu1);
                acc2 = step_row(acc2, float(sc32[2 * 8 + S * 2]), float(sc32[2 * 8 + S * 2 + 1]), wu2);
                acc3 = step_row(acc3, float(sc32[3 * 8 + S * 2]), float(sc32[3 * 8 + S * 2 + 1]), wu3);
            };
            step_s.template operator()<0>();
            step_s.template operator()<1>();
            step_s.template operator()<2>();
            step_s.template operator()<3>();
        } else {
        const int num_steps = intermediate >> 7;
        for (int s = 0; s < num_steps; ++s) {
            const int k_base = s << 7;
            esimd_simd<bf16, 64> x0_64 = esimd::block_load<bf16, 64>(in_h + k_base, props_x64);
            esimd_simd<bf16, 64> x1_64 = esimd::block_load<bf16, 64>(in_h + k_base + 64, props_x64);
            const esimd_simd<float, 32> x0_lo = esimd::convert<float>(x0_64.template select<32, 1>(0).read());
            const esimd_simd<float, 32> x0_hi = esimd::convert<float>(x0_64.template select<32, 1>(32).read());
            const esimd_simd<float, 32> x1_lo = esimd::convert<float>(x1_64.template select<32, 1>(0).read());
            const esimd_simd<float, 32> x1_hi = esimd::convert<float>(x1_64.template select<32, 1>(32).read());

            auto wu0 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(0) * half_k + (k_base >> 1)), props_w64);
            auto wu1 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(1) * half_k + (k_base >> 1)), props_w64);
            auto wu2 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(2) * half_k + (k_base >> 1)), props_w64);
            auto wu3 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(dw_base + static_cast<size_t>(3) * half_k + (k_base >> 1)), props_w64);

            auto step_row = [&](esimd_simd<float, 32> cur_acc, size_t si,
                                esimd_simd<uint32_t, 16> wu) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 32> {
                float sc0 = 0.0f, sc1 = 0.0f;
                load_nested256_scales2(codes, n_abs, n_off, si, sc0, sc1);
                esimd_simd<uint8_t, 64> wb = wu.template bit_cast_view<uint8_t>().read();
                esimd_simd<uint32_t, 32> p0 = esimd::slm_gather<uint32_t, 32>(
                    esimd::convert<uint32_t>(wb.template select<32, 1>(0).read()) << 2);
                esimd_simd<uint32_t, 32> p1 = esimd::slm_gather<uint32_t, 32>(
                    esimd::convert<uint32_t>(wb.template select<32, 1>(32).read()) << 2);
                auto h0 = p0.template bit_cast_view<fp16>();
                auto h1 = p1.template bit_cast_view<fp16>();
                cur_acc += (esimd::convert<float>(h0.template select<32, 1>(0).read()) * x0_lo
                          + esimd::convert<float>(h0.template select<32, 1>(32).read()) * x0_hi) * sc0;
                cur_acc += (esimd::convert<float>(h1.template select<32, 1>(0).read()) * x1_lo
                          + esimd::convert<float>(h1.template select<32, 1>(32).read()) * x1_hi) * sc1;
                return cur_acc;
            };

            acc0 = step_row(acc0, sbase0 + static_cast<size_t>(0) * blocks_per_row + (s << 1), wu0);
            acc1 = step_row(acc1, sbase0 + static_cast<size_t>(1) * blocks_per_row + (s << 1), wu1);
            acc2 = step_row(acc2, sbase0 + static_cast<size_t>(2) * blocks_per_row + (s << 1), wu2);
            acc3 = step_row(acc3, sbase0 + static_cast<size_t>(3) * blocks_per_row + (s << 1), wu3);
        }
        }

        esimd_simd<float, 4> out4;
        out4[0] = reduce_simd32(acc0);
        out4[1] = reduce_simd32(acc1);
        out4[2] = reduce_simd32(acc2);
        out4[3] = reduce_simd32(acc3);

        const size_t out_pos = static_cast<size_t>(expert_idx) * hidden + row0;
        esimd::block_store<float, 4>(down_acc + out_pos, out4);
    }
};

// =========================================================================
// 2B. Zero-Spill ESIMD GQA-Fused Block-Native Sparse QSA & INT8/BF16 KV SDPA (D=256)
// =========================================================================
constexpr int kQsaSdpaPartStride = 272; // [0]=m, [1]=l, [16..271]=acc[0..255] (64B aligned)

template <bool IsInt8, int HeadsPerKv>
SYCL_ESIMD_FUNCTION inline void run_sdpa_qsa256_p1(
    sycl::nd_item<1> it,
    const bf16* Q, const void* K, const void* V,
    const float* k_scale, const float* v_scale,
    float* partials, const int* active_blocks, const int* active_indices,
    const GraphControl* ctrl,
    int rows, int num_heads, int num_kv_heads, int kv_stride, int split,
    int effective_len, int num_active_blocks, int active_blocks_stride,
    int row_start_pos, float scale) {
    constexpr int kD = 256;
    constexpr int kHalfD = 128;
    constexpr int kWg = HeadsPerKv * 2;
    constexpr int kElemBytes = IsInt8 ? 1 : 2;
    constexpr int kRowBytes = kD * kElemBytes;
    constexpr int kHalfBytes = kHalfD * kElemBytes;
    constexpr int kKvBlkBytes = 4 * 2 * kRowBytes;
    constexpr int kScOffInSlot = kKvBlkBytes;
    constexpr int kDotOffInSlot = kKvBlkBytes + 64;
    constexpr int kDotBytes = ((HeadsPerKv * 32 + 63) / 64) * 64;
    constexpr int kSlotStride = kDotOffInSlot + kDotBytes;
    constexpr int kSlmBytes = kSlotStride; // Single slot halves SLM -> 2x max WG residency!

    esimd::slm_init<kSlmBytes>();
    const int g = static_cast<int>(it.get_group(0));
    const int slice = g % split;
    const int rk = g / split;
    const int kv_h = rk % num_kv_heads;
    const int row = rk / num_kv_heads;
    if (row >= rows) return;

    const int tid = static_cast<int>(it.get_local_linear_id());
    const int h_local = tid >> 1;
    const int d_half = tid & 1;
    const int q_head = kv_h * HeadsPerKv + h_local;

    int eff_len = effective_len;
    int n_blocks = num_active_blocks;
    if (ctrl != nullptr) {
        const int vis_len = ctrl[row].seq_len;
        if (active_blocks != nullptr) {
            const int blk_cap = (num_active_blocks > 0) ? num_active_blocks : (vis_len >> 2);
            n_blocks = std::min(vis_len >> 2, blk_cap);
            eff_len = n_blocks * 4 + (vis_len & 3);
        } else {
            n_blocks = 0;
            eff_len = vis_len;
        }
    } else if (row_start_pos >= 0 && active_blocks != nullptr) {
        const int vis_len = row_start_pos + row + 1;
        n_blocks = std::min(vis_len >> 2, num_active_blocks);
        eff_len = n_blocks * 4 + (vis_len & 3);
    }

    const int* row_ab = active_blocks
        ? (active_blocks + static_cast<size_t>(row) * active_blocks_stride)
        : nullptr;

    constexpr esimd::properties props_kv{
        esimd::alignment<16>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    const bf16* q_ptr = Q + (static_cast<size_t>(row) * num_heads + q_head) * kD + d_half * kHalfD;
    esimd_simd<bf16, 64> q_b0 = esimd::block_load<bf16, 64>(q_ptr);
    esimd_simd<bf16, 64> q_b1 = esimd::block_load<bf16, 64>(q_ptr + 64);
    const esimd_simd<float, 32> q0 = esimd::convert<float>(q_b0.template select<32, 1>(0).read());
    const esimd_simd<float, 32> q1 = esimd::convert<float>(q_b0.template select<32, 1>(32).read());
    const esimd_simd<float, 32> q2 = esimd::convert<float>(q_b1.template select<32, 1>(0).read());
    const esimd_simd<float, 32> q3 = esimd::convert<float>(q_b1.template select<32, 1>(32).read());

    esimd_simd<float, 32> a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);
    float m = -1.0e38f;
    float l = 0.0f;

    const size_t kv_head_off = static_cast<size_t>(kv_h) * kv_stride;
    const uint8_t* k_base = static_cast<const uint8_t*>(K) + kv_head_off * kRowBytes;
    const uint8_t* v_base = static_cast<const uint8_t*>(V) + kv_head_off * kRowBytes;
    const float* ks_base = IsInt8 ? (k_scale + kv_head_off) : nullptr;
    const float* vs_base = IsInt8 ? (v_scale + kv_head_off) : nullptr;

    const int total_blks = (eff_len + 3) >> 2;
    for (int blk = slice; blk < total_blks; blk += split) {
        const int base_t = blk << 2;
        const bool full_blk = (base_t + 4 <= eff_len);

        for (int ld = tid; ld < 16; ld += kWg) {
            const int u = ld >> 2;
            const int is_v = (ld >> 1) & 1;
            const int half = ld & 1;
            const int t = base_t + u;
            const uint32_t dst_off = static_cast<uint32_t>((u * 2 + is_v) * kRowBytes + half * kHalfBytes);
            if (full_blk || t < eff_len) {
                int cache_t = t;
                if (row_ab != nullptr) {
                    if (t < n_blocks * 4) {
                        cache_t = row_ab[t >> 2] * 4 + (t & 3);
                    } else {
                        cache_t = row_ab[n_blocks + (t - n_blocks * 4)];
                    }
                } else if (active_indices != nullptr) {
                    cache_t = active_indices[t];
                }
                const uint8_t* src_ptr = (is_v ? v_base : k_base) +
                    static_cast<size_t>(cache_t) * kRowBytes + half * kHalfBytes;
                if constexpr (IsInt8) {
                    esimd_simd<uint32_t, 32> v32 = esimd::block_load<uint32_t, 32>(
                        reinterpret_cast<const uint32_t*>(src_ptr), props_kv);
                    esimd::slm_block_store<uint32_t, 32>(dst_off, v32);
                    if (half == 0) {
                        const float sc = is_v ? vs_base[cache_t] : ks_base[cache_t];
                        esimd::slm_scalar_store<float>(
                            static_cast<uint32_t>(kScOffInSlot + (is_v * 4 + u) * 4), sc);
                    }
                } else {
                    esimd_simd<uint32_t, 64> v64 = esimd::block_load<uint32_t, 64>(
                        reinterpret_cast<const uint32_t*>(src_ptr), props_kv);
                    esimd::slm_block_store<uint32_t, 64>(dst_off, v64);
                }
            }
        }
        esimd::barrier();

        esimd_simd<float, 4> k_sc(1.0f);
        if constexpr (IsInt8) {
            k_sc = esimd::slm_block_load<float, 4>(kScOffInSlot);
        }
        esimd_simd<float, 4> hdots(0.0f);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (full_blk || base_t + u < eff_len) {
                const uint32_t k_off = static_cast<uint32_t>((u * 2 + 0) * kRowBytes + d_half * kHalfBytes);
                esimd_simd<float, 32> d_acc;
                if constexpr (IsInt8) {
                    esimd_simd<uint32_t, 32> ku = esimd::slm_block_load<uint32_t, 32>(k_off);
                    auto kb = ku.template bit_cast_view<int8_t>();
                    d_acc  = q0 * esimd::convert<float>(kb.template select<32, 1>(0).read());
                    d_acc += q1 * esimd::convert<float>(kb.template select<32, 1>(32).read());
                    d_acc += q2 * esimd::convert<float>(kb.template select<32, 1>(64).read());
                    d_acc += q3 * esimd::convert<float>(kb.template select<32, 1>(96).read());
                    hdots[u] = reduce_simd32(d_acc) * float(k_sc[u]);
                } else {
                    esimd_simd<uint32_t, 64> ku = esimd::slm_block_load<uint32_t, 64>(k_off);
                    auto kb = ku.template bit_cast_view<bf16>();
                    d_acc  = q0 * esimd::convert<float>(kb.template select<32, 1>(0).read());
                    d_acc += q1 * esimd::convert<float>(kb.template select<32, 1>(32).read());
                    d_acc += q2 * esimd::convert<float>(kb.template select<32, 1>(64).read());
                    d_acc += q3 * esimd::convert<float>(kb.template select<32, 1>(96).read());
                    hdots[u] = reduce_simd32(d_acc);
                }
            }
        }
        esimd::slm_block_store<float, 4>(
            static_cast<uint32_t>(kDotOffInSlot + (h_local * 2 + d_half) * 16), hdots);
        esimd::barrier();

        const esimd_simd<float, 4> d0 = esimd::slm_block_load<float, 4>(
            static_cast<uint32_t>(kDotOffInSlot + (h_local * 2 + 0) * 16));
        const esimd_simd<float, 4> d1 = esimd::slm_block_load<float, 4>(
            static_cast<uint32_t>(kDotOffInSlot + (h_local * 2 + 1) * 16));
        esimd_simd<float, 4> scores = (d0 + d1) * scale;

        if (full_blk) {
            float m01 = (float(scores[0]) > float(scores[1])) ? float(scores[0]) : float(scores[1]);
            float m23 = (float(scores[2]) > float(scores[3])) ? float(scores[2]) : float(scores[3]);
            const float blk_max = (m01 > m23) ? m01 : m23;
            const float m_new = (l > 0.0f && m > blk_max) ? m : blk_max;
            const float alpha = (l > 0.0f) ? esimd::exp(m - m_new) : 0.0f;
            l *= alpha;
            a0 *= alpha; a1 *= alpha; a2 *= alpha; a3 *= alpha;

            esimd_simd<float, 4> p4 = esimd::exp(scores - m_new);
            l += (float(p4[0]) + float(p4[1])) + (float(p4[2]) + float(p4[3]));
            esimd_simd<float, 4> pv4 = p4;
            if constexpr (IsInt8) {
                pv4 *= esimd::slm_block_load<float, 4>(kScOffInSlot + 16u);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float pv = pv4[u];
                const uint32_t v_off = static_cast<uint32_t>((u * 2 + 1) * kRowBytes + d_half * kHalfBytes);
                if constexpr (IsInt8) {
                    esimd_simd<uint32_t, 32> vu = esimd::slm_block_load<uint32_t, 32>(v_off);
                    auto vb = vu.template bit_cast_view<int8_t>();
                    a0 += esimd::convert<float>(vb.template select<32, 1>(0).read()) * pv;
                    a1 += esimd::convert<float>(vb.template select<32, 1>(32).read()) * pv;
                    a2 += esimd::convert<float>(vb.template select<32, 1>(64).read()) * pv;
                    a3 += esimd::convert<float>(vb.template select<32, 1>(96).read()) * pv;
                } else {
                    esimd_simd<uint32_t, 64> vu = esimd::slm_block_load<uint32_t, 64>(v_off);
                    auto vb = vu.template bit_cast_view<bf16>();
                    a0 += esimd::convert<float>(vb.template select<32, 1>(0).read()) * pv;
                    a1 += esimd::convert<float>(vb.template select<32, 1>(32).read()) * pv;
                    a2 += esimd::convert<float>(vb.template select<32, 1>(64).read()) * pv;
                    a3 += esimd::convert<float>(vb.template select<32, 1>(96).read()) * pv;
                }
            }
            m = m_new;
        } else {
            const int valid_n = eff_len - base_t;
            if (valid_n > 0) {
                float blk_max = -1.0e38f;
                for (int u = 0; u < valid_n; ++u) {
                    const float su = scores[u];
                    if (su > blk_max) blk_max = su;
                }
                const float m_new = (l > 0.0f && m > blk_max) ? m : blk_max;
                const float alpha = (l > 0.0f) ? esimd::exp(m - m_new) : 0.0f;
                l *= alpha;
                a0 *= alpha; a1 *= alpha; a2 *= alpha; a3 *= alpha;

                esimd_simd<float, 4> v_sc(1.0f);
                if constexpr (IsInt8) {
                    v_sc = esimd::slm_block_load<float, 4>(kScOffInSlot + 16u);
                }
                for (int u = 0; u < valid_n; ++u) {
                    const float p = esimd::exp(float(scores[u]) - m_new);
                    l += p;
                    const float pv = IsInt8 ? (p * float(v_sc[u])) : p;
                    const uint32_t v_off = static_cast<uint32_t>((u * 2 + 1) * kRowBytes + d_half * kHalfBytes);
                    if constexpr (IsInt8) {
                        esimd_simd<uint32_t, 32> vu = esimd::slm_block_load<uint32_t, 32>(v_off);
                        auto vb = vu.template bit_cast_view<int8_t>();
                        a0 += esimd::convert<float>(vb.template select<32, 1>(0).read()) * pv;
                        a1 += esimd::convert<float>(vb.template select<32, 1>(32).read()) * pv;
                        a2 += esimd::convert<float>(vb.template select<32, 1>(64).read()) * pv;
                        a3 += esimd::convert<float>(vb.template select<32, 1>(96).read()) * pv;
                    } else {
                        esimd_simd<uint32_t, 64> vu = esimd::slm_block_load<uint32_t, 64>(v_off);
                        auto vb = vu.template bit_cast_view<bf16>();
                        a0 += esimd::convert<float>(vb.template select<32, 1>(0).read()) * pv;
                        a1 += esimd::convert<float>(vb.template select<32, 1>(32).read()) * pv;
                        a2 += esimd::convert<float>(vb.template select<32, 1>(64).read()) * pv;
                        a3 += esimd::convert<float>(vb.template select<32, 1>(96).read()) * pv;
                    }
                }
                m = m_new;
            }
        }
        esimd::barrier();
    }

    float* p_dst = partials +
        ((static_cast<size_t>(row) * num_heads + q_head) * split + slice) * kQsaSdpaPartStride;
    if (d_half == 0) {
        p_dst[0] = m;
        p_dst[1] = l;
    }
    float* a_dst = p_dst + 16 + d_half * kHalfD;
    esimd::block_store<float, 32>(a_dst + 0,  a0);
    esimd::block_store<float, 32>(a_dst + 32, a1);
    esimd::block_store<float, 32>(a_dst + 64, a2);
    esimd::block_store<float, 32>(a_dst + 96, a3);
}

// Strict zero-dead-arg kernel functors (BF16 = 17 L0 args, INT8 = 19 L0 args).
template <int HeadsPerKv>
struct EsimdSdpaQsa256Phase1Bf16Kernel {
    static constexpr int kWg = HeadsPerKv * 2;
    const bf16* Q;
    const void* K;
    const void* V;
    float* partials;
    const int* active_blocks;
    const int* active_indices;
    const GraphControl* ctrl;
    int rows;
    int num_heads;
    int num_kv_heads;
    int kv_stride;
    int split;
    int effective_len;
    int num_active_blocks;
    int active_blocks_stride;
    int row_start_pos;
    float scale;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        run_sdpa_qsa256_p1<false, HeadsPerKv>(
            it, Q, K, V, nullptr, nullptr, partials, active_blocks, active_indices, ctrl,
            rows, num_heads, num_kv_heads, kv_stride, split,
            effective_len, num_active_blocks, active_blocks_stride, row_start_pos, scale);
    }
};

template <int HeadsPerKv>
struct EsimdSdpaQsa256Phase1I8Kernel {
    static constexpr int kWg = HeadsPerKv * 2;
    const bf16* Q;
    const void* K;
    const void* V;
    const float* k_scale;
    const float* v_scale;
    float* partials;
    const int* active_blocks;
    const int* active_indices;
    const GraphControl* ctrl;
    int rows;
    int num_heads;
    int num_kv_heads;
    int kv_stride;
    int split;
    int effective_len;
    int num_active_blocks;
    int active_blocks_stride;
    int row_start_pos;
    float scale;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        run_sdpa_qsa256_p1<true, HeadsPerKv>(
            it, Q, K, V, k_scale, v_scale, partials, active_blocks, active_indices, ctrl,
            rows, num_heads, num_kv_heads, kv_stride, split,
            effective_len, num_active_blocks, active_blocks_stride, row_start_pos, scale);
    }
};

template <bool HasGate>
SYCL_ESIMD_FUNCTION inline void run_sdpa_qsa256_merge(
    sycl::nd_item<1> it, const float* partials, const bf16* gate_z, bf16* O,
    int rows, int num_heads, int split) {
    // Cooperative SLM reduction for up to 128 splits (16 threads compute exp weights in parallel).
    constexpr int kMaxFastSplit = 128;
    constexpr int kWeightsOff = 0;     // 128 * 4 = 512 B
    constexpr int kRedMOff    = 512;   // 16 * 4  = 64 B
    constexpr int kRedLOff    = 576;   // 16 * 4  = 64 B
    constexpr int kSlmBytes   = 640;
    esimd::slm_init<kSlmBytes>();

    const int rh = static_cast<int>(it.get_group(0));
    if (rh >= rows * num_heads) return;
    const int lid = static_cast<int>(it.get_local_linear_id());
    const int d0 = lid * 16;

    const float* p_head = partials + static_cast<size_t>(rh) * split * kQsaSdpaPartStride;

    if (split <= kMaxFastSplit) {
        float my_m = -1.0e38f;
        for (int s = lid; s < split; s += 16) {
            const float* ps = p_head + static_cast<size_t>(s) * kQsaSdpaPartStride;
            if (ps[1] > 0.0f && ps[0] > my_m) my_m = ps[0];
        }
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(kRedMOff + lid * 4), my_m);
        esimd::barrier();

        esimd_simd<float, 16> m16 = esimd::slm_block_load<float, 16>(kRedMOff);
        esimd_simd<float, 8> m8 = esimd::max<float>(m16.template select<8, 1>(0).read(), m16.template select<8, 1>(8).read());
        esimd_simd<float, 4> m4 = esimd::max<float>(m8.template select<4, 1>(0).read(), m8.template select<4, 1>(4).read());
        const float m01 = (float(m4[0]) > float(m4[1])) ? float(m4[0]) : float(m4[1]);
        const float m23 = (float(m4[2]) > float(m4[3])) ? float(m4[2]) : float(m4[3]);
        const float m_all = (m01 > m23) ? m01 : m23;

        float my_l = 0.0f;
        for (int s = lid; s < split; s += 16) {
            const float* ps = p_head + static_cast<size_t>(s) * kQsaSdpaPartStride;
            const float ls = ps[1];
            float w = 0.0f;
            if (ls > 0.0f) {
                w = esimd::exp(ps[0] - m_all);
                my_l += ls * w;
            }
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(kWeightsOff + s * 4), w);
        }
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(kRedLOff + lid * 4), my_l);
        esimd::barrier();

        esimd_simd<float, 16> l16 = esimd::slm_block_load<float, 16>(kRedLOff);
        esimd_simd<float, 8> l8 = l16.template select<8, 1>(0).read() + l16.template select<8, 1>(8).read();
        esimd_simd<float, 4> l4 = l8.template select<4, 1>(0).read() + l8.template select<4, 1>(4).read();
        const float l_all = (float(l4[0]) + float(l4[1])) + (float(l4[2]) + float(l4[3]));

        esimd_simd<float, 16> acc(0.0f);
        for (int s = 0; s < split; ++s) {
            const float w = esimd::slm_scalar_load<float>(static_cast<uint32_t>(kWeightsOff + s * 4));
            if (w > 0.0f) {
                const float* ps = p_head + static_cast<size_t>(s) * kQsaSdpaPartStride;
                acc += esimd::block_load<float, 16>(ps + 16 + d0) * w;
            }
        }
        esimd_simd<float, 16> out = (l_all > 0.0f) ? (acc * (1.0f / l_all)) : esimd_simd<float, 16>(0.0f);
        esimd_simd<bf16, 16> out_bf16 = esimd::convert<bf16>(out);
        const size_t out_off = static_cast<size_t>(rh) * 256 + d0;
        if constexpr (HasGate) {
            esimd_simd<float, 16> val = esimd::convert<float>(out_bf16);
            esimd_simd<float, 16> z = esimd::convert<float>(esimd::block_load<bf16, 16>(gate_z + out_off));
            esimd_simd<float, 16> g = 1.0f / (1.0f + esimd::exp(-z));
            out_bf16 = esimd::convert<bf16>(val * g);
        }
        esimd::block_store<bf16, 16>(O + out_off, out_bf16);
        return;
    }

    float m_all = -1.0e38f;
    for (int s = 0; s < split; ++s) {
        const float* ps = p_head + static_cast<size_t>(s) * kQsaSdpaPartStride;
        if (ps[1] > 0.0f) {
            const float ms = ps[0];
            if (ms > m_all) m_all = ms;
        }
    }

    float l_all = 0.0f;
    esimd_simd<float, 16> acc(0.0f);
    for (int s = 0; s < split; ++s) {
        const float* ps = p_head + static_cast<size_t>(s) * kQsaSdpaPartStride;
        const float ls = ps[1];
        if (ls > 0.0f) {
            const float w = esimd::exp(ps[0] - m_all);
            l_all += ls * w;
            acc += esimd::block_load<float, 16>(ps + 16 + d0) * w;
        }
    }

    esimd_simd<float, 16> out = (l_all > 0.0f) ? (acc * (1.0f / l_all)) : esimd_simd<float, 16>(0.0f);
    esimd_simd<bf16, 16> out_bf16 = esimd::convert<bf16>(out);
    const size_t out_off = static_cast<size_t>(rh) * 256 + d0;
    if constexpr (HasGate) {
        esimd_simd<float, 16> val = esimd::convert<float>(out_bf16);
        esimd_simd<float, 16> z = esimd::convert<float>(esimd::block_load<bf16, 16>(gate_z + out_off));
        esimd_simd<float, 16> g = 1.0f / (1.0f + esimd::exp(-z));
        out_bf16 = esimd::convert<bf16>(val * g);
    }
    esimd::block_store<bf16, 16>(O + out_off, out_bf16);
}

// Strict zero-dead-arg merge functors (NoGate = 5 L0 args, Gate = 6 L0 args).
struct EsimdSdpaQsa256MergeNoGateKernel {
    static constexpr int kWg = 16;
    const float* partials;
    bf16* O;
    int rows;
    int num_heads;
    int split;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        run_sdpa_qsa256_merge<false>(it, partials, nullptr, O, rows, num_heads, split);
    }
};

struct EsimdSdpaQsa256MergeGateKernel {
    static constexpr int kWg = 16;
    const float* partials;
    const bf16* gate_z;
    bf16* O;
    int rows;
    int num_heads;
    int split;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        run_sdpa_qsa256_merge<true>(it, partials, gate_z, O, rows, num_heads, split);
    }
};

// =========================================================================
// 3. ESIMD Single-Pass GRF-Resident Gated DeltaNet Decode
// =========================================================================

SYCL_ESIMD_FUNCTION inline esimd_simd<float, 8> esimd_silu8(esimd_simd<float, 8> x) {
    return x / (esimd_simd<float, 8>(1.0f) + esimd::exp(-x));
}

SYCL_ESIMD_FUNCTION inline esimd_simd<float, 8> esimd_sigmoid8(esimd_simd<float, 8> x) {
    return esimd_simd<float, 8>(1.0f) / (esimd_simd<float, 8>(1.0f) + esimd::exp(-x));
}

SYCL_ESIMD_FUNCTION inline float esimd_softplus_scalar(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return esimd::exp(x);
    return esimd::log(1.0f + esimd::exp(x));
}

// Single-Pass GRF-Resident 256B-Load Gated DeltaNet Decode (head_dim=128, kernel=4, conv_rows=3).
// 64 threads/head = 32 row-groups x 2 col-tiles (each thread owns 4 rows x 64 floats = 256B max LSC msg).
// Keeps all 4x64 floats (32 GRFs) resident in registers: reads S from VRAM once (L2::uncached) and writes
// updated S once (L2::write_back), doubling active HW threads (32 heads -> 2048 threads) and halving traffic.
template <bool SigmoidGate>
struct EsimdGdnDecodeBf16Kernel {
    static constexpr int kD = 128;
    static constexpr int kRowSplit = 32;
    static constexpr int kColTiles = 2;
    static constexpr int kWg = kRowSplit * kColTiles; // 64
    static constexpr int kRowsPerT = kD / kRowSplit;  // 4
    static constexpr int kTileCols = kD / kColTiles;  // 64 (256B)

    static constexpr int kQOff = 0;           // 512 B
    static constexpr int kKOff = 512;         // 512 B
    static constexpr int kVOff = 1024;        // 512 B
    static constexpr int kZOff = 1536;        // 512 B
    static constexpr int kRedQOff = 2048;     // 128 B (32 * 4)
    static constexpr int kRedKOff = 2176;     // 128 B (32 * 4)
    static constexpr int kRedBufOff = 2304;   // 16384 B (32 * 128 * 4)
    static constexpr int kStage2Off = 18688;  // 2048 B  (4 * 128 * 4)
    static constexpr int kSlmBytes = 20736;   // 20.25 KB

    const bf16* linear_all;
    const bf16* conv_w;
    const float* norm_w;
    const float* a_log;
    const bf16* dt_bias;
    float* state;
    const float* conv_state;
    bf16* out;
    int conv_head;
    const int* conv_head_dev;
    int q_heads;
    int v_heads;
    float eps;
    float scale;
    const float* state_in;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int hv = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int r_tid = tid >> 1;    // 0..31
        const int c_tile = tid & 1;    // 0 or 1
        const int r0 = r_tid * kRowsPerT;
        const int col0 = c_tile * kTileCols;

        const int group_size = v_heads / q_heads;
        const int hk = hv / group_size;
        const int q_dim = q_heads * kD;
        const int v_dim = v_heads * kD;
        const int qkv_dim = 2 * q_dim + v_dim;

        // Phase 1: Conv1D + SiLU on tid 0..31 (4 channels/thread).
        esimd_simd<float, 4> q4(0.0f), k4(0.0f);
        if (tid < 32) {
            const int c0 = tid * 4;
            const int raw_head = conv_head_dev ? conv_head_dev[0] : conv_head;
            const int local_head = ((raw_head % 3) + 3) % 3;
            const int row0 = local_head;
            const int row1 = (local_head + 1) % 3;
            const int row2 = (local_head + 2) % 3;

            auto reduce4 = [](esimd_simd<float, 4> v) SYCL_ESIMD_FUNCTION -> float {
                return (float(v[0]) + float(v[1])) + (float(v[2]) + float(v[3]));
            };
            auto silu4 = [](esimd_simd<float, 4> x) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
                return x / (1.0f + esimd::exp(-x));
            };
            auto conv4 = [&](int ch_base) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
                const esimd_simd<float, 4> t0 = esimd::block_load<float, 4>(
                    conv_state + static_cast<size_t>(row0) * qkv_dim + ch_base);
                const esimd_simd<float, 4> t1 = esimd::block_load<float, 4>(
                    conv_state + static_cast<size_t>(row1) * qkv_dim + ch_base);
                const esimd_simd<float, 4> t2 = esimd::block_load<float, 4>(
                    conv_state + static_cast<size_t>(row2) * qkv_dim + ch_base);
                const esimd_simd<float, 4> t3 = esimd::convert<float>(
                    esimd::block_load<bf16, 4>(linear_all + ch_base));
                esimd_simd<bf16, 16> w16 = esimd::block_load<bf16, 16>(
                    conv_w + static_cast<size_t>(ch_base) * 4);
                const esimd_simd<float, 4> w0 = esimd::convert<float>(w16.template select<4, 4>(0).read());
                const esimd_simd<float, 4> w1 = esimd::convert<float>(w16.template select<4, 4>(1).read());
                const esimd_simd<float, 4> w2 = esimd::convert<float>(w16.template select<4, 4>(2).read());
                const esimd_simd<float, 4> w3 = esimd::convert<float>(w16.template select<4, 4>(3).read());
                return silu4(t0 * w0 + t1 * w1 + t2 * w2 + t3 * w3);
            };

            q4 = conv4(hk * kD + c0);
            k4 = conv4(q_dim + hk * kD + c0);
            const esimd_simd<float, 4> v4 = conv4(2 * q_dim + hv * kD + c0);
            const esimd_simd<float, 4> z4 = esimd::convert<float>(
                esimd::block_load<bf16, 4>(linear_all + qkv_dim + hv * kD + c0));

            esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kVOff + c0 * 4), v4);
            esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kZOff + c0 * 4), z4);
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(kRedQOff + tid * 4), reduce4(q4 * q4));
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(kRedKOff + tid * 4), reduce4(k4 * k4));
        }
        esimd::barrier();

        if (tid < 32) {
            const int c0 = tid * 4;
            const float q_sq = reduce_simd32(esimd::slm_block_load<float, 32>(kRedQOff));
            const float k_sq = reduce_simd32(esimd::slm_block_load<float, 32>(kRedKOff));
            const float q_scale = 1.0f / esimd::sqrt(q_sq + eps);
            const float k_scale = 1.0f / esimd::sqrt(k_sq + eps);
            esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kQOff + c0 * 4), q4 * q_scale);
            esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kKOff + c0 * 4), k4 * k_scale);
        }
        esimd::barrier();

        const bf16* a_ptr = linear_all + qkv_dim + v_dim;
        const bf16* b_ptr = a_ptr + v_heads;
        const float beta = 1.0f / (1.0f + esimd::exp(-static_cast<float>(b_ptr[hv])));
        const float alpha = static_cast<float>(a_ptr[hv]);
        const float g_pre = esimd_softplus_scalar(alpha + static_cast<float>(dt_bias[hv]))
                          * (-esimd::exp(a_log[hv]));
        const float decay = esimd::exp(g_pre);

        const esimd_simd<float, 4> k_rows = esimd::slm_block_load<float, 4>(static_cast<uint32_t>(kKOff + r0 * 4));
        const esimd_simd<float, 4> q_rows = esimd::slm_block_load<float, 4>(static_cast<uint32_t>(kQOff + r0 * 4));

        constexpr esimd::properties props_s_ld{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_s_st{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};

        const float* s_in_base = (state_in ? state_in : state) + static_cast<size_t>(hv) * kD * kD + col0;
        float* s_out_base = state + static_cast<size_t>(hv) * kD * kD + col0;

        // Single VRAM read: 4 concurrent 256B LSC loads stay resident in 32 GRFs.
        esimd_simd<float, 64> s0 = esimd::block_load<float, 64>(s_in_base + static_cast<size_t>(r0 + 0) * kD, props_s_ld);
        esimd_simd<float, 64> s1 = esimd::block_load<float, 64>(s_in_base + static_cast<size_t>(r0 + 1) * kD, props_s_ld);
        esimd_simd<float, 64> s2 = esimd::block_load<float, 64>(s_in_base + static_cast<size_t>(r0 + 2) * kD, props_s_ld);
        esimd_simd<float, 64> s3 = esimd::block_load<float, 64>(s_in_base + static_cast<size_t>(r0 + 3) * kD, props_s_ld);

        const esimd_simd<float, 4> kd = k_rows * decay;
        esimd_simd<float, 64> acc = s0 * float(kd[0]) + s1 * float(kd[1]) + s2 * float(kd[2]) + s3 * float(kd[3]);

        // 2-stage SLM reduction across r_tid = 0..31 -> exact acc[64] for c_tile.
        const uint32_t my_red_off = static_cast<uint32_t>(kRedBufOff + (r_tid * 2 + c_tile) * 256);
        esimd::slm_block_store<float, 64>(my_red_off, acc);
        esimd::barrier();

        if (r_tid < 4) {
            const int base_r = r_tid * 8;
            esimd_simd<float, 64> p = esimd::slm_block_load<float, 64>(
                static_cast<uint32_t>(kRedBufOff + ((base_r + 0) * 2 + c_tile) * 256));
#pragma unroll
            for (int j = 1; j < 8; ++j) {
                p += esimd::slm_block_load<float, 64>(
                    static_cast<uint32_t>(kRedBufOff + ((base_r + j) * 2 + c_tile) * 256));
            }
            esimd::slm_block_store<float, 64>(
                static_cast<uint32_t>(kStage2Off + (r_tid * 2 + c_tile) * 256), p);
        }
        esimd::barrier();

        esimd_simd<float, 64> total_acc =
            esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (0 * 2 + c_tile) * 256)) +
            esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (1 * 2 + c_tile) * 256)) +
            esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (2 * 2 + c_tile) * 256)) +
            esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (3 * 2 + c_tile) * 256));

        const esimd_simd<float, 64> v64 = esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kVOff + col0 * 4));
        const esimd_simd<float, 64> dval = (v64 - total_acc) * beta;

        // In-GRF decay + rank-1 delta update + single 256B VRAM writeback + query dot.
        s0 = s0 * decay + float(k_rows[0]) * dval;
        s1 = s1 * decay + float(k_rows[1]) * dval;
        s2 = s2 * decay + float(k_rows[2]) * dval;
        s3 = s3 * decay + float(k_rows[3]) * dval;

        esimd::block_store<float, 64>(s_out_base + static_cast<size_t>(r0 + 0) * kD, s0, props_s_st);
        esimd::block_store<float, 64>(s_out_base + static_cast<size_t>(r0 + 1) * kD, s1, props_s_st);
        esimd::block_store<float, 64>(s_out_base + static_cast<size_t>(r0 + 2) * kD, s2, props_s_st);
        esimd::block_store<float, 64>(s_out_base + static_cast<size_t>(r0 + 3) * kD, s3, props_s_st);

        esimd_simd<float, 64> out_part =
            s0 * float(q_rows[0]) + s1 * float(q_rows[1]) + s2 * float(q_rows[2]) + s3 * float(q_rows[3]);

        // kRedBufOff was finished before the previous barrier, so reusing it has zero WAR race.
        esimd::slm_block_store<float, 64>(my_red_off, out_part);
        esimd::barrier();

        if (r_tid < 4) {
            const int base_r = r_tid * 8;
            esimd_simd<float, 64> p = esimd::slm_block_load<float, 64>(
                static_cast<uint32_t>(kRedBufOff + ((base_r + 0) * 2 + c_tile) * 256));
#pragma unroll
            for (int j = 1; j < 8; ++j) {
                p += esimd::slm_block_load<float, 64>(
                    static_cast<uint32_t>(kRedBufOff + ((base_r + j) * 2 + c_tile) * 256));
            }
            esimd::slm_block_store<float, 64>(
                static_cast<uint32_t>(kStage2Off + (r_tid * 2 + c_tile) * 256), p);
        }
        esimd::barrier();

        if (tid == 0) {
            esimd_simd<float, 64> o_lo =
                esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (0 * 2 + 0) * 256)) +
                esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (1 * 2 + 0) * 256)) +
                esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (2 * 2 + 0) * 256)) +
                esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (3 * 2 + 0) * 256));
            esimd_simd<float, 64> o_hi =
                esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (0 * 2 + 1) * 256)) +
                esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (1 * 2 + 1) * 256)) +
                esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (2 * 2 + 1) * 256)) +
                esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (3 * 2 + 1) * 256));
            o_lo *= scale;
            o_hi *= scale;
            esimd_simd<float, 64> sq64 = o_lo * o_lo + o_hi * o_hi;
            const float out_sq = reduce_simd32(sq64.template select<32, 1>(0).read() +
                                               sq64.template select<32, 1>(32).read());
            const float out_scale = 1.0f / esimd::sqrt(out_sq / static_cast<float>(kD) + eps);

            const esimd_simd<float, 64> nw_lo = esimd::block_load<float, 64>(norm_w + 0);
            const esimd_simd<float, 64> nw_hi = esimd::block_load<float, 64>(norm_w + 64);
            const esimd_simd<float, 64> z_lo = esimd::slm_block_load<float, 64>(kZOff + 0);
            const esimd_simd<float, 64> z_hi = esimd::slm_block_load<float, 64>(kZOff + 256);

            auto apply_gate64 = [](esimd_simd<float, 64> z) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 64> {
                esimd_simd<float, 64> sig = 1.0f / (1.0f + esimd::exp(-z));
                return SigmoidGate ? sig : (z * sig);
            };
            esimd::block_store<bf16, 64>(out + hv * kD + 0,
                                         esimd::convert<bf16>(o_lo * out_scale * nw_lo * apply_gate64(z_lo)));
            esimd::block_store<bf16, 64>(out + hv * kD + 64,
                                         esimd::convert<bf16>(o_hi * out_scale * nw_hi * apply_gate64(z_hi)));
        }
    }
};

// ESIMD conv history commit: writes linear_all[0..qkv_dim-1] -> conv_state[row, 0..qkv_dim-1].
struct EsimdGdnCommitConvHistoryKernel {
    static constexpr int kWg = 16;

    const bf16* linear_all;
    float* conv_state;
    int conv_head;
    const int* conv_head_dev;
    int qkv_dim;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int base = static_cast<int>(it.get_global_linear_id()) * 32;
        if (base >= qkv_dim) return;
        const int raw_head = conv_head_dev ? conv_head_dev[0] : conv_head;
        const int row = ((raw_head % 3) + 3) % 3;
        float* dst = conv_state + static_cast<size_t>(row) * qkv_dim + base;
        if (base + 32 <= qkv_dim) {
            esimd_simd<bf16, 32> v = esimd::block_load<bf16, 32>(linear_all + base);
            esimd::block_store<float, 32>(dst, esimd::convert<float>(v));
        } else {
            for (int i = 0; base + i < qkv_dim; ++i) {
                dst[i] = static_cast<float>(linear_all[base + i]);
            }
        }
    }
};

// Fused 2-step GRF-Resident 256B-Load ESIMD GDN decode (for MTP rows=2 verify windows).
// Reads S0 once from VRAM into 32 GRFs, applies exact sequential S0 -> S1 -> S2 in GRFs, writes S2 once.
template <bool SigmoidGate>
struct EsimdGdnDecode2StepBf16Kernel {
    static constexpr int kD = 128;
    static constexpr int kRowSplit = 32;
    static constexpr int kColTiles = 2;
    static constexpr int kWg = kRowSplit * kColTiles; // 64
    static constexpr int kRowsPerT = kD / kRowSplit;  // 4
    static constexpr int kTileCols = kD / kColTiles;  // 64 (256B)

    static constexpr int kQ0Off = 0;          // 512 B
    static constexpr int kK0Off = 512;        // 512 B
    static constexpr int kQ1Off = 1024;       // 512 B
    static constexpr int kK1Off = 1536;       // 512 B
    static constexpr int kV0Off = 2048;       // 512 B
    static constexpr int kV1Off = 2560;       // 512 B
    static constexpr int kZ0Off = 3072;       // 512 B
    static constexpr int kZ1Off = 3584;       // 512 B
    static constexpr int kRed0Off = 4096;     // 128 B
    static constexpr int kRed1Off = 4224;     // 128 B
    static constexpr int kRed2Off = 4352;     // 128 B
    static constexpr int kRed3Off = 4480;     // 128 B
    static constexpr int kRedBufOff = 4608;   // 16384 B (32 * 128 * 4)
    static constexpr int kStage2Off = 20992;  // 2048 B  (4 * 128 * 4)
    static constexpr int kSlmBytes = 23040;   // 22.5 KB

    const bf16* linear_all;
    const bf16* conv_w;
    const float* norm_w;
    const float* a_log;
    const bf16* dt_bias;
    float* state;
    const float* conv_state;
    bf16* out;
    int conv_head;
    const int* conv_head_dev;
    int q_heads;
    int v_heads;
    float eps;
    float scale;
    const float* state_in;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int hv = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int r_tid = tid >> 1;    // 0..31
        const int c_tile = tid & 1;    // 0 or 1
        const int r0 = r_tid * kRowsPerT;
        const int col0 = c_tile * kTileCols;

        const int group_size = v_heads / q_heads;
        const int hk = hv / group_size;
        const int q_dim = q_heads * kD;
        const int v_dim = v_heads * kD;
        const int qkv_dim = 2 * q_dim + v_dim;
        const int linear_stride = qkv_dim + v_dim + 2 * v_heads;
        const bf16* lin0 = linear_all;
        const bf16* lin1 = linear_all + linear_stride;

        esimd_simd<float, 4> q0(0.0f), q1(0.0f), k0(0.0f), k1(0.0f);
        if (tid < 32) {
            const int c0 = tid * 4;
            const int raw_head = conv_head_dev ? conv_head_dev[0] : conv_head;
            const int local_head = ((raw_head % 3) + 3) % 3;
            const int row0 = local_head;
            const int row1 = (local_head + 1) % 3;
            const int row2 = (local_head + 2) % 3;

            auto reduce4 = [](esimd_simd<float, 4> v) SYCL_ESIMD_FUNCTION -> float {
                return (float(v[0]) + float(v[1])) + (float(v[2]) + float(v[3]));
            };
            auto silu4 = [](esimd_simd<float, 4> x) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
                return x / (1.0f + esimd::exp(-x));
            };
            auto conv4_2step = [&](int ch_base, esimd_simd<float, 4>& o0, esimd_simd<float, 4>& o1) SYCL_ESIMD_FUNCTION {
                const esimd_simd<float, 4> t0 = esimd::block_load<float, 4>(
                    conv_state + static_cast<size_t>(row0) * qkv_dim + ch_base);
                const esimd_simd<float, 4> t1 = esimd::block_load<float, 4>(
                    conv_state + static_cast<size_t>(row1) * qkv_dim + ch_base);
                const esimd_simd<float, 4> t2 = esimd::block_load<float, 4>(
                    conv_state + static_cast<size_t>(row2) * qkv_dim + ch_base);
                const esimd_simd<float, 4> t3 = esimd::convert<float>(
                    esimd::block_load<bf16, 4>(lin0 + ch_base));
                const esimd_simd<float, 4> t4 = esimd::convert<float>(
                    esimd::block_load<bf16, 4>(lin1 + ch_base));
                esimd_simd<bf16, 16> w16 = esimd::block_load<bf16, 16>(
                    conv_w + static_cast<size_t>(ch_base) * 4);
                const esimd_simd<float, 4> w0 = esimd::convert<float>(w16.template select<4, 4>(0).read());
                const esimd_simd<float, 4> w1 = esimd::convert<float>(w16.template select<4, 4>(1).read());
                const esimd_simd<float, 4> w2 = esimd::convert<float>(w16.template select<4, 4>(2).read());
                const esimd_simd<float, 4> w3 = esimd::convert<float>(w16.template select<4, 4>(3).read());
                o0 = silu4(t0 * w0 + t1 * w1 + t2 * w2 + t3 * w3);
                o1 = silu4(t1 * w0 + t2 * w1 + t3 * w2 + t4 * w3);
            };

            esimd_simd<float, 4> v0, v1;
            conv4_2step(hk * kD + c0, q0, q1);
            conv4_2step(q_dim + hk * kD + c0, k0, k1);
            conv4_2step(2 * q_dim + hv * kD + c0, v0, v1);
            const esimd_simd<float, 4> z0 = esimd::convert<float>(esimd::block_load<bf16, 4>(lin0 + qkv_dim + hv * kD + c0));
            const esimd_simd<float, 4> z1 = esimd::convert<float>(esimd::block_load<bf16, 4>(lin1 + qkv_dim + hv * kD + c0));

            esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kV0Off + c0 * 4), v0);
            esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kV1Off + c0 * 4), v1);
            esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kZ0Off + c0 * 4), z0);
            esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kZ1Off + c0 * 4), z1);

            esimd::slm_scalar_store<float>(static_cast<uint32_t>(kRed0Off + tid * 4), reduce4(q0 * q0));
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(kRed1Off + tid * 4), reduce4(k0 * k0));
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(kRed2Off + tid * 4), reduce4(q1 * q1));
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(kRed3Off + tid * 4), reduce4(k1 * k1));
        }
        esimd::barrier();

        if (tid < 32) {
            const int c0 = tid * 4;
            const float q0_scale = 1.0f / esimd::sqrt(reduce_simd32(esimd::slm_block_load<float, 32>(kRed0Off)) + eps);
            const float k0_scale = 1.0f / esimd::sqrt(reduce_simd32(esimd::slm_block_load<float, 32>(kRed1Off)) + eps);
            const float q1_scale = 1.0f / esimd::sqrt(reduce_simd32(esimd::slm_block_load<float, 32>(kRed2Off)) + eps);
            const float k1_scale = 1.0f / esimd::sqrt(reduce_simd32(esimd::slm_block_load<float, 32>(kRed3Off)) + eps);
            esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kQ0Off + c0 * 4), q0 * q0_scale);
            esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kK0Off + c0 * 4), k0 * k0_scale);
            esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kQ1Off + c0 * 4), q1 * q1_scale);
            esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kK1Off + c0 * 4), k1 * k1_scale);
        }
        esimd::barrier();

        const float neg_exp_a = -esimd::exp(a_log[hv]);
        const float dtb = static_cast<float>(dt_bias[hv]);
        const bf16* a0_ptr = lin0 + qkv_dim + v_dim;
        const float beta0 = 1.0f / (1.0f + esimd::exp(-static_cast<float>((a0_ptr + v_heads)[hv])));
        const float decay0 = esimd::exp(esimd_softplus_scalar(static_cast<float>(a0_ptr[hv]) + dtb) * neg_exp_a);

        const bf16* a1_ptr = lin1 + qkv_dim + v_dim;
        const float beta1 = 1.0f / (1.0f + esimd::exp(-static_cast<float>((a1_ptr + v_heads)[hv])));
        const float decay1 = esimd::exp(esimd_softplus_scalar(static_cast<float>(a1_ptr[hv]) + dtb) * neg_exp_a);

        const esimd_simd<float, 4> k0_rows = esimd::slm_block_load<float, 4>(static_cast<uint32_t>(kK0Off + r0 * 4));
        const esimd_simd<float, 4> q0_rows = esimd::slm_block_load<float, 4>(static_cast<uint32_t>(kQ0Off + r0 * 4));
        const esimd_simd<float, 4> k1_rows = esimd::slm_block_load<float, 4>(static_cast<uint32_t>(kK1Off + r0 * 4));
        const esimd_simd<float, 4> q1_rows = esimd::slm_block_load<float, 4>(static_cast<uint32_t>(kQ1Off + r0 * 4));

        constexpr esimd::properties props_s_ld{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_s_st{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};

        const float* s_in_base = (state_in ? state_in : state) + static_cast<size_t>(hv) * kD * kD + col0;
        float* s_out_base = state + static_cast<size_t>(hv) * kD * kD + col0;

        // Single VRAM read: 4 concurrent 256B loads stay resident in 32 GRFs.
        esimd_simd<float, 64> s0 = esimd::block_load<float, 64>(s_in_base + static_cast<size_t>(r0 + 0) * kD, props_s_ld);
        esimd_simd<float, 64> s1 = esimd::block_load<float, 64>(s_in_base + static_cast<size_t>(r0 + 1) * kD, props_s_ld);
        esimd_simd<float, 64> s2 = esimd::block_load<float, 64>(s_in_base + static_cast<size_t>(r0 + 2) * kD, props_s_ld);
        esimd_simd<float, 64> s3 = esimd::block_load<float, 64>(s_in_base + static_cast<size_t>(r0 + 3) * kD, props_s_ld);

        const uint32_t my_red_off = static_cast<uint32_t>(kRedBufOff + (r_tid * 2 + c_tile) * 256);

        auto slm_reduce_all64 = [&](esimd_simd<float, 64> part) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 64> {
            esimd::slm_block_store<float, 64>(my_red_off, part);
            esimd::barrier();
            if (r_tid < 4) {
                const int base_r = r_tid * 8;
                esimd_simd<float, 64> p = esimd::slm_block_load<float, 64>(
                    static_cast<uint32_t>(kRedBufOff + ((base_r + 0) * 2 + c_tile) * 256));
#pragma unroll
                for (int j = 1; j < 8; ++j) {
                    p += esimd::slm_block_load<float, 64>(
                        static_cast<uint32_t>(kRedBufOff + ((base_r + j) * 2 + c_tile) * 256));
                }
                esimd::slm_block_store<float, 64>(
                    static_cast<uint32_t>(kStage2Off + (r_tid * 2 + c_tile) * 256), p);
            }
            esimd::barrier();
            return esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (0 * 2 + c_tile) * 256)) +
                   esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (1 * 2 + c_tile) * 256)) +
                   esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (2 * 2 + c_tile) * 256)) +
                   esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (3 * 2 + c_tile) * 256));
        };

        // Step 0: S0 -> S1 in GRFs.
        const esimd_simd<float, 4> k0d = k0_rows * decay0;
        const esimd_simd<float, 64> acc0 = slm_reduce_all64(
            s0 * float(k0d[0]) + s1 * float(k0d[1]) + s2 * float(k0d[2]) + s3 * float(k0d[3]));
        const esimd_simd<float, 64> v0_64 = esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kV0Off + col0 * 4));
        const esimd_simd<float, 64> dval0 = (v0_64 - acc0) * beta0;

        s0 = s0 * decay0 + float(k0_rows[0]) * dval0;
        s1 = s1 * decay0 + float(k0_rows[1]) * dval0;
        s2 = s2 * decay0 + float(k0_rows[2]) * dval0;
        s3 = s3 * decay0 + float(k0_rows[3]) * dval0;

        const esimd_simd<float, 64> out0_part =
            s0 * float(q0_rows[0]) + s1 * float(q0_rows[1]) + s2 * float(q0_rows[2]) + s3 * float(q0_rows[3]);

        // Step 1: S1 -> S2 in GRFs + single 256B VRAM writeback.
        const esimd_simd<float, 4> k1d = k1_rows * decay1;
        const esimd_simd<float, 64> acc1 = slm_reduce_all64(
            s0 * float(k1d[0]) + s1 * float(k1d[1]) + s2 * float(k1d[2]) + s3 * float(k1d[3]));
        const esimd_simd<float, 64> v1_64 = esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kV1Off + col0 * 4));
        const esimd_simd<float, 64> dval1 = (v1_64 - acc1) * beta1;

        s0 = s0 * decay1 + float(k1_rows[0]) * dval1;
        s1 = s1 * decay1 + float(k1_rows[1]) * dval1;
        s2 = s2 * decay1 + float(k1_rows[2]) * dval1;
        s3 = s3 * decay1 + float(k1_rows[3]) * dval1;

        esimd::block_store<float, 64>(s_out_base + static_cast<size_t>(r0 + 0) * kD, s0, props_s_st);
        esimd::block_store<float, 64>(s_out_base + static_cast<size_t>(r0 + 1) * kD, s1, props_s_st);
        esimd::block_store<float, 64>(s_out_base + static_cast<size_t>(r0 + 2) * kD, s2, props_s_st);
        esimd::block_store<float, 64>(s_out_base + static_cast<size_t>(r0 + 3) * kD, s3, props_s_st);

        const esimd_simd<float, 64> out1_part =
            s0 * float(q1_rows[0]) + s1 * float(q1_rows[1]) + s2 * float(q1_rows[2]) + s3 * float(q1_rows[3]);

        auto finish_step_out = [&](esimd_simd<float, 64> out_part, uint32_t z_slm_off, bf16* dst_out) SYCL_ESIMD_FUNCTION {
            esimd::slm_block_store<float, 64>(my_red_off, out_part);
            esimd::barrier();
            if (r_tid < 4) {
                const int base_r = r_tid * 8;
                esimd_simd<float, 64> p = esimd::slm_block_load<float, 64>(
                    static_cast<uint32_t>(kRedBufOff + ((base_r + 0) * 2 + c_tile) * 256));
#pragma unroll
                for (int j = 1; j < 8; ++j) {
                    p += esimd::slm_block_load<float, 64>(
                        static_cast<uint32_t>(kRedBufOff + ((base_r + j) * 2 + c_tile) * 256));
                }
                esimd::slm_block_store<float, 64>(
                    static_cast<uint32_t>(kStage2Off + (r_tid * 2 + c_tile) * 256), p);
            }
            esimd::barrier();
            if (tid == 0) {
                esimd_simd<float, 64> o_lo =
                    esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (0 * 2 + 0) * 256)) +
                    esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (1 * 2 + 0) * 256)) +
                    esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (2 * 2 + 0) * 256)) +
                    esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (3 * 2 + 0) * 256));
                esimd_simd<float, 64> o_hi =
                    esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (0 * 2 + 1) * 256)) +
                    esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (1 * 2 + 1) * 256)) +
                    esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (2 * 2 + 1) * 256)) +
                    esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (3 * 2 + 1) * 256));
                o_lo *= scale;
                o_hi *= scale;
                esimd_simd<float, 64> sq64 = o_lo * o_lo + o_hi * o_hi;
                const float out_sq = reduce_simd32(sq64.template select<32, 1>(0).read() +
                                                   sq64.template select<32, 1>(32).read());
                const float out_scale = 1.0f / esimd::sqrt(out_sq / static_cast<float>(kD) + eps);
                const esimd_simd<float, 64> nw_lo = esimd::block_load<float, 64>(norm_w + 0);
                const esimd_simd<float, 64> nw_hi = esimd::block_load<float, 64>(norm_w + 64);
                const esimd_simd<float, 64> z_lo = esimd::slm_block_load<float, 64>(z_slm_off + 0);
                const esimd_simd<float, 64> z_hi = esimd::slm_block_load<float, 64>(z_slm_off + 256);
                auto apply_gate64 = [](esimd_simd<float, 64> z) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 64> {
                    esimd_simd<float, 64> sig = 1.0f / (1.0f + esimd::exp(-z));
                    return SigmoidGate ? sig : (z * sig);
                };
                esimd::block_store<bf16, 64>(dst_out + 0,
                                             esimd::convert<bf16>(o_lo * out_scale * nw_lo * apply_gate64(z_lo)));
                esimd::block_store<bf16, 64>(dst_out + 64,
                                             esimd::convert<bf16>(o_hi * out_scale * nw_hi * apply_gate64(z_hi)));
            }
        };

        finish_step_out(out0_part, kZ0Off, out + hv * kD);
        finish_step_out(out1_part, kZ1Off, out + v_dim + hv * kD);
    }
};

// ESIMD 2-step conv history commit: writes linear_all[0] -> conv_state[row0] and linear_all[1] -> conv_state[row1].
struct EsimdGdnCommitConvHistory2StepKernel {
    static constexpr int kWg = 16;

    const bf16* linear_all;
    float* conv_state;
    int conv_head;
    const int* conv_head_dev;
    int qkv_dim;
    int linear_stride;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int base = static_cast<int>(it.get_global_linear_id()) * 32;
        if (base >= qkv_dim) return;
        const int raw_head = conv_head_dev ? conv_head_dev[0] : conv_head;
        const int row0 = ((raw_head % 3) + 3) % 3;
        const int row1 = (row0 + 1) % 3;
        float* dst0 = conv_state + static_cast<size_t>(row0) * qkv_dim + base;
        float* dst1 = conv_state + static_cast<size_t>(row1) * qkv_dim + base;
        const bf16* src0 = linear_all + base;
        const bf16* src1 = linear_all + linear_stride + base;
        if (base + 32 <= qkv_dim) {
            esimd::block_store<float, 32>(dst0, esimd::convert<float>(esimd::block_load<bf16, 32>(src0)));
            esimd::block_store<float, 32>(dst1, esimd::convert<float>(esimd::block_load<bf16, 32>(src1)));
        } else {
            for (int i = 0; base + i < qkv_dim; ++i) {
                dst0[i] = static_cast<float>(src0[i]);
                dst1[i] = static_cast<float>(src1[i]);
            }
        }
    }
};

// Fused K-step (Steps = 3 or 4) GRF-Resident 256B-Load ESIMD GDN decode.
// Reads S0 once into 32 GRFs, runs Steps sequential delta updates in GRF while finishing each step's
// output inline (so peak GRF == 1-step -> 0 spill!), and writes S_final once back to VRAM.
template <bool SigmoidGate, int Steps>
struct EsimdGdnDecodeMultiStepBf16Kernel {
    static_assert(Steps == 3 || Steps == 4, "EsimdGdnDecodeMultiStepBf16Kernel supports Steps=3 or 4");
    static constexpr int kD = 128;
    static constexpr int kRowSplit = 32;
    static constexpr int kColTiles = 2;
    static constexpr int kWg = kRowSplit * kColTiles; // 64
    static constexpr int kRowsPerT = kD / kRowSplit;  // 4
    static constexpr int kTileCols = kD / kColTiles;  // 64 (256B)

    static constexpr int kQOff = 0;                                // Steps * 512 B
    static constexpr int kKOff = kQOff + Steps * 512;              // Steps * 512 B
    static constexpr int kVOff = kKOff + Steps * 512;              // Steps * 512 B
    static constexpr int kZOff = kVOff + Steps * 512;              // Steps * 512 B
    static constexpr int kRedQOff = kZOff + Steps * 512;           // Steps * 128 B
    static constexpr int kRedKOff = kRedQOff + Steps * 128;        // Steps * 128 B
    static constexpr int kRedBufOff = kRedKOff + Steps * 128;      // 16384 B (32 * 128 * 4)
    static constexpr int kStage2Off = kRedBufOff + 16384;          // 2048 B  (4 * 128 * 4)
    static constexpr int kSlmBytes = kStage2Off + 2048;            // 24.75 KB (Steps=3) / 27.0 KB (Steps=4)

    const bf16* linear_all;
    const bf16* conv_w;
    const float* norm_w;
    const float* a_log;
    const bf16* dt_bias;
    float* state;
    const float* conv_state;
    bf16* out;
    int conv_head;
    const int* conv_head_dev;
    int q_heads;
    int v_heads;
    float eps;
    float scale;
    const float* state_in;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int hv = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int r_tid = tid >> 1;    // 0..31
        const int c_tile = tid & 1;    // 0 or 1
        const int r0 = r_tid * kRowsPerT;
        const int col0 = c_tile * kTileCols;

        const int group_size = v_heads / q_heads;
        const int hk = hv / group_size;
        const int q_dim = q_heads * kD;
        const int v_dim = v_heads * kD;
        const int qkv_dim = 2 * q_dim + v_dim;
        const int linear_stride = qkv_dim + v_dim + 2 * v_heads;

        if (tid < 32) {
            const int c0 = tid * 4;
            const int raw_head = conv_head_dev ? conv_head_dev[0] : conv_head;
            const int local_head = ((raw_head % 3) + 3) % 3;
            const int row0 = local_head;
            const int row1 = (local_head + 1) % 3;
            const int row2 = (local_head + 2) % 3;

            auto reduce4 = [](esimd_simd<float, 4> v) SYCL_ESIMD_FUNCTION -> float {
                return (float(v[0]) + float(v[1])) + (float(v[2]) + float(v[3]));
            };
            auto silu4 = [](esimd_simd<float, 4> x) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
                return x / (1.0f + esimd::exp(-x));
            };
            auto conv4_kstep = [&](int ch_base, uint32_t slm_base, uint32_t red_base, bool do_red) SYCL_ESIMD_FUNCTION {
                const esimd_simd<float, 4> t0 = esimd::block_load<float, 4>(
                    conv_state + static_cast<size_t>(row0) * qkv_dim + ch_base);
                const esimd_simd<float, 4> t1 = esimd::block_load<float, 4>(
                    conv_state + static_cast<size_t>(row1) * qkv_dim + ch_base);
                const esimd_simd<float, 4> t2 = esimd::block_load<float, 4>(
                    conv_state + static_cast<size_t>(row2) * qkv_dim + ch_base);
                const esimd_simd<float, 4> t3 = esimd::convert<float>(
                    esimd::block_load<bf16, 4>(linear_all + static_cast<size_t>(0) * linear_stride + ch_base));
                const esimd_simd<float, 4> t4 = esimd::convert<float>(
                    esimd::block_load<bf16, 4>(linear_all + static_cast<size_t>(1) * linear_stride + ch_base));
                const esimd_simd<float, 4> t5 = esimd::convert<float>(
                    esimd::block_load<bf16, 4>(linear_all + static_cast<size_t>(2) * linear_stride + ch_base));
                esimd_simd<bf16, 16> w16 = esimd::block_load<bf16, 16>(
                    conv_w + static_cast<size_t>(ch_base) * 4);
                const esimd_simd<float, 4> w0 = esimd::convert<float>(w16.template select<4, 4>(0).read());
                const esimd_simd<float, 4> w1 = esimd::convert<float>(w16.template select<4, 4>(1).read());
                const esimd_simd<float, 4> w2 = esimd::convert<float>(w16.template select<4, 4>(2).read());
                const esimd_simd<float, 4> w3 = esimd::convert<float>(w16.template select<4, 4>(3).read());

                auto emit = [&](int s, esimd_simd<float, 4> a, esimd_simd<float, 4> b,
                                esimd_simd<float, 4> c, esimd_simd<float, 4> d) SYCL_ESIMD_FUNCTION {
                    const esimd_simd<float, 4> o = silu4(a * w0 + b * w1 + c * w2 + d * w3);
                    esimd::slm_block_store<float, 4>(slm_base + static_cast<uint32_t>(s * 512 + c0 * 4), o);
                    if (do_red) {
                        esimd::slm_scalar_store<float>(red_base + static_cast<uint32_t>(s * 128 + tid * 4), reduce4(o * o));
                    }
                };
                emit(0, t0, t1, t2, t3);
                emit(1, t1, t2, t3, t4);
                emit(2, t2, t3, t4, t5);
                if constexpr (Steps >= 4) {
                    const esimd_simd<float, 4> t6 = esimd::convert<float>(
                        esimd::block_load<bf16, 4>(linear_all + static_cast<size_t>(3) * linear_stride + ch_base));
                    emit(3, t3, t4, t5, t6);
                }
            };

            conv4_kstep(hk * kD + c0, kQOff, kRedQOff, true);
            conv4_kstep(q_dim + hk * kD + c0, kKOff, kRedKOff, true);
            conv4_kstep(2 * q_dim + hv * kD + c0, kVOff, 0u, false);

#pragma unroll
            for (int s = 0; s < Steps; ++s) {
                const esimd_simd<float, 4> zs = esimd::convert<float>(
                    esimd::block_load<bf16, 4>(linear_all + static_cast<size_t>(s) * linear_stride + qkv_dim + hv * kD + c0));
                esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kZOff + s * 512 + c0 * 4), zs);
            }
        }
        esimd::barrier();

        if (tid < 32) {
            const int c0 = tid * 4;
#pragma unroll
            for (int s = 0; s < Steps; ++s) {
                const float q_scale = 1.0f / esimd::sqrt(
                    reduce_simd32(esimd::slm_block_load<float, 32>(static_cast<uint32_t>(kRedQOff + s * 128))) + eps);
                const float k_scale = 1.0f / esimd::sqrt(
                    reduce_simd32(esimd::slm_block_load<float, 32>(static_cast<uint32_t>(kRedKOff + s * 128))) + eps);
                const uint32_t qo = static_cast<uint32_t>(kQOff + s * 512 + c0 * 4);
                const uint32_t ko = static_cast<uint32_t>(kKOff + s * 512 + c0 * 4);
                esimd::slm_block_store<float, 4>(qo, esimd::slm_block_load<float, 4>(qo) * q_scale);
                esimd::slm_block_store<float, 4>(ko, esimd::slm_block_load<float, 4>(ko) * k_scale);
            }
        }
        esimd::barrier();

        const float neg_exp_a = -esimd::exp(a_log[hv]);
        const float dtb = static_cast<float>(dt_bias[hv]);

        constexpr esimd::properties props_s_ld{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_s_st{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};

        const float* s_in_base = (state_in ? state_in : state) + static_cast<size_t>(hv) * kD * kD + col0;
        float* s_out_base = state + static_cast<size_t>(hv) * kD * kD + col0;

        esimd_simd<float, 64> s0 = esimd::block_load<float, 64>(s_in_base + static_cast<size_t>(r0 + 0) * kD, props_s_ld);
        esimd_simd<float, 64> s1 = esimd::block_load<float, 64>(s_in_base + static_cast<size_t>(r0 + 1) * kD, props_s_ld);
        esimd_simd<float, 64> s2 = esimd::block_load<float, 64>(s_in_base + static_cast<size_t>(r0 + 2) * kD, props_s_ld);
        esimd_simd<float, 64> s3 = esimd::block_load<float, 64>(s_in_base + static_cast<size_t>(r0 + 3) * kD, props_s_ld);

        const uint32_t my_red_off = static_cast<uint32_t>(kRedBufOff + (r_tid * 2 + c_tile) * 256);

        auto slm_reduce_all64 = [&](esimd_simd<float, 64> part) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 64> {
            esimd::slm_block_store<float, 64>(my_red_off, part);
            esimd::barrier();
            if (r_tid < 4) {
                const int base_r = r_tid * 8;
                esimd_simd<float, 64> p = esimd::slm_block_load<float, 64>(
                    static_cast<uint32_t>(kRedBufOff + ((base_r + 0) * 2 + c_tile) * 256));
#pragma unroll
                for (int j = 1; j < 8; ++j) {
                    p += esimd::slm_block_load<float, 64>(
                        static_cast<uint32_t>(kRedBufOff + ((base_r + j) * 2 + c_tile) * 256));
                }
                esimd::slm_block_store<float, 64>(
                    static_cast<uint32_t>(kStage2Off + (r_tid * 2 + c_tile) * 256), p);
            }
            esimd::barrier();
            return esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (0 * 2 + c_tile) * 256)) +
                   esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (1 * 2 + c_tile) * 256)) +
                   esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (2 * 2 + c_tile) * 256)) +
                   esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (3 * 2 + c_tile) * 256));
        };

        auto finish_step_out = [&](esimd_simd<float, 64> out_part, uint32_t z_slm_off, bf16* dst_out) SYCL_ESIMD_FUNCTION {
            esimd::slm_block_store<float, 64>(my_red_off, out_part);
            esimd::barrier();
            if (r_tid < 4) {
                const int base_r = r_tid * 8;
                esimd_simd<float, 64> p = esimd::slm_block_load<float, 64>(
                    static_cast<uint32_t>(kRedBufOff + ((base_r + 0) * 2 + c_tile) * 256));
#pragma unroll
                for (int j = 1; j < 8; ++j) {
                    p += esimd::slm_block_load<float, 64>(
                        static_cast<uint32_t>(kRedBufOff + ((base_r + j) * 2 + c_tile) * 256));
                }
                esimd::slm_block_store<float, 64>(
                    static_cast<uint32_t>(kStage2Off + (r_tid * 2 + c_tile) * 256), p);
            }
            esimd::barrier();
            if (tid == 0) {
                esimd_simd<float, 64> o_lo =
                    esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (0 * 2 + 0) * 256)) +
                    esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (1 * 2 + 0) * 256)) +
                    esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (2 * 2 + 0) * 256)) +
                    esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (3 * 2 + 0) * 256));
                esimd_simd<float, 64> o_hi =
                    esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (0 * 2 + 1) * 256)) +
                    esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (1 * 2 + 1) * 256)) +
                    esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (2 * 2 + 1) * 256)) +
                    esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kStage2Off + (3 * 2 + 1) * 256));
                o_lo *= scale;
                o_hi *= scale;
                esimd_simd<float, 64> sq64 = o_lo * o_lo + o_hi * o_hi;
                const float out_sq = reduce_simd32(sq64.template select<32, 1>(0).read() +
                                                   sq64.template select<32, 1>(32).read());
                const float out_scale = 1.0f / esimd::sqrt(out_sq / static_cast<float>(kD) + eps);
                const esimd_simd<float, 64> nw_lo = esimd::block_load<float, 64>(norm_w + 0);
                const esimd_simd<float, 64> nw_hi = esimd::block_load<float, 64>(norm_w + 64);
                const esimd_simd<float, 64> z_lo = esimd::slm_block_load<float, 64>(z_slm_off + 0);
                const esimd_simd<float, 64> z_hi = esimd::slm_block_load<float, 64>(z_slm_off + 256);
                auto apply_gate64 = [](esimd_simd<float, 64> z) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 64> {
                    esimd_simd<float, 64> sig = 1.0f / (1.0f + esimd::exp(-z));
                    return SigmoidGate ? sig : (z * sig);
                };
                esimd::block_store<bf16, 64>(dst_out + 0,
                                             esimd::convert<bf16>(o_lo * out_scale * nw_lo * apply_gate64(z_lo)));
                esimd::block_store<bf16, 64>(dst_out + 64,
                                             esimd::convert<bf16>(o_hi * out_scale * nw_hi * apply_gate64(z_hi)));
            }
        };

        for (int s = 0; s < Steps; ++s) {
            const bf16* a_ptr = linear_all + static_cast<size_t>(s) * linear_stride + qkv_dim + v_dim;
            const float beta_s = 1.0f / (1.0f + esimd::exp(-static_cast<float>((a_ptr + v_heads)[hv])));
            const float decay_s = esimd::exp(esimd_softplus_scalar(static_cast<float>(a_ptr[hv]) + dtb) * neg_exp_a);
            const esimd_simd<float, 4> k_rows = esimd::slm_block_load<float, 4>(static_cast<uint32_t>(kKOff + s * 512 + r0 * 4));
            const esimd_simd<float, 4> q_rows = esimd::slm_block_load<float, 4>(static_cast<uint32_t>(kQOff + s * 512 + r0 * 4));

            const esimd_simd<float, 4> kd = k_rows * decay_s;
            const esimd_simd<float, 64> acc = slm_reduce_all64(
                s0 * float(kd[0]) + s1 * float(kd[1]) + s2 * float(kd[2]) + s3 * float(kd[3]));
            const esimd_simd<float, 64> v_64 = esimd::slm_block_load<float, 64>(static_cast<uint32_t>(kVOff + s * 512 + col0 * 4));
            const esimd_simd<float, 64> dval = (v_64 - acc) * beta_s;

            s0 = s0 * decay_s + float(k_rows[0]) * dval;
            s1 = s1 * decay_s + float(k_rows[1]) * dval;
            s2 = s2 * decay_s + float(k_rows[2]) * dval;
            s3 = s3 * decay_s + float(k_rows[3]) * dval;

            if (s == Steps - 1) {
                esimd::block_store<float, 64>(s_out_base + static_cast<size_t>(r0 + 0) * kD, s0, props_s_st);
                esimd::block_store<float, 64>(s_out_base + static_cast<size_t>(r0 + 1) * kD, s1, props_s_st);
                esimd::block_store<float, 64>(s_out_base + static_cast<size_t>(r0 + 2) * kD, s2, props_s_st);
                esimd::block_store<float, 64>(s_out_base + static_cast<size_t>(r0 + 3) * kD, s3, props_s_st);
            }

            const esimd_simd<float, 64> out_part =
                s0 * float(q_rows[0]) + s1 * float(q_rows[1]) + s2 * float(q_rows[2]) + s3 * float(q_rows[3]);
            finish_step_out(out_part, static_cast<uint32_t>(kZOff + s * 512),
                            out + static_cast<size_t>(s) * v_dim + hv * kD);
        }
    }
};

// ESIMD K-step (Steps = 3 or 4) conv history commit.
// Ring buffer has 3 rows:
//   Steps=3: lin[0]->row0, lin[1]->row1, lin[2]->row2  (new head = row0)
//   Steps=4: lin[1]->row1, lin[2]->row2, lin[3]->row0  (new head = row1; lin[0] overwritten by lin[3])
template <int Steps>
struct EsimdGdnCommitConvHistoryKStepKernel {
    static_assert(Steps == 3 || Steps == 4, "EsimdGdnCommitConvHistoryKStepKernel supports Steps=3 or 4");
    static constexpr int kWg = 16;

    const bf16* linear_all;
    float* conv_state;
    int conv_head;
    const int* conv_head_dev;
    int qkv_dim;
    int linear_stride;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int base = static_cast<int>(it.get_global_linear_id()) * 32;
        if (base >= qkv_dim) return;
        const int raw_head = conv_head_dev ? conv_head_dev[0] : conv_head;
        const int row0 = ((raw_head % 3) + 3) % 3;
        const int row1 = (row0 + 1) % 3;
        const int row2 = (row0 + 2) % 3;
        float* dst_a = conv_state + static_cast<size_t>(Steps == 3 ? row0 : row1) * qkv_dim + base;
        float* dst_b = conv_state + static_cast<size_t>(Steps == 3 ? row1 : row2) * qkv_dim + base;
        float* dst_c = conv_state + static_cast<size_t>(Steps == 3 ? row2 : row0) * qkv_dim + base;
        const bf16* src_a = linear_all + static_cast<size_t>(Steps == 3 ? 0 : 1) * linear_stride + base;
        const bf16* src_b = linear_all + static_cast<size_t>(Steps == 3 ? 1 : 2) * linear_stride + base;
        const bf16* src_c = linear_all + static_cast<size_t>(Steps == 3 ? 2 : 3) * linear_stride + base;
        if (base + 32 <= qkv_dim) {
            esimd::block_store<float, 32>(dst_a, esimd::convert<float>(esimd::block_load<bf16, 32>(src_a)));
            esimd::block_store<float, 32>(dst_b, esimd::convert<float>(esimd::block_load<bf16, 32>(src_b)));
            esimd::block_store<float, 32>(dst_c, esimd::convert<float>(esimd::block_load<bf16, 32>(src_c)));
        } else {
            for (int i = 0; base + i < qkv_dim; ++i) {
                dst_a[i] = static_cast<float>(src_a[i]);
                dst_b[i] = static_cast<float>(src_b[i]);
                dst_c[i] = static_cast<float>(src_c[i]);
            }
        }
    }
};

struct GdnRowTable4 {
    float* state[4];
    float* conv_state[4];
    int conv_head[4];
};

template <bool SigmoidGate>
struct EsimdGdnDecodeRowsBf16Kernel {
    static constexpr int kD = 128;
    static constexpr int kWg = 32;
    static constexpr int kVCols = 4;
    static constexpr int kQOff = 0;
    static constexpr int kKOff = 512;
    static constexpr int kRedOff = 1024;
    static constexpr int kRedKOff = 1152;
    static constexpr int kSlmBytes = 1280;

    const bf16* linear_all;
    const bf16* conv_w;
    const float* norm_w;
    const float* a_log;
    const bf16* dt_bias;
    GdnRowTable4 table;
    bf16* out;
    int q_heads;
    int v_heads;
    float eps;
    float scale;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int gid = static_cast<int>(it.get_group(0));
        const int r = gid / v_heads;
        const int hv = gid % v_heads;
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int c0 = tid * kVCols;

        const int group_size = v_heads / q_heads;
        const int hk = hv / group_size;
        const int q_dim = q_heads * kD;
        const int v_dim = v_heads * kD;
        const int qkv_dim = 2 * q_dim + v_dim;
        const int linear_stride = qkv_dim + v_dim + 2 * v_heads;

        const bf16* row_linear_all = linear_all + static_cast<size_t>(r) * linear_stride;
        float* row_state = table.state[r];
        const float* row_conv_state = table.conv_state[r];
        bf16* row_out = out + static_cast<size_t>(r) * v_dim;

        const int local_head = ((table.conv_head[r] % 3) + 3) % 3;
        const int row0 = local_head;
        const int row1 = (local_head + 1) % 3;
        const int row2 = (local_head + 2) % 3;

        auto reduce4 = [](esimd_simd<float, 4> v) SYCL_ESIMD_FUNCTION -> float {
            return (float(v[0]) + float(v[1])) + (float(v[2]) + float(v[3]));
        };
        auto silu4 = [](esimd_simd<float, 4> x) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
            return x / (1.0f + esimd::exp(-x));
        };
        auto sigmoid4 = [](esimd_simd<float, 4> x) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
            return 1.0f / (1.0f + esimd::exp(-x));
        };
        auto conv4 = [&](int ch_base) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
            const esimd_simd<float, 4> t0 = esimd::block_load<float, 4>(
                row_conv_state + static_cast<size_t>(row0) * qkv_dim + ch_base);
            const esimd_simd<float, 4> t1 = esimd::block_load<float, 4>(
                row_conv_state + static_cast<size_t>(row1) * qkv_dim + ch_base);
            const esimd_simd<float, 4> t2 = esimd::block_load<float, 4>(
                row_conv_state + static_cast<size_t>(row2) * qkv_dim + ch_base);
            const esimd_simd<float, 4> t3 = esimd::convert<float>(
                esimd::block_load<bf16, 4>(row_linear_all + ch_base));
            esimd_simd<bf16, 16> w16 = esimd::block_load<bf16, 16>(
                conv_w + static_cast<size_t>(ch_base) * 4);
            const esimd_simd<float, 4> w0 = esimd::convert<float>(w16.template select<4, 4>(0).read());
            const esimd_simd<float, 4> w1 = esimd::convert<float>(w16.template select<4, 4>(1).read());
            const esimd_simd<float, 4> w2 = esimd::convert<float>(w16.template select<4, 4>(2).read());
            const esimd_simd<float, 4> w3 = esimd::convert<float>(w16.template select<4, 4>(3).read());
            const esimd_simd<float, 4> v = t0 * w0 + t1 * w1 + t2 * w2 + t3 * w3;
            return silu4(v);
        };

        const esimd_simd<float, 4> q4 = conv4(hk * kD + c0);
        const esimd_simd<float, 4> k4 = conv4(q_dim + hk * kD + c0);
        const esimd_simd<float, 4> v_reg = conv4(2 * q_dim + hv * kD + c0);
        const esimd_simd<float, 4> z_reg = esimd::convert<float>(
            esimd::block_load<bf16, 4>(row_linear_all + qkv_dim + hv * kD + c0));

        esimd::slm_scalar_store<float>(static_cast<uint32_t>(kRedOff + tid * 4), reduce4(q4 * q4));
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(kRedKOff + tid * 4), reduce4(k4 * k4));
        esimd::barrier();

        const float q_sq = reduce_simd32(esimd::slm_block_load<float, 32>(kRedOff));
        const float k_sq = reduce_simd32(esimd::slm_block_load<float, 32>(kRedKOff));
        const float q_scale = 1.0f / esimd::sqrt(q_sq + eps);
        const float k_scale = 1.0f / esimd::sqrt(k_sq + eps);

        esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kQOff + c0 * 4), q4 * q_scale);
        esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kKOff + c0 * 4), k4 * k_scale);
        esimd::barrier();

        const bf16* a_ptr = row_linear_all + qkv_dim + v_dim;
        const bf16* b_ptr = a_ptr + v_heads;
        const float beta = 1.0f / (1.0f + esimd::exp(-static_cast<float>(b_ptr[hv])));
        const float alpha = static_cast<float>(a_ptr[hv]);
        const float g_pre = esimd_softplus_scalar(alpha + static_cast<float>(dt_bias[hv]))
                          * (-esimd::exp(a_log[hv]));
        const float decay = esimd::exp(g_pre);

        constexpr esimd::properties props_s_ld{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_s_st{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};

        float* s_base = row_state + static_cast<size_t>(hv) * kD * kD + c0;
        esimd_simd<float, 4> acc(0.0f);

        for (int row = 0; row < kD; row += 16) {
            esimd_simd<float, 16> k16 = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(kKOff + row * 4));
            k16 *= decay;
#pragma unroll
            for (int g = 0; g < 16; g += 4) {
                const esimd_simd<float, 4> r0 = esimd::block_load<float, 4>(s_base + static_cast<size_t>(row + g + 0) * kD, props_s_ld);
                const esimd_simd<float, 4> r1 = esimd::block_load<float, 4>(s_base + static_cast<size_t>(row + g + 1) * kD, props_s_ld);
                const esimd_simd<float, 4> r2 = esimd::block_load<float, 4>(s_base + static_cast<size_t>(row + g + 2) * kD, props_s_ld);
                const esimd_simd<float, 4> r3 = esimd::block_load<float, 4>(s_base + static_cast<size_t>(row + g + 3) * kD, props_s_ld);
                acc += r0 * float(k16[g + 0]);
                acc += r1 * float(k16[g + 1]);
                acc += r2 * float(k16[g + 2]);
                acc += r3 * float(k16[g + 3]);
            }
        }

        const esimd_simd<float, 4> dval = (v_reg - acc) * beta;
        esimd_simd<float, 4> out_v(0.0f);

        for (int row = 0; row < kD; row += 16) {
            esimd_simd<float, 16> k16 = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(kKOff + row * 4));
            esimd_simd<float, 16> q16 = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(kQOff + row * 4));
#pragma unroll
            for (int g = 0; g < 16; g += 4) {
                const esimd_simd<float, 4> r0 = esimd::block_load<float, 4>(s_base + static_cast<size_t>(row + g + 0) * kD, props_s_ld) * decay + float(k16[g + 0]) * dval;
                const esimd_simd<float, 4> r1 = esimd::block_load<float, 4>(s_base + static_cast<size_t>(row + g + 1) * kD, props_s_ld) * decay + float(k16[g + 1]) * dval;
                const esimd_simd<float, 4> r2 = esimd::block_load<float, 4>(s_base + static_cast<size_t>(row + g + 2) * kD, props_s_ld) * decay + float(k16[g + 2]) * dval;
                const esimd_simd<float, 4> r3 = esimd::block_load<float, 4>(s_base + static_cast<size_t>(row + g + 3) * kD, props_s_ld) * decay + float(k16[g + 3]) * dval;
                esimd::block_store<float, 4>(s_base + static_cast<size_t>(row + g + 0) * kD, r0, props_s_st);
                esimd::block_store<float, 4>(s_base + static_cast<size_t>(row + g + 1) * kD, r1, props_s_st);
                esimd::block_store<float, 4>(s_base + static_cast<size_t>(row + g + 2) * kD, r2, props_s_st);
                esimd::block_store<float, 4>(s_base + static_cast<size_t>(row + g + 3) * kD, r3, props_s_st);
                out_v += r0 * float(q16[g + 0]);
                out_v += r1 * float(q16[g + 1]);
                out_v += r2 * float(q16[g + 2]);
                out_v += r3 * float(q16[g + 3]);
            }
        }

        const esimd_simd<float, 4> scaled_out = out_v * scale;
        esimd::barrier();
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(kRedOff + tid * 4), reduce4(scaled_out * scaled_out));
        esimd::barrier();

        const float out_sq = reduce_simd32(esimd::slm_block_load<float, 32>(kRedOff));
        const float out_scale = 1.0f / esimd::sqrt(out_sq / static_cast<float>(kD) + eps);
        const esimd_simd<float, 4> nw = esimd::block_load<float, 4>(norm_w + c0);
        const esimd_simd<float, 4> n = scaled_out * out_scale * nw;
        const esimd_simd<float, 4> gate = SigmoidGate ? sigmoid4(z_reg) : silu4(z_reg);
        esimd::block_store<bf16, 4>(row_out + hv * kD + c0, esimd::convert<bf16>(n * gate));
    }
};

struct EsimdGdnCommitConvHistoryRowsKernel {
    static constexpr int kWg = 16;

    const bf16* linear_all;
    GdnRowTable4 table;
    int rows;
    int qkv_dim;
    int linear_stride;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(it.get_global_id(0));
        const int base = static_cast<int>(it.get_global_id(1)) * 32;
        if (r >= rows || base >= qkv_dim) return;
        const int row = ((table.conv_head[r] % 3) + 3) % 3;
        float* dst = table.conv_state[r] + static_cast<size_t>(row) * qkv_dim + base;
        const bf16* src = linear_all + static_cast<size_t>(r) * linear_stride + base;
        if (base + 32 <= qkv_dim) {
            esimd_simd<bf16, 32> v = esimd::block_load<bf16, 32>(src);
            esimd::block_store<float, 32>(dst, esimd::convert<float>(v));
        } else {
            for (int i = 0; base + i < qkv_dim; ++i) {
                dst[i] = static_cast<float>(src[i]);
            }
        }
    }
};

// =========================================================================
// 4. MoE Front Fused, Softmax Top-K (512) & Ordered Accumulate (ESIMD)
// =========================================================================

// Fused BF16 GEMV for router_w[experts, hidden] + shared_gate_w[1, hidden] + optional x -> x_host copy.
// Parameterized by (RowsPerWG, KSplit): (2, 8) for experts<=256 (129 WGs = 2064 threads),
// (4, 4) for experts>256 (129 WGs = 2064 threads).
template <int StaticRows, int RowsPerWG, int KSplit>
struct EsimdMoeFrontFusedKernel {
    static constexpr int kRowsPerWg = RowsPerWG;
    static constexpr int kKSplit = KSplit;
    static constexpr int kWg = kRowsPerWg * kKSplit; // 16
    static constexpr int kSlmBytes = kWg * StaticRows * 4;

    const bf16* router_w;
    const bf16* shared_gate_w;
    const bf16* x;
    bf16* router_scores;
    bf16* shared_gate;
    bf16* optional_x_host;
    int hidden;
    int experts;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int gid = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int local_row = lid / kKSplit;
        const int k_tid = lid % kKSplit;
        const int row = gid * kRowsPerWg + local_row;
        const bool valid_row = (row <= experts);

        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_x64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        // Group 0 also mirrors x[0..StaticRows*hidden) into pinned host RAM for CPU cold experts.
        if (optional_x_host != nullptr && gid == 0) {
            const int total_blks_x = (StaticRows * hidden) >> 6;
            for (int b = lid; b < total_blks_x; b += kWg) {
                esimd_simd<bf16, 64> xv = esimd::block_load<bf16, 64>(x + (b << 6), props_x64);
                esimd::block_store<bf16, 64>(optional_x_host + (b << 6), xv);
            }
        }

        const int total_blks = hidden >> 6; // hidden / 64
        const int b_per_t = (total_blks + kKSplit - 1) / kKSplit;
        const int b_start = k_tid * b_per_t;
        const int b_end = std::min(total_blks, b_start + b_per_t);

        esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

        if (valid_row && b_start < b_end) {
            const bf16* w_row = (row < experts)
                ? (router_w + static_cast<size_t>(row) * hidden)
                : shared_gate_w;
            esimd_simd<bf16, 64> w_cur = esimd::block_load<bf16, 64>(w_row + (b_start << 6), props_w64);
            for (int b = b_start; b < b_end - 1; ++b) {
                esimd_simd<bf16, 64> w_nxt = esimd::block_load<bf16, 64>(w_row + ((b + 1) << 6), props_w64);
                const esimd_simd<float, 32> w_lo = esimd::convert<float>(w_cur.template select<32, 1>(0).read());
                const esimd_simd<float, 32> w_hi = esimd::convert<float>(w_cur.template select<32, 1>(32).read());
                const int k_off = b << 6;
#pragma unroll
                for (int r = 0; r < StaticRows; ++r) {
                    esimd_simd<bf16, 64> x_cur = esimd::block_load<bf16, 64>(
                        x + static_cast<size_t>(r) * hidden + k_off, props_x64);
                    acc[r] += w_lo * esimd::convert<float>(x_cur.template select<32, 1>(0).read());
                    acc[r] += w_hi * esimd::convert<float>(x_cur.template select<32, 1>(32).read());
                }
                w_cur = w_nxt;
            }
            {
                const int last_b = b_end - 1;
                const esimd_simd<float, 32> w_lo = esimd::convert<float>(w_cur.template select<32, 1>(0).read());
                const esimd_simd<float, 32> w_hi = esimd::convert<float>(w_cur.template select<32, 1>(32).read());
                const int k_off = last_b << 6;
#pragma unroll
                for (int r = 0; r < StaticRows; ++r) {
                    esimd_simd<bf16, 64> x_cur = esimd::block_load<bf16, 64>(
                        x + static_cast<size_t>(r) * hidden + k_off, props_x64);
                    acc[r] += w_lo * esimd::convert<float>(x_cur.template select<32, 1>(0).read());
                    acc[r] += w_hi * esimd::convert<float>(x_cur.template select<32, 1>(32).read());
                }
            }
        }

        float sums[StaticRows];
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            sums[r] = reduce_simd32(acc[r]);
            esimd::slm_scalar_store<float>(static_cast<uint32_t>((lid * StaticRows + r) * 4), sums[r]);
        }
        esimd::barrier();

        if (valid_row && k_tid == 0) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                float total = sums[r];
#pragma unroll
                for (int t = 1; t < kKSplit; ++t) {
                    total += esimd::slm_scalar_load<float>(
                        static_cast<uint32_t>(((local_row * kKSplit + t) * StaticRows + r) * 4));
                }
                if (row < experts) {
                    router_scores[static_cast<size_t>(r) * experts + row] = bf16(total);
                } else {
                    shared_gate[r] = bf16(total);
                }
            }
        }
    }
};

// ESIMD 256/512-expert Softmax + Top-K (1 WG = 16 threads, each thread owns NumExperts/16 experts in GRF).
// Double-buffered SLM reduces Top-K barriers from 3/iter to 1/iter (cuts 27 barriers -> 10 barriers).
template <int NumExperts>
struct EsimdRouterSoftmaxTopKKernel {
    static_assert(NumExperts == 256 || NumExperts == 512, "NumExperts must be 256 or 512");
    static constexpr int kWg = 16;
    static constexpr int kPerThread = NumExperts / kWg; // 16 or 32
    // Double-buffered (val[16], idx[16]) slots = 2 * 128 B = 256 B; zero WAR barrier between Top-K iters.
    static constexpr int kBufStride = 128;
    static constexpr int kValOff0 = 0;
    static constexpr int kIdxOff0 = 64;
    static constexpr int kSlmBytes = 256;

    const bf16* router_scores;
    int* expert_ids;
    float* expert_weights;
    int top_k;
    int norm_topk_prob;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int token = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int base = tid * kPerThread;

        esimd_simd<float, kPerThread> s = esimd::convert<float>(
            esimd::block_load<bf16, kPerThread>(router_scores + static_cast<size_t>(token) * NumExperts + base));

        // 1. Softmax max (uses slot 0)
        auto reduce_max16 = [](esimd_simd<float, 16> m16) SYCL_ESIMD_FUNCTION -> float {
            esimd_simd<float, 8> m8 = esimd::max<float>(m16.template select<8, 1>(0).read(), m16.template select<8, 1>(8).read());
            esimd_simd<float, 4> m4 = esimd::max<float>(m8.template select<4, 1>(0).read(), m8.template select<4, 1>(4).read());
            esimd_simd<float, 2> m2 = esimd::max<float>(m4.template select<2, 1>(0).read(), m4.template select<2, 1>(2).read());
            return (float(m2[0]) >= float(m2[1])) ? float(m2[0]) : float(m2[1]);
        };
        float local_max = 0.0f;
        if constexpr (kPerThread == 32) {
            esimd_simd<float, 16> m16 = esimd::max<float>(s.template select<16, 1>(0).read(), s.template select<16, 1>(16).read());
            local_max = reduce_max16(m16);
        } else {
            local_max = reduce_max16(s);
        }
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(kValOff0 + tid * 4), local_max);
        esimd::barrier();
        const float max_val = reduce_max16(esimd::slm_block_load<float, 16>(kValOff0));

        // 2. Exp + sum (uses slot 1 -> zero WAR barrier needed after max_val load!)
        esimd_simd<float, kPerThread> p = esimd::exp(s - max_val);
        float local_sum = 0.0f;
        if constexpr (kPerThread == 32) {
            local_sum = reduce_simd32(p);
        } else {
            local_sum = reduce_simd16(p);
        }
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(kBufStride + kValOff0 + tid * 4), local_sum);
        esimd::barrier();
        const float sum_exp = reduce_simd16(esimd::slm_block_load<float, 16>(kBufStride + kValOff0));
        const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        p *= inv_sum;

        // 3. Top-K in registers (tie-break: lower expert index wins); only 1 barrier per k via ping-pong slots!
        auto argmax_pair = [](esimd_simd<float, 16> v16, esimd_simd<int32_t, 16> i16,
                              float& out_v, int32_t& out_i) SYCL_ESIMD_FUNCTION {
            auto v_lo = v16.template select<8, 1>(0);
            auto v_hi = v16.template select<8, 1>(8);
            auto i_lo = i16.template select<8, 1>(0);
            auto i_hi = i16.template select<8, 1>(8);
            auto m8 = (v_hi > v_lo) | ((v_hi == v_lo) & (i_hi < i_lo));
            esimd_simd<float, 8>   v8 = esimd::merge(v_hi, v_lo, m8);
            esimd_simd<int32_t, 8> idx8 = esimd::merge(i_hi, i_lo, m8);

            auto v8_lo = v8.template select<4, 1>(0);
            auto v8_hi = v8.template select<4, 1>(4);
            auto i8_lo = idx8.template select<4, 1>(0);
            auto i8_hi = idx8.template select<4, 1>(4);
            auto m4 = (v8_hi > v8_lo) | ((v8_hi == v8_lo) & (i8_hi < i8_lo));
            esimd_simd<float, 4>   v4 = esimd::merge(v8_hi, v8_lo, m4);
            esimd_simd<int32_t, 4> idx4 = esimd::merge(i8_hi, i8_lo, m4);

            auto v4_lo = v4.template select<2, 1>(0);
            auto v4_hi = v4.template select<2, 1>(2);
            auto i4_lo = idx4.template select<2, 1>(0);
            auto i4_hi = idx4.template select<2, 1>(2);
            auto m2 = (v4_hi > v4_lo) | ((v4_hi == v4_lo) & (i4_hi < i4_lo));
            esimd_simd<float, 2>   v2 = esimd::merge(v4_hi, v4_lo, m2);
            esimd_simd<int32_t, 2> idx2 = esimd::merge(i4_hi, i4_lo, m2);

            const float av = v2[0], bv = v2[1];
            const int32_t ai = idx2[0], bi = idx2[1];
            if (bv > av || (bv == av && bi < ai)) { out_v = bv; out_i = bi; }
            else { out_v = av; out_i = ai; }
        };

        esimd_simd<int32_t, kPerThread> idxs(base, 1);
        int* dst_ids = expert_ids + static_cast<size_t>(token) * top_k;
        float* dst_w = expert_weights + static_cast<size_t>(token) * top_k;
        float top_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const uint32_t slot_off = static_cast<uint32_t>((k & 1) * kBufStride);
            float lv = -1.0e38f;
            int32_t li = 999999;
            if constexpr (kPerThread == 32) {
                auto vlo = p.template select<16, 1>(0);
                auto vhi = p.template select<16, 1>(16);
                auto ilo = idxs.template select<16, 1>(0);
                auto ihi = idxs.template select<16, 1>(16);
                auto m16 = (vhi > vlo) | ((vhi == vlo) & (ihi < ilo));
                esimd_simd<float, 16>   v16 = esimd::merge(vhi, vlo, m16);
                esimd_simd<int32_t, 16> i16 = esimd::merge(ihi, ilo, m16);
                argmax_pair(v16, i16, lv, li);
            } else {
                argmax_pair(p, idxs, lv, li);
            }
            esimd::slm_scalar_store<float>(slot_off + kValOff0 + static_cast<uint32_t>(tid * 4), lv);
            esimd::slm_scalar_store<int32_t>(slot_off + kIdxOff0 + static_cast<uint32_t>(tid * 4), li);
            esimd::barrier();

            esimd_simd<float, 16> gv = esimd::slm_block_load<float, 16>(slot_off + kValOff0);
            esimd_simd<int32_t, 16> gi = esimd::slm_block_load<int32_t, 16>(slot_off + kIdxOff0);
            float win_v = -1.0e38f;
            int32_t win_i = 999999;
            argmax_pair(gv, gi, win_v, win_i);
            if (tid == 0) {
                dst_ids[k] = win_i;
                dst_w[k] = win_v;
                top_sum += win_v;
            }
            p.merge(-1.0e38f, idxs == win_i);
        }

        if (tid == 0 && norm_topk_prob && top_sum > 0.0f) {
            const float norm_inv = 1.0f / top_sum;
            for (int k = 0; k < top_k; ++k) {
                dst_w[k] *= norm_inv;
            }
        }
    }
};

// Zero-SLM, Zero-Barrier Single-Thread-Per-Token ESIMD 256-expert Softmax + Top-K.
// Holds all 256 probabilities in 8 x simd<float, 32> (32 GRFs), eliminating all 10 SLM barriers!
struct EsimdRouterSoftmaxTopK256Kernel {
    static constexpr int kWg = 1;

    const bf16* router_scores;
    int* expert_ids;
    float* expert_weights;
    int top_k;
    int norm_topk_prob;
    int* device_ids;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int token = static_cast<int>(it.get_group(0));
        const bf16* src = router_scores + static_cast<size_t>(token) * 256u;

        esimd_simd<float, 32> p[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            p[c] = esimd::convert<float>(esimd::block_load<bf16, 32>(src + c * 32));
        }

        auto reduce_max32 = [](esimd_simd<float, 32> v32) SYCL_ESIMD_FUNCTION -> float {
            esimd_simd<float, 16> m16 = esimd::max<float>(v32.template select<16, 1>(0).read(), v32.template select<16, 1>(16).read());
            esimd_simd<float, 8>  m8  = esimd::max<float>(m16.template select<8, 1>(0).read(),  m16.template select<8, 1>(8).read());
            esimd_simd<float, 4>  m4  = esimd::max<float>(m8.template select<4, 1>(0).read(),   m8.template select<4, 1>(4).read());
            esimd_simd<float, 2>  m2  = esimd::max<float>(m4.template select<2, 1>(0).read(),   m4.template select<2, 1>(2).read());
            return (float(m2[0]) >= float(m2[1])) ? float(m2[0]) : float(m2[1]);
        };

        // 1. Softmax max
        esimd_simd<float, 32> vmax0 = esimd::max<float>(esimd::max<float>(p[0], p[1]), esimd::max<float>(p[2], p[3]));
        esimd_simd<float, 32> vmax1 = esimd::max<float>(esimd::max<float>(p[4], p[5]), esimd::max<float>(p[6], p[7]));
        const float max_val = reduce_max32(esimd::max<float>(vmax0, vmax1));

        // 2. Exp + sum + normalize
        esimd_simd<float, 32> vsum(0.0f);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            p[c] = esimd::exp(p[c] - max_val);
            vsum += p[c];
        }
        const float sum_exp = reduce_simd32(vsum);
        const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) p[c] *= inv_sum;

        // 3. Register-resident Top-K (exact lower-index tie-break, zero barriers)
        auto argmax_pair32 = [](esimd_simd<float, 32> v32, esimd_simd<int32_t, 32> i32,
                                float& out_v, int32_t& out_i) SYCL_ESIMD_FUNCTION {
            auto v16_lo = v32.template select<16, 1>(0);
            auto v16_hi = v32.template select<16, 1>(16);
            auto i16_lo = i32.template select<16, 1>(0);
            auto i16_hi = i32.template select<16, 1>(16);
            auto m16 = (v16_hi > v16_lo) | ((v16_hi == v16_lo) & (i16_hi < i16_lo));
            esimd_simd<float, 16>   v16 = esimd::merge(v16_hi, v16_lo, m16);
            esimd_simd<int32_t, 16> idx16 = esimd::merge(i16_hi, i16_lo, m16);

            auto v8_lo = v16.template select<8, 1>(0);
            auto v8_hi = v16.template select<8, 1>(8);
            auto i8_lo = idx16.template select<8, 1>(0);
            auto i8_hi = idx16.template select<8, 1>(8);
            auto m8 = (v8_hi > v8_lo) | ((v8_hi == v8_lo) & (i8_hi < i8_lo));
            esimd_simd<float, 8>   v8 = esimd::merge(v8_hi, v8_lo, m8);
            esimd_simd<int32_t, 8> idx8 = esimd::merge(i8_hi, i8_lo, m8);

            auto v4_lo = v8.template select<4, 1>(0);
            auto v4_hi = v8.template select<4, 1>(4);
            auto i4_lo = idx8.template select<4, 1>(0);
            auto i4_hi = idx8.template select<4, 1>(4);
            auto m4 = (v4_hi > v4_lo) | ((v4_hi == v4_lo) & (i4_hi < i4_lo));
            esimd_simd<float, 4>   v4 = esimd::merge(v4_hi, v4_lo, m4);
            esimd_simd<int32_t, 4> idx4 = esimd::merge(i4_hi, i4_lo, m4);

            auto v2_lo = v4.template select<2, 1>(0);
            auto v2_hi = v4.template select<2, 1>(2);
            auto i2_lo = idx4.template select<2, 1>(0);
            auto i2_hi = idx4.template select<2, 1>(2);
            auto m2 = (v2_hi > v2_lo) | ((v2_hi == v2_lo) & (i2_hi < i2_lo));
            esimd_simd<float, 2>   v2 = esimd::merge(v2_hi, v2_lo, m2);
            esimd_simd<int32_t, 2> idx2 = esimd::merge(i2_hi, i2_lo, m2);

            const float av = v2[0], bv = v2[1];
            const int32_t ai = idx2[0], bi = idx2[1];
            if (bv > av || (bv == av && bi < ai)) { out_v = bv; out_i = bi; }
            else { out_v = av; out_i = ai; }
        };

        int* dst_ids = expert_ids + static_cast<size_t>(token) * top_k;
        float* dst_w = expert_weights + static_cast<size_t>(token) * top_k;
        const esimd_simd<int32_t, 32> lane_idx(0, 1);
        float top_sum = 0.0f;

        for (int k = 0; k < top_k; ++k) {
            esimd_simd<float, 32> best_v = p[0];
            esimd_simd<int32_t, 32> best_i = lane_idx;
#pragma unroll
            for (int c = 1; c < 8; ++c) {
                esimd_simd<int32_t, 32> ci = lane_idx + (c * 32);
                auto m = (p[c] > best_v); // strictly greater preserves lower index on ties since c*32 > best_i!
                best_v = esimd::merge(p[c], best_v, m);
                best_i = esimd::merge(ci, best_i, m);
            }
            float win_v = -1.0e38f;
            int32_t win_i = 999999;
            argmax_pair32(best_v, best_i, win_v, win_i);
            dst_ids[k] = win_i;
            if (device_ids) device_ids[token * top_k + k] = win_i;
            dst_w[k] = win_v;
            top_sum += win_v;

            const int wc = win_i >> 5;
            const int wl = win_i & 31;
            switch (wc) {
                case 0: p[0][wl] = -1.0e38f; break;
                case 1: p[1][wl] = -1.0e38f; break;
                case 2: p[2][wl] = -1.0e38f; break;
                case 3: p[3][wl] = -1.0e38f; break;
                case 4: p[4][wl] = -1.0e38f; break;
                case 5: p[5][wl] = -1.0e38f; break;
                case 6: p[6][wl] = -1.0e38f; break;
                case 7: p[7][wl] = -1.0e38f; break;
            }
        }

        if (norm_topk_prob && top_sum > 0.0f) {
            const float norm_inv = 1.0f / top_sum;
            for (int k = 0; k < top_k; ++k) {
                dst_w[k] *= norm_inv;
            }
        }
    }
};

using EsimdRouterSoftmaxTopK512Kernel = EsimdRouterSoftmaxTopKKernel<512>;

// ESIMD Ordered Accumulate across top_k ranks (GPU down_acc + optional CPU pinned rows + fused shared expert).
// 8 threads/WG (16 WGs for hidden=2048 -> 2x Xe-core fanout), each thread handles 16 contiguous hidden elements.
// Uses L1::uncached + L2::uncached on host-written weights/rank_to_row/cpu_values so monolithic
// doorbell L0 command lists always observe coherent host writes without stale GPU L1/L2 lines.
struct EsimdMoeOrderedAccumulateKernel {
    static constexpr int kWg = 8;
    static constexpr int kSlmWOff = 0;   // 16 * 4 = 64 B
    static constexpr int kSlmROff = 64;  // 16 * 4 = 64 B
    static constexpr int kSlmBytes = 128;

    const float* down_acc;
    const float* cpu_values;
    const int* rank_to_row;
    const float* weights;
    const bf16* shared_out;
    const bf16* shared_gate;
    bf16* y;
    int top_k;
    int hidden;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        constexpr esimd::properties props_host_uc4{
            esimd::alignment<4>,
            esimd::cache_hint_L1<esimd::cache_hint::uncached>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_host_uc16{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::uncached>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};

        const int lid = static_cast<int>(it.get_local_linear_id());
        const bool has_cpu = (rank_to_row != nullptr && cpu_values != nullptr);
        if (top_k == 8) {
            if (lid == 0) {
                esimd_simd<float, 8> w8 = esimd::block_load<float, 8>(weights, props_host_uc4);
                esimd::slm_block_store<float, 8>(kSlmWOff, w8);
                esimd_simd<int, 8> r8 = has_cpu
                    ? esimd::block_load<int, 8>(rank_to_row, props_host_uc4)
                    : esimd_simd<int, 8>(-1);
                esimd::slm_block_store<int, 8>(kSlmROff, r8);
            }
        } else {
            for (int k = lid; k < top_k && k < 16; k += kWg) {
                const float wk = esimd::block_load<float, 1>(weights + k, props_host_uc4)[0];
                esimd::slm_scalar_store<float>(static_cast<uint32_t>(kSlmWOff + k * 4), wk);
                const int rk = has_cpu
                    ? esimd::block_load<int, 1>(rank_to_row + k, props_host_uc4)[0]
                    : -1;
                esimd::slm_scalar_store<int>(static_cast<uint32_t>(kSlmROff + k * 4), rk);
            }
        }
        esimd::barrier();

        const int base = static_cast<int>(it.get_global_linear_id()) * 16;
        if (base >= hidden) return;

        esimd_simd<float, 16> total(0.0f);
        if (top_k == 8) {
            const esimd_simd<float, 8> w8 = esimd::slm_block_load<float, 8>(kSlmWOff);
            const esimd_simd<int, 8> r8 = esimd::slm_block_load<int, 8>(kSlmROff);
            auto load_k = [&](int k) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 16> {
                const int cpu_row = r8[k];
                return (cpu_row >= 0)
                    ? esimd::block_load<float, 16>(
                          cpu_values + static_cast<size_t>(cpu_row) * hidden + base, props_host_uc16)
                    : esimd::block_load<float, 16>(
                          down_acc + static_cast<size_t>(k) * hidden + base);
            };
            // Issue 4 loads in flight at a time while preserving exact left-to-right accumulation order.
            const esimd_simd<float, 16> v0 = load_k(0);
            const esimd_simd<float, 16> v1 = load_k(1);
            const esimd_simd<float, 16> v2 = load_k(2);
            const esimd_simd<float, 16> v3 = load_k(3);
            total += v0 * float(w8[0]);
            total += v1 * float(w8[1]);
            total += v2 * float(w8[2]);
            total += v3 * float(w8[3]);
            const esimd_simd<float, 16> v4 = load_k(4);
            const esimd_simd<float, 16> v5 = load_k(5);
            const esimd_simd<float, 16> v6 = load_k(6);
            const esimd_simd<float, 16> v7 = load_k(7);
            total += v4 * float(w8[4]);
            total += v5 * float(w8[5]);
            total += v6 * float(w8[6]);
            total += v7 * float(w8[7]);
        } else {
            for (int k = 0; k < top_k; ++k) {
                const float w_exp = (k < 16)
                    ? esimd::slm_scalar_load<float>(static_cast<uint32_t>(kSlmWOff + k * 4))
                    : esimd::block_load<float, 1>(weights + k, props_host_uc4)[0];
                const int cpu_row = (k < 16)
                    ? esimd::slm_scalar_load<int>(static_cast<uint32_t>(kSlmROff + k * 4))
                    : (has_cpu ? esimd::block_load<int, 1>(rank_to_row + k, props_host_uc4)[0] : -1);
                esimd_simd<float, 16> v = (cpu_row >= 0)
                    ? esimd::block_load<float, 16>(
                          cpu_values + static_cast<size_t>(cpu_row) * hidden + base, props_host_uc16)
                    : esimd::block_load<float, 16>(
                          down_acc + static_cast<size_t>(k) * hidden + base);
                total += v * w_exp;
            }
        }

        esimd_simd<bf16, 16> routed = esimd::convert<bf16>(total);
        if (shared_out != nullptr && shared_gate != nullptr) {
            const float gate = static_cast<float>(shared_gate[0]);
            const float gate_act = 1.0f / (1.0f + esimd::exp(-gate));
            esimd_simd<bf16, 16> sh = esimd::block_load<bf16, 16>(shared_out + base);
            esimd_simd<float, 16> comb = esimd::convert<float>(routed) + gate_act * esimd::convert<float>(sh);
            esimd::block_store<bf16, 16>(y + base, esimd::convert<bf16>(comb));
        } else {
            esimd::block_store<bf16, 16>(y + base, routed);
        }
    }
};

struct MoeCpuHostRowsPack4 {
    MoeCpuHostRowsDesc entries[4];
};

// Multi-token ordered MoE accumulate (tokens >= 1, arbitrary hidden, optional CPU host rows & shared expert).
template <bool UseHostPack>
struct EsimdMoeOrderedAccumulateRowsKernel {
    const float* down_acc;
    const float* weights;
    bf16* y;
    const bf16* shared_out;
    const bf16* shared_gate;
    const float* cpu_values_t0;
    const int* rank_to_row_t0;
    MoeCpuHostRowsPack4 host_pack;
    int tokens;
    int top_k;
    int hidden;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int t = static_cast<int>(it.get_global_id(0));
        const int base = static_cast<int>(it.get_global_id(1)) * 16;
        if (t >= tokens || base >= hidden) return;
        const int rem = (hidden - base) < 16 ? (hidden - base) : 16;
        const size_t token_rank_base = static_cast<size_t>(t) * top_k;
        const size_t y_off = static_cast<size_t>(t) * hidden + base;
        const bool has_shared = (shared_out != nullptr && shared_gate != nullptr);
        const float gate_act = has_shared
            ? (1.0f / (1.0f + esimd::exp(-static_cast<float>(shared_gate[t]))))
            : 0.0f;

        bool can_vec = (rem == 16) &&
            ((reinterpret_cast<uintptr_t>(y + y_off) & 3u) == 0) &&
            (!has_shared || ((reinterpret_cast<uintptr_t>(shared_out + y_off) & 3u) == 0));

        if (can_vec) {
            esimd_simd<float, 16> total(0.0f);
            for (int k = 0; k < top_k; ++k) {
                float w_exp = 0.0f;
                const float* src = nullptr;
                if constexpr (UseHostPack) {
                    const auto& hr = host_pack.entries[t];
                    w_exp = hr.has_host_weights ? hr.host_weights[k] : weights[token_rank_base + k];
                    const int cpu_row = hr.rank_to_row[k];
                    src = (cpu_row >= 0)
                        ? (hr.values + static_cast<size_t>(cpu_row) * hidden + base)
                        : (down_acc + (token_rank_base + k) * hidden + base);
                } else {
                    w_exp = weights[token_rank_base + k];
                    const int cpu_row = (t == 0 && rank_to_row_t0 != nullptr && cpu_values_t0 != nullptr)
                        ? rank_to_row_t0[k] : -1;
                    src = (cpu_row >= 0)
                        ? (cpu_values_t0 + static_cast<size_t>(cpu_row) * hidden + base)
                        : (down_acc + (token_rank_base + k) * hidden + base);
                }
                esimd_simd<float, 16> v = esimd::block_load<float, 16>(src);
                total += v * w_exp;
            }
            esimd_simd<bf16, 16> routed = esimd::convert<bf16>(total);
            if (has_shared) {
                esimd_simd<bf16, 16> sh = esimd::block_load<bf16, 16>(shared_out + y_off);
                esimd_simd<float, 16> comb = esimd::convert<float>(routed) + gate_act * esimd::convert<float>(sh);
                esimd::block_store<bf16, 16>(y + y_off, esimd::convert<bf16>(comb));
            } else {
                esimd::block_store<bf16, 16>(y + y_off, routed);
            }
        } else {
            for (int i = 0; i < rem; ++i) {
                float total = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    float w_exp = 0.0f;
                    float val = 0.0f;
                    if constexpr (UseHostPack) {
                        const auto& hr = host_pack.entries[t];
                        w_exp = hr.has_host_weights ? hr.host_weights[k] : weights[token_rank_base + k];
                        const int cpu_row = hr.rank_to_row[k];
                        val = (cpu_row >= 0)
                            ? hr.values[static_cast<size_t>(cpu_row) * hidden + base + i]
                            : down_acc[(token_rank_base + k) * hidden + base + i];
                    } else {
                        w_exp = weights[token_rank_base + k];
                        const int cpu_row = (t == 0 && rank_to_row_t0 != nullptr && cpu_values_t0 != nullptr)
                            ? rank_to_row_t0[k] : -1;
                        val = (cpu_row >= 0)
                            ? cpu_values_t0[static_cast<size_t>(cpu_row) * hidden + base + i]
                            : down_acc[(token_rank_base + k) * hidden + base + i];
                    }
                    total += w_exp * val;
                }
                const bf16 routed = bf16(total);
                if (has_shared) {
                    y[y_off + i] = bf16(static_cast<float>(routed) + gate_act * static_cast<float>(shared_out[y_off + i]));
                } else {
                    y[y_off + i] = routed;
                }
            }
        }
    }
};

// ESIMD deterministic race-free Q36 fixed-point compact MoE prefill down merge.
// 1 thread handles 8 contiguous hidden elements for one owning activation in [first, first + acts).
struct EsimdMoeMergeCompactDownQ36Kernel {
    const float* down;
    const int* tokens;
    const int* inverse;
    const float* weights;
    int64_t* sum_q36;
    int* invalid;
    int first;
    int acts;
    int top_k;
    int hidden;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int a = static_cast<int>(it.get_global_id(0));
        const int j0 = static_cast<int>(it.get_global_id(1)) * 8;
        if (a >= acts || j0 >= hidden) return;
        const int t = tokens[first + a];
        const int end = first + acts;
        int owner = end;
        const int* inv_row = inverse + static_cast<size_t>(t) * top_k;
        for (int k = 0; k < top_k; ++k) {
            const int p = inv_row[k];
            if (p >= first && p < end && p < owner) owner = p;
        }
        if (first + a != owner) return;

        const int rem = (hidden - j0) < 8 ? (hidden - j0) : 8;
        int64_t* dst = sum_q36 + static_cast<size_t>(t) * hidden + j0;
        const float* w_row = weights + static_cast<size_t>(t) * top_k;

        int64_t acc[8];
        for (int l = 0; l < rem; ++l) acc[l] = dst[l];

        bool any_invalid = false;
        for (int k = 0; k < top_k; ++k) {
            const int p = inv_row[k];
            if (p >= first && p < end) {
                const float wk = w_row[k];
                const float* src = down + static_cast<size_t>(p - first) * hidden + j0;
                if (rem == 8) {
                    esimd_simd<float, 8> v = esimd::block_load<float, 8>(src) * wk;
                    esimd_simd<uint32_t, 8> mag = v.template bit_cast_view<uint32_t>() & uint32_t(0x7fffffffu);
                    esimd_simd<float, 8> scaled = esimd::rnde<float>(v * 68719476736.0f);
                    for (int l = 0; l < 8; ++l) {
                        if (mag[l] > 0x49800000u) {
                            any_invalid = true;
                        } else {
                            acc[l] += static_cast<int64_t>(scaled[l]);
                        }
                    }
                } else {
                    for (int l = 0; l < rem; ++l) {
                        const float fv = wk * src[l];
                        const uint32_t mag = sycl::bit_cast<uint32_t>(fv) & 0x7fffffffu;
                        if (mag > 0x49800000u) {
                            any_invalid = true;
                        } else {
                            const esimd_simd<float, 1> sv(fv * 68719476736.0f);
                            acc[l] += static_cast<int64_t>(esimd::rnde<float>(sv)[0]);
                        }
                    }
                }
            }
        }

        if (any_invalid) {
            esimd::atomic_update<esimd::atomic_op::bit_or>(
                invalid, esimd_simd<uint32_t, 1>(0u), esimd_simd<int32_t, 1>(1));
        }
        for (int l = 0; l < rem; ++l) dst[l] = acc[l];
    }
};

template <int StaticRows, int RowsPerWG, int KSplit>
std::string append_moe_front_cfg_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* router_w, const bf16* shared_gate_w, const bf16* x,
    bf16* router_scores, bf16* shared_gate, bf16* optional_x_host,
    int hidden, int experts) {
    using K = EsimdMoeFrontFusedKernel<StaticRows, RowsPerWG, KSplit>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(K::kWg), sycl::range<1>(K::kWg)),
            K{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0});
    }
    const std::string key = "esimd_moe_front_fused_r" + std::to_string(StaticRows) +
                            "_w" + std::to_string(RowsPerWG) + "k" + std::to_string(KSplit);
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 8).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(router_w), &router_w), "moe_front arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(shared_gate_w), &shared_gate_w), "moe_front arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(x), &x), "moe_front arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(router_scores), &router_scores), "moe_front arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(shared_gate), &shared_gate), "moe_front arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(optional_x_host), &optional_x_host), "moe_front arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(hidden), &hidden), "moe_front arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(experts), &experts), "moe_front arg7");
    const uint32_t wgs = static_cast<uint32_t>((experts + 1 + K::kRowsPerWg - 1) / K::kRowsPerWg);
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(moe_front)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(moe_front)");
    return key;
}

template <int StaticRows>
std::string append_moe_front_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* router_w, const bf16* shared_gate_w, const bf16* x,
    bf16* router_scores, bf16* shared_gate, bf16* optional_x_host,
    int hidden, int experts) {
    if (experts <= 256 && (hidden >> 6) >= 8) {
        return append_moe_front_cfg_impl<StaticRows, 2, 8>(
            ctx, cmd_list, router_w, shared_gate_w, x, router_scores, shared_gate, optional_x_host, hidden, experts);
    }
    return append_moe_front_cfg_impl<StaticRows, 4, 4>(
        ctx, cmd_list, router_w, shared_gate_w, x, router_scores, shared_gate, optional_x_host, hidden, experts);
}

// =========================================================================
// Helper: L0 Argument Binding & Launch
// =========================================================================

template <int StaticRows, bool Bf16Scale>
std::string append_hc_down_w8a16_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* N, const int8_t* w_down_q, const void* s_down, const bf16* w_inject,
    bf16* act, float* inj, int lowrank, int group_dim, int groups) {
    using K = EsimdHcDecodeDownInjectW8A16Kernel<StaticRows, Bf16Scale>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(K::kWg), sycl::range<1>(K::kWg)),
            K{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0});
    }
    const std::string key = std::string("esimd_hc_down_inject_w8a16_") +
        (Bf16Scale ? "bf16s_r" : "f32s_r") + std::to_string(StaticRows);
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(N), &N), "hc_down_w8 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(w_down_q), &w_down_q), "hc_down_w8 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(s_down), &s_down), "hc_down_w8 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(w_inject), &w_inject), "hc_down_w8 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(act), &act), "hc_down_w8 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(inj), &inj), "hc_down_w8 arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(lowrank), &lowrank), "hc_down_w8 arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(group_dim), &group_dim), "hc_down_w8 arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(groups), &groups), "hc_down_w8 arg8");
    const int total_rows = lowrank + (w_inject != nullptr ? groups : 0);
    const uint32_t wgs = static_cast<uint32_t>((total_rows + K::kRowsPerWg - 1) / K::kRowsPerWg);
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(hc_down_w8)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(hc_down_w8)");
    return key;
}

template <int StaticRows, int Lowrank, bool Bf16Scale>
std::string append_hc_up_w8a16_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* act, const int8_t* w_up_q, const void* s_up,
    const bf16* N, bf16* x, int group_dim) {
    using K = EsimdHcDecodeUpMixW8A16Kernel<StaticRows, Lowrank, Bf16Scale>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(K::kWg), sycl::range<1>(K::kWg)),
            K{nullptr, nullptr, nullptr, nullptr, nullptr, 0});
    }
    const std::string key = std::string("esimd_hc_up_mix_w8a16_k") + std::to_string(Lowrank) +
        (Bf16Scale ? "_bf16s_r" : "_f32s_r") + std::to_string(StaticRows);
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 6).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(act), &act), "hc_up_w8 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(w_up_q), &w_up_q), "hc_up_w8 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(s_up), &s_up), "hc_up_w8 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(N), &N), "hc_up_w8 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(x), &x), "hc_up_w8 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(group_dim), &group_dim), "hc_up_w8 arg5");
    const uint32_t wgs = static_cast<uint32_t>((group_dim + K::kDimsPerWg - 1) / K::kDimsPerWg);
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(hc_up_w8)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(hc_up_w8)");
    return key;
}

template <int StaticRows>
std::string append_hc_down_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* N, const bf16* w_down, const bf16* w_inject,
    bf16* act, float* inj, int lowrank, int group_dim, int groups) {
    using K = EsimdHcDecodeDownInjectKernel<StaticRows>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(K::kWg), sycl::range<1>(K::kWg)),
            K{nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0});
    }
    const std::string key = "esimd_hc_down_inject_r" + std::to_string(StaticRows);
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 8).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(N), &N), "hc_down arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(w_down), &w_down), "hc_down arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(w_inject), &w_inject), "hc_down arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(act), &act), "hc_down arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(inj), &inj), "hc_down arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(lowrank), &lowrank), "hc_down arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(group_dim), &group_dim), "hc_down arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(groups), &groups), "hc_down arg7");
    const int total_rows = lowrank + (w_inject != nullptr ? groups : 0);
    const uint32_t wgs = static_cast<uint32_t>((total_rows + K::kRowsPerWg - 1) / K::kRowsPerWg);
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(hc_down)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(hc_down)");
    return key;
}

template <int StaticRows, int Lowrank>
std::string append_hc_up_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* act, const bf16* w_up, const bf16* N, bf16* x, int group_dim) {
    using K = EsimdHcDecodeUpMixKernel<StaticRows, Lowrank>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(K::kWg), sycl::range<1>(K::kWg)),
            K{nullptr, nullptr, nullptr, nullptr, 0});
    }
    const std::string key = "esimd_hc_up_mix_k" + std::to_string(Lowrank) + "_r" + std::to_string(StaticRows);
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 5).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(act), &act), "hc_up arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(w_up), &w_up), "hc_up arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(N), &N), "hc_up arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(x), &x), "hc_up arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(group_dim), &group_dim), "hc_up arg4");
    const uint32_t wgs = static_cast<uint32_t>((group_dim + K::kDimsPerWg - 1) / K::kDimsPerWg);
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(hc_up)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(hc_up)");
    return key;
}

template <int RowsPerWG, int KSplit>
std::string append_moe_gu_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeNf4NestedSlotDesc* slots, const int* selected,
    const int* token_ids, const float* nested_qmap,
    const bf16* x, bf16* h, int num_experts, int hidden, int intermediate) {
    using K = EsimdMoeNested256GateUpSwigluKernel<RowsPerWG, KSplit>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(K::kWg), sycl::range<1>(K::kWg)),
            K{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0});
    }
    const std::string key = "esimd_moe_n256_gu_r" + std::to_string(RowsPerWG) + "_k" + std::to_string(KSplit);
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(slots), &slots), "moe_gu arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(selected), &selected), "moe_gu arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(token_ids), &token_ids), "moe_gu arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(nested_qmap), &nested_qmap), "moe_gu arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(x), &x), "moe_gu arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(h), &h), "moe_gu arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(num_experts), &num_experts), "moe_gu arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(hidden), &hidden), "moe_gu arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(intermediate), &intermediate), "moe_gu arg8");
    const int total_rows = num_experts * intermediate;
    const uint32_t wgs = static_cast<uint32_t>((total_rows + RowsPerWG - 1) / RowsPerWG);
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(moe_gu)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(moe_gu)");
    return key;
}

template <bool SigmoidGate>
std::string append_gdn_esimd_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, float* state, float* conv_state,
    bf16* out, int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, float eps, float scale, bool commit_history,
    const float* state_in) {
    using K = EsimdGdnDecodeBf16Kernel<SigmoidGate>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(K::kWg), sycl::range<1>(K::kWg)),
            K{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              0, nullptr, 0, 0, 0.0f, 0.0f, nullptr});
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            EsimdGdnCommitConvHistoryKernel{nullptr, nullptr, 0, nullptr, 0});
    }
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(128.0f));
    const std::string key = SigmoidGate ? "esimd_gdn_decode_bf16_sigmoid" : "esimd_gdn_decode_bf16_silu";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 15).ze_kernel;
    const float* cs_const = conv_state;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(linear_all), &linear_all), "gdn arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(conv_w), &conv_w), "gdn arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(norm_w), &norm_w), "gdn arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(a_log), &a_log), "gdn arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(dt_bias), &dt_bias), "gdn arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(state), &state), "gdn arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(cs_const), &cs_const), "gdn arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(out), &out), "gdn arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(conv_head), &conv_head), "gdn arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(conv_head_dev), &conv_head_dev), "gdn arg9");
    ze_check(zeKernelSetArgumentValue(zk, 10, sizeof(q_heads), &q_heads), "gdn arg10");
    ze_check(zeKernelSetArgumentValue(zk, 11, sizeof(v_heads), &v_heads), "gdn arg11");
    ze_check(zeKernelSetArgumentValue(zk, 12, sizeof(eps), &eps), "gdn arg12");
    ze_check(zeKernelSetArgumentValue(zk, 13, sizeof(eff_scale), &eff_scale), "gdn arg13");
    ze_check(zeKernelSetArgumentValue(zk, 14, sizeof(state_in), &state_in), "gdn arg14");
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(gdn)");
    ze_group_count_t d{static_cast<uint32_t>(v_heads), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(gdn)");

    if (commit_history) {
        ze_check(zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr), "barrier(gdn_commit)");
        const int qkv_dim = (2 * q_heads + v_heads) * 128;
        ze_kernel_handle_t zk_c =
            ctx.kernel_registry().get_or_load<EsimdGdnCommitConvHistoryKernel>(
                ctx, "esimd_gdn_commit_conv_history", 5).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk_c, 0, sizeof(linear_all), &linear_all), "gdn_c arg0");
        ze_check(zeKernelSetArgumentValue(zk_c, 1, sizeof(conv_state), &conv_state), "gdn_c arg1");
        ze_check(zeKernelSetArgumentValue(zk_c, 2, sizeof(conv_head), &conv_head), "gdn_c arg2");
        ze_check(zeKernelSetArgumentValue(zk_c, 3, sizeof(conv_head_dev), &conv_head_dev), "gdn_c arg3");
        ze_check(zeKernelSetArgumentValue(zk_c, 4, sizeof(qkv_dim), &qkv_dim), "gdn_c arg4");
        const uint32_t total_threads = static_cast<uint32_t>((qkv_dim + 31) / 32);
        const uint32_t c_wgs = (total_threads + EsimdGdnCommitConvHistoryKernel::kWg - 1)
                             / EsimdGdnCommitConvHistoryKernel::kWg;
        ze_check(zeKernelSetGroupSize(zk_c, EsimdGdnCommitConvHistoryKernel::kWg, 1, 1), "setGroupSize(gdn_c)");
        ze_group_count_t dc{c_wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk_c, &dc, nullptr, 0, nullptr), "append(gdn_c)");
    }
    return key;
}

template <bool SigmoidGate>
std::string append_gdn_2step_esimd_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, float* state, float* conv_state,
    bf16* out, int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, float eps, float scale, bool commit_history,
    const float* state_in) {
    using K = EsimdGdnDecode2StepBf16Kernel<SigmoidGate>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(K::kWg), sycl::range<1>(K::kWg)),
            K{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              0, nullptr, 0, 0, 0.0f, 0.0f, nullptr});
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            EsimdGdnCommitConvHistory2StepKernel{nullptr, nullptr, 0, nullptr, 0, 0});
    }
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(128.0f));
    const std::string key = SigmoidGate ? "esimd_gdn_decode_2step_bf16_sigmoid" : "esimd_gdn_decode_2step_bf16_silu";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 15).ze_kernel;
    const float* cs_const = conv_state;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(linear_all), &linear_all), "gdn2 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(conv_w), &conv_w), "gdn2 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(norm_w), &norm_w), "gdn2 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(a_log), &a_log), "gdn2 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(dt_bias), &dt_bias), "gdn2 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(state), &state), "gdn2 arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(cs_const), &cs_const), "gdn2 arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(out), &out), "gdn2 arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(conv_head), &conv_head), "gdn2 arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(conv_head_dev), &conv_head_dev), "gdn2 arg9");
    ze_check(zeKernelSetArgumentValue(zk, 10, sizeof(q_heads), &q_heads), "gdn2 arg10");
    ze_check(zeKernelSetArgumentValue(zk, 11, sizeof(v_heads), &v_heads), "gdn2 arg11");
    ze_check(zeKernelSetArgumentValue(zk, 12, sizeof(eps), &eps), "gdn2 arg12");
    ze_check(zeKernelSetArgumentValue(zk, 13, sizeof(eff_scale), &eff_scale), "gdn2 arg13");
    ze_check(zeKernelSetArgumentValue(zk, 14, sizeof(state_in), &state_in), "gdn2 arg14");
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(gdn2)");
    ze_group_count_t d{static_cast<uint32_t>(v_heads), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(gdn2)");

    if (commit_history) {
        ze_check(zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr), "barrier(gdn2_commit)");
        const int qkv_dim = (2 * q_heads + v_heads) * 128;
        const int v_dim = v_heads * 128;
        const int linear_stride = qkv_dim + v_dim + 2 * v_heads;
        ze_kernel_handle_t zk_c =
            ctx.kernel_registry().get_or_load<EsimdGdnCommitConvHistory2StepKernel>(
                ctx, "esimd_gdn_commit_conv_history_2step", 6).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk_c, 0, sizeof(linear_all), &linear_all), "gdn2_c arg0");
        ze_check(zeKernelSetArgumentValue(zk_c, 1, sizeof(conv_state), &conv_state), "gdn2_c arg1");
        ze_check(zeKernelSetArgumentValue(zk_c, 2, sizeof(conv_head), &conv_head), "gdn2_c arg2");
        ze_check(zeKernelSetArgumentValue(zk_c, 3, sizeof(conv_head_dev), &conv_head_dev), "gdn2_c arg3");
        ze_check(zeKernelSetArgumentValue(zk_c, 4, sizeof(qkv_dim), &qkv_dim), "gdn2_c arg4");
        ze_check(zeKernelSetArgumentValue(zk_c, 5, sizeof(linear_stride), &linear_stride), "gdn2_c arg5");
        const uint32_t total_threads = static_cast<uint32_t>((qkv_dim + 31) / 32);
        const uint32_t c_wgs = (total_threads + EsimdGdnCommitConvHistory2StepKernel::kWg - 1)
                             / EsimdGdnCommitConvHistory2StepKernel::kWg;
        ze_check(zeKernelSetGroupSize(zk_c, EsimdGdnCommitConvHistory2StepKernel::kWg, 1, 1), "setGroupSize(gdn2_c)");
        ze_group_count_t dc{c_wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk_c, &dc, nullptr, 0, nullptr), "append(gdn2_c)");
    }
    return key;
}

template <bool SigmoidGate, int Steps>
std::string append_gdn_kstep_esimd_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, float* state, float* conv_state,
    bf16* out, int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, float eps, float scale, bool commit_history,
    const float* state_in) {
    using K = EsimdGdnDecodeMultiStepBf16Kernel<SigmoidGate, Steps>;
    using KC = EsimdGdnCommitConvHistoryKStepKernel<Steps>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(K::kWg), sycl::range<1>(K::kWg)),
            K{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              0, nullptr, 0, 0, 0.0f, 0.0f, nullptr});
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(KC::kWg), sycl::range<1>(KC::kWg)),
            KC{nullptr, nullptr, 0, nullptr, 0, 0});
    }
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(128.0f));
    const std::string key = std::string("esimd_gdn_decode_") + std::to_string(Steps) +
                            (SigmoidGate ? "step_bf16_sigmoid" : "step_bf16_silu");
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 15).ze_kernel;
    const float* cs_const = conv_state;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(linear_all), &linear_all), "gdnk arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(conv_w), &conv_w), "gdnk arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(norm_w), &norm_w), "gdnk arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(a_log), &a_log), "gdnk arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(dt_bias), &dt_bias), "gdnk arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(state), &state), "gdnk arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(cs_const), &cs_const), "gdnk arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(out), &out), "gdnk arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(conv_head), &conv_head), "gdnk arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(conv_head_dev), &conv_head_dev), "gdnk arg9");
    ze_check(zeKernelSetArgumentValue(zk, 10, sizeof(q_heads), &q_heads), "gdnk arg10");
    ze_check(zeKernelSetArgumentValue(zk, 11, sizeof(v_heads), &v_heads), "gdnk arg11");
    ze_check(zeKernelSetArgumentValue(zk, 12, sizeof(eps), &eps), "gdnk arg12");
    ze_check(zeKernelSetArgumentValue(zk, 13, sizeof(eff_scale), &eff_scale), "gdnk arg13");
    ze_check(zeKernelSetArgumentValue(zk, 14, sizeof(state_in), &state_in), "gdnk arg14");
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(gdnk)");
    ze_group_count_t d{static_cast<uint32_t>(v_heads), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(gdnk)");

    if (commit_history) {
        ze_check(zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr), "barrier(gdnk_commit)");
        const int qkv_dim = (2 * q_heads + v_heads) * 128;
        const int v_dim = v_heads * 128;
        const int linear_stride = qkv_dim + v_dim + 2 * v_heads;
        const std::string ckey = std::string("esimd_gdn_commit_conv_history_") + std::to_string(Steps) + "step";
        ze_kernel_handle_t zk_c = ctx.kernel_registry().get_or_load<KC>(ctx, ckey, 6).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk_c, 0, sizeof(linear_all), &linear_all), "gdnk_c arg0");
        ze_check(zeKernelSetArgumentValue(zk_c, 1, sizeof(conv_state), &conv_state), "gdnk_c arg1");
        ze_check(zeKernelSetArgumentValue(zk_c, 2, sizeof(conv_head), &conv_head), "gdnk_c arg2");
        ze_check(zeKernelSetArgumentValue(zk_c, 3, sizeof(conv_head_dev), &conv_head_dev), "gdnk_c arg3");
        ze_check(zeKernelSetArgumentValue(zk_c, 4, sizeof(qkv_dim), &qkv_dim), "gdnk_c arg4");
        ze_check(zeKernelSetArgumentValue(zk_c, 5, sizeof(linear_stride), &linear_stride), "gdnk_c arg5");
        const uint32_t total_threads = static_cast<uint32_t>((qkv_dim + 31) / 32);
        const uint32_t c_wgs = (total_threads + KC::kWg - 1) / KC::kWg;
        ze_check(zeKernelSetGroupSize(zk_c, KC::kWg, 1, 1), "setGroupSize(gdnk_c)");
        ze_group_count_t dc{c_wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk_c, &dc, nullptr, 0, nullptr), "append(gdnk_c)");
    }
    return key;
}

} // namespace

// =========================================================================
// Public Eager APIs
// =========================================================================

void hc_inject_add_grouped_rms_norm_bf16(
    Context& ctx, bf16* H, const bf16* y, const float* inj, const float* norm_w,
    bf16* out_N, float eps, int rows, int groups, int group_dim, bool plus_one) {
    if (!H || !out_N || rows <= 0 || groups <= 0 || group_dim <= 0) {
        throw AurexException("hc_inject_add_grouped_rms_norm_bf16: invalid args");
    }
    const size_t total_groups = static_cast<size_t>(rows) * groups;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(total_groups * EsimdHcInjectGroupedRmsNormKernel::kWg),
                          sycl::range<1>(EsimdHcInjectGroupedRmsNormKernel::kWg)),
        EsimdHcInjectGroupedRmsNormKernel{
            H, y, inj, norm_w, out_N, eps, groups, group_dim, plus_one ? 1 : 0});
}

void hc_mix_reduce_bf16(
    Context& ctx, const bf16* N, const bf16* mix, bf16* out,
    int rows, int group_dim, int groups, bool apply_sigmoid_to_mix) {
    if (rows <= 0 || group_dim <= 0 || groups <= 0) return;
    if (!N || !mix || !out) {
        throw AurexException("hc_mix_reduce_bf16: null pointer");
    }
    const size_t chunks = static_cast<size_t>((group_dim + 31) / 32);
    const size_t wg = 16;
    const size_t grid_c = ((chunks + wg - 1) / wg) * wg;
    const sycl::nd_range<2> ndr(
        sycl::range<2>(static_cast<size_t>(rows), grid_c), sycl::range<2>(1, wg));
    if (apply_sigmoid_to_mix) {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdHcMixReduceKernel<true>{N, mix, out, rows, group_dim, groups});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdHcMixReduceKernel<false>{N, mix, out, rows, group_dim, groups});
    }
}

void hc_inject_add_bf16(
    Context& ctx, bf16* H, const bf16* y, const void* inj, DType inj_dtype,
    int rows, int group_dim, int groups) {
    if (rows <= 0 || group_dim <= 0 || groups <= 0) return;
    if (!H || !y || !inj || (inj_dtype != DType::F32 && inj_dtype != DType::BF16)) {
        throw AurexException("hc_inject_add_bf16: invalid args or inj_dtype");
    }
    const size_t total_groups = static_cast<size_t>(rows) * groups;
    const size_t chunks = static_cast<size_t>((group_dim + 31) / 32);
    const size_t wg = 16;
    const size_t grid_c = ((chunks + wg - 1) / wg) * wg;
    const sycl::nd_range<2> ndr(sycl::range<2>(total_groups, grid_c), sycl::range<2>(1, wg));
    if (inj_dtype == DType::BF16) {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdHcInjectAddKernel<true>{H, y, inj, rows, group_dim, groups});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdHcInjectAddKernel<false>{H, y, inj, rows, group_dim, groups});
    }
}

void hc_decode_down_inject_bf16(
    Context& ctx, const bf16* N, const bf16* w_down, const bf16* w_inject,
    bf16* act, float* inj, int lowrank, int group_dim, int groups, int rows) {
    const int k_dim = groups * group_dim;
    if (!N || !w_down || !act || (w_inject && !inj) ||
        lowrank <= 0 || group_dim <= 0 || groups <= 0 || rows < 1 || rows > 4) {
        throw AurexException("hc_decode_down_inject_bf16: invalid args");
    }
    const int total_rows = lowrank + (w_inject ? groups : 0);
    const bool fast_ok = ((k_dim & 127) == 0) &&
        ((reinterpret_cast<uintptr_t>(N) & 63u) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_down) & 63u) == 0) &&
        (!w_inject || ((reinterpret_cast<uintptr_t>(w_inject) & 63u) == 0));
    if (!fast_ok) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_rows)), sycl::range<1>(1)),
            EsimdHcDecodeDownInjectGenericKernel{
                N, w_down, w_inject, act, inj, lowrank, group_dim, groups, rows});
        return;
    }
    constexpr int kRowsPerWg = EsimdHcDecodeDownInjectKernel<1>::kRowsPerWg;
    constexpr int kWg = EsimdHcDecodeDownInjectKernel<1>::kWg;
    const size_t wgs = static_cast<size_t>((total_rows + kRowsPerWg - 1) / kRowsPerWg);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg));
    switch (rows) {
        case 1:
            ctx.sycl_queue().parallel_for(
                ndr, EsimdHcDecodeDownInjectKernel<1>{N, w_down, w_inject, act, inj, lowrank, group_dim, groups});
            return;
        case 2:
            ctx.sycl_queue().parallel_for(
                ndr, EsimdHcDecodeDownInjectKernel<2>{N, w_down, w_inject, act, inj, lowrank, group_dim, groups});
            return;
        case 3:
            ctx.sycl_queue().parallel_for(
                ndr, EsimdHcDecodeDownInjectKernel<3>{N, w_down, w_inject, act, inj, lowrank, group_dim, groups});
            return;
        default:
            ctx.sycl_queue().parallel_for(
                ndr, EsimdHcDecodeDownInjectKernel<4>{N, w_down, w_inject, act, inj, lowrank, group_dim, groups});
            return;
    }
}

sycl::event hc_decode_up_mix_bf16(
    Context& ctx, const bf16* act, const bf16* w_up, const bf16* N,
    bf16* x, int lowrank, int group_dim, int groups, int rows) {
    if (!act || !w_up || !N || !x || lowrank <= 0 || groups <= 0 ||
        group_dim <= 0 || rows < 1 || rows > 4) {
        throw AurexException("hc_decode_up_mix_bf16: invalid args");
    }
    const bool fast_aligned = (groups == 4) &&
        ((reinterpret_cast<uintptr_t>(act) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_up) & 63u) == 0);
    if (!fast_aligned || (lowrank != 320 && lowrank != 256)) {
        return ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(group_dim)), sycl::range<1>(1)),
            EsimdHcDecodeUpMixGenericKernel{act, w_up, N, x, lowrank, group_dim, groups, rows});
    }
    constexpr int kDimsPerWg = EsimdHcDecodeUpMixKernel<1, 256>::kDimsPerWg;
    constexpr int kWg = EsimdHcDecodeUpMixKernel<1, 256>::kWg;
    const size_t wgs = static_cast<size_t>((group_dim + kDimsPerWg - 1) / kDimsPerWg);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg));
    if (lowrank == 256) {
        switch (rows) {
            case 1: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixKernel<1, 256>{act, w_up, N, x, group_dim});
            case 2: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixKernel<2, 256>{act, w_up, N, x, group_dim});
            case 3: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixKernel<3, 256>{act, w_up, N, x, group_dim});
            default: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixKernel<4, 256>{act, w_up, N, x, group_dim});
        }
    }
    switch (rows) {
        case 1: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixKernel<1, 320>{act, w_up, N, x, group_dim});
        case 2: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixKernel<2, 320>{act, w_up, N, x, group_dim});
        case 3: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixKernel<3, 320>{act, w_up, N, x, group_dim});
        default: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixKernel<4, 320>{act, w_up, N, x, group_dim});
    }
}

void hc_decode_down_inject_w8a16_bf16(
    Context& ctx, const bf16* N, const int8_t* w_down_q, const void* s_down, DType scale_dtype,
    const bf16* w_inject, bf16* act, float* inj, int lowrank, int group_dim, int groups, int rows) {
    const int k_dim = groups * group_dim;
    if (!N || !w_down_q || !s_down || !act || (w_inject && !inj) ||
        (scale_dtype != DType::BF16 && scale_dtype != DType::F32) ||
        lowrank <= 0 || group_dim <= 0 || groups <= 0 || rows < 1 || rows > 4 ||
        (k_dim & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(N) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(w_down_q) & 63u) != 0) ||
        (w_inject && ((reinterpret_cast<uintptr_t>(w_inject) & 63u) != 0))) {
        throw AurexException("hc_decode_down_inject_w8a16_bf16: invalid args or alignment");
    }
    const int total_rows = lowrank + (w_inject ? groups : 0);
    constexpr int kRowsPerWg = EsimdHcDecodeDownInjectW8A16Kernel<1, true>::kRowsPerWg;
    constexpr int kWg = EsimdHcDecodeDownInjectW8A16Kernel<1, true>::kWg;
    const size_t wgs = static_cast<size_t>((total_rows + kRowsPerWg - 1) / kRowsPerWg);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg));
    if (scale_dtype == DType::BF16) {
        switch (rows) {
            case 1: ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeDownInjectW8A16Kernel<1, true>{N, w_down_q, s_down, w_inject, act, inj, lowrank, group_dim, groups}); return;
            case 2: ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeDownInjectW8A16Kernel<2, true>{N, w_down_q, s_down, w_inject, act, inj, lowrank, group_dim, groups}); return;
            case 3: ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeDownInjectW8A16Kernel<3, true>{N, w_down_q, s_down, w_inject, act, inj, lowrank, group_dim, groups}); return;
            default: ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeDownInjectW8A16Kernel<4, true>{N, w_down_q, s_down, w_inject, act, inj, lowrank, group_dim, groups}); return;
        }
    }
    switch (rows) {
        case 1: ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeDownInjectW8A16Kernel<1, false>{N, w_down_q, s_down, w_inject, act, inj, lowrank, group_dim, groups}); return;
        case 2: ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeDownInjectW8A16Kernel<2, false>{N, w_down_q, s_down, w_inject, act, inj, lowrank, group_dim, groups}); return;
        case 3: ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeDownInjectW8A16Kernel<3, false>{N, w_down_q, s_down, w_inject, act, inj, lowrank, group_dim, groups}); return;
        default: ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeDownInjectW8A16Kernel<4, false>{N, w_down_q, s_down, w_inject, act, inj, lowrank, group_dim, groups}); return;
    }
}

sycl::event hc_decode_up_mix_w8a16_bf16(
    Context& ctx, const bf16* act, const int8_t* w_up_q, const void* s_up, DType scale_dtype,
    const bf16* N, bf16* x, int lowrank, int group_dim, int groups, int rows) {
    if (!act || !w_up_q || !s_up || !N || !x ||
        (scale_dtype != DType::BF16 && scale_dtype != DType::F32) ||
        (lowrank != 256 && lowrank != 320) || groups != 4 ||
        group_dim <= 0 || rows < 1 || rows > 4 ||
        ((reinterpret_cast<uintptr_t>(act) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(w_up_q) & 63u) != 0)) {
        throw AurexException("hc_decode_up_mix_w8a16_bf16: invalid args or alignment");
    }
    constexpr int kDimsPerWg = EsimdHcDecodeUpMixW8A16Kernel<1, 256, true>::kDimsPerWg;
    constexpr int kWg = EsimdHcDecodeUpMixW8A16Kernel<1, 256, true>::kWg;
    const size_t wgs = static_cast<size_t>((group_dim + kDimsPerWg - 1) / kDimsPerWg);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg));
    if (lowrank == 256) {
        if (scale_dtype == DType::BF16) {
            switch (rows) {
                case 1: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixW8A16Kernel<1, 256, true>{act, w_up_q, s_up, N, x, group_dim});
                case 2: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixW8A16Kernel<2, 256, true>{act, w_up_q, s_up, N, x, group_dim});
                case 3: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixW8A16Kernel<3, 256, true>{act, w_up_q, s_up, N, x, group_dim});
                default: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixW8A16Kernel<4, 256, true>{act, w_up_q, s_up, N, x, group_dim});
            }
        }
        switch (rows) {
            case 1: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixW8A16Kernel<1, 256, false>{act, w_up_q, s_up, N, x, group_dim});
            case 2: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixW8A16Kernel<2, 256, false>{act, w_up_q, s_up, N, x, group_dim});
            case 3: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixW8A16Kernel<3, 256, false>{act, w_up_q, s_up, N, x, group_dim});
            default: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixW8A16Kernel<4, 256, false>{act, w_up_q, s_up, N, x, group_dim});
        }
    }
    if (scale_dtype == DType::BF16) {
        switch (rows) {
            case 1: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixW8A16Kernel<1, 320, true>{act, w_up_q, s_up, N, x, group_dim});
            case 2: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixW8A16Kernel<2, 320, true>{act, w_up_q, s_up, N, x, group_dim});
            case 3: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixW8A16Kernel<3, 320, true>{act, w_up_q, s_up, N, x, group_dim});
            default: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixW8A16Kernel<4, 320, true>{act, w_up_q, s_up, N, x, group_dim});
        }
    }
    switch (rows) {
        case 1: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixW8A16Kernel<1, 320, false>{act, w_up_q, s_up, N, x, group_dim});
        case 2: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixW8A16Kernel<2, 320, false>{act, w_up_q, s_up, N, x, group_dim});
        case 3: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixW8A16Kernel<3, 320, false>{act, w_up_q, s_up, N, x, group_dim});
        default: return ctx.sycl_queue().parallel_for(ndr, EsimdHcDecodeUpMixW8A16Kernel<4, 320, false>{act, w_up_q, s_up, N, x, group_dim});
    }
}

void ple_gate_value_bf16(
    Context& ctx, const bf16* K, const bf16* Q, const bf16* V, bf16* GV,
    int rows, int hc_count, int hidden_size) {
    if (rows <= 0 || hc_count <= 0 || hidden_size <= 0) return;
    if (!K || !Q || !V || !GV) {
        throw AurexException("ple_gate_value_bf16: null pointer");
    }
    constexpr int kWg = EsimdPleGateValueKernel::kWg;
    const size_t wgs = static_cast<size_t>(rows) * static_cast<size_t>(hc_count);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg)),
        EsimdPleGateValueKernel{K, Q, V, GV, rows, hc_count, hidden_size});
}

void ple_dilated_conv_silu_add_bf16(
    Context& ctx, const bf16* gv_normed, const bf16* gv, float* conv_state,
    int conv_head, const int* conv_head_dev, const bf16* conv_w,
    bf16* out, bf16* residual, int rows, int channels) {
    if (rows <= 0 || channels <= 0) return;
    if (!gv_normed || !gv || !conv_state || !conv_w || rows > 4) {
        throw AurexException("ple_dilated_conv_silu_add_bf16: invalid args");
    }
    constexpr int kWg = EsimdPleDilatedConvSiluAddKernel::kWg;
    const size_t threads = static_cast<size_t>((channels + 31) / 32);
    const size_t wgs = (threads + kWg - 1) / kWg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg)),
        EsimdPleDilatedConvSiluAddKernel{
            gv_normed, gv, conv_state, conv_head, conv_head_dev, conv_w, out, residual, rows, channels});
}

void quantize_bf16_to_nf4_64(
    Context& ctx, const bf16* src, uint8_t* packed_out, void* absmax_out,
    DType absmax_dtype, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return;
    if (!src || !packed_out || !absmax_out || (cols & 63) != 0 ||
        (absmax_dtype != DType::BF16 && absmax_dtype != DType::F32)) {
        throw AurexException("quantize_bf16_to_nf4_64: invalid args");
    }
    constexpr int kWg = EsimdQuantizeBf16ToNf464Kernel<true>::kWg;
    const size_t total_blks = static_cast<size_t>(rows) * static_cast<size_t>(cols >> 6);
    const size_t wgs = (total_blks + kWg - 1) / kWg;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg));
    if (absmax_dtype == DType::BF16) {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdQuantizeBf16ToNf464Kernel<true>{src, packed_out, absmax_out, rows, cols});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdQuantizeBf16ToNf464Kernel<false>{src, packed_out, absmax_out, rows, cols});
    }
}

void quantize_bf16_to_int4_sym_64(
    Context& ctx, const bf16* src, uint8_t* packed_out, void* scale_out,
    DType scale_dtype, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return;
    if (!src || !packed_out || !scale_out || (cols & 63) != 0 ||
        (scale_dtype != DType::BF16 && scale_dtype != DType::F32)) {
        throw AurexException("quantize_bf16_to_int4_sym_64: invalid args");
    }
    if (((reinterpret_cast<uintptr_t>(src) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(packed_out) & 31u) != 0)) {
        throw AurexException("quantize_bf16_to_int4_sym_64: src must be 64B-aligned and packed_out 32B-aligned");
    }
    constexpr int kWg = EsimdQuantizeBf16ToInt4Sym64Kernel<true>::kWg;
    const size_t total_blks = static_cast<size_t>(rows) * static_cast<size_t>(cols >> 6);
    const size_t wgs = (total_blks + kWg - 1) / kWg;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg));
    if (scale_dtype == DType::BF16) {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdQuantizeBf16ToInt4Sym64Kernel<true>{src, packed_out, scale_out, rows, cols});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdQuantizeBf16ToInt4Sym64Kernel<false>{src, packed_out, scale_out, rows, cols});
    }
}

sycl::event moe_nf4_nested256_gate_up_swiglu_bf16(
    Context& ctx, const MoeNf4NestedSlotDesc* slots, const int* selected,
    const int* token_ids, const float* nested_qmap, const bf16* x, bf16* h,
    int num_experts, int hidden, int intermediate, const sycl::event* dep_event) {
    if (num_experts <= 0) return {};
    if (!slots || !x || !h || hidden <= 0 || (hidden & 255) != 0 || intermediate <= 0) {
        throw AurexException("moe_nf4_nested256_gate_up_swiglu_bf16: invalid args");
    }
    const int total_rows = num_experts * intermediate;
    if (total_rows <= 1280) {
        constexpr int kRows = 8;
        constexpr int kKSplit = 2;
        constexpr int kWg = kRows * kKSplit;
        const size_t wgs = static_cast<size_t>((total_rows + kRows - 1) / kRows);
        return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
            if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg)),
                EsimdMoeNested256GateUpSwigluKernel<kRows, kKSplit>{
                    slots, selected, token_ids, nested_qmap, x, h, num_experts, hidden, intermediate});
        });
    } else {
        constexpr int kRows = 32;
        constexpr int kKSplit = 1;
        constexpr int kWg = kRows * kKSplit;
        const size_t wgs = static_cast<size_t>((total_rows + kRows - 1) / kRows);
        return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
            if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg)),
                EsimdMoeNested256GateUpSwigluKernel<kRows, kKSplit>{
                    slots, selected, token_ids, nested_qmap, x, h, num_experts, hidden, intermediate});
        });
    }
}

sycl::event moe_nf4_nested256_down_to_rank_f32(
    Context& ctx, const MoeNf4NestedSlotDesc* slots, const int* selected,
    const int* ranks, const int* token_ids, const float* nested_qmap,
    const bf16* h, float* down_acc, int num_experts, int top_k,
    int intermediate, int hidden, const sycl::event* dep_event) {
    if (num_experts <= 0) return {};
    if (!slots || !h || !down_acc || intermediate <= 0 || (intermediate & 127) != 0 ||
        hidden <= 0 || (hidden & 3) != 0 || top_k <= 0) {
        throw AurexException("moe_nf4_nested256_down_to_rank_f32: invalid args");
    }
    constexpr int kWg = EsimdMoeNested256DownToRankF32Kernel::kWg;
    const size_t total_quads = static_cast<size_t>(num_experts) * (hidden >> 2);
    const size_t wgs = (total_quads + kWg - 1) / kWg;
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg)),
            EsimdMoeNested256DownToRankF32Kernel{
                slots, selected, ranks, token_ids, nested_qmap, h, down_acc,
                num_experts, top_k, intermediate, hidden});
    });
}

sycl::event moe_nf4_nested256_gate_up_swiglu_routed_bf16(
    Context& ctx, const MoeNf4NestedSlotDesc* resident_slots,
    const int* layer_slot_map, const int* router_ids, const float* nested_qmap,
    const bf16* x, bf16* h, int num_tokens, int top_k, int hidden, int intermediate) {
    if (num_tokens <= 0 || top_k <= 0) return {};
    if (!resident_slots || !layer_slot_map || !router_ids || !x || !h ||
        hidden <= 0 || (hidden & 255) != 0 || intermediate <= 0 || (intermediate & 31) != 0) {
        throw AurexException("moe_nf4_nested256_gate_up_swiglu_routed_bf16: invalid args");
    }
    constexpr int kWg = EsimdMoeNested256GateUpSwigluRoutedKernel<detail::RoutedMoeMode::Slot>::kWg;
    const size_t total_rows = static_cast<size_t>(num_tokens) * top_k * intermediate;
    const size_t wgs = (total_rows + kWg - 1) / kWg;
    return ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg)),
        EsimdMoeNested256GateUpSwigluRoutedKernel<detail::RoutedMoeMode::Slot>{
            resident_slots, layer_slot_map, router_ids, nested_qmap, x, h,
            num_tokens, top_k, hidden, intermediate});
}

sycl::event moe_nf4_nested256_down_to_rank_routed_f32(
    Context& ctx, const MoeNf4NestedSlotDesc* resident_slots,
    const int* layer_slot_map, const int* router_ids, const float* nested_qmap,
    const bf16* h, float* down_acc, int num_tokens, int top_k,
    int intermediate, int hidden) {
    if (num_tokens <= 0 || top_k <= 0) return {};
    if (!resident_slots || !layer_slot_map || !router_ids || !h || !down_acc ||
        intermediate <= 0 || (intermediate & 127) != 0 || hidden <= 0 || (hidden & 127) != 0) {
        throw AurexException("moe_nf4_nested256_down_to_rank_routed_f32: invalid args");
    }
    constexpr int kWg = EsimdMoeNested256DownToRankRoutedF32Kernel<detail::RoutedMoeMode::Slot>::kWg;
    const size_t total_quads = static_cast<size_t>(num_tokens) * top_k * (hidden >> 2);
    const size_t wgs = (total_quads + kWg - 1) / kWg;
    return ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg)),
        EsimdMoeNested256DownToRankRoutedF32Kernel<detail::RoutedMoeMode::Slot>{
            resident_slots, layer_slot_map, router_ids, nested_qmap, h, down_acc,
            num_tokens, top_k, intermediate, hidden});
}

void sdpa_decode_qsa_d256_bf16(
    Context& ctx, const bf16* Q, const void* K, const void* V, DType kv_dtype,
    const float* k_scale, const float* v_scale, const bf16* gate_z, bf16* O,
    float* partials, int rows, int num_heads, int num_kv_heads, int kv_stride,
    int effective_len, int num_active_blocks, const int* active_blocks,
    int active_blocks_stride, const int* active_indices, int row_start_pos,
    float scale) {
    if (rows <= 0) return;
    if (!Q || !K || !V || !O || num_heads <= 0 || num_kv_heads <= 0 ||
        (num_heads % num_kv_heads) != 0 || kv_stride <= 0 ||
        (kv_dtype != DType::BF16 && kv_dtype != DType::I8)) {
        throw AurexException("sdpa_decode_qsa_d256_bf16: invalid args");
    }
    const bool is_i8 = (kv_dtype == DType::I8);
    if (is_i8 && (!k_scale || !v_scale)) {
        throw AurexException("sdpa_decode_qsa_d256_bf16: I8 KV requires k_scale and v_scale");
    }
    const int heads_per_kv = num_heads / num_kv_heads;
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(256.0f));
    const int max_eff = (row_start_pos >= 0 && active_blocks)
        ? (std::min((row_start_pos + rows) >> 2, num_active_blocks) * 4 + 3)
        : effective_len;
    const int total_blks = std::max(1, (max_eff + 3) >> 2);
    int split = 64;
    if (total_blks <= 32) split = std::max(1, total_blks);
    else if (num_kv_heads <= 4 && total_blks >= 64) split = 64;
    else split = 32;

    float* p_buf = partials;
    if (!p_buf) {
        const size_t need_bytes = static_cast<size_t>(rows) * num_heads * split * kQsaSdpaPartStride * sizeof(float);
        p_buf = static_cast<float*>(ctx.scratch_buffer(need_bytes));
    }

    auto launch_p1 = [&](auto i8_tag, auto hpk_tag) {
        constexpr bool I8 = decltype(i8_tag)::value;
        constexpr int HPK = decltype(hpk_tag)::value;
        const size_t wgs = static_cast<size_t>(rows) * num_kv_heads * split;
        if constexpr (I8) {
            using K1 = EsimdSdpaQsa256Phase1I8Kernel<HPK>;
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs * K1::kWg), sycl::range<1>(K1::kWg)),
                K1{Q, K, V, k_scale, v_scale, p_buf, active_blocks, active_indices, nullptr,
                   rows, num_heads, num_kv_heads, kv_stride, split,
                   effective_len, num_active_blocks, active_blocks_stride, row_start_pos, eff_scale});
        } else {
            using K1 = EsimdSdpaQsa256Phase1Bf16Kernel<HPK>;
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs * K1::kWg), sycl::range<1>(K1::kWg)),
                K1{Q, K, V, p_buf, active_blocks, active_indices, nullptr,
                   rows, num_heads, num_kv_heads, kv_stride, split,
                   effective_len, num_active_blocks, active_blocks_stride, row_start_pos, eff_scale});
        }
    };
    auto dispatch_hpk = [&](auto i8_tag) {
        switch (heads_per_kv) {
            case 8:  launch_p1(i8_tag, std::integral_constant<int, 8>{}); break;
            case 12: launch_p1(i8_tag, std::integral_constant<int, 12>{}); break;
            case 4:  launch_p1(i8_tag, std::integral_constant<int, 4>{}); break;
            case 2:  launch_p1(i8_tag, std::integral_constant<int, 2>{}); break;
            case 1:  launch_p1(i8_tag, std::integral_constant<int, 1>{}); break;
            case 16: launch_p1(i8_tag, std::integral_constant<int, 16>{}); break;
            default: throw AurexException("sdpa_decode_qsa_d256_bf16: unsupported heads_per_kv");
        }
    };
    if (is_i8) dispatch_hpk(std::true_type{});
    else       dispatch_hpk(std::false_type{});

    const size_t merge_wgs = static_cast<size_t>(rows) * num_heads;
    if (gate_z != nullptr) {
        using K2 = EsimdSdpaQsa256MergeGateKernel;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(merge_wgs * K2::kWg), sycl::range<1>(K2::kWg)),
            K2{p_buf, gate_z, O, rows, num_heads, split});
    } else {
        using K2 = EsimdSdpaQsa256MergeNoGateKernel;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(merge_wgs * K2::kWg), sycl::range<1>(K2::kWg)),
            K2{p_buf, O, rows, num_heads, split});
    }
}

void gdn_decode_esimd_bf16(
    Context& ctx, const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, float* state, float* conv_state,
    bf16* out, int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, float eps, float scale,
    bool sigmoid_gate, bool commit_history, const float* state_in) {
    if (!linear_all || !conv_w || !norm_w || !a_log || !dt_bias ||
        !state || !conv_state || !out || q_heads <= 0 || v_heads <= 0 ||
        (v_heads % q_heads) != 0) {
        throw AurexException("gdn_decode_esimd_bf16: invalid args");
    }
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(128.0f));
    constexpr int kWg = EsimdGdnDecodeBf16Kernel<true>::kWg;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(v_heads) * kWg), sycl::range<1>(kWg));
    if (sigmoid_gate) {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdGdnDecodeBf16Kernel<true>{
                linear_all, conv_w, norm_w, a_log, dt_bias, state, conv_state, out,
                conv_head, conv_head_dev, q_heads, v_heads, eps, eff_scale, state_in});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdGdnDecodeBf16Kernel<false>{
                linear_all, conv_w, norm_w, a_log, dt_bias, state, conv_state, out,
                conv_head, conv_head_dev, q_heads, v_heads, eps, eff_scale, state_in});
    }
    if (commit_history) {
        const int qkv_dim = (2 * q_heads + v_heads) * 128;
        const size_t total_threads = static_cast<size_t>((qkv_dim + 31) / 32);
        const size_t c_wgs = (total_threads + EsimdGdnCommitConvHistoryKernel::kWg - 1)
                           / EsimdGdnCommitConvHistoryKernel::kWg;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(c_wgs * EsimdGdnCommitConvHistoryKernel::kWg),
                              sycl::range<1>(EsimdGdnCommitConvHistoryKernel::kWg)),
            EsimdGdnCommitConvHistoryKernel{linear_all, conv_state, conv_head, conv_head_dev, qkv_dim});
    }
}

void gdn_decode_2step_esimd_bf16(
    Context& ctx, const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, float* state, float* conv_state,
    bf16* out, int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, float eps, float scale,
    bool sigmoid_gate, bool commit_history, const float* state_in) {
    if (!linear_all || !conv_w || !norm_w || !a_log || !dt_bias ||
        !state || !conv_state || !out || q_heads <= 0 || v_heads <= 0 ||
        (v_heads % q_heads) != 0) {
        throw AurexException("gdn_decode_2step_esimd_bf16: invalid args");
    }
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(128.0f));
    constexpr int kWg = EsimdGdnDecode2StepBf16Kernel<true>::kWg;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(v_heads) * kWg), sycl::range<1>(kWg));
    if (sigmoid_gate) {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdGdnDecode2StepBf16Kernel<true>{
                linear_all, conv_w, norm_w, a_log, dt_bias, state, conv_state, out,
                conv_head, conv_head_dev, q_heads, v_heads, eps, eff_scale, state_in});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdGdnDecode2StepBf16Kernel<false>{
                linear_all, conv_w, norm_w, a_log, dt_bias, state, conv_state, out,
                conv_head, conv_head_dev, q_heads, v_heads, eps, eff_scale, state_in});
    }
    if (commit_history) {
        const int qkv_dim = (2 * q_heads + v_heads) * 128;
        const int v_dim = v_heads * 128;
        const int linear_stride = qkv_dim + v_dim + 2 * v_heads;
        const size_t total_threads = static_cast<size_t>((qkv_dim + 31) / 32);
        const size_t c_wgs = (total_threads + EsimdGdnCommitConvHistory2StepKernel::kWg - 1)
                           / EsimdGdnCommitConvHistory2StepKernel::kWg;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(c_wgs * EsimdGdnCommitConvHistory2StepKernel::kWg),
                              sycl::range<1>(EsimdGdnCommitConvHistory2StepKernel::kWg)),
            EsimdGdnCommitConvHistory2StepKernel{
                linear_all, conv_state, conv_head, conv_head_dev, qkv_dim, linear_stride});
    }
}

template <int Steps>
static void gdn_decode_kstep_esimd_bf16_impl(
    Context& ctx, const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, float* state, float* conv_state,
    bf16* out, int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, float eps, float scale,
    bool sigmoid_gate, bool commit_history, const float* state_in) {
    if (!linear_all || !conv_w || !norm_w || !a_log || !dt_bias ||
        !state || !conv_state || !out || q_heads <= 0 || v_heads <= 0 ||
        (v_heads % q_heads) != 0) {
        throw AurexException("gdn_decode_kstep_esimd_bf16: invalid args");
    }
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(128.0f));
    constexpr int kWg = EsimdGdnDecodeMultiStepBf16Kernel<true, Steps>::kWg;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(v_heads) * kWg), sycl::range<1>(kWg));
    if (sigmoid_gate) {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdGdnDecodeMultiStepBf16Kernel<true, Steps>{
                linear_all, conv_w, norm_w, a_log, dt_bias, state, conv_state, out,
                conv_head, conv_head_dev, q_heads, v_heads, eps, eff_scale, state_in});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdGdnDecodeMultiStepBf16Kernel<false, Steps>{
                linear_all, conv_w, norm_w, a_log, dt_bias, state, conv_state, out,
                conv_head, conv_head_dev, q_heads, v_heads, eps, eff_scale, state_in});
    }
    if (commit_history) {
        using KC = EsimdGdnCommitConvHistoryKStepKernel<Steps>;
        const int qkv_dim = (2 * q_heads + v_heads) * 128;
        const int v_dim = v_heads * 128;
        const int linear_stride = qkv_dim + v_dim + 2 * v_heads;
        const size_t total_threads = static_cast<size_t>((qkv_dim + 31) / 32);
        const size_t c_wgs = (total_threads + KC::kWg - 1) / KC::kWg;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(c_wgs * KC::kWg), sycl::range<1>(KC::kWg)),
            KC{linear_all, conv_state, conv_head, conv_head_dev, qkv_dim, linear_stride});
    }
}

void gdn_decode_3step_esimd_bf16(
    Context& ctx, const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, float* state, float* conv_state,
    bf16* out, int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, float eps, float scale,
    bool sigmoid_gate, bool commit_history, const float* state_in) {
    gdn_decode_kstep_esimd_bf16_impl<3>(
        ctx, linear_all, conv_w, norm_w, a_log, dt_bias, state, conv_state, out,
        conv_head, conv_head_dev, q_heads, v_heads, eps, scale, sigmoid_gate, commit_history, state_in);
}

void gdn_decode_4step_esimd_bf16(
    Context& ctx, const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, float* state, float* conv_state,
    bf16* out, int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, float eps, float scale,
    bool sigmoid_gate, bool commit_history, const float* state_in) {
    gdn_decode_kstep_esimd_bf16_impl<4>(
        ctx, linear_all, conv_w, norm_w, a_log, dt_bias, state, conv_state, out,
        conv_head, conv_head_dev, q_heads, v_heads, eps, scale, sigmoid_gate, commit_history, state_in);
}

void gdn_decode_rows_esimd_bf16(
    Context& ctx, const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, const GdnDecodeRowState* row_states,
    bf16* out, int rows, int q_heads, int v_heads, float eps, float scale,
    bool sigmoid_gate, bool commit_history) {
    if (!linear_all || !conv_w || !norm_w || !a_log || !dt_bias ||
        !row_states || !out || rows < 1 || rows > 4 ||
        q_heads <= 0 || v_heads <= 0 || (v_heads % q_heads) != 0) {
        throw AurexException("gdn_decode_rows_esimd_bf16: invalid args");
    }
    if (rows == 1) {
        gdn_decode_esimd_bf16(
            ctx, linear_all, conv_w, norm_w, a_log, dt_bias,
            row_states[0].state, row_states[0].conv_state, out,
            row_states[0].conv_head, nullptr, q_heads, v_heads,
            eps, scale, sigmoid_gate, commit_history);
        return;
    }
    GdnRowTable4 tbl{};
    for (int r = 0; r < rows; ++r) {
        if (!row_states[r].state || !row_states[r].conv_state) {
            throw AurexException("gdn_decode_rows_esimd_bf16: null row state");
        }
        tbl.state[r] = row_states[r].state;
        tbl.conv_state[r] = row_states[r].conv_state;
        tbl.conv_head[r] = row_states[r].conv_head;
    }
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(128.0f));
    constexpr int kWg = EsimdGdnDecodeRowsBf16Kernel<true>::kWg;
    auto ndr = sycl::nd_range<1>(
        sycl::range<1>(static_cast<size_t>(rows) * v_heads * kWg),
        sycl::range<1>(kWg));
    if (sigmoid_gate) {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdGdnDecodeRowsBf16Kernel<true>{
                     linear_all, conv_w, norm_w, a_log, dt_bias, tbl, out,
                     q_heads, v_heads, eps, eff_scale});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, EsimdGdnDecodeRowsBf16Kernel<false>{
                     linear_all, conv_w, norm_w, a_log, dt_bias, tbl, out,
                     q_heads, v_heads, eps, eff_scale});
    }
    if (commit_history) {
        const int qkv_dim = (2 * q_heads + v_heads) * 128;
        const int v_dim = v_heads * 128;
        const int linear_stride = qkv_dim + v_dim + 2 * v_heads;
        const size_t chunks = static_cast<size_t>((qkv_dim + 31) / 32);
        const size_t wg = EsimdGdnCommitConvHistoryRowsKernel::kWg;
        const size_t grid_x = ((chunks + wg - 1) / wg) * wg;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(rows), grid_x),
                              sycl::range<2>(1, wg)),
            EsimdGdnCommitConvHistoryRowsKernel{linear_all, tbl, rows, qkv_dim, linear_stride});
    }
}

void moe_front_fused_bf16(
    Context& ctx, const bf16* router_w, const bf16* shared_gate_w, const bf16* x,
    bf16* router_scores, bf16* shared_gate, bf16* optional_x_host,
    int hidden, int experts, int rows) {
    if (!router_w || !shared_gate_w || !x || !router_scores || !shared_gate ||
        hidden <= 0 || (hidden & 63) != 0 || experts <= 0 || rows < 1 || rows > 4) {
        throw AurexException("moe_front_fused_bf16: invalid args");
    }
    auto launch_front = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        if (experts <= 256 && (hidden >> 6) >= 8) {
            using K = EsimdMoeFrontFusedKernel<R, 2, 8>;
            const size_t wgs = static_cast<size_t>((experts + 1 + K::kRowsPerWg - 1) / K::kRowsPerWg);
            auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * K::kWg), sycl::range<1>(K::kWg));
            ctx.sycl_queue().parallel_for(
                ndr, K{router_w, shared_gate_w, x, router_scores, shared_gate, optional_x_host, hidden, experts});
        } else {
            using K = EsimdMoeFrontFusedKernel<R, 4, 4>;
            const size_t wgs = static_cast<size_t>((experts + 1 + K::kRowsPerWg - 1) / K::kRowsPerWg);
            auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * K::kWg), sycl::range<1>(K::kWg));
            ctx.sycl_queue().parallel_for(
                ndr, K{router_w, shared_gate_w, x, router_scores, shared_gate, optional_x_host, hidden, experts});
        }
    };
    switch (rows) {
        case 1: launch_front(std::integral_constant<int, 1>{}); return;
        case 2: launch_front(std::integral_constant<int, 2>{}); return;
        case 3: launch_front(std::integral_constant<int, 3>{}); return;
        default: launch_front(std::integral_constant<int, 4>{}); return;
    }
}

sycl::event router_softmax_topk512_bf16(
    Context& ctx, const bf16* router_scores, int* expert_ids, float* expert_weights,
    int tokens, int top_k, bool norm_topk_prob) {
    if (!router_scores || !expert_ids || !expert_weights || tokens <= 0 || top_k < 1 || top_k > 16) {
        throw AurexException("router_softmax_topk512_bf16: invalid args");
    }
    constexpr int kWg = EsimdRouterSoftmaxTopK512Kernel::kWg;
    return ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(tokens) * kWg), sycl::range<1>(kWg)),
        EsimdRouterSoftmaxTopK512Kernel{router_scores, expert_ids, expert_weights, top_k, norm_topk_prob ? 1 : 0});
}

sycl::event router_softmax_topk256_bf16(
    Context& ctx, const bf16* router_scores, int* expert_ids, float* expert_weights,
    int tokens, int top_k, bool norm_topk_prob) {
    if (!router_scores || !expert_ids || !expert_weights || tokens <= 0 || top_k < 1 || top_k > 16) {
        throw AurexException("router_softmax_topk256_bf16: invalid args");
    }
    constexpr int kWg = EsimdRouterSoftmaxTopK256Kernel::kWg;
    return ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(tokens) * kWg), sycl::range<1>(kWg)),
        EsimdRouterSoftmaxTopK256Kernel{router_scores, expert_ids, expert_weights, top_k, norm_topk_prob ? 1 : 0, nullptr});
}

sycl::event moe_ordered_accumulate_bf16(
    Context& ctx, const float* down_acc, const float* cpu_values, const int* rank_to_row,
    const float* weights, const bf16* shared_out, const bf16* shared_gate,
    bf16* y, int top_k, int hidden, const sycl::event* dep_event) {
    if (!down_acc || !weights || !y || top_k < 1 || top_k > 16 || hidden <= 0 || (hidden & 15) != 0) {
        throw AurexException("moe_ordered_accumulate_bf16: invalid args");
    }
    constexpr int kWg = EsimdMoeOrderedAccumulateKernel::kWg;
    const size_t total_threads = static_cast<size_t>(hidden / 16);
    const size_t wgs = (total_threads + kWg - 1) / kWg;
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg)),
            EsimdMoeOrderedAccumulateKernel{
                down_acc, cpu_values, rank_to_row, weights, shared_out, shared_gate, y, top_k, hidden});
    });
}

sycl::event moe_ordered_accumulate_rows_bf16(
    Context& ctx, const float* down_acc, const float* weights, bf16* y,
    int tokens, int top_k, int hidden,
    const bf16* shared_out, const bf16* shared_gate,
    const MoeCpuHostRowsDesc* host_rows,
    const float* cpu_values_t0, const int* rank_to_row_t0,
    const sycl::event* dep_event) {
    if (tokens <= 0 || hidden <= 0) return {};
    if (!down_acc || !y || top_k < 1 || top_k > 16) {
        throw AurexException("moe_ordered_accumulate_rows_bf16: invalid args");
    }
    if (host_rows != nullptr) {
        if (tokens > 4) {
            throw AurexException("moe_ordered_accumulate_rows_bf16: host_rows supports 1..4 tokens");
        }
        MoeCpuHostRowsPack4 pack{};
        for (int t = 0; t < tokens; ++t) {
            pack.entries[t] = host_rows[t];
            if (!pack.entries[t].has_host_weights && !weights) {
                throw AurexException("moe_ordered_accumulate_rows_bf16: missing weights");
            }
        }
        const size_t chunks = static_cast<size_t>((hidden + 15) / 16);
        const size_t wg = 16;
        const size_t grid_c = ((chunks + wg - 1) / wg) * wg;
        return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
            if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(tokens), grid_c), sycl::range<2>(1, wg)),
                EsimdMoeOrderedAccumulateRowsKernel<true>{
                    down_acc, weights, y, shared_out, shared_gate, nullptr, nullptr, pack,
                    tokens, top_k, hidden});
        });
    }
    if (!weights) {
        throw AurexException("moe_ordered_accumulate_rows_bf16: missing weights");
    }
    if (tokens == 1 && (hidden & 15) == 0 &&
        ((reinterpret_cast<uintptr_t>(y) & 3u) == 0) &&
        (!shared_out || ((reinterpret_cast<uintptr_t>(shared_out) & 3u) == 0))) {
        return moe_ordered_accumulate_bf16(
            ctx, down_acc, cpu_values_t0, rank_to_row_t0, weights,
            shared_out, shared_gate, y, top_k, hidden, dep_event);
    }
    MoeCpuHostRowsPack4 empty_pack{};
    const size_t chunks = static_cast<size_t>((hidden + 15) / 16);
    const size_t wg = 16;
    const size_t grid_c = ((chunks + wg - 1) / wg) * wg;
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(tokens), grid_c), sycl::range<2>(1, wg)),
            EsimdMoeOrderedAccumulateRowsKernel<false>{
                down_acc, weights, y, shared_out, shared_gate, cpu_values_t0, rank_to_row_t0, empty_pack,
                tokens, top_k, hidden});
    });
}

sycl::event moe_merge_compact_down_q36_f32(
    Context& ctx, const float* down, const int* tokens, const int* inverse,
    const float* weights, int64_t* sum_q36, int* invalid,
    int first, int acts, int top_k, int hidden, const sycl::event* dep_event) {
    if (acts <= 0) return {};
    if (!down || !tokens || !inverse || !weights || !sum_q36 || !invalid ||
        first < 0 || hidden <= 0 || top_k < 1 || top_k > 16) {
        throw AurexException("moe_merge_compact_down_q36_f32: invalid args");
    }
    const size_t chunks = static_cast<size_t>((hidden + 7) / 8);
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(acts), chunks), sycl::range<2>(1, 1)),
            EsimdMoeMergeCompactDownQ36Kernel{
                down, tokens, inverse, weights, sum_q36, invalid, first, acts, top_k, hidden});
    });
}

// =========================================================================
// Native Level Zero Command List Recording Interfaces
// =========================================================================
namespace detail {

std::string append_hc_inject_add_grouped_rms_norm_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    bf16* H, const bf16* y, const float* inj, const float* norm_w,
    bf16* out_N, float eps, int rows, int groups, int group_dim, bool plus_one) {
    using K = EsimdHcInjectGroupedRmsNormKernel;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(K::kWg), sycl::range<1>(K::kWg)),
            K{nullptr, nullptr, nullptr, nullptr, nullptr, 0.0f, 0, 0, 0});
    }
    const std::string key = "esimd_hc_inject_grouped_rmsnorm";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 9).ze_kernel;
    const int p1 = plus_one ? 1 : 0;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(H), &H), "hc_norm arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(y), &y), "hc_norm arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(inj), &inj), "hc_norm arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(norm_w), &norm_w), "hc_norm arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(out_N), &out_N), "hc_norm arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(eps), &eps), "hc_norm arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(groups), &groups), "hc_norm arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(group_dim), &group_dim), "hc_norm arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(p1), &p1), "hc_norm arg8");
    const uint32_t wgs = static_cast<uint32_t>(rows * groups);
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(hc_norm)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(hc_norm)");
    return key;
}

std::string append_hc_decode_down_inject_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* N, const bf16* w_down, const bf16* w_inject,
    bf16* act, float* inj, int lowrank, int group_dim, int groups, int rows) {
    switch (rows) {
        case 1: return append_hc_down_impl<1>(ctx, cmd_list, N, w_down, w_inject, act, inj, lowrank, group_dim, groups);
        case 2: return append_hc_down_impl<2>(ctx, cmd_list, N, w_down, w_inject, act, inj, lowrank, group_dim, groups);
        case 3: return append_hc_down_impl<3>(ctx, cmd_list, N, w_down, w_inject, act, inj, lowrank, group_dim, groups);
        case 4: return append_hc_down_impl<4>(ctx, cmd_list, N, w_down, w_inject, act, inj, lowrank, group_dim, groups);
        default: throw AurexException("append_hc_decode_down_inject_bf16_l0: rows must be 1..4");
    }
}

std::string append_hc_decode_up_mix_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* act, const bf16* w_up, const bf16* N,
    bf16* x, int lowrank, int group_dim, int groups, int rows) {
    if ((lowrank != 320 && lowrank != 256) || groups != 4) {
        throw AurexException("append_hc_decode_up_mix_bf16_l0: requires lowrank in {256, 320}, groups==4");
    }
    if (lowrank == 256) {
        switch (rows) {
            case 1: return append_hc_up_impl<1, 256>(ctx, cmd_list, act, w_up, N, x, group_dim);
            case 2: return append_hc_up_impl<2, 256>(ctx, cmd_list, act, w_up, N, x, group_dim);
            case 3: return append_hc_up_impl<3, 256>(ctx, cmd_list, act, w_up, N, x, group_dim);
            case 4: return append_hc_up_impl<4, 256>(ctx, cmd_list, act, w_up, N, x, group_dim);
            default: throw AurexException("append_hc_decode_up_mix_bf16_l0: rows must be 1..4");
        }
    }
    switch (rows) {
        case 1: return append_hc_up_impl<1, 320>(ctx, cmd_list, act, w_up, N, x, group_dim);
        case 2: return append_hc_up_impl<2, 320>(ctx, cmd_list, act, w_up, N, x, group_dim);
        case 3: return append_hc_up_impl<3, 320>(ctx, cmd_list, act, w_up, N, x, group_dim);
        case 4: return append_hc_up_impl<4, 320>(ctx, cmd_list, act, w_up, N, x, group_dim);
        default: throw AurexException("append_hc_decode_up_mix_bf16_l0: rows must be 1..4");
    }
}

std::string append_hc_inject_add_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    bf16* H, const bf16* y, const void* inj, DType inj_dtype,
    int rows, int group_dim, int groups) {
    if (!H || !y || !inj || (inj_dtype != DType::F32 && inj_dtype != DType::BF16) ||
        rows <= 0 || group_dim <= 0 || groups <= 0) {
        throw AurexException("append_hc_inject_add_bf16_l0: invalid args");
    }
    const int chunks_per_group = (group_dim + 31) >> 5;
    const uint32_t total_threads = static_cast<uint32_t>(rows * groups * chunks_per_group);
    if (inj_dtype == DType::BF16) {
        using K = EsimdHcInjectAdd1DKernel<true>;
        if (false) ctx.sycl_queue().parallel_for(sycl::nd_range<1>(K::kWg, K::kWg), K{nullptr, nullptr, nullptr, 0, 0, 0});
        const std::string key = "esimd_hc_inject_add_1d_bf16";
        ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 6).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(H), &H), "hc_inj a0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(y), &y), "hc_inj a1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(inj), &inj), "hc_inj a2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(rows), &rows), "hc_inj a3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(group_dim), &group_dim), "hc_inj a4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(groups), &groups), "hc_inj a5");
        const uint32_t wgs = (total_threads + K::kWg - 1) / K::kWg;
        ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(hc_inj)");
        ze_group_count_t d{wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(hc_inj)");
        return key;
    }
    using K = EsimdHcInjectAdd1DKernel<false>;
    if (false) ctx.sycl_queue().parallel_for(sycl::nd_range<1>(K::kWg, K::kWg), K{nullptr, nullptr, nullptr, 0, 0, 0});
    const std::string key = "esimd_hc_inject_add_1d_f32";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 6).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(H), &H), "hc_inj a0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(y), &y), "hc_inj a1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(inj), &inj), "hc_inj a2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(rows), &rows), "hc_inj a3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(group_dim), &group_dim), "hc_inj a4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(groups), &groups), "hc_inj a5");
    const uint32_t wgs = (total_threads + K::kWg - 1) / K::kWg;
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(hc_inj)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(hc_inj)");
    return key;
}

std::string append_hc_decode_down_inject_w8a16_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* N, const int8_t* w_down_q, const void* s_down, DType scale_dtype,
    const bf16* w_inject, bf16* act, float* inj,
    int lowrank, int group_dim, int groups, int rows) {
    if (scale_dtype == DType::BF16) {
        switch (rows) {
            case 1: return append_hc_down_w8a16_impl<1, true>(ctx, cmd_list, N, w_down_q, s_down, w_inject, act, inj, lowrank, group_dim, groups);
            case 2: return append_hc_down_w8a16_impl<2, true>(ctx, cmd_list, N, w_down_q, s_down, w_inject, act, inj, lowrank, group_dim, groups);
            case 3: return append_hc_down_w8a16_impl<3, true>(ctx, cmd_list, N, w_down_q, s_down, w_inject, act, inj, lowrank, group_dim, groups);
            case 4: return append_hc_down_w8a16_impl<4, true>(ctx, cmd_list, N, w_down_q, s_down, w_inject, act, inj, lowrank, group_dim, groups);
            default: throw AurexException("append_hc_decode_down_inject_w8a16_bf16_l0: rows must be 1..4");
        }
    }
    if (scale_dtype == DType::F32) {
        switch (rows) {
            case 1: return append_hc_down_w8a16_impl<1, false>(ctx, cmd_list, N, w_down_q, s_down, w_inject, act, inj, lowrank, group_dim, groups);
            case 2: return append_hc_down_w8a16_impl<2, false>(ctx, cmd_list, N, w_down_q, s_down, w_inject, act, inj, lowrank, group_dim, groups);
            case 3: return append_hc_down_w8a16_impl<3, false>(ctx, cmd_list, N, w_down_q, s_down, w_inject, act, inj, lowrank, group_dim, groups);
            case 4: return append_hc_down_w8a16_impl<4, false>(ctx, cmd_list, N, w_down_q, s_down, w_inject, act, inj, lowrank, group_dim, groups);
            default: throw AurexException("append_hc_decode_down_inject_w8a16_bf16_l0: rows must be 1..4");
        }
    }
    throw AurexException("append_hc_decode_down_inject_w8a16_bf16_l0: scale_dtype must be BF16 or F32");
}

std::string append_hc_decode_up_mix_w8a16_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* act, const int8_t* w_up_q, const void* s_up, DType scale_dtype,
    const bf16* N, bf16* x, int lowrank, int group_dim, int groups, int rows) {
    if ((lowrank != 256 && lowrank != 320) || groups != 4) {
        throw AurexException("append_hc_decode_up_mix_w8a16_bf16_l0: requires lowrank in {256, 320}, groups==4");
    }
    if (lowrank == 256) {
        if (scale_dtype == DType::BF16) {
            switch (rows) {
                case 1: return append_hc_up_w8a16_impl<1, 256, true>(ctx, cmd_list, act, w_up_q, s_up, N, x, group_dim);
                case 2: return append_hc_up_w8a16_impl<2, 256, true>(ctx, cmd_list, act, w_up_q, s_up, N, x, group_dim);
                case 3: return append_hc_up_w8a16_impl<3, 256, true>(ctx, cmd_list, act, w_up_q, s_up, N, x, group_dim);
                case 4: return append_hc_up_w8a16_impl<4, 256, true>(ctx, cmd_list, act, w_up_q, s_up, N, x, group_dim);
                default: throw AurexException("append_hc_decode_up_mix_w8a16_bf16_l0: rows must be 1..4");
            }
        }
        if (scale_dtype == DType::F32) {
            switch (rows) {
                case 1: return append_hc_up_w8a16_impl<1, 256, false>(ctx, cmd_list, act, w_up_q, s_up, N, x, group_dim);
                case 2: return append_hc_up_w8a16_impl<2, 256, false>(ctx, cmd_list, act, w_up_q, s_up, N, x, group_dim);
                case 3: return append_hc_up_w8a16_impl<3, 256, false>(ctx, cmd_list, act, w_up_q, s_up, N, x, group_dim);
                case 4: return append_hc_up_w8a16_impl<4, 256, false>(ctx, cmd_list, act, w_up_q, s_up, N, x, group_dim);
                default: throw AurexException("append_hc_decode_up_mix_w8a16_bf16_l0: rows must be 1..4");
            }
        }
        throw AurexException("append_hc_decode_up_mix_w8a16_bf16_l0: scale_dtype must be BF16 or F32");
    }
    if (scale_dtype == DType::BF16) {
        switch (rows) {
            case 1: return append_hc_up_w8a16_impl<1, 320, true>(ctx, cmd_list, act, w_up_q, s_up, N, x, group_dim);
            case 2: return append_hc_up_w8a16_impl<2, 320, true>(ctx, cmd_list, act, w_up_q, s_up, N, x, group_dim);
            case 3: return append_hc_up_w8a16_impl<3, 320, true>(ctx, cmd_list, act, w_up_q, s_up, N, x, group_dim);
            case 4: return append_hc_up_w8a16_impl<4, 320, true>(ctx, cmd_list, act, w_up_q, s_up, N, x, group_dim);
            default: throw AurexException("append_hc_decode_up_mix_w8a16_bf16_l0: rows must be 1..4");
        }
    }
    if (scale_dtype == DType::F32) {
        switch (rows) {
            case 1: return append_hc_up_w8a16_impl<1, 320, false>(ctx, cmd_list, act, w_up_q, s_up, N, x, group_dim);
            case 2: return append_hc_up_w8a16_impl<2, 320, false>(ctx, cmd_list, act, w_up_q, s_up, N, x, group_dim);
            case 3: return append_hc_up_w8a16_impl<3, 320, false>(ctx, cmd_list, act, w_up_q, s_up, N, x, group_dim);
            case 4: return append_hc_up_w8a16_impl<4, 320, false>(ctx, cmd_list, act, w_up_q, s_up, N, x, group_dim);
            default: throw AurexException("append_hc_decode_up_mix_w8a16_bf16_l0: rows must be 1..4");
        }
    }
    throw AurexException("append_hc_decode_up_mix_w8a16_bf16_l0: scale_dtype must be BF16 or F32");
}

std::string append_ple_gate_value_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* K, const bf16* Q, const bf16* V, bf16* GV,
    int rows, int hc_count, int hidden_size) {
    if (!K || !Q || !V || !GV || rows <= 0 || hc_count <= 0 || hidden_size <= 0) {
        throw AurexException("append_ple_gate_value_bf16_l0: invalid args");
    }
    using Ker = EsimdPleGateValueKernel;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(Ker::kWg, Ker::kWg),
            Ker{nullptr, nullptr, nullptr, nullptr, 0, 0, 0});
    }
    const std::string key = "esimd_ple_gate_value_bf16";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<Ker>(ctx, key, 7).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(K), &K), "ple_gv a0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(Q), &Q), "ple_gv a1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(V), &V), "ple_gv a2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(GV), &GV), "ple_gv a3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(rows), &rows), "ple_gv a4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(hc_count), &hc_count), "ple_gv a5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(hidden_size), &hidden_size), "ple_gv a6");
    ze_check(zeKernelSetGroupSize(zk, Ker::kWg, 1, 1), "setGroupSize(ple_gv)");
    ze_group_count_t d{static_cast<uint32_t>(rows * hc_count), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(ple_gv)");
    return key;
}

std::string append_ple_dilated_conv_silu_add_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* gv_normed, const bf16* gv, float* conv_state,
    int conv_head, const int* conv_head_dev, const bf16* conv_w,
    bf16* out, bf16* residual, int rows, int channels) {
    if (!gv_normed || !gv || !conv_state || !conv_w || rows < 1 || rows > 4 || channels <= 0) {
        throw AurexException("append_ple_dilated_conv_silu_add_bf16_l0: invalid args");
    }
    using Ker = EsimdPleDilatedConvSiluAddKernel;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(Ker::kWg, Ker::kWg),
            Ker{nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0, 0});
    }
    const std::string key = "esimd_ple_dilated_conv_silu_add_bf16";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<Ker>(ctx, key, 10).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(gv_normed), &gv_normed), "ple_conv a0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(gv), &gv), "ple_conv a1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(conv_state), &conv_state), "ple_conv a2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(conv_head), &conv_head), "ple_conv a3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(conv_head_dev), &conv_head_dev), "ple_conv a4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(conv_w), &conv_w), "ple_conv a5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(out), &out), "ple_conv a6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(residual), &residual), "ple_conv a7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(rows), &rows), "ple_conv a8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(channels), &channels), "ple_conv a9");
    const uint32_t threads = static_cast<uint32_t>((channels + 31) / 32);
    const uint32_t wgs = (threads + Ker::kWg - 1) / Ker::kWg;
    ze_check(zeKernelSetGroupSize(zk, Ker::kWg, 1, 1), "setGroupSize(ple_conv)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(ple_conv)");
    return key;
}

std::string append_broadcast_add_rows_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    bf16* dst, const bf16* src, int groups, int dim) {
    if (!dst || !src || groups <= 0 || dim <= 0) {
        throw AurexException("append_broadcast_add_rows_bf16_l0: invalid args");
    }
    using Ker = EsimdBroadcastAddRowsBf16Kernel;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(Ker::kWg, Ker::kWg),
            Ker{nullptr, nullptr, 0, 0});
    }
    const std::string key = "esimd_broadcast_add_rows_bf16";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<Ker>(ctx, key, 4).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(dst), &dst), "bcast_add a0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(src), &src), "bcast_add a1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(groups), &groups), "bcast_add a2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(dim), &dim), "bcast_add a3");
    const uint32_t chunks = static_cast<uint32_t>((dim + 31) / 32);
    const uint32_t total_threads = static_cast<uint32_t>(groups) * chunks;
    const uint32_t wgs = (total_threads + Ker::kWg - 1) / Ker::kWg;
    ze_check(zeKernelSetGroupSize(zk, Ker::kWg, 1, 1), "setGroupSize(bcast_add)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(bcast_add)");
    return key;
}

std::string append_moe_nf4_nested256_gate_up_swiglu_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeNf4NestedSlotDesc* slots, const int* selected,
    const int* token_ids, const float* nested_qmap,
    const bf16* x, bf16* h, int num_experts, int hidden, int intermediate) {
    if (!cmd_list || !slots || !x || !h ||
        num_experts <= 0 || hidden <= 0 || (hidden & 255) != 0 || intermediate <= 0) {
        throw AurexException("append_moe_nf4_nested256_gate_up_swiglu_bf16_l0: invalid args");
    }
    if (static_cast<int64_t>(num_experts) * intermediate <= 1280) {
        return append_moe_gu_impl<8, 2>(
            ctx, cmd_list, slots, selected, token_ids, nested_qmap, x, h, num_experts, hidden, intermediate);
    }
    return append_moe_gu_impl<32, 1>(
        ctx, cmd_list, slots, selected, token_ids, nested_qmap, x, h, num_experts, hidden, intermediate);
}

std::string append_moe_nf4_nested256_down_to_rank_f32_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeNf4NestedSlotDesc* slots, const int* selected,
    const int* ranks, const int* token_ids, const float* nested_qmap,
    const bf16* h, float* down_acc, int num_experts, int top_k,
    int intermediate, int hidden) {
    if (!cmd_list || !slots || !h || !down_acc ||
        num_experts <= 0 || top_k <= 0 || intermediate <= 0 || (intermediate & 127) != 0 ||
        hidden <= 0 || (hidden & 3) != 0) {
        throw AurexException("append_moe_nf4_nested256_down_to_rank_f32_l0: invalid args");
    }
    using K = EsimdMoeNested256DownToRankF32Kernel;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(K::kWg), sycl::range<1>(K::kWg)),
            K{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0});
    }
    const std::string key = "esimd_moe_n256_down_f32";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 11).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(slots), &slots), "moe_dn arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(selected), &selected), "moe_dn arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(ranks), &ranks), "moe_dn arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(token_ids), &token_ids), "moe_dn arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(nested_qmap), &nested_qmap), "moe_dn arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(h), &h), "moe_dn arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(down_acc), &down_acc), "moe_dn arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(num_experts), &num_experts), "moe_dn arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(top_k), &top_k), "moe_dn arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(intermediate), &intermediate), "moe_dn arg9");
    ze_check(zeKernelSetArgumentValue(zk, 10, sizeof(hidden), &hidden), "moe_dn arg10");
    const uint32_t total_quads = static_cast<uint32_t>(num_experts * (hidden >> 2));
    const uint32_t wgs = (total_quads + K::kWg - 1) / K::kWg;
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(moe_dn)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(moe_dn)");
    return key;
}

std::string append_gdn_decode_esimd_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, float* state, float* conv_state,
    bf16* out, int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, float eps, float scale,
    bool sigmoid_gate, bool commit_history, const float* state_in) {
    if (sigmoid_gate) {
        return append_gdn_esimd_impl<true>(
            ctx, cmd_list, linear_all, conv_w, norm_w, a_log, dt_bias, state, conv_state,
            out, conv_head, conv_head_dev, q_heads, v_heads, eps, scale, commit_history, state_in);
    }
    return append_gdn_esimd_impl<false>(
        ctx, cmd_list, linear_all, conv_w, norm_w, a_log, dt_bias, state, conv_state,
        out, conv_head, conv_head_dev, q_heads, v_heads, eps, scale, commit_history, state_in);
}

std::string append_gdn_decode_2step_esimd_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, float* state, float* conv_state,
    bf16* out, int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, float eps, float scale,
    bool sigmoid_gate, bool commit_history, const float* state_in) {
    if (sigmoid_gate) {
        return append_gdn_2step_esimd_impl<true>(
            ctx, cmd_list, linear_all, conv_w, norm_w, a_log, dt_bias, state, conv_state,
            out, conv_head, conv_head_dev, q_heads, v_heads, eps, scale, commit_history, state_in);
    }
    return append_gdn_2step_esimd_impl<false>(
        ctx, cmd_list, linear_all, conv_w, norm_w, a_log, dt_bias, state, conv_state,
        out, conv_head, conv_head_dev, q_heads, v_heads, eps, scale, commit_history, state_in);
}

std::string append_gdn_decode_3step_esimd_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, float* state, float* conv_state,
    bf16* out, int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, float eps, float scale,
    bool sigmoid_gate, bool commit_history, const float* state_in) {
    if (sigmoid_gate) {
        return append_gdn_kstep_esimd_impl<true, 3>(
            ctx, cmd_list, linear_all, conv_w, norm_w, a_log, dt_bias, state, conv_state,
            out, conv_head, conv_head_dev, q_heads, v_heads, eps, scale, commit_history, state_in);
    }
    return append_gdn_kstep_esimd_impl<false, 3>(
        ctx, cmd_list, linear_all, conv_w, norm_w, a_log, dt_bias, state, conv_state,
        out, conv_head, conv_head_dev, q_heads, v_heads, eps, scale, commit_history, state_in);
}

std::string append_gdn_decode_4step_esimd_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, float* state, float* conv_state,
    bf16* out, int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, float eps, float scale,
    bool sigmoid_gate, bool commit_history, const float* state_in) {
    if (sigmoid_gate) {
        return append_gdn_kstep_esimd_impl<true, 4>(
            ctx, cmd_list, linear_all, conv_w, norm_w, a_log, dt_bias, state, conv_state,
            out, conv_head, conv_head_dev, q_heads, v_heads, eps, scale, commit_history, state_in);
    }
    return append_gdn_kstep_esimd_impl<false, 4>(
        ctx, cmd_list, linear_all, conv_w, norm_w, a_log, dt_bias, state, conv_state,
        out, conv_head, conv_head_dev, q_heads, v_heads, eps, scale, commit_history, state_in);
}

std::string append_gdn_commit_conv_history_esimd_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* linear_all, float* conv_state,
    int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, int steps) {
    const int qkv_dim = (2 * q_heads + v_heads) * 128;
    if (steps == 3 || steps == 4) {
        const int v_dim = v_heads * 128;
        const int linear_stride = qkv_dim + v_dim + 2 * v_heads;
        auto emit_kc = [&]<int KSteps>() -> std::string {
            using KC = EsimdGdnCommitConvHistoryKStepKernel<KSteps>;
            if (false) {
                ctx.sycl_queue().parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(KC::kWg), sycl::range<1>(KC::kWg)),
                    KC{nullptr, nullptr, 0, nullptr, 0, 0});
            }
            const std::string ckey = std::string("esimd_gdn_commit_conv_history_") + std::to_string(KSteps) + "step";
            ze_kernel_handle_t zk_c = ctx.kernel_registry().get_or_load<KC>(ctx, ckey, 6).ze_kernel;
            ze_check(zeKernelSetArgumentValue(zk_c, 0, sizeof(linear_all), &linear_all), "gdnk_c arg0");
            ze_check(zeKernelSetArgumentValue(zk_c, 1, sizeof(conv_state), &conv_state), "gdnk_c arg1");
            ze_check(zeKernelSetArgumentValue(zk_c, 2, sizeof(conv_head), &conv_head), "gdnk_c arg2");
            ze_check(zeKernelSetArgumentValue(zk_c, 3, sizeof(conv_head_dev), &conv_head_dev), "gdnk_c arg3");
            ze_check(zeKernelSetArgumentValue(zk_c, 4, sizeof(qkv_dim), &qkv_dim), "gdnk_c arg4");
            ze_check(zeKernelSetArgumentValue(zk_c, 5, sizeof(linear_stride), &linear_stride), "gdnk_c arg5");
            const uint32_t total_threads = static_cast<uint32_t>((qkv_dim + 31) / 32);
            const uint32_t c_wgs = (total_threads + KC::kWg - 1) / KC::kWg;
            ze_check(zeKernelSetGroupSize(zk_c, KC::kWg, 1, 1), "setGroupSize(gdnk_c)");
            ze_group_count_t dc{c_wgs, 1, 1};
            ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk_c, &dc, nullptr, 0, nullptr), "append(gdnk_c)");
            return ckey;
        };
        return (steps == 3) ? emit_kc.template operator()<3>() : emit_kc.template operator()<4>();
    }
    if (steps == 2) {
        if (false) {
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
                EsimdGdnCommitConvHistory2StepKernel{nullptr, nullptr, 0, nullptr, 0, 0});
        }
        const int v_dim = v_heads * 128;
        const int linear_stride = qkv_dim + v_dim + 2 * v_heads;
        ze_kernel_handle_t zk_c =
            ctx.kernel_registry().get_or_load<EsimdGdnCommitConvHistory2StepKernel>(
                ctx, "esimd_gdn_commit_conv_history_2step", 6).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk_c, 0, sizeof(linear_all), &linear_all), "gdn2_c arg0");
        ze_check(zeKernelSetArgumentValue(zk_c, 1, sizeof(conv_state), &conv_state), "gdn2_c arg1");
        ze_check(zeKernelSetArgumentValue(zk_c, 2, sizeof(conv_head), &conv_head), "gdn2_c arg2");
        ze_check(zeKernelSetArgumentValue(zk_c, 3, sizeof(conv_head_dev), &conv_head_dev), "gdn2_c arg3");
        ze_check(zeKernelSetArgumentValue(zk_c, 4, sizeof(qkv_dim), &qkv_dim), "gdn2_c arg4");
        ze_check(zeKernelSetArgumentValue(zk_c, 5, sizeof(linear_stride), &linear_stride), "gdn2_c arg5");
        const uint32_t total_threads = static_cast<uint32_t>((qkv_dim + 31) / 32);
        const uint32_t c_wgs = (total_threads + EsimdGdnCommitConvHistory2StepKernel::kWg - 1)
                             / EsimdGdnCommitConvHistory2StepKernel::kWg;
        ze_check(zeKernelSetGroupSize(zk_c, EsimdGdnCommitConvHistory2StepKernel::kWg, 1, 1), "setGroupSize(gdn2_c)");
        ze_group_count_t dc{c_wgs, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk_c, &dc, nullptr, 0, nullptr), "append(gdn2_c)");
        return "esimd_gdn_commit_conv_history_2step";
    }
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            EsimdGdnCommitConvHistoryKernel{nullptr, nullptr, 0, nullptr, 0});
    }
    ze_kernel_handle_t zk_c =
        ctx.kernel_registry().get_or_load<EsimdGdnCommitConvHistoryKernel>(
            ctx, "esimd_gdn_commit_conv_history", 5).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk_c, 0, sizeof(linear_all), &linear_all), "gdn_c arg0");
    ze_check(zeKernelSetArgumentValue(zk_c, 1, sizeof(conv_state), &conv_state), "gdn_c arg1");
    ze_check(zeKernelSetArgumentValue(zk_c, 2, sizeof(conv_head), &conv_head), "gdn_c arg2");
    ze_check(zeKernelSetArgumentValue(zk_c, 3, sizeof(conv_head_dev), &conv_head_dev), "gdn_c arg3");
    ze_check(zeKernelSetArgumentValue(zk_c, 4, sizeof(qkv_dim), &qkv_dim), "gdn_c arg4");
    const uint32_t total_threads = static_cast<uint32_t>((qkv_dim + 31) / 32);
    const uint32_t c_wgs = (total_threads + EsimdGdnCommitConvHistoryKernel::kWg - 1)
                         / EsimdGdnCommitConvHistoryKernel::kWg;
    ze_check(zeKernelSetGroupSize(zk_c, EsimdGdnCommitConvHistoryKernel::kWg, 1, 1), "setGroupSize(gdn_c)");
    ze_group_count_t dc{c_wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk_c, &dc, nullptr, 0, nullptr), "append(gdn_c)");
    return "esimd_gdn_commit_conv_history";
}

std::string append_moe_front_fused_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* router_w, const bf16* shared_gate_w, const bf16* x,
    bf16* router_scores, bf16* shared_gate, bf16* optional_x_host,
    int hidden, int experts, int rows) {
    switch (rows) {
        case 1: return append_moe_front_impl<1>(ctx, cmd_list, router_w, shared_gate_w, x, router_scores, shared_gate, optional_x_host, hidden, experts);
        case 2: return append_moe_front_impl<2>(ctx, cmd_list, router_w, shared_gate_w, x, router_scores, shared_gate, optional_x_host, hidden, experts);
        case 3: return append_moe_front_impl<3>(ctx, cmd_list, router_w, shared_gate_w, x, router_scores, shared_gate, optional_x_host, hidden, experts);
        case 4: return append_moe_front_impl<4>(ctx, cmd_list, router_w, shared_gate_w, x, router_scores, shared_gate, optional_x_host, hidden, experts);
        default: throw AurexException("append_moe_front_fused_bf16_l0: rows must be 1..4");
    }
}

std::string append_router_softmax_topk512_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* router_scores, int* expert_ids, float* expert_weights,
    int tokens, int top_k, bool norm_topk_prob) {
    using K = EsimdRouterSoftmaxTopK512Kernel;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(K::kWg), sycl::range<1>(K::kWg)),
            K{nullptr, nullptr, nullptr, 0, 0});
    }
    const std::string key = "esimd_router_softmax_topk512";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 5).ze_kernel;
    const int norm_i = norm_topk_prob ? 1 : 0;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(router_scores), &router_scores), "topk arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(expert_ids), &expert_ids), "topk arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(expert_weights), &expert_weights), "topk arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(top_k), &top_k), "topk arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(norm_i), &norm_i), "topk arg4");
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(topk)");
    ze_group_count_t d{static_cast<uint32_t>(tokens), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(topk)");
    return key;
}

std::string append_router_softmax_topk256_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* router_scores, int* expert_ids, float* expert_weights,
    int tokens, int top_k, bool norm_topk_prob, int* device_ids) {
    using K = EsimdRouterSoftmaxTopK256Kernel;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(K::kWg), sycl::range<1>(K::kWg)),
            K{nullptr, nullptr, nullptr, 0, 0, nullptr});
    }
    const std::string key = "esimd_router_softmax_topk256";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 6).ze_kernel;
    const int norm_i = norm_topk_prob ? 1 : 0;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(router_scores), &router_scores), "topk256 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(expert_ids), &expert_ids), "topk256 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(expert_weights), &expert_weights), "topk256 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(top_k), &top_k), "topk256 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(norm_i), &norm_i), "topk256 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(device_ids), &device_ids), "topk256 arg5");
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(topk256)");
    ze_group_count_t d{static_cast<uint32_t>(tokens), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(topk256)");
    return key;
}

std::string append_moe_ordered_accumulate_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const float* down_acc, const float* cpu_values, const int* rank_to_row,
    const float* weights, const bf16* shared_out, const bf16* shared_gate,
    bf16* y, int top_k, int hidden) {
    using K = EsimdMoeOrderedAccumulateKernel;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(K::kWg), sycl::range<1>(K::kWg)),
            K{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0});
    }
    const std::string key = "esimd_moe_ordered_accumulate";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(down_acc), &down_acc), "moe_acc arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(cpu_values), &cpu_values), "moe_acc arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(rank_to_row), &rank_to_row), "moe_acc arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(weights), &weights), "moe_acc arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(shared_out), &shared_out), "moe_acc arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(shared_gate), &shared_gate), "moe_acc arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(y), &y), "moe_acc arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(top_k), &top_k), "moe_acc arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(hidden), &hidden), "moe_acc arg8");
    const uint32_t total_threads = static_cast<uint32_t>(hidden / 16);
    const uint32_t wgs = (total_threads + K::kWg - 1) / K::kWg;
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(moe_acc)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(moe_acc)");
    return key;
}

struct EsimdCopyRowByCtrlBf16Kernel {
    static constexpr int kWg = 4;

    const bf16* src;
    bf16* dst_base;
    const GraphControl* ctrl;
    int row_elems;
    int step_offset;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int row = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int step = ctrl->step + step_offset + row;
        const int chunks = row_elems >> 5;
        const bf16* s_row = src + static_cast<size_t>(row) * row_elems;
        bf16* d_row = dst_base + static_cast<size_t>(step) * row_elems;
        for (int c = tid; c < chunks; c += kWg) {
            const int off = c << 5;
            esimd_simd<bf16, 32> v = esimd::block_load<bf16, 32>(s_row + off);
            esimd::block_store<bf16, 32>(d_row + off, v);
        }
    }
};

std::string append_copy_row_by_ctrl_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* src, bf16* dst_base, const GraphControl* d_ctrl,
    int row_elems, int rows, int step_offset) {
    if (!src || !dst_base || !d_ctrl || row_elems <= 0 || (row_elems % 32) != 0 || rows <= 0) {
        throw AurexException("append_copy_row_by_ctrl_bf16_l0: invalid args");
    }
    using K = EsimdCopyRowByCtrlBf16Kernel;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(K::kWg), sycl::range<1>(K::kWg)),
            K{nullptr, nullptr, nullptr, 0, 0});
    }
    const std::string key = "esimd_copy_row_by_ctrl_bf16";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 5).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(src), &src), "copy_ctrl arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(dst_base), &dst_base), "copy_ctrl arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(d_ctrl), &d_ctrl), "copy_ctrl arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(row_elems), &row_elems), "copy_ctrl arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(step_offset), &step_offset), "copy_ctrl arg4");
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(copy_ctrl)");
    ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(copy_ctrl)");
    return key;
}

static RoutedMoeMode routed_moe_mode(RoutedMoeMode mode, int tokens, int top_k, int hidden, int intermediate) {
    if (mode != RoutedMoeMode::Slot && mode != RoutedMoeMode::Pair && mode != RoutedMoeMode::TileCachedL1L2)
        throw AurexException("Invalid RoutedMoeMode");
    return tokens == 2 && top_k == 8 && hidden == 2048 && intermediate == 512
        ? mode : RoutedMoeMode::Slot;
}

template<class Kernel>
static ze_kernel_handle_t load_routed_kernel(Context& ctx, const std::string& key) {
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(Kernel::kWg), sycl::range<1>(Kernel::kWg)),
            Kernel{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0});
    }
    return ctx.kernel_registry().get_or_load<Kernel>(ctx, key, 10).ze_kernel;
}

// Keep each registry key tied to the specialization that defines its cache hints.
template<template<RoutedMoeMode> class Kernel>
static ze_kernel_handle_t select_routed_kernel(
    Context& ctx, RoutedMoeMode mode, std::string& key,
    const char* slot, const char* pair, const char* gc2_77) {
    // Both launchers derive their grid and group size from the Slot specialization.
    constexpr int wg = Kernel<RoutedMoeMode::Slot>::kWg;
    static_assert(Kernel<RoutedMoeMode::Pair>::kWg == wg);
    static_assert(Kernel<RoutedMoeMode::TileCachedL1L2>::kWg == wg);
    static_assert(wg == 32, "The 16 x 16 tile transpose requires 32 threads per group");
    switch (mode) {
    case RoutedMoeMode::TileCachedL1L2:
        return load_routed_kernel<Kernel<RoutedMoeMode::TileCachedL1L2>>(ctx, key = gc2_77);
    case RoutedMoeMode::Pair:
        return load_routed_kernel<Kernel<RoutedMoeMode::Pair>>(ctx, key = pair);
    case RoutedMoeMode::Slot:
        return load_routed_kernel<Kernel<RoutedMoeMode::Slot>>(ctx, key = slot);
    }
    throw AurexException("Invalid RoutedMoeMode");
}

std::string append_moe_nf4_nested256_gate_up_swiglu_routed_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeNf4NestedSlotDesc* resident_slots, const int* layer_slot_map,
    const int* router_ids, const float* nested_qmap,
    const bf16* x, bf16* h, int num_tokens, int top_k,
    int hidden, int intermediate, RoutedMoeMode mode) {
    if (!cmd_list || !resident_slots || !layer_slot_map || !router_ids || !x || !h ||
        num_tokens <= 0 || top_k <= 0 || hidden <= 0 || (hidden & 255) != 0 ||
        intermediate <= 0 || (intermediate & 31) != 0) {
        throw AurexException("append_moe_nf4_nested256_gate_up_swiglu_routed_bf16_l0: invalid args");
    }
    mode = routed_moe_mode(mode, num_tokens, top_k, hidden, intermediate);
    using K = EsimdMoeNested256GateUpSwigluRoutedKernel<detail::RoutedMoeMode::Slot>;
    std::string key;
    ze_kernel_handle_t zk = select_routed_kernel<EsimdMoeNested256GateUpSwigluRoutedKernel>(
        ctx, mode, key, "esimd_moe_n256_gu_routed", "esimd_moe_n256_gu_pair",
        "esimd_moe_n256_gu_gc2_77");
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(resident_slots), &resident_slots), "moe_gur arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(layer_slot_map), &layer_slot_map), "moe_gur arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(router_ids), &router_ids), "moe_gur arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(nested_qmap), &nested_qmap), "moe_gur arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(x), &x), "moe_gur arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(h), &h), "moe_gur arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(num_tokens), &num_tokens), "moe_gur arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(top_k), &top_k), "moe_gur arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(hidden), &hidden), "moe_gur arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(intermediate), &intermediate), "moe_gur arg9");
    const uint32_t total_rows = static_cast<uint32_t>(num_tokens * top_k * intermediate);
    const uint32_t wgs = (total_rows + K::kWg - 1) / K::kWg;
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(moe_gur)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(moe_gur)");
    return key;
}

std::string append_moe_nf4_nested256_down_to_rank_routed_f32_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeNf4NestedSlotDesc* resident_slots, const int* layer_slot_map,
    const int* router_ids, const float* nested_qmap,
    const bf16* h, float* down_acc, int num_tokens, int top_k,
    int intermediate, int hidden, RoutedMoeMode mode) {
    if (!cmd_list || !resident_slots || !layer_slot_map || !router_ids || !h || !down_acc ||
        num_tokens <= 0 || top_k <= 0 || intermediate <= 0 || (intermediate & 127) != 0 ||
        hidden <= 0 || (hidden & 127) != 0) {
        throw AurexException("append_moe_nf4_nested256_down_to_rank_routed_f32_l0: invalid args");
    }
    mode = routed_moe_mode(mode, num_tokens, top_k, hidden, intermediate);
    using K = EsimdMoeNested256DownToRankRoutedF32Kernel<detail::RoutedMoeMode::Slot>;
    std::string key;
    ze_kernel_handle_t zk = select_routed_kernel<EsimdMoeNested256DownToRankRoutedF32Kernel>(
        ctx, mode, key, "esimd_moe_n256_down_routed_f32", "esimd_moe_n256_down_pair",
        "esimd_moe_n256_down_gc2_77");
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(resident_slots), &resident_slots), "moe_dnr arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(layer_slot_map), &layer_slot_map), "moe_dnr arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(router_ids), &router_ids), "moe_dnr arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(nested_qmap), &nested_qmap), "moe_dnr arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(h), &h), "moe_dnr arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(down_acc), &down_acc), "moe_dnr arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(num_tokens), &num_tokens), "moe_dnr arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(top_k), &top_k), "moe_dnr arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(intermediate), &intermediate), "moe_dnr arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(hidden), &hidden), "moe_dnr arg9");
    const uint32_t total_quads = static_cast<uint32_t>(num_tokens * top_k * (hidden >> 2));
    const uint32_t wgs = (total_quads + K::kWg - 1) / K::kWg;
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(moe_dnr)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(moe_dnr)");
    return key;
}

template <bool IsInt8, int HeadsPerKv>
std::string append_sdpa_qsa_p1_l0_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* Q, const void* K, const void* V,
    const float* k_scale, const float* v_scale, float* partials,
    const int* active_blocks, const GraphControl* d_ctrl,
    int rows, int num_heads, int num_kv_heads, int kv_stride, int split,
    int block_topk, int active_blocks_stride, float scale) {
    const int* null_idx = nullptr;
    const int eff_len_unused = 0;
    const int row_sp_unused = -1;
    const std::string key = std::string("esimd_sdpa_qsa256_p1_") + (IsInt8 ? "i8_" : "bf16_") +
                            "g" + std::to_string(HeadsPerKv);
    ze_kernel_handle_t zk = nullptr;
    uint32_t wg_sz = 0;
    uint32_t arg_idx = 0;
    if constexpr (IsInt8) {
        using K1 = EsimdSdpaQsa256Phase1I8Kernel<HeadsPerKv>;
        if (false) {
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(K1::kWg), sycl::range<1>(K1::kWg)),
                K1{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                   0, 0, 0, 0, 1, 0, 0, 0, -1, 0.0f});
        }
        zk = ctx.kernel_registry().get_or_load<K1>(ctx, key, 19).ze_kernel;
        wg_sz = K1::kWg;
    } else {
        using K1 = EsimdSdpaQsa256Phase1Bf16Kernel<HeadsPerKv>;
        if (false) {
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(K1::kWg), sycl::range<1>(K1::kWg)),
                K1{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                   0, 0, 0, 0, 1, 0, 0, 0, -1, 0.0f});
        }
        zk = ctx.kernel_registry().get_or_load<K1>(ctx, key, 17).ze_kernel;
        wg_sz = K1::kWg;
    }
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(Q), &Q), "qsa_p1 Q");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(K), &K), "qsa_p1 K");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(V), &V), "qsa_p1 V");
    if constexpr (IsInt8) {
        ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(k_scale), &k_scale), "qsa_p1 ks");
        ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(v_scale), &v_scale), "qsa_p1 vs");
    }
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(partials), &partials), "qsa_p1 partials");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(active_blocks), &active_blocks), "qsa_p1 ab");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(null_idx), &null_idx), "qsa_p1 idx");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(d_ctrl), &d_ctrl), "qsa_p1 ctrl");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(rows), &rows), "qsa_p1 rows");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(num_heads), &num_heads), "qsa_p1 nh");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(num_kv_heads), &num_kv_heads), "qsa_p1 nkv");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(kv_stride), &kv_stride), "qsa_p1 stride");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(split), &split), "qsa_p1 split");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(eff_len_unused), &eff_len_unused), "qsa_p1 eff");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(block_topk), &block_topk), "qsa_p1 btopk");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(active_blocks_stride), &active_blocks_stride), "qsa_p1 abstr");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(row_sp_unused), &row_sp_unused), "qsa_p1 rsp");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(scale), &scale), "qsa_p1 scale");
    const uint32_t wgs = static_cast<uint32_t>(rows * num_kv_heads * split);
    ze_check(zeKernelSetGroupSize(zk, wg_sz, 1, 1), "setGroupSize(qsa_p1)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(qsa_p1)");
    return key;
}

template <bool HasGate>
std::string append_sdpa_qsa_merge_l0_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const float* partials, const bf16* gate_z, bf16* O,
    int rows, int num_heads, int split) {
    const std::string key = HasGate ? "esimd_sdpa_qsa256_merge_gate" : "esimd_sdpa_qsa256_merge";
    ze_kernel_handle_t zk = nullptr;
    uint32_t wg_sz = 0;
    uint32_t arg_idx = 0;
    if constexpr (HasGate) {
        using K2 = EsimdSdpaQsa256MergeGateKernel;
        if (false) {
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(K2::kWg), sycl::range<1>(K2::kWg)),
                K2{nullptr, nullptr, nullptr, 0, 0, 1});
        }
        zk = ctx.kernel_registry().get_or_load<K2>(ctx, key, 6).ze_kernel;
        wg_sz = K2::kWg;
    } else {
        using K2 = EsimdSdpaQsa256MergeNoGateKernel;
        if (false) {
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(K2::kWg), sycl::range<1>(K2::kWg)),
                K2{nullptr, nullptr, 0, 0, 1});
        }
        zk = ctx.kernel_registry().get_or_load<K2>(ctx, key, 5).ze_kernel;
        wg_sz = K2::kWg;
    }
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(partials), &partials), "qsa_m partials");
    if constexpr (HasGate) {
        ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(gate_z), &gate_z), "qsa_m gate_z");
    }
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(O), &O), "qsa_m O");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(rows), &rows), "qsa_m rows");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(num_heads), &num_heads), "qsa_m nh");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(split), &split), "qsa_m split");
    const uint32_t wgs = static_cast<uint32_t>(rows * num_heads);
    ze_check(zeKernelSetGroupSize(zk, wg_sz, 1, 1), "setGroupSize(qsa_m)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(qsa_m)");
    return key;
}

std::string append_sdpa_decode_qsa_d256_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* Q, const void* K, const void* V, DType kv_dtype,
    const float* k_scale, const float* v_scale,
    const bf16* gate_z, bf16* O, float* partials,
    const GraphControl* d_ctrl,
    int rows, int num_heads, int num_kv_heads, int kv_stride, int split,
    int block_topk, const int* active_blocks, int active_blocks_stride,
    float scale) {
    if (!Q || !K || !V || !O || !partials || !d_ctrl || rows < 1 || rows > 4 ||
        num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0 ||
        split <= 0 || (kv_dtype != DType::BF16 && kv_dtype != DType::I8)) {
        throw AurexException("append_sdpa_decode_qsa_d256_ctrl_l0: invalid args");
    }
    const bool is_i8 = (kv_dtype == DType::I8);
    const int heads_per_kv = num_heads / num_kv_heads;
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(256.0f));

    std::string k1;
    if (is_i8) {
        if (heads_per_kv == 8)
            k1 = append_sdpa_qsa_p1_l0_impl<true, 8>(ctx, cmd_list, Q, K, V, k_scale, v_scale, partials, active_blocks, d_ctrl, rows, num_heads, num_kv_heads, kv_stride, split, block_topk, active_blocks_stride, eff_scale);
        else if (heads_per_kv == 12)
            k1 = append_sdpa_qsa_p1_l0_impl<true, 12>(ctx, cmd_list, Q, K, V, k_scale, v_scale, partials, active_blocks, d_ctrl, rows, num_heads, num_kv_heads, kv_stride, split, block_topk, active_blocks_stride, eff_scale);
        else if (heads_per_kv == 4)
            k1 = append_sdpa_qsa_p1_l0_impl<true, 4>(ctx, cmd_list, Q, K, V, k_scale, v_scale, partials, active_blocks, d_ctrl, rows, num_heads, num_kv_heads, kv_stride, split, block_topk, active_blocks_stride, eff_scale);
        else
            throw AurexException("append_sdpa_decode_qsa_d256_ctrl_l0: unsupported heads_per_kv");
    } else {
        if (heads_per_kv == 8)
            k1 = append_sdpa_qsa_p1_l0_impl<false, 8>(ctx, cmd_list, Q, K, V, nullptr, nullptr, partials, active_blocks, d_ctrl, rows, num_heads, num_kv_heads, kv_stride, split, block_topk, active_blocks_stride, eff_scale);
        else if (heads_per_kv == 12)
            k1 = append_sdpa_qsa_p1_l0_impl<false, 12>(ctx, cmd_list, Q, K, V, nullptr, nullptr, partials, active_blocks, d_ctrl, rows, num_heads, num_kv_heads, kv_stride, split, block_topk, active_blocks_stride, eff_scale);
        else if (heads_per_kv == 4)
            k1 = append_sdpa_qsa_p1_l0_impl<false, 4>(ctx, cmd_list, Q, K, V, nullptr, nullptr, partials, active_blocks, d_ctrl, rows, num_heads, num_kv_heads, kv_stride, split, block_topk, active_blocks_stride, eff_scale);
        else
            throw AurexException("append_sdpa_decode_qsa_d256_ctrl_l0: unsupported heads_per_kv");
    }
    ze_check(zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr), "barrier(qsa_sdpa)");
    if (gate_z != nullptr) {
        return append_sdpa_qsa_merge_l0_impl<true>(ctx, cmd_list, partials, gate_z, O, rows, num_heads, split);
    }
    return append_sdpa_qsa_merge_l0_impl<false>(ctx, cmd_list, partials, nullptr, O, rows, num_heads, split);
}

// =========================================================================
// 5. Long-Context 262K QSA Indexer L0 ESIMD Kernels
// =========================================================================

namespace {

template <bool HasQ>
SYCL_ESIMD_FUNCTION inline void run_qsa_prepare_compress(
    sycl::nd_item<1> it,
    const bf16* in_qk_or_k,
    const bf16* q_norm_w, const bf16* k_norm_w,
    bf16* indexer_k, bf16* compressed_k, bf16* q_out,
    const GraphControl* ctrl,
    int rows, float theta, int tail_only) {
    // 1 WG x 32 threads; thread tid handles dims {tid, tid+32, tid+64, tid+96}.
    constexpr int kSlmBytes = 128; // 32 floats for sum_sq reduction
    esimd::slm_init<kSlmBytes>();
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int d0 = tid;
    const int d1 = tid + 32;
    const int d2 = tid + 64;
    const int d3 = tid + 96;

    const float freq = esimd::exp2(-esimd::log2(theta) * (static_cast<float>(2 * tid) / 64.0f));
    const float kn0 = static_cast<float>(k_norm_w[d0]);
    const float kn1 = static_cast<float>(k_norm_w[d1]);
    const float kn2 = static_cast<float>(k_norm_w[d2]);
    const float kn3 = static_cast<float>(k_norm_w[d3]);

    const int start_step = ctrl[0].step;
    const int base_tok = tail_only ? ((start_step >> 2) << 2) : 0;

    if constexpr (HasQ) {
        const float qn0 = static_cast<float>(q_norm_w[d0]);
        const float qn1 = static_cast<float>(q_norm_w[d1]);
        const float qn2 = static_cast<float>(q_norm_w[d2]);
        const float qn3 = static_cast<float>(q_norm_w[d3]);

        for (int r = 0; r < rows; ++r) {
            const int step = ctrl[r].step;
            const float angle = static_cast<float>(step + ctrl[r].reserved0) * freq;
            const float c = esimd::cos(angle);
            const float s = esimd::sin(angle);
            const bf16* row_in = in_qk_or_k + static_cast<size_t>(r) * 640u;
            bf16* row_q_out = q_out + static_cast<size_t>(r) * 512u;

            for (int h = 0; h < 4; ++h) {
                const bf16* h_in = row_in + h * 128;
                const float v0 = static_cast<float>(h_in[d0]);
                const float v1 = static_cast<float>(h_in[d1]);
                const float v2 = static_cast<float>(h_in[d2]);
                const float v3 = static_cast<float>(h_in[d3]);
                const float psum = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid * 4), psum);
                esimd::barrier();
                const float tot_sq = reduce_simd32(esimd::slm_block_load<float, 32>(0u));
                const float inv_rms = 1.0f / esimd::sqrt(tot_sq / 128.0f + 1e-6f);
                const float n0 = (v0 * inv_rms) * qn0;
                const float n1 = (v1 * inv_rms) * qn1;
                const float n2 = (v2 * inv_rms) * qn2;
                const float n3 = (v3 * inv_rms) * qn3;
                bf16* h_out = row_q_out + h * 128;
                h_out[d0] = bf16(n0 * c - n1 * s);
                h_out[d1] = bf16(n1 * c + n0 * s);
                h_out[d2] = bf16(n2);
                h_out[d3] = bf16(n3);
                esimd::barrier();
            }

            const bf16* k_in = row_in + 512;
            bf16* k_dst = indexer_k + static_cast<size_t>(step - base_tok) * 128u;
            k_dst[d0] = k_in[d0];
            k_dst[d1] = k_in[d1];
            k_dst[d2] = k_in[d2];
            k_dst[d3] = k_in[d3];
        }
    } else {
        for (int r = 0; r < rows; ++r) {
            const int step = ctrl[r].step;
            const bf16* k_in = in_qk_or_k + static_cast<size_t>(r) * 128u;
            bf16* k_dst = indexer_k + static_cast<size_t>(step - base_tok) * 128u;
            k_dst[d0] = k_in[d0];
            k_dst[d1] = k_in[d1];
            k_dst[d2] = k_in[d2];
            k_dst[d3] = k_in[d3];
        }
    }
    esimd::barrier();

    const int start_blk = start_step >> 2;
    const int end_len = ctrl[rows - 1].step + 1;
    const int end_blk = end_len >> 2;
    if (end_blk > start_blk) {
        const int b = start_blk;
        const int src_b = tail_only ? 0 : b;
        const bf16* kb0 = indexer_k + static_cast<size_t>(src_b * 4 + 0) * 128u;
        const bf16* kb1 = indexer_k + static_cast<size_t>(src_b * 4 + 1) * 128u;
        const bf16* kb2 = indexer_k + static_cast<size_t>(src_b * 4 + 2) * 128u;
        const bf16* kb3 = indexer_k + static_cast<size_t>(src_b * 4 + 3) * 128u;

        auto pool = [&](int d) SYCL_ESIMD_FUNCTION -> float {
            const float avg = (static_cast<float>(kb0[d]) + static_cast<float>(kb1[d]) +
                               static_cast<float>(kb2[d]) + static_cast<float>(kb3[d])) * 0.25f;
            return static_cast<float>(bf16(avg));
        };
        const float p0 = pool(d0);
        const float p1 = pool(d1);
        const float p2 = pool(d2);
        const float p3 = pool(d3);
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid * 4), p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3);
        esimd::barrier();
        const float tot_sq = reduce_simd32(esimd::slm_block_load<float, 32>(0u));
        const float inv_rms = 1.0f / esimd::sqrt(tot_sq / 128.0f + 1e-6f);
        const float n0 = (p0 * inv_rms) * kn0;
        const float n1 = (p1 * inv_rms) * kn1;
        const float n2 = (p2 * inv_rms) * kn2;
        const float n3 = (p3 * inv_rms) * kn3;

        // The caller enters only once the whole four-token block is in the text suffix.
        const float angle = static_cast<float>(4 * b + ctrl[0].reserved0) * freq;
        const float c = esimd::cos(angle);
        const float s = esimd::sin(angle);
        bf16* c_dst = compressed_k + static_cast<size_t>(b) * 128u;
        c_dst[d0] = bf16(n0 * c - n1 * s);
        c_dst[d1] = bf16(n1 * c + n0 * s);
        c_dst[d2] = bf16(n2);
        c_dst[d3] = bf16(n3);

        if (tail_only) {
            const int rem_out = end_len & 3;
            if (rem_out > 0) {
                esimd::barrier();
                for (int t = 0; t < rem_out; ++t) {
                    const bf16* src_t = indexer_k + static_cast<size_t>(4 + t) * 128u;
                    bf16* dst_t = indexer_k + static_cast<size_t>(t) * 128u;
                    dst_t[d0] = src_t[d0];
                    dst_t[d1] = src_t[d1];
                    dst_t[d2] = src_t[d2];
                    dst_t[d3] = src_t[d3];
                }
            }
        }
    }
}

struct EsimdQsaPrepareQCompressKKernel {
    static constexpr int kWg = 32;
    const bf16* indexer_qk;
    const bf16* q_norm_w;
    const bf16* k_norm_w;
    bf16* indexer_k;
    bf16* compressed_k;
    bf16* q_out;
    const GraphControl* ctrl;
    int rows;
    float theta;
    int tail_only;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        run_qsa_prepare_compress<true>(
            it, indexer_qk, q_norm_w, k_norm_w, indexer_k, compressed_k, q_out,
            ctrl, rows, theta, tail_only);
    }
};

struct EsimdQsaCacheCompressKOnlyKernel {
    static constexpr int kWg = 32;
    const bf16* indexer_k_in;
    const bf16* k_norm_w;
    bf16* indexer_k;
    bf16* compressed_k;
    const GraphControl* ctrl;
    int rows;
    float theta;
    int tail_only;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        run_qsa_prepare_compress<false>(
            it, indexer_k_in, nullptr, k_norm_w, indexer_k, compressed_k, nullptr,
            ctrl, rows, theta, tail_only);
    }
};

// Zero-Atomic Multi-Row QSA Compressed-K Scorer + 256-Bin (12-bit precision) Per-WG Histogram.
// 64 WGs x 32 threads: reads compressed_k ONCE across rows=1..4 with L2::uncached (zero L2 thrashing).
// Each thread maintains a private 256-bin uint16 histogram in SLM (32*256*2B = 16 KB, zero atomics!),
// then reduces per-WG to 256 uint16s written coalesced to wg_hist[wg][r][0..255] (32 KB/row in L2).
struct EsimdQsaScoreHistCompressedKKernel {
    static constexpr int kWg = 32;
    static constexpr int kBins = 256;
    static constexpr int kMaxRows = 4;
    static constexpr int kQSlmBytes = kMaxRows * 4 * 128 * 4;      // 8 KB
    static constexpr uint32_t kHistSlmOff = kQSlmBytes;            // 32 * 256 * 2 = 16 KB (reused per row!)
    static constexpr int kSlmBytes = kQSlmBytes + kWg * kBins * 2; // 24 KB total

    const bf16* indexer_q;
    const bf16* compressed_k;
    float* scores_buf;
    uint16_t* wg_hist;
    const GraphControl* ctrl;
    int rows;
    int score_stride;
    int block_topk;
    int total_wgs;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());

        int n_blocks_row[kMaxRows];
        int max_n_blocks = 0;
        bool any_sparse = false;
#pragma unroll
        for (int r = 0; r < kMaxRows; ++r) {
            if (r < rows) {
                const int nb = ctrl[r].seq_len >> 2;
                n_blocks_row[r] = nb;
                if (nb > block_topk) {
                    any_sparse = true;
                    if (nb > max_n_blocks) max_n_blocks = nb;
                }
            } else {
                n_blocks_row[r] = 0;
            }
        }
        if (!any_sparse) return;

        // 1. Load Q[0..rows-1, 4, 128] into SLM as F32.
        const int q_chunks = rows * 16;
        for (int i = tid; i < q_chunks; i += kWg) {
            esimd_simd<bf16, 32> qv = esimd::block_load<bf16, 32>(indexer_q + static_cast<size_t>(i) * 32u);
            esimd::slm_block_store<float, 32>(static_cast<uint32_t>(i * 128), esimd::convert<float>(qv));
        }

        // For rows==1, accumulate private 256-bin uint16 hist directly in SLM during scoring (zero extra pass!).
        // For rows>1, zero per-row hist after scoring or use rows==1 fast path; here for simplicity zero hist for row 0
        // and for rows>1 accumulate all rows by looping over r (or 4*256 uint16 per thread? 32*1024*2B = 64KB too big).
        // Even better: use 16 threads/WG x 128 WGs -> 16 * 4 * 256 * 2B = 32KB! Wait: for rows==1 (95% of decode),
        // 32 threads x 256 x 2B = 16KB; for rows>1, we store row 0..3 hist in 2nd tiny loop over scores? No, 16 threads x 4 rows fits in 32KB!
        // Let us zero row 0 hist now, and if rows > 1 compute bins for rows 1..3 cleanly via a tiny register/L2 pass at end!
        {
            esimd_simd<uint32_t, 32> z32(0u);
            // 32 * 256 * 2 B = 16384 B = 4096 uint32_t -> 128 uint32_t per thread (4 block_stores)
            const uint32_t my_base = kHistSlmOff + static_cast<uint32_t>(tid * 512);
            esimd::slm_block_store<uint32_t, 32>(my_base + 0u, z32);
            esimd::slm_block_store<uint32_t, 32>(my_base + 128u, z32);
            esimd::slm_block_store<uint32_t, 32>(my_base + 256u, z32);
            esimd::slm_block_store<uint32_t, 32>(my_base + 384u, z32);
        }
        esimd::barrier();

        constexpr float kInvSqrt128 = 0.08838834764831845f;
        constexpr esimd::properties props_ck{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};

        const uint32_t my_hist_base = kHistSlmOff + static_cast<uint32_t>(tid * 512);
        const int stride_b = total_wgs * kWg;
        for (int b = wg * kWg + tid; b < max_n_blocks; b += stride_b) {
            const bf16* ck = compressed_k + static_cast<size_t>(b) * 128u;
            esimd_simd<float, 32> kv0 = esimd::convert<float>(esimd::block_load<bf16, 32>(ck + 0, props_ck));
            esimd_simd<float, 32> kv1 = esimd::convert<float>(esimd::block_load<bf16, 32>(ck + 32, props_ck));
            esimd_simd<float, 32> kv2 = esimd::convert<float>(esimd::block_load<bf16, 32>(ck + 64, props_ck));
            esimd_simd<float, 32> kv3 = esimd::convert<float>(esimd::block_load<bf16, 32>(ck + 96, props_ck));

#pragma unroll
            for (int r = 0; r < kMaxRows; ++r) {
                if (r < rows && n_blocks_row[r] > block_topk && b < n_blocks_row[r]) {
                    const uint32_t q_base = static_cast<uint32_t>(r * 2048);
                    esimd_simd<float, 32> d0 = kv0 * esimd::slm_block_load<float, 32>(q_base + 0 * 512 + 0)
                                             + kv1 * esimd::slm_block_load<float, 32>(q_base + 0 * 512 + 128)
                                             + kv2 * esimd::slm_block_load<float, 32>(q_base + 0 * 512 + 256)
                                             + kv3 * esimd::slm_block_load<float, 32>(q_base + 0 * 512 + 384);
                    esimd_simd<float, 32> d1 = kv0 * esimd::slm_block_load<float, 32>(q_base + 1 * 512 + 0)
                                             + kv1 * esimd::slm_block_load<float, 32>(q_base + 1 * 512 + 128)
                                             + kv2 * esimd::slm_block_load<float, 32>(q_base + 1 * 512 + 256)
                                             + kv3 * esimd::slm_block_load<float, 32>(q_base + 1 * 512 + 384);
                    esimd_simd<float, 32> d2 = kv0 * esimd::slm_block_load<float, 32>(q_base + 2 * 512 + 0)
                                             + kv1 * esimd::slm_block_load<float, 32>(q_base + 2 * 512 + 128)
                                             + kv2 * esimd::slm_block_load<float, 32>(q_base + 2 * 512 + 256)
                                             + kv3 * esimd::slm_block_load<float, 32>(q_base + 2 * 512 + 384);
                    esimd_simd<float, 32> d3 = kv0 * esimd::slm_block_load<float, 32>(q_base + 3 * 512 + 0)
                                             + kv1 * esimd::slm_block_load<float, 32>(q_base + 3 * 512 + 128)
                                             + kv2 * esimd::slm_block_load<float, 32>(q_base + 3 * 512 + 256)
                                             + kv3 * esimd::slm_block_load<float, 32>(q_base + 3 * 512 + 384);
                    const float s0 = reduce_simd32(d0);
                    const float s1 = reduce_simd32(d1);
                    const float s2 = reduce_simd32(d2);
                    const float s3 = reduce_simd32(d3);
                    const float score = ((s0 > 0.0f ? s0 : 0.0f) + (s1 > 0.0f ? s1 : 0.0f) +
                                         (s2 > 0.0f ? s2 : 0.0f) + (s3 > 0.0f ? s3 : 0.0f)) * kInvSqrt128;
                    scores_buf[static_cast<size_t>(r) * score_stride + b] = score;
                    if (r == 0) {
                        esimd_simd<float, 1> sf_bc(score); uint32_t bits = sf_bc.bit_cast_view<uint32_t>()[0];
                        const uint32_t mag = bits & 0x7FFFFFFFu;
                        uint32_t ord = 0u;
                        if (!((mag & 0x7F800000u) == 0x7F800000u && (mag & 0x007FFFFFu) != 0u)) {
                            if (mag == 0u) bits = 0u;
                            ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                        }
                        const int hi12 = static_cast<int>(ord >> 20);
                        int bin = hi12 - 2951;
                        if (bin < 0) bin = 0;
                        else if (bin > 255) bin = 255;
                        const uint32_t off = my_hist_base + static_cast<uint32_t>(bin * 2);
                        const uint16_t cur = esimd::slm_scalar_load<uint16_t>(off);
                        esimd::slm_scalar_store<uint16_t>(off, static_cast<uint16_t>(cur + 1u));
                    }
                }
            }
        }
        esimd::barrier();

        // Reduce row 0 per-thread 256-bin hist -> wg_hist[0][wg][0..255] (each thread reduces 8 bins!).
        if (n_blocks_row[0] > block_topk) {
            esimd_simd<uint16_t, 8> out8(0u);
            const int b_base = tid * 8;
            for (int t = 0; t < kWg; ++t) {
                out8 += esimd::slm_block_load<uint16_t, 8>(kHistSlmOff + static_cast<uint32_t>(t * 512 + b_base * 2));
            }
            uint16_t* dst = wg_hist + static_cast<size_t>(wg) * kBins + b_base;
            esimd::block_store<uint16_t, 8>(dst, out8);
        }

        // For rows 1..rows-1 (batched decode): compute 256-bin hist from L2-hot scores_buf (491KB in L2 = ~3us!)
        for (int r = 1; r < rows; ++r) {
            if (n_blocks_row[r] <= block_topk) continue;
            esimd::barrier();
            esimd_simd<uint32_t, 32> z32(0u);
            esimd::slm_block_store<uint32_t, 32>(my_hist_base + 0u, z32);
            esimd::slm_block_store<uint32_t, 32>(my_hist_base + 128u, z32);
            esimd::slm_block_store<uint32_t, 32>(my_hist_base + 256u, z32);
            esimd::slm_block_store<uint32_t, 32>(my_hist_base + 384u, z32);
            const float* rsc = scores_buf + static_cast<size_t>(r) * score_stride;
            const int nb = n_blocks_row[r];
            for (int b = wg * kWg + tid; b < nb; b += stride_b) {
                esimd_simd<float, 1> sf_bc(rsc[b]); uint32_t bits = sf_bc.bit_cast_view<uint32_t>()[0];
                const uint32_t mag = bits & 0x7FFFFFFFu;
                uint32_t ord = 0u;
                if (!((mag & 0x7F800000u) == 0x7F800000u && (mag & 0x007FFFFFu) != 0u)) {
                    if (mag == 0u) bits = 0u;
                    ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                }
                const int hi12 = static_cast<int>(ord >> 20);
                int bin = hi12 - 2951;
                if (bin < 0) bin = 0;
                else if (bin > 255) bin = 255;
                const uint32_t off = my_hist_base + static_cast<uint32_t>(bin * 2);
                const uint16_t cur = esimd::slm_scalar_load<uint16_t>(off);
                esimd::slm_scalar_store<uint16_t>(off, static_cast<uint16_t>(cur + 1u));
            }
            esimd::barrier();
            esimd_simd<uint16_t, 8> out8(0u);
            const int b_base = tid * 8;
            for (int t = 0; t < kWg; ++t) {
                out8 += esimd::slm_block_load<uint16_t, 8>(kHistSlmOff + static_cast<uint32_t>(t * 512 + b_base * 2));
            }
            uint16_t* dst = wg_hist + (static_cast<size_t>(r) * total_wgs + wg) * kBins + b_base;
            esimd::block_store<uint16_t, 8>(dst, out8);
        }
    }
};

SYCL_ESIMD_FUNCTION inline uint32_t qsa_score_to_ord32_scalar(float score) {
    esimd_simd<float, 1> sf_bc(score); uint32_t bits = sf_bc.bit_cast_view<uint32_t>()[0];
    const uint32_t mag = bits & 0x7FFFFFFFu;
    if ((mag & 0x7F800000u) == 0x7F800000u && (mag & 0x007FFFFFu) != 0u) return 0u;
    if (mag == 0u) bits = 0u;
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 32> qsa_score_to_ord32_v32(esimd_simd<float, 32> sv) {
    esimd_simd<uint32_t, 32> bits = sv.template bit_cast_view<uint32_t>().read();
    esimd_simd<uint32_t, 32> mag = bits & uint32_t(0x7FFFFFFFu);
    auto is_nan = ((mag & uint32_t(0x7F800000u)) == uint32_t(0x7F800000u)) &
                  ((mag & uint32_t(0x007FFFFFu)) != uint32_t(0u));
    bits.merge(uint32_t(0u), mag == uint32_t(0u));
    esimd_simd<uint32_t, 32> ord = esimd::merge(
        esimd_simd<uint32_t, 32>(~bits),
        esimd_simd<uint32_t, 32>(bits ^ uint32_t(0x80000000u)),
        (bits & uint32_t(0x80000000u)) != uint32_t(0u));
    ord.merge(uint32_t(0u), is_nan);
    return ord;
}


// Fast Zero-Atomic 2-Pass SLM-Compacted ESIMD Radix Top-K Block Selector (1 WG x 64 threads per row).
// Sums 64 x 256 uint16 per-WG histograms (~32KB in L2) -> finds exact 12-bit-precision bucket ->
// 2 coalesced scans compact <=4096 candidates into SLM in strict ascending block_id order -> in-SLM finish!
struct EsimdQsaSelectTopKBlocksFastKernel {
    static constexpr int kWg = 64;
    static constexpr int kBins = 256;
    static constexpr int kSlmCap = 4096;

    static constexpr uint32_t kOrdOff    = 0u;     // 4096 * 4 = 16384 B (reused as slm_hist[256] during Step 1)
    static constexpr uint32_t kIdOff     = 16384u; // 4096 * 4 = 16384 B
    static constexpr uint32_t kBinSlmOff = 32768u; // 64*16*4  = 4096 B
    static constexpr uint32_t kMetaOff   = 36864u; // 16 * 4   = 64 B
    static constexpr uint32_t kCntGtOff  = 36928u; // 64 * 4   = 256 B
    static constexpr uint32_t kCntEqOff  = 37184u; // 64 * 4   = 256 B
    static constexpr uint32_t kOffOutOff = 37440u; // 64 * 4   = 256 B
    static constexpr uint32_t kTiesOff   = 37696u; // 64 * 4   = 256 B
    static constexpr uint32_t kCtrlOff   = 37952u; // 16 * 4   = 64 B
    static constexpr int kSlmBytes       = 38016;

    const float* scores_buf;
    const uint16_t* wg_hist;
    int32_t* active_blocks_out;
    const GraphControl* ctrl;
    int score_stride;
    int block_topk;
    int total_wgs;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int row = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());

        const int vis_len = ctrl[row].seq_len;
        const int n_blocks = vis_len >> 2;
        const int tail = vis_len & 3;
        const int selected = (n_blocks < block_topk) ? n_blocks : block_topk;
        const int out_stride = block_topk + 4;
        int32_t* out = active_blocks_out + static_cast<size_t>(row) * out_stride;

        if (tid < tail) out[selected + tid] = (n_blocks << 2) + tid;
        if (n_blocks <= block_topk) {
            for (int b = tid; b < n_blocks; b += kWg) out[b] = b;
            return;
        }

        // Step 1: Sum total_wgs x 256 uint16 histograms from L2 (each of 64 threads owns 4 bins!).
        const uint16_t* rh = wg_hist + static_cast<size_t>(row) * total_wgs * kBins;
        esimd_simd<uint32_t, 4> sum4(0u);
        const int b4 = tid * 4;
        for (int w = 0; w < total_wgs; ++w) {
            esimd_simd<uint16_t, 4> h4 = esimd::block_load<uint16_t, 4>(rh + static_cast<size_t>(w) * kBins + b4);
            sum4 += esimd::convert<uint32_t>(h4);
        }
        esimd::slm_block_store<uint32_t, 4>(kOrdOff + static_cast<uint32_t>(b4 * 4), sum4);
        esimd::barrier();

        if (tid == 0) {
            int acc = 0;
            int cutoff_bin = 0;
            int count_gt = 0;
            int count_eq = 0;
            for (int bin = 255; bin >= 0; --bin) {
                const int c = static_cast<int>(esimd::slm_scalar_load<uint32_t>(kOrdOff + static_cast<uint32_t>(bin * 4)));
                if (acc + c >= block_topk) {
                    cutoff_bin = bin;
                    count_gt = acc;
                    count_eq = c;
                    break;
                }
                acc += c;
            }
            esimd::slm_scalar_store<int32_t>(kCtrlOff + 0u, cutoff_bin);
            esimd::slm_scalar_store<int32_t>(kCtrlOff + 4u, count_gt);
            esimd::slm_scalar_store<int32_t>(kCtrlOff + 8u, count_eq);
        }
        esimd::barrier();

        const int cutoff_bin = esimd::slm_scalar_load<int32_t>(kCtrlOff + 0u);
        const int count_gt = esimd::slm_scalar_load<int32_t>(kCtrlOff + 4u);
        const int count_eq = esimd::slm_scalar_load<int32_t>(kCtrlOff + 8u);
        const int total_cand = count_gt + count_eq;

        // Exact lower bound on ord32 for cutoff_bin:
        //   bin == 0:        ord_min = 0x00000000u (all elements)
        //   bin in 1..254:   hi12 = bin + 2951 -> ord_min = (bin + 2951) << 20
        //   bin == 255:      hi12 >= 3206      -> ord_min = 3206u << 20
        const uint32_t ord_min = (cutoff_bin == 0)
            ? 0u
            : (static_cast<uint32_t>(cutoff_bin + 2951) << 20);
        const bool exact_12bit = (cutoff_bin >= 1 && cutoff_bin <= 254);

        const float* sc = scores_buf + static_cast<size_t>(row) * score_stride;
        const int per = (((n_blocks + kWg - 1) / kWg) + 31) & ~31;
        const int b_start = tid * per;
        const int b_end = std::min(n_blocks, b_start + per);

        // Step 2: Fast Path (total_cand <= 4096): 2 coalesced scans -> strict ascending SLM compaction!
        if (total_cand <= kSlmCap) {
            int my_cand = 0;
            int b = b_start;
            for (; b + 32 <= b_end; b += 32) {
                esimd_simd<float, 32> sv = esimd::block_load<float, 32>(sc + b);
                esimd_simd<uint32_t, 32> ord = qsa_score_to_ord32_v32(sv);
                my_cand += static_cast<int>(esimd::cbit(esimd::pack_mask(ord >= ord_min)));
            }
            for (; b < b_end; ++b) {
                if (qsa_score_to_ord32_scalar(sc[b]) >= ord_min) ++my_cand;
            }
            esimd::slm_scalar_store<int32_t>(kCntGtOff + static_cast<uint32_t>(tid * 4), my_cand);
            esimd::barrier();

            if (tid == 0) {
                int off = 0;
                for (int t = 0; t < kWg; ++t) {
                    const int c = esimd::slm_scalar_load<int32_t>(kCntGtOff + static_cast<uint32_t>(t * 4));
                    esimd::slm_scalar_store<int32_t>(kOffOutOff + static_cast<uint32_t>(t * 4), off);
                    off += c;
                }
                esimd::slm_scalar_store<int32_t>(kCtrlOff + 12u, off);
            }
            esimd::barrier();

            int dst = esimd::slm_scalar_load<int32_t>(kOffOutOff + static_cast<uint32_t>(tid * 4));
            const int M = esimd::slm_scalar_load<int32_t>(kCtrlOff + 12u);

            if (my_cand > 0) {
                if (count_eq == block_topk - count_gt) {
                    b = b_start;
                    for (; b + 32 <= b_end; b += 32) {
                        esimd_simd<float, 32> sv = esimd::block_load<float, 32>(sc + b);
                        esimd_simd<uint32_t, 32> ord = qsa_score_to_ord32_v32(sv);
                        uint32_t m = esimd::pack_mask(ord >= ord_min);
                        while (m != 0u) {
                            const uint32_t l = esimd::cbit((m & (0u - m)) - 1u);
                            m &= (m - 1u);
                            out[dst++] = b + static_cast<int>(l);
                        }
                    }
                    for (; b < b_end; ++b) {
                        if (qsa_score_to_ord32_scalar(sc[b]) >= ord_min) out[dst++] = b;
                    }
                } else {
                    b = b_start;
                    for (; b + 32 <= b_end; b += 32) {
                        esimd_simd<float, 32> sv = esimd::block_load<float, 32>(sc + b);
                        esimd_simd<uint32_t, 32> ord = qsa_score_to_ord32_v32(sv);
                        uint32_t m = esimd::pack_mask(ord >= ord_min);
                        while (m != 0u) {
                            const uint32_t l = esimd::cbit((m & (0u - m)) - 1u);
                            m &= (m - 1u);
                            esimd::slm_scalar_store<uint32_t>(kOrdOff + static_cast<uint32_t>(dst * 4), ord[l]);
                            esimd::slm_scalar_store<int32_t>(kIdOff + static_cast<uint32_t>(dst * 4), b + static_cast<int>(l));
                            ++dst;
                        }
                    }
                    for (; b < b_end; ++b) {
                        const uint32_t ord = qsa_score_to_ord32_scalar(sc[b]);
                        if (ord >= ord_min) {
                            esimd::slm_scalar_store<uint32_t>(kOrdOff + static_cast<uint32_t>(dst * 4), ord);
                            esimd::slm_scalar_store<int32_t>(kIdOff + static_cast<uint32_t>(dst * 4), b);
                            ++dst;
                        }
                    }
                }
            }
            if (count_eq == block_topk - count_gt) return;
            esimd::barrier();

            const int m_per = (M + kWg - 1) / kWg;
            const int m_start = tid * m_per;
            const int m_end = std::min(M, m_start + m_per);

            uint32_t prefix = exact_12bit ? ord_min : 0u;
            uint32_t pmask = exact_12bit ? 0xFFF00000u : 0u;
            int rank = exact_12bit ? (block_topk - count_gt) : block_topk;
            const int start_shift = exact_12bit ? 16 : 28;

            for (int shift = start_shift; shift >= 0; shift -= 4) {
                esimd_simd<uint32_t, 16> my_bins(0u);
                for (int i = m_start; i < m_end; ++i) {
                    const uint32_t ord = esimd::slm_scalar_load<uint32_t>(kOrdOff + static_cast<uint32_t>(i * 4));
                    if ((ord & pmask) == prefix) {
                        const uint32_t bin = (ord >> static_cast<uint32_t>(shift)) & 0xFu;
                        my_bins[bin] = my_bins[bin] + 1u;
                    }
                }
                esimd::slm_block_store<uint32_t, 16>(kBinSlmOff + static_cast<uint32_t>(tid * 64), my_bins);
                esimd::barrier();
                if (tid < 16) {
                    uint32_t sum = 0u;
                    for (int t = 0; t < kWg; ++t) {
                        sum += esimd::slm_scalar_load<uint32_t>(kBinSlmOff + static_cast<uint32_t>((t * 16 + tid) * 4));
                    }
                    esimd::slm_scalar_store<uint32_t>(kMetaOff + static_cast<uint32_t>(tid * 4), sum);
                }
                esimd::barrier();
                esimd_simd<uint32_t, 16> wg_bins = esimd::slm_block_load<uint32_t, 16>(kMetaOff);
                int acc = 0;
                uint32_t digit = 0u;
                for (int bin = 15; bin >= 0; --bin) {
                    const int c = static_cast<int>(wg_bins[bin]);
                    if (acc + c >= rank) { digit = static_cast<uint32_t>(bin); rank -= acc; break; }
                    acc += c;
                }
                prefix |= (digit << static_cast<uint32_t>(shift));
                pmask |= (0xFu << static_cast<uint32_t>(shift));
                esimd::barrier();
            }

            int my_gt = 0, my_eq = 0;
            for (int i = m_start; i < m_end; ++i) {
                const uint32_t ord = esimd::slm_scalar_load<uint32_t>(kOrdOff + static_cast<uint32_t>(i * 4));
                if (ord > prefix) ++my_gt;
                else if (ord == prefix) ++my_eq;
            }
            esimd::slm_scalar_store<int32_t>(kCntGtOff + static_cast<uint32_t>(tid * 4), my_gt);
            esimd::slm_scalar_store<int32_t>(kCntEqOff + static_cast<uint32_t>(tid * 4), my_eq);
            esimd::barrier();

            if (tid == 0) {
                int eq_before = 0;
                int out_off = 0;
                for (int t = 0; t < kWg; ++t) {
                    const int cg = esimd::slm_scalar_load<int32_t>(kCntGtOff + static_cast<uint32_t>(t * 4));
                    const int ce = esimd::slm_scalar_load<int32_t>(kCntEqOff + static_cast<uint32_t>(t * 4));
                    const int rem_eq = rank - eq_before;
                    const int ties = (rem_eq <= 0) ? 0 : (ce < rem_eq ? ce : rem_eq);
                    esimd::slm_scalar_store<int32_t>(kTiesOff + static_cast<uint32_t>(t * 4), ties);
                    esimd::slm_scalar_store<int32_t>(kOffOutOff + static_cast<uint32_t>(t * 4), out_off);
                    eq_before += ce;
                    out_off += cg + ties;
                }
            }
            esimd::barrier();

            int ties = esimd::slm_scalar_load<int32_t>(kTiesOff + static_cast<uint32_t>(tid * 4));
            int off = esimd::slm_scalar_load<int32_t>(kOffOutOff + static_cast<uint32_t>(tid * 4));
            if (my_gt == 0 && ties == 0) return;

            for (int i = m_start; i < m_end; ++i) {
                const uint32_t ord = esimd::slm_scalar_load<uint32_t>(kOrdOff + static_cast<uint32_t>(i * 4));
                if (ord > prefix) {
                    out[off++] = esimd::slm_scalar_load<int32_t>(kIdOff + static_cast<uint32_t>(i * 4));
                } else if (ord == prefix && ties > 0) {
                    out[off++] = esimd::slm_scalar_load<int32_t>(kIdOff + static_cast<uint32_t>(i * 4));
                    --ties;
                }
            }
            return;
        }

        // Exact Fallback (>4096 candidates, e.g., all-equal scores).
        uint32_t prefix = exact_12bit ? ord_min : 0u;
        uint32_t pmask = exact_12bit ? 0xFFF00000u : 0u;
        int rank = exact_12bit ? (block_topk - count_gt) : block_topk;
        const int start_shift = exact_12bit ? 16 : 28;

        for (int shift = start_shift; shift >= 0; shift -= 4) {
            esimd_simd<uint32_t, 16> my_bins(0u);
            int b = b_start;
            for (; b + 32 <= b_end; b += 32) {
                esimd_simd<float, 32> sv = esimd::block_load<float, 32>(sc + b);
                esimd_simd<uint32_t, 32> ord = qsa_score_to_ord32_v32(sv);
                const uint32_t am = esimd::pack_mask((ord & pmask) == prefix);
                if (am != 0u) {
                    esimd_simd<uint32_t, 32> nib = (ord >> static_cast<uint32_t>(shift)) & uint32_t(0xFu);
                    esimd_simd<uint32_t, 16> bm;
#pragma unroll
                    for (int bin = 0; bin < 16; ++bin) {
                        bm[bin] = esimd::pack_mask(nib == static_cast<uint32_t>(bin)) & am;
                    }
                    my_bins += esimd::cbit(bm);
                }
            }
            for (; b < b_end; ++b) {
                const uint32_t ord = qsa_score_to_ord32_scalar(sc[b]);
                if ((ord & pmask) == prefix) {
                    const uint32_t bin = (ord >> static_cast<uint32_t>(shift)) & 0xFu;
                    my_bins[bin] = my_bins[bin] + 1u;
                }
            }
            esimd::slm_block_store<uint32_t, 16>(kBinSlmOff + static_cast<uint32_t>(tid * 64), my_bins);
            esimd::barrier();
            if (tid < 16) {
                uint32_t sum = 0u;
                for (int t = 0; t < kWg; ++t) {
                    sum += esimd::slm_scalar_load<uint32_t>(kBinSlmOff + static_cast<uint32_t>((t * 16 + tid) * 4));
                }
                esimd::slm_scalar_store<uint32_t>(kMetaOff + static_cast<uint32_t>(tid * 4), sum);
            }
            esimd::barrier();
            esimd_simd<uint32_t, 16> wg_bins = esimd::slm_block_load<uint32_t, 16>(kMetaOff);
            int acc = 0;
            uint32_t digit = 0u;
            for (int bin = 15; bin >= 0; --bin) {
                const int c = static_cast<int>(wg_bins[bin]);
                if (acc + c >= rank) { digit = static_cast<uint32_t>(bin); rank -= acc; break; }
                acc += c;
            }
            prefix |= (digit << static_cast<uint32_t>(shift));
            pmask |= (0xFu << static_cast<uint32_t>(shift));
            esimd::barrier();
        }

        int my_gt = 0, my_eq = 0;
        int b = b_start;
        for (; b + 32 <= b_end; b += 32) {
            esimd_simd<float, 32> sv = esimd::block_load<float, 32>(sc + b);
            esimd_simd<uint32_t, 32> ord = qsa_score_to_ord32_v32(sv);
            my_gt += static_cast<int>(esimd::cbit(esimd::pack_mask(ord > prefix)));
            my_eq += static_cast<int>(esimd::cbit(esimd::pack_mask(ord == prefix)));
        }
        for (; b < b_end; ++b) {
            const uint32_t ord = qsa_score_to_ord32_scalar(sc[b]);
            if (ord > prefix) ++my_gt;
            else if (ord == prefix) ++my_eq;
        }
        esimd::slm_scalar_store<int32_t>(kCntGtOff + static_cast<uint32_t>(tid * 4), my_gt);
        esimd::slm_scalar_store<int32_t>(kCntEqOff + static_cast<uint32_t>(tid * 4), my_eq);
        esimd::barrier();

        if (tid == 0) {
            int eq_before = 0;
            int out_off = 0;
            for (int t = 0; t < kWg; ++t) {
                const int cg = esimd::slm_scalar_load<int32_t>(kCntGtOff + static_cast<uint32_t>(t * 4));
                const int ce = esimd::slm_scalar_load<int32_t>(kCntEqOff + static_cast<uint32_t>(t * 4));
                const int rem_eq = rank - eq_before;
                const int ties = (rem_eq <= 0) ? 0 : (ce < rem_eq ? ce : rem_eq);
                esimd::slm_scalar_store<int32_t>(kTiesOff + static_cast<uint32_t>(t * 4), ties);
                esimd::slm_scalar_store<int32_t>(kOffOutOff + static_cast<uint32_t>(t * 4), out_off);
                eq_before += ce;
                out_off += cg + ties;
            }
        }
        esimd::barrier();

        int ties = esimd::slm_scalar_load<int32_t>(kTiesOff + static_cast<uint32_t>(tid * 4));
        int off = esimd::slm_scalar_load<int32_t>(kOffOutOff + static_cast<uint32_t>(tid * 4));
        if (my_gt == 0 && ties == 0) return;

        b = b_start;
        for (; b + 32 <= b_end; b += 32) {
            esimd_simd<float, 32> sv = esimd::block_load<float, 32>(sc + b);
            esimd_simd<uint32_t, 32> ord = qsa_score_to_ord32_v32(sv);
            const uint32_t gt_m = esimd::pack_mask(ord > prefix);
            const uint32_t eq_m = (ties > 0) ? esimd::pack_mask(ord == prefix) : 0u;
            if ((gt_m | eq_m) != 0u) {
                for (int l = 0; l < 32; ++l) {
                    const uint32_t bit = 1u << l;
                    if ((gt_m & bit) != 0u) out[off++] = b + l;
                    else if ((eq_m & bit) != 0u && ties > 0) { out[off++] = b + l; --ties; }
                }
            }
        }
        for (; b < b_end; ++b) {
            const uint32_t ord = qsa_score_to_ord32_scalar(sc[b]);
            if (ord > prefix) out[off++] = b;
            else if (ord == prefix && ties > 0) { out[off++] = b; --ties; }
        }
    }
};

} // namespace

std::string append_qsa_prepare_q_compress_k_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* indexer_qk_or_k,
    const bf16* q_norm_w, const bf16* k_norm_w,
    bf16* indexer_k, bf16* compressed_k, bf16* q_out,
    const GraphControl* d_ctrl,
    int rows, float theta, bool tail_only) {
    if (!indexer_qk_or_k || !k_norm_w || !indexer_k || !compressed_k || !d_ctrl || rows < 1 || rows > 4) {
        throw AurexException("append_qsa_prepare_q_compress_k_ctrl_l0: invalid args");
    }
    const int tail_i = tail_only ? 1 : 0;
    if (q_out != nullptr) {
        if (!q_norm_w) throw AurexException("append_qsa_prepare_q_compress_k_ctrl_l0: q_out requires q_norm_w");
        using K = EsimdQsaPrepareQCompressKKernel;
        if (false) ctx.sycl_queue().parallel_for(sycl::nd_range<1>(K::kWg, K::kWg), K{nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,0,0.0f,0});
        const std::string key = "esimd_qsa_prepare_q_compress_k";
        ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 10).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(indexer_qk_or_k), &indexer_qk_or_k), "qsa_pc a0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(q_norm_w), &q_norm_w), "qsa_pc a1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(k_norm_w), &k_norm_w), "qsa_pc a2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(indexer_k), &indexer_k), "qsa_pc a3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(compressed_k), &compressed_k), "qsa_pc a4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(q_out), &q_out), "qsa_pc a5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(d_ctrl), &d_ctrl), "qsa_pc a6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(rows), &rows), "qsa_pc a7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(theta), &theta), "qsa_pc a8");
        ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(tail_i), &tail_i), "qsa_pc a9");
        ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(qsa_pc)");
        ze_group_count_t gc{1, 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &gc, nullptr, 0, nullptr), "append(qsa_pc)");
        return key;
    }
    using K = EsimdQsaCacheCompressKOnlyKernel;
    if (false) ctx.sycl_queue().parallel_for(sycl::nd_range<1>(K::kWg, K::kWg), K{nullptr,nullptr,nullptr,nullptr,nullptr,0,0.0f,0});
    const std::string key = "esimd_qsa_cache_compress_k_only";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 8).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(indexer_qk_or_k), &indexer_qk_or_k), "qsa_kc a0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(k_norm_w), &k_norm_w), "qsa_kc a1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(indexer_k), &indexer_k), "qsa_kc a2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(compressed_k), &compressed_k), "qsa_kc a3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(d_ctrl), &d_ctrl), "qsa_kc a4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(rows), &rows), "qsa_kc a5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(theta), &theta), "qsa_kc a6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(tail_i), &tail_i), "qsa_kc a7");
    ze_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "setGroupSize(qsa_kc)");
    ze_group_count_t gc{1, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &gc, nullptr, 0, nullptr), "append(qsa_kc)");
    return key;
}

std::string append_qsa_score_and_select_blocks_ctrl_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* indexer_q, const bf16* compressed_k,
    float* scores_buf, int32_t* active_blocks_out,
    const GraphControl* d_ctrl,
    int rows, int score_stride, int block_topk) {
    if (!indexer_q || !compressed_k || !scores_buf || !active_blocks_out || !d_ctrl ||
        rows < 1 || rows > 4 || score_stride <= 0 || block_topk <= 0) {
        throw AurexException("append_qsa_score_and_select_blocks_ctrl_l0: invalid args");
    }
    const int total_wgs = 64;
    constexpr int kBins = EsimdQsaScoreHistCompressedKKernel::kBins;
    const size_t hist_bytes = static_cast<size_t>(rows) * static_cast<size_t>(total_wgs) *
                              static_cast<size_t>(kBins) * sizeof(uint16_t);
    uint16_t* wg_hist = static_cast<uint16_t*>(ctx.scratch_buffer(hist_bytes));

    using K1 = EsimdQsaScoreHistCompressedKKernel;
    if (false) ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(K1::kWg, K1::kWg),
        K1{nullptr, nullptr, nullptr, nullptr, nullptr, 1, 0, 0, 1});
    ze_kernel_handle_t zk1 = ctx.kernel_registry().get_or_load<K1>(ctx, "esimd_qsa_score_hist256_compressed_k", 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk1, 0, sizeof(indexer_q), &indexer_q), "qsa_sc a0");
    ze_check(zeKernelSetArgumentValue(zk1, 1, sizeof(compressed_k), &compressed_k), "qsa_sc a1");
    ze_check(zeKernelSetArgumentValue(zk1, 2, sizeof(scores_buf), &scores_buf), "qsa_sc a2");
    ze_check(zeKernelSetArgumentValue(zk1, 3, sizeof(wg_hist), &wg_hist), "qsa_sc a3");
    ze_check(zeKernelSetArgumentValue(zk1, 4, sizeof(d_ctrl), &d_ctrl), "qsa_sc a4");
    ze_check(zeKernelSetArgumentValue(zk1, 5, sizeof(rows), &rows), "qsa_sc a5");
    ze_check(zeKernelSetArgumentValue(zk1, 6, sizeof(score_stride), &score_stride), "qsa_sc a6");
    ze_check(zeKernelSetArgumentValue(zk1, 7, sizeof(block_topk), &block_topk), "qsa_sc a7");
    ze_check(zeKernelSetArgumentValue(zk1, 8, sizeof(total_wgs), &total_wgs), "qsa_sc a8");
    ze_check(zeKernelSetGroupSize(zk1, K1::kWg, 1, 1), "setGroupSize(qsa_sc)");
    ze_group_count_t gc1{static_cast<uint32_t>(total_wgs), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk1, &gc1, nullptr, 0, nullptr), "append(qsa_sc)");
    ze_check(zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr), "barrier(qsa_sc)");

    using K2 = EsimdQsaSelectTopKBlocksFastKernel;
    if (false) ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(K2::kWg, K2::kWg),
        K2{nullptr, nullptr, nullptr, nullptr, 0, 0, 1});
    ze_kernel_handle_t zk2 = ctx.kernel_registry().get_or_load<K2>(ctx, "esimd_qsa_select_topk256_blocks", 7).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk2, 0, sizeof(scores_buf), &scores_buf), "qsa_sel a0");
    ze_check(zeKernelSetArgumentValue(zk2, 1, sizeof(wg_hist), &wg_hist), "qsa_sel a1");
    ze_check(zeKernelSetArgumentValue(zk2, 2, sizeof(active_blocks_out), &active_blocks_out), "qsa_sel a2");
    ze_check(zeKernelSetArgumentValue(zk2, 3, sizeof(d_ctrl), &d_ctrl), "qsa_sel a3");
    ze_check(zeKernelSetArgumentValue(zk2, 4, sizeof(score_stride), &score_stride), "qsa_sel a4");
    ze_check(zeKernelSetArgumentValue(zk2, 5, sizeof(block_topk), &block_topk), "qsa_sel a5");
    ze_check(zeKernelSetArgumentValue(zk2, 6, sizeof(total_wgs), &total_wgs), "qsa_sel a6");
    ze_check(zeKernelSetGroupSize(zk2, K2::kWg, 1, 1), "setGroupSize(qsa_sel)");
    ze_group_count_t gc2{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk2, &gc2, nullptr, 0, nullptr), "append(qsa_sel)");
    return "esimd_qsa_score_and_select_blocks_fast";
}

} // namespace detail

} // namespace aurex
