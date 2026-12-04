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
// RowsPerWG = 2, KSplit = 8 -> 16 threads/WG. For total_rows = 324 -> 162 WGs (2592 HW threads).
// Reads 128B (64 bf16) per step with double-buffered weight prefetch and L1-cached N.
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
        const int total_blks = k_dim >> 6; // k_dim / 64
        const int b_per_t = (total_blks + kKSplit - 1) / kKSplit;
        const int b_start = k_tid * b_per_t;
        const int b_end = std::min(total_blks, b_start + b_per_t);

        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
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

            esimd_simd<bf16, 64> w_cur = esimd::block_load<bf16, 64>(w_row + (b_start << 6), props_w64);
            for (int b = b_start; b < b_end; ++b) {
                esimd_simd<bf16, 64> w_nxt;
                if (b + 1 < b_end) {
                    w_nxt = esimd::block_load<bf16, 64>(w_row + ((b + 1) << 6), props_w64);
                }
                const esimd_simd<float, 32> w_lo = esimd::convert<float>(w_cur.template select<32, 1>(0).read());
                const esimd_simd<float, 32> w_hi = esimd::convert<float>(w_cur.template select<32, 1>(32).read());
                const int k_off = b << 6;
#pragma unroll
                for (int r = 0; r < StaticRows; ++r) {
                    esimd_simd<bf16, 64> x_cur = esimd::block_load<bf16, 64>(
                        N + static_cast<size_t>(r) * k_dim + k_off, props_x64);
                    acc[r] += w_lo * esimd::convert<float>(x_cur.template select<32, 1>(0).read());
                    acc[r] += w_hi * esimd::convert<float>(x_cur.template select<32, 1>(32).read());
                }
                if (b + 1 < b_end) w_cur = w_nxt;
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
// 1 thread per output dim d (zero SLM, zero barriers). Keeps act[r, 0..Lowrank-1] in GRF (kChunks x 64 bf16).
template <int StaticRows, int Lowrank>
struct EsimdHcDecodeUpMixKernel {
    static constexpr int kWg = 16;
    static constexpr int kLowrank = Lowrank;
    static constexpr int kChunks = Lowrank / 64;
    static constexpr int kGroups = 4;

    const bf16* act;
    const bf16* w_up;
    const bf16* N;
    bf16* x;
    int group_dim;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int d = static_cast<int>(it.get_global_linear_id());
        if (d >= group_dim) return;

        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_a16{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        // Load act[r, 0..kLowrank-1] once into registers (kChunks x 64 bf16 per row).
        esimd_simd<bf16, 64> a_chunks[StaticRows][kChunks];
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            const bf16* a_row = act + static_cast<size_t>(r) * kLowrank;
#pragma unroll
            for (int c = 0; c < kChunks; ++c) {
                a_chunks[r][c] = esimd::block_load<bf16, 64>(a_row + c * 64, props_a16);
            }
        }

        float mixed[StaticRows];
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) mixed[r] = 0.0f;

        const size_t n_row_stride = static_cast<size_t>(kGroups) * group_dim;
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            const size_t w_row_idx = static_cast<size_t>(g) * group_dim + d;
            const bf16* w_row = w_up + w_row_idx * kLowrank;
            esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

            esimd_simd<bf16, 64> w_cur = esimd::block_load<bf16, 64>(w_row, props_w64);
#pragma unroll
            for (int c = 0; c < kChunks; ++c) {
                esimd_simd<bf16, 64> w_nxt;
                if (c < kChunks - 1) {
                    w_nxt = esimd::block_load<bf16, 64>(w_row + (c + 1) * 64, props_w64);
                }
                const esimd_simd<float, 32> w_lo = esimd::convert<float>(w_cur.template select<32, 1>(0).read());
                const esimd_simd<float, 32> w_hi = esimd::convert<float>(w_cur.template select<32, 1>(32).read());
#pragma unroll
                for (int r = 0; r < StaticRows; ++r) {
                    acc[r] += w_lo * esimd::convert<float>(a_chunks[r][c].template select<32, 1>(0).read());
                    acc[r] += w_hi * esimd::convert<float>(a_chunks[r][c].template select<32, 1>(32).read());
                }
                if (c < kChunks - 1) w_cur = w_nxt;
            }

#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                const float dot = reduce_simd32(acc[r]);
                const float u = static_cast<float>(bf16(dot));
                const float m = static_cast<float>(bf16(1.0f / (1.0f + esimd::exp(-u))));
                mixed[r] += m * static_cast<float>(N[static_cast<size_t>(r) * n_row_stride + w_row_idx]);
            }
        }

#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            x[static_cast<size_t>(r) * group_dim + d] = bf16(mixed[r] * 0.25f);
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
        if (qmap_src) {
            for (int i = lid * 16; i < 256; i += kWg * 16) {
                esimd_simd<float, 16> v = esimd::block_load<float, 16>(qmap_src + i);
                esimd::slm_block_store<float, 16>(static_cast<uint32_t>(kNestedQmapSlmOff + i * 4), v);
            }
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
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_x64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<float, 32> g_acc(0.0f);
        esimd_simd<float, 32> u_acc(0.0f);

        const int total_blks = hidden >> 8; // hidden / 256 (e.g., 2560 / 256 = 10)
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

            auto process_256 = [&](esimd_simd<uint8_t, 128>& gwb,
                                   esimd_simd<uint8_t, 128>& uwb,
                                   int k_base,
                                   esimd_simd<float, 4>& gscv,
                                   esimd_simd<float, 4>& uscv) SYCL_ESIMD_FUNCTION {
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
        if (qmap_src && lid < 16) {
            esimd_simd<float, 16> v = esimd::block_load<float, 16>(qmap_src + lid * 16);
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
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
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

// Single-pass GRF-resident GDN decode for head_dim=128, kernel=4, conv_rows=3.
// 1 WG per v_head, 16 threads/WG, each thread owns 8 contiguous V columns (32B coalesced load/store).
// Keeps all 128x8 floats of S in GRF (128 GRFs under grf_size<256>, 0 spill), cutting S traffic by 33%.
// ESIMD L2-Resident 2-Pass Gated DeltaNet Decode (head_dim=128, kernel=4, conv_rows=3).
// 32 threads/head x 4 cols = 512B/row coalesced, 48 heads x 32 = 1536 HW threads under 128-GRF
// (~24 GRFs/thread, 0 B spill, 0 B priv). Per-layer state S[48,128,128] is only 3.0 MB << 16 MB
// A770 L2 cache, so Pass 2 hits L2 at >1.5 TB/s with 4-way batched streaming loads/stores.
template <bool SigmoidGate>
struct EsimdGdnDecodeBf16Kernel {
    static constexpr int kD = 128;
    static constexpr int kWg = 32;
    static constexpr int kVCols = 4;
    static constexpr int kQOff = 0;         // 128 * 4 = 512 B
    static constexpr int kKOff = 512;       // 128 * 4 = 512 B
    static constexpr int kRedOff = 1024;    // 32 * 4  = 128 B (q_sq)
    static constexpr int kRedKOff = 1152;   // 32 * 4  = 128 B (k_sq)
    static constexpr int kSlmBytes = 1280;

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
        const int c0 = tid * kVCols;

        const int group_size = v_heads / q_heads;
        const int hk = hv / group_size;
        const int q_dim = q_heads * kD;
        const int v_dim = v_heads * kD;
        const int qkv_dim = 2 * q_dim + v_dim;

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
        auto sigmoid4 = [](esimd_simd<float, 4> x) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
            return 1.0f / (1.0f + esimd::exp(-x));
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
            const esimd_simd<float, 4> v = t0 * w0 + t1 * w1 + t2 * w2 + t3 * w3;
            return silu4(v);
        };

        const esimd_simd<float, 4> q4 = conv4(hk * kD + c0);
        const esimd_simd<float, 4> k4 = conv4(q_dim + hk * kD + c0);
        const esimd_simd<float, 4> v_reg = conv4(2 * q_dim + hv * kD + c0);
        const esimd_simd<float, 4> z_reg = esimd::convert<float>(
            esimd::block_load<bf16, 4>(linear_all + qkv_dim + hv * kD + c0));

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

        const bf16* a_ptr = linear_all + qkv_dim + v_dim;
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

        const float* s_in_base = (state_in ? state_in : state) + static_cast<size_t>(hv) * kD * kD + c0;
        float* s_out_base = state + static_cast<size_t>(hv) * kD * kD + c0;
        esimd_simd<float, 4> acc(0.0f);

        // Pass 1: 4-way batched coalesced read (populates L1/L2 for Pass 2).
        for (int row = 0; row < kD; row += 16) {
            esimd_simd<float, 16> k16 = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(kKOff + row * 4));
            k16 *= decay;
#pragma unroll
            for (int g = 0; g < 16; g += 4) {
                const esimd_simd<float, 4> r0 = esimd::block_load<float, 4>(s_in_base + static_cast<size_t>(row + g + 0) * kD, props_s_ld);
                const esimd_simd<float, 4> r1 = esimd::block_load<float, 4>(s_in_base + static_cast<size_t>(row + g + 1) * kD, props_s_ld);
                const esimd_simd<float, 4> r2 = esimd::block_load<float, 4>(s_in_base + static_cast<size_t>(row + g + 2) * kD, props_s_ld);
                const esimd_simd<float, 4> r3 = esimd::block_load<float, 4>(s_in_base + static_cast<size_t>(row + g + 3) * kD, props_s_ld);
                acc += r0 * float(k16[g + 0]);
                acc += r1 * float(k16[g + 1]);
                acc += r2 * float(k16[g + 2]);
                acc += r3 * float(k16[g + 3]);
            }
        }

        const esimd_simd<float, 4> dval = (v_reg - acc) * beta;
        esimd_simd<float, 4> out_v(0.0f);

        // Pass 2: L2-hit read + decay/delta update + coalesced store + query dot.
        for (int row = 0; row < kD; row += 16) {
            esimd_simd<float, 16> k16 = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(kKOff + row * 4));
            esimd_simd<float, 16> q16 = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(kQOff + row * 4));
#pragma unroll
            for (int g = 0; g < 16; g += 4) {
                const esimd_simd<float, 4> r0 = esimd::block_load<float, 4>(s_in_base + static_cast<size_t>(row + g + 0) * kD, props_s_ld) * decay + float(k16[g + 0]) * dval;
                const esimd_simd<float, 4> r1 = esimd::block_load<float, 4>(s_in_base + static_cast<size_t>(row + g + 1) * kD, props_s_ld) * decay + float(k16[g + 1]) * dval;
                const esimd_simd<float, 4> r2 = esimd::block_load<float, 4>(s_in_base + static_cast<size_t>(row + g + 2) * kD, props_s_ld) * decay + float(k16[g + 2]) * dval;
                const esimd_simd<float, 4> r3 = esimd::block_load<float, 4>(s_in_base + static_cast<size_t>(row + g + 3) * kD, props_s_ld) * decay + float(k16[g + 3]) * dval;
                esimd::block_store<float, 4>(s_out_base + static_cast<size_t>(row + g + 0) * kD, r0, props_s_st);
                esimd::block_store<float, 4>(s_out_base + static_cast<size_t>(row + g + 1) * kD, r1, props_s_st);
                esimd::block_store<float, 4>(s_out_base + static_cast<size_t>(row + g + 2) * kD, r2, props_s_st);
                esimd::block_store<float, 4>(s_out_base + static_cast<size_t>(row + g + 3) * kD, r3, props_s_st);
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
        esimd::block_store<bf16, 4>(out + hv * kD + c0, esimd::convert<bf16>(n * gate));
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

// Fused 2-step sequential ESIMD GDN decode (for MTP rows=2 verify windows).
// Reads S from VRAM once, executes step 0 and step 1 in L2, and writes S back once.
template <bool SigmoidGate>
struct EsimdGdnDecode2StepBf16Kernel {
    static constexpr int kD = 128;
    static constexpr int kWg = 32;
    static constexpr int kVCols = 4;
    static constexpr int kQ0Off = 0;       // 512 B
    static constexpr int kK0Off = 512;     // 512 B
    static constexpr int kQ1Off = 1024;    // 512 B
    static constexpr int kK1Off = 1536;    // 512 B
    static constexpr int kRed0Off = 2048;  // 128 B
    static constexpr int kRed1Off = 2176;  // 128 B
    static constexpr int kRed2Off = 2304;  // 128 B
    static constexpr int kRed3Off = 2432;  // 128 B
    static constexpr int kSlmBytes = 2560;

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
        const int c0 = tid * kVCols;

        const int group_size = v_heads / q_heads;
        const int hk = hv / group_size;
        const int q_dim = q_heads * kD;
        const int v_dim = v_heads * kD;
        const int qkv_dim = 2 * q_dim + v_dim;
        const int linear_stride = qkv_dim + v_dim + 2 * v_heads;
        const bf16* lin0 = linear_all;
        const bf16* lin1 = linear_all + linear_stride;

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
        auto sigmoid4 = [](esimd_simd<float, 4> x) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
            return 1.0f / (1.0f + esimd::exp(-x));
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

        esimd_simd<float, 4> q0, q1, k0, k1, v0, v1;
        conv4_2step(hk * kD + c0, q0, q1);
        conv4_2step(q_dim + hk * kD + c0, k0, k1);
        conv4_2step(2 * q_dim + hv * kD + c0, v0, v1);

        esimd::slm_scalar_store<float>(static_cast<uint32_t>(kRed0Off + tid * 4), reduce4(q0 * q0));
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(kRed1Off + tid * 4), reduce4(k0 * k0));
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(kRed2Off + tid * 4), reduce4(q1 * q1));
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(kRed3Off + tid * 4), reduce4(k1 * k1));
        esimd::barrier();

        const float q0_scale = 1.0f / esimd::sqrt(reduce_simd32(esimd::slm_block_load<float, 32>(kRed0Off)) + eps);
        const float k0_scale = 1.0f / esimd::sqrt(reduce_simd32(esimd::slm_block_load<float, 32>(kRed1Off)) + eps);
        const float q1_scale = 1.0f / esimd::sqrt(reduce_simd32(esimd::slm_block_load<float, 32>(kRed2Off)) + eps);
        const float k1_scale = 1.0f / esimd::sqrt(reduce_simd32(esimd::slm_block_load<float, 32>(kRed3Off)) + eps);

        esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kQ0Off + c0 * 4), q0 * q0_scale);
        esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kK0Off + c0 * 4), k0 * k0_scale);
        esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kQ1Off + c0 * 4), q1 * q1_scale);
        esimd::slm_block_store<float, 4>(static_cast<uint32_t>(kK1Off + c0 * 4), k1 * k1_scale);
        esimd::barrier();

        const float neg_exp_a = -esimd::exp(a_log[hv]);
        const float dtb = static_cast<float>(dt_bias[hv]);

        const bf16* a0_ptr = lin0 + qkv_dim + v_dim;
        const float beta0 = 1.0f / (1.0f + esimd::exp(-static_cast<float>((a0_ptr + v_heads)[hv])));
        const float decay0 = esimd::exp(esimd_softplus_scalar(static_cast<float>(a0_ptr[hv]) + dtb) * neg_exp_a);

        const bf16* a1_ptr = lin1 + qkv_dim + v_dim;
        const float beta1 = 1.0f / (1.0f + esimd::exp(-static_cast<float>((a1_ptr + v_heads)[hv])));
        const float decay1 = esimd::exp(esimd_softplus_scalar(static_cast<float>(a1_ptr[hv]) + dtb) * neg_exp_a);
        const float decay01 = decay0 * decay1;

        constexpr esimd::properties props_s_ld{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_s_st{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};

        const float* s_in_base = (state_in ? state_in : state) + static_cast<size_t>(hv) * kD * kD + c0;
        float* s_out_base = state + static_cast<size_t>(hv) * kD * kD + c0;

        // Pass 1 (WY-form): Single VRAM read of S0 populates L2 and accumulates
        //   acc0     = d0      * (k0^T S0)
        //   out0_raw = d0      * (q0^T S0)
        //   acc1_raw = (d0*d1) * (k1^T S0)
        // plus scalar inner products dot_q0_k0 = q0^T k0 and dot_k1_k0 = k1^T k0.
        esimd_simd<float, 4> acc0(0.0f);
        esimd_simd<float, 4> out0_raw(0.0f);
        esimd_simd<float, 4> acc1_raw(0.0f);
        float dot_q0_k0 = 0.0f;
        float dot_k1_k0 = 0.0f;
        for (int row = 0; row < kD; row += 16) {
            const esimd_simd<float, 16> k0_16 = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(kK0Off + row * 4));
            const esimd_simd<float, 16> q0_16 = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(kQ0Off + row * 4));
            const esimd_simd<float, 16> k1_16 = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(kK1Off + row * 4));
            dot_q0_k0 += reduce_simd16(q0_16 * k0_16);
            dot_k1_k0 += reduce_simd16(k1_16 * k0_16);
            const esimd_simd<float, 16> k0_d = k0_16 * decay0;
            const esimd_simd<float, 16> q0_d = q0_16 * decay0;
            const esimd_simd<float, 16> k1_d = k1_16 * decay01;
#pragma unroll
            for (int g = 0; g < 16; g += 4) {
                const esimd_simd<float, 4> r0 = esimd::block_load<float, 4>(s_in_base + static_cast<size_t>(row + g + 0) * kD, props_s_ld);
                const esimd_simd<float, 4> r1 = esimd::block_load<float, 4>(s_in_base + static_cast<size_t>(row + g + 1) * kD, props_s_ld);
                const esimd_simd<float, 4> r2 = esimd::block_load<float, 4>(s_in_base + static_cast<size_t>(row + g + 2) * kD, props_s_ld);
                const esimd_simd<float, 4> r3 = esimd::block_load<float, 4>(s_in_base + static_cast<size_t>(row + g + 3) * kD, props_s_ld);
                acc0     += r0 * float(k0_d[g + 0]) + r1 * float(k0_d[g + 1]) + r2 * float(k0_d[g + 2]) + r3 * float(k0_d[g + 3]);
                out0_raw += r0 * float(q0_d[g + 0]) + r1 * float(q0_d[g + 1]) + r2 * float(q0_d[g + 2]) + r3 * float(q0_d[g + 3]);
                acc1_raw += r0 * float(k1_d[g + 0]) + r1 * float(k1_d[g + 1]) + r2 * float(k1_d[g + 2]) + r3 * float(k1_d[g + 3]);
            }
        }
        const esimd_simd<float, 4> dval0 = (v0 - acc0) * beta0;
        const esimd_simd<float, 4> out0 = out0_raw + dot_q0_k0 * dval0;
        const esimd_simd<float, 4> acc1 = acc1_raw + (decay1 * dot_k1_k0) * dval0;
        const esimd_simd<float, 4> dval1 = (v1 - acc1) * beta1;
        const esimd_simd<float, 4> dval0_d1 = dval0 * decay1;

        // Pass 2: Read S0 from L2, apply combined rank-2 update, write S2 once, and compute out1!
        esimd_simd<float, 4> out1(0.0f);
        for (int row = 0; row < kD; row += 16) {
            const esimd_simd<float, 16> k0_16 = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(kK0Off + row * 4));
            const esimd_simd<float, 16> k1_16 = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(kK1Off + row * 4));
            const esimd_simd<float, 16> q1_16 = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(kQ1Off + row * 4));
#pragma unroll
            for (int g = 0; g < 16; g += 4) {
                const esimd_simd<float, 4> s0 = esimd::block_load<float, 4>(s_in_base + static_cast<size_t>(row + g + 0) * kD, props_s_ld) * decay01 + float(k0_16[g + 0]) * dval0_d1 + float(k1_16[g + 0]) * dval1;
                const esimd_simd<float, 4> s1 = esimd::block_load<float, 4>(s_in_base + static_cast<size_t>(row + g + 1) * kD, props_s_ld) * decay01 + float(k0_16[g + 1]) * dval0_d1 + float(k1_16[g + 1]) * dval1;
                const esimd_simd<float, 4> s2 = esimd::block_load<float, 4>(s_in_base + static_cast<size_t>(row + g + 2) * kD, props_s_ld) * decay01 + float(k0_16[g + 2]) * dval0_d1 + float(k1_16[g + 2]) * dval1;
                const esimd_simd<float, 4> s3 = esimd::block_load<float, 4>(s_in_base + static_cast<size_t>(row + g + 3) * kD, props_s_ld) * decay01 + float(k0_16[g + 3]) * dval0_d1 + float(k1_16[g + 3]) * dval1;
                esimd::block_store<float, 4>(s_out_base + static_cast<size_t>(row + g + 0) * kD, s0, props_s_st);
                esimd::block_store<float, 4>(s_out_base + static_cast<size_t>(row + g + 1) * kD, s1, props_s_st);
                esimd::block_store<float, 4>(s_out_base + static_cast<size_t>(row + g + 2) * kD, s2, props_s_st);
                esimd::block_store<float, 4>(s_out_base + static_cast<size_t>(row + g + 3) * kD, s3, props_s_st);
                out1 += s0 * float(q1_16[g + 0]) + s1 * float(q1_16[g + 1]) + s2 * float(q1_16[g + 2]) + s3 * float(q1_16[g + 3]);
            }
        }

        const esimd_simd<float, 4> sc_out0 = out0 * scale;
        const esimd_simd<float, 4> sc_out1 = out1 * scale;
        esimd::barrier();
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(kRed0Off + tid * 4), reduce4(sc_out0 * sc_out0));
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(kRed1Off + tid * 4), reduce4(sc_out1 * sc_out1));
        esimd::barrier();

        const float inv0 = 1.0f / esimd::sqrt(reduce_simd32(esimd::slm_block_load<float, 32>(kRed0Off)) / static_cast<float>(kD) + eps);
        const float inv1 = 1.0f / esimd::sqrt(reduce_simd32(esimd::slm_block_load<float, 32>(kRed1Off)) / static_cast<float>(kD) + eps);
        const esimd_simd<float, 4> nw = esimd::block_load<float, 4>(norm_w + c0);
        const esimd_simd<float, 4> z0 = esimd::convert<float>(esimd::block_load<bf16, 4>(lin0 + qkv_dim + hv * kD + c0));
        const esimd_simd<float, 4> z1 = esimd::convert<float>(esimd::block_load<bf16, 4>(lin1 + qkv_dim + hv * kD + c0));
        const esimd_simd<float, 4> g0 = SigmoidGate ? sigmoid4(z0) : silu4(z0);
        const esimd_simd<float, 4> g1 = SigmoidGate ? sigmoid4(z1) : silu4(z1);
        esimd::block_store<bf16, 4>(out + hv * kD + c0, esimd::convert<bf16>(sc_out0 * inv0 * nw * g0));
        esimd::block_store<bf16, 4>(out + v_dim + hv * kD + c0, esimd::convert<bf16>(sc_out1 * inv1 * nw * g1));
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
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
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

using EsimdRouterSoftmaxTopK512Kernel = EsimdRouterSoftmaxTopKKernel<512>;
using EsimdRouterSoftmaxTopK256Kernel = EsimdRouterSoftmaxTopKKernel<256>;

// ESIMD Ordered Accumulate across top_k ranks (GPU down_acc + optional CPU pinned rows + fused shared expert).
// 16 threads/WG, each thread handles 16 contiguous hidden elements (64B coalesced load/store).
struct EsimdMoeOrderedAccumulateKernel {
    static constexpr int kWg = 16;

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
        const int base = static_cast<int>(it.get_global_linear_id()) * 16;
        if (base >= hidden) return;

        esimd_simd<float, 16> total(0.0f);
        for (int k = 0; k < top_k; ++k) {
            const float w_exp = weights[k];
            const int cpu_row = (rank_to_row != nullptr && cpu_values != nullptr) ? rank_to_row[k] : -1;
            const float* src = (cpu_row >= 0)
                ? (cpu_values + static_cast<size_t>(cpu_row) * hidden + base)
                : (down_acc + static_cast<size_t>(k) * hidden + base);
            esimd_simd<float, 16> v = esimd::block_load<float, 16>(src);
            total += v * w_exp;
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
    const uint32_t wgs = static_cast<uint32_t>((group_dim + K::kWg - 1) / K::kWg);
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
    const sycl::nd_range<2> ndr(
        sycl::range<2>(static_cast<size_t>(rows), chunks), sycl::range<2>(1, 1));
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
    const sycl::nd_range<2> ndr(sycl::range<2>(total_groups, chunks), sycl::range<2>(1, 1));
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
    const bool fast_ok = ((k_dim & 63) == 0) &&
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
    constexpr int kWg = EsimdHcDecodeUpMixKernel<1, 256>::kWg;
    const size_t wgs = static_cast<size_t>((group_dim + kWg - 1) / kWg);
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
        EsimdRouterSoftmaxTopK256Kernel{router_scores, expert_ids, expert_weights, top_k, norm_topk_prob ? 1 : 0});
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
        return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
            if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(tokens), chunks), sycl::range<2>(1, 1)),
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
    return ctx.sycl_queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(tokens), chunks), sycl::range<2>(1, 1)),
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

std::string append_moe_nf4_nested256_gate_up_swiglu_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const MoeNf4NestedSlotDesc* slots, const int* selected,
    const int* token_ids, const float* nested_qmap,
    const bf16* x, bf16* h, int num_experts, int hidden, int intermediate) {
    if (num_experts * intermediate <= 1280) {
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
    int tokens, int top_k, bool norm_topk_prob) {
    using K = EsimdRouterSoftmaxTopK256Kernel;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(K::kWg), sycl::range<1>(K::kWg)),
            K{nullptr, nullptr, nullptr, 0, 0});
    }
    const std::string key = "esimd_router_softmax_topk256";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 5).ze_kernel;
    const int norm_i = norm_topk_prob ? 1 : 0;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(router_scores), &router_scores), "topk256 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(expert_ids), &expert_ids), "topk256 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(expert_weights), &expert_weights), "topk256 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(top_k), &top_k), "topk256 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(norm_i), &norm_i), "topk256 arg4");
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

template <bool SigmoidGate>
std::string append_gdn_2step_esimd_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, float* state, float* conv_state,
    bf16* out, int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, float eps, float scale, bool commit_history) {
    using K = EsimdGdnDecode2StepBf16Kernel<SigmoidGate>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(K::kWg), sycl::range<1>(K::kWg)),
            K{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              0, nullptr, 0, 0, 0.0f, 0.0f});
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            EsimdGdnCommitConvHistory2StepKernel{nullptr, nullptr, 0, nullptr, 0, 0});
    }
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(128.0f));
    const std::string key = SigmoidGate ? "esimd_gdn_decode_2step_bf16_sigmoid" : "esimd_gdn_decode_2step_bf16_silu";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 14).ze_kernel;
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

} // namespace detail
template <bool SigmoidGate>
std::string append_gdn_2step_esimd_impl(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const bf16* linear_all, const bf16* conv_w, const float* norm_w,
    const float* a_log, const bf16* dt_bias, float* state, float* conv_state,
    bf16* out, int conv_head, const int* conv_head_dev,
    int q_heads, int v_heads, float eps, float scale, bool commit_history) {
    using K = EsimdGdnDecode2StepBf16Kernel<SigmoidGate>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(K::kWg), sycl::range<1>(K::kWg)),
            K{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              0, nullptr, 0, 0, 0.0f, 0.0f});
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            EsimdGdnCommitConvHistory2StepKernel{nullptr, nullptr, 0, nullptr, 0, 0});
    }
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(128.0f));
    const std::string key = SigmoidGate ? "esimd_gdn_decode_2step_bf16_sigmoid" : "esimd_gdn_decode_2step_bf16_silu";
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<K>(ctx, key, 14).ze_kernel;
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

} // namespace aurex
