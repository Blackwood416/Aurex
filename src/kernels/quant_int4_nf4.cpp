#include "aurex/ops.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/oneapi/group_local_memory.hpp>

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

inline constexpr float kDevNf4Map[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
    0.0f,
    0.07958029955625534f,
    0.16093020141124725f,
    0.24611230194568634f,
    0.33791524171829224f,
    0.44070982933044434f,
    0.5626170039176941f,
    0.7229568362236023f,
    1.0f,
};

// --- 4-bit Weight-Only GEMV (NF4 & Symmetric INT4) ---
// Y[rows, N] = X[rows, K] @ dequant(W_packed[N, K/2], scales[N, K/group_size])^T
// High nibble = even index (2*i), low nibble = odd index (2*i+1), exact Aila Bnb4BitLinear layout.
// SG=16, WG=256 (16 output rows per WG). Keeps NF4 LUT in SLM (group_local_memory_for_overwrite,
// zero extra L0 ABI args) and uses uint32_t packed loads + next-stride prefetch for full A770 BW.
template <QuantKind Kind, int StaticRows>
struct Gemv4BitKernel {
    const uint8_t* W_packed;
    const float* scales;
    const bf16* X;
    bf16* Y;
    int N;
    int K;
    int group_size;
    int rows;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto lut_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);
        float* lut = &((*lut_ptr)[0]);

        const int lid = static_cast<int>(it.get_local_id(0));
        if constexpr (Kind == QuantKind::NF4) {
            if (lid < 16) lut[lid] = kDevNf4Map[lid];
            sycl::group_barrier(grp);
        }

        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int n = static_cast<int>(it.get_group(0)) * 16 + sg_id;
        if (n >= N) return;

        const int half_k = K / 2;
        const int num_groups = (K + group_size - 1) / group_size;
        const bool gs64 = (group_size == 64);
        const uint8_t* w_row = W_packed + static_cast<size_t>(n) * half_k;
        const float* s_row = scales + static_cast<size_t>(n) * num_groups;

        auto decode_nibble = [&](uint32_t code, float sc) -> float {
            if constexpr (Kind == QuantKind::NF4) {
                return static_cast<float>(bf16(lut[code] * sc));
            } else {
                const float q = static_cast<float>(static_cast<int>(code) - 8);
                return static_cast<float>(bf16(q * sc));
            }
        };

        if constexpr (StaticRows > 0) {
            const int active_rows = (rows > 0) ? StaticRows : 0;
            float acc[StaticRows];
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

            const bool vec_aligned =
                ((K & 7) == 0) && ((group_size & 7) == 0) &&
                ((reinterpret_cast<uintptr_t>(w_row) & 3u) == 0) &&
                ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
            if (vec_aligned) {
                const int nchunks = K / 8;
                const auto* w32 = reinterpret_cast<const uint32_t*>(w_row);
                for (int c = lane; c < nchunks; c += 16) {
                    if (c + 16 < nchunks) {
                        sycl::ext::oneapi::experimental::prefetch(w32 + c + 16);
                    }
                    const uint32_t pack = w32[c];
                    const int k0 = c * 8;
                    const float sc = s_row[gs64 ? (k0 >> 6) : (k0 / group_size)];
                    sycl::vec<bf16, 8> xv_arr[StaticRows];
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        xv_arr[r] = *reinterpret_cast<const sycl::vec<bf16, 8>*>(
                            X + static_cast<size_t>(r) * K + k0);
                    }
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t byte_v = (pack >> (b * 8)) & 0xFFu;
                        const float w_hi = decode_nibble((byte_v >> 4) & 0xFu, sc);
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            acc[r] = sycl::fma(static_cast<float>(xv_arr[r][2 * b]), w_hi, acc[r]);
                        }
                        const float w_lo = decode_nibble(byte_v & 0xFu, sc);
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            acc[r] = sycl::fma(static_cast<float>(xv_arr[r][2 * b + 1]), w_lo, acc[r]);
                        }
                    }
                }
            } else {
                for (int byte_idx = lane; byte_idx < half_k; byte_idx += 16) {
                    const uint32_t byte_v = w_row[byte_idx];
                    const int k0 = byte_idx * 2;
                    const float w0 = decode_nibble((byte_v >> 4) & 0xFu, s_row[k0 / group_size]);
                    const float w1 = decode_nibble(byte_v & 0xFu, s_row[(k0 + 1) / group_size]);
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        const bf16* xr = X + static_cast<size_t>(r) * K;
                        acc[r] = sycl::fma(static_cast<float>(xr[k0]), w0, acc[r]);
                        acc[r] = sycl::fma(static_cast<float>(xr[k0 + 1]), w1, acc[r]);
                    }
                }
            }

#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                const float sum = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>{});
                if (lane == 0 && r < active_rows) {
                    Y[static_cast<size_t>(r) * N + n] = bf16(sum);
                }
            }
        } else {
            for (int r = 0; r < rows; ++r) {
                const bf16* xr = X + static_cast<size_t>(r) * K;
                float acc = 0.0f;
                for (int byte_idx = lane; byte_idx < half_k; byte_idx += 16) {
                    const uint32_t byte_v = w_row[byte_idx];
                    const int k0 = byte_idx * 2;
                    const float w0 = decode_nibble((byte_v >> 4) & 0xFu, s_row[k0 / group_size]);
                    const float w1 = decode_nibble(byte_v & 0xFu, s_row[(k0 + 1) / group_size]);
                    acc = sycl::fma(static_cast<float>(xr[k0]), w0, acc);
                    acc = sycl::fma(static_cast<float>(xr[k0 + 1]), w1, acc);
                }
                const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>{});
                if (lane == 0) Y[static_cast<size_t>(r) * N + n] = bf16(sum);
            }
        }
    }
};

// Variant accepting custom 16-entry NF4 quant_map buffer from device memory (staged in SLM).
template <int StaticRows>
struct GemvNf4CustomMapKernel {
    const uint8_t* W_packed;
    const float* scales;
    const float* qmap;
    const bf16* X;
    bf16* Y;
    int N;
    int K;
    int group_size;
    int rows;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto lut_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);
        float* lut = &((*lut_ptr)[0]);

        const int lid = static_cast<int>(it.get_local_id(0));
        if (lid < 16) lut[lid] = qmap[lid];
        sycl::group_barrier(grp);

        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int n = static_cast<int>(it.get_group(0)) * 16 + sg_id;
        if (n >= N) return;

        const int half_k = K / 2;
        const int num_groups = (K + group_size - 1) / group_size;
        const bool gs64 = (group_size == 64);
        const uint8_t* w_row = W_packed + static_cast<size_t>(n) * half_k;
        const float* s_row = scales + static_cast<size_t>(n) * num_groups;

        if constexpr (StaticRows > 0) {
            const int active_rows = (rows > 0) ? StaticRows : 0;
            float acc[StaticRows];
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

            const bool vec_aligned =
                ((K & 7) == 0) && ((group_size & 7) == 0) &&
                ((reinterpret_cast<uintptr_t>(w_row) & 3u) == 0) &&
                ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
            if (vec_aligned) {
                const int nchunks = K / 8;
                const auto* w32 = reinterpret_cast<const uint32_t*>(w_row);
                for (int c = lane; c < nchunks; c += 16) {
                    if (c + 16 < nchunks) {
                        sycl::ext::oneapi::experimental::prefetch(w32 + c + 16);
                    }
                    const uint32_t pack = w32[c];
                    const int k0 = c * 8;
                    const float sc = s_row[gs64 ? (k0 >> 6) : (k0 / group_size)];
                    sycl::vec<bf16, 8> xv_arr[StaticRows];
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        xv_arr[r] = *reinterpret_cast<const sycl::vec<bf16, 8>*>(
                            X + static_cast<size_t>(r) * K + k0);
                    }
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t byte_v = (pack >> (b * 8)) & 0xFFu;
                        const float w_hi = static_cast<float>(bf16(lut[(byte_v >> 4) & 0xFu] * sc));
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            acc[r] = sycl::fma(static_cast<float>(xv_arr[r][2 * b]), w_hi, acc[r]);
                        }
                        const float w_lo = static_cast<float>(bf16(lut[byte_v & 0xFu] * sc));
#pragma unroll
                        for (int r = 0; r < StaticRows; ++r) {
                            acc[r] = sycl::fma(static_cast<float>(xv_arr[r][2 * b + 1]), w_lo, acc[r]);
                        }
                    }
                }
            } else {
                for (int byte_idx = lane; byte_idx < half_k; byte_idx += 16) {
                    const uint32_t byte_v = w_row[byte_idx];
                    const int k0 = byte_idx * 2;
                    const float w0 = static_cast<float>(bf16(lut[(byte_v >> 4) & 0xFu] * s_row[k0 / group_size]));
                    const float w1 = static_cast<float>(bf16(lut[byte_v & 0xFu] * s_row[(k0 + 1) / group_size]));
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        const bf16* xr = X + static_cast<size_t>(r) * K;
                        acc[r] = sycl::fma(static_cast<float>(xr[k0]), w0, acc[r]);
                        acc[r] = sycl::fma(static_cast<float>(xr[k0 + 1]), w1, acc[r]);
                    }
                }
            }

#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                const float sum = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>{});
                if (lane == 0 && r < active_rows) {
                    Y[static_cast<size_t>(r) * N + n] = bf16(sum);
                }
            }
        } else {
            for (int r = 0; r < rows; ++r) {
                const bf16* xr = X + static_cast<size_t>(r) * K;
                float acc = 0.0f;
                for (int byte_idx = lane; byte_idx < half_k; byte_idx += 16) {
                    const uint32_t byte_v = w_row[byte_idx];
                    const int k0 = byte_idx * 2;
                    const float w0 = static_cast<float>(bf16(lut[(byte_v >> 4) & 0xFu] * s_row[k0 / group_size]));
                    const float w1 = static_cast<float>(bf16(lut[byte_v & 0xFu] * s_row[(k0 + 1) / group_size]));
                    acc = sycl::fma(static_cast<float>(xr[k0]), w0, acc);
                    acc = sycl::fma(static_cast<float>(xr[k0 + 1]), w1, acc);
                }
                const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>{});
                if (lane == 0) Y[static_cast<size_t>(r) * N + n] = bf16(sum);
            }
        }
    }
};

template <int ReuseRows>
struct GemvNf4GateUpSwiGLUKernel {
    const uint8_t* W_packed; // [2 * ff_dim, K / 2]
    const float* scales;     // [2 * ff_dim, K / group_size]
    const float* qmap;       // [16] or nullptr (uses kDevNf4Map)
    const bf16* X;           // [ReuseRows, K]
    bf16* Y;                 // [ReuseRows, ff_dim]
    int ff_dim;
    int K;
    int group_size;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto lut_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);
        float* lut = &((*lut_ptr)[0]);

        const int lid = static_cast<int>(it.get_local_id(0));
        if (lid < 16) lut[lid] = qmap ? qmap[lid] : kDevNf4Map[lid];
        sycl::group_barrier(grp);

        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int row = static_cast<int>(it.get_group(0)) * 16 + sg_id;

        const int half_k = K / 2;
        const int num_groups = (K + group_size - 1) / group_size;
        const int packed_bytes_per_block = group_size / 2;
        const bool bs64 = (group_size == 64);

        float gate_acc[ReuseRows];
        float up_acc[ReuseRows];
#pragma unroll
        for (int r = 0; r < ReuseRows; ++r) {
            gate_acc[r] = 0.0f;
            up_acc[r] = 0.0f;
        }
        if (row < ff_dim) {
            const uint8_t* gate_packed = W_packed + static_cast<size_t>(row) * half_k;
            const uint8_t* up_packed = W_packed + static_cast<size_t>(ff_dim + row) * half_k;
            const float* gate_scales = scales + static_cast<size_t>(row) * num_groups;
            const float* up_scales = scales + static_cast<size_t>(ff_dim + row) * num_groups;

            const bool vec_aligned =
                ((K & 7) == 0) && ((group_size & 7) == 0) &&
                ((reinterpret_cast<uintptr_t>(gate_packed) & 3u) == 0) &&
                ((reinterpret_cast<uintptr_t>(up_packed) & 3u) == 0) &&
                ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);

            if (vec_aligned) {
                constexpr int stride = 16 * 4;
                for (int byte_offset = lane * 4; byte_offset + 3 < half_k; byte_offset += stride) {
                    if (byte_offset + stride + 3 < half_k) {
                        sycl::ext::oneapi::experimental::prefetch(gate_packed + byte_offset + stride);
                        sycl::ext::oneapi::experimental::prefetch(up_packed + byte_offset + stride);
                    }
                    const uint32_t g4 = *reinterpret_cast<const uint32_t*>(gate_packed + byte_offset);
                    const uint32_t u4 = *reinterpret_cast<const uint32_t*>(up_packed + byte_offset);
                    const int blk_off = bs64 ? (byte_offset >> 5) : (byte_offset / packed_bytes_per_block);
                    const float ga = gate_scales[blk_off];
                    const float ua = up_scales[blk_off];
                    sycl::vec<bf16, 8> xv[ReuseRows];
#pragma unroll
                    for (int r = 0; r < ReuseRows; ++r) {
                        xv[r] = *reinterpret_cast<const sycl::vec<bf16, 8>*>(
                            X + static_cast<size_t>(r) * K + byte_offset * 2);
                    }
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t gb = static_cast<uint8_t>(g4 >> (k * 8));
                        const uint8_t ub = static_cast<uint8_t>(u4 >> (k * 8));
                        const float gw_hi = lut[gb >> 4] * ga;
                        const float uw_hi = lut[ub >> 4] * ua;
#pragma unroll
                        for (int r = 0; r < ReuseRows; ++r) {
                            const float x0 = static_cast<float>(xv[r][k * 2]);
                            gate_acc[r] = sycl::fma(x0, gw_hi, gate_acc[r]);
                            up_acc[r] = sycl::fma(x0, uw_hi, up_acc[r]);
                        }
                        const float gw_lo = lut[gb & 0xFu] * ga;
                        const float uw_lo = lut[ub & 0xFu] * ua;
#pragma unroll
                        for (int r = 0; r < ReuseRows; ++r) {
                            const float x1 = static_cast<float>(xv[r][k * 2 + 1]);
                            gate_acc[r] = sycl::fma(x1, gw_lo, gate_acc[r]);
                            up_acc[r] = sycl::fma(x1, uw_lo, up_acc[r]);
                        }
                    }
                }
            } else {
                for (int byte_offset = lane; byte_offset < half_k; byte_offset += 16) {
                    const uint8_t gb = gate_packed[byte_offset];
                    const uint8_t ub = up_packed[byte_offset];
                    const int ii = byte_offset * 2;
                    const int blk0 = ii / group_size;
                    const int blk1 = (ii + 1) / group_size;
                    const float gw_hi = lut[gb >> 4] * gate_scales[blk0];
                    const float gw_lo = lut[gb & 0xFu] * gate_scales[blk1];
                    const float uw_hi = lut[ub >> 4] * up_scales[blk0];
                    const float uw_lo = lut[ub & 0xFu] * up_scales[blk1];
#pragma unroll
                    for (int r = 0; r < ReuseRows; ++r) {
                        const bf16* xr = X + static_cast<size_t>(r) * K;
                        const float x0 = static_cast<float>(xr[ii]);
                        const float x1 = static_cast<float>(xr[ii + 1]);
                        gate_acc[r] = sycl::fma(x0, gw_hi, gate_acc[r]);
                        gate_acc[r] = sycl::fma(x1, gw_lo, gate_acc[r]);
                        up_acc[r] = sycl::fma(x0, uw_hi, up_acc[r]);
                        up_acc[r] = sycl::fma(x1, uw_lo, up_acc[r]);
                    }
                }
            }
        }
        float gate_sum[ReuseRows];
        float up_sum[ReuseRows];
#pragma unroll
        for (int r = 0; r < ReuseRows; ++r) {
            gate_sum[r] = sycl::reduce_over_group(sg, gate_acc[r], sycl::plus<float>{});
            up_sum[r] = sycl::reduce_over_group(sg, up_acc[r], sycl::plus<float>{});
        }
        if (lane == 0 && row < ff_dim) {
#pragma unroll
            for (int r = 0; r < ReuseRows; ++r) {
                const float silu_gate = gate_sum[r] / (1.0f + sycl::native::exp(-gate_sum[r]));
                Y[static_cast<size_t>(r) * ff_dim + row] = bf16(silu_gate * up_sum[r]);
            }
        }
    }
};

// --- Tier-2 Prologue-Fused ESIMD XMX dpasw<8,8> Weight-Only 4-Bit GEMM ---
// C[M, N] = A[M, K] @ dequant(W_packed[N, K/2], scales[N, K/group_size])^T
// Geometry: BM=64, BN=64, BK=32, WG=32 (8x4), TM=8, TN=16 -> 2 dpasw accumulators/thread (16 GRFs!).
// Double-buffered SLM: A (4096 B) + B (4096 B) = 8192 B/stage -> 16384 B total (high multi-residency!).
// Boundary-guarded across arbitrary M, N, K (K % 2 == 0).
constexpr int kQBM = 64;
constexpr int kQBN = 64;
constexpr int kQBK = 32;
constexpr int kQWG = 32; // 8 (M) x 4 (N)
constexpr int kQDpasM = 8;
constexpr int kQDpasN = 8;
constexpr int kQDpasK = 16;
constexpr int kQAKsteps = kQBK / kQDpasK;  // 2
constexpr int kQBNtiles = kQBN / kQDpasN;  // 8
constexpr int kQAStepBytes = kQBM * kQDpasK * 2;            // 2048
constexpr int kQABufBytes = kQAKsteps * kQAStepBytes;       // 4096
constexpr int kQBOpBytes = kQDpasK * kQDpasN * 2;           // 256
constexpr int kQBBufBytes = kQAKsteps * kQBNtiles * kQBOpBytes; // 4096
constexpr int kQStageBytes = kQABufBytes + kQBBufBytes;     // 8192
constexpr int kQLutSlmOff = 2 * kQStageBytes;               // 16384
constexpr int kQSlmBytes = kQLutSlmOff + 64;                // 16448 (last 64B = NF4 16-float LUT)

template <QuantKind Kind, bool CustomMap, bool ScaleBf16 = false>
struct Gemm4BitEsimdDpaswKernel {
    const bf16* A;
    const uint8_t* W_packed;
    const void* scales;
    const float* qmap;
    bf16* C;
    int M;
    int N;
    int K;
    int group_size;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kQSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int grid_n = (N + kQBN - 1) / kQBN;
        const int bm = gid / grid_n;
        const int bn = gid % grid_n;
        const int tid_m = tid / 4; // 0..7
        const int tid_n = tid % 4; // 0..3

        const int m_base = bm * kQBM;
        const int n_base = bn * kQBN;
        const int half_k = K / 2;
        const int num_groups = (K + group_size - 1) / group_size;
        const int nk = (K + kQBK - 1) / kQBK;

        // Stage 16-entry NF4 LUT into SLM once per work-group for fast SIMD8 slm_gather (zero GRF spill!).
        if constexpr (Kind == QuantKind::NF4) {
            if (tid == 0) {
                esimd_simd<float, 16> lut;
                if constexpr (CustomMap) {
                    lut = esimd::block_load<float, 16>(qmap, esimd::properties{esimd::alignment<4>});
                } else {
                    lut = esimd_simd<float, 16>({
                        -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
                        -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
                        0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
                        0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f});
                }
                esimd::slm_block_store<float, 16>(kQLutSlmOff, lut);
            }
            esimd::barrier();
        }

        // Accumulators: TM=8 (1 half), TN=16 (2 dpasw tiles of 8).
        esimd_simd<float, 64> acc0(0.0f);
        esimd_simd<float, 64> acc1(0.0f);

        // Each of 32 threads loads:
        //   - 2 rows of A (rows tid*2 and tid*2+1, each 32 bf16 = 64 B)
        //   - 4 output cols x 16 K elements of W_packed (kstep = tid >> 4, col_grp = tid & 15)
        //     -> writes 16-byte OWord-aligned slm_block_store<uint32_t, 4> directly into B SLM!
        const int a_load_off = tid_m * 256 + (tid & 1) * 128;
        const bool a_aligned16 = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0);
        const bool c_aligned16 = ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(C) & 15u) == 0);
        const bool w_aligned4 = ((half_k & 3) == 0) && ((reinterpret_cast<uintptr_t>(W_packed) & 3u) == 0);
        const int b_kstep = tid >> 4;     // 0 or 1
        const int col_grp = tid & 15;     // 0..15 (4 cols each -> 64 cols)
        const int b_ntile = col_grp >> 1; // 0..7
        const int b_half_n = col_grp & 1; // 0 (cols 0..3) or 1 (cols 4..7)

        for (int kt = 0; kt < nk; ++kt) {
            const int cur = kt & 1;
            const int a_base = cur * kQStageBytes;
            const int b_base = a_base + kQABufBytes;
            const int k0 = kt * kQBK;
            const bool full_k = (k0 + kQBK <= K);

            // --- Stage A[64, 32] into SLM as [kstep=0..1][row=0..63][k_in=0..15] ---
            esimd_simd<uint16_t, 32> a_r0(0), a_r1(0);
            const int r0 = m_base + tid * 2;
            const int r1 = r0 + 1;
            if (full_k && a_aligned16) {
                if (r0 < M) {
                    a_r0 = esimd::block_load<uint16_t, 32>(
                        reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(r0) * K + k0);
                }
                if (r1 < M) {
                    a_r1 = esimd::block_load<uint16_t, 32>(
                        reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(r1) * K + k0);
                }
            } else {
                const int valid_k = full_k ? kQBK : (K - k0);
                for (int kk = 0; kk < valid_k; ++kk) {
                    if (r0 < M) a_r0[kk] = reinterpret_cast<const uint16_t*>(A)[static_cast<size_t>(r0) * K + k0 + kk];
                    if (r1 < M) a_r1[kk] = reinterpret_cast<const uint16_t*>(A)[static_cast<size_t>(r1) * K + k0 + kk];
                }
            }
            esimd_simd<uint16_t, 32> ak0, ak1;
            ak0.template select<16, 1>(0) = a_r0.template select<16, 1>(0);
            ak0.template select<16, 1>(16) = a_r1.template select<16, 1>(0);
            ak1.template select<16, 1>(0) = a_r0.template select<16, 1>(16);
            ak1.template select<16, 1>(16) = a_r1.template select<16, 1>(16);
            esimd::slm_block_store<uint16_t, 32>(a_base + tid * 64, ak0);
            esimd::slm_block_store<uint16_t, 32>(a_base + kQAStepBytes + tid * 64, ak1);

            // --- Stage & Dequantize 4 cols x 16 K elements -> 16B OWord-aligned B SLM ---
            const int k_sub = k0 + b_kstep * kQDpasK;
            esimd_simd<uint32_t, 8> col_pairs[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) col_pairs[c] = 0u;

            auto dequant_col8 = [&](int n_global, esimd_simd<uint32_t, 8>& dst_pairs) SYCL_ESIMD_FUNCTION {
                if (n_global >= N || k_sub >= K) return;
                const uint8_t* wptr = W_packed + static_cast<size_t>(n_global) * half_k + (k_sub / 2);
                const size_t s_row_off = static_cast<size_t>(n_global) * num_groups;
                auto load_sc = [&](int g) SYCL_ESIMD_FUNCTION -> float {
                    if constexpr (ScaleBf16) {
                        return static_cast<float>(static_cast<const bf16*>(scales)[s_row_off + g]);
                    } else {
                        return static_cast<const float*>(scales)[s_row_off + g];
                    }
                };
                const int valid_k = (k_sub + 16 <= K) ? 16 : (K - k_sub);
                const int valid_bytes = valid_k / 2;

                esimd_simd<uint8_t, 8> packed_bytes(0);
                if (valid_bytes == 8 && w_aligned4) {
                    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(wptr);
                    esimd_simd<uint32_t, 2> raw2;
                    raw2[0] = w32[0];
                    raw2[1] = w32[1];
                    packed_bytes = raw2.template bit_cast_view<uint8_t>();
                } else {
                    for (int b = 0; b < valid_bytes; ++b) packed_bytes[b] = wptr[b];
                }

                esimd_simd<uint32_t, 8> hi_nib = (esimd::convert<uint32_t>(packed_bytes) >> 4) & 0xFu;
                esimd_simd<uint32_t, 8> lo_nib = esimd::convert<uint32_t>(packed_bytes) & 0xFu;

                esimd_simd<float, 8> f_even, f_odd;
                if constexpr (Kind == QuantKind::NF4) {
                    // Single SIMD8 SLM gather per nibble half — zero GRF indirect indexing or spills!
                    esimd_simd<uint32_t, 8> off_hi = (hi_nib << 2) + static_cast<uint32_t>(kQLutSlmOff);
                    esimd_simd<uint32_t, 8> off_lo = (lo_nib << 2) + static_cast<uint32_t>(kQLutSlmOff);
                    f_even = esimd::slm_gather<float, 8>(off_hi);
                    f_odd = esimd::slm_gather<float, 8>(off_lo);
                } else {
                    f_even = esimd::convert<float>(esimd::convert<int32_t>(hi_nib) - 8);
                    f_odd = esimd::convert<float>(esimd::convert<int32_t>(lo_nib) - 8);
                }

                if (group_size >= 16 && (k_sub % group_size) == 0) {
                    const float sc = load_sc(k_sub / group_size);
                    f_even *= sc;
                    f_odd *= sc;
                } else {
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const int ke = k_sub + 2 * p;
                        const int ko = ke + 1;
                        f_even[p] *= (ke < K) ? load_sc(ke / group_size) : 0.0f;
                        f_odd[p] *= (ko < K) ? load_sc(ko / group_size) : 0.0f;
                    }
                }

                if (valid_bytes < 8) {
                    for (int p = valid_bytes; p < 8; ++p) {
                        f_even[p] = 0.0f;
                        f_odd[p] = 0.0f;
                    }
                }

                esimd_simd<bf16, 8> b_even = esimd::convert<bf16>(f_even);
                esimd_simd<bf16, 8> b_odd = esimd::convert<bf16>(f_odd);
                esimd_simd<uint16_t, 8> u_even = b_even.template bit_cast_view<uint16_t>();
                esimd_simd<uint16_t, 8> u_odd = b_odd.template bit_cast_view<uint16_t>();
                dst_pairs = esimd::convert<uint32_t>(u_even) | (esimd::convert<uint32_t>(u_odd) << 16);
            };

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                dequant_col8(n_base + col_grp * 4 + c, col_pairs[c]);
            }

            const int tile_slm = b_base + (b_kstep * kQBNtiles + b_ntile) * kQBOpBytes + b_half_n * 16;
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                esimd_simd<uint32_t, 4> four_cols;
                four_cols[0] = col_pairs[0][kp];
                four_cols[1] = col_pairs[1][kp];
                four_cols[2] = col_pairs[2][kp];
                four_cols[3] = col_pairs[3][kp];
                esimd::slm_block_store<uint32_t, 4>(tile_slm + kp * 32, four_cols);
            }

            esimd::barrier();

            // --- XMX dpasw<8,8> compute (double-buffered SLM -> only 1 barrier per K-tile!) ---
#pragma unroll
            for (int kstep = 0; kstep < kQAKsteps; ++kstep) {
                esimd_simd<bf16, 64> a_half =
                    esimd::slm_block_load<bf16, 64>(a_base + kstep * kQAStepBytes + a_load_off);
                esimd_simd<bf16, 128> b0 =
                    esimd::slm_block_load<bf16, 128>(
                        b_base + (kstep * kQBNtiles + tid_n * 2 + 0) * kQBOpBytes);
                esimd_simd<bf16, 128> b1 =
                    esimd::slm_block_load<bf16, 128>(
                        b_base + (kstep * kQBNtiles + tid_n * 2 + 1) * kQBOpBytes);
                acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b0, a_half);
                acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b1, a_half);
            }
        }

        // --- Boundary-guarded Epilogue writeback ---
        const int row0 = m_base + tid_m * 8;
        const int col0 = n_base + tid_n * 16;
        const bool full_n = (col0 + 16 <= N) && c_aligned16;

#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = row0 + m;
            if (r < M) {
                esimd_simd<float, 16> row16;
                row16.template select<8, 1>(0) = acc0.template select<8, 1>(m * 8);
                row16.template select<8, 1>(8) = acc1.template select<8, 1>(m * 8);
                esimd_simd<bf16, 16> out16 = esimd::convert<bf16>(row16);
                if (full_n) {
                    esimd::block_store<bf16, 16>(C + static_cast<size_t>(r) * N + col0, out16);
                } else {
                    for (int c = 0; c < 16; ++c) {
                        if (col0 + c < N) {
                            C[static_cast<size_t>(r) * N + col0 + c] = out16[c];
                        }
                    }
                }
            }
        }
    }
};

template <QuantKind Kind, int StaticRows>
std::string append_gemv_4bit_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& W_packed, const TensorView& scales,
                                  const TensorView& x, const TensorView& y,
                                  int group_size, int rows) {
    const uint8_t* wp = W_packed.ptr<uint8_t>();
    const float* sp = scales.ptr<float>();
    const bf16* xp = x.ptr<bf16>();
    bf16* yp = y.ptr<bf16>();
    const int N = static_cast<int>(W_packed.shape[0]);
    const int K = static_cast<int>(W_packed.shape[1]) * 2;
    const std::string key = std::string(Kind == QuantKind::NF4 ? "gemv_nf4_r" : "gemv_int4_r") +
                            std::to_string(StaticRows);
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<Gemv4BitKernel<Kind, StaticRows>>(ctx, key, 8).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(wp), &wp), "qgemv arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(sp), &sp), "qgemv arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(xp), &xp), "qgemv arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(yp), &yp), "qgemv arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "qgemv arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "qgemv arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(group_size), &group_size), "qgemv arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(rows), &rows), "qgemv arg7");
    const uint32_t wgs = static_cast<uint32_t>((N + 15) / 16);
    ze_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(qgemv)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(qgemv)");
    return key;
}

template <QuantKind Kind, bool CustomMap>
std::string append_gemm_4bit_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& A, const TensorView& W_packed,
                                  const TensorView& scales, const TensorView* quant_map,
                                  const TensorView& C, int group_size) {
    const bf16* ap = A.ptr<bf16>();
    const uint8_t* wp = W_packed.ptr<uint8_t>();
    const float* sp = scales.ptr<float>();
    const float* qp = quant_map ? quant_map->ptr<float>() : nullptr;
    bf16* cp = C.ptr<bf16>();
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(W_packed.shape[0]);

    const std::string key =
        std::string(Kind == QuantKind::NF4 ? "gemm_nf4_dpasw" : "gemm_int4_dpasw") +
        (CustomMap ? "_cmap" : "");
    // Note: when !CustomMap, qmap field is unused by IGC and may be optimized out of ABI.
    // To guarantee exact numKernelArgs with zero ABI drift, split struct when !CustomMap!
    // We use a separate clean 8-arg wrapper below; this helper is only for CustomMap=true (9 args).
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<Gemm4BitEsimdDpaswKernel<Kind, CustomMap>>(ctx, key, 9)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "qgemm arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "qgemm arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "qgemm arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(qp), &qp), "qgemm arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cp), &cp), "qgemm arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(M), &M), "qgemm arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(N), &N), "qgemm arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(K), &K), "qgemm arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(group_size), &group_size), "qgemm arg8");
    const uint32_t grid_m = static_cast<uint32_t>((M + kQBM - 1) / kQBM);
    const uint32_t grid_n = static_cast<uint32_t>((N + kQBN - 1) / kQBN);
    ze_check(zeKernelSetGroupSize(zk, kQWG, 1, 1), "setGroupSize(qgemm)");
    ze_group_count_t d{grid_m * grid_n, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(qgemm)");
    return key;
}

// Exact 8-live-arg wrapper (no dead qmap field -> zero ABI drift!).
template <QuantKind Kind, bool ScaleBf16 = false>
struct Gemm4BitEsimdDpaswNoMapKernel {
    const bf16* A;
    const uint8_t* W_packed;
    const void* scales;
    bf16* C;
    int M;
    int N;
    int K;
    int group_size;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        Gemm4BitEsimdDpaswKernel<Kind, false, ScaleBf16>{A, W_packed, scales, nullptr, C, M, N, K, group_size}(it);
    }
};

// --- Zero-Branch, Zero-Spill Fast ESIMD XMX dpasw<8,8> 4-Bit GEMM (M%64==0, N%64==0, K%64==0, gs==64) ---
// Geometry: BM=64, BN=64, BK=64 (matches group_size=64 -> 1 scale per K-tile, zero division!), WG=32 (8x4).
// Double-buffered SLM: A (8192 B) + B (8192 B) = 16384 B/stage -> 32768 B + 64 B LUT = 32832 B <= 48 KB!
// Each thread loads 4 cols x 16 packed bytes (4 x 16B OWord block_loads) with tiny <16 GRF staging footprint!
constexpr int kQFBM = 64;
constexpr int kQFBN = 64;
constexpr int kQFBK = 64;
constexpr int kQFWG = 32;
constexpr int kQFAKsteps = kQFBK / kQDpasK; // 4
constexpr int kQFBNtiles = kQFBN / kQDpasN; // 8
constexpr int kQFAStepBytes = kQFBM * kQDpasK * 2;              // 2048
constexpr int kQFABufBytes = kQFAKsteps * kQFAStepBytes;        // 8192
constexpr int kQFBBufBytes = kQFAKsteps * kQFBNtiles * kQBOpBytes; // 8192
constexpr int kQFStageBytes = kQFABufBytes + kQFBBufBytes;      // 16384
constexpr int kQFLutSlmOff = 2 * kQFStageBytes;                 // 32768
constexpr int kQFSlmBytes = kQFLutSlmOff + 64;                  // 32832

template <QuantKind Kind, bool ScaleBf16 = false>
struct Gemm4BitFastEsimdKernel {
    const bf16* A;
    const uint8_t* W_packed;
    const void* scales;
    bf16* C;
    int N;
    int K;
    int grid_n;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kQFSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int bm = gid / grid_n;
        const int bn = gid % grid_n;
        const int tid_m = tid >> 2; // 0..7
        const int tid_n = tid & 3;  // 0..3

        const int m_base = bm * kQFBM;
        const int n_base = bn * kQFBN;
        const int half_k = K >> 1;
        const int num_groups = K >> 6; // group_size == 64
        const int nk = K >> 6;         // BK == 64

        if constexpr (Kind == QuantKind::NF4) {
            if (tid == 0) {
                esimd_simd<float, 16> lut({
                    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
                    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
                    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
                    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f});
                esimd::slm_block_store<float, 16>(kQFLutSlmOff, lut);
            }
            esimd::barrier();
        }

        esimd_simd<float, 64> acc0(0.0f);
        esimd_simd<float, 64> acc1(0.0f);

        const int a_load_off = tid_m * 256 + (tid & 1) * 128;
        const int b_khalf = tid >> 4;     // 0 (ksteps 0,1) or 1 (ksteps 2,3)
        const int col_grp = tid & 15;     // 0..15 (4 cols each -> 64 cols)
        const int b_ntile = col_grp >> 1; // 0..7
        const int b_half_n = col_grp & 1; // 0 or 1

        const uint16_t* a_row0 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(m_base + tid * 2) * K;
        const uint16_t* a_row1 = a_row0 + K;
        const int n_col0 = n_base + col_grp * 4;

        auto stage_tile = [&](int kt, int buf) SYCL_ESIMD_FUNCTION {
            const int a_base = buf * kQFStageBytes;
            const int b_base = a_base + kQFABufBytes;
            const int k0 = kt << 6;

            // --- Load & store A[64, 64] -> 4 ksteps of [64, 16] bf16 ---
            esimd_simd<uint16_t, 32> a0_lo = esimd::block_load<uint16_t, 32>(a_row0 + k0, esimd::overaligned<64>);
            esimd_simd<uint16_t, 32> a1_lo = esimd::block_load<uint16_t, 32>(a_row1 + k0, esimd::overaligned<64>);
            esimd_simd<uint16_t, 32> a0_hi = esimd::block_load<uint16_t, 32>(a_row0 + k0 + 32, esimd::overaligned<64>);
            esimd_simd<uint16_t, 32> a1_hi = esimd::block_load<uint16_t, 32>(a_row1 + k0 + 32, esimd::overaligned<64>);

            esimd_simd<uint16_t, 32> ak;
            ak.template select<16, 1>(0) = a0_lo.template select<16, 1>(0);
            ak.template select<16, 1>(16) = a1_lo.template select<16, 1>(0);
            esimd::slm_block_store<uint16_t, 32>(a_base + 0 * kQFAStepBytes + tid * 64, ak);
            ak.template select<16, 1>(0) = a0_lo.template select<16, 1>(16);
            ak.template select<16, 1>(16) = a1_lo.template select<16, 1>(16);
            esimd::slm_block_store<uint16_t, 32>(a_base + 1 * kQFAStepBytes + tid * 64, ak);
            ak.template select<16, 1>(0) = a0_hi.template select<16, 1>(0);
            ak.template select<16, 1>(16) = a1_hi.template select<16, 1>(0);
            esimd::slm_block_store<uint16_t, 32>(a_base + 2 * kQFAStepBytes + tid * 64, ak);
            ak.template select<16, 1>(0) = a0_hi.template select<16, 1>(16);
            ak.template select<16, 1>(16) = a1_hi.template select<16, 1>(16);
            esimd::slm_block_store<uint16_t, 32>(a_base + 3 * kQFAStepBytes + tid * 64, ak);

            // --- Load 4 cols x 16 packed bytes (32 nibbles = 2 ksteps) via 16B OWord block_load ---
            const int byte_off = (k0 >> 1) + (b_khalf << 4);
            esimd_simd<uint8_t, 16> raw_c0 =
                esimd::block_load<uint8_t, 16>(W_packed + static_cast<size_t>(n_col0 + 0) * half_k + byte_off, esimd::overaligned<16>);
            esimd_simd<uint8_t, 16> raw_c1 =
                esimd::block_load<uint8_t, 16>(W_packed + static_cast<size_t>(n_col0 + 1) * half_k + byte_off, esimd::overaligned<16>);
            esimd_simd<uint8_t, 16> raw_c2 =
                esimd::block_load<uint8_t, 16>(W_packed + static_cast<size_t>(n_col0 + 2) * half_k + byte_off, esimd::overaligned<16>);
            esimd_simd<uint8_t, 16> raw_c3 =
                esimd::block_load<uint8_t, 16>(W_packed + static_cast<size_t>(n_col0 + 3) * half_k + byte_off, esimd::overaligned<16>);

            auto load_scale = [&](int col) SYCL_ESIMD_FUNCTION -> float {
                const size_t off = static_cast<size_t>(col) * num_groups + kt;
                if constexpr (ScaleBf16) {
                    return static_cast<float>(static_cast<const bf16*>(scales)[off]);
                } else {
                    return static_cast<const float*>(scales)[off];
                }
            };
            const float s0 = load_scale(n_col0 + 0);
            const float s1 = load_scale(n_col0 + 1);
            const float s2 = load_scale(n_col0 + 2);
            const float s3 = load_scale(n_col0 + 3);

            auto dequant16_to_pairs = [&](const esimd_simd<uint8_t, 16>& raw, float sc) SYCL_ESIMD_FUNCTION {
                esimd_simd<uint32_t, 16> raw32 = esimd::convert<uint32_t>(raw);
                esimd_simd<uint32_t, 16> hi = (raw32 >> 4) & 0xFu;
                esimd_simd<uint32_t, 16> lo = raw32 & 0xFu;
                esimd_simd<float, 16> fe, fo;
                if constexpr (Kind == QuantKind::NF4) {
                    fe = esimd::slm_gather<float, 16>((hi << 2) + static_cast<uint32_t>(kQFLutSlmOff)) * sc;
                    fo = esimd::slm_gather<float, 16>((lo << 2) + static_cast<uint32_t>(kQFLutSlmOff)) * sc;
                } else {
                    fe = esimd::convert<float>(esimd::convert<int32_t>(hi) - 8) * sc;
                    fo = esimd::convert<float>(esimd::convert<int32_t>(lo) - 8) * sc;
                }
                esimd_simd<bf16, 16> be = esimd::convert<bf16>(fe);
                esimd_simd<bf16, 16> bo = esimd::convert<bf16>(fo);
                esimd_simd<uint16_t, 16> ue = be.template bit_cast_view<uint16_t>();
                esimd_simd<uint16_t, 16> uo = bo.template bit_cast_view<uint16_t>();
                return esimd::convert<uint32_t>(ue) | (esimd::convert<uint32_t>(uo) << 16);
            };

            esimd_simd<uint32_t, 16> p0 = dequant16_to_pairs(raw_c0, s0);
            esimd_simd<uint32_t, 16> p1 = dequant16_to_pairs(raw_c1, s1);
            esimd_simd<uint32_t, 16> p2 = dequant16_to_pairs(raw_c2, s2);
            esimd_simd<uint32_t, 16> p3 = dequant16_to_pairs(raw_c3, s3);

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int kstep = b_khalf * 2 + ks;
                const int tile_slm = b_base + (kstep * kQFBNtiles + b_ntile) * kQBOpBytes + b_half_n * 16;
#pragma unroll
                for (int kp = 0; kp < 8; ++kp) {
                    esimd_simd<uint32_t, 4> four;
                    four[0] = p0[ks * 8 + kp];
                    four[1] = p1[ks * 8 + kp];
                    four[2] = p2[ks * 8 + kp];
                    four[3] = p3[ks * 8 + kp];
                    esimd::slm_block_store<uint32_t, 4>(tile_slm + kp * 32, four);
                }
            }
        };

        for (int kt = 0; kt < nk; ++kt) {
            const int cur = kt & 1;
            stage_tile(kt, cur);
            esimd::barrier();

            const int a_base = cur * kQFStageBytes;
            const int b_base = a_base + kQFABufBytes;
#pragma unroll
            for (int kstep = 0; kstep < kQFAKsteps; ++kstep) {
                esimd_simd<bf16, 64> a_half =
                    esimd::slm_block_load<bf16, 64>(a_base + kstep * kQFAStepBytes + a_load_off);
                esimd_simd<bf16, 128> b0 =
                    esimd::slm_block_load<bf16, 128>(b_base + (kstep * kQFBNtiles + tid_n * 2 + 0) * kQBOpBytes);
                esimd_simd<bf16, 128> b1 =
                    esimd::slm_block_load<bf16, 128>(b_base + (kstep * kQFBNtiles + tid_n * 2 + 1) * kQBOpBytes);
                acc0 = esimd::xmx::dpasw<8, 8, float>(acc0, b0, a_half);
                acc1 = esimd::xmx::dpasw<8, 8, float>(acc1, b1, a_half);
            }
        }

        const int row0 = m_base + tid_m * 8;
        const int col0 = n_base + tid_n * 16;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            esimd_simd<float, 16> row16;
            row16.template select<8, 1>(0) = acc0.template select<8, 1>(m * 8);
            row16.template select<8, 1>(8) = acc1.template select<8, 1>(m * 8);
            esimd::block_store<bf16, 16>(
                C + static_cast<size_t>(row0 + m) * N + col0, esimd::convert<bf16>(row16));
        }
    }
};

template <QuantKind Kind, bool ScaleBf16 = false>
std::string append_gemm_4bit_nomap_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& A, const TensorView& W_packed,
                                        const TensorView& scales, const TensorView& C,
                                        int group_size) {
    const bf16* ap = A.ptr<bf16>();
    const uint8_t* wp = W_packed.ptr<uint8_t>();
    const void* sp = scales.data;
    bf16* cp = C.ptr<bf16>();
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(W_packed.shape[0]);

    const bool fast_ptr_aligned =
        ((reinterpret_cast<uintptr_t>(ap) & 63u) == 0) &&
        ((reinterpret_cast<uintptr_t>(wp) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(cp) & 15u) == 0);
    if (fast_ptr_aligned && (M % kQFBM == 0) && (N % kQFBN == 0) && (K % kQFBK == 0) && group_size == 64) {
        const int grid_m = M / kQFBM;
        const int grid_n = N / kQFBN;
        const std::string key =
            std::string((Kind == QuantKind::NF4) ? "gemm_nf4_fast_dpasw" : "gemm_int4_fast_dpasw") +
            (ScaleBf16 ? "_bf16" : "");
        ze_kernel_handle_t zk =
            ctx.kernel_registry()
                .get_or_load<Gemm4BitFastEsimdKernel<Kind, ScaleBf16>>(ctx, key, 7)
                .ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "qgemmf arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "qgemmf arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "qgemmf arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(cp), &cp), "qgemmf arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "qgemmf arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "qgemmf arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "qgemmf arg6");
        ze_check(zeKernelSetGroupSize(zk, kQFWG, 1, 1), "setGroupSize(qgemmf)");
        ze_group_count_t d{static_cast<uint32_t>(grid_m * grid_n), 1, 1};
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(qgemmf)");
        return key;
    }

    const std::string key =
        std::string((Kind == QuantKind::NF4) ? "gemm_nf4_dpasw" : "gemm_int4_dpasw") +
        (ScaleBf16 ? "_bf16" : "");
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<Gemm4BitEsimdDpaswNoMapKernel<Kind, ScaleBf16>>(ctx, key, 8)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "qgemm8 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "qgemm8 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(sp), &sp), "qgemm8 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(cp), &cp), "qgemm8 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(M), &M), "qgemm8 arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "qgemm8 arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "qgemm8 arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(group_size), &group_size), "qgemm8 arg7");
    const uint32_t grid_m = static_cast<uint32_t>((M + kQBM - 1) / kQBM);
    const uint32_t grid_n = static_cast<uint32_t>((N + kQBN - 1) / kQBN);
    ze_check(zeKernelSetGroupSize(zk, kQWG, 1, 1), "setGroupSize(qgemm8)");
    ze_group_count_t d{grid_m * grid_n, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(qgemm8)");
    return key;
}

// --- High-Bandwidth ESIMD NF4 GEMV & GateUpSwiGLU GEMV (50/50 SLM+ALU OVL) ---
// Covers group_size == 64, K % 256 == 0, rows in 1..4, F32 & BF16 absmax,
// standard & custom 16-entry quant maps, with 256B/128B OWord loads and K-split.

constexpr int kLut256Half2Bytes = 256 * 4; // 1024 B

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

SYCL_ESIMD_FUNCTION inline float reduce_simd32(esimd_simd<float, 32>& v) {
    esimd_simd<float, 16> s16 = v.template select<16, 1>(0) + v.template select<16, 1>(16);
    esimd_simd<float, 8> s8 = s16.template select<8, 1>(0) + s16.template select<8, 1>(8);
    esimd_simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
    esimd_simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
    return s2[0] + s2[1];
}

template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ScaleBf16>
SYCL_ESIMD_FUNCTION inline void esimd_nf4_gemv_std_ovl_body(
    sycl::nd_item<1> it,
    const uint8_t* W_packed,
    const void* scales,
    const bf16* X,
    bf16* Y,
    int N,
    int K) {
    constexpr int kWgThreads = RowsPerWG * KSplit;
    constexpr int kStageBytes = (KSplit > 1 ? kWgThreads * StaticRows * 4 : 0);
    constexpr int kTileOff = (kLut256Half2Bytes + kStageBytes + 127) & ~127;
    constexpr int kTileBytes = (RowsPerWG >= 8) ? (RowsPerWG * StaticRows * 2) : 0;
    constexpr int kSlmBytes = kTileOff + kTileBytes;
    esimd::slm_init<kSlmBytes>();

    const int lid = static_cast<int>(it.get_local_linear_id());
    for (int b = lid; b < 256; b += kWgThreads) {
        const uint16_t u0 = sycl::bit_cast<uint16_t>(fp16(kDefaultNf4QuantMap[(b >> 4) & 0xF]));
        const uint16_t u1 = sycl::bit_cast<uint16_t>(fp16(kDefaultNf4QuantMap[b & 0xF]));
        esimd::slm_scalar_store<uint32_t>(
            b * 4, static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16));
    }
    esimd::barrier();

    const int row_base = static_cast<int>(it.get_group(0)) * RowsPerWG;
    const int local_row = lid / KSplit;
    const int k_tid = lid % KSplit;
    const int n = row_base + local_row;
    const bool valid_row = (n < N);
    const bool coalesce = (RowsPerWG >= 8) && ((row_base + RowsPerWG) <= N) &&
                          ((N & 7) == 0) &&
                          ((reinterpret_cast<std::uintptr_t>(Y) & 15u) == 0);
    if constexpr (KSplit == 1) {
        if (!valid_row) return;
    }

    const int half_k = K >> 1;
    const int num_groups = K >> 6; // group_size == 64
    const uint8_t* w_row = W_packed + static_cast<size_t>(n) * half_k;
    const size_t s_off = static_cast<size_t>(n) * num_groups;

    constexpr int kSubs = BlockBytes / 32;  // 4 (128B/256el) or 8 (256B/512el)
    constexpr int kPairs = kSubs / 2;       // 2 or 4
    constexpr int kKShift = (BlockBytes == 256) ? 9 : 8;
    constexpr int kGShift = (BlockBytes == 256) ? 3 : 2;

    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_s{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    auto load_w = [&](int k) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, BlockBytes> {
        auto u = esimd::block_load<uint32_t, BlockBytes / 4>(
            reinterpret_cast<const uint32_t*>(w_row + (k >> 1)), props_w64);
        return u.template bit_cast_view<uint8_t>().read();
    };
    auto load_s = [&](int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, kSubs> {
        if constexpr (ScaleBf16) {
            return esimd::convert<float>(esimd::block_load<bf16, kSubs>(
                static_cast<const bf16*>(scales) + s_off + g, props_s));
        } else {
            return esimd::block_load<float, kSubs>(
                static_cast<const float*>(scales) + s_off + g, props_s);
        }
    };

    esimd_simd<float, 32> acc0[StaticRows];
    esimd_simd<float, 32> acc1[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }

    auto process_blk = [&](esimd_simd<uint8_t, BlockBytes>& wb, int k_base,
                           esimd_simd<float, kSubs>& scv) SYCL_ESIMD_FUNCTION {
        esimd_simd<uint32_t, 32> pairs_cur = esimd::slm_gather<uint32_t, 32>(
            esimd::convert<uint32_t>(wb.template select<32, 1>(0).read()) << 2);
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            const int s0 = p * 2;
            const int s1 = p * 2 + 1;
            const int k0 = k_base + (s0 << 6);
            const float sc0 = scv[s0];
            const float sc1 = scv[s1];

            if constexpr (StaticRows == 1) {
                auto xu = esimd::block_load<uint32_t, 64>(
                    reinterpret_cast<const uint32_t*>(X + k0), props_x64);
                esimd_simd<uint8_t, 32> raw1 = wb.template select<32, 1>(s1 * 32).read();
                esimd_simd<float, 32> w1e = esimd::convert<float>(decode_std_nf4_h32(raw1 >> uint8_t(4)));
                esimd_simd<float, 32> w1o = esimd::convert<float>(decode_std_nf4_h32(raw1 & uint8_t(0xF)));

                esimd_simd<uint32_t, 32> pairs_nxt;
                if (p < kPairs - 1) {
                    pairs_nxt = esimd::slm_gather<uint32_t, 32>(
                        esimd::convert<uint32_t>(wb.template select<32, 1>((s0 + 2) * 32).read()) << 2);
                }

                auto x128 = xu.template bit_cast_view<bf16>();
                acc1[0] += (w1e * esimd::convert<float>(x128.template select<32, 2>(64).read())
                          + w1o * esimd::convert<float>(x128.template select<32, 2>(65).read())) * sc1;
                auto h0 = pairs_cur.template bit_cast_view<fp16>();
                acc0[0] += (esimd::convert<float>(h0.template select<32, 1>(0).read())
                                * esimd::convert<float>(x128.template select<32, 1>(0).read())
                          + esimd::convert<float>(h0.template select<32, 1>(32).read())
                                * esimd::convert<float>(x128.template select<32, 1>(32).read())) * sc0;

                if (p < kPairs - 1) {
                    pairs_cur = pairs_nxt;
                }
            } else {
                esimd_simd<uint8_t, 32> raw1 = wb.template select<32, 1>(s1 * 32).read();
                esimd_simd<float, 32> w1e = esimd::convert<float>(decode_std_nf4_h32(raw1 >> uint8_t(4)));
                esimd_simd<float, 32> w1o = esimd::convert<float>(decode_std_nf4_h32(raw1 & uint8_t(0xF)));

                esimd_simd<uint32_t, 32> pairs_nxt;
                if (p < kPairs - 1) {
                    pairs_nxt = esimd::slm_gather<uint32_t, 32>(
                        esimd::convert<uint32_t>(wb.template select<32, 1>((s0 + 2) * 32).read()) << 2);
                }

                auto h0 = pairs_cur.template bit_cast_view<fp16>();
                esimd_simd<float, 32> w0_lo = esimd::convert<float>(h0.template select<32, 1>(0).read());
                esimd_simd<float, 32> w0_hi = esimd::convert<float>(h0.template select<32, 1>(32).read());
#pragma unroll
                for (int r = 0; r < StaticRows; ++r) {
                    auto xu = esimd::block_load<uint32_t, 64>(
                        reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(r) * K + k0), props_x64);
                    auto x128 = xu.template bit_cast_view<bf16>();
                    acc1[r] += (w1e * esimd::convert<float>(x128.template select<32, 2>(64).read())
                              + w1o * esimd::convert<float>(x128.template select<32, 2>(65).read())) * sc1;
                    acc0[r] += (w0_lo * esimd::convert<float>(x128.template select<32, 1>(0).read())
                              + w0_hi * esimd::convert<float>(x128.template select<32, 1>(32).read())) * sc0;
                }

                if (p < kPairs - 1) {
                    pairs_cur = pairs_nxt;
                }
            }
        }
    };

    const int total_blks = K >> kKShift;
    const int b_per_t = (total_blks + KSplit - 1) / KSplit;
    const int b_start = k_tid * b_per_t;
    const int b_end = std::min(total_blks, b_start + b_per_t);

    if (valid_row && b_start < b_end) {
        auto w_cur = load_w(b_start << kKShift);
        auto s_cur = load_s(b_start << kGShift);
        for (int b = b_start; b < b_end - 1; ++b) {
            auto w_nxt = load_w((b + 1) << kKShift);
            auto s_nxt = load_s((b + 1) << kGShift);
            process_blk(w_cur, b << kKShift, s_cur);
            w_cur = w_nxt;
            s_cur = s_nxt;
        }
        process_blk(w_cur, (b_end - 1) << kKShift, s_cur);
    }

    float sums[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        esimd_simd<float, 32> acc = acc0[r] + acc1[r];
        sums[r] = reduce_simd32(acc);
    }

    if constexpr (KSplit == 1) {
        if constexpr (RowsPerWG >= 8) {
            if (coalesce) {
#pragma unroll
                for (int r = 0; r < StaticRows; ++r) {
                    esimd::slm_scalar_store<uint16_t>(
                        kTileOff + (r * RowsPerWG + local_row) * 2,
                        sycl::bit_cast<uint16_t>(bf16(sums[r])));
                }
                esimd::barrier();
                if (lid == 0) {
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        esimd_simd<uint16_t, RowsPerWG> tile =
                            esimd::slm_block_load<uint16_t, RowsPerWG>(kTileOff + r * RowsPerWG * 2);
                        esimd::block_store<uint16_t, RowsPerWG>(
                            reinterpret_cast<uint16_t*>(Y + static_cast<size_t>(r) * N + row_base), tile);
                    }
                }
                return;
            }
        }
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            Y[static_cast<size_t>(r) * N + n] = bf16(sums[r]);
        }
    } else {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            esimd::slm_scalar_store<float>(kLut256Half2Bytes + (lid * StaticRows + r) * 4, sums[r]);
        }
        esimd::barrier();
        if constexpr (RowsPerWG >= 8) {
            if (coalesce) {
                if (k_tid == 0) {
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        float total = sums[r];
#pragma unroll
                        for (int t = 1; t < KSplit; ++t) {
                            total += esimd::slm_scalar_load<float>(
                                kLut256Half2Bytes + ((local_row * KSplit + t) * StaticRows + r) * 4);
                        }
                        esimd::slm_scalar_store<uint16_t>(
                            kTileOff + (r * RowsPerWG + local_row) * 2,
                            sycl::bit_cast<uint16_t>(bf16(total)));
                    }
                }
                esimd::barrier();
                if (lid == 0) {
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        esimd_simd<uint16_t, RowsPerWG> tile =
                            esimd::slm_block_load<uint16_t, RowsPerWG>(kTileOff + r * RowsPerWG * 2);
                        esimd::block_store<uint16_t, RowsPerWG>(
                            reinterpret_cast<uint16_t*>(Y + static_cast<size_t>(r) * N + row_base), tile);
                    }
                }
                return;
            }
        }
        if (valid_row && k_tid == 0) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                float total = sums[r];
#pragma unroll
                for (int t = 1; t < KSplit; ++t) {
                    total += esimd::slm_scalar_load<float>(
                        kLut256Half2Bytes + ((local_row * KSplit + t) * StaticRows + r) * 4);
                }
                Y[static_cast<size_t>(r) * N + n] = bf16(total);
            }
        }
    }
}

template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ScaleBf16>
SYCL_ESIMD_FUNCTION inline void esimd_nf4_gemv_custom_body(
    sycl::nd_item<1> it,
    const uint8_t* W_packed,
    const void* scales,
    const float* qmap,
    const bf16* X,
    bf16* Y,
    int N,
    int K) {
    constexpr int kWgThreads = RowsPerWG * KSplit;
    constexpr int kStageBytes = (KSplit > 1 ? kWgThreads * StaticRows * 4 : 0);
    constexpr int kTileOff = (kLut256Half2Bytes + kStageBytes + 127) & ~127;
    constexpr int kTileBytes = (RowsPerWG >= 8) ? (RowsPerWG * StaticRows * 2) : 0;
    constexpr int kSlmBytes = kTileOff + kTileBytes;
    esimd::slm_init<kSlmBytes>();

    const int lid = static_cast<int>(it.get_local_linear_id());
    for (int b = lid; b < 256; b += kWgThreads) {
        const uint16_t u0 = sycl::bit_cast<uint16_t>(fp16(qmap[(b >> 4) & 0xF]));
        const uint16_t u1 = sycl::bit_cast<uint16_t>(fp16(qmap[b & 0xF]));
        esimd::slm_scalar_store<uint32_t>(
            b * 4, static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16));
    }
    esimd::barrier();

    const int row_base = static_cast<int>(it.get_group(0)) * RowsPerWG;
    const int local_row = lid / KSplit;
    const int k_tid = lid % KSplit;
    const int n = row_base + local_row;
    const bool valid_row = (n < N);
    const bool coalesce = (RowsPerWG >= 8) && ((row_base + RowsPerWG) <= N) &&
                          ((N & 7) == 0) &&
                          ((reinterpret_cast<std::uintptr_t>(Y) & 15u) == 0);
    if constexpr (KSplit == 1) {
        if (!valid_row) return;
    }

    const int half_k = K >> 1;
    const int num_groups = K >> 6;
    const uint8_t* w_row = W_packed + static_cast<size_t>(n) * half_k;
    const size_t s_off = static_cast<size_t>(n) * num_groups;

    constexpr int kSubs = BlockBytes / 32;
    constexpr int kKShift = (BlockBytes == 256) ? 9 : 8;
    constexpr int kGShift = (BlockBytes == 256) ? 3 : 2;

    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_s{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    auto load_w = [&](int k) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, BlockBytes> {
        auto u = esimd::block_load<uint32_t, BlockBytes / 4>(
            reinterpret_cast<const uint32_t*>(w_row + (k >> 1)), props_w64);
        return u.template bit_cast_view<uint8_t>().read();
    };
    auto load_s = [&](int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, kSubs> {
        if constexpr (ScaleBf16) {
            return esimd::convert<float>(esimd::block_load<bf16, kSubs>(
                static_cast<const bf16*>(scales) + s_off + g, props_s));
        } else {
            return esimd::block_load<float, kSubs>(
                static_cast<const float*>(scales) + s_off + g, props_s);
        }
    };

    esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

    auto process_blk = [&](esimd_simd<uint8_t, BlockBytes>& wb, int k_base,
                           esimd_simd<float, kSubs>& scv) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int sub = 0; sub < kSubs; ++sub) {
            const int k = k_base + (sub << 6);
            const float sc = scv[sub];
            esimd_simd<uint32_t, 32> off =
                esimd::convert<uint32_t>(wb.template select<32, 1>(sub * 32).read()) << 2;
            esimd_simd<uint32_t, 32> pairs = esimd::slm_gather<uint32_t, 32>(off);
            auto w_h64 = pairs.template bit_cast_view<fp16>();
            esimd_simd<float, 32> w_lo = esimd::convert<float>(w_h64.template select<32, 1>(0).read());
            esimd_simd<float, 32> w_hi = esimd::convert<float>(w_h64.template select<32, 1>(32).read());
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                esimd_simd<bf16, 64> x64 =
                    esimd::block_load<bf16, 64>(X + static_cast<size_t>(r) * K + k, props_x64);
                esimd_simd<float, 32> x_lo = esimd::convert<float>(x64.template select<32, 1>(0).read());
                esimd_simd<float, 32> x_hi = esimd::convert<float>(x64.template select<32, 1>(32).read());
                acc[r] += (w_lo * x_lo + w_hi * x_hi) * sc;
            }
        }
    };

    const int total_blks = K >> kKShift;
    const int b_per_t = (total_blks + KSplit - 1) / KSplit;
    const int b_start = k_tid * b_per_t;
    const int b_end = std::min(total_blks, b_start + b_per_t);

    if (valid_row && b_start < b_end) {
        auto w_cur = load_w(b_start << kKShift);
        auto s_cur = load_s(b_start << kGShift);
        for (int b = b_start; b < b_end - 1; ++b) {
            auto w_nxt = load_w((b + 1) << kKShift);
            auto s_nxt = load_s((b + 1) << kGShift);
            process_blk(w_cur, b << kKShift, s_cur);
            w_cur = w_nxt;
            s_cur = s_nxt;
        }
        process_blk(w_cur, (b_end - 1) << kKShift, s_cur);
    }

    float sums[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        sums[r] = reduce_simd32(acc[r]);
    }

    if constexpr (KSplit == 1) {
        if constexpr (RowsPerWG >= 8) {
            if (coalesce) {
#pragma unroll
                for (int r = 0; r < StaticRows; ++r) {
                    esimd::slm_scalar_store<uint16_t>(
                        kTileOff + (r * RowsPerWG + local_row) * 2,
                        sycl::bit_cast<uint16_t>(bf16(sums[r])));
                }
                esimd::barrier();
                if (lid == 0) {
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        esimd_simd<uint16_t, RowsPerWG> tile =
                            esimd::slm_block_load<uint16_t, RowsPerWG>(kTileOff + r * RowsPerWG * 2);
                        esimd::block_store<uint16_t, RowsPerWG>(
                            reinterpret_cast<uint16_t*>(Y + static_cast<size_t>(r) * N + row_base), tile);
                    }
                }
                return;
            }
        }
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            Y[static_cast<size_t>(r) * N + n] = bf16(sums[r]);
        }
    } else {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            esimd::slm_scalar_store<float>(kLut256Half2Bytes + (lid * StaticRows + r) * 4, sums[r]);
        }
        esimd::barrier();
        if constexpr (RowsPerWG >= 8) {
            if (coalesce) {
                if (k_tid == 0) {
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        float total = sums[r];
#pragma unroll
                        for (int t = 1; t < KSplit; ++t) {
                            total += esimd::slm_scalar_load<float>(
                                kLut256Half2Bytes + ((local_row * KSplit + t) * StaticRows + r) * 4);
                        }
                        esimd::slm_scalar_store<uint16_t>(
                            kTileOff + (r * RowsPerWG + local_row) * 2,
                            sycl::bit_cast<uint16_t>(bf16(total)));
                    }
                }
                esimd::barrier();
                if (lid == 0) {
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        esimd_simd<uint16_t, RowsPerWG> tile =
                            esimd::slm_block_load<uint16_t, RowsPerWG>(kTileOff + r * RowsPerWG * 2);
                        esimd::block_store<uint16_t, RowsPerWG>(
                            reinterpret_cast<uint16_t*>(Y + static_cast<size_t>(r) * N + row_base), tile);
                    }
                }
                return;
            }
        }
        if (valid_row && k_tid == 0) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                float total = sums[r];
#pragma unroll
                for (int t = 1; t < KSplit; ++t) {
                    total += esimd::slm_scalar_load<float>(
                        kLut256Half2Bytes + ((local_row * KSplit + t) * StaticRows + r) * 4);
                }
                Y[static_cast<size_t>(r) * N + n] = bf16(total);
            }
        }
    }
}

template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ScaleBf16>
struct EsimdNf4GemvStdKernel {
    const uint8_t* W_packed;
    const void* scales;
    const bf16* X;
    bf16* Y;
    int N;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_nf4_gemv_std_ovl_body<RowsPerWG, KSplit, BlockBytes, StaticRows, ScaleBf16>(
            it, W_packed, scales, X, Y, N, K);
    }
};

template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ScaleBf16>
struct EsimdNf4GemvCustomMapKernel {
    const uint8_t* W_packed;
    const void* scales;
    const float* qmap;
    const bf16* X;
    bf16* Y;
    int N;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_nf4_gemv_custom_body<RowsPerWG, KSplit, BlockBytes, StaticRows, ScaleBf16>(
            it, W_packed, scales, qmap, X, Y, N, K);
    }
};

template <int RowsPerWG, int KSplit, int StaticRows, bool ScaleBf16, bool StandardMap>
SYCL_ESIMD_FUNCTION inline void esimd_nf4_gate_up_swiglu_body(
    sycl::nd_item<1> it,
    const uint8_t* W_packed,
    const void* scales,
    const float* qmap,
    const bf16* X,
    bf16* Y,
    int ff_dim,
    int K) {
    constexpr int kWgThreads = RowsPerWG * KSplit;
    constexpr int kSlmBytes = kLut256Half2Bytes + (KSplit > 1 ? kWgThreads * StaticRows * 8 : 0);
    esimd::slm_init<kSlmBytes>();

    const int lid = static_cast<int>(it.get_local_linear_id());
    if constexpr (StandardMap) {
        for (int b = lid; b < 256; b += kWgThreads) {
            const uint16_t u0 = sycl::bit_cast<uint16_t>(fp16(kDefaultNf4QuantMap[(b >> 4) & 0xF]));
            const uint16_t u1 = sycl::bit_cast<uint16_t>(fp16(kDefaultNf4QuantMap[b & 0xF]));
            esimd::slm_scalar_store<uint32_t>(
                b * 4, static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16));
        }
    } else {
        for (int b = lid; b < 256; b += kWgThreads) {
            const uint16_t u0 = sycl::bit_cast<uint16_t>(fp16(qmap[(b >> 4) & 0xF]));
            const uint16_t u1 = sycl::bit_cast<uint16_t>(fp16(qmap[b & 0xF]));
            esimd::slm_scalar_store<uint32_t>(
                b * 4, static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16));
        }
    }
    esimd::barrier();

    const int local_row = lid / KSplit;
    const int k_tid = lid % KSplit;
    const int row = static_cast<int>(it.get_group(0)) * RowsPerWG + local_row;
    const bool valid_row = (row < ff_dim);
    if constexpr (KSplit == 1) {
        if (!valid_row) return;
    }

    const int half_k = K >> 1;
    const int num_groups = K >> 6;
    const uint8_t* gw_row = W_packed + static_cast<size_t>(row) * half_k;
    const uint8_t* uw_row = W_packed + static_cast<size_t>(ff_dim + row) * half_k;
    const size_t gs_off = static_cast<size_t>(row) * num_groups;
    const size_t us_off = static_cast<size_t>(ff_dim + row) * num_groups;

    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_s{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    auto load_w128 = [&](const uint8_t* base, int k) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 128> {
        auto u = esimd::block_load<uint32_t, 32>(
            reinterpret_cast<const uint32_t*>(base + (k >> 1)), props_w64);
        return u.template bit_cast_view<uint8_t>().read();
    };
    auto load_s4 = [&](size_t base_off, int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
        if constexpr (ScaleBf16) {
            return esimd::convert<float>(esimd::block_load<bf16, 4>(
                static_cast<const bf16*>(scales) + base_off + g, props_s));
        } else {
            return esimd::block_load<float, 4>(
                static_cast<const float*>(scales) + base_off + g, props_s);
        }
    };

    esimd_simd<float, 32> g_acc[StaticRows];
    esimd_simd<float, 32> u_acc[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        g_acc[r] = 0.0f;
        u_acc[r] = 0.0f;
    }

    auto process_256 = [&](esimd_simd<uint8_t, 128>& gwb, esimd_simd<uint8_t, 128>& uwb,
                           int k_base, esimd_simd<float, 4>& gscv,
                           esimd_simd<float, 4>& uscv) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k = k_base + (sub << 6);
            const float gsc = gscv[sub];
            const float usc = uscv[sub];
            esimd_simd<uint32_t, 32> goff =
                esimd::convert<uint32_t>(gwb.template select<32, 1>(sub * 32).read()) << 2;
            esimd_simd<uint32_t, 32> gpairs = esimd::slm_gather<uint32_t, 32>(goff);

            if constexpr (StandardMap) {
                if constexpr (StaticRows == 1) {
                    esimd_simd<bf16, 64> x64 = esimd::block_load<bf16, 64>(X + k, props_x64);
                    esimd_simd<uint8_t, 32> uraw = uwb.template select<32, 1>(sub * 32).read();
                    esimd_simd<float, 32> uwe = esimd::convert<float>(decode_std_nf4_h32(uraw >> uint8_t(4)));
                    esimd_simd<float, 32> uwo = esimd::convert<float>(decode_std_nf4_h32(uraw & uint8_t(0xF)));
                    u_acc[0] += (uwe * esimd::convert<float>(x64.template select<32, 2>(0).read())
                               + uwo * esimd::convert<float>(x64.template select<32, 2>(1).read())) * usc;
                    auto gh64 = gpairs.template bit_cast_view<fp16>();
                    g_acc[0] += (esimd::convert<float>(gh64.template select<32, 1>(0).read())
                                     * esimd::convert<float>(x64.template select<32, 1>(0).read())
                               + esimd::convert<float>(gh64.template select<32, 1>(32).read())
                                     * esimd::convert<float>(x64.template select<32, 1>(32).read())) * gsc;
                } else {
                    esimd_simd<uint8_t, 32> uraw = uwb.template select<32, 1>(sub * 32).read();
                    esimd_simd<float, 32> uwe = esimd::convert<float>(decode_std_nf4_h32(uraw >> uint8_t(4)));
                    esimd_simd<float, 32> uwo = esimd::convert<float>(decode_std_nf4_h32(uraw & uint8_t(0xF)));
                    auto gh64 = gpairs.template bit_cast_view<fp16>();
                    esimd_simd<float, 32> gw_lo = esimd::convert<float>(gh64.template select<32, 1>(0).read());
                    esimd_simd<float, 32> gw_hi = esimd::convert<float>(gh64.template select<32, 1>(32).read());
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        esimd_simd<bf16, 64> x64 =
                            esimd::block_load<bf16, 64>(X + static_cast<size_t>(r) * K + k, props_x64);
                        u_acc[r] += (uwe * esimd::convert<float>(x64.template select<32, 2>(0).read())
                                   + uwo * esimd::convert<float>(x64.template select<32, 2>(1).read())) * usc;
                        g_acc[r] += (gw_lo * esimd::convert<float>(x64.template select<32, 1>(0).read())
                                   + gw_hi * esimd::convert<float>(x64.template select<32, 1>(32).read())) * gsc;
                    }
                }
            } else {
                esimd_simd<uint32_t, 32> uoff =
                    esimd::convert<uint32_t>(uwb.template select<32, 1>(sub * 32).read()) << 2;
                esimd_simd<uint32_t, 32> upairs = esimd::slm_gather<uint32_t, 32>(uoff);
                auto gh64 = gpairs.template bit_cast_view<fp16>();
                esimd_simd<float, 32> gw_lo = esimd::convert<float>(gh64.template select<32, 1>(0).read());
                esimd_simd<float, 32> gw_hi = esimd::convert<float>(gh64.template select<32, 1>(32).read());
                auto uh64 = upairs.template bit_cast_view<fp16>();
                esimd_simd<float, 32> uw_lo = esimd::convert<float>(uh64.template select<32, 1>(0).read());
                esimd_simd<float, 32> uw_hi = esimd::convert<float>(uh64.template select<32, 1>(32).read());
#pragma unroll
                for (int r = 0; r < StaticRows; ++r) {
                    esimd_simd<bf16, 64> x64 =
                        esimd::block_load<bf16, 64>(X + static_cast<size_t>(r) * K + k, props_x64);
                    esimd_simd<float, 32> x_lo = esimd::convert<float>(x64.template select<32, 1>(0).read());
                    esimd_simd<float, 32> x_hi = esimd::convert<float>(x64.template select<32, 1>(32).read());
                    g_acc[r] += (gw_lo * x_lo + gw_hi * x_hi) * gsc;
                    u_acc[r] += (uw_lo * x_lo + uw_hi * x_hi) * usc;
                }
            }
        }
    };

    const int total_blks = K >> 8;
    const int b_per_t = (total_blks + KSplit - 1) / KSplit;
    const int b_start = k_tid * b_per_t;
    const int b_end = std::min(total_blks, b_start + b_per_t);

    if (valid_row && b_start < b_end) {
        auto gw_cur = load_w128(gw_row, b_start << 8);
        auto uw_cur = load_w128(uw_row, b_start << 8);
        auto gs_cur = load_s4(gs_off, b_start << 2);
        auto us_cur = load_s4(us_off, b_start << 2);
        for (int b = b_start; b < b_end - 1; ++b) {
            auto gw_nxt = load_w128(gw_row, (b + 1) << 8);
            auto uw_nxt = load_w128(uw_row, (b + 1) << 8);
            auto gs_nxt = load_s4(gs_off, (b + 1) << 2);
            auto us_nxt = load_s4(us_off, (b + 1) << 2);
            process_256(gw_cur, uw_cur, b << 8, gs_cur, us_cur);
            gw_cur = gw_nxt;
            uw_cur = uw_nxt;
            gs_cur = gs_nxt;
            us_cur = us_nxt;
        }
        process_256(gw_cur, uw_cur, (b_end - 1) << 8, gs_cur, us_cur);
    }

    float gsums[StaticRows], usums[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        gsums[r] = reduce_simd32(g_acc[r]);
        usums[r] = reduce_simd32(u_acc[r]);
    }

    if constexpr (KSplit == 1) {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            const float sig = 1.0f / (1.0f + sycl::exp(-gsums[r]));
            Y[static_cast<size_t>(r) * ff_dim + row] = bf16((gsums[r] * sig) * usums[r]);
        }
    } else {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            esimd::slm_scalar_store<float>(kLut256Half2Bytes + (lid * StaticRows + r) * 8 + 0, gsums[r]);
            esimd::slm_scalar_store<float>(kLut256Half2Bytes + (lid * StaticRows + r) * 8 + 4, usums[r]);
        }
        esimd::barrier();
        if (valid_row && k_tid == 0) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                float gt = gsums[r], ut = usums[r];
#pragma unroll
                for (int t = 1; t < KSplit; ++t) {
                    gt += esimd::slm_scalar_load<float>(
                        kLut256Half2Bytes + ((local_row * KSplit + t) * StaticRows + r) * 8 + 0);
                    ut += esimd::slm_scalar_load<float>(
                        kLut256Half2Bytes + ((local_row * KSplit + t) * StaticRows + r) * 8 + 4);
                }
                const float sig = 1.0f / (1.0f + sycl::exp(-gt));
                Y[static_cast<size_t>(r) * ff_dim + row] = bf16((gt * sig) * ut);
            }
        }
    }
}

template <int RowsPerWG, int KSplit, int StaticRows, bool ScaleBf16>
struct EsimdNf4GateUpSwigluStdKernel {
    const uint8_t* W_packed;
    const void* scales;
    const bf16* X;
    bf16* Y;
    int ff_dim;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_nf4_gate_up_swiglu_body<RowsPerWG, KSplit, StaticRows, ScaleBf16, true>(
            it, W_packed, scales, nullptr, X, Y, ff_dim, K);
    }
};

template <int RowsPerWG, int KSplit, int StaticRows, bool ScaleBf16>
struct EsimdNf4GateUpSwigluCustomMapKernel {
    const uint8_t* W_packed;
    const void* scales;
    const float* qmap;
    const bf16* X;
    bf16* Y;
    int ff_dim;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_nf4_gate_up_swiglu_body<RowsPerWG, KSplit, StaticRows, ScaleBf16, false>(
            it, W_packed, scales, qmap, X, Y, ff_dim, K);
    }
};

inline bool esimd_nf4_gemv_eligible(const TensorView& W_packed, const TensorView& absmax,
                                    const TensorView& x, int group_size, int rows) {
    const int N = static_cast<int>(W_packed.shape[0]);
    const int K = static_cast<int>(W_packed.shape[1]) * 2;
    if (group_size != 64 || N <= 0 || K <= 0 || (K & 255) != 0 || rows < 1 || rows > 4) {
        return false;
    }
    return ((reinterpret_cast<uintptr_t>(W_packed.data) & 63u) == 0) &&
           ((reinterpret_cast<uintptr_t>(x.data) & 63u) == 0) &&
           ((reinterpret_cast<uintptr_t>(absmax.data) & 7u) == 0);
}

inline bool esimd_nf4_gate_up_eligible(const TensorView& W_packed, const TensorView& absmax,
                                       const TensorView& x, int group_size, int rows) {
    const int ff_dim = static_cast<int>(W_packed.shape[0] / 2);
    const int K = static_cast<int>(W_packed.shape[1]) * 2;
    if (group_size != 64 || (W_packed.shape[0] & 1) != 0 || ff_dim <= 0 || K <= 0 ||
        (K & 255) != 0 || rows < 1 || rows > 4) {
        return false;
    }
    return ((reinterpret_cast<uintptr_t>(W_packed.data) & 63u) == 0) &&
           ((reinterpret_cast<uintptr_t>(x.data) & 63u) == 0) &&
           ((reinterpret_cast<uintptr_t>(absmax.data) & 7u) == 0);
}

template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ScaleBf16>
void launch_esimd_gemv_eager(sycl::queue& q, const uint8_t* wp, const void* sp,
                             const float* qp, const bf16* xp, bf16* yp, int N, int K) {
    constexpr int kWg = RowsPerWG * KSplit;
    const size_t wgs = static_cast<size_t>((N + RowsPerWG - 1) / RowsPerWG);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg));
    if (qp == nullptr) {
        q.parallel_for(ndr, EsimdNf4GemvStdKernel<RowsPerWG, KSplit, BlockBytes, StaticRows, ScaleBf16>{
            wp, sp, xp, yp, N, K});
    } else {
        q.parallel_for(ndr, EsimdNf4GemvCustomMapKernel<RowsPerWG, KSplit, BlockBytes, StaticRows, ScaleBf16>{
            wp, sp, qp, xp, yp, N, K});
    }
}

template <int StaticRows, bool ScaleBf16>
void dispatch_esimd_gemv_eager_rows(sycl::queue& q, const uint8_t* wp, const void* sp,
                                    const float* qp, const bf16* xp, bf16* yp, int N, int K) {
    if constexpr (StaticRows == 1) {
        if ((K & 511) == 0) {
            const int total_blks = K >> 9;
            if (N <= 8192 && K >= 10240 && total_blks >= 4) {
                launch_esimd_gemv_eager<8, 4, 256, 1, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
            } else if (N >= 12288 && K >= 4096 && total_blks >= 2) {
                launch_esimd_gemv_eager<16, 2, 256, 1, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
            } else if (K >= 4096 && total_blks >= 2) {
                launch_esimd_gemv_eager<32, 2, 256, 1, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
            } else if (N <= 4096 && K == 512) {
                launch_esimd_gemv_eager<32, 2, 128, 1, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
            } else {
                launch_esimd_gemv_eager<64, 1, 256, 1, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
            }
        } else {
            const int total_blks = K >> 8;
            if (K >= 4096 && total_blks >= 2) {
                launch_esimd_gemv_eager<32, 2, 128, 1, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
            } else {
                launch_esimd_gemv_eager<64, 1, 128, 1, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
            }
        }
    } else if constexpr (StaticRows == 2) {
        if ((K & 511) == 0) {
            const int total_blks = K >> 9;
            if (N <= 4096 && K >= 4096 && total_blks >= 2) {
                launch_esimd_gemv_eager<16, 2, 256, 2, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
            } else if (K >= 4096 && total_blks >= 2) {
                launch_esimd_gemv_eager<32, 2, 256, 2, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
            } else {
                launch_esimd_gemv_eager<64, 1, 256, 2, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
            }
        } else {
            const int total_blks = K >> 8;
            if (K >= 4096 && total_blks >= 2) {
                launch_esimd_gemv_eager<32, 2, 128, 2, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
            } else {
                launch_esimd_gemv_eager<64, 1, 128, 2, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
            }
        }
    } else {
        const int total_blks = K >> 8;
        if (K >= 4096 && total_blks >= 2) {
            launch_esimd_gemv_eager<32, 2, 128, StaticRows, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
        } else {
            launch_esimd_gemv_eager<64, 1, 128, StaticRows, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
        }
    }
}

template <int StaticRows, bool ScaleBf16>
void dispatch_esimd_gate_up_eager_rows(sycl::queue& q, const uint8_t* wp, const void* sp,
                                       const float* qp, const bf16* xp, bf16* yp, int ff_dim, int K) {
    const int total_blks = K >> 8;
    if (ff_dim <= 1024 && total_blks >= 4) {
        const size_t wgs = static_cast<size_t>((ff_dim + 7) / 8);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32));
        if (qp == nullptr) {
            q.parallel_for(ndr, EsimdNf4GateUpSwigluStdKernel<8, 4, StaticRows, ScaleBf16>{
                wp, sp, xp, yp, ff_dim, K});
        } else {
            q.parallel_for(ndr, EsimdNf4GateUpSwigluCustomMapKernel<8, 4, StaticRows, ScaleBf16>{
                wp, sp, qp, xp, yp, ff_dim, K});
        }
        return;
    }
    const bool use_k2 = (qp != nullptr) && (StaticRows == 1) && (K >= 4096) && (total_blks >= 2);
    if (use_k2) {
        const size_t wgs = static_cast<size_t>((ff_dim + 31) / 32);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 64), sycl::range<1>(64));
        q.parallel_for(ndr, EsimdNf4GateUpSwigluCustomMapKernel<32, 2, StaticRows, ScaleBf16>{
            wp, sp, qp, xp, yp, ff_dim, K});
    } else {
        const size_t wgs = static_cast<size_t>((ff_dim + 63) / 64);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 64), sycl::range<1>(64));
        if (qp == nullptr) {
            q.parallel_for(ndr, EsimdNf4GateUpSwigluStdKernel<64, 1, StaticRows, ScaleBf16>{
                wp, sp, xp, yp, ff_dim, K});
        } else {
            q.parallel_for(ndr, EsimdNf4GateUpSwigluCustomMapKernel<64, 1, StaticRows, ScaleBf16>{
                wp, sp, qp, xp, yp, ff_dim, K});
        }
    }
}

template <typename KernelT, int RowsPerWG, int KSplit>
std::string append_esimd_nf4_kernel_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const std::string& key, bool custom_map,
                                       const uint8_t* wp, const void* sp, const float* qp,
                                       const bf16* xp, bf16* yp, int N, int K) {
    const uint32_t expected_args = custom_map ? 7u : 6u;
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<KernelT>(ctx, key, expected_args).ze_kernel;
    uint32_t arg = 0;
    ze_check(zeKernelSetArgumentValue(zk, arg++, sizeof(wp), &wp), "esimd_nf4 wp");
    ze_check(zeKernelSetArgumentValue(zk, arg++, sizeof(sp), &sp), "esimd_nf4 sp");
    if (custom_map) {
        ze_check(zeKernelSetArgumentValue(zk, arg++, sizeof(qp), &qp), "esimd_nf4 qp");
    }
    ze_check(zeKernelSetArgumentValue(zk, arg++, sizeof(xp), &xp), "esimd_nf4 xp");
    ze_check(zeKernelSetArgumentValue(zk, arg++, sizeof(yp), &yp), "esimd_nf4 yp");
    ze_check(zeKernelSetArgumentValue(zk, arg++, sizeof(N), &N), "esimd_nf4 N");
    ze_check(zeKernelSetArgumentValue(zk, arg++, sizeof(K), &K), "esimd_nf4 K");
    constexpr uint32_t wg_threads = static_cast<uint32_t>(RowsPerWG * KSplit);
    const uint32_t wgs = static_cast<uint32_t>((N + RowsPerWG - 1) / RowsPerWG);
    ze_check(zeKernelSetGroupSize(zk, wg_threads, 1, 1), "setGroupSize(esimd_nf4)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(esimd_nf4)");
    return key;
}

template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ScaleBf16>
std::string launch_esimd_gemv_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const uint8_t* wp, const void* sp, const float* qp,
                                 const bf16* xp, bf16* yp, int N, int K) {
    const std::string suffix =
        "_" + std::to_string(BlockBytes) + "_" + std::to_string(RowsPerWG) + "k" +
        std::to_string(KSplit) + "_r" + std::to_string(StaticRows) +
        (ScaleBf16 ? "_bf16" : "_f32");
    if (qp == nullptr) {
        return append_esimd_nf4_kernel_l0<
            EsimdNf4GemvStdKernel<RowsPerWG, KSplit, BlockBytes, StaticRows, ScaleBf16>,
            RowsPerWG, KSplit>(ctx, cmd_list, "esimd_nf4_ovl" + suffix, false, wp, sp, nullptr, xp, yp, N, K);
    }
    return append_esimd_nf4_kernel_l0<
        EsimdNf4GemvCustomMapKernel<RowsPerWG, KSplit, BlockBytes, StaticRows, ScaleBf16>,
        RowsPerWG, KSplit>(ctx, cmd_list, "esimd_nf4_cm" + suffix, true, wp, sp, qp, xp, yp, N, K);
}

template <int StaticRows, bool ScaleBf16>
std::string dispatch_esimd_gemv_l0_rows(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const uint8_t* wp, const void* sp, const float* qp,
                                        const bf16* xp, bf16* yp, int N, int K) {
    if constexpr (StaticRows == 1) {
        if ((K & 511) == 0) {
            const int total_blks = K >> 9;
            if (N <= 8192 && K >= 10240 && total_blks >= 4) {
                return launch_esimd_gemv_l0<8, 4, 256, 1, ScaleBf16>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
            }
            if (N >= 12288 && K >= 4096 && total_blks >= 2) {
                return launch_esimd_gemv_l0<16, 2, 256, 1, ScaleBf16>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
            }
            if (K >= 4096 && total_blks >= 2) {
                return launch_esimd_gemv_l0<32, 2, 256, 1, ScaleBf16>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
            }
            if (N <= 4096 && K == 512) {
                return launch_esimd_gemv_l0<32, 2, 128, 1, ScaleBf16>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
            }
            return launch_esimd_gemv_l0<64, 1, 256, 1, ScaleBf16>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
        }
        const int total_blks = K >> 8;
        if (K >= 4096 && total_blks >= 2) {
            return launch_esimd_gemv_l0<32, 2, 128, 1, ScaleBf16>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
        }
        return launch_esimd_gemv_l0<64, 1, 128, 1, ScaleBf16>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
    } else if constexpr (StaticRows == 2) {
        if ((K & 511) == 0) {
            const int total_blks = K >> 9;
            if (N <= 4096 && K >= 4096 && total_blks >= 2) {
                return launch_esimd_gemv_l0<16, 2, 256, 2, ScaleBf16>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
            }
            if (K >= 4096 && total_blks >= 2) {
                return launch_esimd_gemv_l0<32, 2, 256, 2, ScaleBf16>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
            }
            return launch_esimd_gemv_l0<64, 1, 256, 2, ScaleBf16>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
        }
        const int total_blks = K >> 8;
        if (K >= 4096 && total_blks >= 2) {
            return launch_esimd_gemv_l0<32, 2, 128, 2, ScaleBf16>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
        }
        return launch_esimd_gemv_l0<64, 1, 128, 2, ScaleBf16>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
    } else {
        const int total_blks = K >> 8;
        if (K >= 4096 && total_blks >= 2) {
            return launch_esimd_gemv_l0<32, 2, 128, StaticRows, ScaleBf16>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
        }
        return launch_esimd_gemv_l0<64, 1, 128, StaticRows, ScaleBf16>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
    }
}

template <int StaticRows, bool ScaleBf16>
std::string dispatch_esimd_gate_up_l0_rows(Context& ctx, ze_command_list_handle_t cmd_list,
                                           const uint8_t* wp, const void* sp, const float* qp,
                                           const bf16* xp, bf16* yp, int ff_dim, int K) {
    const std::string r_suf = "_r" + std::to_string(StaticRows) + (ScaleBf16 ? "_bf16" : "_f32");
    if (ff_dim <= 1024 && (K >> 8) >= 4) {
        if (qp == nullptr) {
            return append_esimd_nf4_kernel_l0<
                EsimdNf4GateUpSwigluStdKernel<8, 4, StaticRows, ScaleBf16>, 8, 4>(
                ctx, cmd_list, "esimd_nf4_gu_ovl_8k4" + r_suf, false, wp, sp, nullptr, xp, yp, ff_dim, K);
        }
        return append_esimd_nf4_kernel_l0<
            EsimdNf4GateUpSwigluCustomMapKernel<8, 4, StaticRows, ScaleBf16>, 8, 4>(
            ctx, cmd_list, "esimd_nf4_gu_cm_8k4" + r_suf, true, wp, sp, qp, xp, yp, ff_dim, K);
    }
    const bool use_k2 = (qp != nullptr) && (StaticRows == 1) && (K >= 4096) && ((K >> 8) >= 2);
    if (use_k2) {
        return append_esimd_nf4_kernel_l0<
            EsimdNf4GateUpSwigluCustomMapKernel<32, 2, StaticRows, ScaleBf16>, 32, 2>(
            ctx, cmd_list, "esimd_nf4_gu_cm_k2" + r_suf, true, wp, sp, qp, xp, yp, ff_dim, K);
    }
    if (qp == nullptr) {
        return append_esimd_nf4_kernel_l0<
            EsimdNf4GateUpSwigluStdKernel<64, 1, StaticRows, ScaleBf16>, 64, 1>(
            ctx, cmd_list, "esimd_nf4_gu_ovl_k1" + r_suf, false, wp, sp, nullptr, xp, yp, ff_dim, K);
    }
    return append_esimd_nf4_kernel_l0<
        EsimdNf4GateUpSwigluCustomMapKernel<64, 1, StaticRows, ScaleBf16>, 64, 1>(
        ctx, cmd_list, "esimd_nf4_gu_cm_k1" + r_suf, true, wp, sp, qp, xp, yp, ff_dim, K);
}

// --- High-Bandwidth Zero-LUT ESIMD INT4Sym GEMV & GateUpSwiGLU GEMV ---
// Symmetric INT4 (q in [-8, 7], stored as q+8; high nibble=even, low=odd).
// Eliminates the 256-entry SLM LUT and every slm_gather compared to NF4.

template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ScaleBf16, bool S4Ba = false>
SYCL_ESIMD_FUNCTION inline void esimd_int4_sym_gemv_body(
    sycl::nd_item<1> it,
    const uint8_t* W_packed,
    const void* scales,
    const bf16* X,
    bf16* Y,
    int N,
    int K) {
    constexpr int kWgThreads = RowsPerWG * KSplit;
    constexpr int kStageBytes = (KSplit > 1 ? kWgThreads * StaticRows * 4 : 0);
    constexpr int kTileOff = (kStageBytes + 127) & ~127;
    constexpr int kTileBytes = (RowsPerWG >= 8) ? (RowsPerWG * StaticRows * 2) : 0;
    if constexpr ((kTileOff + kTileBytes) > 0) {
        esimd::slm_init<kTileOff + kTileBytes>();
    }

    const int lid = static_cast<int>(it.get_local_linear_id());
    const int row_base = static_cast<int>(it.get_group(0)) * RowsPerWG;
    const int local_row = lid / KSplit;
    const int k_tid = lid % KSplit;
    const int n = row_base + local_row;
    const bool valid_row = (n < N);
    const bool coalesce = (RowsPerWG >= 8) && ((row_base + RowsPerWG) <= N) &&
                          ((N & 7) == 0) &&
                          ((reinterpret_cast<std::uintptr_t>(Y) & 15u) == 0);
    if constexpr (KSplit == 1) {
        if (!valid_row) return;
    }

    const int half_k = K >> 1;
    const int num_groups = K >> 6; // group_size == 64
    const uint8_t* w_row = W_packed + static_cast<size_t>(n) * half_k;
    const size_t s_off = static_cast<size_t>(n) * num_groups;

    constexpr int kSubs = BlockBytes / 32;
    constexpr int kKShift = (BlockBytes == 256) ? 9 : 8;
    constexpr int kGShift = (BlockBytes == 256) ? 3 : 2;

    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_s{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    auto load_w = [&](int k) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, BlockBytes> {
        auto u = esimd::block_load<uint32_t, BlockBytes / 4>(
            reinterpret_cast<const uint32_t*>(w_row + (k >> 1)), props_w64);
        return u.template bit_cast_view<uint8_t>().read();
    };
    auto load_s = [&](int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, kSubs> {
        if constexpr (ScaleBf16) {
            return esimd::convert<float>(esimd::block_load<bf16, kSubs>(
                static_cast<const bf16*>(scales) + s_off + g, props_s));
        } else {
            return esimd::block_load<float, kSubs>(
                static_cast<const float*>(scales) + s_off + g, props_s);
        }
    };

    esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

    auto process_blk = [&](esimd_simd<uint8_t, BlockBytes>& wb, int k_base,
                           esimd_simd<float, kSubs>& scv) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int sub = 0; sub < kSubs; ++sub) {
            const int k = k_base + (sub << 6);
            const float sc = scv[sub];
            esimd_simd<uint8_t, 32> raw = wb.template select<32, 1>(sub * 32).read();
            esimd_simd<float, 32> we, wo;
            if constexpr (S4Ba) {
                raw ^= uint8_t(0x88);
                we = esimd::convert<float>(esimd::convert<int16_t>(raw & uint8_t(0xF)) - int16_t(8));
                wo = esimd::convert<float>(esimd::convert<int16_t>(raw >> uint8_t(4)) - int16_t(8));
            } else {
                we = esimd::convert<float>(esimd::convert<int16_t>(raw >> uint8_t(4)) - int16_t(8));
                wo = esimd::convert<float>(esimd::convert<int16_t>(raw & uint8_t(0xF)) - int16_t(8));
            }
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                esimd_simd<bf16, 64> x64 =
                    esimd::block_load<bf16, 64>(X + static_cast<size_t>(r) * K + k, props_x64);
                acc[r] += (we * esimd::convert<float>(x64.template select<32, 2>(0).read())
                         + wo * esimd::convert<float>(x64.template select<32, 2>(1).read())) * sc;
            }
        }
    };

    const int total_blks = K >> kKShift;
    const int b_per_t = (total_blks + KSplit - 1) / KSplit;
    const int b_start = k_tid * b_per_t;
    const int b_end = std::min(total_blks, b_start + b_per_t);

    if (valid_row && b_start < b_end) {
        auto w_cur = load_w(b_start << kKShift);
        auto s_cur = load_s(b_start << kGShift);
        for (int b = b_start; b < b_end - 1; ++b) {
            auto w_nxt = load_w((b + 1) << kKShift);
            auto s_nxt = load_s((b + 1) << kGShift);
            process_blk(w_cur, b << kKShift, s_cur);
            w_cur = w_nxt;
            s_cur = s_nxt;
        }
        process_blk(w_cur, (b_end - 1) << kKShift, s_cur);
    }

    float sums[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        sums[r] = reduce_simd32(acc[r]);
    }

    if constexpr (KSplit == 1) {
        if constexpr (RowsPerWG >= 8) {
            if (coalesce) {
#pragma unroll
                for (int r = 0; r < StaticRows; ++r) {
                    esimd::slm_scalar_store<uint16_t>(
                        kTileOff + (r * RowsPerWG + local_row) * 2,
                        sycl::bit_cast<uint16_t>(bf16(sums[r])));
                }
                esimd::barrier();
                if (lid == 0) {
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        esimd_simd<uint16_t, RowsPerWG> tile =
                            esimd::slm_block_load<uint16_t, RowsPerWG>(kTileOff + r * RowsPerWG * 2);
                        esimd::block_store<uint16_t, RowsPerWG>(
                            reinterpret_cast<uint16_t*>(Y + static_cast<size_t>(r) * N + row_base), tile);
                    }
                }
                return;
            }
        }
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            Y[static_cast<size_t>(r) * N + n] = bf16(sums[r]);
        }
    } else {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            esimd::slm_scalar_store<float>((lid * StaticRows + r) * 4, sums[r]);
        }
        esimd::barrier();
        if constexpr (RowsPerWG >= 8) {
            if (coalesce) {
                if (k_tid == 0) {
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        float total = sums[r];
#pragma unroll
                        for (int t = 1; t < KSplit; ++t) {
                            total += esimd::slm_scalar_load<float>(((local_row * KSplit + t) * StaticRows + r) * 4);
                        }
                        esimd::slm_scalar_store<uint16_t>(
                            kTileOff + (r * RowsPerWG + local_row) * 2,
                            sycl::bit_cast<uint16_t>(bf16(total)));
                    }
                }
                esimd::barrier();
                if (lid == 0) {
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        esimd_simd<uint16_t, RowsPerWG> tile =
                            esimd::slm_block_load<uint16_t, RowsPerWG>(kTileOff + r * RowsPerWG * 2);
                        esimd::block_store<uint16_t, RowsPerWG>(
                            reinterpret_cast<uint16_t*>(Y + static_cast<size_t>(r) * N + row_base), tile);
                    }
                }
                return;
            }
        }
        if (valid_row && k_tid == 0) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                float total = sums[r];
#pragma unroll
                for (int t = 1; t < KSplit; ++t) {
                    total += esimd::slm_scalar_load<float>(((local_row * KSplit + t) * StaticRows + r) * 4);
                }
                Y[static_cast<size_t>(r) * N + n] = bf16(total);
            }
        }
    }
}

template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ScaleBf16, bool S4Ba = false>
struct EsimdInt4SymGemvKernel {
    const uint8_t* W_packed;
    const void* scales;
    const bf16* X;
    bf16* Y;
    int N;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_int4_sym_gemv_body<RowsPerWG, KSplit, BlockBytes, StaticRows, ScaleBf16, S4Ba>(
            it, W_packed, scales, X, Y, N, K);
    }
};

template <int RowsPerWG, int KSplit, int StaticRows, bool ScaleBf16, bool S4Ba = false>
SYCL_ESIMD_FUNCTION inline void esimd_int4_sym_gate_up_swiglu_body(
    sycl::nd_item<1> it,
    const uint8_t* W_packed,
    const void* scales,
    const bf16* X,
    bf16* Y,
    int ff_dim,
    int K) {
    constexpr int kWgThreads = RowsPerWG * KSplit;
    constexpr int kStageBytes = (KSplit > 1 ? kWgThreads * StaticRows * 8 : 0);
    constexpr int kTileOff = (kStageBytes + 127) & ~127;
    constexpr int kTileBytes = (RowsPerWG >= 8) ? (RowsPerWG * StaticRows * 2) : 0;
    if constexpr ((kTileOff + kTileBytes) > 0) {
        esimd::slm_init<kTileOff + kTileBytes>();
    }

    const int lid = static_cast<int>(it.get_local_linear_id());
    const int row_base = static_cast<int>(it.get_group(0)) * RowsPerWG;
    const int local_row = lid / KSplit;
    const int k_tid = lid % KSplit;
    const int row = row_base + local_row;
    const bool valid_row = (row < ff_dim);
    const bool coalesce = (RowsPerWG >= 8) && ((row_base + RowsPerWG) <= ff_dim) &&
                          ((ff_dim & 7) == 0) &&
                          ((reinterpret_cast<std::uintptr_t>(Y) & 15u) == 0);
    if constexpr (KSplit == 1) {
        if (!valid_row) return;
    }

    const int half_k = K >> 1;
    const int num_groups = K >> 6;
    const uint8_t* gw_row = W_packed + static_cast<size_t>(row) * half_k;
    const uint8_t* uw_row = W_packed + static_cast<size_t>(ff_dim + row) * half_k;
    const size_t gs_off = static_cast<size_t>(row) * num_groups;
    const size_t us_off = static_cast<size_t>(ff_dim + row) * num_groups;

    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_s{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    auto load_w128 = [&](const uint8_t* base, int k) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 128> {
        auto u = esimd::block_load<uint32_t, 32>(
            reinterpret_cast<const uint32_t*>(base + (k >> 1)), props_w64);
        return u.template bit_cast_view<uint8_t>().read();
    };
    auto load_s4 = [&](size_t base_off, int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
        if constexpr (ScaleBf16) {
            return esimd::convert<float>(esimd::block_load<bf16, 4>(
                static_cast<const bf16*>(scales) + base_off + g, props_s));
        } else {
            return esimd::block_load<float, 4>(
                static_cast<const float*>(scales) + base_off + g, props_s);
        }
    };

    esimd_simd<float, 32> g_acc[StaticRows];
    esimd_simd<float, 32> u_acc[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        g_acc[r] = 0.0f;
        u_acc[r] = 0.0f;
    }

    auto process_256 = [&](esimd_simd<uint8_t, 128>& gwb, esimd_simd<uint8_t, 128>& uwb,
                           int k_base, esimd_simd<float, 4>& gscv,
                           esimd_simd<float, 4>& uscv) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k = k_base + (sub << 6);
            const float gsc = gscv[sub];
            const float usc = uscv[sub];
            esimd_simd<uint8_t, 32> graw = gwb.template select<32, 1>(sub * 32).read();
            esimd_simd<uint8_t, 32> uraw = uwb.template select<32, 1>(sub * 32).read();
            esimd_simd<float, 32> gwe, gwo, uwe, uwo;
            if constexpr (S4Ba) {
                graw ^= uint8_t(0x88);
                uraw ^= uint8_t(0x88);
                gwe = esimd::convert<float>(esimd::convert<int16_t>(graw & uint8_t(0xF)) - int16_t(8));
                gwo = esimd::convert<float>(esimd::convert<int16_t>(graw >> uint8_t(4)) - int16_t(8));
                uwe = esimd::convert<float>(esimd::convert<int16_t>(uraw & uint8_t(0xF)) - int16_t(8));
                uwo = esimd::convert<float>(esimd::convert<int16_t>(uraw >> uint8_t(4)) - int16_t(8));
            } else {
                gwe = esimd::convert<float>(esimd::convert<int16_t>(graw >> uint8_t(4)) - int16_t(8));
                gwo = esimd::convert<float>(esimd::convert<int16_t>(graw & uint8_t(0xF)) - int16_t(8));
                uwe = esimd::convert<float>(esimd::convert<int16_t>(uraw >> uint8_t(4)) - int16_t(8));
                uwo = esimd::convert<float>(esimd::convert<int16_t>(uraw & uint8_t(0xF)) - int16_t(8));
            }
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                esimd_simd<bf16, 64> x64 =
                    esimd::block_load<bf16, 64>(X + static_cast<size_t>(r) * K + k, props_x64);
                esimd_simd<float, 32> xe = esimd::convert<float>(x64.template select<32, 2>(0).read());
                esimd_simd<float, 32> xo = esimd::convert<float>(x64.template select<32, 2>(1).read());
                g_acc[r] += (gwe * xe + gwo * xo) * gsc;
                u_acc[r] += (uwe * xe + uwo * xo) * usc;
            }
        }
    };

    const int total_blks = K >> 8;
    const int b_per_t = (total_blks + KSplit - 1) / KSplit;
    const int b_start = k_tid * b_per_t;
    const int b_end = std::min(total_blks, b_start + b_per_t);

    if (valid_row && b_start < b_end) {
        auto gw_cur = load_w128(gw_row, b_start << 8);
        auto uw_cur = load_w128(uw_row, b_start << 8);
        auto gs_cur = load_s4(gs_off, b_start << 2);
        auto us_cur = load_s4(us_off, b_start << 2);
        for (int b = b_start; b < b_end - 1; ++b) {
            auto gw_nxt = load_w128(gw_row, (b + 1) << 8);
            auto uw_nxt = load_w128(uw_row, (b + 1) << 8);
            auto gs_nxt = load_s4(gs_off, (b + 1) << 2);
            auto us_nxt = load_s4(us_off, (b + 1) << 2);
            process_256(gw_cur, uw_cur, b << 8, gs_cur, us_cur);
            gw_cur = gw_nxt;
            uw_cur = uw_nxt;
            gs_cur = gs_nxt;
            us_cur = us_nxt;
        }
        process_256(gw_cur, uw_cur, (b_end - 1) << 8, gs_cur, us_cur);
    }

    float gsums[StaticRows], usums[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        gsums[r] = reduce_simd32(g_acc[r]);
        usums[r] = reduce_simd32(u_acc[r]);
    }

    if constexpr (KSplit == 1) {
        if constexpr (RowsPerWG >= 8) {
            if (coalesce) {
#pragma unroll
                for (int r = 0; r < StaticRows; ++r) {
                    const float sig = 1.0f / (1.0f + sycl::exp(-gsums[r]));
                    esimd::slm_scalar_store<uint16_t>(
                        kTileOff + (r * RowsPerWG + local_row) * 2,
                        sycl::bit_cast<uint16_t>(bf16((gsums[r] * sig) * usums[r])));
                }
                esimd::barrier();
                if (lid == 0) {
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        esimd_simd<uint16_t, RowsPerWG> tile =
                            esimd::slm_block_load<uint16_t, RowsPerWG>(kTileOff + r * RowsPerWG * 2);
                        esimd::block_store<uint16_t, RowsPerWG>(
                            reinterpret_cast<uint16_t*>(Y + static_cast<size_t>(r) * ff_dim + row_base), tile);
                    }
                }
                return;
            }
        }
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            const float sig = 1.0f / (1.0f + sycl::exp(-gsums[r]));
            Y[static_cast<size_t>(r) * ff_dim + row] = bf16((gsums[r] * sig) * usums[r]);
        }
    } else {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            esimd::slm_scalar_store<float>((lid * StaticRows + r) * 8 + 0, gsums[r]);
            esimd::slm_scalar_store<float>((lid * StaticRows + r) * 8 + 4, usums[r]);
        }
        esimd::barrier();
        if constexpr (RowsPerWG >= 8) {
            if (coalesce) {
                if (k_tid == 0) {
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        float gt = gsums[r], ut = usums[r];
#pragma unroll
                        for (int t = 1; t < KSplit; ++t) {
                            gt += esimd::slm_scalar_load<float>(((local_row * KSplit + t) * StaticRows + r) * 8 + 0);
                            ut += esimd::slm_scalar_load<float>(((local_row * KSplit + t) * StaticRows + r) * 8 + 4);
                        }
                        const float sig = 1.0f / (1.0f + sycl::exp(-gt));
                        esimd::slm_scalar_store<uint16_t>(
                            kTileOff + (r * RowsPerWG + local_row) * 2,
                            sycl::bit_cast<uint16_t>(bf16((gt * sig) * ut)));
                    }
                }
                esimd::barrier();
                if (lid == 0) {
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        esimd_simd<uint16_t, RowsPerWG> tile =
                            esimd::slm_block_load<uint16_t, RowsPerWG>(kTileOff + r * RowsPerWG * 2);
                        esimd::block_store<uint16_t, RowsPerWG>(
                            reinterpret_cast<uint16_t*>(Y + static_cast<size_t>(r) * ff_dim + row_base), tile);
                    }
                }
                return;
            }
        }
        if (valid_row && k_tid == 0) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                float gt = gsums[r], ut = usums[r];
#pragma unroll
                for (int t = 1; t < KSplit; ++t) {
                    gt += esimd::slm_scalar_load<float>(((local_row * KSplit + t) * StaticRows + r) * 8 + 0);
                    ut += esimd::slm_scalar_load<float>(((local_row * KSplit + t) * StaticRows + r) * 8 + 4);
                }
                const float sig = 1.0f / (1.0f + sycl::exp(-gt));
                Y[static_cast<size_t>(r) * ff_dim + row] = bf16((gt * sig) * ut);
            }
        }
    }
}

template <int RowsPerWG, int KSplit, int StaticRows, bool ScaleBf16, bool S4Ba = false>
struct EsimdInt4SymGateUpSwigluKernel {
    const uint8_t* W_packed;
    const void* scales;
    const bf16* X;
    bf16* Y;
    int ff_dim;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_int4_sym_gate_up_swiglu_body<RowsPerWG, KSplit, StaticRows, ScaleBf16, S4Ba>(
            it, W_packed, scales, X, Y, ff_dim, K);
    }
};

template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ScaleBf16, bool S4Ba = false>
void launch_esimd_int4_gemv_eager(sycl::queue& q, const uint8_t* wp, const void* sp,
                                  const bf16* xp, bf16* yp, int N, int K) {
    constexpr int kWg = RowsPerWG * KSplit;
    const size_t wgs = static_cast<size_t>((N + RowsPerWG - 1) / RowsPerWG);
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg)),
        EsimdInt4SymGemvKernel<RowsPerWG, KSplit, BlockBytes, StaticRows, ScaleBf16, S4Ba>{wp, sp, xp, yp, N, K});
}

template <int StaticRows, bool ScaleBf16, bool S4Ba = false>
void dispatch_esimd_int4_gemv_eager_rows(sycl::queue& q, const uint8_t* wp, const void* sp,
                                         const bf16* xp, bf16* yp, int N, int K) {
    if constexpr (StaticRows == 1) {
        if ((K & 511) == 0) {
            const int total_blks = K >> 9;
            if (N <= 8192 && K >= 10240 && total_blks >= 4) {
                launch_esimd_int4_gemv_eager<8, 4, 256, 1, ScaleBf16, S4Ba>(q, wp, sp, xp, yp, N, K);
            } else if (N >= 12288 && K >= 4096 && total_blks >= 2) {
                launch_esimd_int4_gemv_eager<16, 2, 256, 1, ScaleBf16, S4Ba>(q, wp, sp, xp, yp, N, K);
            } else if (K >= 4096 && total_blks >= 2) {
                launch_esimd_int4_gemv_eager<32, 2, 256, 1, ScaleBf16, S4Ba>(q, wp, sp, xp, yp, N, K);
            } else {
                launch_esimd_int4_gemv_eager<64, 1, 256, 1, ScaleBf16, S4Ba>(q, wp, sp, xp, yp, N, K);
            }
        } else {
            const int total_blks = K >> 8;
            if (K >= 4096 && total_blks >= 2) {
                launch_esimd_int4_gemv_eager<32, 2, 128, 1, ScaleBf16, S4Ba>(q, wp, sp, xp, yp, N, K);
            } else {
                launch_esimd_int4_gemv_eager<64, 1, 128, 1, ScaleBf16, S4Ba>(q, wp, sp, xp, yp, N, K);
            }
        }
    } else {
        const int total_blks = K >> 8;
        if (K >= 4096 && total_blks >= 2) {
            launch_esimd_int4_gemv_eager<32, 2, 128, StaticRows, ScaleBf16, S4Ba>(q, wp, sp, xp, yp, N, K);
        } else {
            launch_esimd_int4_gemv_eager<64, 1, 128, StaticRows, ScaleBf16, S4Ba>(q, wp, sp, xp, yp, N, K);
        }
    }
}

template <int StaticRows, bool ScaleBf16, bool S4Ba = false>
void dispatch_esimd_int4_gate_up_eager_rows(sycl::queue& q, const uint8_t* wp, const void* sp,
                                            const bf16* xp, bf16* yp, int ff_dim, int K) {
    if (ff_dim <= 1024 && (K >> 8) >= 4) {
        const size_t wgs = static_cast<size_t>((ff_dim + 7) / 8);
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
            EsimdInt4SymGateUpSwigluKernel<8, 4, StaticRows, ScaleBf16, S4Ba>{wp, sp, xp, yp, ff_dim, K});
    } else {
        const size_t wgs = static_cast<size_t>((ff_dim + 63) / 64);
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(wgs * 64), sycl::range<1>(64)),
            EsimdInt4SymGateUpSwigluKernel<64, 1, StaticRows, ScaleBf16, S4Ba>{wp, sp, xp, yp, ff_dim, K});
    }
}

template <typename KernelT, int RowsPerWG, int KSplit>
std::string append_esimd_int4_kernel_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const std::string& key,
                                        const uint8_t* wp, const void* sp,
                                        const bf16* xp, bf16* yp, int N, int K) {
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<KernelT>(ctx, key, 6u).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(wp), &wp), "esimd_int4 wp");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(sp), &sp), "esimd_int4 sp");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(xp), &xp), "esimd_int4 xp");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(yp), &yp), "esimd_int4 yp");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "esimd_int4 N");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "esimd_int4 K");
    constexpr uint32_t wg_threads = static_cast<uint32_t>(RowsPerWG * KSplit);
    const uint32_t wgs = static_cast<uint32_t>((N + RowsPerWG - 1) / RowsPerWG);
    ze_check(zeKernelSetGroupSize(zk, wg_threads, 1, 1), "setGroupSize(esimd_int4)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(esimd_int4)");
    return key;
}

template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ScaleBf16, bool S4Ba = false>
std::string launch_esimd_int4_gemv_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                      const uint8_t* wp, const void* sp,
                                      const bf16* xp, bf16* yp, int N, int K) {
    const std::string key =
        "esimd_int4sym_" + std::to_string(BlockBytes) + "_" + std::to_string(RowsPerWG) + "k" +
        std::to_string(KSplit) + "_r" + std::to_string(StaticRows) +
        (ScaleBf16 ? "_bf16" : "_f32") + (S4Ba ? "_s4ba" : "");
    return append_esimd_int4_kernel_l0<
        EsimdInt4SymGemvKernel<RowsPerWG, KSplit, BlockBytes, StaticRows, ScaleBf16, S4Ba>,
        RowsPerWG, KSplit>(ctx, cmd_list, key, wp, sp, xp, yp, N, K);
}

template <int StaticRows, bool ScaleBf16, bool S4Ba = false>
std::string dispatch_esimd_int4_gemv_l0_rows(Context& ctx, ze_command_list_handle_t cmd_list,
                                             const uint8_t* wp, const void* sp,
                                             const bf16* xp, bf16* yp, int N, int K) {
    if constexpr (StaticRows == 1) {
        if ((K & 511) == 0) {
            const int total_blks = K >> 9;
            if (N <= 8192 && K >= 10240 && total_blks >= 4) {
                return launch_esimd_int4_gemv_l0<8, 4, 256, 1, ScaleBf16, S4Ba>(ctx, cmd_list, wp, sp, xp, yp, N, K);
            }
            if (N >= 12288 && K >= 4096 && total_blks >= 2) {
                return launch_esimd_int4_gemv_l0<16, 2, 256, 1, ScaleBf16, S4Ba>(ctx, cmd_list, wp, sp, xp, yp, N, K);
            }
            if (K >= 4096 && total_blks >= 2) {
                return launch_esimd_int4_gemv_l0<32, 2, 256, 1, ScaleBf16, S4Ba>(ctx, cmd_list, wp, sp, xp, yp, N, K);
            }
            return launch_esimd_int4_gemv_l0<64, 1, 256, 1, ScaleBf16, S4Ba>(ctx, cmd_list, wp, sp, xp, yp, N, K);
        }
        const int total_blks = K >> 8;
        if (K >= 4096 && total_blks >= 2) {
            return launch_esimd_int4_gemv_l0<32, 2, 128, 1, ScaleBf16, S4Ba>(ctx, cmd_list, wp, sp, xp, yp, N, K);
        }
        return launch_esimd_int4_gemv_l0<64, 1, 128, 1, ScaleBf16, S4Ba>(ctx, cmd_list, wp, sp, xp, yp, N, K);
    } else {
        const int total_blks = K >> 8;
        if (K >= 4096 && total_blks >= 2) {
            return launch_esimd_int4_gemv_l0<32, 2, 128, StaticRows, ScaleBf16, S4Ba>(ctx, cmd_list, wp, sp, xp, yp, N, K);
        }
        return launch_esimd_int4_gemv_l0<64, 1, 128, StaticRows, ScaleBf16, S4Ba>(ctx, cmd_list, wp, sp, xp, yp, N, K);
    }
}

template <int StaticRows, bool ScaleBf16, bool S4Ba = false>
std::string dispatch_esimd_int4_gate_up_l0_rows(Context& ctx, ze_command_list_handle_t cmd_list,
                                                const uint8_t* wp, const void* sp,
                                                const bf16* xp, bf16* yp, int ff_dim, int K) {
    const std::string r_suf = "_r" + std::to_string(StaticRows) +
                              (ScaleBf16 ? "_bf16" : "_f32") + (S4Ba ? "_s4ba" : "");
    if (ff_dim <= 1024 && (K >> 8) >= 4) {
        return append_esimd_int4_kernel_l0<
            EsimdInt4SymGateUpSwigluKernel<8, 4, StaticRows, ScaleBf16, S4Ba>, 8, 4>(
            ctx, cmd_list, "esimd_int4sym_gu_8k4" + r_suf, wp, sp, xp, yp, ff_dim, K);
    }
    return append_esimd_int4_kernel_l0<
        EsimdInt4SymGateUpSwigluKernel<64, 1, StaticRows, ScaleBf16, S4Ba>, 64, 1>(
        ctx, cmd_list, "esimd_int4sym_gu_k1" + r_suf, wp, sp, xp, yp, ff_dim, K);
}

} // namespace

// --- Host Quantization Helpers ---

void quantize_nf4_host(const float* w_nk, int N, int K, int group_size,
                       std::vector<uint8_t>& packed_out,
                       std::vector<float>& absmax_out,
                       const float* quant_map) {
    if (!w_nk || N <= 0 || K <= 0 || (K & 1) != 0 || group_size <= 0) {
        throw AurexException("quantize_nf4_host invalid dimensions (K must be even)");
    }
    const float* lut = quant_map ? quant_map : kDefaultNf4QuantMap.data();
    const int half_k = K / 2;
    const int num_groups = (K + group_size - 1) / group_size;
    packed_out.assign(static_cast<size_t>(N) * half_k, 0);
    absmax_out.assign(static_cast<size_t>(N) * num_groups, 0.0f);

    auto nearest_code = [&](float normalized) -> uint8_t {
        uint8_t best = 0;
        float best_dist = std::abs(normalized - lut[0]);
        for (uint8_t i = 1; i < 16; ++i) {
            const float d = std::abs(normalized - lut[i]);
            if (d < best_dist) {
                best_dist = d;
                best = i;
            }
        }
        return best;
    };

    for (int n = 0; n < N; ++n) {
        const float* row = w_nk + static_cast<size_t>(n) * K;
        for (int g = 0; g < num_groups; ++g) {
            const int k0 = g * group_size;
            const int k1 = std::min(k0 + group_size, K);
            float amax = 0.0f;
            for (int k = k0; k < k1; ++k) amax = std::max(amax, std::abs(row[k]));
            absmax_out[static_cast<size_t>(n) * num_groups + g] = amax;
        }
        for (int b = 0; b < half_k; ++b) {
            const int k0 = b * 2;
            const int k1 = k0 + 1;
            const float s0 = absmax_out[static_cast<size_t>(n) * num_groups + (k0 / group_size)];
            const float s1 = absmax_out[static_cast<size_t>(n) * num_groups + (k1 / group_size)];
            const uint8_t c0 = (s0 > 0.0f) ? nearest_code(row[k0] / s0) : 7u;
            const uint8_t c1 = (s1 > 0.0f) ? nearest_code(row[k1] / s1) : 7u;
            packed_out[static_cast<size_t>(n) * half_k + b] = static_cast<uint8_t>((c0 << 4) | (c1 & 0xFu));
        }
    }
}

void quantize_int4_sym_host(const float* w_nk, int N, int K, int group_size,
                            std::vector<uint8_t>& packed_out,
                            std::vector<float>& scales_out) {
    if (!w_nk || N <= 0 || K <= 0 || (K & 1) != 0 || group_size <= 0) {
        throw AurexException("quantize_int4_sym_host invalid dimensions (K must be even)");
    }
    const int half_k = K / 2;
    const int num_groups = (K + group_size - 1) / group_size;
    packed_out.assign(static_cast<size_t>(N) * half_k, 0);
    scales_out.assign(static_cast<size_t>(N) * num_groups, 0.0f);

    for (int n = 0; n < N; ++n) {
        const float* row = w_nk + static_cast<size_t>(n) * K;
        for (int g = 0; g < num_groups; ++g) {
            const int k0 = g * group_size;
            const int k1 = std::min(k0 + group_size, K);
            float amax = 0.0f;
            for (int k = k0; k < k1; ++k) amax = std::max(amax, std::abs(row[k]));
            scales_out[static_cast<size_t>(n) * num_groups + g] = amax / 7.0f;
        }
        for (int b = 0; b < half_k; ++b) {
            const int k0 = b * 2;
            const int k1 = k0 + 1;
            const float s0 = scales_out[static_cast<size_t>(n) * num_groups + (k0 / group_size)];
            const float s1 = scales_out[static_cast<size_t>(n) * num_groups + (k1 / group_size)];
            auto q4 = [](float v, float sc) -> uint8_t {
                if (sc <= 0.0f) return 8u;
                int q = static_cast<int>(std::lround(v / sc));
                q = std::max(-8, std::min(7, q));
                return static_cast<uint8_t>(q + 8);
            };
            const uint8_t c0 = q4(row[k0], s0);
            const uint8_t c1 = q4(row[k1], s1);
            packed_out[static_cast<size_t>(n) * half_k + b] = static_cast<uint8_t>((c0 << 4) | (c1 & 0xFu));
        }
    }
}

// --- Shared Host Validation Helpers (Eager + L0) ---

namespace {

inline void validate_4bit_weights(const TensorView& W_packed, const TensorView& scales,
                                  int group_size, const TensorView* quant_map,
                                  bool allow_bf16_scales, bool require_even_rows,
                                  const char* op_name, int& N_out, int& K_out) {
    if (!W_packed.valid() || !scales.valid() || W_packed.ndim != 2 || scales.ndim != 2) {
        throw AurexException(std::string(op_name) + " requires valid 2D W_packed and scales");
    }
    if (W_packed.dtype != DType::U8) {
        throw AurexException(std::string(op_name) + " requires U8 W_packed");
    }
    if (scales.dtype != DType::F32 && !(allow_bf16_scales && scales.dtype == DType::BF16)) {
        throw AurexException(std::string(op_name) + (allow_bf16_scales ? " requires F32/BF16 scales/absmax" : " requires F32 scales"));
    }
    if (group_size <= 0) {
        throw AurexException(std::string(op_name) + " requires group_size > 0");
    }
    const int64_t N64 = W_packed.shape[0];
    const int64_t half_k64 = W_packed.shape[1];
    if (N64 <= 0 || half_k64 <= 0) {
        throw AurexException(std::string(op_name) + " requires positive W_packed dimensions");
    }
    if (require_even_rows && ((N64 & 1) != 0)) {
        throw AurexException(std::string(op_name) + " requires even W_packed rows (2 * ff_dim)");
    }
    const int64_t K64 = half_k64 * 2;
    const int64_t num_groups = (K64 + group_size - 1) / group_size;
    if (scales.shape[0] != N64 || scales.shape[1] != num_groups) {
        throw AurexException(std::string(op_name) + " scales/absmax shape must be [N, ceil(K / group_size)]");
    }
    if (quant_map && quant_map->valid()) {
        if (quant_map->dtype != DType::F32 || quant_map->numel() < 16) {
            throw AurexException(std::string(op_name) + " quant_map must be F32 with at least 16 elements");
        }
    }
    N_out = static_cast<int>(N64);
    K_out = static_cast<int>(K64);
}

inline void validate_4bit_gemv_io(const TensorView& x, const TensorView& y,
                                  int expected_out_cols, int K,
                                  const char* op_name, int& rows_out) {
    if (!x.valid() || !y.valid() || x.dtype != DType::BF16 || y.dtype != DType::BF16) {
        throw AurexException(std::string(op_name) + " requires valid BF16 x and y");
    }
    if ((x.ndim != 1 && x.ndim != 2) || (y.ndim != 1 && y.ndim != 2)) {
        throw AurexException(std::string(op_name) + " requires 1D or 2D x and y");
    }
    const int64_t rows64 = (x.ndim == 1) ? 1 : x.shape[0];
    const int64_t x_k = (x.ndim == 1) ? x.shape[0] : x.shape[1];
    const int64_t y_rows = (y.ndim == 1) ? 1 : y.shape[0];
    const int64_t y_cols = (y.ndim == 1) ? y.shape[0] : y.shape[1];
    if (rows64 <= 0 || x_k != K || y_rows != rows64 || y_cols != expected_out_cols) {
        throw AurexException(std::string(op_name) + " x/y dimension mismatch");
    }
    rows_out = static_cast<int>(rows64);
}

inline void validate_4bit_gemm_io(const TensorView& A, const TensorView& C,
                                  int N, int K, const char* op_name, int& M_out) {
    if (!A.valid() || !C.valid() || A.ndim != 2 || C.ndim != 2 ||
        A.dtype != DType::BF16 || C.dtype != DType::BF16) {
        throw AurexException(std::string(op_name) + " requires valid 2D BF16 A and C");
    }
    const int64_t M64 = A.shape[0];
    if (M64 <= 0 || A.shape[1] != K || C.shape[0] != M64 || C.shape[1] != N) {
        throw AurexException(std::string(op_name) + " dimension mismatch");
    }
    M_out = static_cast<int>(M64);
}

} // namespace

// --- Eager Public APIs ---

void gemv_nf4_bf16(Context& ctx, const TensorView& W_packed, const TensorView& absmax,
                   const TensorView& x, const TensorView& y,
                   int group_size, const TensorView* quant_map) {
    int N = 0, K = 0, rows = 0;
    validate_4bit_weights(W_packed, absmax, group_size, quant_map, true, false, "gemv_nf4_bf16", N, K);
    validate_4bit_gemv_io(x, y, N, K, "gemv_nf4_bf16", rows);

    if (esimd_nf4_gemv_eligible(W_packed, absmax, x, group_size, rows)) {
        const uint8_t* wp = W_packed.ptr<uint8_t>();
        const void* sp = absmax.data;
        const float* qp = (quant_map && quant_map->valid()) ? quant_map->ptr<float>() : nullptr;
        const bf16* xp = x.ptr<bf16>();
        bf16* yp = y.ptr<bf16>();
        auto& q = ctx.sycl_queue();
        if (absmax.dtype == DType::BF16) {
            if (rows == 1) dispatch_esimd_gemv_eager_rows<1, true>(q, wp, sp, qp, xp, yp, N, K);
            else if (rows == 2) dispatch_esimd_gemv_eager_rows<2, true>(q, wp, sp, qp, xp, yp, N, K);
            else if (rows == 3) dispatch_esimd_gemv_eager_rows<3, true>(q, wp, sp, qp, xp, yp, N, K);
            else dispatch_esimd_gemv_eager_rows<4, true>(q, wp, sp, qp, xp, yp, N, K);
        } else {
            if (rows == 1) dispatch_esimd_gemv_eager_rows<1, false>(q, wp, sp, qp, xp, yp, N, K);
            else if (rows == 2) dispatch_esimd_gemv_eager_rows<2, false>(q, wp, sp, qp, xp, yp, N, K);
            else if (rows == 3) dispatch_esimd_gemv_eager_rows<3, false>(q, wp, sp, qp, xp, yp, N, K);
            else dispatch_esimd_gemv_eager_rows<4, false>(q, wp, sp, qp, xp, yp, N, K);
        }
        return;
    }

    if (absmax.dtype != DType::F32) {
        throw AurexException("gemv_nf4_bf16 with BF16 absmax requires group_size==64, K%256==0, rows in 1..4, aligned buffers");
    }

    constexpr int wg = 256;
    const int wgs = (N + 15) / 16;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg));

    if (quant_map && quant_map->valid()) {
        if (rows == 1) {
            ctx.sycl_queue().parallel_for(
                ndr, GemvNf4CustomMapKernel<1>{W_packed.ptr<uint8_t>(), absmax.ptr<float>(),
                                               quant_map->ptr<float>(), x.ptr<bf16>(), y.ptr<bf16>(),
                                               N, K, group_size, 1});
        } else if (rows == 2) {
            ctx.sycl_queue().parallel_for(
                ndr, GemvNf4CustomMapKernel<2>{W_packed.ptr<uint8_t>(), absmax.ptr<float>(),
                                               quant_map->ptr<float>(), x.ptr<bf16>(), y.ptr<bf16>(),
                                               N, K, group_size, 2});
        } else if (rows == 3) {
            ctx.sycl_queue().parallel_for(
                ndr, GemvNf4CustomMapKernel<3>{W_packed.ptr<uint8_t>(), absmax.ptr<float>(),
                                               quant_map->ptr<float>(), x.ptr<bf16>(), y.ptr<bf16>(),
                                               N, K, group_size, 3});
        } else if (rows == 4) {
            ctx.sycl_queue().parallel_for(
                ndr, GemvNf4CustomMapKernel<4>{W_packed.ptr<uint8_t>(), absmax.ptr<float>(),
                                               quant_map->ptr<float>(), x.ptr<bf16>(), y.ptr<bf16>(),
                                               N, K, group_size, 4});
        } else {
            ctx.sycl_queue().parallel_for(
                ndr, GemvNf4CustomMapKernel<0>{W_packed.ptr<uint8_t>(), absmax.ptr<float>(),
                                               quant_map->ptr<float>(), x.ptr<bf16>(), y.ptr<bf16>(),
                                               N, K, group_size, rows});
        }
        return;
    }
    if (rows == 1) {
        ctx.sycl_queue().parallel_for(
            ndr, Gemv4BitKernel<QuantKind::NF4, 1>{W_packed.ptr<uint8_t>(), absmax.ptr<float>(),
                                                   x.ptr<bf16>(), y.ptr<bf16>(), N, K, group_size, 1});
    } else if (rows == 2) {
        ctx.sycl_queue().parallel_for(
            ndr, Gemv4BitKernel<QuantKind::NF4, 2>{W_packed.ptr<uint8_t>(), absmax.ptr<float>(),
                                                   x.ptr<bf16>(), y.ptr<bf16>(), N, K, group_size, 2});
    } else if (rows == 3) {
        ctx.sycl_queue().parallel_for(
            ndr, Gemv4BitKernel<QuantKind::NF4, 3>{W_packed.ptr<uint8_t>(), absmax.ptr<float>(),
                                                   x.ptr<bf16>(), y.ptr<bf16>(), N, K, group_size, 3});
    } else if (rows == 4) {
        ctx.sycl_queue().parallel_for(
            ndr, Gemv4BitKernel<QuantKind::NF4, 4>{W_packed.ptr<uint8_t>(), absmax.ptr<float>(),
                                                   x.ptr<bf16>(), y.ptr<bf16>(), N, K, group_size, 4});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, Gemv4BitKernel<QuantKind::NF4, 0>{W_packed.ptr<uint8_t>(), absmax.ptr<float>(),
                                                   x.ptr<bf16>(), y.ptr<bf16>(), N, K, group_size, rows});
    }
}

void gemv_nf4_gate_up_swiglu_bf16(Context& ctx, const TensorView& W_packed, const TensorView& absmax,
                                  const TensorView& x, const TensorView& y,
                                  int group_size, const TensorView* quant_map) {
    int N2 = 0, K = 0, rows = 0;
    validate_4bit_weights(W_packed, absmax, group_size, quant_map, true, true, "gemv_nf4_gate_up_swiglu_bf16", N2, K);
    const int ff_dim = N2 / 2;
    validate_4bit_gemv_io(x, y, ff_dim, K, "gemv_nf4_gate_up_swiglu_bf16", rows);
    const uint8_t* wp = W_packed.ptr<uint8_t>();
    const float* qp = (quant_map && quant_map->valid()) ? quant_map->ptr<float>() : nullptr;
    const bf16* xp = x.ptr<bf16>();
    bf16* yp = y.ptr<bf16>();

    if (esimd_nf4_gate_up_eligible(W_packed, absmax, x, group_size, rows)) {
        auto& q = ctx.sycl_queue();
        if (absmax.dtype == DType::BF16) {
            if (rows == 1) dispatch_esimd_gate_up_eager_rows<1, true>(q, wp, absmax.data, qp, xp, yp, ff_dim, K);
            else if (rows == 2) dispatch_esimd_gate_up_eager_rows<2, true>(q, wp, absmax.data, qp, xp, yp, ff_dim, K);
            else if (rows == 3) dispatch_esimd_gate_up_eager_rows<3, true>(q, wp, absmax.data, qp, xp, yp, ff_dim, K);
            else dispatch_esimd_gate_up_eager_rows<4, true>(q, wp, absmax.data, qp, xp, yp, ff_dim, K);
        } else {
            if (rows == 1) dispatch_esimd_gate_up_eager_rows<1, false>(q, wp, absmax.data, qp, xp, yp, ff_dim, K);
            else if (rows == 2) dispatch_esimd_gate_up_eager_rows<2, false>(q, wp, absmax.data, qp, xp, yp, ff_dim, K);
            else if (rows == 3) dispatch_esimd_gate_up_eager_rows<3, false>(q, wp, absmax.data, qp, xp, yp, ff_dim, K);
            else dispatch_esimd_gate_up_eager_rows<4, false>(q, wp, absmax.data, qp, xp, yp, ff_dim, K);
        }
        return;
    }

    if (absmax.dtype != DType::F32) {
        throw AurexException("gemv_nf4_gate_up_swiglu_bf16 with BF16 absmax requires group_size==64, K%256==0, rows in 1..4, aligned buffers");
    }

    const float* sp = absmax.ptr<float>();
    constexpr int wg = 256;
    const int wgs = (ff_dim + 15) / 16;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg));
    if (rows == 1) {
        ctx.sycl_queue().parallel_for(ndr, GemvNf4GateUpSwiGLUKernel<1>{wp, sp, qp, xp, yp, ff_dim, K, group_size});
    } else if (rows == 2) {
        ctx.sycl_queue().parallel_for(ndr, GemvNf4GateUpSwiGLUKernel<2>{wp, sp, qp, xp, yp, ff_dim, K, group_size});
    } else if (rows == 3) {
        ctx.sycl_queue().parallel_for(ndr, GemvNf4GateUpSwiGLUKernel<3>{wp, sp, qp, xp, yp, ff_dim, K, group_size});
    } else if (rows == 4) {
        ctx.sycl_queue().parallel_for(ndr, GemvNf4GateUpSwiGLUKernel<4>{wp, sp, qp, xp, yp, ff_dim, K, group_size});
    } else {
        for (int r = 0; r < rows; ++r) {
            ctx.sycl_queue().parallel_for(
                ndr, GemvNf4GateUpSwiGLUKernel<1>{
                         wp, sp, qp, xp + static_cast<size_t>(r) * K,
                         yp + static_cast<size_t>(r) * ff_dim, ff_dim, K, group_size});
        }
    }
}

void gemv_int4_bf16(Context& ctx, const TensorView& W_packed, const TensorView& scales,
                    const TensorView& x, const TensorView& y, int group_size, bool s4_ba) {
    int N = 0, K = 0, rows = 0;
    validate_4bit_weights(W_packed, scales, group_size, nullptr, true, false, "gemv_int4_bf16", N, K);
    validate_4bit_gemv_io(x, y, N, K, "gemv_int4_bf16", rows);
    if (esimd_nf4_gemv_eligible(W_packed, scales, x, group_size, rows)) {
        const uint8_t* wp = W_packed.ptr<uint8_t>();
        const bf16* xp = x.ptr<bf16>();
        bf16* yp = y.ptr<bf16>();
        auto& q = ctx.sycl_queue();
        if (s4_ba) {
            if (scales.dtype == DType::BF16) {
                if (rows == 1) dispatch_esimd_int4_gemv_eager_rows<1, true, true>(q, wp, scales.data, xp, yp, N, K);
                else if (rows == 2) dispatch_esimd_int4_gemv_eager_rows<2, true, true>(q, wp, scales.data, xp, yp, N, K);
                else if (rows == 3) dispatch_esimd_int4_gemv_eager_rows<3, true, true>(q, wp, scales.data, xp, yp, N, K);
                else dispatch_esimd_int4_gemv_eager_rows<4, true, true>(q, wp, scales.data, xp, yp, N, K);
            } else {
                if (rows == 1) dispatch_esimd_int4_gemv_eager_rows<1, false, true>(q, wp, scales.data, xp, yp, N, K);
                else if (rows == 2) dispatch_esimd_int4_gemv_eager_rows<2, false, true>(q, wp, scales.data, xp, yp, N, K);
                else if (rows == 3) dispatch_esimd_int4_gemv_eager_rows<3, false, true>(q, wp, scales.data, xp, yp, N, K);
                else dispatch_esimd_int4_gemv_eager_rows<4, false, true>(q, wp, scales.data, xp, yp, N, K);
            }
            return;
        }
        if (scales.dtype == DType::BF16) {
            if (rows == 1) dispatch_esimd_int4_gemv_eager_rows<1, true>(q, wp, scales.data, xp, yp, N, K);
            else if (rows == 2) dispatch_esimd_int4_gemv_eager_rows<2, true>(q, wp, scales.data, xp, yp, N, K);
            else if (rows == 3) dispatch_esimd_int4_gemv_eager_rows<3, true>(q, wp, scales.data, xp, yp, N, K);
            else dispatch_esimd_int4_gemv_eager_rows<4, true>(q, wp, scales.data, xp, yp, N, K);
        } else {
            if (rows == 1) dispatch_esimd_int4_gemv_eager_rows<1, false>(q, wp, scales.data, xp, yp, N, K);
            else if (rows == 2) dispatch_esimd_int4_gemv_eager_rows<2, false>(q, wp, scales.data, xp, yp, N, K);
            else if (rows == 3) dispatch_esimd_int4_gemv_eager_rows<3, false>(q, wp, scales.data, xp, yp, N, K);
            else dispatch_esimd_int4_gemv_eager_rows<4, false>(q, wp, scales.data, xp, yp, N, K);
        }
        return;
    }
    if (s4_ba) {
        throw AurexException("gemv_int4_bf16 with s4_ba=true requires group_size==64, K%256==0, rows in 1..4, aligned buffers");
    }
    if (scales.dtype != DType::F32) {
        throw AurexException("gemv_int4_bf16 with BF16 scales requires group_size==64, K%256==0, rows in 1..4, aligned buffers");
    }
    constexpr int wg = 256;
    const int wgs = (N + 15) / 16;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg));

    if (rows == 1) {
        ctx.sycl_queue().parallel_for(
            ndr, Gemv4BitKernel<QuantKind::INT4Sym, 1>{W_packed.ptr<uint8_t>(), scales.ptr<float>(),
                                                       x.ptr<bf16>(), y.ptr<bf16>(), N, K, group_size, 1});
    } else if (rows == 2) {
        ctx.sycl_queue().parallel_for(
            ndr, Gemv4BitKernel<QuantKind::INT4Sym, 2>{W_packed.ptr<uint8_t>(), scales.ptr<float>(),
                                                       x.ptr<bf16>(), y.ptr<bf16>(), N, K, group_size, 2});
    } else if (rows == 3) {
        ctx.sycl_queue().parallel_for(
            ndr, Gemv4BitKernel<QuantKind::INT4Sym, 3>{W_packed.ptr<uint8_t>(), scales.ptr<float>(),
                                                       x.ptr<bf16>(), y.ptr<bf16>(), N, K, group_size, 3});
    } else if (rows == 4) {
        ctx.sycl_queue().parallel_for(
            ndr, Gemv4BitKernel<QuantKind::INT4Sym, 4>{W_packed.ptr<uint8_t>(), scales.ptr<float>(),
                                                       x.ptr<bf16>(), y.ptr<bf16>(), N, K, group_size, 4});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, Gemv4BitKernel<QuantKind::INT4Sym, 0>{W_packed.ptr<uint8_t>(), scales.ptr<float>(),
                                                       x.ptr<bf16>(), y.ptr<bf16>(), N, K, group_size, rows});
    }
}

void gemv_int4_gate_up_swiglu_bf16(Context& ctx, const TensorView& W_packed, const TensorView& scales,
                                   const TensorView& x, const TensorView& y, int group_size, bool s4_ba) {
    int N = 0, K = 0, rows = 0;
    validate_4bit_weights(W_packed, scales, group_size, nullptr, true, true, "gemv_int4_gate_up_swiglu_bf16", N, K);
    const int ff_dim = N / 2;
    validate_4bit_gemv_io(x, y, ff_dim, K, "gemv_int4_gate_up_swiglu_bf16", rows);
    if (!esimd_nf4_gate_up_eligible(W_packed, scales, x, group_size, rows)) {
        throw AurexException("gemv_int4_gate_up_swiglu_bf16 requires group_size==64, K%256==0, rows in 1..4, aligned buffers");
    }
    auto& q = ctx.sycl_queue();
    if (s4_ba) {
        if (scales.dtype == DType::BF16) {
            if (rows == 1) dispatch_esimd_int4_gate_up_eager_rows<1, true, true>(q, W_packed.ptr<uint8_t>(), scales.data, x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K);
            else if (rows == 2) dispatch_esimd_int4_gate_up_eager_rows<2, true, true>(q, W_packed.ptr<uint8_t>(), scales.data, x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K);
            else if (rows == 3) dispatch_esimd_int4_gate_up_eager_rows<3, true, true>(q, W_packed.ptr<uint8_t>(), scales.data, x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K);
            else dispatch_esimd_int4_gate_up_eager_rows<4, true, true>(q, W_packed.ptr<uint8_t>(), scales.data, x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K);
        } else {
            if (rows == 1) dispatch_esimd_int4_gate_up_eager_rows<1, false, true>(q, W_packed.ptr<uint8_t>(), scales.data, x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K);
            else if (rows == 2) dispatch_esimd_int4_gate_up_eager_rows<2, false, true>(q, W_packed.ptr<uint8_t>(), scales.data, x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K);
            else if (rows == 3) dispatch_esimd_int4_gate_up_eager_rows<3, false, true>(q, W_packed.ptr<uint8_t>(), scales.data, x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K);
            else dispatch_esimd_int4_gate_up_eager_rows<4, false, true>(q, W_packed.ptr<uint8_t>(), scales.data, x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K);
        }
        return;
    }
    if (scales.dtype == DType::BF16) {
        if (rows == 1) dispatch_esimd_int4_gate_up_eager_rows<1, true>(q, W_packed.ptr<uint8_t>(), scales.data, x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K);
        else if (rows == 2) dispatch_esimd_int4_gate_up_eager_rows<2, true>(q, W_packed.ptr<uint8_t>(), scales.data, x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K);
        else if (rows == 3) dispatch_esimd_int4_gate_up_eager_rows<3, true>(q, W_packed.ptr<uint8_t>(), scales.data, x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K);
        else dispatch_esimd_int4_gate_up_eager_rows<4, true>(q, W_packed.ptr<uint8_t>(), scales.data, x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K);
    } else {
        if (rows == 1) dispatch_esimd_int4_gate_up_eager_rows<1, false>(q, W_packed.ptr<uint8_t>(), scales.data, x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K);
        else if (rows == 2) dispatch_esimd_int4_gate_up_eager_rows<2, false>(q, W_packed.ptr<uint8_t>(), scales.data, x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K);
        else if (rows == 3) dispatch_esimd_int4_gate_up_eager_rows<3, false>(q, W_packed.ptr<uint8_t>(), scales.data, x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K);
        else dispatch_esimd_int4_gate_up_eager_rows<4, false>(q, W_packed.ptr<uint8_t>(), scales.data, x.ptr<bf16>(), y.ptr<bf16>(), ff_dim, K);
    }
}

void gemm_nf4_bf16(Context& ctx, const TensorView& A,
                   const TensorView& W_packed, const TensorView& absmax,
                   const TensorView& C, int group_size,
                   const TensorView* quant_map) {
    int N = 0, K = 0, M = 0;
    validate_4bit_weights(W_packed, absmax, group_size, quant_map, true, false, "gemm_nf4_bf16", N, K);
    validate_4bit_gemm_io(A, C, N, K, "gemm_nf4_bf16", M);
    if ((!quant_map || !quant_map->valid()) &&
        detail::try_esimd_nf4_gemm_bf16(ctx, A, W_packed, absmax, C, group_size)) {
        return;
    }
    if (absmax.dtype != DType::F32) {
        throw AurexException("gemm_nf4_bf16 with BF16 absmax requires standard NF4 map, group_size==64, K%64==0, aligned A/W");
    }
    const int grid_m = (M + kQBM - 1) / kQBM;
    const int grid_n = (N + kQBN - 1) / kQBN;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kQWG),
                                 sycl::range<1>(kQWG));
    const bool fast_ptr_aligned =
        ((reinterpret_cast<uintptr_t>(A.data) & 63u) == 0) &&
        ((reinterpret_cast<uintptr_t>(W_packed.data) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(C.data) & 15u) == 0);
    if (quant_map && quant_map->valid()) {
        ctx.sycl_queue().parallel_for(
            ndr, Gemm4BitEsimdDpaswKernel<QuantKind::NF4, true>{
                     A.ptr<bf16>(), W_packed.ptr<uint8_t>(), absmax.ptr<float>(),
                     quant_map->ptr<float>(), C.ptr<bf16>(), M, N, K, group_size});
    } else if (fast_ptr_aligned && (M % kQFBM == 0) && (N % kQFBN == 0) && (K % kQFBK == 0) && group_size == 64) {
        const int fgrid_m = M / kQFBM;
        const int fgrid_n = N / kQFBN;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(fgrid_m * fgrid_n) * kQFWG),
                              sycl::range<1>(kQFWG)),
            Gemm4BitFastEsimdKernel<QuantKind::NF4>{
                A.ptr<bf16>(), W_packed.ptr<uint8_t>(), absmax.ptr<float>(),
                C.ptr<bf16>(), N, K, fgrid_n});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, Gemm4BitEsimdDpaswNoMapKernel<QuantKind::NF4>{
                     A.ptr<bf16>(), W_packed.ptr<uint8_t>(), absmax.ptr<float>(),
                     C.ptr<bf16>(), M, N, K, group_size});
    }
}

void gemm_int4_bf16(Context& ctx, const TensorView& A,
                    const TensorView& W_packed, const TensorView& scales,
                    const TensorView& C, int group_size, bool s4_ba) {
    int N = 0, K = 0, M = 0;
    validate_4bit_weights(W_packed, scales, group_size, nullptr, true, false, "gemm_int4_bf16", N, K);
    validate_4bit_gemm_io(A, C, N, K, "gemm_int4_bf16", M);
    if (detail::try_esimd_int4_gemm_bf16(ctx, A, W_packed, scales, C, group_size, s4_ba)) {
        return;
    }
    if (s4_ba) {
        throw AurexException("gemm_int4_bf16 with s4_ba=true requires group_size==64, K%64==0, aligned A/W");
    }
    const bool fast_ptr_aligned =
        ((reinterpret_cast<uintptr_t>(A.data) & 63u) == 0) &&
        ((reinterpret_cast<uintptr_t>(W_packed.data) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(C.data) & 15u) == 0);
    if (fast_ptr_aligned && (M % kQFBM == 0) && (N % kQFBN == 0) && (K % kQFBK == 0) && group_size == 64) {
        const int fgrid_m = M / kQFBM;
        const int fgrid_n = N / kQFBN;
        auto fndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(fgrid_m * fgrid_n) * kQFWG),
                                      sycl::range<1>(kQFWG));
        if (scales.dtype == DType::BF16) {
            ctx.sycl_queue().parallel_for(
                fndr, Gemm4BitFastEsimdKernel<QuantKind::INT4Sym, true>{
                          A.ptr<bf16>(), W_packed.ptr<uint8_t>(), scales.data,
                          C.ptr<bf16>(), N, K, fgrid_n});
        } else {
            ctx.sycl_queue().parallel_for(
                fndr, Gemm4BitFastEsimdKernel<QuantKind::INT4Sym, false>{
                          A.ptr<bf16>(), W_packed.ptr<uint8_t>(), scales.data,
                          C.ptr<bf16>(), N, K, fgrid_n});
        }
        return;
    }
    const int grid_m = (M + kQBM - 1) / kQBM;
    const int grid_n = (N + kQBN - 1) / kQBN;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kQWG),
                                 sycl::range<1>(kQWG));
    if (scales.dtype == DType::BF16) {
        ctx.sycl_queue().parallel_for(
            ndr, Gemm4BitEsimdDpaswNoMapKernel<QuantKind::INT4Sym, true>{
                     A.ptr<bf16>(), W_packed.ptr<uint8_t>(), scales.data,
                     C.ptr<bf16>(), M, N, K, group_size});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, Gemm4BitEsimdDpaswNoMapKernel<QuantKind::INT4Sym, false>{
                     A.ptr<bf16>(), W_packed.ptr<uint8_t>(), scales.data,
                     C.ptr<bf16>(), M, N, K, group_size});
    }
}

namespace detail {

template <int StaticRows>
static std::string append_gemv_nf4_cmap_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                             const TensorView& W_packed, const TensorView& absmax,
                                             const TensorView& quant_map, const TensorView& x,
                                             const TensorView& y, int group_size, int rows) {
    const uint8_t* wp = W_packed.ptr<uint8_t>();
    const float* sp = absmax.ptr<float>();
    const float* qp = quant_map.ptr<float>();
    const bf16* xp = x.ptr<bf16>();
    bf16* yp = y.ptr<bf16>();
    const int N = static_cast<int>(W_packed.shape[0]);
    const int K = static_cast<int>(W_packed.shape[1]) * 2;
    const std::string key = "gemv_nf4_cmap_r" + std::to_string(StaticRows);
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<GemvNf4CustomMapKernel<StaticRows>>(ctx, key, 9)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(wp), &wp), "nf4c arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(sp), &sp), "nf4c arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(qp), &qp), "nf4c arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(xp), &xp), "nf4c arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(yp), &yp), "nf4c arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "nf4c arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "nf4c arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(group_size), &group_size), "nf4c arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(rows), &rows), "nf4c arg8");
    const uint32_t wgs = static_cast<uint32_t>((N + 15) / 16);
    ze_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(nf4c)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(nf4c)");
    return key;
}

template <int ReuseRows>
static std::string append_gemv_nf4_gate_up_fallback_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const uint8_t* wp, const float* sp, const float* qp,
    const bf16* xp, bf16* yp, int ff_dim, int K, int group_size) {
    const std::string key = "gemv_nf4_gate_up_swiglu_r" + std::to_string(ReuseRows);
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<GemvNf4GateUpSwiGLUKernel<ReuseRows>>(ctx, key, 8)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(wp), &wp), "nf4_gu arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(sp), &sp), "nf4_gu arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(qp), &qp), "nf4_gu arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(xp), &xp), "nf4_gu arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(yp), &yp), "nf4_gu arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(ff_dim), &ff_dim), "nf4_gu arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "nf4_gu arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(group_size), &group_size), "nf4_gu arg7");
    const uint32_t wgs = static_cast<uint32_t>((ff_dim + 15) / 16);
    ze_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(nf4_gu)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(nf4_gu)");
    return key;
}

std::string append_gemv_nf4_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& W_packed, const TensorView& absmax,
                                    const TensorView& x, const TensorView& y,
                                    int group_size, const TensorView* quant_map) {
    if (!cmd_list) throw AurexException("append_gemv_nf4_bf16_l0: null cmd_list");
    int N = 0, K = 0, rows = 0;
    validate_4bit_weights(W_packed, absmax, group_size, quant_map, true, false, "append_gemv_nf4_bf16_l0", N, K);
    validate_4bit_gemv_io(x, y, N, K, "append_gemv_nf4_bf16_l0", rows);
    if (esimd_nf4_gemv_eligible(W_packed, absmax, x, group_size, rows)) {
        const uint8_t* wp = W_packed.ptr<uint8_t>();
        const void* sp = absmax.data;
        const float* qp = (quant_map && quant_map->valid()) ? quant_map->ptr<float>() : nullptr;
        const bf16* xp = x.ptr<bf16>();
        bf16* yp = y.ptr<bf16>();
        if (absmax.dtype == DType::BF16) {
            if (rows == 1) return dispatch_esimd_gemv_l0_rows<1, true>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
            if (rows == 2) return dispatch_esimd_gemv_l0_rows<2, true>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
            if (rows == 3) return dispatch_esimd_gemv_l0_rows<3, true>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
            return dispatch_esimd_gemv_l0_rows<4, true>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
        }
        if (rows == 1) return dispatch_esimd_gemv_l0_rows<1, false>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
        if (rows == 2) return dispatch_esimd_gemv_l0_rows<2, false>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
        if (rows == 3) return dispatch_esimd_gemv_l0_rows<3, false>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
        return dispatch_esimd_gemv_l0_rows<4, false>(ctx, cmd_list, wp, sp, qp, xp, yp, N, K);
    }
    if (absmax.dtype != DType::F32) {
        throw AurexException("append_gemv_nf4_bf16_l0 with BF16 absmax requires group_size==64, K%256==0, rows in 1..4, aligned buffers");
    }
    if (quant_map && quant_map->valid()) {
        if (rows == 1) return append_gemv_nf4_cmap_impl<1>(ctx, cmd_list, W_packed, absmax, *quant_map, x, y, group_size, 1);
        if (rows == 2) return append_gemv_nf4_cmap_impl<2>(ctx, cmd_list, W_packed, absmax, *quant_map, x, y, group_size, 2);
        if (rows == 3) return append_gemv_nf4_cmap_impl<3>(ctx, cmd_list, W_packed, absmax, *quant_map, x, y, group_size, 3);
        if (rows == 4) return append_gemv_nf4_cmap_impl<4>(ctx, cmd_list, W_packed, absmax, *quant_map, x, y, group_size, 4);
        return append_gemv_nf4_cmap_impl<0>(ctx, cmd_list, W_packed, absmax, *quant_map, x, y, group_size, rows);
    }
    if (rows == 1) return append_gemv_4bit_impl<QuantKind::NF4, 1>(ctx, cmd_list, W_packed, absmax, x, y, group_size, 1);
    if (rows == 2) return append_gemv_4bit_impl<QuantKind::NF4, 2>(ctx, cmd_list, W_packed, absmax, x, y, group_size, 2);
    if (rows == 3) return append_gemv_4bit_impl<QuantKind::NF4, 3>(ctx, cmd_list, W_packed, absmax, x, y, group_size, 3);
    if (rows == 4) return append_gemv_4bit_impl<QuantKind::NF4, 4>(ctx, cmd_list, W_packed, absmax, x, y, group_size, 4);
    return append_gemv_4bit_impl<QuantKind::NF4, 0>(ctx, cmd_list, W_packed, absmax, x, y, group_size, rows);
}

std::string append_gemv_nf4_gate_up_swiglu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                                   const TensorView& W_packed, const TensorView& absmax,
                                                   const TensorView& x, const TensorView& y,
                                                   int group_size, const TensorView* quant_map) {
    if (!cmd_list) throw AurexException("append_gemv_nf4_gate_up_swiglu_bf16_l0: null cmd_list");
    int N2 = 0, K = 0, rows = 0;
    validate_4bit_weights(W_packed, absmax, group_size, quant_map, true, true, "append_gemv_nf4_gate_up_swiglu_bf16_l0", N2, K);
    const int ff_dim = N2 / 2;
    validate_4bit_gemv_io(x, y, ff_dim, K, "append_gemv_nf4_gate_up_swiglu_bf16_l0", rows);
    const uint8_t* wp = W_packed.ptr<uint8_t>();
    const float* qp = (quant_map && quant_map->valid()) ? quant_map->ptr<float>() : nullptr;
    const bf16* xp = x.ptr<bf16>();
    bf16* yp = y.ptr<bf16>();
    if (esimd_nf4_gate_up_eligible(W_packed, absmax, x, group_size, rows)) {
        if (absmax.dtype == DType::BF16) {
            if (rows == 1) return dispatch_esimd_gate_up_l0_rows<1, true>(ctx, cmd_list, wp, absmax.data, qp, xp, yp, ff_dim, K);
            if (rows == 2) return dispatch_esimd_gate_up_l0_rows<2, true>(ctx, cmd_list, wp, absmax.data, qp, xp, yp, ff_dim, K);
            if (rows == 3) return dispatch_esimd_gate_up_l0_rows<3, true>(ctx, cmd_list, wp, absmax.data, qp, xp, yp, ff_dim, K);
            return dispatch_esimd_gate_up_l0_rows<4, true>(ctx, cmd_list, wp, absmax.data, qp, xp, yp, ff_dim, K);
        }
        if (rows == 1) return dispatch_esimd_gate_up_l0_rows<1, false>(ctx, cmd_list, wp, absmax.data, qp, xp, yp, ff_dim, K);
        if (rows == 2) return dispatch_esimd_gate_up_l0_rows<2, false>(ctx, cmd_list, wp, absmax.data, qp, xp, yp, ff_dim, K);
        if (rows == 3) return dispatch_esimd_gate_up_l0_rows<3, false>(ctx, cmd_list, wp, absmax.data, qp, xp, yp, ff_dim, K);
        return dispatch_esimd_gate_up_l0_rows<4, false>(ctx, cmd_list, wp, absmax.data, qp, xp, yp, ff_dim, K);
    }
    if (absmax.dtype != DType::F32) {
        throw AurexException("append_gemv_nf4_gate_up_swiglu_bf16_l0 with BF16 absmax requires group_size==64, K%256==0, rows in 1..4, aligned buffers");
    }
    const float* sp = absmax.ptr<float>();
    if (rows == 1) return append_gemv_nf4_gate_up_fallback_l0<1>(ctx, cmd_list, wp, sp, qp, xp, yp, ff_dim, K, group_size);
    if (rows == 2) return append_gemv_nf4_gate_up_fallback_l0<2>(ctx, cmd_list, wp, sp, qp, xp, yp, ff_dim, K, group_size);
    if (rows == 3) return append_gemv_nf4_gate_up_fallback_l0<3>(ctx, cmd_list, wp, sp, qp, xp, yp, ff_dim, K, group_size);
    if (rows == 4) return append_gemv_nf4_gate_up_fallback_l0<4>(ctx, cmd_list, wp, sp, qp, xp, yp, ff_dim, K, group_size);
    std::string label;
    for (int r = 0; r < rows; ++r) {
        label = append_gemv_nf4_gate_up_fallback_l0<1>(
            ctx, cmd_list, wp, sp, qp,
            xp + static_cast<size_t>(r) * K,
            yp + static_cast<size_t>(r) * ff_dim,
            ff_dim, K, group_size);
    }
    return label;
}

std::string append_gemv_int4_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& W_packed, const TensorView& scales,
                                     const TensorView& x, const TensorView& y,
                                     int group_size, bool s4_ba) {
    if (!cmd_list) throw AurexException("append_gemv_int4_bf16_l0: null cmd_list");
    int N = 0, K = 0, rows = 0;
    validate_4bit_weights(W_packed, scales, group_size, nullptr, true, false, "append_gemv_int4_bf16_l0", N, K);
    validate_4bit_gemv_io(x, y, N, K, "append_gemv_int4_bf16_l0", rows);
    if (esimd_nf4_gemv_eligible(W_packed, scales, x, group_size, rows)) {
        const uint8_t* wp = W_packed.ptr<uint8_t>();
        const bf16* xp = x.ptr<bf16>();
        bf16* yp = y.ptr<bf16>();
        if (s4_ba) {
            if (scales.dtype == DType::BF16) {
                if (rows == 1) return dispatch_esimd_int4_gemv_l0_rows<1, true, true>(ctx, cmd_list, wp, scales.data, xp, yp, N, K);
                if (rows == 2) return dispatch_esimd_int4_gemv_l0_rows<2, true, true>(ctx, cmd_list, wp, scales.data, xp, yp, N, K);
                if (rows == 3) return dispatch_esimd_int4_gemv_l0_rows<3, true, true>(ctx, cmd_list, wp, scales.data, xp, yp, N, K);
                return dispatch_esimd_int4_gemv_l0_rows<4, true, true>(ctx, cmd_list, wp, scales.data, xp, yp, N, K);
            }
            if (rows == 1) return dispatch_esimd_int4_gemv_l0_rows<1, false, true>(ctx, cmd_list, wp, scales.data, xp, yp, N, K);
            if (rows == 2) return dispatch_esimd_int4_gemv_l0_rows<2, false, true>(ctx, cmd_list, wp, scales.data, xp, yp, N, K);
            if (rows == 3) return dispatch_esimd_int4_gemv_l0_rows<3, false, true>(ctx, cmd_list, wp, scales.data, xp, yp, N, K);
            return dispatch_esimd_int4_gemv_l0_rows<4, false, true>(ctx, cmd_list, wp, scales.data, xp, yp, N, K);
        }
        if (scales.dtype == DType::BF16) {
            if (rows == 1) return dispatch_esimd_int4_gemv_l0_rows<1, true>(ctx, cmd_list, wp, scales.data, xp, yp, N, K);
            if (rows == 2) return dispatch_esimd_int4_gemv_l0_rows<2, true>(ctx, cmd_list, wp, scales.data, xp, yp, N, K);
            if (rows == 3) return dispatch_esimd_int4_gemv_l0_rows<3, true>(ctx, cmd_list, wp, scales.data, xp, yp, N, K);
            return dispatch_esimd_int4_gemv_l0_rows<4, true>(ctx, cmd_list, wp, scales.data, xp, yp, N, K);
        }
        if (rows == 1) return dispatch_esimd_int4_gemv_l0_rows<1, false>(ctx, cmd_list, wp, scales.data, xp, yp, N, K);
        if (rows == 2) return dispatch_esimd_int4_gemv_l0_rows<2, false>(ctx, cmd_list, wp, scales.data, xp, yp, N, K);
        if (rows == 3) return dispatch_esimd_int4_gemv_l0_rows<3, false>(ctx, cmd_list, wp, scales.data, xp, yp, N, K);
        return dispatch_esimd_int4_gemv_l0_rows<4, false>(ctx, cmd_list, wp, scales.data, xp, yp, N, K);
    }
    if (scales.dtype != DType::F32) {
        throw AurexException("append_gemv_int4_bf16_l0 with BF16 scales requires group_size==64, K%256==0, rows in 1..4, aligned buffers");
    }
    if (rows == 1) return append_gemv_4bit_impl<QuantKind::INT4Sym, 1>(ctx, cmd_list, W_packed, scales, x, y, group_size, 1);
    if (rows == 2) return append_gemv_4bit_impl<QuantKind::INT4Sym, 2>(ctx, cmd_list, W_packed, scales, x, y, group_size, 2);
    if (rows == 3) return append_gemv_4bit_impl<QuantKind::INT4Sym, 3>(ctx, cmd_list, W_packed, scales, x, y, group_size, 3);
    if (rows == 4) return append_gemv_4bit_impl<QuantKind::INT4Sym, 4>(ctx, cmd_list, W_packed, scales, x, y, group_size, 4);
    return append_gemv_4bit_impl<QuantKind::INT4Sym, 0>(ctx, cmd_list, W_packed, scales, x, y, group_size, rows);
}

std::string append_gemv_int4_gate_up_swiglu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                                    const TensorView& W_packed, const TensorView& scales,
                                                    const TensorView& x, const TensorView& y,
                                                    int group_size, bool s4_ba) {
    if (!cmd_list) throw AurexException("append_gemv_int4_gate_up_swiglu_bf16_l0: null cmd_list");
    int N = 0, K = 0, rows = 0;
    validate_4bit_weights(W_packed, scales, group_size, nullptr, true, true, "append_gemv_int4_gate_up_swiglu_bf16_l0", N, K);
    const int ff_dim = N / 2;
    validate_4bit_gemv_io(x, y, ff_dim, K, "append_gemv_int4_gate_up_swiglu_bf16_l0", rows);
    if (!esimd_nf4_gate_up_eligible(W_packed, scales, x, group_size, rows)) {
        throw AurexException("append_gemv_int4_gate_up_swiglu_bf16_l0 requires group_size==64, K%256==0, rows in 1..4, aligned buffers");
    }
    const uint8_t* wp = W_packed.ptr<uint8_t>();
    const bf16* xp = x.ptr<bf16>();
    bf16* yp = y.ptr<bf16>();
    if (s4_ba) {
        if (scales.dtype == DType::BF16) {
            if (rows == 1) return dispatch_esimd_int4_gate_up_l0_rows<1, true, true>(ctx, cmd_list, wp, scales.data, xp, yp, ff_dim, K);
            if (rows == 2) return dispatch_esimd_int4_gate_up_l0_rows<2, true, true>(ctx, cmd_list, wp, scales.data, xp, yp, ff_dim, K);
            if (rows == 3) return dispatch_esimd_int4_gate_up_l0_rows<3, true, true>(ctx, cmd_list, wp, scales.data, xp, yp, ff_dim, K);
            return dispatch_esimd_int4_gate_up_l0_rows<4, true, true>(ctx, cmd_list, wp, scales.data, xp, yp, ff_dim, K);
        }
        if (rows == 1) return dispatch_esimd_int4_gate_up_l0_rows<1, false, true>(ctx, cmd_list, wp, scales.data, xp, yp, ff_dim, K);
        if (rows == 2) return dispatch_esimd_int4_gate_up_l0_rows<2, false, true>(ctx, cmd_list, wp, scales.data, xp, yp, ff_dim, K);
        if (rows == 3) return dispatch_esimd_int4_gate_up_l0_rows<3, false, true>(ctx, cmd_list, wp, scales.data, xp, yp, ff_dim, K);
        return dispatch_esimd_int4_gate_up_l0_rows<4, false, true>(ctx, cmd_list, wp, scales.data, xp, yp, ff_dim, K);
    }
    if (scales.dtype == DType::BF16) {
        if (rows == 1) return dispatch_esimd_int4_gate_up_l0_rows<1, true>(ctx, cmd_list, wp, scales.data, xp, yp, ff_dim, K);
        if (rows == 2) return dispatch_esimd_int4_gate_up_l0_rows<2, true>(ctx, cmd_list, wp, scales.data, xp, yp, ff_dim, K);
        if (rows == 3) return dispatch_esimd_int4_gate_up_l0_rows<3, true>(ctx, cmd_list, wp, scales.data, xp, yp, ff_dim, K);
        return dispatch_esimd_int4_gate_up_l0_rows<4, true>(ctx, cmd_list, wp, scales.data, xp, yp, ff_dim, K);
    }
    if (rows == 1) return dispatch_esimd_int4_gate_up_l0_rows<1, false>(ctx, cmd_list, wp, scales.data, xp, yp, ff_dim, K);
    if (rows == 2) return dispatch_esimd_int4_gate_up_l0_rows<2, false>(ctx, cmd_list, wp, scales.data, xp, yp, ff_dim, K);
    if (rows == 3) return dispatch_esimd_int4_gate_up_l0_rows<3, false>(ctx, cmd_list, wp, scales.data, xp, yp, ff_dim, K);
    return dispatch_esimd_int4_gate_up_l0_rows<4, false>(ctx, cmd_list, wp, scales.data, xp, yp, ff_dim, K);
}

std::string append_gemm_nf4_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& A, const TensorView& W_packed,
                                    const TensorView& absmax, const TensorView& C,
                                    int group_size, const TensorView* quant_map) {
    if (!cmd_list) throw AurexException("append_gemm_nf4_bf16_l0: null cmd_list");
    int N = 0, K = 0, M = 0;
    validate_4bit_weights(W_packed, absmax, group_size, quant_map, true, false, "append_gemm_nf4_bf16_l0", N, K);
    validate_4bit_gemm_io(A, C, N, K, "append_gemm_nf4_bf16_l0", M);
    if (!quant_map || !quant_map->valid()) {
        std::string label;
        if (detail::try_append_esimd_nf4_gemm_bf16_l0(ctx, cmd_list, A, W_packed, absmax, C, group_size, label)) {
            return label;
        }
    }
    if (absmax.dtype != DType::F32) {
        throw AurexException("append_gemm_nf4_bf16_l0 with BF16 absmax requires standard NF4 map, group_size==64, K%64==0, aligned A/W");
    }
    if (quant_map && quant_map->valid()) {
        return append_gemm_4bit_impl<QuantKind::NF4, true>(ctx, cmd_list, A, W_packed, absmax, quant_map, C, group_size);
    }
    return append_gemm_4bit_nomap_impl<QuantKind::NF4>(ctx, cmd_list, A, W_packed, absmax, C, group_size);
}

std::string append_gemm_int4_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& A, const TensorView& W_packed,
                                     const TensorView& scales, const TensorView& C,
                                     int group_size, bool s4_ba) {
    if (!cmd_list) throw AurexException("append_gemm_int4_bf16_l0: null cmd_list");
    int N = 0, K = 0, M = 0;
    validate_4bit_weights(W_packed, scales, group_size, nullptr, true, false, "append_gemm_int4_bf16_l0", N, K);
    validate_4bit_gemm_io(A, C, N, K, "append_gemm_int4_bf16_l0", M);
    std::string label;
    if (detail::try_append_esimd_int4_gemm_bf16_l0(ctx, cmd_list, A, W_packed, scales, C, group_size, label, s4_ba)) {
        return label;
    }
    if (s4_ba) {
        throw AurexException("append_gemm_int4_bf16_l0 with s4_ba=true requires group_size==64, K%64==0, aligned A/W");
    }
    if (scales.dtype == DType::BF16) {
        return append_gemm_4bit_nomap_impl<QuantKind::INT4Sym, true>(ctx, cmd_list, A, W_packed, scales, C, group_size);
    }
    return append_gemm_4bit_nomap_impl<QuantKind::INT4Sym, false>(ctx, cmd_list, A, W_packed, scales, C, group_size);
}

} // namespace detail
} // namespace aurex
