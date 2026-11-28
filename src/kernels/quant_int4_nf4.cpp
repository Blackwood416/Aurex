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
    0.4407079219818115f,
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

            if ((K & 7) == 0 && (group_size & 7) == 0) {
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

            if ((K & 7) == 0 && (group_size & 7) == 0) {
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
        const int num_groups = K / group_size;
        const int packed_bytes_per_block = group_size / 2;
        const bool bs64 = (packed_bytes_per_block == 32);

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

            constexpr int stride = 16 * 4;
            int byte_offset = lane * 4;
            for (; byte_offset + 3 < half_k; byte_offset += stride) {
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
            for (; byte_offset < half_k; byte_offset += 16) {
                const uint8_t gb = gate_packed[byte_offset];
                const uint8_t ub = up_packed[byte_offset];
                const int blk_off = byte_offset / packed_bytes_per_block;
                const float ga = gate_scales[blk_off];
                const float ua = up_scales[blk_off];
                const int ii = byte_offset * 2;
                const float gw_hi = lut[gb >> 4] * ga;
                const float gw_lo = lut[gb & 0xFu] * ga;
                const float uw_hi = lut[ub >> 4] * ua;
                const float uw_lo = lut[ub & 0xFu] * ua;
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

template <QuantKind Kind, bool CustomMap>
struct Gemm4BitEsimdDpaswKernel {
    const bf16* A;
    const uint8_t* W_packed;
    const float* scales;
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
                    lut = esimd::block_load<float, 16>(qmap);
                } else {
                    lut = esimd_simd<float, 16>({
                        -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
                        -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
                        0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
                        0.4407079219818115f, 0.5626170039176941f, 0.7229568362236023f, 1.0f});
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
        const bool a_aligned16 = ((K & 7) == 0);
        const bool c_aligned16 = ((N & 7) == 0);
        const bool w_aligned4 = ((half_k & 3) == 0);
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
                const float* sptr = scales + static_cast<size_t>(n_global) * num_groups;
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
                    const float sc = sptr[k_sub / group_size];
                    f_even *= sc;
                    f_odd *= sc;
                } else {
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const int ke = k_sub + 2 * p;
                        const int ko = ke + 1;
                        f_even[p] *= (ke < K) ? sptr[ke / group_size] : 0.0f;
                        f_odd[p] *= (ko < K) ? sptr[ko / group_size] : 0.0f;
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
template <QuantKind Kind>
struct Gemm4BitEsimdDpaswNoMapKernel {
    const bf16* A;
    const uint8_t* W_packed;
    const float* scales;
    bf16* C;
    int M;
    int N;
    int K;
    int group_size;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        Gemm4BitEsimdDpaswKernel<Kind, false>{A, W_packed, scales, nullptr, C, M, N, K, group_size}(it);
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

template <QuantKind Kind>
struct Gemm4BitFastEsimdKernel {
    const bf16* A;
    const uint8_t* W_packed;
    const float* scales;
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
                    0.4407079219818115f, 0.5626170039176941f, 0.7229568362236023f, 1.0f});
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

            const float s0 = scales[static_cast<size_t>(n_col0 + 0) * num_groups + kt];
            const float s1 = scales[static_cast<size_t>(n_col0 + 1) * num_groups + kt];
            const float s2 = scales[static_cast<size_t>(n_col0 + 2) * num_groups + kt];
            const float s3 = scales[static_cast<size_t>(n_col0 + 3) * num_groups + kt];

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

template <QuantKind Kind>
std::string append_gemm_4bit_nomap_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& A, const TensorView& W_packed,
                                        const TensorView& scales, const TensorView& C,
                                        int group_size) {
    const bf16* ap = A.ptr<bf16>();
    const uint8_t* wp = W_packed.ptr<uint8_t>();
    const float* sp = scales.ptr<float>();
    bf16* cp = C.ptr<bf16>();
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(W_packed.shape[0]);

    if ((M % kQFBM == 0) && (N % kQFBN == 0) && (K % kQFBK == 0) && group_size == 64) {
        const int grid_m = M / kQFBM;
        const int grid_n = N / kQFBN;
        const std::string key =
            (Kind == QuantKind::NF4) ? "gemm_nf4_fast_dpasw" : "gemm_int4_fast_dpasw";
        ze_kernel_handle_t zk =
            ctx.kernel_registry()
                .get_or_load<Gemm4BitFastEsimdKernel<Kind>>(ctx, key, 7)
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
        (Kind == QuantKind::NF4) ? "gemm_nf4_dpasw" : "gemm_int4_dpasw";
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<Gemm4BitEsimdDpaswNoMapKernel<Kind>>(ctx, key, 8)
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

// --- Eager Public APIs ---

void gemv_nf4_bf16(Context& ctx, const TensorView& W_packed, const TensorView& absmax,
                   const TensorView& x, const TensorView& y,
                   int group_size, const TensorView* quant_map) {
    if (!W_packed.valid() || !absmax.valid() || !x.valid() || !y.valid() ||
        W_packed.dtype != DType::U8 || absmax.dtype != DType::F32 ||
        x.dtype != DType::BF16 || y.dtype != DType::BF16) {
        throw AurexException("gemv_nf4_bf16 requires U8 W_packed, F32 absmax, BF16 x/y");
    }
    const int N = static_cast<int>(W_packed.shape[0]);
    const int K = static_cast<int>(W_packed.shape[1]) * 2;
    const int rows = (x.ndim == 1) ? 1 : static_cast<int>(x.shape[0]);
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
    if (!W_packed.valid() || !absmax.valid() || !x.valid() || !y.valid() ||
        W_packed.dtype != DType::U8 || absmax.dtype != DType::F32 ||
        x.dtype != DType::BF16 || y.dtype != DType::BF16) {
        throw AurexException("gemv_nf4_gate_up_swiglu_bf16 requires U8 W_packed, F32 absmax, BF16 x/y");
    }
    const int ff_dim = static_cast<int>(W_packed.shape[0] / 2);
    const int K = static_cast<int>(W_packed.shape[1]) * 2;
    const int rows = (x.ndim == 1) ? 1 : static_cast<int>(x.shape[0]);
    const uint8_t* wp = W_packed.ptr<uint8_t>();
    const float* sp = absmax.ptr<float>();
    const float* qp = (quant_map && quant_map->valid()) ? quant_map->ptr<float>() : nullptr;
    const bf16* xp = x.ptr<bf16>();
    bf16* yp = y.ptr<bf16>();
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
                    const TensorView& x, const TensorView& y, int group_size) {
    if (!W_packed.valid() || !scales.valid() || !x.valid() || !y.valid() ||
        W_packed.dtype != DType::U8 || scales.dtype != DType::F32 ||
        x.dtype != DType::BF16 || y.dtype != DType::BF16) {
        throw AurexException("gemv_int4_bf16 requires U8 W_packed, F32 scales, BF16 x/y");
    }
    const int N = static_cast<int>(W_packed.shape[0]);
    const int K = static_cast<int>(W_packed.shape[1]) * 2;
    const int rows = (x.ndim == 1) ? 1 : static_cast<int>(x.shape[0]);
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

void gemm_nf4_bf16(Context& ctx, const TensorView& A,
                   const TensorView& W_packed, const TensorView& absmax,
                   const TensorView& C, int group_size,
                   const TensorView* quant_map) {
    if (!A.valid() || !W_packed.valid() || !absmax.valid() || !C.valid() ||
        A.dtype != DType::BF16 || W_packed.dtype != DType::U8 ||
        absmax.dtype != DType::F32 || C.dtype != DType::BF16) {
        throw AurexException("gemm_nf4_bf16 requires BF16 A/C, U8 W_packed, F32 absmax");
    }
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(W_packed.shape[0]);
    if ((K & 1) != 0 || W_packed.shape[1] * 2 != K || C.shape[0] != M || C.shape[1] != N) {
        throw AurexException("gemm_nf4_bf16 dimension mismatch");
    }
    const int grid_m = (M + kQBM - 1) / kQBM;
    const int grid_n = (N + kQBN - 1) / kQBN;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kQWG),
                                 sycl::range<1>(kQWG));
    if (quant_map && quant_map->valid()) {
        ctx.sycl_queue().parallel_for(
            ndr, Gemm4BitEsimdDpaswKernel<QuantKind::NF4, true>{
                     A.ptr<bf16>(), W_packed.ptr<uint8_t>(), absmax.ptr<float>(),
                     quant_map->ptr<float>(), C.ptr<bf16>(), M, N, K, group_size});
    } else if ((M % kQFBM == 0) && (N % kQFBN == 0) && (K % kQFBK == 0) && group_size == 64) {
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
                    const TensorView& C, int group_size) {
    if (!A.valid() || !W_packed.valid() || !scales.valid() || !C.valid() ||
        A.dtype != DType::BF16 || W_packed.dtype != DType::U8 ||
        scales.dtype != DType::F32 || C.dtype != DType::BF16) {
        throw AurexException("gemm_int4_bf16 requires BF16 A/C, U8 W_packed, F32 scales");
    }
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(W_packed.shape[0]);
    if ((K & 1) != 0 || W_packed.shape[1] * 2 != K || C.shape[0] != M || C.shape[1] != N) {
        throw AurexException("gemm_int4_bf16 dimension mismatch");
    }
    const int grid_m = (M + kQBM - 1) / kQBM;
    const int grid_n = (N + kQBN - 1) / kQBN;
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_m * grid_n) * kQWG),
                                 sycl::range<1>(kQWG));
    if ((M % kQFBM == 0) && (N % kQFBN == 0) && (K % kQFBK == 0) && group_size == 64) {
        const int fgrid_m = M / kQFBM;
        const int fgrid_n = N / kQFBN;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(fgrid_m * fgrid_n) * kQFWG),
                              sycl::range<1>(kQFWG)),
            Gemm4BitFastEsimdKernel<QuantKind::INT4Sym>{
                A.ptr<bf16>(), W_packed.ptr<uint8_t>(), scales.ptr<float>(),
                C.ptr<bf16>(), N, K, fgrid_n});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, Gemm4BitEsimdDpaswNoMapKernel<QuantKind::INT4Sym>{
                     A.ptr<bf16>(), W_packed.ptr<uint8_t>(), scales.ptr<float>(),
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

std::string append_gemv_nf4_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& W_packed, const TensorView& absmax,
                                    const TensorView& x, const TensorView& y,
                                    int group_size, const TensorView* quant_map) {
    const int rows = (x.ndim == 1) ? 1 : static_cast<int>(x.shape[0]);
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
    const uint8_t* wp = W_packed.ptr<uint8_t>();
    const float* sp = absmax.ptr<float>();
    const float* qp = (quant_map && quant_map->valid()) ? quant_map->ptr<float>() : nullptr;
    const bf16* xp = x.ptr<bf16>();
    bf16* yp = y.ptr<bf16>();
    const int ff_dim = static_cast<int>(W_packed.shape[0] / 2);
    const int K = static_cast<int>(W_packed.shape[1]) * 2;
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<GemvNf4GateUpSwiGLUKernel<1>>(ctx, "gemv_nf4_gate_up_swiglu_r1", 8)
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
    return "gemv_nf4_gate_up_swiglu";
}

std::string append_gemv_int4_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& W_packed, const TensorView& scales,
                                     const TensorView& x, const TensorView& y,
                                     int group_size) {
    const int rows = (x.ndim == 1) ? 1 : static_cast<int>(x.shape[0]);
    if (rows == 1) return append_gemv_4bit_impl<QuantKind::INT4Sym, 1>(ctx, cmd_list, W_packed, scales, x, y, group_size, 1);
    if (rows == 2) return append_gemv_4bit_impl<QuantKind::INT4Sym, 2>(ctx, cmd_list, W_packed, scales, x, y, group_size, 2);
    if (rows == 4) return append_gemv_4bit_impl<QuantKind::INT4Sym, 4>(ctx, cmd_list, W_packed, scales, x, y, group_size, 4);
    return append_gemv_4bit_impl<QuantKind::INT4Sym, 0>(ctx, cmd_list, W_packed, scales, x, y, group_size, rows);
}

std::string append_gemm_nf4_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& A, const TensorView& W_packed,
                                    const TensorView& absmax, const TensorView& C,
                                    int group_size, const TensorView* quant_map) {
    if (quant_map && quant_map->valid()) {
        return append_gemm_4bit_impl<QuantKind::NF4, true>(ctx, cmd_list, A, W_packed, absmax, quant_map, C, group_size);
    }
    return append_gemm_4bit_nomap_impl<QuantKind::NF4>(ctx, cmd_list, A, W_packed, absmax, C, group_size);
}

std::string append_gemm_int4_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& A, const TensorView& W_packed,
                                     const TensorView& scales, const TensorView& C,
                                     int group_size) {
    return append_gemm_4bit_nomap_impl<QuantKind::INT4Sym>(ctx, cmd_list, A, W_packed, scales, C, group_size);
}

} // namespace detail
} // namespace aurex
