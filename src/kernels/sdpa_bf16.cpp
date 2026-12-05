#include "aurex/ops.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/ext/oneapi/group_local_memory.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace aurex {

namespace {

// --- bf16 Decode SDPA (Q=1, SDPA_ORDER=1 round-robin K/V scan near 403 GB/s DRAM roof) ---
// Ported from Arc-ISA-Research/bench/bf16_sdpa.cpp with:
//   - group_local_memory_for_overwrite (ZERO local_accessor hidden L0 ABI args)
//   - Native GQA support (kv_head = head / heads_per_kv)
//   - Aligned fast-path (zero branch inner loop) + arbitrary tail seq_len support
//   - Supports D=64 (PER_LANE=2, SPLIT=16), D=128 (PER_LANE=4, SPLIT=16), D=256 (PER_LANE=8, SPLIT=8)
template <int HeadDim, int Split, bool AlignedSeq>
struct SdpaDecodeOrder1Kernel {
    static constexpr int kLanes = 32;
    static constexpr int kPerLane = HeadDim / kLanes;
    static constexpr int kUnroll = (HeadDim == 256) ? 4 : 8;
    static constexpr int kWG = kLanes * Split;
    static constexpr int kShareFloats = 2 * kUnroll * kLanes * Split;
    static constexpr int kPartStride = 2 + kPerLane;
    static constexpr int kPartFloats = Split * kLanes * kPartStride;

    const bf16* Q;
    const bf16* K;
    const bf16* V;
    bf16* O;
    int num_heads;
    int num_kv_heads;
    int seq_len;
    int kv_stride;
    float scale;

    void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto shares_ptr =
            sycl::ext::oneapi::group_local_memory_for_overwrite<float[kShareFloats]>(grp);
        auto parts_ptr =
            sycl::ext::oneapi::group_local_memory_for_overwrite<float[kPartFloats]>(grp);
        float* shares = &((*shares_ptr)[0]);
        float* parts = &((*parts_ptr)[0]);

        const int lid = static_cast<int>(it.get_local_linear_id());
        const int bh = static_cast<int>(it.get_group(0));
        const int slice = lid / kLanes;
        const int lane = lid % kLanes;
        const int d0 = lane * kPerLane;

        const int b = bh / num_heads;
        const int h = bh % num_heads;
        const int heads_per_kv = num_heads / num_kv_heads;
        const int kv_bh = b * num_kv_heads + (h / heads_per_kv);

        using kv_vec = sycl::vec<bf16, kPerLane>;
        using acc_vec = sycl::vec<float, kPerLane>;
        using dot4 = sycl::vec<float, 4>;

        const bf16* qp = Q + static_cast<size_t>(bh) * HeadDim;
        const bf16* kp = K + static_cast<size_t>(kv_bh) * kv_stride * HeadDim;
        const bf16* vp = V + static_cast<size_t>(kv_bh) * kv_stride * HeadDim;

        const acc_vec qv =
            (*reinterpret_cast<const kv_vec*>(qp + d0)).template convert<float>();

        acc_vec acc(0.0f);
        float m = -INFINITY;
        float l = 0.0f;

        const int nblk = AlignedSeq
                             ? (seq_len / (Split * kUnroll))
                             : ((seq_len + Split * kUnroll - 1) / (Split * kUnroll));

        for (int blk = 0; blk < nblk; ++blk) {
            const size_t base_key = static_cast<size_t>(slice + blk * Split) * kUnroll;
            float dots[kUnroll];
            kv_vec vA[kUnroll];

            // Compute Q*K dots on-the-fly without caching full FP32 kA[kUnroll] in GRFs,
            // and hold V as compact BF16 kv_vec[kUnroll] (zero register spill on HeadDim=256!).
            if constexpr (AlignedSeq) {
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const size_t key = base_key + u;
                    const acc_vec kv =
                        (*reinterpret_cast<const kv_vec*>(kp + key * HeadDim + d0)).template convert<float>();
                    if constexpr (kPerLane == 2) {
                        dots[u] = kv[0] * qv[0] + kv[1] * qv[1];
                    } else if constexpr (kPerLane == 4) {
                        dots[u] = sycl::dot(kv, qv);
                    } else {
                        float s = 0.0f;
#pragma unroll
                        for (int j = 0; j < kPerLane; ++j) s += kv[j] * qv[j];
                        dots[u] = s;
                    }
                }
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const size_t key = base_key + u;
                    vA[u] = *reinterpret_cast<const kv_vec*>(vp + key * HeadDim + d0);
                }
            } else {
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const size_t key = base_key + u;
                    if (key < static_cast<size_t>(seq_len)) {
                        const acc_vec kv =
                            (*reinterpret_cast<const kv_vec*>(kp + key * HeadDim + d0)).template convert<float>();
                        if constexpr (kPerLane == 2) {
                            dots[u] = kv[0] * qv[0] + kv[1] * qv[1];
                        } else if constexpr (kPerLane == 4) {
                            dots[u] = sycl::dot(kv, qv);
                        } else {
                            float s = 0.0f;
#pragma unroll
                            for (int j = 0; j < kPerLane; ++j) s += kv[j] * qv[j];
                            dots[u] = s;
                        }
                        vA[u] = *reinterpret_cast<const kv_vec*>(vp + key * HeadDim + d0);
                    } else {
                        dots[u] = 0.0f;
                        vA[u] = kv_vec(bf16(0.0f));
                    }
                }
            }

            // Cross-pass-safe SLM all-reduce (SDPA_REDUCE=1, immune to IGC SIMD narrowing bug).
            const int sbase = (slice * 2 + (blk & 1)) * kUnroll * kLanes;
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                shares[sbase + u * kLanes + lane] = dots[u] * scale;
            }
            sycl::group_barrier(grp);

#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const float* row = &shares[sbase + u * kLanes];
                dot4 s4(0.0f);
#pragma unroll
                for (int j = 0; j < kLanes / 4; ++j) {
                    s4 += (*reinterpret_cast<const dot4*>(row + 4 * j));
                }
                float dval = (s4.x() + s4.y()) + (s4.z() + s4.w());
                if constexpr (!AlignedSeq) {
                    if (base_key + u >= static_cast<size_t>(seq_len)) {
                        dval = -INFINITY;
                    }
                }
                dots[u] = dval;
            }

            float block_max = dots[0];
#pragma unroll
            for (int u = 1; u < kUnroll; ++u) block_max = sycl::fmax(block_max, dots[u]);

            if constexpr (AlignedSeq) {
                const float m_new = sycl::fmax(m, block_max);
                const float alpha = sycl::exp(m - m_new);
                l *= alpha;
                acc *= alpha;
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const float p = sycl::exp(dots[u] - m_new);
                    l += p;
                    acc += vA[u].template convert<float>() * p;
                }
                m = m_new;
            } else {
                if (block_max > -INFINITY) {
                    const float m_new = sycl::fmax(m, block_max);
                    const float alpha = (m > -INFINITY) ? sycl::exp(m - m_new) : 0.0f;
                    l *= alpha;
                    acc *= alpha;
#pragma unroll
                    for (int u = 0; u < kUnroll; ++u) {
                        const float p =
                            (dots[u] > -INFINITY) ? sycl::exp(dots[u] - m_new) : 0.0f;
                        l += p;
                        acc += vA[u].template convert<float>() * p;
                    }
                    m = m_new;
                }
            }
        }

        // End-of-kernel merge across Split slices.
        {
            const int slot = (slice * kLanes + lane) * kPartStride;
            parts[slot + 0] = m;
            parts[slot + 1] = l;
#pragma unroll
            for (int j = 0; j < kPerLane; ++j) parts[slot + 2 + j] = acc[j];
        }
        sycl::group_barrier(grp);

        if (slice == 0) {
            float M_all = -INFINITY;
            for (int s = 0; s < Split; ++s) {
                M_all = sycl::fmax(M_all, parts[(s * kLanes + lane) * kPartStride]);
            }
            acc_vec acc_all(0.0f);
            float l_all = 0.0f;
            for (int s = 0; s < Split; ++s) {
                const float* p = &parts[(s * kLanes + lane) * kPartStride];
                if (p[1] > 0.0f && p[0] > -INFINITY) {
                    const float w = sycl::exp(p[0] - M_all);
                    l_all += p[1] * w;
#pragma unroll
                    for (int j = 0; j < kPerLane; ++j) acc_all[j] += p[2 + j] * w;
                }
            }
            const acc_vec out = (l_all > 0.0f) ? (acc_all / l_all) : acc_vec(0.0f);
            *reinterpret_cast<kv_vec*>(O + static_cast<size_t>(bh) * HeadDim + d0) =
                out.template convert<bf16>();
        }
    }
};

template <int HeadDim, int Split>
struct SdpaDecodeOrder1CtrlKernel {
    static constexpr int kWG = SdpaDecodeOrder1Kernel<HeadDim, Split, false>::kWG;
    const bf16* Q;
    const bf16* K;
    const bf16* V;
    bf16* O;
    int num_heads;
    int num_kv_heads;
    const GraphControl* ctrl;
    int kv_stride;
    float scale;

    void operator()(sycl::nd_item<1> it) const {
        SdpaDecodeOrder1Kernel<HeadDim, Split, false>{
            Q, K, V, O, num_heads, num_kv_heads, ctrl->seq_len, kv_stride, scale}(it);
    }
};

// Generic fallback for any head_dim (e.g. non-64/128/256 or very small odd shapes).
struct SdpaDecodeGenericKernel {
    const bf16* Q;
    const bf16* K;
    const bf16* V;
    bf16* O;
    int num_heads;
    int num_kv_heads;
    int head_dim;
    int seq_len;
    int kv_stride;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);
        const int bh = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        constexpr int kWG = 256;

        const int b = bh / num_heads;
        const int h = bh % num_heads;
        const int kv_bh = b * num_kv_heads + (h / (num_heads / num_kv_heads));
        const bf16* qp = Q + static_cast<size_t>(bh) * head_dim;
        const bf16* kp = K + static_cast<size_t>(kv_bh) * kv_stride * head_dim;
        const bf16* vp = V + static_cast<size_t>(kv_bh) * kv_stride * head_dim;
        bf16* op = O + static_cast<size_t>(bh) * head_dim;

        // First pass: max logit over seq_len (each work-item handles a subset of keys).
        float lmax = -INFINITY;
        for (int t = lid; t < seq_len; t += kWG) {
            const bf16* kt = kp + static_cast<size_t>(t) * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot += static_cast<float>(qp[d]) * static_cast<float>(kt[d]);
            }
            lmax = sycl::fmax(lmax, dot * scale);
        }
        float sg_max = sycl::reduce_over_group(sg, lmax, sycl::maximum<float>{});
        if (lane == 0) (*smem)[sg_id] = sg_max;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            float gmax = sycl::reduce_over_group(sg, (*smem)[lane], sycl::maximum<float>{});
            if (lane == 0) (*smem)[0] = gmax;
        }
        sycl::group_barrier(grp);
        const float max_logit = (*smem)[0];
        sycl::group_barrier(grp);

        // Second pass: sum of exp.
        float lsum = 0.0f;
        for (int t = lid; t < seq_len; t += kWG) {
            const bf16* kt = kp + static_cast<size_t>(t) * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot += static_cast<float>(qp[d]) * static_cast<float>(kt[d]);
            }
            lsum += sycl::exp(dot * scale - max_logit);
        }
        float sg_sum = sycl::reduce_over_group(sg, lsum, sycl::plus<float>{});
        if (lane == 0) (*smem)[sg_id] = sg_sum;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            float gsum = sycl::reduce_over_group(sg, (*smem)[lane], sycl::plus<float>{});
            if (lane == 0) (*smem)[0] = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        }
        sycl::group_barrier(grp);
        const float inv_sum = (*smem)[0];

        // Third pass: each work-item accumulates output dims d = lid, lid+kWG, ...
        for (int d = lid; d < head_dim; d += kWG) {
            float acc = 0.0f;
            for (int t = 0; t < seq_len; ++t) {
                const bf16* kt = kp + static_cast<size_t>(t) * head_dim;
                float dot = 0.0f;
                for (int k = 0; k < head_dim; ++k) {
                    dot += static_cast<float>(qp[k]) * static_cast<float>(kt[k]);
                }
                const float p = sycl::exp(dot * scale - max_logit) * inv_sum;
                acc += p * static_cast<float>(vp[static_cast<size_t>(t) * head_dim + d]);
            }
            op[d] = bf16(acc);
        }
    }
};

// --- bf16 Prefill FlashAttention (Online Softmax, GQA + Causal early exit) ---
// One sub-group (SG=16) handles 1 (q_pos, head); WG=128 = 8 sub-groups = 8 q_rows.
// Q:   [seq_len_q, num_heads * head_dim]
// K/V: [num_kv_heads, kv_stride, head_dim]
// Out: [seq_len_q, num_heads * head_dim]
template <int HeadDim>
struct SdpaPrefillFlashKernel {
    static constexpr int kSG = 16;
    static constexpr int kWG = 128; // 8 sub-groups per WG
    static constexpr int kRowsPerWG = kWG / kSG;
    static constexpr int kDPerLane = HeadDim / kSG; // 4 (D=64), 8 (D=128), 16 (D=256)
    static constexpr int kTileKV = 16;

    const bf16* Q;
    const bf16* K;
    const bf16* V;
    bf16* O;
    int num_heads;
    int num_kv_heads;
    int seq_len_q;
    int seq_len_kv;
    int kv_stride;
    int causal;
    int start_pos;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int total_qh = seq_len_q * num_heads;
        const int qh = static_cast<int>(it.get_group(0)) * kRowsPerWG + sg_id;
        if (qh >= total_qh) return;

        const int q_pos = qh / num_heads;
        const int h = qh % num_heads;
        const int kv_h = h / (num_heads / num_kv_heads);

        const int max_key = causal ? sycl::min(seq_len_kv - 1, start_pos + q_pos) : (seq_len_kv - 1);
        const bf16* qp = Q + (static_cast<size_t>(q_pos) * num_heads + h) * HeadDim;
        const bf16* kp = K + static_cast<size_t>(kv_h) * kv_stride * HeadDim;
        const bf16* vp = V + static_cast<size_t>(kv_h) * kv_stride * HeadDim;
        bf16* op = O + (static_cast<size_t>(q_pos) * num_heads + h) * HeadDim;

        float q_reg[kDPerLane];
        float acc[kDPerLane];
#pragma unroll
        for (int i = 0; i < kDPerLane; ++i) {
            q_reg[i] = static_cast<float>(qp[lane * kDPerLane + i]);
            acc[i] = 0.0f;
        }

        float m = -INFINITY;
        float l = 0.0f;

        for (int kb = 0; kb <= max_key; kb += kTileKV) {
            const int kend = sycl::min(kb + kTileKV, max_key + 1);
            float tile_scores[kTileKV];
            float tile_max = -INFINITY;

            for (int u = 0; u < kTileKV; ++u) {
                const int k_pos = kb + u;
                if (k_pos < kend) {
                    const bf16* krow = kp + static_cast<size_t>(k_pos) * HeadDim + lane * kDPerLane;
                    float partial = 0.0f;
#pragma unroll
                    for (int i = 0; i < kDPerLane; ++i) {
                        partial += q_reg[i] * static_cast<float>(krow[i]);
                    }
                    const float dot =
                        sycl::reduce_over_group(sg, partial, sycl::plus<float>{}) * scale;
                    tile_scores[u] = dot;
                    tile_max = sycl::fmax(tile_max, dot);
                } else {
                    tile_scores[u] = -INFINITY;
                }
            }

            if (tile_max > -INFINITY) {
                // Two-sided safe online softmax rescaling (exponent always <= 0 -> no inf/NaN).
                const float m_new = sycl::fmax(m, tile_max);
                const float rescale_prev = (m > -INFINITY) ? sycl::exp(m - m_new) : 0.0f;
                l *= rescale_prev;
#pragma unroll
                for (int i = 0; i < kDPerLane; ++i) acc[i] *= rescale_prev;

                for (int u = 0; u < kTileKV; ++u) {
                    const int k_pos = kb + u;
                    if (k_pos < kend) {
                        const float p = sycl::exp(tile_scores[u] - m_new);
                        l += p;
                        const bf16* vrow =
                            vp + static_cast<size_t>(k_pos) * HeadDim + lane * kDPerLane;
#pragma unroll
                        for (int i = 0; i < kDPerLane; ++i) {
                            acc[i] += p * static_cast<float>(vrow[i]);
                        }
                    }
                }
                m = m_new;
            }
        }

        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
        for (int i = 0; i < kDPerLane; ++i) {
            op[lane * kDPerLane + i] = bf16(acc[i] * inv_l);
        }
    }
};

struct SdpaPrefillGenericKernel {
    const bf16* Q;
    const bf16* K;
    const bf16* V;
    bf16* O;
    int num_heads;
    int num_kv_heads;
    int head_dim;
    int seq_len_q;
    int seq_len_kv;
    int kv_stride;
    int causal;
    int start_pos;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int qh = static_cast<int>(it.get_group(0)) * 8 + sg_id;
        if (qh >= seq_len_q * num_heads) return;

        const int q_pos = qh / num_heads;
        const int h = qh % num_heads;
        const int kv_h = h / (num_heads / num_kv_heads);
        const int max_key = causal ? sycl::min(seq_len_kv - 1, start_pos + q_pos) : (seq_len_kv - 1);

        const bf16* qp = Q + (static_cast<size_t>(q_pos) * num_heads + h) * head_dim;
        const bf16* kp = K + static_cast<size_t>(kv_h) * kv_stride * head_dim;
        const bf16* vp = V + static_cast<size_t>(kv_h) * kv_stride * head_dim;
        bf16* op = O + (static_cast<size_t>(q_pos) * num_heads + h) * head_dim;

        float m = -INFINITY;
        for (int t = 0; t <= max_key; ++t) {
            const bf16* kt = kp + static_cast<size_t>(t) * head_dim;
            float part = 0.0f;
            for (int d = lane; d < head_dim; d += 16) {
                part += static_cast<float>(qp[d]) * static_cast<float>(kt[d]);
            }
            const float s = sycl::reduce_over_group(sg, part, sycl::plus<float>{}) * scale;
            m = sycl::fmax(m, s);
        }
        float l = 0.0f;
        for (int t = 0; t <= max_key; ++t) {
            const bf16* kt = kp + static_cast<size_t>(t) * head_dim;
            float part = 0.0f;
            for (int d = lane; d < head_dim; d += 16) {
                part += static_cast<float>(qp[d]) * static_cast<float>(kt[d]);
            }
            const float s = sycl::reduce_over_group(sg, part, sycl::plus<float>{}) * scale;
            l += sycl::exp(s - m);
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d = lane; d < head_dim; d += 16) {
            float acc = 0.0f;
            for (int t = 0; t <= max_key; ++t) {
                const bf16* kt = kp + static_cast<size_t>(t) * head_dim;
                float part = 0.0f;
                for (int k = 0; k < head_dim; ++k) {
                    part += static_cast<float>(qp[k]) * static_cast<float>(kt[k]);
                }
                const float p = sycl::exp(part * scale - m) * inv_l;
                acc += p * static_cast<float>(vp[static_cast<size_t>(t) * head_dim + d]);
            }
            op[d] = bf16(acc);
        }
    }
};

// --- bf16 Prefill / Bidi / Masked FlashAttention with BSHD K/V ---
// Q:    [seq_len_q, num_heads * HeadDim]
// K/V:  [seq_len_kv, num_kv_heads * HeadDim] BSHD
// Out:  [seq_len_q, num_heads * HeadDim]
// Mask: optional F32 [seq_len_q, seq_len_kv] additive bias (nullptr = none)
template <int HeadDim>
struct SdpaPrefillBshdFlashKernel {
    static constexpr int kSG = 16;
    static constexpr int kWG = 128;
    static constexpr int kRowsPerWG = kWG / kSG;
    static constexpr int kPaddedD = ((HeadDim + kSG - 1) / kSG) * kSG;
    static constexpr int kDPerLane = kPaddedD / kSG;
    static constexpr int kTileKV = 16;

    const bf16* Q;
    const bf16* K;
    const bf16* V;
    const float* Mask;
    bf16* O;
    int num_heads;
    int num_kv_heads;
    int seq_len_q;
    int seq_len_kv;
    int causal;
    int start_pos;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int total_qh = seq_len_q * num_heads;
        const int qh = static_cast<int>(it.get_group(0)) * kRowsPerWG + sg_id;
        if (qh >= total_qh) return;

        const int q_pos = qh / num_heads;
        const int h = qh % num_heads;
        const int kv_h = h / (num_heads / num_kv_heads);
        const int kv_dim = num_kv_heads * HeadDim;

        const int max_key = causal ? sycl::min(seq_len_kv - 1, start_pos + q_pos) : (seq_len_kv - 1);
        const bf16* qp = Q + (static_cast<size_t>(q_pos) * num_heads + h) * HeadDim;
        const bf16* kp = K + static_cast<size_t>(kv_h) * HeadDim;
        const bf16* vp = V + static_cast<size_t>(kv_h) * HeadDim;
        const float* mp = Mask ? (Mask + static_cast<size_t>(q_pos) * seq_len_kv) : nullptr;
        bf16* op = O + (static_cast<size_t>(q_pos) * num_heads + h) * HeadDim;

        float q_reg[kDPerLane];
        float acc[kDPerLane];
#pragma unroll
        for (int i = 0; i < kDPerLane; ++i) {
            const int d = lane * kDPerLane + i;
            q_reg[i] = (d < HeadDim) ? static_cast<float>(qp[d]) : 0.0f;
            acc[i] = 0.0f;
        }

        float m = -INFINITY;
        float l = 0.0f;

        for (int kb = 0; kb <= max_key; kb += kTileKV) {
            const int kend = sycl::min(kb + kTileKV, max_key + 1);
            float tile_scores[kTileKV];
            float tile_max = -INFINITY;

            for (int u = 0; u < kTileKV; ++u) {
                const int k_pos = kb + u;
                if (k_pos < kend) {
                    const bf16* krow = kp + static_cast<size_t>(k_pos) * kv_dim;
                    float partial = 0.0f;
#pragma unroll
                    for (int i = 0; i < kDPerLane; ++i) {
                        const int d = lane * kDPerLane + i;
                        if (d < HeadDim) {
                            partial += q_reg[i] * static_cast<float>(krow[d]);
                        }
                    }
                    float dot = sycl::reduce_over_group(sg, partial, sycl::plus<float>{}) * scale;
                    if (mp) {
                        dot += mp[k_pos];
                    }
                    tile_scores[u] = dot;
                    tile_max = sycl::fmax(tile_max, dot);
                } else {
                    tile_scores[u] = -INFINITY;
                }
            }

            if (tile_max > -INFINITY) {
                const float m_new = sycl::fmax(m, tile_max);
                const float rescale_prev = (m > -INFINITY) ? sycl::exp(m - m_new) : 0.0f;
                l *= rescale_prev;
#pragma unroll
                for (int i = 0; i < kDPerLane; ++i) acc[i] *= rescale_prev;

                for (int u = 0; u < kTileKV; ++u) {
                    const int k_pos = kb + u;
                    if (k_pos < kend) {
                        const float p = sycl::exp(tile_scores[u] - m_new);
                        l += p;
                        const bf16* vrow = vp + static_cast<size_t>(k_pos) * kv_dim;
#pragma unroll
                        for (int i = 0; i < kDPerLane; ++i) {
                            const int d = lane * kDPerLane + i;
                            if (d < HeadDim) {
                                acc[i] += p * static_cast<float>(vrow[d]);
                            }
                        }
                    }
                }
                m = m_new;
            }
        }

        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
        for (int i = 0; i < kDPerLane; ++i) {
            const int d = lane * kDPerLane + i;
            if (d < HeadDim) {
                op[d] = bf16(acc[i] * inv_l);
            }
        }
    }
};

struct SdpaPrefillBshdGenericKernel {
    const bf16* Q;
    const bf16* K;
    const bf16* V;
    const float* Mask;
    bf16* O;
    int num_heads;
    int num_kv_heads;
    int head_dim;
    int seq_len_q;
    int seq_len_kv;
    int causal;
    int start_pos;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int qh = static_cast<int>(it.get_group(0)) * 8 + sg_id;
        if (qh >= seq_len_q * num_heads) return;

        const int q_pos = qh / num_heads;
        const int h = qh % num_heads;
        const int kv_h = h / (num_heads / num_kv_heads);
        const int kv_dim = num_kv_heads * head_dim;
        const int max_key = causal ? sycl::min(seq_len_kv - 1, start_pos + q_pos) : (seq_len_kv - 1);

        const bf16* qp = Q + (static_cast<size_t>(q_pos) * num_heads + h) * head_dim;
        const bf16* kp = K + static_cast<size_t>(kv_h) * head_dim;
        const bf16* vp = V + static_cast<size_t>(kv_h) * head_dim;
        const float* mp = Mask ? (Mask + static_cast<size_t>(q_pos) * seq_len_kv) : nullptr;
        bf16* op = O + (static_cast<size_t>(q_pos) * num_heads + h) * head_dim;

        float m = -INFINITY;
        for (int t = 0; t <= max_key; ++t) {
            const bf16* kt = kp + static_cast<size_t>(t) * kv_dim;
            float part = 0.0f;
            for (int d = lane; d < head_dim; d += 16) {
                part += static_cast<float>(qp[d]) * static_cast<float>(kt[d]);
            }
            float s = sycl::reduce_over_group(sg, part, sycl::plus<float>{}) * scale;
            if (mp) s += mp[t];
            m = sycl::fmax(m, s);
        }
        float l = 0.0f;
        for (int t = 0; t <= max_key; ++t) {
            const bf16* kt = kp + static_cast<size_t>(t) * kv_dim;
            float part = 0.0f;
            for (int d = lane; d < head_dim; d += 16) {
                part += static_cast<float>(qp[d]) * static_cast<float>(kt[d]);
            }
            float s = sycl::reduce_over_group(sg, part, sycl::plus<float>{}) * scale;
            if (mp) s += mp[t];
            l += sycl::exp(s - m);
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d = lane; d < head_dim; d += 16) {
            float acc = 0.0f;
            for (int t = 0; t <= max_key; ++t) {
                const bf16* kt = kp + static_cast<size_t>(t) * kv_dim;
                float part = 0.0f;
                for (int k = 0; k < head_dim; ++k) {
                    part += static_cast<float>(qp[k]) * static_cast<float>(kt[k]);
                }
                float s = part * scale;
                if (mp) s += mp[t];
                const float p = sycl::exp(s - m) * inv_l;
                acc += p * static_cast<float>(vp[static_cast<size_t>(t) * kv_dim + d]);
            }
            op[d] = bf16(acc);
        }
    }
};

struct DecodeMeta {
    int B = 1;
    int head_dim = 0;
    int kv_stride = 0;
    float scale = 0.0f;
};

DecodeMeta validate_sdpa_decode(const TensorView& Q, const TensorView& K,
                                const TensorView& V, const TensorView& Out,
                                int num_heads, int num_kv_heads,
                                int seq_len, int max_seq_len, float scale) {
    if (!Q.valid() || !K.valid() || !V.valid() || !Out.valid() ||
        Q.dtype != DType::BF16 || K.dtype != DType::BF16 ||
        V.dtype != DType::BF16 || Out.dtype != DType::BF16) {
        throw AurexException("sdpa_decode_bf16 requires valid BF16 Q, K, V, Out");
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0 || seq_len <= 0) {
        throw AurexException("sdpa_decode_bf16 invalid head/seq configuration");
    }
    DecodeMeta meta;
    if (Q.ndim == 3) {
        meta.B = static_cast<int>(Q.shape[0]);
        meta.head_dim = static_cast<int>(Q.shape[2]);
    } else if (Q.ndim == 2) {
        meta.B = static_cast<int>(Q.shape[0]);
        meta.head_dim = static_cast<int>(Q.shape[1] / num_heads);
    } else {
        throw AurexException("sdpa_decode_bf16 Q must be 2D [B, H*D] or 3D [B, H, D]");
    }
    if (meta.head_dim <= 0) {
        throw AurexException("sdpa_decode_bf16 invalid head_dim");
    }
    if (max_seq_len > 0) {
        meta.kv_stride = max_seq_len;
    } else if (K.ndim == 4) {
        meta.kv_stride = static_cast<int>(K.shape[2]);
    } else if (K.ndim == 3) {
        meta.kv_stride = static_cast<int>(K.shape[1]);
    } else {
        meta.kv_stride = seq_len;
    }
    if (meta.kv_stride < seq_len) {
        throw AurexException("sdpa_decode_bf16 kv_stride < seq_len");
    }
    meta.scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(meta.head_dim)));
    return meta;
}

template <int HeadDim, int Split, bool AlignedSeq>
void launch_decode_order1_eager(Context& ctx, const TensorView& Q,
                                const TensorView& K, const TensorView& V,
                                const TensorView& Out, int bh_total,
                                int num_heads, int num_kv_heads,
                                int seq_len, int kv_stride, float scale) {
    using KT = SdpaDecodeOrder1Kernel<HeadDim, Split, AlignedSeq>;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(bh_total) * KT::kWG),
                          sycl::range<1>(KT::kWG)),
        KT{Q.ptr<bf16>(), K.ptr<bf16>(), V.ptr<bf16>(), Out.ptr<bf16>(),
           num_heads, num_kv_heads, seq_len, kv_stride, scale});
}

template <int HeadDim, int Split, bool AlignedSeq>
std::string append_decode_order1_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& Q, const TensorView& K,
                                    const TensorView& V, const TensorView& Out,
                                    int bh_total, int num_heads, int num_kv_heads,
                                    int seq_len, int kv_stride, float scale) {
    using KT = SdpaDecodeOrder1Kernel<HeadDim, Split, AlignedSeq>;
    const std::string key = "sdpa_decode_o1_d" + std::to_string(HeadDim) + "_s" +
                            std::to_string(Split) + (AlignedSeq ? "_aligned" : "_tail");
    const bf16* qp = Q.ptr<bf16>();
    const bf16* kp = K.ptr<bf16>();
    const bf16* vp = V.ptr<bf16>();
    bf16* op = Out.ptr<bf16>();
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(qp), &qp), "sdpa arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(kp), &kp), "sdpa arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(vp), &vp), "sdpa arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "sdpa arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_heads), &num_heads), "sdpa arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_kv_heads), &num_kv_heads), "sdpa arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(seq_len), &seq_len), "sdpa arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(kv_stride), &kv_stride), "sdpa arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(scale), &scale), "sdpa arg8");
    ze_check(zeKernelSetGroupSize(zk, KT::kWG, 1, 1), "setGroupSize(sdpa_decode)");
    ze_group_count_t d{static_cast<uint32_t>(bh_total), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(sdpa_decode)");
    return key;
}

template <int HeadDim>
std::string append_prefill_flash_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& Q, const TensorView& K,
                                    const TensorView& V, const TensorView& Out,
                                    int num_heads, int num_kv_heads,
                                    int seq_len_q, int seq_len_kv, int kv_stride,
                                    int causal, int start_pos, float scale) {
    using KT = SdpaPrefillFlashKernel<HeadDim>;
    const std::string key = "sdpa_prefill_flash_d" + std::to_string(HeadDim);
    const bf16* qp = Q.ptr<bf16>();
    const bf16* kp = K.ptr<bf16>();
    const bf16* vp = V.ptr<bf16>();
    bf16* op = Out.ptr<bf16>();
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 12).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(qp), &qp), "prefill arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(kp), &kp), "prefill arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(vp), &vp), "prefill arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "prefill arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_heads), &num_heads), "prefill arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_kv_heads), &num_kv_heads), "prefill arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(seq_len_q), &seq_len_q), "prefill arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(seq_len_kv), &seq_len_kv), "prefill arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(kv_stride), &kv_stride), "prefill arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(causal), &causal), "prefill arg9");
    ze_check(zeKernelSetArgumentValue(zk, 10, sizeof(start_pos), &start_pos), "prefill arg10");
    ze_check(zeKernelSetArgumentValue(zk, 11, sizeof(scale), &scale), "prefill arg11");
    const uint32_t wgs = static_cast<uint32_t>(
        (seq_len_q * num_heads + KT::kRowsPerWG - 1) / KT::kRowsPerWG);
    ze_check(zeKernelSetGroupSize(zk, KT::kWG, 1, 1), "setGroupSize(sdpa_prefill)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(sdpa_prefill)");
    return key;
}

} // namespace

void sdpa_decode_bf16(Context& ctx, const TensorView& Q,
                      const TensorView& K_cache, const TensorView& V_cache,
                      const TensorView& Out,
                      int num_heads, int num_kv_heads,
                      int seq_len, int max_seq_len, float scale) {
    const auto meta = validate_sdpa_decode(Q, K_cache, V_cache, Out, num_heads,
                                           num_kv_heads, seq_len, max_seq_len, scale);
    const int bh_total = meta.B * num_heads;

    if (meta.head_dim == 128) {
        if ((seq_len % 128) == 0) {
            launch_decode_order1_eager<128, 16, true>(
                ctx, Q, K_cache, V_cache, Out, bh_total, num_heads, num_kv_heads,
                seq_len, meta.kv_stride, meta.scale);
        } else {
            launch_decode_order1_eager<128, 16, false>(
                ctx, Q, K_cache, V_cache, Out, bh_total, num_heads, num_kv_heads,
                seq_len, meta.kv_stride, meta.scale);
        }
        return;
    }
    if (meta.head_dim == 64) {
        if ((seq_len % 128) == 0) {
            launch_decode_order1_eager<64, 16, true>(
                ctx, Q, K_cache, V_cache, Out, bh_total, num_heads, num_kv_heads,
                seq_len, meta.kv_stride, meta.scale);
        } else {
            launch_decode_order1_eager<64, 16, false>(
                ctx, Q, K_cache, V_cache, Out, bh_total, num_heads, num_kv_heads,
                seq_len, meta.kv_stride, meta.scale);
        }
        return;
    }
    if (meta.head_dim == 256) {
        if ((seq_len % 32) == 0) {
            launch_decode_order1_eager<256, 8, true>(
                ctx, Q, K_cache, V_cache, Out, bh_total, num_heads, num_kv_heads,
                seq_len, meta.kv_stride, meta.scale);
        } else {
            launch_decode_order1_eager<256, 8, false>(
                ctx, Q, K_cache, V_cache, Out, bh_total, num_heads, num_kv_heads,
                seq_len, meta.kv_stride, meta.scale);
        }
        return;
    }

    constexpr int wg = 256;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(bh_total) * wg),
                          sycl::range<1>(wg)),
        SdpaDecodeGenericKernel{Q.ptr<bf16>(), K_cache.ptr<bf16>(), V_cache.ptr<bf16>(),
                                Out.ptr<bf16>(), num_heads, num_kv_heads,
                                meta.head_dim, seq_len, meta.kv_stride, meta.scale});
}

void sdpa_prefill_bf16(Context& ctx, const TensorView& Q,
                       const TensorView& K, const TensorView& V,
                       const TensorView& Out,
                       int num_heads, int num_kv_heads,
                       int seq_len_q, int seq_len_kv,
                       bool causal, int start_pos, int kv_stride, float scale) {
    if (!Q.valid() || !K.valid() || !V.valid() || !Out.valid() ||
        Q.dtype != DType::BF16 || K.dtype != DType::BF16 ||
        V.dtype != DType::BF16 || Out.dtype != DType::BF16) {
        throw AurexException("sdpa_prefill_bf16 requires valid BF16 Q, K, V, Out");
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0 ||
        seq_len_q <= 0 || seq_len_kv <= 0) {
        throw AurexException("sdpa_prefill_bf16 invalid head/seq configuration");
    }
    const int head_dim = static_cast<int>(Q.shape[1] / num_heads);
    const int stride = (kv_stride > 0) ? kv_stride
                                       : ((K.ndim == 3) ? static_cast<int>(K.shape[1]) : seq_len_kv);
    const float sc = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const int causal_i = causal ? 1 : 0;

    auto launch_flash = [&](auto tag) {
        constexpr int D = decltype(tag)::value;
        using KT = SdpaPrefillFlashKernel<D>;
        const int wgs = (seq_len_q * num_heads + KT::kRowsPerWG - 1) / KT::kRowsPerWG;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * KT::kWG),
                              sycl::range<1>(KT::kWG)),
            KT{Q.ptr<bf16>(), K.ptr<bf16>(), V.ptr<bf16>(), Out.ptr<bf16>(),
               num_heads, num_kv_heads, seq_len_q, seq_len_kv, stride,
               causal_i, start_pos, sc});
    };

    if (head_dim == 64) {
        launch_flash(std::integral_constant<int, 64>{});
    } else if (head_dim == 128) {
        launch_flash(std::integral_constant<int, 128>{});
    } else if (head_dim == 256) {
        launch_flash(std::integral_constant<int, 256>{});
    } else {
        const int wgs = (seq_len_q * num_heads + 7) / 8;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128),
                              sycl::range<1>(128)),
            SdpaPrefillGenericKernel{Q.ptr<bf16>(), K.ptr<bf16>(), V.ptr<bf16>(),
                                     Out.ptr<bf16>(), num_heads, num_kv_heads, head_dim,
                                     seq_len_q, seq_len_kv, stride, causal_i, start_pos, sc});
    }
}

void sdpa_prefill_bshd_bf16(Context& ctx, const TensorView& Q,
                            const TensorView& K, const TensorView& V,
                            const TensorView& Out,
                            int num_heads, int num_kv_heads,
                            int seq_len_q, int seq_len_kv,
                            bool causal, int start_pos,
                            float scale,
                            const TensorView* mask) {
    if (!Q.valid() || !K.valid() || !V.valid() || !Out.valid() ||
        Q.dtype != DType::BF16 || K.dtype != DType::BF16 ||
        V.dtype != DType::BF16 || Out.dtype != DType::BF16) {
        throw AurexException("sdpa_prefill_bshd_bf16 requires valid BF16 Q, K, V, Out");
    }
    if (mask && mask->valid() && mask->dtype != DType::F32) {
        throw AurexException("sdpa_prefill_bshd_bf16 requires F32 mask");
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0 ||
        seq_len_q <= 0 || seq_len_kv <= 0) {
        throw AurexException("sdpa_prefill_bshd_bf16 invalid head/seq configuration");
    }
    const int head_dim = static_cast<int>(Q.shape[1] / num_heads);
    const float sc = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const int causal_i = causal ? 1 : 0;
    const float* mask_ptr = (mask && mask->valid()) ? mask->ptr<float>() : nullptr;

    auto launch_flash = [&](auto tag) {
        constexpr int D = decltype(tag)::value;
        using KT = SdpaPrefillBshdFlashKernel<D>;
        const int wgs = (seq_len_q * num_heads + KT::kRowsPerWG - 1) / KT::kRowsPerWG;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * KT::kWG),
                              sycl::range<1>(KT::kWG)),
            KT{Q.ptr<bf16>(), K.ptr<bf16>(), V.ptr<bf16>(), mask_ptr, Out.ptr<bf16>(),
               num_heads, num_kv_heads, seq_len_q, seq_len_kv, causal_i, start_pos, sc});
    };

    if (head_dim == 64) {
        launch_flash(std::integral_constant<int, 64>{});
    } else if (head_dim == 72) {
        launch_flash(std::integral_constant<int, 72>{});
    } else if (head_dim == 128) {
        launch_flash(std::integral_constant<int, 128>{});
    } else if (head_dim == 256) {
        launch_flash(std::integral_constant<int, 256>{});
    } else {
        const int wgs = (seq_len_q * num_heads + 7) / 8;
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128),
                              sycl::range<1>(128)),
            SdpaPrefillBshdGenericKernel{Q.ptr<bf16>(), K.ptr<bf16>(), V.ptr<bf16>(),
                                         mask_ptr, Out.ptr<bf16>(), num_heads, num_kv_heads,
                                         head_dim, seq_len_q, seq_len_kv, causal_i, start_pos, sc});
    }
}

namespace detail {

std::string append_sdpa_decode_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& Q,
                                       const TensorView& K_cache,
                                       const TensorView& V_cache,
                                       const TensorView& Out,
                                       int num_heads, int num_kv_heads,
                                       int seq_len, int max_seq_len, float scale) {
    const auto meta = validate_sdpa_decode(Q, K_cache, V_cache, Out, num_heads,
                                           num_kv_heads, seq_len, max_seq_len, scale);
    const int bh_total = meta.B * num_heads;

    if (meta.head_dim == 128) {
        if ((seq_len % 128) == 0) {
            return append_decode_order1_l0<128, 16, true>(
                ctx, cmd_list, Q, K_cache, V_cache, Out, bh_total, num_heads,
                num_kv_heads, seq_len, meta.kv_stride, meta.scale);
        }
        return append_decode_order1_l0<128, 16, false>(
            ctx, cmd_list, Q, K_cache, V_cache, Out, bh_total, num_heads,
            num_kv_heads, seq_len, meta.kv_stride, meta.scale);
    }
    if (meta.head_dim == 64) {
        if ((seq_len % 128) == 0) {
            return append_decode_order1_l0<64, 16, true>(
                ctx, cmd_list, Q, K_cache, V_cache, Out, bh_total, num_heads,
                num_kv_heads, seq_len, meta.kv_stride, meta.scale);
        }
        return append_decode_order1_l0<64, 16, false>(
            ctx, cmd_list, Q, K_cache, V_cache, Out, bh_total, num_heads,
            num_kv_heads, seq_len, meta.kv_stride, meta.scale);
    }
    if (meta.head_dim == 256) {
        if ((seq_len % 32) == 0) {
            return append_decode_order1_l0<256, 8, true>(
                ctx, cmd_list, Q, K_cache, V_cache, Out, bh_total, num_heads,
                num_kv_heads, seq_len, meta.kv_stride, meta.scale);
        }
        return append_decode_order1_l0<256, 8, false>(
            ctx, cmd_list, Q, K_cache, V_cache, Out, bh_total, num_heads,
            num_kv_heads, seq_len, meta.kv_stride, meta.scale);
    }

    const bf16* qp = Q.ptr<bf16>();
    const bf16* kp = K_cache.ptr<bf16>();
    const bf16* vp = V_cache.ptr<bf16>();
    bf16* op = Out.ptr<bf16>();
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<SdpaDecodeGenericKernel>(ctx, "sdpa_decode_generic", 10)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(qp), &qp), "sdpa_g arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(kp), &kp), "sdpa_g arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(vp), &vp), "sdpa_g arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "sdpa_g arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_heads), &num_heads), "sdpa_g arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_kv_heads), &num_kv_heads), "sdpa_g arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(meta.head_dim), &meta.head_dim), "sdpa_g arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(seq_len), &seq_len), "sdpa_g arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(meta.kv_stride), &meta.kv_stride), "sdpa_g arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(meta.scale), &meta.scale), "sdpa_g arg9");
    ze_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(sdpa_generic)");
    ze_group_count_t d{static_cast<uint32_t>(bh_total), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(sdpa_generic)");
    return "sdpa_decode_generic";
}

namespace {
struct SdpaDecodeGenericCtrlKernel {
    const bf16* Q;
    const bf16* K;
    const bf16* V;
    bf16* O;
    int num_heads;
    int num_kv_heads;
    int head_dim;
    const GraphControl* ctrl;
    int kv_stride;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        SdpaDecodeGenericKernel{
            Q, K, V, O, num_heads, num_kv_heads, head_dim, ctrl->seq_len, kv_stride, scale}(it);
    }
};

template <int HeadDim, int Split>
std::string append_decode_order1_ctrl_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                         const TensorView& Q, const TensorView& K,
                                         const TensorView& V, const TensorView& Out,
                                         const GraphControl* d_ctrl, int bh_total,
                                         int num_heads, int num_kv_heads,
                                         int kv_stride, float scale) {
    using KT = SdpaDecodeOrder1CtrlKernel<HeadDim, Split>;
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(KT::kWG), sycl::range<1>(KT::kWG)),
            KT{nullptr, nullptr, nullptr, nullptr, 0, 0, nullptr, 0, 0.0f});
    }
    const std::string key = "sdpa_decode_order1_ctrl_d" + std::to_string(HeadDim);
    const bf16* qp = Q.ptr<bf16>();
    const bf16* kp = K.ptr<bf16>();
    const bf16* vp = V.ptr<bf16>();
    bf16* op = Out.ptr<bf16>();
    ze_kernel_handle_t zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(qp), &qp), "sdpa_ctrl arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(kp), &kp), "sdpa_ctrl arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(vp), &vp), "sdpa_ctrl arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "sdpa_ctrl arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_heads), &num_heads), "sdpa_ctrl arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_kv_heads), &num_kv_heads), "sdpa_ctrl arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(d_ctrl), &d_ctrl), "sdpa_ctrl arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(kv_stride), &kv_stride), "sdpa_ctrl arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(scale), &scale), "sdpa_ctrl arg8");
    ze_check(zeKernelSetGroupSize(zk, KT::kWG, 1, 1), "setGroupSize(sdpa_ctrl)");
    ze_group_count_t d{static_cast<uint32_t>(bh_total), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(sdpa_ctrl)");
    return key;
}
} // namespace

std::string append_sdpa_decode_bf16_ctrl_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                            const TensorView& Q,
                                            const TensorView& K_cache,
                                            const TensorView& V_cache,
                                            const TensorView& Out,
                                            const GraphControl* d_ctrl,
                                            int num_heads, int num_kv_heads,
                                            int max_seq_len, float scale) {
    const auto meta = validate_sdpa_decode(Q, K_cache, V_cache, Out, num_heads,
                                           num_kv_heads, 1, max_seq_len, scale);
    const int bh_total = meta.B * num_heads;
    if (meta.head_dim == 128) {
        return append_decode_order1_ctrl_l0<128, 16>(
            ctx, cmd_list, Q, K_cache, V_cache, Out, d_ctrl, bh_total,
            num_heads, num_kv_heads, meta.kv_stride, meta.scale);
    }
    if (meta.head_dim == 64) {
        return append_decode_order1_ctrl_l0<64, 16>(
            ctx, cmd_list, Q, K_cache, V_cache, Out, d_ctrl, bh_total,
            num_heads, num_kv_heads, meta.kv_stride, meta.scale);
    }
    if (meta.head_dim == 256) {
        return append_decode_order1_ctrl_l0<256, 8>(
            ctx, cmd_list, Q, K_cache, V_cache, Out, d_ctrl, bh_total,
            num_heads, num_kv_heads, meta.kv_stride, meta.scale);
    }
    if (false) {
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            SdpaDecodeGenericCtrlKernel{nullptr, nullptr, nullptr, nullptr, 0, 0, 0, nullptr, 0, 0.0f});
    }
    const bf16* qp = Q.ptr<bf16>();
    const bf16* kp = K_cache.ptr<bf16>();
    const bf16* vp = V_cache.ptr<bf16>();
    bf16* op = Out.ptr<bf16>();
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<SdpaDecodeGenericCtrlKernel>(ctx, "sdpa_decode_generic_ctrl", 10).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(qp), &qp), "sdpa_gc arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(kp), &kp), "sdpa_gc arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(vp), &vp), "sdpa_gc arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "sdpa_gc arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_heads), &num_heads), "sdpa_gc arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_kv_heads), &num_kv_heads), "sdpa_gc arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(meta.head_dim), &meta.head_dim), "sdpa_gc arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(d_ctrl), &d_ctrl), "sdpa_gc arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(meta.kv_stride), &meta.kv_stride), "sdpa_gc arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(meta.scale), &meta.scale), "sdpa_gc arg9");
    ze_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(sdpa_generic_ctrl)");
    ze_group_count_t d{static_cast<uint32_t>(bh_total), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(sdpa_generic_ctrl)");
    return "sdpa_decode_generic_ctrl";
}

std::string append_sdpa_prefill_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& Q, const TensorView& K,
                                        const TensorView& V, const TensorView& Out,
                                        int num_heads, int num_kv_heads,
                                        int seq_len_q, int seq_len_kv,
                                        bool causal, int start_pos,
                                        int kv_stride, float scale) {
    const int head_dim = static_cast<int>(Q.shape[1] / num_heads);
    const int stride = (kv_stride > 0) ? kv_stride
                                       : ((K.ndim == 3) ? static_cast<int>(K.shape[1]) : seq_len_kv);
    const float sc = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const int causal_i = causal ? 1 : 0;

    if (head_dim == 64) {
        return append_prefill_flash_l0<64>(ctx, cmd_list, Q, K, V, Out, num_heads,
                                           num_kv_heads, seq_len_q, seq_len_kv, stride,
                                           causal_i, start_pos, sc);
    }
    if (head_dim == 128) {
        return append_prefill_flash_l0<128>(ctx, cmd_list, Q, K, V, Out, num_heads,
                                            num_kv_heads, seq_len_q, seq_len_kv, stride,
                                            causal_i, start_pos, sc);
    }
    if (head_dim == 256) {
        return append_prefill_flash_l0<256>(ctx, cmd_list, Q, K, V, Out, num_heads,
                                            num_kv_heads, seq_len_q, seq_len_kv, stride,
                                            causal_i, start_pos, sc);
    }

    const bf16* qp = Q.ptr<bf16>();
    const bf16* kp = K.ptr<bf16>();
    const bf16* vp = V.ptr<bf16>();
    bf16* op = Out.ptr<bf16>();
    ze_kernel_handle_t zk =
        ctx.kernel_registry()
            .get_or_load<SdpaPrefillGenericKernel>(ctx, "sdpa_prefill_generic", 13)
            .ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(qp), &qp), "prefill_g arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(kp), &kp), "prefill_g arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(vp), &vp), "prefill_g arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(op), &op), "prefill_g arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_heads), &num_heads), "prefill_g arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_kv_heads), &num_kv_heads), "prefill_g arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(head_dim), &head_dim), "prefill_g arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(seq_len_q), &seq_len_q), "prefill_g arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(seq_len_kv), &seq_len_kv), "prefill_g arg8");
    ze_check(zeKernelSetArgumentValue(zk, 9, sizeof(stride), &stride), "prefill_g arg9");
    ze_check(zeKernelSetArgumentValue(zk, 10, sizeof(causal_i), &causal_i), "prefill_g arg10");
    ze_check(zeKernelSetArgumentValue(zk, 11, sizeof(start_pos), &start_pos), "prefill_g arg11");
    ze_check(zeKernelSetArgumentValue(zk, 12, sizeof(sc), &sc), "prefill_g arg12");
    const uint32_t wgs = static_cast<uint32_t>((seq_len_q * num_heads + 7) / 8);
    ze_check(zeKernelSetGroupSize(zk, 128, 1, 1), "setGroupSize(sdpa_prefill_g)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(sdpa_prefill_g)");
    return "sdpa_prefill_generic";
}

} // namespace detail
} // namespace aurex
