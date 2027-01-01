#include "aurex/ops_norm_tensor.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <string>

namespace aurex {

// =========================================================================
// 7. Unit-Offset RMSNorm & Fused 3-in-1 Post-Norm + Add + Pre-Norm (BF16)
// =========================================================================

namespace {

struct RmsNormUnitOffsetBf16Kernel {
    const bf16* x;
    const bf16* weight;
    bf16* out;
    int cols;
    float eps;
    uint32_t flags; // bit0: has_w, bit1: unit_offset

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kWG = 128;
        constexpr int kNumSG = kWG / 16;
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(grp);

        const int row = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const bf16* x_row = x + static_cast<size_t>(row) * static_cast<size_t>(cols);
        bf16* o_row = out + static_cast<size_t>(row) * static_cast<size_t>(cols);

        const bool vec_ok = ((cols & 7) == 0) &&
                            ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0) &&
                            ((reinterpret_cast<uintptr_t>(o_row) & 15u) == 0) &&
                            (!weight || ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0));

        float sum_sq = 0.0f;
        if (vec_ok) {
            const int nvec = cols >> 3;
            const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(x_row);
            for (int v = lid; v < nvec; v += kWG) {
                const sycl::vec<float, 8> xf = xv[v].template convert<float>();
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sum_sq = sycl::fma(xf[i], xf[i], sum_sq);
                }
            }
        } else {
            for (int c = lid; c < cols; c += kWG) {
                const float v = static_cast<float>(x_row[c]);
                sum_sq = sycl::fma(v, v, sum_sq);
            }
        }

        const float sg_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>{});
        if (lane == 0) (*smem)[sg_id] = sg_sq;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            const float v = (lane < kNumSG) ? (*smem)[lane] : 0.0f;
            const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>{});
            if (lane == 0) (*smem)[0] = sycl::rsqrt(tot / static_cast<float>(cols) + eps);
        }
        sycl::group_barrier(grp);

        const float inv = (*smem)[0];
        const bool has_w = (flags & 1u) != 0u;
        const bool unit_off = (flags & 2u) != 0u;
        if (vec_ok) {
            const int nvec = cols >> 3;
            const auto* xv = reinterpret_cast<const sycl::vec<bf16, 8>*>(x_row);
            const auto* wv = reinterpret_cast<const sycl::vec<bf16, 8>*>(weight);
            auto* ov = reinterpret_cast<sycl::vec<bf16, 8>*>(o_row);
            for (int v = lid; v < nvec; v += kWG) {
                sycl::vec<float, 8> y = xv[v].template convert<float>() * inv;
                if (has_w) {
                    sycl::vec<float, 8> wf = wv[v].template convert<float>();
                    if (unit_off) wf += 1.0f;
                    y *= wf;
                }
                ov[v] = y.template convert<bf16>();
            }
        } else {
            for (int c = lid; c < cols; c += kWG) {
                float y = static_cast<float>(x_row[c]) * inv;
                if (has_w) {
                    const float w = static_cast<float>(weight[c]);
                    y *= unit_off ? (1.0f + w) : w;
                }
                o_row[c] = bf16(y);
            }
        }
    }
};

struct PostNormAddPreNormBf16Kernel {
    const bf16* proj_out;
    const bf16* post_w;
    bf16* hidden;
    const bf16* next_w;
    bf16* normed_out;
    int cols;
    float post_eps;
    float next_eps;
    uint32_t flags; // bit0: post_has_w, bit1: post_unit, bit2: next_has_w, bit3: next_unit, bit4: write_next

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kWG = 128;
        constexpr int kNumSG = kWG / 16;
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(grp);

        const int row = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(cols);
        const bf16* p_row = proj_out + row_off;
        bf16* h_row = hidden + row_off;
        bf16* n_row = normed_out ? (normed_out + row_off) : nullptr;

        const bool post_has_w = (flags & 1u) != 0u;
        const bool post_unit = (flags & 2u) != 0u;
        const bool next_has_w = (flags & 4u) != 0u;
        const bool next_unit = (flags & 8u) != 0u;
        const bool write_next = (flags & 16u) != 0u && n_row != nullptr;

        const bool vec_ok = ((cols & 7) == 0) &&
                            ((reinterpret_cast<uintptr_t>(p_row) & 15u) == 0) &&
                            ((reinterpret_cast<uintptr_t>(h_row) & 15u) == 0) &&
                            (!post_w || ((reinterpret_cast<uintptr_t>(post_w) & 15u) == 0)) &&
                            (!next_w || ((reinterpret_cast<uintptr_t>(next_w) & 15u) == 0)) &&
                            (!n_row || ((reinterpret_cast<uintptr_t>(n_row) & 15u) == 0));

        // Pass 1: sum(proj_out^2)
        float sum_p = 0.0f;
        if (vec_ok) {
            const int nvec = cols >> 3;
            const auto* pv = reinterpret_cast<const sycl::vec<bf16, 8>*>(p_row);
            for (int v = lid; v < nvec; v += kWG) {
                const sycl::vec<float, 8> pf = pv[v].template convert<float>();
#pragma unroll
                for (int i = 0; i < 8; ++i) sum_p = sycl::fma(pf[i], pf[i], sum_p);
            }
        } else {
            for (int c = lid; c < cols; c += kWG) {
                const float v = static_cast<float>(p_row[c]);
                sum_p = sycl::fma(v, v, sum_p);
            }
        }
        const float sg_p = sycl::reduce_over_group(sg, sum_p, sycl::plus<float>{});
        if (lane == 0) (*smem)[sg_id] = sg_p;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            const float v = (lane < kNumSG) ? (*smem)[lane] : 0.0f;
            const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>{});
            if (lane == 0) (*smem)[0] = sycl::rsqrt(tot / static_cast<float>(cols) + post_eps);
        }
        sycl::group_barrier(grp);
        const float inv_p = (*smem)[0];
        sycl::group_barrier(grp);

        // Pass 2: hidden = bf16(hidden + bf16(post_norm(proj_out))) and accumulate sum(hidden^2)
        float sum_h = 0.0f;
        if (vec_ok) {
            const int nvec = cols >> 3;
            const auto* pv = reinterpret_cast<const sycl::vec<bf16, 8>*>(p_row);
            const auto* pwv = reinterpret_cast<const sycl::vec<bf16, 8>*>(post_w);
            auto* hv = reinterpret_cast<sycl::vec<bf16, 8>*>(h_row);
            for (int v = lid; v < nvec; v += kWG) {
                sycl::vec<float, 8> pn = pv[v].template convert<float>() * inv_p;
                if (post_has_w) {
                    sycl::vec<float, 8> wf = pwv[v].template convert<float>();
                    if (post_unit) wf += 1.0f;
                    pn *= wf;
                }
                const sycl::vec<bf16, 8> pn_b = pn.template convert<bf16>();
                const sycl::vec<float, 8> hf = hv[v].template convert<float>() + pn_b.template convert<float>();
                const sycl::vec<bf16, 8> h_b = hf.template convert<bf16>();
                hv[v] = h_b;
                if (write_next) {
                    const sycl::vec<float, 8> h_r = h_b.template convert<float>();
#pragma unroll
                    for (int i = 0; i < 8; ++i) sum_h = sycl::fma(h_r[i], h_r[i], sum_h);
                }
            }
        } else {
            for (int c = lid; c < cols; c += kWG) {
                float pn = static_cast<float>(p_row[c]) * inv_p;
                if (post_has_w) {
                    const float w = static_cast<float>(post_w[c]);
                    pn *= post_unit ? (1.0f + w) : w;
                }
                const bf16 h_b = bf16(static_cast<float>(h_row[c]) + static_cast<float>(bf16(pn)));
                h_row[c] = h_b;
                if (write_next) {
                    const float hr = static_cast<float>(h_b);
                    sum_h = sycl::fma(hr, hr, sum_h);
                }
            }
        }

        if (!write_next) return;

        // Pass 3: reduce sum_h and write normed_out = rms_norm(hidden, next_w, next_eps, next_unit)
        const float sg_h = sycl::reduce_over_group(sg, sum_h, sycl::plus<float>{});
        if (lane == 0) (*smem)[sg_id] = sg_h;
        sycl::group_barrier(grp);
        if (sg_id == 0) {
            const float v = (lane < kNumSG) ? (*smem)[lane] : 0.0f;
            const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>{});
            if (lane == 0) (*smem)[0] = sycl::rsqrt(tot / static_cast<float>(cols) + next_eps);
        }
        sycl::group_barrier(grp);
        const float inv_h = (*smem)[0];

        if (vec_ok) {
            const int nvec = cols >> 3;
            const auto* hv = reinterpret_cast<const sycl::vec<bf16, 8>*>(h_row);
            const auto* nwv = reinterpret_cast<const sycl::vec<bf16, 8>*>(next_w);
            auto* nv = reinterpret_cast<sycl::vec<bf16, 8>*>(n_row);
            for (int v = lid; v < nvec; v += kWG) {
                sycl::vec<float, 8> y = hv[v].template convert<float>() * inv_h;
                if (next_has_w) {
                    sycl::vec<float, 8> wf = nwv[v].template convert<float>();
                    if (next_unit) wf += 1.0f;
                    y *= wf;
                }
                nv[v] = y.template convert<bf16>();
            }
        } else {
            for (int c = lid; c < cols; c += kWG) {
                float y = static_cast<float>(h_row[c]) * inv_h;
                if (next_has_w) {
                    const float w = static_cast<float>(next_w[c]);
                    y *= next_unit ? (1.0f + w) : w;
                }
                n_row[c] = bf16(y);
            }
        }
    }
};

inline void validate_rms_unit(const TensorView& x, const TensorView* weight,
                              const TensorView& out, const char* op_name,
                              int& rows, int& cols, uint32_t& flags) {
    if (!x.valid() || !out.valid() || x.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        x.ndim != 2 || out.ndim != 2 || x.shape[0] != out.shape[0] || x.shape[1] != out.shape[1]) {
        throw AurexException(std::string(op_name) + ": x and out must be matching 2D BF16 tensors");
    }
    rows = static_cast<int>(x.shape[0]);
    cols = static_cast<int>(x.shape[1]);
    if (rows <= 0 || cols <= 0) {
        throw AurexException(std::string(op_name) + ": invalid shape");
    }
    flags = 0u;
    if (weight && weight->valid()) {
        if (weight->dtype != DType::BF16 || weight->numel() != cols) {
            throw AurexException(std::string(op_name) + ": weight must be BF16 [cols]");
        }
        flags |= 1u;
    }
}

} // namespace

void rms_norm_unit_offset_bf16(Context& ctx, const TensorView& x,
                               const TensorView* weight, const TensorView& out,
                               float eps, bool unit_offset) {
    int rows = 0, cols = 0;
    uint32_t flags = 0;
    validate_rms_unit(x, weight, out, "rms_norm_unit_offset_bf16", rows, cols, flags);
    if (unit_offset) flags |= 2u;
    const bf16* xp = x.ptr<bf16>();
    const bf16* wp = (flags & 1u) ? weight->ptr<bf16>() : nullptr;
    bf16* op = out.ptr<bf16>();
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(rows) * 128u, 128u),
        RmsNormUnitOffsetBf16Kernel{xp, wp, op, cols, eps, flags});
}

void post_norm_add_pre_norm_unit_offset_bf16(
    Context& ctx,
    const TensorView& proj_out,
    const TensorView* post_w,
    const TensorView& hidden_inout,
    const TensorView* next_w,
    const TensorView* normed_out,
    float post_eps,
    float next_eps,
    bool post_unit_offset,
    bool next_unit_offset) {
    int rows = 0, cols = 0;
    uint32_t p_flags = 0;
    validate_rms_unit(proj_out, post_w, hidden_inout,
                      "post_norm_add_pre_norm_unit_offset_bf16", rows, cols, p_flags);
    uint32_t flags = p_flags | (post_unit_offset ? 2u : 0u);
    const bf16* nw = nullptr;
    bf16* no = nullptr;
    if (normed_out && normed_out->valid()) {
        if (normed_out->dtype != DType::BF16 || normed_out->ndim != 2 ||
            normed_out->shape[0] != rows || normed_out->shape[1] != cols) {
            throw AurexException("post_norm_add_pre_norm_unit_offset_bf16: normed_out shape/dtype mismatch");
        }
        no = normed_out->ptr<bf16>();
        flags |= 16u;
        if (next_w && next_w->valid()) {
            if (next_w->dtype != DType::BF16 || next_w->numel() != cols) {
                throw AurexException("post_norm_add_pre_norm_unit_offset_bf16: next_w shape/dtype mismatch");
            }
            nw = next_w->ptr<bf16>();
            flags |= 4u;
        }
        if (next_unit_offset) flags |= 8u;
    }
    const bf16* pp = proj_out.ptr<bf16>();
    const bf16* pw = (flags & 1u) ? post_w->ptr<bf16>() : nullptr;
    bf16* hp = hidden_inout.ptr<bf16>();
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(rows) * 128u, 128u),
        PostNormAddPreNormBf16Kernel{pp, pw, hp, nw, no, cols, post_eps, next_eps, flags});
}

namespace l0 {

std::string append_rms_norm_unit_offset_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& x, const TensorView* weight, const TensorView& out,
    float eps, bool unit_offset) {
    int rows = 0, cols = 0;
    uint32_t flags = 0;
    validate_rms_unit(x, weight, out, "append_rms_norm_unit_offset_bf16_l0", rows, cols, flags);
    if (unit_offset) flags |= 2u;
    const bf16* xp = x.ptr<bf16>();
    const bf16* wp = (flags & 1u) ? weight->ptr<bf16>() : nullptr;
    bf16* op = out.ptr<bf16>();
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<RmsNormUnitOffsetBf16Kernel>(ctx, "rms_norm_unit_bf16", 6).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "rms_u arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(wp), &wp), "rms_u arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "rms_u arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(cols), &cols), "rms_u arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(eps), &eps), "rms_u arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(flags), &flags), "rms_u arg5");
    ze_check(zeKernelSetGroupSize(zk, 128u, 1, 1), "setGroupSize(rms_u)");
    ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(rms_u)");
    return "rms_norm_unit_bf16";
}

std::string append_post_norm_add_pre_norm_unit_offset_bf16_l0(
    Context& ctx, ze_command_list_handle_t cmd_list,
    const TensorView& proj_out, const TensorView* post_w,
    const TensorView& hidden_inout,
    const TensorView* next_w, const TensorView* normed_out,
    float post_eps, float next_eps,
    bool post_unit_offset, bool next_unit_offset) {
    int rows = 0, cols = 0;
    uint32_t p_flags = 0;
    validate_rms_unit(proj_out, post_w, hidden_inout,
                      "append_post_norm_add_pre_norm_unit_offset_bf16_l0", rows, cols, p_flags);
    uint32_t flags = p_flags | (post_unit_offset ? 2u : 0u);
    const bf16* nw = nullptr;
    bf16* no = nullptr;
    if (normed_out && normed_out->valid()) {
        if (normed_out->dtype != DType::BF16 || normed_out->ndim != 2 ||
            normed_out->shape[0] != rows || normed_out->shape[1] != cols) {
            throw AurexException("append_post_norm_add_pre_norm_unit_offset_bf16_l0: normed_out mismatch");
        }
        no = normed_out->ptr<bf16>();
        flags |= 16u;
        if (next_w && next_w->valid()) {
            if (next_w->dtype != DType::BF16 || next_w->numel() != cols) {
                throw AurexException("append_post_norm_add_pre_norm_unit_offset_bf16_l0: next_w mismatch");
            }
            nw = next_w->ptr<bf16>();
            flags |= 4u;
        }
        if (next_unit_offset) flags |= 8u;
    }
    const bf16* pp = proj_out.ptr<bf16>();
    const bf16* pw = (flags & 1u) ? post_w->ptr<bf16>() : nullptr;
    bf16* hp = hidden_inout.ptr<bf16>();
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<PostNormAddPreNormBf16Kernel>(
            ctx, "post_add_pre_rms_bf16", 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(pp), &pp), "p3n arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(pw), &pw), "p3n arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(hp), &hp), "p3n arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(nw), &nw), "p3n arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(no), &no), "p3n arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(cols), &cols), "p3n arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(post_eps), &post_eps), "p3n arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(next_eps), &next_eps), "p3n arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(flags), &flags), "p3n arg8");
    ze_check(zeKernelSetGroupSize(zk, 128u, 1, 1), "setGroupSize(p3n)");
    ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr), "append(p3n)");
    return "post_add_pre_rms_bf16";
}

} // namespace l0

} // namespace aurex
