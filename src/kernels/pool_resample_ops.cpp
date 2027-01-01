#include "aurex/ops_conv_pool.hpp"
#include "internal/kernel_registry_core.hpp"
#include "internal/l0_dispatch.hpp"
#include "internal/esimd_lsc_io.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

namespace {

using aurex::internal::launch_l0_1d;
using aurex::internal::esimd_load_f32;
using aurex::internal::esimd_load_scalar_f32;
using aurex::internal::esimd_store_from_f32;

// =========================================================================
// Pooling 2D Kernels (2x2s2p0 Fast + ESIMD Separable 5x5s1p2 Max + General)
// =========================================================================

template <typename T>
struct Pool2dMax5x5S1P2SyclKernel {
    const T* input;
    T* output;
    int NC;
    int H;
    int W;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        // WG=128 (8 rows x 16 cols), each thread computes 2 pixels along W -> tile 8x32.
        // SLM tile: (8+4) x (32+4) = 12 x 36 floats (stride 40 -> 1,920 B SLM), works for ANY W!
        auto grp = it.get_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[12 * 40]>(grp);
        float* tile = *smem;

        const int lid = static_cast<int>(it.get_local_id(0));
        const int ly = lid >> 4;
        const int lx = lid & 15;

        const int tiles_w = (W + 31) / 32;
        const int tiles_h = (H + 7) / 8;
        const int tiles_hw = tiles_h * tiles_w;
        const int gid = static_cast<int>(it.get_group(0));
        const int nc = gid / tiles_hw;
        const int rem = gid - nc * tiles_hw;
        const int ty = rem / tiles_w;
        const int tx = rem - ty * tiles_w;
        if (nc >= NC) return;

        const int oh_base = ty * 8;
        const int ow_base = tx * 32;
        const int ih_base = oh_base - 2;
        const int iw_base = ow_base - 2;
        const T* in_nc = input + static_cast<size_t>(nc) * H * W;
        const float kNegInf = -std::numeric_limits<float>::infinity();

        for (int idx = lid; idx < 12 * 36; idx += 128) {
            const int sy = idx / 36;
            const int sx = idx - sy * 36;
            const int ih = ih_base + sy;
            const int iw = iw_base + sx;
            float val = kNegInf;
            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                val = static_cast<float>(in_nc[static_cast<size_t>(ih) * W + iw]);
            }
            tile[sy * 40 + sx] = val;
        }
        sycl::group_barrier(grp);

        const int oh = oh_base + ly;
        if (oh >= H) return;
        T* out_row = output + (static_cast<size_t>(nc) * H + oh) * W;

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int sx = lx + p * 16;
            const int ow = ow_base + sx;
            if (ow < W) {
                float acc = kNegInf;
#pragma unroll
                for (int dy = 0; dy < 5; ++dy) {
                    const float* r = tile + (ly + dy) * 40 + sx;
                    float m = sycl::fmax(sycl::fmax(r[0], r[1]), sycl::fmax(r[2], r[3]));
                    m = sycl::fmax(m, r[4]);
                    acc = sycl::fmax(acc, m);
                }
                out_row[ow] = static_cast<T>(acc);
            }
        }
    }
};

template <typename T>
struct Pool2dMax5x5S1P2EsimdKernel {
    const T* input;
    T* output;
    int NC;
    int H;
    int W;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        // Zero SLM, zero barrier! Separable 5-tap horizontal max + 5-row vertical sliding window.
        // Handles arbitrary W >= 16 (tail strip covers W % 16 != 0 safely; 16-row x 16-col per thread).
        const int g_idx = static_cast<int>(it.get_global_linear_id());
        const int strips_w = (W + 15) >> 4;
        const int tiles_h = (H + 15) >> 4;
        const int tiles_hw = tiles_h * strips_w;
        const int total = NC * tiles_hw;
        if (g_idx >= total) return;

        const int nc = g_idx / tiles_hw;
        const int rem = g_idx - nc * tiles_hw;
        const int ty = rem / strips_w;
        const int tx = rem - ty * strips_w;

        const int oh0 = ty * 16;
        const int oh_end = (oh0 + 16 < H) ? (oh0 + 16) : H;
        const int ow0 = tx * 16;
        const bool full_w = (ow0 + 16 <= W);
        const int vw = full_w ? 16 : (W - ow0);
        const float kNegInf = -std::numeric_limits<float>::infinity();

        const T* in_nc = input + static_cast<size_t>(nc) * H * W;
        T* out_nc = output + static_cast<size_t>(nc) * H * W;

        auto load_hmax = [&](int ih) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 16> {
            if (ih < 0 || ih >= H) return esimd_simd<float, 16>(kNegInf);
            const T* row = in_nc + static_cast<size_t>(ih) * W;
            esimd_simd<float, 20> pad(kNegInf);
            if (full_w && (std::is_same_v<T, float> || ((((static_cast<size_t>(nc) * H + ih) * W + ow0) & 1) == 0))) {
                pad.template select<16, 1>(2) = esimd_load_f32<T, 16>(row + ow0);
                if (ow0 >= 2) pad[0] = esimd_load_scalar_f32(row + ow0 - 2);
                if (ow0 >= 1) pad[1] = esimd_load_scalar_f32(row + ow0 - 1);
                if (ow0 + 16 < W) pad[18] = esimd_load_scalar_f32(row + ow0 + 16);
                if (ow0 + 17 < W) pad[19] = esimd_load_scalar_f32(row + ow0 + 17);
            } else {
                for (int i = 0; i < 20; ++i) {
                    const int iw = ow0 - 2 + i;
                    if (iw >= 0 && iw < W) pad[i] = esimd_load_scalar_f32(row + iw);
                }
            }
            esimd_simd<float, 16> m = esimd::max<float>(
                pad.template select<16, 1>(0).read(), pad.template select<16, 1>(1).read());
            m = esimd::max<float>(m, pad.template select<16, 1>(2).read());
            m = esimd::max<float>(m, pad.template select<16, 1>(3).read());
            m = esimd::max<float>(m, pad.template select<16, 1>(4).read());
            return m;
        };

        esimd_simd<float, 16> r0 = load_hmax(oh0 - 2);
        esimd_simd<float, 16> r1 = load_hmax(oh0 - 1);
        esimd_simd<float, 16> r2 = load_hmax(oh0 + 0);
        esimd_simd<float, 16> r3 = load_hmax(oh0 + 1);

        for (int oh = oh0; oh < oh_end; ++oh) {
            esimd_simd<float, 16> r4 = load_hmax(oh + 2);
            esimd_simd<float, 16> m = esimd::max<float>(esimd::max<float>(r0, r1), esimd::max<float>(r2, r3));
            m = esimd::max<float>(m, r4);
            T* out_row = out_nc + static_cast<size_t>(oh) * W + ow0;
            if (full_w && (std::is_same_v<T, float> || ((((static_cast<size_t>(nc) * H + oh) * W + ow0) & 1) == 0))) {
                esimd_store_from_f32<T, 16>(out_row, m);
            } else {
                for (int i = 0; i < vw; ++i) out_row[i] = static_cast<T>(m[i]);
            }
            r0 = r1; r1 = r2; r2 = r3; r3 = r4;
        }
    }
};

template <typename T>
struct Pool2d2x2S2Kernel {
    const T* input;
    T* output;
    int NC;
    int H;
    int W;
    int OH;
    int OW;
    int kind; // 0=Max, 1/2=Avg (identical when pad==0)

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        const int total = NC * OH * OW;
        if (idx >= total) return;

        const int ow = idx % OW;
        const int t0 = idx / OW;
        const int oh = t0 % OH;
        const int nc = t0 / OH;

        const T* r0 = input + (static_cast<size_t>(nc) * H + oh * 2) * W + ow * 2;
        const T* r1 = r0 + W;
        const float v00 = static_cast<float>(r0[0]);
        const float v01 = static_cast<float>(r0[1]);
        const float v10 = static_cast<float>(r1[0]);
        const float v11 = static_cast<float>(r1[1]);

        float res;
        if (kind == 0) {
            res = sycl::fmax(sycl::fmax(v00, v01), sycl::fmax(v10, v11));
        } else {
            res = 0.25f * ((v00 + v01) + (v10 + v11));
        }
        output[idx] = static_cast<T>(res);
    }
};

template <typename T>
struct Pool2dGenKernel {
    const T* input;
    T* output;
    int NC;
    int H;
    int W;
    int OH;
    int OW;
    int kh;
    int kw;
    int stride_h;
    int stride_w;
    int pad_h;
    int pad_w;
    int kind; // 0=Max, 1=AvgIncludePad, 2=AvgExcludePad

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        const int total = NC * OH * OW;
        if (idx >= total) return;

        const int ow = idx % OW;
        const int t0 = idx / OW;
        const int oh = t0 % OH;
        const int nc = t0 / OH;

        const int ih0 = oh * stride_h - pad_h;
        const int iw0 = ow * stride_w - pad_w;
        const int ih_start = ih0 > 0 ? ih0 : 0;
        const int iw_start = iw0 > 0 ? iw0 : 0;
        const int ih_end = (ih0 + kh < H) ? (ih0 + kh) : H;
        const int iw_end = (iw0 + kw < W) ? (iw0 + kw) : W;

        const T* in_nc = input + static_cast<size_t>(nc) * H * W;

        if (kind == 0) {
            float acc = -std::numeric_limits<float>::infinity();
            for (int ih = ih_start; ih < ih_end; ++ih) {
                const T* row = in_nc + static_cast<size_t>(ih) * W;
                for (int iw = iw_start; iw < iw_end; ++iw) {
                    const float v = static_cast<float>(row[iw]);
                    if (v > acc) acc = v;
                }
            }
            output[idx] = static_cast<T>(acc);
        } else {
            float sum = 0.0f;
            for (int ih = ih_start; ih < ih_end; ++ih) {
                const T* row = in_nc + static_cast<size_t>(ih) * W;
                for (int iw = iw_start; iw < iw_end; ++iw) {
                    sum += static_cast<float>(row[iw]);
                }
            }
            const int denom = (kind == 1)
                                  ? (kh * kw)
                                  : ((ih_end > ih_start && iw_end > iw_start)
                                         ? ((ih_end - ih_start) * (iw_end - iw_start))
                                         : 1);
            output[idx] = static_cast<T>(sum / static_cast<float>(denom));
        }
    }
};

// =========================================================================
// Resample / Interpolate 2D Kernels (2x Nearest + ESIMD 2x Bilinear + General)
// =========================================================================

template <typename T>
struct Resample2dBilinear2xEsimdKernel {
    const T* input;
    T* output;
    int NC;
    int H;
    int W;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        // Zero SLM, zero barrier! Exact 2x bilinear (align_corners=false, W%16==0, H>=2, W>=2).
        // Each thread reads 16 input pixels (with up/down & left/right neighbors) and writes 2x32 outputs!
        const int g_idx = static_cast<int>(it.get_global_linear_id());
        const int strips_w = W >> 4;
        const int tiles_h = (H + 7) >> 3;
        const int tiles_hw = tiles_h * strips_w;
        const int total = NC * tiles_hw;
        if (g_idx >= total) return;

        const int nc = g_idx / tiles_hw;
        const int rem = g_idx - nc * tiles_hw;
        const int ty = rem / strips_w;
        const int tx = rem - ty * strips_w;

        const int ih0 = ty * 8;
        const int ih_end = (ih0 + 8 < H) ? (ih0 + 8) : H;
        const int iw0 = tx * 16;
        const int OH = H * 2;
        const int OW = W * 2;

        const T* in_nc = input + static_cast<size_t>(nc) * H * W;
        T* out_nc = output + static_cast<size_t>(nc) * OH * OW;
        const bool has_left = (iw0 > 0);
        const bool has_right = (iw0 + 16 < W);

        auto load_h_pair = [&](int ih, esimd_simd<float, 16>& even_x,
                               esimd_simd<float, 16>& odd_x) SYCL_ESIMD_FUNCTION {
            const int ih_c = ih < 0 ? 0 : (ih >= H ? H - 1 : ih);
            const T* rp = in_nc + static_cast<size_t>(ih_c) * W + iw0;
            esimd_simd<float, 16> cur = esimd_load_f32<T, 16>(rp);
            esimd_simd<float, 16> left_v, right_v;
            left_v.template select<15, 1>(1) = cur.template select<15, 1>(0);
            left_v[0] = has_left ? esimd_load_scalar_f32(rp - 1) : static_cast<float>(cur[0]);
            right_v.template select<15, 1>(0) = cur.template select<15, 1>(1);
            right_v[15] = has_right ? esimd_load_scalar_f32(rp + 16) : static_cast<float>(cur[15]);
            even_x = 0.25f * left_v + 0.75f * cur;
            odd_x  = 0.75f * cur + 0.25f * right_v;
        };

        esimd_simd<float, 16> e_up, o_up, e_cur, o_cur, e_dn, o_dn;
        load_h_pair(ih0 - 1, e_up, o_up);
        load_h_pair(ih0,     e_cur, o_cur);

        for (int ih = ih0; ih < ih_end; ++ih) {
            load_h_pair(ih + 1, e_dn, o_dn);
            esimd_simd<float, 32> row_top, row_bot;
            row_top.template select<16, 2>(0) = 0.25f * e_up + 0.75f * e_cur;
            row_top.template select<16, 2>(1) = 0.25f * o_up + 0.75f * o_cur;
            row_bot.template select<16, 2>(0) = 0.75f * e_cur + 0.25f * e_dn;
            row_bot.template select<16, 2>(1) = 0.75f * o_cur + 0.25f * o_dn;

            T* out_r0 = out_nc + static_cast<size_t>(ih * 2) * OW + iw0 * 2;
            esimd_store_from_f32<T, 32>(out_r0, row_top);
            esimd_store_from_f32<T, 32>(out_r0 + OW, row_bot);

            e_up = e_cur; o_up = o_cur;
            e_cur = e_dn; o_cur = o_dn;
        }
    }
};

template <typename T>
struct Resample2dNearest2xKernel {
    const T* input;
    T* output;
    int NC;
    int H;
    int W;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        const int total = NC * H * W;
        if (idx >= total) return;

        const int iw = idx % W;
        const int t0 = idx / W;
        const int ih = t0 % H;
        const int nc = t0 / H;

        const T v = input[idx];
        const int OW = W * 2;
        const int OH = H * 2;
        T* row0 = output + (static_cast<size_t>(nc) * OH + ih * 2) * OW + iw * 2;
        T* row1 = row0 + OW;
        sycl::vec<T, 2> pair(v, v);
        *reinterpret_cast<sycl::vec<T, 2>*>(row0) = pair;
        *reinterpret_cast<sycl::vec<T, 2>*>(row1) = pair;
    }
};

template <typename T>
struct Resample2dNearestKernel {
    const T* input;
    T* output;
    int NC;
    int H;
    int W;
    int OH;
    int OW;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        const int total = NC * OH * OW;
        if (idx >= total) return;

        const int ow = idx % OW;
        const int t0 = idx / OW;
        const int oh = t0 % OH;
        const int nc = t0 / OH;

        int ih = static_cast<int>(sycl::floor((static_cast<float>(oh) + 0.5f) *
                                              static_cast<float>(H) / static_cast<float>(OH)));
        int iw = static_cast<int>(sycl::floor((static_cast<float>(ow) + 0.5f) *
                                              static_cast<float>(W) / static_cast<float>(OW)));
        ih = ih < 0 ? 0 : (ih >= H ? H - 1 : ih);
        iw = iw < 0 ? 0 : (iw >= W ? W - 1 : iw);

        output[idx] = input[(static_cast<size_t>(nc) * H + ih) * W + iw];
    }
};

template <typename T>
struct Resample2dBilinearKernel {
    const T* input;
    T* output;
    int NC;
    int H;
    int W;
    int OH;
    int OW;
    int align_corners;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        const int total = NC * OH * OW;
        if (idx >= total) return;

        const int ow = idx % OW;
        const int t0 = idx / OW;
        const int oh = t0 % OH;
        const int nc = t0 / OH;

        float fy, fx;
        if (align_corners != 0) {
            fy = (OH > 1) ? (static_cast<float>(oh) * static_cast<float>(H - 1) / static_cast<float>(OH - 1)) : 0.0f;
            fx = (OW > 1) ? (static_cast<float>(ow) * static_cast<float>(W - 1) / static_cast<float>(OW - 1)) : 0.0f;
        } else {
            fy = (static_cast<float>(oh) + 0.5f) * static_cast<float>(H) / static_cast<float>(OH) - 0.5f;
            fx = (static_cast<float>(ow) + 0.5f) * static_cast<float>(W) / static_cast<float>(OW) - 0.5f;
        }
        const float max_y = static_cast<float>(H - 1);
        const float max_x = static_cast<float>(W - 1);
        fy = fy < 0.0f ? 0.0f : (fy > max_y ? max_y : fy);
        fx = fx < 0.0f ? 0.0f : (fx > max_x ? max_x : fx);

        const int y0 = static_cast<int>(sycl::floor(fy));
        const int x0 = static_cast<int>(sycl::floor(fx));
        const int y1 = (y0 + 1 < H) ? (y0 + 1) : (H - 1);
        const int x1 = (x0 + 1 < W) ? (x0 + 1) : (W - 1);
        const float wy = fy - static_cast<float>(y0);
        const float wx = fx - static_cast<float>(x0);

        const T* in_nc = input + static_cast<size_t>(nc) * H * W;
        const T* r0 = in_nc + static_cast<size_t>(y0) * W;
        const T* r1 = in_nc + static_cast<size_t>(y1) * W;

        const float v00 = static_cast<float>(r0[x0]);
        const float v01 = static_cast<float>(r0[x1]);
        const float v10 = static_cast<float>(r1[x0]);
        const float v11 = static_cast<float>(r1[x1]);

        const float top = sycl::fma(wx, v01 - v00, v00);
        const float bot = sycl::fma(wx, v11 - v10, v10);
        const float val = sycl::fma(wy, bot - top, top);
        output[idx] = static_cast<T>(val);
    }
};

void validate_pool2d(const TensorView& input, const TensorView& output,
                     int kh, int kw, int sh, int sw, int ph, int pw, DType dt) {
    if (!input.valid() || !output.valid() || input.ndim != 4 || output.ndim != 4 ||
        input.dtype != dt || output.dtype != dt) {
        throw AurexException("pool2d: invalid 4D tensor arguments");
    }
    if (kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 || ph < 0 || pw < 0) {
        throw AurexException("pool2d: invalid parameters");
    }
    const int exp_oh = pool_out_dim(static_cast<int>(input.shape[2]), kh, sh, ph);
    const int exp_ow = pool_out_dim(static_cast<int>(input.shape[3]), kw, sw, pw);
    if (output.shape[0] != input.shape[0] || output.shape[1] != input.shape[1] ||
        output.shape[2] != exp_oh || output.shape[3] != exp_ow) {
        throw AurexException("pool2d: output shape mismatch");
    }
}

void validate_resample2d(const TensorView& input, const TensorView& output, DType dt) {
    if (!input.valid() || !output.valid() || input.ndim != 4 || output.ndim != 4 ||
        input.dtype != dt || output.dtype != dt) {
        throw AurexException("resample2d: invalid 4D tensor arguments");
    }
    if (output.shape[0] != input.shape[0] || output.shape[1] != input.shape[1] ||
        output.shape[2] <= 0 || output.shape[3] <= 0) {
        throw AurexException("resample2d: output shape mismatch");
    }
}

// Tile selector for ESIMD Implicit-GEMM Conv2D: ensures >= 64 WGs on Arc A770 (32 Xe-cores)
template <typename T>
std::string dispatch_pool2d_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const T* in_p, T* out_p, int NC, int H, int W, int OH, int OW,
                                 PoolKind kind, int kh, int kw, int sh, int sw, int ph, int pw) {
    const int k_int = static_cast<int>(kind);
    const char* dt_sfx = std::is_same_v<T, bf16> ? "bf16" : (std::is_same_v<T, f16> ? "f16" : "f32");
    const uint32_t total = static_cast<uint32_t>(NC * OH * OW);
    const uint32_t wgs = (total + 127u) / 128u;

    if (kind == PoolKind::Max && kh == 5 && kw == 5 && sh == 1 && sw == 1 &&
        ph == 2 && pw == 2 && H == OH && W == OW) {
        const uint32_t tiles_w = static_cast<uint32_t>((W + 31) / 32);
        const uint32_t tiles_h = static_cast<uint32_t>((H + 7) / 8);
        const uint32_t wgs5 = static_cast<uint32_t>(NC) * tiles_h * tiles_w;
        const std::string key = std::string("pool2d_max5x5s1p2_slm_") + dt_sfx;
        if (cmd_list) {
            return launch_l0_1d<Pool2dMax5x5S1P2SyclKernel<T>>(
                ctx, cmd_list, key, 128, wgs5, in_p, out_p, NC, H, W);
        }
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs5) * 128), sycl::range<1>(128)),
            Pool2dMax5x5S1P2SyclKernel<T>{in_p, out_p, NC, H, W});
        return key;
    }

    if (kh == 2 && kw == 2 && sh == 2 && sw == 2 && ph == 0 && pw == 0) {
        const std::string key = std::string("pool2d_2x2s2_") + dt_sfx;
        if (cmd_list) {
            return launch_l0_1d<Pool2d2x2S2Kernel<T>>(
                ctx, cmd_list, key, 128, wgs, in_p, out_p, NC, H, W, OH, OW, k_int);
        }
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
            Pool2d2x2S2Kernel<T>{in_p, out_p, NC, H, W, OH, OW, k_int});
        return key;
    }

    const std::string key = std::string("pool2d_gen_") + dt_sfx;
    if (cmd_list) {
        return launch_l0_1d<Pool2dGenKernel<T>>(
            ctx, cmd_list, key, 128, wgs,
            in_p, out_p, NC, H, W, OH, OW, kh, kw, sh, sw, ph, pw, k_int);
    }
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
        Pool2dGenKernel<T>{in_p, out_p, NC, H, W, OH, OW, kh, kw, sh, sw, ph, pw, k_int});
    return key;
}

template <typename T>
std::string dispatch_resample2d_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const T* in_p, T* out_p, int NC, int H, int W, int OH, int OW,
                                     ResampleMode mode, bool align_corners) {
    const char* dt_sfx = std::is_same_v<T, bf16> ? "bf16"
                       : (std::is_same_v<T, f16> ? "f16" : "f32");
    if (mode == ResampleMode::Nearest) {
        if (OH == 2 * H && OW == 2 * W) {
            const uint32_t total = static_cast<uint32_t>(NC * H * W);
            const uint32_t wgs = (total + 127u) / 128u;
            const std::string key = std::string("resample2d_near2x_") + dt_sfx;
            if (cmd_list) {
                return launch_l0_1d<Resample2dNearest2xKernel<T>>(
                    ctx, cmd_list, key, 128, wgs, in_p, out_p, NC, H, W);
            }
            ctx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
                Resample2dNearest2xKernel<T>{in_p, out_p, NC, H, W});
            return key;
        }
        const uint32_t total = static_cast<uint32_t>(NC * OH * OW);
        const uint32_t wgs = (total + 127u) / 128u;
        const std::string key = std::string("resample2d_near_") + dt_sfx;
        if (cmd_list) {
            return launch_l0_1d<Resample2dNearestKernel<T>>(
                ctx, cmd_list, key, 128, wgs, in_p, out_p, NC, H, W, OH, OW);
        }
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
            Resample2dNearestKernel<T>{in_p, out_p, NC, H, W, OH, OW});
        return key;
    }

    if (!align_corners && OH == 2 * H && OW == 2 * W && H >= 2 && W >= 16 && (W % 16 == 0)) {
        const uint32_t strips_w = static_cast<uint32_t>(W >> 4);
        const uint32_t tiles_h = static_cast<uint32_t>((H + 7) >> 3);
        const uint32_t total_t = static_cast<uint32_t>(NC) * tiles_h * strips_w;
        const uint32_t wgs2 = (total_t + 15u) / 16u;
        const std::string key = std::string("resample2d_bilinear2x_esimd_") + dt_sfx;
        if (cmd_list) {
            return launch_l0_1d<Resample2dBilinear2xEsimdKernel<T>>(
                ctx, cmd_list, key, 16, wgs2, in_p, out_p, NC, H, W);
        }
        ctx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs2) * 16), sycl::range<1>(16)),
            Resample2dBilinear2xEsimdKernel<T>{in_p, out_p, NC, H, W});
        return key;
    }

    const uint32_t total = static_cast<uint32_t>(NC * OH * OW);
    const uint32_t wgs = (total + 127u) / 128u;
    const int ac = align_corners ? 1 : 0;
    const std::string key = std::string("resample2d_bilinear_") + dt_sfx;
    if (cmd_list) {
        return launch_l0_1d<Resample2dBilinearKernel<T>>(
            ctx, cmd_list, key, 128, wgs, in_p, out_p, NC, H, W, OH, OW, ac);
    }
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * 128), sycl::range<1>(128)),
        Resample2dBilinearKernel<T>{in_p, out_p, NC, H, W, OH, OW, ac});
    return key;
}

} // namespace


void pool2d_bf16(Context& ctx, const TensorView& input, const TensorView& output,
                 PoolKind kind, int kh, int kw, int stride_h, int stride_w,
                 int pad_h, int pad_w) {
    validate_pool2d(input, output, kh, kw, stride_h, stride_w, pad_h, pad_w, DType::BF16);
    (void)dispatch_pool2d_impl<bf16>(
        ctx, nullptr, input.ptr<bf16>(), output.ptr<bf16>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        kind, kh, kw, stride_h, stride_w, pad_h, pad_w);
}

void pool2d_f16(Context& ctx, const TensorView& input, const TensorView& output,
                PoolKind kind, int kh, int kw, int stride_h, int stride_w,
                int pad_h, int pad_w) {
    validate_pool2d(input, output, kh, kw, stride_h, stride_w, pad_h, pad_w, DType::F16);
    (void)dispatch_pool2d_impl<f16>(
        ctx, nullptr, input.ptr<f16>(), output.ptr<f16>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        kind, kh, kw, stride_h, stride_w, pad_h, pad_w);
}

void pool2d_f32(Context& ctx, const TensorView& input, const TensorView& output,
                PoolKind kind, int kh, int kw, int stride_h, int stride_w,
                int pad_h, int pad_w) {
    validate_pool2d(input, output, kh, kw, stride_h, stride_w, pad_h, pad_w, DType::F32);
    (void)dispatch_pool2d_impl<float>(
        ctx, nullptr, input.ptr<float>(), output.ptr<float>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        kind, kh, kw, stride_h, stride_w, pad_h, pad_w);
}

void resample2d_bf16(Context& ctx, const TensorView& input, const TensorView& output,
                     ResampleMode mode, bool align_corners) {
    validate_resample2d(input, output, DType::BF16);
    (void)dispatch_resample2d_impl<bf16>(
        ctx, nullptr, input.ptr<bf16>(), output.ptr<bf16>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        mode, align_corners);
}

void resample2d_f16(Context& ctx, const TensorView& input, const TensorView& output,
                    ResampleMode mode, bool align_corners) {
    validate_resample2d(input, output, DType::F16);
    (void)dispatch_resample2d_impl<f16>(
        ctx, nullptr, input.ptr<f16>(), output.ptr<f16>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        mode, align_corners);
}

void resample2d_f32(Context& ctx, const TensorView& input, const TensorView& output,
                    ResampleMode mode, bool align_corners) {
    validate_resample2d(input, output, DType::F32);
    (void)dispatch_resample2d_impl<float>(
        ctx, nullptr, input.ptr<float>(), output.ptr<float>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        mode, align_corners);
}


namespace l0 {

std::string append_pool2d_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& input, const TensorView& output,
                                  PoolKind kind, int kh, int kw, int stride_h, int stride_w,
                                  int pad_h, int pad_w) {
    validate_pool2d(input, output, kh, kw, stride_h, stride_w, pad_h, pad_w, DType::BF16);
    return dispatch_pool2d_impl<bf16>(
        ctx, cmd_list, input.ptr<bf16>(), output.ptr<bf16>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        kind, kh, kw, stride_h, stride_w, pad_h, pad_w);
}

std::string append_pool2d_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& input, const TensorView& output,
                                 PoolKind kind, int kh, int kw, int stride_h, int stride_w,
                                 int pad_h, int pad_w) {
    validate_pool2d(input, output, kh, kw, stride_h, stride_w, pad_h, pad_w, DType::F16);
    return dispatch_pool2d_impl<f16>(
        ctx, cmd_list, input.ptr<f16>(), output.ptr<f16>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        kind, kh, kw, stride_h, stride_w, pad_h, pad_w);
}

std::string append_pool2d_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& input, const TensorView& output,
                                 PoolKind kind, int kh, int kw, int stride_h, int stride_w,
                                 int pad_h, int pad_w) {
    validate_pool2d(input, output, kh, kw, stride_h, stride_w, pad_h, pad_w, DType::F32);
    return dispatch_pool2d_impl<float>(
        ctx, cmd_list, input.ptr<float>(), output.ptr<float>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        kind, kh, kw, stride_h, stride_w, pad_h, pad_w);
}

std::string append_resample2d_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                      const TensorView& input, const TensorView& output,
                                      ResampleMode mode, bool align_corners) {
    validate_resample2d(input, output, DType::BF16);
    return dispatch_resample2d_impl<bf16>(
        ctx, cmd_list, input.ptr<bf16>(), output.ptr<bf16>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        mode, align_corners);
}

std::string append_resample2d_f16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& input, const TensorView& output,
                                     ResampleMode mode, bool align_corners) {
    validate_resample2d(input, output, DType::F16);
    return dispatch_resample2d_impl<f16>(
        ctx, cmd_list, input.ptr<f16>(), output.ptr<f16>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        mode, align_corners);
}

std::string append_resample2d_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& input, const TensorView& output,
                                     ResampleMode mode, bool align_corners) {
    validate_resample2d(input, output, DType::F32);
    return dispatch_resample2d_impl<float>(
        ctx, cmd_list, input.ptr<float>(), output.ptr<float>(),
        static_cast<int>(input.shape[0] * input.shape[1]),
        static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]),
        static_cast<int>(output.shape[2]), static_cast<int>(output.shape[3]),
        mode, align_corners);
}

} // namespace l0
} // namespace aurex
