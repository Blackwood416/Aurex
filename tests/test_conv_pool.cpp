#include "aurex/aurex.hpp"
#include "test_common.hpp"
#include "aurex/ops_conv_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace aurex;

namespace {

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

void fill_bf16(std::vector<bf16>& v, uint32_t seed, float lo = -0.5f, float hi = 0.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = bf16(dist(rng));
}

void fill_f16(std::vector<f16>& v, uint32_t seed, float lo = -0.5f, float hi = 0.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = static_cast<f16>(dist(rng));
}

void fill_f32(std::vector<float>& v, uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = dist(rng);
}

double ref_act(double x, ActKind act) {
    switch (act) {
        case ActKind::None: return x;
        case ActKind::ReLU: return x > 0.0 ? x : 0.0;
        case ActKind::SiLU: return x / (1.0 + std::exp(-x));
        case ActKind::GELU: {
            constexpr double kS = 0.7978845608028654;
            return 0.5 * x * (1.0 + std::tanh(kS * (x + 0.044715 * x * x * x)));
        }
        case ActKind::GELUErf:
            return 0.5 * x * (1.0 + std::erf(x * 0.7071067811865475));
        case ActKind::Sigmoid:
            return 1.0 / (1.0 + std::exp(-x));
        case ActKind::Tanh:
            return std::tanh(x);
    }
    return x;
}

template <typename Fn>
std::string run_l0_single(Context& ctx, Fn&& record_fn) {
    ze_command_list_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
    desc.commandQueueGroupOrdinal = ctx.compute_ordinal();
    desc.flags = 0;
    ze_command_list_handle_t cl = nullptr;
    ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &desc, &cl),
             "zeCommandListCreate");
    std::string path = record_fn(cl);
    ze_check(zeCommandListClose(cl), "zeCommandListClose");
    ctx.execute_command_list(cl, true);
    ze_check(zeCommandListDestroy(cl), "zeCommandListDestroy");
    return path;
}

template <typename T>
int compare_vecs(const std::vector<T>& got, const std::vector<double>& ref,
                 const char* tag, bool is_bf16) {
    int errs = 0;
    double max_err = 0.0;
    const bool is_f16 = std::is_same_v<T, f16>;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(static_cast<float>(got[i]));
        const double r = is_bf16 ? static_cast<double>(static_cast<float>(bf16(static_cast<float>(ref[i]))))
                                 : (is_f16 ? static_cast<double>(static_cast<float>(static_cast<f16>(static_cast<float>(ref[i]))))
                                           : ref[i]);
        const double diff = std::abs(g - r);
        const double tol = is_bf16 ? (3e-2 + 3e-2 * std::abs(r))
                                   : (is_f16 ? (1e-2 + 1e-2 * std::abs(r)) : (1e-4 + 1e-4 * std::abs(r)));
        max_err = std::max(max_err, diff);
        if (!(diff <= tol) || std::isnan(g)) {
            if (errs < 5) {
                std::fprintf(stderr, "  [%s] mismatch idx=%zu got=%.6f ref=%.6f diff=%.6f\n",
                             tag, i, g, r, diff);
            }
            ++errs;
        }
    }
    if (errs != 0) {
        std::fprintf(stderr, "  [%s] TOTAL errs=%d max_err=%.6f\n", tag, errs, max_err);
    }
    return errs;
}

// --- CPU Reference Implementations ---

template <typename T>
std::vector<double> ref_conv2d(const std::vector<T>& in, const std::vector<T>& w,
                               const std::vector<T>* bias,
                               int N, int C_in, int H, int W, int C_out, int KH, int KW,
                               const Conv2dParams& p) {
    const int OH = conv_out_dim(H, KH, p.stride_h, p.pad_h, p.pad_h, p.dilation_h);
    const int OW = conv_out_dim(W, KW, p.stride_w, p.pad_w, p.pad_w, p.dilation_w);
    const int ic_g = C_in / p.groups;
    const int oc_g = C_out / p.groups;
    std::vector<double> out(static_cast<size_t>(N) * C_out * OH * OW, 0.0);
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < p.groups; ++g) {
            for (int oc_l = 0; oc_l < oc_g; ++oc_l) {
                const int oc = g * oc_g + oc_l;
                const double b = bias ? static_cast<double>(static_cast<float>((*bias)[oc])) : 0.0;
                for (int oh = 0; oh < OH; ++oh) {
                    for (int ow = 0; ow < OW; ++ow) {
                        double acc = b;
                        for (int ic_l = 0; ic_l < ic_g; ++ic_l) {
                            const int ic = g * ic_g + ic_l;
                            for (int kh = 0; kh < KH; ++kh) {
                                const int ih = oh * p.stride_h - p.pad_h + kh * p.dilation_h;
                                if (ih < 0 || ih >= H) continue;
                                for (int kw = 0; kw < KW; ++kw) {
                                    const int iw = ow * p.stride_w - p.pad_w + kw * p.dilation_w;
                                    if (iw < 0 || iw >= W) continue;
                                    const double xv = static_cast<float>(in[((n * C_in + ic) * H + ih) * W + iw]);
                                    const double wv = static_cast<float>(w[((oc * ic_g + ic_l) * KH + kh) * KW + kw]);
                                    acc += xv * wv;
                                }
                            }
                        }
                        out[((n * C_out + oc) * OH + oh) * OW + ow] = ref_act(acc, p.act);
                    }
                }
            }
        }
    }
    return out;
}

template <typename T>
std::vector<double> ref_conv1d(const std::vector<T>& in, const std::vector<T>& w,
                               const std::vector<T>* bias,
                               int N, int C_in, int L, int C_out, int K,
                               const Conv1dParams& p) {
    const int OL = conv_out_dim(L, K, p.stride, p.pad_left, p.pad_right, p.dilation);
    const int ic_g = C_in / p.groups;
    const int oc_g = C_out / p.groups;
    std::vector<double> out(static_cast<size_t>(N) * C_out * OL, 0.0);
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < p.groups; ++g) {
            for (int oc_l = 0; oc_l < oc_g; ++oc_l) {
                const int oc = g * oc_g + oc_l;
                const double b = bias ? static_cast<double>(static_cast<float>((*bias)[oc])) : 0.0;
                for (int ol = 0; ol < OL; ++ol) {
                    double acc = b;
                    for (int ic_l = 0; ic_l < ic_g; ++ic_l) {
                        const int ic = g * ic_g + ic_l;
                        for (int k = 0; k < K; ++k) {
                            const int il = ol * p.stride - p.pad_left + k * p.dilation;
                            if (il < 0 || il >= L) continue;
                            acc += static_cast<double>(static_cast<float>(in[(n * C_in + ic) * L + il])) *
                                   static_cast<double>(static_cast<float>(w[(oc * ic_g + ic_l) * K + k]));
                        }
                    }
                    out[(n * C_out + oc) * OL + ol] = ref_act(acc, p.act);
                }
            }
        }
    }
    return out;
}

template <typename T>
std::vector<double> ref_conv_transpose1d(const std::vector<T>& in, const std::vector<T>& w,
                                         const std::vector<T>* bias,
                                         int N, int C_in, int L, int C_out, int K,
                                         const ConvTranspose1dParams& p) {
    const int OL = conv_transpose_out_dim(L, K, p.stride, p.pad, p.output_pad, p.dilation);
    const int ic_g = C_in / p.groups;
    const int oc_g = C_out / p.groups;
    std::vector<double> out(static_cast<size_t>(N) * C_out * OL, 0.0);
    for (int n = 0; n < N; ++n) {
        for (int oc = 0; oc < C_out; ++oc) {
            const double b = bias ? static_cast<double>(static_cast<float>((*bias)[oc])) : 0.0;
            for (int ol = 0; ol < OL; ++ol) out[(n * C_out + oc) * OL + ol] = b;
        }
        for (int g = 0; g < p.groups; ++g) {
            for (int ic_l = 0; ic_l < ic_g; ++ic_l) {
                const int ic = g * ic_g + ic_l;
                for (int oc_l = 0; oc_l < oc_g; ++oc_l) {
                    const int oc = g * oc_g + oc_l;
                    for (int il = 0; il < L; ++il) {
                        const double xv = static_cast<float>(in[(n * C_in + ic) * L + il]);
                        for (int k = 0; k < K; ++k) {
                            const int ol = il * p.stride - p.pad + k * p.dilation;
                            if (ol >= 0 && ol < OL) {
                                const double wv = static_cast<float>(w[(ic * oc_g + oc_l) * K + k]);
                                out[(n * C_out + oc) * OL + ol] += xv * wv;
                            }
                        }
                    }
                }
            }
        }
        for (int oc = 0; oc < C_out; ++oc) {
            for (int ol = 0; ol < OL; ++ol) {
                out[(n * C_out + oc) * OL + ol] = ref_act(out[(n * C_out + oc) * OL + ol], p.act);
            }
        }
    }
    return out;
}

template <typename T>
std::vector<double> ref_conv_transpose2d(const std::vector<T>& in, const std::vector<T>& w,
                                         const std::vector<T>* bias,
                                         int N, int C_in, int H, int W, int C_out, int KH, int KW,
                                         const ConvTranspose2dParams& p) {
    const int OH = conv_transpose_out_dim(H, KH, p.stride_h, p.pad_h, p.output_pad_h, p.dilation_h);
    const int OW = conv_transpose_out_dim(W, KW, p.stride_w, p.pad_w, p.output_pad_w, p.dilation_w);
    const int ic_g = C_in / p.groups;
    const int oc_g = C_out / p.groups;
    std::vector<double> out(static_cast<size_t>(N) * C_out * OH * OW, 0.0);
    for (int n = 0; n < N; ++n) {
        for (int oc = 0; oc < C_out; ++oc) {
            const double b = bias ? static_cast<double>(static_cast<float>((*bias)[oc])) : 0.0;
            for (int i = 0; i < OH * OW; ++i) out[(n * C_out + oc) * OH * OW + i] = b;
        }
        for (int g = 0; g < p.groups; ++g) {
            for (int ic_l = 0; ic_l < ic_g; ++ic_l) {
                const int ic = g * ic_g + ic_l;
                for (int oc_l = 0; oc_l < oc_g; ++oc_l) {
                    const int oc = g * oc_g + oc_l;
                    for (int ih = 0; ih < H; ++ih) {
                        for (int iw = 0; iw < W; ++iw) {
                            const double xv = static_cast<float>(in[((n * C_in + ic) * H + ih) * W + iw]);
                            for (int kh = 0; kh < KH; ++kh) {
                                const int oh = ih * p.stride_h - p.pad_h + kh * p.dilation_h;
                                if (oh < 0 || oh >= OH) continue;
                                for (int kw = 0; kw < KW; ++kw) {
                                    const int ow = iw * p.stride_w - p.pad_w + kw * p.dilation_w;
                                    if (ow < 0 || ow >= OW) continue;
                                    const double wv = static_cast<float>(w[((ic * oc_g + oc_l) * KH + kh) * KW + kw]);
                                    out[((n * C_out + oc) * OH + oh) * OW + ow] += xv * wv;
                                }
                            }
                        }
                    }
                }
            }
        }
        for (int oc = 0; oc < C_out; ++oc) {
            for (int i = 0; i < OH * OW; ++i) {
                out[(n * C_out + oc) * OH * OW + i] = ref_act(out[(n * C_out + oc) * OH * OW + i], p.act);
            }
        }
    }
    return out;
}

template <typename T>
std::vector<double> ref_pool2d(const std::vector<T>& in, int N, int C, int H, int W,
                               PoolKind kind, int kh, int kw, int sh, int sw, int ph, int pw) {
    const int OH = pool_out_dim(H, kh, sh, ph);
    const int OW = pool_out_dim(W, kw, sw, pw);
    std::vector<double> out(static_cast<size_t>(N) * C * OH * OW, 0.0);
    for (int nc = 0; nc < N * C; ++nc) {
        for (int oh = 0; oh < OH; ++oh) {
            for (int ow = 0; ow < OW; ++ow) {
                const int ih0 = oh * sh - ph;
                const int iw0 = ow * sw - pw;
                if (kind == PoolKind::Max) {
                    double m = -std::numeric_limits<double>::infinity();
                    for (int r = 0; r < kh; ++r) {
                        const int ih = ih0 + r;
                        if (ih < 0 || ih >= H) continue;
                        for (int c = 0; c < kw; ++c) {
                            const int iw = iw0 + c;
                            if (iw < 0 || iw >= W) continue;
                            m = std::max(m, static_cast<double>(static_cast<float>(in[(nc * H + ih) * W + iw])));
                        }
                    }
                    out[(nc * OH + oh) * OW + ow] = m;
                } else {
                    double s = 0.0;
                    int cnt = 0;
                    for (int r = 0; r < kh; ++r) {
                        const int ih = ih0 + r;
                        if (ih < 0 || ih >= H) continue;
                        for (int c = 0; c < kw; ++c) {
                            const int iw = iw0 + c;
                            if (iw < 0 || iw >= W) continue;
                            s += static_cast<double>(static_cast<float>(in[(nc * H + ih) * W + iw]));
                            ++cnt;
                        }
                    }
                    const int denom = (kind == PoolKind::AvgIncludePad) ? (kh * kw) : std::max(1, cnt);
                    out[(nc * OH + oh) * OW + ow] = s / denom;
                }
            }
        }
    }
    return out;
}

template <typename T>
std::vector<double> ref_resample2d(const std::vector<T>& in, int N, int C, int H, int W,
                                   int OH, int OW, ResampleMode mode, bool align_corners) {
    std::vector<double> out(static_cast<size_t>(N) * C * OH * OW, 0.0);
    for (int nc = 0; nc < N * C; ++nc) {
        for (int oh = 0; oh < OH; ++oh) {
            for (int ow = 0; ow < OW; ++ow) {
                if (mode == ResampleMode::Nearest) {
                    int ih = static_cast<int>(std::floor((oh + 0.5) * H / OH));
                    int iw = static_cast<int>(std::floor((ow + 0.5) * W / OW));
                    ih = std::clamp(ih, 0, H - 1);
                    iw = std::clamp(iw, 0, W - 1);
                    out[(nc * OH + oh) * OW + ow] = static_cast<float>(in[(nc * H + ih) * W + iw]);
                } else {
                    double fy = align_corners
                                    ? (OH > 1 ? static_cast<double>(oh) * (H - 1) / (OH - 1) : 0.0)
                                    : ((oh + 0.5) * H / OH - 0.5);
                    double fx = align_corners
                                    ? (OW > 1 ? static_cast<double>(ow) * (W - 1) / (OW - 1) : 0.0)
                                    : ((ow + 0.5) * W / OW - 0.5);
                    fy = std::clamp(fy, 0.0, static_cast<double>(H - 1));
                    fx = std::clamp(fx, 0.0, static_cast<double>(W - 1));
                    const int y0 = static_cast<int>(std::floor(fy));
                    const int x0 = static_cast<int>(std::floor(fx));
                    const int y1 = std::min(y0 + 1, H - 1);
                    const int x1 = std::min(x0 + 1, W - 1);
                    const double wy = fy - y0;
                    const double wx = fx - x0;
                    const double v00 = static_cast<float>(in[(nc * H + y0) * W + x0]);
                    const double v01 = static_cast<float>(in[(nc * H + y0) * W + x1]);
                    const double v10 = static_cast<float>(in[(nc * H + y1) * W + x0]);
                    const double v11 = static_cast<float>(in[(nc * H + y1) * W + x1]);
                    const double top = v00 + wx * (v01 - v00);
                    const double bot = v10 + wx * (v11 - v10);
                    out[(nc * OH + oh) * OW + ow] = top + wy * (bot - top);
                }
            }
        }
    }
    return out;
}

// =========================================================================
// Test Suites
// =========================================================================

void test_conv2d(Context& ctx, DeviceArena& arena) {
    std::printf("[Test 1] Conv2D (1x1 / 3x3s1 / 3x3s2 / dilated / grouped / depthwise / acts / odd / Eager+L0)...\n");
    struct Case {
        const char* name;
        int N, C_in, H, W, C_out, KH, KW;
        Conv2dParams p;
        bool use_bias;
    };
    const Case cases[] = {
        {"1x1_xmx_64x64_none",     1,  48, 16, 16,  64, 1, 1, {1,1,0,0,1,1,1,ActKind::None}, false},
        {"1x1_xmx_64x128_silu",    1,  32, 32, 32,  64, 1, 1, {1,1,0,0,1,1,1,ActKind::SiLU}, true},
        {"1x1_xmx_128x128_relu",   2,  64, 24, 24, 128, 1, 1, {1,1,0,0,1,1,1,ActKind::ReLU}, true},
        {"3x3s1_xmx_64x128_gelu",  1,  32, 32, 32,  64, 3, 3, {1,1,1,1,1,1,1,ActKind::GELU}, true},
        {"3x3s1_xmx_128x128_sig",  2,  32, 24, 24, 128, 3, 3, {1,1,1,1,1,1,1,ActKind::Sigmoid}, true},
        {"3x3s2_xmx_64x64_silu",   1,  32, 40, 40,  64, 3, 3, {2,2,1,1,1,1,1,ActKind::SiLU}, true},
        {"3x3s2_fast_yolo0_silu",  1,   3, 64, 64,  16, 3, 3, {2,2,1,1,1,1,1,ActKind::SiLU}, true},
        {"3x3s1_yolo_p5_silu",     1,  64, 64, 64,  64, 3, 3, {1,1,1,1,1,1,1,ActKind::SiLU}, true},
        {"3x3s2_xmx_odd_gerf",     2,  19, 17, 23,  37, 3, 3, {2,2,1,1,1,1,1,ActKind::GELUErf}, true},
        {"3x3_dil2_xmx_tanh",      1,  20, 19, 21,  32, 3, 3, {1,1,2,2,2,2,1,ActKind::Tanh}, true},
        {"grouped4_direct",        2,  16, 15, 17,  24, 3, 3, {1,1,1,1,1,1,4,ActKind::ReLU}, true},
        {"depthwise_3x3s1_slm",    2,  32, 25, 37,  32, 3, 3, {1,1,1,1,1,1,32,ActKind::SiLU}, true},
        {"depthwise_5x5s2_gen",    1,  16, 21, 19,  16, 5, 5, {2,2,2,2,1,1,16,ActKind::GELU}, true},
        {"audio_c1_3x3s2_gelu",    1,   1, 20, 35,  32, 3, 3, {2,2,1,1,1,1,1,ActKind::GELU}, true},
        {"small_cout_direct",      1,   8, 11, 13,  10, 3, 3, {1,1,1,1,1,1,1,ActKind::None}, false},
        {"3x3s1_odd_cin_k_align",  1,   7, 16, 32,  32, 3, 3, {1,1,1,1,1,1,1,ActKind::SiLU}, true},
        {"3x3s2_odd_cin_ow35_oob", 1,   7, 10, 70,  32, 3, 3, {2,2,1,1,1,1,1,ActKind::SiLU}, true},
    };

    for (const auto& c : cases) {
        const int OH = conv_out_dim(c.H, c.KH, c.p.stride_h, c.p.pad_h, c.p.pad_h, c.p.dilation_h);
        const int OW = conv_out_dim(c.W, c.KW, c.p.stride_w, c.p.pad_w, c.p.pad_w, c.p.dilation_w);
        const int ic_g = c.C_in / c.p.groups;
        const size_t n_in = static_cast<size_t>(c.N) * c.C_in * c.H * c.W;
        const size_t n_w = static_cast<size_t>(c.C_out) * ic_g * c.KH * c.KW;
        const size_t n_out = static_cast<size_t>(c.N) * c.C_out * OH * OW;

        // BF16 Eager + L0
        {
            arena.reset();
            std::vector<bf16> hin(n_in), hw(n_w), hb(c.C_out), hout_e(n_out), hout_l0(n_out);
            fill_bf16(hin, 100 + c.C_out, -0.35f, 0.35f);
            fill_bf16(hw, 200 + c.KH, -0.35f, 0.35f);
            fill_bf16(hb, 300 + c.N, -0.2f, 0.2f);
            auto ref = ref_conv2d(hin, hw, c.use_bias ? &hb : nullptr,
                                  c.N, c.C_in, c.H, c.W, c.C_out, c.KH, c.KW, c.p);

            auto din = TensorView::make_4d(arena.allocate(n_in * 2), c.N, c.C_in, c.H, c.W, DType::BF16);
            auto dw = TensorView::make_4d(arena.allocate(n_w * 2), c.C_out, ic_g, c.KH, c.KW, DType::BF16);
            auto db = TensorView::make_1d(arena.allocate(c.C_out * 2), c.C_out, DType::BF16);
            auto dout_e = TensorView::make_4d(arena.allocate(n_out * 2), c.N, c.C_out, OH, OW, DType::BF16);
            auto dout_l0 = TensorView::make_4d(arena.allocate(n_out * 2), c.N, c.C_out, OH, OW, DType::BF16);
            ctx.copy_sync(din.data, hin.data(), din.nbytes());
            ctx.copy_sync(dw.data, hw.data(), dw.nbytes());
            ctx.copy_sync(db.data, hb.data(), db.nbytes());

            conv2d_bf16(ctx, din, dw, c.use_bias ? &db : nullptr, dout_e, c.p);
            ctx.sync_compute();
            ctx.copy_sync(hout_e.data(), dout_e.data, dout_e.nbytes());
            check_true(compare_vecs(hout_e, ref, c.name, true) == 0, "conv2d_bf16 eager 0 errors");

            std::string path = run_l0_single(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_conv2d_bf16_l0(ctx, cl, din, dw, c.use_bias ? &db : nullptr, dout_l0, c.p);
            });
            ctx.copy_sync(hout_l0.data(), dout_l0.data, dout_l0.nbytes());
            check_true(compare_vecs(hout_l0, ref, path.c_str(), true) == 0, "conv2d_bf16 L0 0 errors");
        }

        // F32 Eager + L0
        {
            arena.reset();
            std::vector<float> hin(n_in), hw(n_w), hb(c.C_out), hout_e(n_out), hout_l0(n_out);
            fill_f32(hin, 400 + c.C_out, -0.5f, 0.5f);
            fill_f32(hw, 500 + c.KW, -0.5f, 0.5f);
            fill_f32(hb, 600 + c.N, -0.2f, 0.2f);
            auto ref = ref_conv2d(hin, hw, c.use_bias ? &hb : nullptr,
                                  c.N, c.C_in, c.H, c.W, c.C_out, c.KH, c.KW, c.p);

            auto din = TensorView::make_4d(arena.allocate(n_in * 4), c.N, c.C_in, c.H, c.W, DType::F32);
            auto dw = TensorView::make_4d(arena.allocate(n_w * 4), c.C_out, ic_g, c.KH, c.KW, DType::F32);
            auto db = TensorView::make_1d(arena.allocate(c.C_out * 4), c.C_out, DType::F32);
            auto dout_e = TensorView::make_4d(arena.allocate(n_out * 4), c.N, c.C_out, OH, OW, DType::F32);
            auto dout_l0 = TensorView::make_4d(arena.allocate(n_out * 4), c.N, c.C_out, OH, OW, DType::F32);
            ctx.copy_sync(din.data, hin.data(), din.nbytes());
            ctx.copy_sync(dw.data, hw.data(), dw.nbytes());
            ctx.copy_sync(db.data, hb.data(), db.nbytes());

            conv2d_f32(ctx, din, dw, c.use_bias ? &db : nullptr, dout_e, c.p);
            ctx.sync_compute();
            ctx.copy_sync(hout_e.data(), dout_e.data, dout_e.nbytes());
            check_true(compare_vecs(hout_e, ref, c.name, false) == 0, "conv2d_f32 eager 0 errors");

            std::string path = run_l0_single(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_conv2d_f32_l0(ctx, cl, din, dw, c.use_bias ? &db : nullptr, dout_l0, c.p);
            });
            ctx.copy_sync(hout_l0.data(), dout_l0.data, dout_l0.nbytes());
            check_true(compare_vecs(hout_l0, ref, path.c_str(), false) == 0, "conv2d_f32 L0 0 errors");
        }

        // F16 Eager + L0
        {
            arena.reset();
            std::vector<f16> hin(n_in), hw(n_w), hb(c.C_out), hout_e(n_out), hout_l0(n_out);
            fill_f16(hin, 450 + c.C_out, -0.35f, 0.35f);
            fill_f16(hw, 550 + c.KW, -0.35f, 0.35f);
            fill_f16(hb, 650 + c.N, -0.2f, 0.2f);
            auto ref = ref_conv2d(hin, hw, c.use_bias ? &hb : nullptr,
                                  c.N, c.C_in, c.H, c.W, c.C_out, c.KH, c.KW, c.p);

            auto din = TensorView::make_4d(arena.allocate(n_in * 2), c.N, c.C_in, c.H, c.W, DType::F16);
            auto dw = TensorView::make_4d(arena.allocate(n_w * 2), c.C_out, ic_g, c.KH, c.KW, DType::F16);
            auto db = TensorView::make_1d(arena.allocate(c.C_out * 2), c.C_out, DType::F16);
            auto dout_e = TensorView::make_4d(arena.allocate(n_out * 2), c.N, c.C_out, OH, OW, DType::F16);
            auto dout_l0 = TensorView::make_4d(arena.allocate(n_out * 2), c.N, c.C_out, OH, OW, DType::F16);
            ctx.copy_sync(din.data, hin.data(), din.nbytes());
            ctx.copy_sync(dw.data, hw.data(), dw.nbytes());
            ctx.copy_sync(db.data, hb.data(), db.nbytes());

            conv2d_f16(ctx, din, dw, c.use_bias ? &db : nullptr, dout_e, c.p);
            ctx.sync_compute();
            ctx.copy_sync(hout_e.data(), dout_e.data, dout_e.nbytes());
            check_true(compare_vecs(hout_e, ref, c.name, false) == 0, "conv2d_f16 eager 0 errors");

            std::string path = run_l0_single(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_conv2d_f16_l0(ctx, cl, din, dw, c.use_bias ? &db : nullptr, dout_l0, c.p);
            });
            ctx.copy_sync(hout_l0.data(), dout_l0.data, dout_l0.nbytes());
            check_true(compare_vecs(hout_l0, ref, path.c_str(), false) == 0, "conv2d_f16 L0 0 errors");
        }
    }
    std::printf("  [PASS] Test 1 (13 Conv2D configs x BF16/F32/F16 x Eager/L0: 0 errors)\n");
}

void test_conv1d(Context& ctx, DeviceArena& arena) {
    std::printf("[Test 2] Conv1D (sym / causal / depthwise SLM+gen / grouped / BF16+F32 / Eager+L0)...\n");
    struct Case {
        const char* name;
        int N, C_in, L, C_out, K;
        Conv1dParams p;
        bool use_bias;
    };
    const Case cases[] = {
        {"conv1d_xmx_sym",         2, 32, 128, 64, 3, {1, 1, 1, 1, 1, ActKind::SiLU}, true},
        {"conv1d_xmx_causal",      2, 24,  97, 48, 5, {1, 4, 0, 1, 1, ActKind::GELU}, true},
        {"conv1d_xmx_causal_dil2", 1, 16,  83, 32, 4, {1, 6, 0, 2, 1, ActKind::None}, false},
        {"conv1d_dw_causal_slm",   2, 64, 155, 64, 7, {1, 6, 0, 1, 64, ActKind::SiLU}, true},
        {"conv1d_dw_s2_dil2_gen",  2, 32,  95, 32, 5, {2, 4, 2, 2, 32, ActKind::ReLU}, true},
        {"conv1d_grouped4",        2, 16,  61, 20, 3, {2, 1, 1, 1, 4, ActKind::Sigmoid}, true},
        {"conv1d_1x1_right_pad",   2, 16,  32, 32, 1, {1, 0, 3, 1, 1, ActKind::None}, true},
        {"conv1d_s1_odd_len_end",  2, 17,  33, 32, 3, {1, 0, 0, 1, 1, ActKind::SiLU}, true},
    };

    for (const auto& c : cases) {
        const int OL = conv_out_dim(c.L, c.K, c.p.stride, c.p.pad_left, c.p.pad_right, c.p.dilation);
        const int ic_g = c.C_in / c.p.groups;
        const size_t n_in = static_cast<size_t>(c.N) * c.C_in * c.L;
        const size_t n_w = static_cast<size_t>(c.C_out) * ic_g * c.K;
        const size_t n_out = static_cast<size_t>(c.N) * c.C_out * OL;

        // BF16
        {
            arena.reset();
            std::vector<bf16> hin(n_in), hw(n_w), hb(c.C_out), hout_e(n_out), hout_l0(n_out);
            fill_bf16(hin, 701 + c.L, -0.35f, 0.35f);
            fill_bf16(hw, 702 + c.K, -0.35f, 0.35f);
            fill_bf16(hb, 703 + c.C_out, -0.2f, 0.2f);
            auto ref = ref_conv1d(hin, hw, c.use_bias ? &hb : nullptr, c.N, c.C_in, c.L, c.C_out, c.K, c.p);

            auto din = TensorView::make_3d(arena.allocate(n_in * 2), c.N, c.C_in, c.L, DType::BF16);
            auto dw = TensorView::make_3d(arena.allocate(n_w * 2), c.C_out, ic_g, c.K, DType::BF16);
            auto db = TensorView::make_1d(arena.allocate(c.C_out * 2), c.C_out, DType::BF16);
            auto dout_e = TensorView::make_3d(arena.allocate(n_out * 2), c.N, c.C_out, OL, DType::BF16);
            auto dout_l0 = TensorView::make_3d(arena.allocate(n_out * 2), c.N, c.C_out, OL, DType::BF16);
            ctx.copy_sync(din.data, hin.data(), din.nbytes());
            ctx.copy_sync(dw.data, hw.data(), dw.nbytes());
            ctx.copy_sync(db.data, hb.data(), db.nbytes());

            conv1d_bf16(ctx, din, dw, c.use_bias ? &db : nullptr, dout_e, c.p);
            ctx.sync_compute();
            ctx.copy_sync(hout_e.data(), dout_e.data, dout_e.nbytes());
            check_true(compare_vecs(hout_e, ref, c.name, true) == 0, "conv1d_bf16 eager 0 errors");

            std::string path = run_l0_single(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_conv1d_bf16_l0(ctx, cl, din, dw, c.use_bias ? &db : nullptr, dout_l0, c.p);
            });
            ctx.copy_sync(hout_l0.data(), dout_l0.data, dout_l0.nbytes());
            check_true(compare_vecs(hout_l0, ref, path.c_str(), true) == 0, "conv1d_bf16 L0 0 errors");
        }
        // F32
        {
            arena.reset();
            std::vector<float> hin(n_in), hw(n_w), hb(c.C_out), hout_e(n_out), hout_l0(n_out);
            fill_f32(hin, 801 + c.L, -0.5f, 0.5f);
            fill_f32(hw, 802 + c.K, -0.5f, 0.5f);
            fill_f32(hb, 803 + c.C_out, -0.2f, 0.2f);
            auto ref = ref_conv1d(hin, hw, c.use_bias ? &hb : nullptr, c.N, c.C_in, c.L, c.C_out, c.K, c.p);

            auto din = TensorView::make_3d(arena.allocate(n_in * 4), c.N, c.C_in, c.L, DType::F32);
            auto dw = TensorView::make_3d(arena.allocate(n_w * 4), c.C_out, ic_g, c.K, DType::F32);
            auto db = TensorView::make_1d(arena.allocate(c.C_out * 4), c.C_out, DType::F32);
            auto dout_e = TensorView::make_3d(arena.allocate(n_out * 4), c.N, c.C_out, OL, DType::F32);
            auto dout_l0 = TensorView::make_3d(arena.allocate(n_out * 4), c.N, c.C_out, OL, DType::F32);
            ctx.copy_sync(din.data, hin.data(), din.nbytes());
            ctx.copy_sync(dw.data, hw.data(), dw.nbytes());
            ctx.copy_sync(db.data, hb.data(), db.nbytes());

            conv1d_f32(ctx, din, dw, c.use_bias ? &db : nullptr, dout_e, c.p);
            ctx.sync_compute();
            ctx.copy_sync(hout_e.data(), dout_e.data, dout_e.nbytes());
            check_true(compare_vecs(hout_e, ref, c.name, false) == 0, "conv1d_f32 eager 0 errors");

            std::string path = run_l0_single(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_conv1d_f32_l0(ctx, cl, din, dw, c.use_bias ? &db : nullptr, dout_l0, c.p);
            });
            ctx.copy_sync(hout_l0.data(), dout_l0.data, dout_l0.nbytes());
            check_true(compare_vecs(hout_l0, ref, path.c_str(), false) == 0, "conv1d_f32 L0 0 errors");
        }
    }
    std::printf("  [PASS] Test 2 (6 Conv1D configs x BF16/F32 x Eager/L0: 0 errors)\n");
}

void test_conv_transpose(Context& ctx, DeviceArena& arena) {
    std::printf("[Test 3] ConvTranspose1D & ConvTranspose2D (XMX + Direct, stride/pad/opad/dil/groups, BF16+F32, Eager+L0)...\n");
    // 1D cases
    {
        struct Case1D {
            const char* name;
            int N, C_in, L, C_out, K;
            ConvTranspose1dParams p;
            bool use_bias;
        };
        const Case1D cases[] = {
            {"deconv1d_s2p1",      2, 16, 33, 24, 4, {2, 1, 0, 1, 1, ActKind::SiLU}, true},
            {"deconv1d_s2p1_op1",  1, 12, 25, 16, 3, {2, 1, 1, 1, 2, ActKind::ReLU}, true},
            {"deconv1d_dil2",      1,  8, 19, 10, 3, {1, 2, 0, 2, 1, ActKind::None}, false},
        };
        for (const auto& c : cases) {
            const int OL = conv_transpose_out_dim(c.L, c.K, c.p.stride, c.p.pad, c.p.output_pad, c.p.dilation);
            const int oc_g = c.C_out / c.p.groups;
            const size_t n_in = static_cast<size_t>(c.N) * c.C_in * c.L;
            const size_t n_w = static_cast<size_t>(c.C_in) * oc_g * c.K;
            const size_t n_out = static_cast<size_t>(c.N) * c.C_out * OL;

            // BF16
            {
                arena.reset();
                std::vector<bf16> hin(n_in), hw(n_w), hb(c.C_out), hout_e(n_out), hout_l0(n_out);
                fill_bf16(hin, 901 + c.L, -0.35f, 0.35f);
                fill_bf16(hw, 902 + c.K, -0.35f, 0.35f);
                fill_bf16(hb, 903 + c.C_out, -0.2f, 0.2f);
                auto ref = ref_conv_transpose1d(hin, hw, c.use_bias ? &hb : nullptr, c.N, c.C_in, c.L, c.C_out, c.K, c.p);

                auto din = TensorView::make_3d(arena.allocate(n_in * 2), c.N, c.C_in, c.L, DType::BF16);
                auto dw = TensorView::make_3d(arena.allocate(n_w * 2), c.C_in, oc_g, c.K, DType::BF16);
                auto db = TensorView::make_1d(arena.allocate(c.C_out * 2), c.C_out, DType::BF16);
                auto dout_e = TensorView::make_3d(arena.allocate(n_out * 2), c.N, c.C_out, OL, DType::BF16);
                auto dout_l0 = TensorView::make_3d(arena.allocate(n_out * 2), c.N, c.C_out, OL, DType::BF16);
                ctx.copy_sync(din.data, hin.data(), din.nbytes());
                ctx.copy_sync(dw.data, hw.data(), dw.nbytes());
                ctx.copy_sync(db.data, hb.data(), db.nbytes());

                conv_transpose1d_bf16(ctx, din, dw, c.use_bias ? &db : nullptr, dout_e, c.p);
                ctx.sync_compute();
                ctx.copy_sync(hout_e.data(), dout_e.data, dout_e.nbytes());
                check_true(compare_vecs(hout_e, ref, c.name, true) == 0, "deconv1d_bf16 eager 0 errors");

                std::string path = run_l0_single(ctx, [&](ze_command_list_handle_t cl) {
                    return l0::append_conv_transpose1d_bf16_l0(ctx, cl, din, dw, c.use_bias ? &db : nullptr, dout_l0, c.p);
                });
                ctx.copy_sync(hout_l0.data(), dout_l0.data, dout_l0.nbytes());
                check_true(compare_vecs(hout_l0, ref, path.c_str(), true) == 0, "deconv1d_bf16 L0 0 errors");
            }
            // F32
            {
                arena.reset();
                std::vector<float> hin(n_in), hw(n_w), hb(c.C_out), hout_e(n_out), hout_l0(n_out);
                fill_f32(hin, 951 + c.L, -0.5f, 0.5f);
                fill_f32(hw, 952 + c.K, -0.5f, 0.5f);
                fill_f32(hb, 953 + c.C_out, -0.2f, 0.2f);
                auto ref = ref_conv_transpose1d(hin, hw, c.use_bias ? &hb : nullptr, c.N, c.C_in, c.L, c.C_out, c.K, c.p);

                auto din = TensorView::make_3d(arena.allocate(n_in * 4), c.N, c.C_in, c.L, DType::F32);
                auto dw = TensorView::make_3d(arena.allocate(n_w * 4), c.C_in, oc_g, c.K, DType::F32);
                auto db = TensorView::make_1d(arena.allocate(c.C_out * 4), c.C_out, DType::F32);
                auto dout_e = TensorView::make_3d(arena.allocate(n_out * 4), c.N, c.C_out, OL, DType::F32);
                auto dout_l0 = TensorView::make_3d(arena.allocate(n_out * 4), c.N, c.C_out, OL, DType::F32);
                ctx.copy_sync(din.data, hin.data(), din.nbytes());
                ctx.copy_sync(dw.data, hw.data(), dw.nbytes());
                ctx.copy_sync(db.data, hb.data(), db.nbytes());

                conv_transpose1d_f32(ctx, din, dw, c.use_bias ? &db : nullptr, dout_e, c.p);
                ctx.sync_compute();
                ctx.copy_sync(hout_e.data(), dout_e.data, dout_e.nbytes());
                check_true(compare_vecs(hout_e, ref, c.name, false) == 0, "deconv1d_f32 eager 0 errors");

                std::string path = run_l0_single(ctx, [&](ze_command_list_handle_t cl) {
                    return l0::append_conv_transpose1d_f32_l0(ctx, cl, din, dw, c.use_bias ? &db : nullptr, dout_l0, c.p);
                });
                ctx.copy_sync(hout_l0.data(), dout_l0.data, dout_l0.nbytes());
                check_true(compare_vecs(hout_l0, ref, path.c_str(), false) == 0, "deconv1d_f32 L0 0 errors");
            }
        }
    }

    // 2D cases
    {
        struct Case2D {
            const char* name;
            int N, C_in, H, W, C_out, KH, KW;
            ConvTranspose2dParams p;
            bool use_bias;
        };
        const Case2D cases[] = {
            {"deconv2d_xmx_4x4s2p1",     1, 32, 16, 20, 64, 4, 4, {2,2,1,1,0,0,1,1,1,ActKind::ReLU}, true},
            {"deconv2d_xmx_3x3s2_op1",   2, 24, 11, 13, 35, 3, 3, {2,2,1,1,1,1,1,1,1,ActKind::SiLU}, true},
            {"deconv2d_grouped2",        1, 16, 10, 12, 16, 4, 4, {2,2,1,1,0,0,1,1,2,ActKind::GELU}, true},
            {"deconv2d_dil2_direct",     1,  8,  9, 11, 12, 3, 3, {1,1,1,1,0,0,2,2,1,ActKind::None}, false},
        };
        for (const auto& c : cases) {
            const int OH = conv_transpose_out_dim(c.H, c.KH, c.p.stride_h, c.p.pad_h, c.p.output_pad_h, c.p.dilation_h);
            const int OW = conv_transpose_out_dim(c.W, c.KW, c.p.stride_w, c.p.pad_w, c.p.output_pad_w, c.p.dilation_w);
            const int oc_g = c.C_out / c.p.groups;
            const size_t n_in = static_cast<size_t>(c.N) * c.C_in * c.H * c.W;
            const size_t n_w = static_cast<size_t>(c.C_in) * oc_g * c.KH * c.KW;
            const size_t n_out = static_cast<size_t>(c.N) * c.C_out * OH * OW;

            // BF16
            {
                arena.reset();
                std::vector<bf16> hin(n_in), hw(n_w), hb(c.C_out), hout_e(n_out), hout_l0(n_out);
                fill_bf16(hin, 1001 + c.H, -0.35f, 0.35f);
                fill_bf16(hw, 1002 + c.KH, -0.35f, 0.35f);
                fill_bf16(hb, 1003 + c.C_out, -0.2f, 0.2f);
                auto ref = ref_conv_transpose2d(hin, hw, c.use_bias ? &hb : nullptr,
                                                c.N, c.C_in, c.H, c.W, c.C_out, c.KH, c.KW, c.p);

                auto din = TensorView::make_4d(arena.allocate(n_in * 2), c.N, c.C_in, c.H, c.W, DType::BF16);
                auto dw = TensorView::make_4d(arena.allocate(n_w * 2), c.C_in, oc_g, c.KH, c.KW, DType::BF16);
                auto db = TensorView::make_1d(arena.allocate(c.C_out * 2), c.C_out, DType::BF16);
                auto dout_e = TensorView::make_4d(arena.allocate(n_out * 2), c.N, c.C_out, OH, OW, DType::BF16);
                auto dout_l0 = TensorView::make_4d(arena.allocate(n_out * 2), c.N, c.C_out, OH, OW, DType::BF16);
                ctx.copy_sync(din.data, hin.data(), din.nbytes());
                ctx.copy_sync(dw.data, hw.data(), dw.nbytes());
                ctx.copy_sync(db.data, hb.data(), db.nbytes());

                conv_transpose2d_bf16(ctx, din, dw, c.use_bias ? &db : nullptr, dout_e, c.p);
                ctx.sync_compute();
                ctx.copy_sync(hout_e.data(), dout_e.data, dout_e.nbytes());
                check_true(compare_vecs(hout_e, ref, c.name, true) == 0, "deconv2d_bf16 eager 0 errors");

                std::string path = run_l0_single(ctx, [&](ze_command_list_handle_t cl) {
                    return l0::append_conv_transpose2d_bf16_l0(ctx, cl, din, dw, c.use_bias ? &db : nullptr, dout_l0, c.p);
                });
                ctx.copy_sync(hout_l0.data(), dout_l0.data, dout_l0.nbytes());
                check_true(compare_vecs(hout_l0, ref, path.c_str(), true) == 0, "deconv2d_bf16 L0 0 errors");
            }
            // F32
            {
                arena.reset();
                std::vector<float> hin(n_in), hw(n_w), hb(c.C_out), hout_e(n_out), hout_l0(n_out);
                fill_f32(hin, 1051 + c.H, -0.5f, 0.5f);
                fill_f32(hw, 1052 + c.KH, -0.5f, 0.5f);
                fill_f32(hb, 1053 + c.C_out, -0.2f, 0.2f);
                auto ref = ref_conv_transpose2d(hin, hw, c.use_bias ? &hb : nullptr,
                                                c.N, c.C_in, c.H, c.W, c.C_out, c.KH, c.KW, c.p);

                auto din = TensorView::make_4d(arena.allocate(n_in * 4), c.N, c.C_in, c.H, c.W, DType::F32);
                auto dw = TensorView::make_4d(arena.allocate(n_w * 4), c.C_in, oc_g, c.KH, c.KW, DType::F32);
                auto db = TensorView::make_1d(arena.allocate(c.C_out * 4), c.C_out, DType::F32);
                auto dout_e = TensorView::make_4d(arena.allocate(n_out * 4), c.N, c.C_out, OH, OW, DType::F32);
                auto dout_l0 = TensorView::make_4d(arena.allocate(n_out * 4), c.N, c.C_out, OH, OW, DType::F32);
                ctx.copy_sync(din.data, hin.data(), din.nbytes());
                ctx.copy_sync(dw.data, hw.data(), dw.nbytes());
                ctx.copy_sync(db.data, hb.data(), db.nbytes());

                conv_transpose2d_f32(ctx, din, dw, c.use_bias ? &db : nullptr, dout_e, c.p);
                ctx.sync_compute();
                ctx.copy_sync(hout_e.data(), dout_e.data, dout_e.nbytes());
                check_true(compare_vecs(hout_e, ref, c.name, false) == 0, "deconv2d_f32 eager 0 errors");

                std::string path = run_l0_single(ctx, [&](ze_command_list_handle_t cl) {
                    return l0::append_conv_transpose2d_f32_l0(ctx, cl, din, dw, c.use_bias ? &db : nullptr, dout_l0, c.p);
                });
                ctx.copy_sync(hout_l0.data(), dout_l0.data, dout_l0.nbytes());
                check_true(compare_vecs(hout_l0, ref, path.c_str(), false) == 0, "deconv2d_f32 L0 0 errors");
            }
        }
    }
    std::printf("  [PASS] Test 3 (3 ConvTranspose1D + 4 ConvTranspose2D configs x BF16/F32 x Eager/L0: 0 errors)\n");
}

void test_pool2d(Context& ctx, DeviceArena& arena) {
    std::printf("[Test 4] Pooling 2D (Max / AvgIncludePad / AvgExcludePad, 2x2s2 + 3x3s2p1 + 5x5s1p2, BF16+F32, Eager+L0)...\n");
    struct Case {
        const char* name;
        int N, C, H, W;
        PoolKind kind;
        int kh, kw, sh, sw, ph, pw;
    };
    const Case cases[] = {
        {"max_2x2s2_fast",     2, 16, 32, 32, PoolKind::Max,           2, 2, 2, 2, 0, 0},
        {"avg_2x2s2_fast",     2, 16, 32, 32, PoolKind::AvgIncludePad, 2, 2, 2, 2, 0, 0},
        {"max_5x5s1p2_sppf",   1, 32, 21, 23, PoolKind::Max,           5, 5, 1, 1, 2, 2},
        {"avg_inc_3x3s2p1",    2, 12, 19, 25, PoolKind::AvgIncludePad, 3, 3, 2, 2, 1, 1},
        {"avg_exc_3x3s2p1",    2, 12, 19, 25, PoolKind::AvgExcludePad, 3, 3, 2, 2, 1, 1},
    };

    for (const auto& c : cases) {
        const int OH = pool_out_dim(c.H, c.kh, c.sh, c.ph);
        const int OW = pool_out_dim(c.W, c.kw, c.sw, c.pw);
        const size_t n_in = static_cast<size_t>(c.N) * c.C * c.H * c.W;
        const size_t n_out = static_cast<size_t>(c.N) * c.C * OH * OW;

        // BF16
        {
            arena.reset();
            std::vector<bf16> hin(n_in), hout_e(n_out), hout_l0(n_out);
            fill_bf16(hin, 1101 + c.H, -2.0f, 2.0f);
            auto ref = ref_pool2d(hin, c.N, c.C, c.H, c.W, c.kind, c.kh, c.kw, c.sh, c.sw, c.ph, c.pw);

            auto din = TensorView::make_4d(arena.allocate(n_in * 2), c.N, c.C, c.H, c.W, DType::BF16);
            auto dout_e = TensorView::make_4d(arena.allocate(n_out * 2), c.N, c.C, OH, OW, DType::BF16);
            auto dout_l0 = TensorView::make_4d(arena.allocate(n_out * 2), c.N, c.C, OH, OW, DType::BF16);
            ctx.copy_sync(din.data, hin.data(), din.nbytes());

            pool2d_bf16(ctx, din, dout_e, c.kind, c.kh, c.kw, c.sh, c.sw, c.ph, c.pw);
            ctx.sync_compute();
            ctx.copy_sync(hout_e.data(), dout_e.data, dout_e.nbytes());
            check_true(compare_vecs(hout_e, ref, c.name, true) == 0, "pool2d_bf16 eager 0 errors");

            std::string path = run_l0_single(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_pool2d_bf16_l0(ctx, cl, din, dout_l0, c.kind, c.kh, c.kw, c.sh, c.sw, c.ph, c.pw);
            });
            ctx.copy_sync(hout_l0.data(), dout_l0.data, dout_l0.nbytes());
            check_true(compare_vecs(hout_l0, ref, path.c_str(), true) == 0, "pool2d_bf16 L0 0 errors");
        }
        // F32
        {
            arena.reset();
            std::vector<float> hin(n_in), hout_e(n_out), hout_l0(n_out);
            fill_f32(hin, 1151 + c.H, -2.0f, 2.0f);
            auto ref = ref_pool2d(hin, c.N, c.C, c.H, c.W, c.kind, c.kh, c.kw, c.sh, c.sw, c.ph, c.pw);

            auto din = TensorView::make_4d(arena.allocate(n_in * 4), c.N, c.C, c.H, c.W, DType::F32);
            auto dout_e = TensorView::make_4d(arena.allocate(n_out * 4), c.N, c.C, OH, OW, DType::F32);
            auto dout_l0 = TensorView::make_4d(arena.allocate(n_out * 4), c.N, c.C, OH, OW, DType::F32);
            ctx.copy_sync(din.data, hin.data(), din.nbytes());

            pool2d_f32(ctx, din, dout_e, c.kind, c.kh, c.kw, c.sh, c.sw, c.ph, c.pw);
            ctx.sync_compute();
            ctx.copy_sync(hout_e.data(), dout_e.data, dout_e.nbytes());
            check_true(compare_vecs(hout_e, ref, c.name, false) == 0, "pool2d_f32 eager 0 errors");

            std::string path = run_l0_single(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_pool2d_f32_l0(ctx, cl, din, dout_l0, c.kind, c.kh, c.kw, c.sh, c.sw, c.ph, c.pw);
            });
            ctx.copy_sync(hout_l0.data(), dout_l0.data, dout_l0.nbytes());
            check_true(compare_vecs(hout_l0, ref, path.c_str(), false) == 0, "pool2d_f32 L0 0 errors");
        }
        // F16
        {
            arena.reset();
            std::vector<f16> hin(n_in), hout_e(n_out), hout_l0(n_out);
            fill_f16(hin, 1181 + c.H, -2.0f, 2.0f);
            auto ref = ref_pool2d(hin, c.N, c.C, c.H, c.W, c.kind, c.kh, c.kw, c.sh, c.sw, c.ph, c.pw);

            auto din = TensorView::make_4d(arena.allocate(n_in * 2), c.N, c.C, c.H, c.W, DType::F16);
            auto dout_e = TensorView::make_4d(arena.allocate(n_out * 2), c.N, c.C, OH, OW, DType::F16);
            auto dout_l0 = TensorView::make_4d(arena.allocate(n_out * 2), c.N, c.C, OH, OW, DType::F16);
            ctx.copy_sync(din.data, hin.data(), din.nbytes());

            pool2d_f16(ctx, din, dout_e, c.kind, c.kh, c.kw, c.sh, c.sw, c.ph, c.pw);
            ctx.sync_compute();
            ctx.copy_sync(hout_e.data(), dout_e.data, dout_e.nbytes());
            check_true(compare_vecs(hout_e, ref, c.name, false) == 0, "pool2d_f16 eager 0 errors");

            std::string path = run_l0_single(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_pool2d_f16_l0(ctx, cl, din, dout_l0, c.kind, c.kh, c.kw, c.sh, c.sw, c.ph, c.pw);
            });
            ctx.copy_sync(hout_l0.data(), dout_l0.data, dout_l0.nbytes());
            check_true(compare_vecs(hout_l0, ref, path.c_str(), false) == 0, "pool2d_f16 L0 0 errors");
        }
    }
    std::printf("  [PASS] Test 4 (5 Pool2D configs x BF16/F32/F16 x Eager/L0: 0 errors)\n");
}

void test_resample2d(Context& ctx, DeviceArena& arena) {
    std::printf("[Test 5] Resample 2D (Nearest 2x+non-int+down / Bilinear align_corners=F+T, BF16+F32, Eager+L0)...\n");
    struct Case {
        const char* name;
        int N, C, H, W, OH, OW;
        ResampleMode mode;
        bool align_corners;
    };
    const Case cases[] = {
        {"nearest_2x_fast",     2, 16, 17, 23, 34, 46, ResampleMode::Nearest,  false},
        {"nearest_nonint",      1, 12,  9, 13, 17, 25, ResampleMode::Nearest,  false},
        {"nearest_down",        2,  8, 24, 24, 12, 12, ResampleMode::Nearest,  false},
        {"bilinear_2x_acF",     2, 16, 16, 20, 32, 40, ResampleMode::Bilinear, false},
        {"bilinear_odd_acF",    1, 12,  7, 11, 19, 27, ResampleMode::Bilinear, false},
        {"bilinear_odd_acT",    2, 12,  7, 11, 19, 27, ResampleMode::Bilinear, true},
    };

    for (const auto& c : cases) {
        const size_t n_in = static_cast<size_t>(c.N) * c.C * c.H * c.W;
        const size_t n_out = static_cast<size_t>(c.N) * c.C * c.OH * c.OW;

        // BF16
        {
            arena.reset();
            std::vector<bf16> hin(n_in), hout_e(n_out), hout_l0(n_out);
            fill_bf16(hin, 1201 + c.OH, -1.0f, 1.0f);
            auto ref = ref_resample2d(hin, c.N, c.C, c.H, c.W, c.OH, c.OW, c.mode, c.align_corners);

            auto din = TensorView::make_4d(arena.allocate(n_in * 2), c.N, c.C, c.H, c.W, DType::BF16);
            auto dout_e = TensorView::make_4d(arena.allocate(n_out * 2), c.N, c.C, c.OH, c.OW, DType::BF16);
            auto dout_l0 = TensorView::make_4d(arena.allocate(n_out * 2), c.N, c.C, c.OH, c.OW, DType::BF16);
            ctx.copy_sync(din.data, hin.data(), din.nbytes());

            resample2d_bf16(ctx, din, dout_e, c.mode, c.align_corners);
            ctx.sync_compute();
            ctx.copy_sync(hout_e.data(), dout_e.data, dout_e.nbytes());
            check_true(compare_vecs(hout_e, ref, c.name, true) == 0, "resample2d_bf16 eager 0 errors");

            std::string path = run_l0_single(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_resample2d_bf16_l0(ctx, cl, din, dout_l0, c.mode, c.align_corners);
            });
            ctx.copy_sync(hout_l0.data(), dout_l0.data, dout_l0.nbytes());
            check_true(compare_vecs(hout_l0, ref, path.c_str(), true) == 0, "resample2d_bf16 L0 0 errors");
        }
        // F32
        {
            arena.reset();
            std::vector<float> hin(n_in), hout_e(n_out), hout_l0(n_out);
            fill_f32(hin, 1251 + c.OH, -1.0f, 1.0f);
            auto ref = ref_resample2d(hin, c.N, c.C, c.H, c.W, c.OH, c.OW, c.mode, c.align_corners);

            auto din = TensorView::make_4d(arena.allocate(n_in * 4), c.N, c.C, c.H, c.W, DType::F32);
            auto dout_e = TensorView::make_4d(arena.allocate(n_out * 4), c.N, c.C, c.OH, c.OW, DType::F32);
            auto dout_l0 = TensorView::make_4d(arena.allocate(n_out * 4), c.N, c.C, c.OH, c.OW, DType::F32);
            ctx.copy_sync(din.data, hin.data(), din.nbytes());

            resample2d_f32(ctx, din, dout_e, c.mode, c.align_corners);
            ctx.sync_compute();
            ctx.copy_sync(hout_e.data(), dout_e.data, dout_e.nbytes());
            check_true(compare_vecs(hout_e, ref, c.name, false) == 0, "resample2d_f32 eager 0 errors");

            std::string path = run_l0_single(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_resample2d_f32_l0(ctx, cl, din, dout_l0, c.mode, c.align_corners);
            });
            ctx.copy_sync(hout_l0.data(), dout_l0.data, dout_l0.nbytes());
            check_true(compare_vecs(hout_l0, ref, path.c_str(), false) == 0, "resample2d_f32 L0 0 errors");
        }
    }
    // Mixed F32 + F16 Resample2D in the same Context across all 4 dispatch paths (regression for F16/F32 registry key collision)
    {
        for (const auto& c : cases) {
            arena.reset();
            const size_t in_n = static_cast<size_t>(c.N) * c.C * c.H * c.W;
            const size_t out_n = static_cast<size_t>(c.N) * c.C * c.OH * c.OW;
            std::vector<float> hin(in_n);
            fill_f32(hin, 8100 + c.OH, -1.0f, 1.0f);
            std::vector<f16> hin_f16(in_n), hout_e(out_n), hout_l0(out_n);
            for (size_t i = 0; i < in_n; ++i) hin_f16[i] = static_cast<f16>(hin[i]);
            auto ref_f16 = ref_resample2d(hin_f16, c.N, c.C, c.H, c.W, c.OH, c.OW, c.mode, c.align_corners);

            auto din_f16 = TensorView::make_4d(arena.allocate(in_n * 2), c.N, c.C, c.H, c.W, DType::F16);
            auto dout_f16_e = TensorView::make_4d(arena.allocate(out_n * 2), c.N, c.C, c.OH, c.OW, DType::F16);
            auto dout_f16_l0 = TensorView::make_4d(arena.allocate(out_n * 2), c.N, c.C, c.OH, c.OW, DType::F16);
            ctx.copy_sync(din_f16.data, hin_f16.data(), din_f16.nbytes());

            resample2d_f16(ctx, din_f16, dout_f16_e, c.mode, c.align_corners);
            ctx.sync_compute();
            ctx.copy_sync(hout_e.data(), dout_f16_e.data, dout_f16_e.nbytes());
            check_true(compare_vecs(hout_e, ref_f16, c.name, true) == 0, "resample2d_f16 eager 0 errors");

            std::string path = run_l0_single(ctx, [&](ze_command_list_handle_t cl) {
                return l0::append_resample2d_f16_l0(ctx, cl, din_f16, dout_f16_l0, c.mode, c.align_corners);
            });
            check_true(path.find("_f16") != std::string::npos, "resample2d_f16 L0 key must use _f16 suffix");
            ctx.copy_sync(hout_l0.data(), dout_f16_l0.data, dout_f16_l0.nbytes());
            check_true(compare_vecs(hout_l0, ref_f16, path.c_str(), true) == 0, "resample2d_f16 L0 0 errors");
        }
    }
    std::printf("  [PASS] Test 5 (6 Resample2D configs x BF16/F32/F16 x Eager/L0: 0 errors)\n");
}

} // namespace

int main() {
    try {
        Context ctx;
        const auto& info = ctx.device_info();
        std::printf("=== Aurex Conv + Pool + Resample Unit Tests ===\n");
        std::printf("Device: %s (EUs=%u)\n", info.name.c_str(), info.num_eus);

        DeviceArena arena(ctx, 128 * 1024 * 1024);

        test_conv2d(ctx, arena);
        test_conv1d(ctx, arena);
        test_conv_transpose(ctx, arena);
        test_pool2d(ctx, arena);
        test_resample2d(ctx, arena);

        // GraphBuilder lowering coverage for remaining 9 conv/pool/resample methods
        {
            aurex::test::TestRunner runner("conv_pool_graph_lowering");
            runner.run_case("GraphBuilder conv1d/conv2d/conv_transpose/pool2d/resample2d", [&]() {
                DeviceArena gb_arena(ctx, 16u << 20);
                // 4D N=1, C=4, H=4, W=4; weight [4, 4, 3, 3]
                aurex::test::ScopedDeviceBuffer<float> d_x4_f32(ctx, 1 * 4 * 4 * 4);
                aurex::test::ScopedDeviceBuffer<float> d_w4_f32(ctx, 4 * 4 * 3 * 3);
                aurex::test::ScopedDeviceBuffer<bf16> d_x4_bf16(ctx, 1 * 4 * 4 * 4);
                aurex::test::ScopedDeviceBuffer<bf16> d_w4_bf16(ctx, 4 * 4 * 3 * 3);
                aurex::test::ScopedDeviceBuffer<float> d_x3_f32(ctx, 1 * 4 * 8);
                aurex::test::ScopedDeviceBuffer<float> d_w3_f32(ctx, 4 * 4 * 3);
                aurex::test::ScopedDeviceBuffer<bf16> d_x3_bf16(ctx, 1 * 4 * 8);
                aurex::test::ScopedDeviceBuffer<bf16> d_w3_bf16(ctx, 4 * 4 * 3);
                aurex::test::ScopedDeviceBuffer<float> d_out_rs_f32(ctx, 1 * 4 * 4 * 4);
                aurex::test::ScopedDeviceBuffer<bf16> d_out_ct2_bf16(ctx, 1 * 4 * 4 * 4);
                aurex::test::ScopedDeviceBuffer<float> d_out_ct2_f32(ctx, 1 * 4 * 4 * 4);
                aurex::test::ScopedDeviceBuffer<bf16> d_out_ct1_bf16(ctx, 1 * 4 * 8);
                aurex::test::ScopedDeviceBuffer<float> d_out_ct1_f32(ctx, 1 * 4 * 8);
                std::vector<float> h_x4_f32(64), h_w4_f32(144), h_x3_f32(32), h_w3_f32(48);
                std::vector<bf16> h_x4_bf16(64), h_w4_bf16(144), h_x3_bf16(32), h_w3_bf16(48);
                fill_f32(h_x4_f32, 701, -0.8f, 0.8f);
                fill_f32(h_w4_f32, 702, -0.3f, 0.3f);
                fill_bf16(h_x4_bf16, 703, -0.8f, 0.8f);
                fill_bf16(h_w4_bf16, 704, -0.3f, 0.3f);
                fill_f32(h_x3_f32, 705, -0.8f, 0.8f);
                fill_f32(h_w3_f32, 706, -0.3f, 0.3f);
                fill_bf16(h_x3_bf16, 707, -0.8f, 0.8f);
                fill_bf16(h_w3_bf16, 708, -0.3f, 0.3f);
                d_x4_f32.upload(h_x4_f32);
                d_w4_f32.upload(h_w4_f32);
                d_x4_bf16.upload(h_x4_bf16);
                d_w4_bf16.upload(h_w4_bf16);
                d_x3_f32.upload(h_x3_f32);
                d_w3_f32.upload(h_w3_f32);
                d_x3_bf16.upload(h_x3_bf16);
                d_w3_bf16.upload(h_w3_bf16);

                GraphBuilder gb(ctx, gb_arena);
                auto x4_f32 = gb.bind_external(TensorView::make_4d(d_x4_f32.data(), 1, 4, 4, 4, DType::F32));
                auto w4_f32 = gb.bind_external(TensorView::make_4d(d_w4_f32.data(), 4, 4, 3, 3, DType::F32));
                auto x4_b16 = gb.bind_external(TensorView::make_4d(d_x4_bf16.data(), 1, 4, 4, 4, DType::BF16));
                auto w4_b16 = gb.bind_external(TensorView::make_4d(d_w4_bf16.data(), 4, 4, 3, 3, DType::BF16));
                auto x3_f32 = gb.bind_external(TensorView::make_3d(d_x3_f32.data(), 1, 4, 8, DType::F32));
                auto w3_f32 = gb.bind_external(TensorView::make_3d(d_w3_f32.data(), 4, 4, 3, DType::F32));
                auto x3_b16 = gb.bind_external(TensorView::make_3d(d_x3_bf16.data(), 1, 4, 8, DType::BF16));
                auto w3_b16 = gb.bind_external(TensorView::make_3d(d_w3_bf16.data(), 4, 4, 3, DType::BF16));

                Conv2dParams c2p{}; c2p.pad_h = 1; c2p.pad_w = 1;
                Pool2dParams p2p{}; p2p.kh = 2; p2p.kw = 2; p2p.stride_h = 2; p2p.stride_w = 2;
                Conv1dParams c1p{}; c1p.pad_left = 1; c1p.pad_right = 1;
                ConvTranspose1dParams ct1p{}; ct1p.pad = 1;
                ConvTranspose2dParams ct2p{}; ct2p.pad_h = 1; ct2p.pad_w = 1;

                auto y_c2 = gb.conv2d_f32(x4_f32, w4_f32, {}, c2p);
                auto y_p2 = gb.pool2d_f32(y_c2, p2p);
                gb.resample2d_f32(y_p2, 4, 4, ResampleMode::Nearest, false,
                                  gb.bind_external(TensorView::make_4d(d_out_rs_f32.data(), 1, 4, 4, 4, DType::F32)));

                auto y_c1_b = gb.conv1d_bf16(x3_b16, w3_b16, {}, c1p);
                gb.conv_transpose1d_bf16(y_c1_b, w3_b16, {}, ct1p,
                                         gb.bind_external(TensorView::make_3d(d_out_ct1_bf16.data(), 1, 4, 8, DType::BF16)));
                auto y_c1_f = gb.conv1d_f32(x3_f32, w3_f32, {}, c1p);
                gb.conv_transpose1d_f32(y_c1_f, w3_f32, {}, ct1p,
                                        gb.bind_external(TensorView::make_3d(d_out_ct1_f32.data(), 1, 4, 8, DType::F32)));
                gb.conv_transpose2d_bf16(x4_b16, w4_b16, {}, ct2p,
                                         gb.bind_external(TensorView::make_4d(d_out_ct2_bf16.data(), 1, 4, 4, 4, DType::BF16)));
                gb.conv_transpose2d_f32(x4_f32, w4_f32, {}, ct2p,
                                        gb.bind_external(TensorView::make_4d(d_out_ct2_f32.data(), 1, 4, 4, 4, DType::F32)));

                ExecutableGraph g = gb.compile(false, false);
                g.replay(true);
                auto h_rs = d_out_rs_f32.download();
                auto h_ct1b = d_out_ct1_bf16.download();
                auto h_ct1f = d_out_ct1_f32.download();
                auto h_ct2b = d_out_ct2_bf16.download();
                auto h_ct2f = d_out_ct2_f32.download();

                // CPU reference: conv2d_f32 -> pool2d_f32 -> resample2d_f32
                auto ref_c2 = ref_conv2d(h_x4_f32, h_w4_f32, static_cast<const std::vector<float>*>(nullptr),
                                         1, 4, 4, 4, 4, 3, 3, c2p);
                std::vector<float> ref_c2_f(ref_c2.begin(), ref_c2.end());
                auto ref_p2 = ref_pool2d(ref_c2_f, 1, 4, 4, 4, p2p.kind, p2p.kh, p2p.kw,
                                         p2p.stride_h, p2p.stride_w, p2p.pad_h, p2p.pad_w);
                std::vector<float> ref_p2_f(ref_p2.begin(), ref_p2.end());
                auto ref_rs = ref_resample2d(ref_p2_f, 1, 4, 2, 2, 4, 4, ResampleMode::Nearest, false);

                // CPU reference: conv1d_bf16 -> conv_transpose1d_bf16
                auto ref_c1b = ref_conv1d(h_x3_bf16, h_w3_bf16, static_cast<const std::vector<bf16>*>(nullptr),
                                          1, 4, 8, 4, 3, c1p);
                std::vector<bf16> ref_c1b_q(ref_c1b.size());
                for (size_t i = 0; i < ref_c1b.size(); ++i) ref_c1b_q[i] = bf16(static_cast<float>(ref_c1b[i]));
                auto ref_ct1b = ref_conv_transpose1d(ref_c1b_q, h_w3_bf16, static_cast<const std::vector<bf16>*>(nullptr),
                                                     1, 4, 8, 4, 3, ct1p);

                // CPU reference: conv1d_f32 -> conv_transpose1d_f32
                auto ref_c1f = ref_conv1d(h_x3_f32, h_w3_f32, static_cast<const std::vector<float>*>(nullptr),
                                          1, 4, 8, 4, 3, c1p);
                std::vector<float> ref_c1f_f(ref_c1f.begin(), ref_c1f.end());
                auto ref_ct1f = ref_conv_transpose1d(ref_c1f_f, h_w3_f32, static_cast<const std::vector<float>*>(nullptr),
                                                     1, 4, 8, 4, 3, ct1p);

                // CPU reference: conv_transpose2d_bf16 & conv_transpose2d_f32
                auto ref_ct2b = ref_conv_transpose2d(h_x4_bf16, h_w4_bf16, static_cast<const std::vector<bf16>*>(nullptr),
                                                     1, 4, 4, 4, 4, 3, 3, ct2p);
                auto ref_ct2f = ref_conv_transpose2d(h_x4_f32, h_w4_f32, static_cast<const std::vector<float>*>(nullptr),
                                                     1, 4, 4, 4, 4, 3, 3, ct2p);

                runner.check(compare_vecs(h_rs, ref_rs, "gb_conv2d_pool2d_resample2d_f32", false) == 0,
                             "conv2d_f32->pool2d_f32->resample2d_f32 reference");
                runner.check(compare_vecs(h_ct1b, ref_ct1b, "gb_conv1d_ct1d_bf16", true) == 0,
                             "conv1d_bf16->conv_transpose1d_bf16 reference");
                runner.check(compare_vecs(h_ct1f, ref_ct1f, "gb_conv1d_ct1d_f32", false) == 0,
                             "conv1d_f32->conv_transpose1d_f32 reference");
                runner.check(compare_vecs(h_ct2b, ref_ct2b, "gb_ct2d_bf16", true) == 0,
                             "conv_transpose2d_bf16 reference");
                runner.check(compare_vecs(h_ct2f, ref_ct2f, "gb_ct2d_f32", false) == 0,
                             "conv_transpose2d_f32 reference");
            });
            if (runner.summarize() != 0) return 1;
        }

        std::printf("\n=== Kernel Hardware Diagnostics ===\n");
        ctx.dump_kernel_diagnostics();
        std::printf("\n=== ALL CONV-POOL-RESAMPLE TESTS PASSED (0 ERRORS) ===\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
