#include "aurex/ops_eltwise_ext.hpp"
#include "internal/kernel_registry.hpp"

#include <cmath>
#include <cstdint>
#include <string>

namespace aurex {

namespace {

constexpr int kEltwiseWg = 128;
constexpr uint32_t kEltwiseWgU32 = 128u;

// --- Stateless Unary Functors ---
struct GeluTanhOp {
    static inline float apply(float x) {
        // Exact identity: 0.5*x*(1+tanh(z)) == x / (1 + exp(-2*z)) using 1 hardware EM exp!
        constexpr float kTwoSqrt2OverPi = 1.5957691216057308f;
        const float arg = sycl::fmin(-kTwoSqrt2OverPi * (x + 0.044715f * x * x * x), 88.0f);
        return x / (1.0f + sycl::exp(arg));
    }
};

struct GeluErfOp {
    static inline float apply(float x) {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        return 0.5f * x * (1.0f + sycl::erf(x * kInvSqrt2));
    }
};

struct ReluOp {
    static inline float apply(float x) { return sycl::fmax(x, 0.0f); }
};

struct SigmoidOp {
    static inline float apply(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
};

struct TanhOp {
    static inline float apply(float x) {
        // Overflow-free single-exp tanh with exact Taylor near 0 (<2e-7 FP32 error).
        const float a = sycl::fabs(x);
        const float e = sycl::exp(-2.0f * a);
        const float r = sycl::copysign((1.0f - e) / (1.0f + e), x);
        return (a < 0.02f) ? (x - x * x * x * 0.33333334f) : r;
    }
};

struct ExpOp {
    static inline float apply(float x) { return sycl::exp(x); }
};

struct LogOp {
    static inline float apply(float x) { return sycl::log(x); }
};

struct SqrtOp {
    static inline float apply(float x) { return sycl::sqrt(x); }
};

struct RsqrtOp {
    static inline float apply(float x) { return sycl::rsqrt(x); }
};

struct AbsOp {
    static inline float apply(float x) { return sycl::fabs(x); }
};

struct NegOp {
    static inline float apply(float x) { return -x; }
};

// --- Two-Parameter Unary Functors ---
struct ClampOp {
    static inline float apply(float x, float lo, float hi) {
        return sycl::fmin(sycl::fmax(x, lo), hi);
    }
};

struct ScaleOp {
    static inline float apply(float x, float alpha, float beta) {
        return sycl::fma(x, alpha, beta);
    }
};

// --- Binary Functors ---
struct SubOp {
    static inline float apply(float a, float b) { return a - b; }
};

struct DivOp {
    static inline float apply(float a, float b) { return a / b; }
};

struct MaxOp {
    static inline float apply(float a, float b) { return sycl::fmax(a, b); }
};

struct MinOp {
    static inline float apply(float a, float b) { return sycl::fmin(a, b); }
};

// =========================================================================
// Vectorized Unary Kernels (WG=128, SG=16, vec<bf16,8> / vec<float,4>,
// zero private memory, zero spill, 100% live ABI args, odd-tail safe)
// =========================================================================

template <typename Op>
struct UnaryBf16Kernel {
    const bf16* x;
    bf16* out;
    int total;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int base = static_cast<int>(it.get_global_linear_id()) * 8;
        if (base >= total) return;
        const bool aligned16 =
            (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
        if (aligned16 && base + 8 <= total) {
            const auto vx = *reinterpret_cast<const sycl::vec<bf16, 8>*>(x + base);
            const sycl::vec<float, 8> vf = vx.template convert<float>();
            const sycl::vec<float, 8> vo(
                Op::apply(vf.s0()), Op::apply(vf.s1()), Op::apply(vf.s2()), Op::apply(vf.s3()),
                Op::apply(vf.s4()), Op::apply(vf.s5()), Op::apply(vf.s6()), Op::apply(vf.s7()));
            *reinterpret_cast<sycl::vec<bf16, 8>*>(out + base) = vo.template convert<bf16>();
        } else {
            const int end = (base + 8 < total) ? (base + 8) : total;
            for (int i = base; i < end; ++i) {
                out[i] = bf16(Op::apply(static_cast<float>(x[i])));
            }
        }
    }
};

template <typename Op>
struct UnaryF32Kernel {
    const float* x;
    float* out;
    int total;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int base = static_cast<int>(it.get_global_linear_id()) * 4;
        if (base >= total) return;
        const bool aligned16 =
            (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
        if (aligned16 && base + 4 <= total) {
            const auto vx = *reinterpret_cast<const sycl::vec<float, 4>*>(x + base);
            const sycl::vec<float, 4> vo(
                Op::apply(vx.x()), Op::apply(vx.y()), Op::apply(vx.z()), Op::apply(vx.w()));
            *reinterpret_cast<sycl::vec<float, 4>*>(out + base) = vo;
        } else {
            const int end = (base + 4 < total) ? (base + 4) : total;
            for (int i = base; i < end; ++i) {
                out[i] = Op::apply(x[i]);
            }
        }
    }
};

template <typename Op>
struct UnaryParam2Bf16Kernel {
    const bf16* x;
    bf16* out;
    int total;
    float p0;
    float p1;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int base = static_cast<int>(it.get_global_linear_id()) * 8;
        if (base >= total) return;
        const bool aligned16 =
            (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
        if (aligned16 && base + 8 <= total) {
            const auto vx = *reinterpret_cast<const sycl::vec<bf16, 8>*>(x + base);
            const sycl::vec<float, 8> vf = vx.template convert<float>();
            const sycl::vec<float, 8> vo(
                Op::apply(vf.s0(), p0, p1), Op::apply(vf.s1(), p0, p1),
                Op::apply(vf.s2(), p0, p1), Op::apply(vf.s3(), p0, p1),
                Op::apply(vf.s4(), p0, p1), Op::apply(vf.s5(), p0, p1),
                Op::apply(vf.s6(), p0, p1), Op::apply(vf.s7(), p0, p1));
            *reinterpret_cast<sycl::vec<bf16, 8>*>(out + base) = vo.template convert<bf16>();
        } else {
            const int end = (base + 8 < total) ? (base + 8) : total;
            for (int i = base; i < end; ++i) {
                out[i] = bf16(Op::apply(static_cast<float>(x[i]), p0, p1));
            }
        }
    }
};

template <typename Op>
struct UnaryParam2F32Kernel {
    const float* x;
    float* out;
    int total;
    float p0;
    float p1;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int base = static_cast<int>(it.get_global_linear_id()) * 4;
        if (base >= total) return;
        const bool aligned16 =
            (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
        if (aligned16 && base + 4 <= total) {
            const auto vx = *reinterpret_cast<const sycl::vec<float, 4>*>(x + base);
            const sycl::vec<float, 4> vo(
                Op::apply(vx.x(), p0, p1), Op::apply(vx.y(), p0, p1),
                Op::apply(vx.z(), p0, p1), Op::apply(vx.w(), p0, p1));
            *reinterpret_cast<sycl::vec<float, 4>*>(out + base) = vo;
        } else {
            const int end = (base + 4 < total) ? (base + 4) : total;
            for (int i = base; i < end; ++i) {
                out[i] = Op::apply(x[i], p0, p1);
            }
        }
    }
};

// =========================================================================
// Vectorized Binary Kernels (Same-Shape Elementwise & 1D Last-Dim Broadcast)
// =========================================================================

template <typename Op>
struct BinaryElemBf16Kernel {
    const bf16* a;
    const bf16* b;
    bf16* out;
    int total;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int base = static_cast<int>(it.get_global_linear_id()) * 8;
        if (base >= total) return;
        const bool aligned16 =
            (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
               reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
        if (aligned16 && base + 8 <= total) {
            const auto va = (*reinterpret_cast<const sycl::vec<bf16, 8>*>(a + base)).template convert<float>();
            const auto vb = (*reinterpret_cast<const sycl::vec<bf16, 8>*>(b + base)).template convert<float>();
            const sycl::vec<float, 8> vo(
                Op::apply(va.s0(), vb.s0()), Op::apply(va.s1(), vb.s1()),
                Op::apply(va.s2(), vb.s2()), Op::apply(va.s3(), vb.s3()),
                Op::apply(va.s4(), vb.s4()), Op::apply(va.s5(), vb.s5()),
                Op::apply(va.s6(), vb.s6()), Op::apply(va.s7(), vb.s7()));
            *reinterpret_cast<sycl::vec<bf16, 8>*>(out + base) = vo.template convert<bf16>();
        } else {
            const int end = (base + 8 < total) ? (base + 8) : total;
            for (int i = base; i < end; ++i) {
                out[i] = bf16(Op::apply(static_cast<float>(a[i]), static_cast<float>(b[i])));
            }
        }
    }
};

template <typename Op>
struct BinaryElemF32Kernel {
    const float* a;
    const float* b;
    float* out;
    int total;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int base = static_cast<int>(it.get_global_linear_id()) * 4;
        if (base >= total) return;
        const bool aligned16 =
            (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
               reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
        if (aligned16 && base + 4 <= total) {
            const auto va = *reinterpret_cast<const sycl::vec<float, 4>*>(a + base);
            const auto vb = *reinterpret_cast<const sycl::vec<float, 4>*>(b + base);
            const sycl::vec<float, 4> vo(
                Op::apply(va.x(), vb.x()), Op::apply(va.y(), vb.y()),
                Op::apply(va.z(), vb.z()), Op::apply(va.w(), vb.w()));
            *reinterpret_cast<sycl::vec<float, 4>*>(out + base) = vo;
        } else {
            const int end = (base + 4 < total) ? (base + 4) : total;
            for (int i = base; i < end; ++i) {
                out[i] = Op::apply(a[i], b[i]);
            }
        }
    }
};

// Right-side 1D last-dim broadcast: out[i] = op(a[i], b[i % cols])
template <typename Op>
struct BinaryBcastRightBf16Kernel {
    const bf16* a;
    const bf16* b;
    bf16* out;
    int total;
    int cols;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int base = static_cast<int>(it.get_global_linear_id()) * 8;
        if (base >= total) return;
        const bool aligned16 =
            ((cols & 7) == 0) &&
            (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
               reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
        if (aligned16 && base + 8 <= total) {
            const int col = base % cols;
            const auto va = (*reinterpret_cast<const sycl::vec<bf16, 8>*>(a + base)).template convert<float>();
            const auto vb = (*reinterpret_cast<const sycl::vec<bf16, 8>*>(b + col)).template convert<float>();
            const sycl::vec<float, 8> vo(
                Op::apply(va.s0(), vb.s0()), Op::apply(va.s1(), vb.s1()),
                Op::apply(va.s2(), vb.s2()), Op::apply(va.s3(), vb.s3()),
                Op::apply(va.s4(), vb.s4()), Op::apply(va.s5(), vb.s5()),
                Op::apply(va.s6(), vb.s6()), Op::apply(va.s7(), vb.s7()));
            *reinterpret_cast<sycl::vec<bf16, 8>*>(out + base) = vo.template convert<bf16>();
        } else {
            const int end = (base + 8 < total) ? (base + 8) : total;
            for (int i = base; i < end; ++i) {
                out[i] = bf16(Op::apply(static_cast<float>(a[i]), static_cast<float>(b[i % cols])));
            }
        }
    }
};

template <typename Op>
struct BinaryBcastRightF32Kernel {
    const float* a;
    const float* b;
    float* out;
    int total;
    int cols;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int base = static_cast<int>(it.get_global_linear_id()) * 4;
        if (base >= total) return;
        const bool aligned16 =
            ((cols & 3) == 0) &&
            (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
               reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
        if (aligned16 && base + 4 <= total) {
            const int col = base % cols;
            const auto va = *reinterpret_cast<const sycl::vec<float, 4>*>(a + base);
            const auto vb = *reinterpret_cast<const sycl::vec<float, 4>*>(b + col);
            const sycl::vec<float, 4> vo(
                Op::apply(va.x(), vb.x()), Op::apply(va.y(), vb.y()),
                Op::apply(va.z(), vb.z()), Op::apply(va.w(), vb.w()));
            *reinterpret_cast<sycl::vec<float, 4>*>(out + base) = vo;
        } else {
            const int end = (base + 4 < total) ? (base + 4) : total;
            for (int i = base; i < end; ++i) {
                out[i] = Op::apply(a[i], b[i % cols]);
            }
        }
    }
};

// Left-side 1D last-dim broadcast: out[i] = op(a[i % cols], b[i])
template <typename Op>
struct BinaryBcastLeftBf16Kernel {
    const bf16* a;
    const bf16* b;
    bf16* out;
    int total;
    int cols;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int base = static_cast<int>(it.get_global_linear_id()) * 8;
        if (base >= total) return;
        const bool aligned16 =
            ((cols & 7) == 0) &&
            (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
               reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
        if (aligned16 && base + 8 <= total) {
            const int col = base % cols;
            const auto va = (*reinterpret_cast<const sycl::vec<bf16, 8>*>(a + col)).template convert<float>();
            const auto vb = (*reinterpret_cast<const sycl::vec<bf16, 8>*>(b + base)).template convert<float>();
            const sycl::vec<float, 8> vo(
                Op::apply(va.s0(), vb.s0()), Op::apply(va.s1(), vb.s1()),
                Op::apply(va.s2(), vb.s2()), Op::apply(va.s3(), vb.s3()),
                Op::apply(va.s4(), vb.s4()), Op::apply(va.s5(), vb.s5()),
                Op::apply(va.s6(), vb.s6()), Op::apply(va.s7(), vb.s7()));
            *reinterpret_cast<sycl::vec<bf16, 8>*>(out + base) = vo.template convert<bf16>();
        } else {
            const int end = (base + 8 < total) ? (base + 8) : total;
            for (int i = base; i < end; ++i) {
                out[i] = bf16(Op::apply(static_cast<float>(a[i % cols]), static_cast<float>(b[i])));
            }
        }
    }
};

template <typename Op>
struct BinaryBcastLeftF32Kernel {
    const float* a;
    const float* b;
    float* out;
    int total;
    int cols;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int base = static_cast<int>(it.get_global_linear_id()) * 4;
        if (base >= total) return;
        const bool aligned16 =
            ((cols & 3) == 0) &&
            (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
               reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
        if (aligned16 && base + 4 <= total) {
            const int col = base % cols;
            const auto va = *reinterpret_cast<const sycl::vec<float, 4>*>(a + col);
            const auto vb = *reinterpret_cast<const sycl::vec<float, 4>*>(b + base);
            const sycl::vec<float, 4> vo(
                Op::apply(va.x(), vb.x()), Op::apply(va.y(), vb.y()),
                Op::apply(va.z(), vb.z()), Op::apply(va.w(), vb.w()));
            *reinterpret_cast<sycl::vec<float, 4>*>(out + base) = vo;
        } else {
            const int end = (base + 4 < total) ? (base + 4) : total;
            for (int i = base; i < end; ++i) {
                out[i] = Op::apply(a[i % cols], b[i]);
            }
        }
    }
};

// =========================================================================
// Validation & Dispatch Helpers
// =========================================================================

void validate_unary(const TensorView& x, const TensorView& out, DType dt, const char* name) {
    if (!x.valid() || !out.valid() || x.dtype != dt || out.dtype != dt ||
        x.numel() != out.numel()) {
        throw AurexException(std::string(name) + ": invalid tensor arguments or mismatched dtype/size");
    }
}

enum class BinaryMode { SameShape, BroadcastRight, BroadcastLeft };

BinaryMode validate_binary(const TensorView& a, const TensorView& b, const TensorView& out,
                           DType dt, const char* name, int& out_total, int& out_cols) {
    if (!a.valid() || !b.valid() || !out.valid() ||
        a.dtype != dt || b.dtype != dt || out.dtype != dt) {
        throw AurexException(std::string(name) + ": invalid tensor arguments or mismatched dtype");
    }
    const int64_t na = a.numel();
    const int64_t nb = b.numel();
    const int64_t no = out.numel();
    if (na == nb && na == no) {
        out_total = static_cast<int>(no);
        out_cols = static_cast<int>(a.shape[a.ndim - 1]);
        return BinaryMode::SameShape;
    }
    if (na == no && a.ndim >= 2) {
        const int64_t cols = a.shape[a.ndim - 1];
        if (nb == cols) {
            out_total = static_cast<int>(no);
            out_cols = static_cast<int>(cols);
            return BinaryMode::BroadcastRight;
        }
    }
    if (nb == no && b.ndim >= 2) {
        const int64_t cols = b.shape[b.ndim - 1];
        if (na == cols) {
            out_total = static_cast<int>(no);
            out_cols = static_cast<int>(cols);
            return BinaryMode::BroadcastLeft;
        }
    }
    throw AurexException(std::string(name) +
                         ": unsupported binary shape (requires same-shape or 1D last-dim broadcast)");
}

inline uint32_t calc_wgs(int total, int vec_width) noexcept {
    const int items = (total + vec_width - 1) / vec_width;
    return static_cast<uint32_t>((items + kEltwiseWg - 1) / kEltwiseWg);
}

// --- Eager Dispatch Templates ---

template <typename Op>
void launch_unary_bf16_eager(Context& ctx, const TensorView& x, const TensorView& out,
                             const char* name) {
    validate_unary(x, out, DType::BF16, name);
    const int total = static_cast<int>(x.numel());
    const uint32_t wgs = calc_wgs(total, 8);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kEltwiseWg),
                          sycl::range<1>(kEltwiseWg)),
        UnaryBf16Kernel<Op>{x.ptr<bf16>(), out.ptr<bf16>(), total});
}

template <typename Op>
void launch_unary_f32_eager(Context& ctx, const TensorView& x, const TensorView& out,
                            const char* name) {
    validate_unary(x, out, DType::F32, name);
    const int total = static_cast<int>(x.numel());
    const uint32_t wgs = calc_wgs(total, 4);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kEltwiseWg),
                          sycl::range<1>(kEltwiseWg)),
        UnaryF32Kernel<Op>{x.ptr<float>(), out.ptr<float>(), total});
}

template <typename Op>
void launch_unary_p2_bf16_eager(Context& ctx, const TensorView& x, float p0, float p1,
                                const TensorView& out, const char* name) {
    validate_unary(x, out, DType::BF16, name);
    const int total = static_cast<int>(x.numel());
    const uint32_t wgs = calc_wgs(total, 8);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kEltwiseWg),
                          sycl::range<1>(kEltwiseWg)),
        UnaryParam2Bf16Kernel<Op>{x.ptr<bf16>(), out.ptr<bf16>(), total, p0, p1});
}

template <typename Op>
void launch_unary_p2_f32_eager(Context& ctx, const TensorView& x, float p0, float p1,
                               const TensorView& out, const char* name) {
    validate_unary(x, out, DType::F32, name);
    const int total = static_cast<int>(x.numel());
    const uint32_t wgs = calc_wgs(total, 4);
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kEltwiseWg),
                          sycl::range<1>(kEltwiseWg)),
        UnaryParam2F32Kernel<Op>{x.ptr<float>(), out.ptr<float>(), total, p0, p1});
}

template <typename Op>
void launch_binary_bf16_eager(Context& ctx, const TensorView& a, const TensorView& b,
                              const TensorView& out, const char* name) {
    int total = 0, cols = 0;
    const BinaryMode mode = validate_binary(a, b, out, DType::BF16, name, total, cols);
    const uint32_t wgs = calc_wgs(total, 8);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kEltwiseWg),
                                 sycl::range<1>(kEltwiseWg));
    if (mode == BinaryMode::SameShape) {
        ctx.sycl_queue().parallel_for(
            ndr, BinaryElemBf16Kernel<Op>{a.ptr<bf16>(), b.ptr<bf16>(), out.ptr<bf16>(), total});
    } else if (mode == BinaryMode::BroadcastRight) {
        ctx.sycl_queue().parallel_for(
            ndr, BinaryBcastRightBf16Kernel<Op>{a.ptr<bf16>(), b.ptr<bf16>(), out.ptr<bf16>(),
                                                total, cols});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, BinaryBcastLeftBf16Kernel<Op>{a.ptr<bf16>(), b.ptr<bf16>(), out.ptr<bf16>(),
                                               total, cols});
    }
}

template <typename Op>
void launch_binary_f32_eager(Context& ctx, const TensorView& a, const TensorView& b,
                             const TensorView& out, const char* name) {
    int total = 0, cols = 0;
    const BinaryMode mode = validate_binary(a, b, out, DType::F32, name, total, cols);
    const uint32_t wgs = calc_wgs(total, 4);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kEltwiseWg),
                                 sycl::range<1>(kEltwiseWg));
    if (mode == BinaryMode::SameShape) {
        ctx.sycl_queue().parallel_for(
            ndr, BinaryElemF32Kernel<Op>{a.ptr<float>(), b.ptr<float>(), out.ptr<float>(), total});
    } else if (mode == BinaryMode::BroadcastRight) {
        ctx.sycl_queue().parallel_for(
            ndr, BinaryBcastRightF32Kernel<Op>{a.ptr<float>(), b.ptr<float>(), out.ptr<float>(),
                                               total, cols});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, BinaryBcastLeftF32Kernel<Op>{a.ptr<float>(), b.ptr<float>(), out.ptr<float>(),
                                              total, cols});
    }
}

// --- Level Zero Regular Command List Emitter Templates ---

template <typename Op>
std::string append_unary_bf16_l0_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                      const TensorView& x, const TensorView& out,
                                      const char* key) {
    validate_unary(x, out, DType::BF16, key);
    const bf16* xp = x.ptr<bf16>();
    bf16* op = out.ptr<bf16>();
    const int total = static_cast<int>(x.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<UnaryBf16Kernel<Op>>(ctx, key, 3).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "unary_bf16 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "unary_bf16 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(total), &total), "unary_bf16 arg2");
    const uint32_t wgs = calc_wgs(total, 8);
    ze_check(zeKernelSetGroupSize(zk, kEltwiseWgU32, 1, 1), "setGroupSize(unary_bf16)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(unary_bf16)");
    return key;
}

template <typename Op>
std::string append_unary_f32_l0_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                     const TensorView& x, const TensorView& out,
                                     const char* key) {
    validate_unary(x, out, DType::F32, key);
    const float* xp = x.ptr<float>();
    float* op = out.ptr<float>();
    const int total = static_cast<int>(x.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<UnaryF32Kernel<Op>>(ctx, key, 3).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "unary_f32 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "unary_f32 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(total), &total), "unary_f32 arg2");
    const uint32_t wgs = calc_wgs(total, 4);
    ze_check(zeKernelSetGroupSize(zk, kEltwiseWgU32, 1, 1), "setGroupSize(unary_f32)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(unary_f32)");
    return key;
}

template <typename Op>
std::string append_unary_p2_bf16_l0_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                         const TensorView& x, float p0, float p1,
                                         const TensorView& out, const char* key) {
    validate_unary(x, out, DType::BF16, key);
    const bf16* xp = x.ptr<bf16>();
    bf16* op = out.ptr<bf16>();
    const int total = static_cast<int>(x.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<UnaryParam2Bf16Kernel<Op>>(ctx, key, 5).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "unary_p2_bf16 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "unary_p2_bf16 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(total), &total), "unary_p2_bf16 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(p0), &p0), "unary_p2_bf16 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(p1), &p1), "unary_p2_bf16 arg4");
    const uint32_t wgs = calc_wgs(total, 8);
    ze_check(zeKernelSetGroupSize(zk, kEltwiseWgU32, 1, 1), "setGroupSize(unary_p2_bf16)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(unary_p2_bf16)");
    return key;
}

template <typename Op>
std::string append_unary_p2_f32_l0_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                        const TensorView& x, float p0, float p1,
                                        const TensorView& out, const char* key) {
    validate_unary(x, out, DType::F32, key);
    const float* xp = x.ptr<float>();
    float* op = out.ptr<float>();
    const int total = static_cast<int>(x.numel());
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<UnaryParam2F32Kernel<Op>>(ctx, key, 5).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(xp), &xp), "unary_p2_f32 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(op), &op), "unary_p2_f32 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(total), &total), "unary_p2_f32 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(p0), &p0), "unary_p2_f32 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(p1), &p1), "unary_p2_f32 arg4");
    const uint32_t wgs = calc_wgs(total, 4);
    ze_check(zeKernelSetGroupSize(zk, kEltwiseWgU32, 1, 1), "setGroupSize(unary_p2_f32)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(unary_p2_f32)");
    return key;
}

template <typename Op>
std::string append_binary_bf16_l0_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& a, const TensorView& b,
                                       const TensorView& out, const char* base_key) {
    int total = 0, cols = 0;
    const BinaryMode mode = validate_binary(a, b, out, DType::BF16, base_key, total, cols);
    const bf16* ap = a.ptr<bf16>();
    const bf16* bp = b.ptr<bf16>();
    bf16* op = out.ptr<bf16>();
    const uint32_t wgs = calc_wgs(total, 8);
    ze_group_count_t d{wgs, 1, 1};

    if (mode == BinaryMode::SameShape) {
        const std::string key = base_key;
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<BinaryElemBf16Kernel<Op>>(ctx, key, 4).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "bin_bf16 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "bin_bf16 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "bin_bf16 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(total), &total), "bin_bf16 arg3");
        ze_check(zeKernelSetGroupSize(zk, kEltwiseWgU32, 1, 1), "setGroupSize(bin_bf16)");
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(bin_bf16)");
        return key;
    }
    if (mode == BinaryMode::BroadcastRight) {
        const std::string key = std::string(base_key) + "_bcast_r";
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<BinaryBcastRightBf16Kernel<Op>>(ctx, key, 5).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "bin_br_bf16 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "bin_br_bf16 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "bin_br_bf16 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(total), &total), "bin_br_bf16 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cols), &cols), "bin_br_bf16 arg4");
        ze_check(zeKernelSetGroupSize(zk, kEltwiseWgU32, 1, 1), "setGroupSize(bin_br_bf16)");
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(bin_br_bf16)");
        return key;
    }
    const std::string key = std::string(base_key) + "_bcast_l";
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<BinaryBcastLeftBf16Kernel<Op>>(ctx, key, 5).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "bin_bl_bf16 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "bin_bl_bf16 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "bin_bl_bf16 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(total), &total), "bin_bl_bf16 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cols), &cols), "bin_bl_bf16 arg4");
    ze_check(zeKernelSetGroupSize(zk, kEltwiseWgU32, 1, 1), "setGroupSize(bin_bl_bf16)");
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(bin_bl_bf16)");
    return key;
}

template <typename Op>
std::string append_binary_f32_l0_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                                      const TensorView& a, const TensorView& b,
                                      const TensorView& out, const char* base_key) {
    int total = 0, cols = 0;
    const BinaryMode mode = validate_binary(a, b, out, DType::F32, base_key, total, cols);
    const float* ap = a.ptr<float>();
    const float* bp = b.ptr<float>();
    float* op = out.ptr<float>();
    const uint32_t wgs = calc_wgs(total, 4);
    ze_group_count_t d{wgs, 1, 1};

    if (mode == BinaryMode::SameShape) {
        const std::string key = base_key;
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<BinaryElemF32Kernel<Op>>(ctx, key, 4).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "bin_f32 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "bin_f32 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "bin_f32 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(total), &total), "bin_f32 arg3");
        ze_check(zeKernelSetGroupSize(zk, kEltwiseWgU32, 1, 1), "setGroupSize(bin_f32)");
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(bin_f32)");
        return key;
    }
    if (mode == BinaryMode::BroadcastRight) {
        const std::string key = std::string(base_key) + "_bcast_r";
        ze_kernel_handle_t zk =
            ctx.kernel_registry().get_or_load<BinaryBcastRightF32Kernel<Op>>(ctx, key, 5).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "bin_br_f32 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "bin_br_f32 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "bin_br_f32 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(total), &total), "bin_br_f32 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cols), &cols), "bin_br_f32 arg4");
        ze_check(zeKernelSetGroupSize(zk, kEltwiseWgU32, 1, 1), "setGroupSize(bin_br_f32)");
        ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
                 "append(bin_br_f32)");
        return key;
    }
    const std::string key = std::string(base_key) + "_bcast_l";
    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<BinaryBcastLeftF32Kernel<Op>>(ctx, key, 5).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(ap), &ap), "bin_bl_f32 arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(bp), &bp), "bin_bl_f32 arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(op), &op), "bin_bl_f32 arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(total), &total), "bin_bl_f32 arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(cols), &cols), "bin_bl_f32 arg4");
    ze_check(zeKernelSetGroupSize(zk, kEltwiseWgU32, 1, 1), "setGroupSize(bin_bl_f32)");
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(bin_bl_f32)");
    return key;
}

} // namespace

// =========================================================================
// Public Eager APIs
// =========================================================================

void gelu_bf16(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_bf16_eager<GeluTanhOp>(ctx, x, out, "gelu_bf16");
}
void gelu_erf_bf16(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_bf16_eager<GeluErfOp>(ctx, x, out, "gelu_erf_bf16");
}
void gelu_erf_f32(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_f32_eager<GeluErfOp>(ctx, x, out, "gelu_erf_f32");
}

void relu_bf16(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_bf16_eager<ReluOp>(ctx, x, out, "relu_bf16");
}
void relu_f32(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_f32_eager<ReluOp>(ctx, x, out, "relu_f32");
}

void sigmoid_bf16(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_bf16_eager<SigmoidOp>(ctx, x, out, "sigmoid_bf16");
}
void sigmoid_f32(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_f32_eager<SigmoidOp>(ctx, x, out, "sigmoid_f32");
}

void tanh_bf16(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_bf16_eager<TanhOp>(ctx, x, out, "tanh_bf16");
}
void tanh_f32(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_f32_eager<TanhOp>(ctx, x, out, "tanh_f32");
}

void exp_bf16(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_bf16_eager<ExpOp>(ctx, x, out, "exp_bf16");
}
void exp_f32(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_f32_eager<ExpOp>(ctx, x, out, "exp_f32");
}

void log_bf16(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_bf16_eager<LogOp>(ctx, x, out, "log_bf16");
}
void log_f32(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_f32_eager<LogOp>(ctx, x, out, "log_f32");
}

void sqrt_bf16(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_bf16_eager<SqrtOp>(ctx, x, out, "sqrt_bf16");
}
void sqrt_f32(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_f32_eager<SqrtOp>(ctx, x, out, "sqrt_f32");
}

void rsqrt_bf16(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_bf16_eager<RsqrtOp>(ctx, x, out, "rsqrt_bf16");
}
void rsqrt_f32(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_f32_eager<RsqrtOp>(ctx, x, out, "rsqrt_f32");
}

void abs_bf16(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_bf16_eager<AbsOp>(ctx, x, out, "abs_bf16");
}
void abs_f32(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_f32_eager<AbsOp>(ctx, x, out, "abs_f32");
}

void neg_bf16(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_bf16_eager<NegOp>(ctx, x, out, "neg_bf16");
}
void neg_f32(Context& ctx, const TensorView& x, const TensorView& out) {
    launch_unary_f32_eager<NegOp>(ctx, x, out, "neg_f32");
}

void clamp_bf16(Context& ctx, const TensorView& x, float lo, float hi, const TensorView& out) {
    launch_unary_p2_bf16_eager<ClampOp>(ctx, x, lo, hi, out, "clamp_bf16");
}
void clamp_f32(Context& ctx, const TensorView& x, float lo, float hi, const TensorView& out) {
    launch_unary_p2_f32_eager<ClampOp>(ctx, x, lo, hi, out, "clamp_f32");
}

void scale_bf16(Context& ctx, const TensorView& x, float alpha, float beta, const TensorView& out) {
    launch_unary_p2_bf16_eager<ScaleOp>(ctx, x, alpha, beta, out, "scale_bf16");
}

void sub_bf16(Context& ctx, const TensorView& a, const TensorView& b, const TensorView& out) {
    launch_binary_bf16_eager<SubOp>(ctx, a, b, out, "sub_bf16");
}
void sub_f32(Context& ctx, const TensorView& a, const TensorView& b, const TensorView& out) {
    launch_binary_f32_eager<SubOp>(ctx, a, b, out, "sub_f32");
}

void div_bf16(Context& ctx, const TensorView& a, const TensorView& b, const TensorView& out) {
    launch_binary_bf16_eager<DivOp>(ctx, a, b, out, "div_bf16");
}
void div_f32(Context& ctx, const TensorView& a, const TensorView& b, const TensorView& out) {
    launch_binary_f32_eager<DivOp>(ctx, a, b, out, "div_f32");
}

void max_bf16(Context& ctx, const TensorView& a, const TensorView& b, const TensorView& out) {
    launch_binary_bf16_eager<MaxOp>(ctx, a, b, out, "max_bf16");
}
void max_f32(Context& ctx, const TensorView& a, const TensorView& b, const TensorView& out) {
    launch_binary_f32_eager<MaxOp>(ctx, a, b, out, "max_f32");
}

void min_bf16(Context& ctx, const TensorView& a, const TensorView& b, const TensorView& out) {
    launch_binary_bf16_eager<MinOp>(ctx, a, b, out, "min_bf16");
}
void min_f32(Context& ctx, const TensorView& a, const TensorView& b, const TensorView& out) {
    launch_binary_f32_eager<MinOp>(ctx, a, b, out, "min_f32");
}

// =========================================================================
// Level Zero Regular Command List Emitters
// =========================================================================

namespace detail {

std::string append_gelu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, const TensorView& out) {
    return append_unary_bf16_l0_impl<GeluTanhOp>(ctx, cmd_list, x, out, "gelu_bf16");
}
std::string append_gelu_erf_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                    const TensorView& x, const TensorView& out) {
    return append_unary_bf16_l0_impl<GeluErfOp>(ctx, cmd_list, x, out, "gelu_erf_bf16");
}
std::string append_gelu_erf_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const TensorView& x, const TensorView& out) {
    return append_unary_f32_l0_impl<GeluErfOp>(ctx, cmd_list, x, out, "gelu_erf_f32");
}

std::string append_relu_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, const TensorView& out) {
    return append_unary_bf16_l0_impl<ReluOp>(ctx, cmd_list, x, out, "relu_bf16");
}
std::string append_relu_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out) {
    return append_unary_f32_l0_impl<ReluOp>(ctx, cmd_list, x, out, "relu_f32");
}

std::string append_sigmoid_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const TensorView& x, const TensorView& out) {
    return append_unary_bf16_l0_impl<SigmoidOp>(ctx, cmd_list, x, out, "sigmoid_bf16");
}
std::string append_sigmoid_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                  const TensorView& x, const TensorView& out) {
    return append_unary_f32_l0_impl<SigmoidOp>(ctx, cmd_list, x, out, "sigmoid_f32");
}

std::string append_tanh_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, const TensorView& out) {
    return append_unary_bf16_l0_impl<TanhOp>(ctx, cmd_list, x, out, "tanh_bf16");
}
std::string append_tanh_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out) {
    return append_unary_f32_l0_impl<TanhOp>(ctx, cmd_list, x, out, "tanh_f32");
}

std::string append_exp_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out) {
    return append_unary_bf16_l0_impl<ExpOp>(ctx, cmd_list, x, out, "exp_bf16");
}
std::string append_exp_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& x, const TensorView& out) {
    return append_unary_f32_l0_impl<ExpOp>(ctx, cmd_list, x, out, "exp_f32");
}

std::string append_log_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out) {
    return append_unary_bf16_l0_impl<LogOp>(ctx, cmd_list, x, out, "log_bf16");
}
std::string append_log_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& x, const TensorView& out) {
    return append_unary_f32_l0_impl<LogOp>(ctx, cmd_list, x, out, "log_f32");
}

std::string append_sqrt_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, const TensorView& out) {
    return append_unary_bf16_l0_impl<SqrtOp>(ctx, cmd_list, x, out, "sqrt_bf16");
}
std::string append_sqrt_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out) {
    return append_unary_f32_l0_impl<SqrtOp>(ctx, cmd_list, x, out, "sqrt_f32");
}

std::string append_rsqrt_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& x, const TensorView& out) {
    return append_unary_bf16_l0_impl<RsqrtOp>(ctx, cmd_list, x, out, "rsqrt_bf16");
}
std::string append_rsqrt_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, const TensorView& out) {
    return append_unary_f32_l0_impl<RsqrtOp>(ctx, cmd_list, x, out, "rsqrt_f32");
}

std::string append_abs_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out) {
    return append_unary_bf16_l0_impl<AbsOp>(ctx, cmd_list, x, out, "abs_bf16");
}
std::string append_abs_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& x, const TensorView& out) {
    return append_unary_f32_l0_impl<AbsOp>(ctx, cmd_list, x, out, "abs_f32");
}

std::string append_neg_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& x, const TensorView& out) {
    return append_unary_bf16_l0_impl<NegOp>(ctx, cmd_list, x, out, "neg_bf16");
}
std::string append_neg_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& x, const TensorView& out) {
    return append_unary_f32_l0_impl<NegOp>(ctx, cmd_list, x, out, "neg_f32");
}

std::string append_clamp_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& x, float lo, float hi,
                                 const TensorView& out) {
    return append_unary_p2_bf16_l0_impl<ClampOp>(ctx, cmd_list, x, lo, hi, out, "clamp_bf16");
}
std::string append_clamp_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& x, float lo, float hi,
                                const TensorView& out) {
    return append_unary_p2_f32_l0_impl<ClampOp>(ctx, cmd_list, x, lo, hi, out, "clamp_f32");
}

std::string append_scale_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                 const TensorView& x, float alpha, float beta,
                                 const TensorView& out) {
    return append_unary_p2_bf16_l0_impl<ScaleOp>(ctx, cmd_list, x, alpha, beta, out, "scale_bf16");
}

std::string append_sub_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& a, const TensorView& b,
                               const TensorView& out) {
    return append_binary_bf16_l0_impl<SubOp>(ctx, cmd_list, a, b, out, "sub_bf16");
}
std::string append_sub_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& a, const TensorView& b,
                              const TensorView& out) {
    return append_binary_f32_l0_impl<SubOp>(ctx, cmd_list, a, b, out, "sub_f32");
}

std::string append_div_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& a, const TensorView& b,
                               const TensorView& out) {
    return append_binary_bf16_l0_impl<DivOp>(ctx, cmd_list, a, b, out, "div_bf16");
}
std::string append_div_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& a, const TensorView& b,
                              const TensorView& out) {
    return append_binary_f32_l0_impl<DivOp>(ctx, cmd_list, a, b, out, "div_f32");
}

std::string append_max_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& a, const TensorView& b,
                               const TensorView& out) {
    return append_binary_bf16_l0_impl<MaxOp>(ctx, cmd_list, a, b, out, "max_bf16");
}
std::string append_max_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& a, const TensorView& b,
                              const TensorView& out) {
    return append_binary_f32_l0_impl<MaxOp>(ctx, cmd_list, a, b, out, "max_f32");
}

std::string append_min_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                               const TensorView& a, const TensorView& b,
                               const TensorView& out) {
    return append_binary_bf16_l0_impl<MinOp>(ctx, cmd_list, a, b, out, "min_bf16");
}
std::string append_min_f32_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                              const TensorView& a, const TensorView& b,
                              const TensorView& out) {
    return append_binary_f32_l0_impl<MinOp>(ctx, cmd_list, a, b, out, "min_f32");
}

} // namespace detail
} // namespace aurex
