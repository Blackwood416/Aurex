#pragma once

#include "aurex/version.hpp"

#include <sycl/sycl.hpp>
#include <level_zero/ze_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace aurex {

using bf16 = sycl::ext::oneapi::bfloat16;
using f16 = sycl::half;

enum class DType : uint8_t {
    F32 = 0,
    BF16 = 1,
    I8 = 2,
    I32 = 3,
    U32 = 4,
    U8 = 5,
    F16 = 6,
};

inline constexpr size_t dtype_size(DType dt) noexcept {
    switch (dt) {
        case DType::F32: return 4;
        case DType::BF16: return 2;
        case DType::I8: return 1;
        case DType::I32: return 4;
        case DType::U32: return 4;
        case DType::U8: return 1;
        case DType::F16: return 2;
    }
    return 0;
}

inline constexpr const char* dtype_name(DType dt) noexcept {
    switch (dt) {
        case DType::F32: return "f32";
        case DType::BF16: return "bf16";
        case DType::I8: return "i8";
        case DType::I32: return "i32";
        case DType::U32: return "u32";
        case DType::U8: return "u8";
        case DType::F16: return "f16";
    }
    return "unknown";
}

enum class QuantKind : uint8_t {
    NF4 = 0,         // bitsandbytes / Aila standard NF4 (high nibble = even, low nibble = odd)
    INT4Sym = 1,     // Symmetric signed INT4 in [-8, 7] stored as (q + 8) nibble (high=even, low=odd)
    INT4SymS4Ba = 2, // oneDNN s4 format_tag::ba: two's complement [-8, 7] (low=even, high=odd)
};

// Standard bitsandbytes / Aila 16-entry NF4 lookup table (bit-exact with Aila kDefaultNf4QuantMap).
inline constexpr std::array<float, 16> kDefaultNf4QuantMap = {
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

enum class BLayout : uint8_t {
    RowMajor = 0,    // Standard B[K, N] row-major (zero prepack)
    Btile192 = 1,    // P13 64B-aligned 1:1 SLM-image tile-packed B (fast reuse)
    ColMajorNT = 2,  // Transposed weight B[N, K] stored row-major (compute A @ B^T without transpose)
};

enum class EpilogueKind : uint8_t {
    None = 0,
    Bias = 1,
    SiLU = 2,
    BiasSiLU = 3,
    ResidualAdd = 4,
    BiasResidualAdd = 5,
    GELU = 6,
    BiasGELU = 7,
    ReLU = 8,
    BiasReLU = 9,
};

inline constexpr const char* epilogue_name(EpilogueKind epi) noexcept {
    switch (epi) {
        case EpilogueKind::None: return "none";
        case EpilogueKind::Bias: return "bias";
        case EpilogueKind::SiLU: return "silu";
        case EpilogueKind::BiasSiLU: return "bias+silu";
        case EpilogueKind::ResidualAdd: return "residual_add";
        case EpilogueKind::BiasResidualAdd: return "bias+residual_add";
        case EpilogueKind::GELU: return "gelu";
        case EpilogueKind::BiasGELU: return "bias+gelu";
        case EpilogueKind::ReLU: return "relu";
        case EpilogueKind::BiasReLU: return "bias+relu";
    }
    return "unknown";
}

enum class ReduceOp : uint8_t {
    Sum = 0,
    Mean = 1,
    Max = 2,
    Min = 3,
};

enum class PoolKind : uint8_t {
    Max = 0,
    AvgIncludePad = 1,
    AvgExcludePad = 2,
};

enum class ResampleMode : uint8_t {
    Nearest = 0,
    Bilinear = 1,
};

enum class ActKind : uint8_t {
    None = 0,
    ReLU = 1,
    SiLU = 2,
    GELU = 3,     // tanh approximation: 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))
    GELUErf = 4,  // exact erf: 0.5*x*(1+erf(x/sqrt(2)))
    Sigmoid = 5,
    Tanh = 6,
};

class AurexException : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

inline void ze_check(ze_result_t res, const char* what) {
    if (res != ZE_RESULT_SUCCESS) {
        std::ostringstream oss;
        oss << "Aurex Level Zero error at " << what << ": 0x"
            << std::hex << std::setw(8) << std::setfill('0')
            << static_cast<uint32_t>(res);
        throw AurexException(oss.str());
    }
}

// Lightweight non-owning tensor descriptor: zero heap allocation, trivially copyable.
struct TensorView {
    void* data = nullptr;
    std::array<int64_t, 4> shape{0, 0, 0, 0};
    int ndim = 0;
    DType dtype = DType::F32;
    BLayout layout = BLayout::RowMajor;

    static TensorView make_1d(void* ptr, int64_t n, DType dt) noexcept {
        TensorView v;
        v.data = ptr;
        v.shape = {n, 1, 1, 1};
        v.ndim = 1;
        v.dtype = dt;
        return v;
    }

    static TensorView make_2d(void* ptr, int64_t rows, int64_t cols, DType dt,
                              BLayout lay = BLayout::RowMajor) noexcept {
        TensorView v;
        v.data = ptr;
        v.shape = {rows, cols, 1, 1};
        v.ndim = 2;
        v.dtype = dt;
        v.layout = lay;
        return v;
    }

    static TensorView make_3d(void* ptr, int64_t d0, int64_t d1, int64_t d2,
                              DType dt) noexcept {
        TensorView v;
        v.data = ptr;
        v.shape = {d0, d1, d2, 1};
        v.ndim = 3;
        v.dtype = dt;
        return v;
    }

    static TensorView make_4d(void* ptr, int64_t d0, int64_t d1, int64_t d2,
                              int64_t d3, DType dt) noexcept {
        TensorView v;
        v.data = ptr;
        v.shape = {d0, d1, d2, d3};
        v.ndim = 4;
        v.dtype = dt;
        return v;
    }

    int64_t numel() const noexcept {
        if (ndim <= 0 || ndim > 4) return 0;
        int64_t n = 1;
        for (int i = 0; i < ndim; ++i) {
            if (shape[i] <= 0) return 0;
            if (n > (INT64_MAX / shape[i])) return 0;
            n *= shape[i];
        }
        return n;
    }

    size_t nbytes() const noexcept {
        const int64_t n = numel();
        const size_t es = dtype_size(dtype);
        if (n <= 0 || es == 0) return 0;
        const size_t un = static_cast<size_t>(n);
        if (un > (SIZE_MAX / es)) return 0;
        return un * es;
    }

    bool valid() const noexcept { return data != nullptr && ndim > 0 && ndim <= 4 && numel() > 0 && nbytes() > 0; }

    template <typename T>
    T* ptr() const noexcept {
        return static_cast<T*>(data);
    }
};
static_assert(std::is_trivially_copyable_v<TensorView>, "TensorView must remain trivially copyable");

// Fixed-address device scalar block shared across replays of a closed Regular Command List.
struct alignas(64) GraphControl {
    int32_t step = 0;
    int32_t seq_len = 0;
    int32_t abort_flag = 0;
    // Signed RoPE delta for QGKV ext and QSA only. Keep step physical for KV
    // addressing. All rows in a QSA window must use the same delta.
    int32_t reserved0 = 0;
    float alpha = 1.0f;
    float beta = 0.0f;
    float eps = 1e-5f;
    float reserved1 = 0.0f;
    int32_t slots[8] = {};

    constexpr int32_t rope_delta() const noexcept { return reserved0; }
    constexpr void set_rope_delta(int32_t delta) noexcept { reserved0 = delta; }
};
static_assert(std::is_standard_layout_v<GraphControl>, "GraphControl must remain standard layout");
static_assert(std::is_trivially_copyable_v<GraphControl>, "GraphControl must remain trivially copyable");
static_assert(sizeof(GraphControl) == 64 && alignof(GraphControl) == 64, "GraphControl must stay 64-byte aligned");
static_assert(offsetof(GraphControl, step) == 0, "GraphControl::step offset mismatch");
static_assert(offsetof(GraphControl, seq_len) == 4, "GraphControl::seq_len offset mismatch");
static_assert(offsetof(GraphControl, abort_flag) == 8, "GraphControl::abort_flag offset mismatch");
static_assert(offsetof(GraphControl, reserved0) == 12, "GraphControl::reserved0 offset mismatch");
static_assert(offsetof(GraphControl, alpha) == 16, "GraphControl::alpha offset mismatch");
static_assert(offsetof(GraphControl, beta) == 20, "GraphControl::beta offset mismatch");
static_assert(offsetof(GraphControl, eps) == 24, "GraphControl::eps offset mismatch");
static_assert(offsetof(GraphControl, reserved1) == 28, "GraphControl::reserved1 offset mismatch");
static_assert(offsetof(GraphControl, slots) == 32, "GraphControl::slots offset mismatch");

} // namespace aurex
