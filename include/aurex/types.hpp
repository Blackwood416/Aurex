#pragma once

#include <sycl/sycl.hpp>
#include <level_zero/ze_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

namespace aurex {

using bf16 = sycl::ext::oneapi::bfloat16;

enum class DType : uint8_t {
    F32 = 0,
    BF16 = 1,
    I8 = 2,
    I32 = 3,
    U32 = 4,
};

inline constexpr size_t dtype_size(DType dt) noexcept {
    switch (dt) {
        case DType::F32: return 4;
        case DType::BF16: return 2;
        case DType::I8: return 1;
        case DType::I32: return 4;
        case DType::U32: return 4;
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
    }
    return "unknown";
}

enum class BLayout : uint8_t {
    RowMajor = 0,   // Standard B[K, N] row-major (zero prepack)
    Btile192 = 1,   // P13 64B-aligned 1:1 SLM-image tile-packed B (fast reuse)
};

enum class EpilogueKind : uint8_t {
    None = 0,
    Bias = 1,
    SiLU = 2,
    BiasSiLU = 3,
    ResidualAdd = 4,
    BiasResidualAdd = 5,
};

inline constexpr const char* epilogue_name(EpilogueKind epi) noexcept {
    switch (epi) {
        case EpilogueKind::None: return "none";
        case EpilogueKind::Bias: return "bias";
        case EpilogueKind::SiLU: return "silu";
        case EpilogueKind::BiasSiLU: return "bias+silu";
        case EpilogueKind::ResidualAdd: return "residual_add";
        case EpilogueKind::BiasResidualAdd: return "bias+residual_add";
    }
    return "unknown";
}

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

    int64_t numel() const noexcept {
        if (ndim <= 0) return 0;
        int64_t n = 1;
        for (int i = 0; i < ndim; ++i) n *= shape[i];
        return n;
    }

    size_t nbytes() const noexcept {
        return static_cast<size_t>(numel()) * dtype_size(dtype);
    }

    bool valid() const noexcept { return data != nullptr && ndim > 0 && numel() > 0; }

    template <typename T>
    T* ptr() const noexcept {
        return static_cast<T*>(data);
    }
};

// Fixed-address device scalar block shared across replays of a closed Regular Command List.
struct alignas(64) GraphControl {
    int32_t step = 0;
    int32_t seq_len = 0;
    int32_t abort_flag = 0;
    int32_t reserved0 = 0;
    float alpha = 1.0f;
    float beta = 0.0f;
    float eps = 1e-5f;
    float reserved1 = 0.0f;
    int32_t slots[8] = {};
};
static_assert(sizeof(GraphControl) == 64, "GraphControl must stay 64-byte aligned");

} // namespace aurex
