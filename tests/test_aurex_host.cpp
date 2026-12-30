#include "aurex/host_memory.hpp"
#include "aurex/host_types.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

template <typename Fn>
void check_throws_aurex(Fn&& fn, std::string_view expected_substr, int line) {
    try {
        fn();
        std::cerr << "[FAIL] line " << line << ": expected AurexException containing '"
                  << expected_substr << "', but no exception was thrown\n";
        ++g_failures;
    } catch (const aurex::AurexException& ex) {
        const std::string msg = ex.what();
        if (msg.find(expected_substr) == std::string::npos) {
            std::cerr << "[FAIL] line " << line << ": AurexException message '" << msg
                      << "' did not contain '" << expected_substr << "'\n";
            ++g_failures;
        }
    } catch (...) {
        std::cerr << "[FAIL] line " << line << ": unexpected exception type\n";
        ++g_failures;
    }
}

#define CHECK_THROWS_AUREX(fn, substr) check_throws_aurex((fn), (substr), __LINE__)

void test_dtype_helpers() {
    using aurex::DType;
    using aurex::dtype_name;
    using aurex::dtype_size;

    static_assert(dtype_size(DType::F32) == 4);
    static_assert(dtype_size(DType::BF16) == 2);
    static_assert(dtype_size(DType::I8) == 1);
    static_assert(dtype_size(DType::I32) == 4);
    static_assert(dtype_size(DType::U32) == 4);
    static_assert(dtype_size(DType::U8) == 1);
    static_assert(dtype_size(DType::F16) == 2);

    CHECK(std::string_view(dtype_name(DType::F32)) == "f32");
    CHECK(std::string_view(dtype_name(DType::BF16)) == "bf16");
    CHECK(std::string_view(dtype_name(DType::I8)) == "i8");
    CHECK(std::string_view(dtype_name(DType::I32)) == "i32");
    CHECK(std::string_view(dtype_name(DType::U32)) == "u32");
    CHECK(std::string_view(dtype_name(DType::U8)) == "u8");
    CHECK(std::string_view(dtype_name(DType::F16)) == "f16");

    const auto invalid = static_cast<DType>(255);
    CHECK(dtype_size(invalid) == 0);
    CHECK(std::string_view(dtype_name(invalid)) == "unknown");
}

void test_quant_and_enums() {
    using namespace aurex;

    static_assert(kDefaultNf4QuantMap.size() == 16);
    CHECK(kDefaultNf4QuantMap.front() == -1.0f);
    CHECK(kDefaultNf4QuantMap[7] == 0.0f);
    CHECK(kDefaultNf4QuantMap.back() == 1.0f);
    for (size_t i = 1; i < kDefaultNf4QuantMap.size(); ++i) {
        CHECK(kDefaultNf4QuantMap[i] > kDefaultNf4QuantMap[i - 1]);
    }

    CHECK(static_cast<uint8_t>(QuantKind::NF4) == 0);
    CHECK(static_cast<uint8_t>(QuantKind::INT4Sym) == 1);
    CHECK(static_cast<uint8_t>(BLayout::RowMajor) == 0);
    CHECK(static_cast<uint8_t>(BLayout::Btile192) == 1);
    CHECK(static_cast<uint8_t>(BLayout::ColMajorNT) == 2);

    CHECK(std::string_view(epilogue_name(EpilogueKind::None)) == "none");
    CHECK(std::string_view(epilogue_name(EpilogueKind::Bias)) == "bias");
    CHECK(std::string_view(epilogue_name(EpilogueKind::SiLU)) == "silu");
    CHECK(std::string_view(epilogue_name(EpilogueKind::BiasSiLU)) == "bias+silu");
    CHECK(std::string_view(epilogue_name(EpilogueKind::ResidualAdd)) == "residual_add");
    CHECK(std::string_view(epilogue_name(EpilogueKind::BiasResidualAdd)) == "bias+residual_add");
    CHECK(std::string_view(epilogue_name(EpilogueKind::GELU)) == "gelu");
    CHECK(std::string_view(epilogue_name(EpilogueKind::BiasGELU)) == "bias+gelu");
    CHECK(std::string_view(epilogue_name(EpilogueKind::ReLU)) == "relu");
    CHECK(std::string_view(epilogue_name(EpilogueKind::BiasReLU)) == "bias+relu");
    CHECK(std::string_view(epilogue_name(static_cast<EpilogueKind>(99))) == "unknown");

    CHECK(static_cast<uint8_t>(ReduceOp::Sum) == 0);
    CHECK(static_cast<uint8_t>(ReduceOp::Min) == 3);
    CHECK(static_cast<uint8_t>(PoolKind::Max) == 0);
    CHECK(static_cast<uint8_t>(PoolKind::AvgExcludePad) == 2);
    CHECK(static_cast<uint8_t>(ResampleMode::Nearest) == 0);
    CHECK(static_cast<uint8_t>(ResampleMode::Bilinear) == 1);
    CHECK(static_cast<uint8_t>(ActKind::None) == 0);
    CHECK(static_cast<uint8_t>(ActKind::Tanh) == 6);
}

void test_tensor_view() {
    using namespace aurex;

    static_assert(std::is_trivially_copyable_v<TensorView>);

    float storage[24] = {};

    const TensorView v1 = TensorView::make_1d(storage, 16, DType::F32);
    CHECK(v1.valid());
    CHECK(v1.ndim == 1);
    CHECK(v1.numel() == 16);
    CHECK(v1.nbytes() == 64);
    CHECK(v1.ptr<float>() == storage);

    const TensorView v2 = TensorView::make_2d(storage, 4, 6, DType::BF16, BLayout::ColMajorNT);
    CHECK(v2.valid());
    CHECK(v2.ndim == 2);
    CHECK(v2.layout == BLayout::ColMajorNT);
    CHECK(v2.numel() == 24);
    CHECK(v2.nbytes() == 48);

    const TensorView v3 = TensorView::make_3d(storage, 2, 3, 4, DType::F16);
    CHECK(v3.valid());
    CHECK(v3.ndim == 3);
    CHECK(v3.numel() == 24);
    CHECK(v3.nbytes() == 48);

    const TensorView v4 = TensorView::make_4d(storage, 1, 2, 3, 4, DType::I8);
    CHECK(v4.valid());
    CHECK(v4.ndim == 4);
    CHECK(v4.numel() == 24);
    CHECK(v4.nbytes() == 24);

    // Null data pointer invalidates view even with positive shape.
    const TensorView null_v = TensorView::make_1d(nullptr, 8, DType::F32);
    CHECK(!null_v.valid());
    CHECK(null_v.numel() == 8);
    CHECK(null_v.nbytes() == 32);

    // Default-constructed and out-of-range ndim views.
    TensorView empty_v;
    CHECK(!empty_v.valid());
    CHECK(empty_v.numel() == 0);
    CHECK(empty_v.nbytes() == 0);

    TensorView bad_ndim = v1;
    bad_ndim.ndim = 5;
    CHECK(bad_ndim.numel() == 0);
    CHECK(!bad_ndim.valid());

    bad_ndim.ndim = -1;
    CHECK(bad_ndim.numel() == 0);
    CHECK(!bad_ndim.valid());

    // Zero or negative shape dimensions.
    CHECK(!TensorView::make_2d(storage, 0, 4, DType::F32).valid());
    CHECK(!TensorView::make_2d(storage, 4, -2, DType::F32).valid());

    // Overflow in numel().
    const TensorView numel_overflow = TensorView::make_2d(
        storage, std::numeric_limits<int64_t>::max() / 2 + 1, 4, DType::U8);
    CHECK(numel_overflow.numel() == 0);
    CHECK(numel_overflow.nbytes() == 0);
    CHECK(!numel_overflow.valid());

    // Overflow in nbytes() when numel fits int64_t but numel * 4 exceeds SIZE_MAX (on 64-bit, INT64_MAX * 4 > SIZE_MAX).
    const TensorView nbytes_overflow = TensorView::make_1d(
        storage, std::numeric_limits<int64_t>::max(), DType::F32);
    CHECK(nbytes_overflow.numel() == std::numeric_limits<int64_t>::max());
    CHECK(nbytes_overflow.nbytes() == 0);
    CHECK(!nbytes_overflow.valid());

    // Invalid dtype yields 0 bytes and invalid view.
    const TensorView bad_dtype = TensorView::make_1d(storage, 8, static_cast<DType>(99));
    CHECK(bad_dtype.nbytes() == 0);
    CHECK(!bad_dtype.valid());
}

void test_graph_control_and_doorbell_layout() {
    using namespace aurex;

    static_assert(AUREX_HAS_QSA_ROPE_DELTA == 1);
    static_assert(sizeof(GraphControl) == 64);
    static_assert(alignof(GraphControl) == 64);
    static_assert(offsetof(GraphControl, step) == 0);
    static_assert(offsetof(GraphControl, seq_len) == 4);
    static_assert(offsetof(GraphControl, abort_flag) == 8);
    static_assert(offsetof(GraphControl, reserved0) == 12);
    static_assert(offsetof(GraphControl, alpha) == 16);
    static_assert(offsetof(GraphControl, beta) == 20);
    static_assert(offsetof(GraphControl, eps) == 24);
    static_assert(offsetof(GraphControl, reserved1) == 28);
    static_assert(offsetof(GraphControl, slots) == 32);

    const GraphControl gc{};
    CHECK(gc.step == 0);
    CHECK(gc.seq_len == 0);
    CHECK(gc.abort_flag == 0);
    CHECK(gc.reserved0 == 0);
    CHECK(gc.alpha == 1.0f);
    CHECK(gc.beta == 0.0f);
    CHECK(std::fabs(gc.eps - 1e-5f) < 1e-12f);
    CHECK(gc.reserved1 == 0.0f);
    for (int i = 0; i < 8; ++i) {
        CHECK(gc.slots[i] == 0);
    }

    static_assert(sizeof(DoorbellBlock) == 64);
    static_assert(alignof(DoorbellBlock) == 64);
    static_assert(offsetof(DoorbellBlock, gpu_seq) == 0);
    static_assert(offsetof(DoorbellBlock, host_seq) == 4);
    static_assert(offsetof(DoorbellBlock, status) == 8);
    static_assert(offsetof(DoorbellBlock, total_spins) == 12);
    static_assert(offsetof(DoorbellBlock, reserved) == 16);
}

void test_alignment_and_power_of_two() {
    using aurex::align_up_checked;
    using aurex::is_power_of_two;

    static_assert(!is_power_of_two(0));
    static_assert(is_power_of_two(1));
    static_assert(is_power_of_two(2));
    static_assert(!is_power_of_two(3));
    static_assert(is_power_of_two(64));
    static_assert(is_power_of_two(256));
    static_assert(!is_power_of_two(255));
    static_assert(!is_power_of_two(SIZE_MAX));
    static_assert(is_power_of_two(size_t{1} << (sizeof(size_t) * 8 - 1)));

    CHECK(align_up_checked(0, 0, "test") == 0);
    CHECK(align_up_checked(17, 0, "test") == 17);
    CHECK(align_up_checked(17, 1, "test") == 17);
    CHECK(align_up_checked(SIZE_MAX, 1, "test") == SIZE_MAX);
    CHECK(align_up_checked(0, 256, "test") == 0);
    CHECK(align_up_checked(1, 256, "test") == 256);
    CHECK(align_up_checked(255, 256, "test") == 256);
    CHECK(align_up_checked(256, 256, "test") == 256);
    CHECK(align_up_checked(257, 256, "test") == 512);

    const size_t max_aligned = SIZE_MAX - 255;
    CHECK(align_up_checked(max_aligned, 256, "boundary") == max_aligned);

    CHECK_THROWS_AUREX([&]() { (void)align_up_checked(16, 3, "DeviceArena"); }, "power of two");
    CHECK_THROWS_AUREX([&]() { (void)align_up_checked(16, 255, "DeviceArena"); }, "DeviceArena");
    CHECK_THROWS_AUREX([&]() { (void)align_up_checked(SIZE_MAX, 256, "DeviceArena"); }, "overflow");
    CHECK_THROWS_AUREX([&]() { (void)align_up_checked(max_aligned + 1, 256, "DeviceArena"); }, "overflow");
}

void test_max_spins_for_ms() {
    using aurex::kMeasuredNsPerSpin;
    using aurex::max_spins_for_ms;

    static_assert(kMeasuredNsPerSpin > 1000.0 && kMeasuredNsPerSpin < 1200.0);
    static_assert(max_spins_for_ms(1.0) > 0);
    static_assert(max_spins_for_ms(40.0) > max_spins_for_ms(1.0));
    static_assert(max_spins_for_ms(500.0) > max_spins_for_ms(40.0));

    // Lower clamp at 1.0 ms.
    const uint32_t spins_1ms = max_spins_for_ms(1.0);
    CHECK(max_spins_for_ms(-100.0) == spins_1ms);
    CHECK(max_spins_for_ms(0.0) == spins_1ms);
    CHECK(max_spins_for_ms(0.5) == spins_1ms);
    CHECK(spins_1ms == static_cast<uint32_t>(1e6 / kMeasuredNsPerSpin));

    // Upper clamp at 500.0 ms (strictly below 2 s WDDM TDR).
    const uint32_t spins_500ms = max_spins_for_ms(500.0);
    CHECK(max_spins_for_ms(500.0) == spins_500ms);
    CHECK(max_spins_for_ms(1000.0) == spins_500ms);
    CHECK(max_spins_for_ms(1e9) == spins_500ms);
    CHECK(static_cast<double>(spins_500ms) * kMeasuredNsPerSpin <= 500e6 + kMeasuredNsPerSpin);

    // Monotonicity across normal budgets.
    CHECK(max_spins_for_ms(10.0) < max_spins_for_ms(40.0));
    CHECK(max_spins_for_ms(40.0) < max_spins_for_ms(200.0));
}

} // namespace

int main() {
    test_dtype_helpers();
    test_quant_and_enums();
    test_tensor_view();
    test_graph_control_and_doorbell_layout();
    test_alignment_and_power_of_two();
    test_max_spins_for_ms();

    if (g_failures > 0) {
        std::cerr << "[test_aurex_host] FAILED (" << g_failures << " failures)\n";
        return 1;
    }
    std::cout << "[test_aurex_host] ALL HOST CPU TESTS PASSED\n";
    return 0;
}
