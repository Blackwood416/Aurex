#include "aurex/ops.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstdint>
#include <string>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

namespace {

// Wide-grid S2+ (2048x2304+) Multi-Resident GRF=256 ESIMD bf16 GEMM:
// Matches oneDNN S2 geometry (docs/96):
//   BM=256, BN=128, BK=32, WG=32 (8x4), TM=32, TN=32
//   16 dpasw<8,8> accumulators/thread = 128 GRFs (fits comfortably inside 256 GRFs with 0 spills!)
//   SLM double-buffered = 2 * (256*32*2 + 32*128*2) = 49,152 B (48 KB)
//   -> 2 WGs co-resident per DSS (96 KB <= 128 KB SLM, 64/64 HW threads saturated under 256-GRF!)
constexpr int kG2BM = 256;
constexpr int kG2BN = 128;
constexpr int kG2BK = 32;
constexpr int kG2TM = 32;
constexpr int kG2TN = 32;
constexpr int kG2ThreadsM = kG2BM / kG2TM; // 8
constexpr int kG2ThreadsN = kG2BN / kG2TN; // 4
constexpr int kG2WG = kG2ThreadsM * kG2ThreadsN; // 32
constexpr int kG2DpasM = 8;
constexpr int kG2DpasN = 8;
constexpr int kG2DpasK = 16;
constexpr int kG2TmHalves = kG2TM / kG2DpasM; // 4
constexpr int kG2Nacc = kG2TN / kG2DpasN;     // 4
constexpr int kG2AKsteps = kG2BK / kG2DpasK;  // 2
constexpr int kG2BNtiles = kG2BN / kG2DpasN;  // 16
constexpr int kG2AStepBytes = kG2BM * kG2DpasK * 2;           // 8192
constexpr int kG2ABufBytes = kG2AKsteps * kG2AStepBytes;      // 16384
constexpr int kG2BOpBytes = kG2DpasK * kG2DpasN * 2;          // 256
constexpr int kG2BBufBytes = kG2AKsteps * kG2BNtiles * kG2BOpBytes; // 8192
constexpr int kG2StageBytes = kG2ABufBytes + kG2BBufBytes;    // 24576
constexpr int kG2SlmBytes = 2 * kG2StageBytes;                // 49152

inline int choose_swizzle_grf256(int grid_m, int grid_n) noexcept {
    if (grid_m * grid_n >= 32 && (grid_m % 2 == 0) && grid_n >= 8) return 2;
    return 1;
}

template <EpilogueKind Epi>
SYCL_ESIMD_FUNCTION inline void grf256_epilogue_store(
    esimd_simd<float, 16>& r0, esimd_simd<float, 16>& r1,
    bf16* C, const bf16* bias, const bf16* residual,
    size_t c_off, int col0) {
    if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU ||
                  Epi == EpilogueKind::BiasResidualAdd) {
        r0 += esimd::convert<float>(esimd::block_load<bf16, 16>(bias + col0));
        r1 += esimd::convert<float>(esimd::block_load<bf16, 16>(bias + col0 + 16));
    }
    if constexpr (Epi == EpilogueKind::SiLU || Epi == EpilogueKind::BiasSiLU) {
        r0 = r0 / (1.0f + esimd::exp(-r0));
        r1 = r1 / (1.0f + esimd::exp(-r1));
    }
    if constexpr (Epi == EpilogueKind::ResidualAdd ||
                  Epi == EpilogueKind::BiasResidualAdd) {
        r0 += esimd::convert<float>(esimd::block_load<bf16, 16>(residual + c_off));
        r1 += esimd::convert<float>(esimd::block_load<bf16, 16>(residual + c_off + 16));
    }
    esimd::block_store<bf16, 16>(C + c_off, esimd::convert<bf16>(r0));
    esimd::block_store<bf16, 16>(C + c_off + 16, esimd::convert<bf16>(r1));
}

template <EpilogueKind Epi>
SYCL_ESIMD_FUNCTION inline void bf16_gemm_grf256_body(
    sycl::nd_item<1> it,
    const bf16* A, const bf16* B, bf16* C,
    const bf16* bias, const bf16* residual,
    int N, int K, int grid_n, int swizzle) {
    esimd::slm_init<kG2SlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int swz_band = swizzle * grid_n;
    const int bm = (swizzle == 1)
                       ? (gid / grid_n)
                       : ((gid / swz_band) * swizzle + (gid % swz_band) % swizzle);
    const int bn = (swizzle == 1)
                       ? (gid % grid_n)
                       : ((gid % swz_band) / swizzle);
    const int tid_m = tid / kG2ThreadsN; // 0..7
    const int tid_n = tid % kG2ThreadsN; // 0..3
    const int nk = K / kG2BK;

    // Staging buffers in GRF (256-GRF provides ample headroom with zero spills):
    //   - 32 threads load 256 rows of A -> 8 rows/thread * 32 bf16 = 256 uint16 = 512 B (16 GRFs)
    //   - 32 threads load 16 k-pairs x 128 cols of B -> each thread handles 1 k-pair x 64 cols
    //     (b_i = tid >> 1 in 0..15, b_half = tid & 1 in 0..1 -> 64 uint32 = 256 B, 8 GRFs)
    esimd_simd<uint16_t, 32> a_reg[8];
    esimd_simd<uint32_t, 64> b_reg;

    const int b_i = tid >> 1;      // 0..15 k-pair
    const int b_half = tid & 1;    // 0 -> cols 0..63 (ntiles 0..7), 1 -> cols 64..127 (ntiles 8..15)
    const int b_kstep = b_i >> 3;  // 0..1
    const int b_i_in = b_i & 7;    // 0..7

    auto stage_load = [&](int kt) SYCL_ESIMD_FUNCTION {
        const int k0 = kt * kG2BK;
        const uint16_t* a_ptr = reinterpret_cast<const uint16_t*>(A) +
                                static_cast<size_t>(bm * kG2BM + tid * 8) * K + k0;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            a_reg[r] = esimd::block_load<uint16_t, 32>(
                a_ptr + static_cast<size_t>(r) * K, esimd::overaligned<64>);
        }
        const uint16_t* bsrc0 = reinterpret_cast<const uint16_t*>(B) +
                                static_cast<size_t>(k0 + 2 * b_i) * N + bn * kG2BN + b_half * 64;
        const uint16_t* bsrc1 = bsrc0 + N;
        esimd_simd<uint16_t, 64> lo, hi;
        lo.template select<32, 1>(0) = esimd::block_load<uint16_t, 32>(bsrc0, esimd::overaligned<64>);
        lo.template select<32, 1>(32) = esimd::block_load<uint16_t, 32>(bsrc0 + 32, esimd::overaligned<64>);
        hi.template select<32, 1>(0) = esimd::block_load<uint16_t, 32>(bsrc1, esimd::overaligned<64>);
        hi.template select<32, 1>(32) = esimd::block_load<uint16_t, 32>(bsrc1 + 32, esimd::overaligned<64>);
        b_reg = esimd::convert<uint32_t>(lo) | (esimd::convert<uint32_t>(hi) << 16);
    };

    auto stage_store = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int a_base = buf * kG2StageBytes;
        const int b_base = a_base + kG2ABufBytes;
        // Write 8 rows of A linearly as [kstep][row][16 bf16] -> 4 x 64B stores per kstep!
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            esimd_simd<uint16_t, 32> ak0, ak1;
            ak0.template select<16, 1>(0) = a_reg[2 * g].template select<16, 1>(0);
            ak0.template select<16, 1>(16) = a_reg[2 * g + 1].template select<16, 1>(0);
            ak1.template select<16, 1>(0) = a_reg[2 * g].template select<16, 1>(16);
            ak1.template select<16, 1>(16) = a_reg[2 * g + 1].template select<16, 1>(16);
            const int row_off = (tid * 8 + 2 * g) * 32;
            esimd::slm_block_store<uint16_t, 32>(a_base + row_off, ak0);
            esimd::slm_block_store<uint16_t, 32>(a_base + kG2AStepBytes + row_off, ak1);
        }
        const int b_tile_base = (b_kstep * kG2BNtiles + b_half * 8) * kG2BOpBytes + b_i_in * 32;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            esimd::slm_block_store<uint32_t, 8>(
                b_base + b_tile_base + t * kG2BOpBytes,
                b_reg.template select<8, 1>(t * 8).read());
        }
    };

    esimd_simd<float, 64> acc[kG2TmHalves][kG2Nacc];
#pragma unroll
    for (int h = 0; h < kG2TmHalves; ++h)
#pragma unroll
        for (int i = 0; i < kG2Nacc; ++i) acc[h][i] = 0.0f;

    // Even/odd threads (tid, tid^1) share the same tid_m in 8x4 WG=32!
    // Linear A row layout means half `h` starts at (tid_m * 32 + h * 8) * 32 B,
    // even lane loads rows 0..3 (+0 B), odd lane loads rows 4..7 (+128 B).
    const int a_lane_off = tid_m * (32 * 32) + (tid & 1) * 128;

    auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
        const int a_base = cur * kG2StageBytes;
        const int b_base = a_base + kG2ABufBytes;
#pragma unroll
        for (int kstep = 0; kstep < kG2AKsteps; ++kstep) {
            esimd_simd<bf16, 64> a_ops[kG2TmHalves];
#pragma unroll
            for (int h = 0; h < kG2TmHalves; ++h) {
                a_ops[h] = esimd::slm_block_load<bf16, 64>(
                    a_base + kstep * kG2AStepBytes + a_lane_off + h * 256);
            }
#pragma unroll
            for (int i = 0; i < kG2Nacc; ++i) {
                esimd_simd<bf16, 128> b_op = esimd::slm_block_load<bf16, 128>(
                    b_base + (kstep * kG2BNtiles + tid_n * kG2Nacc + i) * kG2BOpBytes);
#pragma unroll
                for (int h = 0; h < kG2TmHalves; ++h) {
                    acc[h][i] = esimd::xmx::dpasw<8, 8, float>(acc[h][i], b_op, a_ops[h]);
                }
            }
        }
    };

    stage_load(0);
    stage_store(0);
    esimd::barrier();

    for (int kt = 0; kt < nk - 1; ++kt) {
        const int cur = kt & 1;
        stage_load(kt + 1);
        compute_stage(cur);
        stage_store(cur ^ 1);
        esimd::barrier();
    }
    compute_stage((nk - 1) & 1);

    const int col0 = bn * kG2BN + tid_n * kG2TN;
#pragma unroll
    for (int h = 0; h < kG2TmHalves; ++h) {
#pragma unroll
        for (int m = 0; m < kG2DpasM; ++m) {
            esimd_simd<float, 16> r0, r1;
            r0.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
            r0.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
            r1.template select<8, 1>(0) = acc[h][2].template select<8, 1>(m * 8);
            r1.template select<8, 1>(8) = acc[h][3].template select<8, 1>(m * 8);
            const size_t c_off =
                static_cast<size_t>(bm * kG2BM + tid_m * kG2TM + h * kG2DpasM + m) * N + col0;
            grf256_epilogue_store<Epi>(r0, r1, C, bias, residual, c_off, col0);
        }
    }
}

template <EpilogueKind Epi>
struct Bf16GemmGrf256NoExtra {
    const bf16* A;
    const bf16* B;
    bf16* C;
    int N;
    int K;
    int grid_n;
    int swizzle;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_grf256_body<Epi>(it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle);
    }
};

template <EpilogueKind Epi>
struct Bf16GemmGrf256Bias {
    const bf16* A;
    const bf16* B;
    bf16* C;
    const bf16* bias;
    int N;
    int K;
    int grid_n;
    int swizzle;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_grf256_body<Epi>(it, A, B, C, bias, nullptr, N, K, grid_n, swizzle);
    }
};

struct Bf16GemmGrf256Res {
    const bf16* A;
    const bf16* B;
    bf16* C;
    const bf16* residual;
    int N;
    int K;
    int grid_n;
    int swizzle;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_grf256_body<EpilogueKind::ResidualAdd>(
            it, A, B, C, nullptr, residual, N, K, grid_n, swizzle);
    }
};

struct Bf16GemmGrf256BiasRes {
    const bf16* A;
    const bf16* B;
    bf16* C;
    const bf16* bias;
    const bf16* residual;
    int N;
    int K;
    int grid_n;
    int swizzle;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_grf256_body<EpilogueKind::BiasResidualAdd>(
            it, A, B, C, bias, residual, N, K, grid_n, swizzle);
    }
};

template <EpilogueKind Epi>
void launch_grf256_eager(Context& ctx, const TensorView& A, const TensorView& B,
                         const TensorView& C, const TensorView* bias,
                         const TensorView* residual) {
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(B.shape[1]);
    const int grid_m = M / kG2BM;
    const int grid_n = N / kG2BN;
    const int wgs = grid_m * grid_n;
    const int swz = choose_swizzle_grf256(grid_m, grid_n);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kG2WG),
                                 sycl::range<1>(kG2WG));
    if constexpr (Epi == EpilogueKind::None || Epi == EpilogueKind::SiLU) {
        ctx.sycl_queue().parallel_for(
            ndr, Bf16GemmGrf256NoExtra<Epi>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(),
                                            N, K, grid_n, swz});
    } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
        ctx.sycl_queue().parallel_for(
            ndr, Bf16GemmGrf256Bias<Epi>{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(),
                                         bias->ptr<bf16>(), N, K, grid_n, swz});
    } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
        ctx.sycl_queue().parallel_for(
            ndr, Bf16GemmGrf256Res{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(),
                                   residual->ptr<bf16>(), N, K, grid_n, swz});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, Bf16GemmGrf256BiasRes{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(),
                                       bias->ptr<bf16>(), residual->ptr<bf16>(),
                                       N, K, grid_n, swz});
    }
}

template <EpilogueKind Epi>
void append_grf256_l0_impl(Context& ctx, ze_command_list_handle_t cmd_list,
                           const TensorView& A, const TensorView& B, const TensorView& C,
                           const TensorView* bias, const TensorView* residual) {
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(B.shape[1]);
    const int grid_m = M / kG2BM;
    const int grid_n = N / kG2BN;
    const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
    const int swz = choose_swizzle_grf256(grid_m, grid_n);
    const bf16* a_ptr = A.ptr<bf16>();
    const bf16* b_ptr = B.ptr<bf16>();
    bf16* c_ptr = C.ptr<bf16>();

    ze_kernel_handle_t zk = nullptr;
    const std::string key = "bf16_gemm_grf256_e" + std::to_string(static_cast<int>(Epi));
    if constexpr (Epi == EpilogueKind::None || Epi == EpilogueKind::SiLU) {
        using KT = Bf16GemmGrf256NoExtra<Epi>;
        zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 7).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "g256 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "g256 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "g256 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(N), &N), "g256 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(K), &K), "g256 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(grid_n), &grid_n), "g256 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(swz), &swz), "g256 arg6");
    } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
        using KT = Bf16GemmGrf256Bias<Epi>;
        const bf16* bp = bias->ptr<bf16>();
        zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 8).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "g256 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "g256 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "g256 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "g256 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "g256 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "g256 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "g256 arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "g256 arg7");
    } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
        const bf16* rp = residual->ptr<bf16>();
        zk = ctx.kernel_registry().get_or_load<Bf16GemmGrf256Res>(ctx, key, 8).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "g256 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "g256 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "g256 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(rp), &rp), "g256 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "g256 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "g256 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "g256 arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "g256 arg7");
    } else {
        const bf16* bp = bias->ptr<bf16>();
        const bf16* rp = residual->ptr<bf16>();
        zk = ctx.kernel_registry().get_or_load<Bf16GemmGrf256BiasRes>(ctx, key, 9).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "g256 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "g256 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "g256 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bp), &bp), "g256 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(rp), &rp), "g256 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "g256 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "g256 arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "g256 arg7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swz), &swz), "g256 arg8");
    }
    ze_check(zeKernelSetGroupSize(zk, kG2WG, 1, 1), "setGroupSize(grf256)");
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "append(grf256)");
}

} // namespace

void gemm_bf16_grf256(Context& ctx, const TensorView& A, const TensorView& B,
                      const TensorView& C, EpilogueKind epi,
                      const TensorView* bias, const TensorView* residual) {
    if (!A.valid() || !B.valid() || !C.valid() || A.dtype != DType::BF16 ||
        B.dtype != DType::BF16 || C.dtype != DType::BF16 || B.layout != BLayout::RowMajor) {
        throw AurexException("gemm_bf16_grf256 requires RowMajor BF16 A, B, C");
    }
    const int64_t M = A.shape[0], K = A.shape[1], N = B.shape[1];
    if ((M % kG2BM != 0) || (N % kG2BN != 0) || (K % kG2BK != 0)) {
        throw AurexException("gemm_bf16_grf256 requires M%256==0, N%128==0, K%32==0");
    }
    switch (epi) {
        case EpilogueKind::None:
            launch_grf256_eager<EpilogueKind::None>(ctx, A, B, C, bias, residual);
            return;
        case EpilogueKind::Bias:
            launch_grf256_eager<EpilogueKind::Bias>(ctx, A, B, C, bias, residual);
            return;
        case EpilogueKind::SiLU:
            launch_grf256_eager<EpilogueKind::SiLU>(ctx, A, B, C, bias, residual);
            return;
        case EpilogueKind::BiasSiLU:
            launch_grf256_eager<EpilogueKind::BiasSiLU>(ctx, A, B, C, bias, residual);
            return;
        case EpilogueKind::ResidualAdd:
            launch_grf256_eager<EpilogueKind::ResidualAdd>(ctx, A, B, C, bias, residual);
            return;
        case EpilogueKind::BiasResidualAdd:
            launch_grf256_eager<EpilogueKind::BiasResidualAdd>(ctx, A, B, C, bias, residual);
            return;
    }
}

namespace detail {

std::string append_gemm_bf16_grf256_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& A, const TensorView& B,
                                       const TensorView& C, EpilogueKind epi,
                                       const TensorView* bias,
                                       const TensorView* residual) {
    switch (epi) {
        case EpilogueKind::None:
            append_grf256_l0_impl<EpilogueKind::None>(ctx, cmd_list, A, B, C, bias, residual);
            break;
        case EpilogueKind::Bias:
            append_grf256_l0_impl<EpilogueKind::Bias>(ctx, cmd_list, A, B, C, bias, residual);
            break;
        case EpilogueKind::SiLU:
            append_grf256_l0_impl<EpilogueKind::SiLU>(ctx, cmd_list, A, B, C, bias, residual);
            break;
        case EpilogueKind::BiasSiLU:
            append_grf256_l0_impl<EpilogueKind::BiasSiLU>(ctx, cmd_list, A, B, C, bias, residual);
            break;
        case EpilogueKind::ResidualAdd:
            append_grf256_l0_impl<EpilogueKind::ResidualAdd>(ctx, cmd_list, A, B, C, bias, residual);
            break;
        case EpilogueKind::BiasResidualAdd:
            append_grf256_l0_impl<EpilogueKind::BiasResidualAdd>(ctx, cmd_list, A, B, C, bias, residual);
            break;
    }
    return std::string("gemm_bf16_esimd_grf256_dpasw[") + epilogue_name(epi) + "]";
}

} // namespace detail
} // namespace aurex
