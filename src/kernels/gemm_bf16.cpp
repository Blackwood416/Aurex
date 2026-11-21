#include "aurex/ops.hpp"
#include "internal/kernel_registry.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

#include <cmath>
#include <cstdint>
#include <string>

namespace aurex {

namespace esimd = sycl::ext::intel::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

namespace {

// P13 winning geometry (docs/97, C0343):
// BM=256, BN=192, BK=32, TM=16, TN=24, WG=128 (16x8), SLM = 57,344 B <= 64 KB.
constexpr int kBM = 256;
constexpr int kBN = 192;
constexpr int kBK = 32;
constexpr int kTM = 16;
constexpr int kTN = 24;
constexpr int kDpasM = 8;
constexpr int kDpasN = 8;
constexpr int kDpasK = 16;
constexpr int kTmHalves = kTM / kDpasM;   // 2
constexpr int kNacc = kTN / kDpasN;       // 3
constexpr int kThreadsM = kBM / kTM;      // 16
constexpr int kThreadsN = kBN / kTN;      // 8
constexpr int kWG = kThreadsM * kThreadsN; // 128
constexpr int kAKsteps = kBK / kDpasK;    // 2
constexpr int kBNtiles = kBN / kDpasN;    // 24
constexpr int kARowBytes = kDpasK * 2;    // 32
constexpr int kAStepBytes = kBM * kARowBytes; // 8192
constexpr int kABufBytes = kAKsteps * kAStepBytes; // 16384
constexpr int kBOpBytes = kDpasK * kDpasN * 2;     // 256
constexpr int kBBufBytes = kAKsteps * kBNtiles * kBOpBytes; // 12288
constexpr int kStageBytes = kABufBytes + kBBufBytes;        // 28672
constexpr int kSlmBytes = 2 * kStageBytes;                  // 57344
constexpr int kPackCol = 32;

inline int choose_swizzle(int grid_m, int grid_n) noexcept {
    const int wgs = grid_m * grid_n;
    // P11 invariant (docs/89, C0328): GEMM_SWIZZLE=2 pays when WGs >= 32,
    // grid_m % 2 == 0, and GRID_N >= 11 (neutral at GRID_N=8, loses if WGs < 32).
    if (wgs >= 32 && (grid_m % 2 == 0) && grid_n >= 11) {
        return 2;
    }
    return 1;
}

template <EpilogueKind Epi>
SYCL_ESIMD_FUNCTION inline void apply_bf16_epilogue_and_store(
    esimd_simd<float, 16>& row16,
    esimd_simd<float, 8>& row8,
    bf16* C, const bf16* bias, const bf16* residual,
    size_t c_off, int col0) {
    if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU ||
                  Epi == EpilogueKind::BiasResidualAdd) {
        row16 += esimd::convert<float>(esimd::block_load<bf16, 16>(bias + col0));
        row8 += esimd::convert<float>(esimd::block_load<bf16, 8>(bias + col0 + 16));
    }
    if constexpr (Epi == EpilogueKind::SiLU || Epi == EpilogueKind::BiasSiLU) {
        row16 = row16 / (1.0f + esimd::exp(-row16));
        row8 = row8 / (1.0f + esimd::exp(-row8));
    }
    if constexpr (Epi == EpilogueKind::ResidualAdd ||
                  Epi == EpilogueKind::BiasResidualAdd) {
        row16 += esimd::convert<float>(esimd::block_load<bf16, 16>(residual + c_off));
        row8 += esimd::convert<float>(esimd::block_load<bf16, 8>(residual + c_off + 16));
    }
    esimd::block_store<bf16, 16>(C + c_off, esimd::convert<bf16>(row16));
    esimd::block_store<bf16, 8>(C + c_off + 16, esimd::convert<bf16>(row8));
}

template <int Prepack, EpilogueKind Epi>
SYCL_ESIMD_FUNCTION inline void bf16_gemm_fast_body(
    sycl::nd_item<1> it,
    const bf16* A, const void* B_raw, bf16* C,
    const bf16* bias, const bf16* residual,
    int N, int K, int grid_n, int swizzle) {
    esimd::slm_init<kSlmBytes>();

    const int gid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int swz_band = swizzle * grid_n;
    const int bm = (swizzle == 1)
                       ? (gid / grid_n)
                       : ((gid / swz_band) * swizzle + (gid % swz_band) % swizzle);
    const int bn = (swizzle == 1)
                       ? (gid % grid_n)
                       : ((gid % swz_band) / swizzle);
    const int tid_m = tid / kThreadsN;
    const int tid_n = tid % kThreadsN;
    const int nk = K / kBK;

    // Bit-swapped SLM A layout for fused-EU dpasw<8,8> (C0345).
    const int slm_tid = (tid & ~6) | ((tid & 2) << 1) | ((tid & 4) >> 1);
    const int a_load_off = tid_m * 512 + (tid & 1) * 256;

    esimd_simd<uint16_t, 64> a_reg;
    esimd_simd<uint32_t, 24> b_reg;

    const int b_i = tid_m;
    const int b_kstep = b_i >> 3;
    const int b_i_in = b_i & 7;
    const int b_slm_base0 = (b_kstep * kBNtiles + tid_n * 2) * kBOpBytes + b_i_in * 32;
    const int b_slm_base2 = (b_kstep * kBNtiles + 16 + tid_n) * kBOpBytes + b_i_in * 32;

    auto stage_load = [&](int kt) SYCL_ESIMD_FUNCTION {
        const int k0 = kt * kBK;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = tid * 2 + r;
            a_reg.template select<32, 1>(r * 32) = esimd::block_load<uint16_t, 32>(
                reinterpret_cast<const uint16_t*>(A) +
                    static_cast<size_t>(bm * kBM + row) * K + k0,
                esimd::overaligned<64>);
        }
        if constexpr (Prepack == 2) {
            const uint32_t* Bp = static_cast<const uint32_t*>(B_raw);
            const uint32_t* bsrc = Bp + static_cast<size_t>(bn * nk + kt) * (kBBufBytes / 4);
            b_reg.template select<16, 1>(0) =
                esimd::block_load<uint32_t, 16>(bsrc + tid * 16, esimd::overaligned<64>);
            b_reg.template select<8, 1>(16) =
                esimd::block_load<uint32_t, 8>(bsrc + 2048 + tid * 8, esimd::overaligned<32>);
        } else {
            const uint16_t* bsrc0 = reinterpret_cast<const uint16_t*>(B_raw) +
                                    static_cast<size_t>(k0 + 2 * b_i) * N + bn * kBN;
            const uint16_t* bsrc1 = bsrc0 + N;
            esimd_simd<uint16_t, 24> lo, hi;
            lo.template select<16, 1>(0) =
                esimd::block_load<uint16_t, 16>(bsrc0 + tid_n * 16, esimd::overaligned<32>);
            lo.template select<8, 1>(16) =
                esimd::block_load<uint16_t, 8>(bsrc0 + 128 + tid_n * 8);
            hi.template select<16, 1>(0) =
                esimd::block_load<uint16_t, 16>(bsrc1 + tid_n * 16, esimd::overaligned<32>);
            hi.template select<8, 1>(16) =
                esimd::block_load<uint16_t, 8>(bsrc1 + 128 + tid_n * 8);
            b_reg = esimd::convert<uint32_t>(lo) | (esimd::convert<uint32_t>(hi) << 16);
        }
    };

    auto stage_store = [&](int buf) SYCL_ESIMD_FUNCTION {
        const int a_base = buf * kStageBytes;
        const int b_base = a_base + kABufBytes;
        esimd_simd<uint16_t, 32> a_k0, a_k1;
        a_k0.template select<16, 1>(0) = a_reg.template select<16, 1>(0);
        a_k0.template select<16, 1>(16) = a_reg.template select<16, 1>(32);
        a_k1.template select<16, 1>(0) = a_reg.template select<16, 1>(16);
        a_k1.template select<16, 1>(16) = a_reg.template select<16, 1>(48);
        esimd::slm_block_store<uint16_t, 32>(a_base + slm_tid * 64, a_k0);
        esimd::slm_block_store<uint16_t, 32>(a_base + kAStepBytes + slm_tid * 64, a_k1);
        if constexpr (Prepack == 2) {
            esimd::slm_block_store<uint32_t, 16>(b_base + tid * 64,
                                                 b_reg.template select<16, 1>(0).read());
            esimd::slm_block_store<uint32_t, 8>(b_base + 8192 + tid * 32,
                                                b_reg.template select<8, 1>(16).read());
        } else {
            esimd::slm_block_store<uint32_t, 8>(b_base + b_slm_base0,
                                                b_reg.template select<8, 1>(0).read());
            esimd::slm_block_store<uint32_t, 8>(b_base + b_slm_base0 + kBOpBytes,
                                                b_reg.template select<8, 1>(8).read());
            esimd::slm_block_store<uint32_t, 8>(b_base + b_slm_base2,
                                                b_reg.template select<8, 1>(16).read());
        }
    };

    esimd_simd<float, kDpasM * kDpasN> acc[kTmHalves][kNacc];
#pragma unroll
    for (int h = 0; h < kTmHalves; ++h)
#pragma unroll
        for (int i = 0; i < kNacc; ++i) acc[h][i] = 0.0f;

    stage_load(0);
    stage_store(0);
    esimd::barrier();

    for (int kt = 0; kt < nk - 1; ++kt) {
        const int cur = kt & 1;
        const int a_base = cur * kStageBytes;
        const int b_base = a_base + kABufBytes;
        stage_load(kt + 1);
#pragma unroll
        for (int kstep = 0; kstep < kAKsteps; ++kstep) {
            esimd_simd<bf16, kDpasM * kDpasK> a_op_both =
                esimd::slm_block_load<bf16, kDpasM * kDpasK>(
                    a_base + kstep * kAStepBytes + a_load_off);
#pragma unroll
            for (int i = 0; i < kNacc; ++i) {
                esimd_simd<bf16, kDpasK * kDpasN> b_op =
                    esimd::slm_block_load<bf16, kDpasK * kDpasN>(
                        b_base + (kstep * kBNtiles + tid_n * kNacc + i) * kBOpBytes);
                acc[0][i] = esimd::xmx::dpasw<8, kDpasN, float>(
                    acc[0][i], b_op, a_op_both.template select<64, 1>(0).read());
                acc[1][i] = esimd::xmx::dpasw<8, kDpasN, float>(
                    acc[1][i], b_op, a_op_both.template select<64, 1>(64).read());
            }
        }
        stage_store(cur ^ 1);
        esimd::barrier();
    }
    {
        const int cur = (nk - 1) & 1;
        const int a_base = cur * kStageBytes;
        const int b_base = a_base + kABufBytes;
#pragma unroll
        for (int kstep = 0; kstep < kAKsteps; ++kstep) {
            esimd_simd<bf16, kDpasM * kDpasK> a_op_both =
                esimd::slm_block_load<bf16, kDpasM * kDpasK>(
                    a_base + kstep * kAStepBytes + a_load_off);
#pragma unroll
            for (int i = 0; i < kNacc; ++i) {
                esimd_simd<bf16, kDpasK * kDpasN> b_op =
                    esimd::slm_block_load<bf16, kDpasK * kDpasN>(
                        b_base + (kstep * kBNtiles + tid_n * kNacc + i) * kBOpBytes);
                acc[0][i] = esimd::xmx::dpasw<8, kDpasN, float>(
                    acc[0][i], b_op, a_op_both.template select<64, 1>(0).read());
                acc[1][i] = esimd::xmx::dpasw<8, kDpasN, float>(
                    acc[1][i], b_op, a_op_both.template select<64, 1>(64).read());
            }
        }
    }

    const int col0 = bn * kBN + tid_n * kTN;
#pragma unroll
    for (int h = 0; h < kTmHalves; ++h) {
#pragma unroll
        for (int m = 0; m < kDpasM; ++m) {
            esimd_simd<float, 16> row16;
            row16.template select<8, 1>(0) = acc[h][0].template select<8, 1>(m * 8);
            row16.template select<8, 1>(8) = acc[h][1].template select<8, 1>(m * 8);
            esimd_simd<float, 8> row8 = acc[h][2].template select<8, 1>(m * 8);
            const size_t c_off =
                static_cast<size_t>(bm * kBM + tid_m * kTM + h * kDpasM + m) * N + col0;
            apply_bf16_epilogue_and_store<Epi>(row16, row8, C, bias, residual, c_off, col0);
        }
    }
}

// Minimal exact-live-arg kernel structs (zero dead L0 kernel arguments).
template <int Prepack, EpilogueKind Epi>
struct Bf16GemmFastNoExtra {
    const bf16* A;
    const void* B;
    bf16* C;
    int N;
    int K;
    int grid_n;
    int swizzle;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_fast_body<Prepack, Epi>(
            it, A, B, C, nullptr, nullptr, N, K, grid_n, swizzle);
    }
};

template <int Prepack, EpilogueKind Epi>
struct Bf16GemmFastBias {
    const bf16* A;
    const void* B;
    bf16* C;
    const bf16* bias;
    int N;
    int K;
    int grid_n;
    int swizzle;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_fast_body<Prepack, Epi>(
            it, A, B, C, bias, nullptr, N, K, grid_n, swizzle);
    }
};

template <int Prepack>
struct Bf16GemmFastRes {
    const bf16* A;
    const void* B;
    bf16* C;
    const bf16* residual;
    int N;
    int K;
    int grid_n;
    int swizzle;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_fast_body<Prepack, EpilogueKind::ResidualAdd>(
            it, A, B, C, nullptr, residual, N, K, grid_n, swizzle);
    }
};

template <int Prepack>
struct Bf16GemmFastBiasRes {
    const bf16* A;
    const void* B;
    bf16* C;
    const bf16* bias;
    const bf16* residual;
    int N;
    int K;
    int grid_n;
    int swizzle;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        bf16_gemm_fast_body<Prepack, EpilogueKind::BiasResidualAdd>(
            it, A, B, C, bias, residual, N, K, grid_n, swizzle);
    }
};

// Arbitrary-shape boundary-guarded fallback kernel (handles any M, N, K with all 6 epilogues).
struct Bf16GemmTailKernel {
    const bf16* A;
    const bf16* B;
    bf16* C;
    const bf16* bias;
    const bf16* residual;
    int M;
    int N;
    int K;
    int epi_kind;

    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        const int total = M * N;
        if (idx >= total) return;
        const int r = idx / N;
        const int c = idx % N;
        float acc = 0.0f;
        const bf16* a_row = A + static_cast<size_t>(r) * K;
        for (int k = 0; k < K; ++k) {
            acc += static_cast<float>(a_row[k]) *
                   static_cast<float>(B[static_cast<size_t>(k) * N + c]);
        }
        if (epi_kind == static_cast<int>(EpilogueKind::Bias) ||
            epi_kind == static_cast<int>(EpilogueKind::BiasSiLU) ||
            epi_kind == static_cast<int>(EpilogueKind::BiasResidualAdd)) {
            acc += static_cast<float>(bias[c]);
        }
        if (epi_kind == static_cast<int>(EpilogueKind::SiLU) ||
            epi_kind == static_cast<int>(EpilogueKind::BiasSiLU)) {
            acc = acc / (1.0f + sycl::exp(-acc));
        }
        if (epi_kind == static_cast<int>(EpilogueKind::ResidualAdd) ||
            epi_kind == static_cast<int>(EpilogueKind::BiasResidualAdd)) {
            acc += static_cast<float>(residual[idx]);
        }
        C[idx] = bf16(acc);
    }
};

// P13 Btile192 prepacker kernel (PACK_COL=32).
struct Bf16PrepackBtile192Kernel {
    const bf16* B;
    uint32_t* Bp;
    int N;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = static_cast<int>(it.get_global_linear_id());
        const int n_col_grps = N / kPackCol;
        const int total_grps = (K / 2) * n_col_grps;
        if (gid >= total_grps) return;
        const int kp = gid / n_col_grps;
        const int col_grp = gid % n_col_grps;
        const int ncol = col_grp * kPackCol;
        const uint16_t* src =
            reinterpret_cast<const uint16_t*>(B) + static_cast<size_t>(2 * kp) * N + ncol;
        esimd_simd<uint16_t, kPackCol> lo = esimd::block_load<uint16_t, kPackCol>(src);
        esimd_simd<uint16_t, kPackCol> hi = esimd::block_load<uint16_t, kPackCol>(src + N);
        esimd_simd<uint32_t, kPackCol> packed =
            esimd::convert<uint32_t>(lo) | (esimd::convert<uint32_t>(hi) << 16);

        const int nk = K / kBK;
        const int bn = ncol / kBN;
        const int ntile_base = (ncol % kBN) / kDpasN;
        const int kt = kp / (kBK / 2);
        const int i = kp % (kBK / 2);
        const int kstep = i / (kDpasK / 2);
        const int i_in = i % (kDpasK / 2);
        uint32_t* dst_base = Bp + static_cast<size_t>(bn * nk + kt) * (kBBufBytes / 4) +
                             (kstep * kBNtiles) * 64 + i_in * kDpasN;
#pragma unroll
        for (int c = 0; c < kPackCol / kDpasN; ++c) {
            esimd::block_store<uint32_t, kDpasN>(
                dst_base + (ntile_base + c) * 64,
                packed.template select<kDpasN, 1>(c * kDpasN).read());
        }
    }
};

void validate_bf16_gemm(const TensorView& A, const TensorView& B, const TensorView& C,
                        EpilogueKind epi, const TensorView* bias,
                        const TensorView* residual) {
    if (!A.valid() || !B.valid() || !C.valid() || A.ndim != 2 || B.ndim != 2 || C.ndim != 2) {
        throw AurexException("gemm_bf16 requires valid 2D tensors A[M,K], B[K,N], C[M,N]");
    }
    if (A.dtype != DType::BF16 || C.dtype != DType::BF16) {
        throw AurexException("gemm_bf16 requires BF16 A and C");
    }
    if (B.layout == BLayout::RowMajor && B.dtype != DType::BF16) {
        throw AurexException("gemm_bf16 RowMajor B must be BF16");
    }
    if (A.shape[1] != B.shape[0] || C.shape[0] != A.shape[0] || C.shape[1] != B.shape[1]) {
        throw AurexException("gemm_bf16 dimension mismatch");
    }
    const bool needs_bias = (epi == EpilogueKind::Bias || epi == EpilogueKind::BiasSiLU ||
                             epi == EpilogueKind::BiasResidualAdd);
    const bool needs_res = (epi == EpilogueKind::ResidualAdd ||
                            epi == EpilogueKind::BiasResidualAdd);
    if (needs_bias && (!bias || !bias->valid() || bias->dtype != DType::BF16 ||
                       bias->numel() < B.shape[1])) {
        throw AurexException("gemm_bf16 epilogue requires valid BF16 bias[N]");
    }
    if (needs_res && (!residual || !residual->valid() || residual->dtype != DType::BF16 ||
                      residual->numel() < C.numel())) {
        throw AurexException("gemm_bf16 epilogue requires valid BF16 residual[M,N]");
    }
}

template <int Prepack, EpilogueKind Epi>
void launch_fast_eager(Context& ctx, const TensorView& A, const TensorView& B,
                       const TensorView& C, const TensorView* bias,
                       const TensorView* residual) {
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(B.shape[1]);
    const int grid_m = M / kBM;
    const int grid_n = N / kBN;
    const int wgs = grid_m * grid_n;
    const int swz = choose_swizzle(grid_m, grid_n);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kWG),
                                 sycl::range<1>(kWG));
    if constexpr (Epi == EpilogueKind::None || Epi == EpilogueKind::SiLU) {
        ctx.sycl_queue().parallel_for(
            ndr, Bf16GemmFastNoExtra<Prepack, Epi>{A.ptr<bf16>(), B.data, C.ptr<bf16>(),
                                                   N, K, grid_n, swz});
    } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
        ctx.sycl_queue().parallel_for(
            ndr, Bf16GemmFastBias<Prepack, Epi>{A.ptr<bf16>(), B.data, C.ptr<bf16>(),
                                                bias->ptr<bf16>(), N, K, grid_n, swz});
    } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
        ctx.sycl_queue().parallel_for(
            ndr, Bf16GemmFastRes<Prepack>{A.ptr<bf16>(), B.data, C.ptr<bf16>(),
                                          residual->ptr<bf16>(), N, K, grid_n, swz});
    } else {
        ctx.sycl_queue().parallel_for(
            ndr, Bf16GemmFastBiasRes<Prepack>{A.ptr<bf16>(), B.data, C.ptr<bf16>(),
                                              bias->ptr<bf16>(), residual->ptr<bf16>(),
                                              N, K, grid_n, swz});
    }
}

template <int Prepack, EpilogueKind Epi>
void append_fast_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                    const TensorView& A, const TensorView& B, const TensorView& C,
                    const TensorView* bias, const TensorView* residual) {
    const int M = static_cast<int>(A.shape[0]);
    const int K = static_cast<int>(A.shape[1]);
    const int N = static_cast<int>(B.shape[1]);
    const int grid_m = M / kBM;
    const int grid_n = N / kBN;
    const uint32_t wgs = static_cast<uint32_t>(grid_m * grid_n);
    const int swz = choose_swizzle(grid_m, grid_n);
    const bf16* a_ptr = A.ptr<bf16>();
    const void* b_ptr = B.data;
    bf16* c_ptr = C.ptr<bf16>();

    ze_kernel_handle_t zk = nullptr;
    const std::string key =
        "bf16_gemm_fast_p" + std::to_string(Prepack) + "_e" +
        std::to_string(static_cast<int>(Epi));

    if constexpr (Epi == EpilogueKind::None || Epi == EpilogueKind::SiLU) {
        using KT = Bf16GemmFastNoExtra<Prepack, Epi>;
        zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 7).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "bf16 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "bf16 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "bf16 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(N), &N), "bf16 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(K), &K), "bf16 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(grid_n), &grid_n), "bf16 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(swz), &swz), "bf16 arg6");
    } else if constexpr (Epi == EpilogueKind::Bias || Epi == EpilogueKind::BiasSiLU) {
        using KT = Bf16GemmFastBias<Prepack, Epi>;
        const bf16* bias_ptr = bias->ptr<bf16>();
        zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 8).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "bf16 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "bf16 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "bf16 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bias_ptr), &bias_ptr), "bf16 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "bf16 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "bf16 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "bf16 arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "bf16 arg7");
    } else if constexpr (Epi == EpilogueKind::ResidualAdd) {
        using KT = Bf16GemmFastRes<Prepack>;
        const bf16* res_ptr = residual->ptr<bf16>();
        zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 8).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "bf16 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "bf16 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "bf16 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(res_ptr), &res_ptr), "bf16 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "bf16 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "bf16 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(grid_n), &grid_n), "bf16 arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(swz), &swz), "bf16 arg7");
    } else {
        using KT = Bf16GemmFastBiasRes<Prepack>;
        const bf16* bias_ptr = bias->ptr<bf16>();
        const bf16* res_ptr = residual->ptr<bf16>();
        zk = ctx.kernel_registry().get_or_load<KT>(ctx, key, 9).ze_kernel;
        ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "bf16 arg0");
        ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "bf16 arg1");
        ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "bf16 arg2");
        ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bias_ptr), &bias_ptr), "bf16 arg3");
        ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(res_ptr), &res_ptr), "bf16 arg4");
        ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(N), &N), "bf16 arg5");
        ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(K), &K), "bf16 arg6");
        ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(grid_n), &grid_n), "bf16 arg7");
        ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(swz), &swz), "bf16 arg8");
    }

    ze_check(zeKernelSetGroupSize(zk, kWG, 1, 1), "zeKernelSetGroupSize(bf16_gemm)");
    ze_group_count_t dispatch{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &dispatch, nullptr, 0, nullptr),
             "zeCommandListAppendLaunchKernel(bf16_gemm)");
}

template <int Prepack>
void dispatch_fast_eager(Context& ctx, const TensorView& A, const TensorView& B,
                         const TensorView& C, EpilogueKind epi,
                         const TensorView* bias, const TensorView* residual) {
    switch (epi) {
        case EpilogueKind::None:
            launch_fast_eager<Prepack, EpilogueKind::None>(ctx, A, B, C, bias, residual);
            return;
        case EpilogueKind::Bias:
            launch_fast_eager<Prepack, EpilogueKind::Bias>(ctx, A, B, C, bias, residual);
            return;
        case EpilogueKind::SiLU:
            launch_fast_eager<Prepack, EpilogueKind::SiLU>(ctx, A, B, C, bias, residual);
            return;
        case EpilogueKind::BiasSiLU:
            launch_fast_eager<Prepack, EpilogueKind::BiasSiLU>(ctx, A, B, C, bias, residual);
            return;
        case EpilogueKind::ResidualAdd:
            launch_fast_eager<Prepack, EpilogueKind::ResidualAdd>(ctx, A, B, C, bias, residual);
            return;
        case EpilogueKind::BiasResidualAdd:
            launch_fast_eager<Prepack, EpilogueKind::BiasResidualAdd>(ctx, A, B, C, bias, residual);
            return;
    }
}

template <int Prepack>
void dispatch_fast_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                      const TensorView& A, const TensorView& B, const TensorView& C,
                      EpilogueKind epi, const TensorView* bias,
                      const TensorView* residual) {
    switch (epi) {
        case EpilogueKind::None:
            append_fast_l0<Prepack, EpilogueKind::None>(ctx, cmd_list, A, B, C, bias, residual);
            return;
        case EpilogueKind::Bias:
            append_fast_l0<Prepack, EpilogueKind::Bias>(ctx, cmd_list, A, B, C, bias, residual);
            return;
        case EpilogueKind::SiLU:
            append_fast_l0<Prepack, EpilogueKind::SiLU>(ctx, cmd_list, A, B, C, bias, residual);
            return;
        case EpilogueKind::BiasSiLU:
            append_fast_l0<Prepack, EpilogueKind::BiasSiLU>(ctx, cmd_list, A, B, C, bias, residual);
            return;
        case EpilogueKind::ResidualAdd:
            append_fast_l0<Prepack, EpilogueKind::ResidualAdd>(ctx, cmd_list, A, B, C, bias, residual);
            return;
        case EpilogueKind::BiasResidualAdd:
            append_fast_l0<Prepack, EpilogueKind::BiasResidualAdd>(ctx, cmd_list, A, B, C, bias, residual);
            return;
    }
}

} // namespace

size_t btile192_bf16_bytes(int64_t K, int64_t N) {
    if (K <= 0 || N <= 0 || (K % kBK != 0) || (N % kBN != 0)) {
        throw AurexException("btile192_bf16 requires K % 32 == 0 and N % 192 == 0");
    }
    return static_cast<size_t>(K) * static_cast<size_t>(N) * sizeof(bf16);
}

void pack_b_btile192_bf16(Context& ctx, const TensorView& B_rowmajor,
                          const TensorView& B_packed_out) {
    const int K = static_cast<int>(B_rowmajor.shape[0]);
    const int N = static_cast<int>(B_rowmajor.shape[1]);
    const size_t need = btile192_bf16_bytes(K, N);
    if (!B_rowmajor.valid() || !B_packed_out.valid() ||
        B_rowmajor.dtype != DType::BF16 || B_packed_out.nbytes() < need) {
        throw AurexException("pack_b_btile192_bf16 invalid buffer or dtype");
    }
    const int total_grps = (K / 2) * (N / kPackCol);
    constexpr int wg = 64;
    const int wgs = (total_grps + wg - 1) / wg;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        Bf16PrepackBtile192Kernel{B_rowmajor.ptr<bf16>(), B_packed_out.ptr<uint32_t>(), N, K});
}

void gemm_bf16(Context& ctx, const TensorView& A, const TensorView& B,
               const TensorView& C, EpilogueKind epi,
               const TensorView* bias, const TensorView* residual) {
    validate_bf16_gemm(A, B, C, epi, bias, residual);
    const int64_t M = A.shape[0];
    const int64_t K = A.shape[1];
    const int64_t N = B.shape[1];
    const bool aligned_fast = (M % kBM == 0) && (N % kBN == 0) && (K % kBK == 0);

    if (B.layout == BLayout::Btile192) {
        if (!aligned_fast) {
            throw AurexException("gemm_bf16 Btile192 requires M%256==0, N%192==0, K%32==0");
        }
        dispatch_fast_eager<2>(ctx, A, B, C, epi, bias, residual);
        return;
    }

    if (aligned_fast) {
        dispatch_fast_eager<0>(ctx, A, B, C, epi, bias, residual);
        return;
    }

    const int total = static_cast<int>(M * N);
    constexpr int wg = 256;
    const int wgs = (total + wg - 1) / wg;
    const bf16* b_ptr = bias ? bias->ptr<bf16>() : nullptr;
    const bf16* r_ptr = residual ? residual->ptr<bf16>() : nullptr;
    ctx.sycl_queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * wg), sycl::range<1>(wg)),
        Bf16GemmTailKernel{A.ptr<bf16>(), B.ptr<bf16>(), C.ptr<bf16>(), b_ptr, r_ptr,
                           static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                           static_cast<int>(epi)});
}

namespace detail {

std::string append_gemm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& A, const TensorView& B,
                                const TensorView& C, EpilogueKind epi,
                                const TensorView* bias,
                                const TensorView* residual) {
    validate_bf16_gemm(A, B, C, epi, bias, residual);
    const int64_t M = A.shape[0];
    const int64_t K = A.shape[1];
    const int64_t N = B.shape[1];
    const bool aligned_fast = (M % kBM == 0) && (N % kBN == 0) && (K % kBK == 0);

    if (B.layout == BLayout::Btile192) {
        if (!aligned_fast) {
            throw AurexException("gemm_bf16 Btile192 requires M%256==0, N%192==0, K%32==0");
        }
        dispatch_fast_l0<2>(ctx, cmd_list, A, B, C, epi, bias, residual);
        return std::string("gemm_bf16_esimd_btile192_dpasw[") + epilogue_name(epi) + "]";
    }

    if (aligned_fast) {
        dispatch_fast_l0<0>(ctx, cmd_list, A, B, C, epi, bias, residual);
        return std::string("gemm_bf16_esimd_nopack_dpasw[") + epilogue_name(epi) + "]";
    }

    const int m_i = static_cast<int>(M);
    const int n_i = static_cast<int>(N);
    const int k_i = static_cast<int>(K);
    const int epi_i = static_cast<int>(epi);
    const bf16* a_ptr = A.ptr<bf16>();
    const bf16* b_ptr = B.ptr<bf16>();
    bf16* c_ptr = C.ptr<bf16>();
    const bf16* bias_ptr = bias ? bias->ptr<bf16>() : nullptr;
    const bf16* res_ptr = residual ? residual->ptr<bf16>() : nullptr;

    ze_kernel_handle_t zk =
        ctx.kernel_registry().get_or_load<Bf16GemmTailKernel>(ctx, "bf16_gemm_tail", 9).ze_kernel;
    ze_check(zeKernelSetArgumentValue(zk, 0, sizeof(a_ptr), &a_ptr), "tail arg0");
    ze_check(zeKernelSetArgumentValue(zk, 1, sizeof(b_ptr), &b_ptr), "tail arg1");
    ze_check(zeKernelSetArgumentValue(zk, 2, sizeof(c_ptr), &c_ptr), "tail arg2");
    ze_check(zeKernelSetArgumentValue(zk, 3, sizeof(bias_ptr), &bias_ptr), "tail arg3");
    ze_check(zeKernelSetArgumentValue(zk, 4, sizeof(res_ptr), &res_ptr), "tail arg4");
    ze_check(zeKernelSetArgumentValue(zk, 5, sizeof(m_i), &m_i), "tail arg5");
    ze_check(zeKernelSetArgumentValue(zk, 6, sizeof(n_i), &n_i), "tail arg6");
    ze_check(zeKernelSetArgumentValue(zk, 7, sizeof(k_i), &k_i), "tail arg7");
    ze_check(zeKernelSetArgumentValue(zk, 8, sizeof(epi_i), &epi_i), "tail arg8");

    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((M * N + wg - 1) / wg);
    ze_check(zeKernelSetGroupSize(zk, wg, 1, 1), "zeKernelSetGroupSize(bf16_tail)");
    ze_group_count_t dispatch{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &dispatch, nullptr, 0, nullptr),
             "zeCommandListAppendLaunchKernel(bf16_tail)");
    return std::string("gemm_bf16_tail[") + epilogue_name(epi) + "]";
}

} // namespace detail
} // namespace aurex
