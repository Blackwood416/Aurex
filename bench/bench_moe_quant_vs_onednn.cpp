#include "aurex/aurex.hpp"
#include "aurex/ops_moe_quant.hpp"

#include <dnnl.hpp>
#include <dnnl_sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace aurex;

namespace {

double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

template <typename Fn>
double median_us(Fn&& fn, int warmup, int samples) {
    for (int w = 0; w < warmup; ++w) fn();
    std::vector<double> t;
    t.reserve(samples);
    for (int s = 0; s < samples; ++s) {
        const double t0 = now_us();
        fn();
        t.push_back(now_us() - t0);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

void fill_bf16(std::vector<bf16>& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-0.4f, 0.4f);
    for (auto& x : v) x = bf16(d(rng));
}

void fill_f32(std::vector<float>& v, uint32_t seed, float lo = -0.5f, float hi = 0.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& x : v) x = d(rng);
}

void fill_i8(std::vector<int8_t>& v, uint32_t seed, int lo = -24, int hi = 24) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> d(lo, hi);
    for (auto& x : v) x = static_cast<int8_t>(d(rng));
}

struct RowSummary {
    std::string category;
    std::string name;
    double onednn_us;
    double aurex_us;
    double metric_onednn;
    double metric_aurex;
    std::string unit;
    std::string aurex_path;
    int verify_errs;
};

std::vector<RowSummary> g_results;

void record_row(const std::string& cat, const std::string& name,
                double onednn_us, double aurex_us,
                double work_units, const std::string& unit,
                const std::string& aurex_path, int errs) {
    const double m_dnn = (unit == "TFLOPS" || unit == "TOPS")
                             ? (work_units / (onednn_us * 1e6))
                             : (work_units / (onednn_us * 1e3));
    const double m_aur = (unit == "TFLOPS" || unit == "TOPS")
                             ? (work_units / (aurex_us * 1e6))
                             : (work_units / (aurex_us * 1e3));
    const double ratio = onednn_us / aurex_us;
    const char* tag = (ratio >= 1.03) ? "WIN " : (ratio <= 0.97 ? "LOSE" : "TIE ");
    std::printf("  %-28s | oneDNN %8.2f us (%6.2f %s) | Aurex %8.2f us (%6.2f %s) | %5.2fx [%s] err=%d | %s\n",
                name.c_str(), onednn_us, m_dnn, unit.c_str(),
                aurex_us, m_aur, unit.c_str(), ratio, tag, errs, aurex_path.c_str());
    g_results.push_back({cat, name, onednn_us, aurex_us, m_dnn, m_aur, unit, aurex_path, errs});
}

int verify_bf16_pair(Context& ctx, const TensorView& dA, const TensorView& dB, size_t n) {
    const size_t check_n = std::min<size_t>(n, 65536);
    std::vector<bf16> ha(check_n), hb(check_n);
    ctx.copy_sync(ha.data(), dA.data, check_n * sizeof(bf16));
    ctx.copy_sync(hb.data(), dB.data, check_n * sizeof(bf16));
    int errs = 0;
    for (size_t i = 0; i < check_n; ++i) {
        const float a = static_cast<float>(ha[i]);
        const float b = static_cast<float>(hb[i]);
        const float diff = std::abs(a - b);
        const float tol = 5e-2f + 3.5e-2f * std::max(std::abs(a), std::abs(b));
        if (!(diff <= tol) || std::isnan(a) || std::isnan(b)) ++errs;
    }
    return errs;
}

// Helper for batched native L0 Regular Command List benchmarking.
struct L0BenchCmdList {
    Context& ctx;
    ze_command_list_handle_t cl = nullptr;
    std::string kernel_name;

    template <typename RecordFn>
    L0BenchCmdList(Context& c, int reps, RecordFn&& fn) : ctx(c) {
        ze_command_list_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
        desc.commandQueueGroupOrdinal = ctx.compute_ordinal();
        desc.flags = 0;
        ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &desc, &cl),
                 "zeCommandListCreate(bench)");
        for (int r = 0; r < reps; ++r) {
            std::string k = fn(cl);
            if (r == 0) kernel_name = std::move(k);
        }
        ze_check(zeCommandListClose(cl), "zeCommandListClose(bench)");
    }

    ~L0BenchCmdList() {
        if (cl) (void)zeCommandListDestroy(cl);
    }

    void replay() { ctx.execute_command_list(cl, true); }
};

// =========================================================================
// 1. MoE Grouped GEMM BF16 vs oneDNN Per-Expert Matmul
// =========================================================================
void bench_grouped_gemm_vs_onednn(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                                  DeviceArena& arena) {
    std::printf("\n=== [1] MoE Grouped GEMM BF16 (Aurex Single-Launch Dynamic Tile vs oneDNN Per-Expert Matmul) ===\n");
    struct Case {
        const char* label;
        std::vector<int32_t> counts;
        int N, K;
        bool trans_b;
        int reps;
    };

    const std::vector<Case> cases = {
        {"8E_skew_1024x2048x2048_NT",   {256, 0, 192, 64, 320, 0, 128, 64}, 2048, 2048, true, 10},
        {"16E_skew_2048x2560x2560_NT",  {384, 0, 128, 17, 256, 64, 0, 192, 512, 33, 0, 128, 96, 0, 174, 64}, 2560, 2560, true, 5},
        {"8E_unif_2048x2048x2048_NT",   {256, 256, 256, 256, 256, 256, 256, 256}, 2048, 2048, true, 6},
        {"8E_unif_2048x2048x2048_NN",   {256, 256, 256, 256, 256, 256, 256, 256}, 2048, 2048, false, 6},
        {"8E_small_64x2048x2048_NT",    {16, 0, 8, 12, 0, 20, 0, 8}, 2048, 2048, true, 20},
    };

    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    for (const auto& c : cases) {
        arena.reset();
        const int E = static_cast<int>(c.counts.size());
        std::vector<int32_t> h_off(E + 1, 0);
        for (int e = 0; e < E; ++e) h_off[e + 1] = h_off[e] + c.counts[e];
        const int T = h_off[E];

        const size_t nA = static_cast<size_t>(T) * c.K;
        const size_t nW = static_cast<size_t>(E) * c.N * c.K;
        const size_t nC = static_cast<size_t>(T) * c.N;

        std::vector<bf16> hA(std::min<size_t>(nA, 1 << 20));
        std::vector<bf16> hW(std::min<size_t>(nW, 1 << 20));
        fill_bf16(hA, 101 + T);
        fill_bf16(hW, 202 + E);

        auto dA = TensorView::make_2d(arena.allocate(nA * 2), T, c.K, DType::BF16);
        auto dW = c.trans_b
                      ? TensorView::make_3d(arena.allocate(nW * 2), E, c.N, c.K, DType::BF16)
                      : TensorView::make_3d(arena.allocate(nW * 2), E, c.K, c.N, DType::BF16);
        auto dOff = TensorView::make_1d(arena.allocate(h_off.size() * 4), E + 1, DType::I32);
        auto dC_aur = TensorView::make_2d(arena.allocate(nC * 2), T, c.N, DType::BF16);
        auto dC_dnn = TensorView::make_2d(arena.allocate(nC * 2), T, c.N, DType::BF16);

        for (size_t off = 0; off < nA; off += hA.size())
            ctx.copy_sync(static_cast<bf16*>(dA.data) + off, hA.data(), std::min(hA.size(), nA - off) * 2);
        for (size_t off = 0; off < nW; off += hW.size())
            ctx.copy_sync(static_cast<bf16*>(dW.data) + off, hW.data(), std::min(hW.size(), nW - off) * 2);
        ctx.copy_sync(dOff.data, h_off.data(), dOff.nbytes());

        // oneDNN per-expert matmul primitives (only active count > 0 experts)
        struct ExpertPrim {
            dnnl::matmul prim;
            std::unordered_map<int, dnnl::memory> args;
        };
        std::vector<ExpertPrim> expert_prims;
        size_t max_sp = 0;
        std::vector<dnnl::matmul::primitive_desc> pds;
        std::vector<int> active_e;
        for (int e = 0; e < E; ++e) {
            if (c.counts[e] <= 0) continue;
            auto a_md = dnnl::memory::desc({c.counts[e], c.K}, dt::bf16, tag::ab);
            auto w_md = dnnl::memory::desc({c.K, c.N}, dt::bf16, c.trans_b ? tag::ba : tag::ab);
            auto c_md = dnnl::memory::desc({c.counts[e], c.N}, dt::bf16, tag::ab);
            dnnl::primitive_attr attr;
            attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
            dnnl::matmul::primitive_desc pd(eng, a_md, w_md, c_md, attr);
            max_sp = std::max(max_sp, pd.scratchpad_desc().get_size());
            pds.push_back(pd);
            active_e.push_back(e);
        }
        void* sp_ptr = max_sp > 0 ? arena.allocate(max_sp, 256) : nullptr;
        for (size_t idx = 0; idx < active_e.size(); ++idx) {
            const int e = active_e[idx];
            const auto& pd = pds[idx];
            const int s = h_off[e];
            auto a_mem = dnnl::sycl_interop::make_memory(
                pd.src_desc(), eng, dnnl::sycl_interop::memory_kind::usm,
                static_cast<bf16*>(dA.data) + static_cast<size_t>(s) * c.K);
            auto w_mem = dnnl::sycl_interop::make_memory(
                pd.weights_desc(), eng, dnnl::sycl_interop::memory_kind::usm,
                static_cast<bf16*>(dW.data) + static_cast<size_t>(e) * c.N * c.K);
            auto c_mem = dnnl::sycl_interop::make_memory(
                pd.dst_desc(), eng, dnnl::sycl_interop::memory_kind::usm,
                static_cast<bf16*>(dC_dnn.data) + static_cast<size_t>(s) * c.N);
            auto sp_mem = dnnl::sycl_interop::make_memory(
                pd.scratchpad_desc(), eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);
            expert_prims.push_back({dnnl::matmul(pd), {
                {DNNL_ARG_SRC, a_mem}, {DNNL_ARG_WEIGHTS, w_mem},
                {DNNL_ARG_DST, c_mem}, {DNNL_ARG_SCRATCHPAD, sp_mem}}});
        }

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r) {
                for (auto& ep : expert_prims) ep.prim.execute(strm, ep.args);
            }
            strm.wait();
        }, 3, 10) / c.reps;

        L0BenchCmdList l0(ctx, c.reps, [&](ze_command_list_handle_t cl) {
            return detail::append_grouped_gemm_bf16_l0(ctx, cl, dA, dW, dOff, dC_aur, c.trans_b, nullptr);
        });
        const double t_aur = median_us([&]() { l0.replay(); }, 3, 10) / c.reps;

        const int errs = verify_bf16_pair(ctx, dC_aur, dC_dnn, nC);
        record_row("MOE_GROUPED", c.label, t_dnn, t_aur, 2.0 * T * c.N * c.K, "TFLOPS",
                   l0.kernel_name, errs);
    }
}

// =========================================================================
// 2. W8A16 Grouped Weight-Only GEMV vs oneDNN Weight-Only s8/u8 Matmul
// =========================================================================
void bench_w8a16_gemv_vs_onednn(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                                DeviceArena& arena) {
    std::printf("\n=== [2] W8A16 Grouped GEMV (lm_head_q8 & 4096x4096 vs oneDNN Weight-Only s8/u8 Matmul) ===\n");
    struct Case {
        const char* label;
        int rows, N, K, gs;
        bool is_u8;
        int reps;
    };
    const Case cases[] = {
        {"lm_head_r1_151936x2560_i8", 1, 151936, 2560, 64, false,  5},
        {"lm_head_r4_151936x2560_i8", 4, 151936, 2560, 64, false,  5},
        {"gemv_r1_4096x4096_i8_gs64", 1,   4096, 4096, 64, false, 20},
        {"gemv_r4_4096x4096_i8_gs64", 4,   4096, 4096, 64, false, 20},
        {"gemv_r1_4096x4096_u8_gs64", 1,   4096, 4096, 64, true,  20},
        {"gemv_r4_4096x4096_u8_gs64", 4,   4096, 4096, 64, true,  20},
    };

    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    for (const auto& c : cases) {
        arena.reset();
        const int num_groups = c.K / c.gs;
        const size_t nW = static_cast<size_t>(c.N) * c.K;
        const size_t nSc = static_cast<size_t>(c.N) * num_groups;
        const size_t nX = static_cast<size_t>(c.rows) * c.K;
        const size_t nY = static_cast<size_t>(c.rows) * c.N;

        // Tile-generate realistic quantized weights quickly for huge lm_head shapes.
        const int tile_n = std::min(c.N, 1024);
        std::vector<float> hWf_tile(static_cast<size_t>(tile_n) * c.K);
        fill_f32(hWf_tile, 301 + c.N, -0.5f, 0.5f);

        std::vector<int8_t> hWq_i8;
        std::vector<uint8_t> hWq_u8, hZp_u8;
        std::vector<float> hSc_tile;
        if (c.is_u8) {
            quantize_uint8_asym_group_host(hWf_tile.data(), tile_n, c.K, c.gs, hWq_u8, hSc_tile, hZp_u8);
        } else {
            quantize_int8_sym_group_host(hWf_tile.data(), tile_n, c.K, c.gs, hWq_i8, hSc_tile);
        }

        auto dW = TensorView::make_2d(arena.allocate(nW), c.N, c.K, c.is_u8 ? DType::U8 : DType::I8);
        auto dSc = TensorView::make_2d(arena.allocate(nSc * 4), c.N, num_groups, DType::F32);
        // oneDNN expects grouped scales/zp in plain [num_groups, N] row-major (tag::ab) layout!
        void* dSc_dnn = arena.allocate(nSc * 4);
        TensorView dZp;
        void* dZp_dnn = nullptr;
        const TensorView* zp_ptr = nullptr;
        if (c.is_u8) {
            dZp = TensorView::make_2d(arena.allocate(nSc), c.N, num_groups, DType::U8);
            dZp_dnn = arena.allocate(nSc);
            zp_ptr = &dZp;
        }
        std::vector<float> hSc_ab(nSc);
        std::vector<uint8_t> hZp_ab(c.is_u8 ? nSc : 0);
        for (int n0 = 0; n0 < c.N; n0 += tile_n) {
            const int chunk_n = std::min(tile_n, c.N - n0);
            ctx.copy_sync(static_cast<uint8_t*>(dW.data) + static_cast<size_t>(n0) * c.K,
                          c.is_u8 ? static_cast<const void*>(hWq_u8.data()) : static_cast<const void*>(hWq_i8.data()),
                          static_cast<size_t>(chunk_n) * c.K);
            ctx.copy_sync(static_cast<float*>(dSc.data) + static_cast<size_t>(n0) * num_groups,
                          hSc_tile.data(),
                          static_cast<size_t>(chunk_n) * num_groups * 4);
            for (int cn = 0; cn < chunk_n; ++cn) {
                for (int g = 0; g < num_groups; ++g) {
                    hSc_ab[static_cast<size_t>(g) * c.N + (n0 + cn)] = hSc_tile[static_cast<size_t>(cn) * num_groups + g];
                }
            }
            if (c.is_u8) {
                ctx.copy_sync(static_cast<uint8_t*>(dZp.data) + static_cast<size_t>(n0) * num_groups,
                              hZp_u8.data(),
                              static_cast<size_t>(chunk_n) * num_groups);
                for (int cn = 0; cn < chunk_n; ++cn) {
                    for (int g = 0; g < num_groups; ++g) {
                        hZp_ab[static_cast<size_t>(g) * c.N + (n0 + cn)] = hZp_u8[static_cast<size_t>(cn) * num_groups + g];
                    }
                }
            }
        }
        ctx.copy_sync(dSc_dnn, hSc_ab.data(), nSc * 4);
        if (c.is_u8) ctx.copy_sync(dZp_dnn, hZp_ab.data(), nSc);

        std::vector<bf16> hX(nX);
        fill_bf16(hX, 302 + c.rows);
        auto dX = (c.rows == 1) ? TensorView::make_1d(arena.allocate(nX * 2), c.K, DType::BF16)
                                : TensorView::make_2d(arena.allocate(nX * 2), c.rows, c.K, DType::BF16);
        auto dY_aur = (c.rows == 1) ? TensorView::make_1d(arena.allocate(nY * 2), c.N, DType::BF16)
                                    : TensorView::make_2d(arena.allocate(nY * 2), c.rows, c.N, DType::BF16);
        auto dY_dnn = TensorView::make_2d(arena.allocate(nY * 2), c.rows, c.N, DType::BF16);
        ctx.copy_sync(dX.data, hX.data(), nX * 2);

        // oneDNN weight-only matmul: X[rows, K] bf16 @ W[K, N] (s8/u8, ba) with grouped scales/zp (ab)
        auto x_md = dnnl::memory::desc({c.rows, c.K}, dt::bf16, tag::ab);
        auto w_md = dnnl::memory::desc({c.K, c.N}, c.is_u8 ? dt::u8 : dt::s8, tag::ba);
        auto y_md = dnnl::memory::desc({c.rows, c.N}, dt::bf16, tag::ab);
        auto sc_md = dnnl::memory::desc({num_groups, c.N}, dt::f32, tag::ab);
        auto zp_md = dnnl::memory::desc({num_groups, c.N}, dt::u8, tag::ab);

        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        attr.set_fpmath_mode(dnnl::fpmath_mode::bf16, true);
        attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1), {c.gs, 1}, dt::f32);
        if (c.is_u8) {
            attr.set_zero_points(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1), {c.gs, 1}, dt::u8);
        }

        dnnl::matmul::primitive_desc pd(eng, x_md, w_md, y_md, attr);
        dnnl::matmul prim(pd);
        auto sp_md = pd.scratchpad_desc();
        void* sp_ptr = sp_md.get_size() > 0 ? arena.allocate(sp_md.get_size(), 256) : nullptr;
        auto x_mem = dnnl::sycl_interop::make_memory(x_md, eng, dnnl::sycl_interop::memory_kind::usm, dX.data);
        auto w_mem = dnnl::sycl_interop::make_memory(w_md, eng, dnnl::sycl_interop::memory_kind::usm, dW.data);
        auto y_mem = dnnl::sycl_interop::make_memory(y_md, eng, dnnl::sycl_interop::memory_kind::usm, dY_dnn.data);
        auto sc_mem = dnnl::sycl_interop::make_memory(sc_md, eng, dnnl::sycl_interop::memory_kind::usm, dSc_dnn);
        auto sp_mem = dnnl::sycl_interop::make_memory(sp_md, eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);

        std::unordered_map<int, dnnl::memory> args = {
            {DNNL_ARG_SRC, x_mem}, {DNNL_ARG_WEIGHTS, w_mem}, {DNNL_ARG_DST, y_mem},
            {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, sc_mem}, {DNNL_ARG_SCRATCHPAD, sp_mem}};
        if (c.is_u8) {
            auto zp_mem = dnnl::sycl_interop::make_memory(zp_md, eng, dnnl::sycl_interop::memory_kind::usm, dZp_dnn);
            args[DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS] = zp_mem;
        }

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r) prim.execute(strm, args);
            strm.wait();
        }, 3, 10) / c.reps;

        L0BenchCmdList l0(ctx, c.reps, [&](ze_command_list_handle_t cl) {
            return detail::append_gemv_w8a16_bf16_l0(ctx, cl, dW, dSc, dX, dY_aur, c.gs, zp_ptr, nullptr);
        });
        const double t_aur = median_us([&]() { l0.replay(); }, 3, 10) / c.reps;

        const int errs = verify_bf16_pair(ctx, dY_aur, dY_dnn, nY);
        const double bytes = static_cast<double>(nW) + static_cast<double>(nSc) * (c.is_u8 ? 5.0 : 4.0) +
                             static_cast<double>(nX + nY) * 2.0;
        record_row("W8A16_GEMV", c.label, t_dnn, t_aur, bytes, "GB/s", l0.kernel_name, errs);
    }
}

// =========================================================================
// 3. W8A16 Grouped Weight-Only GEMM vs oneDNN Weight-Only s8/u8 Matmul
// =========================================================================
void bench_w8a16_gemm_vs_onednn(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                                DeviceArena& arena) {
    std::printf("\n=== [3] W8A16 Grouped GEMM (Aurex ESIMD XMX On-The-Fly Dequant vs oneDNN Weight-Only Matmul) ===\n");
    struct Case {
        const char* label;
        int M, N, K, gs;
        bool is_u8;
        int reps;
    };
    const Case cases[] = {
        {"128x4096x4096_i8_gs64",   128,  4096, 4096, 64, false, 10},
        {"512x4096x4096_i8_gs64",   512,  4096, 4096, 64, false,  6},
        {"512x4096x4096_u8_gs64",   512,  4096, 4096, 64, true,   6},
        {"128x32768x2560_lmhd_i8",  128, 32768, 2560, 64, false,  5},
    };

    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    for (const auto& c : cases) {
        arena.reset();
        const int num_groups = c.K / c.gs;
        const size_t nA = static_cast<size_t>(c.M) * c.K;
        const size_t nW = static_cast<size_t>(c.N) * c.K;
        const size_t nSc = static_cast<size_t>(c.N) * num_groups;
        const size_t nC = static_cast<size_t>(c.M) * c.N;

        const int tile_n = std::min(c.N, 1024);
        std::vector<bf16> hA(std::min<size_t>(nA, 1 << 20));
        std::vector<float> hWf_tile(static_cast<size_t>(tile_n) * c.K);
        fill_bf16(hA, 401 + c.M);
        fill_f32(hWf_tile, 402 + c.N, -0.5f, 0.5f);

        std::vector<int8_t> hWq_i8;
        std::vector<uint8_t> hWq_u8, hZp_u8;
        std::vector<float> hSc_tile;
        if (c.is_u8) quantize_uint8_asym_group_host(hWf_tile.data(), tile_n, c.K, c.gs, hWq_u8, hSc_tile, hZp_u8);
        else quantize_int8_sym_group_host(hWf_tile.data(), tile_n, c.K, c.gs, hWq_i8, hSc_tile);

        auto dA = TensorView::make_2d(arena.allocate(nA * 2), c.M, c.K, DType::BF16);
        auto dW = TensorView::make_2d(arena.allocate(nW), c.N, c.K, c.is_u8 ? DType::U8 : DType::I8);
        auto dSc = TensorView::make_2d(arena.allocate(nSc * 4), c.N, num_groups, DType::F32);
        void* dSc_dnn = arena.allocate(nSc * 4);
        auto dC_aur = TensorView::make_2d(arena.allocate(nC * 2), c.M, c.N, DType::BF16);
        auto dC_dnn = TensorView::make_2d(arena.allocate(nC * 2), c.M, c.N, DType::BF16);
        TensorView dZp;
        void* dZp_dnn = nullptr;
        const TensorView* zp_ptr = nullptr;
        if (c.is_u8) {
            dZp = TensorView::make_2d(arena.allocate(nSc), c.N, num_groups, DType::U8);
            dZp_dnn = arena.allocate(nSc);
            zp_ptr = &dZp;
        }

        for (size_t off = 0; off < nA; off += hA.size())
            ctx.copy_sync(static_cast<bf16*>(dA.data) + off, hA.data(), std::min(hA.size(), nA - off) * 2);
        std::vector<float> hSc_ab(nSc);
        std::vector<uint8_t> hZp_ab(c.is_u8 ? nSc : 0);
        for (int n0 = 0; n0 < c.N; n0 += tile_n) {
            const int chunk_n = std::min(tile_n, c.N - n0);
            ctx.copy_sync(static_cast<uint8_t*>(dW.data) + static_cast<size_t>(n0) * c.K,
                          c.is_u8 ? static_cast<const void*>(hWq_u8.data()) : static_cast<const void*>(hWq_i8.data()),
                          static_cast<size_t>(chunk_n) * c.K);
            ctx.copy_sync(static_cast<float*>(dSc.data) + static_cast<size_t>(n0) * num_groups,
                          hSc_tile.data(), static_cast<size_t>(chunk_n) * num_groups * 4);
            for (int cn = 0; cn < chunk_n; ++cn) {
                for (int g = 0; g < num_groups; ++g) {
                    hSc_ab[static_cast<size_t>(g) * c.N + (n0 + cn)] = hSc_tile[static_cast<size_t>(cn) * num_groups + g];
                }
            }
            if (c.is_u8) {
                ctx.copy_sync(static_cast<uint8_t*>(dZp.data) + static_cast<size_t>(n0) * num_groups,
                              hZp_u8.data(), static_cast<size_t>(chunk_n) * num_groups);
                for (int cn = 0; cn < chunk_n; ++cn) {
                    for (int g = 0; g < num_groups; ++g) {
                        hZp_ab[static_cast<size_t>(g) * c.N + (n0 + cn)] = hZp_u8[static_cast<size_t>(cn) * num_groups + g];
                    }
                }
            }
        }
        ctx.copy_sync(dSc_dnn, hSc_ab.data(), nSc * 4);
        if (c.is_u8) ctx.copy_sync(dZp_dnn, hZp_ab.data(), nSc);

        auto a_md = dnnl::memory::desc({c.M, c.K}, dt::bf16, tag::ab);
        auto w_md = dnnl::memory::desc({c.K, c.N}, c.is_u8 ? dt::u8 : dt::s8, tag::ba);
        auto c_md = dnnl::memory::desc({c.M, c.N}, dt::bf16, tag::ab);
        auto sc_md = dnnl::memory::desc({num_groups, c.N}, dt::f32, tag::ab);
        auto zp_md = dnnl::memory::desc({num_groups, c.N}, dt::u8, tag::ab);

        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        attr.set_fpmath_mode(dnnl::fpmath_mode::bf16, true);
        attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1), {c.gs, 1}, dt::f32);
        if (c.is_u8) attr.set_zero_points(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1), {c.gs, 1}, dt::u8);

        dnnl::matmul::primitive_desc pd(eng, a_md, w_md, c_md, attr);
        dnnl::matmul prim(pd);
        auto sp_md = pd.scratchpad_desc();
        void* sp_ptr = sp_md.get_size() > 0 ? arena.allocate(sp_md.get_size(), 256) : nullptr;
        auto a_mem = dnnl::sycl_interop::make_memory(a_md, eng, dnnl::sycl_interop::memory_kind::usm, dA.data);
        auto w_mem = dnnl::sycl_interop::make_memory(w_md, eng, dnnl::sycl_interop::memory_kind::usm, dW.data);
        auto c_mem = dnnl::sycl_interop::make_memory(c_md, eng, dnnl::sycl_interop::memory_kind::usm, dC_dnn.data);
        auto sc_mem = dnnl::sycl_interop::make_memory(sc_md, eng, dnnl::sycl_interop::memory_kind::usm, dSc_dnn);
        auto sp_mem = dnnl::sycl_interop::make_memory(sp_md, eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);

        std::unordered_map<int, dnnl::memory> args = {
            {DNNL_ARG_SRC, a_mem}, {DNNL_ARG_WEIGHTS, w_mem}, {DNNL_ARG_DST, c_mem},
            {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, sc_mem}, {DNNL_ARG_SCRATCHPAD, sp_mem}};
        if (c.is_u8) {
            auto zp_mem = dnnl::sycl_interop::make_memory(zp_md, eng, dnnl::sycl_interop::memory_kind::usm, dZp_dnn);
            args[DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS] = zp_mem;
        }

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r) prim.execute(strm, args);
            strm.wait();
        }, 3, 10) / c.reps;

        L0BenchCmdList l0(ctx, c.reps, [&](ze_command_list_handle_t cl) {
            return detail::append_gemm_w8a16_bf16_l0(ctx, cl, dA, dW, dSc, dC_aur, c.gs, zp_ptr, nullptr);
        });
        const double t_aur = median_us([&]() { l0.replay(); }, 3, 10) / c.reps;

        const int errs = verify_bf16_pair(ctx, dC_aur, dC_dnn, nC);
        record_row("W8A16_GEMM", c.label, t_dnn, t_aur, 2.0 * c.M * c.N * c.K, "TFLOPS",
                   l0.kernel_name, errs);
    }
}

// =========================================================================
// 4. W8A8 Dynamic Quantized GEMM vs oneDNN s8 x s8 + per-row/per-col scales
// =========================================================================
void bench_w8a8_gemm_vs_onednn(Context& ctx, dnnl::engine& eng, dnnl::stream& strm,
                               DeviceArena& arena) {
    std::printf("\n=== [4] W8A8 Dynamic Quantized GEMM (Aurex INT8 XMX Fused Epilogue vs oneDNN s8s8+scales) ===\n");
    struct Case {
        const char* label;
        int M, N, K;
        bool with_bias;
        int reps;
    };
    const Case cases[] = {
        {"128x2560x2560_w8a8",       128, 2560, 2560, false, 10},
        {"512x4096x4096_w8a8",       512, 4096, 4096, false,  6},
        {"1024x4096x4096_w8a8",     1024, 4096, 4096, false,  5},
        {"2048x4096x2048_w8a8_bias",2048, 4096, 2048, true,   5},
    };

    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    for (const auto& c : cases) {
        arena.reset();
        const size_t nA = static_cast<size_t>(c.M) * c.K;
        const size_t nW = static_cast<size_t>(c.N) * c.K;
        const size_t nC = static_cast<size_t>(c.M) * c.N;

        std::vector<int8_t> hA(std::min<size_t>(nA, 1 << 20)), hW(std::min<size_t>(nW, 1 << 20));
        std::vector<float> hAs(c.M), hWs(c.N);
        std::vector<bf16> hBias(c.N);
        fill_i8(hA, 501 + c.M);
        fill_i8(hW, 502 + c.N);
        fill_f32(hAs, 503, 0.005f, 0.02f);
        fill_f32(hWs, 504, 0.005f, 0.02f);
        fill_bf16(hBias, 505);

        auto dA = TensorView::make_2d(arena.allocate(nA), c.M, c.K, DType::I8);
        auto dW = TensorView::make_2d(arena.allocate(nW), c.N, c.K, DType::I8);
        auto dAs = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.M) * 4), c.M, DType::F32);
        auto dWs = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.N) * 4), c.N, DType::F32);
        auto dBias = TensorView::make_1d(arena.allocate(static_cast<size_t>(c.N) * 2), c.N, DType::BF16);
        auto dC_aur = TensorView::make_2d(arena.allocate(nC * 2), c.M, c.N, DType::BF16);
        auto dC_dnn = TensorView::make_2d(arena.allocate(nC * 2), c.M, c.N, DType::BF16);

        for (size_t off = 0; off < nA; off += hA.size())
            ctx.copy_sync(static_cast<int8_t*>(dA.data) + off, hA.data(), std::min(hA.size(), nA - off));
        for (size_t off = 0; off < nW; off += hW.size())
            ctx.copy_sync(static_cast<int8_t*>(dW.data) + off, hW.data(), std::min(hW.size(), nW - off));
        ctx.copy_sync(dAs.data, hAs.data(), dAs.nbytes());
        ctx.copy_sync(dWs.data, hWs.data(), dWs.nbytes());
        ctx.copy_sync(dBias.data, hBias.data(), dBias.nbytes());

        auto a_md = dnnl::memory::desc({c.M, c.K}, dt::s8, tag::ab);
        auto w_md = dnnl::memory::desc({c.K, c.N}, dt::s8, tag::ba);
        auto c_md = dnnl::memory::desc({c.M, c.N}, dt::bf16, tag::ab);
        auto bi_md = dnnl::memory::desc({1, c.N}, dt::bf16, tag::ab);
        auto as_md = dnnl::memory::desc({c.M, 1}, dt::f32, tag::ab);
        auto ws_md = dnnl::memory::desc({1, c.N}, dt::f32, tag::ab);

        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        attr.set_scales_mask(DNNL_ARG_SRC, 1 << 0);
        attr.set_scales_mask(DNNL_ARG_WEIGHTS, 1 << 1);

        dnnl::matmul::primitive_desc pd =
            c.with_bias
                ? dnnl::matmul::primitive_desc(eng, a_md, w_md, bi_md, c_md, attr)
                : dnnl::matmul::primitive_desc(eng, a_md, w_md, c_md, attr);
        dnnl::matmul prim(pd);
        auto sp_md = pd.scratchpad_desc();
        void* sp_ptr = sp_md.get_size() > 0 ? arena.allocate(sp_md.get_size(), 256) : nullptr;
        auto a_mem = dnnl::sycl_interop::make_memory(a_md, eng, dnnl::sycl_interop::memory_kind::usm, dA.data);
        auto w_mem = dnnl::sycl_interop::make_memory(w_md, eng, dnnl::sycl_interop::memory_kind::usm, dW.data);
        auto c_mem = dnnl::sycl_interop::make_memory(c_md, eng, dnnl::sycl_interop::memory_kind::usm, dC_dnn.data);
        auto as_mem = dnnl::sycl_interop::make_memory(as_md, eng, dnnl::sycl_interop::memory_kind::usm, dAs.data);
        auto ws_mem = dnnl::sycl_interop::make_memory(ws_md, eng, dnnl::sycl_interop::memory_kind::usm, dWs.data);
        auto bi_mem = dnnl::sycl_interop::make_memory(bi_md, eng, dnnl::sycl_interop::memory_kind::usm, dBias.data);
        auto sp_mem = dnnl::sycl_interop::make_memory(sp_md, eng, dnnl::sycl_interop::memory_kind::usm, sp_ptr);

        std::unordered_map<int, dnnl::memory> args = {
            {DNNL_ARG_SRC, a_mem}, {DNNL_ARG_WEIGHTS, w_mem}, {DNNL_ARG_DST, c_mem},
            {DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, as_mem},
            {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, ws_mem},
            {DNNL_ARG_SCRATCHPAD, sp_mem}};
        if (c.with_bias) args[DNNL_ARG_BIAS] = bi_mem;

        const double t_dnn = median_us([&]() {
            for (int r = 0; r < c.reps; ++r) prim.execute(strm, args);
            strm.wait();
        }, 3, 10) / c.reps;

        const TensorView* bp = c.with_bias ? &dBias : nullptr;
        L0BenchCmdList l0(ctx, c.reps, [&](ze_command_list_handle_t cl) {
            return detail::append_gemm_w8a8_bf16_l0(ctx, cl, dA, dAs, dW, dWs, dC_aur, bp);
        });
        const double t_aur = median_us([&]() { l0.replay(); }, 3, 10) / c.reps;

        const int errs = verify_bf16_pair(ctx, dC_aur, dC_dnn, nC);
        record_row("W8A8_GEMM", c.label, t_dnn, t_aur, 2.0 * c.M * c.N * c.K, "TOPS",
                   l0.kernel_name, errs);
    }
}

} // namespace

int main() {
    try {
        Context ctx;
        const auto& info = ctx.device_info();
        const auto* ver = dnnl_version();
        std::printf("========================================================================================================\n");
        std::printf("  Aurex Module 5 (MoE Grouped GEMM + W8A16/W8A8 Q8) vs Intel oneDNN %d.%d.%d (Intel Arc A770)\n",
                    ver->major, ver->minor, ver->patch);
        std::printf("  Device: %s | EUs=%u | ComputeOrd=%u | CopyOrd=%u\n",
                    info.name.c_str(), info.num_eus, info.compute_ordinal, info.copy_ordinal);
        std::printf("========================================================================================================\n");

        dnnl::engine eng = dnnl::sycl_interop::make_engine(ctx.sycl_device(), ctx.sycl_context());
        dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, ctx.sycl_queue());

        DeviceArena arena(ctx, 1024ULL * 1024 * 1024);

        bench_grouped_gemm_vs_onednn(ctx, eng, strm, arena);
        bench_w8a16_gemv_vs_onednn(ctx, eng, strm, arena);
        bench_w8a16_gemm_vs_onednn(ctx, eng, strm, arena);
        bench_w8a8_gemm_vs_onednn(ctx, eng, strm, arena);

        int wins = 0, ties = 0, losses = 0, total_errs = 0;
        for (const auto& r : g_results) {
            const double ratio = r.onednn_us / r.aurex_us;
            if (ratio >= 1.03) ++wins;
            else if (ratio <= 0.97) ++losses;
            else ++ties;
            total_errs += r.verify_errs;
        }
        std::printf("\n========================================================================================================\n");
        std::printf("  SCOREBOARD: %d WIN | %d TIE | %d LOSE (total=%zu cases, cross-check errors=%d)\n",
                    wins, ties, losses, g_results.size(), total_errs);
        std::printf("========================================================================================================\n");
        std::printf("\n=== Kernel Hardware Diagnostics (spillMemSize / privateMemSize / localMemSize) ===\n");
        ctx.dump_kernel_diagnostics();
        return total_errs == 0 ? 0 : 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
