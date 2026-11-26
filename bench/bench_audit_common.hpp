#pragma once

#include "aurex/aurex.hpp"

#include <dnnl.hpp>
#include <dnnl_sycl.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace aurex::bench_audit {

enum class ModeMask : uint32_t {
    A = 1u << 0,   // Mode A: Serialized Latency (strict wait after every op)
    B = 1u << 1,   // Mode B: Batched Throughput (pipelined/batched L0 command list vs oneDNN queue batch)
    C = 1u << 2,   // Mode C: GPU Device Execution Time (L0 WriteGlobalTimestamp vs SYCL event profiling)
    All = A | B | C,
};

inline ModeMask operator|(ModeMask a, ModeMask b) {
    return static_cast<ModeMask>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
inline bool has_mode(ModeMask mask, ModeMask bit) {
    return (static_cast<uint32_t>(mask) & static_cast<uint32_t>(bit)) != 0;
}

inline double steady_now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

inline double percentile_sorted(const std::vector<double>& s, double p) {
    if (s.empty()) return 0.0;
    const double idx = p * static_cast<double>(s.size() - 1);
    const size_t lo = static_cast<size_t>(idx);
    const size_t hi = std::min(s.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return s[lo] * (1.0 - frac) + s[hi] * frac;
}

struct SampleStats {
    double median = 0.0;
    double min_v = 0.0;
    double p25 = 0.0;
    double p75 = 0.0;
    double max_v = 0.0;

    double iqr_pct() const noexcept {
        return (median > 0.0) ? ((p75 - p25) / median * 100.0) : 0.0;
    }
    SampleStats scaled(double div) const noexcept {
        if (div <= 0.0) return *this;
        return {median / div, min_v / div, p25 / div, p75 / div, max_v / div};
    }
};

inline SampleStats summarize_samples(std::vector<double>& t) {
    if (t.empty()) return {};
    std::sort(t.begin(), t.end());
    SampleStats st;
    st.median = percentile_sorted(t, 0.5);
    st.min_v = t.front();
    st.p25 = percentile_sorted(t, 0.25);
    st.p75 = percentile_sorted(t, 0.75);
    st.max_v = t.back();
    return st;
}

template <typename Fn>
inline SampleStats measure_wall_stats(Fn&& fn, int warmup, int samples) {
    for (int w = 0; w < warmup; ++w) fn();
    std::vector<double> t;
    t.reserve(std::max(1, samples));
    for (int s = 0; s < std::max(1, samples); ++s) {
        const double t0 = steady_now_us();
        fn();
        t.push_back(steady_now_us() - t0);
    }
    return summarize_samples(t);
}

template <typename Fn>
inline SampleStats measure_sample_stats(Fn&& sample_fn, int warmup, int samples) {
    for (int w = 0; w < warmup; ++w) (void)sample_fn();
    std::vector<double> t;
    t.reserve(std::max(1, samples));
    for (int s = 0; s < std::max(1, samples); ++s) {
        t.push_back(sample_fn());
    }
    return summarize_samples(t);
}

template <typename Fn>
inline double median_wall_us(Fn&& fn, int warmup, int samples) {
    return measure_wall_stats(std::forward<Fn>(fn), warmup, samples).median;
}

template <typename Fn>
inline double median_sample(Fn&& sample_fn, int warmup, int samples) {
    return measure_sample_stats(std::forward<Fn>(sample_fn), warmup, samples).median;
}

inline bool is_ref_impl(const std::string& impl) {
    return impl.find(":ref:") != std::string::npos ||
           impl.find("ref:") == 0 ||
           impl.find(":ref") != std::string::npos ||
           impl == "ref";
}

struct ModeTimings {
    double a_us = 0.0;
    double b_us = 0.0;
    double c_us = 0.0;
    SampleStats a_st{};
    SampleStats b_st{};
    SampleStats c_st{};
    int warmup = 3;
    int samples = 10;
    int reps = 1;
    bool b_used_graph = false;
    bool c_used_graph = false;
};

struct AccuracyStats {
    size_t total_elems = 0;
    size_t validated_elems = 0;
    size_t mismatched_elems = 0;
    size_t nan_inf_count = 0;
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    double rmse = 0.0;
};

struct AuditRow {
    std::string category;
    std::string name;
    ModeTimings dnn;
    ModeTimings aur;
    double work_units = 0.0;
    std::string unit;
    std::string dnn_impl;
    bool dnn_is_ref = false;
    std::string aur_path;
    AccuracyStats acc;
};

struct AuditConfig {
    ModeMask modes = ModeMask::All;
    const char* filter = nullptr;
    int sample_mult = 1;

    void parse_cli(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--filter") == 0 && i + 1 < argc) {
                filter = argv[++i];
            } else if (std::strcmp(argv[i], "--mult") == 0 && i + 1 < argc) {
                sample_mult = std::max(1, std::atoi(argv[++i]));
            } else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
                const char* m = argv[++i];
                if (std::strcmp(m, "a") == 0 || std::strcmp(m, "A") == 0) modes = ModeMask::A;
                else if (std::strcmp(m, "b") == 0 || std::strcmp(m, "B") == 0) modes = ModeMask::B;
                else if (std::strcmp(m, "c") == 0 || std::strcmp(m, "C") == 0) modes = ModeMask::C;
                else if (std::strcmp(m, "all") == 0 || std::strcmp(m, "ALL") == 0) modes = ModeMask::All;
            }
        }
    }

    bool match_filter(const char* label) const {
        return !filter || std::strstr(label, filter) != nullptr;
    }
};

class AuditRuntime {
public:
    AuditConfig cfg;
    Context& ctx;
    sycl::queue prof_q;
    dnnl::engine eng;
    dnnl::stream strm;
    dnnl::stream prof_strm;
    PinnedHostBuffer ts_buf;
    uint64_t ts_mask = ~0ULL;
    double tick_to_us = 1.0;
    std::vector<AuditRow> rows;

    AuditRuntime(Context& context, AuditConfig config)
        : cfg(config),
          ctx(context),
          prof_q(ctx.sycl_context(), ctx.sycl_device(),
                 sycl::property_list{sycl::property::queue::in_order{},
                                     sycl::property::queue::enable_profiling{}}),
          eng(dnnl::sycl_interop::make_engine(ctx.sycl_device(), ctx.sycl_context())),
          strm(dnnl::sycl_interop::make_stream(eng, ctx.sycl_queue())),
          prof_strm(dnnl::sycl_interop::make_stream(eng, prof_q)),
          ts_buf(ctx, 64) {
        std::setvbuf(stdout, nullptr, _IONBF, 0);
        ze_device_properties_t dp12{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2};
        ze_check(zeDeviceGetProperties(ctx.ze_device(), &dp12), "zeDeviceGetProperties(audit)");
        ts_mask = (dp12.timestampValidBits >= 64)
                      ? ~0ULL
                      : ((1ULL << dp12.timestampValidBits) - 1ULL);
        tick_to_us = 1e6 / static_cast<double>(dp12.timerResolution);
    }

    uint64_t* ts_pair() const noexcept { return ts_buf.as<uint64_t>(); }

    double ts_elapsed_us() const noexcept {
        const uint64_t* ts = ts_pair();
        const uint64_t ticks = (ts[1] - ts[0]) & ts_mask;
        return static_cast<double>(ticks) * tick_to_us;
    }

    // Batched oneDNN Mode B via SYCL command_graph (with automatic fallback to queue replay if unsupported)
    template <typename SubmitOnceFn>
    bool measure_dnn_mode_b(int reps, int nsamples, SubmitOnceFn&& submit_once, SampleStats& st_out) {
        sycl::queue& q = ctx.sycl_queue();
        if (q.get_device().has(sycl::aspect::ext_oneapi_limited_graph)) {
            try {
                namespace sg = sycl::ext::oneapi::experimental;
                sg::command_graph<sg::graph_state::modifiable> mg(ctx.sycl_context(), ctx.sycl_device());
                mg.begin_recording(q);
                bool ended = false;
                try {
                    for (int r = 0; r < reps; ++r) submit_once();
                    mg.end_recording(q);
                    ended = true;
                } catch (...) {
                    if (!ended) {
                        try { mg.end_recording(q); } catch (...) {}
                    }
                    throw;
                }
                auto eg = mg.finalize();
                st_out = measure_wall_stats([&]() {
                    q.ext_oneapi_graph(eg).wait();
                }, 1, nsamples).scaled(static_cast<double>(reps));
                return true;
            } catch (...) {
                q.wait_and_throw();
            }
        }
        st_out = measure_wall_stats([&]() {
            for (int r = 0; r < reps; ++r) submit_once();
            q.wait();
        }, 1, nsamples).scaled(static_cast<double>(reps));
        return false;
    }

    // Mode C oneDNN GPU device timing via 1-rep SYCL command_graph with graph::enable_profiling.
    // Captures ALL internal kernels of multi-kernel primitives (e.g. jit:xe_hp:gemm:any copy+GEMM,
    // jit:ir conv reorder+conv, ocl:atomic init+reduce) with zero host-submit gap between kernels.
    template <typename SubmitProfFn>
    bool measure_dnn_mode_c_graph(int warmup, int nsamples, SubmitProfFn&& submit_prof, SampleStats& st_out) {
        if (prof_q.get_device().has(sycl::aspect::ext_oneapi_limited_graph)) {
            try {
                namespace sg = sycl::ext::oneapi::experimental;
                sg::command_graph<sg::graph_state::modifiable> mg(ctx.sycl_context(), ctx.sycl_device());
                mg.begin_recording(prof_q);
                bool ended = false;
                try {
                    submit_prof();
                    mg.end_recording(prof_q);
                    ended = true;
                } catch (...) {
                    if (!ended) {
                        try { mg.end_recording(prof_q); } catch (...) {}
                    }
                    throw;
                }
                auto eg = mg.finalize(sycl::property_list{sg::property::graph::enable_profiling{}});
                st_out = measure_sample_stats([&]() {
                    auto ev = prof_q.ext_oneapi_graph(eg);
                    prof_q.wait();
                    const auto s = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                    const auto e = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                    return static_cast<double>(e - s) * 1e-3;
                }, warmup, nsamples);
                return true;
            } catch (...) {
                prof_q.wait_and_throw();
            }
        }
        return false;
    }

    // Measure oneDNN single-primitive Mode A / B / C
    ModeTimings measure_dnn_prim(int reps, const dnnl::primitive& prim,
                                 const std::unordered_map<int, dnnl::memory>& args,
                                 int warmup = 3, int samples = 10) {
        ModeTimings out;
        const int nsamples = samples * cfg.sample_mult;
        out.warmup = warmup;
        out.samples = nsamples;
        out.reps = reps;
        for (int w = 0; w < warmup; ++w) {
            prim.execute(strm, args);
            strm.wait();
        }
        if (has_mode(cfg.modes, ModeMask::A)) {
            out.a_st = measure_wall_stats([&]() {
                prim.execute(strm, args);
                strm.wait();
            }, 1, nsamples);
            out.a_us = out.a_st.median;
        }
        if (has_mode(cfg.modes, ModeMask::B)) {
            out.b_used_graph = measure_dnn_mode_b(reps, nsamples, [&]() {
                dnnl::sycl_interop::execute(prim, strm, args);
            }, out.b_st);
            out.b_us = out.b_st.median;
        }
        if (has_mode(cfg.modes, ModeMask::C)) {
            out.c_used_graph = measure_dnn_mode_c_graph(warmup, nsamples, [&]() {
                dnnl::sycl_interop::execute(prim, prof_strm, args);
            }, out.c_st);
            if (!out.c_used_graph) {
                out.c_st = measure_sample_stats([&]() {
                    auto ev = dnnl::sycl_interop::execute(prim, prof_strm, args);
                    prof_q.wait();
                    const auto s = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                    const auto e = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                    return static_cast<double>(e - s) * 1e-3;
                }, warmup, nsamples);
            }
            out.c_us = out.c_st.median;
        }
        return out;
    }

    // Measure multi-step oneDNN pipeline:
    // exec_iter(dnnl::stream& s, std::vector<sycl::event>* events)
    template <typename ExecIterFn>
    ModeTimings measure_dnn_multi(int reps, ExecIterFn&& exec_iter,
                                  int warmup = 3, int samples = 10) {
        ModeTimings out;
        const int nsamples = samples * cfg.sample_mult;
        out.warmup = warmup;
        out.samples = nsamples;
        out.reps = reps;
        for (int w = 0; w < warmup; ++w) {
            exec_iter(strm, nullptr);
            strm.wait();
        }
        if (has_mode(cfg.modes, ModeMask::A)) {
            out.a_st = measure_wall_stats([&]() {
                exec_iter(strm, nullptr);
                strm.wait();
            }, 1, nsamples);
            out.a_us = out.a_st.median;
        }
        if (has_mode(cfg.modes, ModeMask::B)) {
            out.b_used_graph = measure_dnn_mode_b(reps, nsamples, [&]() {
                exec_iter(strm, nullptr);
            }, out.b_st);
            out.b_us = out.b_st.median;
        }
        if (has_mode(cfg.modes, ModeMask::C)) {
            out.c_used_graph = measure_dnn_mode_c_graph(warmup, nsamples, [&]() {
                exec_iter(prof_strm, nullptr);
            }, out.c_st);
            if (!out.c_used_graph) {
                std::vector<sycl::event> evs;
                out.c_st = measure_sample_stats([&]() {
                    evs.clear();
                    exec_iter(prof_strm, &evs);
                    prof_q.wait();
                    double total_ns = 0.0;
                    for (auto& ev : evs) {
                        const auto s = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                        const auto e = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                        total_ns += static_cast<double>(e - s);
                    }
                    return total_ns * 1e-3;
                }, warmup, nsamples);
            }
            out.c_us = out.c_st.median;
        }
        return out;
    }

    // Measure Aurex raw Level Zero append_fn(ze_command_list_handle_t) across Modes A / B / C
    template <typename AppendFn>
    ModeTimings measure_aur_l0(int reps, AppendFn&& append_fn, std::string& path_out,
                               bool intra_batch_barrier = true,
                               int warmup = 3, int samples = 10) {
        ModeTimings out;
        const int nsamples = samples * cfg.sample_mult;
        out.warmup = warmup;
        out.samples = nsamples;
        out.reps = reps;
        ze_command_list_desc_t cl_desc{
            ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx.compute_ordinal(), 0};

        // Mode A: pre-recorded single-op command list + sync wait
        if (has_mode(cfg.modes, ModeMask::A)) {
            ze_command_list_handle_t cl_a = nullptr;
            ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cl_desc, &cl_a),
                     "zeCommandListCreate(A)");
            path_out = append_fn(cl_a);
            ze_check(zeCommandListClose(cl_a), "zeCommandListClose(A)");
            out.a_st = measure_wall_stats([&]() { ctx.execute_command_list(cl_a, true); }, warmup, nsamples);
            out.a_us = out.a_st.median;
            ze_check(zeCommandListDestroy(cl_a), "zeCommandListDestroy(A)");
        }

        // Mode B: reps ops in closed batch list (with intra-batch barriers against WAW hazards) / reps
        if (has_mode(cfg.modes, ModeMask::B)) {
            ze_command_list_handle_t cl_b = nullptr;
            ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cl_desc, &cl_b),
                     "zeCommandListCreate(B)");
            for (int r = 0; r < reps; ++r) {
                std::string p = append_fn(cl_b);
                if (r == 0 && path_out.empty()) path_out = p;
                if (intra_batch_barrier && r + 1 < reps) {
                    ze_check(zeCommandListAppendBarrier(cl_b, nullptr, 0, nullptr), "barrier(B)");
                }
            }
            ze_check(zeCommandListClose(cl_b), "zeCommandListClose(B)");
            out.b_st = measure_wall_stats([&]() { ctx.execute_command_list(cl_b, true); }, warmup, nsamples)
                           .scaled(static_cast<double>(reps));
            out.b_us = out.b_st.median;
            ze_check(zeCommandListDestroy(cl_b), "zeCommandListDestroy(B)");
        }

        // Mode C: GPU WriteGlobalTimestamp + explicit barriers around single op
        if (has_mode(cfg.modes, ModeMask::C)) {
            uint64_t* ts = ts_pair();
            ze_command_list_handle_t cl_c = nullptr;
            ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &cl_desc, &cl_c),
                     "zeCommandListCreate(C)");
            ze_check(zeCommandListAppendBarrier(cl_c, nullptr, 0, nullptr), "ts_b0");
            ze_check(zeCommandListAppendWriteGlobalTimestamp(cl_c, ts, nullptr, 0, nullptr), "ts0");
            ze_check(zeCommandListAppendBarrier(cl_c, nullptr, 0, nullptr), "ts_b1");
            std::string p = append_fn(cl_c);
            if (path_out.empty()) path_out = p;
            ze_check(zeCommandListAppendBarrier(cl_c, nullptr, 0, nullptr), "ts_b2");
            ze_check(zeCommandListAppendWriteGlobalTimestamp(cl_c, ts + 1, nullptr, 0, nullptr), "ts1");
            ze_check(zeCommandListClose(cl_c), "zeCommandListClose(C)");
            out.c_st = measure_sample_stats([&]() {
                ctx.execute_command_list(cl_c, true);
                return ts_elapsed_us();
            }, warmup, nsamples);
            out.c_us = out.c_st.median;
            ze_check(zeCommandListDestroy(cl_c), "zeCommandListDestroy(C)");
        }
        return out;
    }

    // Measure Aurex GraphBuilder across Modes A / B / C
    template <typename EmitFn>
    ModeTimings measure_aur_graph(DeviceArena& work, int reps, EmitFn&& emit_once,
                                  std::string& path_out, int warmup = 3, int samples = 10) {
        ModeTimings out;
        const int nsamples = samples * cfg.sample_mult;
        out.warmup = warmup;
        out.samples = nsamples;
        out.reps = reps;

        size_t single_lowered = 0;
        if (has_mode(cfg.modes, ModeMask::A)) {
            work.reset();
            GraphBuilder gb(ctx, work);
            emit_once(gb);
            ExecutableGraph ex = gb.compile(true, true, nullptr);
            single_lowered = ex.stats().lowered_kernels;
            if (!ex.stats().lowered_plan.empty()) path_out = ex.stats().lowered_plan[0];
            out.a_st = measure_wall_stats([&]() { ex.replay(true); }, warmup, nsamples);
            out.a_us = out.a_st.median;
        }
        if (has_mode(cfg.modes, ModeMask::B)) {
            work.reset();
            GraphBuilder gb(ctx, work);
            for (int r = 0; r < reps; ++r) emit_once(gb);
            ExecutableGraph ex = gb.compile(true, true, nullptr);
            if (single_lowered > 0 &&
                ex.stats().lowered_kernels != single_lowered * static_cast<size_t>(reps)) {
                throw AurexException("measure_aur_graph Mode B lowered_kernels mismatch (expected " +
                                     std::to_string(single_lowered * static_cast<size_t>(reps)) +
                                     ", got " + std::to_string(ex.stats().lowered_kernels) + ")");
            }
            if (path_out.empty() && !ex.stats().lowered_plan.empty()) path_out = ex.stats().lowered_plan[0];
            out.b_st = measure_wall_stats([&]() { ex.replay(true); }, warmup, nsamples)
                           .scaled(static_cast<double>(reps));
            out.b_us = out.b_st.median;
        }
        if (has_mode(cfg.modes, ModeMask::C)) {
            work.reset();
            GraphBuilder gb(ctx, work);
            emit_once(gb);
            ExecutableGraph ex = gb.compile(true, true, ts_pair());
            if (path_out.empty() && !ex.stats().lowered_plan.empty()) path_out = ex.stats().lowered_plan[0];
            out.c_st = measure_sample_stats([&]() {
                ex.replay(true);
                return ts_elapsed_us();
            }, warmup, nsamples);
            out.c_us = out.c_st.median;
        }
        return out;
    }

    static double throughput_metric(double work_units, const std::string& unit, double us) {
        if (us <= 0.0) return 0.0;
        return (unit == "TFLOPS" || unit == "TOPS")
                   ? (work_units / (us * 1e6))
                   : (work_units / (us * 1e3));
    }

    void record(const std::string& cat, const std::string& name,
                const ModeTimings& dnn, const ModeTimings& aur,
                double work_units, const std::string& unit,
                const std::string& dnn_impl, const std::string& aur_path,
                const AccuracyStats& acc) {
        const bool is_ref = is_ref_impl(dnn_impl);
        // Primary mode defaults to A if available, else B, else C
        const double p_dnn = has_mode(cfg.modes, ModeMask::A) ? dnn.a_us
                             : (has_mode(cfg.modes, ModeMask::B) ? dnn.b_us : dnn.c_us);
        const double p_aur = has_mode(cfg.modes, ModeMask::A) ? aur.a_us
                             : (has_mode(cfg.modes, ModeMask::B) ? aur.b_us : aur.c_us);
        const double p_ratio = (p_aur > 0.0) ? (p_dnn / p_aur) : 0.0;
        const char* p_tag = (p_ratio >= 1.03) ? "WIN " : (p_ratio <= 0.97 ? "LOSE" : "TIE ");

        const double m_aur = throughput_metric(work_units, unit, p_aur);
        const double rB = (aur.b_us > 0.0 && dnn.b_us > 0.0) ? (dnn.b_us / aur.b_us) : 0.0;
        const double rC = (aur.c_us > 0.0 && dnn.c_us > 0.0) ? (dnn.c_us / aur.c_us) : 0.0;

        std::printf(
            "  %-28s | A: dnn %8.2f aur %8.2f (%5.2fx [%s]) | B: dnn %8.2f aur %8.2f (%5.2fx) | "
            "C: dnn %8.2f aur %8.2f (%5.2fx) | %6.2f %s | impl=%s%s | path=%s\n",
            name.c_str(),
            dnn.a_us, aur.a_us, (aur.a_us > 0.0 ? dnn.a_us / aur.a_us : 0.0), p_tag,
            dnn.b_us, aur.b_us, rB,
            dnn.c_us, aur.c_us, rC,
            m_aur, unit.c_str(),
            dnn_impl.c_str(), is_ref ? " [REF]" : "",
            aur_path.c_str());
        std::printf(
            "      [ACC] val=%zu/%zu mism=%zu nan_inf=%zu max_abs=%.4g max_rel=%.4g rmse=%.4g\n",
            acc.validated_elems, acc.total_elems, acc.mismatched_elems, acc.nan_inf_count,
            acc.max_abs_err, acc.max_rel_err, acc.rmse);
        std::printf(
            "      [STAT] w=%d n=%d reps=%d b_mode=%s c_mode=%s | "
            "A_iqr: dnn=%.2f%% [%.2f..%.2f] aur=%.2f%% [%.2f..%.2f] | "
            "B_iqr: dnn=%.2f%% aur=%.2f%% | C_iqr: dnn=%.2f%% aur=%.2f%%\n",
            aur.warmup, aur.samples, aur.reps,
            dnn.b_used_graph ? "sycl_graph" : "queue",
            dnn.c_used_graph ? "sycl_graph" : "sycl_event",
            dnn.a_st.iqr_pct(), dnn.a_st.min_v, dnn.a_st.max_v,
            aur.a_st.iqr_pct(), aur.a_st.min_v, aur.a_st.max_v,
            dnn.b_st.iqr_pct(), aur.b_st.iqr_pct(),
            dnn.c_st.iqr_pct(), aur.c_st.iqr_pct());

        rows.push_back({cat, name, dnn, aur, work_units, unit, dnn_impl, is_ref, aur_path, acc});
    }

    int print_scoreboard() const {
        auto summarize = [&](const char* label, ModeMask bit, bool skip_ref) {
            int w = 0, t = 0, l = 0, n = 0;
            double sum_log = 0.0;
            for (const auto& r : rows) {
                if (skip_ref && r.dnn_is_ref) continue;
                const double d = (bit == ModeMask::A) ? r.dnn.a_us
                                 : ((bit == ModeMask::B) ? r.dnn.b_us : r.dnn.c_us);
                const double a = (bit == ModeMask::A) ? r.aur.a_us
                                 : ((bit == ModeMask::B) ? r.aur.b_us : r.aur.c_us);
                if (d <= 0.0 || a <= 0.0) continue;
                const double ratio = d / a;
                if (ratio >= 1.03) ++w;
                else if (ratio <= 0.97) ++l;
                else ++t;
                sum_log += std::log(ratio);
                ++n;
            }
            const double gm = (n > 0) ? std::exp(sum_log / n) : 0.0;
            std::printf("  %-26s: %d WIN | %d TIE | %d LOSE | n=%d | geomean=%.3fx\n",
                        label, w, t, l, n, gm);
        };
        auto summarize_iqr = [&](const char* label, ModeMask bit) {
            std::vector<double> d_iqrs, a_iqrs;
            for (const auto& r : rows) {
                const auto& dst = (bit == ModeMask::A) ? r.dnn.a_st : ((bit == ModeMask::B) ? r.dnn.b_st : r.dnn.c_st);
                const auto& ast = (bit == ModeMask::A) ? r.aur.a_st : ((bit == ModeMask::B) ? r.aur.b_st : r.aur.c_st);
                if (dst.median > 0.0) d_iqrs.push_back(dst.iqr_pct());
                if (ast.median > 0.0) a_iqrs.push_back(ast.iqr_pct());
            }
            if (d_iqrs.empty() || a_iqrs.empty()) return;
            std::sort(d_iqrs.begin(), d_iqrs.end());
            std::sort(a_iqrs.begin(), a_iqrs.end());
            std::printf("  %-26s: dnn med=%.2f%% p90=%.2f%% max=%.2f%% | aur med=%.2f%% p90=%.2f%% max=%.2f%%\n",
                        label,
                        percentile_sorted(d_iqrs, 0.50), percentile_sorted(d_iqrs, 0.90), d_iqrs.back(),
                        percentile_sorted(a_iqrs, 0.50), percentile_sorted(a_iqrs, 0.90), a_iqrs.back());
        };

        size_t total_mism = 0, total_nan = 0, total_val = 0, total_all = 0;
        double worst_abs = 0.0, worst_rel = 0.0, worst_rmse = 0.0;
        int ref_cases = 0, b_graph_cases = 0, c_graph_cases = 0;
        for (const auto& r : rows) {
            total_mism += r.acc.mismatched_elems;
            total_nan += r.acc.nan_inf_count;
            total_val += r.acc.validated_elems;
            total_all += r.acc.total_elems;
            worst_abs = std::max(worst_abs, r.acc.max_abs_err);
            worst_rel = std::max(worst_rel, r.acc.max_rel_err);
            worst_rmse = std::max(worst_rmse, r.acc.rmse);
            if (r.dnn_is_ref) ++ref_cases;
            if (r.dnn.b_used_graph) ++b_graph_cases;
            if (r.dnn.c_used_graph) ++c_graph_cases;
        }
        std::printf("\n====================================================================================================\n");
        if (has_mode(cfg.modes, ModeMask::A)) summarize("MODE A (Serialized)", ModeMask::A, false);
        if (has_mode(cfg.modes, ModeMask::B)) summarize("MODE B (Batched Graph)", ModeMask::B, false);
        if (has_mode(cfg.modes, ModeMask::C)) summarize("MODE C (Device Timing)", ModeMask::C, false);
        if (has_mode(cfg.modes, ModeMask::A)) summarize("MODE A Non-Reference", ModeMask::A, true);
        if (has_mode(cfg.modes, ModeMask::B)) std::printf("  MODE B SYCL_GRAPH INIT  : %d/%zu cases via SYCL command_graph\n", b_graph_cases, rows.size());
        if (has_mode(cfg.modes, ModeMask::C)) std::printf("  MODE C SYCL_GRAPH INIT  : %d/%zu cases via SYCL command_graph\n", c_graph_cases, rows.size());
        if (has_mode(cfg.modes, ModeMask::A)) summarize_iqr("DISPERSION IQR Mode A", ModeMask::A);
        if (has_mode(cfg.modes, ModeMask::B)) summarize_iqr("DISPERSION IQR Mode B", ModeMask::B);
        if (has_mode(cfg.modes, ModeMask::C)) summarize_iqr("DISPERSION IQR Mode C", ModeMask::C);
        std::printf("  VERIFICATION (100%% Full) : validated=%zu/%zu | mism=%zu | nan_inf=%zu | ref_cases=%d | max_abs=%.4g max_rel=%.4g worst_rmse=%.4g\n",
                    total_val, total_all, total_mism, total_nan, ref_cases, worst_abs, worst_rel, worst_rmse);
        std::printf("====================================================================================================\n");
        return (total_mism == 0 && total_nan == 0 && total_val == total_all) ? 0 : 1;
    }
};

// --- Full-Tensor Cross-Check Helpers (100% of elements in chunks) ---

template <typename ElemT, typename ToFloat>
inline AccuracyStats verify_full_float_impl(Context& ctx, const void* dA, const void* dB,
                                            size_t n, ToFloat to_f,
                                            double abs_tol, double rel_tol, double rel_floor) {
    AccuracyStats st;
    st.total_elems = n;
    constexpr size_t kChunk = 4194304; // 4M elements max host staging buffer
    const size_t buf_n = std::min(n, kChunk);
    std::vector<ElemT> ha(buf_n), hb(buf_n);
    double sq_sum = 0.0;
    double max_rel_fallback = 0.0;
    bool has_rel_above_floor = false;

    for (size_t off = 0; off < n; off += kChunk) {
        const size_t ch = std::min(kChunk, n - off);
        ctx.copy_sync(ha.data(), static_cast<const ElemT*>(dA) + off, ch * sizeof(ElemT));
        ctx.copy_sync(hb.data(), static_cast<const ElemT*>(dB) + off, ch * sizeof(ElemT));
        for (size_t i = 0; i < ch; ++i) {
            const double a = static_cast<double>(to_f(ha[i]));
            const double b = static_cast<double>(to_f(hb[i]));
            ++st.validated_elems;
            if (!std::isfinite(a) || !std::isfinite(b)) {
                ++st.nan_inf_count;
                ++st.mismatched_elems;
                continue;
            }
            const double diff = std::abs(a - b);
            const double scale = std::max(std::abs(a), std::abs(b));
            if (diff > abs_tol + rel_tol * scale) ++st.mismatched_elems;
            if (diff > st.max_abs_err) st.max_abs_err = diff;
            if (std::abs(b) >= rel_floor) {
                has_rel_above_floor = true;
                const double rel = diff / std::abs(b);
                if (rel > st.max_rel_err) st.max_rel_err = rel;
            } else {
                const double rel_fb = (diff == 0.0) ? 0.0 : diff / std::max(std::abs(b), 1e-12);
                if (rel_fb > max_rel_fallback) max_rel_fallback = rel_fb;
            }
            sq_sum += diff * diff;
        }
    }
    if (!has_rel_above_floor) st.max_rel_err = max_rel_fallback;
    st.rmse = (st.validated_elems > 0) ? std::sqrt(sq_sum / static_cast<double>(st.validated_elems)) : 0.0;
    return st;
}

inline AccuracyStats verify_full_bf16(Context& ctx, const void* dA, const void* dB, size_t n,
                                      double abs_tol = 4e-2, double rel_tol = 3e-2) {
    return verify_full_float_impl<bf16>(
        ctx, dA, dB, n, [](bf16 x) { return static_cast<float>(x); }, abs_tol, rel_tol, 1e-2);
}

inline AccuracyStats verify_full_f16(Context& ctx, const void* dA, const void* dB, size_t n,
                                     double abs_tol = 2e-2, double rel_tol = 2e-2) {
    return verify_full_float_impl<f16>(
        ctx, dA, dB, n, [](f16 x) { return static_cast<float>(x); }, abs_tol, rel_tol, 1e-2);
}

inline AccuracyStats verify_full_f32(Context& ctx, const void* dA, const void* dB, size_t n,
                                     double abs_tol = 3e-4, double rel_tol = 3e-4) {
    return verify_full_float_impl<float>(
        ctx, dA, dB, n, [](float x) { return x; }, abs_tol, rel_tol, 1e-4);
}

inline AccuracyStats verify_full_i32(Context& ctx, const void* dA, const void* dB, size_t n) {
    AccuracyStats st;
    st.total_elems = n;
    constexpr size_t kChunk = 4194304;
    const size_t buf_n = std::min(n, kChunk);
    std::vector<int32_t> ha(buf_n), hb(buf_n);
    double sq_sum = 0.0;
    for (size_t off = 0; off < n; off += kChunk) {
        const size_t ch = std::min(kChunk, n - off);
        ctx.copy_sync(ha.data(), static_cast<const int32_t*>(dA) + off, ch * sizeof(int32_t));
        ctx.copy_sync(hb.data(), static_cast<const int32_t*>(dB) + off, ch * sizeof(int32_t));
        for (size_t i = 0; i < ch; ++i) {
            ++st.validated_elems;
            const double diff = std::abs(static_cast<double>(ha[i]) - static_cast<double>(hb[i]));
            if (ha[i] != hb[i]) ++st.mismatched_elems;
            if (diff > st.max_abs_err) st.max_abs_err = diff;
            if (hb[i] != 0) {
                const double rel = diff / std::abs(static_cast<double>(hb[i]));
                if (rel > st.max_rel_err) st.max_rel_err = rel;
            }
            sq_sum += diff * diff;
        }
    }
    st.rmse = (st.validated_elems > 0) ? std::sqrt(sq_sum / static_cast<double>(st.validated_elems)) : 0.0;
    return st;
}

inline AccuracyStats verify_full_bytes(Context& ctx, const void* dA, const void* dB, size_t bytes) {
    AccuracyStats st;
    st.total_elems = bytes;
    constexpr size_t kChunk = 8388608;
    const size_t buf_n = std::min(bytes, kChunk);
    std::vector<uint8_t> ha(buf_n), hb(buf_n);
    for (size_t off = 0; off < bytes; off += kChunk) {
        const size_t ch = std::min(kChunk, bytes - off);
        ctx.copy_sync(ha.data(), static_cast<const uint8_t*>(dA) + off, ch);
        ctx.copy_sync(hb.data(), static_cast<const uint8_t*>(dB) + off, ch);
        for (size_t i = 0; i < ch; ++i) {
            ++st.validated_elems;
            if (ha[i] != hb[i]) {
                ++st.mismatched_elems;
                const double d = std::abs(static_cast<double>(ha[i]) - static_cast<double>(hb[i]));
                if (d > st.max_abs_err) st.max_abs_err = d;
            }
        }
    }
    return st;
}

} // namespace aurex::bench_audit
