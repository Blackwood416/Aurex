#pragma once

#include "aurex/types.hpp"

#include <level_zero/ze_api.h>

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace aurex {

class Context;

// Domain-I DAG operation kinds supported by the Tier-3 OpenCL-C/SPIR-V fusion compiler.
enum class Tier3OpKind : uint8_t {
    Add = 0,          // out = a + b (same shape or 1D broadcast)
    Mul = 1,          // out = a * b (same shape or 1D broadcast)
    BiasAdd = 2,      // out[r,c] = a[r,c] + bias[c] (1D broadcast over cols)
    SiLU = 3,         // out = x / (1 + exp(-x))
    GELU = 4,         // out = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    Scale = 5,        // out = x * alpha + beta
    RmsNorm = 6,      // row reduction: out[r,c] = x[r,c] * rsqrt(mean(x^2) + eps) * w[c]
    Softmax = 7,      // row reduction: out[r,c] = exp(x[r,c] - max) / sum(exp)
    // Binary ops
    Sub = 8,          // out = a - b
    Div = 9,          // out = a / b
    Max = 10,         // out = fmax(a, b)
    Min = 11,         // out = fmin(a, b)
    // Unary ops
    ReLU = 12,        // out = fmax(x, 0.0f)
    Sigmoid = 13,     // out = 1.0f / (1.0f + exp(-x))
    Tanh = 14,        // out = tanh(x)
    Exp = 15,         // out = exp(x)
    Log = 16,         // out = log(x)
    Sqrt = 17,        // out = sqrt(x)
    Rsqrt = 18,       // out = rsqrt(x)
    Abs = 19,         // out = fabs(x)
    Neg = 20,         // out = -x
    Clamp = 21,       // out = clamp(x, param0, param1)
    GeluErf = 22,     // out = 0.5f * x * (1.0f + erf(x * 0.7071067811865475f))
    // Row reduction ops
    LayerNorm = 23,   // row reduction: out[r,c] = ((x - mean) * rsqrt(var + eps)) * w[c] + b[c]
    // Type conversion (fused in-register across F32/BF16/F16)
    Cast = 24,        // out = cast(x) (computed in F32, converted on store to out.dtype)
};

// Describes a single node inside a fused Tier-3 Domain-I DAG cluster.
struct Tier3NodeSpec {
    Tier3OpKind kind = Tier3OpKind::Add;
    int32_t in0 = -1;       // local value id
    int32_t in1 = -1;       // local value id (-1 if unary or optional weight absent)
    int32_t out = -1;       // local value id
    float param0 = 0.0f;    // alpha, eps, or clamp lo
    float param1 = 0.0f;    // beta or clamp hi
    int32_t in2 = -1;       // optional 3rd input (e.g., LayerNorm bias; -1 if absent)
};

// Describes a value (external input, external output, or internal register temporary) in a Tier-3 cluster.
struct Tier3ValueSpec {
    DType dtype = DType::F32;
    bool is_input = false;
    bool is_output = false;
    bool is_1d_broadcast = false; // true for [cols] vectors (bias / norm weight / norm bias)
};

// Complete structural specification of a Domain-I fused cluster.
struct Tier3ClusterSpec {
    int64_t rows = 0;
    int64_t cols = 0;
    bool has_row_reduction = false;
    Tier3OpKind reduction_kind = Tier3OpKind::RmsNorm;
    int32_t reduction_node_idx = -1; // index in nodes[] (-1 = auto-detect single reduction node)
    std::vector<Tier3ValueSpec> values;
    std::vector<Tier3NodeSpec> nodes;
};

struct Tier3CompiledKernel {
    ze_module_handle_t ze_module = nullptr;
    ze_kernel_handle_t ze_kernel = nullptr;
    std::string hash_hex;
    std::string kernel_name;
    std::string ocl_source;
    uint32_t wg_size = 128;
    uint32_t elems_per_item = 1;
    int64_t max_cols = 0; // >0 when specialized for GRF-cached (<=4096) or SLM-staged (<=8192) rows
    bool is_row_kernel = false;
    bool from_memory_cache = false;
    bool from_disk_cache = false;
    double compile_ms = 0.0;
};

struct Tier3CacheStats {
    size_t memory_hits = 0;
    size_t disk_hits = 0;
    size_t jit_compiles = 0;
    double total_compile_ms = 0.0;
};

// Tier-3 Generic Domain-I DAG Fusion Compiler (v2):
// - Lowers arbitrary chains/DAGs of pointwise + broadcast + Cast + [Prologue -> RowReduction -> Epilogue]
//   into a single coalesced OpenCL-C kernel (F32/BF16/F16 IO with F32 compute, intel_reqd_sub_group_size(16)):
//     * Pointwise DAGs: WG=128 (8 HW threads), 4 coalesced elements/item, modulo-free 1D broadcast stepping.
//     * Row reductions (cols <= 4096): WG <= 256 (<= 16 HW threads @ SG=16) with SROA-safe GRF row caching
//       (PER <= 16 floats = <= 32 GRF, zero spill, single global read + single prologue eval + exact two-pass variance).
//     * Row reductions (4096 < cols <= 8192): WG=256 with 32 KB SLM row-staging (__local float row_slm[8192],
//       2 WG/DSS resident on A770, zero DRAM re-read, zero Welford divisions).
//     * Row reductions (cols > 8192): streaming multi-pass fallback for arbitrary hidden widths.
// - Supports automatic 2D/3D/4D leading-dim flattening, cross-dtype Cast fusion, and dependency-safe
//   non-adjacent topological clustering.
// - Compiles via in-process ocloc64.dll (oclocInvoke -spv_only -device dg2, with ocloc.exe fallback)
//   -> zeModuleCreate(ZE_MODULE_FORMAT_IL_SPIRV) -> zeModuleGetNativeBinary()
// - Persists native driver binaries (.zebin) keyed by SHA-256(source + deviceId + driverVersion)
//   for sub-millisecond warm startup and zero-JIT reuse.
class Tier3FusionCompiler {
public:
    explicit Tier3FusionCompiler(Context& ctx, const std::string& cache_dir = "");
    ~Tier3FusionCompiler();

    Tier3FusionCompiler(const Tier3FusionCompiler&) = delete;
    Tier3FusionCompiler& operator=(const Tier3FusionCompiler&) = delete;

    // Generates OpenCL-C source for a cluster specification.
    static std::string generate_opencl_source(const Tier3ClusterSpec& spec,
                                              std::string& out_kernel_name,
                                              uint32_t& out_wg_size,
                                              bool& out_is_row_kernel);

    // Computes lowercase hex SHA-256 of arbitrary bytes.
    static std::string sha256_hex(const void* data, size_t len);

    // Compiles or loads cached native L0 kernel for the given cluster spec.
    const Tier3CompiledKernel& compile_or_load(const Tier3ClusterSpec& spec);

    // Appends a compiled Tier-3 fused kernel directly into a native Level Zero Regular Command List.
    void append_to_command_list(ze_command_list_handle_t cmd_list,
                                const Tier3CompiledKernel& compiled,
                                const std::vector<void*>& input_ptrs,
                                const std::vector<void*>& output_ptrs,
                                int64_t rows, int64_t cols);

    // Eagerly executes a compiled Tier-3 fused kernel via a temporary Regular Command List or sync.
    void execute_eager(const Tier3CompiledKernel& compiled,
                       const std::vector<void*>& input_ptrs,
                       const std::vector<void*>& output_ptrs,
                       int64_t rows, int64_t cols, bool sync = true);

    void set_cache_dir(const std::string& dir);
    const std::string& cache_dir() const noexcept { return cache_dir_; }
    const Tier3CacheStats& stats() const noexcept { return stats_; }
    void clear_memory_cache();

private:
    struct PendingEagerCmd {
        ze_command_list_handle_t cl = nullptr;
        ze_fence_handle_t fence = nullptr;
    };

    void reap_pending_eager_cmds(bool wait_all);
    std::vector<uint8_t> compile_ocl_to_spirv(const std::string& ocl_src,
                                              const std::string& kernel_name);

    Context& ctx_;
    std::string cache_dir_;
    Tier3CacheStats stats_;
    std::unordered_map<std::string, std::unique_ptr<Tier3CompiledKernel>> mem_cache_;
    std::vector<PendingEagerCmd> pending_eager_cmds_;
};

} // namespace aurex
