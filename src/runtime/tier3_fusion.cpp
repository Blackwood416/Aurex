#include "aurex/fusion.hpp"
#include "aurex/context.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace aurex {

namespace {

constexpr uint32_t kTier3PointwiseWgSize = 128u;
constexpr uint32_t kTier3PointwiseElemsPerItem = 4u;

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

std::string unique_temp_suffix() {
    static std::atomic<uint64_t> seq{0};
    const uint64_t n = seq.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
    const uint64_t pid = static_cast<uint64_t>(GetCurrentProcessId());
#else
    const uint64_t pid = static_cast<uint64_t>(getpid());
#endif
    return std::to_string(pid) + "_" + std::to_string(n);
}

bool is_row_reduction_op(Tier3OpKind k) noexcept {
    return k == Tier3OpKind::RmsNorm || k == Tier3OpKind::Softmax || k == Tier3OpKind::LayerNorm;
}

// --- Lightweight Self-Contained SHA-256 ---
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        buf_len_ = 0;
        total_bits_ = 0;
    }

    void update(const uint8_t* data, size_t len) {
        total_bits_ += static_cast<uint64_t>(len) * 8u;
        size_t i = 0;
        while (i < len) {
            const size_t take = std::min(len - i, 64 - buf_len_);
            std::memcpy(buf_ + buf_len_, data + i, take);
            buf_len_ += take;
            i += take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
    }

    std::string final_hex() {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            while (buf_len_ < 64) buf_[buf_len_++] = 0;
            compress(buf_);
            buf_len_ = 0;
        }
        while (buf_len_ < 56) buf_[buf_len_++] = 0;
        for (int i = 7; i >= 0; --i) {
            buf_[buf_len_++] = static_cast<uint8_t>((total_bits_ >> (i * 8)) & 0xFFu);
        }
        compress(buf_);
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (uint32_t v : h_) oss << std::setw(8) << v;
        return oss.str();
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    std::array<uint32_t, 8> h_{};
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
    uint64_t total_bits_ = 0;
};

std::string get_env_string(const char* name) {
#ifdef _WIN32
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        std::string val(buf);
        std::free(buf);
        return val;
    }
    return {};
#else
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
#endif
}

std::string default_cache_dir() {
    if (std::string env_dir = get_env_string("AUREX_CACHE_DIR"); !env_dir.empty()) {
        return env_dir;
    }
#ifdef _WIN32
    if (std::string local_app = get_env_string("LOCALAPPDATA"); !local_app.empty()) {
        return (std::filesystem::path(local_app) / "Aurex" / "tier3_cache").string();
    }
#endif
    return (std::filesystem::temp_directory_path() / "aurex_tier3_cache").string();
}

const char* ocl_storage_type(DType dt) {
    switch (dt) {
        case DType::F32: return "float";
        case DType::BF16: return "ushort";
        case DType::F16: return "half";
        default: throw AurexException("Tier3FusionCompiler only supports F32, BF16, and F16 tensors");
    }
}

std::string fmt_float(float v) {
    std::ostringstream oss;
    oss << std::setprecision(9) << std::scientific << v << "f";
    return oss.str();
}

// Dynamic loader for in-process ocloc64.dll (zero subprocess spawn overhead!).
struct OclocDll {
    using InvokeFn = int(__cdecl*)(
        unsigned int, const char**,
        uint32_t, const uint8_t**, const uint64_t*, const char**,
        uint32_t, const uint8_t**, const uint64_t*, const char**,
        uint32_t*, uint8_t***, uint64_t**, char***);
    using FreeFn = int(__cdecl*)(uint32_t*, uint8_t***, uint64_t**, char***);

    InvokeFn invoke = nullptr;
    FreeFn free_out = nullptr;
    bool loaded = false;

    OclocDll() {
#ifdef _WIN32
        std::vector<std::string> candidates;
        candidates.emplace_back("ocloc64.dll");
        if (const char* oneapi_root = std::getenv("ONEAPI_ROOT"); oneapi_root && *oneapi_root) {
            namespace fs = std::filesystem;
            const fs::path root(oneapi_root);
            candidates.push_back((root / "bin" / "ocloc64.dll").string());
            candidates.push_back((root / "ocloc" / "latest" / "bin" / "ocloc64.dll").string());
        }
        candidates.emplace_back("C:\\Program Files (x86)\\Intel\\oneAPI\\ocloc\\latest\\bin\\ocloc64.dll");
        candidates.emplace_back("C:\\Program Files (x86)\\Intel\\oneAPI\\2026.2\\bin\\ocloc64.dll");
        candidates.emplace_back("C:\\Program Files (x86)\\Intel\\oneAPI\\ocloc\\2026.2\\bin\\ocloc64.dll");
        for (const std::string& path : candidates) {
            HMODULE mod = LoadLibraryA(path.c_str());
            if (mod) {
                invoke = reinterpret_cast<InvokeFn>(GetProcAddress(mod, "oclocInvoke"));
                free_out = reinterpret_cast<FreeFn>(GetProcAddress(mod, "oclocFreeOutput"));
                if (invoke && free_out) {
                    loaded = true;
                    break;
                }
            }
        }
#endif
    }
};

OclocDll& get_ocloc_dll() {
    static OclocDll dll;
    return dll;
}

} // namespace

Tier3FusionCompiler::Tier3FusionCompiler(Context& ctx, const std::string& cache_dir)
    : ctx_(ctx), cache_dir_(cache_dir.empty() ? default_cache_dir() : cache_dir) {}

Tier3FusionCompiler::~Tier3FusionCompiler() {
    clear_memory_cache();
}

void Tier3FusionCompiler::set_cache_dir(const std::string& dir) {
    cache_dir_ = dir.empty() ? default_cache_dir() : dir;
}

void Tier3FusionCompiler::reap_pending_eager_cmds(bool wait_all) {
    size_t write_idx = 0;
    for (size_t i = 0; i < pending_eager_cmds_.size(); ++i) {
        auto& item = pending_eager_cmds_[i];
        bool done = wait_all;
        if (item.fence) {
            if (wait_all) {
                (void)zeFenceHostSynchronize(item.fence, UINT64_MAX);
                done = true;
            } else {
                done = (zeFenceQueryStatus(item.fence) == ZE_RESULT_SUCCESS);
            }
        }
        if (done) {
            if (item.fence) (void)zeFenceDestroy(item.fence);
            if (item.cl) (void)zeCommandListDestroy(item.cl);
        } else {
            pending_eager_cmds_[write_idx++] = item;
        }
    }
    pending_eager_cmds_.resize(write_idx);
}

void Tier3FusionCompiler::clear_memory_cache() {
    // Wait for any in-flight compute work (both eager async CLs and compiled graphs)
    // before destroying Level Zero command lists, kernels, and modules.
    if (ctx_.ze_compute_queue()) {
        (void)zeCommandQueueSynchronize(ctx_.ze_compute_queue(), UINT64_MAX);
    }
    reap_pending_eager_cmds(/*wait_all=*/true);
    for (auto& kv : mem_cache_) {
        if (kv.second->ze_kernel) {
            (void)zeKernelDestroy(kv.second->ze_kernel);
            kv.second->ze_kernel = nullptr;
        }
        if (kv.second->ze_module) {
            (void)zeModuleDestroy(kv.second->ze_module);
            kv.second->ze_module = nullptr;
        }
    }
    mem_cache_.clear();
}

std::string Tier3FusionCompiler::sha256_hex(const void* data, size_t len) {
    Sha256 h;
    h.update(static_cast<const uint8_t*>(data), len);
    return h.final_hex();
}

std::string Tier3FusionCompiler::generate_opencl_source(const Tier3ClusterSpec& spec,
                                                        std::string& out_kernel_name,
                                                        uint32_t& out_wg_size,
                                                        bool& out_is_row_kernel) {
    if (spec.nodes.empty()) {
        throw AurexException("Tier3ClusterSpec has no nodes");
    }

    int32_t red_idx = -1;
    int red_count = 0;
    for (size_t i = 0; i < spec.nodes.size(); ++i) {
        if (is_row_reduction_op(spec.nodes[i].kind)) {
            red_idx = static_cast<int32_t>(i);
            ++red_count;
        }
    }
    if (red_count > 1) {
        throw AurexException("Tier3ClusterSpec supports at most one row-reduction node per cluster");
    }
    if (spec.reduction_node_idx >= 0) {
        if (static_cast<size_t>(spec.reduction_node_idx) >= spec.nodes.size() ||
            !is_row_reduction_op(spec.nodes[spec.reduction_node_idx].kind)) {
            throw AurexException("Tier3ClusterSpec invalid reduction_node_idx");
        }
        red_idx = spec.reduction_node_idx;
    }

    out_kernel_name = "aurex_tier3_fused";
    out_is_row_kernel = spec.has_row_reduction || (red_idx >= 0);
    constexpr int64_t kTier3RowRegMaxCols = 4096;
    constexpr int64_t kTier3RowSlmMaxCols = 8192;
    bool use_reg_cache = false;
    bool use_slm_cache = false;
    int reg_per = 0;
    if (out_is_row_kernel) {
        if (red_idx < 0) {
            throw AurexException("Tier3ClusterSpec marked has_row_reduction but contains no reduction op");
        }
        const auto& rn = spec.nodes[static_cast<size_t>(red_idx)];
        if (rn.kind == Tier3OpKind::RmsNorm || rn.kind == Tier3OpKind::LayerNorm) {
            if (rn.in1 >= 0 && (static_cast<size_t>(rn.in1) >= spec.values.size() ||
                                !spec.values[static_cast<size_t>(rn.in1)].is_input)) {
                throw AurexException("Tier3FusionCompiler: normalization weight must be an external cluster input");
            }
            if (rn.in2 >= 0 && (static_cast<size_t>(rn.in2) >= spec.values.size() ||
                                !spec.values[static_cast<size_t>(rn.in2)].is_input)) {
                throw AurexException("Tier3FusionCompiler: normalization bias must be an external cluster input");
            }
        }
        const Tier3OpKind rk = spec.nodes[red_idx].kind;
        // Tier 1 (cols <= 4096): SROA-safe GRF row caching (PER <= 16 floats = <= 32 GRF, 0 spill).
        // Tier 2 (4096 < cols <= 8192): 32 KB SLM row staging (2 WG/DSS on A770, 0 DRAM re-read, 0 Welford div).
        // Tier 3 (cols > 8192): streaming multi-pass fallback.
        if (spec.cols > 0 && spec.cols <= kTier3RowRegMaxCols) {
            use_reg_cache = true;
            if (spec.cols <= 512) {
                out_wg_size = 64u;
            } else if (spec.cols <= 1024) {
                out_wg_size = 128u;
            } else {
                out_wg_size = 256u;
            }
            reg_per = static_cast<int>((spec.cols + static_cast<int64_t>(out_wg_size) - 1) /
                                       static_cast<int64_t>(out_wg_size));
        } else if (spec.cols > kTier3RowRegMaxCols && spec.cols <= kTier3RowSlmMaxCols) {
            use_slm_cache = true;
            out_wg_size = 256u;
        } else {
            out_wg_size = (rk == Tier3OpKind::RmsNorm) ? 128u : 256u;
        }
    } else {
        out_wg_size = kTier3PointwiseWgSize; // 128 (8 HW threads @ SG=16)
    }

    // Collect ordered external inputs and outputs (matching argument binding order).
    std::vector<int> input_vids;
    std::vector<int> output_vids;
    bool has_f16 = false;
    bool any_1d_broadcast = false;
    for (size_t i = 0; i < spec.values.size(); ++i) {
        if (spec.values[i].dtype == DType::F16) has_f16 = true;
        if (spec.values[i].is_input) {
            input_vids.push_back(static_cast<int>(i));
            if (spec.values[i].is_1d_broadcast) any_1d_broadcast = true;
        }
        if (spec.values[i].is_output) output_vids.push_back(static_cast<int>(i));
    }

    std::ostringstream os;
    os << "// Auto-generated by Aurex Tier-3 Domain-I DAG Fusion Compiler v2\n";
    if (has_f16) {
        os << "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n";
    }
    os << "static inline float aurex_bf16_to_f32(ushort x) {\n";
    os << "    uint bits = ((uint)x) << 16;\n";
    os << "    return as_float(bits);\n";
    os << "}\n";
    os << "static inline ushort aurex_f32_to_bf16(float x) {\n";
    os << "    uint bits = as_uint(x);\n";
    os << "    uint lsb = (bits >> 16) & 1u;\n";
    os << "    bits += 0x7FFFu + lsb;\n";
    os << "    return (ushort)(bits >> 16);\n";
    os << "}\n";
    os << "static inline float aurex_silu(float x) { return x / (1.0f + exp(-x)); }\n";
    os << "static inline float aurex_gelu(float x) {\n";
    os << "    float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);\n";
    os << "    return x / (1.0f + exp(fmin(-2.0f * inner, 88.0f)));\n";
    os << "}\n";
    os << "static inline float aurex_gelu_erf(float x) {\n";
    os << "    return 0.5f * x * (1.0f + erf(x * 0.7071067811865475f));\n";
    os << "}\n";
    os << "static inline float aurex_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }\n";
    os << "static inline float aurex_tanh(float x) {\n";
    os << "    float a = fabs(x);\n";
    os << "    float e = exp(-2.0f * a);\n";
    os << "    float r = copysign((1.0f - e) / (1.0f + e), x);\n";
    os << "    return (a < 0.02f) ? (x - x * x * x * 0.33333334f) : r;\n";
    os << "}\n\n";

    auto emit_load_from_arr = [&](DType dt, const std::string& arr, const std::string& idx) -> std::string {
        if (dt == DType::BF16) {
            return "aurex_bf16_to_f32(" + arr + "[" + idx + "])";
        }
        if (dt == DType::F16) {
            return "vload_half(" + idx + ", " + arr + ")";
        }
        return arr + "[" + idx + "]";
    };

    auto emit_load_expr = [&](int vid, const std::string& idx_2d, const std::string& idx_col) -> std::string {
        const auto& vs = spec.values[vid];
        std::string arr = "in_" + std::to_string(vid);
        std::string idx = vs.is_1d_broadcast ? idx_col : idx_2d;
        return emit_load_from_arr(vs.dtype, arr, idx);
    };

    auto emit_store_stmt = [&](std::ostringstream& s, const char* indent, int vid,
                               const std::string& idx_2d, const std::string& var_name) {
        const auto& vs = spec.values[vid];
        std::string arr = "out_" + std::to_string(vid);
        if (vs.dtype == DType::BF16) {
            s << indent << arr << "[" << idx_2d << "] = aurex_f32_to_bf16(" << var_name << ");\n";
        } else if (vs.dtype == DType::F16) {
            s << indent << arr << "[" << idx_2d << "] = (half)(" << var_name << ");\n";
        } else {
            s << indent << arr << "[" << idx_2d << "] = " << var_name << ";\n";
        }
    };

    auto emit_pointwise_op = [&](std::ostringstream& s, const char* indent,
                                 const Tier3NodeSpec& nd, const std::string& v0,
                                 const std::string& v1, const std::string& vout) {
        switch (nd.kind) {
            case Tier3OpKind::Add:
            case Tier3OpKind::BiasAdd:
                s << indent << "float " << vout << " = " << v0 << " + " << v1 << ";\n";
                break;
            case Tier3OpKind::Sub:
                s << indent << "float " << vout << " = " << v0 << " - " << v1 << ";\n";
                break;
            case Tier3OpKind::Mul:
                s << indent << "float " << vout << " = " << v0 << " * " << v1 << ";\n";
                break;
            case Tier3OpKind::Div:
                s << indent << "float " << vout << " = " << v0 << " / " << v1 << ";\n";
                break;
            case Tier3OpKind::Max:
                s << indent << "float " << vout << " = fmax(" << v0 << ", " << v1 << ");\n";
                break;
            case Tier3OpKind::Min:
                s << indent << "float " << vout << " = fmin(" << v0 << ", " << v1 << ");\n";
                break;
            case Tier3OpKind::SiLU:
                s << indent << "float " << vout << " = aurex_silu(" << v0 << ");\n";
                break;
            case Tier3OpKind::GELU:
                s << indent << "float " << vout << " = aurex_gelu(" << v0 << ");\n";
                break;
            case Tier3OpKind::GeluErf:
                s << indent << "float " << vout << " = aurex_gelu_erf(" << v0 << ");\n";
                break;
            case Tier3OpKind::Scale:
                s << indent << "float " << vout << " = fma(" << v0 << ", " << fmt_float(nd.param0)
                  << ", " << fmt_float(nd.param1) << ");\n";
                break;
            case Tier3OpKind::ReLU:
                s << indent << "float " << vout << " = fmax(" << v0 << ", 0.0f);\n";
                break;
            case Tier3OpKind::Sigmoid:
                s << indent << "float " << vout << " = aurex_sigmoid(" << v0 << ");\n";
                break;
            case Tier3OpKind::Tanh:
                s << indent << "float " << vout << " = aurex_tanh(" << v0 << ");\n";
                break;
            case Tier3OpKind::Exp:
                s << indent << "float " << vout << " = exp(" << v0 << ");\n";
                break;
            case Tier3OpKind::Log:
                s << indent << "float " << vout << " = log(" << v0 << ");\n";
                break;
            case Tier3OpKind::Sqrt:
                s << indent << "float " << vout << " = sqrt(" << v0 << ");\n";
                break;
            case Tier3OpKind::Rsqrt:
                s << indent << "float " << vout << " = rsqrt(" << v0 << ");\n";
                break;
            case Tier3OpKind::Abs:
                s << indent << "float " << vout << " = fabs(" << v0 << ");\n";
                break;
            case Tier3OpKind::Neg:
                s << indent << "float " << vout << " = -" << v0 << ";\n";
                break;
            case Tier3OpKind::Clamp:
                s << indent << "float " << vout << " = fmin(fmax(" << v0 << ", "
                  << fmt_float(nd.param0) << "), " << fmt_float(nd.param1) << ");\n";
                break;
            case Tier3OpKind::Cast:
                // Cast is fused in F32 registers; storage conversion happens at emit_store_stmt.
                s << indent << "float " << vout << " = " << v0 << ";\n";
                break;
            default:
                throw AurexException("Unexpected reduction node in pointwise emitter");
        }
    };

    os << "__attribute__((intel_reqd_sub_group_size(16)))\n";
    os << "__kernel void " << out_kernel_name << "(\n";
    for (int vid : input_vids) {
        os << "    __global const " << ocl_storage_type(spec.values[vid].dtype)
           << "* restrict in_" << vid << ",\n";
    }
    for (int vid : output_vids) {
        os << "    __global " << ocl_storage_type(spec.values[vid].dtype)
           << "* restrict out_" << vid << ",\n";
    }
    os << "    int rows, int cols)\n{\n";

    if (!out_is_row_kernel) {
        // Pure pointwise / broadcast / Cast DAG: WG=128, 4 coalesced elements/item, modulo-free stepping!
        const uint32_t tile_stride = out_wg_size * kTier3PointwiseElemsPerItem;
        os << "    const size_t total = (size_t)rows * (size_t)cols;\n";
        os << "    const size_t base = (size_t)get_group_id(0) * " << tile_stride
           << "u + (size_t)get_local_id(0);\n";
        if (any_1d_broadcast) {
            os << "    const size_t ucols = (size_t)cols;\n";
            os << "    size_t col = base % ucols;\n";
            os << "    const size_t col_step = (size_t)" << out_wg_size << "u % ucols;\n";
        }
        os << "    #pragma unroll\n";
        os << "    for (int _k = 0; _k < " << kTier3PointwiseElemsPerItem << "; ++_k) {\n";
        os << "        const size_t idx = base + (size_t)_k * " << out_wg_size << "u;\n";
        os << "        if (idx >= total) return;\n";
        for (int vid : input_vids) {
            os << "        float v_" << vid << " = " << emit_load_expr(vid, "idx", "col") << ";\n";
        }
        for (const auto& nd : spec.nodes) {
            std::string v0 = "v_" + std::to_string(nd.in0);
            std::string v1 = (nd.in1 >= 0) ? ("v_" + std::to_string(nd.in1)) : "";
            std::string vout = "v_" + std::to_string(nd.out);
            emit_pointwise_op(os, "        ", nd, v0, v1, vout);
            if (spec.values[nd.out].is_output) {
                emit_store_stmt(os, "        ", nd.out, "idx", vout);
            }
        }
        if (any_1d_broadcast) {
            os << "        col += col_step;\n";
            os << "        if (col >= ucols) col -= ucols;\n";
        }
        os << "    }\n";
        os << "}\n";
        return os.str();
    }

    // Row-reduction DAG: Prologue (0..red_idx-1) -> RowReduction (red_idx) -> Epilogue (red_idx+1..N-1).
    const Tier3NodeSpec& red_node = spec.nodes[red_idx];
    const size_t n_prologue = static_cast<size_t>(red_idx);
    const size_t epi_start = static_cast<size_t>(red_idx) + 1;
    const size_t n_epilogue = spec.nodes.size() - epi_start;
    const int n_sgs = static_cast<int>(out_wg_size / 16u);

    std::vector<bool> needed_in_prologue(spec.values.size(), false);
    for (size_t i = 0; i < n_prologue; ++i) {
        const auto& nd = spec.nodes[i];
        if (nd.in0 >= 0 && spec.values[nd.in0].is_input) needed_in_prologue[nd.in0] = true;
        if (nd.in1 >= 0 && spec.values[nd.in1].is_input) needed_in_prologue[nd.in1] = true;
        if (nd.in2 >= 0 && spec.values[nd.in2].is_input) needed_in_prologue[nd.in2] = true;
    }
    if (red_node.in0 >= 0 && spec.values[red_node.in0].is_input) {
        needed_in_prologue[red_node.in0] = true;
    }

    std::vector<bool> needed_in_epilogue(spec.values.size(), false);
    for (size_t i = epi_start; i < spec.nodes.size(); ++i) {
        const auto& nd = spec.nodes[i];
        if (nd.in0 >= 0 && spec.values[nd.in0].is_input) needed_in_epilogue[nd.in0] = true;
        if (nd.in1 >= 0 && spec.values[nd.in1].is_input) needed_in_epilogue[nd.in1] = true;
        if (nd.in2 >= 0 && spec.values[nd.in2].is_input) needed_in_epilogue[nd.in2] = true;
    }

    os << "    __local float smem[" << n_sgs << "];\n";
    os << "    __local float row_stats[2];\n";
    if (use_slm_cache) {
        os << "    __local float row_slm[" << kTier3RowSlmMaxCols << "];\n";
    }
    os << "    const int row = (int)get_group_id(0);\n";
    os << "    if (row >= rows) return;\n";
    os << "    const int lid = (int)get_local_id(0);\n";
    os << "    const int sg_id = (int)get_sub_group_id();\n";
    os << "    const int lane = (int)get_sub_group_local_id();\n";
    os << "    const size_t row_off = (size_t)row * (size_t)cols;\n\n";

    auto emit_prologue_block = [&](const char* indent, bool write_outputs) {
        for (int vid : input_vids) {
            if (!needed_in_prologue[vid]) continue;
            os << indent << "float v_" << vid << " = "
               << emit_load_expr(vid, "row_off + (size_t)c", "(size_t)c") << ";\n";
        }
        for (size_t i = 0; i < n_prologue; ++i) {
            const auto& nd = spec.nodes[i];
            std::string v0 = "v_" + std::to_string(nd.in0);
            std::string v1 = (nd.in1 >= 0) ? ("v_" + std::to_string(nd.in1)) : "";
            std::string vout = "v_" + std::to_string(nd.out);
            emit_pointwise_op(os, indent, nd, v0, v1, vout);
            if (write_outputs && spec.values[nd.out].is_output) {
                emit_store_stmt(os, indent, nd.out, "row_off + (size_t)c", vout);
            }
        }
    };

    const std::string red_in_var = "v_" + std::to_string(red_node.in0);
    const std::string red_out_var = "v_" + std::to_string(red_node.out);

    // Emit optional store of reduction output + all trailing epilogue ops.
    auto emit_post_reduction = [&](const char* indent, const std::string& val_expr) {
        os << indent << "float " << red_out_var << " = " << val_expr << ";\n";
        if (spec.values[red_node.out].is_output) {
            emit_store_stmt(os, indent, red_node.out, "row_off + (size_t)c", red_out_var);
        }
        if (n_epilogue > 0) {
            for (int vid : input_vids) {
                if (!needed_in_epilogue[vid]) continue;
                os << indent << "float v_" << vid << " = "
                   << emit_load_expr(vid, "row_off + (size_t)c", "(size_t)c") << ";\n";
            }
            for (size_t i = epi_start; i < spec.nodes.size(); ++i) {
                const auto& nd = spec.nodes[i];
                std::string v0 = "v_" + std::to_string(nd.in0);
                std::string v1 = (nd.in1 >= 0) ? ("v_" + std::to_string(nd.in1)) : "";
                std::string vout = "v_" + std::to_string(nd.out);
                emit_pointwise_op(os, indent, nd, v0, v1, vout);
                if (spec.values[nd.out].is_output) {
                    emit_store_stmt(os, indent, nd.out, "row_off + (size_t)c", vout);
                }
            }
        }
    };

    if (use_reg_cache) {
        // Tier 1: Fast GRF row-cached path (cols <= 4096, reg_per <= 16 -> <= 32 GRF, 0 spill).
        os << "    float reg_vals[" << reg_per << "];\n";

        if (red_node.kind == Tier3OpKind::RmsNorm) {
            os << "    float sum_sq = 0.0f;\n";
            os << "    #pragma unroll\n";
            os << "    for (int _i = 0; _i < " << reg_per << "; ++_i) {\n";
            os << "        const int c = lid + _i * " << out_wg_size << ";\n";
            os << "        if (c < cols) {\n";
            emit_prologue_block("            ", true);
            os << "            float xval = " << red_in_var << ";\n";
            os << "            reg_vals[_i] = xval;\n";
            os << "            sum_sq = fma(xval, xval, sum_sq);\n";
            os << "        }\n";
            os << "    }\n";
            os << "    float sg_sum = sub_group_reduce_add(sum_sq);\n";
            os << "    if (lane == 0) smem[sg_id] = sg_sum;\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    if (sg_id == 0) {\n";
            os << "        float val = (lane < " << n_sgs << ") ? smem[lane] : 0.0f;\n";
            os << "        float tot = sub_group_reduce_add(val);\n";
            os << "        if (lane == 0) smem[0] = rsqrt(tot / (float)cols + "
               << fmt_float(red_node.param0) << ");\n";
            os << "    }\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    const float inv_rms = smem[0];\n\n";
            os << "    #pragma unroll\n";
            os << "    for (int _i = 0; _i < " << reg_per << "; ++_i) {\n";
            os << "        const int c = lid + _i * " << out_wg_size << ";\n";
            os << "        if (c < cols) {\n";
            os << "            float pre = reg_vals[_i];\n";
            if (red_node.in1 >= 0) {
                os << "            float w = "
                   << emit_load_expr(red_node.in1, "row_off + (size_t)c", "(size_t)c") << ";\n";
                emit_post_reduction("            ", "pre * inv_rms * w");
            } else {
                emit_post_reduction("            ", "pre * inv_rms");
            }
            os << "        }\n";
            os << "    }\n";
        } else if (red_node.kind == Tier3OpKind::LayerNorm) {
            os << "    float lsum = 0.0f;\n";
            os << "    #pragma unroll\n";
            os << "    for (int _i = 0; _i < " << reg_per << "; ++_i) {\n";
            os << "        const int c = lid + _i * " << out_wg_size << ";\n";
            os << "        if (c < cols) {\n";
            emit_prologue_block("            ", true);
            os << "            float xval = " << red_in_var << ";\n";
            os << "            reg_vals[_i] = xval;\n";
            os << "            lsum += xval;\n";
            os << "        }\n";
            os << "    }\n";
            os << "    float sg_sum = sub_group_reduce_add(lsum);\n";
            os << "    if (lane == 0) smem[sg_id] = sg_sum;\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    if (sg_id == 0) {\n";
            os << "        float val = (lane < " << n_sgs << ") ? smem[lane] : 0.0f;\n";
            os << "        float tot = sub_group_reduce_add(val);\n";
            os << "        if (lane == 0) row_stats[0] = tot / (float)cols;\n";
            os << "    }\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    const float row_mean = row_stats[0];\n\n";

            os << "    float lm2 = 0.0f;\n";
            os << "    #pragma unroll\n";
            os << "    for (int _i = 0; _i < " << reg_per << "; ++_i) {\n";
            os << "        const int c = lid + _i * " << out_wg_size << ";\n";
            os << "        if (c < cols) {\n";
            os << "            float d = reg_vals[_i] - row_mean;\n";
            os << "            lm2 = fma(d, d, lm2);\n";
            os << "        }\n";
            os << "    }\n";
            os << "    float sg_m2 = sub_group_reduce_add(lm2);\n";
            os << "    if (lane == 0) smem[sg_id] = sg_m2;\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    if (sg_id == 0) {\n";
            os << "        float val = (lane < " << n_sgs << ") ? smem[lane] : 0.0f;\n";
            os << "        float tot = sub_group_reduce_add(val);\n";
            os << "        if (lane == 0) row_stats[1] = rsqrt(tot / (float)cols + "
               << fmt_float(red_node.param0) << ");\n";
            os << "    }\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    const float inv_std = row_stats[1];\n\n";

            os << "    #pragma unroll\n";
            os << "    for (int _i = 0; _i < " << reg_per << "; ++_i) {\n";
            os << "        const int c = lid + _i * " << out_wg_size << ";\n";
            os << "        if (c < cols) {\n";
            os << "            float norm_v = (reg_vals[_i] - row_mean) * inv_std;\n";
            if (red_node.in1 >= 0) {
                os << "            float w = "
                   << emit_load_expr(red_node.in1, "row_off + (size_t)c", "(size_t)c") << ";\n";
                os << "            norm_v *= w;\n";
            }
            if (red_node.in2 >= 0) {
                os << "            float b = "
                   << emit_load_expr(red_node.in2, "row_off + (size_t)c", "(size_t)c") << ";\n";
                os << "            norm_v += b;\n";
            }
            emit_post_reduction("            ", "norm_v");
            os << "        }\n";
            os << "    }\n";
        } else if (red_node.kind == Tier3OpKind::Softmax) {
            os << "    float lmax = -3.402823466e+38f;\n";
            os << "    #pragma unroll\n";
            os << "    for (int _i = 0; _i < " << reg_per << "; ++_i) {\n";
            os << "        const int c = lid + _i * " << out_wg_size << ";\n";
            os << "        if (c < cols) {\n";
            emit_prologue_block("            ", true);
            os << "            float xval = " << red_in_var << ";\n";
            os << "            reg_vals[_i] = xval;\n";
            os << "            lmax = fmax(lmax, xval);\n";
            os << "        }\n";
            os << "    }\n";
            os << "    float sg_max = sub_group_reduce_max(lmax);\n";
            os << "    if (lane == 0) smem[sg_id] = sg_max;\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    if (sg_id == 0) {\n";
            os << "        float val = (lane < " << n_sgs << ") ? smem[lane] : -3.402823466e+38f;\n";
            os << "        float gmax = sub_group_reduce_max(val);\n";
            os << "        if (lane == 0) row_stats[0] = gmax;\n";
            os << "    }\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    const float row_max = row_stats[0];\n\n";

            os << "    float lsum = 0.0f;\n";
            os << "    #pragma unroll\n";
            os << "    for (int _i = 0; _i < " << reg_per << "; ++_i) {\n";
            os << "        const int c = lid + _i * " << out_wg_size << ";\n";
            os << "        if (c < cols) {\n";
            os << "            float e = exp(reg_vals[_i] - row_max);\n";
            os << "            reg_vals[_i] = e;\n";
            os << "            lsum += e;\n";
            os << "        }\n";
            os << "    }\n";
            os << "    float sg_sum = sub_group_reduce_add(lsum);\n";
            os << "    if (lane == 0) smem[sg_id] = sg_sum;\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    if (sg_id == 0) {\n";
            os << "        float val = (lane < " << n_sgs << ") ? smem[lane] : 0.0f;\n";
            os << "        float gsum = sub_group_reduce_add(val);\n";
            os << "        if (lane == 0) row_stats[1] = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;\n";
            os << "    }\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    const float inv_sum = row_stats[1];\n\n";

            os << "    #pragma unroll\n";
            os << "    for (int _i = 0; _i < " << reg_per << "; ++_i) {\n";
            os << "        const int c = lid + _i * " << out_wg_size << ";\n";
            os << "        if (c < cols) {\n";
            emit_post_reduction("            ", "reg_vals[_i] * inv_sum");
            os << "        }\n";
            os << "    }\n";
        }
        os << "}\n";
        return os.str();
    }

    if (use_slm_cache) {
        // Tier 2: 32 KB SLM row-staged path (4096 < cols <= 8192, WG=256, 2 WG/DSS on A770).
        // Single global read + single prologue eval + exact two-pass variance/max-exp in SLM!
        if (red_node.kind == Tier3OpKind::RmsNorm) {
            os << "    float sum_sq = 0.0f;\n";
            os << "    for (int c = lid; c < cols; c += " << out_wg_size << ") {\n";
            emit_prologue_block("        ", true);
            os << "        float xval = " << red_in_var << ";\n";
            os << "        row_slm[c] = xval;\n";
            os << "        sum_sq = fma(xval, xval, sum_sq);\n";
            os << "    }\n";
            os << "    float sg_sum = sub_group_reduce_add(sum_sq);\n";
            os << "    if (lane == 0) smem[sg_id] = sg_sum;\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    if (sg_id == 0) {\n";
            os << "        float val = (lane < " << n_sgs << ") ? smem[lane] : 0.0f;\n";
            os << "        float tot = sub_group_reduce_add(val);\n";
            os << "        if (lane == 0) smem[0] = rsqrt(tot / (float)cols + "
               << fmt_float(red_node.param0) << ");\n";
            os << "    }\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    const float inv_rms = smem[0];\n\n";
            os << "    for (int c = lid; c < cols; c += " << out_wg_size << ") {\n";
            os << "        float pre = row_slm[c];\n";
            if (red_node.in1 >= 0) {
                os << "        float w = "
                   << emit_load_expr(red_node.in1, "row_off + (size_t)c", "(size_t)c") << ";\n";
                emit_post_reduction("        ", "pre * inv_rms * w");
            } else {
                emit_post_reduction("        ", "pre * inv_rms");
            }
            os << "    }\n";
        } else if (red_node.kind == Tier3OpKind::LayerNorm) {
            os << "    float lsum = 0.0f;\n";
            os << "    for (int c = lid; c < cols; c += " << out_wg_size << ") {\n";
            emit_prologue_block("        ", true);
            os << "        float xval = " << red_in_var << ";\n";
            os << "        row_slm[c] = xval;\n";
            os << "        lsum += xval;\n";
            os << "    }\n";
            os << "    float sg_sum = sub_group_reduce_add(lsum);\n";
            os << "    if (lane == 0) smem[sg_id] = sg_sum;\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    if (sg_id == 0) {\n";
            os << "        float val = (lane < " << n_sgs << ") ? smem[lane] : 0.0f;\n";
            os << "        float tot = sub_group_reduce_add(val);\n";
            os << "        if (lane == 0) row_stats[0] = tot / (float)cols;\n";
            os << "    }\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    const float row_mean = row_stats[0];\n\n";

            os << "    float lm2 = 0.0f;\n";
            os << "    for (int c = lid; c < cols; c += " << out_wg_size << ") {\n";
            os << "        float d = row_slm[c] - row_mean;\n";
            os << "        lm2 = fma(d, d, lm2);\n";
            os << "    }\n";
            os << "    float sg_m2 = sub_group_reduce_add(lm2);\n";
            os << "    if (lane == 0) smem[sg_id] = sg_m2;\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    if (sg_id == 0) {\n";
            os << "        float val = (lane < " << n_sgs << ") ? smem[lane] : 0.0f;\n";
            os << "        float tot = sub_group_reduce_add(val);\n";
            os << "        if (lane == 0) row_stats[1] = rsqrt(tot / (float)cols + "
               << fmt_float(red_node.param0) << ");\n";
            os << "    }\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    const float inv_std = row_stats[1];\n\n";

            os << "    for (int c = lid; c < cols; c += " << out_wg_size << ") {\n";
            os << "        float norm_v = (row_slm[c] - row_mean) * inv_std;\n";
            if (red_node.in1 >= 0) {
                os << "        float w = "
                   << emit_load_expr(red_node.in1, "row_off + (size_t)c", "(size_t)c") << ";\n";
                os << "        norm_v *= w;\n";
            }
            if (red_node.in2 >= 0) {
                os << "        float b = "
                   << emit_load_expr(red_node.in2, "row_off + (size_t)c", "(size_t)c") << ";\n";
                os << "        norm_v += b;\n";
            }
            emit_post_reduction("        ", "norm_v");
            os << "    }\n";
        } else if (red_node.kind == Tier3OpKind::Softmax) {
            os << "    float lmax = -3.402823466e+38f;\n";
            os << "    for (int c = lid; c < cols; c += " << out_wg_size << ") {\n";
            emit_prologue_block("        ", true);
            os << "        float xval = " << red_in_var << ";\n";
            os << "        row_slm[c] = xval;\n";
            os << "        lmax = fmax(lmax, xval);\n";
            os << "    }\n";
            os << "    float sg_max = sub_group_reduce_max(lmax);\n";
            os << "    if (lane == 0) smem[sg_id] = sg_max;\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    if (sg_id == 0) {\n";
            os << "        float val = (lane < " << n_sgs << ") ? smem[lane] : -3.402823466e+38f;\n";
            os << "        float gmax = sub_group_reduce_max(val);\n";
            os << "        if (lane == 0) row_stats[0] = gmax;\n";
            os << "    }\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    const float row_max = row_stats[0];\n\n";

            os << "    float lsum = 0.0f;\n";
            os << "    for (int c = lid; c < cols; c += " << out_wg_size << ") {\n";
            os << "        float e = exp(row_slm[c] - row_max);\n";
            os << "        row_slm[c] = e;\n";
            os << "        lsum += e;\n";
            os << "    }\n";
            os << "    float sg_sum = sub_group_reduce_add(lsum);\n";
            os << "    if (lane == 0) smem[sg_id] = sg_sum;\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    if (sg_id == 0) {\n";
            os << "        float val = (lane < " << n_sgs << ") ? smem[lane] : 0.0f;\n";
            os << "        float gsum = sub_group_reduce_add(val);\n";
            os << "        if (lane == 0) row_stats[1] = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;\n";
            os << "    }\n";
            os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
            os << "    const float inv_sum = row_stats[1];\n\n";

            os << "    for (int c = lid; c < cols; c += " << out_wg_size << ") {\n";
            emit_post_reduction("        ", "row_slm[c] * inv_sum");
            os << "    }\n";
        }
        os << "}\n";
        return os.str();
    }

    // Tier 3: Streaming fallback (cols > 8192)
    if (red_node.kind == Tier3OpKind::RmsNorm) {
        os << "    float sum_sq = 0.0f;\n";
        os << "    for (int c = lid; c < cols; c += " << out_wg_size << ") {\n";
        emit_prologue_block("        ", true);
        os << "        sum_sq = fma(" << red_in_var << ", " << red_in_var << ", sum_sq);\n";
        os << "    }\n";
        os << "    float sg_sum = sub_group_reduce_add(sum_sq);\n";
        os << "    if (lane == 0) smem[sg_id] = sg_sum;\n";
        os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
        os << "    if (sg_id == 0) {\n";
        os << "        float val = (lane < " << n_sgs << ") ? smem[lane] : 0.0f;\n";
        os << "        float tot = sub_group_reduce_add(val);\n";
        os << "        if (lane == 0) smem[0] = rsqrt(tot / (float)cols + "
           << fmt_float(red_node.param0) << ");\n";
        os << "    }\n";
        os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
        os << "    const float inv_rms = smem[0];\n\n";
        os << "    for (int c = lid; c < cols; c += " << out_wg_size << ") {\n";
        os << "        float pre;\n";
        if (spec.values[red_node.in0].is_output) {
            std::string arr = "out_" + std::to_string(red_node.in0);
            os << "        pre = "
               << emit_load_from_arr(spec.values[red_node.in0].dtype, arr, "row_off + (size_t)c")
               << ";\n";
        } else {
            os << "        {\n";
            emit_prologue_block("            ", false);
            os << "            pre = " << red_in_var << ";\n";
            os << "        }\n";
        }
        if (red_node.in1 >= 0) {
            os << "        float w = "
               << emit_load_expr(red_node.in1, "row_off + (size_t)c", "(size_t)c") << ";\n";
            emit_post_reduction("        ", "pre * inv_rms * w");
        } else {
            emit_post_reduction("        ", "pre * inv_rms");
        }
        os << "    }\n";
    } else if (red_node.kind == Tier3OpKind::LayerNorm) {
        os << "    float lsum = 0.0f;\n";
        os << "    float lcount = 0.0f;\n";
        os << "    float lmean = 0.0f;\n";
        os << "    float lm2 = 0.0f;\n";
        os << "    for (int c = lid; c < cols; c += " << out_wg_size << ") {\n";
        emit_prologue_block("        ", true);
        os << "        float xval = " << red_in_var << ";\n";
        os << "        lsum += xval;\n";
        os << "        lcount += 1.0f;\n";
        os << "        float delta = xval - lmean;\n";
        os << "        lmean += delta / lcount;\n";
        os << "        lm2 = fma(delta, xval - lmean, lm2);\n";
        os << "    }\n";
        os << "    float sg_sum = sub_group_reduce_add(lsum);\n";
        os << "    if (lane == 0) smem[sg_id] = sg_sum;\n";
        os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
        os << "    if (sg_id == 0) {\n";
        os << "        float val = (lane < " << n_sgs << ") ? smem[lane] : 0.0f;\n";
        os << "        float tot = sub_group_reduce_add(val);\n";
        os << "        if (lane == 0) row_stats[0] = tot / (float)cols;\n";
        os << "    }\n";
        os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
        os << "    const float row_mean = row_stats[0];\n\n";
        os << "    float dm = lmean - row_mean;\n";
        os << "    float lm2_adj = fma(lcount, dm * dm, lm2);\n";
        os << "    float sg_m2 = sub_group_reduce_add(lm2_adj);\n";
        os << "    if (lane == 0) smem[sg_id] = sg_m2;\n";
        os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
        os << "    if (sg_id == 0) {\n";
        os << "        float val = (lane < " << n_sgs << ") ? smem[lane] : 0.0f;\n";
        os << "        float tot = sub_group_reduce_add(val);\n";
        os << "        if (lane == 0) row_stats[1] = rsqrt(tot / (float)cols + "
           << fmt_float(red_node.param0) << ");\n";
        os << "    }\n";
        os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
        os << "    const float inv_std = row_stats[1];\n\n";

        os << "    for (int c = lid; c < cols; c += " << out_wg_size << ") {\n";
        os << "        float pre;\n";
        if (spec.values[red_node.in0].is_output) {
            std::string arr = "out_" + std::to_string(red_node.in0);
            os << "        pre = "
               << emit_load_from_arr(spec.values[red_node.in0].dtype, arr, "row_off + (size_t)c")
               << ";\n";
        } else {
            os << "        {\n";
            emit_prologue_block("            ", false);
            os << "            pre = " << red_in_var << ";\n";
            os << "        }\n";
        }
        os << "        float norm_v = (pre - row_mean) * inv_std;\n";
        if (red_node.in1 >= 0) {
            os << "        float w = "
               << emit_load_expr(red_node.in1, "row_off + (size_t)c", "(size_t)c") << ";\n";
            os << "        norm_v *= w;\n";
        }
        if (red_node.in2 >= 0) {
            os << "        float b = "
               << emit_load_expr(red_node.in2, "row_off + (size_t)c", "(size_t)c") << ";\n";
            os << "        norm_v += b;\n";
        }
        emit_post_reduction("        ", "norm_v");
        os << "    }\n";
    } else if (red_node.kind == Tier3OpKind::Softmax) {
        const bool red_has_out_buf = spec.values[red_node.out].is_output;
        os << "    float lmax = -3.402823466e+38f;\n";
        os << "    for (int c = lid; c < cols; c += " << out_wg_size << ") {\n";
        emit_prologue_block("        ", true);
        os << "        lmax = fmax(lmax, " << red_in_var << ");\n";
        os << "    }\n";
        os << "    float sg_max = sub_group_reduce_max(lmax);\n";
        os << "    if (lane == 0) smem[sg_id] = sg_max;\n";
        os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
        os << "    if (sg_id == 0) {\n";
        os << "        float val = (lane < " << n_sgs << ") ? smem[lane] : -3.402823466e+38f;\n";
        os << "        float gmax = sub_group_reduce_max(val);\n";
        os << "        if (lane == 0) row_stats[0] = gmax;\n";
        os << "    }\n";
        os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
        os << "    const float row_max = row_stats[0];\n\n";

        os << "    float lsum = 0.0f;\n";
        os << "    for (int c = lid; c < cols; c += " << out_wg_size << ") {\n";
        emit_prologue_block("        ", false);
        os << "        float e = exp(" << red_in_var << " - row_max);\n";
        if (red_has_out_buf) {
            emit_store_stmt(os, "        ", red_node.out, "row_off + (size_t)c", "e");
        }
        os << "        lsum += e;\n";
        os << "    }\n";
        os << "    float sg_sum = sub_group_reduce_add(lsum);\n";
        os << "    if (lane == 0) smem[sg_id] = sg_sum;\n";
        os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
        os << "    if (sg_id == 0) {\n";
        os << "        float val = (lane < " << n_sgs << ") ? smem[lane] : 0.0f;\n";
        os << "        float gsum = sub_group_reduce_add(val);\n";
        os << "        if (lane == 0) row_stats[1] = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;\n";
        os << "    }\n";
        os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
        os << "    const float inv_sum = row_stats[1];\n\n";

        os << "    for (int c = lid; c < cols; c += " << out_wg_size << ") {\n";
        if (red_has_out_buf) {
            std::string out_arr = "out_" + std::to_string(red_node.out);
            os << "        float e = "
               << emit_load_from_arr(spec.values[red_node.out].dtype, out_arr, "row_off + (size_t)c")
               << ";\n";
            emit_post_reduction("        ", "e * inv_sum");
        } else {
            os << "        float e;\n";
            os << "        {\n";
            emit_prologue_block("            ", false);
            os << "            e = exp(" << red_in_var << " - row_max);\n";
            os << "        }\n";
            emit_post_reduction("        ", "e * inv_sum");
        }
        os << "    }\n";
    }
    os << "}\n";
    return os.str();
}

std::vector<uint8_t> Tier3FusionCompiler::compile_ocl_to_spirv(const std::string& ocl_src,
                                                               const std::string& kernel_name) {
    // Path 1: Fast in-process ocloc64.dll (zero process spawn!)
    auto& dll = get_ocloc_dll();
    if (dll.loaded) {
        const char* argv[] = {
            "ocloc", "compile",
            "-file", "kernel.cl",
            "-spv_only",
            "-device", "dg2",
            "-options", "-cl-std=CL2.0"
        };
        const uint8_t* src_ptrs[] = {reinterpret_cast<const uint8_t*>(ocl_src.data())};
        const uint64_t src_lens[] = {static_cast<uint64_t>(ocl_src.size() + 1)};
        const char* src_names[] = {"kernel.cl"};

        uint32_t num_out = 0;
        uint8_t** data_out = nullptr;
        uint64_t* len_out = nullptr;
        char** name_out = nullptr;

        const int rc = dll.invoke(
            static_cast<unsigned int>(sizeof(argv) / sizeof(argv[0])), argv,
            1, src_ptrs, src_lens, src_names,
            0, nullptr, nullptr, nullptr,
            &num_out, &data_out, &len_out, &name_out);

        std::vector<uint8_t> spv;
        std::string log_msg;
        for (uint32_t i = 0; i < num_out; ++i) {
            std::string nm = name_out[i] ? name_out[i] : "";
            if (nm.size() >= 4 && nm.substr(nm.size() - 4) == ".spv") {
                spv.assign(data_out[i], data_out[i] + len_out[i]);
            } else if (nm == "stdout.log" && data_out[i] && len_out[i] > 0) {
                log_msg.assign(reinterpret_cast<const char*>(data_out[i]), len_out[i]);
            }
        }
        dll.free_out(&num_out, &data_out, &len_out, &name_out);

        if (rc == 0 && !spv.empty()) {
            return spv;
        }
        throw AurexException("oclocInvoke failed for " + kernel_name + " (rc=" +
                             std::to_string(rc) + "): " + log_msg);
    }

    // Path 2: Subprocess fallback via ocloc (PID+seq unique temp dir for multi-process safety)
    namespace fs = std::filesystem;
    std::string ocloc_cmd = "ocloc";
    {
        std::vector<fs::path> ocloc_candidates;
        if (const char* oneapi_root = std::getenv("ONEAPI_ROOT"); oneapi_root && *oneapi_root) {
            const fs::path root(oneapi_root);
#ifdef _WIN32
            ocloc_candidates.push_back(root / "bin" / "ocloc.exe");
            ocloc_candidates.push_back(root / "ocloc" / "latest" / "bin" / "ocloc.exe");
#else
            ocloc_candidates.push_back(root / "bin" / "ocloc");
            ocloc_candidates.push_back(root / "ocloc" / "latest" / "bin" / "ocloc");
#endif
        }
#ifndef _WIN32
        ocloc_candidates.emplace_back("/opt/intel/oneapi/ocloc/latest/bin/ocloc");
        ocloc_candidates.emplace_back("/opt/intel/oneapi/bin/ocloc");
#endif
        std::error_code exists_ec;
        for (const auto& candidate : ocloc_candidates) {
            if (fs::is_regular_file(candidate, exists_ec)) {
                ocloc_cmd = "\"" + candidate.string() + "\"";
                break;
            }
        }
    }
    const fs::path tmp_dir = fs::path(cache_dir_) /
                             ("tmp_" + sha256_hex(ocl_src.data(), ocl_src.size()).substr(0, 12) + "_" + unique_temp_suffix());
    fs::create_directories(tmp_dir);
    const fs::path cl_file = tmp_dir / "kernel.cl";
    {
        std::ofstream ofs(cl_file, std::ios::binary);
        ofs.write(ocl_src.data(), static_cast<std::streamsize>(ocl_src.size()));
    }
#ifdef _WIN32
    const char* null_redirect = " >nul 2>&1";
#else
    const char* null_redirect = " >/dev/null 2>&1";
#endif
    std::string cmd = ocloc_cmd + " compile -file \"" + cl_file.string() +
                      "\" -spv_only -device dg2 -options \"-cl-std=CL2.0\" -out_dir \"" +
                      tmp_dir.string() + "\"" + null_redirect;
    const int rc = std::system(cmd.c_str());
    std::vector<uint8_t> spv;
    if (rc == 0) {
        for (const auto& entry : fs::directory_iterator(tmp_dir)) {
            if (entry.path().extension() == ".spv") {
                std::ifstream ifs(entry.path(), std::ios::binary);
                spv.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
                break;
            }
        }
    }
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    if (spv.empty()) {
        throw AurexException("ocloc fallback failed for " + kernel_name);
    }
    return spv;
}

const Tier3CompiledKernel& Tier3FusionCompiler::compile_or_load(const Tier3ClusterSpec& spec) {
    const double t0 = now_ms();
    std::string kname;
    uint32_t wg_size = kTier3PointwiseWgSize;
    bool is_row_kernel = false;
    std::string ocl_src = generate_opencl_source(spec, kname, wg_size, is_row_kernel);

    // Cache key covers OpenCL source + device ID + driver version + schema tag.
    const auto& dev_info = ctx_.device_info();
    std::string key_material = ocl_src + "\n//dev=" + std::to_string(dev_info.device_id) +
                               "|drv=" + dev_info.driver_version + "|aurex_tier3_v5";
    const std::string hash = sha256_hex(key_material.data(), key_material.size());

    // 1. In-memory cache hit (< 1 us).
    auto it = mem_cache_.find(hash);
    if (it != mem_cache_.end()) {
        stats_.memory_hits++;
        it->second->from_memory_cache = true;
        it->second->from_disk_cache = false;
        it->second->compile_ms = now_ms() - t0;
        return *it->second;
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(cache_dir_, ec);
    const fs::path bin_path = fs::path(cache_dir_) / (hash + ".zebin");

    ze_module_handle_t mod = nullptr;
    ze_kernel_handle_t zk = nullptr;
    bool from_disk = false;

    ze_kernel_desc_t kdesc{ZE_STRUCTURE_TYPE_KERNEL_DESC};
    kdesc.pKernelName = kname.c_str();

    // 2. Persistent disk native-binary cache hit (ZE_MODULE_FORMAT_NATIVE, zero JIT!).
    if (fs::exists(bin_path, ec)) {
        std::ifstream ifs(bin_path, std::ios::binary);
        std::vector<uint8_t> native_bin((std::istreambuf_iterator<char>(ifs)),
                                        std::istreambuf_iterator<char>());
        if (!native_bin.empty()) {
            ze_module_desc_t mdesc{ZE_STRUCTURE_TYPE_MODULE_DESC};
            mdesc.format = ZE_MODULE_FORMAT_NATIVE;
            mdesc.inputSize = native_bin.size();
            mdesc.pInputModule = native_bin.data();
            ze_result_t res = zeModuleCreate(ctx_.ze_context(), ctx_.ze_device(), &mdesc, &mod, nullptr);
            if (res == ZE_RESULT_SUCCESS && mod != nullptr) {
                ze_result_t kres = zeKernelCreate(mod, &kdesc, &zk);
                if (kres == ZE_RESULT_SUCCESS && zk != nullptr) {
                    from_disk = true;
                    stats_.disk_hits++;
                } else {
                    (void)zeModuleDestroy(mod);
                    mod = nullptr;
                    zk = nullptr;
                    fs::remove(bin_path, ec);
                }
            } else {
                mod = nullptr;
            }
        }
    }

    // 3. Cold miss: OpenCL-C -> ocloc SPIR-V -> zeModuleCreate(SPIRV) -> persist native binary!
    if (!mod) {
        std::vector<uint8_t> spv = compile_ocl_to_spirv(ocl_src, kname);
        ze_module_desc_t mdesc{ZE_STRUCTURE_TYPE_MODULE_DESC};
        mdesc.format = ZE_MODULE_FORMAT_IL_SPIRV;
        mdesc.inputSize = spv.size();
        mdesc.pInputModule = spv.data();
        ze_module_build_log_handle_t blog = nullptr;
        ze_result_t res = zeModuleCreate(ctx_.ze_context(), ctx_.ze_device(), &mdesc, &mod, &blog);
        if (res != ZE_RESULT_SUCCESS) {
            std::string msg;
            if (blog) {
                size_t log_sz = 0;
                zeModuleBuildLogGetString(blog, &log_sz, nullptr);
                if (log_sz > 0) {
                    msg.resize(log_sz);
                    zeModuleBuildLogGetString(blog, &log_sz, msg.data());
                }
                zeModuleBuildLogDestroy(blog);
            }
            throw AurexException("zeModuleCreate(SPIRV) failed for Tier-3 kernel: " + msg);
        }
        if (blog) zeModuleBuildLogDestroy(blog);

        ze_result_t kres = zeKernelCreate(mod, &kdesc, &zk);
        if (kres != ZE_RESULT_SUCCESS || !zk) {
            (void)zeModuleDestroy(mod);
            ze_check(kres, "zeKernelCreate(tier3)");
        }

        // Extract and persist driver-native binary for future runs using a unique temp file.
        size_t bin_sz = 0;
        if (zeModuleGetNativeBinary(mod, &bin_sz, nullptr) == ZE_RESULT_SUCCESS && bin_sz > 0) {
            std::vector<uint8_t> native_bin(bin_sz);
            if (zeModuleGetNativeBinary(mod, &bin_sz, native_bin.data()) == ZE_RESULT_SUCCESS) {
                const fs::path tmp_path = fs::path(cache_dir_) / (hash + "." + unique_temp_suffix() + ".zebin.tmp");
                std::ofstream ofs(tmp_path, std::ios::binary);
                ofs.write(reinterpret_cast<const char*>(native_bin.data()),
                          static_cast<std::streamsize>(native_bin.size()));
                ofs.flush();
                const bool ok = ofs.good();
                ofs.close();
                if (ok) {
                    fs::rename(tmp_path, bin_path, ec);
                    if (ec) {
                        fs::remove(tmp_path, ec);
                    }
                } else {
                    fs::remove(tmp_path, ec);
                }
            }
        }
        stats_.jit_compiles++;
    }

    auto entry = std::make_unique<Tier3CompiledKernel>();
    entry->ze_module = mod;
    entry->ze_kernel = zk;
    entry->hash_hex = hash;
    entry->kernel_name = kname;
    entry->ocl_source = std::move(ocl_src);
    entry->wg_size = wg_size;
    entry->elems_per_item = is_row_kernel ? 1u : kTier3PointwiseElemsPerItem;
    if (is_row_kernel && spec.cols > 0 && spec.cols <= 4096) {
        const int64_t per = (spec.cols + static_cast<int64_t>(wg_size) - 1) / static_cast<int64_t>(wg_size);
        entry->max_cols = per * static_cast<int64_t>(wg_size);
    } else if (is_row_kernel && spec.cols > 4096 && spec.cols <= 8192) {
        entry->max_cols = 8192;
    } else {
        entry->max_cols = 0;
    }
    entry->is_row_kernel = is_row_kernel;
    entry->from_memory_cache = false;
    entry->from_disk_cache = from_disk;
    entry->compile_ms = now_ms() - t0;
    stats_.total_compile_ms += entry->compile_ms;

    auto* raw = entry.get();
    mem_cache_.emplace(hash, std::move(entry));
    return *raw;
}

void Tier3FusionCompiler::append_to_command_list(ze_command_list_handle_t cmd_list,
                                                 const Tier3CompiledKernel& compiled,
                                                 const std::vector<void*>& input_ptrs,
                                                 const std::vector<void*>& output_ptrs,
                                                 int64_t rows, int64_t cols) {
    if (rows <= 0 || cols <= 0) return;
    if (compiled.max_cols > 0 && cols > compiled.max_cols) {
        throw AurexException("Tier-3 register-cached row kernel invoked with cols=" +
                             std::to_string(cols) + " exceeding compiled max_cols=" +
                             std::to_string(compiled.max_cols));
    }
    ze_kernel_handle_t zk = compiled.ze_kernel;
    uint32_t arg_idx = 0;
    for (void* p : input_ptrs) {
        ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(p), &p), "tier3 in arg");
    }
    for (void* p : output_ptrs) {
        ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(p), &p), "tier3 out arg");
    }
    const int r_i = static_cast<int>(rows);
    const int c_i = static_cast<int>(cols);
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(r_i), &r_i), "tier3 rows");
    ze_check(zeKernelSetArgumentValue(zk, arg_idx++, sizeof(c_i), &c_i), "tier3 cols");

    ze_check(zeKernelSetGroupSize(zk, compiled.wg_size, 1, 1), "setGroupSize(tier3)");
    uint32_t wgs = 1;
    if (compiled.is_row_kernel) {
        wgs = static_cast<uint32_t>(rows);
    } else {
        const int64_t total = rows * cols;
        const int64_t tile = static_cast<int64_t>(compiled.wg_size) *
                             static_cast<int64_t>(std::max<uint32_t>(1u, compiled.elems_per_item));
        wgs = static_cast<uint32_t>((total + tile - 1) / tile);
    }
    ze_group_count_t d{wgs, 1, 1};
    ze_check(zeCommandListAppendLaunchKernel(cmd_list, zk, &d, nullptr, 0, nullptr),
             "zeCommandListAppendLaunchKernel(tier3)");
}

void Tier3FusionCompiler::execute_eager(const Tier3CompiledKernel& compiled,
                                        const std::vector<void*>& input_ptrs,
                                        const std::vector<void*>& output_ptrs,
                                        int64_t rows, int64_t cols, bool sync) {
    reap_pending_eager_cmds(/*wait_all=*/false);
    ze_command_list_desc_t cl_desc{
        ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx_.compute_ordinal(), 0};
    ze_command_list_handle_t cl = nullptr;
    ze_fence_handle_t fence = nullptr;
    ze_check(zeCommandListCreate(ctx_.ze_context(), ctx_.ze_device(), &cl_desc, &cl),
             "zeCommandListCreate(tier3_eager)");
    try {
        append_to_command_list(cl, compiled, input_ptrs, output_ptrs, rows, cols);
        ze_check(zeCommandListClose(cl), "zeCommandListClose(tier3_eager)");
        if (sync) {
            ctx_.execute_command_list(cl, true);
            ze_check(zeCommandListDestroy(cl), "zeCommandListDestroy(tier3_eager)");
            cl = nullptr;
        } else {
            ze_fence_desc_t fdesc{ZE_STRUCTURE_TYPE_FENCE_DESC, nullptr, 0};
            ze_check(zeFenceCreate(ctx_.ze_compute_queue(), &fdesc, &fence),
                     "zeFenceCreate(tier3_eager)");
            ze_check(zeCommandQueueExecuteCommandLists(ctx_.ze_compute_queue(), 1, &cl, fence),
                     "zeCommandQueueExecuteCommandLists(tier3_eager_async)");
            pending_eager_cmds_.push_back(PendingEagerCmd{cl, fence});
            cl = nullptr;
            fence = nullptr;
        }
    } catch (...) {
        if (fence) (void)zeFenceDestroy(fence);
        if (cl) (void)zeCommandListDestroy(cl);
        throw;
    }
}

} // namespace aurex
