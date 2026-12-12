// Qwen3.5-4B causal GQA prefill attention through the CUDA native-shader route
// (opt_plan/09 N1b) -- implementation. See native_attn.h for the contract and
// native_attn_kernel.h for the device code.
//
// There is no DSL, no AST and no backend plugin here: the device code is a CUDA
// C++ translation unit that NVRTC compiles at run time (through the CUDA backend's
// NativeShaderExtension) and the launcher binds the five buffers plus five scalars
// by reflection index. That is also why this file only ever reports failures:
// every step (extension lookup, NVRTC, reflection, module load) is a hard gate that
// leaves the object invalid rather than producing a half-working accelerator.
#include "inference/common/kernels/cuda_native_attn.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/rhi/command.h>

#include "inference/common/kernels/cuda_native_attn_kernel.h"

namespace luisa::inference::dsl {

namespace {

using compute::NativeShader;
using compute::NativeShaderCompileInfo;
using compute::NativeShaderExt;
using compute::NativeShaderLanguage;
using compute::NativeShaderSourceType;
using compute::Usage;

// Entry point of the generated `__global__` (see native_attn_kernel.h).
constexpr auto qwen_native_attn_entry = luisa::string_view{"qwen_native_attn"};

// Parameters of the device kernel, in declaration order: five buffer bindings
// followed by five scalar kernel parameters (tokens, scale, pos0, kv_len, capacity).
constexpr uint32_t qwen_native_attn_bindings = 5u;
constexpr uint32_t qwen_native_attn_scalar_bytes = 4u * sizeof(uint32_t) + sizeof(float);

// The tile is dynamic shared memory (plan.md P1-1): the request goes into
// NativeShaderCompileInfo::dynamic_shared_memory_bytes, `load()` opts the function
// into it (cuFuncSetAttribute) and every launch passes it as sharedMemBytes. The
// host ceiling is qwen_native_attn_smem_limit; the device's own opt-in limit
// (CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN) is enforced by load(),
// which fails closed and leaves the engine on the DSL tiled kernel.

[[nodiscard]] Status err(StatusCode code, luisa::string msg, luisa::string detail = {}) {
    return Status::error(code, std::move(msg), std::move(detail));
}

void substitute(luisa::string &text, luisa::string_view token, uint32_t value) noexcept {
    auto replacement = luisa::format("{}", value);
    for (auto pos = text.find(token); pos != luisa::string::npos;
         pos = text.find(token, pos + replacement.size())) {
        text.replace(pos, token.size(), replacement);
    }
}

[[nodiscard]] bool parse_attn_tile_override(const char *env_name, uint32_t &kv_tile,
                                            uint32_t &stages) noexcept {
    const char *text = std::getenv(env_name);
    if (text == nullptr || text[0] == '\0') { return false; }
    char *p1 = nullptr;
    const auto v1 = std::strtoul(text, &p1, 10);
    if (p1 == text || (*p1 != 'x' && *p1 != 'X')) { return false; }
    char *p2 = nullptr;
    const auto v2 = std::strtoul(p1 + 1, &p2, 10);
    if (p2 == p1 + 1 || *p2 != '\0') { return false; }
    kv_tile = static_cast<uint32_t>(v1);
    stages = static_cast<uint32_t>(v2);
    return true;
}

// The measured KV-length table (plan P2-4). Two buckets, because the realization has
// exactly two measured points: a 32-key single-slot tile that fills an sm_89 with two
// blocks per SM at a SHORT kv_len (50,688 B of dynamic shared memory), and the shipped
// 64-key single-slot tile that is optimal from S = 64 up (100,864 B, one block per SM).
// A bucket may repeat a geometry, which then costs no extra specialization.
constexpr QwenNativeAttnTuningEntry qwen_native_attn_table[qwen_native_attn_bucket_count] = {
    // kv_len <= 32: 16x32, one K/V slot. MEASURED S = 32: +17.4 % over the 64-key tile
    // (two blocks per SM instead of one), 0.0219 ms against the DSL tiled kernel's
    // 0.0256 ms.
    {"short", 32u, QwenNativeAttnConfig{256u, 16u, 4u, 16u, 32u, 1u}},
    // kv_len > 32: the shipped 16x64 single-slot tile, optimal over S = 64..4096
    // (25.6 TFLOP/s at S = 4096).
    {"long", 0xFFFFFFFFu, QwenNativeAttnConfig{256u, 16u, 4u, 16u, 64u, 1u}},
};

}// namespace

luisa::span<const QwenNativeAttnTuningEntry> qwen_native_attn_tuning_table() noexcept {
    return luisa::span<const QwenNativeAttnTuningEntry>{qwen_native_attn_table,
                                                       qwen_native_attn_bucket_count};
}

uint32_t qwen_native_attn_bucket_override() noexcept {
    auto value = std::getenv(qwen_native_attn_bucket_env);
    if (value == nullptr || value[0] == '\0') { return qwen_native_attn_bucket_count; }
    // An index first, then the bucket name: a typo must never disable the path, so an
    // unknown value is IGNORED exactly like an out-of-range index.
    char *end = nullptr;
    const auto parsed = std::strtoul(value, &end, 10);
    if (end != value && *end == '\0') {
        return parsed < qwen_native_attn_bucket_count ? static_cast<uint32_t>(parsed)
                                                      : qwen_native_attn_bucket_count;
    }
    for (auto i = 0u; i < qwen_native_attn_bucket_count; i++) {
        if (luisa::string_view{qwen_native_attn_table[i].name} == luisa::string_view{value}) {
            return i;
        }
    }
    return qwen_native_attn_bucket_count;
}

uint32_t qwen_native_attn_bucket_for(uint64_t kv_len) noexcept {
    if (auto pinned = qwen_native_attn_bucket_override(); pinned < qwen_native_attn_bucket_count) {
        return pinned;
    }
    for (auto i = 0u; i < qwen_native_attn_bucket_count; i++) {
        if (kv_len <= qwen_native_attn_table[i].max_kv_len) { return i; }
    }
    return qwen_native_attn_bucket_count - 1u;
}

const char *qwen_native_attn_bucket_name(uint32_t bucket) noexcept {
    return bucket < qwen_native_attn_bucket_count ? qwen_native_attn_table[bucket].name : "none";
}

uint32_t qwen_native_attn_distinct_geometries() noexcept {
    uint32_t count = 0u;
    for (auto i = 0u; i < qwen_native_attn_bucket_count; i++) {
        bool known = false;
        for (auto j = 0u; j < i; j++) {
            known = known || (qwen_native_attn_table[j].cfg == qwen_native_attn_table[i].cfg);
        }
        count += known ? 0u : 1u;
    }
    return count;
}

uint32_t qwen_native_attn_shared_bytes(const QwenNativeAttnConfig &cfg) noexcept {
    if (cfg.head_dim == 0u || cfg.kv_tile == 0u || cfg.q_tile == 0u || cfg.stages == 0u) { return 0u; }
    // `stages` BF16 K/V slots of (head_dim + 8) elements per key row, plus the FP32
    // score exchange: one [q_tile x (kv_tile + 1)] slot per (q head, head-dim half),
    // because BOTH halves publish their own QK^T partial and read the sister's back.
    const uint64_t kv = 2ull * cfg.stages * cfg.kv_tile * (cfg.head_dim + 8ull) * 2ull;
    const uint64_t sc = 2ull * static_cast<uint64_t>(cfg.gqa()) * cfg.q_tile *
                        (cfg.kv_tile + 1ull) * 4ull;
    const uint64_t total = kv + sc;
    return total > 0xFFFFFFFFull ? 0u : static_cast<uint32_t>(total);
}

Status validate_qwen_native_attn_config(const QwenNativeAttnConfig &cfg) noexcept {
    // The device code static_asserts the same three facts; a mismatch here would be
    // an NVRTC failure instead of a Status, so it is checked first.
    if (cfg.head_dim != 256u) {
        return err(StatusCode::unsupported,
                   "native tensor attention is the head_dim 256 model realization",
                   luisa::format("head_dim = {}", cfg.head_dim));
    }
    if (cfg.kv_heads == 0u || cfg.q_heads == 0u || cfg.q_heads % cfg.kv_heads != 0u) {
        return err(StatusCode::unsupported,
                   "native tensor attention GQA requires q_heads % kv_heads == 0",
                   luisa::format("q_heads = {}, kv_heads = {}", cfg.q_heads, cfg.kv_heads));
    }
    if (cfg.gqa() != 4u) {
        return err(StatusCode::unsupported,
                   "native tensor attention packs exactly 4 q heads per kv head (one warp pair each)",
                   luisa::format("q_heads / kv_heads = {}", cfg.gqa()));
    }
    if (cfg.q_tile != 16u) {
        return err(StatusCode::unsupported,
                   "native tensor attention query tile is one m16 fragment (q_tile == 16)",
                   luisa::format("q_tile = {}", cfg.q_tile));
    }
    if (cfg.kv_tile != 32u && cfg.kv_tile != 64u) {
        return err(StatusCode::unsupported,
                   "native tensor attention key tile must be 32 or 64",
                   luisa::format("kv_tile = {}", cfg.kv_tile));
    }
    if (cfg.stages != 1u && cfg.stages != 2u) {
        return err(StatusCode::unsupported,
                   "native tensor attention K/V pipeline has one or two slots",
                   luisa::format("stages = {}", cfg.stages));
    }
    if (cfg.block() == 0u || cfg.block() > 1024u) {
        return err(StatusCode::unsupported,
                   "native tensor attention block size must be in [1,1024]",
                   luisa::format("block = {}", cfg.block()));
    }
    const auto bytes = qwen_native_attn_shared_bytes(cfg);
    if (bytes == 0u || bytes > qwen_native_attn_smem_limit) {
        return err(StatusCode::unsupported,
                   "native tensor attention tile exceeds the per-block dynamic shared-memory limit",
                   luisa::format("{} B > {} B", bytes, qwen_native_attn_smem_limit));
    }
    return Status::success();
}

Status validate_qwen_native_attn_inputs(uint64_t tokens, uint64_t pos0, uint64_t kv_len,
                                        uint64_t capacity, const QwenNativeAttnConfig &cfg) noexcept {
    if (auto s = validate_qwen_native_attn_config(cfg); !s.ok()) { return s; }
    // The causal/capacity contract is the DSL kernels' contract, not a copy of it:
    // pos0 <= kv_len, tokens <= kv_len - pos0 (append first), kv_len <= capacity and
    // the uint32 element envelope.
    if (auto s = validate_qwen_attn_prefill_inputs(tokens, cfg.q_heads, cfg.kv_heads, cfg.head_dim,
                                                   pos0, kv_len, capacity);
        !s.ok()) {
        return s;
    }
    if (capacity > 0xFFFFFFFFull || kv_len > 0xFFFFFFFFull || tokens > 0xFFFFFFFFull ||
        pos0 > 0xFFFFFFFFull) {
        return err(StatusCode::invalid_argument,
                   "native tensor attention geometry exceeds the 32-bit kernel ABI");
    }
    return Status::success();
}

Result<QwenNativeAttnPlan> plan_qwen_native_attn_dispatch(
    uint64_t tokens, const QwenNativeAttnConfig &cfg) noexcept {
    if (auto s = validate_qwen_native_attn_config(cfg); !s.ok()) {
        return Result<QwenNativeAttnPlan>::failure(std::move(s));
    }
    QwenNativeAttnPlan plan;
    plan.block = cfg.block();
    if (tokens == 0u) { return Result<QwenNativeAttnPlan>::success(plan); }
    const auto blocks_x = (tokens + cfg.q_tile - 1u) / cfg.q_tile;
    const auto blocks_y = static_cast<uint64_t>(cfg.kv_heads);
    // The portable 65535-groups-per-dimension envelope the DSL planners enforce is
    // stricter than CUDA's 2^31-1 blocks per dimension and is what a harness may
    // assert against.
    if (blocks_x == 0u || blocks_x > kQwenMaxGroupsPerDim || blocks_y > kQwenMaxGroupsPerDim) {
        return Result<QwenNativeAttnPlan>::failure(err(
            StatusCode::unsupported,
            "native tensor attention grid exceeds the portable per-dimension envelope",
            luisa::format("{},{} blocks", blocks_x, blocks_y)));
    }
    const auto threads_x = blocks_x * plan.block;
    if (threads_x > 0x7FFFFFFFull) {
        return Result<QwenNativeAttnPlan>::failure(err(
            StatusCode::invalid_argument, "native tensor attention dispatch exceeds uint31 threads"));
    }
    plan.blocks_x = static_cast<uint32_t>(blocks_x);
    plan.blocks_y = static_cast<uint32_t>(blocks_y);
    plan.threads_x = static_cast<uint32_t>(threads_x);
    plan.blocks = blocks_x * blocks_y;
    return Result<QwenNativeAttnPlan>::success(plan);
}

luisa::string qwen_native_attn_cuda_source(const QwenNativeAttnConfig &cfg) {
    auto source = luisa::string{qwen_native_attn_cuda_template};
    substitute(source, "@HD@", cfg.head_dim);
    substitute(source, "@QHEADS@", cfg.q_heads);
    substitute(source, "@KVHEADS@", cfg.kv_heads);
    substitute(source, "@GQA@", cfg.gqa());
    substitute(source, "@QTILE@", cfg.q_tile);
    substitute(source, "@KVTILE@", cfg.kv_tile);
    substitute(source, "@WARPS@", cfg.warps());
    substitute(source, "@BLOCK@", cfg.block());
    substitute(source, "@STAGES@", cfg.stages);
    return source;
}

Status QwenNativeAttn::create(compute::Device &device, const QwenNativeAttnConfig &cfg) noexcept {
    reset();
    auto eff_cfg = cfg;
    bool tile_override = false;
    {
        uint32_t okv = 0u, ost = 0u;
        if (parse_attn_tile_override(qwen_native_attn_tile_env, okv, ost)) {
            auto candidate = eff_cfg;
            candidate.kv_tile = okv;
            candidate.stages = ost;
            if (validate_qwen_native_attn_config(candidate).ok()) {
                eff_cfg = candidate;
                tile_override = true;
            }
        }
    }
    if (auto s = validate_qwen_native_attn_config(eff_cfg); !s.ok()) { return s; }
    if (luisa::string_view{device.backend_name()} != "cuda") {
        return err(StatusCode::unsupported,
                   "native tensor attention is CUDA-only (NativeShaderExt CUDA_NVRTC)",
                   luisa::string{device.backend_name()});
    }
    auto *ext = device.extension<NativeShaderExt>();
    if (ext == nullptr) {
        return err(StatusCode::unsupported,
                   "the CUDA backend exposes no NativeShaderExt, so NVRTC native shaders "
                   "are unavailable");
    }
    _ext = ext;
    _cfg = eff_cfg;
    _entry_point = luisa::string{qwen_native_attn_entry};

    // BUCKET MODE (plan P2-4): active only when the caller asked for the DEFAULT
    // configuration and LUISA_QWEN_CUDA_ATTN_TILE pins no other one. A test that asks
    // for kv_tile 32 / stages 2 is asking for THAT kernel, and a pinned override is an
    // A/B run of one geometry, so both compile exactly one kernel as before.
    const bool bucket_mode = !tile_override && eff_cfg == QwenNativeAttnConfig{};
    _bucket_mode = bucket_mode;

    luisa::Clock clock;
    clock.tic();
    luisa::string error;
    const auto compile_one = [&](const QwenNativeAttnConfig &geometry_cfg,
                                 Geometry &out) -> bool {
        const auto bytes = qwen_native_attn_shared_bytes(geometry_cfg);
        if (bytes == 0u || bytes > qwen_native_attn_smem_limit) {
            error = luisa::format("the {}x{} tile needs {} B of dynamic shared memory, the "
                                  "realization accepts {} B",
                                  geometry_cfg.q_tile, geometry_cfg.kv_tile, bytes,
                                  qwen_native_attn_smem_limit);
            return false;
        }
        auto source = qwen_native_attn_cuda_source(geometry_cfg);
        NativeShaderCompileInfo info;
        info.language = NativeShaderLanguage::CUDA_NVRTC;
        info.source = luisa::string_view{source};
        info.source_type = NativeShaderSourceType::SourceCode;
        info.entry_point = luisa::string_view{_entry_point};
        info.block_size = make_uint3(geometry_cfg.block(), 1u, 1u);
        info.push_constant_size = qwen_native_attn_scalar_bytes;
        // The whole tile is dynamic shared memory: 100,864 B for the 64-key single-slot
        // tile, 50,688 B for the 32-key one - both far past the 48 KiB static ceiling.
        info.dynamic_shared_memory_bytes = bytes;
        info.optimize = true;
        // No fast-math: the FP32 accumulator and the online-softmax statistics must not
        // be reassociated by the compiler, and the only approximations this kernel makes
        // are the explicit ones documented in native_attn_kernel.h.
        info.enable_fast_math = false;
        auto result = ext->compile(info);
        if (!result.ok()) {
            error = luisa::string{result.error};
            return false;
        }
        if (result.bindings.size() != qwen_native_attn_bindings) {
            error = luisa::format(
                "native tensor attention reflection reported {} buffer bindings, {} expected",
                result.bindings.size(), qwen_native_attn_bindings);
            return false;
        }
        auto metadata = ext->load(result);
        if (!metadata.valid()) {
            error = "native tensor attention load() rejected the compiled module";
            return false;
        }
        if (metadata.bindings.size() != qwen_native_attn_bindings) {
            error = luisa::format(
                "native tensor attention reflected {} bindings after load, {} expected",
                metadata.bindings.size(), qwen_native_attn_bindings);
            ext->destroy_shader(metadata.handle);
            return false;
        }
        if (metadata.dynamic_shared_memory_bytes != bytes) {
            error = luisa::format("native tensor attention load() opted into {} B of dynamic "
                                  "shared memory, {} B requested",
                                  metadata.dynamic_shared_memory_bytes, bytes);
            ext->destroy_shader(metadata.handle);
            return false;
        }
        if (any(metadata.block_size != make_uint3(geometry_cfg.block(), 1u, 1u))) {
            error = luisa::format("native tensor attention reflected block size ({}, {}, {})",
                                  metadata.block_size.x, metadata.block_size.y,
                                  metadata.block_size.z);
            ext->destroy_shader(metadata.handle);
            return false;
        }
        if (static_cast<bool>(out.shader)) { out.shader.reset(); }
        out.shader = NativeShader{*ext, std::move(metadata)};
        out.cfg = geometry_cfg;
        out.dynamic_smem_bytes = metadata.dynamic_shared_memory_bytes;
        return true;
    };

    if (bucket_mode) {
        // One specialization per DISTINCT geometry of the measured table.
        for (auto b = 0u; b < qwen_native_attn_bucket_count; b++) {
            const auto &entry = qwen_native_attn_table[b];
            auto index = _geometry_count;
            for (auto g = 0u; g < _geometry_count; g++) {
                if (_geometries[g].cfg == entry.cfg) {
                    index = g;
                    break;
                }
            }
            if (index == _geometry_count) {
                if (!compile_one(entry.cfg, _geometries[_geometry_count])) {
                    _jit_ms = clock.toc();
                    reset();
                    return err(StatusCode::internal_error,
                               "CUDA NVRTC native tensor attention compilation failed",
                               std::move(error));
                }
                _geometry_count++;
            }
            _bucket_geometry[b] = index;
        }
        // The SESSION configuration is the last bucket's geometry: the shipped 16x64
        // single-slot kernel, which is what config()/shared_bytes()/dynamic_shared_bytes()
        // have always reported and what the engine's capability record quotes.
        const auto default_bucket = qwen_native_attn_bucket_count - 1u;
        _cfg = _geometries[_bucket_geometry[default_bucket]].cfg;
        _dynamic_smem_bytes = _geometries[_bucket_geometry[default_bucket]].dynamic_smem_bytes;
    } else {
        // Single-configuration mode: exactly the kernel the caller asked for.
        if (!compile_one(eff_cfg, _geometries[0])) {
            _jit_ms = clock.toc();
            reset();
            return err(StatusCode::internal_error,
                       "CUDA NVRTC native tensor attention compilation failed", std::move(error));
        }
        _geometry_count = 1u;
        for (auto b = 0u; b < qwen_native_attn_bucket_count; b++) { _bucket_geometry[b] = 0u; }
        _cfg = eff_cfg;
        _dynamic_smem_bytes = _geometries[0].dynamic_smem_bytes;
    }
    _jit_ms = clock.toc();

    auto bindings = _geometries[0].shader.bindings();
    if (bindings.size() != qwen_native_attn_bindings) {
        reset();
        return err(StatusCode::internal_error,
                   "native tensor attention binding table is not the expected five buffers");
    }
    for (auto i = 0u; i < qwen_native_attn_bindings; i++) { _bindings[i] = bindings[i]; }
    _binding_count = qwen_native_attn_bindings;
    if (bucket_mode) {
        for (auto b = 0u; b < qwen_native_attn_bucket_count; b++) {
            const auto &geometry = _geometries[_bucket_geometry[b]];
            LUISA_INFO("qwen native tensor attention bucket {} ('{}', kv_len <= {}): tile "
                       "{}x{}, {} K/V slot(s), {} warps, {} B dynamic shared",
                       b, qwen_native_attn_table[b].name, qwen_native_attn_table[b].max_kv_len,
                       geometry.cfg.q_tile, geometry.cfg.kv_tile, geometry.cfg.stages,
                       geometry.cfg.warps(), geometry.dynamic_smem_bytes);
        }
        LUISA_INFO("qwen native tensor attention: {} q heads / {} kv heads, head_dim {}, {} "
                   "specialization(s) for {} kv_len buckets, {} B dynamic shared (bucket {}), "
                   "entry '{}', cold JIT {:.1f} ms",
                   _cfg.q_heads, _cfg.kv_heads, _cfg.head_dim, _geometry_count,
                   qwen_native_attn_bucket_count, _dynamic_smem_bytes,
                   qwen_native_attn_bucket_count - 1u, _entry_point, _jit_ms);
    } else {
        LUISA_INFO("qwen native tensor attention: {} q heads / {} kv heads, head_dim {}, "
                   "tile {}x{}, {} K/V slot(s), {} warps, {} B dynamic shared, entry '{}', "
                   "cold JIT {:.1f} ms",
                   _cfg.q_heads, _cfg.kv_heads, _cfg.head_dim, _cfg.q_tile, _cfg.kv_tile,
                   _cfg.stages, _cfg.warps(), _dynamic_smem_bytes, _entry_point, _jit_ms);
    }
    return Status::success();
}

void QwenNativeAttn::reset() noexcept {
    // Destroy the shader instances before the device: `NativeShader::reset()` calls
    // back into the extension that created it.
    for (auto g = 0u; g < _geometry_count; g++) { _geometries[g].shader.reset(); }
    _geometry_count = 0u;
    _bucket_mode = false;
    _ext = nullptr;
    _binding_count = 0u;
    _dynamic_smem_bytes = 0u;
    _entry_point.clear();
}

luisa::unique_ptr<compute::Command> QwenNativeAttn::build_dispatch(
    const compute::BufferView<float> &q,
    const compute::BufferView<float> &gate,
    const compute::BufferView<float> &k_cache,
    const compute::BufferView<float> &v_cache,
    const compute::BufferView<float> &out,
    uint32_t tokens, float scale, uint32_t pos0, uint32_t kv_len, uint32_t capacity,
    luisa::string *error) const noexcept {
    const auto fail = [error](luisa::string message) -> luisa::unique_ptr<compute::Command> {
        if (error != nullptr) { *error = std::move(message); }
        return nullptr;
    };
    if (!valid()) { return fail("native tensor attention is not compiled"); }
    // BUCKET MODE (plan P2-4): the kv_len of THIS call selects the compiled
    // specialization (a pinned LUISA_QWEN_CUDA_ATTN_BUCKET wins inside
    // qwen_native_attn_bucket_for). Single-configuration mode always takes slot 0.
    const auto bucket = _bucket_mode ? qwen_native_attn_bucket_for(kv_len) : 0u;
    const auto &geometry = _geometries[_bucket_geometry[bucket]];
    if (!static_cast<bool>(geometry.shader)) {
        return fail("native tensor attention kernel is not compiled");
    }
    auto planned = plan_qwen_native_attn_dispatch(tokens, geometry.cfg);
    if (!planned.ok()) {
        return fail(luisa::format("{}: {}", planned.status.message, planned.status.detail));
    }
    const auto &plan = *planned.value;
    if (plan.empty()) { return fail("native tensor attention has an empty dispatch"); }
    auto launcher = geometry.shader.launcher();
    // Repeated explicitly (the shader was already opted into the same value at
    // load()): a dispatch that asked for 0 would fall back to the shader default,
    // and nothing in this file should depend on that default staying in sync.
    launcher
        .set_dynamic_shared_memory(geometry.dynamic_smem_bytes)
        .add_buffer_by_index(0u, q, Usage::READ)
        .add_buffer_by_index(1u, gate, Usage::READ)
        .add_buffer_by_index(2u, k_cache, Usage::READ)
        .add_buffer_by_index(3u, v_cache, Usage::READ)
        .add_buffer_by_index(4u, out, Usage::READ_WRITE)
        .add_uniform(tokens)
        .add_uniform(scale)
        .add_uniform(pos0)
        .add_uniform(kv_len)
        .add_uniform(capacity);
    // The native dispatch takes a THREAD count; the block size (and therefore
    // grid.x) comes from the launcher. grid.y stays the kv head.
    return std::move(launcher).build(make_uint3(plan.threads_x, plan.blocks_y, 1u));
}

}// namespace luisa::inference::dsl
